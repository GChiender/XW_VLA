"""Interactive fold experiment. This module does not load checkpoints or data.

The scene supplies pixels to the controller. The evaluator reads the full trace
only after the last frame. All lengths are metres until scoring.
"""

from collections import defaultdict
from hashlib import sha256
import math

import torch
import numpy as np

from .cloth4090 import CAPTURE, DT, _floor
from .fold_arm import FoldArm


def _digests(images):
    return np.array([sha256(im.tobytes()).hexdigest() for im in images], dtype="S64")


def jaw_from_tip(tip):
    """Treat the table as a hard stop for contact, preserving nominal z in trace."""
    jaw = tip.clone()
    jaw[..., 2].clamp_min_(0.0)
    return jaw


def _record(storage, **values):
    for k, v in values.items():
        storage[k].append(v)


def _finish(storage):
    result = {}
    for k, values in storage.items():
        if torch.is_tensor(values[0]):
            result[k] = torch.stack(values, dim=1).cpu().numpy()
        else:
            result[k] = np.stack(values, axis=1)
    return result


class Session:
    """State transition at 30 Hz. This object is never passed to the policy."""

    def __init__(self, scene, q):
        self.scene = scene
        self.arm = FoldArm()
        self.log = defaultdict(list)
        self.q = q
        lo, hi = self.arm.bounds(q)
        if q.shape != (len(scene.mesh), 16) or not ((q >= lo) & (q <= hi)).all():
            raise ValueError("out of bounds initial state")
        tip, _ = self.arm.forward(q)
        closed = q[:, [7, 15]] <= 0.007
        jaw = jaw_from_tip(tip)
        scene.start(jaw, closed)
        self.closed = closed
        ok = closed[:, 0] & False
        self.frame(q, q, tip, jaw, dict(invalid=ok, range=ok, slew=ok))

    def frame(self, q, command, tip, jaw, flags):
        _record(
            self.log,
            state=q,
            command=command,
            tip=tip,
            jaw=jaw,
            closed=self.closed,
            mesh=self.scene.mesh.clone(),
            held=self.scene.held,
            **flags,
        )

    def apply(self, commands):
        states = []
        flags = []
        for u in commands.unbind(1):
            self.q, f = self.arm.execute(self.q, u)
            states.append(self.q)
            flags.append(f)
        tips, _ = self.arm.forward(torch.stack(states, dim=1))
        jaws = jaw_from_tip(tips)
        for i, q in enumerate(states):
            width = q[:, [7, 15]]
            self.closed = (width <= 0.007) | (self.closed & (width < 0.012))
            self.scene.step(jaws[:, i], self.closed)
            self.frame(q, commands[:, i], tips[:, i], jaws[:, i], flags[i])

    def finish(self):
        # No recovery motion at timeout. Keep the last physical configuration.
        self.apply(self.q[:, None].expand(-1, 30, -1))
        return _finish(self.log)


@torch.no_grad()
def rollout(
    scene,
    initial,
    policy,
    task,
    *,
    seeds,
    cycles=20,
    stride=25,
    mode="live",
    shift=0.0,
    side=240,
    camera=None,
    adapter=None,
    body_mode="live",
):
    """At time k*stride observe q and the cloth, then execute the next prefix.

    shift injects a horizontal translation at time stride before observation.
    The frame for that time includes the shift. Each noise id is independent
    of scene generation and is shared between counterfactuals of the same row.
    """
    b = len(initial)
    if (
        not 1 <= stride <= 25
        or cycles < 1
        or mode not in ("live", "frozen", "black", "swap", "blank")
        or body_mode not in ("live", "frozen", "black")
        or len(seeds) != b
        or not math.isfinite(shift)
    ):
        raise ValueError("invalid intervention or schedule")
    if camera is None:
        from .fold_camera import wrist as camera
    run = Session(scene, initial)
    fresh = defaultdict(list)
    for k in range(cycles):
        if k == 1 and shift:
            scene.shift(initial.new_tensor([shift, 0.0]).expand(b, 2))
            run.log["mesh"][-1] = scene.mesh.clone()
        q = run.q
        tip, rot = run.arm.forward(q)
        image = camera(scene.mesh, tip, rot, q[:, [7, 15]], side=side).cpu().numpy()
        if k == 0:
            first = image.copy()
        rgb = image
        if mode == "frozen":
            rgb = first
        if mode == "black":
            rgb = np.zeros_like(image)
        if mode == "swap":
            rgb = image[:, ::-1].copy()
        noise = np.asarray(seeds, dtype=np.int64) + k
        tasks = ["" if mode == "blank" else task] * b
        res = policy.predict(q.cpu().numpy().copy(), rgb, tasks, noise.tolist())
        if res["actions"].shape != (b, 50, 16) or res["actions"].dtype != np.float32:
            raise ValueError("wrong action format")
        sample = torch.from_numpy(res["actions"]).to(q)
        command = sample[:, :stride]
        _record(
            fresh,
            provided=_digests(rgb),
            observed=_digests(image),
            sample=sample,
            noise=noise,
            tokens=res["tokens"],
            ms=np.full(b, float(res["ms"])),
            peak_bytes=np.full(b, int(res["peak_bytes"])),
        )
        if adapter is not None:
            wrist_only = adapter.sensor == "wrist"
            if wrist_only:
                body = torch.from_numpy(image).to(q.device)
            else:
                from .fold_camera import overhead

                body = overhead(scene.mesh)
            if k == 0:
                first_body = body.clone()
            actual = body
            if body_mode == "frozen":
                body = first_body
            if body_mode == "black":
                body = torch.zeros_like(body)
            if wrist_only:
                _record(fresh, assist_input=_digests(body.cpu().numpy()))
            else:
                _record(
                    fresh, body_seen=_digests(actual.cpu().numpy()), body_input=_digests(body.cpu().numpy())
                )
            command, aux = adapter(q.clone(), body, sample.clone(), stride)
            if command.shape != (b, stride, 16):
                raise ValueError("bad controller command")
            _record(fresh, **aux)
        run.apply(command)
    return {
        **run.finish(),
        **_finish(fresh),
        "friction": scene.friction.cpu().numpy(),
        "reference": np.full(b, stride if (shift and cycles > 1) else 0, dtype=np.int32),
    }


def _first(x):
    indices = x.nonzero().flatten()
    return int(indices[0]) if len(indices) else None


def fold_scores(trace, width, length):
    """One row per attempted episode. The geometric screen is descriptive.

    A pair of pins must overlap in time. Then both must let go and stay off.
    Record movement over the final extra second and the gap to *both* corners.
    The opposite edge is compared to the scene after an injected displacement.
    """
    t = {k: torch.as_tensor(v) for k, v in trace.items() if np.asarray(v).dtype.kind in "bifu"}
    p, held, closed, jaw, tip = [t[k] for k in ("mesh", "held", "closed", "jaw", "tip")]
    b, frames, n, m, d = p.shape
    if (
        frames < 32
        or n != m
        or d != 3
        or held.shape != (b, frames, 2)
        or closed.shape != held.shape
        or jaw.shape != (b, frames, 2, 3)
        or tip.shape != jaw.shape
        or (held & ~closed).any()
        or not all(torch.isfinite(a).all() for a in (p, tip, jaw))
    ):
        raise ValueError("invalid fold trace")
    cell = math.hypot(width, length) / (n - 1)
    h = n // 2
    final = p[:, -1]
    xy = final[..., :2]
    gaps = (xy[:, :h] - xy.flip(1)[:, :h]).norm(dim=-1)
    floor = _floor(final.flatten(1, 2), n, width, length)[:, : h * n]
    touching = ((floor > 0.0) & (final.flatten(1, 2)[:, : h * n, 2] <= floor + 1.0e-6)).float().mean(1)
    move = (p[:, -30:] - p[:, -31:-30]).norm(dim=-1).amax((1, 2, 3))
    speed = (p[:, -1] - p[:, -2]).norm(dim=-1).amax((1, 2)) / DT
    stretch = (
        torch.stack(
            [
                p.diff(dim=axis).norm(dim=-1).amax((1, 2, 3)) * (n - 1) / span - 1
                for axis, span in [(2, length), (3, width)]
            ]
        )
        .amax(0)
        .clamp_min(0.0)
    )
    close = closed[:, 1:] & ~closed[:, :-1]
    dist = (p[:, :-1, 0, [0, -1]] - jaw[:, 1:]).norm(dim=-1)
    result = []
    for i in range(b):
        pins = held[i]
        paired = pins.all(-1)
        start = _first(paired)
        ever = pins.any(-1)
        release = int(ever.nonzero()[-1]) + 1 if start is not None and not ever[-1] else None
        free = release is not None and release <= frames - 31 and not ever[-31:].any()
        stable = bool(free and move[i] <= CAPTURE)
        corners = gaps[i, 0, [0, -1]]
        drift = (xy[i, -1] - p[i, int(np.asarray(trace.get("reference", np.zeros(b)))[i]), -1, :, :2]).norm(
            dim=-1
        )
        low = tip[i, ..., 2] < 0
        record = dict(
            both=start is not None,
            both_at=start,
            both_frames=int(paired.sum()),
            first_pin=[_first(col) for col in pins.T],
            released=release is not None,
            release_at=release,
            released_for_second=bool(free),
            stable_release=stable,
            end_held=pins[-1].tolist(),
            end_closed=closed[i, -1].tolist(),
            closing_at=[(a.nonzero().flatten() + 1).tolist() for a in close[i].T],
            closing_mm=[(dist[i, :, j][close[i, :, j]] * 1000).tolist() for j in range(2)],
            closest_mm=(dist[i].amin(0) * 1000).tolist(),
            pair_mm=float(gaps[i].mean() * 1000),
            corner_mm=(corners * 1000).tolist(),
            far_max_mm=float(drift.max() * 1000),
            support_fraction=float(touching[i]),
            end_speed_mm_s=float(speed[i] * 1000),
            settle_mm=float(move[i] * 1000),
            max_stretch=float(stretch[i]),
            height_mm=float(p[i, ..., 2].max() * 1000),
            z_projected_frames=int(low.any(-1).sum()),
            worst_below_mm=float((-tip[i, ..., 2].min()).clamp_min(0) * 1000),
            screen=bool(stable and gaps[i].mean() <= cell and corners.max() <= cell and drift.max() <= cell),
        )
        for k in ("invalid", "range", "slew"):
            if k in t:
                record[k + "_frames"] = int(t[k][i].sum())
        result.append(record)
    return result
