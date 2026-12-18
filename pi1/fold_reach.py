"""Post-baseline experiment: redistribute IK residual at active limits.

Operates on the same observed joints and estimated Cartesian goals. Does not
know attachment or the sheet. Calls the original Jacobian and execution layer.
"""

import math
import torch

from .fold_arm import FoldArm


def constrained_step(jt, error, lower, upper, damping):
    """Approximate box-constrained DLS with three re-solves per iteration.

    Saturated columns contribute exactly their projected step. Remaining
    columns can spend the remaining displacement. This bounded loop need
    not produce the globally optimal active set.
    """
    eye = torch.eye(3, device=jt.device, dtype=jt.dtype)
    normal = jt.transpose(-1, -2)
    active = torch.zeros_like(lower, dtype=torch.bool)
    fixed = torch.zeros_like(lower)
    for _ in range(4):
        free = jt.masked_fill(active[..., None], 0.0)
        residual = error[..., None] - normal @ fixed[..., None]
        solution, _ = torch.linalg.solve_ex(normal @ free + damping**2 * eye, residual)
        trial = fixed + (free @ solution).squeeze(-1)
        bounded = trial.clamp(lower, upper)
        active = active | (trial != bounded)
        fixed = bounded.masked_fill(~active, 0.0)
    return bounded


class ProjectedArm(FoldArm):
    anchor = None

    def solver_bounds(self, reference):
        return self.bounds(reference)

    def inverse(self, reference, target, *, iterations=10, damping=0.036):
        if self.anchor is None:
            return self.solve(reference, target, iterations, damping)
        parts = []
        anchor = self.anchor
        for start in range(0, reference.size(1), 7):
            q = reference[:, start : start + 7].clone()
            q[:] = anchor[:, None]
            q[..., [7, 15]] = reference[:, start : start + 7, [7, 15]].clamp(0.0, 0.088)
            block = self.solve(q, target[:, start : start + 7], 8, 0.02)
            parts.append(block)
            anchor = block[:, -1]
        return torch.cat(parts, 1)

    def solve(self, reference, target, iterations, damping):
        if (
            reference.shape[-1] != 16
            or target.shape != (*reference.shape[:-1], 2, 3)
            or reference.dtype != target.dtype
            or reference.device != target.device
            or not torch.isfinite(reference).all()
            or not torch.isfinite(target).all()
            or iterations < 1
            or not math.isfinite(damping)
            or damping <= 0
        ):
            raise ValueError("invalid constrained IK request")
        lo, hi = self.solver_bounds(reference)
        q = reference.clamp(lo, hi)

        def joint(x):
            return x.unflatten(-1, (2, 8))[..., :7]

        best = q.unflatten(-1, (2, 8))
        min_error = torch.full_like(target[..., :1], torch.inf)
        for i in range(iterations + 1):
            tip, _, origins, axes = self._chain(q)
            error = target - tip
            dist = error.square().sum(-1, keepdim=True)
            best = torch.where(dist < min_error, q.unflatten(-1, (2, 8)), best)
            min_error = torch.minimum(dist, min_error)
            if i == iterations:
                break
            jt = torch.linalg.cross(torch.stack(axes, -2), tip[..., None, :] - torch.stack(origins, -2))
            delta = constrained_step(
                jt, error, joint(lo - q).clamp_min(-0.25), joint(hi - q).clamp_max(0.25), damping
            )
            q = (q + torch.nn.functional.pad(delta, (0, 1)).flatten(-2)).clamp(lo, hi)
        if not torch.isfinite(best).all():
            raise ValueError("nonfinite IK")
        return best.flatten(-2)


class Reach:
    """Independently test the constrained IK with the same observed target."""

    def __init__(self, kind, sensor="wrist", freeze=False):
        from .fold_servo import Assist, Clocked

        self.sensor = sensor
        self.control = {"servo": Assist, "clock": Clocked}[kind](sensor=sensor, freeze=freeze)
        self.control.arm = ProjectedArm()

    def __call__(self, q, image, sample, stride):
        self.control.arm.anchor = q
        return self.control(q, image, sample, stride)


def anticipate_close(sample, stride):
    """Read a stable future close in this prediction, without executing its tail.

    Only the six-width summary presented to the contact-intent rule changes.
    Keep the approach, opening evidence and measured state independent of it.
    """
    if stride < 10 or sample.ndim != 3 or sample.size(2) != 16 or sample.size(1) < stride + 6:
        raise ValueError("missing gripper forecast")
    if not torch.isfinite(sample).all():
        raise ValueError("nonfinite proposal")
    widths = sample[..., [7, 15]].clamp(0.0, 0.088)
    ahead = widths[:, stride:].unfold(1, 6, 1).mean(-1).amin(1)
    now = widths[:, stride - 6 : stride].mean(1)
    # Do not suppress a late opening signal: require an earlier, independent opening.
    opened = widths[:, : stride - 6].amax(1) > 0.012
    event = opened & (now >= 0.009) & (ahead < 0.009)
    out = sample.clone()
    out[:, stride - 6 : stride, [7, 15]] = torch.where(
        event[:, None], ahead[:, None], sample[:, stride - 6 : stride, [7, 15]]
    )
    return out, event


def lift_target(target, carrying):
    """Limit lift near the shoulder without changing the planar goal.

    Conservative linear inner workspace approximation in metres. The outer
    reach limit remains the original one. This is an explicit path change.
    """
    x, y, z = target.unbind(-1)
    cap = 0.073 + 0.82 * (y + 0.24).clamp_min(0.0)
    return torch.stack([x, y, torch.where(carrying[:, None, None], torch.minimum(z, cap), z)], -1)


class LiftArm(ProjectedArm):
    def inverse(self, reference, target, **kwargs):
        self.initial_target = target
        self.target = lift_target(target, self.carrying)
        return super().inverse(reference, self.target, **kwargs)


class ShoulderArm(LiftArm):
    def solver_bounds(self, reference):
        # For the V1 z-x-z shoulder, axes 1 and 3 align when the second
        # coordinate reaches +/- pi/2. Leave 18 degrees on this branch.
        lo, hi = super().solver_bounds(reference)
        lo[1], hi[9] = -0.4 * math.pi, 0.4 * math.pi
        return lo, hi


class AdaptedReach(Reach):
    """Ablate prediction timing and workspace changes separately."""

    def __init__(self, kind, version, freeze=False):
        super().__init__(kind, freeze=freeze)
        self.timing = version in ("forecast", "combined") or (version == "branch" and kind == "servo")
        self.lift = version in ("envelope", "combined", "branch")
        if not (self.timing or self.lift) or self.timing and kind != "servo":
            raise ValueError("timing needs a model prediction")
        if self.lift:
            self.control.arm = ShoulderArm() if version == "branch" else LiftArm()
        self.kind = kind

    def __call__(self, q, image, sample, stride):
        if self.timing:
            sample, event = anticipate_close(sample, stride)
        arm = self.control.arm
        if self.lift:
            # Freeze *before* Assist updates its internal intent for this block.
            if self.kind == "servo":
                arm.carrying = (
                    self.control.grasp.all(-1)
                    if self.control.seek is not None
                    else torch.zeros(len(q), dtype=torch.bool, device=q.device)
                )
                done = getattr(self.control, "placed", torch.zeros_like(arm.carrying))
            else:
                arm.carrying = torch.full((len(q),), self.control.frame >= 125, device=q.device)
                done = self.control.frame >= 300
        result, aux = super().__call__(q, image, sample, stride)
        if self.timing:
            aux["anticipated_close"] = event
        if self.lift:
            if self.kind == "servo":
                use = arm.carrying & ~done
            else:
                use = arm.carrying & self.control.usable & (not done)
            # Preserve original error as a separate measurement. Inactive
            # requests keep their exact original mask and definition.
            aux["ik_original_error"] = aux["ik_error"]
            adjustment = (arm.target - arm.initial_target).norm(dim=-1).amax(1)
            aux["height_adjustment"] = adjustment * use[:, None]
            error = (arm.forward(result)[0] - arm.target).norm(dim=-1).amax(1)
            aux["ik_error"] = torch.where(use[:, None], error, aux["ik_error"])
        return result, aux
