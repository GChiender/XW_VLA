"""Diagnose earlier failure rows. Compare single and majority gates on fresh pairs and closed loops."""

from hashlib import sha256
import json

import torch

from pi1.cache_loop import ROOT
from pi1.gate_vote import MajorityGate, vote_counts
from pi1.inventory import crossing, visible_side
from pi1.recall import centre_on_rim
from pi1.recall_data import Scene
from pi1.recall_eval import read_model
from pi1.train import load
from pi1.view_eval import trial, score
from pi1.view_rig import side_scene
from .step_budget import compare


WEIGHTS = [ROOT / f"runs/recall_wide/{s}_motion.pt" for s in (31, 47, 79)]
POLICY = ROOT / "runs/gqa/model.pt"
PAIRS = (1020307, 2907103, 5187019, 7096103)
DEVELOPMENT = (8511001, 8511011)
HOLDOUT = (7002107, 7002117, 7002127, 7002137)
CASES = (
    ("slip", "front_hidden"),
    ("miss_return", "clear"),
    ("ordinary", "clear"),
    ("slip", "hidden"),
    ("ordinary", "false_side"),
)


def load_members():
    return [read_model(path)[0] for path in WEIGHTS]


def paired_inputs(n, seed):
    # Same RNG and ordering as paired_cases. Avoid materializing the irrelevant tail.
    rng = torch.Generator().manual_seed(seed)
    base = Scene.sample(n, rng)
    first = torch.randint(2, (n,), generator=rng)
    scene = Scene(base.centre.repeat(2, 1), base.path.repeat(2, 1, 1), base.gain.repeat(2))
    return scene, torch.cat([first, 1 - first])


def inputs(scene, colour, name):
    # Normal moves are raw front RGB. Only the post-action sensor window is rim-aligned.
    tick = (2, 2) if name == "stationary" else (0, 0) if name == "blank" else (2, 3)
    if name in ("side", "outside", "stationary", "blank"):
        scene = side_scene(scene)
    frames, _ = scene.frames(
        colour,
        torch.tensor(tick).expand(len(colour), 2),
        reverse=name != "entry",
        outside=int(name == "outside"),
    )
    return frames if name in ("entry", "return") else centre_on_rim(frames)


@torch.no_grad()
def diagnose(models):
    rows = []
    for seed, i, name in ((8511001, 211, "side"), (8511011, 60, "side"), (8511011, 423, "return")):
        scene, colour = paired_inputs(256, seed)
        frames = inputs(scene, colour, name)
        c = int(colour[i])
        logits = torch.stack([m(frames)[0] for m in models])
        rows.append(
            dict(
                seed=seed,
                row=i,
                view=name,
                colour=c,
                geometry=visible_side(frames[i])[:, c].tolist(),
                labels=logits[:, i, c].argmax(-1).tolist(),
                softmax=logits[:, i, c].softmax(-1).tolist(),
                vote=int(vote_counts(logits)[i, c].argmax()),
            )
        )
    return rows


@torch.no_grad()
def measure(models, seed, *, pairs=4096, batch=512):
    scene, colour = paired_inputs(pairs, seed)
    results = {}
    for name, sign in (
        ("entry", 1),
        ("return", -1),
        ("front", -1),
        ("side", -1),
        ("outside", 0),
        ("stationary", 0),
        ("blank", 0),
    ):
        failures, splits, ties = [], [], []
        for start in range(0, len(colour), batch):
            sel = slice(start, start + batch)
            subset = Scene(scene.centre[sel], scene.path[sel], scene.gain[sel])
            frames = inputs(subset, colour[sel], name)
            logits = torch.stack([model(frames)[0] for model in models])
            vote = vote_counts(logits)
            labels = logits.argmax(-1)
            splits.append((labels != labels[:1]).any((0, 2)))
            ties.append((vote.sum(-1) == 0).any(1))
            left, right = frames.unbind(1)
            before, after = visible_side(left), visible_side(right)
            expected = sign * torch.nn.functional.one_hot(colour[sel], 2)
            errors = []
            for scores in (*logits, vote):
                # Route cached logits through the same per-camera geometry rule as the controller.
                delta, _ = crossing(lambda _, x=scores: (x, None), left, right, before, after)
                errors.append((delta != expected).any(1))
            failures.append(torch.stack(errors))
        errors = torch.cat(failures, 1)
        orig, voted = errors[0], errors[3]
        results[name] = dict(
            n=len(colour),
            errors=errors.sum(1).tolist(),
            split=int(torch.cat(splits).sum()),
            ties=int(torch.cat(ties).sum()),
            fixed=int((orig & ~voted).sum()),
            lost=int((~orig & voted).sum()),
            both_failed=int((orig & voted).sum()),
            losses=torch.where(~orig & voted)[0].tolist(),
        )
    return results


def closed(models, policy, seed, cases):
    results = {}
    for scenario, condition in cases:
        key = f"{scenario}/{condition}"
        pair = results[key] = {}
        baseline = None
        for name, gate in (("single", models[0]), ("vote", MajorityGate(models))):
            result = trial(
                gate,
                policy,
                pairs=256,
                seed=seed,
                scenario=scenario,
                condition=condition,
                fusion="fuse",
            )
            if baseline is None:
                baseline = result[-1]["success"]
            pair[name] = score(result, baseline)
        pair["paired"] = compare(pair["single"], pair["vote"])
    return results


def run():
    models = load_members()
    policy, _ = load(POLICY)
    return dict(
        torch=str(torch.__version__),
        sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in [*WEIGHTS, POLICY]},
        order=["31", "47", "79", "vote"],
        rows=diagnose(models),
        pairs={seed: measure(models, seed) for seed in PAIRS},
        development={seed: closed(models, policy, seed, CASES[:2]) for seed in DEVELOPMENT},
        holdout={seed: closed(models, policy, seed, CASES) for seed in HOLDOUT},
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
