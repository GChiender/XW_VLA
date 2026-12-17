"""Replication of the two-step candidate under two existing simulation success criteria."""

import hashlib
import json

import torch

from pi1.cache_loop import ROOT
from pi1.evaluate import rollout
from pi1.recall_eval import read_model
from pi1.train import load
from pi1.view_eval import score, trial

REACH = tuple(range(7391001, 7391081, 10))
PACK = (8511001, 8511011)


class Budget:
    """Change only the integrator step count, leaving each caller's default policy intact."""

    def __init__(self, model, steps):
        if steps not in (2, 8):
            raise ValueError("only the original and candidate schedules are compared")
        self.model = model
        self.steps = steps
        self.cfg = model.cfg

    def eval(self):
        self.model.eval()
        return self

    def predict(self, obs, **kwargs):
        if "steps" in kwargs:
            raise ValueError("the integrator schedule is fixed")
        return self.model.predict(obs, steps=self.steps, **kwargs)


def compare(first, second):
    n = first["episodes"]
    if n != second["episodes"]:
        raise ValueError("unequal rollouts")
    a, b = set(first["failures"]), set(second["failures"])
    if (
        not (a | b).issubset(range(n))
        or len(a) != len(first["failures"])
        or len(b) != len(second["failures"])
    ):
        raise ValueError("invalid failure indices")
    return dict(
        fixed=sorted(a - b), lost=sorted(b - a), both_failed=sorted(a & b), both_succeeded=n - len(a | b)
    )


def run():
    path = ROOT / "runs/gqa/model.pt"
    mpath = ROOT / "runs/recall_wide/31_motion.pt"
    model, _ = load(path)
    memory, _ = read_model(mpath)
    result = dict(
        torch=str(torch.__version__),
        policy_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
        memory_hash=hashlib.sha256(mpath.read_bytes()).hexdigest(),
        reach={},
        packing={},
    )
    for seed in REACH:
        rows = {}
        for steps in (8, 2):
            torch.manual_seed(seed)
            rows[steps], _ = rollout(Budget(model, steps), 256, 0.5, include_outcomes=True)
        rows["paired"] = compare(rows[8], rows[2])
        result["reach"][seed] = rows
    for seed in PACK:
        result["packing"][seed] = {}
        for case in ("ordinary", "slip", "miss_return"):
            group = {}
            baseline = None
            for steps in (8, 2):
                r = trial(
                    memory,
                    Budget(model, steps),
                    pairs=256,
                    seed=seed,
                    scenario=case,
                    condition="front_hidden" if case == "slip" else "clear",
                    fusion="fuse",
                )
                if baseline is None:
                    baseline = r[-1]["success"]
                group[steps] = score(r, baseline)
            group["paired"] = compare(group[8], group[2])
            result["packing"][seed][case] = group
    return result


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
