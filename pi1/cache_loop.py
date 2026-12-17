"""Closed-loop prefix delay interventions on the small CPU policy, not the public OpenArm model."""

from collections import deque
from hashlib import sha256
import json
from pathlib import Path

import torch

from .evaluate import rollout
from .train import load

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (261217, 4107293, 18351779)
SCHEDULES = {
    "current": (8, 0, False),
    "steps4": (4, 0, False),
    "steps2": (2, 0, False),
    "steps1": (1, 0, False),
    "lag1": (8, 1, False),
    "lag1_reset": (8, 1, True),
    "lag8": (8, 8, False),
    "lag8_reset": (8, 8, True),
}


class Delay:
    def __init__(self, lag, reset):
        if lag < 0:
            raise ValueError("negative delay")
        self.ring = deque(maxlen=lag)
        self.reset = reset
        self.age = None

    def choose(self, cache, changed):
        lag = self.ring.maxlen
        if not lag:
            return cache
        if self.age is None:
            self.age = torch.zeros_like(changed, dtype=torch.long)
        if self.reset:
            self.age[changed] = 0
        result = cache
        if len(self.ring) == lag:
            valid = (self.age >= lag)[:, None, None, None]
            result = [
                (torch.where(valid, pk, k), torch.where(valid, pv, v))
                for (pk, pv), (k, v) in zip(self.ring[0], cache, strict=True)
            ]
        self.ring.append(cache)
        self.age += 1
        return result


class Scheduled:
    """Only the generator sees delayed K/V. The original high-level decisions run unchanged."""

    def __init__(self, model, steps, lag, reset):
        self.model = model
        self.steps = steps
        self.delay = Delay(lag, reset)
        self.evaluations = 0

    def predict(self, obs, *, refresh, **kw):
        source = selected = None

        def replace_cache(generator, args):
            nonlocal source, selected
            current = args[0]
            if source is None:
                source = current
                selected = self.delay.choose(source, refresh)
            elif source is not current:
                raise ValueError("policy updated the prefix inside an action chunk")
            self.evaluations += 1
            return selected, *args[1:]

        hook = self.model.generator.register_forward_pre_hook(replace_cache)
        try:
            return self.model.predict(obs, refresh=refresh, steps=self.steps, **kw)
        finally:
            hook.remove()


def run():
    path = ROOT / "runs/gqa/model.pt"
    model, _ = load(path)
    baseline = json.loads((path.parent / "evaluation.json").read_text())
    cases = {}
    for seed in SEEDS:
        cases[seed] = {}
        for key, config in SCHEDULES.items():
            torch.manual_seed(seed)
            instrumented = Scheduled(model, *config)
            summary, sample = rollout(instrumented, 256, 0.5, include_outcomes=True)
            if key == "current" and seed == SEEDS[0]:
                if {k: v for k, v in summary.items() if k != "failures"} != baseline[
                    "policy"
                ] or sample != baseline["example"]:
                    raise ValueError("baseline trajectory changed")
            if not 0 < instrumented.evaluations <= 32 * config[0]:
                raise ValueError("unexpected integration count")
            summary["expert_forwards"] = instrumented.evaluations
            cases[seed][key] = summary
    return dict(
        torch=str(torch.__version__),
        policy_hash=sha256(path.read_bytes()).hexdigest(),
        schedules=SCHEDULES,
        q=0.5,
        clock_hz=8,
        max_ticks=32,
        cases=cases,
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
