"""Regenerate each prompt from the task and actual pre-action state, without image or GPU."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from evidence.fold_data import TASK, source
from evidence.fold_quality import load
from evidence.fold_regions import prior
from evidence.appearance_offline import write_json
from evidence.fold_audit import check


def reconstruct(processor, states, recorded, task):
    q = states.reshape(-1, 16)
    actual = recorded.reshape(-1, 200)
    check(len(q) == len(actual) > 0, "missing prompt")
    for i in range(0, len(q), 128):
        rows = q[i : i + 128]
        x = processor({"task": [task] * len(rows), "observation.state": torch.tensor(rows)})
        expected = x["observation.language.tokens"].cpu().numpy()
        check(np.array_equal(expected, actual[i : i + 128]), "wrong state or task in observation")
    return dict(n=len(q), sha256=sha256(actual.tobytes()).hexdigest(), blank=task == "")


def run(root, f, offline=False):
    from lerobot.policies.pi05.modeling_pi05 import PI05Config
    from lerobot.policies.factory import make_pre_post_processors

    path = source(root, "policy")
    cfg = PI05Config.from_pretrained(path, local_files_only=True)
    cfg.device = "cpu"
    proc, _ = make_pre_post_processors(
        cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": "cpu"}}
    )
    report = {}
    for phase in ("regions", "camera"):
        for group in ("original", "extra"):
            _, a = prior(f / phase / group)
            report[phase + "/" + group] = reconstruct(proc, a["state"], a["tokens"], TASK)
    if not offline:
        for name in json.loads((f / "loop-audit.json").read_text()):
            t, r = load(f / name)
            c = r["config"]
            if c["kind"] == "clock":
                check(t["tokens"].size == 0, "prompt in no-model control")
                continue
            expected = "" if c["mode"] == "blank" else TASK
            check(c["instruction"] == expected, "instruction")
            q = t["state"][:, : c["cycles"] * c["stride"] : c["stride"]]
            report[name] = reconstruct(proc, q, t["tokens"], expected)
    print("Rebuilt", sum(v["n"] for v in report.values()), "token sequences.")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    write_json(args.out, run(args.root, args.folder, args.offline))
