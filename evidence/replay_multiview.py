"""Recompute offline synthetic runs from frozen weights. Never overwrite recorded outputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    f"{suite}_{seed}.json": f"pi1.view_eval --suite {suite} --seed {seed}"
    for seed in (7020319, 17506123, 28139467)
    for suite in ("main", "faults")
}
CASES["retry_3347519.json"] = "pi1.view_eval --suite retry --seed 3347519"
for weight in (47, 79):
    CASES[f"repeat_17506123_w{weight}.json"] = (
        f"pi1.view_eval --suite repeat --seed 17506123 --memory runs/recall_wide/{weight}_motion.pt"
    )
for seed in (7020319, 38055721):
    CASES[f"timing_{seed}.json"] = f"pi1.deadline_eval --seed {seed}"
CASES["cache_loop.json"] = "pi1.cache_loop"
CASES["step_budget.json"] = "evidence.step_budget"
CASES["gates.json"] = "evidence.gate_eval"
CASES["MULTIVIEW_DEMO.html"] = "pi1.view_demo"


def check(name):
    env = dict(os.environ, OMP_NUM_THREADS="2", OMP_WAIT_POLICY="PASSIVE")
    env.pop("PYTHONPATH", None)
    cmd = [sys.executable, "-B", "-m", *CASES[name].split()]
    with tempfile.TemporaryDirectory() as folder:
        path = ROOT / "runs" / "multiview" / name
        if name.endswith(".html"):
            path = ROOT / name
            dest = Path(folder) / name
            cmd.extend(["--out", str(dest)])
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)
            output = dest.read_bytes()
        else:
            output = subprocess.check_output(cmd, cwd=ROOT, env=env)
    ok = path.read_bytes() == output
    print("OK" if ok else "MISMATCH", path.relative_to(ROOT), sha256(output).hexdigest(), flush=True)
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--only", choices=CASES, nargs="+")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("worker count must be positive")
    with ThreadPoolExecutor(args.jobs) as workers:
        results = list(workers.map(check, args.only or CASES))
    print(f"{sum(results)}/{len(results)} byte-identical")
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
