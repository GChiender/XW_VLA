"""Recompute the CPU reports and compare exact bytes without overwriting any result."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SHIFT = "pi1.evaluate_packing --seed 8194911 --shift 3.5 --methods binary raw_return return combined"
REPLICA = (
    "pi1.evaluate_packing --seed 7020319 --methods binary combined "
    "--scenarios ordinary slip duplicate miss_return quota --memory runs/recall_wide/{}_motion.pt"
)
RUNS = {
    "runs/quantity/development.json": "pi1.evaluate_packing",
    "runs/quantity/holdout.json": "pi1.evaluate_packing --seed 7020319",
    "runs/quantity/shift.json": SHIFT,
    "runs/quantity/aligned.json": SHIFT + " --align",
    "runs/visibility/feedback.json": "pi1.visibility_eval feedback",
    "runs/edge/holdout.json": "pi1.evaluate_packing --methods detour peak --seed 2113109",
    "runs/quantity/seed47.json": REPLICA.format(47),
    "runs/quantity/seed79.json": REPLICA.format(79),
    "runs/visibility/matrix.json": "pi1.visibility_eval matrix",
    "runs/quantity/probes.json": "pi1.packing_probes",
    "runs/edge/boundary.json": "pi1.edge_eval",
    "runs/edge/independent.json": "pi1.edge_eval --seed 9938819 --samples 65536",
    "runs/recall_wide/loop.json": "pi1.recall_loop",
    "QUANTITY_DEMO.html": "pi1.packing_demo",
}


def check(path):
    env = dict(os.environ, OMP_NUM_THREADS="2")
    env.pop("PYTHONPATH", None)
    cmd = [sys.executable, "-B", "-m", *RUNS[path].split()]
    with TemporaryDirectory() as temp:
        page = Path(temp) / "demo.html"
        if path.endswith(".html"):
            cmd.extend(["--out", str(page)])
        output = subprocess.check_output(cmd, cwd=ROOT, env=env)
        actual = page.read_bytes() if path.endswith(".html") else output
    same = actual == (ROOT / path).read_bytes()
    print("OK" if same else "MISMATCH", path, sha256(actual).hexdigest(), flush=True)
    return same


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--only", nargs="+", choices=list(RUNS))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("expected a positive worker count")
    with ThreadPoolExecutor(max_workers=args.jobs) as workers:
        results = list(workers.map(check, args.only or RUNS))
    print(f"{sum(results)}/{len(results)} byte-identical")
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
