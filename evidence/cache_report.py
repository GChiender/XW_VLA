"""Validate the complete 80-row cache experiment against the separate seven-way policy replay."""

import argparse
import json
import math
from pathlib import Path
import re
from statistics import fmean

from evidence.cache_probe import EPS, LABELS, SHORT, SECOND_NOISE, selected_pairs
from evidence.openarm_smol import NOISE_SEED, merge, write_report
from evidence.view_stats import DRAWS, SEED, paired

MODES = (*LABELS, *(f"steps_{n}" for n in SHORT))


def collect(parts):
    if not parts:
        raise ValueError("no cache experiments")
    protocol = parts[0]["protocol"]
    if protocol.get("layers") != 16 or any(not p["rows"] or p["protocol"] != protocol for p in parts):
        raise ValueError("inconsistent cache experiments")
    rows = sorted([r for p in parts for r in p["rows"]], key=lambda r: (r["episode"], r["offset"]))
    expected = [(ep, o, i) for ep, o, i, _ in selected_pairs(10, 50)]
    if [(r["episode"], r["offset"], r["index"]) for r in rows] != expected:
        raise ValueError("incomplete or repeated cache probes")
    for row in rows:
        if (
            row["shape"] != [5, 241, 64]
            or row["valid_tokens"] != 212
            or row["dtype"] != "torch.float32"
            or row["kv_bytes"] != math.prod(row["shape"]) * 2 * protocol["layers"] * 4
            or not 0 <= row["max_error"] <= EPS
            or not re.fullmatch("[0-9a-f]{64}", row["official_sha256"])
            or len(row["steps"]) != 10
            or any(abs(v - (10 - i) / 10) > 1e-6 or not math.isfinite(v) for i, v in enumerate(row["steps"]))
        ):
            raise ValueError("unexpected cache shape, mask, integration or reconstruction")
        if set(row["scores"]) != set(MODES):
            raise ValueError("missing interventions")
        for mode, values in row["scores"].items():
            if (
                set(values) != {"error", "change", "chunk_change"}
                or not all(math.isfinite(v) and v >= 0 for v in values.values())
                or mode == "fresh"
                and (values["change"] or values["chunk_change"])
            ):
                raise ValueError("invalid cache intervention score")
    return protocol, rows


def report(parts, smol):
    protocol, rows = collect(parts)
    source = smol["protocol"]
    if (
        merge([smol]) != smol
        or any(protocol[k] != source[k] for k in ("revisions", "step", "lerobot", "torch", "transformers"))
        or protocol["noise"] != [NOISE_SEED, SECOND_NOISE]
        or source["action_span"] != protocol["scale"]
        or protocol["rgb_sha256"] != source["extra_recording"]["rgb_sha256"]
    ):
        raise ValueError("the two experiments are not comparable")
    difference = []
    for r in rows:
        e = smol["episodes"][r["episode"] - 10]
        target = e["errors"]["normal"]["per_query"][e["frames"].index(r["offset"])]
        difference.append(abs(target - r["scores"]["fresh"]["error"]))
    if max(difference) > EPS:
        raise ValueError("different current-frame control in the separate policy experiment")

    def summary(group):
        return {
            mode: {
                key: fmean(r["scores"][mode][key] for r in group)
                for key in ("error", "change", "chunk_change")
            }
            for mode in MODES
        }

    # Each demonstration has two rows at the same offsets. Resample their paired mean as one unit.
    means = [summary(rows[i : i + 2]) for i in range(0, len(rows), 2)]
    baseline = [e["fresh"]["error"] for e in means]
    contrasts = {m: paired(baseline, [e[m]["error"] for e in means]) for m in MODES if m != "fresh"}
    return dict(
        protocol=protocol,
        rows=rows,
        max_reconstruction_error=max(r["max_error"] for r in rows),
        max_policy_score_difference=max(difference),
        mean=summary(rows),
        by_time={str(t // 30): summary([r for r in rows if r["offset"] == t]) for t in (90, 150)},
        first_20=summary(rows[:40]),
        last_20=summary(rows[40:]),
        paired=contrasts,
        seed=SEED,
        draws=DRAWS,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parts", nargs="+", type=Path, required=True)
    p.add_argument("--smol", type=Path, default=Path("runs/multiview/smol.json"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = report([json.loads(x.read_text()) for x in args.parts], json.loads(args.smol.read_text()))
    write_report(args.out, result)


if __name__ == "__main__":
    main()
