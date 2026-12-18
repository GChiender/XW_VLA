"""Upper bound for changing only the location of a first point attachment.

Evaluate the *observed* trajectory up to the first opportunity. Never count
another hand becoming eligible later as a closed-loop counterfactual result.
"""

import argparse
from pathlib import Path
import json

import numpy as np

from evidence.fold_quality import load
from pi1.cloth4090 import CAPTURE


def plane(mesh):
    a = mesh[..., 0, 0, :]
    x = mesh[..., 0, -1, :] - a
    y = mesh[..., -1, 0, :] - a
    w, h = mesh.shape[-3:-1]
    if min(w, h) < 2 or not np.isfinite(mesh).all():
        raise ValueError("invalid mesh")
    xs = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    ys = np.linspace(0, 1, w, dtype=np.float32)[:, None, None]
    expected = a[..., None, None, :] + x[..., None, None, :] * xs + y[..., None, None, :] * ys
    if (
        np.max(np.abs(mesh[..., 2])) > 1e-6
        or np.max(np.abs(mesh - expected)) > 1e-6
        or np.max(np.abs(np.sum(x * y, -1))) > 1e-6
        or min(np.linalg.norm(x, axis=-1).min(), np.linalg.norm(y, axis=-1).min()) < 0.001
    ):
        raise ValueError("requires undeformed flat rectangular geometry")
    return a, x, y


def closest(tips, a, x, y):
    offset = tips - a[..., None, :]

    def along(axis):
        d = axis[..., None, :]
        return np.clip((d * offset).sum(-1, keepdims=True) / (d * d).sum(-1, keepdims=True), 0, 1) * d

    def norm(v):
        return np.linalg.norm(v, axis=-1)

    near = offset - along(x)
    return dict(
        sheet=norm(near - along(y)),
        near=norm(near),
        assigned=norm(offset - np.stack([np.zeros_like(x), x], axis=-2)),
    )


def distances(tips, mesh):
    return closest(tips, *plane(mesh))


def inspect(t):
    if np.any(t["held"]):
        raise ValueError("the flat trajectory already attaches")
    # On a step the solver tests new jaws against the previous cloth.
    # Initial state at t=0 can itself attach. t=25 shift occurs after the step.
    a, x, y = plane(t["mesh"])
    previous = [np.concatenate([z[:, :1], z[:, :-1]], axis=1).astype(np.float64) for z in (a, x, y)]
    d = closest(t["jaw"].astype(np.float64), *previous)
    pre = closest(t["tip"].astype(np.float64), *previous)["sheet"]
    closed = t["closed"]
    rising = np.zeros_like(closed)
    rising[:, 1:] = closed[:, 1:] & ~closed[:, :-1]
    eligible = rising.copy()
    eligible[:, 0] = closed[:, 0]
    rows = []
    for i in range(len(closed)):

        def minimum(values, mask):
            m = values[i].copy()
            m[~mask[i]] = np.inf
            return m.min(0)

        close = minimum(d["sheet"], rising)
        start = minimum(d["sheet"], eligible)
        events = []
        for arm in (0, 1):
            reclose = np.flatnonzero(rising[i, :, arm])
            events.append(
                [
                    dict(
                        step=int(k),
                        sheet_mm=float(d["sheet"][i, k, arm] * 1000),
                        near_mm=float(d["near"][i, k, arm] * 1000),
                        designated_mm=float(d["assigned"][i, k, arm] * 1000),
                        before_projection_mm=float(pre[i, k, arm] * 1000),
                    )
                    for k in reclose
                ]
            )
        rows.append(
            dict(
                edges=[[e["step"] for e in v] for v in events],
                events=events,
                ever_9mm=(d["sheet"][i].min(0) <= CAPTURE).tolist(),
                closing_9mm=(close <= CAPTURE).tolist(),
                eligible_9mm=(start <= CAPTURE).tolist(),
                eligible_20mm=(start <= 0.020).tolist(),
                eligible_40mm=(start <= 0.040).tolist(),
                nominal_9mm=(minimum(pre, eligible) <= CAPTURE).tolist(),
                near_9mm=(minimum(d["near"], eligible) <= CAPTURE).tolist(),
                designated_9mm=(minimum(d["assigned"], eligible) <= CAPTURE).tolist(),
            )
        )
    return rows


def reduce_rows(rows):
    results = dict(n=len(rows))
    for k in (
        "ever_9mm",
        "closing_9mm",
        "eligible_9mm",
        "eligible_20mm",
        "eligible_40mm",
        "nominal_9mm",
        "near_9mm",
        "designated_9mm",
    ):
        v = np.array([r[k] for r in rows])
        results[k] = dict(
            left=int(v[:, 0].sum()),
            right=int(v[:, 1].sum()),
            any=int(v.any(-1).sum()),
            both=int(v.all(-1).sum()),
        )
    events = [e for r in rows for hand in r["events"] for e in hand]
    results["closure_count"] = len(events)
    for k in ("sheet_mm", "near_mm", "designated_mm"):
        values = [e[k] for e in events]
        results[k] = (
            dict(min=min(values), median=float(np.median(values)), max=max(values)) if values else None
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = {}
    for key in ("large", "vary"):
        rows = []
        proof = {}
        for g, shift in (("C", 30), ("D", -30)):
            case = f"{key}.pi05.base.live.live.{shift if key == 'vary' else 0}"
            t, r = load(args.root / g / case)
            if r["config"]["kind"] != "pi05" or r["config"]["batch"] != 16:
                raise ValueError("wrong direct case")
            proof[g + "/" + case] = r["sha256"]
            res = inspect(t)
            for j, row in enumerate(res):
                row.update(group=g, index=j)
            rows += res
        summary = reduce_rows(rows)
        result[key] = dict(rows=rows, summary=summary, proof=proof)
        print(
            key,
            {
                k: summary[k]
                for k in (
                    "eligible_9mm",
                    "eligible_40mm",
                    "ever_9mm",
                    "near_9mm",
                    "closure_count",
                    "sheet_mm",
                )
            },
        )
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
