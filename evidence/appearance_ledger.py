"""Independent numeric checks on inference copies and handover traces."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def identical(a, b):
    if a.keys() != b.keys():
        raise ValueError("array fields")
    for k, x in a.items():
        if x.shape != b[k].shape or x.dtype != b[k].dtype or x.tobytes() != b[k].tobytes():
            raise ValueError("array mismatch " + k)


def timeline(held, at):
    states = [int(left) + 2 * int(right) for left, right in held]
    before = states[: at + 1]
    after = states[at + 1 :]
    occupied = [j for j, v in enumerate(states) if v]
    pair = next((j for j in range(at, len(states)) if states[j] == 3), None)
    free = (
        next((j for j in range(pair + 1, len(states)) if not states[j]), None) if pair is not None else None
    )
    end = occupied[-1] + 1 if 3 in states and states[-1] == 0 else None
    duration = 0
    if states[at] == 3:
        for v in after:
            if v != 3:
                break
            duration += 1
    return dict(
        initial=["free", "left", "right", "both"][states[at]],
        first_new_pair=None if 3 in before else pair,
        first_free=free,
        released_at_end=end,
        repin=free is not None and any(states[free + 1 :]),
        held_both_steps=after.count(3),
        retention=duration,
    )


def copies(folder):
    from evidence.fold_regions import prior
    from evidence.fold_audit import check

    out = {}
    for phase in ("regions", "camera", "contact"):
        for group in ("dev", "fresh") if phase == "contact" else ("original", "extra"):
            key = f"{phase}/{group}"
            ref, a = prior(folder / key)
            repeat, b = prior(folder / "replica" / key)
            for k in ("modes", "model", "n", "digests", "layer", "calibration"):
                check(ref.get(k) == repeat.get(k), "repeat metadata " + k)
            identical(a, b)
            n = int(np.prod(a["prediction"].shape[:3]))
            check(ref["n"] == n, "wrong chunk count")
            out[key] = dict(
                n=n,
                arrays=len(a),
                sha256=ref["sha256"],
                copy=repeat["sha256"],
                prediction=sha256(a["prediction"].tobytes()).hexdigest(),
            )
    total = sum(v["n"] for v in out.values())
    check(total == 32512, "incomplete replication")
    return dict(chunks=total, results=out)


def prompts(root, folder):
    from evidence.appearance_tokens import reconstruct
    from evidence.fold_quality import load
    from evidence.fold_data import source
    from evidence.fold_audit import check
    from lerobot.policies.pi05.modeling_pi05 import PI05Config
    from lerobot.policies.factory import make_pre_post_processors

    path = source(root, "policy")
    cfg = PI05Config.from_pretrained(path, local_files_only=True)
    cfg.device = "cpu"
    proc, _ = make_pre_post_processors(
        cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": "cpu"}}
    )
    report = json.loads((folder / "handover.json").read_text())
    result = {}
    for key, proof in report["checks"].items():
        t, r = load(folder / key)
        check(r["sha256"] == proof["sha256"], "altered input")
        c = r["config"]
        if c["mode"] == "hold":
            check("tokens" not in t and not t["sample"].size, "hold without policy")
            continue
        q = t["state"][:, c["at"] : 650 : 25]
        task = "" if key.endswith(".blank") else "Fold the yellow towel"
        check(c["task"] == task, "task text")
        result[key] = reconstruct(proc, q, t["tokens"], task)
    return result


def by_entry(rows):
    entries = [r["initial"] for r in rows]
    both = entries.count("both")
    counts = dict(
        n=len(rows), both_at=both, carried=[both + entries.count(side) for side in ("left", "right")]
    )
    for x in (
        "screen",
        "strict",
        "released",
        "open_end",
        "new_pair",
        "before_right_loss",
        "regained",
        "left_open",
        "left_pin",
        "first_free",
        "free_by_two",
        "release_two_open",
    ):
        counts[x] = sum(r[x] is not None if x == "first_free" else bool(r[x]) for r in rows)
    for x in ("retention", "held_both_steps", "gap_start", "gap_end", "gap_reduction"):
        counts[x + "_median"] = float(np.median([r[x] for r in rows]))
    return counts


def row_audit(t, i, entry, at, hold):
    from evidence.fold_audit import check

    h = t["held"][i, :651]
    ledger = timeline(h, at)
    d = entry["delta"]
    closed = t["closed"][i, :651]
    for label, actual in (
        ("carried", h[at]),
        ("closed_start", closed[at]),
        ("end_held", h[-1]),
        ("end_closed", closed[-1]),
    ):
        check(d[label] == actual.tolist(), "incorrect grasp state " + label)
    check(entry["both_before"] == bool(h[: at + 1].all(axis=1).any()), "inherited pair")
    check(
        ledger["first_new_pair"] == d["first_new_pair"] and ledger["first_free"] == d["first_free"],
        "handover event miscount",
    )
    check(
        ledger["held_both_steps"] == entry["simultaneous_after"]
        and ledger["repin"] == entry["repinned_after_release"],
        "grasp duration or regrasp",
    )
    check(ledger["released_at_end"] == entry["release_at"], "release timing")
    one = slice(at + 1, at + 3)
    for k, field in [("command", "first_2_command_mm"), ("state", "first_2_state_mm")]:
        check(np.array_equal(t[k][i, one][:, [7, 15]] * 1000, entry[field]), "mismatch " + field)
    if not hold:
        check(np.array_equal(entry["first_2_raw_mm"], entry["first_2_command_mm"]), "changed first commands")
    elif entry["first_2_raw_mm"] is not None:
        raise ValueError("hold supplied policy actions")
    loss = d["first_loss"][1]
    new = d["first_new_pair"]
    before = ledger["initial"] == "right" and new is not None and (loss is None or new < loss)
    for name, field, level in [
        ("opened", "closed", False),
        ("closed", "closed", True),
        ("new_pins", "held", True),
        ("first_loss", "held", False),
    ]:
        x = t[field][i, :651]
        for j in [0, 1]:
            positions = np.flatnonzero((x[at + 1 :, j] == level) & (x[at:-1, j] != level))
            check((at + 1 + positions[0] if len(positions) else None) == d[name][j], "edge error " + name)
    return dict(
        group=entry["group"],
        index=i,
        **ledger,
        screen=entry["screen"],
        strict=entry["strict"],
        released=entry["released"],
        open_end=entry["open_end"],
        new_pair=new is not None,
        before_right_loss=before,
        regained=ledger["repin"],
        left_open=d["opened"][0] is not None,
        left_pin=d["new_pins"][0] is not None,
        free_by_two=ledger["initial"] == "both" and not bool(h[at + 2].any()),
        release_two_open=ledger["initial"] == "both" and not bool(t["closed"][i, at + 2].any()),
        gap_start=entry["gap_at_mm"],
        gap_end=entry["pair_mm"],
        gap_reduction=entry["gap_at_mm"] - entry["pair_mm"],
    )


def handover(folder):
    from evidence.fold_quality import load
    from evidence.fold_audit import check

    result = json.loads((folder / "handover.json").read_text())
    # Check the entire input before the fixed O/P loops can truncate any group.
    check(result["rows"].keys() == result["summary"].keys() and len(result["rows"]) == 20, "case coverage")
    expected_ids = [(g, i) for g in ("O", "P") for i in range(16)]
    for key, rows in result["rows"].items():
        check([(r["group"], r["index"]) for r in rows] == expected_ids, "scene coverage " + key)
    data = {}
    for key, rows in result["rows"].items():
        layout, stage, mode = key.split(".")
        at = {"ready": 100, "right": 150, "carry": 150, "release": 275}[stage]
        audit = []
        for g in ("O", "P"):
            path = f"handover/{g}/{key}"
            t, r = load(folder / path)
            ref, clock = load(folder / f"native/{g}/{layout}.clock.240.live")
            check(
                clock["sha256"] == r["config"]["clock_sha256"]
                and result["checks"][path]["sha256"] == r["sha256"],
                "handover source",
            )
            for j in (0, 8):
                expected = ref["command"][:, : at + 1, j : j + 8]
                if stage == "right" and j == 0:
                    expected = np.repeat(ref["state"][:, :1, :8], at + 1, axis=1)
                check(np.array_equal(t["command"][:, : at + 1, j : j + 8], expected), "different geometry")
            if mode != "hold":
                np.testing.assert_array_equal(
                    t["command"][:, at + 1 : 651], t["sample"][:, :, :25].reshape(16, -1, 16)
                )
            for i in range(16):
                entry = rows[len(audit)]
                check((entry["group"], entry["index"], entry["at"]) == (g, i, at), "wrong group")
                audit.append(row_audit(t, i, entry, at, mode == "hold"))
        groups = defaultdict(list)
        for w in audit:
            groups[w["initial"]].append(w)
        summary = by_entry(audit)
        for field in (
            "screen",
            "strict",
            "released",
            "n",
            "open_end",
            "new_pair",
            "first_free",
            "both_at",
            "carried",
        ):
            check(summary[field] == result["summary"][key][field], "count mismatch " + field)
        data[key] = dict(all=summary, by_entry={k: by_entry(v) for k, v in groups.items()}, rows=audit)
    check(len(data) == 20 and sum(len(v["rows"]) for v in data.values()) == 640, "missing assisted cases")
    return data


if __name__ == "__main__":
    from evidence.appearance_offline import write_json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("part", choices=["tokens", "handover", "copies"])
    p.add_argument("--root", type=Path)
    a = p.parse_args()
    if a.part == "tokens":
        report = prompts(a.root, a.folder)
        print("rebuilt suffix inputs", sum(x["n"] for x in report.values()))
    elif a.part == "handover":
        report = handover(a.folder)
        print("recomputed on all", sum(len(v["rows"]) for v in report.values()), "assisted cases")
    else:
        report = copies(a.folder)
        print("repeated all", report["chunks"], "offline chunks")
    write_json(a.folder / ("ledger-" + a.part + ".json"), report)
