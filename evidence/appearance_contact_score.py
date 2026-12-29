"""Independent timing, paired changes, aperture strata and control history for PA4."""

from pathlib import Path
from hashlib import sha256
import argparse
import json

import numpy as np

from evidence.appearance_contact import LABELS, LAYER_SHA, inputs
from evidence.appearance_checks import measure
from evidence.appearance_offline import common_timing, matched, score, write_json
from evidence.fold_audit import check
from evidence.fold_regions import prior
from evidence.wrist_score import crossing


def strata(a, labels):
    totals = {}
    for j, key in enumerate(["left_close", "right_close"]):
        before = a["state"][j + 2 :: 4, 7 + 8 * j]
        episodes = a["ids"][j + 2 :: 4, 0]
        _, hit = measure(a)[key]
        groups = {}
        for sub, keep in [("below12", before < 0.012), ("open12", before >= 0.012)]:
            groups[sub] = dict(
                episodes=episodes[keep].tolist(),
                draws=int(4 * keep.sum()),
                counts={
                    mode: int(h[keep].sum()) for mode, h in zip(labels, hit.transpose(2, 0, 1), strict=True)
                },
            )
        totals[key] = groups
    return totals


def differences(a):
    pairs = [
        ("neither", "outline"),
        ("neither", "shade"),
        ("outline", "full"),
        ("shade", "full"),
        ("neither", "full"),
        ("base320", "base640"),
        ("full320", "full"),
        ("full320", "down_full"),
        ("down_full", "full"),
        ("full320", "repeat_full"),
        ("recorded320", "repeat_recorded"),
        ("recorded320", "recorded640"),
        ("full", "restore_target"),
        ("full", "restore_other"),
        ("recorded640", "replace_target"),
        ("full", "mean640"),
    ]
    out = {}
    for key, (_, valid) in measure(a).items():
        diff = {}
        for from_label, to_label in pairs:
            off, on = valid[:, :, LABELS.index(from_label)], valid[:, :, LABELS.index(to_label)]
            change = on.sum(1) - off.sum(1)
            diff[from_label + "_to_" + to_label] = dict(
                **matched(off, on), episodes_up=int((change > 0).sum()), episodes_down=int((change < 0).sum())
            )
        out[key] = diff
    return out


def verify_archive(a, r, folder, name, meta, prev):
    from evidence.appearance_integrity import distinct_views

    distinct_views(a["views"])
    check(
        r["modes"] == LABELS
        and r["layer"] == LAYER_SHA
        and r["calibration"] == sha256((folder / "mount.json").read_bytes()).hexdigest(),
        "wrong view",
    )
    idx = slice(0, 40) if name == "dev" else slice(40, 168)
    for k, v in meta.items():
        check(np.array_equal(v[idx], a[k]), "changed " + k)
    n = len(a["ids"])
    check(
        a["prediction"].shape == (n, 4, 16, 50, 16)
        and np.isfinite(a["prediction"]).all()
        and a["views"].shape == (n, 16, 2)
        and a["tokens"].shape == (n, 200)
        and len(r["batch_ms"]) == 4 * n
        and r["n"] == 64 * n,
        "missing predictions",
    )
    for j, (_, event, _, lead, _) in enumerate(a["ids"]):
        hand = int(event == 2)
        check(
            crossing(a["target"][j, :, 7 + hand * 8], event == 0) == (13 if lead == 13 else 0),
            "misaligned prediction",
        )
        h = a["views"][j]
        check(
            h[5, 1 - hand] == h[3, 1 - hand]
            and h[6, hand] == h[3, hand]
            and h[7, 1 - hand] == h[4, 1 - hand],
            "wrong hand",
        )
        if name == "dev":
            for k, axis in (("views", 0), ("prediction", 1)):
                check(
                    np.array_equal(
                        np.take(a[k][j], [4, 12, 13, 14], axis), np.take(prev[k][j], [9, 8, 0, 6], axis)
                    ),
                    "PA2 anchor",
                )


def offline(root, folder):
    meta, _, (cfg, prev) = inputs(root, folder)
    out = dict(model=cfg["model"], anchors=640, groups={})
    for name in ("dev", "fresh"):
        r, a = prior(folder / "contact" / name)
        check(r["model"] == cfg["model"], "changed policy")
        verify_archive(a, r, folder, name, meta, prev)
        ids = a["ids"][::4]
        groups = {"all": np.ones(len(ids), bool), "left_first": ids[:, 4] < 0, "right_first": ids[:, 4] > 0}
        if name == "fresh":
            groups["long_window"] = ~np.isin(ids[:, 0], [76, 89, 96])
        out["groups"][name] = dict(
            n=r["n"],
            sha256=r["sha256"],
            times=common_timing(a["clock"]),
            peak_bytes=r["peak_bytes"],
            model_s=sum(r["batch_ms"]) * 0.001,
            split=strata(a, LABELS),
            differences=differences(a),
            **{key: score(a, LABELS, mask, 4) for key, mask in groups.items() if mask.any()},
        )
    for name in ("original", "extra"):
        r, a = prior(folder / "camera" / name)
        out["groups"][name] = dict(split=strata(a, r["modes"]))
    return out


def tokens(root, folder):
    from evidence.appearance_tokens import reconstruct
    from evidence.fold_quality import load
    from evidence.fold_data import TASK, source
    from lerobot.policies.pi05.modeling_pi05 import PI05Config
    from lerobot.policies.factory import make_pre_post_processors

    path = source(root, "policy")
    cfg = PI05Config.from_pretrained(path, local_files_only=True)
    cfg.device = "cpu"
    processor, _ = make_pre_post_processors(
        cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": "cpu"}}
    )
    ledger = {}
    for name in ("dev", "fresh"):
        _, a = prior(folder / "contact" / name)
        ledger[name] = reconstruct(processor, a["state"], a["tokens"], TASK)
    for name in json.loads((folder / "native.json").read_text())["checks"]:
        t, r = load(folder / name)
        if r["config"]["kind"] == "clock":
            check(t["tokens"].size == 0, "unexpected language")
        else:
            ledger[name] = reconstruct(processor, t["state"][:, :650:25], t["tokens"], TASK)
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tokens", action="store_true")
    args = parser.parse_args()
    output = "native-tokens.json" if args.tokens else "contact-summary.json"
    result = (tokens if args.tokens else offline)(args.root, args.folder)
    write_json(args.folder / output, result)
