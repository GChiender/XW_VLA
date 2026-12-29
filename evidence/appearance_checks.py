"""Independent observations and event checks for the wrist evaluation."""

import numpy as np

from evidence.fold_audit import check
from pi1.fold_env import _digests


def verify_view(image, first, observed, provided, mode):
    check(np.array_equal(_digests(image), observed), "wrong image")

    check(mode in ("live", "blank", "swap", "black", "frozen"), "unknown intervention")
    expected = image
    if mode == "swap":
        expected = image[:, ::-1]
    if mode == "black":
        expected = np.zeros_like(image)
    if mode == "frozen":
        expected = first
    check(np.array_equal(_digests(expected), provided), "wrong provided view")


def distinct(groups):
    check(len(groups) > 0, "no groups")
    check(len({g["seed"] for g in groups}) == len(groups), "reused scene")
    noise = {g["noise"] + 1000 * i + k for g in groups for i in range(16) for k in range(26)}
    check(len(noise) == len(groups) * 16 * 26, "reused noise")


def measure(a):
    from evidence.wrist_score import crossing, on_time

    event, lead = a["ids"][:, 1], a["ids"][:, 3]
    out = {}
    for code, time, key in [
        (0, 13, "left_open"),
        (0, 32, "early_open"),
        (1, 13, "left_close"),
        (2, 13, "right_close"),
    ]:
        keep = (event == code) & (lead == time)
        if not keep.any():
            continue
        ix = 15 if code == 2 else 7
        first = crossing(a["prediction"][keep, ..., ix], code == 0)
        valid = on_time(first, 13) if time == 13 else (first > 0) & (first <= 25)
        out[key] = (first, valid)
    return out


def first_cycle(closed):
    def first(x):
        hit = np.flatnonzero(x)
        return int(hit[0]) if len(hit) else None

    return first(~closed), first(np.r_[False, ~closed[:-1] & closed[1:]])


def task_prefix(tokens, blank=False):
    # Prefix only. The suffix contains state-dependent numbers and is checked by appearance_tokens.
    expected = (
        [2, 7071, 235292, 1688, 3040, 235292, 235248]
        if blank
        else [2, 7071, 235292, 45912, 573, 8123, 34393, 235269, 3040, 235292, 235248]
    )
    return np.all(tokens[..., : len(expected)] == expected)
