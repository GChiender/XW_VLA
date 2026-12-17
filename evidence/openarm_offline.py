"""Inspect existing passive OpenArm CAN JSON captures. No network, devices or ROS."""

import argparse
from bisect import bisect_right
from hashlib import sha256
import json
from math import ceil, floor, isfinite
from pathlib import Path

KEYS = tuple(f"can{bus}{motor}" for bus in (0, 1) for motor in range(1, 9))


def _times(raw):
    if not isinstance(raw, dict) or set(raw) != set(KEYS):
        raise ValueError("expected both recorded buses, each with motor IDs 1..8")
    times = {}
    for key in KEYS:
        rows = raw[key]
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{key}: empty or invalid channel")
        stamps = []
        for row in rows:
            if (
                not isinstance(row, list)
                or len(row) != 7
                or type(row[0]) not in (float, int)
                or not isfinite(row[0])
                or row[0] < 0
                or (stamps and row[0] < stamps[-1])
                or any(
                    type(v) is not int or not 0 <= v <= limit
                    for v, limit in zip(row[1:], (15, 255, 255, 4095, 4095, 65535), strict=True)
                )
            ):
                raise ValueError(f"{key}: check timestamps and seven-field passive capture layout")
            stamps.append(row[0])
        times[key] = stamps
    return times


def align(raw, rate):
    """Return only prior-or-current samples on the common zero-anchored grid."""
    if type(rate) is not int or rate <= 0:
        raise ValueError("expected a positive integer sampling rate")
    times = _times(raw)
    lo = max(t[0] for t in times.values())
    hi = min(t[-1] for t in times.values())
    if lo > hi:
        raise ValueError("the sixteen streams have no shared time interval")
    # Check the endpoints in seconds so that a rounding error in t*rate
    # cannot include a tick outside the overlap or miss an exact match.
    for i in range(floor(lo * rate), ceil(hi * rate) + 1):
        now = i / rate
        if lo <= now <= hi:
            yield now, {key: raw[key][bisect_right(times[key], now) - 1] for key in KEYS}


def summarize(raw, rate):
    ages, spreads = [], []
    for now, samples in align(raw, rate):
        received = [row[0] for row in samples.values()]
        ages.append(now - min(received))
        spreads.append(max(received) - min(received))
    if not ages:
        raise ValueError("no common tick at this rate")
    return dict(
        hz=rate,
        ticks=len(ages),
        worst_age_ms=round(max(ages) * 1000, 6),
        worst_spread_ms=round(max(spreads) * 1000, 6),
    )


def inspect(path):
    content = path.read_bytes()
    raw = json.loads(content)
    times = _times(raw)
    return dict(
        file=path.name,
        sha256=sha256(content).hexdigest(),
        samples=sum(len(t) for t in times.values()),
        per_channel={key: len(times[key]) for key in KEYS},
        overlap_seconds=round(min(t[-1] for t in times.values()) - max(t[0] for t in times.values()), 6),
        grids=[summarize(raw, hz) for hz in (30, 100)],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    args = p.parse_args()
    print(json.dumps([inspect(path) for path in args.files], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
