"""Check the boundary between a supplied geometry prefix and unassisted commands."""

import numpy as np


def prefix(reference, right_only, at):
    part = reference["command"][:, 1 : at + 1].copy()
    if right_only:
        part[:, :, :8] = reference["state"][:, 0:1, :8]
    return part


def commands(trace, reference, right_only, at, hold, *, stride=25, settle=30):
    u, q = trace["command"], trace["state"]
    if not np.array_equal(u[:, 0], reference["state"][:, 0]) or not np.array_equal(q[:, 0], u[:, 0]):
        raise ValueError("command at reset")
    h = 8 if right_only else 0
    if not np.array_equal(u[:, 1 : at + 1, h:], reference["command"][:, 1 : at + 1, h:]):
        raise ValueError("wrong geometry command")
    if h and not (u[:, 1 : at + 1, :h] == u[:, 0:1, :h]).all():
        raise ValueError("left command before handover")
    after = u[:, at + 1 : -settle]
    if hold:
        if not (after == q[:, at : at + 1]).all() or trace["sample"].size:
            raise ValueError("wrong hold command")
    else:
        a = trace["sample"]
        if (
            a.shape != (len(u), after.shape[1] // stride, 2 * stride, 16)
            or not np.isfinite(a).all()
            or not np.array_equal(after, a[:, :, :stride].reshape(len(u), -1, 16))
        ):
            raise ValueError("wrong model command")
    if not (u[:, -settle:] == q[:, -settle - 1 : -settle]).all():
        raise ValueError("wrong final command")


def events(held, closed, at):
    def first(mask):
        x = np.flatnonzero(mask)
        return int(x[0] + at + 1) if len(x) else None

    def edges(x):
        mask = x[at + 1 :] & ~x[at:-1]
        return [first(mask[:, i]) for i in (0, 1)]

    pair = held.all(-1)
    after_pair = np.maximum.accumulate(pair[at:])[:-1]
    free = first(after_pair & ~held[at + 1 :].any(-1))
    return dict(
        carried=held[at].tolist(),
        closed_start=closed[at].tolist(),
        opened=edges(~closed),
        closed=edges(closed),
        new_pins=edges(held),
        first_loss=edges(~held),
        first_new_pair=None if pair[: at + 1].any() else first(pair[at + 1 :]),
        first_free=free,
        repinned_after_release=bool(free is not None and held[free + 1 :].any()),
        end_held=held[-1].tolist(),
        end_closed=closed[-1].tolist(),
    )


def response(live, altered, at, condition):
    for k in ("state", "mesh", "held", "command", "closed", "jaw", "tip"):
        if not np.array_equal(live[k][:, : at + 1], altered[k][:, : at + 1]):
            raise ValueError("unmatched prefix " + k)
    for k in ("noise", "friction"):
        if not np.array_equal(live[k], altered[k]):
            raise ValueError("unmatched " + k)
    if not np.array_equal(live["observed"][:, 0], altered["observed"][:, 0]):
        raise ValueError("unmatched scene")

    def change(a, b):
        return np.any((a != b).reshape(len(a), -1), axis=1)

    rgb = change(live["provided"][:, 0], altered["provided"][:, 0])
    text = change(live["tokens"][:, 0], altered["tokens"][:, 0])
    if (
        condition not in ("blank", "flat")
        or not (text == (condition == "blank")).all()
        or (condition == "blank" and rgb.any())
    ):
        raise ValueError("wrong text or image contrast")
    a, b = live["sample"][:, 0], altered["sample"][:, 0]
    chunk = change(a, b)
    if np.any(~(rgb | text) & chunk):
        raise ValueError("difference from identical first input")
    return dict(
        changed_images=rgb.tolist(),
        changed_tokens=text.tolist(),
        changed_chunks=chunk.tolist(),
        changed_prefix=change(a[:, :25], b[:, :25]).tolist(),
        changed_state=change(
            live["state"][:, at + 1 : at + 26], altered["state"][:, at + 1 : at + 26]
        ).tolist(),
        changed_mesh=change(live["mesh"][:, at + 1 : at + 26], altered["mesh"][:, at + 1 : at + 26]).tolist(),
    )
