"""Offline image interventions at a fixed recorded robot state."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from evidence.fold_audit import check
from evidence.fold_data import SOURCES, TASK, episodes, paired_frames, source, validate
from evidence.fold_regions import prior, regions
from evidence.fold_wrists import DRAWS, digest, windows
from evidence.openarm_replay import ensure_file


MODES = (
    "recorded",
    "time_target",
    "time_other",
    "time_pair",
    "time_target_center",
    "time_other_center",
    "sim_target_center",
    "sim_target",
    "sim_other",
    "sim_pair",
    "restore_target_center",
    "restore_other_center",
)
EVENTS = ("left_open", "left_close", "right_close")
REFS = json.loads(Path(__file__).with_name("wrist_timing_sources.json").read_text())


def interventions(real, donor, sim, hand):
    earlier = regions(real, donor, hand)
    other = regions(real, donor, 1 - hand)
    render = regions(real, sim, hand)
    return torch.stack(
        [
            real,
            earlier[3],
            other[3],
            donor,
            earlier[1],
            other[1],
            render[1],
            render[3],
            regions(real, sim, 1 - hand)[3],
            sim,
            regions(sim, real, hand)[1],
            regions(sim, real, 1 - hand)[1],
        ]
    )


def recordings(root, fetch=False):
    import pyarrow.parquet as pq

    path = source(root, "data", fetch)
    for key in ("repo", "revision"):
        check(REFS["extra"][key] == SOURCES["data"][key], "different source revisions")
    for m in REFS.values():
        folder = root / m["repo"].split("/")[-1]
        for name, spec in m["files"].items():
            url = f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{name}"
            ensure_file(folder / name, spec, url if fetch else None)
    rec = episodes(path)
    table = pq.read_table(path / "meta/episodes/chunk-000/file-000.parquet")
    for e, m in enumerate(table.slice(len(rec), 36 - len(rec)).to_pylist(), len(rec)):
        check(
            (m["episode_index"], m["data/chunk_index"], m["data/file_index"]) == (e, 0, e),
            "bad episode order",
        )
        data = pq.read_table(path / f"data/chunk-000/file-{e:03d}.parquet")

        def field(k):
            return torch.tensor(data[k].to_pylist())

        q, a = field("observation.state"), field("action")
        validate(q, a, field("frame_index"), field("timestamp"))
        check(
            len(q) == m["length"]
            and (field("episode_index") == e).all()
            and (field("task_index") == 0).all()
            and torch.equal(field("index"), torch.arange(m["dataset_from_index"], m["dataset_to_index"])),
            "wrong episode",
        )
        rec.append((q, a, m))
    check(len(rec) == 36, "incomplete sample")
    return path, rec


def observations(rec):
    # Each row is episode, event, observation frame, lead and donor frame.
    for e, (q, a, _) in enumerate(rec):
        left, _, right, _ = windows(q)
        start = int(torch.where(q[:, 7] >= 0.012)[0][0])
        check(right[1] + 13 < start < left[1] + 13 and start >= 32, "unexpected order")
        for event, end, lead in [
            (0, start, 13),
            (0, start, 32),
            (1, left[1] + 13, 13),
            (2, right[1] + 13, 13),
        ]:
            t = end - lead
            donor = end - (32 if lead == 13 else 13)
            check(t >= 0 and donor >= 0 and t + 25 < len(q), "incomplete window")
            yield (e, event, t, lead, donor), q[t].numpy(), a[t : t + 25].numpy()


def render(state):
    from pi1.cloth4090 import LiveCloth
    from pi1.fold_arm import FoldArm
    from pi1.fold_camera import wrist
    from evidence.fold_loop import SCENES

    q = torch.from_numpy(state).cuda()
    scene = LiveCloth(len(q), seed=712457, device="cuda:0", **SCENES["flat"])
    return wrist(scene.mesh, *FoldArm().forward(q), q[:, [7, 15]], side=240).cpu()


def inputs(root, base, fetch):
    path, rec = recordings(root, fetch)
    ids, state, target = (np.stack(x) for x in zip(*observations(rec)))
    keys = list(dict.fromkeys((e, frame) for e, _, t, _, d in ids.tolist() for frame in (t, d)))
    rgb = paired_frames(path, rec, keys)
    real = rgb.reshape(len(keys), 2, 240, 2, 320, 2, 3).float().mean((3, 5)).round().byte()
    frames = dict(zip(keys, real, strict=True))
    sim = render(state)
    ref, old = prior(base / "regions")
    _, wrists = prior(base / "wrists")
    anchors = render(old["state"])
    seeds = np.arange(62000000, 62000000 + len(ids) * DRAWS).reshape(len(ids), DRAWS)
    batches, views, matches = [], [], {}
    for j, (e, event, t, lead, donor) in enumerate(ids.tolist()):
        hand = int(event == 2)
        if e < 10 and event:
            i = e * 4 + hand * 2
            check(
                list(old["ids"][i]) == [e, hand, t, lead]
                and np.array_equal(old["state"][i], state[j])
                and np.array_equal(old["target"][i], target[j]),
                "different reference state",
            )
            seeds[j] = old["seeds"][i]
            sim[j] = anchors[i]
            matches[j] = i
        images = interventions(frames[e, t], frames[e, donor], sim[j], hand).numpy()
        hashes = np.array([[digest(v) for v in pair] for pair in images], dtype="S64")
        if j in matches:
            check(
                np.array_equal(hashes[[0, 6, 7]], old["views"][i, [0, 1, 3]])
                and np.array_equal(hashes[[8, 9]], wrists["views"][i, [2 - hand, 3]]),
                "different reference image",
            )
        batches.append(images)
        views.append(hashes)
    check(len(np.unique(seeds)) == seeds.size and len(matches) == 20, "noise design")
    arrays = dict(ids=ids, state=state, target=target, seeds=seeds, views=np.stack(views))
    return arrays, batches, matches, ref, old, wrists


@torch.inference_mode()
def run(root, base, out, fetch=False):
    from evidence.fold_policy import Client

    if out.exists():
        raise FileExistsError(out)
    torch.backends.cuda.matmul.allow_tf32 = False
    arrays, batches, matches, ref, old, wrists = inputs(root, base, fetch)
    predictions, tokens, elapsed, peaks = [], [], [], []
    print("Matched source frames. Starting paired inference.", flush=True)
    with Client(root) as worker:
        check(worker.meta == ref["model"], "model changed")
        for j, images in enumerate(batches):
            chunks, token = [], None
            for offset in range(0, len(MODES), 4):
                result = worker.predict(
                    np.tile(arrays["state"][j], (4 * DRAWS, 1)),
                    np.tile(images[offset : offset + 4], (DRAWS, 1, 1, 1, 1)),
                    [TASK] * (4 * DRAWS),
                    np.repeat(arrays["seeds"][j], 4).tolist(),
                )
                if token is None:
                    token = result["tokens"][0]
                check((result["tokens"] == token).all(), "unpaired tokens")
                chunks.append(result["actions"].reshape(DRAWS, 4, 50, 16))
                elapsed.append(float(result["ms"]))
                peaks.append(int(result["peak_bytes"]))
            pred = np.concatenate(chunks, axis=1)
            if j in matches:
                i = matches[j]
                hand = int(arrays["ids"][j, 1] == 2)
                check(
                    np.array_equal(token, old["tokens"][i])
                    and np.array_equal(pred[:, [0, 6, 7]], old["prediction"][i][:, [0, 1, 3]])
                    and np.array_equal(pred[:, [8, 9]], wrists["prediction"][i][:, [2 - hand, 3]]),
                    "reference prediction mismatch",
                )
            predictions.append(pred)
            tokens.append(token)
            if j % 12 == 11 or j == 3:
                print(f"{j + 1}/{len(batches)} states, {sum(elapsed) / 1000:.1f}s inference", flush=True)
    arrays.update(tokens=np.stack(tokens), prediction=np.stack(predictions))
    tmp = out.with_name(out.name + ".partial")
    tmp.mkdir(parents=True)
    np.savez(tmp / "samples.npz", **arrays)
    report = dict(
        model=worker.meta,
        host_torch=str(torch.__version__),
        modes=list(MODES),
        events=list(EVENTS),
        paired_predictions=len(batches) * DRAWS * len(MODES),
        anchors=len(matches) * DRAWS * 5,
        batch_ms=elapsed,
        peak_bytes=max(peaks),
        sha256=sha256((tmp / "samples.npz").read_bytes()).hexdigest(),
        digests={k: digest(v) for k, v in arrays.items()},
    )
    (tmp / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    prior(tmp)
    tmp.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fetch", action="store_true")
    run(**vars(p.parse_args()))
