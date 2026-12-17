from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch


def video_row(start, stop, file, offset):
    prefix = "videos/observation.images.waist/"
    return {
        "dataset_from_index": start,
        "dataset_to_index": stop,
        "length": stop - start,
        prefix + "file_index": file,
        prefix + "chunk_index": 0,
        prefix + "from_timestamp": offset / 50,
        prefix + "to_timestamp": (offset + stop - start) / 50,
    }


class OpenArmTests(unittest.TestCase):
    def test_each_camera_restarts_its_own_pts(self):
        from pi1.openarm import video_plan

        rows = [video_row(0, 99, 0, 0), video_row(99, 203, 0, 99), video_row(203, 313, 1, 0)]
        self.assertEqual(list(video_plan(rows, "waist", 50).values()), [(0, 203), (203, 110)])
        for wrong in [video_row(99, 203, 0, 98), video_row(99, 203, 1, 99), video_row(99, 203, 0, 100)]:
            with self.assertRaises(ValueError):
                video_plan([rows[0], wrong], "waist", 50)

    def test_pts_is_exact_no_nearest_future_or_hold(self):
        from pi1.openarm import check_pts
        from fractions import Fraction

        check_pts(512, Fraction(1, 15360), 30, 1)
        for pts in [None, 511, 513, 0, 1024]:
            with self.assertRaises(ValueError):
                check_pts(pts, Fraction(1, 15360), 30, 1)

    def test_history_never_reaches_another_episode_or_uses_future(self):
        from pi1.openarm import history_indices

        ticks = torch.tensor([154, 180, 244])
        rows = history_indices(4, 245, ticks, 30)
        self.assertEqual(rows[0].tolist(), [4, 34, 64, 94, 124, 154])
        self.assertTrue(torch.equal(rows[:, -1], ticks))
        for t in (153, 245):
            with self.assertRaises(ValueError):
                history_indices(4, 245, torch.tensor([t]), 30)

    def test_real_axis_order_mismatch_is_rejected_even_for_equal_width(self):
        from pi1.openarm import validate_joints

        names = [arm + "J" + str(i) + ".pos" for i in range(1, 9) for arm in "RL"]
        spec = dict(shape=[16], dtype="float32", names=names)
        features = {"action": spec, "observation.state": spec.copy()}
        validate_joints(features, "handover")
        features["action"] = {**spec, "names": names[::2] + names[1::2]}
        with self.assertRaises(ValueError):
            validate_joints(features, "handover")
        with self.assertRaises(ValueError):
            validate_joints(features, "block")

    def test_gaps_duplicates_nonfinite_and_float32_rounding(self):
        from pi1.openarm import validate_rows

        for fps in [30, 50]:
            ticks = torch.arange(612)
            rows = dict(
                index=ticks,
                frame_index=ticks,
                episode_index=ticks * 0,
                task_index=ticks * 0,
                timestamp=ticks.float() / fps,
                action=torch.zeros(612, 8),
                **{"observation.state": torch.ones(612, 8)},
            )
            episode = dict(episode_index=0, length=612, dataset_from_index=0, dataset_to_index=612)
            validate_rows(rows, [episode], fps, 8)
            for k, wrong in [
                ("frame_index", 5),
                ("episode_index", 1),
                ("timestamp", 7 / fps),
                ("action", float("nan")),
                ("observation.state", float("inf")),
            ]:
                bad = {**rows, k: rows[k].clone()}
                bad[k][6] = wrong
                with self.subTest(field=k), self.assertRaises(ValueError):
                    validate_rows(bad, [episode], fps, 8)

    def test_manifest_requires_hash_and_never_overwrites_existing_files(self):
        from evidence.openarm_replay import ensure_file
        from hashlib import sha256

        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample"
            spec = {"size": 4, "sha256": sha256(b"data").hexdigest()}
            with self.assertRaises(FileNotFoundError):
                ensure_file(path, spec)
            path.write_bytes(b"data")
            ensure_file(path, spec)
            path.write_bytes(b"DATA")
            with self.assertRaises(ValueError):
                ensure_file(path, spec, "https://invalid.example")
            self.assertEqual(path.read_bytes(), b"DATA")
