from pathlib import Path
import unittest


class PackingPageTests(unittest.TestCase):
    def test_real_traces_and_rendered_counterfactuals(self):
        from pi1.packing_demo import build_data

        data = build_data(Path(__file__).resolve().parents[1])
        self.assertEqual(data["traces"]["ordinary_return"]["trace"][1]["operation"], -1)
        self.assertEqual(data["traces"]["slip_return"]["trace"][1]["operation"], 1)
        self.assertEqual(data["traces"]["slip_binary"]["trace"][-1]["actual"], [1, 2])
        for name, case in data["masks"].items():
            for camera in case["camera"].values():
                self.assertEqual(camera["rgb"][0] == camera["rgb"][1], case["support"] != "both", name)
