import unittest
from unittest.mock import patch

import torch

from pi1 import data
from pi1.evaluate import rollout
from pi1.model import Policy


class ControlTests(unittest.TestCase):
    def test_other_scene_does_not_refresh_my_motion(self):
        # Scene one completes its stage at tick one. The second should hold its
        # previous motion until tick three, regardless of the first scene.
        model = Policy().eval()
        objects = torch.tensor([[[0.0, 0.0], [1.0, 1.0]]] * 2)
        state = torch.tensor([[0.0, 0.0], [0.6, 0.6]])
        goal = torch.zeros(2, dtype=torch.long)
        commands = []

        def predict(*args, **kwargs):
            model.backbone.motion_out.bias[len(commands)] = 100.0 * (len(commands) + 1)
            result = Policy.predict(model, *args, **kwargs)
            commands.append(result["motion"].tolist())
            result["actions"].zero_()
            return result

        with (
            patch.object(data, "scene", return_value=(objects, state, goal)),
            patch.object(model, "predict", predict),
        ):
            rollout(model, 2, 0.5, max_ticks=2)
        self.assertEqual(commands, [[0, 0], [1, 0]])

    def test_policy_default_matches_in_range_evaluation(self):
        model = Policy().eval()
        obs = data.batch(2)["obs"]
        noise = torch.randn(2, 4, 2)
        result = model.predict(obs, noise=noise)
        expected = model.predict(obs, q=0.5, noise=noise)
        torch.testing.assert_close(result["actions"], expected["actions"])
