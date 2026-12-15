import unittest
import json
from hvmd.cache import extract
from pathlib import Path

import torch

from hvmd import Gate, HVMD, features, fit, generate, mixture, projection


class Runtime:
    eos = [4]

    def __init__(self):
        self.states = []

    def start(self, history, question, pixels):
        state = {
            "ids": torch.tensor([[0]]),
            "history": bool(history),
            "image": pixels is not None,
        }
        self.states.append(state)
        return state

    def step(self, state):
        x = torch.zeros(1, 5)
        x[0, 1 if state["ids"].size(1) == 1 else 4] = 10
        return x, torch.ones(1, 8)

    def target(self, h, q, option, image):
        return {"labels": [-100, int(option), 4]}


class TestHVMD(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(44)
        torch.set_num_threads(1)

    def test_checkpoints(self):
        for name in ("llava", "mplug", "share"):
            model = HVMD.load(
                Path(__file__).resolve().parents[1] / "checkpoints" / (name + ".pt")
            )
            self.assertEqual(sum(x.numel() for x in model.parameters()), 2817)
            branches = [(torch.randn(3, 70), torch.randn(3, 4096)) for _ in range(3)]
            scores, g = model(*branches)
            self.assertTrue(((0 <= g) & (g <= 1)).all())
            h, v = [z.softmax(-1) for z, _ in branches[:2]]
            torch.testing.assert_close(scores.exp(), (1 - g[:, None]) * h + g[:, None] * v)

    def test_features(self):
        lp = torch.randn(4, 15).log_softmax(-1)
        h = torch.randn(4, 8)
        x = features(lp, lp, lp, h, h, h, projection(8))
        self.assertEqual(tuple(x.shape), (4, 86))
        self.assertTrue(x.isfinite().all())
        self.assertEqual(x[:, 21:].abs().max().item(), 0.0)
        torch.testing.assert_close(mixture(lp, lp, 0.0), lp)
        torch.testing.assert_close(mixture(lp, lp, 1.0), lp)

    def test_shared_prefix(self):
        rt = Runtime()
        ids, g = generate(rt, HVMD(Gate(), 8), True, [{}], "color?", options=["2", "3"])
        self.assertEqual(ids, [2, 4])
        self.assertEqual(len(g), 2)
        self.assertEqual(
            [(s["history"], s["image"]) for s in rt.states],
            [(True, True), (False, True), (False, False)],
        )
        for s in rt.states:
            self.assertEqual(s["ids"].tolist(), [[0, 2]])

    def test_no_history(self):
        rt = Runtime()
        self.assertEqual(generate(rt, None, True, [], "color?"), ([1, 4], []))
        self.assertEqual(len(rt.states), 1)

    def test_cache(self):
        class Teacher:
            device = "cpu"
            hidden_size = 8

            def pixels(self, path):
                return True

            def target(self, h, q, target, image):
                return 2 if target == "Blue" else 4

            def teacher(self, steps, pixels):
                return (
                    torch.randn(steps, 5).log_softmax(-1),
                    torch.randn(steps, 8),
                    torch.arange(steps),
                )

        path = Path(__file__).resolve().parents[1] / "examples/train.json"
        cache = extract(Teacher(), json.loads(path.read_text()), Path("."))
        self.assertEqual(cache["features"].shape, (12, 86))
        torch.testing.assert_close(cache["weights"][:4].sum(), torch.tensor(0.5))
        torch.testing.assert_close(cache["weights"][4:].sum(), torch.tensor(0.5))
        self.assertEqual(len(fit(cache)[1]), 100)

    def test_fit(self):
        x = torch.randn(32, 86)
        y = (x[:, 0] > 0).float()
        cache = dict(
            features=x,
            logpH_gold=-0.1 - 3 * y,
            logpV_gold=-3.1 + 3 * y,
            weights=torch.ones(32) / 32,
        )
        head, trace = fit(cache)
        self.assertEqual(len(trace), 100)
        self.assertLess(trace[-1], trace[0])
        self.assertFalse(head.training)


if __name__ == "__main__":
    unittest.main()
