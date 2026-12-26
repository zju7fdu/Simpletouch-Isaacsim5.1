"""Fast CPU tests of causal reachability, command truncation and the paired design."""

import unittest
from unittest.mock import patch
from forecast import generate
import numpy as np
import torch
from audit import Factor, WORK, read, condition
from network import layout, ActionCondition


class Protocol(unittest.TestCase):
    def test_design(self):
        s = read(WORK / "audit.json")
        self.assertEqual(len(s["order"]), 43)
        self.assertEqual(sorted(sum(s["order"], [])), list(range(344)))
        self.assertEqual(s["queries"], 152)
        self.assertTrue(0 < s["jaw_weight"] <= 1)
        ds = Factor("train")
        for h in [5, 10]:
            i = next(i for i, r in enumerate(ds.forks) if r["h"] == h)
            four = ds.four(i)
            self.assertEqual(sum(int(r["imitation_mask"].any()) for r in four.values()), 1)
            for r in four.values():
                self.assertEqual(condition(r, s, h).shape, (h, 8))

    def test_mask(self):
        for early in [True, False]:
            for h in [5, 10]:
                context = torch.tensor([[True, False, True]])
                m, pos = layout(context, h, early)
                k = h if early else 0
                self.assertFalse(m[:, :, 1].any())
                self.assertTrue(m[:, :, 2].all())
                self.assertEqual(pos[0, k], 12)
                # Transitive closure covers a path of any depth, including all 18 layers.
                a = m[0, :, 3:]
                self.assertTrue(((a.float() @ a.float() > 0) == a).all())
                self.assertFalse(a[:k, k:].any())
                self.assertFalse(a[k : k + 74, k + 74 :].any())
                if early:
                    self.assertTrue(a[k : k + 74, :5].all())
                    self.assertFalse(a[k : k + 74, 5:k].any())
                    self.assertTrue(a[-1, :k].all())
                    self.assertTrue(
                        torch.equal(a[:k, :k], torch.ones(k, k, dtype=torch.bool).tril())
                    )

    def test_generator(self):
        # Analytic straight flow verifies the sign, schedule, common start and endpoint.
        eps = torch.randn(1, 2, 2, 37, 1024)
        original = eps.clone()
        goal = torch.randn_like(eps)
        times = []

        def velocity(m, head, context, cache, x, t, c):
            times.append(t.item())
            return original - goal

        with patch("forecast.future_suffix", velocity):
            y = generate(None, None, None, None, None, eps)
        np.testing.assert_allclose(times, np.arange(10, 0, -1) / 10, atol=1e-7)
        torch.testing.assert_close(y, goal, rtol=0, atol=4e-6)
        self.assertTrue(torch.equal(original, eps))

    def test_neutral_head(self):
        u = torch.randn(1, 10, 8)
        for mode in ("time", "action_only"):
            torch.manual_seed(1218)
            head = ActionCondition(mode)
            torch.manual_seed(1218)
            early = ActionCondition("early")
            self.assertTrue(torch.equal(head(u), early(torch.zeros_like(u))))
            self.assertTrue(torch.equal(head(u), head(-u)))

    def test_prefix(self):
        torch.manual_seed(1218)
        u = torch.randn(1, 10, 8)
        v = u.clone()
        v[:, 5:] += 10
        early = ActionCondition("early")
        late = ActionCondition("late")
        torch.nn.init.normal_(late.net[-1].weight)
        self.assertTrue(torch.equal(early(u)[:, :5], early(v)[:, :5]))
        self.assertFalse(torch.equal(early(u)[:, 5:], early(v)[:, 5:]))
        for a, b in zip(late(u), late(v)):
            self.assertTrue(torch.equal(a[:, 0], b[:, 0]))
            self.assertFalse(torch.equal(a[:, 1], b[:, 1]))


if __name__ == "__main__":
    unittest.main()
