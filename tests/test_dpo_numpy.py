import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dpo_numpy as dn  # noqa: E402


def _numeric_grad(pol, ref, batch, beta, lt, eps=1e-6):
    g = np.zeros_like(pol.W)
    for i in range(pol.V):
        for j in range(pol.V):
            pol.W[i, j] += eps
            a = dn.preference_loss_and_grad(pol, ref, batch, beta, lt)[0]
            pol.W[i, j] -= 2 * eps
            b = dn.preference_loss_and_grad(pol, ref, batch, beta, lt)[0]
            pol.W[i, j] += eps
            g[i, j] = (a - b) / (2 * eps)
    return g


def test_gradient_matches_finite_differences():
    pol, ref = dn.BigramLM(6, seed=1), dn.BigramLM(6, seed=2)
    batch = [(0, [1, 2, 3], [4, 5, 0]), (2, [3, 3, 1], [0, 1, 2])]
    for lt in ("dpo", "ipo"):
        _, g, _ = dn.preference_loss_and_grad(pol, ref, batch, 0.5, lt)
        assert np.abs(g - _numeric_grad(pol, ref, batch, 0.5, lt)).max() < 1e-6


def test_loss_is_log2_when_policy_equals_reference():
    ref = dn.BigramLM(8, seed=3)
    loss, _, d = dn.preference_loss_and_grad(ref.copy(), ref, [(0, [1, 2], [3, 4])], 0.1)
    assert abs(loss - np.log(2)) < 1e-12 and d["pref_accuracy"] == 0.5


def test_dpo_learns_hidden_preference():
    r = dn.train(steps=150, seed=0)
    assert r["after"]["heldout_pref_accuracy"] > 0.85
    assert r["after"]["policy_hidden_reward"] > 2 * r["after"]["ref_hidden_reward"]
    assert r["history"][-1]["loss"] < r["history"][0]["loss"]


def test_ipo_stays_closer_to_reference():
    dpo = dn.train(steps=150, loss_type="dpo")
    ipo = dn.train(steps=150, loss_type="ipo")
    assert ipo["after"]["kl_per_token"] < dpo["after"]["kl_per_token"]
