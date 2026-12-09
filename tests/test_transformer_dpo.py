import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import transformer_dpo as td  # noqa: E402


def test_every_parameter_gradient_matches_finite_differences():
    pol = td.TinyTransformerLM(6, 5, d=4, d_ff=6, seed=1, scale=0.5)
    ref = td.TinyTransformerLM(6, 5, d=4, d_ff=6, seed=2, scale=0.5)
    batch = [(0, [1, 2, 3, 4], [4, 5, 0, 1]), (2, [3, 3, 1, 0], [0, 1, 2, 2])]
    rl = [(ref.seq_logp(x, w), ref.seq_logp(x, l)) for x, w, l in batch]
    for lt in ("dpo", "ipo"):
        _, G, _ = td.preference_loss_and_grad(pol, batch, rl, 0.5, lt)
        for k, v in pol.p.items():
            for i in itertools.product(*[range(n) for n in v.shape]):
                o = v[i]
                v[i] = o + 1e-6
                a = td.preference_loss_and_grad(pol, batch, rl, 0.5, lt)[0]
                v[i] = o - 1e-6
                b = td.preference_loss_and_grad(pol, batch, rl, 0.5, lt)[0]
                v[i] = o
                assert abs((a - b) / 2e-6 - G[k][i]) < 1e-6, (lt, k, i)


def test_attention_is_causal():
    m = td.TinyTransformerLM(8, 6, seed=0)
    a, _ = m.forward([1, 2, 3, 4])
    b, _ = m.forward([1, 2, 3, 7])          # change only the last token
    assert np.allclose(a[:3], b[:3])        # earlier positions cannot see it


def test_dpo_learns_but_collapses_ipo_keeps_diversity():
    dpo = td.train(loss_type="dpo", steps=200)
    ipo = td.train(loss_type="ipo", steps=200)
    assert dpo["after"]["heldout_pref_accuracy"] > 0.95
    assert ipo["after"]["heldout_pref_accuracy"] > 0.90
    assert ipo["after"]["kl_per_token"] < dpo["after"]["kl_per_token"]
    assert td.output_diversity(dpo["policy"])[0] <= 4          # collapse to a few "good" tokens
    assert td.output_diversity(ipo["policy"])[0] >= 12
