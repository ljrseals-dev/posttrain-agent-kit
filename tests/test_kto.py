import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dpo_numpy as dn  # noqa: E402
import kto  # noqa: E402
import transformer_dpo as td  # noqa: E402


def _check(pol, ref):
    batch = [(0, [1, 2, 3, 4], True), (2, [3, 3, 1, 0], False), (1, [5, 0, 2, 2], True)]
    z0 = kto.kl_reference_point(pol, ref, batch)
    _, G, _ = kto.kto_loss_and_grad(pol, ref, batch, 0.5, 1.0, 0.7, z0=z0)
    for k, v in kto._params(pol).items():
        for i in itertools.product(*[range(n) for n in v.shape]):
            o = v[i]
            v[i] = o + 1e-6
            a = kto.kto_loss_and_grad(pol, ref, batch, 0.5, 1.0, 0.7, z0=z0)[0]
            v[i] = o - 1e-6
            b = kto.kto_loss_and_grad(pol, ref, batch, 0.5, 1.0, 0.7, z0=z0)[0]
            v[i] = o
            assert abs((a - b) / 2e-6 - G[k][i]) < 1e-6, (k, i)


def test_gradient_bigram():
    _check(dn.BigramLM(6, seed=1), dn.BigramLM(6, seed=2))


def test_gradient_transformer():
    _check(td.TinyTransformerLM(6, 5, d=4, d_ff=6, seed=1, scale=0.5),
           td.TinyTransformerLM(6, 5, d=4, d_ff=6, seed=2, scale=0.5))


def test_loss_is_half_lambda_at_reference():
    ref = dn.BigramLM(8, seed=3)
    loss, _, d = kto.kto_loss_and_grad(ref.copy(), ref, [(0, [1, 2], True), (1, [3, 4], False)], 0.1, 1.0, 1.0)
    assert abs(loss - 0.5) < 1e-12 and d["z0"] == 0.0


def test_balanced_weights_equalise_label_mass():
    ex = [(0, [1], True)] * 400 + [(0, [2], False)] * 86
    ld, lu = kto.balanced_weights(ex)
    assert lu == 1.0 and abs(ld * 400 - lu * 86) < 1e-9


def test_kto_learns_from_imbalanced_unpaired_feedback():
    r = kto.train_kto("bigram", steps=300, keep_undesirable=0.2)
    assert r["n_examples"] - r["n_desirable"] < 0.3 * r["n_desirable"]       # few thumbs-down
    assert r["after"]["heldout_pref_accuracy"] > 0.8


def test_kto_on_transformer_keeps_diversity():
    r = kto.train_kto("transformer", steps=200)
    assert r["after"]["heldout_pref_accuracy"] > 0.85
    assert r["diversity"][0] >= 12
