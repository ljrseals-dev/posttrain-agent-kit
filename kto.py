"""kto.py: KTO (Kahneman-Tversky Optimization) from scratch, for both toy policies.

KTO (Ethayarajh et al., 2024) learns from UNPAIRED labels: each example is one response
marked desirable (thumbs up) or undesirable (thumbs down). No matched pairs needed.

  r(x, y) = log pi(y|x) - log pi_ref(y|x)                  implicit reward
  z0      = max(0, mean over the batch of r(x_i, y_j), j != i)   reference point,
            estimated from MISMATCHED prompt/response pairs and treated as a constant
  desirable:    loss = lambda_D * (1 - sigmoid(beta * (r - z0)))
  undesirable:  loss = lambda_U * (1 - sigmoid(beta * (z0 - r)))

The sigmoid saturates, so once an example is clearly good (or clearly bad) it stops
pushing. That is the "loss aversion" shape KTO borrows from prospect theory. As in TRL,
z0 gets no gradient.

Works with dpo_numpy.BigramLM and transformer_dpo.TinyTransformerLM: both expose
seq_logp(prompt, ys) and seq_logp_grad(prompt, ys).

    python kto.py     # KTO vs DPO, balanced and with 80% of the thumbs-down labels missing
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

import dpo_numpy as dn

Example = Tuple[int, List[int], bool]        # (prompt, response, desirable?)


# ------------------------------------------------------------ helpers
def _params(model):
    return model.p if hasattr(model, "p") else {"W": model.W}


def _grads(model, prompt, ys):
    lp, g = model.seq_logp_grad(prompt, ys)
    return lp, (g if isinstance(g, dict) else {"W": g})


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def unpair(pairs, keep_desirable: float = 1.0, keep_undesirable: float = 1.0,
           rng: Optional[np.random.Generator] = None) -> List[Example]:
    """Preference pairs -> unpaired KTO examples (chosen = desirable, rejected = undesirable).
    keep_* < 1 drops that share of each label to simulate imbalanced real-world feedback."""
    rng = rng or np.random.default_rng(0)
    out: List[Example] = []
    for x, yw, yl in pairs:
        if rng.random() < keep_desirable:
            out.append((x, yw, True))
        if rng.random() < keep_undesirable:
            out.append((x, yl, False))
    rng.shuffle(out)
    return out


def balanced_weights(examples: List[Example]) -> Tuple[float, float]:
    """lambda_D, lambda_U so lambda_D * n_D == lambda_U * n_U (the paper keeps this ratio in
    [1, 4/3]); normalised so the larger weight is 1."""
    nd = sum(1 for e in examples if e[2])
    nu = len(examples) - nd
    if nd == 0 or nu == 0:
        return 1.0, 1.0
    ld, lu = 1.0 / nd, 1.0 / nu
    m = max(ld, lu)
    return ld / m, lu / m


# ------------------------------------------------------------ loss
def kl_reference_point(policy, ref, batch: List[Example]) -> float:
    """z0: mean implicit reward over mismatched (prompt_i, response_{i+1}) pairs, clamped at 0."""
    if len(batch) < 2:
        return 0.0
    vals = []
    for i, (x, _, _) in enumerate(batch):
        y = batch[(i + 1) % len(batch)][1]
        vals.append(policy.seq_logp(x, y) - ref.seq_logp(x, y))
    return max(0.0, float(np.mean(vals)))


def kto_loss_and_grad(policy, ref, batch: List[Example], beta: float = 0.1,
                      lambda_d: float = 1.0, lambda_u: float = 1.0,
                      z0: Optional[float] = None) -> Tuple[float, Dict[str, np.ndarray], Dict]:
    """Mean KTO loss, gradient w.r.t. the policy's parameters (z0 held constant), diagnostics.
    Pass z0 explicitly to make the loss a pure function of the parameters (used by grad checks)."""
    if z0 is None:
        z0 = kl_reference_point(policy, ref, batch)
    G = {k: np.zeros_like(v) for k, v in _params(policy).items()}
    total, r_d, r_u = 0.0, [], []
    for x, y, good in batch:
        lp, g = _grads(policy, x, y)
        r = lp - ref.seq_logp(x, y)
        if good:
            s = _sigmoid(beta * (r - z0))
            total += lambda_d * (1.0 - s)
            coef = -lambda_d * beta * s * (1.0 - s)          # d/dr of lambda_D (1 - s)
            r_d.append(r)
        else:
            s = _sigmoid(beta * (z0 - r))
            total += lambda_u * (1.0 - s)
            coef = lambda_u * beta * s * (1.0 - s)
            r_u.append(r)
        for k in G:
            G[k] += coef * g[k]
    n = len(batch)
    return total / n, {k: v / n for k, v in G.items()}, {
        "z0": z0, "reward_desirable": float(np.mean(r_d)) if r_d else float("nan"),
        "reward_undesirable": float(np.mean(r_u)) if r_u else float("nan")}


# ------------------------------------------------------------ training
def _optimizer(policy, lr):
    if hasattr(policy, "p"):
        import transformer_dpo as td
        opt = td.AdamDict(policy.p, lr=lr)
        return lambda g: opt.step(policy.p, g)
    opt = dn.Adam(policy.W.shape, lr=lr)

    def step(g):
        gg = g["W"]
        n = float(np.linalg.norm(gg))
        if n > 10.0:
            gg = gg * (10.0 / n)
        opt.step(policy.W, gg)
        return n
    return step


def train_kto(model: str = "bigram", steps: int = 300, batch_size: int = 32, beta: float = 0.1,
              lr: Optional[float] = None, keep_undesirable: float = 1.0, seed: int = 0,
              vocab: int = 16, length: int = 8, n_train: int = 400, n_heldout: int = 200) -> Dict:
    """Same synthetic task and held-out pairs as the DPO demos, so results are comparable.
    keep_undesirable < 1 trains on imbalanced feedback that DPO could not use as pairs."""
    rng = np.random.default_rng(seed)
    good = set(range(vocab // 4))
    if model == "bigram":
        ref = dn.BigramLM(vocab, seed=seed)
        lr = 0.05 if lr is None else lr
    else:
        import transformer_dpo as td
        ref = td.TinyTransformerLM(vocab, length + 1, seed=seed)
        lr = 0.01 if lr is None else lr
    policy = ref.copy()
    pairs = dn.make_preference_data(ref, n_train + n_heldout, length, good, vocab, rng)
    tr_pairs, held = pairs[:n_train], pairs[n_train:]
    data = unpair(tr_pairs, 1.0, keep_undesirable, np.random.default_rng(seed + 7))
    ld, lu = balanced_weights(data)
    step_fn = _optimizer(policy, lr)

    def heldout_eval():
        acc = np.mean([1.0 if (policy.seq_logp(x, w) - ref.seq_logp(x, w)) >
                       (policy.seq_logp(x, l) - ref.seq_logp(x, l)) else 0.0 for x, w, l in held])
        er = np.random.default_rng(seed + 1)
        rew = np.mean([dn.hidden_reward(policy.sample(int(er.integers(0, vocab)), length, er), good)
                       for _ in range(200)])
        return {"heldout_pref_accuracy": float(acc), "policy_hidden_reward": float(rew)}

    hist = []
    for step in range(1, steps + 1):
        idx = rng.choice(len(data), min(batch_size, len(data)), replace=False)
        loss, g, d = kto_loss_and_grad(policy, ref, [data[i] for i in idx], beta, ld, lu)
        gn = step_fn(g)
        if step == 1 or step % 50 == 0:
            hist.append({"step": step, "loss": loss, "grad_norm": gn, **d})
    out = {"after": heldout_eval(), "history": hist, "n_examples": len(data),
           "n_desirable": sum(e[2] for e in data), "weights": (ld, lu), "policy": policy, "ref": ref}
    if model != "bigram":
        import transformer_dpo as td
        out["diversity"] = td.output_diversity(policy)
    return out


if __name__ == "__main__":
    for model in ("bigram", "transformer"):
        steps = 300 if model == "bigram" else 200
        for keep in (1.0, 0.2):
            r = train_kto(model, steps=steps, keep_undesirable=keep)
            a = r["after"]
            extra = f", diversity {r['diversity'][0]}/16" if "diversity" in r else ""
            print(f"KTO {model:<11} thumbs-down kept {keep:>4.0%}: {r['n_desirable']} up / "
                  f"{r['n_examples'] - r['n_desirable']} down -> held-out acc {a['heldout_pref_accuracy']:.3f}, "
                  f"hidden reward {a['policy_hidden_reward']:.3f}{extra}")
