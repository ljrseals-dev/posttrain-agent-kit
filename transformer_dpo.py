"""transformer_dpo.py: DPO / IPO on a tiny causal transformer, in plain NumPy.

Same algorithm as dpo_numpy.py (frozen reference, DPO/IPO loss, Adam), but the policy is a
real decoder-only transformer instead of a bigram table, with hand-written backprop:

  h0     = E[tokens] + P[positions]                   token + learned position embeddings
  a      = softmax(mask(q k^T / sqrt(d)))             one causal self-attention head
  h1     = h0 + (a v) Wo                              residual
  h2     = h1 + relu(h1 W1 + b1) W2 + b2              residual MLP
  logits = h2 U

Every parameter's gradient is checked against central finite differences in the tests.
Layer norm and multi-head attention are omitted to keep the backward pass readable.

What it shows: on this easy task DPO (beta=0.1) drives the hidden reward to 1.0 but collapses
to 2 of 16 tokens, the over-optimization failure DPO is known for. IPO's bounded loss reaches
0.97 held-out accuracy and keeps all 16 tokens. A bigram table can't represent that collapse
as sharply, so the transformer is the more honest testbed.

    python transformer_dpo.py      # trains DPO and IPO, prints held-out results
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from dpo_numpy import hidden_reward, make_preference_data

Pair = Tuple[int, List[int], List[int]]
PARAMS = ("E", "P", "Wq", "Wk", "Wv", "Wo", "W1", "b1", "W2", "b2", "U")


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


class TinyTransformerLM:
    def __init__(self, vocab: int, max_len: int, d: int = 16, d_ff: int = 32, seed: int = 0,
                 scale: float = 0.1, params: Optional[Dict[str, np.ndarray]] = None):
        self.V, self.L, self.d, self.d_ff = vocab, max_len, d, d_ff
        if params is not None:
            self.p = {k: v.copy() for k, v in params.items()}
            return
        r = np.random.default_rng(seed)
        n = lambda *s: r.normal(0, scale, s)
        self.p = {"E": n(vocab, d), "P": n(max_len, d), "Wq": n(d, d), "Wk": n(d, d), "Wv": n(d, d),
                  "Wo": n(d, d), "W1": n(d, d_ff), "b1": np.zeros(d_ff), "W2": n(d_ff, d),
                  "b2": np.zeros(d), "U": n(d, vocab)}

    def copy(self) -> "TinyTransformerLM":
        return TinyTransformerLM(self.V, self.L, self.d, self.d_ff, params=self.p)

    def n_params(self) -> int:
        return sum(v.size for v in self.p.values())

    # ------------------------------------------------------------ forward / backward
    def forward(self, toks: List[int]):
        p, n = self.p, len(toks)
        t = np.asarray(toks)
        h0 = p["E"][t] + p["P"][:n]
        q, k, v = h0 @ p["Wq"], h0 @ p["Wk"], h0 @ p["Wv"]
        s = q @ k.T / math.sqrt(self.d)
        s = np.where(np.tril(np.ones((n, n), bool)), s, -1e9)
        a = np.exp(s - s.max(axis=1, keepdims=True))
        a /= a.sum(axis=1, keepdims=True)
        o = a @ v
        h1 = h0 + o @ p["Wo"]
        z = h1 @ p["W1"] + p["b1"]
        r = np.maximum(z, 0.0)
        h2 = h1 + r @ p["W2"] + p["b2"]
        logits = h2 @ p["U"]
        return logits, (t, h0, q, k, v, a, o, h1, z, r, h2)

    def backward(self, dlogits: np.ndarray, cache) -> Dict[str, np.ndarray]:
        p = self.p
        t, h0, q, k, v, a, o, h1, z, r, h2 = cache
        g = {}
        g["U"] = h2.T @ dlogits
        dh2 = dlogits @ p["U"].T
        g["W2"], g["b2"] = r.T @ dh2, dh2.sum(0)
        dz = (dh2 @ p["W2"].T) * (z > 0)
        g["W1"], g["b1"] = h1.T @ dz, dz.sum(0)
        dh1 = dh2 + dz @ p["W1"].T
        g["Wo"] = o.T @ dh1
        do = dh1 @ p["Wo"].T
        da = do @ v.T
        dv = a.T @ do
        ds = a * (da - (da * a).sum(axis=1, keepdims=True)) / math.sqrt(self.d)
        dq, dk = ds @ k, ds.T @ q
        g["Wq"], g["Wk"], g["Wv"] = h0.T @ dq, h0.T @ dk, h0.T @ dv
        dh0 = dh1 + dq @ p["Wq"].T + dk @ p["Wk"].T + dv @ p["Wv"].T
        g["E"] = np.zeros_like(p["E"])
        np.add.at(g["E"], t, dh0)
        g["P"] = np.zeros_like(p["P"])
        g["P"][: len(t)] = dh0
        return g

    # ------------------------------------------------------------ LM interface
    def seq_logp(self, prompt: int, ys: List[int]) -> float:
        logits, _ = self.forward([prompt] + list(ys[:-1]))
        lp = _log_softmax(logits)
        return float(lp[np.arange(len(ys)), ys].sum())

    def seq_logp_grad(self, prompt: int, ys: List[int]):
        logits, cache = self.forward([prompt] + list(ys[:-1]))
        lp = _log_softmax(logits)
        d = -np.exp(lp)
        d[np.arange(len(ys)), ys] += 1.0                 # d log p(y) / d logits
        return float(lp[np.arange(len(ys)), ys].sum()), self.backward(d, cache)

    def sample(self, prompt: int, length: int, rng: np.random.Generator) -> List[int]:
        toks = [prompt]
        for _ in range(length):
            logits, _ = self.forward(toks)
            pr = np.exp(_log_softmax(logits[-1]))
            toks.append(int(rng.choice(self.V, p=pr)))
        return toks[1:]


# ------------------------------------------------------------------ loss
def preference_loss_and_grad(policy: TinyTransformerLM, batch: List[Pair], ref_lps: List[Tuple[float, float]],
                             beta: float = 0.1, loss_type: str = "dpo"):
    G = {k: np.zeros_like(v) for k, v in policy.p.items()}
    total, margins, correct = 0.0, [], 0.0
    for (x, yw, yl), (rw, rl) in zip(batch, ref_lps):
        lw, gw = policy.seq_logp_grad(x, yw)
        ll, gl = policy.seq_logp_grad(x, yl)
        h = (lw - rw) - (ll - rl)
        if loss_type == "dpo":
            zz = beta * h
            total += float(np.logaddexp(0.0, -zz))
            coef = -beta * (1.0 - 1.0 / (1.0 + math.exp(-zz)))
        elif loss_type == "ipo":
            dd = h - 1.0 / (2.0 * beta)
            total += dd * dd
            coef = 2.0 * dd
        else:
            raise ValueError(loss_type)
        for key in G:
            G[key] += coef * (gw[key] - gl[key])
        margins.append(beta * h)
        correct += 1.0 if h > 0 else (0.5 if h == 0 else 0.0)
    nb = len(batch)
    return total / nb, {k: v / nb for k, v in G.items()}, {"reward_margin": float(np.mean(margins)),
                                                          "pref_accuracy": correct / nb}


class AdamDict:
    def __init__(self, params: Dict[str, np.ndarray], lr: float = 0.01, b1: float = 0.9, b2: float = 0.999):
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t, self.lr, self.b1, self.b2 = 0, lr, b1, b2

    def step(self, params, grads, max_norm: float = 5.0) -> float:
        gn = math.sqrt(sum(float((g * g).sum()) for g in grads.values()))
        sc = min(1.0, max_norm / (gn + 1e-12))
        self.t += 1
        for k in params:
            g = grads[k] * sc
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)
        return gn


# ------------------------------------------------------------------ train / eval
def evaluate(policy, ref, heldout, ref_held, good, length, n_prompts, beta, rng, n_samples: int = 200):
    _, _, d = preference_loss_and_grad(policy, heldout, ref_held, beta)
    rp, rr, kl = [], [], []
    for _ in range(n_samples):
        x = int(rng.integers(0, n_prompts))
        ys = policy.sample(x, length, rng)
        rp.append(hidden_reward(ys, good))
        kl.append((policy.seq_logp(x, ys) - ref.seq_logp(x, ys)) / length)   # Monte Carlo KL(pi||ref)
        rr.append(hidden_reward(ref.sample(int(rng.integers(0, n_prompts)), length, rng), good))
    return {"heldout_pref_accuracy": d["pref_accuracy"], "heldout_reward_margin": d["reward_margin"],
            "policy_hidden_reward": float(np.mean(rp)), "ref_hidden_reward": float(np.mean(rr)),
            "kl_per_token": float(np.mean(kl))}


def output_diversity(model, n: int = 200, length: int = 8, vocab: int = 16, seed: int = 5) -> Tuple[int, float]:
    """(distinct tokens used, entropy in bits) over n sampled responses. Reference ~ (16, 4.0)."""
    rng = np.random.default_rng(seed)
    toks = [t for _ in range(n) for t in model.sample(int(rng.integers(0, vocab)), length, rng)]
    c = np.bincount(toks, minlength=vocab) / len(toks)
    nz = c[c > 0]
    return int(len(nz)), float(-(nz * np.log2(nz)).sum())


def train(vocab: int = 16, length: int = 8, n_train: int = 400, n_heldout: int = 200, steps: int = 200,
          batch_size: int = 32, beta: float = 0.1, lr: float = 0.01, loss_type: str = "dpo",
          seed: int = 0, d: int = 16, d_ff: int = 32, log_every: int = 50) -> Dict:
    rng = np.random.default_rng(seed)
    good = set(range(vocab // 4))
    ref = TinyTransformerLM(vocab, length + 1, d, d_ff, seed=seed)
    policy = ref.copy()
    data = make_preference_data(ref, n_train + n_heldout, length, good, vocab, rng)
    ref_lps = [(ref.seq_logp(x, w), ref.seq_logp(x, l)) for x, w, l in data]     # frozen: compute once
    tr, held = data[:n_train], data[n_train:]
    rtr, rheld = ref_lps[:n_train], ref_lps[n_train:]
    opt = AdamDict(policy.p, lr=lr)
    before = evaluate(policy, ref, held, rheld, good, length, vocab, beta, np.random.default_rng(seed + 1))
    hist = []
    for step in range(1, steps + 1):
        idx = rng.choice(n_train, batch_size, replace=False)
        loss, g, diag = preference_loss_and_grad(policy, [tr[i] for i in idx], [rtr[i] for i in idx], beta, loss_type)
        gn = opt.step(policy.p, g)
        if step == 1 or step % log_every == 0:
            hist.append({"step": step, "loss": loss, "grad_norm": gn, **diag})
    after = evaluate(policy, ref, held, rheld, good, length, vocab, beta, np.random.default_rng(seed + 1))
    return {"before": before, "after": after, "history": hist, "n_params": policy.n_params(),
            "policy": policy, "ref": ref}


if __name__ == "__main__":
    for lt in ("dpo", "ipo"):
        r = train(loss_type=lt)
        k, ent = output_diversity(r["policy"])
        b, a = r["before"], r["after"]
        print(f"{lt.upper()} on a {r['n_params']:,}-parameter transformer, 200 steps, beta=0.1")
        for h in r["history"]:
            print(f"  step {h['step']:4d}  loss {h['loss']:.4f}  margin {h['reward_margin']:+.3f}")
        print(f"  held-out preference accuracy  {b['heldout_pref_accuracy']:.3f} -> {a['heldout_pref_accuracy']:.3f}")
        print(f"  sampled hidden reward         {a['ref_hidden_reward']:.3f} (ref) -> {a['policy_hidden_reward']:.3f}")
        print(f"  KL(policy || ref) per token   {a['kl_per_token']:.3f}")
        print(f"  output diversity              {k}/16 tokens, {ent:.2f} bits (reference: 16, ~4.0)\n")
