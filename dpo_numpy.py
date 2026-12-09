"""dpo_numpy.py: a real, from-scratch DPO (and IPO) training step in plain NumPy.

This is the actual algorithm, not a mock: per-token log-probabilities, a frozen
reference model, the DPO loss, its exact analytic gradient, and an Adam update.
The model is a tiny bigram language model so everything runs on a CPU in seconds
and the gradient can be checked against finite differences.

  logits(prev) = W[prev]                 W: (V, V), one row per previous token
  log pi(y|x)  = sum_t log softmax(W[y_{t-1}])[y_t]     (y_0 = prompt token x)

DPO (Rafailov et al., 2023), per preference pair (x, y_w, y_l):
  h    = [log pi(y_w) - log pi_ref(y_w)] - [log pi(y_l) - log pi_ref(y_l)]
  loss = -log sigmoid(beta * h)
  dL/dW = -beta * (1 - sigmoid(beta*h)) * (d log pi(y_w)/dW - d log pi(y_l)/dW)

IPO (Azar et al., 2023): loss = (h - 1/(2*beta))^2, dL/dW = 2(h - 1/(2*beta)) * dh/dW.

Run `python dpo_numpy.py` to train on a synthetic preference task and print
held-out results. `dpo_stream()` adapts real training to the scheduler's
TelemetryTick stream so posttrain_agent.run_agent_loop can drive it.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

Pair = Tuple[int, List[int], List[int]]   # (prompt token, chosen tokens, rejected tokens)


# ------------------------------------------------------------------ model
def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


class BigramLM:
    """Tiny autoregressive LM: next-token logits depend on the previous token only."""

    def __init__(self, vocab: int, seed: int = 0, scale: float = 0.5, W: Optional[np.ndarray] = None):
        self.V = vocab
        self.W = W.copy() if W is not None else np.random.default_rng(seed).normal(0, scale, (vocab, vocab))

    def copy(self) -> "BigramLM":
        return BigramLM(self.V, W=self.W)

    def seq_logp(self, prompt: int, ys: List[int]) -> float:
        prev = np.array([prompt] + list(ys[:-1]))
        lp = log_softmax(self.W[prev])
        return float(lp[np.arange(len(ys)), ys].sum())

    def seq_logp_grad(self, prompt: int, ys: List[int]) -> Tuple[float, np.ndarray]:
        """log pi(y|x) and its exact gradient w.r.t. W (onehot - softmax per position)."""
        prev = np.array([prompt] + list(ys[:-1]))
        lp = log_softmax(self.W[prev])
        g = np.zeros_like(self.W)
        p = np.exp(lp)
        for t, (r, y) in enumerate(zip(prev, ys)):
            g[r] -= p[t]
            g[r, y] += 1.0
        return float(lp[np.arange(len(ys)), ys].sum()), g

    def sample(self, prompt: int, length: int, rng: np.random.Generator, temp: float = 1.0) -> List[int]:
        out, prev = [], prompt
        for _ in range(length):
            p = np.exp(log_softmax(self.W[prev] / temp))
            prev = int(rng.choice(self.V, p=p))
            out.append(prev)
        return out


# ------------------------------------------------------------------- loss
def preference_loss_and_grad(policy: BigramLM, ref: BigramLM, batch: List[Pair],
                             beta: float = 0.1, loss_type: str = "dpo") -> Tuple[float, np.ndarray, Dict]:
    """Mean DPO/IPO loss over a batch, its gradient w.r.t. policy.W, and diagnostics."""
    G = np.zeros_like(policy.W)
    total, margins, correct = 0.0, [], 0
    for x, yw, yl in batch:
        lw, gw = policy.seq_logp_grad(x, yw)
        ll, gl = policy.seq_logp_grad(x, yl)
        h = (lw - ref.seq_logp(x, yw)) - (ll - ref.seq_logp(x, yl))
        if loss_type == "dpo":
            z = beta * h
            total += float(np.logaddexp(0.0, -z))                 # -log sigmoid(z), stable
            coef = -beta * (1.0 - 1.0 / (1.0 + math.exp(-z)))
        elif loss_type == "ipo":
            d = h - 1.0 / (2.0 * beta)
            total += d * d
            coef = 2.0 * d
        else:
            raise ValueError(f"unknown loss_type {loss_type!r}")
        G += coef * (gw - gl)
        margins.append(beta * h)
        correct += 1.0 if h > 0 else (0.5 if h == 0 else 0.0)   # tie = chance
    n = len(batch)
    return total / n, G / n, {"reward_margin": float(np.mean(margins)), "pref_accuracy": correct / n}


class Adam:
    def __init__(self, shape, lr: float = 0.05, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self.m, self.v, self.t = np.zeros(shape), np.zeros(shape), 0
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps

    def step(self, W: np.ndarray, g: np.ndarray) -> None:
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        W -= self.lr * mh / (np.sqrt(vh) + self.eps)


def dpo_train_step(policy: BigramLM, ref: BigramLM, opt: Adam, batch: List[Pair],
                   beta: float = 0.1, loss_type: str = "dpo", max_grad_norm: float = 10.0) -> Dict:
    """One optimizer step. Returns loss, grad norm and preference diagnostics."""
    loss, g, diag = preference_loss_and_grad(policy, ref, batch, beta, loss_type)
    gn = float(np.linalg.norm(g))
    if gn > max_grad_norm:
        g = g * (max_grad_norm / gn)
    opt.step(policy.W, g)
    return {"loss": loss, "grad_norm": gn, **diag}


# ------------------------------------------------------- synthetic task
def hidden_reward(ys: List[int], good: set) -> float:
    """Ground-truth preference the labeller uses but the model never sees: fraction of 'good' tokens."""
    return sum(t in good for t in ys) / len(ys)


def make_preference_data(ref: BigramLM, n_pairs: int, length: int, good: set,
                         n_prompts: int, rng: np.random.Generator) -> List[Pair]:
    """Sample two responses per prompt from the reference model; the higher hidden reward is 'chosen'.
    Ties are dropped, as real labelling pipelines usually do."""
    pairs: List[Pair] = []
    while len(pairs) < n_pairs:
        x = int(rng.integers(0, n_prompts))
        a, b = ref.sample(x, length, rng), ref.sample(x, length, rng)
        ra, rb = hidden_reward(a, good), hidden_reward(b, good)
        if ra != rb:
            pairs.append((x, a, b) if ra > rb else (x, b, a))
    return pairs


def evaluate(policy: BigramLM, ref: BigramLM, heldout: List[Pair], good: set, length: int,
             n_prompts: int, beta: float, rng: np.random.Generator, n_samples: int = 300) -> Dict:
    """Held-out implicit-reward accuracy, mean hidden reward of fresh samples, and KL(pi||ref)."""
    _, _, d = preference_loss_and_grad(policy, ref, heldout, beta)
    rew_pol = np.mean([hidden_reward(policy.sample(int(rng.integers(0, n_prompts)), length, rng), good)
                       for _ in range(n_samples)])
    rew_ref = np.mean([hidden_reward(ref.sample(int(rng.integers(0, n_prompts)), length, rng), good)
                       for _ in range(n_samples)])
    lp, lq = log_softmax(policy.W), log_softmax(ref.W)
    kl = float(np.mean((np.exp(lp) * (lp - lq)).sum(axis=1)))   # per-token KL, uniform over contexts
    return {"heldout_pref_accuracy": d["pref_accuracy"], "heldout_reward_margin": d["reward_margin"],
            "policy_hidden_reward": float(rew_pol), "ref_hidden_reward": float(rew_ref), "kl_per_token": kl}


def train(vocab: int = 16, length: int = 8, n_train: int = 400, n_heldout: int = 200, steps: int = 300,
          batch_size: int = 32, beta: float = 0.1, lr: float = 0.05, loss_type: str = "dpo",
          seed: int = 0, log_every: int = 50) -> Dict:
    rng = np.random.default_rng(seed)
    good = set(range(vocab // 4))                       # first quarter of the vocabulary is "good"
    n_prompts = vocab
    ref = BigramLM(vocab, seed=seed)
    policy = ref.copy()
    data = make_preference_data(ref, n_train + n_heldout, length, good, n_prompts, rng)
    train_set, heldout = data[:n_train], data[n_train:]
    opt = Adam(policy.W.shape, lr=lr)
    before = evaluate(policy, ref, heldout, good, length, n_prompts, beta, np.random.default_rng(seed + 1))
    history = []
    for step in range(1, steps + 1):
        idx = rng.choice(len(train_set), batch_size, replace=False)
        m = dpo_train_step(policy, ref, opt, [train_set[i] for i in idx], beta, loss_type)
        if step % log_every == 0 or step == 1:
            history.append({"step": step, **m})
    after = evaluate(policy, ref, heldout, good, length, n_prompts, beta, np.random.default_rng(seed + 1))
    return {"before": before, "after": after, "history": history, "policy": policy, "ref": ref}


# ---------------------------------------------- scheduler integration
def dpo_stream(plan, seed: int, resume_step: int, attempt: int, *, vocab: int = 16, length: int = 8,
               n_train: int = 400, report_every: int = 10) -> Iterable:
    """Real DPO training exposed as the scheduler's stream_fn(plan, seed, resume_step, attempt).

    Each training step is one scheduler step; every `report_every` steps it yields a
    TelemetryTick built from the true loss and gradient norm. Wall time is measured.
    Resuming replays deterministically from step 0 (this toy keeps no on-disk checkpoint).
    """
    import time
    from posttrain_agent import TelemetryTick
    rng = np.random.default_rng(seed)
    good = set(range(vocab // 4))
    ref = BigramLM(vocab, seed=0)                        # shared base model across seeds
    policy = ref.copy()
    data = make_preference_data(ref, n_train, length, good, vocab, np.random.default_rng(1234))
    beta = float(plan.hyperparams.get("beta", 0.1))
    loss_type = "ipo" if plan.operator == "ipo" else "dpo"
    opt = Adam(policy.W.shape, lr=float(plan.hyperparams.get("lr_toy", 0.05)))
    t0 = time.perf_counter()
    for step in range(1, plan.total_steps + 1):
        idx = rng.choice(len(data), min(32, len(data)), replace=False)
        m = dpo_train_step(policy, ref, opt, [data[i] for i in idx], beta, loss_type)
        if step > resume_step and step % report_every == 0:
            yield TelemetryTick(step=step, wall_s=time.perf_counter() - t0, loss=m["loss"],
                                grad_norm=m["grad_norm"], tokens_per_sec_per_gpu=0.0,
                                achieved_tflops_per_gpu=0.0, max_mem_allocated_gb=0.0)


# ----------------------------------------------------------------- main
if __name__ == "__main__":
    for lt in ("dpo", "ipo"):
        r = train(loss_type=lt)
        b, a = r["before"], r["after"]
        print(f"{lt.upper()}: 300 steps, beta=0.1, 16-token vocab, 400 train / 200 held-out pairs")
        for h in r["history"]:
            print(f"  step {h['step']:4d}  loss {h['loss']:.4f}  margin {h['reward_margin']:+.3f}"
                  f"  train pref-acc {h['pref_accuracy']:.2f}")
        print(f"  held-out preference accuracy  {b['heldout_pref_accuracy']:.2f} -> {a['heldout_pref_accuracy']:.2f}")
        print(f"  sampled hidden reward         {a['ref_hidden_reward']:.3f} (ref) -> {a['policy_hidden_reward']:.3f} (policy)")
        print(f"  KL(policy || ref) per token   {a['kl_per_token']:.3f}\n")
