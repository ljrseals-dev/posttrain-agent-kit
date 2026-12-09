"""learned_selector.py: a plan selector that learns which plans pay off.

Replaces the scheduler's hand-set priors and epsilon-greedy rule with Bayesian linear
regression plus Thompson sampling (a contextual bandit):

  quality_gain ~ N(w . phi(plan, workload), sigma^2),   w ~ N(m, S)

phi is a fixed set of plan and workload features: operator one-hot, precision, LoRA rank,
log learning rate, beta, packing, log model size, log tokens and an intercept. After every
VALIDATED run (all hard gates passed) the posterior over w is updated in closed form.
To choose a plan, it draws one w from the posterior, predicts every candidate's gain and
picks the best predicted gain per expected dollar. Uncertain plans sometimes draw high,
so exploration falls out of the uncertainty itself and fades as evidence piles up. That's
the behaviour the old fixed 10% epsilon only approximated.

Hard rules are unchanged: a plan must fit the budget, predicted gain <= 0 is infeasible,
and only gate-passing runs are learned from (failed-gate runs teach nothing about quality).

Privacy: the state is just the posterior (a d-vector and a d x d matrix) plus a count. It
stores no prompts, data, model outputs or run identifiers, and lives in memory unless you
save it yourself.

    sel = LearnedSelector()
    out = run_agent_loop(..., selector=sel)     # selects with it, learns from the result
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

OPERATORS = ("sft", "sft_lora", "lora", "qlora", "dpo", "ipo", "kto", "distill", "rm", "rl_lite", "qat")
PRECISIONS = ("bf16", "fp8", "nf4_bf16")


def features(plan, spec) -> np.ndarray:
    """phi(plan, workload): fixed-length, scale-normalised, identifier-free."""
    hp = plan.hyperparams
    op = [1.0 if plan.operator == o else 0.0 for o in OPERATORS]
    pr = [1.0 if plan.precision == p else 0.0 for p in PRECISIONS]
    lr = float(hp.get("lr", 1e-5))
    return np.array(op + pr + [
        math.log10(max(lr, 1e-9)) + 5.0,               # ~0 at lr=1e-5
        float(hp.get("beta", 0.0)) * 10.0,             # ~1 at beta=0.1
        float(hp.get("lora_r", 0)) / 64.0,
        1.0 if plan.sequence_packing else 0.0,
        math.log10(max(spec.model_size_b, 1e-3)),
        math.log10(max(spec.dataset_tokens, 1.0)) - 7.0,
        1.0,                                           # intercept
    ])


class LearnedSelector:
    """Bayesian linear regression on validated quality gain, with Thompson-sampling selection."""

    def __init__(self, prior_var: float = 0.01, noise_var: float = 0.0004, seed: int = 0,
                 prior_mean: Optional[np.ndarray] = None):
        self.prior_var, self.noise_var = prior_var, noise_var
        self.rng = np.random.default_rng(seed)
        self.d: Optional[int] = None
        self.P = None                  # posterior precision
        self.b = None                  # precision-weighted mean (P @ m)
        self.n = 0
        self._prior_mean = prior_mean

    def _init(self, d: int) -> None:
        self.d = d
        self.P = np.eye(d) / self.prior_var
        m0 = np.zeros(d) if self._prior_mean is None else np.asarray(self._prior_mean, float)
        self.b = self.P @ m0

    @property
    def mean(self) -> np.ndarray:
        return np.linalg.solve(self.P, self.b)

    @property
    def cov(self) -> np.ndarray:
        return np.linalg.inv(self.P)

    def update(self, x: np.ndarray, y: float) -> None:
        """One validated observation: gain y for features x. Closed-form conjugate update."""
        if self.d is None:
            self._init(len(x))
        self.P += np.outer(x, x) / self.noise_var
        self.b += x * y / self.noise_var
        self.n += 1

    def predict(self, x: np.ndarray) -> Tuple[float, float]:
        """Posterior predictive mean and std of quality gain."""
        if self.d is None:
            self._init(len(x))
        mu = float(x @ self.mean)
        var = float(x @ self.cov @ x) + self.noise_var
        return mu, math.sqrt(var)

    def sample_w(self) -> np.ndarray:
        return self.rng.multivariate_normal(self.mean, self.cov)

    def select(self, plans: Sequence, spec, budget_left: float, n_seeds: int) -> Tuple[Optional[object], str]:
        """Thompson sampling over budget-feasible plans. Returns (plan, mode)."""
        feas = [p for p in plans if n_seeds * p.est_cost_usd * (1 + p.failure_risk) <= budget_left]
        if not feas:
            return None, "none"
        X = np.array([features(p, spec) for p in feas])
        if self.d is None:
            self._init(X.shape[1])
        w = self.sample_w()
        best, best_u = None, -math.inf
        for p, x in zip(feas, X):
            g = float(x @ w)
            if g <= 0:
                continue
            u = (1 - p.failure_risk) * g / max(n_seeds * p.est_cost_usd * (1 + 0.5 * p.failure_risk), 1e-6)
            if u > best_u:
                best, best_u = p, u
        if best is None:
            # Every candidate drew gain <= 0 this round. Keep learning rather than stall:
            # pick the plan most likely to have positive gain per dollar.
            best = max(feas, key=lambda p: self.predict(features(p, spec))[0] /
                       max(self.predict(features(p, spec))[1], 1e-9))
        greedy = max(feas, key=lambda p: (1 - p.failure_risk) * max(self.predict(features(p, spec))[0], 0)
                     / max(n_seeds * p.est_cost_usd * (1 + 0.5 * p.failure_risk), 1e-6))
        return best, ("thompson_exploit" if best is greedy else "thompson_explore")

    def observe(self, plan, spec, quality_gain: float) -> None:
        self.update(features(plan, spec), quality_gain)

    # Plain-data persistence (numbers only), so you choose where and whether it is kept.
    def state(self) -> Dict:
        return {"P": None if self.P is None else self.P.tolist(),
                "b": None if self.b is None else self.b.tolist(), "n": self.n,
                "prior_var": self.prior_var, "noise_var": self.noise_var}

    @classmethod
    def from_state(cls, st: Dict, seed: int = 0) -> "LearnedSelector":
        s = cls(st["prior_var"], st["noise_var"], seed)
        if st["P"] is not None:
            s.P, s.b, s.d = np.array(st["P"]), np.array(st["b"]), len(st["b"])
        s.n = st["n"]
        return s


# --------------------------------------------------------- benchmark
WORLDS = {
    # Priors roughly right: DPO and IPO nearly tied per dollar, DPO favoured by the priors.
    "priors_right": {"dpo": 0.050, "ipo": 0.080, "kto": 0.030, "sft_lora": 0.012, "qlora": 0.025},
    # Priors wrong: on this workload full DPO barely helps and QLoRA is the real winner.
    "priors_wrong": {"dpo": 0.010, "ipo": 0.015, "kto": 0.020, "sft_lora": 0.012, "qlora": 0.050},
}


def simulate_world(name: str = "priors_right") -> Dict[str, float]:
    """Hidden ground-truth mean gain per operator, unknown to both selectors."""
    return WORLDS[name]


def regret_benchmark(rounds: int = 60, seeds: Sequence[int] = range(10), noise_sd: float = 0.02,
                     world: str = "priors_right") -> Dict:
    """Run the old epsilon-greedy prior selector and the learned selector side by side on the
    same simulated sequence of jobs. Reward = realised gain per dollar. Returns mean cumulative
    regret vs. the oracle (the true best plan every round)."""
    import posttrain_agent as pa

    spec = pa.WorkloadSpec("Llama-3-8B", 8.0, "prefs", 20_000_000, "win_rate", 0.70, 0.66, 150.0,
                           6 * 3600, 1e9, (42,), "base")
    pool = pa.GpuPool("H100-80GB-SXM", 8, 80.0, "NVLink", True, 3.0)
    reg = [{"operator": o, "default_hparams": {"lr": 1.5e-5, "beta": 0.1, "max_seq_len": 4096},
            "fp8_ok": o == "dpo"} for o in ("dpo", "ipo", "kto", "sft_lora", "qlora")]
    pol = pa.ReliabilityPolicy()
    est = pa.CostAndPerformanceEstimator()
    plans = [est.score_plan(p, spec, pool, pol) for p in pa.generate_candidate_plans(spec, pool, reg, pol)]
    truth = simulate_world(world)
    value = {p.plan_id: truth[p.operator] / p.est_cost_usd for p in plans}
    best_v = max(value.values())

    curves = {"epsilon_greedy_prior": np.zeros(rounds), "learned_thompson": np.zeros(rounds)}
    picks = {k: {} for k in curves}
    for s in seeds:
        world = np.random.default_rng(1000 + s)
        noise = world.normal(0, noise_sd, (rounds, len(plans)))
        rng = random.Random(s)
        sel = LearnedSelector(seed=s)
        reg_e = reg_t = 0.0
        for t in range(rounds):
            pe, _ = pa.select_plan(plans, 1e9, 1, rng, pol.exploration_eps)
            reg_e += best_v - value[pe.plan_id]
            pt, _ = sel.select(plans, spec, 1e9, 1)
            reg_t += best_v - value[pt.plan_id]
            y = truth[pt.operator] + noise[t, plans.index(pt)]
            sel.observe(pt, spec, y)
            curves["epsilon_greedy_prior"][t] += reg_e
            curves["learned_thompson"][t] += reg_t
            if t >= rounds - 10:
                picks["epsilon_greedy_prior"][pe.operator] = picks["epsilon_greedy_prior"].get(pe.operator, 0) + 1
                picks["learned_thompson"][pt.operator] = picks["learned_thompson"].get(pt.operator, 0) + 1
    n = len(list(seeds))
    return {"rounds": rounds, "n_seeds": n,
            "cum_regret": {k: (v / n).tolist() for k, v in curves.items()},
            "late_picks": picks,
            "true_best": max(plans, key=lambda p: value[p.plan_id]).operator,
            "prior_best": max(plans, key=lambda p: pa.plan_utility(p, 1)).operator,
            "value_per_dollar": {p.operator: value[p.plan_id] for p in plans}}


if __name__ == "__main__":
    for world in WORLDS:
        r = regret_benchmark(rounds=100, world=world)
        print(f"[{world}] true best: {r['true_best']}   hand-set priors favour: {r['prior_best']}")
        for k, v in r["cum_regret"].items():
            print(f"  {k:<22} cumulative regret after {r['rounds']} jobs: {v[-1]:.4f}")
        for k, v in r["late_picks"].items():
            print(f"  last 10 jobs x {r['n_seeds']} seeds, {k}: {dict(sorted(v.items(), key=lambda kv: -kv[1]))}")
        print()
