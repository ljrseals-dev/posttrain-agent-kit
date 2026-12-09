import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import learned_selector as ls  # noqa: E402
import posttrain_agent as pa  # noqa: E402


def test_posterior_recovers_linear_truth():
    rng = np.random.default_rng(0)
    w_true = rng.normal(0, 0.05, 6)
    s = ls.LearnedSelector(prior_var=1.0, noise_var=1e-4)
    for _ in range(400):
        x = rng.normal(0, 1, 6)
        s.update(x, float(x @ w_true) + rng.normal(0, 0.01))
    assert np.abs(s.mean - w_true).max() < 0.005
    mu, sd = s.predict(np.ones(6))
    assert abs(mu - w_true.sum()) < 0.02 and sd < 0.02


def test_beats_fixed_priors_when_priors_are_wrong():
    r = ls.regret_benchmark(rounds=60, seeds=range(5), world="priors_wrong")
    assert r["true_best"] == "qlora" and r["prior_best"] == "dpo"
    assert r["cum_regret"]["learned_thompson"][-1] < 0.25 * r["cum_regret"]["epsilon_greedy_prior"][-1]
    assert r["late_picks"]["learned_thompson"].get("qlora", 0) >= 40      # of 50 late picks


def test_learns_only_from_gate_passing_runs():
    spec = pa.WorkloadSpec("m", 8.0, "d", 20_000_000, "w", 0.70, 0.66, 150.0, 21600, 120.0,
                           (42, 1337, 2026), "s3://base")
    pool = pa.GpuPool("H100-80GB-SXM", 8, 80.0, "NV", True, 3.0)
    reg = [{"operator": o, "default_hparams": {"lr": 1.5e-5, "beta": 0.1}} for o in ("dpo", "ipo", "qlora")]
    pol = pa.ReliabilityPolicy(backoff_base_s=0.0, backoff_max_s=0.0)

    def stream(plan, seed, resume, attempt):
        for st in range(resume + 10, plan.total_steps + 1, 10):
            yield pa.TelemetryTick(st, st * 1.5, 1.2 - st * 1e-4, 0.7, 4800, 460.0, 64.0)

    def ev(p95):
        return lambda uri, seed, step: {"step": step, "score": 0.74, "pass_rate": 0.98, "regression_rate": 0.01,
                                        "safety_checks_passed": True, "p95_ms": p95,
                                        "kl_per_token": 0.3, "entropy_ratio": 0.9}

    sel = ls.LearnedSelector(seed=0)
    assert pa.run_agent_loop(spec, pool, reg, pol, stream, ev(118.0), selector=sel)["status"] == "COMPLETED"
    assert sel.n == 1
    assert pa.run_agent_loop(spec, pool, reg, pol, stream, ev(500.0), selector=sel)["status"] == "GATES_FAILED"
    assert sel.n == 1                        # a gate failure teaches nothing


def test_state_roundtrip_is_numbers_only():
    s = ls.LearnedSelector(seed=1)
    s.update(np.ones(4), 0.05)
    st = s.state()
    assert set(st) == {"P", "b", "n", "prior_var", "noise_var"}
    t = ls.LearnedSelector.from_state(st)
    assert np.allclose(t.mean, s.mean) and t.n == 1
