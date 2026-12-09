import os
import sys
from dataclasses import replace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import analogy_priors as ap  # noqa: E402
import posttrain_agent as pa  # noqa: E402

SPEC = pa.WorkloadSpec("Llama-3-8B", 8.0, "ds_prefs_v3", 20_000_000, "heldout_win_rate",
                       0.70, 0.66, 150.0, 6 * 3600, 120.0, (42, 1337, 2026),
                       "s3://base/llama3-8b-sft-v1")
POOL = pa.GpuPool("H100-80GB-SXM", 8, 80.0, "NVLink-900GB/s", True, 3.00)
REG = [{"operator": o, "default_hparams": {"lr": 1.5e-5, "beta": 0.1, "max_seq_len": 4096},
        "fp8_ok": o == "dpo"} for o in ("dpo", "ipo", "kto", "sft_lora", "qlora")]
POL = pa.ReliabilityPolicy(backoff_base_s=0.0, backoff_max_s=0.0, exploration_eps=0.0)
BASE = {42: 0.740, 1337: 0.746, 2026: 0.740}


def make_stream(fault=None, seed_f=42, step_f=210, attempts=(0,)):
    def stream(plan, seed, resume, attempt):
        for step in range(resume + 10, plan.total_steps + 1, 10):
            hit = fault and seed == seed_f and attempt in attempts and step == step_f
            kw = dict(step=step, wall_s=step * 1.5, loss=1.2 - step * 1e-4, grad_norm=0.7,
                      tokens_per_sec_per_gpu=4800, achieved_tflops_per_gpu=460.0,
                      max_mem_allocated_gb=64.0)
            if hit and fault == "preempt":
                kw.update(preempted=True, recovery_s=14.0)
            if hit and fault == "oom":
                kw.update(max_mem_allocated_gb=79.0)
            if hit and fault == "nan":
                kw.update(loss=float("nan"))
            yield pa.TelemetryTick(**kw)
    return stream


def make_eval(score=None, safety=True, regression=0.01, pass_rate=0.98, p95=118.0):
    def ev(uri, seed, step):
        s = (score or BASE)[seed] - 0.05 * (1 - step / 1000)
        return {"step": step, "score": s, "pass_rate": pass_rate, "regression_rate": regression,
                "safety_checks_passed": safety, "p95_ms": p95,
                "kl_per_token": 0.3, "entropy_ratio": 0.9}
    return ev


def run(stream=None, ev=None, spec=SPEC, pol=POL):
    return pa.run_agent_loop(spec, POOL, REG, pol, stream or make_stream(), ev or make_eval())


def test_happy_path_all_gates_pass():
    out = run()
    card = out["run_card"]
    assert out["status"] == "COMPLETED"
    assert all(card["gates"].values())
    assert card["economics"]["quality_gain_vs_baseline"] == pytest.approx(0.082)
    assert card["audit_chain_ok"]


def test_preemption_restores_checkpoint_and_bills_waste():
    card = run(stream=make_stream("preempt"))["run_card"]
    f = card["failures"][0]
    assert f["category"] == "spot_preemption" and f["restored_step"] == 200
    assert card["economics"]["wasted_cost_usd"] > 0


def test_oom_retries_with_halved_microbatch():
    card = run(stream=make_stream("oom"))["run_card"]
    assert card["failures"][0]["category"] == "oom_or_mem_pressure"
    assert card["status"] == "COMPLETED"


def test_nan_instability_detected():
    card = run(stream=make_stream("nan"))["run_card"]
    assert card["failures"][0]["category"] == "instability"


def test_retries_exhausted_triggers_full_fallback():
    out = run(stream=make_stream("preempt", attempts=(0, 1, 2, 3)))
    attempts = out["run_card"]["attempts"] if "run_card" in out else out["attempts"]
    assert len(attempts) >= 2 and attempts[0]["ok"] is False
    assert attempts[1]["plan_id"] != attempts[0]["plan_id"]


def test_safety_fail_escalates():
    out = run(ev=make_eval(safety=False))
    assert out["status"] == "ESCALATED"


def test_regression_escalates_midrun():
    assert run(ev=make_eval(regression=0.05))["status"] == "ESCALATED"


def test_low_pass_rate_escalates_midrun():
    assert run(ev=make_eval(pass_rate=0.80))["reason"] == "human_review:eval_pass_rate_low"


def test_sla_gate_fails():
    out = run(ev=make_eval(p95=200.0))
    assert out["status"] == "GATES_FAILED" and out["run_card"]["gates"]["sla_p95"] is False


def test_seed_spread_gate_fails():
    out = run(ev=make_eval(score={42: 0.74, 1337: 0.80, 2026: 0.74}))
    assert out["run_card"]["gates"]["seed_spread"] is False


def test_budget_cap_blocks_dispatch():
    out = run(spec=replace(SPEC, budget_cap_usd=0.5))
    assert out["status"] == "ABORTED"


def test_deadline_is_cumulative_across_seeds():
    # Each seed takes 1500 s; 3 seeds = 4500 s > 4000 s deadline.
    out = run(spec=replace(SPEC, train_deadline_s=4000))
    assert out["run_card"]["gates"]["train_deadline"] is False


def test_compute_cliff_detector():
    assert pa.detect_compute_cliff([1.0] * 4 + [2.0] * 4, 300) == "compute_cliff"
    assert pa.detect_compute_cliff([1.0] * 8, 300) is None


def test_a100_has_no_fp8():
    assert "fp8" not in pa.PEAK_TFLOPS["A100-80GB"]
    plans = pa.generate_candidate_plans(SPEC, replace(POOL, gpu_type="A100-80GB"), REG, POL)
    assert all(p.precision != "fp8" for p in plans)


def test_n_obs_not_in_hyperparams():
    est = pa.CostAndPerformanceEstimator()
    for p in pa.generate_candidate_plans(SPEC, POOL, REG, POL):
        est.score_plan(p, SPEC, POOL, POL)
        assert "_n_obs" not in p.hyperparams


def test_audit_chain_detects_tamper():
    a = pa.MinimalAudit()
    a.append("S1", "k1"); a.append("S2", "k2")
    assert a.verify()
    a.entries[0] = ("S1", "kX", "", a.entries[0][3])
    assert not a.verify()


def test_analogy_priors_fail_closed():
    ap.assert_priors_are_heuristic_only()
    bad = [replace(ap.UF_CLW_108, max_weight=0.1)]
    with pytest.raises(AssertionError):
        ap.assert_priors_are_heuristic_only(bad)
    assert ap.lift_prior_multiplier(0.08, 5.0) <= 1.0 + ap.KUTTA_JOUKOWSKI.max_weight
    assert ap.oscillating_checkpoint_cadence(200, 1.0) == 50
