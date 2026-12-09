"""Tests the TRL wiring without torch/GPU: a stand-in trainer drives the same hooks that
trl_adapter's HF TrainerCallback forwards to (log, evaluate, save, preemption, OOM)."""
import os
import shutil
import sys
import tempfile
import time
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import posttrain_agent as pa  # noqa: E402
import trl_adapter as ta  # noqa: E402


def _busy(s):
    t = time.perf_counter()
    while time.perf_counter() - t < s:
        pass


class FakeTrainer:
    """Mimics HF Trainer's callback order: on_log every 10 steps, evaluate at eval_steps,
    save at save_steps, preemption check at each step end."""

    def __init__(self, plan, out, hooks, oom_at=None, acc=0.9):
        self.plan, self.out, self.hooks, self.oom_at, self.acc = plan, out, hooks, oom_at, acc

    def _metrics(self, step):
        return {"eval_rewards/accuracies": 0.5 + (self.acc - 0.5) * step / self.plan.total_steps}

    def train(self, resume_from_checkpoint=None):
        start = int(resume_from_checkpoint.rsplit("-", 1)[1]) if resume_from_checkpoint else 0
        for step in range(start + 1, self.plan.total_steps + 1):
            if self.oom_at and step == self.oom_at:
                self.oom_at = None
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            _busy(0.0004)
            if step % 10 == 0:
                self.hooks.on_log(step, {"loss": 0.69 - 0.3 * step / self.plan.total_steps, "grad_norm": 0.8})
            if step % self.plan.eval_cadence_steps == 0:
                _busy(0.05)
                self.hooks.on_evaluate(step, self._metrics(step))
            if step % self.plan.checkpoint_interval_steps == 0:
                os.makedirs(os.path.join(self.out, "checkpoint-%d" % step), exist_ok=True)
                self.hooks.pause_clock()
            if self.hooks.check_preempt(step) or self.hooks.should_stop():
                return

    def evaluate(self):
        self.hooks.on_evaluate(self.plan.total_steps, self._metrics(self.plan.total_steps))


SPEC = pa.WorkloadSpec("Qwen2.5-0.5B", 0.5, "prefs", 2_000_000, "eval_rewards/accuracies", 0.70, 0.50,
                       150.0, 3600, 120.0, (42, 1337, 2026), "hf://Qwen/Qwen2.5-0.5B-Instruct")
POOL = pa.GpuPool("H100-80GB-SXM", 1, 80.0, "NVLink", False, 3.0)
REG = [{"operator": "dpo", "default_hparams": {"beta": 0.1, "lr": 5e-6, "max_seq_len": 1024}, "total_steps": 400}]
POL = pa.ReliabilityPolicy(backoff_base_s=0.0, backoff_max_s=0.0, exploration_eps=0.0)


def EXTRAS(model, tok):
    return {"pass_rate": 0.98, "regression_rate": 0.01, "safety_checks_passed": True, "p95_ms": 90.0,
            "kl_per_token": 0.3, "entropy_ratio": 0.9}


def _run(extra=EXTRAS, preempt_step=None, oom_at=None):
    work = tempfile.mkdtemp()
    calls = {"n": 0}

    def factory(plan, seed, out, hooks):
        calls["n"] += 1
        oom = oom_at if (seed == 42 and calls["n"] == 1) else None
        return FakeTrainer(plan, out, hooks, oom_at=oom), None, 5e8

    pc = None
    if preempt_step:
        c = {"k": 0}

        def pc():
            c["k"] += 1
            return c["k"] == preempt_step

    op = ta.TRLOperator(factory, extra_evals_fn=extra, work_dir=work, preempt_check=pc, mem_fn=lambda: 40.0)
    try:
        return pa.run_agent_loop(SPEC, POOL, REG, POL, op.stream_fn, op.eval_fn)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_happy_path_completes_with_real_eval_metric():
    out = _run()
    assert out["status"] == "COMPLETED"
    assert out["run_card"]["reproducibility"]["seed_scores"] == [0.9, 0.9, 0.9]
    assert out["run_card"]["failures"] == []        # eval/save pauses must not look like slowdowns


def test_missing_safety_evals_fail_closed():
    out = _run(extra=None)
    assert out["status"] == "ESCALATED" and out["reason"] == "human_review:safety_fail"


def test_preemption_resumes_from_trl_checkpoint():
    out = _run(preempt_step=250)
    f = out["run_card"]["failures"]
    assert out["status"] == "COMPLETED"
    assert [(x["category"], x["restored_step"]) for x in f] == [("spot_preemption", 200)]


def test_cuda_oom_is_reported_as_memory_pressure():
    out = _run(oom_at=130)
    assert out["status"] == "COMPLETED"
    assert out["run_card"]["failures"][0]["category"] == "oom_or_mem_pressure"


def test_plan_maps_to_trl_config():
    plan = pa.generate_candidate_plans(SPEC, POOL, REG, POL)[0]
    kw = ta.plan_to_config_kwargs(plan, 42, "out")
    assert kw["loss_type"] == "sigmoid" and kw["beta"] == 0.1 and kw["max_steps"] == 400
    assert kw["report_to"] == "none" and kw["seed"] == 42
    ipo = replace(plan, operator="ipo")
    assert ta.plan_to_config_kwargs(ipo, 1, "o")["loss_type"] == "ipo"
    sft = replace(plan, operator="qlora", hyperparams={})
    assert "packing" in ta.plan_to_config_kwargs(sft, 1, "o")


def test_kto_maps_to_kto_trainer_config():
    plan = pa.generate_candidate_plans(SPEC, POOL, REG, POL)[0]
    kto = replace(plan, operator="kto", hyperparams={"beta": 0.2, "undesirable_weight": 0.25})
    assert ta.objective(kto) == "kto"
    kw = ta.plan_to_config_kwargs(kto, 7, "o")
    assert kw["beta"] == 0.2 and kw["undesirable_weight"] == 0.25 and "loss_type" not in kw
    lora_kto = replace(plan, operator="qlora", hyperparams={"objective": "kto"})
    assert ta.objective(lora_kto) == "kto"


def test_unknown_operator_is_rejected():
    plan = pa.generate_candidate_plans(SPEC, POOL, REG, POL)[0]
    try:
        ta.objective(replace(plan, operator="rl_lite", hyperparams={}))
    except NotImplementedError:
        return
    raise AssertionError("unmapped operator should raise NotImplementedError")
