"""trl_adapter.py: run the scheduler's plans as real Hugging Face TRL training jobs.

    op = TRLOperator(hf_trainer_factory(model_name, train_ds, eval_ds), extra_evals_fn=my_evals)
    posttrain_agent.run_agent_loop(spec, pool, registry, policy, op.stream_fn, op.eval_fn)

What maps to what
  plan.operator   dpo / ipo           -> trl.DPOTrainer (loss_type sigmoid / ipo)
                  sft                 -> trl.SFTTrainer
                  sft_lora / lora     -> SFTTrainer + LoRA (peft)
                  qlora               -> SFTTrainer + 4-bit NF4 base + LoRA
                  kto                 -> trl.KTOTrainer (unpaired {"prompt","completion","label"} data)
                  hyperparams["objective"] = "dpo" | "kto" makes a LoRA/QLoRA plan use that loss.
  checkpoints     TRL's output_dir/checkpoint-N; resume uses the newest one <= resume_step
  telemetry       a TrainerCallback turns each log line into a TelemetryTick
  evals           TRL's eval metrics at eval_steps; held-out score defaults to
                  eval_rewards/accuracies (DPO) or eval_mean_token_accuracy (SFT)
  preemption      optional preempt_check() polled every step; on notice it saves, stops,
                  and reports preempted=True so the scheduler restores and retries
  OOM             torch.cuda.OutOfMemoryError is reported as memory pressure

Safety, regression, latency and collapse are NOT something TRL measures. Pass extra_evals_fn(model,
tokenizer) -> {"pass_rate", "regression_rate", "safety_checks_passed", "p95_ms",
"kl_per_token", "entropy_ratio"}. Without it
the adapter fails closed (safety False), so a run cannot pass its gates by default.

Telemetry stays in-process: report_to="none" (no W&B / TensorBoard / hub uploads).
Requires: pip install -r requirements-trl.txt  (torch, transformers, trl>=0.19, peft, datasets)
"""
from __future__ import annotations

import glob
import os
import queue
import re
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

from posttrain_agent import TelemetryTick

PREF_OPS = {"dpo", "ipo"}
KTO_OPS = {"kto"}
SFT_OPS = {"sft", "sft_lora", "lora", "qlora"}
LORA_OPS = {"sft_lora", "lora", "qlora"}

FAIL_CLOSED_EXTRAS = {"pass_rate": 0.0, "regression_rate": 1.0,
                      "safety_checks_passed": False, "p95_ms": float("inf"),
                      "kl_per_token": None, "entropy_ratio": None}


# ------------------------------------------------------------ pure mapping
def objective(plan) -> str:
    obj = plan.hyperparams.get("objective")
    if obj:
        return obj
    if plan.operator in PREF_OPS:
        return "dpo"
    if plan.operator in KTO_OPS:
        return "kto"
    if plan.operator in SFT_OPS:
        return "sft"
    raise NotImplementedError(f"operator {plan.operator!r} has no TRL mapping "
                              "(supported: dpo, ipo, kto, sft, sft_lora, lora, qlora)")


def plan_to_config_kwargs(plan, seed: int, output_dir: str, max_length: int = 1024,
                          logging_steps: int = 10) -> Dict[str, Any]:
    """Scheduler plan -> keyword arguments for trl.DPOConfig / trl.SFTConfig."""
    hp = plan.hyperparams
    obj = objective(plan)
    kw = dict(
        output_dir=output_dir, seed=seed, data_seed=seed,
        learning_rate=float(hp.get("lr", 5e-6 if obj == "dpo" else 2e-5)),
        lr_scheduler_type=hp.get("lr_schedule", "cosine"),
        warmup_ratio=float(hp.get("warmup_ratio", 0.05)),
        per_device_train_batch_size=plan.micro_batch_size,
        per_device_eval_batch_size=plan.micro_batch_size,
        gradient_accumulation_steps=plan.grad_accum,
        max_steps=plan.total_steps,
        logging_steps=min(logging_steps, plan.checkpoint_interval_steps),
        save_strategy="steps", save_steps=plan.checkpoint_interval_steps, save_total_limit=3,
        eval_strategy="steps", eval_steps=plan.eval_cadence_steps,
        bf16=plan.precision in ("bf16", "fp8", "nf4_bf16"),   # fp8 runs as bf16 (needs Transformer Engine)
        gradient_checkpointing=True,
        max_grad_norm=float(hp.get("max_grad_norm", 1.0)),
        report_to="none",
        max_length=int(hp.get("max_seq_len", max_length)),
    )
    if obj == "dpo":
        kw["beta"] = float(hp.get("beta", 0.1))
        kw["loss_type"] = "ipo" if plan.operator == "ipo" else "sigmoid"
    elif obj == "kto":
        kw["beta"] = float(hp.get("beta", 0.1))
        kw["desirable_weight"] = float(hp.get("desirable_weight", 1.0))
        kw["undesirable_weight"] = float(hp.get("undesirable_weight", 1.0))
    else:
        kw["packing"] = bool(plan.sequence_packing)
    return kw


def tokens_per_step_upper_bound(plan, n_gpus: int, max_length: int = 1024) -> int:
    """Padded upper bound on tokens per optimizer step (chosen + rejected for DPO)."""
    L = int(plan.hyperparams.get("max_seq_len", max_length))
    pair = 2 if objective(plan) in ("dpo", "kto") else 1     # KTO also scores a mismatched KL completion
    return plan.micro_batch_size * plan.grad_accum * L * n_gpus * pair


def logs_to_tick(step: int, logs: Dict[str, Any], wall_s: float, dt_s: float, dsteps: int,
                 tokens_per_step: int, n_params: int, n_gpus: int, mem_gb: float) -> TelemetryTick:
    """One TRL log line -> TelemetryTick. Throughput and TFLOPS (6N per token) are upper
    bounds when tokens_per_step is the padded bound; MFU-collapse checks are relative, so that's fine."""
    loss = logs.get("loss")
    loss = float("nan") if loss is None else float(loss)
    gn = float(logs.get("grad_norm") or 0.0)
    tps = tokens_per_step * dsteps / dt_s / n_gpus if dt_s > 0 and dsteps > 0 and tokens_per_step else 0.0
    tflops = 6.0 * n_params * tps / 1e12 if n_params else 0.0
    return TelemetryTick(step=step, wall_s=wall_s, loss=loss, grad_norm=gn,
                         tokens_per_sec_per_gpu=tps, achieved_tflops_per_gpu=tflops,
                         max_mem_allocated_gb=mem_gb)


def checkpoint_at_or_before(output_dir: str, step: int) -> Optional[str]:
    best = None
    for d in glob.glob(os.path.join(output_dir, "checkpoint-*")):
        m = re.search(r"checkpoint-(\d+)$", d)
        if m and int(m.group(1)) <= step and (best is None or int(m.group(1)) > best[0]):
            best = (int(m.group(1)), d)
    return best[1] if best else None


def _cuda_peak_gb() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1e9
    except ImportError:
        pass
    return 0.0


def _is_oom(e: BaseException) -> bool:
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


# ------------------------------------------------------------ hooks
class Hooks:
    """Framework-neutral callbacks. The HF TrainerCallback below forwards to these, and test
    doubles call them directly. on_evaluate runs inside the training thread while training is
    paused, so extra_evals_fn can safely generate with the model there."""

    def __init__(self, seed: int, q: "queue.Queue", evals: Dict, cond: threading.Condition,
                 stop: threading.Event, tokens_per_step: int, n_gpus: int,
                 preempt_check: Optional[Callable[[], bool]], extra_evals_fn: Optional[Callable],
                 mem_fn: Callable[[], float] = _cuda_peak_gb):
        self.seed, self.q, self.evals, self.cond, self.stop = seed, q, evals, cond, stop
        self.tokens_per_step, self.n_gpus, self.n_params = tokens_per_step, n_gpus, 0
        self.preempt_check, self.extra_evals_fn, self.mem_fn = preempt_check, extra_evals_fn, mem_fn
        self.tokenizer = None
        self.t0 = self.last_t = time.perf_counter()
        self.last_step = 0

    def on_log(self, step: int, logs: Dict[str, Any]) -> None:
        if "loss" not in logs:               # eval / summary lines
            return
        now = time.perf_counter()
        self.q.put(("tick", logs_to_tick(step, logs, now - self.t0, now - self.last_t,
                                         step - self.last_step, self.tokens_per_step,
                                         self.n_params, self.n_gpus, self.mem_fn())))
        self.last_t, self.last_step = now, step

    def pause_clock(self) -> None:
        """Exclude eval/checkpoint time from throughput: without this the first log after every
        eval or save shows a sudden throughput drop and trips the scheduler's MFU-collapse rule."""
        self.last_t = time.perf_counter()

    def on_evaluate(self, step: int, metrics: Dict[str, Any], model: Any = None) -> None:
        extras = (self.extra_evals_fn(model, self.tokenizer) if self.extra_evals_fn
                  else dict(FAIL_CLOSED_EXTRAS, note="no extra_evals_fn: safety gates fail closed"))
        with self.cond:
            self.evals[(self.seed, step)] = {"metrics": dict(metrics), **extras}
            self.cond.notify_all()
        self.pause_clock()

    def check_preempt(self, step: int) -> bool:
        if self.preempt_check is not None and self.preempt_check():
            self.q.put(("tick", TelemetryTick(step=step, wall_s=time.perf_counter() - self.t0,
                                              loss=0.0, grad_norm=0.0, tokens_per_sec_per_gpu=0.0,
                                              achieved_tflops_per_gpu=0.0, max_mem_allocated_gb=0.0,
                                              preempted=True)))
            return True
        return False

    def should_stop(self) -> bool:
        return self.stop.is_set()


def hf_callback(hooks: Hooks):
    from transformers import TrainerCallback

    class _SchedulerCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            if logs:
                hooks.on_log(state.global_step, logs)

        def on_evaluate(self, args, state, control, metrics=None, **kw):
            if metrics is not None:
                hooks.on_evaluate(state.global_step, metrics, kw.get("model"))

        def on_save(self, args, state, control, **kw):
            hooks.pause_clock()

        def on_step_end(self, args, state, control, **kw):
            if hooks.check_preempt(state.global_step):
                control.should_save = True            # graceful notice: node still alive
                control.should_training_stop = True
            elif hooks.should_stop():
                control.should_training_stop = True
            return control

    return _SchedulerCallback()


# ------------------------------------------------------------ real trainer
def hf_trainer_factory(model_name: str, train_dataset, eval_dataset):
    """Builds a real TRL trainer per (plan, seed). Datasets use TRL's standard formats:
    DPO {"prompt", "chosen", "rejected"}; KTO {"prompt", "completion", "label"};
    SFT {"messages"} or {"text"}. For KTO, set desirable_weight / undesirable_weight in the plan's
    hyperparams so weight x count is roughly balanced (kto.balanced_weights computes this)."""

    def factory(plan, seed: int, output_dir: str, hooks: Hooks) -> Tuple[Any, Any, int]:
        import torch
        import trl
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

        set_seed(seed)
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        load: Dict[str, Any] = {"torch_dtype": torch.bfloat16}
        peft_config = None
        if plan.operator in LORA_OPS or plan.hyperparams.get("lora"):
            from peft import LoraConfig
            peft_config = LoraConfig(r=int(plan.hyperparams.get("lora_r", 16)),
                                     lora_alpha=int(plan.hyperparams.get("lora_alpha", 32)),
                                     lora_dropout=0.05, target_modules="all-linear",
                                     task_type="CAUSAL_LM")
        if plan.operator == "qlora":
            from transformers import BitsAndBytesConfig
            load["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(model_name, **load)
        n_params = sum(p.numel() for p in model.parameters())
        common = dict(model=model, train_dataset=train_dataset, eval_dataset=eval_dataset,
                      processing_class=tok, peft_config=peft_config, callbacks=[hf_callback(hooks)])
        kw = plan_to_config_kwargs(plan, seed, output_dir)
        if objective(plan) == "dpo":
            trainer = trl.DPOTrainer(ref_model=None, args=trl.DPOConfig(**kw), **common)
        elif objective(plan) == "kto":
            trainer = trl.KTOTrainer(ref_model=None, args=trl.KTOConfig(**kw), **common)
        else:
            trainer = trl.SFTTrainer(args=trl.SFTConfig(**kw), **common)
        return trainer, tok, n_params

    return factory


# ------------------------------------------------------------ operator
class TRLOperator:
    """Exposes stream_fn / eval_fn in the shape posttrain_agent.run_agent_loop expects."""

    def __init__(self, factory: Callable, *, extra_evals_fn: Optional[Callable] = None,
                 work_dir: str = "runs", n_gpus: int = 1, tokens_per_step: Optional[int] = None,
                 preempt_check: Optional[Callable[[], bool]] = None, score_key: Optional[str] = None,
                 eval_timeout_s: float = 3600.0, mem_fn: Callable[[], float] = _cuda_peak_gb):
        self.factory, self.extra_evals_fn, self.work_dir = factory, extra_evals_fn, work_dir
        self.n_gpus, self.tokens_per_step, self.preempt_check = n_gpus, tokens_per_step, preempt_check
        self.score_key, self.eval_timeout_s, self.mem_fn = score_key, eval_timeout_s, mem_fn
        self._evals: Dict[Tuple[int, int], Dict] = {}
        self._cond = threading.Condition()
        self._active: Dict[int, Tuple[Any, Any, threading.Thread, Any]] = {}
        self.last_error: Optional[BaseException] = None

    def stream_fn(self, plan, seed: int, resume_step: int, attempt: int):
        out = os.path.join(self.work_dir, f"{plan.plan_id}_s{seed}")
        q: "queue.Queue" = queue.Queue()
        stop = threading.Event()
        tps = self.tokens_per_step or tokens_per_step_upper_bound(plan, self.n_gpus)
        hooks = Hooks(seed, q, self._evals, self._cond, stop, tps, self.n_gpus,
                      self.preempt_check, self.extra_evals_fn, self.mem_fn)
        trainer, tok, n_params = self.factory(plan, seed, out, hooks)
        hooks.n_params, hooks.tokenizer = n_params, tok
        resume = checkpoint_at_or_before(out, resume_step) if resume_step > 0 else None

        def run():
            try:
                trainer.train(resume_from_checkpoint=resume)
            except Exception as e:                      # surfaced to the scheduler as telemetry
                if _is_oom(e):
                    q.put(("tick", TelemetryTick(step=hooks.last_step + 1,
                                                 wall_s=time.perf_counter() - hooks.t0, loss=0.0,
                                                 grad_norm=0.0, tokens_per_sec_per_gpu=0.0,
                                                 achieved_tflops_per_gpu=0.0,
                                                 max_mem_allocated_gb=1e9)))
                else:
                    self.last_error = e                 # stream ends early -> scheduler sees a stall
            finally:
                q.put(("done", None))

        th = threading.Thread(target=run, daemon=True)
        self._active[seed] = (trainer, tok, th, plan)
        th.start()
        try:
            while True:
                kind, payload = q.get()
                if kind == "done":
                    break
                yield payload
        finally:                                        # scheduler stopped reading: stop training too
            stop.set()
            th.join(timeout=600)

    def _score(self, metrics: Dict[str, Any], plan) -> float:
        default = {"dpo": "eval_rewards/accuracies", "kto": "eval_rewards/margins"}
        key = self.score_key or default.get(objective(plan), "eval_mean_token_accuracy")
        if key not in metrics:
            raise KeyError(f"eval metric {key!r} not found; available: {sorted(metrics)}")
        return float(metrics[key])

    def eval_fn(self, ckpt_uri: str, seed: int, step: int) -> Dict[str, Any]:
        trainer, _, th, plan = self._active[seed]
        key = (seed, step)
        with self._cond:
            if key not in self._evals and th.is_alive():
                self._cond.wait_for(lambda: key in self._evals or not th.is_alive(),
                                    timeout=self.eval_timeout_s)
            rec = self._evals.get(key)
        if rec is None:
            if th.is_alive():
                raise TimeoutError(f"no eval at step {step} within {self.eval_timeout_s}s")
            trainer.evaluate()                          # training finished: evaluate final weights
            with self._cond:
                done = [k for k in self._evals if k[0] == seed]
                rec = self._evals[max(done, key=lambda k: k[1])]
        out = {k: v for k, v in rec.items() if k != "metrics"}
        return {"step": step, "score": self._score(rec["metrics"], plan), **out}
