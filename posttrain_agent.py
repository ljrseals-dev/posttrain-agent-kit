"""Post-training scheduling agent: patched reference implementation.

Fixes applied (from both reviews):
  1  Every seed starts from the same immutable base checkpoint.
  2  The plan is locked for the whole multi-seed experiment. A fallback restarts
     ALL seeds from the base checkpoint under the new plan.
  3  Hard preemption = node already gone: restore latest periodic checkpoint at or
     before the failure step (up to one checkpoint interval of work may be redone).
     Recovery restores the latest periodic checkpoint at or before the failure
     step. It never tries to save on a dead node.
  4  Failed attempts are billed pro rata (steps actually run plus recovery time).
     Budget is checked before every dispatch.
  5  Exponential backoff with jitter (seeded, so it is reproducible).
  6  Real epsilon-greedy exploration using a seeded random draw.
  7  Quality priors are specific to each plan (historical residuals per config key).
  8  Precision-aware peak FLOPs (H100 dense: bf16 989, fp8 1979 TFLOPS).
  9  The DPO-family memory estimate includes the frozen reference model and optimizer/activations.
 10  Detects every failure class: preemption, OOM, NaN, stall, MFU collapse,
     eval regression and safety fail. Evals run on a cadence, not only at the end.
 11  Every hard gate is enforced. COMPLETED is returned only if all gates pass.
 12  Durable-style idempotency: duplicate keys return the cached result.
 13  Minimal audit trail: a hash chain of (state, idempotency key, checkpoint
     digest). No payloads, no metrics, no identifiers beyond what is needed.
     Kept in memory/local only. The caller decides retention (short is the default intent).
 14  Objective: plans with negative expected gain are infeasible. Phi is not
     combined with a gate indicator (no double-counting).
"""
from __future__ import annotations

import hashlib
import math
import random
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


# ----------------------------------------------------------------- types
class JobState(str, Enum):
    INIT = "INIT"
    PARSE_AND_VALIDATE = "PARSE_AND_VALIDATE"
    GENERATE_AND_SCORE_PLANS = "GENERATE_AND_SCORE_PLANS"
    SELECT_PLAN = "SELECT_PLAN"
    DISPATCH_JOB = "DISPATCH_JOB"
    MONITOR_STREAM = "MONITOR_STREAM"
    PAUSE_AND_CHECKPOINT = "PAUSE_AND_CHECKPOINT"
    CLASSIFY_FAILURE = "CLASSIFY_FAILURE"
    RETRY_OR_FALLBACK = "RETRY_OR_FALLBACK"
    RUN_EVALS_AND_COMPARE = "RUN_EVALS_AND_COMPARE"
    EMIT_RUN_CARD = "EMIT_RUN_CARD"
    UPDATE_PLANNER_MODEL = "UPDATE_PLANNER_MODEL"
    COMPLETED = "COMPLETED"
    ABORTED = "ABORTED"
    ESCALATED = "ESCALATED"


PEAK_TFLOPS = {  # dense, no sparsity
    "H100-80GB-SXM": {"bf16": 989.0, "fp8": 1979.0, "nf4_bf16": 989.0},
    "A100-80GB": {"bf16": 312.0, "nf4_bf16": 312.0},  # no FP8 on A100
}
PREF_OPS = {"dpo", "ipo", "kto"}       # need a frozen reference model
ADAPTER_OPS = {"lora", "sft_lora", "qlora"}


@dataclass(frozen=True)
class WorkloadSpec:
    model_family: str
    model_size_b: float
    dataset_id: str
    dataset_tokens: int               # tokens per epoch; for preference data, chosen+rejected already counted
    target_metric: str
    quality_floor: float
    baseline_score: float
    sla_p95_ms: float                 # inference latency SLA
    train_deadline_s: float           # wall-clock training deadline (separate from SLA)
    budget_cap_usd: float
    seeds: Tuple[int, ...]
    base_checkpoint_uri: str          # immutable start point for every seed


@dataclass(frozen=True)
class GpuPool:
    gpu_type: str
    gpu_count: int
    vram_gb: float
    interconnect: str
    is_spot: bool
    cost_per_gpu_hour: float


@dataclass(frozen=True)
class ReliabilityPolicy:
    max_retries: int = 3
    max_no_progress_retries: int = 2
    max_fallbacks: int = 1
    checkpoint_interval_steps: int = 200
    mem_headroom_ratio: float = 0.10
    max_regression_rate: float = 0.02
    min_eval_pass_rate: float = 0.95
    delta_seed_max: float = 0.02      # max(score) - min(score)
    max_kl_per_token: float = 1.0     # KL(policy || reference) per token, nats
    min_entropy_ratio: float = 0.5    # output entropy / reference output entropy
    grad_norm_limit: float = 20.0
    mfu_collapse_ratio: float = 0.5   # MFU < 50% of running median
    stall_timeout_s: float = 300.0
    backoff_base_s: float = 0.2
    backoff_max_s: float = 5.0
    exploration_eps: float = 0.10
    rng_seed: int = 0
    permission_scopes: Tuple[str, ...] = (
        "job:submit", "checkpoint:write", "checkpoint:read", "eval:run", "artifact:stage",
    )


@dataclass
class CandidatePlan:
    plan_id: str
    operator: str
    hyperparams: Dict[str, Any]
    parallelism: Dict[str, Any]
    precision: str
    micro_batch_size: int
    grad_accum: int
    sequence_packing: bool
    checkpoint_interval_steps: int
    eval_cadence_steps: int
    total_steps: int = 1000
    est_gpu_hours: float = 0.0
    est_cost_usd: float = 0.0          # per seed, one clean attempt
    est_peak_vram_gb: float = 0.0
    est_quality_gain: float = 0.0
    failure_risk: float = 0.0
    n_obs: int = 0                     # history observations (planner-only, never sent)

    def config_key(self, spec: WorkloadSpec, pool: GpuPool) -> Tuple:
        return (spec.model_family, self.operator, pool.gpu_type, pool.gpu_count,
                self.precision, self.sequence_packing)


@dataclass
class TelemetryTick:
    step: int
    wall_s: float
    loss: float
    grad_norm: float
    tokens_per_sec_per_gpu: float
    achieved_tflops_per_gpu: float
    max_mem_allocated_gb: float        # max across all ranks
    preempted: bool = False
    recovery_s: float = 0.0            # time lost to the failure, if any


# ----------------------------------------------------------- API boundary
class MinimalAudit:
    """Hash chain of (state, idempotency_key, checkpoint_digest). No payloads."""

    def __init__(self) -> None:
        self.entries: List[Tuple[str, str, str, str]] = []
        self._head = "0" * 16

    def append(self, state: str, idem_key: str, ckpt_digest: str = "") -> None:
        h = hashlib.sha256(f"{self._head}|{state}|{idem_key}|{ckpt_digest}".encode()).hexdigest()[:16]
        self.entries.append((state, idem_key, ckpt_digest, h))
        self._head = h

    def verify(self) -> bool:
        head = "0" * 16
        for state, key, dig, h in self.entries:
            head2 = hashlib.sha256(f"{head}|{state}|{key}|{dig}".encode()).hexdigest()[:16]
            if head2 != h:
                return False
            head = h
        return True


class PostTrainingAPIClient:
    """Black-box boundary. A token is scoped to one job, one pool and one budget cap."""

    def __init__(self, job_id: str, pool: GpuPool, budget_cap: float,
                 scopes: Tuple[str, ...], audit: MinimalAudit,
                 eval_fn: Callable[[str, int, int], Dict[str, Any]]):
        self.job_id, self.pool, self.budget_cap = job_id, pool, budget_cap
        self.scopes = set(scopes)
        self.audit = audit
        self.eval_fn = eval_fn
        self._idem: Dict[str, Any] = {}          # swap for a durable KV store in prod
        self._ckpts: Dict[str, List[Tuple[int, str]]] = {}

    def _scope(self, s: str) -> None:
        if s not in self.scopes:
            raise PermissionError(f"missing scope {s}")

    def _once(self, key: str, fn: Callable[[], Any]) -> Any:
        if key not in self._idem:
            self._idem[key] = fn()
        return self._idem[key]

    @staticmethod
    def digest(uri: str) -> str:
        return hashlib.sha256(uri.encode()).hexdigest()[:12]

    def submit_run(self, plan: CandidatePlan, seed: int, resume_uri: str, key: str) -> str:
        self._scope("job:submit")
        run_id = self._once(key, lambda: f"run_{hashlib.sha256(key.encode()).hexdigest()[:10]}")
        self.audit.append("DISPATCH_JOB", key, self.digest(resume_uri))
        return run_id

    def save_checkpoint(self, lineage: str, step: int, key: str) -> str:
        """Periodic save while the node is healthy. `lineage` = plan+seed."""
        self._scope("checkpoint:write")
        uri = self._once(key, lambda: f"s3://ckpt/{self.job_id}/{lineage}/step_{step}")
        lst = self._ckpts.setdefault(lineage, [])
        if (step, uri) not in lst:
            lst.append((step, uri))
            self.audit.append("CHECKPOINT", key, self.digest(uri))
        return uri

    def latest_checkpoint_at_or_before(self, lineage: str, step: int) -> Optional[Tuple[int, str]]:
        self._scope("checkpoint:read")
        cands = [c for c in self._ckpts.get(lineage, []) if c[0] <= step]
        return max(cands) if cands else None

    def run_eval_suite(self, run_id: str, ckpt_uri: str, seed: int, step: int, key: str) -> Dict[str, Any]:
        self._scope("eval:run")
        return self._once(key, lambda: self.eval_fn(ckpt_uri, seed, step))


# ------------------------------------------------------------- estimator
class CostAndPerformanceEstimator:
    """Roofline prior plus historical residuals per config key."""

    def __init__(self, history: Optional[List[Dict[str, Any]]] = None):
        self.history = history or []

    def _residual(self, key: Tuple, field_: str, default: float) -> Tuple[float, int]:
        vals = [h[field_] for h in self.history if h["key"] == key and field_ in h]
        return (sum(vals) / len(vals), len(vals)) if vals else (default, 0)

    def score_plan(self, plan: CandidatePlan, spec: WorkloadSpec, pool: GpuPool,
                   policy: ReliabilityPolicy, epochs: float = 1.0) -> CandidatePlan:
        n = spec.model_size_b * 1e9
        toks = spec.dataset_tokens * epochs
        if plan.operator in PREF_OPS:
            # policy fwd+bwd (6N) + frozen reference fwd (2N), on chosen+rejected
            flops = (6 * n + 2 * n) * toks   # toks already includes both sides
        elif plan.operator == "distill":
            flops = (6 * n + 2 * n) * toks
        elif plan.operator in ADAPTER_OPS:
            flops = 4 * n * toks * (1.3 if plan.operator == "qlora" else 1.0)  # no full wgrad; dequant tax
        else:
            flops = 6 * n * toks

        peak = PEAK_TFLOPS.get(pool.gpu_type, {}).get(plan.precision, 312.0) * 1e12
        key = plan.config_key(spec, pool)
        mfu_prior = 0.40 * (1.10 if plan.sequence_packing else 1.0) * (0.75 if plan.precision == "fp8" else 1.0)
        mfu, _ = self._residual(key, "mfu", mfu_prior)
        wall_s = flops / (pool.gpu_count * peak * mfu)
        gpu_h = wall_s / 3600 * pool.gpu_count

        # Memory per GPU (FSDP shards states across world_size)
        ws = max(pool.gpu_count, 1)
        wbytes = {"bf16": 2, "fp8": 2, "nf4_bf16": 0.55}.get(plan.precision, 2)  # fp8 keeps bf16 master
        weights = n * wbytes / 1e9
        if plan.operator in ADAPTER_OPS:
            states = n * 0.01 * 16 / 1e9                     # ~1% trainable params, fp32 Adam
            ref = 0.0
        else:
            states = n * 16 / 1e9 / ws                       # fp32 master + Adam m,v + grads, sharded
            weights /= ws
            ref = (n * 2 / 1e9 / ws) if plan.operator in PREF_OPS else 0.0
        seq = plan.hyperparams.get("max_seq_len", 4096)
        act = 0.002 * spec.model_size_b * plan.micro_batch_size * seq / 1024  # with act-ckpt, rough
        if plan.operator in PREF_OPS:
            act *= 2
        peak_vram = weights + states + ref + act + 3.0            # + CUDA/NCCL overhead

        hazard = 0.15 if pool.is_spot else 0.02
        spot_risk = 1 - math.exp(-hazard * wall_s / 3600)        # P(>=1 preemption)
        mem_risk = 0.30 if peak_vram > pool.vram_gb * (1 - policy.mem_headroom_ratio) else 0.02
        fail_rate, _ = self._residual(key, "failure_rate", 0.0)

        gain, n_obs = self._residual(key, "quality_gain", {
            "dpo": 0.07, "ipo": 0.06, "kto": 0.055, "sft_lora": 0.03, "qlora": 0.04,
        }.get(plan.operator, 0.02))

        plan.est_gpu_hours = round(gpu_h, 3)
        plan.est_cost_usd = round(gpu_h * pool.cost_per_gpu_hour, 2)
        plan.est_peak_vram_gb = round(peak_vram, 1)
        plan.est_quality_gain = gain
        plan.failure_risk = min(0.95, 1 - (1 - spot_risk) * (1 - mem_risk) * (1 - fail_rate))
        plan.n_obs = n_obs
        return plan


def generate_candidate_plans(spec: WorkloadSpec, pool: GpuPool,
                             registry: List[Dict[str, Any]], policy: ReliabilityPolicy) -> List[CandidatePlan]:
    plans = []
    for op in registry[:5]:
        name = op["operator"]
        if name == "qlora":
            prec = "nf4_bf16"
        elif "fp8" in PEAK_TFLOPS.get(pool.gpu_type, {}) and op.get("fp8_ok", name == "dpo"):
            prec = "fp8"
        else:
            prec = "bf16"
        plans.append(CandidatePlan(
            plan_id=f"plan_{name}_{prec}_{'packed' if op.get('packing', True) else 'unpacked'}",
            operator=name,
            hyperparams=dict(op.get("default_hparams", {})),
            parallelism={"strategy": "fsdp", "world_size": pool.gpu_count},
            precision=prec,
            micro_batch_size=8 if name == "qlora" else 4,
            grad_accum=4,
            sequence_packing=op.get("packing", True),
            checkpoint_interval_steps=policy.checkpoint_interval_steps,
            eval_cadence_steps=policy.checkpoint_interval_steps,
            total_steps=op.get("total_steps", 1000),
        ))
    return plans


# ------------------------------------------------------------- selection
def plan_utility(p: CandidatePlan, n_seeds: int, lam_cost: float = 0.0) -> float:
    """Expected feasible gain per dollar for the whole experiment.
    Plans with gain <= 0 are infeasible (avoids the 'cheaper looks worse' sign flip)."""
    if p.est_quality_gain <= 0:
        return -math.inf
    exp_cost = n_seeds * p.est_cost_usd * (1 + 0.5 * p.failure_risk)  # expected rework
    return (1 - p.failure_risk) * p.est_quality_gain / max(exp_cost, 1e-6) - lam_cost * exp_cost


def select_plan(plans: List[CandidatePlan], budget_left: float, n_seeds: int,
                rng: random.Random, eps: float, lam_cost: float = 0.0) -> Tuple[Optional[CandidatePlan], str]:
    feasible = [p for p in plans
                if n_seeds * p.est_cost_usd * (1 + p.failure_risk) <= budget_left
                and p.est_quality_gain > 0]
    if not feasible:
        return None, "none"
    if len(feasible) > 1 and rng.random() < eps:
        min_obs = min(p.n_obs for p in feasible)
        pool_ = [p for p in feasible if p.n_obs == min_obs]
        return rng.choice(pool_), "explore"
    return max(feasible, key=lambda p: plan_utility(p, n_seeds, lam_cost)), "exploit"


# --------------------------------------------------------------- monitor
def detect_anomaly(tick: TelemetryTick, pool: GpuPool, policy: ReliabilityPolicy,
                   mfu_hist: List[float], last_wall: Optional[float], plan: CandidatePlan) -> Optional[str]:
    if tick.preempted:
        return "spot_preemption"
    if tick.max_mem_allocated_gb >= pool.vram_gb * (1 - policy.mem_headroom_ratio):
        return "oom_or_mem_pressure"
    if math.isnan(tick.loss) or math.isinf(tick.loss) or tick.grad_norm > policy.grad_norm_limit:
        return "instability"
    if last_wall is not None and tick.wall_s - last_wall > policy.stall_timeout_s:
        return "stall"
    peak = PEAK_TFLOPS.get(pool.gpu_type, {}).get(plan.precision, 312.0)
    mfu = tick.achieved_tflops_per_gpu / peak
    if len(mfu_hist) >= 5:
        med = sorted(mfu_hist)[len(mfu_hist) // 2]
        if mfu < policy.mfu_collapse_ratio * med:
            return "mfu_collapse"
    mfu_hist.append(mfu)
    return None


def collapse_ok(ev: Dict[str, Any], policy: ReliabilityPolicy) -> bool:
    """Gate 10: the policy must not have drifted too far from the reference or lost its output
    diversity. Held-out preference accuracy alone rated a fully collapsed DPO policy perfect.
    Fails closed: an eval that does not report kl_per_token and entropy_ratio does not pass."""
    kl, er = ev.get("kl_per_token"), ev.get("entropy_ratio")
    if kl is None or er is None:
        return False
    return kl <= policy.max_kl_per_token and er >= policy.min_entropy_ratio


def eval_anomaly(ev: Dict[str, Any], policy: ReliabilityPolicy) -> Optional[str]:
    if not ev.get("safety_checks_passed", False):
        return "safety_fail"
    if ev["regression_rate"] > policy.max_regression_rate:
        return "eval_regression"
    if ev["pass_rate"] < policy.min_eval_pass_rate:
        return "eval_pass_rate_low"
    if ev.get("kl_per_token") is not None and ev.get("entropy_ratio") is not None \
            and not collapse_ok(ev, policy):
        return "mode_collapse"            # only when measured; missing metrics fail at the gate
    return None


def _diffs(ts: List[float]) -> List[float]:
    return [b - a for a, b in zip(ts, ts[1:])]


def detect_compute_cliff(step_times_s: List[float], stall_timeout_s: float,
                         knee_ratio: float = 1.35) -> Optional[str]:
    """Superlinear step-time growth past a knee (the 'M -> 1' analogy as a pure numbers check)."""
    if len(step_times_s) < 8:
        return None
    mid = len(step_times_s) // 2
    early = sum(step_times_s[:mid]) / mid
    late = sum(step_times_s[mid:]) / (len(step_times_s) - mid)
    return "compute_cliff" if late > knee_ratio * early else None


RETRYABLE = {"spot_preemption", "stall", "mfu_collapse", "oom_or_mem_pressure", "instability", "compute_cliff"}
# Retry-exhausted RETRYABLE classes trigger a full-experiment fallback to a lower-risk plan.
FATAL = {"safety_fail", "eval_regression", "eval_pass_rate_low"}  # quarantine + human review
# Collapse is a property of the plan (loss, beta), not of one attempt: retrying the same plan
# collapses again, so quarantine the checkpoint and restart every seed under a different plan.
REPLAN = {"mode_collapse"}


def apply_retry_mutation(plan: CandidatePlan, cls: str) -> CandidatePlan:
    """Bounded in-plan mutation that keeps checkpoint compatibility (same operator/precision)."""
    if cls in ("oom_or_mem_pressure", "compute_cliff") and plan.micro_batch_size > 1:
        return replace(plan, micro_batch_size=plan.micro_batch_size // 2, grad_accum=plan.grad_accum * 2)
    if cls == "instability":
        hp = dict(plan.hyperparams)
        hp["lr"] = hp.get("lr", 1e-5) * 0.5
        return replace(plan, hyperparams=hp)
    return plan


# ------------------------------------------------------------------ gates
def enforce_gates(seed_results: List[Dict[str, Any]], spec: WorkloadSpec,
                  policy: ReliabilityPolicy, spent: float, wall_s: float) -> Tuple[bool, Dict[str, bool]]:
    scores = [r["score"] for r in seed_results]
    checks = {
        "all_seeds_ran": len(seed_results) == len(spec.seeds),
        "quality_floor_per_seed": bool(scores) and all(s >= spec.quality_floor for s in scores),
        "eval_pass_rate": all(r["pass_rate"] >= policy.min_eval_pass_rate for r in seed_results),
        "regression_rate": all(r["regression_rate"] <= policy.max_regression_rate for r in seed_results),
        "safety": all(r["safety_checks_passed"] for r in seed_results),
        "sla_p95": all(r["p95_ms"] <= spec.sla_p95_ms for r in seed_results),
        "seed_spread": bool(scores) and (max(scores) - min(scores)) <= policy.delta_seed_max,
        "budget": spent <= spec.budget_cap_usd,
        "train_deadline": wall_s <= spec.train_deadline_s,
        "no_collapse": bool(seed_results) and all(collapse_ok(r, policy) for r in seed_results),
    }
    return all(checks.values()), checks


def reproducibility_score(scores: List[float], delta_max: float) -> float:
    """1 - spread/delta_max, clipped to [0,1]. 1.0 means identical seeds."""
    if len(scores) < 2:
        return 0.0
    return max(0.0, min(1.0, 1 - (max(scores) - min(scores)) / delta_max))


# ------------------------------------------------------------ main loop
StreamFn = Callable[[CandidatePlan, int, int, int], Iterable[TelemetryTick]]
#                  (plan, seed, resume_step, attempt) -> ticks


def run_one_seed(plan: CandidatePlan, seed: int, spec: WorkloadSpec, pool: GpuPool,
                 policy: ReliabilityPolicy, api: PostTrainingAPIClient, stream_fn: StreamFn,
                 rng: random.Random, ledger: Dict[str, float], audit: MinimalAudit) -> Dict[str, Any]:
    """Runs one seed from base. Returns {'ok':..., 'eval':..., 'failures':..., 'class':...}."""
    lineage = f"{plan.plan_id}_s{seed}"
    resume_step, resume_uri = 0, spec.base_checkpoint_uri
    cost_per_step = plan.est_cost_usd / plan.total_steps
    node_rate_s = pool.gpu_count * pool.cost_per_gpu_hour / 3600
    retries = no_progress = 0
    failures: List[Dict[str, Any]] = []
    cur = plan
    last_eval: Optional[Dict[str, Any]] = None

    while True:
        remaining = (cur.total_steps - resume_step) * cost_per_step
        if ledger["spent"] + remaining > spec.budget_cap_usd:
            return {"ok": False, "class": "budget_cap", "failures": failures}

        key = f"idem_{spec.dataset_id}_{lineage}_a{retries}_from{resume_step}"
        run_id = api.submit_run(cur, seed, resume_uri, key)

        mfu_hist: List[float] = []
        step_times: List[float] = []
        token_times: List[float] = []
        last_wall, last_step, anomaly, fail_tick = None, resume_step, None, None
        seg_start_wall = None
        for tick in stream_fn(cur, seed, resume_step, retries):
            if seg_start_wall is None:
                seg_start_wall = tick.wall_s - 1e-9
            anomaly = detect_anomaly(tick, pool, policy, mfu_hist, last_wall, cur)
            if anomaly:
                fail_tick = tick
                break
            ledger["spent"] += (tick.step - last_step) * cost_per_step
            ledger["wall_s"] = ledger["wall_base"] + (tick.wall_s - seg_start_wall)
            last_step, last_wall = tick.step, tick.wall_s
            # Per-token time from reported throughput excludes eval/checkpoint pauses; raw
            # wall-clock gaps are the fallback when a trainer reports no throughput.
            if tick.tokens_per_sec_per_gpu > 0:
                token_times.append(1.0 / tick.tokens_per_sec_per_gpu)
                series = token_times
            else:
                step_times.append(tick.wall_s)
                series = _diffs(step_times)
            if detect_compute_cliff(series, policy.stall_timeout_s):
                anomaly, fail_tick = "compute_cliff", tick
                break
            if tick.step % cur.checkpoint_interval_steps == 0:
                api.save_checkpoint(lineage, tick.step, f"idem_ck_{lineage}_{tick.step}")
            if tick.step % cur.eval_cadence_steps == 0:     # independent of checkpoint cadence
                ck = api.latest_checkpoint_at_or_before(lineage, tick.step)
                if ck:
                    ev = api.run_eval_suite(run_id, ck[1], seed, ck[0], f"idem_ev_{lineage}_{ck[0]}")
                    last_eval = ev
                    ea = eval_anomaly(ev, policy)
                    if ea:
                        audit.append("QUARANTINE", f"idem_q_{lineage}_{ck[0]}", api.digest(ck[1]))
                        failures.append({"step": tick.step, "category": ea, "action": "quarantine"})
                        return {"ok": False, "class": ea, "failures": failures}
            if tick.step >= cur.total_steps:
                break

        ledger["wall_base"] = ledger["wall_s"]
        if anomaly is None:
            if last_step < cur.total_steps:
                anomaly, fail_tick = "stall", None   # stream ended early
            else:
                final = api.save_checkpoint(lineage, cur.total_steps, f"idem_ck_{lineage}_final")
                ev = last_eval if last_eval and last_eval.get("step") == cur.total_steps else \
                    api.run_eval_suite(run_id, final, seed, cur.total_steps, f"idem_ev_{lineage}_final")
                ea = eval_anomaly(ev, policy)
                if ea:
                    failures.append({"step": cur.total_steps, "category": ea, "action": "quarantine"})
                    return {"ok": False, "class": ea, "failures": failures}
                return {"ok": True, "eval": ev, "failures": failures, "final_ckpt": final}

        # --- PAUSE_AND_CHECKPOINT -> CLASSIFY -> RETRY (restore, never save on dead node)
        fail_step = fail_tick.step if fail_tick else last_step
        if fail_tick:
            ledger["spent"] += max(0, fail_tick.step - last_step) * cost_per_step
            ledger["spent"] += fail_tick.recovery_s * node_rate_s          # wasted GPU time
        restored = api.latest_checkpoint_at_or_before(lineage, fail_step)
        new_step, new_uri = restored if restored else (0, spec.base_checkpoint_uri)
        audit.append("RESTORE", f"idem_rs_{lineage}_{fail_step}_a{retries}", api.digest(new_uri))
        failures.append({"step": fail_step, "category": anomaly, "restored_step": new_step,
                         "action": "restore_and_retry"})

        no_progress = no_progress + 1 if new_step <= resume_step else 0
        retries += 1
        if retries > policy.max_retries or no_progress > policy.max_no_progress_retries:
            return {"ok": False, "class": anomaly, "failures": failures}

        cur = apply_retry_mutation(cur, anomaly)
        resume_step, resume_uri = new_step, new_uri
        delay = min(policy.backoff_max_s, policy.backoff_base_s * 2 ** (retries - 1))
        time.sleep(delay + rng.uniform(0, delay * 0.25))                   # jitter


def run_agent_loop(spec: WorkloadSpec, pool: GpuPool, registry: List[Dict[str, Any]],
                   policy: ReliabilityPolicy, stream_fn: StreamFn,
                   eval_fn: Callable[[str, int, int], Dict[str, Any]],
                   history: Optional[List[Dict[str, Any]]] = None,
                   selector: Optional[Any] = None) -> Dict[str, Any]:
    """selector: optional learned selector (learned_selector.LearnedSelector). If given, it picks
    the first plan by Thompson sampling and learns from the run, but only if every hard gate passes.
    Fallback plans are still chosen greedily by the estimator."""
    audit = MinimalAudit()
    rng = random.Random(policy.rng_seed)
    job_id = f"job_{hashlib.sha256((spec.dataset_id + spec.base_checkpoint_uri).encode()).hexdigest()[:8]}"
    api = PostTrainingAPIClient(job_id, pool, spec.budget_cap_usd, policy.permission_scopes, audit, eval_fn)
    estimator = CostAndPerformanceEstimator(history)

    audit.append(JobState.PARSE_AND_VALIDATE.value, job_id)
    if (spec.budget_cap_usd <= 0 or pool.gpu_count <= 0 or not spec.seeds
            or not spec.base_checkpoint_uri or len(set(spec.seeds)) != len(spec.seeds)):
        return {"status": JobState.ABORTED.value, "reason": "invalid_spec_or_budget"}

    plans = [estimator.score_plan(p, spec, pool, policy)
             for p in generate_candidate_plans(spec, pool, registry, policy)]
    ledger = {"spent": 0.0, "wall_s": 0.0, "wall_base": 0.0}
    tried: set = set()
    attempts_log: List[Dict[str, Any]] = []
    all_failures: List[Dict[str, Any]] = []      # across every plan tried, for the run card

    for fallback_idx in range(policy.max_fallbacks + 1):
        avail = [p for p in plans if p.plan_id not in tried]
        if selector is not None and fallback_idx == 0:
            selected, mode = selector.select(avail, spec, spec.budget_cap_usd - ledger["spent"], len(spec.seeds))
        else:
            selected, mode = select_plan(avail, spec.budget_cap_usd - ledger["spent"],
                                         len(spec.seeds), rng, policy.exploration_eps if fallback_idx == 0 else 0.0)
        if selected is None:
            return {"status": JobState.ABORTED.value, "reason": "no_feasible_plan_within_budget",
                    "spent_usd": round(ledger["spent"], 2), "attempts": attempts_log}
        tried.add(selected.plan_id)
        audit.append(JobState.SELECT_PLAN.value, selected.plan_id)

        seed_results, failures, ok, fail_cls = [], [], True, None
        for seed in spec.seeds:                               # every seed from BASE, same plan
            r = run_one_seed(selected, seed, spec, pool, policy, api, stream_fn, rng, ledger, audit)
            failures += [{"seed": seed, **f} for f in r["failures"]]
            all_failures.extend({"plan_id": selected.plan_id, "seed": seed, **f} for f in r["failures"])
            if not r["ok"]:
                ok, fail_cls = False, r["class"]
                break
            seed_results.append({**r["eval"], "seed": seed})
        attempts_log.append({"plan_id": selected.plan_id, "mode": mode, "ok": ok, "class": fail_cls})

        if not ok:
            if fail_cls in FATAL:
                audit.append(JobState.ESCALATED.value, selected.plan_id)
                return {"status": JobState.ESCALATED.value, "reason": f"human_review:{fail_cls}",
                        "failures": failures, "spent_usd": round(ledger["spent"], 2)}
            if fail_cls in REPLAN:
                continue                  # tried plan is excluded via `tried`; pick another
            if fail_cls in RETRYABLE:
                # Fallback = restart the WHOLE experiment under a lower-risk plan, from base.
                plans = [p for p in plans if p.failure_risk < selected.failure_risk]
                continue
            return {"status": JobState.ABORTED.value, "reason": fail_cls, "failures": failures,
                    "spent_usd": round(ledger["spent"], 2)}

        # --- RUN_EVALS_AND_COMPARE / gates
        passed, gates = enforce_gates(seed_results, spec, policy, ledger["spent"], ledger["wall_s"])
        scores = [r["score"] for r in seed_results]
        mean = sum(scores) / len(scores)
        var = sum((x - mean) ** 2 for x in scores) / max(len(scores) - 1, 1)
        gain = mean - spec.baseline_score
        succ_cost = len(spec.seeds) * selected.est_cost_usd
        card = {
            "run_card_version": "1.1.0",
            "job_id": job_id,
            "status": JobState.COMPLETED.value if passed else "GATES_FAILED",
            "baseline_ref": {"score": spec.baseline_score, "source": "internal_heldout_eval",
                             "note": "Held-out evals only; download counts are not evidence."},
            "selected_plan": {"plan_id": selected.plan_id, "operator": selected.operator,
                              "precision": selected.precision, "selection_mode": mode,
                              "est_peak_vram_gb": selected.est_peak_vram_gb},
            "reproducibility": {"seeds": list(spec.seeds), "seed_scores": scores,
                                "seed_mean": round(mean, 4), "seed_std": round(math.sqrt(var), 4),
                                "seed_variance": round(var, 6),
                                "reproducibility_score": round(reproducibility_score(scores, policy.delta_seed_max), 3),
                                "base_checkpoint": spec.base_checkpoint_uri},
            "economics": {"total_cost_usd": round(ledger["spent"], 2),
                          "cost_per_seed_run_usd": round(ledger["spent"] / len(scores), 2),
                          "wasted_cost_usd": round(max(0.0, ledger["spent"] - succ_cost), 2),
                          "quality_gain_vs_baseline": round(gain, 4),
                          "cost_per_quality_point_usd": round(ledger["spent"] / max(gain, 1e-6), 2)},  # spec: Cost/max(dQ,eps)
            "gates": gates,
            "failures": all_failures,
            "attempts": attempts_log,
            "audit_chain_ok": audit.verify(),
            "audit_entries": len(audit.entries),
        }
        audit.append(JobState.EMIT_RUN_CARD.value, job_id)

        if passed:   # UPDATE_PLANNER_MODEL from validated runs only
            n_fail = sum(1 for f in failures if f.get("action") == "restore_and_retry")
            estimator.history.append({"key": selected.config_key(spec, pool), "quality_gain": gain,
                                      "failure_rate": n_fail / max(len(scores), 1)})
            if selector is not None:
                selector.observe(selected, spec, gain)
        return {"status": card["status"], "run_card": card, "history": estimator.history}

    return {"status": JobState.ABORTED.value, "reason": "fallbacks_exhausted",
            "attempts": attempts_log, "spent_usd": round(ledger["spent"], 2)}


