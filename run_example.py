"""Run the sample workload end-to-end with a mock telemetry stream and one injected spot preemption."""
import json

import aerospace_kit as ak
import posttrain_agent as pa
from analogy_priors import provenance_block

spec = pa.WorkloadSpec("Llama-3-8B", 8.0, "ds_prefs_v3", 20_000_000, "heldout_win_rate",
                       0.70, 0.66, 150.0, 6 * 3600, 120.0, (42, 1337, 2026),
                       "s3://base/llama3-8b-sft-v1")
pool = pa.GpuPool("H100-80GB-SXM", 8, 80.0, "NVLink-900GB/s", True, 3.00)
registry = [{"operator": o, "default_hparams": {"lr": 1.5e-5, "beta": 0.1, "max_seq_len": 4096},
             "fp8_ok": o == "dpo"} for o in ("dpo", "ipo", "kto", "sft_lora", "qlora")]
policy = pa.ReliabilityPolicy(backoff_base_s=0.01, backoff_max_s=0.05)
BASE = {42: 0.740, 1337: 0.746, 2026: 0.740}


def stream(plan, seed, resume, attempt):
    for step in range(resume + 10, plan.total_steps + 1, 10):
        pre = seed == 42 and attempt == 0 and step == 210
        yield pa.TelemetryTick(step, step * 1.5, 1.2 - step * 1e-4, 0.7, 4800, 460.0, 64.0,
                               preempted=pre, recovery_s=14.0 if pre else 0.0)


def evalf(uri, seed, step):
    return {"step": step, "score": BASE[seed] - 0.05 * (1 - step / 1000), "pass_rate": 0.98,
            "regression_rate": 0.01, "safety_checks_passed": True, "p95_ms": 118.0,
            "kl_per_token": 0.3, "entropy_ratio": 0.9}   # mock collapse metrics: replace with measured ones


if __name__ == "__main__":
    out = pa.run_agent_loop(spec, pool, registry, policy, stream, evalf)
    card = out.get("run_card", out)
    card["analogy_priors"] = provenance_block()
    print(json.dumps(card, indent=2, default=str))

    dv1, dv2, t = ak.hohmann_transfer(ak.R_EARTH + 300e3, 42_164e3)
    print(f"\naerospace_kit check: LEO->GEO Hohmann dv = {dv1 + dv2:.0f} m/s, {t / 3600:.2f} h")
