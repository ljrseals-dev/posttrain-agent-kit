"""Gate 10 (no_collapse) on the real failure it exists for: tiny-transformer DPO at beta=0.1
reaches perfect held-out accuracy while collapsing to 2 of 16 tokens."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dpo_numpy as dn  # noqa: E402
import posttrain_agent as pa  # noqa: E402
import transformer_dpo as td  # noqa: E402

POL = pa.ReliabilityPolicy(backoff_base_s=0.0, backoff_max_s=0.0, exploration_eps=0.0,
                           stall_timeout_s=1e9, grad_norm_limit=1e9, max_fallbacks=2)


def test_collapse_ok_thresholds_and_fail_closed():
    assert pa.collapse_ok({"kl_per_token": 0.4, "entropy_ratio": 0.9}, POL)
    assert not pa.collapse_ok({"kl_per_token": 2.8, "entropy_ratio": 0.9}, POL)     # drifted
    assert not pa.collapse_ok({"kl_per_token": 0.4, "entropy_ratio": 0.1}, POL)     # collapsed
    assert not pa.collapse_ok({}, POL)                                               # unmeasured


def test_scheduler_rejects_collapsed_dpo_and_replans_to_ipo():
    V, L, good = 16, 8, set(range(4))
    ref = td.TinyTransformerLM(V, L + 1, seed=0)
    pairs = dn.make_preference_data(ref, 600, L, good, V, np.random.default_rng(0))
    tr, held = pairs[:400], pairs[400:]
    rl = [(ref.seq_logp(x, w), ref.seq_logp(x, l)) for x, w, l in tr]
    ref_ent = td.output_diversity(ref)[1]
    snaps = {}

    def stream(plan, seed, resume, attempt):
        pol, rng = ref.copy(), np.random.default_rng(seed)
        opt, t0 = td.AdamDict(pol.p, lr=0.01), time.perf_counter()
        lt = "ipo" if plan.operator == "ipo" else "dpo"
        for st in range(1, plan.total_steps + 1):
            idx = rng.choice(400, 32, replace=False)
            loss, g, _ = td.preference_loss_and_grad(pol, [tr[i] for i in idx], [rl[i] for i in idx], 0.1, lt)
            opt.step(pol.p, g)
            if st % plan.eval_cadence_steps == 0:
                snaps[(plan.plan_id, seed, st)] = pol.copy()
            if st % 10 == 0:
                yield pa.TelemetryTick(st, time.perf_counter() - t0, loss, 0.5, 1000.0, 400.0, 1.0)

    def evalf(uri, seed, step):
        pol = snaps[(uri.split("/")[-2].rsplit("_s", 1)[0], seed, step)]
        acc = np.mean([(pol.seq_logp(x, w) - ref.seq_logp(x, w)) > (pol.seq_logp(x, l) - ref.seq_logp(x, l))
                       for x, w, l in held])
        rng, kl = np.random.default_rng(seed + 1), []
        for _ in range(100):
            x = int(rng.integers(0, V))
            ys = pol.sample(x, L, rng)
            kl.append((pol.seq_logp(x, ys) - ref.seq_logp(x, ys)) / L)
        return {"step": step, "score": float(acc), "pass_rate": 0.98, "regression_rate": 0.0,
                "safety_checks_passed": True, "p95_ms": 1.0, "kl_per_token": float(np.mean(kl)),
                "entropy_ratio": td.output_diversity(pol, n=100)[1] / ref_ent}

    spec = pa.WorkloadSpec("tiny", 2.752e-6, "toy", 1_000_000, "acc", 0.80, 0.50, 150.0, 3600, 120.0,
                           (42, 1337, 2026), "local://tiny_ref")
    pool = pa.GpuPool("H100-80GB-SXM", 1, 80.0, "NV", False, 3.0)
    reg = [{"operator": o, "default_hparams": {"beta": 0.1}, "total_steps": 200} for o in ("dpo", "ipo")]
    out = pa.run_agent_loop(spec, pool, reg, POL, stream, evalf)
    card = out["run_card"]
    assert out["status"] == "COMPLETED"
    assert [a["class"] for a in card["attempts"]] == ["mode_collapse", None]
    assert card["selected_plan"]["operator"] == "ipo" and card["gates"]["no_collapse"]
    assert card["failures"][0]["plan_id"].startswith("plan_dpo")
