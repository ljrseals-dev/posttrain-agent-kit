# posttrain-agent-kit

**Cost-aware, fault-tolerant post-training for language models, and a validated sounding-rocket simulator, in plain Python.**

[![tests](https://github.com/ljrseals-dev/posttrain-agent-kit/actions/workflows/tests.yml/badge.svg)](https://github.com/ljrseals-dev/posttrain-agent-kit/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.12-1F3A5F)
![tests](https://img.shields.io/badge/tests-94%20passing-15803d)
![license](https://img.shields.io/badge/license-MIT-C2410C)

<p align="center"><img src="docs/images/flight_profile.png" width="440" alt="Simulated sounding-rocket flight profile"></p>

---

## In plain English

This kit has two halves that share one discipline: **every number is checked against something you can verify.**

**1. A smart foreman for AI training.** Fine-tuning an AI model on rented computers is expensive, and runs fail: machines get reclaimed, memory runs out, training goes unstable. This kit plans each job, picks the setup most likely to deliver the most improvement per dollar, watches it while it runs, and recovers when something breaks. It also won't call a job "done" until it passes **ten checks**: quality, safety, speed, budget, consistency, and a check that the model hasn't "collapsed" into repeating itself. (We found that last failure ourselves: a model can score perfectly on its test while saying almost nothing useful. Section [Preference optimization](#preference-optimization-dpo-ipo-kto) shows it.) It learns from every successful job, so its choices get better over time.

**2. A rocket simulator you can trust.** It flies a two-stage sounding rocket over a round, spinning Earth: real air density at every altitude, drag that changes as it breaks the sound barrier, stage separation, parachutes, and wind. Then it asks the questions a launch team asks: *Where will it land? How sure are we? What's causing the uncertainty? How do we aim to fix it?* The answer it finds is the same one real rocket ranges learned: **wind near the ground matters most, and measuring it properly shrinks the landing zone about 7×.**

Everything runs on an ordinary laptop with Python and NumPy. A GPU is only needed if you want to train a real language model through Hugging Face.

> **Honest limits.** The language models trained here are deliberately tiny (up to 2,752 parameters) so the math can be checked by hand. The rocket is illustrative, not a real vehicle. Nothing here is flight software. Details are in [Limitations](#limitations).

---

## For engineers

<p align="center"><img src="docs/images/repo_map.png" width="720" alt="Repository map"></p>

| Module | What it does |
|---|---|
| `posttrain_agent.py` | Scheduler state machine: roofline cost/memory estimates, plan selection, telemetry anomaly detection, restore-not-save recovery, pro-rata billing, **10 hard gates**, hash-chained audit, run card |
| `learned_selector.py` | Bayesian linear regression on validated quality gain + Thompson sampling; learns only from gate-passing runs |
| `trl_adapter.py` | Runs plans as Hugging Face TRL jobs (`DPOTrainer`, `KTOTrainer`, `SFTTrainer`, LoRA, QLoRA) |
| `dpo_numpy.py`, `transformer_dpo.py`, `kto.py` | DPO, IPO and KTO from scratch on a bigram LM and a 2,752-parameter causal transformer, every gradient finite-difference checked |
| `aerospace_kit.py` | 16-section textbook toolkit: US76 atmosphere to 1000 km, aero, compressible flow, orbits (incl. Lambert), propulsion, time systems, 6-DOF, KF/EKF, geodesy, reentry, structures, controls, RK4/RK45 |
| `aerospace_full.py` | Dict- and class-based API layered on `aerospace_kit` (49 shared definitions, one source of truth) |
| `flight_sim.py` | Sounding rocket over a spherical rotating Earth: J2, co-rotating atmosphere, parachutes, Monte Carlo, error budget, wind compensation, layered winds |
| `analogy_priors.py` | Provenance-tiered analogy priors that fail closed if an unvalidated claim is given weight |
| `docs/paper/` | The accompanying technical paper (PDF and DOCX) |

### Quick start

```bash
git clone https://github.com/ljrseals-dev/posttrain-agent-kit.git
cd posttrain-agent-kit
pip install -r requirements.txt
pytest -q                      # 94 tests
python run_example.py          # scheduler: sample 8xH100 DPO workload with an injected preemption
python transformer_dpo.py      # DPO vs IPO on a tiny transformer (watch DPO collapse)
python kto.py                  # KTO on balanced and imbalanced thumbs-up/down feedback
python learned_selector.py     # learned vs fixed-prior plan selection
python flight_sim.py           # flight, ground track, dispersion, error budget, wind compensation
python aerospace_kit.py        # toolkit self-test
```

Real training on a GPU: `pip install -r requirements-trl.txt`, then `python examples/run_trl_dpo.py --steps 50`.

---

## Part 1: The post-training scheduler

<p align="center"><img src="docs/images/scheduler_flow.png" width="760" alt="Scheduler flow"></p>

### Guarantees

- **Independent seeds.** Every seed starts from one immutable base checkpoint, and the plan stays fixed across seeds. A fallback reruns *every* seed under the new plan.
- **Restore, don't save, after a failure.** After a hard preemption the node is gone, so the scheduler restores the latest periodic checkpoint at or before the failure step.
- **Honest accounting.** Failed attempts are billed for steps actually run plus recovery time, and the budget is checked before every dispatch. Wall-clock time accumulates across seeds for the deadline gate.
- **Failure classes:** spot preemption, OOM, numerical instability, stall, MFU collapse, compute cliff, eval regression, low pass rate, safety failure, mode collapse. Safety and eval failures quarantine the checkpoint and escalate to a human. Mode collapse triggers a re-plan, because retrying the same plan would collapse again.
- **Minimal audit trail.** A local hash chain of (state, idempotency key, checkpoint digest): no payloads, metrics, prompts or content. Telemetry from TRL is set to `report_to="none"`. This is a deliberate design stance: log only what's needed to prevent double launches and roll back safely.

### The ten hard gates

A run is `COMPLETED` only if **all ten** pass:

| # | Gate | Passes when |
|---|---|---|
| 1 | All seeds ran | every seed produced a final evaluation |
| 2 | Quality floor | **each** seed's held-out score ≥ floor |
| 3 | Eval pass rate | ≥ 0.95 on every seed |
| 4 | Regression | ≤ 0.02 vs. baseline |
| 5 | Safety | all safety checks pass |
| 6 | Latency SLA | p95 inference latency ≤ SLA |
| 7 | Seed spread | max − min score ≤ 0.02 |
| 8 | Budget | total spend, including failures, ≤ cap |
| 9 | Deadline | cumulative wall time ≤ deadline |
| 10 | No collapse | KL to reference ≤ 1.0 nat/token **and** output entropy ≥ 50% of reference |

Gates 5 and 10 **fail closed**: if the metrics aren't reported, the run cannot pass.

### Preference optimization (DPO, IPO, KTO)

The scheduler treats operators as black boxes; `dpo_numpy.py` is one real operator you can open up. A 16-token bigram language model is the policy, and a frozen copy is the reference. Preference pairs are sampled from the reference and labelled by a hidden reward the model never sees (the share of "good" tokens).

DPO loss per pair: `-log σ(β · [(log π(y_w) − log π_ref(y_w)) − (log π(y_l) − log π_ref(y_l))])`. The gradient is derived analytically and matches finite differences to about 10⁻¹⁰.

After 300 steps (β = 0.1, 400 training / 200 held-out pairs):

| | Before | DPO | IPO |
|---|---|---|---|
| Held-out preference accuracy | 0.50 (chance) | 0.945 | 0.925 |
| Hidden reward of sampled outputs | 0.26 | 0.77 | 0.69 |
| KL(policy ‖ reference) per token | 0 | 1.81 | 0.55 |

IPO trades some reward for staying much closer to the reference model, which is its intended behaviour. Driven through `run_agent_loop` with `dpo_stream` and a real held-out evaluator, three seeds scored 0.945 / 0.93 / 0.93 and passed all nine gates.

This is a toy: a bigram model, not a transformer. The loss, gradient, reference model and optimizer are the same algorithm used at scale.

#### On a tiny transformer

`transformer_dpo.py` runs the same loss on a one-layer causal transformer (2,752 parameters: token and position embeddings, one causal attention head, a residual ReLU MLP, an output head). The backward pass is written by hand. Every one of the 11 parameter groups matches finite differences to within 10⁻⁹, and a test confirms that attention cannot see future tokens.

After 200 steps (β = 0.1):

| | Before | DPO | IPO |
|---|---|---|---|
| Held-out preference accuracy | 0.50 | 1.00 | 0.97 |
| Hidden reward of sampled outputs | 0.27 | 1.00 | 0.62 |
| KL(policy ‖ reference) per token | 0 | 2.58 | 0.38 |
| Distinct tokens used (of 16) | 16 | **2** | **16** |

The transformer shows something the bigram table hid: **DPO over-optimizes.** It maxes out the hidden reward by emitting almost nothing but token 0, collapsing to 2 of 16 tokens and losing nearly all output diversity (0.3 bits vs. 4.0). DPO's loss keeps rewarding a wider margin, so with a simple reward the policy runs to a degenerate extreme. IPO's squared loss stops at a target margin, keeps all 16 tokens and stays about 7× closer to the reference. Raising β to 1.0 also limits DPO (14 of 16 tokens) at a small cost in reward. Held-out preference accuracy rated DPO perfect throughout, so a run card needs a diversity or KL check, not accuracy alone. Gate 10 now provides it: run through the scheduler, the collapsed DPO plan (accuracy 1.00, KL 2.78, entropy ratio 0.00) is rejected at its first evaluation, and the scheduler re-plans to IPO (seeds 0.96 / 0.955 / 0.945, KL 0.45, entropy ratio 0.87), which passes all ten gates.

#### KTO: learning from thumbs up / thumbs down

KTO needs no matched pairs: each response is just labelled desirable or undesirable, which is how most real feedback arrives. Its loss compares each response's implicit reward with a reference point, which is estimated from mismatched prompt/response pairs and held constant. The loss saturates, so clearly good or clearly bad examples stop pushing. The gradient matches finite differences to about 10⁻¹⁰ on both toy models.

Same task and held-out pairs as above. "Imbalanced" keeps all 400 thumbs-up but only 86 thumbs-down (80% dropped), with weights rebalanced so weight × count is equal. DPO can only use the 86 complete pairs that remain.

| | Labels used | Held-out accuracy | Hidden reward | Distinct tokens |
|---|---|---|---|---|
| Bigram, DPO | 400 pairs | **0.945** | **0.76** | — |
| Bigram, KTO | 400 up / 400 down | 0.87 | 0.58 | — |
| Bigram, DPO, imbalanced | 86 pairs | 0.82 | 0.57 | — |
| Bigram, KTO, imbalanced | 400 up / 86 down | **0.835** | 0.54 | — |
| Transformer, DPO | 400 pairs | 1.00 | 1.00 | **2** |
| Transformer, KTO | 400 up / 400 down | 0.92 | 0.57 | **16** |
| Transformer, DPO, imbalanced | 86 pairs | 1.00 | 1.00 | **1** |
| Transformer, KTO, imbalanced | 400 up / 86 down | 0.87 | 0.44 | **16** |

KTO is not a free win. With complete pairs, DPO learns more per example. KTO's advantages show up elsewhere: it can use feedback that never came in pairs (it narrowly beats DPO on the imbalanced bigram task), and on the transformer its saturating loss avoids the collapse DPO falls into, keeping all 16 tokens where DPO keeps 1–2.

### Real training with Hugging Face TRL

```bash
pip install -r requirements-trl.txt          # CUDA GPU required
python examples/run_trl_dpo.py --steps 50    # smoke run: Qwen2.5-0.5B, UltraFeedback
```

| Scheduler | TRL |
|---|---|
| `dpo` / `ipo` plan | `DPOTrainer`, `loss_type` `sigmoid` / `ipo` |
| `kto` plan | `KTOTrainer` (unpaired data) |
| `sft`, `sft_lora`/`lora`, `qlora` | `SFTTrainer`, + LoRA, + 4-bit NF4 base |
| `checkpoint_interval_steps`, `eval_cadence_steps` | `save_steps`, `eval_steps` |
| resume after failure | newest `checkpoint-N` at or before the restore step |
| telemetry | a `TrainerCallback` turns each log into a `TelemetryTick` |
| held-out score | `eval_rewards/accuracies` (DPO) or `eval_mean_token_accuracy` (SFT) |

**What you must supply:** TRL doesn't measure safety, regression, latency or collapse. Pass `extra_evals_fn(model, tokenizer)` returning `pass_rate`, `regression_rate`, `safety_checks_passed`, `p95_ms`, `kl_per_token` and `entropy_ratio`. Without it, runs fail closed and escalate for human review. The example's refusal probe is a placeholder.

**Telemetry stays local:** `report_to="none"`, so nothing is sent to W&B, TensorBoard or the Hub.

**KTO:** `kto` plans run on `KTOTrainer` with unpaired `{prompt, completion, label}` data; set `desirable_weight` and `undesirable_weight` so weight × count is balanced (`kto.balanced_weights` computes it). FP8 plans run as bf16.

**Tested here without a GPU:** `tests/test_trl_adapter.py` drives the full scheduler loop with a stand-in trainer that fires the same callbacks: happy path, missing safety evals, preemption resume and CUDA OOM. The real `hf_trainer_factory` has not been run on a GPU in this repo yet.

### Learned plan selector

`LearnedSelector` models quality gain as a linear function of plan and workload features: operator, precision, learning rate, β, LoRA rank, packing, model size and dataset size. It keeps a Bayesian posterior over the weights. To pick a plan it draws one set of weights from the posterior (Thompson sampling) and takes the best predicted gain per expected dollar. Uncertain plans sometimes draw high, so exploration comes from real uncertainty and fades as evidence piles up. The fixed 10% random rule did that only crudely.

It learns **only from runs that pass every hard gate**, so a fast but unsafe run never teaches it that the plan was good. Its whole state is a vector, a matrix and a count, with no prompts, data or run IDs.

Simulated comparison over 100 jobs and 10 seeds (cumulative regret = gain per dollar lost against always picking the true best):

| Situation | Old (priors + 10% random) | Learned | Learned picks in last 10 jobs |
|---|---|---|---|
| Priors roughly right (best: IPO, priors favour DPO) | 0.30 | **0.25** | 68% IPO, 30% DPO |
| Priors wrong (best: QLoRA, priors favour DPO) | 2.46 | **0.21** | 100% QLoRA |

When the priors are wrong, the old rule keeps choosing DPO 92% of the time forever, and regret grows linearly. The learned selector finds QLoRA and stays there, with 11× less regret. When the priors are nearly right, it pays a small exploration cost early (higher regret at 50 jobs) and comes out ahead by 100. These numbers come from a simulated world with known true gains; real gains are noisier and the linear model is an approximation.

![Learned selector](docs/images/learned_selector.png)

### Scheduler guarantees

- **Independent seeds.** Every seed starts from the same immutable base checkpoint. The plan stays fixed for all seeds; a fallback reruns *every* seed from the base under the new plan.
- **Restore, don't save, after a failure.** After a hard preemption the node is gone. The agent restores the latest periodic checkpoint at or before the failure step (up to one checkpoint interval of work may be redone).
- **Honest accounting.** Failed attempts are billed for the steps actually run plus recovery time. The budget is checked before every dispatch. Wall-clock time accumulates across seeds and retries for the deadline gate.
- **Failure classes:** spot preemption, OOM/memory pressure, NaN/instability, stall, MFU collapse, compute cliff, eval regression, low eval pass rate, safety failure, mode collapse. Mode collapse is a property of the plan, not of one attempt, so the scheduler quarantines the checkpoint and reruns every seed under a different plan instead of retrying. Safety and eval failures quarantine the checkpoint and escalate for human review.
- **Hard gates** (all ten must pass for `COMPLETED`): per-seed quality floor, eval pass rate, regression rate, safety, p95 latency SLA, seed spread, budget, training deadline, all seeds ran, and **no collapse** (KL to reference ≤ 1.0 nat/token and output entropy ≥ 50% of the reference's). The collapse gate fails closed when those metrics aren't reported.
- **Minimal audit trail.** A local hash chain of (state, idempotency key, checkpoint digest). No payloads, metrics, or content.

Hugging Face download counts are ecosystem context only. Every quality claim comes from held-out evals against an explicit baseline.

---

## Part 2: The aerospace toolkit and flight simulator

<p align="center"><img src="docs/images/flight_sim_step.png" width="740" alt="Flight-sim time step"></p>

`aerospace_kit.py` is checked against published values, including:

| Check | Reference | Toolkit |
|---|---|---|
| Sea-level density | 1.225 kg/m³ | 1.225 |
| Normal shock, M = 2 | M₂ = 0.5774, p₂/p₁ = 4.5 | match |
| Oblique shock, M = 2, θ = 10° | β = 39.31° | 39.31° |
| Prandtl–Meyer, M = 2 | 26.38° | 26.38° |
| LEO → GEO Hohmann Δv | ≈ 3.89 km/s | match |
| Sun-synchronous inclination, 800 km | ≈ 98.6° | match |
| GMST (Vallado example) | 152.5788° | < 0.001° |

Merging two independently drafted toolkits by *behavior*, not by name, exposed three real defects. An oblique-shock solver bracketed both solution branches and found no root. An upper-atmosphere density was about 10¹¹× too low. An Earth-rotation conversion disagreed by about 50°. All three are fixed and tested.

### Results

Launched east from 28.5° N (Cape Canaveral latitude):

| | Flat Earth | Round + rotating |
|---|---|---|
| Apogee | 640 km | 643 km |
| Downrange | 271 km | 190 km |
| Max speed | 3,251 m/s | 3,247 m/s |
| Flight time | 843 s | 848 s |

The eastward shot lands shorter because of Coriolis: anything on a high arc drifts west. The sim shows about 48 km of westward drift (east vs. west launches), close to the textbook estimate of about 42 km for a vertical throw to the same height.

#### Recovery parachutes

`simulate_spherical(DEMO, recovery=Recovery())` adds a two-stage recovery: a high-speed ribbon drogue (opens only once dynamic pressure drops below 30 kPa, about 3.4 km) and a 40 m² main at 1.5 km. Each canopy inflates over a fill time, which limits the opening shock.

| | Ballistic | Drogue + main |
|---|---|---|
| Impact speed | 149 m/s | 4.2 m/s |
| Drogue opening shock | | 17 g |
| Main opening shock | | 1.9 g |
| Descent time | 421 s | 804 s |
| Reentry max-q | 563 kPa | 563 kPa (unchanged) |

The chutes can't reduce the reentry pressure peak: it occurs near 13 km, at about 2 km/s, where no parachute survives opening. Lowering that peak takes a shallower trajectory or a deliberately draggy reentry shape, not a chute.

#### Landing dispersion

`landing_dispersion(n=40)` runs a seeded Monte Carlo: per-stage thrust (2%), Isp (1%) and propellant (1%) errors, pitch-kick (0.3°) and azimuth (0.5°) errors, and a random low-altitude wind (mean 5 m/s from the east, 6 m/s spread). For the unguided demo rocket, the 1-sigma landing ellipse is about **60 × 52 km**, centred about 260 km east-southeast of the pad.

Most of the spread comes from **weathercocking**: just after liftoff the rocket is slow, so even a gentle crosswind swings its heading by several degrees, and the gravity turn amplifies that into tens of km at impact. That's why real unguided sounding rockets set launcher elevation and azimuth from measured winds.

![Landing dispersion](docs/images/landing_dispersion.png)

**With parachutes** (`landing_dispersion(recovery=Recovery())`), each landing moves only about 3.4 km on average (6.6 km at most). A 10 m/s wind pushes the payload about 3.9 km downwind during its ~340 s on the main chute, close to the hand estimate of 10 m/s × 340 s ≈ 3.4 km. So chute drift is small next to liftoff weathercocking, which moves the landing about 100 km for the same wind, in the *opposite* direction (the rocket turns into the wind).

![Landing dispersion with parachutes](docs/images/landing_dispersion_chutes.png)

#### Error budget

`error_budget()` moves each error source by ±1 sigma on its own (all others nominal) and measures how far the landing point shifts:

| Source (1-sigma) | Landing shift | Share of variance |
|---|---|---|
| North wind (6 m/s) | 63 km | 48% |
| East wind (6 m/s) | 62 km | 47% |
| Pitch kick (0.3°) | 18 km | 4% |
| Isp (1%) | 6 km | <1% |
| Propellant load (1%) | 5 km | <1% |
| Stage 1 thrust (2%) | 5 km | <1% |
| Launch azimuth (0.5°) | 2 km | <1% |
| Stage 2 thrust (2%) | 0.3 km | <1% |

Wind causes about 95% of the scatter. Its two components act at right angles: an east-west wind mostly changes downrange distance, and a north-south wind mostly moves the landing sideways. Combined (root-sum-square), the total is about 90 km. That's close to the Monte Carlo result (about 80 km, combining the two ellipse axes). The small gap comes from interactions between sources, which one-at-a-time sensitivities don't capture, and from sampling noise in 40 runs. Engine and propellant tolerances barely matter, so wind measurement and launcher setting are what's worth improving.

![Error budget](docs/images/error_budget.png)

#### Wind compensation

`compensate_launcher(measured_wind, wind_sensitivity())` sets the launcher's pitch kick and azimuth so the rocket lands on the calm-air aim point. This is the "wind weighting" procedure used for real unguided sounding rockets. A linear sensitivity model gives the first guess, then two predictor-corrector passes through the full trajectory model correct for nonlinearity. That cuts the miss for a strong 10 m/s wind from about 25 km to under 4 km.

`compensated_dispersion()` reruns the same random flights with the launcher set from a wind measurement that has 1.5 m/s of error:

| 20 flights, same random draws | Fixed launcher | Wind-compensated |
|---|---|---|
| 1-sigma ellipse | 56 × 39 km | **21 × 15 km** |
| Median miss from aim | 76 km | **21 km** |
| Worst miss | 163 km | 50 km |

The ellipse area shrinks about 7×. What's left matches the error budget rerun with 1.5 m/s wind error: pitch-kick execution (≈18 km) plus wind measurement error (≈15 km per axis). With a perfect wind measurement the ellipse would shrink to about 17 × 5 km, which leaves pitch-kick error as the floor.

![Wind compensation](docs/images/wind_compensation.png)

#### Wind layers by altitude

Real wind changes with height. `simulate_spherical(..., wind_profile=[(alt_m, east, north), ...])` takes a layered profile, interpolated linearly with altitude. `EXAMPLE_PROFILE` is a typical winter-Florida shape: light surface wind turning westerly with height, and a 40 m/s jet stream near 12 km.

`wind_weighting()` applies a test wind to one layer at a time to find how much each altitude band moves the landing. `ballistic_wind(profile, weights)` combines a measured profile into one equivalent wind for `compensate_launcher`.

| Layer | Weight |
|---|---|
| 0–0.3 km | 0% (see limitation) |
| 0.3–1 km | 13% |
| 1–2 km | 34% |
| 2–4 km | 24% |
| 4–7 km | 14% |
| 7–10 km | 7% |
| 10–15 km | 6% |
| 15–25 km | 3% |

Against `EXAMPLE_PROFILE`:

| Launcher set from | Miss from aim |
|---|---|
| No compensation | 65 km |
| Surface wind only | **91 km** (worse than none) |
| Layer-weighted ballistic wind | **5 km** |

Aiming from the surface wind alone backfires here because the surface wind blows the opposite way to the winds aloft. A full profile (from a balloon or radar) is what makes compensation work.

**Limitation:** the model holds thrust vertical until the pitch kick at about 6 s (770 m), and the kick resets the flight direction. So wind below the kick altitude has almost no effect here. On a real rocket, the first few hundred metres just off the rail usually matter most. Treat these layer weights as specific to this simplified model.

![Wind weighting](docs/images/wind_weighting.png)

![Flight profile](docs/images/flight_profile.png)

![Ground track](docs/images/ground_track.png)

---

## Analogy priors: what they may and may not do

| Prior | Status | Allowed role |
|---|---|---|
| Kutta–Joukowski (L′ = ρVΓ) | validated engineering, wrong domain for prediction | tie-breaker in plan utility, capped at 15% via `tanh` |
| White toroidal warp optimization | speculative, not a peer-reviewed result | checkpoint-cadence heuristic only |
| "UF-CLW 108" | AI-generated construct, no scientific standing | inert; weight must be 0 and the module fails closed otherwise |

These are **priors, not theorems.** There is no "NASA/Grok aerospace theorem." Hugging Face download counts are ecosystem context, never evidence of quality.

---

## Limitations

- **Toy models.** The preference-optimization models are a bigram table and a 2,752-parameter transformer. The TRL path is tested with a stand-in trainer and has not yet run on a GPU in this repo.
- **Gate thresholds.** The collapse-gate limits (KL 1.0, entropy 50%) were chosen for these toy runs and need calibrating for real models.
- **Durability.** The idempotency store and spend ledger are in memory, and backoff blocks. Production needs a durable store and a backend-owned ledger.
- **Flight physics.** There is no weathercocking before pitch-over, so the lowest wind layer is underweighted. Earth rotation uses GMST only, and density above 86 km ignores solar activity. The coastline is hand-digitized to 10–30 km, and the vehicle and wind profile are illustrative. **Not for flight, range safety or navigation.**
- **Out of scope.** CFD, FEM, NRLMSISE-00, LQR synthesis, flight-qualified GNC.

---

## Paper

Laila Star Seals, Lawrence James Seals and Lewis James Seals Jr., *posttrain-agent-kit: Cost-Aware Post-Training Scheduling and a Validated Aerospace Simulation Toolkit*, 2026. [PDF](docs/paper/posttrain_agent_kit_paper.pdf) · [DOCX](docs/paper/posttrain_agent_kit_paper.docx). Citation metadata is in [`CITATION.cff`](CITATION.cff).

## Acknowledgments

With thanks to **NASA** and its predecessor NACA for decades of openly published aerospace research, including the technical reports and the U.S. Standard Atmosphere this toolkit is built on, and to **SpaceX**, whose openly shared launch and reusability work makes rocketry vivid for a new generation of engineers. Parts of this project were written with assistance from **Amazon Web Services** (AWS Quick), **DeepSeek** and **Grok** (xAI).

NASA, SpaceX, Amazon Web Services, DeepSeek and xAI do not endorse this project, and no affiliation is implied. All errors are the authors'.

## License

MIT © 2026 Lewis James Seals Jr. See [LICENSE](LICENSE).
