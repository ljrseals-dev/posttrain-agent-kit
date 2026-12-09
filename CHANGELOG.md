# Changelog

## 0.1.0 (2026-12-08)

First public release.

- Post-training scheduler with independent seeds, restore-not-save recovery, pro-rata billing and ten hard gates, including a fail-closed mode-collapse gate.
- From-scratch DPO, IPO and KTO on a bigram LM and a 2,752-parameter causal transformer, gradient-checked.
- Hugging Face TRL adapter (DPO, KTO, SFT, LoRA, QLoRA), tested with a stand-in trainer.
- Learned plan selector (Bayesian regression + Thompson sampling).
- Aerospace toolkit (16 sections) and merged dict/class API.
- Sounding-rocket simulator: spherical rotating Earth, J2, parachutes, Monte Carlo dispersion, error budget, wind compensation, layered winds.
- Technical paper in `docs/paper/`.
