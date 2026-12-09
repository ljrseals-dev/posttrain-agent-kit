# Contributing

Thanks for helping. The project has one rule: **every number must be checkable.**

1. **Physics:** cite the textbook or report a formula comes from, and add a test against a published value.
2. **Training code:** any new loss or layer needs a finite-difference gradient test (see `tests/test_transformer_dpo.py`).
3. **Scheduler:** a new failure class or gate needs a test that triggers it, and gates that depend on caller-supplied metrics must fail closed.
4. **Telemetry:** keep it minimal. Don't add logging of prompts, outputs, identifiers or payloads, or any external reporting. The audit chain stores state, idempotency key and checkpoint digest only.
5. **Claims:** label speculative or AI-generated material with its provenance (`analogy_priors.py`), and never treat download counts as evidence.

Run `pytest -q` and the example scripts before opening a pull request. CI runs them on Python 3.10–3.12.
