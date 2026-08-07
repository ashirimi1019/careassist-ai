"""M7 evaluation harness.

Entry point: `python -m evals.run`.

Scope, stated up front because it bounds every number this package prints:
this suite evaluates the **deterministic control plane** — retrieval ranking,
the grounding gate, the refusal boundary, the routing rule, the warranty
calculator, and the approval/security policy. It does **not** measure model
answer quality, and it cannot: no live model or embedding credit was
available at build time, so both non-deterministic dependencies are replaced
by deterministic stand-ins (`evals.fakes`).

What that buys and what it costs:
- Buys: every case is reproducible, every grader is objective, and a
  regression in any Python-owned behavior fails the suite loudly.
- Costs: nothing here says the cheap tier writes good prose, and no retrieval
  score printed here is a semantic score. Threshold calibration against a real
  embedding model is explicitly PENDING — see `evals/BASELINE.md`.
"""
