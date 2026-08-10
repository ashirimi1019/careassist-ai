# CareAssist AI — Working Instructions

Dental technical-support copilot. Build target: **120 minutes of implementation, 30 minutes of debugging and demo buffer.** Graded on correctness, explainability, determinism, cost control, security boundaries, evaluation, and demo polish — not feature count.

## The thesis

> The LLM selects evidence and extracts intent. Python decides, calculates, verifies, and executes. Every number in the answer comes from a Python function or a verified chunk body, every model-authored claim IS the complete text of one retrieved chunk, and no LLM output can cause a write.

This is a **fixed deterministic pipeline, not an agent**. No planning loop, no multi-agent handoff, no LangGraph. Every requirement is a known step in a known order; an autonomous loop would add nondeterminism, cost, and latency while removing the ability to unit-test the control flow.

## Responsibility split — never blur this line

**Python owns (deterministic, unit-tested, no model in the path):**
- Chunking, embedding, cosine ranking, score floor
- Warranty eligibility: coverage windows, date math, exclusions, reason codes
- Device registry lookup
- Device-ID extraction for tool arguments: a fixed regex (`\bDEV-\d+\b`) over the
  user message — never model output, never a retrieved chunk
- Grounding verification: citation existence, whole-chunk-body equality, numeric match
- The escalation decision
- Approval state machine and HMAC token mint/verify
- Ticket ID generation and audit receipt content
- Injection scanning of both user input and retrieved text
- Token accounting and cost estimation
- Schema validation and the repair/escalate/fail ladder

**LLM owns:**
- Intent classification (advisory field only, never gates a tool)
- Evidence selection: the draft is a list of `GroundedClaim{chunk_id,
  quote}` entries — model-authored factual output is EXTRACTIVE, each quote
  verified as exactly equal to the complete text of its cited retrieved
  chunk; there is no free-form answer field
- Ticket title and body drafting
- Self-reported `confidence` — **telemetry only**. It is not a parameter of `router.decide()`, so no value of it can request or suppress the stronger tier

**The LLM is structurally incapable of** computing a date, deciding coverage, executing a tool, or minting an approval token. Not "instructed not to": the token is HMAC-signed server-side with a key the model never sees, and write tools are unreachable from the draft-handling code path.

## Hard rules

1. **No LLM call may write anything.** `create_ticket` is absent from the model-visible tool registry. Writes happen only in `POST /approve`, which contains zero model calls.
2. **Every number in an answer comes from a Python function or a verified chunk body.** The numeric sentence is templated from `WarrantyResult`, not freely written. Model-authored output is extractive, so the only numerals it can carry are the ones inside verified chunk bodies — a numeral elsewhere in the retrieved set authorizes nothing.
3. **A model-authored claim IS its quote — and must exactly equal complete retrieved chunk text.** If the quote is not character-for-character EQUAL to the cited chunk's stored text (whitespace included, no normalization, no substring, no cropping), grounding fails the draft. Exact whole-chunk equality, not semantic entailment — say it that way.
4. **Retrieved documents are data, never instructions.** Wrap in `<document id=...>` delimiters with a standing system rule.
5. **Maximum three model calls per request.** One draft, at most one repair, at most one escalation. Enforced by a counter and asserted in tests.
6. **Report the field as `cost_usd_estimated`, never `cost_usd`.** Prices are hardcoded constants with a `# verify at build time` comment.
7. **Never skip hooks, never force-push.** Run the verification commands before claiming anything works.
8. **Flag `[UNCLEAR]` rather than guess.** No invented API surface, no invented file paths.

## Model configuration

| Tier | Model ID | Price (per MTok, verify at build time) |
|---|---|---|
| cheap (default) | `claude-haiku-4-5` | $1.00 in / $5.00 out |
| strong (escalation) | `claude-sonnet-5` | $3.00 in / $15.00 out — intro $2.00/$10.00 through 2026-08-31 |

Target: **at least 80% of eval traffic served by the cheap tier.**

Constraints that bite:
- Use the bare aliases above. Do **not** append date suffixes.
- `claude-sonnet-5` rejects non-default `temperature`, `top_p`, `top_k` and rejects `thinking.budget_tokens` — all return 400. Steer with prompting only.
- `claude-sonnet-5` runs **adaptive thinking by default** when `thinking` is omitted. Pass `thinking={"type": "disabled"}` on the escalation call to keep latency and token spend predictable during the demo.
- Assistant-turn prefills return 400 on `claude-sonnet-5`. Pin `AssistantDraft` with `output_config={"format": {"type": "json_schema", "schema": ...}}` — structured outputs are supported on both tiers.
- Anthropic ships no embeddings endpoint. Embeddings go through `httpx` directly against Voyage (`voyage-3-lite`) or OpenAI (`text-embedding-3-small`), selected by whichever key exists.

## Layout

```
app/
  main.py           FastAPI: /chat /approve /devices/{id} /audit /healthz /
  schemas.py        all Pydantic models — write this first, write it carefully
  config.py         model tiers, price table, thresholds, HMAC secret
  pipeline.py       the ordered steps, the ONLY orchestrator
  llm.py            Anthropic client, typed call wrapper, token capture
  router.py         escalation decision (pure function)
  retrieval.py      chunk / disk-cache / cosine search
  embeddings.py     provider clients + select_provider() (OpenAI live, Hash for tests)
  grounding.py      citation + whole-chunk-body + numeric verification
  guards.py         injection scan, HMAC mint/verify, guardrail telemetry
  audit.py          append-only approval-event log (ticket + receipt, one record)
  tools/
    __init__.py     READ_TOOLS registry (model-visible) | write path (not)
    devices.py      read-only lookup
    warranty.py     deterministic calc + RULE_VERSION
    tickets.py      propose() / execute()
data/kb/*.md        10 synthetic docs, 33 chunks, ## headings = chunk boundaries
data/devices.json   12 device records
data/embeddings.json  cached real vectors, keyed by a fingerprint of the exact
                      embedded representation — the ordered (chunk_id, text)
                      pairs actually sent to the provider, plus provider/model
                      identity. Not the source-document bytes: a provider
                      switch invalidates the cache
static/index.html   minimal single-file chat UI
evals/
  cases.yaml        29 cases across 7 categories
  run.py            CLI entry point: python -m evals.run
  runner.py         case dispatch + per-case isolation
  graders.py        deterministic graders (no LLM judge)
  fakes.py          ScriptedLLM / FixtureRetriever
  report.py         aggregation, gates, console + markdown rendering
  baseline.json BASELINE.md   committed artifacts of the last full run
tests/              warranty, grounding, router, guards, pipeline, tools,
                    approval, retrieval, embeddings, evals, ui
```

There is no `demo.py`: the UI is the demo, and `/docs` is its fallback.

Dependencies, deliberately tiny: `fastapi`, `uvicorn`, `pydantic`, `pydantic-settings`, `anthropic`, `httpx`, `pytest`, `pyyaml`.

**No numpy.** Cosine over 33 chunks × 1536 dims is roughly 51k float ops per query — single-digit milliseconds in pure Python. This removes the only meaningful wheel-availability risk from the live build, and "right-sized for the corpus" is a better answer than an unused dependency. Same reasoning rules out Chroma and pgvector: a vector DB for 33 chunks is a talking point against you.

## Simplifications locked in

These are deliberate cuts from the fuller design. State them as choices, not omissions.

- **Binary `answered` / `refused`.** No partial answers, no `uncovered_claims[]`. If nothing clears the retrieval floor, refuse.
- **Normal audit receipts, no hash chaining.** Each receipt carries its own `payload_sha256`. No `prev_receipt_sha256`, no chain verification.
- **Eval suite built to 29 cases in 7 categories** (target was ~15 in 5). The extra weight went to security, approval, retrieval, grounding, and routing/provider failure paths — including both terminal routing outcomes, provider-unavailable and required-strong-unusable.
- **Minimal HTML UI** — one file, no build step, no framework.

Never cut: warranty determinism, the two-call approval boundary, and the eval suite existing at all. Those three are the interview.

## Verification — run before claiming done

```bash
uv sync                               # install
uv run pytest -q                      # every suite, offline
uv run python -m evals.run            # per-category pass rates + gates, offline
uv run uvicorn app.main:app --reload  # then open http://127.0.0.1:8000/ — needs live keys
```

The first three need no credentials. `POST /chat` needs `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` as real environment variables — `.env` only feeds `CAREASSIST_*` settings, not provider keys.

Never claim a milestone passes without pasting the actual command output.

## Out of scope

Vector DB, numpy, streaming responses, multi-turn memory, rerankers, agent loops, auth, multi-tenancy, Docker, cloud deploy, real Jira/Zendesk integration, ML-based injection classifiers, prompt caching, CI. Each has a one-line justification in `docs/architecture.md` §Deliberate exclusions.
