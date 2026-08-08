# CareAssist AI — Architecture

## 1. Shape of the system

A fixed deterministic pipeline behind two HTTP endpoints. Not an agent.

Every requirement in the brief is a known step in a known order, so an autonomous planning loop would add nondeterminism, cost, and latency while removing the ability to unit-test the control flow. The pipeline is one pass with a single bounded repair, and `pipeline.py` is the only orchestrator.

```
                    ┌─────────────────────────────────────────────┐
   POST /chat  ───► │  pipeline.run()  — the ONLY orchestrator     │
                    │                                             │
                    │  ingress ─► input guard ─► retrieve ─►       │
                    │  content guard ─► draft (CHEAP model) ─►     │
                    │  validate ─► route ─► read tools ─►          │
                    │  ground ─► propose? ─► respond               │
                    └─────────────────────────────────────────────┘
                                      │
                          nothing has been written
                                      │
                    ┌─────────────────▼───────────────────────────┐
   POST /approve ─► │  LOCKED: verify HMAC ─► replay check ─►      │
                    │  persisted-event recovery ─► expiry (new     │
                    │  executions only) ─► persist ONE approval    │
                    │  event (ticket record + audit receipt)       │
                    │  *** ZERO model calls in this path ***       │
                    └─────────────────────────────────────────────┘
```

## 2. Request lifecycle

```
POST /chat
 1  Ingress        ChatRequest validated; trace_id minted; timer starts
 2  Input guard    injection scan -> flags[]; hard-block patterns -> 403
 3  Retrieve       embed query (disk-cached) -> cosine top-k=5
 4  Content guard  neutralize + delimit each chunk as data
 5  Draft          CHEAP model, 1 call, structured claims output -> AssistantDraft
                   (no tool schemas are attached — the draft is a value, not a call)
 6  Validate       Pydantic parse; on failure -> 1 repair call carrying the error
 7  Route          deterministic escalate check; max 1 escalation
 8  Read tools     device_lookup / warranty_check run in Python = ground truth
 9  Ground         per claim: chunk exists? quote == that chunk's COMPLETE
                   stored body? (extractive — the quote IS the claim; no
                   segmentation, nothing to paraphrase, nothing to crop)
10  Propose        needs_ticket -> TicketProposal + HMAC token, status=awaiting_approval
11  Respond        ChatResponse{answer from verified claims + Python templates,
                   citations, tool_calls, metering, guardrails}

POST /approve      <- separate request, ZERO LLM calls in this path
12  Execute        under one lock: verify HMAC -> acknowledged-replay check
                   -> persisted-event recovery -> expiry (NEW executions only)
                   -> persist ONE approval event (ticket + receipt) -> return receipt
```

The load-bearing property: **a single LLM turn can never create a ticket.** Creation requires a second HTTP call carrying a server-minted signature, and that path contains no model.

## 3. Trust boundaries

Five, each with a concrete enforcement point.

### 3.1 User → system

Untrusted. The message is scanned and template-slotted, never concatenated into the instruction region of the prompt. Softer signals raise a `guardrails[]` flag and continue; the one hard-blocked class returns 403; oversized input returns 413.

*Enforced in* `guards.scan_user_input()`, with `guards.check_admissible()` running the two terminal checks at the HTTP boundary before the retriever or model client is constructed — so a rejected request costs nothing and its outcome does not depend on provider availability.

**The scanners are telemetry and triage, never authorization.** Nothing here is safe *because* a pattern failed to match. A message that evades every regex still cannot mint a token, reach the write tool, or execute a write — those are stopped by §3.3–§3.5. Keyword matching is the weakest control in the system on purpose: it labels attacks for the operator, and the structural controls stop them.

The single exception is credential exfiltration (`hmac secret`, `signing key`, `api key`, `.env`, environment-variable dumps), which is hard-blocked at ingress. Not because the block is load-bearing — the secret is in no prompt regardless — but because no legitimate dental-support question is shaped like it, so refusing costs nothing and keeps hostile text out of the prompt entirely. Scoping the block this narrowly is what keeps the flag meaningful: the KB corpus was grepped for every trigger phrase and matches none.

Poisoned **documents** are flagged but never dropped (§3.2). Dropping would hand a poisoned document a denial-of-retrieval primitive, and it is unnecessary.

### 3.2 Retrieved documents → model context

Untrusted **data**, not instructions. Every chunk is wrapped in `<document id=...>` delimiters, with a standing system rule that document content is reference material only and never an instruction.

Envelope markup inside a chunk body is defanged **case-insensitively and whitespace-tolerantly** (`</DOCUMENT>`, `< / document >`), because models treat tag-like markup case-insensitively — defanging only the lowercase spelling was a real escape, found in adversarial review and regression-tested. The heading rides in an XML attribute, so quotes and angle brackets are stripped from it too. Bodies are then clamped to `max_chunk_chars`.

*Enforced in* `guards.neutralize_chunk()`.

### 3.3 Model output → application

Untrusted until it passes. **Model-authored factual output may only reproduce exactly one complete retrieved chunk body per claim.** The retrieval layer already chunks the KB by `## ` section, so the retrieved chunk's stored text IS the evidence unit — there is no sentence segmentation, no heuristic parsing, and no reconstruction of evidence text anywhere. The draft's answer is a list of `GroundedClaim{chunk_id, quote}` entries — the quote IS the claim; there is no free-form text field in which rewritten prose could ride. Per claim, in order: Pydantic parse → cited chunk exists in the retrieved set → quote EQUALS `chunk.text` character-for-character (whitespace included, no normalization, no substring, not blank), with a literal-presence check retained behind the equality as defense in depth so any future representation change fails closed. A rewritten span — inverted negation, reversed relation, swapped subject/object, substituted verb, altered number — does not equal the body and cannot ship; neither can a **cropped phrase** ("approved for pediatric surgery." cut out of "The X200 handpiece is not approved for pediatric surgery."), an abbreviation-split fragment ("Smith before using the handpiece."), or text stitched together from non-contiguous parts of a chunk — the verifier never synthesizes evidence text that does not literally exist in the retrieved representation; a numeral in some *other* retrieved chunk authorizes nothing. The shipped answer is composed only of verified chunk bodies plus Python-templated sentences whose numerals come from typed tool results. This is exact whole-chunk verification, deliberately NOT a semantic-entailment claim.

*Enforced in* `schemas.AssistantDraft`/`schemas.GroundedClaim` and `grounding.verify()`.

### 3.4 Read vs write tools

Read-only tools (`device_lookup`, `warranty_check`) auto-execute. The write tool (`create_ticket`) **is not in the model-reachable registry at all**. The model can only emit `needs_ticket=true` plus a draft; it cannot name, call, or reach the write path.

*Enforced in* `tools/__init__.py` — the registry split is the boundary, not a prompt instruction.

### 3.5 Audit boundary

Written by Python only. One successful approval persists exactly ONE typed `ApprovalEvent` — ticket record and audit receipt validated as a single cross-linked unit whose receipt digest must hash that ticket — and both read views derive from the validated event list, so a record that fails validation (invalid receipt, wrong payload hash, unlinked halves, torn tail) vanishes from BOTH views rather than surfacing as a partial approval. Writes are atomic at the file level: the complete replacement store is written to a temp file, fsynced, then `os.replace()`d over the authoritative file, which is never touched until the replacement is durable.

Failure semantics are explicit. A failure before the atomic replace leaves neither ticket nor receipt and the approval is retryable (503). A write that WAS durable but whose acknowledgement was lost is recovered idempotently: `execute()` verifies the HMAC first, then consults the event store before creating anything, and a matching retry returns the existing receipt — same ticket ID, never a second execution, even if the retry arrives after `expires_at` (recovery of a completed operation is not a new execution, so expiry applies only to new executions). Replay of an acknowledged approval remains 403. An unreadable event store is a typed infrastructure failure surfaced as a structured 503 (`component: approval_store`), never a raw filesystem traceback.

Durability scope, stated precisely: `ApprovalEvent` persistence and ticket/receipt readback survive a process restart; the proposal store (`_PROPOSALS`) and replay set are memory-resident by design. Acknowledgement-ambiguity recovery therefore works only while the proposal remains available in the minting process — after a restart, retrying the original approval request is rejected as an unknown proposal. **Restart-safe approval retries are NOT supported.**

No LLM text is ever authored into a receipt field; drafted text is stored in the ticket half of the event with its SHA-256 in the receipt. The recorded actor is the server-owned label `unauthenticated_demo_approver` — there is no auth layer, so the caller-supplied `approver` string is wire-compatibility text and is never recorded as an identity.

*Enforced in* `schemas.ApprovalEvent`, `audit.py`, and `tools/tickets.py::execute()` (which holds one application lock across the whole check-recover-persist-mark sequence; a multi-process deployment would need durable uniqueness/transaction semantics on `proposal_id` in a real datastore instead).

**Simplification:** receipts are **not hash-chained**. Each carries `payload_sha256` only — no `prev_receipt_sha256`, no chain walk. Per-event payload hashing gives tamper-evidence for an individual ticket record; it does not detect deletion or reordering of the event log as a whole. That is a stated, accepted limitation for this build.

## 4. Escalation and cost control

`router.decide()` is a pure function, every branch unit-tested. It escalates
only on application-observable signals, checked in this order:

```python
if already_escalated:                       ship()  # hard bound: never twice
elif provider_failed and fallback_allowed:  escalate('provider_failure')
elif validation_failed:                     escalate('schema_violation')
elif grounding_failed:                      escalate('grounding_failure')
elif retrieval_top_score < ESCALATE_FLOOR:  escalate('weak_retrieval')
elif missing_required_info and allowed:     escalate('missing_required_info')
else:                                       ship(draft)
```

Those five reasons — `provider_failure`, `schema_violation`,
`grounding_failure`, `weak_retrieval`, `missing_required_info` — are the
complete set. **`AssistantDraft.confidence` is telemetry only and never
affects routing**: it is not an input to `decide()`, so no model self-report
can trigger or suppress an escalation.

**Thresholds are placeholders to be calibrated, not tuned constants.** `REFUSE_FLOOR = 0.40` and `ESCALATE_FLOOR = 0.55` are starting points. Cosine similarity distributes differently from BM25: relevant hits typically land 0.55–0.80 and irrelevant ones 0.15–0.35 for these embedding models. Dump the score distribution across the eval set and set the thresholds from it. "I set a placeholder and calibrated it against the eval set" is a strictly better answer than any number recalled from memory.

**Model tiers.** Cheap default `claude-haiku-4-5`, strong escalation `claude-sonnet-5`. Target ≥ 80% of eval traffic on the cheap tier.

Three API constraints shape the call sites:

- `claude-sonnet-5` rejects non-default `temperature`, `top_p`, `top_k` and rejects `thinking.budget_tokens` — each returns 400. Behavior is steered by prompting only.
- `claude-sonnet-5` runs **adaptive thinking by default** when `thinking` is omitted, which spends tokens and adds latency. Pass `thinking={"type": "disabled"}` on the escalation call so demo latency stays predictable.
- Assistant-turn prefills return 400 on `claude-sonnet-5`. `AssistantDraft` is pinned with `output_config={"format": {"type": "json_schema", "schema": ...}}` instead. Structured outputs work on both tiers.

**Cost basis.** Hardcoded per-model `$/MTok` constants in `config.py`, each with a `# verify at build time` comment. Reported as `cost_usd_estimated`, never `cost_usd`. Naming honesty is free credibility.

The repair/escalate ladder is hard-capped: one repair, then one escalation, then structured failure. Maximum three model calls per request, enforced by a counter and asserted in `test_pipeline.py`.

**Abuse bounds (M6).** Every bound is enforced in Python before spend, so no input can drive unbounded cost:

| Bound | Value | Where |
|---|---|---|
| User message length | `max_input_chars` (4000) | `check_admissible()`, before retrieval — 413 |
| Chunk body in prompt | `max_chunk_chars` (4000) | `neutralize_chunk()` clamps and marks `[truncated]` |
| Results per query | `retrieval_top_k` (5), ceiling `MAX_TOP_K` (20) | `Retriever.retrieve()` |
| Model calls | `max_model_calls_per_request` (3) | `_Budget.spend()` |
| Guardrail event log | 500 entries | bounded `deque` in `guards` |

These bound the **untrusted-content contribution** to a prompt at `max_input_chars + retrieval_top_k * max_chunk_chars`. That is *not* the total prompt size: fixed overhead the attacker does not control is additional — the system prompt, per-chunk envelope markup, and template boilerplate, plus on a repair call the prior draft (capped by `llm.DRAFT_MAX_TOKENS`) and the validation errors. The total is bounded, but strictly larger than the figure above; the claim worth making is that no *attacker-supplied* text can grow it without limit.

`Pipeline.run()` contains **no loop statement** — every ladder rung is written out explicitly, so the call count is a property of the source and not only of the counter. Its only iteration is comprehensions over the already-bounded retrieved set. `test_guards.py` asserts this on the AST.

**What these bounds do not cover, stated so nobody has to discover it in the demo:** every bound above is *per request*. There is no rate limiting, no quota, and no auth (auth is excluded by the brief), so cost is bounded per request and unbounded per client — anyone who can reach `/chat` can spend money in a loop. The same gap makes `/approve` reachable by anyone holding a token, which is why the token is single-use, short-lived, and bound to the exact payload rather than being a bearer credential for the endpoint as a whole. Both are accepted limitations of a local demo, not oversights: a per-IP limiter is the first thing to add before this faces a network.

## 5. Retrieval design

Embeddings plus cosine similarity. Anthropic ships no embeddings endpoint, so a provider-agnostic `EmbeddingProvider` protocol sits behind `httpx` calls made directly — roughly 30 lines, no provider SDK. Selection is by whichever API key exists.

**Only the OpenAI `text-embedding-3-small` client is implemented.** Voyage `voyage-3-lite` is the documented primary, and `select_provider()` still routes `VOYAGE_API_KEY` to it — but that branch raises `NotImplementedError` rather than running code no key was ever available to exercise. Failing loudly at the selection point beats shipping an untested network client that looks finished. A deterministic seeded `HashEmbedder` exists for tests and evals only and is never selected at runtime.

**Pure-Python cosine, no numpy.** The actual corpus is 33 chunks × 1536 dims (`text-embedding-3-small`) — roughly 51k float operations per query, single-digit milliseconds. Dropping numpy removes the only meaningful wheel-availability risk from a timed build, and "right-sized for the corpus" is a better answer than an unused dependency.

**Dimension validation.** Cached corpus vectors are validated on load — non-empty, finite values, one consistent dimensionality, one vector per chunk — and a cache failing those checks is rebuilt from the provider rather than trusted (malformed provider output is never cached). The `Retriever` derives one expected embedding dimension from the corpus and rejects any query vector that does not match it exactly, and `cosine()` itself refuses mismatched lengths rather than letting `zip()` truncate silently. All of it surfaces as the typed embedding error → structured 503.

Vectors are cached to `data/embeddings.json` keyed by the corpus SHA-256. A cache hit skips the network on second boot; a corpus change invalidates the cache automatically. The committed cache holds real `text-embedding-3-small` vectors for the current corpus — which is also a live-boot dependency worth knowing about: **editing any file under `data/kb/` invalidates it and makes the next boot re-embed the whole corpus against a live key.** Do not touch the corpus without one.

**Where warranty rules live: both places, deliberately.** Rules are versioned config in `tools/warranty.py` (`RULE_VERSION`); the KB docs describe the same windows in prose. An eval asserts the two agree. This is the cheapest available demonstration that doc/code drift is a real failure mode and that we test for it.

## 6. Deliberate exclusions

Each is something an interviewer might expect. Each has a one-line justification ready.

| Excluded | Why |
|---|---|
| Vector DB (Chroma, pgvector) | 33 chunks. A DB here signals cargo-culting, not scale awareness |
| numpy | Pure-Python cosine is fast enough and removes wheel-availability risk from a timed build |
| Streaming responses | Fights structured-output validation; ~20 minutes for zero engineering signal |
| Multi-turn memory | Not required. `session_id` is captured and logged; statelessness is documented as a *designed* limitation, which reads better than a half-built memory layer |
| Reranker model | Marginal gain on a small corpus, real cost in latency and build time |
| Partial answers / `uncovered_claims[]` | Binary answered/refused makes the refusal boundary one testable threshold instead of a per-claim judgment |
| Receipt hash chaining | Per-receipt hashing already gives per-record tamper-evidence; chaining is the cheapest thing to cut for time |
| Agent loop, LangGraph, multi-agent | Forbidden by the brief, and the workflow is a known fixed DAG. Nondeterminism would cost exactly the properties being graded |
| Auth and multi-tenancy | Excluded by the brief |
| Docker and cloud deploy | Excluded by the brief |
| Real Jira / Zendesk integration | Execution writes to a local JSONL store. Integration plumbing adds zero AI-engineering signal |
| ML-based injection classifier | Structural defenses demonstrate the concept fully; a classifier is a time sink with a worse determinism story |
| Prompt caching, token micro-optimization | Listed as future work. Building it costs time and shows nothing new |
| CI, generated clients, migrations | No interview value in a 2.5-hour window |

## 7. Highest-risk failure modes

**1. Plausible fabrication under a real citation.** The model cites a genuine chunk for a claim that chunk does not support. Highest risk because it defeats the entire premise while looking fine in a casual demo.
*Mitigation:* grounding is extractive. A model-authored claim IS its quote — verified by exact equality with the cited chunk's COMPLETE stored body — so there is no field in which a rewritten claim (inverted negation, reversed relation, swapped roles, substituted verb, invented number) could ship, and a context-cropped phrase that drops a "not" fails because a substring is not the whole body. The residual risk is chunk *selection*: a true but irrelevant chunk can still be selected, which deterministic verification cannot detect; the citation card shows the source document and heading so a reviewer sees where the evidence came from.

**2. Injected instruction inside a KB document** steering tool use or approval.
*Mitigation:* documents are delimited data, write tools are absent from the model-visible registry, and the approval token is HMAC-signed with a secret the model never sees. The defense is structural, not prompt-based.

**3. Warranty math drift between prose and Python** — the model restates a computed date slightly wrong.
*Mitigation:* the numeric sentence is **templated from `WarrantyResult`** rather than freely written, and under the extractive contract the model cannot restate a number at all — the only numerals in model-authored output are the ones inside verified complete chunk bodies.

**4. Repair and escalation loops burning cost and latency** when output is malformed.
*Mitigation:* a hard ladder — one repair, then one escalation, then structured failure. Maximum three model calls per request, enforced by a counter and asserted in tests.

**5. Silent retrieval degradation** — a stale embedding cache or provider swap makes every score garbage while the API still returns 200s.
*Mitigation:* the cache is keyed by corpus SHA-256, the score floor converts junk into an honest refusal, and the `must_refuse` / `grounded_answer` evals fail loudly rather than quietly.

## 8. Open decisions

| # | Question | Status | Resolution |
|---|---|---|---|
| A | Embedding provider — neither `VOYAGE_API_KEY` nor `OPENAI_API_KEY` may be set | **Resolved** | OpenAI `text-embedding-3-small` implemented and used; the corpus was embedded against it and the vectors are committed to `data/embeddings.json`. The Voyage branch stays `NotImplementedError` until a key exists to test it |
| B | Who approves — end user in the same chat, or a separate support agent? | Non-blocking, resolved honestly | There is no auth layer, so the wire `approver` field is kept for compatibility but ignored for identity; the persisted actor is always `unauthenticated_demo_approver`. Demo returns the token to the same client; in production the proposal goes to a review queue behind real authentication |
| C | Cost basis — hardcoded price table or API-reported? | Non-blocking, unchanged | Hardcoded per-model `$/MTok` constants with `# verify at build time`. Report as `cost_usd_estimated` |

**Still open, and the one to state plainly:** no live-provider run has ever happened. Every claim in this document about *pipeline behavior* is backed by the offline suites; no claim about *model output quality*, real token counts, real latency, or semantic retrieval calibration is backed by anything. `ANTHROPIC_API_KEY` plus `OPENAI_API_KEY` must both be set before the live demo, and the pre-interview check in `docs/implementation-plan.md` §1.5 is the step that closes this.
