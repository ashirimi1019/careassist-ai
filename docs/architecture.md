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
   POST /approve ─► │  LOCKED: verify HMAC ─► persisted-event      │
                    │  check (identical retry -> same receipt,     │
                    │  zero writes) ─► expiry (new executions      │
                    │  only) ─► persist ONE approval event         │
                    │  (ticket record + audit receipt)             │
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
12  Execute        under one lock: verify HMAC -> persisted-event check
                   (identical retry returns the existing receipt, zero writes)
                   -> expiry (NEW executions only)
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

Written by Python only. One successful approval persists exactly ONE typed `ApprovalEvent` — ticket record and audit receipt validated as a single cross-linked unit whose receipt digest must hash that ticket — and both read views derive from the validated event list. A record that fails validation (invalid receipt, wrong payload hash, unlinked halves, torn tail — any non-blank malformed line) makes the store **corrupt and the store fails closed**: reads raise a typed `AuditCorruptionError`, no view is derived, no new approval can be written, and the authoritative file — including the bad record, which is evidence — is left byte-for-byte unchanged. Malformed authoritative data is never silently excluded or rewritten away; repair is a manual, out-of-band operation. Writes are atomic at the file level: the complete replacement store is written to a temp file, fsynced, then `os.replace()`d over the authoritative file, which is never touched until the replacement is durable.

Failure semantics are explicit. A failure before the atomic replace leaves neither ticket nor receipt and the approval is retryable (503). Once the event IS durably persisted, an identical cryptographically valid retry is idempotent: the server cannot know whether the client received the previous HTTP 200 (there is no acknowledgement protocol), so `execute()` verifies the HMAC first, consults the authoritative event store before creating anything, and a matching retry returns the existing receipt — same ticket ID, same receipt ID, zero additional writes, even if the retry arrives after `expires_at` (recovery of a completed operation is not a new execution, so expiry applies only to new executions). "Single use" means one side effect — exactly one `ApprovalEvent` can ever exist per proposal — not "the result can never be returned twice". An unreadable event store, like a corrupt one, is a typed failure surfaced as a structured 503 (`component: approval_store`), never a raw filesystem traceback.

Durability scope, stated precisely: `_PROPOSALS` retains process-lifetime proposal state only while approval may still need execution or acknowledgement recovery. Expired entries are reaped under the same lock as execution and the normal successful path removes state immediately; an ambiguous post-persistence failure may retain it temporarily until retry or reaping resolves the state. Restart-safe pending approval is not supported. The authoritative `ApprovalEvent` persists a fingerprint of the already-verified approval token with the linked ticket and receipt, so an identical completed retry recovers after expiry or restart without an unbounded in-process replay set.

No LLM text is ever authored into a receipt field; drafted text is stored in the ticket half of the event with its SHA-256 in the receipt. The recorded actor is the server-owned label `unauthenticated_demo_approver` — there is no auth layer, so the caller-supplied `approver` string is wire-compatibility text and is never recorded as an identity.

*Enforced in* `schemas.ApprovalEvent`, `audit.py`, and `tools/tickets.py::execute()` (which holds one application lock across the whole check-recover-persist sequence; a multi-process deployment would need durable uniqueness/transaction semantics on `proposal_id` in a real datastore instead).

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
- The adapter accepts only a normal `end_turn` with exactly one nonempty text block. `max_tokens` and `model_context_window_exceeded` are typed output-capacity failures, provider `refusal` has its own typed subtype, and empty/unexpected response shapes are provider failures. They use the bounded provider-fallback path and map unresolved generation to 503; they never masquerade as schema repair or evidence refusal. The verified SDK range is `anthropic>=0.120.2,<0.121`.

**Cost basis.** Hardcoded per-model `$/MTok` constants in `config.py`, each with a `# verify at build time` comment. Reported as `cost_usd_estimated`, never `cost_usd`. Naming honesty is free credibility.

The repair/escalate ladder is hard-capped: one repair, then one escalation, then structured failure. Maximum three model calls per request, enforced by a counter and asserted in `test_pipeline.py`.

**Abuse bounds (M6).** Every bound is enforced in Python before spend, so no input can drive unbounded cost:

| Bound | Value | Where |
|---|---|---|
| User message length | `max_input_chars` (4000) | `check_admissible()`, before retrieval — 413 |
| Chunk/evidence body | `max_chunk_chars` (384), `max_chunk_utf8_bytes` (384), and compact-JSON string bytes (400) | exact corpus representation validation before embedding; prompt clamp is defense in depth |
| Results per query | `retrieval_top_k` (5), ceiling `MAX_TOP_K` (20) | `Retriever.retrieve()` |
| Model calls | `ABSOLUTE_MAX_MODEL_CALLS` (3) — config may not exceed it. A policy-required escalation is fail-closed in both directions: one the budget cannot fund is a 503, and one whose strong call *and* single strong-tier repair both return unusable output is also a 503 (`component=model_policy`) — the provisional cheap draft never ships | `Settings` validation + `_Budget` (explicit exceptions, `-O`-proof) + `_commit_required_escalation` |
| Guardrail event log | 500 entries | bounded `deque` in `guards` |

These bound the **untrusted-content contribution** to a prompt at `max_input_chars + retrieval_top_k * max_chunk_chars`. Separately, every variable model-authored `AssistantDraft` string has an explicit character or enum bound and, where escaping matters, a compact-JSON byte bound.

**Draft capacity is three limits in three units, and none converts into another.** Conflating them is the specific error this section used to make.

| Limit | Unit | What it bounds | Enforced |
|---|---|---|---|
| `DRAFT_MAX_TOKENS` (1,536) | provider tokens | the provider's generation budget for one draft call | the provider itself — `stop_reason` `max_tokens` / `model_context_window_exceeded` becomes `ProviderOutputCapacityError` |
| `DRAFT_CANONICAL_JSON_BYTE_BUDGET` (2,048) | bytes, **post-parse** | the compact JSON size of an already-validated `AssistantDraft` — application state, repair payloads, logs | `Settings` validation at boot |
| `DRAFT_RAW_RESPONSE_MAX_BYTES` (8,192) | bytes, **pre-parse** | the response text as it arrives, before `json.loads` and before Pydantic | `pipeline._draft` → `ProviderResponseTooLargeError` |

Boot validation constructs the field-maximal valid two-claim draft and serializes it compactly: the current canonical worst case is **1,372 UTF-8 bytes**, inside the 2,048-byte canonical budget. That is a statement about the *parsed* object only. It does **not** bound the raw wire form — `"a"` is six raw bytes that parse to one character, and a numeric lexeme may run for kilobytes while parsing to an ordinary float — and it does **not** predict tokens in either direction. The raw bound is derived separately: the largest *legal* escaping of a character-maximal valid draft is **7,305 bytes**, so 8,192 comfortably admits the application's expected structured-output representations — that modeled worst case included — and rejects pathological output before the parser sees it. It is deliberately *not* claimed to admit every legal JSON serialization of a valid draft: JSON allows arbitrary insignificant whitespace and arbitrarily long numeric spellings, so no finite bound could. Under that bound the parser still runs, and `json.loads` can fail with more than `JSONDecodeError` — a numeric lexeme past CPython's integer-string conversion limit raises `ValueError`, deep nesting raises `RecursionError` — so both are treated as unusable model *content* and enter the bounded repair ladder rather than escaping as a 500. Both invariants are re-checked at boot, so contradictory settings fail validation; a corpus chunk above any configured evidence-unit ceiling likewise fails pipeline construction as configuration rather than later becoming a false evidence refusal.

The **provider-facing schema is a generation aid, never an enforcement boundary.** `ASSISTANT_DRAFT_SCHEMA` states the full application contract; what goes on the wire is `PROVIDER_ASSISTANT_DRAFT_SCHEMA`, derived through the pinned SDK's own `anthropic.transform_schema()`, which strips `minLength`/`maxLength`/`pattern`/`maxItems` from keyword position and appends them to the description. So the model reads the restrictions but the request matches the documented structured-output contract. Pydantic re-enforces every one of them on parse — with `strict=True` on the three provider-parsed models, so `"0.5"` is not a confidence and `1` is not a boolean — and output that satisfies the provider schema while violating the application contract feeds the ordinary bounded repair ladder. Grounding still requires the exact whole chunk with no truncation.

`Pipeline.run()` contains **no loop statement** — every ladder rung is written out explicitly, so the call count is a property of the source and not only of the counter. Its only iteration is comprehensions over the already-bounded retrieved set. `test_guards.py` asserts this on the AST.

**What these bounds do not cover, stated so nobody has to discover it in the demo:** every bound above is *per request*. There is no rate limiting, no quota, and no auth (auth is excluded by the brief), so cost is bounded per request and unbounded per client — anyone who can reach `/chat` can spend money in a loop. The same gap makes `/approve` reachable by anyone holding a token, which is why the token is single-side-effect (at most one `ApprovalEvent` per proposal, identical retries returning the same receipt), short-lived, and bound to the exact payload rather than being a bearer credential for the endpoint as a whole. Both are accepted limitations of a local demo, not oversights: a per-IP limiter is the first thing to add before this faces a network.

## 5. Retrieval design

Embeddings plus cosine similarity. Anthropic ships no embeddings endpoint, so a provider-agnostic `EmbeddingProvider` protocol sits behind `httpx` calls made directly — roughly 30 lines, no provider SDK. Selection is by whichever API key exists.

**Only the OpenAI `text-embedding-3-small` client is implemented.** Voyage `voyage-3-lite` is the documented primary, and `select_provider()` still routes `VOYAGE_API_KEY` to it — but that branch raises `NotImplementedError` rather than running code no key was ever available to exercise. Failing loudly at the selection point beats shipping an untested network client that looks finished. A deterministic seeded `HashEmbedder` exists for tests and evals only and is never selected at runtime.

**Pure-Python cosine, no numpy.** The actual corpus is 33 chunks × 1536 dims (`text-embedding-3-small`) — roughly 51k float operations per query, single-digit milliseconds. Dropping numpy removes the only meaningful wheel-availability risk from a timed build, and "right-sized for the corpus" is a better answer than an unused dependency.

**Dimension validation.** Cached corpus vectors are validated on load — non-empty, finite values, one consistent dimensionality, one vector per chunk — and a cache failing those checks is rebuilt from the provider rather than trusted (malformed provider output is never cached). The `Retriever` derives one expected embedding dimension from the corpus and rejects any query vector that does not match it exactly, and `cosine()` itself refuses mismatched lengths rather than letting `zip()` truncate silently. All of it surfaces as the typed embedding error → structured 503.

Vectors are cached to `data/embeddings.json` keyed by `embedded_sha256`, a fingerprint of the exact ordered `(chunk_id, chunk.text)` pairs sent to the provider, plus the provider/model name — never just source-document hashes, so a chunker change that alters chunk text over unchanged source bytes still misses, while a chunker refactor producing byte-identical chunk text still hits. A cache hit skips the network on second boot; any change to the embedded text invalidates the cache automatically. The committed cache holds real `text-embedding-3-small` vectors for the current corpus — which is also a live-boot dependency worth knowing about: **editing any file under `data/kb/` invalidates it and makes the next boot re-embed the whole corpus against a live key.** Do not touch the corpus without one.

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
*Mitigation:* the cache is fingerprinted over the exact embedded chunk text, the score floor converts junk into an honest refusal, and the `must_refuse` / `grounded_answer` evals fail loudly rather than quietly.

## 8. Open decisions

| # | Question | Status | Resolution |
|---|---|---|---|
| A | Embedding provider — neither `VOYAGE_API_KEY` nor `OPENAI_API_KEY` may be set | **Resolved** | OpenAI `text-embedding-3-small` implemented and used; the corpus was embedded against it and the vectors are committed to `data/embeddings.json`. The Voyage branch stays `NotImplementedError` until a key exists to test it |
| B | Who approves — end user in the same chat, or a separate support agent? | Non-blocking, resolved honestly | There is no auth layer, so the wire `approver` field is kept for compatibility but ignored for identity; the persisted actor is always `unauthenticated_demo_approver`. Demo returns the token to the same client; in production the proposal goes to a review queue behind real authentication |
| C | Cost basis — hardcoded price table or API-reported? | Non-blocking, unchanged | Hardcoded per-model `$/MTok` constants with `# verify at build time`. Report as `cost_usd_estimated` |

**Still open, and the one to state plainly:** no live-provider run has ever happened. Every claim in this document about *pipeline behavior* is backed by the offline suites; no claim about *model output quality*, real token counts, real latency, or semantic retrieval calibration is backed by anything. `ANTHROPIC_API_KEY` plus `OPENAI_API_KEY` must both be set before the live demo, and the pre-interview check in `docs/implementation-plan.md` §1.5 is the step that closes this.
