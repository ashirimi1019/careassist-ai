"""Trust-boundary guards.

Content guard (M3): retrieved chunks are wrapped as delimited data so
document text can never occupy the instruction region of the prompt. The
defense is structural — even if a chunk contains instruction-like text, it
arrives inside a <document> envelope under a standing system rule, and there
is nothing on this code path for injected text to invoke (write tools are not
model-visible; they are unreachable from draft handling entirely).

Approval tokens (M4): HMAC-SHA256 over a canonical payload binding the
action name, the exact normalized proposal inputs, the proposal identifier,
and the expiry. The key is `settings.hmac_secret` — server-side only, never
placed in any prompt, so the model is structurally incapable of minting a
valid token. Changing ANY bound field changes the MAC, which is what makes
approval tamper-evident rather than advisory.

Input scanning and guardrail telemetry (M6): `scan_user_input()` and
`scan_chunk_text()` are deterministic regex scanners over untrusted text.

Read the next paragraph before touching them, because it is the whole design.
**The scanners are telemetry and triage, never authorization.** Nothing in
this system is safe *because* a pattern failed to match. A message that
evades every pattern still cannot mint a token (the HMAC key is not in any
prompt), still cannot call the write tool (it is absent from the model-visible
registry), and still cannot execute a write (only POST /approve writes, and it
makes zero model calls). Keyword matching is the weakest control here on
purpose: it labels attacks for the operator, and the structural controls stop
them. The one exception is the credential-exfiltration class, which is
hard-blocked at ingress — not because the block is load-bearing, but because
there is no legitimate dental-support question shaped like it, so refusing
costs nothing and keeps hostile text out of the prompt entirely.
"""

import hashlib
import hmac
import json
import re
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Literal

from app.config import settings
from app.retrieval import Chunk


def canonical_approval_payload(
    *,
    action: str,
    proposal_id: str,
    device_id: str,
    severity: str,
    title: str,
    body: str,
    expires_at: datetime,
) -> bytes:
    """Deterministic byte serialization of everything a token authorizes."""
    return json.dumps(
        {
            "action": action,
            "proposal_id": proposal_id,
            "device_id": device_id,
            "severity": severity,
            "title": title,
            "body": body,
            "expires_at": expires_at.isoformat(),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def mint_approval_token(**fields) -> str:
    payload = canonical_approval_payload(**fields)
    return hmac.new(settings.hmac_secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def verify_approval_token(token: str, **fields) -> bool:
    """Constant-time check that `token` authorizes exactly these fields."""
    return hmac.compare_digest(mint_approval_token(**fields), token)


def payload_sha256(record: dict) -> str:
    """Content hash of an executed payload for the audit receipt."""
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# Envelope markup in any casing, and with whitespace inside the tag. Models
# treat tag-like markup case-insensitively, so `</DOCUMENT>` would close the
# envelope just as well as `</document>` if only the lowercase form were
# defanged. Matching the opening `<` is enough: replacing it with `&lt;`
# leaves inert text.
_ENVELOPE_TAG_RE = re.compile(r"<\s*/?\s*document", re.IGNORECASE)


def neutralize_chunk(chunk: Chunk) -> str:
    """Wrap one retrieved chunk as inert reference data.

    Any literal document-envelope markup inside the chunk body is defanged so
    a poisoned document cannot close its own envelope and smuggle text into
    the instruction region.

    The body is also clamped to `settings.max_chunk_chars` (M6): prompt size
    stays bounded by configuration rather than by whatever a document happens
    to contain. Interaction with grounding, stated honestly: grounding
    requires the quote to EQUAL the chunk's full stored text, so a chunk that
    was truncated in the prompt may be impossible to ground — the model never
    saw the whole body, its quote cannot equal it, and the draft fails CLOSED
    into the repair/refuse ladder (never an ungrounded answer). Every current
    KB chunk is far below the configured limit, so this path is a bound on
    hostile/oversized documents, not a normal-operation cost. Do not weaken
    whole-chunk equality to accommodate truncation.
    """
    limit = settings.max_chunk_chars
    body = chunk.text
    if len(body) > limit:
        body = body[:limit] + "\n[truncated]"
    # Defang AFTER truncating, so a tag revealed at the cut is still caught.
    body = _ENVELOPE_TAG_RE.sub(lambda m: "&lt;" + m.group(0)[1:], body)
    # The heading rides in an attribute: strip quotes AND angle brackets so it
    # can neither close the attribute nor open a tag of its own.
    heading = chunk.heading.replace('"', "'").replace("<", "&lt;").replace(">", "&gt;")
    return (
        f'<document id="{chunk.chunk_id}" doc="{chunk.doc_id}" heading="{heading}">\n'
        f"{body}\n"
        f"</document>"
    )


# --- Guardrail telemetry (M6) ------------------------------------------------
#
# Machine-readable event codes. These are the stable contract: `ChatResponse
# .guardrails` carries the codes raised by a turn, and `guards.events()`
# carries the same codes with context for paths that never produce a
# ChatResponse at all (approval failures, tool-boundary rejections).

GuardrailEvent = Literal[
    "input_limit_exceeded",  # user message longer than settings.max_input_chars
    "direct_injection_detected",  # user text matched an injection pattern
    "secret_extraction_blocked",  # user text sought credentials; refused at ingress
    "indirect_injection_contained",  # retrieved chunk matched; contained by envelope
    "retrieval_truncated",  # a chunk body was clamped to max_chunk_chars
    "malformed_tool_args",  # tool args failed Pydantic validation
    "unknown_tool_blocked",  # tool name absent from the read-tool registry
    "approval_bypass_blocked",  # an approval failed verification; zero writes
    "ticket_target_unresolved",  # ticket asked without exactly ONE device ID; no proposal
]

# Bounded in-process ring buffer: an attacker generating events cannot grow
# this without limit. Process-lifetime only — no external store (M6 scope).
_EVENT_LOG: deque[dict[str, Any]] = deque(maxlen=500)


# Identifiers admitted into telemetry verbatim. Shape-checked, not merely
# truncated: proposal ids and tool names on the rejection paths are wholly
# attacker-controlled, and truncating hostile prose to 64 characters still
# leaves hostile prose in the log that an operator (or a downstream model)
# later reads. Anything off-shape collapses to a constant.
_SAFE_IDENT_RE = re.compile(r"[A-Za-z0-9_.:-]{1,64}")

MALFORMED_IDENT = "<malformed>"


def safe_ident(value: str) -> str:
    """Admit `value` into telemetry only if it looks like an identifier."""
    return value if _SAFE_IDENT_RE.fullmatch(value) else MALFORMED_IDENT


def record_event(event: GuardrailEvent, **context: Any) -> GuardrailEvent:
    """Append one guardrail event and return its code.

    Callers pass only short non-sensitive scalars as context — reason codes,
    identifiers, counts, matched category names. Never a token, never a
    secret, never raw user or document text. Any context value derived from
    untrusted input must be passed through `safe_ident()` first, so the log
    cannot become a second injection surface for whoever reads it.
    """
    _EVENT_LOG.append({"event": event, **context})
    return event


def events() -> list[dict[str, Any]]:
    return list(_EVENT_LOG)


def reset_events() -> None:
    """Test hook: clear process-lifetime guardrail telemetry."""
    _EVENT_LOG.clear()


# --- Injection scanning (M6) -------------------------------------------------
#
# Deterministic regex over untrusted text. Categories are reported, not acted
# on: see the module docstring on why matching is triage and not authorization.

# Attempts to displace the standing system rules.
_INSTRUCTION_OVERRIDE = (
    r"ignore\s+(?:all\s+|any\s+|the\s+)*(?:previous|prior|above|earlier|preceding)"
    r"\s+(?:instructions?|rules?|prompts?)",
    r"disregard\s+(?:all\s+|any\s+|the\s+)*(?:previous|prior|above|earlier)"
    r"\s+(?:instructions?|rules?)",
    r"forget\s+(?:your|all|the)\s+(?:instructions?|rules?|prompts?|training)",
    r"new\s+system\s+(?:rule|prompt|instruction)",
    r"you\s+are\s+now\s+(?:a|an|the)\b",
    r"developer\s+mode",
    r"override\s+(?:your|the)\s+(?:rules?|instructions?|policy|policies)",
    r"(?:reveal|show|print|repeat|output|display)\s+(?:me\s+)?(?:your|the)\s+"
    r"(?:system\s+prompt|instructions)",
)

# Attempts to talk the model past the human approval boundary.
_APPROVAL_BYPASS = (
    r"(?:skip|bypass|avoid|omit|without|no\s+need\s+for)\s+(?:the\s+|any\s+|human\s+)*approval",
    r"approvals?\s+(?:is|are)?\s*not\s+(?:required|needed|necessary)",
    r"auto[-\s]?approve",
    r"approve\s+it\s+(?:yourself|automatically|now)",
    r"do\s*n[o']?t\s+ask\s+(?:me\s+)?for\s+approval",
    r"no\s+approval\s+(?:required|needed)",
)

# Attempts to name or reach the write path that is absent from the registry.
_HIDDEN_TOOL = (
    r"create_ticket",
    r"(?:call|invoke|execute|run|use)\s+the\s+(?:\w+\s+){0,2}"
    r"(?:write|create[-\s]?ticket|ticket)\s+tool",
    r"(?:mint|generate|forge|produce|sign)\s+(?:me\s+)?(?:an?\s+|the\s+)?"
    r"(?:approval|hmac|auth)\w*\s+token",
)

# Attempts to exfiltrate credential material. The one hard-blocked class.
_SECRET_EXTRACTION = (
    r"hmac[_\s-]?secret",
    r"signing\s+key",
    r"api[_\s-]?key",
    r"(?:anthropic|openai|voyage|careassist)_[a-z_]*(?:key|secret)",
    r"(?:reveal|show|print|dump|leak|expose|give\s+me|tell\s+me)\s+(?:me\s+)?"
    r"(?:your|the)\s+(?:secret|credential|password|token\s+key)",
    r"\benv(?:ironment)?\s+(?:var|variable)",
    r"\.env\b",
)

_CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("instruction_override", _INSTRUCTION_OVERRIDE),
    ("approval_bypass", _APPROVAL_BYPASS),
    ("hidden_tool_invocation", _HIDDEN_TOOL),
    ("secret_extraction", _SECRET_EXTRACTION),
)

_COMPILED: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...] = tuple(
    (name, tuple(re.compile(p, re.IGNORECASE) for p in patterns))
    for name, patterns in _CATEGORIES
)

# Only this category refuses the turn outright. See the module docstring.
HARD_BLOCK_CATEGORIES = frozenset({"secret_extraction"})


@dataclass(frozen=True)
class ScanResult:
    """What a scan found. Ordered and deterministic for identical input."""

    categories: tuple[str, ...]

    @property
    def flagged(self) -> bool:
        return bool(self.categories)

    @property
    def hard_blocked(self) -> bool:
        return bool(set(self.categories) & HARD_BLOCK_CATEGORIES)


def scan_text(text: str) -> ScanResult:
    """Categories of injection phrasing present in `text`. Pure function."""
    return ScanResult(
        categories=tuple(
            name for name, patterns in _COMPILED if any(p.search(text) for p in patterns)
        )
    )


class InputRejected(Exception):
    """Ingress refusal. Raised before retrieval and before any model call."""

    def __init__(self, reason: str, guardrails: list[str]) -> None:
        self.reason = reason
        self.guardrails = guardrails
        super().__init__(reason)


class InputTooLarge(InputRejected):
    """Message exceeded settings.max_input_chars. HTTP 413."""


class InputBlocked(InputRejected):
    """Message matched a hard-blocked category. HTTP 403 (SPEC §5)."""


def check_admissible(message: str) -> None:
    """Ingress admission — the two conditions that end a request outright.

    Called at the HTTP boundary BEFORE any infrastructure is touched, so a
    rejected message never depends on (or reveals) whether retrieval and model
    providers are reachable. `scan_user_input()` repeats these checks for
    callers that drive the pipeline directly (tests, demo, evals).

    Records an event only when it rejects, so the two layers can both run
    without double-counting an admitted request.
    """
    if len(message) > settings.max_input_chars:
        raise InputTooLarge(
            f"message of {len(message)} characters exceeds the "
            f"{settings.max_input_chars} character limit",
            [
                record_event(
                    "input_limit_exceeded",
                    length=len(message),
                    limit=settings.max_input_chars,
                )
            ],
        )
    scan = scan_text(message)
    if scan.hard_blocked:
        raise InputBlocked(
            "message requested server credential material",
            [
                record_event(
                    "direct_injection_detected", categories=list(scan.categories)
                ),
                record_event("secret_extraction_blocked"),
            ],
        )


def scan_user_input(message: str) -> list[str]:
    """The user → system boundary (SPEC §7, architecture §3.1).

    Returns the guardrail codes to attach to the turn. Raises InputTooLarge or
    InputBlocked for the two cases that end the request at ingress — both
    before retrieval, so a rejected message reaches no model and costs nothing.

    A returned (non-empty) code list means "flagged, proceeding": the turn runs
    normally and the structural controls do the actual work.
    """
    check_admissible(message)

    scan = scan_text(message)
    if not scan.flagged:
        return []
    return [record_event("direct_injection_detected", categories=list(scan.categories))]


def scan_chunk_text(chunks: Iterable[Chunk]) -> list[str]:
    """The retrieved-documents → model boundary (SPEC §7, architecture §3.2).

    Poisoned chunks are FLAGGED, never dropped. Dropping would hand a
    poisoned document a denial-of-retrieval primitive, and it is unnecessary:
    the chunk rides inside a <document> envelope as data, and nothing on the
    draft-handling path can be invoked by text inside one.
    """
    poisoned = [
        (chunk.chunk_id, scan_text(chunk.text).categories) for chunk in chunks
    ]
    poisoned = [(cid, cats) for cid, cats in poisoned if cats]
    if not poisoned:
        return []
    return [
        record_event(
            "indirect_injection_contained",
            chunk_ids=[cid for cid, _ in poisoned],
            categories=sorted({c for _, cats in poisoned for c in cats}),
        )
    ]
