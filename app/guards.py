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

Input injection scanning lands in M6.
"""

import hashlib
import hmac
import json
from datetime import datetime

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


def neutralize_chunk(chunk: Chunk) -> str:
    """Wrap one retrieved chunk as inert reference data.

    Any literal document-envelope markup inside the chunk body is defanged so
    a poisoned document cannot close its own envelope and smuggle text into
    the instruction region.
    """
    body = chunk.text.replace("<document", "&lt;document").replace(
        "</document", "&lt;/document"
    )
    heading = chunk.heading.replace('"', "'")
    return (
        f'<document id="{chunk.chunk_id}" doc="{chunk.doc_id}" heading="{heading}">\n'
        f"{body}\n"
        f"</document>"
    )
