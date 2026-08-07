"""Trust-boundary guards.

M3 ships the content guard: retrieved chunks are wrapped as delimited data so
document text can never occupy the instruction region of the prompt. The
defense is structural — even if a chunk contains instruction-like text, it
arrives inside a <document> envelope under a standing system rule, and there
is nothing on this code path for injected text to invoke (write tools are not
model-visible; they are unreachable from draft handling entirely).

Input injection scanning (M6) and HMAC token mint/verify (M4) land later.
"""

from app.retrieval import Chunk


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
