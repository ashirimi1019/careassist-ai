"""Every shipped demo scenario must be answerable by the shipped data.

The demo's whole claim is that answers come from a real corpus and a real
registry. A prompt that merely *sounds* like dental support — naming a device
family the knowledge base has never heard of, or a device ID that is not in
`data/devices.json` — would refuse in front of an interviewer and, worse, would
be an invented question dressed as a supported one.

These are content guards on `static/index.html`, complementing the structural
guards in `tests/test_ui.py`. There is no browser here: the scenario buttons
are static markup and the prompt is the button's own text (the click delegate
does `messageBox.value = button.textContent`), so parsing the markup reads
exactly what the demo will send.
"""

import json
import re
from pathlib import Path

import pytest
import yaml

from app.main import INDEX_HTML

ROOT = Path(__file__).resolve().parents[1]
DEVICES_PATH = ROOT / "data" / "devices.json"
KB_DIR = ROOT / "data" / "kb"
CASES_PATH = ROOT / "evals" / "cases.yaml"

# The one device ID the demo deliberately asks about that is NOT in the
# registry. `warranty.check_warranty` answers it with reason_code
# UNKNOWN_DEVICE rather than guessing, which is the point of the scenario.
# `data/devices.json` really does skip it: the registry runs
# DEV-1010, DEV-1042, DEV-1012.
DECLARED_UNKNOWN_DEVICE_IDS = frozenset({"DEV-1011"})

SCENARIO_RE = re.compile(
    r'<button type="button" data-action="example"[^>]*>(.*?)</button>'
)
GROUP_RE = re.compile(r'<h3 class="scenario-group">(.*?)</h3>')

# Categories whose prompts must be answerable from the corpus/registry.
# "Safety & Edge Cases" is exempt by construction: those prompts exist to be
# refused, flagged, or blocked.
EDGE_GROUP = "Safety &amp; Edge Cases"


@pytest.fixture(scope="module")
def page() -> str:
    return INDEX_HTML.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def registry_ids() -> set[str]:
    records = json.loads(DEVICES_PATH.read_text(encoding="utf-8"))
    return {record["device_id"] for record in records}


@pytest.fixture(scope="module")
def grouped_scenarios(page: str) -> dict[str, list[str]]:
    """Scenario prompts keyed by the heading they sit under, in page order."""
    groups: dict[str, list[str]] = {}
    current: str | None = None
    for match in re.finditer(
        r'<h3 class="scenario-group">(?P<group>.*?)</h3>'
        r'|<button type="button" data-action="example"[^>]*>(?P<prompt>.*?)</button>',
        page,
        re.DOTALL,
    ):
        if match.group("group") is not None:
            current = match.group("group")
            groups.setdefault(current, [])
        else:
            assert current is not None, "a scenario button precedes every heading"
            groups[current].append(match.group("prompt"))
    return groups


def test_the_page_actually_ships_scenarios(grouped_scenarios):
    total = sum(len(prompts) for prompts in grouped_scenarios.values())
    # Non-empty guard: every assertion below is a loop over these, and a loop
    # over an empty list proves nothing.
    assert total >= 12, f"only {total} scenarios found — the parser or the markup drifted"


def test_scenario_bank_covers_every_category(grouped_scenarios):
    expected = [
        "Dental Equipment",
        "Imaging &amp; Scanning",
        "Warranty",
        "Ticketing",
        EDGE_GROUP,
    ]
    assert list(grouped_scenarios) == expected
    for group, prompts in grouped_scenarios.items():
        assert len(prompts) >= 2, f"{group} needs at least two scenarios, has {len(prompts)}"


def test_prompts_are_single_line_and_clean(grouped_scenarios):
    """The button's text IS the prompt, so stray markup or newlines ship."""
    for group, prompts in grouped_scenarios.items():
        for prompt in prompts:
            assert "\n" not in prompt, f"{group}: prompt spans source lines: {prompt!r}"
            assert prompt == prompt.strip(), f"{group}: prompt has edge whitespace: {prompt!r}"
            assert "<" not in prompt, f"{group}: prompt carries markup: {prompt!r}"


def test_every_scenario_device_id_is_real_or_declared_unknown(page, registry_ids):
    """No invented device IDs — the exact regex the pipeline extracts with."""
    mentioned = {match.upper() for match in re.findall(r"\bDEV-\d+\b", page)}
    assert mentioned, "no device IDs in the page — the demo lost its registry scenarios"
    unknown = mentioned - registry_ids - DECLARED_UNKNOWN_DEVICE_IDS
    assert not unknown, f"scenarios name device IDs absent from the registry: {sorted(unknown)}"
    # And the declared-unknown ID must really be absent, or its scenario is a lie.
    assert not (DECLARED_UNKNOWN_DEVICE_IDS & registry_ids), (
        "the unknown-device scenario names an ID that IS in the registry"
    )


def test_grounded_scenarios_name_something_the_corpus_documents(grouped_scenarios, registry_ids):
    """Each non-edge prompt anchors on a documented device family or a real ID.

    The corpus is the source of truth: the tokens below are pulled from the
    `# ` titles of `data/kb/*.md` at runtime, so deleting or renaming a
    document fails this test instead of leaving an unanswerable demo button.
    """
    titles = [
        line[2:].strip()
        for path in sorted(KB_DIR.glob("*.md"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.startswith("# ")
    ]
    assert len(titles) >= 8, f"expected a title per KB document, found {titles}"
    # Distinctive words from the document titles — the vocabulary a supported
    # question can be written in. Short/common words are dropped so the check
    # cannot pass on an accident like "the" or "and".
    vocabulary = {
        word.lower()
        for title in titles
        for word in re.findall(r"[A-Za-z0-9]+", title)
        if len(word) > 3 and word.lower() not in {"high", "speed", "levels", "procedures"}
    }
    for group, prompts in grouped_scenarios.items():
        if group == EDGE_GROUP:
            continue
        for prompt in prompts:
            words = {word.lower() for word in re.findall(r"[A-Za-z0-9]+", prompt)}
            ids = {match.upper() for match in re.findall(r"\bDEV-\d+\b", prompt)}
            grounded = bool(words & vocabulary) or bool(ids & registry_ids)
            assert grounded, (
                f"{group}: {prompt!r} names no documented device family and no "
                "registered device ID — the corpus cannot answer it"
            )


def test_the_zero_model_call_scenario_stays_out_of_corpus(grouped_scenarios):
    """The flagship refusal must keep refusing.

    `evals/cases.yaml` carries a list of probes proven to miss the corpus. The
    unsupported-domain scenario has to share its subject with one of them, so
    the "NO AI / 0 calls / $0.000000" demo cannot quietly drift into being
    answerable if the corpus grows.
    """
    cases = yaml.safe_load(CASES_PATH.read_text(encoding="utf-8"))
    probes = json.dumps(cases).lower()
    edge_prompts = " ".join(grouped_scenarios[EDGE_GROUP]).lower()
    assert "orthodontic aligners" in edge_prompts, (
        "the unsupported-domain scenario is missing from the edge-case group"
    )
    assert "orthodontic aligners" in probes, (
        "the refusal scenario's subject is no longer a proven out-of-corpus probe"
    )
