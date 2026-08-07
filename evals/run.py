"""CLI entry point: `uv run python -m evals.run`.

Exit code 0 only when every case passes AND every gate holds. Anything else
is a non-zero exit, so the suite is usable as a check rather than as a
report that has to be read carefully to notice a regression.
"""

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from evals.report import build_report, render_console, render_markdown, save
from evals.runner import CASES_PATH, run_suite

EVALS_DIR = Path(__file__).resolve().parent
DEFAULT_JSON = EVALS_DIR / "baseline.json"
DEFAULT_MARKDOWN = EVALS_DIR / "BASELINE.md"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evals.run",
        description="CareAssist AI deterministic eval suite (M7).",
    )
    parser.add_argument("--cases", type=Path, default=CASES_PATH, help="dataset path")
    parser.add_argument(
        "--embeddings",
        choices=["hash", "live"],
        default="hash",
        help=(
            "hash (default): offline deterministic embedder, no network. "
            "live: the real provider selected by whichever API key is set — "
            "required for genuine retrieval-threshold calibration, which is "
            "still PENDING."
        ),
    )
    parser.add_argument("--only", default="", help="comma-separated case_ids to run")
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON, help="baseline JSON output path")
    parser.add_argument(
        "--markdown", type=Path, default=DEFAULT_MARKDOWN, help="baseline markdown output path"
    )
    parser.add_argument("--no-save", action="store_true", help="print only; write no artifacts")
    args = parser.parse_args(argv)

    only = [c.strip() for c in args.only.split(",") if c.strip()] or None
    dataset, results, distribution = run_suite(
        cases_path=args.cases, embeddings=args.embeddings, only=only
    )
    report = build_report(dataset, results, distribution)

    print(render_console(report, results))

    if not args.no_save and only is None:
        generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        save(report, args.json, render_markdown(report, results, generated_at), args.markdown)
        print(f"\nwrote {args.json}")
        print(f"wrote {args.markdown}")
    elif only is not None:
        print("\n(filtered run: no baseline artifacts written)")

    return 0 if report["suite_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
