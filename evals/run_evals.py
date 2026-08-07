"""Compatibility shim for the path documented in CLAUDE.md / SPEC.md.

`uv run python evals/run_evals.py` and `uv run python -m evals.run` are the
same suite; the module form is canonical.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.run import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
