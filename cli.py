#!/usr/bin/env python3
"""Unified CLI dispatcher for native `rag-processor` command."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Route CLI invocations to local heuristic processor or Gemini AI processor (`--ai` / `--gemini`)."""
    args_list = list(sys.argv[1:] if argv is None else argv)

    use_ai = any(arg in ("--ai", "--gemini") for arg in args_list)
    if use_ai:
        filtered_args = [arg for arg in args_list if arg not in ("--ai", "--gemini")]
        import rag_processor

        rag_processor.main(filtered_args)
        return 0

    import rag_processor_local

    return rag_processor_local.main(args_list)


if __name__ == "__main__":
    sys.exit(main())
