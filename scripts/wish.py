"""Backward-compatible thin wrapper forwarding to `koma_h3.cli`.

Example:
    python -X utf8 -B scripts/wish.py --wish "Create a 40s cel-shaded rain station mystery short" --dry-run
"""

from __future__ import annotations

from pathlib import Path
import sys

STUDIO_ROOT = Path(__file__).resolve().parents[1]
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from koma_h3.cli import (  # noqa: E402
    _default_out_dir,
    _summarize,
    build_arg_parser,
    main,
)

__all__ = [
    "STUDIO_ROOT",
    "_default_out_dir",
    "_summarize",
    "build_arg_parser",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
