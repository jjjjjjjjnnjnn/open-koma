#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CLI runner for koma-bench deterministic regression suite (zero top-level heavy deps)."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run koma-bench 11-defect + clean-control deterministic suite.")
    ap.add_argument("--json", action="store_true", help="Emit strict RFC-8259 JSON report to stdout.")
    args = ap.parse_args(list(argv) if argv is not None else None)

    from benchmarks.koma_bench import run_koma_bench

    report = run_koma_bench()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(
            f"[koma-bench] passed={report['passed']} caught={report['caught']}/{report['total_defects']} "
            f"clean={report['clean_passed']}/{report['total_clean']} false_rejects={report['false_rejects']} "
            f"AWE={report['awe']:.1f}"
        )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
