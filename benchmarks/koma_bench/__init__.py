# SPDX-License-Identifier: Apache-2.0
"""koma-bench: deterministic zero-weight regression suite for open-koma v3 critics."""

from benchmarks.koma_bench.fixtures import DEFECT_CLASSES, run_koma_bench

__all__ = ["DEFECT_CLASSES", "run_koma_bench"]
