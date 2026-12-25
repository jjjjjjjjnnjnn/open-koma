"""Stage 1 plan-only keyframe geometry executor (Apache-2.0, stdlib only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from koma_h3.contracts_types import StageExecutionReport


class PlanOnlyKeyframeExecutor:
    """Honest Stage 1 planner emitting keyframe geometry & palette metadata without pixels."""

    def execute_keyframe(
        self,
        ir: Any,
        *,
        out_dir: Path | None = None,
        dry_run: bool = True,
    ) -> StageExecutionReport:
        _ = out_dir
        first_cs = ir.color_script[0]["color_script"] if ir.color_script else {}
        keyframe_plan = {
            "backend_mode": "native_in_process_keyframe",
            "width": int(ir.width),
            "height": int(ir.height),
            "target_width": int(ir.target_width),
            "target_height": int(ir.target_height),
            "primary_palette": str(first_cs.get("palette_name") or ""),
            "dominant_hex": str(first_cs.get("dominant_hex") or ""),
            "active_props": list((ir.story_script or {}).get("active_props") or ()),
            "dry_run": bool(dry_run),
        }
        return StageExecutionReport(
            stage_id="stage_1_keyframe",
            status="plan_only",
            backend_id="native_keyframe_planner",
            artifacts={"keyframe_plan": keyframe_plan},
            metrics={"pixels_rendered": 0},
            error="",
        )


__all__ = ["PlanOnlyKeyframeExecutor"]
