"""Plan-only DirectorIR extras builder for `NativeFilmEngine` (zero torch)."""

from __future__ import annotations

from typing import Any

from koma_h3.timing.timeline_ledger import compute_timeline_duration_ledger
from koma_h3.runtime._fx_packaging_contrast import (
    PackagingOverlayItem,
    PackagingTimelineSpec,
    validate_packaging_readability,
)
from koma_h3.runtime.native_av_ops import (
    MultiShotNarrativeRoPE,
    WindowPromptSpanPlanner,
)

RENDER_STATUS_PLAN_ONLY = "plan_only"
RENDER_STATUS_REQUIRES_RENDERER = "plan_only_requires_external_legacy_or_in_process_dit"


def build_native_plan_extras(
    ir: Any,
    *,
    render_status: str = RENDER_STATUS_PLAN_ONLY,
    native_llm_load_error: str = "",
) -> dict[str, Any]:
    """Derive honest plan-only artifacts (RoPE, prompt windows, ledger, risk, packaging)."""
    from koma_h3.harness.surgical_repair import select_risk_segment_first

    blocks = list(ir.blocks)
    frame_counts = [int(b.frame_count) for b in blocks]
    rope = MultiShotNarrativeRoPE.compute_narrative_rope_schedule(frame_counts)
    windows = WindowPromptSpanPlanner.build_temporal_prompt_windows(
        [
            {
                "shot_id": b.block_id,
                "frame_count": int(b.frame_count),
                "prompt": f"{b.role}: {b.speaker_id} / {b.emotion} / {b.camera_framing}",
            }
            for b in blocks
        ]
    )
    transitions: list[dict[str, Any]] = []
    for b in blocks[:-1]:
        t_out = str(b.transition_out or "").lower()
        if "dissolve" in t_out or "crossfade" in t_out:
            transitions.append({"kind": "overlap_transition", "duration_s": 0.5, "from_index": int(b.index)})
        else:
            transitions.append({"kind": "hard_cut", "duration_s": 0.0, "from_index": int(b.index)})
    ledger = compute_timeline_duration_ledger([float(b.duration_s) for b in blocks], transitions)
    risk_idx = int(select_risk_segment_first(blocks))

    cursor = 0.0
    overlay_items: list[PackagingOverlayItem] = []
    for b in blocks:
        text = str(b.dialogue_zh or "").strip()
        if text:
            overlay_items.append(
                PackagingOverlayItem(
                    item_id=f"sub_{b.block_id}",
                    text=text,
                    start_s=round(cursor, 4),
                    duration_s=round(float(b.duration_s), 4),
                )
            )
        cursor += float(b.duration_s)
    packaging_spec = PackagingTimelineSpec(
        items=tuple(overlay_items),
        fps=int(ir.fps),
        total_duration_s=round(cursor, 4),
    )
    packaging_audit = validate_packaging_readability(packaging_spec)

    return {
        "render_status": str(render_status),
        "pixels_rendered": False,
        "in_process_dit_available": False,
        "native_llm_load_error": str(native_llm_load_error or ""),
        "narrative_rope_schedule": rope,
        "temporal_prompt_windows": windows,
        "timeline_duration_ledger": ledger,
        "risk_segment_first_idx": risk_idx,
        "packaging_audit": packaging_audit,
    }


__all__ = [
    "RENDER_STATUS_PLAN_ONLY",
    "RENDER_STATUS_REQUIRES_RENDERER",
    "build_native_plan_extras",
]
