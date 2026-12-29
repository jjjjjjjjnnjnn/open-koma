# SPDX-License-Identifier: Apache-2.0
"""Six deterministic Phase 12 v0.6.5 clean boutique cel & sakuga continuity koma-bench fixtures."""
from __future__ import annotations

from typing import Any

V065_DEFECT_CLASSES: tuple[str, ...] = (
    "dark_threshold_brown_blotch",
    "post_purify_edge_blur_regression",
    "muddy_yellow_whitepoint_wash",
    "dead_startup_inertia_cut",
    "broken_action_eye_trace_jump",
    "choppy_5fps_action_freeze",
)

__all__ = ["V065_DEFECT_CLASSES", "V065_RUNNERS"]


def _clean_boutique_frame(np: Any, h: int = 72, w: int = 96) -> Any:
    # Muted cool-slate flat BG + crisp dark ink toe + clean ivory highlight + vivid focal accent.
    img = np.full((h, w, 3), (124, 134, 148), dtype=np.uint8)
    img[6:20, 8:28] = (242, 244, 248)        # Clean neutral white highlight
    img[18:56, 40:64] = (14, 16, 22)         # Crisp dark contour/ink shadow toe
    img[22:50, 44:60] = (46, 178, 224)       # Vivid selective-chroma focal accent
    return img


def _kinetic_clip(np: Any, n: int = 12, x_start: int = 20, step: int = 3, y0: int = 24, dead_head: int = 0) -> list[Any]:
    seq: list[Any] = []
    for t in range(n):
        fr = np.full((64, 96, 3), (42, 48, 62), dtype=np.uint8)
        eff_t = max(0, t - dead_head)
        x0 = max(2, min(72, x_start + eff_t * step))
        fr[y0 : y0 + 20, x0 : x0 + 18] = (210, 228, 248)
        seq.append(fr)
    return seq


def _case_dark_threshold_brown_blotch() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.design.tv_sol_pastel_craft import apply_tv_sol_pastel_satsuei
    from koma_h3.v3.satsuei.boutique_clean_cel_v3 import audit_boutique_clean_cel_quality

    # Defect: hard val<=0.36 brown-paint cliff across a smooth dark gradient.
    bad = _clean_boutique_frame(np)
    for y in range(28, 68):
        if y < 48:
            bad[y, 6:36] = (32, 46, 92)      # Cool dark blue <= 0.36
        else:
            bad[y, 6:36] = (68, 52, 46)      # Abrupt opaque brown blotch discontinuity
    b = audit_boutique_clean_cel_quality([bad])

    # Clean: smooth dark gradient passed through fixed C1 smoothstep tv_sol_pastel_satsuei.
    grad = _clean_boutique_frame(np)
    for y in range(28, 68):
        v = int(round(58 + (y - 28) * 1.15))
        grad[y, 6:36] = (int(v * 0.35), int(v * 0.48), v)
    fixed = apply_tv_sol_pastel_satsuei(grad)
    c_raw = audit_boutique_clean_cel_quality([fixed])
    c_ok = "dirty_dark_threshold_blotch" not in c_raw["defects"]
    return (
        {"defect_class": "dark_threshold_brown_blotch", "detected": "dirty_dark_threshold_blotch" in b["defects"], "defects": list(b["defects"])},
        {"defect_class": "dark_threshold_brown_blotch", "passed": c_ok, "defects": list(c_raw["defects"]), "dark_blotch_discontinuity": c_raw["dark_blotch_discontinuity"]},
    )


def _case_post_purify_edge_blur_regression() -> tuple[dict[str, Any], dict[str, Any]]:
    import cv2
    import numpy as np
    from koma_h3.v3.satsuei.boutique_clean_cel_v3 import apply_boutique_selective_chroma_cel, audit_boutique_clean_cel_quality

    clean = apply_boutique_selective_chroma_cel(_clean_boutique_frame(np), bloom_strength=0.10)
    blurry = cv2.GaussianBlur(clean, (0, 0), 2.4)
    b = audit_boutique_clean_cel_quality([blurry])
    c = audit_boutique_clean_cel_quality([clean])
    return (
        {"defect_class": "post_purify_edge_blur_regression", "detected": "blurry_degraded_cel_edges" in b["defects"], "defects": list(b["defects"])},
        {"defect_class": "post_purify_edge_blur_regression", "passed": bool(c["passed"]), "defects": list(c["defects"])},
    )


def _case_muddy_yellow_whitepoint_wash() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.satsuei.boutique_clean_cel_v3 import apply_boutique_selective_chroma_cel, audit_boutique_clean_cel_quality

    bad = _clean_boutique_frame(np)
    bad[4:24, 4:38] = (246, 232, 168)        # Muddy yellowish white-point wash (sat ~ 0.317)
    b = audit_boutique_clean_cel_quality([bad])
    fixed = apply_boutique_selective_chroma_cel(bad, bloom_strength=0.10)
    c = audit_boutique_clean_cel_quality([fixed])
    return (
        {"defect_class": "muddy_yellow_whitepoint_wash", "detected": "muddy_tinted_white_point" in b["defects"], "defects": list(b["defects"])},
        {"defect_class": "muddy_yellow_whitepoint_wash", "passed": bool(c["passed"]), "defects": list(c["defects"])},
    )


def _case_dead_startup_inertia_cut() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.design.sakuga_action_continuity import audit_sakuga_cut_momentum_pixels

    clip_a = _kinetic_clip(np, n=10, x_start=18, step=3, y0=22)
    clip_b_bad = _kinetic_clip(np, n=10, x_start=45, step=3, y0=22, dead_head=5)
    clip_b_ok = _kinetic_clip(np, n=10, x_start=45, step=3, y0=22)
    b = audit_sakuga_cut_momentum_pixels([clip_a, clip_b_bad])
    c = audit_sakuga_cut_momentum_pixels([clip_a, clip_b_ok])
    return (
        {"defect_class": "dead_startup_inertia_cut", "detected": "dead_startup_inertia_at_cut_in" in b["defects"], "defects": list(b["defects"])},
        {"defect_class": "dead_startup_inertia_cut", "passed": bool(c["passed"]), "defects": list(c["defects"])},
    )


def _case_broken_action_eye_trace_jump() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.design.sakuga_action_continuity import audit_sakuga_cut_momentum_pixels

    clip_a = _kinetic_clip(np, n=10, x_start=4, step=2, y0=4)    # Upper-left motion centroid
    clip_b_bad = _kinetic_clip(np, n=10, x_start=60, step=2, y0=40)  # Far bottom-right jump > 0.30
    clip_b_ok = _kinetic_clip(np, n=10, x_start=20, step=2, y0=6)
    b = audit_sakuga_cut_momentum_pixels([clip_a, clip_b_bad])
    c = audit_sakuga_cut_momentum_pixels([clip_a, clip_b_ok])
    return (
        {"defect_class": "broken_action_eye_trace_jump", "detected": "broken_pixel_eye_trace_across_cut" in b["defects"], "defects": list(b["defects"])},
        {"defect_class": "broken_action_eye_trace_jump", "passed": bool(c["passed"]), "defects": list(c["defects"])},
    )


def _case_choppy_5fps_action_freeze() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.design.sakuga_action_continuity import ActionCutSpec, SakugaSequenceSpec, audit_sakuga_action_plan

    bad_spec = SakugaSequenceSpec(
        sequence_id="seq_bad",
        cuts=(ActionCutSpec(cut_id="C1", trim_head_frames=1, trim_tail_frames=4, effective_fps=5.0, smear_frames=4, impact_flash_cooldown_frames=2),),
    )
    ok_spec = SakugaSequenceSpec(
        sequence_id="seq_ok",
        cuts=(ActionCutSpec(cut_id="C1", trim_head_frames=6, trim_tail_frames=18, hotspot_dist_norm=0.14, vector_cos=0.78, effective_fps=18.0),),
    )
    b = audit_sakuga_action_plan(bad_spec)
    c = audit_sakuga_action_plan(ok_spec)
    return (
        {"defect_class": "choppy_5fps_action_freeze", "detected": (not b["passed"]) and ("choppy_low_fps_action_cadence" in b["defects"]), "defects": list(b["defects"])},
        {"defect_class": "choppy_5fps_action_freeze", "passed": bool(c["passed"]), "defects": list(c["defects"])},
    )


V065_RUNNERS = (
    _case_dark_threshold_brown_blotch,
    _case_post_purify_edge_blur_regression,
    _case_muddy_yellow_whitepoint_wash,
    _case_dead_startup_inertia_cut,
    _case_broken_action_eye_trace_jump,
    _case_choppy_5fps_action_freeze,
)
