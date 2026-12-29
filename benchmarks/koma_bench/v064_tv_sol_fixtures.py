# SPDX-License-Identifier: Apache-2.0
"""Six deterministic Phase 11 v0.6.4 TV slice-of-life & diegetic satsuei koma-bench fixtures plus clean controls."""
from __future__ import annotations

from typing import Any

V064_DEFECT_CLASSES: tuple[str, ...] = (
    "flat_ppt_card_in_final_video",
    "boiling_unanchored_bg_drift",
    "viscous_24fps_zero_on3s_jelly",
    "gacha_oversaturated_crushed_cel",
    "neon_colored_ink_and_busy_bg",
    "bgm_free_missing_room_tone_bed",
)

__all__ = ["V064_DEFECT_CLASSES", "V064_RUNNERS"]


def _painted_bg_plate(np: Any, h: int = 72, w: int = 96) -> Any:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 188.0 + 18.0 * (yy / float(h)) + 6.0 * np.sin(xx * 0.08)
    g = 180.0 + 14.0 * (xx / float(w)) + 5.0 * np.cos(yy * 0.09)
    b = 172.0 + 12.0 * (1.0 - yy / float(h))
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 255.0).astype(np.uint8)


def _clean_sol_frame(np: Any, h: int = 72, w: int = 96) -> Any:
    img = _painted_bg_plate(np, h=h, w=w)
    # Off-center foreground actor silhouette with pastel colors and warm-brown slate ink.
    img[18:62, 54:80] = (146, 168, 186)
    img[18:22, 54:80] = (74, 58, 52)
    img[18:62, 54:57] = (74, 58, 52)
    img[24:38, 60:74] = (222, 198, 182)
    img[42:58, 58:76] = (196, 162, 152)
    return img


def _case_flat_ppt_card_in_final_video() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.qa.real_video_gate import audit_video_provenance
    from koma_h3.v3.satsuei.diegetic_insert_compositor_v3 import (
        DiegeticQuadSpec, audit_diegetic_insert_authenticity, composite_diegetic_insert_sequence,
    )

    bad_prov = audit_video_provenance(
        [{"render_source": "svg_canvas_2d", "backend_id": "svg_canvas_2d", "used_fallback": False}],
        deliverable_kind="final_video", allow_diegetic_inserts=True,
    )
    flat_card = [np.full((72, 96, 3), 240, dtype=np.uint8), np.full((72, 96, 3), 240, dtype=np.uint8)]
    bad_di = audit_diegetic_insert_authenticity(flat_card, [(0, 0), (95, 0), (95, 71), (0, 71)])

    plate = _painted_bg_plate(np)
    ui0 = np.full((24, 32, 3), (220, 232, 240), dtype=np.uint8)
    ui1 = ui0.copy(); ui1[6:18, 8:24] = (110, 180, 210)
    quad = ((20.0, 16.0), (62.0, 14.0), (64.0, 50.0), (18.0, 52.0))
    spec = DiegeticQuadSpec(quad_px=quad, bg_bokeh_sigma=2.0)
    comp = composite_diegetic_insert_sequence(plate, [ui0, ui1], spec)
    clean_di = audit_diegetic_insert_authenticity(comp, quad)
    clean_prov = audit_video_provenance(
        [
            {"render_source": "video_diffusion", "backend_id": "wan22_ti2v_5b", "used_fallback": False},
            {"render_source": "video_diffusion", "backend_id": "wan22_ti2v_5b", "used_fallback": False},
            {"render_source": "video_diffusion", "backend_id": "wan22_ti2v_5b", "used_fallback": False},
            {"render_source": "diegetic_homography_insert", "backend_id": "diegetic_homography_insert", "used_fallback": False, "quad_area_ratio": clean_di["quad_area_ratio"], "has_painted_plate": True},
        ],
        deliverable_kind="final_video", allow_diegetic_inserts=True,
    )
    return (
        {"defect_class": "flat_ppt_card_in_final_video", "detected": (not bad_prov["passed"]) and (not bad_di["passed"]) and ("flat_fullscreen_ui_card_detected" in bad_di["defects"]), "defects": list(bad_di["defects"]) + list(bad_prov["defects"])},
        {"defect_class": "flat_ppt_card_in_final_video", "passed": bool(clean_di["passed"]) and bool(clean_prov["passed"]), "defects": list(clean_di["defects"]) + list(clean_prov["defects"])},
    )


def _case_boiling_unanchored_bg_drift() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.satsuei.layered_bg_lock_v3 import (
        audit_sol_bg_lock_and_cadence, lock_painted_background_sequence, prepare_painted_bg_plate,
    )

    rng = np.random.default_rng(19)
    base = _clean_sol_frame(np)
    # Boiling noisy background across 24 frames.
    bad_seq = [np.clip(base.astype(np.int16) + rng.integers(-14, 15, size=base.shape, dtype=np.int16), 0, 255).astype(np.uint8) for _ in range(24)]
    b = audit_sol_bg_lock_and_cadence(bad_seq, fps=24.0)

    # Clean locked sequence with crisp on-3s foreground motion + long tome settle.
    plate, _ = prepare_painted_bg_plate(_painted_bg_plate(np), bokeh_sigma=1.2)
    clean_raw: list[Any] = []; fg_masks: list[Any] = []
    for t in range(24):
        step = min(5, t // 3) if t < 18 else 5
        fr = plate.copy(); mk = np.zeros(plate.shape[:2], dtype=np.float32)
        x0 = 26 + step * 5
        fr[20:56, x0:x0 + 18] = (146, 168, 186)
        mk[20:56, x0:x0 + 18] = 1.0
        clean_raw.append(fr); fg_masks.append(mk)
    locked, _ = lock_painted_background_sequence(clean_raw, plate, fg_alpha_masks=fg_masks, feather_px=1)
    c = audit_sol_bg_lock_and_cadence(locked, fps=24.0, fg_masks=fg_masks)
    return (
        {"defect_class": "boiling_unanchored_bg_drift", "detected": (not b["passed"]) and ("boiling_background_unanchored" in b["defects"]), "defects": list(b["defects"])},
        {"defect_class": "boiling_unanchored_bg_drift", "passed": bool(c["passed"]), "defects": list(c["defects"])},
    )


def _case_viscous_24fps_zero_on3s_jelly() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.satsuei.layered_bg_lock_v3 import audit_sol_bg_lock_and_cadence, remap_to_sol_cadence

    plate = _painted_bg_plate(np := __import__("numpy"))
    viscous: list[Any] = []; masks: list[Any] = []
    for t in range(24):
        fr = plate.copy(); mk = np.zeros(plate.shape[:2], dtype=np.float32)
        x0 = 14 + t * 2
        fr[18:54, x0:x0 + 22] = (110, 140, 175)
        mk[18:54, x0:x0 + 22] = 1.0
        viscous.append(fr); masks.append(mk)
    b = audit_sol_bg_lock_and_cadence(viscous, fps=24.0, fg_masks=masks)
    remapped, telem = remap_to_sol_cadence(viscous, fps=24.0, target_on3s_share=0.65)
    rem_masks = [masks[idx] for idx in telem["selected_indices"]]
    c = audit_sol_bg_lock_and_cadence(remapped, fps=24.0, fg_masks=rem_masks)
    return (
        {"defect_class": "viscous_24fps_zero_on3s_jelly", "detected": (not b["passed"]) and ("viscous_high_fps_ai_drift" in b["defects"]) and ("insufficient_on3s_tome_economy" in b["defects"]) and ("flat_jelly_motion_curve" in b["defects"]), "defects": list(b["defects"])},
        {"defect_class": "viscous_24fps_zero_on3s_jelly", "passed": bool(c["passed"]), "defects": list(c["defects"])},
    )


def _case_gacha_oversaturated_crushed_cel() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.design.tv_sol_pastel_craft import apply_tv_sol_pastel_satsuei, audit_tv_sol_visual_craft

    bad = np.full((72, 96, 3), (8, 6, 12), dtype=np.uint8)
    bad[14:60, 48:82] = (255, 24, 180)
    bad[20:40, 56:74] = (12, 240, 255)
    b = audit_tv_sol_visual_craft([bad])
    fixed = apply_tv_sol_pastel_satsuei(_clean_sol_frame(np))
    c = audit_tv_sol_visual_craft([fixed])
    return (
        {"defect_class": "gacha_oversaturated_crushed_cel", "detected": (not b["passed"]) and ("sol_oversaturated_gacha_palette" in b["defects"]) and ("sol_crushed_shadow_floor" in b["defects"]), "defects": list(b["defects"])},
        {"defect_class": "gacha_oversaturated_crushed_cel", "passed": bool(c["passed"]), "defects": list(c["defects"])},
    )


def _case_neon_colored_ink_and_busy_bg() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.design.tv_sol_pastel_craft import audit_tv_sol_visual_craft

    yy, xx = np.indices((72, 96))
    checker = (((yy // 2) + (xx // 2)) % 2) * 110 + 115
    bad = np.stack([checker, checker, checker], axis=-1).astype(np.uint8)
    bad[24:48, 36:60] = (4, 6, 58)  # Highly saturated dark neon-blue ink.
    b = audit_tv_sol_visual_craft([bad])
    c = audit_tv_sol_visual_craft([_clean_sol_frame(np)])
    return (
        {"defect_class": "neon_colored_ink_and_busy_bg", "detected": (not b["passed"]) and ("sol_neon_ink_saturation" in b["defects"]) and ("sol_busy_unsoftened_background" in b["defects"]), "defects": list(b["defects"])},
        {"defect_class": "neon_colored_ink_and_busy_bg", "passed": bool(c["passed"]), "defects": list(c["defects"])},
    )


def _case_bgm_free_missing_room_tone_bed() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.audio.comedy_mix_spec import FoleyMassCueSpec, build_comedy_audio_mix_plan

    tl = [{"id": f"S{i}", "duration_s": 2.0} for i in range(5)]
    b = build_comedy_audio_mix_plan(tl, has_bgm_bed=False, soundscape_mode="zero_bgm_roomtone", has_continuous_room_tone=False, tail_fade_s=0.8)
    c = build_comedy_audio_mix_plan(
        tl, has_bgm_bed=False, soundscape_mode="zero_bgm_roomtone",
        has_continuous_room_tone=True, room_tone_dbfs=-34.0,
        foley_cues=[FoleyMassCueSpec("cup_set", 1.2, 1.5), FoleyMassCueSpec("chair_creak", 4.5, 4.9)],
        tail_fade_s=0.8,
    )
    return (
        {"defect_class": "bgm_free_missing_room_tone_bed", "detected": (not b["validation"]["passed"]) and ("zero_bgm_missing_room_tone_bed" in b["validation"]["defects"]) and ("zero_bgm_insufficient_foley_anchors" in b["validation"]["defects"]), "defects": list(b["validation"]["defects"])},
        {"defect_class": "bgm_free_missing_room_tone_bed", "passed": bool(c["validation"]["passed"]), "defects": list(c["validation"]["defects"])},
    )


V064_RUNNERS = (
    _case_flat_ppt_card_in_final_video,
    _case_boiling_unanchored_bg_drift,
    _case_viscous_24fps_zero_on3s_jelly,
    _case_gacha_oversaturated_crushed_cel,
    _case_neon_colored_ink_and_busy_bg,
    _case_bgm_free_missing_room_tone_bed,
)
