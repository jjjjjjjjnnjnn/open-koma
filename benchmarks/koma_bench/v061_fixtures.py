# SPDX-License-Identifier: Apache-2.0
"""Fourteen deterministic v0.6.1+ koma-bench fixtures plus clean controls (pure stdlib at import; lazy NumPy)."""
from __future__ import annotations

from typing import Any

V061_DEFECT_CLASSES: tuple[str, ...] = (
    "internal_jump_cut_timeline",
    "cel_ping_pong_vs_on2s",
    "seam_28px_blur_strip",
    "motion_coupled_sharpness_drop",
    "tome_and_impact_hitstop",
    "director_one_take_metaphor_and_grid",
    "director_prompt_orbit_and_pacing",
    "previz_3d_contract_drift_and_vcu",
    "cel_purify_fuzzy_and_boiling",
    "anime_motion_linear_jelly_and_twinning",
    "longhair_acting_and_bob_ban",
    "anime_story_demo_two_act_arc",
    "real_anime_calibrated_gates",
    "beat_fx_edl_recycling_and_flash",
)

__all__ = ["V061_DEFECT_CLASSES", "V061_RUNNERS"]


def _checker(np: Any, h: int, w: int, cell: int) -> Any:
    yy, xx = np.indices((h, w))
    v = (((yy // cell) + (xx // cell)) % 2) * 180 + 35
    return np.stack([v, v, v], axis=-1).astype(np.uint8)


def _box_blur(np: Any, img: Any, passes: int = 8) -> Any:
    out = img.astype(np.float64)
    for _ in range(passes):
        p = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")
        out = (
            p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
            + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
            + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
        ) / 9.0
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _case_internal_jump_cut_timeline() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.qa.continuity_edit_gate import audit_edit_timeline_continuity

    bad_tl = [
        {"id": "S01", "duration_s": 4.0, "source_segments_excl": [[0, 20], [45, 96]], "origin": "local"},
        {"id": "S02", "duration_s": 1.0, "origin": "local"},
        {"id": "S03", "duration_s": 3.0, "origin": "local"},
        {"id": "S04", "duration_s": 2.2, "origin": "local"},
    ]
    clean_tl = [
        {"id": "S01", "duration_s": 4.0, "source_segments_excl": [[0, 96]], "origin": "local"},
        {"id": "S02", "duration_s": 1.0, "origin": "local"},
        {"id": "S03", "duration_s": 3.0, "origin": "local"},
        {"id": "S04", "duration_s": 2.2, "origin": "local"},
    ]
    b = audit_edit_timeline_continuity(bad_tl)
    c = audit_edit_timeline_continuity(clean_tl)
    return (
        {
            "defect_class": "internal_jump_cut_timeline",
            "detected": (not bool(b["passed"])) and ("same_camera_internal_jump_cut" in b["defects"]),
            "defects": list(b["defects"]),
        },
        {
            "defect_class": "internal_jump_cut_timeline",
            "passed": bool(c["passed"]),
            "defects": list(c["defects"]),
        },
    )


def _case_cel_ping_pong_vs_on2s() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.design.cadence_and_seam import audit_cel_ping_pong_vs_limited_cadence

    def _seq(shifts: list[int]) -> Any:
        arr = np.full((len(shifts), 24, 48, 3), 20, dtype=np.uint8)
        for t, sx in enumerate(shifts):
            x0 = max(0, min(34, sx))
            arr[t, 2:22, x0:x0 + 14] = 240
        return arr

    bad = _seq([0, 6] * 12)
    clean = _seq([4 * (i // 2) for i in range(24)])
    b = audit_cel_ping_pong_vs_limited_cadence(bad, fps=24.0)
    c = audit_cel_ping_pong_vs_limited_cadence(clean, fps=24.0)
    return (
        {
            "defect_class": "cel_ping_pong_vs_on2s",
            "detected": (not bool(b["passed"])) and bool(b["ping_pong_judder_detected"]),
            "cadence_class": b["cadence_class"],
        },
        {
            "defect_class": "cel_ping_pong_vs_on2s",
            "passed": bool(c["passed"]) and bool(c["is_intentional_limited_cel"]),
            "cadence_class": c["cadence_class"],
        },
    )


def _case_seam_28px_blur_strip() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.design.cadence_and_seam import audit_seam_sharpness_step

    sharp = _checker(np, 256, 256, 4)
    blurred = _box_blur(np, sharp, passes=8)
    pre = np.stack([sharp, sharp, sharp], axis=0)
    post_bad = pre.copy()
    post_bad[:, 96:124, :, :] = blurred[96:124, :, :]
    b = audit_seam_sharpness_step(pre, post_bad, strip_width_px=28)
    c = audit_seam_sharpness_step(pre, pre, strip_width_px=28)
    return (
        {
            "defect_class": "seam_28px_blur_strip",
            "detected": (not bool(b["passed"])) and ("seam_strip_sharpness_drop" in b["defects"]),
            "defects": list(b["defects"]),
            "min_strip_ratio": b["min_strip_ratio"],
        },
        {
            "defect_class": "seam_28px_blur_strip",
            "passed": bool(c["passed"]),
            "defects": list(c["defects"]),
            "min_strip_ratio": c["min_strip_ratio"],
        },
    )


def _case_motion_coupled_sharpness_drop() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.design.cadence_plan_and_pulse import audit_motion_coupled_sharpness_drop

    sharp = _checker(np, 64, 64, 2)
    soft = _box_blur(np, sharp, passes=6)
    bad = np.stack([sharp, sharp, np.roll(soft, 2, axis=1), np.roll(sharp, 2, axis=1), sharp, sharp], axis=0)
    fine = _checker(np, 64, 64, 1).astype(np.float64)
    fine = 128.0 + (fine - np.mean(fine)) * (4.0 / 90.0)
    flat = np.full_like(fine, 128.0)
    clean = np.stack([(flat * (1.0 - a) + fine * a).astype(np.float32) for a in (0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0)], axis=0)
    b = audit_motion_coupled_sharpness_drop(bad)
    c = audit_motion_coupled_sharpness_drop(clean)
    return (
        {
            "defect_class": "motion_coupled_sharpness_drop",
            "detected": (not bool(b["passed"])) and ("motion_coupled_sharpness_drop" in b["defects"]),
            "defects": list(b["defects"]),
        },
        {
            "defect_class": "motion_coupled_sharpness_drop",
            "passed": bool(c["passed"]),
            "defects": list(c["defects"]),
        },
    )


def _case_tome_and_impact_hitstop() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.design.tome_and_beat_cut import ImpactHitstopSpec, TomeHoldSpec, audit_tome_and_hitstop_craft

    # 30 frames => 29 transitions.
    clean_d = np.full(29, 5.0, dtype=np.float64)
    clean_d[2:7] = 0.1  # planned tome hold [2, 8) (6f)
    clean_d[14] = 24.0  # impact contact spike at frame 14..15
    clean_d[15:17] = 2.0  # 2f flash
    clean_d[17:20] = 0.1  # 4f hitstop [17, 21)
    clean_d[20:24] = 8.0  # recoil [21, 25)
    bad_d = clean_d.copy()
    bad_d[14] = 1.0  # missing contact spike
    bad_d[20:24] = 0.2  # missing recoil

    tomes = [TomeHoldSpec("t1", 2, 6)]
    hits = [ImpactHitstopSpec("i1", 15, flash_frames=2, hitstop_frames=4, recoil_frames=4)]
    b = audit_tome_and_hitstop_craft(bad_d, fps=24, planned_tome_holds=tomes, planned_hitstops=hits)
    c = audit_tome_and_hitstop_craft(clean_d, fps=24, planned_tome_holds=tomes, planned_hitstops=hits)
    return (
        {
            "defect_class": "tome_and_impact_hitstop",
            "detected": (not bool(b["passed"])) and ("impact_missing_contact_spike" in b["defects"]) and ("impact_missing_recoil" in b["defects"]),
            "defects": list(b["defects"]),
        },
        {
            "defect_class": "tome_and_impact_hitstop",
            "passed": bool(c["passed"]),
            "defects": list(c["defects"]),
            "extended_hold_ratio": c["extended_hold_ratio"],
        },
    )


def _case_director_one_take_metaphor_and_grid() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.design.director_one_take import (
        MetaphorArcSpec, StoryboardGridSpec, audit_metaphor_emotional_arc, build_and_audit_storyboard_grid,
    )

    panels = tuple({"panel_index": i, "character_anchors": ["hero_cream_shirt"], "beat": f"beat {i}"} for i in range(1, 5))
    bad_arc = MetaphorArcSpec(
        feeling="loneliness", object_metaphor="dim lantern", transformation_beat="flame catches warm amber",
        opening_palette_hex=("#1B2A4A", "#2E4057"), closing_palette_hex=("#D97A3E", "#F2C14E"),
        opening_location_id="station", ending_location_id="station", mirror_callback_present=True,
        shots=(
            {"shot_id": "S01", "role": "setup", "metaphor_link": True, "active_states": ["cracked_lens"]},
            {"shot_id": "S02", "role": "filler", "metaphor_link": False, "active_states": []},
            {"shot_id": "S03", "role": "payoff", "metaphor_link": True, "active_states": ["cracked_lens"]},
        ),
        persistent_states=({"state_id": "cracked_lens", "introduced_at_shot_id": "S01"},),
    )
    clean_arc = MetaphorArcSpec(
        feeling="loneliness", object_metaphor="dim lantern", transformation_beat="flame catches warm amber",
        opening_palette_hex=("#1B2A4A", "#2E4057"), closing_palette_hex=("#D97A3E", "#F2C14E"),
        opening_location_id="station", ending_location_id="station", mirror_callback_present=True,
        shots=(
            {"shot_id": "S01", "role": "setup", "metaphor_link": True, "active_states": ["cracked_lens"]},
            {"shot_id": "S02", "role": "turn", "metaphor_link": True, "active_states": ["cracked_lens"]},
            {"shot_id": "S03", "role": "payoff", "metaphor_link": True, "active_states": ["cracked_lens"]},
        ),
        persistent_states=({"state_id": "cracked_lens", "introduced_at_shot_id": "S01"},),
    )
    bad_grid = StoryboardGridSpec(2, 2, mode="hard_cut_head_trim", panels=panels, expected_character_anchors=("hero_cream_shirt",), hard_cut_at_0s=False, trim_head_frames=0, forbid_grid_lines_in_output=False)
    clean_grid = StoryboardGridSpec(2, 2, mode="hard_cut_head_trim", panels=panels, expected_character_anchors=("hero_cream_shirt",), hard_cut_at_0s=True, trim_head_frames=2, forbid_grid_lines_in_output=True)
    ba, bg = audit_metaphor_emotional_arc(bad_arc), build_and_audit_storyboard_grid(bad_grid)
    ca, cg = audit_metaphor_emotional_arc(clean_arc), build_and_audit_storyboard_grid(clean_grid)
    return (
        {
            "defect_class": "director_one_take_metaphor_and_grid",
            "detected": (
                (not ba["passed"]) and ("persistent_state_vanished" in ba["defects"])
                and ("S02" in ba["prune_candidates"])
                and (not bg["passed"]) and ("grid_lines_leak_risk" in bg["defects"])
                and ("grid_head_trim_required" in bg["defects"])
            ),
            "defects": list(ba["defects"]) + list(bg["defects"]),
        },
        {
            "defect_class": "director_one_take_metaphor_and_grid",
            "passed": bool(ca["passed"]) and bool(cg["passed"]) and not ca["prune_candidates"],
            "defects": list(ca["defects"]) + list(cg["defects"]),
        },
    )


def _case_director_prompt_orbit_and_pacing() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.design.director_one_take import DirectorPromptSections, compile_director_long_take_prompt

    bad = compile_director_long_take_prompt(DirectorPromptSections(
        anti_plastic_texture="",
        camera_trajectory="360-degree orbit around the desk",
        micro_physics="coat sleeve catches wind",
        tempo_cues="fast whip cut",
        script_duration_s=20.0,
        target_clip_s=10.0,
        allow_360_orbit=False,
    ))
    clean = compile_director_long_take_prompt(DirectorPromptSections(
        anti_plastic_texture="Matte gouache impasto brush texture, zero plastic specular sheen.",
        camera_trajectory="Slow 35mm dolly push forward 1.2 meters from waist-up to close-up.",
        micro_physics="Left cuff ripples in crosswind while brows tense and fingers tighten on ceramic mug.",
        tempo_cues="Hold two beats before exhaling into warm rim backlight.",
        script_duration_s=17.0,
        target_clip_s=15.0,
        multi_speaker_scene=True,
    ))
    return (
        {
            "defect_class": "director_prompt_orbit_and_pacing",
            "detected": (
                (not bad["passed"])
                and ("missing_anti_plastic_guardrail" in bad["defects"])
                and ("unmotivated_360_orbit_trap" in bad["defects"])
                and ("duration_over_compressed" in bad["defects"])
            ),
            "defects": list(bad["defects"]),
        },
        {
            "defect_class": "director_prompt_orbit_and_pacing",
            "passed": bool(clean["passed"]) and bool(clean["lip_isolation_injected"]) and bool(clean["orbit_ban_injected"]),
            "defects": list(clean["defects"]),
        },
    )


def _case_previz_3d_contract_drift_and_vcu() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.design.previz_3d_contract import (
        CameraTrackSpec, PrevizRenderPassSpec, VcuBindingSpec, audit_previz_3d_contract,
    )

    ident = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    reflect = ((-1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    bad = audit_previz_3d_contract({
        "camera_track": CameraTrackSpec("opencv_rdf", 0.9, 0.9, 0.5, 0.5, 2, (35.0, 38.0), (ident, reflect)),
        "render_passes": [PrevizRenderPassSpec("diag1", "lighting_diagnostic", "diag/lgt.png", lighting_diagnostic_only=True, used_in_final_composite=True)],
        "vcu_binding": VcuBindingSpec(missing_fill_rgb=(0, 0, 0), has_src_mask=True, chunk_duration_s=4.0, firstclip_anchor_uri="clip0.mp4"),
    })
    clean = audit_previz_3d_contract({
        "camera_track": CameraTrackSpec("opencv_rdf", 0.9, 0.9, 0.5, 0.5, 2, (35.0, 35.0), (ident, ident), camera_motion="dolly_forward"),
        "render_passes": [PrevizRenderPassSpec("diag1", "lighting_diagnostic", "diag/lgt.png", lighting_diagnostic_only=True, used_in_final_composite=False)],
        "vcu_binding": VcuBindingSpec(missing_fill_rgb=(127, 127, 127), has_src_mask=True, chunk_duration_s=4.0, firstclip_anchor_uri="clip0.mp4", draft_resolution_p=480, target_resolution_p=1080, locked_upscale_params=True, upscale_params={"seed": 7, "denoise": 0.35}),
    })
    return (
        {
            "defect_class": "previz_3d_contract_drift_and_vcu",
            "detected": (
                (not bad["passed"])
                and ("camera_fov_drift" in bad["defects"])
                and ("c2w_invalid_rotation_det" in bad["defects"])
                and ("lighting_diagnostic_used_in_final" in bad["defects"])
                and ("vcu_missing_fill_not_127_gray" in bad["defects"])
            ),
            "defects": list(bad["defects"]),
        },
        {
            "defect_class": "previz_3d_contract_drift_and_vcu",
            "passed": bool(clean["passed"]),
            "defects": list(clean["defects"]),
        },
    )


def _case_cel_purify_fuzzy_and_boiling() -> tuple[dict[str, Any], dict[str, Any]]:
    import cv2
    import numpy as np
    from koma_h3.v3.satsuei.cel_purify_v3 import audit_cel_block_cleanliness

    base = np.full((64, 64, 3), 200, dtype=np.uint8)
    base[16:48, 16:48] = (60, 80, 140)
    rng = np.random.default_rng(7)
    clean_seq = [base.copy(), base.copy()]
    fuzzy = cv2.GaussianBlur(base, (0, 0), 2.2)
    b0 = np.clip(fuzzy.astype(np.int16) + rng.integers(-6, 7, size=base.shape), 0, 255).astype(np.uint8)
    b1 = np.clip(fuzzy.astype(np.int16) + rng.integers(-6, 7, size=base.shape), 0, 255).astype(np.uint8)
    b = audit_cel_block_cleanliness([b0, b1])
    c = audit_cel_block_cleanliness(clean_seq)
    return (
        {
            "defect_class": "cel_purify_fuzzy_and_boiling",
            "detected": (not bool(b["passed"])) and ("cel_flat_noise_high" in b["defects"]) and ("cel_edge_too_fuzzy" in b["defects"]),
            "defects": list(b["defects"]),
        },
        {
            "defect_class": "cel_purify_fuzzy_and_boiling",
            "passed": bool(c["passed"]),
            "defects": list(c["defects"]),
        },
    )


def _case_anime_motion_linear_jelly_and_twinning() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.design.anime_acting_and_staging import audit_anime_motion_fluidity

    bad: list[Any] = []
    for t in range(16):
        fr = np.full((64, 64, 3), 210, dtype=np.uint8)
        cx = 22
        fr[16:48, cx:cx + 20] = np.uint8(80 + t * 5)
        bad.append(fr)

    clean: list[Any] = []
    # Asymmetric diagonal staging with burst + staggered secondary lower-right hair/cape drift.
    xs = [6, 6, 7, 7, 7, 10, 18, 30, 31, 31, 32, 32, 33, 33, 34, 34]
    for t, x in enumerate(xs):
        fr = np.full((64, 64, 3), 210, dtype=np.uint8)
        fr[10:50, x:x + 12] = (40, 50, 85)
        fr[20:32, x + 12:x + 20] = (140, 90, 60)
        # Hair tip keeps drifting in right-bottom quadrant to prevent simultaneous puppet stops.
        hy = 34 + (t % 4) * 3
        fr[hy:hy + 8, 42:54] = (90, 60, 130)
        clean.append(fr)
    b = audit_anime_motion_fluidity(bad, strict_border_sym=True)
    c = audit_anime_motion_fluidity(clean, strict_border_sym=True)
    return (
        {
            "defect_class": "anime_motion_linear_jelly_and_twinning",
            "detected": (not bool(b["passed"])) and ("linear_jelly_stiff_motion" in b["defects"]) and ("dead_center_frontal_twinning" in b["defects"]),
            "defects": list(b["defects"]),
        },
        {
            "defect_class": "anime_motion_linear_jelly_and_twinning",
            "passed": bool(c["passed"]),
            "defects": list(c["defects"]),
        },
    )


def _case_longhair_acting_and_bob_ban() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.design.anime_acting_and_staging import LongHairCharacterArchetype, compile_sakuga_acting_and_hair_prompt

    b = compile_sakuga_acting_and_hair_prompt(
        LongHairCharacterArchetype("a_bad", "short_bob", k_segments=5, k_ratio=0.55, damping_zeta=0.38),
        action_beat="turns toward rainlight", yaw_deg=0.0, counter_tilt_deg=0.0,
    )
    c = compile_sakuga_acting_and_hair_prompt(
        LongHairCharacterArchetype("a_ok", "twintails", k_segments=6, k_ratio=0.58, damping_zeta=0.28),
        action_beat="turns sharply toward balcony lantern", yaw_deg=28.0, counter_tilt_deg=12.0,
        foreground_occluder="steel railing edge",
    )
    return (
        {
            "defect_class": "longhair_acting_and_bob_ban",
            "detected": (not bool(b["passed"])) and ("banned_short_bob_hair" in b["defects"]) and ("flat_frontal_camera_angle" in b["defects"]),
            "defects": list(b["defects"]),
        },
        {
            "defect_class": "longhair_acting_and_bob_ban",
            "passed": bool(c["passed"]),
            "defects": list(c["defects"]),
        },
    )


def _case_anime_story_demo_two_act_arc() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.design.anime_story_demo import TwoActStoryArcSpec, audit_anime_story_demo_arc

    bad = TwoActStoryArcSpec(
        primary_location_id="studio", act1_palette_hex=("#1B2A4A",), act2_palette_hex=("#1B2A4A",),
        pivot_blackout_shot_id="", reveal_shot_id="S04", recurring_props=("mug",),
        cast_voice_profiles=("v1",), target_lra_lu=3.0,
        shots=(
            {"shot_id": "S01", "act": 1, "location_id": "beach", "cadence": "on-1s", "duration_s": 2.0, "props": ["mug"]},
            {"shot_id": "S02", "act": 1, "location_id": "forest", "cadence": "on-1s", "duration_s": 2.0, "props": []},
            {"shot_id": "S03", "act": 2, "location_id": "space", "cadence": "on-1s", "duration_s": 2.0, "props": []},
            {"shot_id": "S04", "act": 2, "location_id": "studio", "cadence": "on-1s", "duration_s": 2.0, "props": []},
        ),
        characters=({"hair_style": "short_bob"},),
    )
    clean = TwoActStoryArcSpec(
        primary_location_id="studio", act1_palette_hex=("#1B2A4A", "#2E4057"), act2_palette_hex=("#D97A3E", "#F2C14E"),
        pivot_blackout_shot_id="S03", reveal_shot_id="S05", recurring_props=("mug",),
        cast_voice_profiles=("v1", "v2"), target_lra_lu=9.2,
        shots=(
            {"shot_id": "S01", "act": 1, "location_id": "studio", "cadence": "tome", "duration_s": 1.2, "props": ["mug"]},
            {"shot_id": "S02", "act": 1, "location_id": "studio", "cadence": "on-1s", "duration_s": 0.9, "props": []},
            {"shot_id": "S03", "act": 1, "location_id": "studio", "cadence": "tome", "duration_s": 0.8, "is_blackout": True, "props": []},
            {"shot_id": "S04", "act": 2, "location_id": "studio", "cadence": "on-1s", "duration_s": 1.0, "props": ["mug"]},
            {"shot_id": "S05", "act": 2, "location_id": "studio", "cadence": "on-2s", "duration_s": 3.8, "props": ["mug"]},
        ),
        characters=({"hair_style": "waist_straight"},),
    )
    b, c = audit_anime_story_demo_arc(bad), audit_anime_story_demo_arc(clean)
    return (
        {
            "defect_class": "anime_story_demo_two_act_arc",
            "detected": (not b["passed"]) and ("stage_teleporting_excess" in b["defects"]) and ("two_act_palette_flip_missing" in b["defects"]) and ("banned_short_bob_hair" in b["defects"]),
            "defects": list(b["defects"]),
        },
        {"defect_class": "anime_story_demo_two_act_arc", "passed": bool(c["passed"]), "defects": list(c["defects"])},
    )


def _case_real_anime_calibrated_gates() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.design.anime_acting_and_staging import audit_anime_motion_fluidity
    from koma_h3.v3.design.lighting_and_cel import audit_cel_saturation_and_cleanliness

    # Bad: noisy high-frequency checkerboard image fails even composed_scene=True flatness.
    rng = np.random.default_rng(11)
    noisy_bad = rng.random((64, 64, 3), dtype=np.float32)
    b_cel = audit_cel_saturation_and_cleanliness(noisy_bad, composed_scene=True)
    # Clean: rich composed frame (70% flat + saturated accent) passes composed_scene=True, pan passes sakuga_pan_action.
    comp = np.full((64, 64, 3), 0.72, dtype=np.float32)
    comp[8:56, 12:36] = (0.85, 0.25, 0.25)
    c_cel = audit_cel_saturation_and_cleanliness(comp, composed_scene=True)
    pan_seq = [np.roll(comp, t * 2, axis=1) for t in range(12)]
    c_pan = audit_anime_motion_fluidity(pan_seq, motion_mode="sakuga_pan_action", strict_border_sym=False)
    return (
        {
            "defect_class": "real_anime_calibrated_gates",
            "detected": (not b_cel["passed"]) and ("flat_region_pct_below_cel_floor" in b_cel["defects"]),
            "defects": list(b_cel["defects"]),
        },
        {"defect_class": "real_anime_calibrated_gates", "passed": bool(c_cel["passed"]) and bool(c_pan["passed"]), "defects": list(c_cel["defects"]) + list(c_pan["defects"])},
    )


def _case_beat_fx_edl_recycling_and_flash() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.satsuei.beat_fx_compositor_v3 import BeatFxShotSpec, audit_beat_fx_edl

    # 120 BPM => 0.5s beat spacing.
    bad = [
        BeatFxShotSpec(f"s{i}", "act1", i * 0.2 + 0.13, 0.2, "clipA", bloom_flash=0.6)
        for i in range(5)
    ]
    clean = [
        BeatFxShotSpec("s0", "act1", 0.0, 0.5, "c0", bloom_flash=0.5),
        BeatFxShotSpec("s1", "act1", 0.5, 0.5, "c1", bloom_flash=0.0),
        BeatFxShotSpec("s2", "act2", 1.0, 0.5, "c2", bloom_flash=0.5),
        BeatFxShotSpec("s3", "act2", 1.5, 0.5, "c3", bloom_flash=0.0),
    ]
    b = audit_beat_fx_edl(bad, bpm=120.0)
    c = audit_beat_fx_edl(clean, bpm=120.0)
    return (
        {
            "defect_class": "beat_fx_edl_recycling_and_flash",
            "detected": (not b["passed"]) and ("beat_fx_excess_shot_recycling" in b["defects"]) and ("beat_fx_wcag_flash_violation" in b["defects"]) and ("beat_fx_single_act_flat" in b["defects"]),
            "defects": list(b["defects"]),
        },
        {"defect_class": "beat_fx_edl_recycling_and_flash", "passed": bool(c["passed"]), "defects": list(c["defects"])},
    )


V061_RUNNERS = (
    _case_internal_jump_cut_timeline,
    _case_cel_ping_pong_vs_on2s,
    _case_seam_28px_blur_strip,
    _case_motion_coupled_sharpness_drop,
    _case_tome_and_impact_hitstop,
    _case_director_one_take_metaphor_and_grid,
    _case_director_prompt_orbit_and_pacing,
    _case_previz_3d_contract_drift_and_vcu,
    _case_cel_purify_fuzzy_and_boiling,
    _case_anime_motion_linear_jelly_and_twinning,
    _case_longhair_acting_and_bob_ban,
    _case_anime_story_demo_two_act_arc,
    _case_real_anime_calibrated_gates,
    _case_beat_fx_edl_recycling_and_flash,
)
