# SPDX-License-Identifier: Apache-2.0
"""Five deterministic v0.6.1 koma-bench fixtures plus clean controls (pure stdlib at import; lazy NumPy)."""
from __future__ import annotations

from typing import Any

V061_DEFECT_CLASSES: tuple[str, ...] = (
    "internal_jump_cut_timeline",
    "cel_ping_pong_vs_on2s",
    "seam_28px_blur_strip",
    "motion_coupled_sharpness_drop",
    "tome_and_impact_hitstop",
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


V061_RUNNERS = (
    _case_internal_jump_cut_timeline,
    _case_cel_ping_pong_vs_on2s,
    _case_seam_28px_blur_strip,
    _case_motion_coupled_sharpness_drop,
    _case_tome_and_impact_hitstop,
)
