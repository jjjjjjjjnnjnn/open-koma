# SPDX-License-Identifier: Apache-2.0
"""Deterministic 3D previz, camera-track orthonormality, render-pass guard, and VCU binding contracts (pure stdlib)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import json
import math
from typing import Any

from koma_h3.v3.design.director_one_take import _add, _as_map, _bool, _dump, _int, _num, _seq, _str

VALID_COORD_FRAMES: tuple[str, ...] = ("opencv_rdf", "opengl_rub", "blender_zup")
VALID_PASS_TYPES: tuple[str, ...] = ("clay", "depth", "normal", "edge", "pose", "mask", "lighting_diagnostic")
_VCU_GRAY_RGB: tuple[int, int, int] = (127, 127, 127)


def _det3(m: list[list[float]]) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _rot_ortho_err(m: list[list[float]]) -> float:
    return max(
        abs(m[0][i] * m[0][j] + m[1][i] * m[1][j] + m[2][i] * m[2][j] - (1.0 if i == j else 0.0))
        for i in range(3) for j in range(3)
    )


def _check_finite_tree(obj: Any, name: str) -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"{name} contains non-finite float: {obj!r}")
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _check_finite_tree(v, f"{name}[{k!r}]")
    elif not isinstance(obj, (str, bytes)) and isinstance(obj, Sequence):
        for i, v in enumerate(obj):
            _check_finite_tree(v, f"{name}[{i}]")
    elif isinstance(obj, (int, bool, str, type(None))):
        return
    elif not isinstance(obj, float):
        raise ValueError(f"{name} contains unsupported JSON value: {obj!r}")
    json.dumps(obj, allow_nan=False)


@dataclass(frozen=True)
class CameraTrackSpec:
    """Coordinate-frame-locked camera track with normalized intrinsics, FOV series, and 4x4 c2w poses."""
    coordinate_frame: str
    fx: float
    fy: float
    cx: float
    cy: float
    num_frames: int
    fov_deg_series: tuple[float, ...]
    c2w_4x4: tuple[tuple[tuple[float, ...], ...], ...]
    camera_motion: str = "locked"
    object_trajectories: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]: return asdict(self)


@dataclass(frozen=True)
class PrevizRenderPassSpec:
    """Typed 3D previz pass with guard preventing diagnostic renders from entering final composites."""
    pass_id: str
    pass_type: str
    uri: str
    lighting_diagnostic_only: bool = False
    used_in_final_composite: bool = False
    referenced_by_shots: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]: return asdict(self)


@dataclass(frozen=True)
class VcuBindingSpec:
    """Unified VCU conditioning contract: 127-gray missing fill, mask, <=5s chunk, anchor, 480p->1080p lock."""
    missing_fill_rgb: tuple[int, int, int] = _VCU_GRAY_RGB
    has_src_mask: bool = True
    chunk_duration_s: float = 4.0
    firstclip_anchor_uri: str = ""
    draft_resolution_p: int = 480
    target_resolution_p: int = 1080
    locked_upscale_params: bool = True
    upscale_params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]: return asdict(self)


def audit_previz_3d_contract(
    plan: Mapping[str, Any], *, fov_tol_deg: float = 0.05, ortho_tol: float = 1e-3,
    det_tol: float = 1e-3, max_chunk_duration_s: float = 5.0,
) -> dict[str, Any]:
    """Audit camera track matrices/FOV stability, render-pass diagnostic isolation, and VCU binding invariants."""
    if not isinstance(plan, Mapping): raise ValueError("plan must be a mapping")
    ftol, otol = _num(fov_tol_deg, "fov_tol_deg", lo=0.0, hi=45.0), _num(ortho_tol, "ortho_tol", lo=0.0, hi=0.1)
    dtol, max_chunk = _num(det_tol, "det_tol", lo=0.0, hi=0.1), _num(max_chunk_duration_s, "max_chunk_duration_s", lo=0.1, hi=30.0)
    defects: list[str] = []

    if plan.get("camera_track") is None: raise ValueError("plan must include camera_track")
    cam = _as_map(plan.get("camera_track"), "camera_track")
    frame_name = _str(cam.get("coordinate_frame", ""), "coordinate_frame")
    if frame_name not in VALID_COORD_FRAMES: _add(defects, "invalid_coordinate_frame")
    fx, fy, cx, cy = _num(cam.get("fx"), "fx"), _num(cam.get("fy"), "fy"), _num(cam.get("cx"), "cx"), _num(cam.get("cy"), "cy")
    if fx <= 0.0 or fy <= 0.0 or not (0.0 <= cx <= 1.0) or not (0.0 <= cy <= 1.0): _add(defects, "invalid_normalized_intrinsics")

    num_frames = _int(cam.get("num_frames"), "num_frames", lo=1)
    fovs = [_num(v, "fov_deg") for v in _seq(cam.get("fov_deg_series"), "fov_deg_series")]
    c2w_raw = _seq(cam.get("c2w_4x4"), "c2w_4x4")
    if len(fovs) != num_frames or len(c2w_raw) != num_frames: _add(defects, "camera_frame_count_mismatch")

    max_fov_delta = 0.0
    if fovs:
        if any(not (1.0 < v < 179.0) for v in fovs): _add(defects, "camera_fov_out_of_range")
        max_fov_delta = round(max(fovs) - min(fovs), 6)
        if max_fov_delta > ftol + 1e-9: _add(defects, "camera_fov_drift")

    max_ortho_err = 0.0; max_det_err = 0.0
    for mat in c2w_raw:
        if isinstance(mat, (str, bytes)) or not isinstance(mat, Sequence) or len(mat) != 4:
            _add(defects, "c2w_invalid_shape_or_nonfinite"); continue
        if any(isinstance(r, (str, bytes)) or not isinstance(r, Sequence) or len(r) != 4 for r in mat):
            _add(defects, "c2w_invalid_shape_or_nonfinite"); continue
        try:
            parsed = [[_num(x, "c2w_entry") for x in r] for r in mat]
        except (ValueError, TypeError):
            _add(defects, "c2w_invalid_shape_or_nonfinite"); continue
        if any(abs(parsed[3][c] - (1.0 if c == 3 else 0.0)) > otol + 1e-9 for c in range(4)):
            _add(defects, "c2w_invalid_bottom_row")
        oerr, derr = _rot_ortho_err(parsed), abs(_det3(parsed) - 1.0)
        max_ortho_err, max_det_err = max(max_ortho_err, oerr), max(max_det_err, derr)
        if oerr > otol + 1e-9: _add(defects, "c2w_not_orthonormal")
        if derr > dtol + 1e-9: _add(defects, "c2w_invalid_rotation_det")

    if not _str(cam.get("camera_motion", ""), "camera_motion"): _add(defects, "invalid_object_trajectory")
    seen_objs: set[str] = set()
    for ot in _seq(cam.get("object_trajectories", ()), "object_trajectories"):
        if not isinstance(ot, Mapping) or not _str(ot.get("object_id", ""), "object_id"):
            _add(defects, "invalid_object_trajectory"); continue
        _check_finite_tree(ot, "object_trajectory")
        oid = _str(ot.get("object_id", ""), "object_id")
        if oid in seen_objs: _add(defects, "invalid_object_trajectory")
        seen_objs.add(oid)

    passes_raw = _seq(plan.get("render_passes", ()), "render_passes")
    for rp in passes_raw:
        pd = _as_map(rp, "render_pass")
        ptype = _str(pd.get("pass_type", ""), "pass_type")
        if not _str(pd.get("pass_id", ""), "pass_id") or not _str(pd.get("uri", ""), "uri"): _add(defects, "invalid_previz_pass_metadata")
        if ptype not in VALID_PASS_TYPES: _add(defects, "invalid_previz_pass_type")
        diag_only = _bool(pd.get("lighting_diagnostic_only", False), "lighting_diagnostic_only")
        in_final = _bool(pd.get("used_in_final_composite", False), "used_in_final_composite")
        refs = _seq(pd.get("referenced_by_shots", ()), "referenced_by_shots")
        if ptype == "lighting_diagnostic" and not diag_only: _add(defects, "lighting_diagnostic_missing_guard")
        if (ptype == "lighting_diagnostic" or diag_only) and (in_final or len(refs) > 0): _add(defects, "lighting_diagnostic_used_in_final")

    if plan.get("vcu_binding") is None: raise ValueError("plan must include vcu_binding")
    vcu = _as_map(plan.get("vcu_binding"), "vcu_binding")
    rgb_raw = vcu.get("missing_fill_rgb")
    if isinstance(rgb_raw, (str, bytes)) or not isinstance(rgb_raw, Sequence) or len(rgb_raw) != 3:
        _add(defects, "vcu_missing_fill_not_127_gray")
    elif tuple(_int(c, "missing_fill_rgb_channel") for c in rgb_raw) != _VCU_GRAY_RGB:
        _add(defects, "vcu_missing_fill_not_127_gray")
    if not _bool(vcu.get("has_src_mask", False), "has_src_mask"): _add(defects, "vcu_missing_src_mask")
    chunk_s = _num(vcu.get("chunk_duration_s"), "chunk_duration_s")
    if chunk_s <= 0.0 or chunk_s > max_chunk + 1e-9: _add(defects, "vcu_chunk_duration_exceeded")
    if not _str(vcu.get("firstclip_anchor_uri", ""), "firstclip_anchor_uri"): _add(defects, "vcu_missing_firstclip_anchor")
    draft_p, target_p = _int(vcu.get("draft_resolution_p", 0), "draft_resolution_p", lo=1), _int(vcu.get("target_resolution_p", 0), "target_resolution_p", lo=1)
    locked_up = _bool(vcu.get("locked_upscale_params", False), "locked_upscale_params")
    up_params = vcu.get("upscale_params")
    if up_params is not None:
        if not isinstance(up_params, Mapping): raise ValueError("upscale_params must be a mapping")
        _check_finite_tree(up_params, "upscale_params")
    if draft_p < 240 or target_p < draft_p: _add(defects, "vcu_resolution_ladder_invalid")
    if target_p > draft_p and (not locked_up or not isinstance(up_params, Mapping) or not up_params):
        _add(defects, "vcu_upscale_params_unlocked")

    return _dump({
        "passed": not defects, "defects": defects,
        "coordinate_frame": frame_name, "frame_count": num_frames,
        "max_fov_delta_deg": max_fov_delta, "max_ortho_err": round(max_ortho_err, 6),
        "max_det_err": round(max_det_err, 6), "pass_count": len(passes_raw),
        "vcu_chunk_duration_s": round(chunk_s, 4),
    })
