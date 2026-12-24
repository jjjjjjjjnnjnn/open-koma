# SPDX-License-Identifier: Apache-2.0
"""Live end-frame state reader and continuity auditor for open-koma v3.

Turns a shot's literal end frame into a validated `VisualStateHandover` (five elements
plus real SHA-256). Optional injected `vlm_reader(frame_rgb, prompt)` enriches fields;
otherwise a deterministic pure-NumPy pixel fallback runs (lazy import). No network, no
insightface, pure stdlib at import (no top-level numpy/torch/cv2/PIL).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import hashlib
import json
import re
from typing import Any

from koma_h3.v3.ir.continuity_state import VisualStateHandover, lint_motion_process_prompt

_HANDOVER_FIELDS: tuple[str, ...] = (
    "screen_layout_depth", "body_support_posture", "eyeline_target", "prop_state", "residual_env_effect",
)
_VLM_PROMPT_HINT = (
    "Describe this end frame as strict JSON with keys screen_layout_depth, body_support_posture, "
    "eyeline_target, prop_state, residual_env_effect; one concise clause each, no paths or labels."
)
_LUMA_JUMP_THRESH_255 = 42.0
_WARMTH_JUMP_THRESH = 24.0
_STATS_CACHE_LIMIT = 64
_PIXEL_STATS_CACHE: dict[str, dict[str, Any]] = {}


def _as_rgb_u8(frame: Any, *, take_last: bool) -> Any:
    import numpy as np

    arr = np.asarray(frame)
    if arr.ndim == 4:
        if arr.shape[0] < 1:
            raise ValueError("frame_rgb batch is empty")
        arr = arr[-1] if take_last else arr[0]
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.ndim != 3 or arr.shape[2] < 1 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError(f"frame_rgb must be [H, W, C] with H,W >= 2, got shape {tuple(arr.shape)}")
    rgb = arr[..., :3] if arr.shape[2] >= 3 else np.repeat(arr[..., :1], 3, axis=-1)
    if rgb.dtype == np.uint8:
        return np.ascontiguousarray(rgb)
    out = rgb.astype(np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError("frame_rgb contains non-finite values")
    if float(np.min(out)) >= 0.0 and float(np.max(out)) <= 1.5:
        out = out * 255.0
    return np.ascontiguousarray(np.clip(np.rint(out), 0, 255).astype(np.uint8))


def _side_from_text(text: str) -> str:
    s = str(text or "").lower()
    if re.search(r"screen[\s_-]?left|left third|on the left|frame[\s_-]?left", s):
        return "screen-left"
    if re.search(r"screen[\s_-]?right|right third|on the right|frame[\s_-]?right", s):
        return "screen-right"
    if re.search(r"screen[\s_-]?cent(?:er|re)|cent(?:er|re)(?:ed|red)?\b|\bmidline\b", s):
        return "center"
    return "unknown"


def _tone_from_text(text: str) -> str:
    s = str(text or "").lower()
    if re.search(r"\b(?:warm|amber|golden|orange)\b", s):
        return "warm"
    if re.search(r"\b(?:cool|blue|cyan|teal)\b", s):
        return "cool"
    return "neutral" if re.search(r"\bneutral\b", s) else "unknown"


_FORBIDDEN_CLAUSE_RE = re.compile(r"<[^>]*>|javascript\s*:|\bdata\s*:|：", re.IGNORECASE)


def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {token}")


def _clean_clause(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    if _FORBIDDEN_CLAUSE_RE.search(value) or "\\\\" in value:
        return ""
    text = re.sub(r"[,;，；\r\n]+", " ", value)
    text = re.sub(r"\s+", " ", text).strip().strip("\"'`")
    return "" if (not text or lint_motion_process_prompt(text)) else text


def _parse_vlm_payload(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, Mapping):
        data: Any = dict(raw)
    elif isinstance(raw, str):
        text = re.sub(r"\s*```$", "", re.sub(r"^```[A-Za-z0-9_-]*\s*", "", raw.strip())).strip()
        try:
            data = json.loads(text, parse_constant=_reject_constant)
        except (ValueError, TypeError):
            start, end = text.find("{"), text.rfind("}")
            if start < 0 or end <= start:
                return None
            try:
                data = json.loads(text[start : end + 1], parse_constant=_reject_constant)
            except (ValueError, TypeError):
                return None
    else:
        return None
    if not isinstance(data, Mapping):
        return None
    if "visual_state" in data and isinstance(data["visual_state"], Mapping):
        data = data["visual_state"]
    if not any(k in data for k in _HANDOVER_FIELDS):
        for val in data.values():
            if isinstance(val, Mapping) and all(k in val for k in _HANDOVER_FIELDS):
                data = val
                break
    return dict(data)


def _analyze_pixels(rgb_u8: Any) -> dict[str, Any]:
    import numpy as np

    h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    rgb = rgb_u8.astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]), axis=0)
    dist = np.mean(np.abs(rgb - np.median(border, axis=0)[None, None, :]), axis=-1)
    mask = dist > max(10.0, 0.30 * float(np.percentile(dist, 99.5)))
    n_mask = int(np.sum(mask))
    side, cx, cy, depth_label = "center", 0.5, 0.5, "midground"
    if n_mask >= 16:
        ys, xs = np.nonzero(mask)
        weights = dist[ys, xs]
        total = float(np.sum(weights))
        if total > 0.0:
            cx, cy = float(np.sum(weights * xs) / total) / w, float(np.sum(weights * ys) / total) / h
        side = "screen-left" if cx < 0.42 else ("screen-right" if cx > 0.58 else "center")
        bg_std = float(np.std(luma[~mask])) if n_mask < h * w else 0.0
        depth_contrast, area_frac = float(np.std(luma[mask])) / max(bg_std, 1.5), n_mask / float(h * w)
        if depth_contrast >= 1.6 or area_frac >= 0.10:
            depth_label = "foreground"
        elif depth_contrast >= 0.9 or area_frac >= 0.04:
            depth_label = "midground"
        else:
            depth_label = "background"
    upper, lower = float(np.mean(luma[: max(1, h // 2)])), float(np.mean(luma[h // 2 :]))
    if cy < 0.48 or upper > lower + 18.0:
        posture = "upright posture with head lifted and shoulders squared to the frame"
    elif cy > 0.60 or lower > upper + 22.0:
        posture = "lowered stance with weight settled onto the back foot"
    else:
        posture = "balanced upright posture with level shoulders and grounded weight"
    warmth = float(np.mean(r - b))
    tone = "warm" if warmth >= 10.0 else ("cool" if warmth <= -10.0 else "neutral")
    luma01 = luma / 255.0
    gx = np.abs(np.diff(luma01, axis=1)) if w > 1 else np.zeros((h, 1), dtype=np.float32)
    gy = np.abs(np.diff(luma01, axis=0)) if h > 1 else np.zeros((1, w), dtype=np.float32)
    hf = 0.5 * (float(np.mean(gx)) + float(np.mean(gy)))
    strength = min(1.0, 2.2 * hf + 1.6 * float(np.mean(luma01 > 0.80)) + 0.8 * float(np.mean((luma01 > 0.62) & (luma01 < 0.93))))
    if strength >= 0.55:
        haze_desc = "dense drifting haze with strong bloom"
    elif strength >= 0.28:
        haze_desc = "visible soft haze and light bloom"
    elif strength >= 0.12:
        haze_desc = "thin residual haze and faint glow"
    else:
        haze_desc = "clean air with minimal residual haze"
    eyeline = {
        "screen-left": "gaze held toward the open space at frame right",
        "screen-right": "gaze held toward the open space at frame left",
        "center": "gaze held steady near the lens axis",
    }[side]
    return {
        "side": side, "cx": round(cx, 5), "cy": round(cy, 5), "depth_label": depth_label,
        "luma_mean_255": round(float(np.mean(luma)), 4), "warmth": round(warmth, 4), "tone": tone,
        "posture": posture, "eyeline": eyeline, "prop": "carried props remain settled and steady within frame",
        "env": f"{tone} color temperature with {haze_desc}", "haze_strength": round(strength, 5),
    }


def _pixel_fields(feats: Mapping[str, Any], fallback_prop_state: str, fallback_eyeline: str) -> dict[str, str]:
    side, depth = str(feats["side"]), str(feats["depth_label"])
    if side == "screen-left":
        layout = f"subject held screen-left in the {depth} with clear depth separation"
    elif side == "screen-right":
        layout = f"subject held screen-right in the {depth} with clear depth separation"
    else:
        layout = f"subject held at center in the {depth} with balanced depth separation"
    return {
        "screen_layout_depth": _clean_clause(layout) or "subject held at center in the midground",
        "body_support_posture": _clean_clause(feats["posture"]) or "balanced upright posture with level shoulders",
        "eyeline_target": _clean_clause(fallback_eyeline) or _clean_clause(feats["eyeline"]) or "gaze held steady near the lens axis",
        "prop_state": _clean_clause(fallback_prop_state) or _clean_clause(feats["prop"]) or "carried props remain settled within frame",
        "residual_env_effect": _clean_clause(feats["env"]) or "neutral color temperature with clean air",
    }


def _build_handover(
    *, source_shot_id: str, digest: str, primary: Mapping[str, Any], fallback: Mapping[str, str],
) -> VisualStateHandover:
    used: set[str] = set()
    merged: dict[str, str] = {}
    for name in _HANDOVER_FIELDS:
        val = _clean_clause(primary.get(name)) if isinstance(primary, Mapping) else ""
        if not val or val in used:
            val = _clean_clause(fallback.get(name))
        if not val or val in used:
            val = f"{fallback.get(name, 'state held steady')} note {len(used) + 1}"
        used.add(val)
        merged[name] = val
    ho = VisualStateHandover(source_shot_id=source_shot_id, end_frame_sha256=digest, **merged)
    if lint_motion_process_prompt(ho.to_prompt_clause()):
        safe = {name: _clean_clause(fallback.get(name)) or f"steady frame state {i}" for i, name in enumerate(_HANDOVER_FIELDS)}
        ho = VisualStateHandover(source_shot_id=source_shot_id, end_frame_sha256=digest, **safe)
        if lint_motion_process_prompt(ho.to_prompt_clause()):
            raise ValueError("VisualStateHandover prompt clause failed motion-process lint")
    return ho


def _cache_stats(digest: str, feats: Mapping[str, Any]) -> None:
    _PIXEL_STATS_CACHE[digest] = {"side": feats["side"], "luma_mean_255": feats["luma_mean_255"], "warmth": feats["warmth"], "tone": feats["tone"]}
    while len(_PIXEL_STATS_CACHE) > _STATS_CACHE_LIMIT:
        _PIXEL_STATS_CACHE.pop(next(iter(_PIXEL_STATS_CACHE)))


class FrameStateReader:
    """Read a rendered shot's end frame into a validated `VisualStateHandover`."""

    def __init__(self, vlm_reader: Callable[[Any, str], str | Mapping[str, Any]] | None = None) -> None:
        if vlm_reader is not None and not callable(vlm_reader):
            raise TypeError("vlm_reader must be callable or None")
        self._vlm_reader = vlm_reader
        self._last_vlm_error = ""

    def _read_vlm_fields(self, rgb_u8: Any) -> dict[str, Any]:
        if self._vlm_reader is None:
            return {}
        try:
            raw = self._vlm_reader(rgb_u8, _VLM_PROMPT_HINT)
        except Exception as exc:  # injected reader must degrade cleanly to the pixel fallback
            self._last_vlm_error = f"{type(exc).__name__}: {exc}"[:160]
            return {}
        payload = _parse_vlm_payload(raw)
        self._last_vlm_error = "" if payload is not None else "invalid_payload"
        return payload or {}

    def read_end_frame(
        self, frame_rgb: Any, *, source_shot_id: str, fallback_prop_state: str = "", fallback_eyeline: str = "",
    ) -> VisualStateHandover:
        rgb_u8 = _as_rgb_u8(frame_rgb, take_last=True)
        digest = hashlib.sha256(rgb_u8.tobytes()).hexdigest()
        feats = _analyze_pixels(rgb_u8)
        _cache_stats(digest, feats)
        fallback = _pixel_fields(feats, fallback_prop_state, fallback_eyeline)
        return _build_handover(source_shot_id=source_shot_id, digest=digest, primary=self._read_vlm_fields(rgb_u8), fallback=fallback)

    def audit_handover_continuity(self, prev_handover: VisualStateHandover, next_first_frame_rgb: Any, *, next_shot_id: str) -> dict[str, Any]:
        return audit_handover_continuity(prev_handover, next_first_frame_rgb, next_shot_id=next_shot_id)


def _estimate_prev_luma(handover: VisualStateHandover) -> float | None:
    s = f"{handover.body_support_posture} {handover.residual_env_effect}".lower()
    if re.search(r"\b(?:dark|dim|low[\s-]?key|night|shadow(?:y|ed)?)\b", s):
        return 55.0
    return 190.0 if re.search(r"\b(?:bright|high[\s-]?key|sunlit|daylight|glow(?:ing)?)\b", s) else None



def audit_handover_continuity(prev_handover: VisualStateHandover, next_first_frame_rgb: Any, *, next_shot_id: str) -> dict[str, Any]:
    """Audit a visual handover against the next shot's literal first frame."""
    if not isinstance(prev_handover, VisualStateHandover):
        raise TypeError("prev_handover must be a VisualStateHandover")
    nid = str(next_shot_id or "").strip()
    if not nid:
        raise ValueError("next_shot_id must be non-empty")
    feats = _analyze_pixels(_as_rgb_u8(next_first_frame_rgb, take_last=False))
    prev_side, next_side = _side_from_text(prev_handover.screen_layout_depth), str(feats["side"])
    axis_flip = (prev_side == "screen-left" and next_side == "screen-right") or (prev_side == "screen-right" and next_side == "screen-left")
    warnings: list[str] = []
    prev_stats, next_tone = _PIXEL_STATS_CACHE.get(prev_handover.end_frame_sha256), str(feats["tone"])
    if prev_stats is not None:
        luma_delta = abs(float(feats["luma_mean_255"]) - float(prev_stats["luma_mean_255"]))
        tone_jump = abs(float(feats["warmth"]) - float(prev_stats["warmth"])) > _WARMTH_JUMP_THRESH or {str(prev_stats["tone"]), next_tone} == {"warm", "cool"}
    else:
        warnings.append("prev_end_frame_stats_unavailable")
        prev_luma = _estimate_prev_luma(prev_handover)
        luma_delta = 0.0 if prev_luma is None else abs(float(feats["luma_mean_255"]) - prev_luma)
        tone_jump = {_tone_from_text(prev_handover.residual_env_effect), next_tone} == {"warm", "cool"}
    if axis_flip: warnings.append("axis_flip_suspected")
    if luma_delta > _LUMA_JUMP_THRESH_255: warnings.append("luma_jump_excessive")
    if tone_jump: warnings.append("color_temperature_jump")
    if prev_side == "unknown":
        warnings.append("prev_side_unknown")
    elif prev_side != next_side and not axis_flip:
        warnings.append("layout_side_shift")
    report = {
        "passed": bool(not axis_flip and luma_delta <= _LUMA_JUMP_THRESH_255 and not tone_jump),
        "prev_shot_id": prev_handover.source_shot_id, "next_shot_id": nid, "prev_side": prev_side, "next_side": next_side,
        "axis_flip_suspected": bool(axis_flip), "luma_delta_255": round(float(luma_delta), 2), "warnings": warnings,
    }
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return report


__all__ = ["FrameStateReader", "audit_handover_continuity"]
