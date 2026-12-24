# SPDX-License-Identifier: Apache-2.0
"""MIT-safe anime landmark ROI plugin (`hysts/anime-face-detector` HRNetV2 28-pt); lazy NumPy, clean pure-NumPy fallback."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import importlib.util
import json
import math
from typing import Any

from koma_h3.v3.engines.liveportrait_adapter import assert_no_insightface

HYSTS_HRNETV2_REPO = "hysts/anime-face-detector-hrnetv2"
HYSTS_LICENSE_SPDX = "MIT"
ANIME_28_LANDMARK_GROUPS: dict[str, tuple[int, ...]] = {
    "jaw": (0, 1, 2, 3, 4), "left_brow": (5, 6, 7), "right_brow": (8, 9, 10),
    "left_eye": (11, 12, 13, 14, 15, 16), "right_eye": (17, 18, 19, 20, 21, 22), "nose": (23,), "mouth": (24, 25, 26, 27),
}
EYE_LANDMARK_INDICES = (11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22)
MOUTH_LANDMARK_INDICES = (24, 25, 26, 27)
_PROVIDER_ID = "hysts_hrnetv2_28pt"


def _as_positive_int(value: Any, name: str, minimum: int = 4) -> int:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)) and float(value) == math.floor(float(value))
    if not ok or int(value) < minimum: raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _clamp_box(raw_x0: float, raw_y0: float, raw_x1: float, raw_y1: float, height: int, width: int) -> list[int]:
    x0, y0 = max(0, min(width - 1, int(round(raw_x0)))), max(0, min(height - 1, int(round(raw_y0))))
    x1, y1 = max(x0 + 1, min(width, int(round(raw_x1)))), max(y0 + 1, min(height, int(round(raw_y1))))
    return [x0, y0, x1, y1]


def _span_bounds(lo: float, hi: float, frac: float, min_span: float) -> tuple[float, float]:
    center, half = 0.5 * (lo + hi), max(0.5 * (hi - lo) * (1.0 + 2.0 * frac), 0.5 * min_span)
    return center - half, center + half


def _bbox_values(bbox: Any) -> list[float]:
    if bbox is None: return []
    try: vals = [float(v) for v in bbox]
    except (TypeError, ValueError): return []
    return vals if all(math.isfinite(v) for v in vals) else []


def _derive_face_dims(pts: Any, bbox: Any, height: int, width: int) -> tuple[float, float, list[float]]:
    import numpy as np
    bx = _bbox_values(bbox)
    if bbox is not None:
        if len(bx) < 4: raise ValueError(f"bbox must be 4 finite numbers, got {bbox!r}")
        x0, x1, y0, y1 = min(bx[0], bx[2]), max(bx[0], bx[2]), min(bx[1], bx[3]), max(bx[1], bx[3])
    else:
        x0, x1, y0, y1 = float(np.min(pts[:, 0])), float(np.max(pts[:, 0])), float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))
    return max(1.0, x1 - x0), max(1.0, y1 - y0), [float(v) for v in _clamp_box(x0, y0, x1, y1, height, width)]


def extract_rois_from_28_landmarks(
    landmarks: Any, height: int, width: int, *, bbox: Sequence[float] | None = None, min_confidence: float = 0.30,
    mouth_pad_xy: tuple[float, float] = (0.35, 0.55), eye_pad_xy: tuple[float, float] = (0.15, 0.35),
) -> dict[str, Any] | None:
    """Extract clamped mouth/eye ROIs and LivePortrait-style 5 keypoints from 28 anime landmarks."""
    import numpy as np
    h, w = _as_positive_int(height, "height", 4), _as_positive_int(width, "width", 4)
    if isinstance(min_confidence, bool) or not isinstance(min_confidence, (int, float)) or not math.isfinite(float(min_confidence)):
        raise ValueError(f"min_confidence must be finite numeric, got {min_confidence!r}")
    try: mpx, mpy, epx, epy = float(mouth_pad_xy[0]), float(mouth_pad_xy[1]), float(eye_pad_xy[0]), float(eye_pad_xy[1])
    except (TypeError, ValueError, IndexError) as exc: raise ValueError("mouth_pad_xy and eye_pad_xy must be 2-tuples of finite numbers") from exc
    if not all(math.isfinite(v) and v >= 0.0 for v in (mpx, mpy, epx, epy)):
        raise ValueError("mouth_pad_xy and eye_pad_xy must be non-negative finite numbers")
    arr = np.asarray(landmarks, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 28 or arr.shape[1] not in (2, 3):
        raise ValueError(f"landmarks must have shape (28, 3) or (28, 2), got {tuple(arr.shape)}")
    if not np.all(np.isfinite(arr)): raise ValueError("landmarks contain non-finite values")
    pts = arr if arr.shape[1] == 3 else np.concatenate([arr, np.ones((28, 1), dtype=np.float64)], axis=1)
    mc = float(min_confidence)
    mouth_kept = pts[list(MOUTH_LANDMARK_INDICES)]; mouth_kept = mouth_kept[mouth_kept[:, 2] >= mc]
    eye_kept = pts[list(EYE_LANDMARK_INDICES)]; eye_kept = eye_kept[eye_kept[:, 2] >= mc]
    mouth_conf = round(float(np.mean(mouth_kept[:, 2])), 4) if mouth_kept.shape[0] else 0.0
    eye_conf = round(float(np.mean(eye_kept[:, 2])), 4) if eye_kept.shape[0] else 0.0
    face_w, face_h, face_bbox = _derive_face_dims(pts, bbox, h, w)
    mouth_roi = None
    if mouth_kept.shape[0] >= 2:
        min_h, min_w = float(max(8, int(round(face_h * 0.14)))), float(max(12, int(round(face_w * 0.24))))
        mx0, mx1 = float(np.min(mouth_kept[:, 0])), float(np.max(mouth_kept[:, 0]))
        my0, my1 = float(np.min(mouth_kept[:, 1])), float(np.max(mouth_kept[:, 1]))
        px0, px1 = _span_bounds(mx0, mx1, mpx, min_w); py0, py1 = _span_bounds(my0, my1, mpy, min_h)
        mouth_roi = _clamp_box(px0, py0, px1, py1, h, w)
    eye_roi = None
    if eye_kept.shape[0] >= 4:
        ex0, ex1 = float(np.min(eye_kept[:, 0])), float(np.max(eye_kept[:, 0]))
        ey0, ey1 = float(np.min(eye_kept[:, 1])), float(np.max(eye_kept[:, 1]))
        px0, px1 = _span_bounds(ex0, ex1, epx, 0.0); py0, py1 = _span_bounds(ey0, ey1, epy, 0.0)
        eye_roi = _clamp_box(px0, py0, px1, py1, h, w)
    if mouth_roi is None and eye_roi is None: return None

    def _kp(agg: Sequence[int]) -> list[float] | None:
        sub = pts[list(agg)]; sub = sub[sub[:, 2] >= mc]
        return None if sub.shape[0] < 1 else [round(float(np.mean(sub[:, 0])), 3), round(float(np.mean(sub[:, 1])), 3)]

    def _pt(index: int) -> list[float] | None:
        return None if pts[index, 2] < mc else [round(float(pts[index, 0]), 3), round(float(pts[index, 1]), 3)]

    result = {
        "mouth_roi": mouth_roi, "eye_roi": eye_roi, "face_bbox": [round(v, 3) for v in face_bbox],
        "mouth_confidence": mouth_conf, "eye_confidence": eye_conf,
        "keypoints_5": {
            "left_eye": _kp(ANIME_28_LANDMARK_GROUPS["left_eye"]), "right_eye": _kp(ANIME_28_LANDMARK_GROUPS["right_eye"]),
            "nose": _pt(23), "mouth_left": _pt(24), "mouth_right": _pt(26),
        },
        "provider": _PROVIDER_ID, "license_spdx": HYSTS_LICENSE_SPDX, "requires_insightface": False,
    }
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


class HystsAnimeLandmarkDetector:
    """Lazy wrapper around `anime_face_detector.create_detector` (BGR uint8 in, 28 landmarks out)."""

    def __init__(
        self, *, face_detector_name: str = "yolov3", landmark_model_name: str = "hrnetv2", device: str = "cpu",
        config: Mapping[str, Any] | None = None, backend_callable: Callable[[Any], Sequence[Mapping[str, Any]]] | None = None,
    ) -> None:
        assert_no_insightface({"face_detector_name": face_detector_name, "landmark_model_name": landmark_model_name, "config": config})
        if face_detector_name not in ("yolov3", "faster-rcnn", "none"):
            raise ValueError(f"face_detector_name must be 'yolov3', 'faster-rcnn', or 'none', got {face_detector_name!r}")
        if landmark_model_name != "hrnetv2": raise ValueError(f"landmark_model_name must be 'hrnetv2', got {landmark_model_name!r}")
        if backend_callable is not None and not callable(backend_callable): raise ValueError("backend_callable must be callable or None")
        self.face_detector_name, self.landmark_model_name, self.device = face_detector_name, landmark_model_name, str(device or "cpu")
        self.config, self._backend_callable, self._detector, self.last_error = dict(config or {}), backend_callable, None, ""

    def _load_detector(self) -> Any:
        if self._detector is None:
            if self.face_detector_name == "none":
                from anime_face_detector.detector import LandmarkDetector, get_checkpoint_path
                self._detector = LandmarkDetector(get_checkpoint_path(self.landmark_model_name), face_detector_name=None, device=self.device)
            else:
                from anime_face_detector import create_detector
                self._detector = create_detector(face_detector_name=self.face_detector_name, landmark_model_name=self.landmark_model_name, device=self.device)
        return self._detector

    def detect(self, frame_rgb: Any, *, min_confidence: float = 0.30) -> dict[str, Any] | None:
        """Run detector on RGB frame; returns extracted ROIs or `None` on missing package/runtime failure."""
        import numpy as np
        arr = np.asarray(frame_rgb)
        if arr.ndim == 4 and arr.shape[0] >= 1: arr = arr[0]
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f"frame_rgb must have shape [H, W, 3] or [T>=1, H, W, 3], got {tuple(arr.shape)}")
        rgb = arr[..., :3]
        if rgb.dtype != np.uint8:
            f = rgb.astype(np.float32)
            if not np.all(np.isfinite(f)): raise ValueError("frame_rgb contains non-finite values")
            rgb = np.clip(np.rint(f * (255.0 if float(np.max(f)) <= 1.5 else 1.0)), 0.0, 255.0).astype(np.uint8)
        h, w, bgr_u8 = int(rgb.shape[0]), int(rgb.shape[1]), rgb[..., ::-1].copy()
        self.last_error = ""
        try:
            backend = self._backend_callable if self._backend_callable is not None else self._load_detector()
            preds = list(backend(bgr_u8) or ())
        except Exception as exc:  # noqa: BLE001 - missing package/weights/runtime degrades to heuristic fallback
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None
        best: Mapping[str, Any] | None = None
        best_key = (-1.0, -1.0)
        for pred in preds:
            if not isinstance(pred, Mapping) or "keypoints" not in pred: continue
            bx = _bbox_values(pred.get("bbox"))
            area = abs(bx[2] - bx[0]) * abs(bx[3] - bx[1]) if len(bx) >= 4 else 0.0
            score = bx[4] if len(bx) >= 5 else 1.0
            if (score, area) > best_key: best, best_key = pred, (score, area)
        if best is None:
            if not self.last_error: self.last_error = "no_face_prediction"
            return None
        result = extract_rois_from_28_landmarks(best["keypoints"], h, w, bbox=best.get("bbox"), min_confidence=min_confidence)
        if result is None and not self.last_error: self.last_error = "no_confident_landmarks"
        return result


def create_anime_landmark_roi_provider(
    detector: Any = None, *, target: str = "mouth", min_confidence: float = 0.30, fallback_to_heuristic: bool = False,
) -> Callable[[Any], tuple[int, int, int, int] | None]:
    """Build a `roi_provider(frame_rgb) -> xyxy | None` callable for mouth or eye ROIs."""
    if target not in ("mouth", "eye"):
        raise ValueError(f"target must be 'mouth' or 'eye', got {target!r}")
    active = detector if detector is not None else HystsAnimeLandmarkDetector()

    def _provider(frame_rgb: Any) -> tuple[int, int, int, int] | None:
        result: Any = None
        if callable(getattr(active, "detect", None)):
            try: result = active.detect(frame_rgb, min_confidence=min_confidence)
            except TypeError: result = active.detect(frame_rgb)
        raw = result.get(f"{target}_roi") if isinstance(result, Mapping) else None
        try: vals = [int(round(float(v))) for v in raw] if raw is not None else []
        except (TypeError, ValueError): vals = []
        if len(vals) == 4 and vals[2] > vals[0] and vals[3] > vals[1]:
            return (vals[0], vals[1], vals[2], vals[3])
        if fallback_to_heuristic and target == "mouth":
            from koma_h3.critic.lip_audit import estimate_mouth_roi_heuristic
            return estimate_mouth_roi_heuristic(frame_rgb)
        return None

    return _provider


def describe_anime_roi_plugin() -> dict[str, Any]:
    """Offline availability probe for the optional `anime_face_detector` package (no torch import)."""
    try: installed = importlib.util.find_spec("anime_face_detector") is not None
    except (ImportError, ValueError): installed = False
    info = {"provider": _PROVIDER_ID, "repo": HYSTS_HRNETV2_REPO, "landmark_model_name": "hrnetv2",
            "license_spdx": HYSTS_LICENSE_SPDX, "landmark_count": 28,
            "landmark_groups": {name: list(indices) for name, indices in ANIME_28_LANDMARK_GROUPS.items()},
            "package": "anime_face_detector", "installed": bool(installed), "available": bool(installed),
            "offline_ready": bool(installed), "requires_insightface": False, "builtin_heuristic_fallback": True}
    json.dumps(info, ensure_ascii=False, allow_nan=False)
    return info


__all__ = [
    "ANIME_28_LANDMARK_GROUPS", "EYE_LANDMARK_INDICES", "HYSTS_HRNETV2_REPO", "HYSTS_LICENSE_SPDX",
    "MOUTH_LANDMARK_INDICES", "HystsAnimeLandmarkDetector", "create_anime_landmark_roi_provider",
    "describe_anime_roi_plugin", "extract_rois_from_28_landmarks",
]
