"""Thin backward-compatible facade for anime Kuchipaku lip-sync & editing (Apache-2.0)."""

from koma_h3.runtime._kuchipaku_composite import (
    SUPPORTED_RANGE_HINTS,
    composite_kuchipaku_frames,
    detect_anime_mouth_roi_from_diff,
)
from koma_h3.runtime._kuchipaku_timeline import (
    KUCHIPAKU_STATES,
    KuchipakuMouthGeneratorProtocol,
    KuchipakuSpec,
    compute_audio_kuchipaku_timeline,
)
from koma_h3.runtime._kuchipaku_workflow import build_kuchipaku_mouth_edit_workflow

__all__ = [
    "KUCHIPAKU_STATES",
    "KuchipakuMouthGeneratorProtocol",
    "KuchipakuSpec",
    "SUPPORTED_RANGE_HINTS",
    "build_kuchipaku_mouth_edit_workflow",
    "composite_kuchipaku_frames",
    "compute_audio_kuchipaku_timeline",
    "detect_anime_mouth_roi_from_diff",
]
