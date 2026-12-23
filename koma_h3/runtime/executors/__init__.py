"""Atomic protocol-based stage executors package (Apache-2.0, zero heavy top-level imports)."""

from __future__ import annotations

from koma_h3.audio_acting.audio_common import sanitize_ascii_audition_slug
from koma_h3.runtime.executors.keyframe_executor import PlanOnlyKeyframeExecutor
from koma_h3.runtime.executors.upscale_executor import NativeVideoFinishExecutor
from koma_h3.runtime.executors.video_executor import PlanOnlyAVDiffusionExecutor
from koma_h3.runtime.executors.voice_executor import NativeVoiceSynthesisExecutor
from koma_h3.runtime.executors.voice_helpers import (
    discover_local_voxcpm2_model,
    resolve_ffmpeg_executable,
)

__all__ = [
    "NativeVideoFinishExecutor",
    "NativeVoiceSynthesisExecutor",
    "PlanOnlyAVDiffusionExecutor",
    "PlanOnlyKeyframeExecutor",
    "discover_local_voxcpm2_model",
    "resolve_ffmpeg_executable",
    "sanitize_ascii_audition_slug",
]
