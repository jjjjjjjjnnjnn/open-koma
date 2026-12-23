"""Thin backward-compatible facade for `koma_h3.runtime.native_executors` (Apache-2.0).

Atomic executor implementations live in `koma_h3.runtime.executors.*`; subprocess workers
live in `koma_h3._workers.*` (zero inline Python-in-string workers, zero heavy top-level imports).
"""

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
