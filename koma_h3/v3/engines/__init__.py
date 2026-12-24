# SPDX-License-Identifier: Apache-2.0
"""v3 hybrid multi-engine modules (zero top-level heavy imports)."""

from koma_h3.v3.engines.code_hyperframes import (
    DEFAULT_ACCENT_HEX,
    DEFAULT_BG_HEX,
    DEFAULT_FG_HEX,
    SUPPORTED_CODE_SCENE_KINDS,
    build_code_scene_manifest,
    build_hyperframes_html,
    render_code_scene_frames,
)
from koma_h3.v3.engines.h3_adapter import compile_h3_shot_request
from koma_h3.v3.engines.h3_tail_lock import (
    DEFAULT_TAIL_FLOOR_DBFS,
    DEFAULT_TAIL_HOLD_MS,
    VOXCPM2_GUARDRAIL_DEFAULTS,
    build_h3_tail_closure_guides,
    build_voxcpm2_guardrail_kwargs,
    sanitize_voxcpm2_line_for_h3,
    trim_guide_audio_tail_vad,
)
from koma_h3.v3.engines.liveportrait_adapter import (
    DEFAULT_ROOM_TONE_DBFS,
    DEFAULT_SAMPLE_RATE_HZ,
    assert_no_insightface,
    build_liveportrait_silent_spec,
    render_liveportrait_silent_clip,
)

__all__ = [
    "DEFAULT_ACCENT_HEX",
    "DEFAULT_BG_HEX",
    "DEFAULT_FG_HEX",
    "DEFAULT_ROOM_TONE_DBFS",
    "DEFAULT_SAMPLE_RATE_HZ",
    "DEFAULT_TAIL_FLOOR_DBFS",
    "DEFAULT_TAIL_HOLD_MS",
    "SUPPORTED_CODE_SCENE_KINDS",
    "VOXCPM2_GUARDRAIL_DEFAULTS",
    "assert_no_insightface",
    "build_code_scene_manifest",
    "build_h3_tail_closure_guides",
    "build_hyperframes_html",
    "build_liveportrait_silent_spec",
    "build_voxcpm2_guardrail_kwargs",
    "compile_h3_shot_request",
    "render_code_scene_frames",
    "render_liveportrait_silent_clip",
    "sanitize_voxcpm2_line_for_h3",
    "trim_guide_audio_tail_vad",
]
