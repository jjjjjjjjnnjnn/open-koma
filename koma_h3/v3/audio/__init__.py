# SPDX-License-Identifier: Apache-2.0
"""v3 audio verification, F0 polarity lock, pitch-preserving stretch, and comedy mix helpers."""

from koma_h3.v3.audio.beat_energy_v3 import (
    build_half_beat_grid,
    detect_buildup_to_drop_rises,
    find_top_chorus_windows,
)
from koma_h3.v3.audio.comedy_mix_spec import (
    DEFAULT_COMEDY_MIX_DEFAULTS,
    VALID_BRIDGE_KINDS,
    VALID_MASS_CLASSES,
    FoleyMassCueSpec,
    JlCutBridgeSpec,
    MaDropPocketSpec,
    build_comedy_audio_mix_plan,
    synthesize_bgm_ducking_envelope,
    validate_comedy_audio_mix_plan,
)
from koma_h3.v3.audio.prosody_audit import (
    apply_pitch_preserving_stretch,
    audit_per_turn_f0_polarity,
    build_atempo_filter_chain,
    resolve_base_speaker_lock,
    score_lines_by_speaker_bible,
    validate_base_lock_ready,
)

__all__ = [
    "DEFAULT_COMEDY_MIX_DEFAULTS",
    "FoleyMassCueSpec",
    "JlCutBridgeSpec",
    "MaDropPocketSpec",
    "VALID_BRIDGE_KINDS",
    "VALID_MASS_CLASSES",
    "apply_pitch_preserving_stretch",
    "audit_per_turn_f0_polarity",
    "build_atempo_filter_chain",
    "build_comedy_audio_mix_plan",
    "build_half_beat_grid",
    "detect_buildup_to_drop_rises",
    "find_top_chorus_windows",
    "resolve_base_speaker_lock",
    "score_lines_by_speaker_bible",
    "synthesize_bgm_ducking_envelope",
    "validate_base_lock_ready",
    "validate_comedy_audio_mix_plan",
]
