# SPDX-License-Identifier: Apache-2.0
"""v3 audio verification, F0 polarity lock, and pitch-preserving stretch helpers."""

from koma_h3.v3.audio.prosody_audit import (
    apply_pitch_preserving_stretch,
    audit_per_turn_f0_polarity,
    build_atempo_filter_chain,
    resolve_base_speaker_lock,
    score_lines_by_speaker_bible,
    validate_base_lock_ready,
)

__all__ = [
    "apply_pitch_preserving_stretch",
    "audit_per_turn_f0_polarity",
    "build_atempo_filter_chain",
    "resolve_base_speaker_lock",
    "score_lines_by_speaker_bible",
    "validate_base_lock_ready",
]
