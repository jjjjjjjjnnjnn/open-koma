"""Thin backward-compatible facade for `koma_h3.audio_acting.scene_acoustic_mixer` (Apache-2.0)."""

from __future__ import annotations

from koma_h3.audio_acting.adr_dsp import (
    ACOUSTIC_PRESETS,
    AcousticPreset,
    DEFAULT_ACOUSTIC_PRESET,
    apply_acoustic_preset_to_array,
    extract_clean_ambience_bed,
    mix_scene_audio_array,
)
from koma_h3.audio_acting.adr_remux import (
    mix_anime_adr_stems,
    mix_scene_audio_wav,
    remux_video_with_adr_stems,
    remux_video_with_scene_audio,
)
from koma_h3.audio_acting.stem_beds import (
    FORBIDDEN_FOLEY_EVENTS,
    FROZEN_BACKGROUND_BEDS,
    FourBedStemManifest,
    apply_layered_ma_pocket,
    apply_ma_silence_pockets,
    apply_vacuum_blast_transition,
    blend_native_h3_foley_stem,
    build_four_bed_manifest,
    sanitize_non_dialogue_audio_block,
    synthesize_adaptive_scene_beds,
    validate_contact_only_foley,
    verify_frozen_stem_immutability,
)

__all__ = [
    "ACOUSTIC_PRESETS", "AcousticPreset", "DEFAULT_ACOUSTIC_PRESET",
    "FORBIDDEN_FOLEY_EVENTS", "FROZEN_BACKGROUND_BEDS", "FourBedStemManifest",
    "apply_acoustic_preset_to_array", "apply_layered_ma_pocket", "apply_ma_silence_pockets",
    "apply_vacuum_blast_transition", "blend_native_h3_foley_stem",
    "build_four_bed_manifest", "extract_clean_ambience_bed", "mix_anime_adr_stems",
    "mix_scene_audio_array", "mix_scene_audio_wav", "remux_video_with_adr_stems",
    "remux_video_with_scene_audio", "sanitize_non_dialogue_audio_block",
    "synthesize_adaptive_scene_beds",
    "validate_contact_only_foley", "verify_frozen_stem_immutability",
]
