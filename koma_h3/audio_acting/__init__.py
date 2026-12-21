"""Scene-coupled acting audio routing and pure-NumPy acoustic anti-template auditing."""

from __future__ import annotations

from koma_h3.audio_acting.acting_router import (
    ActingRouteDecision,
    VoiceCastSpec,
    route_acting_audio,
)
from koma_h3.audio_acting.prosody_audit import (
    ProsodyAuditResult,
    audit_pcm_array,
    audit_wav_bytes,
    audit_wav_file,
)
from koma_h3.audio_acting.scene_acoustic_mixer import (
    ACOUSTIC_PRESETS,
    extract_clean_ambience_bed,
    mix_anime_adr_stems,
    mix_scene_audio_array,
    mix_scene_audio_wav,
    remux_video_with_adr_stems,
    remux_video_with_scene_audio,
)
from koma_h3.audio_acting.voice_caster import (
    WATANARE_VOCAL_GT_REF,
    AuditionScore,
    CastAuditionReport,
    VoiceTakeVariant,
    build_casting_variants,
    build_human_scratch_vc_plan,
    pad_vocal_to_shot_timeline,
    score_voice_take_against_anime_gt,
)

__all__ = [
    "ACOUSTIC_PRESETS",
    "ActingRouteDecision",
    "AuditionScore",
    "CastAuditionReport",
    "ProsodyAuditResult",
    "VoiceCastSpec",
    "VoiceTakeVariant",
    "WATANARE_VOCAL_GT_REF",
    "audit_pcm_array",
    "audit_wav_bytes",
    "audit_wav_file",
    "build_casting_variants",
    "build_human_scratch_vc_plan",
    "extract_clean_ambience_bed",
    "mix_anime_adr_stems",
    "mix_scene_audio_array",
    "mix_scene_audio_wav",
    "pad_vocal_to_shot_timeline",
    "remux_video_with_adr_stems",
    "remux_video_with_scene_audio",
    "route_acting_audio",
    "score_voice_take_against_anime_gt",
]
