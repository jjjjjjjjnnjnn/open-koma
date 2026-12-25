"""Scene-coupled acting audio routing and pure-NumPy acoustic anti-template auditing."""

from __future__ import annotations

from koma_h3.audio_acting.acting_dynamics import (
    audit_dramatic_arc_contrast,
    build_high_contrast_line_prompts,
    compile_per_line_acting_directive,
    select_arc_contrast_winning_takes,
    trim_leading_breath_artifact,
)
from koma_h3.audio_acting.bgm_acestep import (
    ACESTEP15_DEFAULT_CKPT,
    ACESTEP15_EMPTY_LATENT_NODE,
    ACESTEP15_TEXT_ENCODE_NODE,
    build_acestep15_bgm_workflow,
)
from koma_h3.audio_acting.acting_router import (
    ActingRouteDecision,
    VoiceCastSpec,
    route_acting_audio,
)
from koma_h3.audio_acting.audio_common import (
    H3_BOUNDARY_SAMPLE_RATE_HZ,
    MASTER_SAMPLE_RATE_HZ,
    resample_to_h3_boundary,
    resample_to_master_rate,
)
from koma_h3.audio_acting.emotion_taxonomy import (
    ACTING_BUCKET_PROFILES,
    ActingBucket,
    classify_emotion_bucket,
    emotion_bucket_arousal,
    emotion_to_prosody_targets,
    resolve_emotion_spec,
)
from koma_h3.audio_acting.prosody_audit import (
    ProsodyAuditResult,
    assert_audio_stream_present,
    audit_pcm_array,
    audit_wav_bytes,
    audit_wav_file,
    check_ending_form_parity,
    check_spoken_syllable_budget,
    compute_adaptive_silence_threshold,
    tag_sound_source_prior,
)
from koma_h3.audio_acting.adr_dsp import (
    ACOUSTIC_PRESETS,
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
    FROZEN_BACKGROUND_BEDS,
    FourBedStemManifest,
    apply_layered_ma_pocket,
    apply_ma_silence_pockets,
    apply_vacuum_blast_transition,
    blend_native_h3_foley_stem,
    build_four_bed_manifest,
    synthesize_adaptive_scene_beds,
    validate_contact_only_foley,
    verify_frozen_stem_immutability,
)
from koma_h3.audio_acting.stem_beds import sanitize_non_dialogue_audio_block
from koma_h3.audio_acting.voice_caster import (
    AuditionScore,
    CastAuditionReport,
    SPEAKER_COSINE_ADVISORY_ONLY,
    VoiceTakeVariant,
    build_casting_variants,
    build_human_scratch_vc_plan,
    pad_vocal_to_shot_timeline,
    score_voice_take_against_anime_gt,
)
from koma_h3.audio_acting.audition_scorer import (
    audit_speech_intelligibility,
    build_prosody_regression_matrix,
    rank_ssr_audition_pool,
    run_prosody_regression_matrix,
    score_cross_line_naturalness,
    score_ssr_audition_take,
)
from koma_h3.audio_acting.scene_audio_profile import synthesize_scene_acoustic_preset
from koma_h3.audio_acting.spoken_delivery import rewrite_line_for_spoken_delivery, smooth_emotion_arc
from koma_h3.audio_acting.voice_bible import AutonomousAudioDesigner, sanitize_positive_voice_prompt
from koma_h3.audio_acting.voxcpm2_plan import (
    SUPPORTED_CHINESE_DIALECTS,
    build_voxcpm2_design_then_lock_plan,
    extract_dialect_hint_from_wish,
    format_voxcpm2_controllable_lock_text,
    format_voxcpm2_voice_design_text,
)

__all__ = [
    "ACESTEP15_DEFAULT_CKPT",
    "ACESTEP15_EMPTY_LATENT_NODE",
    "ACESTEP15_TEXT_ENCODE_NODE",
    "ACOUSTIC_PRESETS",
    "ACTING_BUCKET_PROFILES",
    "ActingBucket",
    "ActingRouteDecision",
    "AuditionScore",
    "AutonomousAudioDesigner",
    "CastAuditionReport",
    "DEFAULT_ACOUSTIC_PRESET",
    "FROZEN_BACKGROUND_BEDS",
    "FourBedStemManifest",
    "H3_BOUNDARY_SAMPLE_RATE_HZ",
    "MASTER_SAMPLE_RATE_HZ",
    "ProsodyAuditResult",
    "SPEAKER_COSINE_ADVISORY_ONLY",
    "SUPPORTED_CHINESE_DIALECTS",
    "VoiceCastSpec",
    "VoiceTakeVariant",
    "apply_acoustic_preset_to_array",
    "apply_layered_ma_pocket",
    "apply_ma_silence_pockets",
    "apply_vacuum_blast_transition",
    "assert_audio_stream_present",
    "audit_dramatic_arc_contrast",
    "audit_pcm_array",
    "audit_speech_intelligibility",
    "audit_wav_bytes",
    "audit_wav_file",
    "blend_native_h3_foley_stem",
    "build_acestep15_bgm_workflow",
    "build_casting_variants",
    "build_four_bed_manifest",
    "build_high_contrast_line_prompts",
    "build_human_scratch_vc_plan",
    "build_prosody_regression_matrix",
    "build_voxcpm2_design_then_lock_plan",
    "check_ending_form_parity",
    "check_spoken_syllable_budget",
    "classify_emotion_bucket",
    "compile_per_line_acting_directive",
    "compute_adaptive_silence_threshold",
    "emotion_bucket_arousal",
    "emotion_to_prosody_targets",
    "extract_clean_ambience_bed",
    "extract_dialect_hint_from_wish",
    "format_voxcpm2_controllable_lock_text",
    "format_voxcpm2_voice_design_text",
    "mix_anime_adr_stems",
    "mix_scene_audio_array",
    "mix_scene_audio_wav",
    "pad_vocal_to_shot_timeline",
    "rank_ssr_audition_pool",
    "remux_video_with_adr_stems",
    "remux_video_with_scene_audio",
    "resample_to_h3_boundary",
    "resample_to_master_rate",
    "resolve_emotion_spec",
    "rewrite_line_for_spoken_delivery",
    "route_acting_audio",
    "run_prosody_regression_matrix",
    "sanitize_non_dialogue_audio_block",
    "sanitize_positive_voice_prompt",
    "score_cross_line_naturalness",
    "score_ssr_audition_take",
    "score_voice_take_against_anime_gt",
    "select_arc_contrast_winning_takes",
    "smooth_emotion_arc",
    "synthesize_adaptive_scene_beds",
    "synthesize_scene_acoustic_preset",
    "tag_sound_source_prior",
    "trim_leading_breath_artifact",
    "validate_contact_only_foley",
    "verify_frozen_stem_immutability",
]
