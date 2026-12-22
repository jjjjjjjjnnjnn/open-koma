"""3-mode scene-coupled acting audio router for MiniMax-H3 pipelines.

Modes:
- mode1_h3_native: joint AV generation using native <d>...</d> tags and breath cues.
- mode2_expressive_tts_addguide: CosyVoice3 or IndexTTS-2 synthesis injected via AddGuide.
- mode3_seedvc_prosody_addguide: Seed-VC prosody-preserving voice conversion via AddGuide.

Zero torch imports; pure deterministic CPU routing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

HIGH_COMPLEXITY_EMOTIONS = frozenset({
    "grief",
    "sobbing",
    "crying",
    "burst_laugh",
    "manic",
    "angry_shout",
    "breakdown",
    "overlapping_interrupt",
    "extreme_whisper_tremble",
})

NUANCED_EMOTIONS = frozenset({
    "restrained_tension",
    "whisper",
    "sarcastic",
    "cold_irony",
    "vulnerable",
    "hesitant",
    "urgent",
    "trembling",
    "soft_plea",
    "suppressed_anger",
})

REPAIR_TO_MODE3_CODES = frozenset({
    "audio_flat_or_lip_drift",
    "audio_flat_monotone",
    "truncated_vo",
    "silent_mouth_twitch",
    "lip_sync_drift",
    "prosody_template_detected",
})

FORBIDDEN_BIOMETRIC_ANCHOR_TAGS = frozenset({
    "personal",
    "biometric",
    "cloned_real_person",
    "human_unconsented",
    "private_voice",
    "unauthorized",
})

_EMOTION_PROSODY_TARGETS: dict[str, dict[str, float]] = {
    "neutral": {"min_f0_pitch_iqr_st": 1.6, "min_pause_ratio": 0.08, "max_pause_ratio": 0.42, "target_rms_dbfs": -18.0},
    "calm": {"min_f0_pitch_iqr_st": 1.4, "min_pause_ratio": 0.12, "max_pause_ratio": 0.48, "target_rms_dbfs": -19.0},
    "restrained_tension": {"min_f0_pitch_iqr_st": 1.8, "min_pause_ratio": 0.16, "max_pause_ratio": 0.52, "target_rms_dbfs": -20.0},
    "whisper": {"min_f0_pitch_iqr_st": 1.2, "min_pause_ratio": 0.18, "max_pause_ratio": 0.55, "target_rms_dbfs": -24.0},
    "sarcastic": {"min_f0_pitch_iqr_st": 2.4, "min_pause_ratio": 0.12, "max_pause_ratio": 0.45, "target_rms_dbfs": -18.0},
    "urgent": {"min_f0_pitch_iqr_st": 2.8, "min_pause_ratio": 0.06, "max_pause_ratio": 0.30, "target_rms_dbfs": -15.5},
    "grief": {"min_f0_pitch_iqr_st": 2.6, "min_pause_ratio": 0.20, "max_pause_ratio": 0.58, "target_rms_dbfs": -20.5},
    "angry_shout": {"min_f0_pitch_iqr_st": 3.5, "min_pause_ratio": 0.05, "max_pause_ratio": 0.28, "target_rms_dbfs": -13.0},
    "burst_laugh": {"min_f0_pitch_iqr_st": 3.2, "min_pause_ratio": 0.08, "max_pause_ratio": 0.35, "target_rms_dbfs": -15.0},
}


@dataclass(frozen=True)
class VoiceCastSpec:
    """Official Comfy-Org MiniMax-H3 Actor-Casting voice & age-register specification."""

    name: str
    speaker_label: str = "S1"
    age_years: int = 17
    archetype: str = "restrained cool high-school boy"
    pitch_register: str = "light cool tenor"
    timbre_texture: str = "slightly airy with quiet natural breath"
    cadence_subtext: str = "unhurried understated, soft throwaway ending"
    spatial_distance: str = "beside viewer under shared umbrella at arm's reach"
    language_tag: str = "Mandarin"
    use_audio_ref: bool = False
    expected_f0_band_hz: tuple[float, float] = (120.0, 210.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "speaker_label": self.speaker_label,
            "age_years": self.age_years,
            "archetype": self.archetype,
            "pitch_register": self.pitch_register,
            "timbre_texture": self.timbre_texture,
            "cadence_subtext": self.cadence_subtext,
            "spatial_distance": self.spatial_distance,
            "language_tag": self.language_tag,
            "use_audio_ref": self.use_audio_ref,
            "expected_f0_band_hz": [round(self.expected_f0_band_hz[0], 1), round(self.expected_f0_band_hz[1], 1)],
        }


@dataclass(frozen=True)
class ActingRouteDecision:
    """Structured routing directive binding a dialogue line to its synthesis/guide mode."""

    mode: str  # mode1_h3_native | mode1_h3_native_text_cast | mode2_expressive_tts_addguide | mode3_seedvc_prosody_addguide
    engine: str  # h3_native | h3_native_text_cast | CosyVoice3 | IndexTTS-2 | Seed-VC
    add_guide_enabled: bool
    speaker_id: str
    emotion: str
    acting_complexity: float
    prompt_tags: tuple[str, ...]
    guide_directives: dict[str, Any] = field(default_factory=dict)
    prosody_targets: dict[str, float] = field(default_factory=dict)
    fallback_chain: tuple[str, ...] = ()
    rationale: str = ""
    use_audio_ref: bool = True
    audio_ref_guard_reason: str = ""
    acting_cue_emopilot: str = ""
    voice_binding_token: str = ""
    jl_cut_schedule: dict[str, int] = field(default_factory=lambda: {"prelap_ms": 0, "overhang_ms": 0})

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "engine": self.engine,
            "add_guide_enabled": self.add_guide_enabled,
            "speaker_id": self.speaker_id,
            "emotion": self.emotion,
            "acting_complexity": round(self.acting_complexity, 3),
            "prompt_tags": list(self.prompt_tags),
            "guide_directives": dict(self.guide_directives),
            "prosody_targets": {k: round(float(v), 3) for k, v in self.prosody_targets.items()},
            "fallback_chain": list(self.fallback_chain),
            "rationale": self.rationale,
            "use_audio_ref": self.use_audio_ref,
            "audio_ref_guard_reason": self.audio_ref_guard_reason,
            "acting_cue_emopilot": self.acting_cue_emopilot,
            "voice_binding_token": self.voice_binding_token,
            "jl_cut_schedule": {
                "prelap_ms": int(self.jl_cut_schedule.get("prelap_ms", 0)),
                "overhang_ms": int(self.jl_cut_schedule.get("overhang_ms", 0)),
            },
        }


def _extract_defect_codes(critic_feedback: Sequence[str] | Mapping[str, Any] | None) -> set[str]:
    codes: set[str] = set()
    if critic_feedback is None:
        return codes
    if isinstance(critic_feedback, Mapping):
        for k in ("defect_codes", "defects", "codes"):
            val = critic_feedback.get(k)
            if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                for item in val:
                    if isinstance(item, Mapping):
                        c = item.get("code") or item.get("defect_code")
                        if c:
                            codes.add(str(c).strip().lower())
                    else:
                        codes.add(str(item).strip().lower())
        single = critic_feedback.get("code") or critic_feedback.get("defect_code")
        if single:
            codes.add(str(single).strip().lower())
    else:
        for item in critic_feedback:
            codes.add(str(item).strip().lower())
    return codes


def _build_prompt_tags(emotion: str, mode: str, duration_s: float) -> tuple[str, ...]:
    tags: list[str] = ["<d>", "</d>"]
    if duration_s >= 4.0:
        tags.append("natural_breath_pause")
    if emotion in ("whisper", "restrained_tension", "extreme_whisper_tremble"):
        tags.append("close_mic_breath")
    elif emotion in ("sarcastic", "cold_irony"):
        tags.append("micro_hesitation_before_punch")
    elif emotion in ("urgent", "angry_shout"):
        tags.append("crisp_plosive_attack")
    elif emotion in ("grief", "sobbing", "crying"):
        tags.append("unstable_inhale_break")
    if mode != "mode1_h3_native":
        tags.append("add_guide_locked_lip_timing")
    return tuple(tags)


def _check_stiff_tts_ref_guard(
    *,
    voice_cast: VoiceCastSpec | None,
    ref_audio_audit: Mapping[str, Any] | None,
    ref_is_stiff_tts: bool,
) -> tuple[bool, str]:
    """Return (reject_audio_ref, reason) when a TTS reference poisons age/acting timbre."""
    if ref_is_stiff_tts:
        return True, "ref_marked_stiff_tts"
    if voice_cast is not None and not voice_cast.use_audio_ref:
        return True, "voice_cast_prefers_native_text_cast"
    if isinstance(ref_audio_audit, Mapping):
        if bool(ref_audio_audit.get("is_stiff_tts_ref", False)):
            return True, "audit_marked_stiff_tts"
        d_codes = {str(c).strip().lower() for c in (ref_audio_audit.get("defect_codes") or ())}
        if "prosody_template_detected" in d_codes or "voice_age_register_mismatch" in d_codes:
            return True, f"audit_defects:{sorted(d_codes & {'prosody_template_detected', 'voice_age_register_mismatch'})}"
        if float(ref_audio_audit.get("tts_cadence_risk", 0.0)) > 0.72:
            return True, f"high_tts_cadence_risk:{float(ref_audio_audit['tts_cadence_risk']):.2f}"
        f0_med = ref_audio_audit.get("f0_median_hz")
        if f0_med is not None and float(f0_med) > 0.0:
            band = voice_cast.expected_f0_band_hz if voice_cast is not None else (120.0, 210.0)
            f0_val = float(f0_med)
            if f0_val < band[0] or f0_val > band[1]:
                return True, f"f0_out_of_band:{f0_val:.1f}Hz_not_in_{band[0]:.0f}-{band[1]:.0f}Hz"
    return False, ""


_EMOPILOT_BASE_CUES: dict[str, str] = {
    "neutral": "conversational mid-energy delivery with relaxed breath spacing and grounded end-of-phrase drop",
    "calm": "steady unhurried cadence, soft exhale before key nouns, understated throwaway ending",
    "restrained_tension": "controlled low-volume phrasing with tight inhale pauses and held consonants beneath calm surface",
    "whisper": "close-mic breathy undertone, quiet fragile pacing with deliberate trailing silence between clauses",
    "sarcastic": "dry measured tempo with slight pitch lift before the punchline and clipped deadpan landing",
    "cold_irony": "flat cool restraint softening briefly on the pivot word before dropping into quiet certainty",
    "urgent": "brisk forward-leaning cadence, crisp plosive attacks and clipped recovery breaths",
    "grief": "fragile unsteady pitch contour, shallow breath catch mid-clause and downward fading cadence",
    "angry_shout": "sharp compressed onset with forceful projection and abrupt breathless stop",
    "burst_laugh": "warm rising breath pulse breaking naturally into loose irregular rhythm",
}


def _synthesize_emopilot_cue(emotion: str, complexity: float, duration_s: float) -> str:
    """Build continuous natural-language acting cues (EmoPilot pattern, no flat discrete tags)."""
    base = _EMOPILOT_BASE_CUES.get(emotion, _EMOPILOT_BASE_CUES["neutral"])
    if complexity >= 0.75:
        intensity = "marked micro-inflection shifts and audible breath tension across phrase turns"
    elif complexity >= 0.45:
        intensity = "subtle dynamic swell on the pivot clause with natural micro-hesitation"
    else:
        intensity = "light organic inflection avoiding announcer monotony"
    pace_note = "leaving unhurried silence tails" if duration_s >= 5.0 else "keeping compact beat economy"
    return f"{base}; {intensity}, {pace_note}"


def route_acting_audio(
    line_text: str,
    *,
    speaker_id: str = "akira_demo",
    emotion: str = "calm",
    acting_complexity: float = 0.35,
    voice_ref_wav: str = "",
    voice_pref: str = "auto",
    critic_feedback: Sequence[str] | Mapping[str, Any] | None = None,
    duration_s: float = 6.0,
    voice_cast: VoiceCastSpec | None = None,
    ref_audio_audit: Mapping[str, Any] | None = None,
    ref_is_stiff_tts: bool = False,
    require_synthetic_or_cc0_anchor: bool = True,
    voice_clone_is_biometric: bool = False,
    voice_anchor_license: str = "synthetic_cc0",
    acting_cue: str = "",
    voice_binding_token: str = "",
    jl_cut_schedule: Mapping[str, int] | None = None,
) -> ActingRouteDecision:
    """Route one dialogue beat across H3 native AV, native Text-Cast, Expressive TTS + AddGuide, or Seed-VC + AddGuide."""
    anchor_lic_norm = str(voice_anchor_license or "synthetic_cc0").strip().lower()
    if require_synthetic_or_cc0_anchor and (
        bool(voice_clone_is_biometric) or anchor_lic_norm in FORBIDDEN_BIOMETRIC_ANCHOR_TAGS
    ):
        raise ValueError(
            "Personal or biometric voice cloning rejected under require_synthetic_or_cc0_anchor=True "
            f"(voice_clone_is_biometric={voice_clone_is_biometric}, voice_anchor_license={voice_anchor_license!r})"
        )

    text = str(line_text or "").strip()
    emo = str(emotion or "calm").strip().lower()
    pref = str(voice_pref or "auto").strip().lower()
    complexity = max(0.0, min(1.0, float(acting_complexity)))
    defects = _extract_defect_codes(critic_feedback)
    line_len = len(text)
    has_punct_beats = sum(text.count(ch) for ch in ("。", "，", "？", "！", "…"))

    # Slight automatic bump for longer multi-beat Mandarin acting lines.
    effective_complexity = min(1.0, complexity + (0.12 if line_len >= 18 else 0.0) + (0.08 if has_punct_beats >= 2 else 0.0))

    reject_ref, guard_reason = _check_stiff_tts_ref_guard(
        voice_cast=voice_cast,
        ref_audio_audit=ref_audio_audit,
        ref_is_stiff_tts=ref_is_stiff_tts,
    )
    eff_use_audio_ref = not reject_ref
    eff_ref_wav = "" if reject_ref else voice_ref_wav

    mode: str
    engine: str
    rationale: str
    fallbacks: tuple[str, ...]

    # Explicit user overrides take top priority.
    if pref in ("mode3", "seedvc", "seed-vc", "prosody_vc", "mode3_seedvc_prosody_addguide"):
        mode = "mode3_seedvc_prosody_addguide"
        engine = "Seed-VC"
        rationale = f"Explicit voice_pref='{pref}' selected prosody-preserving Seed-VC + AddGuide."
        fallbacks = ("mode2_expressive_tts_addguide:CosyVoice3", "mode1_h3_native_text_cast")
    elif pref in ("indextts", "indextts2", "index-tts-2", "indextts-2"):
        mode = "mode2_expressive_tts_addguide"
        engine = "IndexTTS-2"
        rationale = f"Explicit voice_pref='{pref}' selected IndexTTS-2 expressive synthesis + AddGuide."
        fallbacks = ("mode2_expressive_tts_addguide:CosyVoice3", "mode1_h3_native_text_cast")
    elif pref in ("gpt_sovits", "gpt-sovits", "gptsovits", "mode2_gpt_sovits_addguide"):
        mode = "mode2_gpt_sovits_addguide"
        engine = "GPT-SoVITS"
        rationale = f"Explicit voice_pref='{pref}' selected GPT-SoVITS (synthetic/CC0 anchor guarded) + AddGuide."
        fallbacks = ("mode2_expressive_tts_addguide:CosyVoice3", "mode1_h3_native_text_cast")
    elif pref in ("chatterbox", "chatterbox_tts", "mode2_chatterbox_addguide"):
        mode = "mode2_chatterbox_addguide"
        engine = "Chatterbox"
        rationale = f"Explicit voice_pref='{pref}' selected Chatterbox (synthetic/CC0 anchor guarded) + AddGuide."
        fallbacks = ("mode2_expressive_tts_addguide:CosyVoice3", "mode1_h3_native_text_cast")
    elif pref in ("cosyvoice3", "cosyvoice", "mode2", "expressive_tts", "mode2_expressive_tts_addguide"):
        mode = "mode2_expressive_tts_addguide"
        engine = "CosyVoice3"
        rationale = f"Explicit voice_pref='{pref}' selected CosyVoice3 expressive synthesis + AddGuide."
        fallbacks = ("mode2_expressive_tts_addguide:IndexTTS-2", "mode1_h3_native_text_cast")
    elif pref in ("text_cast", "h3_text_cast", "mode1_h3_native_text_cast"):
        mode = "mode1_h3_native_text_cast"
        engine = "h3_native_text_cast"
        eff_use_audio_ref = False
        eff_ref_wav = ""
        rationale = f"Explicit voice_pref='{pref}' selected zero-<Audio 1> MiniMax-H3 native Text-Cast."
        fallbacks = ("mode2_expressive_tts_addguide:CosyVoice3",)
    elif pref in ("mode1", "h3_native", "native", "mode1_h3_native"):
        mode = "mode1_h3_native_text_cast" if reject_ref else "mode1_h3_native"
        engine = "h3_native_text_cast" if reject_ref else "h3_native"
        rationale = f"Explicit voice_pref='{pref}' selected MiniMax-H3 native joint AV" + (f" (guarded: {guard_reason})." if reject_ref else ".")
        fallbacks = ("mode2_expressive_tts_addguide:CosyVoice3",)
    elif defects & REPAIR_TO_MODE3_CODES:
        matched = sorted(defects & REPAIR_TO_MODE3_CODES)
        mode = "mode3_seedvc_prosody_addguide"
        engine = "Seed-VC"
        rationale = f"Critic feedback {matched} escalated audio to Mode 3 Seed-VC prosody + AddGuide."
        fallbacks = ("mode2_expressive_tts_addguide:IndexTTS-2", "mode2_expressive_tts_addguide:CosyVoice3")
    elif reject_ref:
        mode = "mode1_h3_native_text_cast"
        engine = "h3_native_text_cast"
        rationale = f"Anti-stiff-TTS-ref guard ({guard_reason}) bypassed <Audio 1> and routed to native Text-Cast."
        fallbacks = ("mode2_expressive_tts_addguide:CosyVoice3", "mode3_seedvc_prosody_addguide:Seed-VC")
    elif emo in HIGH_COMPLEXITY_EMOTIONS or effective_complexity >= 0.78:
        mode = "mode3_seedvc_prosody_addguide"
        engine = "Seed-VC"
        rationale = f"High acting complexity ({effective_complexity:.2f}) / emotion '{emo}' requires guide prosody transfer."
        fallbacks = ("mode2_expressive_tts_addguide:IndexTTS-2", "mode2_expressive_tts_addguide:CosyVoice3")
    elif emo in NUANCED_EMOTIONS or effective_complexity >= 0.42 or line_len >= 14:
        mode = "mode2_expressive_tts_addguide"
        # Use IndexTTS-2 for whispered/duration-sensitive emotional nuance, CosyVoice3 for natural Mandarin cadence.
        if emo in ("whisper", "grief", "vulnerable", "hesitant", "suppressed_anger", "trembling"):
            engine = "IndexTTS-2"
            fallbacks = ("mode2_expressive_tts_addguide:CosyVoice3", "mode3_seedvc_prosody_addguide:Seed-VC")
        else:
            engine = "CosyVoice3"
            fallbacks = ("mode2_expressive_tts_addguide:IndexTTS-2", "mode3_seedvc_prosody_addguide:Seed-VC")
        rationale = f"Nuanced Mandarin acting (emotion='{emo}', complexity={effective_complexity:.2f}, chars={line_len}) routed to {engine} + AddGuide."
    else:
        mode = "mode1_h3_native"
        engine = "h3_native"
        rationale = f"Simple short beat (emotion='{emo}', complexity={effective_complexity:.2f}, chars={line_len}) fits MiniMax-H3 native AV."
        fallbacks = ("mode2_expressive_tts_addguide:CosyVoice3", "mode3_seedvc_prosody_addguide:Seed-VC")

    add_guide = mode in (
        "mode2_expressive_tts_addguide",
        "mode2_gpt_sovits_addguide",
        "mode2_chatterbox_addguide",
        "mode3_seedvc_prosody_addguide",
    )
    prosody_targets = dict(_EMOTION_PROSODY_TARGETS.get(emo, _EMOTION_PROSODY_TARGETS["neutral"]))
    prosody_targets["max_clip_ratio"] = 0.005
    prosody_targets["max_lip_lag_ms"] = 40.0

    guide_directives: dict[str, Any] = {
        "node_name": "MiniMaxH3AddGuide" if add_guide else "MiniMaxH3ReferenceToVideo",
        "target_sample_rate_hz": 32000,
        "voice_ref_wav": eff_ref_wav,
        "use_audio_ref": eff_use_audio_ref,
        "require_synthetic_or_cc0_anchor": bool(require_synthetic_or_cc0_anchor),
        "voice_anchor_license": anchor_lic_norm,
        "preserve_diegetic_ambience": True,
        "mouth_sync_lock": add_guide,
        "duration_s": round(max(1.0, float(duration_s)), 3),
    }
    if reject_ref:
        guide_directives["audio_ref_rejected_reason"] = guard_reason
    if voice_cast is not None:
        guide_directives["voice_cast"] = voice_cast.to_dict()
    if engine == "CosyVoice3":
        guide_directives.update({
            "tts_backend": "CosyVoice3",
            "instruct_hint": f"Natural Mandarin {emo}, non-announcer breath timing, avoid flat cadence.",
            "speaking_rate": 0.94 if emo in ("whisper", "calm", "restrained_tension") else 1.0,
        })
    elif engine == "GPT-SoVITS":
        guide_directives.update({
            "tts_backend": "GPT-SoVITS",
            "anchor_policy": "synthetic_or_cc0_only",
            "emotion_mode": emo,
            "speaking_rate": 0.95 if emo in ("whisper", "calm", "restrained_tension") else 1.0,
        })
    elif engine == "Chatterbox":
        guide_directives.update({
            "tts_backend": "Chatterbox",
            "anchor_policy": "synthetic_or_cc0_only",
            "exaggeration": 0.35 if emo in ("whisper", "calm", "restrained_tension") else 0.60,
            "emotion_mode": emo,
        })
    elif engine == "IndexTTS-2":
        guide_directives.update({
            "tts_backend": "IndexTTS-2",
            "emotion_mode": emo,
            "duration_control_enabled": True,
            "emotion_alpha": 0.72 if emo in ("whisper", "restrained_tension") else 0.85,
        })
    elif engine == "Seed-VC":
        guide_directives.update({
            "vc_backend": "Seed-VC",
            "source_prosody_slot": "human_or_expressive_guide_wav",
            "preserve_f0_contour": True,
            "auto_f0_adjust": False,
            "diffusion_steps": 25,
        })
    elif engine == "h3_native_text_cast":
        lang_tag = voice_cast.language_tag if voice_cast is not None else "Mandarin"
        guide_directives.update({
            "tts_backend": "native_text_cast_no_audio_ref",
            "inline_tag": f"<d>[{lang_tag}] {text}</d>",
        })
    else:
        guide_directives.update({
            "tts_backend": "native_joint_av",
            "inline_tag": f"<d>[{speaker_id}] {text}</d>",
        })

    resolved_cue = str(acting_cue or "").strip() or _synthesize_emopilot_cue(
        emo, effective_complexity, float(duration_s)
    )
    guide_directives["acting_cue_emopilot"] = resolved_cue
    norm_jl = {
        "prelap_ms": max(0, int((jl_cut_schedule or {}).get("prelap_ms", 0))),
        "overhang_ms": max(0, int((jl_cut_schedule or {}).get("overhang_ms", 0))),
    }
    binding_tok = str(voice_binding_token or "").strip()
    if binding_tok:
        guide_directives["voice_binding_token"] = binding_tok
    guide_directives["jl_cut_schedule"] = dict(norm_jl)

    return ActingRouteDecision(
        mode=mode,
        engine=engine,
        add_guide_enabled=add_guide,
        speaker_id=speaker_id,
        emotion=emo,
        acting_complexity=effective_complexity,
        prompt_tags=_build_prompt_tags(emo, mode, duration_s),
        guide_directives=guide_directives,
        prosody_targets=prosody_targets,
        fallback_chain=fallbacks,
        rationale=rationale,
        use_audio_ref=eff_use_audio_ref,
        audio_ref_guard_reason=guard_reason,
        acting_cue_emopilot=resolved_cue,
        voice_binding_token=binding_tok,
        jl_cut_schedule=norm_jl,
    )
