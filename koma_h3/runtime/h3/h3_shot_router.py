# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 per-shot motion & lip-sync routing contract (pure stdlib).

Routes `talking_closeup`, `dynamic_action_insert`, and `silent_reaction` shots
to non-overlapping audio conditioning modes and configurable sampling profiles.
Zero top-level heavy imports. MiniMax-H3 weights remain opt-in only under the
MiniMax-H3 Community License (excluded territories: EU, UK, KR, US).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from typing import Any

from koma_h3.runtime.h3.h3_loaders import resolve_h3_turbo_profile
from koma_h3.runtime.h3.h3_prompt import (
    H3_FPS, align_h3_frames, compile_h3_ref2va_prompt, sanitize_soundscape_no_speech, to_affirmative_prompt,
)

VALID_SHOT_KINDS: tuple[str, ...] = ("talking_closeup", "dynamic_action_insert", "silent_reaction")
VALID_AUDIO_BIND_MODES: tuple[str, ...] = ("guide_only", "ref_only", "both", "none")
SAFE_LOW_STEP_SAMPLERS: tuple[tuple[str, str], ...] = (("euler", "simple"), ("euler", "beta"), ("er_sde", "beta"))
UNSAFE_LOW_STEP_SAMPLERS: frozenset[tuple[str, str]] = frozenset({("res_multistep", "beta"), ("dpmpp_2m_sde", "karras")})
DEFAULT_ANIME_ACTION_LORA = "Anime-Motion-LoRA-1400.safetensors"
DEFAULT_SILENT_SOUNDSCAPE = "Quiet ambient room tone only, calm still interior ambience."
DEFAULT_ACTION_MOTION_VERBS = "swift kinetic weight shift, crisp follow-through, sweeping hair and sleeve arc, dynamic camera push-in"


@dataclass(frozen=True)
class H3ShotRoute:
    """Resolved MiniMax-H3 routing decision for a single shot."""

    shot_kind: str
    backend_model_route: str
    workflow_kind: str
    has_dialogue: bool
    frame_count: int
    duration_s: float
    steps: int
    shift_video: float
    shift_audio: float
    scheduler: str
    sampler_name: str
    use_turbo: bool
    audio_bind_mode: str
    deduplicate_audio_guide: bool
    use_frame0_image_guide: bool
    use_audio_guide_lock: bool
    extra_loras: tuple[tuple[str, float], ...]
    compiled_prompt: str
    overall_soundscape: str
    mute_native_audio: bool = False
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "shot_kind": self.shot_kind, "backend_model_route": self.backend_model_route,
            "workflow_kind": self.workflow_kind, "has_dialogue": self.has_dialogue,
            "frame_count": self.frame_count, "duration_s": round(self.duration_s, 4),
            "steps": self.steps, "shift_video": round(float(self.shift_video), 3),
            "shift_audio": round(float(self.shift_audio), 3), "scheduler": self.scheduler,
            "sampler_name": self.sampler_name, "use_turbo": self.use_turbo,
            "audio_bind_mode": self.audio_bind_mode, "deduplicate_audio_guide": self.deduplicate_audio_guide,
            "use_frame0_image_guide": self.use_frame0_image_guide, "use_audio_guide_lock": self.use_audio_guide_lock,
            "extra_loras": [[name, round(float(s), 4)] for name, s in self.extra_loras],
            "compiled_prompt": self.compiled_prompt, "overall_soundscape": self.overall_soundscape,
            "mute_native_audio": bool(self.mute_native_audio),
            "notes": list(self.notes),
        }
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


def _normalize_shot_kind(shot_kind: str, has_dialogue: bool) -> str:
    raw = str(shot_kind or "").strip().lower()
    if raw in VALID_SHOT_KINDS:
        return raw
    if raw in ("talking", "dialogue", "closeup", "speaking", "lip_sync"):
        return "talking_closeup"
    if raw in ("action", "insert", "kinetic", "dynamic", "hook"):
        return "dynamic_action_insert"
    if raw in ("reaction", "silent", "listening", "ma", "pause"):
        return "silent_reaction"
    return "talking_closeup" if has_dialogue else "silent_reaction"


def route_h3_shot_profile(
    shot_kind: str, has_dialogue: bool = False, speech_duration_s: float = 0.0, *,
    subject_definitions: list[str] | str = "Character A (<Image 1>): hand-drawn 2D cel anime lead.",
    character_anchor: str = "",
    subject_definition: str = "",
    summary: str = "",
    retention_analysis: list[str] | str = "Preserve character face, hairpins, outfit, and 2D cel linework.",
    detailed_description: list[str] | str = "",
    overall_soundscape: str = DEFAULT_SILENT_SOUNDSCAPE,
    non_diegetic_music: str = "None; pure diegetic ambience.",
    dialogue_lines: list[dict[str, Any]] | None = None,
    shift_video: float = 6.0, shift_audio: float = 4.0, steps: int = 10,
    scheduler: str | None = None, sampler_name: str = "euler", use_turbo: bool | None = None,
    audio_bind_mode: str = "guide_only", use_frame0_image_guide: bool | None = None,
    action_backend: str = "singularity_v3", anime_motion_lora: str | None = DEFAULT_ANIME_ACTION_LORA,
    anime_motion_lora_strength: float = 0.75, min_frames: int = 56,
    speech_tail_pad_s: float = 0.30, target_duration_s: float = 2.0, use_cutoff_marker: bool = False,
    affirmative_only: bool = True,
) -> H3ShotRoute:
    """Route a single shot to its optimal MiniMax-H3 workflow & conditioning contract.

    Forbids duplicating the same WAV into both `ref_audios` and `AddGuide(audio)` for
    `talking_closeup`. Rejects known unstable low-step sampler/scheduler pairs (`<=14`
    steps: `res_multistep/beta`, `dpmpp_2m_sde/karras`). Keeps `<|cutoff|>` opt-in.
    """
    kind = _normalize_shot_kind(shot_kind, bool(has_dialogue))
    speech_s = max(0.0, float(speech_duration_s or 0.0))
    if not math.isfinite(speech_s):
        raise ValueError(f"speech_duration_s must be finite, got {speech_duration_s!r}")
    sv, sa = float(shift_video), float(shift_audio)
    if not (math.isfinite(sv) and sv > 0.0 and math.isfinite(sa) and sa > 0.0):
        raise ValueError(f"sigma shifts must be finite and > 0, got ({shift_video!r}, {shift_audio!r})")
    st = int(steps)
    if isinstance(steps, bool) or st < 1:
        raise ValueError(f"steps must be an int >= 1, got {steps!r}")
    eff_sched = str(scheduler) if scheduler is not None else ("beta" if kind == "dynamic_action_insert" else "simple")
    eff_f0_guide = bool(kind == "talking_closeup") if use_frame0_image_guide is None else bool(use_frame0_image_guide)
    pair = (str(sampler_name or "").strip().lower(), eff_sched.strip().lower())
    if st <= 14 and pair in UNSAFE_LOW_STEP_SAMPLERS:
        raise ValueError(f"Unsafe low-step sampler/scheduler pair {pair!r} at steps={st}; use one of {SAFE_LOW_STEP_SAMPLERS}")

    eff_turbo = bool(resolve_h3_turbo_profile(st)["use_turbo"]) if use_turbo is None else bool(use_turbo)
    det_body = detailed_description if isinstance(detailed_description, str) else "\n".join(str(x) for x in detailed_description)
    eff_subj: list[str] | str = subject_definitions
    if str(subject_definition or "").strip():
        eff_subj = str(subject_definition).strip()
    elif str(character_anchor or "").strip():
        anchor_s = str(character_anchor).strip()
        eff_subj = anchor_s if "<Image" in anchor_s or "<Picture" in anchor_s else f"{anchor_s} (<Image 1>)."

    if kind == "talking_closeup":
        bind_mode = str(audio_bind_mode or "guide_only").strip().lower()
        if bind_mode not in ("guide_only", "ref_only"):
            raise ValueError(f"talking_closeup forbids duplicating audio across ref_audios and AddGuide; expected 'guide_only' or 'ref_only', got {audio_bind_mode!r}")
        frames = align_h3_frames(max(int(min_frames), round((speech_s + max(0.0, float(speech_tail_pad_s))) * float(H3_FPS))))
        if not det_body.strip():
            det_body = "Natural talking closeup with eye-lead micro-shift, expressive lip articulation, blink-bridge transition, and subtle shoulder breath."
        prompt_out = compile_h3_ref2va_prompt(
            subject_definitions=eff_subj,
            summary=summary or "Expressive 2D cel anime talking close-up with natural lip-sync.",
            retention_analysis=retention_analysis, detailed_description=det_body,
            overall_soundscape=overall_soundscape, non_diegetic_music=non_diegetic_music,
            dialogue_lines=dialogue_lines, use_cutoff_marker=bool(use_cutoff_marker),
            enforce_no_speech_in_soundscape=True, affirmative_only=bool(affirmative_only), auto_language=True,
        )
        notes = (f"single_source_audio_bind={bind_mode}", "m1_winner=A2") + (("frame0_image_guide_locked",) if eff_f0_guide else ("frame0_image_guide_unlocked",))
        return H3ShotRoute(
            shot_kind=kind, backend_model_route="base_ref2va_dit", workflow_kind="ref2va",
            has_dialogue=True, frame_count=frames, duration_s=frames / float(H3_FPS),
            steps=st, shift_video=sv, shift_audio=sa, scheduler=eff_sched, sampler_name=str(sampler_name),
            use_turbo=eff_turbo, audio_bind_mode=bind_mode, deduplicate_audio_guide=True,
            use_frame0_image_guide=eff_f0_guide, use_audio_guide_lock=(bind_mode == "guide_only"),
            extra_loras=(), compiled_prompt=prompt_out, overall_soundscape=sanitize_soundscape_no_speech(overall_soundscape),
            mute_native_audio=False, notes=notes,
        )

    if kind == "dynamic_action_insert":
        route_name = str(action_backend or "singularity_v3").strip().lower()
        if route_name not in ("singularity_v3", "fl2va"):
            raise ValueError(f"action_backend must be 'singularity_v3' or 'fl2va', got {action_backend!r}")
        frames = align_h3_frames(max(5, round(max(0.5, float(target_duration_s)) * float(H3_FPS))))
        lora_name = str(anime_motion_lora or "").strip()
        loras = ((lora_name, round(float(anime_motion_lora_strength), 4)),) if (lora_name and float(anime_motion_lora_strength) > 0.0) else ()
        det_aff = to_affirmative_prompt(det_body)
        if not any(tok in det_aff.lower() for tok in ("kinetic", "swift", "push-in", "whip", "burst", "slam", "sweep", "dash")):
            det_aff = f"{DEFAULT_ACTION_MOTION_VERBS}; {det_aff}" if det_aff else DEFAULT_ACTION_MOTION_VERBS
        clean_snd = sanitize_soundscape_no_speech(overall_soundscape)
        prompt_out = compile_h3_ref2va_prompt(
            subject_definitions=eff_subj,
            summary=summary or "High-motion 2D cel anime action insert with crisp contact inertia.",
            retention_analysis=retention_analysis, detailed_description=det_aff,
            overall_soundscape=clean_snd, non_diegetic_music=non_diegetic_music,
            dialogue_lines=None, use_cutoff_marker=bool(use_cutoff_marker),
            enforce_no_speech_in_soundscape=True, affirmative_only=True, auto_language=True,
        )
        return H3ShotRoute(
            shot_kind=kind, backend_model_route=route_name, workflow_kind="fl2va",
            has_dialogue=False, frame_count=frames, duration_s=frames / float(H3_FPS),
            steps=st, shift_video=sv, shift_audio=sa, scheduler=eff_sched, sampler_name=str(sampler_name),
            use_turbo=eff_turbo, audio_bind_mode="none", deduplicate_audio_guide=True,
            use_frame0_image_guide=False, use_audio_guide_lock=False, extra_loras=loras,
            compiled_prompt=prompt_out, overall_soundscape=clean_snd,
            mute_native_audio=False, notes=("audio_guide_lock_disabled", "m1_winner=A3"),
        )

    frames = align_h3_frames(max(5, round(max(0.5, float(target_duration_s)) * float(H3_FPS))))
    raw_silent_snd = str(overall_soundscape or "").strip()
    if not raw_silent_snd or "breath" in raw_silent_snd.lower():
        raw_silent_snd = DEFAULT_SILENT_SOUNDSCAPE
    clean_snd = sanitize_soundscape_no_speech(raw_silent_snd) or DEFAULT_SILENT_SOUNDSCAPE
    silent_dir = (
        "Silent reaction acting: eye-lead glance, crisp 2-3 frame blink bridge, subtle shoulder settle, "
        "hair-lag settle, relaxed closed mouth with composed listener presence."
    )
    det_final = f"{det_body.strip()} {silent_dir}".strip() if det_body.strip() else silent_dir
    prompt_out = compile_h3_ref2va_prompt(
        subject_definitions=eff_subj,
        summary=summary or "Silent 2D cel anime listener reaction beat with ambient room tone only.",
        retention_analysis=retention_analysis, detailed_description=det_final,
        overall_soundscape=clean_snd, non_diegetic_music=non_diegetic_music,
        dialogue_lines=None, use_cutoff_marker=bool(use_cutoff_marker),
        enforce_no_speech_in_soundscape=True, affirmative_only=True, auto_language=True,
    )
    return H3ShotRoute(
        shot_kind="silent_reaction", backend_model_route="base_ref2va_dit", workflow_kind="ref2va",
        has_dialogue=False, frame_count=frames, duration_s=frames / float(H3_FPS),
        steps=st, shift_video=sv, shift_audio=sa, scheduler=eff_sched, sampler_name=str(sampler_name),
        use_turbo=eff_turbo, audio_bind_mode="none", deduplicate_audio_guide=True,
        use_frame0_image_guide=eff_f0_guide, use_audio_guide_lock=False, extra_loras=(),
        compiled_prompt=prompt_out, overall_soundscape=clean_snd,
        mute_native_audio=True, notes=("silent_acting_directive_injected", "mute_native_audio_enforced"),
    )


def deduplicate_ref_and_guide_audios(
    ref_audios: Sequence[str] | None, guide_audio: str | None, *,
    audio_bind_mode: str = "guide_only", deduplicate_audio_guide: bool = True,
) -> tuple[list[str], str | None]:
    """Prevent binding the identical WAV into both `ref_audios` and `AddGuide(audio)`."""
    mode = str(audio_bind_mode or "guide_only").strip().lower()
    if mode not in ("guide_only", "ref_only", "both"):
        raise ValueError(f"audio_bind_mode must be 'guide_only', 'ref_only', or 'both', got {audio_bind_mode!r}")
    refs = [str(x) for x in (ref_audios or []) if str(x).strip()]
    guide = str(guide_audio).strip() if guide_audio and str(guide_audio).strip() else None
    if mode == "ref_only":
        if guide and guide not in refs:
            refs.append(guide)
        return refs[:3], None
    if mode == "guide_only":
        if guide:
            refs = [r for r in refs if r != guide]
        return refs[:3], guide
    if deduplicate_audio_guide and guide:
        refs = [r for r in refs if r != guide]
    return refs[:3], guide


__all__ = [
    "DEFAULT_ACTION_MOTION_VERBS", "DEFAULT_ANIME_ACTION_LORA", "DEFAULT_SILENT_SOUNDSCAPE",
    "H3ShotRoute", "SAFE_LOW_STEP_SAMPLERS", "UNSAFE_LOW_STEP_SAMPLERS",
    "VALID_AUDIO_BIND_MODES", "VALID_SHOT_KINDS", "deduplicate_ref_and_guide_audios", "route_h3_shot_profile",
]
