# SPDX-License-Identifier: Apache-2.0
"""Anime acting grammar ops: weighted sub-shots, O.S. listener relay & combat tags."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import re
from typing import Any

from koma_h3.wish_brain._acting_grammar_data import (
    ATOMIC_SUBSHOT_S_RANGE,
    CLEAN_UNADORNED_SIGNAGE_GUARD,
    COMBAT_CHOREOGRAPHY_TAGS,
    DEFAULT_FORBIDDEN_STATIC_CAMERA_PHRASES,
    DEFAULT_KINETIC_MOTION_VERBS,
    EFF_DPS_TARGET_BAND,
    MAX_UNBROKEN_AI_SHOT_S,
    MICRO_ACTING_BEAT_LIBRARY,
    REAL_ANIME_GT_TARGETS,
    VISIBLE_MICRO_ACTING_MAP,
    _ABSTRACT_EMOTION_PATTERNS,
    _ACTIVE_ACTION_RE,
    _DYNAMIC_CAM_RE,
    _KEN_BURNS_SPOOF_RE,
    _SECONDARY_MOTION_RE,
    _SOUNDSCAPE_SPEECH_RE,
    _STATIC_CAM_RE,
)
from koma_h3.wish_brain._viral_pacing import (
    ViralPacingContract,
    audit_viral_pacing_contract,
    strip_static_camera_locks,
)


@dataclass(frozen=True)
class AtomicSubShot:
    """Atomic 1.3-2.2s sub-shot with explicit <|cutoff|>, voice_mode & acting beat."""

    sub_shot_id: str
    index: int
    start_s: float
    end_s: float
    duration_s: float
    subject_focus: str
    reaction_relay_role: str
    acting_beat_keys: tuple[str, ...]
    prompt_directive: str
    uses_cutoff_token: bool = True
    voice_mode: str = "on_screen"  # "on_screen" | "O.S." | "silent_acting"

    def to_dict(self) -> dict[str, Any]:
        return {
            "sub_shot_id": self.sub_shot_id, "index": self.index,
            "start_s": round(self.start_s, 3), "end_s": round(self.end_s, 3),
            "duration_s": round(self.duration_s, 3), "subject_focus": self.subject_focus,
            "reaction_relay_role": self.reaction_relay_role, "acting_beat_keys": list(self.acting_beat_keys),
            "prompt_directive": self.prompt_directive, "uses_cutoff_token": self.uses_cutoff_token,
            "voice_mode": self.voice_mode,
        }


@dataclass(frozen=True)
class SilenceStingerSpec:
    """Post-title dead-silence pause followed by crisp gasp or macro close-up cut."""

    enabled: bool
    pause_duration_s: float
    max_dbfs: float
    trigger_visual: str
    audio_cue: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled, "pause_duration_s": round(self.pause_duration_s, 3),
            "max_dbfs": round(self.max_dbfs, 2), "trigger_visual": self.trigger_visual,
            "audio_cue": self.audio_cue,
        }


def build_silence_stinger_spec(
    *, enabled: bool = True, pause_duration_s: float = 0.45, max_dbfs: float = -45.0,
    trigger_visual: str = "macro_close_up_key_prop_and_eye_micro_reaction",
    audio_cue: str = "short_sharp_inhale_after_dead_air",
) -> SilenceStingerSpec:
    return SilenceStingerSpec(
        enabled=bool(enabled),
        pause_duration_s=max(0.3, min(0.6, float(pause_duration_s))),
        max_dbfs=min(-45.0, float(max_dbfs)),
        trigger_visual=trigger_visual,
        audio_cue=audio_cue,
    )


def build_combat_anti_slop_directive(*, include_impact_frame: bool = True, include_smear: bool = True) -> str:
    """Emit '稳准狠快' simultaneous combat directive with optional Impact Frame & Smear tags."""
    keys = ["steady_stance", "precise_target", "decisive_force", "fast_simultaneous", "counter_move_required"]
    if include_impact_frame:
        keys.append("impact_frame_bw")
    if include_smear:
        keys.append("smear_frame")
    return "[sakuga_combat_rules] " + "; ".join(COMBAT_CHOREOGRAPHY_TAGS[k] for k in keys)


def audit_no_abstract_emotion_labels(motion_prompt: str) -> dict[str, Any]:
    raw = str(motion_prompt or "")
    found: list[str] = []
    replacements: dict[str, list[str]] = {}
    for canonical, pat in _ABSTRACT_EMOTION_PATTERNS:
        if pat.search(raw):
            found.append(canonical)
            replacements[canonical] = list(VISIBLE_MICRO_ACTING_MAP[canonical]["physical_cues"])
    return {"valid": not found, "passed": not found, "abstract_labels": found, "replacements": replacements}


def build_colored_ink_lineart_directive(
    *, base_ink_hex: str = "#2A2320", forbid_pure_black_ink: bool = True, brows_over_bangs: bool = False,
) -> str:
    ink = str(base_ink_hex or "#2A2320").strip().upper()
    if forbid_pure_black_ink and ink in ("#000000", "#000"):
        ink = "#2A2320"
    parts = [f"colored-ink cel lineart ({ink}, 1.8-2.4px irotresu contour)"]
    if forbid_pure_black_ink:
        parts.append("forbid pure #000000 black ink outlines")
    if brows_over_bangs:
        parts.append("render subtle brows_over_bangs ink lines for crisp anime micro-expression readability")
    return "; ".join(parts)


def build_lighting_and_trait_lock_directive(
    *, anchors: Sequence[Any] = (), border_luma_ceiling: float = 215.0,
    color_script: Any = None, legacy_cool_cyan: bool = False,
) -> dict[str, str]:
    """Emit consistency locks exposing both `tear_mole_and_trait_lock` and `trait_lock`."""
    trait_parts: list[str] = []
    for anc in anchors:
        kind = str(getattr(anc, "kind", "") or (anc.get("kind") if isinstance(anc, Mapping) else ""))
        if kind and kind != "character":
            continue
        aid = str(getattr(anc, "anchor_id", "") or (anc.get("anchor_id") if isinstance(anc, Mapping) else "character"))
        traits = getattr(anc, "immutable_traits", None)
        if traits is None and isinstance(anc, Mapping):
            traits = anc.get("immutable_traits")
        if not isinstance(traits, Mapping):
            continue
        cues: list[str] = []
        mole_count = traits.get("mole_count")
        mole_side = str(traits.get("mole_side") or "").replace("_", " ").strip()
        if mole_count == 1:
            cues.append(f"signature tear mole (nakibokuro) remains clearly visible{' ' + mole_side if mole_side else ''} across all head angles")
        elif mole_count == 0:
            cues.append("clear unblemished cheek across all angles")
        hairclip = str(traits.get("hairclip_color") or "").strip()
        if hairclip:
            cues.append(f"{hairclip} (consistent left-right placement)")
        for key in ("outfit", "collar"):
            val = str(traits.get(key) or "").replace("_", " ").strip()
            if val:
                cues.append(val)
        if cues:
            trait_parts.append(f"{aid} anchor: {'; '.join(cues)}")
    if not trait_parts:
        trait_parts.append("preserve locked asymmetric character hairclip, tear mole count, and collar discipline with consistent orientation")
    trait_lock_str = "; ".join(trait_parts)

    def _cs_val(key: str, default: Any = "") -> Any:
        if color_script is None:
            return default
        return color_script.get(key, default) if isinstance(color_script, Mapping) else getattr(color_script, key, default)

    if color_script is not None:
        bits = [f"palette={_cs_val('palette_name', 'custom_palette')}"]
        for k, fmt in (("dominant_hex", "dom={}"), ("shadow_hex", "shadow={}"), ("key_temp_k", "key={}K"), ("rim_temp_k", "rim={}K"), ("saturation_band", "sat={}")):
            v = str(_cs_val(k, "")).strip()
            if v:
                bits.append(fmt.format(v))
        lighting_lock = (
            f"ColorScript-locked key and shadow plane ({', '.join(bits)}) locked identically from frame 0 through final frame "
            f"(steady exposure, highlight luma <= {border_luma_ceiling:.0f}, subtle Tokako edge bloom only)"
        )
    elif legacy_cool_cyan:
        lighting_lock = (
            f"consistent overcast cool-cyan fluorescent key plane and soft chin shadow band locked identically from frame 0 through final frame "
            f"(steady exposure, highlight luma <= {border_luma_ceiling:.0f}, subtle Tokako edge bloom only)"
        )
    else:
        lighting_lock = (
            f"neutral frame-0-to-final exposure and consistent shadow band locked identically from frame 0 through final frame "
            f"(steady exposure, highlight luma <= {border_luma_ceiling:.0f}, subtle Tokako edge bloom only)"
        )
    listener_lock = (
        "uke-no-shibai reaction relay: secondary listener MUST execute visible micro-acting "
        "(eye-lead glance, 2-3f blink, subtle shoulder settle or breath exhale) — never a frozen cardboard cutout"
    )
    return {
        "lighting_lock": lighting_lock,
        "tear_mole_and_trait_lock": trait_lock_str,
        "trait_lock": trait_lock_str,
        "listener_reaction_lock": listener_lock,
    }


def _weighted_subshot_durations(
    total: float, roles: Sequence[str], lo: float, hi: float, *,
    dialogue_duration_s: float | None = None, bpm: float | None = None,
) -> list[float]:
    count = len(roles)
    if count == 1:
        return [total]
    weights: list[float] = []
    for idx, r in enumerate(roles):
        if r == "listener_uke_reaction":
            w = 0.86
        elif r == "closeout_anchor":
            w = 1.14
        elif idx == 0 and dialogue_duration_s is not None and dialogue_duration_s > 0.0:
            w = max(0.85, min(1.35, float(dialogue_duration_s) / max(0.5, total / count)))
        elif r == "speaker_action":
            w = 1.04
        else:
            w = 1.0
        if bpm is not None and bpm > 0.0:
            beat_s = 60.0 / float(bpm)
            target_s = (total / count) * w
            snapped = max(lo, min(hi, round(target_s / beat_s) * beat_s))
            w = snapped
        weights.append(max(0.1, w))
    scale = total / sum(weights)
    durs = [max(lo, min(hi, w * scale)) for w in weights]
    # Redistribute residual smoothly within [lo, hi] while keeping exact sum == total.
    for _ in range(12):
        rem = total - sum(durs)
        if abs(rem) <= 1e-6:
            break
        free = [i for i, d in enumerate(durs) if (rem > 0 and d < hi - 1e-6) or (rem < 0 and d > lo + 1e-6)]
        if not free:
            break
        share = rem / len(free)
        for i in free:
            durs[i] = max(lo, min(hi, durs[i] + share))
    durs[-1] += total - sum(durs)
    return durs


def decompose_atomic_subshots(
    duration_s: float, *, block_id: str = "block_01", primary_speaker: str = "akira_demo",
    secondary_listener: str = "ren_demo", role: str = "interrupt_hook", emotion: str = "calm",
    min_s: float = ATOMIC_SUBSHOT_S_RANGE[0], max_s: float = ATOMIC_SUBSHOT_S_RANGE[1],
    dialogue_duration_s: float | None = None, bpm: float | None = None,
) -> tuple[AtomicSubShot, ...]:
    """Split a block into beat/role-weighted 1.3-2.2s `<|cutoff|>` sub-shots."""
    total = max(0.5, float(duration_s))
    lo = max(0.5, float(min_s))
    hi = max(lo, min(MAX_UNBROKEN_AI_SHOT_S, float(max_s)))
    if total <= hi:
        count = 1
    else:
        n_min = int(math.ceil(total / hi))
        n_max = max(n_min, int(math.floor(total / lo)))
        ideal = max(n_min, min(n_max, int(round(total / 1.75))))
        count = ideal if (lo <= total / ideal <= hi) else n_min

    relay_roles: list[str] = []
    for idx in range(count):
        if idx == 0:
            relay_roles.append("speaker_action")
        elif idx == count - 1:
            relay_roles.append("closeout_anchor")
        elif idx % 2 == 1:
            relay_roles.append("listener_uke_reaction")
        else:
            relay_roles.append("speaker_action")

    durs = _weighted_subshot_durations(total, relay_roles, lo, hi, dialogue_duration_s=dialogue_duration_s, bpm=bpm)
    sub_shots: list[AtomicSubShot] = []
    cursor = 0.0
    for idx, (r_role, d_val) in enumerate(zip(relay_roles, durs)):
        s_t, e_t = cursor, cursor + d_val
        cursor = e_t
        if idx == 0:
            focus, beats = primary_speaker, ("eye_lead", "prop_inertia", "tokako_bokeh")
            cue = f"{primary_speaker} single-subject frame: {MICRO_ACTING_BEAT_LIBRARY['eye_lead']['prompt_cue']}; {MICRO_ACTING_BEAT_LIBRARY['prop_inertia']['prompt_cue']}"
            if role == "interrupt_hook":
                beats = ("post_title_silence_stinger", "eye_lead", "prop_inertia")
                cue = f"{MICRO_ACTING_BEAT_LIBRARY['post_title_silence_stinger']['prompt_cue']}; {cue}"
            v_mode = "on_screen"
        elif r_role == "closeout_anchor":
            focus = secondary_listener if (count % 2 == 0) else primary_speaker
            beats = ("hair_lag", "tokako_bokeh")
            cue = f"{focus} quiet settle: {MICRO_ACTING_BEAT_LIBRARY['hair_lag']['prompt_cue']}; {MICRO_ACTING_BEAT_LIBRARY['tokako_bokeh']['prompt_cue']}"
            v_mode = "silent_acting"
        elif r_role == "listener_uke_reaction":
            focus, beats = secondary_listener, ("blink_bridge", "eye_lead", "hair_lag")
            cue = f"{secondary_listener} uke-no-shibai reaction cut ({emotion}): {MICRO_ACTING_BEAT_LIBRARY['blink_bridge']['prompt_cue']}; slight brow drop and breath exhale (silent reaction acting)"
            v_mode = "silent_acting"
        else:
            focus, beats = primary_speaker, ("blink_bridge", "hair_lag", "prop_inertia")
            cue = f"{primary_speaker} controlled follow-through: {MICRO_ACTING_BEAT_LIBRARY['blink_bridge']['prompt_cue']}; {MICRO_ACTING_BEAT_LIBRARY['hair_lag']['prompt_cue']}"
            v_mode = "on_screen"
        sub_shots.append(AtomicSubShot(
            sub_shot_id=f"{block_id}_sub_{idx + 1:02d}", index=idx,
            start_s=s_t, end_s=e_t, duration_s=d_val,
            subject_focus=focus, reaction_relay_role=r_role,
            acting_beat_keys=beats, prompt_directive=cue,
            uses_cutoff_token=True, voice_mode=v_mode,
        ))
    return tuple(sub_shots)


def enrich_prompt_with_acting_grammar(
    sub_shots: Sequence[AtomicSubShot], *, focal_length_mm: int, framing: str, cadence_note: str,
    speaker_id: str, dialogue_zh: str, emotion: str, acting_mode: str, acting_engine: str,
    lock_directives: Mapping[str, str], transition_out: str, hook_action_beat: str = "",
    actor_casting_line: str = "", listener_voice_mode: str = "silent_acting",
) -> str:
    """Emit detailed_description keeping listener reaction cuts strictly silent or `O.S.`."""
    trait_txt = lock_directives.get("tear_mole_and_trait_lock") or lock_directives.get("trait_lock") or ""
    lines: list[str] = [
        f"[consistency_locks] {lock_directives.get('lighting_lock', '')} | {trait_txt} | {lock_directives.get('listener_reaction_lock', '')}"
    ]
    dialogue_slot = next(
        (i for i, ss in enumerate(sub_shots) if ss.reaction_relay_role == "speaker_action"),
        0,
    )
    rendered_dialogue = actor_casting_line.strip() if str(actor_casting_line or "").strip() else f"<d>[{speaker_id}] {dialogue_zh}</d>"
    for i, ss in enumerate(sub_shots):
        extra_hook = f" {hook_action_beat}" if (i == 0 and hook_action_beat) else ""
        if ss.reaction_relay_role == "listener_uke_reaction":
            if listener_voice_mode == "O.S." and dialogue_zh.strip():
                speech_tag = f" voice_mode=O.S. ({emotion}): <d>[O.S. {speaker_id}] {dialogue_zh}</d>"
            else:
                speech_tag = " voice_mode=silent_acting (reaction listening beat, quiet breath ambience)"
        elif i == dialogue_slot:
            speech_tag = f" voice_mode=on_screen Dialogue ({emotion}, acting_mode={acting_mode}:{acting_engine}): {rendered_dialogue}"
        else:
            speech_tag = f" voice_mode={ss.voice_mode}"
        exit_note = f" Cut axis -> {transition_out}." if i == len(sub_shots) - 1 else " Single-subject relay cut."
        lines.append(
            f"[{ss.start_s:.2f}s-{ss.end_s:.2f}s] {focal_length_mm}mm asymmetric {framing}; {cadence_note}; "
            f"role={ss.reaction_relay_role}; focus={ss.subject_focus}. {ss.prompt_directive}.{extra_hook}{speech_tag}{exit_note} <|cutoff|>"
        )
    return "\n".join(lines)


def evaluate_cadence_against_gt(eff_dps: float, *, target_ref: str = "Watanare") -> dict[str, Any]:
    val = float(eff_dps)
    lo, hi = EFF_DPS_TARGET_BAND
    ref_dps = float(REAL_ANIME_GT_TARGETS.get(target_ref, REAL_ANIME_GT_TARGETS["Watanare"])["eff_dps"])
    return {
        "eff_dps": round(val, 3), "target_ref": target_ref, "ref_eff_dps": ref_dps,
        "band_min": lo, "band_max": hi, "delta_from_ref": round(val - ref_dps, 3),
        "in_real_anime_band": lo <= val <= hi, "license_guard": "ideas_only_do_not_copy",
    }


@dataclass(frozen=True)
class MultiViewSheetSpec:
    sheet_id: str
    character_tiles: tuple[str, ...]
    scene_lighting_tiles: tuple[str, ...]
    layout_grid: str
    target_mode: str
    trim_head_frames: int = 0
    trim_tail_frames: int = 0
    post_fx_layers: tuple[str, ...] = ("tokako_bloom", "weather_particles", "subtitle_cards")
    license_guard: str = "ideas_only_do_not_copy"

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_id": self.sheet_id, "character_tiles": list(self.character_tiles),
            "scene_lighting_tiles": list(self.scene_lighting_tiles), "layout_grid": self.layout_grid,
            "target_mode": self.target_mode, "trim_head_frames": self.trim_head_frames,
            "trim_tail_frames": self.trim_tail_frames, "post_fx_layers": list(self.post_fx_layers),
            "license_guard": self.license_guard,
        }


def build_multiview_anchor_spec(
    *, sheet_id: str = "mv_anchor_01",
    character_tiles: Sequence[str] = ("front", "three_quarter", "side_profile"),
    scene_lighting_tiles: Sequence[str] = ("key_corridor_lighting",),
    target_mode: str = "ref2va", trim_head_frames: int = 0, trim_tail_frames: int = 0,
    post_fx_layers: Sequence[str] = ("tokako_bloom", "weather_particles", "subtitle_cards"),
) -> MultiViewSheetSpec:
    mode = str(target_mode or "ref2va").strip().lower()
    if mode not in ("ref2va", "fl2v"):
        raise ValueError(f"Unsupported multi-view target_mode='{target_mode}'. Expected 'ref2va' or 'fl2v'.")
    char_t = tuple(str(x).strip() for x in character_tiles if str(x).strip()) or ("front", "three_quarter", "side_profile")
    scene_t = tuple(str(x).strip() for x in scene_lighting_tiles if str(x).strip()) or ("key_corridor_lighting",)
    cols = 2 if (len(char_t) + len(scene_t)) <= 4 else 3
    rows = int(math.ceil((len(char_t) + len(scene_t)) / float(cols)))
    return MultiViewSheetSpec(
        sheet_id=str(sheet_id).strip() or "mv_anchor_01", character_tiles=char_t, scene_lighting_tiles=scene_t,
        layout_grid=f"{rows}x{cols}", target_mode=mode, trim_head_frames=max(0, int(trim_head_frames)),
        trim_tail_frames=max(0, int(trim_tail_frames)),
        post_fx_layers=tuple(str(x).strip() for x in post_fx_layers if str(x).strip()),
    )


def check_impact_frame_budget(bw_impact_burst_count: int, *, climax_beats: int = 1, max_bursts_per_climax: int = 1) -> dict[str, Any]:
    bursts, climaxes, per_climax = max(0, int(bw_impact_burst_count)), max(1, int(climax_beats)), max(0, int(max_bursts_per_climax))
    allowed_max = climaxes * per_climax
    passed = bursts <= allowed_max
    return {"valid": passed, "bw_impact_burst_count": bursts, "climax_beats": climaxes, "max_bursts_per_climax": per_climax, "allowed_max": allowed_max, "reason": "within_budget" if passed else f"impact_frame_spam:{bursts}>{allowed_max}"}


def build_h3_actor_casting_line(
    name: str, line_text: str, *, speaker_label: str = "S1",
    age_type: str = "lead anime character", pitch: str = "light natural register",
    timbre: str = "clear intimate presence with soft natural breath",
    cadence_subtext: str = "unhurried understated, gentle throwaway ending",
    spatial_distance: str = "close mid-ground room plane", language_tag: str = "Mandarin",
) -> str:
    clean = lambda s: " ".join(str(s or "").strip().split())
    fields = [clean(x) for x in (age_type, pitch, timbre, cadence_subtext, spatial_distance) if str(x).strip()]
    return f"{clean(name) or 'Speaker'} ({clean(speaker_label) or 'S1'}), {', '.join(fields)}: <d>[{clean(language_tag) or 'Mandarin'}] {clean(line_text)}</d>"


def sanitize_soundscape_no_speech(text: str) -> str:
    kept = [cl.strip() for cl in re.split(r"[;,；\n]+", str(text or "")) if cl.strip() and not _SOUNDSCAPE_SPEECH_RE.search(cl.strip())]
    return "; ".join(kept) if kept else "quiet diegetic room tone, subtle cloth rustle, soft ambient air"


def plan_motion_density_budget(camera_move: str, subject_action: str, secondary_elements: Sequence[str] = (), *, duration_s: float = 5.0) -> dict[str, Any]:
    cam, act, sec_text = str(camera_move or ""), str(subject_action or ""), " ".join(str(x).strip() for x in secondary_elements if str(x).strip())
    ken_burns_rejected = bool(_KEN_BURNS_SPOOF_RE.search(cam) or _KEN_BURNS_SPOOF_RE.search(act))
    is_static_cam = bool(_STATIC_CAM_RE.search(cam)) or not bool(_DYNAMIC_CAM_RE.search(cam))
    cam_score = 0.05 if (is_static_cam or ken_burns_rejected) else 0.30
    act_score = min(0.40, 0.14 * len(_ACTIVE_ACTION_RE.findall(act)))
    sec_score = min(0.30, 0.10 * (len(_SECONDARY_MOTION_RE.findall(sec_text)) + len(_SECONDARY_MOTION_RE.findall(act))))
    score = round(min(1.0, cam_score + act_score + sec_score), 3)
    needs_micro = score < 0.45
    micro_beats = ["lantern_flame_sway_on_2s", "sleeve_and_hem_follow_through", "blink_bridge_and_eye_lead", "midground_to_background_parallax_entry"] if needs_micro else []
    return {
        "duration_s": round(max(0.5, float(duration_s)), 3), "estimated_activity_score": score,
        "estimated_eff_dps": round(4.5 + 8.5 * score, 2),
        "target_eff_dps_band": [EFF_DPS_TARGET_BAND[0], EFF_DPS_TARGET_BAND[1]],
        "static_camera_detected": is_static_cam, "ken_burns_spoof_rejected": ken_burns_rejected,
        "needs_kinetic_micro_beats": needs_micro, "injected_micro_beats": micro_beats,
        "directive": "; ".join(micro_beats) if micro_beats else "planned layered motion meets anime cadence target without synthetic zoom",
    }
