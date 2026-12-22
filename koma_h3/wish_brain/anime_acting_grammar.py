"""Real-anime acting grammar, atomic sub-shot decomposition & KyoAni micro-acting cues.

Grounded in read-only forensic reference targets (`ideas_only_do_not_copy`, never
copied or used for training). Pure stdlib, zero torch imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
import re
from typing import Any

REAL_ANIME_GT_TARGETS: dict[str, dict[str, Any]] = {
    "Hyouka": {
        "on1s_pct": 15.72,
        "on2s_pct": 59.68,
        "on3s_pct": 1.37,
        "tome_hold_pct": 20.27,
        "eff_dps": 11.36,
        "flat_region_pct": 87.20,
        "source_ref": "refstudy:sakuga_8703:caa56aec",
        "license_guard": "ideas_only_do_not_copy",
    },
    "Yofukashi": {
        "on1s_pct": 17.92,
        "on2s_pct": 4.58,
        "on3s_pct": 74.38,
        "tome_hold_pct": 0.0,
        "eff_dps": 10.89,
        "flat_region_pct": 89.06,
        "source_ref": "refstudy:sakuga_205058:7cd37cce",
        "license_guard": "ideas_only_do_not_copy",
    },
    "Watanare": {
        "on1s_pct": 34.06,
        "on2s_pct": 15.38,
        "on3s_pct": 16.02,
        "tome_hold_pct": 30.33,
        "median_shot_s": 2.5,
        "eff_dps": 11.65,
        "flat_region_pct": 90.97,
        "line_thickness_px": 2.11,
        "j_cut_pct": 39.53,
        "l_cut_pct": 46.90,
        "highlight_bloom_tokako": 0.05675,
        "source_ref": "refstudy:watanare_s01e01_full:s1p0ep01",
        "license_guard": "ideas_only_do_not_copy",
    },
    "BV1eCCtzfEnS": {
        "shot_count": 65,
        "median_shot_s": 1.33,
        "eff_dps": 13.36,
        "dynamic_range_db": 34.7,
        "silent_below_m45db_pct": 10.9,
        "source_ref": "bv1ecctzfens_forensics",
        "license_guard": "ideas_only_do_not_copy",
    },
    "BV1TsUHzjE4g": {
        "shot_count": 194,
        "median_shot_s": 2.0,
        "mean_shot_s": 2.83,
        "eff_dps": 6.79,
        "hold4plus_pct": 71.53,
        "dynamic_range_db": 20.61,
        "silent_below_m45db_pct": 2.24,
        "true_bimodal_bw_impact_frames": 2,
        "source_ref": "bv1tsuhzje4g_forensics",
        "license_guard": "ideas_only_do_not_copy",
    },
}

EFF_DPS_TARGET_BAND: tuple[float, float] = (10.9, 13.4)
ATOMIC_SUBSHOT_S_RANGE: tuple[float, float] = (1.3, 2.2)
MAX_UNBROKEN_AI_SHOT_S: float = 3.0

MICRO_ACTING_BEAT_LIBRARY: dict[str, dict[str, Any]] = {
    "eye_lead": {
        "frames_lead_range": [2, 4],
        "prompt_cue": "eye-lead timing (pupils dart toward target 2-4 frames before head turn begins)",
        "purpose": "Avoids stiff robotic head-plus-eye lockstep turning.",
    },
    "blink_bridge": {
        "frames_duration_range": [2, 3],
        "prompt_cue": "blink-bridge transition (crisp 2-3 frame lid close conceals head angle pivot)",
        "purpose": "Prevents melted intermediate face frames on turn transitions.",
    },
    "hair_lag": {
        "frames_lag_range": [2, 5],
        "prompt_cue": "hair-lag follow-through (asymmetric bangs and collar strand swing 2-5 frames after head stops)",
        "purpose": "Adds grounded inertia to limited-animation on-2s/on-3s holds.",
    },
    "prop_inertia": {
        "frames_lag_range": [2, 4],
        "prompt_cue": "prop inertia lag (handheld prop and sleeve follow body movement 2-4 frames behind with damped wrist settle)",
        "purpose": "Couples body weight to physical props rather than rigid CG attachment.",
    },
    "tokako_bokeh": {
        "bloom_ratio_hint": 0.05675,
        "prompt_cue": "restrained Tokako highlight bloom on crisp specular edge and soft background bokeh masking shot cut",
        "purpose": "Preserves crisp cel ink contour while lifting atmosphere without washed haze.",
    },
    "post_title_silence_stinger": {
        "silence_duration_s_range": [0.3, 0.6],
        "max_dbfs": -45.0,
        "prompt_cue": "0.45s dead-silence drop (<-45 dBFS) right before crisp inhaled gasp and macro close-up cut",
        "purpose": "Heightens perceived dynamic range and resets viewer attention.",
    },
}


@dataclass(frozen=True)
class AtomicSubShot:
    """Atomic 1.3-2.2s sub-shot with explicit <|cutoff|> boundary and acting beat."""

    sub_shot_id: str
    index: int
    start_s: float
    end_s: float
    duration_s: float
    subject_focus: str
    reaction_relay_role: str  # "speaker_action" | "listener_uke_reaction" | "prop_insert" | "closeout_anchor"
    acting_beat_keys: tuple[str, ...]
    prompt_directive: str
    uses_cutoff_token: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "sub_shot_id": self.sub_shot_id,
            "index": self.index,
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "duration_s": round(self.duration_s, 3),
            "subject_focus": self.subject_focus,
            "reaction_relay_role": self.reaction_relay_role,
            "acting_beat_keys": list(self.acting_beat_keys),
            "prompt_directive": self.prompt_directive,
            "uses_cutoff_token": self.uses_cutoff_token,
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
            "enabled": self.enabled,
            "pause_duration_s": round(self.pause_duration_s, 3),
            "max_dbfs": round(self.max_dbfs, 2),
            "trigger_visual": self.trigger_visual,
            "audio_cue": self.audio_cue,
        }


def build_silence_stinger_spec(
    *,
    enabled: bool = True,
    pause_duration_s: float = 0.45,
    max_dbfs: float = -45.0,
    trigger_visual: str = "macro_close_up_key_prop_and_eye_micro_reaction",
    audio_cue: str = "short_sharp_inhale_after_dead_air",
) -> SilenceStingerSpec:
    """Construct a validated post-title silence stinger cue (0.3-0.6s <= -45 dBFS)."""
    clamped_pause = max(0.3, min(0.6, float(pause_duration_s)))
    clamped_db = min(-45.0, float(max_dbfs))
    return SilenceStingerSpec(
        enabled=bool(enabled),
        pause_duration_s=clamped_pause,
        max_dbfs=clamped_db,
        trigger_visual=trigger_visual,
        audio_cue=audio_cue,
    )


VISIBLE_MICRO_ACTING_MAP: dict[str, dict[str, Any]] = {
    "happy": {
        "physical_cues": (
            "outer eye corners crinkle slightly",
            "cheeks lift while breath opens through relaxed lips",
            "shoulders drop 1cm into easy posture",
        ),
        "reads_min_hold_s": 0.45,
        "living_hold_bounds": {"breath_pct": 2.0, "blink_interval_s": 3.3, "snap_hold_frames": 2},
    },
    "sad": {
        "physical_cues": (
            "inner brows angle gently upward",
            "gaze lowers toward hands or tabletop before slow blink",
            "exhale drops chest softly with slack fingers",
        ),
        "reads_min_hold_s": 0.65,
        "living_hold_bounds": {"breath_pct": 2.0, "blink_interval_s": 3.3, "snap_hold_frames": 2},
    },
    "angry": {
        "physical_cues": (
            "brows press flat over narrowed pupils",
            "jaw muscles tighten and chin tucks 2 degrees",
            "knuckles grip prop firmly while breath clips short",
        ),
        "reads_min_hold_s": 0.40,
        "living_hold_bounds": {"breath_pct": 2.0, "blink_interval_s": 3.3, "snap_hold_frames": 2},
    },
    "shocked": {
        "physical_cues": (
            "upper eyelids snap wide revealing iris margin",
            "torso locks crisp stillness on 2-frame hold after intake breath",
            "fingertips freeze mid-gesture before 0.3s settle",
        ),
        "reads_min_hold_s": 0.35,
        "living_hold_bounds": {"breath_pct": 2.0, "blink_interval_s": 3.3, "snap_hold_frames": 2},
    },
    "nervous": {
        "physical_cues": (
            "pupils dart laterally twice while head stays still",
            "thumb rubs prop edge with shallow quick chest rise",
            "lips press flat then part for silent swallow",
        ),
        "reads_min_hold_s": 0.50,
        "living_hold_bounds": {"breath_pct": 2.0, "blink_interval_s": 3.3, "snap_hold_frames": 2},
    },
    "calm": {
        "physical_cues": (
            "unclenched jaw with steady horizontal eye line",
            "slow rhythmic breath lifts collarbone ~2%",
            "unhurried blink every ~3.3s with grounded shoulders",
        ),
        "reads_min_hold_s": 0.60,
        "living_hold_bounds": {"breath_pct": 2.0, "blink_interval_s": 3.3, "snap_hold_frames": 2},
    },
    "smug": {
        "physical_cues": (
            "one lip corner tilts up 2mm while brows stay level",
            "eyelids lower half-beat before chin lifts slightly",
            "fingers tap prop rim once with relaxed wrist",
        ),
        "reads_min_hold_s": 0.50,
        "living_hold_bounds": {"breath_pct": 2.0, "blink_interval_s": 3.3, "snap_hold_frames": 2},
    },
}

_ABSTRACT_EMOTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("happy", re.compile(r"\bhappy\b|\bjoyful\b|开心|高兴|喜悦", re.IGNORECASE)),
    ("sad", re.compile(r"\bsad\b|\bdepressed\b|\bgrief\b|悲伤|难过|伤心", re.IGNORECASE)),
    ("angry", re.compile(r"\bangry\b|\bfurious\b|愤怒|生气", re.IGNORECASE)),
    ("shocked", re.compile(r"\bshocked\b|\bstunned\b|震惊|惊呆", re.IGNORECASE)),
    ("nervous", re.compile(r"\bnervous\b|\banxious\b|紧张|焦虑", re.IGNORECASE)),
    ("calm", re.compile(r"\bcalm\b|\bcomposed\b|平静|冷静", re.IGNORECASE)),
    ("smug", re.compile(r"\bsmug\b|\barrogant\b|得意|自鸣得意", re.IGNORECASE)),
)


def audit_no_abstract_emotion_labels(motion_prompt: str) -> dict[str, Any]:
    """Flag bare abstract emotion adjectives in motion prompts and offer physical replacements."""
    raw = str(motion_prompt or "")
    found: list[str] = []
    replacements: dict[str, list[str]] = {}
    for canonical, pat in _ABSTRACT_EMOTION_PATTERNS:
        if pat.search(raw):
            found.append(canonical)
            replacements[canonical] = list(VISIBLE_MICRO_ACTING_MAP[canonical]["physical_cues"])
    return {
        "valid": len(found) == 0,
        "passed": len(found) == 0,
        "abstract_labels": found,
        "replacements": replacements,
    }


def build_colored_ink_lineart_directive(
    *,
    base_ink_hex: str = "#2A2320",
    forbid_pure_black_ink: bool = True,
    brows_over_bangs: bool = False,
) -> str:
    """Emit cel colored-ink line-art directive avoiding harsh #000000 outlines."""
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
    *,
    anchors: Sequence[Any] = (),
    border_luma_ceiling: float = 215.0,
    color_script: Any = None,
    legacy_cool_cyan: bool = False,
) -> dict[str, str]:
    """Emit explicit consistency locks grounded in ColorScript (no hardcoded cool-cyan leak)."""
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
            side_desc = f" {mole_side}" if mole_side else ""
            cues.append(f"signature tear mole (nakibokuro) remains clearly visible{side_desc} across all head angles")
        elif mole_count == 0:
            cues.append("zero extra mole")
        hairclip = str(traits.get("hairclip_color") or "").strip()
        if hairclip:
            cues.append(f"{hairclip} (zero mirroring)")
        outfit = str(traits.get("outfit") or "").replace("_", " ").strip()
        collar = str(traits.get("collar") or "").replace("_", " ").strip()
        if outfit:
            cues.append(outfit)
        if collar:
            cues.append(collar)
        if cues:
            trait_parts.append(f"{aid} anchor: {'; '.join(cues)}")
    if not trait_parts:
        trait_parts.append(
            "preserve locked asymmetric character hairclip, tear mole count, and collar discipline with zero left-right mirroring"
        )

    def _cs_val(key: str, default: Any = "") -> Any:
        if color_script is None:
            return default
        if isinstance(color_script, Mapping):
            return color_script.get(key, default)
        return getattr(color_script, key, default)

    if color_script is not None:
        pal = str(_cs_val("palette_name", "custom_palette"))
        dom = str(_cs_val("dominant_hex", "")).strip()
        shd = str(_cs_val("shadow_hex", "")).strip()
        key_k = _cs_val("key_temp_k", "")
        rim_k = _cs_val("rim_temp_k", "")
        sat = str(_cs_val("saturation_band", "")).strip()
        cs_bits = [f"palette={pal}"]
        if dom:
            cs_bits.append(f"dom={dom}")
        if shd:
            cs_bits.append(f"shadow={shd}")
        if key_k != "":
            cs_bits.append(f"key={key_k}K")
        if rim_k != "":
            cs_bits.append(f"rim={rim_k}K")
        if sat:
            cs_bits.append(f"sat={sat}")
        lighting_lock = (
            f"ColorScript-locked key and shadow plane ({', '.join(cs_bits)}) locked identically from frame 0 through final frame "
            f"(zero sudden diagonal shadow jump or exposure pop, highlight luma <= {border_luma_ceiling:.0f}, subtle Tokako edge bloom only)"
        )
    elif legacy_cool_cyan:
        lighting_lock = (
            f"consistent overcast cool-cyan fluorescent key plane and soft chin shadow band locked identically from frame 0 through final frame "
            f"(zero sudden diagonal shadow jump or exposure pop, highlight luma <= {border_luma_ceiling:.0f}, subtle Tokako edge bloom only)"
        )
    else:
        lighting_lock = (
            f"neutral frame-0-to-final exposure and consistent shadow band locked identically from frame 0 through final frame "
            f"(zero sudden diagonal shadow jump or exposure pop, highlight luma <= {border_luma_ceiling:.0f}, subtle Tokako edge bloom only)"
        )

    listener_lock = (
        "uke-no-shibai reaction relay: secondary listener MUST execute visible micro-acting (eye-lead glance, 2-3f blink, subtle shoulder settle or breath exhale) — never a frozen cardboard cutout"
    )
    return {
        "lighting_lock": lighting_lock,
        "tear_mole_and_trait_lock": "; ".join(trait_parts),
        "listener_reaction_lock": listener_lock,
    }


def decompose_atomic_subshots(
    duration_s: float,
    *,
    block_id: str = "block_01",
    primary_speaker: str = "akira_demo",
    secondary_listener: str = "ren_demo",
    role: str = "interrupt_hook",
    emotion: str = "calm",
    min_s: float = ATOMIC_SUBSHOT_S_RANGE[0],
    max_s: float = ATOMIC_SUBSHOT_S_RANGE[1],
) -> tuple[AtomicSubShot, ...]:
    """Split a continuous narrative block into atomic 1.3-2.2s <|cutoff|> sub-shots.

    Alternates speaker action with single-subject reaction relay (`受けの芝居`)
    so secondary actors stay alive and AI motion never degrades past 3s unbroken holds.
    """
    total = max(0.5, float(duration_s))
    lo = max(0.5, float(min_s))
    hi = max(lo, min(MAX_UNBROKEN_AI_SHOT_S, float(max_s)))

    if total <= hi:
        count = 1
    else:
        n_min = int(math.ceil(total / hi))
        n_max = max(n_min, int(math.floor(total / lo)))
        # Prefer ~1.75s target atomic rhythm (between Watanare 2.5s and BV1eCCtzfEnS 1.33s).
        ideal = max(n_min, min(n_max, int(round(total / 1.75))))
        count = ideal if (lo <= total / ideal <= hi) else n_min

    base_len = total / float(count)
    # Build subtle varied timings (faster impact cut on opener, slightly held closeout) within [lo, hi].
    raw_durs = [base_len] * count
    if count >= 3 and base_len - 0.12 >= lo and base_len + 0.12 <= hi:
        raw_durs[0] = base_len - 0.12
        raw_durs[-1] = base_len + 0.12
    # Guarantee exact sum to total duration without rounding drift.
    starts: list[float] = []
    acc = 0.0
    for d in raw_durs:
        starts.append(acc)
        acc += d
    raw_durs[-1] += total - sum(raw_durs)

    sub_shots: list[AtomicSubShot] = []
    for idx in range(count):
        s_t = starts[idx]
        e_t = s_t + raw_durs[idx]
        if idx == 0:
            focus = primary_speaker
            relay_role = "speaker_action"
            beats = ("eye_lead", "prop_inertia", "tokako_bokeh")
            cue = (
                f"{primary_speaker} single-subject frame: "
                f"{MICRO_ACTING_BEAT_LIBRARY['eye_lead']['prompt_cue']}; "
                f"{MICRO_ACTING_BEAT_LIBRARY['prop_inertia']['prompt_cue']}"
            )
            if role == "interrupt_hook":
                beats = ("post_title_silence_stinger", "eye_lead", "prop_inertia")
                cue = (
                    f"{MICRO_ACTING_BEAT_LIBRARY['post_title_silence_stinger']['prompt_cue']}; "
                    + cue
                )
        elif idx == count - 1:
            focus = secondary_listener if (count % 2 == 0) else primary_speaker
            relay_role = "closeout_anchor"
            beats = ("hair_lag", "tokako_bokeh")
            cue = (
                f"{focus} quiet settle: "
                f"{MICRO_ACTING_BEAT_LIBRARY['hair_lag']['prompt_cue']}; "
                f"{MICRO_ACTING_BEAT_LIBRARY['tokako_bokeh']['prompt_cue']}"
            )
        elif idx % 2 == 1:
            # Explicit single-subject reaction relay (受けの芝居) — forbids frozen cardboard listener!
            focus = secondary_listener
            relay_role = "listener_uke_reaction"
            beats = ("blink_bridge", "eye_lead", "hair_lag")
            cue = (
                f"{secondary_listener} uke-no-shibai reaction cut ({emotion}): "
                f"{MICRO_ACTING_BEAT_LIBRARY['blink_bridge']['prompt_cue']}; "
                f"slight brow drop and breath exhale (never frozen listener)"
            )
        else:
            focus = primary_speaker
            relay_role = "speaker_action"
            beats = ("blink_bridge", "hair_lag", "prop_inertia")
            cue = (
                f"{primary_speaker} controlled follow-through: "
                f"{MICRO_ACTING_BEAT_LIBRARY['blink_bridge']['prompt_cue']}; "
                f"{MICRO_ACTING_BEAT_LIBRARY['hair_lag']['prompt_cue']}"
            )

        sub_shots.append(
            AtomicSubShot(
                sub_shot_id=f"{block_id}_sub_{idx + 1:02d}",
                index=idx,
                start_s=s_t,
                end_s=e_t,
                duration_s=e_t - s_t,
                subject_focus=focus,
                reaction_relay_role=relay_role,
                acting_beat_keys=beats,
                prompt_directive=cue,
                uses_cutoff_token=True,
            )
        )
    return tuple(sub_shots)


def enrich_prompt_with_acting_grammar(
    sub_shots: Sequence[AtomicSubShot],
    *,
    focal_length_mm: int,
    framing: str,
    cadence_note: str,
    speaker_id: str,
    dialogue_zh: str,
    emotion: str,
    acting_mode: str,
    acting_engine: str,
    lock_directives: Mapping[str, str],
    transition_out: str,
    hook_action_beat: str = "",
    actor_casting_line: str = "",
) -> str:
    """Emit detailed_description with atomic <|cutoff|> sub-shots, micro-acting & locks."""
    lines: list[str] = [
        f"[consistency_locks] {lock_directives.get('lighting_lock', '')} | {lock_directives.get('tear_mole_and_trait_lock', '')} | {lock_directives.get('listener_reaction_lock', '')}"
    ]
    dialogue_slot = max(0, min(len(sub_shots) - 1, 1 if len(sub_shots) >= 3 else 0))
    rendered_dialogue = (
        actor_casting_line.strip()
        if str(actor_casting_line or "").strip()
        else f"<d>[{speaker_id}] {dialogue_zh}</d>"
    )
    for i, ss in enumerate(sub_shots):
        extra_hook = f" {hook_action_beat}" if (i == 0 and hook_action_beat) else ""
        if i == dialogue_slot:
            speech_tag = f" Dialogue ({emotion}, acting_mode={acting_mode}:{acting_engine}): {rendered_dialogue}"
        else:
            speech_tag = ""
        exit_note = f" Cut axis -> {transition_out}." if i == len(sub_shots) - 1 else " Single-subject relay cut."
        lines.append(
            f"[{ss.start_s:.2f}s-{ss.end_s:.2f}s] {focal_length_mm}mm asymmetric {framing}; {cadence_note}; "
            f"role={ss.reaction_relay_role}; focus={ss.subject_focus}. {ss.prompt_directive}.{extra_hook}{speech_tag}{exit_note} <|cutoff|>"
        )
    return "\n".join(lines)


def evaluate_cadence_against_gt(eff_dps: float, *, target_ref: str = "Watanare") -> dict[str, Any]:
    """Compare measured effective drawings-per-second against real-anime GT band."""
    val = float(eff_dps)
    lo, hi = EFF_DPS_TARGET_BAND
    ref_info = REAL_ANIME_GT_TARGETS.get(target_ref, REAL_ANIME_GT_TARGETS["Watanare"])
    ref_dps = float(ref_info["eff_dps"])
    in_band = lo <= val <= hi
    return {
        "eff_dps": round(val, 3),
        "target_ref": target_ref,
        "ref_eff_dps": ref_dps,
        "band_min": lo,
        "band_max": hi,
        "delta_from_ref": round(val - ref_dps, 3),
        "in_real_anime_band": in_band,
        "license_guard": "ideas_only_do_not_copy",
    }


@dataclass(frozen=True)
class MultiViewSheetSpec:
    """Multi-view collage anchor sheet spec with optional head/tail trim frames."""

    sheet_id: str
    character_tiles: tuple[str, ...]
    scene_lighting_tiles: tuple[str, ...]
    layout_grid: str
    target_mode: str  # "ref2va" | "fl2v"
    trim_head_frames: int = 0
    trim_tail_frames: int = 0
    post_fx_layers: tuple[str, ...] = ("tokako_bloom", "weather_particles", "subtitle_cards")
    license_guard: str = "ideas_only_do_not_copy"

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_id": self.sheet_id,
            "character_tiles": list(self.character_tiles),
            "scene_lighting_tiles": list(self.scene_lighting_tiles),
            "layout_grid": self.layout_grid,
            "target_mode": self.target_mode,
            "trim_head_frames": self.trim_head_frames,
            "trim_tail_frames": self.trim_tail_frames,
            "post_fx_layers": list(self.post_fx_layers),
            "license_guard": self.license_guard,
        }


def build_multiview_anchor_spec(
    *,
    sheet_id: str = "mv_anchor_01",
    character_tiles: Sequence[str] = ("front", "three_quarter", "side_profile"),
    scene_lighting_tiles: Sequence[str] = ("key_corridor_lighting",),
    target_mode: str = "ref2va",
    trim_head_frames: int = 0,
    trim_tail_frames: int = 0,
    post_fx_layers: Sequence[str] = ("tokako_bloom", "weather_particles", "subtitle_cards"),
) -> MultiViewSheetSpec:
    """Pack 3-view + scene/lighting tiles cleanly into a Ref2VA/FL2V anchor sheet spec."""
    mode = str(target_mode or "ref2va").strip().lower()
    if mode not in ("ref2va", "fl2v"):
        raise ValueError(f"Unsupported multi-view target_mode='{target_mode}'. Expected 'ref2va' or 'fl2v'.")
    head_t = max(0, int(trim_head_frames))
    tail_t = max(0, int(trim_tail_frames))
    char_t = tuple(str(x).strip() for x in character_tiles if str(x).strip()) or ("front", "three_quarter", "side_profile")
    scene_t = tuple(str(x).strip() for x in scene_lighting_tiles if str(x).strip()) or ("key_corridor_lighting",)
    total_tiles = len(char_t) + len(scene_t)
    cols = 2 if total_tiles <= 4 else 3
    rows = int(math.ceil(total_tiles / float(cols)))
    return MultiViewSheetSpec(
        sheet_id=str(sheet_id).strip() or "mv_anchor_01",
        character_tiles=char_t,
        scene_lighting_tiles=scene_t,
        layout_grid=f"{rows}x{cols}",
        target_mode=mode,
        trim_head_frames=head_t,
        trim_tail_frames=tail_t,
        post_fx_layers=tuple(str(x).strip() for x in post_fx_layers if str(x).strip()),
    )


def check_impact_frame_budget(
    bw_impact_burst_count: int,
    *,
    climax_beats: int = 1,
    max_bursts_per_climax: int = 1,
) -> dict[str, Any]:
    """Enforce max 1 B&W impact burst per climax beat to prevent flash spam."""
    bursts = max(0, int(bw_impact_burst_count))
    climaxes = max(1, int(climax_beats))
    per_climax = max(0, int(max_bursts_per_climax))
    allowed_max = climaxes * per_climax
    passed = bursts <= allowed_max
    return {
        "valid": passed,
        "bw_impact_burst_count": bursts,
        "climax_beats": climaxes,
        "max_bursts_per_climax": per_climax,
        "allowed_max": allowed_max,
        "reason": "within_budget" if passed else f"impact_frame_spam:{bursts}>{allowed_max}",
    }


_SOUNDSCAPE_SPEECH_RE = re.compile(
    r"(?:close[- ]?mic\s+)?(?:dry\s+)?(?:mandarin\s+|chinese\s+|japanese\s+|english\s+)?"
    r"(?:speech|dialogue|voiceover|voice\s*line|voice\s*level|narration|spoken\s+word(?:s)?|dry\s+voice|vocals?|talking|whisper(?:ed)?\s+line)"
    r"|true[- ]?peak|\bdBTP\b|\bdBFS\b|\bgasp(?:s|ing|ed)?\b|\binhale(?:d|s)?\b"
    r"|台词|对白|旁白|人声|念白|说话声|干声|喘气声|倒吸",
    re.IGNORECASE,
)


def build_h3_actor_casting_line(
    name: str,
    line_text: str,
    *,
    speaker_label: str = "S1",
    age_type: str = "17yo cool reserved high-school boy",
    pitch: str = "light cool tenor",
    timbre: str = "slightly airy with soft natural breath",
    cadence_subtext: str = "unhurried understated, gentle throwaway ending",
    spatial_distance: str = "beside viewer under shared rain umbrella",
    language_tag: str = "Mandarin",
) -> str:
    """Emit strict Comfy-Org MiniMax-H3 Actor-Casting dialogue line."""
    clean_name = " ".join(str(name or "Speaker").strip().split())
    clean_lbl = " ".join(str(speaker_label or "S1").strip().split())
    clean_line = " ".join(str(line_text or "").strip().split())
    clean_lang = " ".join(str(language_tag or "Mandarin").strip().split())
    fields = [
        " ".join(str(x).strip().split())
        for x in (age_type, pitch, timbre, cadence_subtext, spatial_distance)
        if str(x).strip()
    ]
    return f"{clean_name} ({clean_lbl}), {', '.join(fields)}: <d>[{clean_lang}] {clean_line}</d>"


def sanitize_soundscape_no_speech(text: str) -> str:
    """Strip speech/dialogue/dry-voice terms from overall_soundscape (Comfy-Org rule)."""
    clauses = re.split(r"[;,；\n]+", str(text or ""))
    kept: list[str] = []
    for cl in clauses:
        s = cl.strip()
        if not s:
            continue
        if _SOUNDSCAPE_SPEECH_RE.search(s):
            # Keep non-speech ambient tail if separated cleanly by "with" / "and", otherwise drop clause.
            continue
        kept.append(s)
    if not kept:
        return "quiet diegetic room tone, subtle cloth rustle, soft ambient air"
    return "; ".join(kept)


_STATIC_CAM_RE = re.compile(
    r"\b(?:static|locked(?:[- ]off)?|tripod|fixed|stationary|still\s+frame|ken\s*burns|2d\s*zoom)\b",
    re.IGNORECASE,
)
_DYNAMIC_CAM_RE = re.compile(
    r"\b(?:pan|tilt|track(?:ing)?|dolly|push[- ]?in|pull[- ]?back|follow|arc|crane|parallax|ots|handheld|whip)\b",
    re.IGNORECASE,
)
_ACTIVE_ACTION_RE = re.compile(
    r"\b(?:turn|step|walk|run|bow|reach|lift|open|close|glance|blink|nod|point|gesture|swing|pivot|react|lean|drop|catch|jump|twist)\b"
    r"|转身|拱手|鞠躬|迈步|走|跑|挥|眨眼|抬头|低头|抬手|晃|摇",
    re.IGNORECASE,
)
_SECONDARY_MOTION_RE = re.compile(
    r"\b(?:hair|cloth|sleeve|hem|ribbon|lantern|flame|smoke|dust|wind|leaf|leaves|shadow|curtain|parallax|crowd|silhouette)\b"
    r"|衣袖|下摆|发丝|丝带|灯笼|火苗|烟|尘|风|树叶|帘|屋顶|剪影",
    re.IGNORECASE,
)
_KEN_BURNS_SPOOF_RE = re.compile(r"\b(?:ken\s*burns|digital\s*zoom|slow\s*zoom\s*on\s*still)\b", re.IGNORECASE)


def plan_motion_density_budget(
    camera_move: str,
    subject_action: str,
    secondary_elements: Sequence[str] = (),
    *,
    duration_s: float = 5.0,
) -> dict[str, Any]:
    """Score planned anime motion density and inject diegetic micro-beats when too static.

    Grounded in R15-001 (locked woodblock composition measured eff_dps=5.51 vs [10.9, 13.4]).
    Explicitly rejects Ken Burns 2D zoom spoofs and prefers genuine layered animation cues.
    """
    cam = str(camera_move or "")
    act = str(subject_action or "")
    sec_list = [str(x).strip() for x in secondary_elements if str(x).strip()]
    sec_text = " ".join(sec_list)
    dur = max(0.5, float(duration_s))

    ken_burns_rejected = bool(_KEN_BURNS_SPOOF_RE.search(cam) or _KEN_BURNS_SPOOF_RE.search(act))
    is_static_cam = bool(_STATIC_CAM_RE.search(cam)) or not bool(_DYNAMIC_CAM_RE.search(cam))

    cam_score = 0.05 if (is_static_cam or ken_burns_rejected) else 0.30
    act_hits = len(_ACTIVE_ACTION_RE.findall(act))
    act_score = min(0.40, 0.14 * act_hits)
    sec_hits = len(_SECONDARY_MOTION_RE.findall(sec_text)) + len(_SECONDARY_MOTION_RE.findall(act))
    sec_score = min(0.30, 0.10 * sec_hits)

    score = round(min(1.0, cam_score + act_score + sec_score), 3)
    needs_micro = score < 0.45
    micro_beats: list[str] = []
    if needs_micro:
        micro_beats = [
            "lantern_flame_sway_on_2s",
            "sleeve_and_hem_follow_through",
            "blink_bridge_and_eye_lead",
            "midground_to_background_parallax_entry",
        ]
    # Heuristic estimate anchored to R15-001 (score ~0.19 -> eff_dps ~5.51) and target band [10.89, 13.36].
    est_eff_dps = round(4.5 + 8.5 * score, 2)
    return {
        "duration_s": round(dur, 3),
        "estimated_activity_score": score,
        "estimated_eff_dps": est_eff_dps,
        "target_eff_dps_band": [EFF_DPS_TARGET_BAND[0], EFF_DPS_TARGET_BAND[1]],
        "static_camera_detected": is_static_cam,
        "ken_burns_spoof_rejected": ken_burns_rejected,
        "needs_kinetic_micro_beats": needs_micro,
        "injected_micro_beats": micro_beats,
        "directive": (
            "; ".join(micro_beats)
            if micro_beats
            else "planned layered motion meets anime cadence target without synthetic zoom"
        ),
    }
