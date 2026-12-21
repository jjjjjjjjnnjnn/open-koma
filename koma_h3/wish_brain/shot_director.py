"""3-plane directorial ShotDirector & ColorScript planner (pure stdlib, zero torch/numpy).

Translates a StoryScript into motivated shot scales, focal lengths, MotionLexicon-validated
camera slugs, 3-plane depth staging (background carries story payoff), archetype-specific
ColorScripts, and planned hold windows aligned to `koma_h3.critic.motion_qa`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from koma_h3.wish_brain.motion_lexicon import MotionLexicon, get_default_motion_lexicon
from koma_h3.wish_brain.story_room import StoryScript

VALID_SHOT_SCALES: tuple[str, ...] = ("EWS", "WS", "MS", "MCU", "OTS", "CU", "ECU")


@dataclass(frozen=True)
class ColorScriptCue:
    """Per-shot color script cue with explicit tonal jump motivation."""

    palette_name: str
    dominant_hex: str
    accent_hex: str
    shadow_hex: str
    key_temp_k: int
    rim_temp_k: int
    saturation_band: str
    contrast_mode: str
    shift_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "palette_name": self.palette_name,
            "dominant_hex": self.dominant_hex,
            "accent_hex": self.accent_hex,
            "shadow_hex": self.shadow_hex,
            "key_temp_k": self.key_temp_k,
            "rim_temp_k": self.rim_temp_k,
            "saturation_band": self.saturation_band,
            "contrast_mode": self.contrast_mode,
            "shift_reason": self.shift_reason,
        }


@dataclass(frozen=True)
class StagingPlanes:
    """3-plane visual staging where background carries narrative payoff."""

    foreground_occluder: str
    midground_action: str
    background_story_payoff: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "foreground_occluder": self.foreground_occluder,
            "midground_action": self.midground_action,
            "background_story_payoff": self.background_story_payoff,
        }


@dataclass(frozen=True)
class ShotDesign:
    """Complete directorial shot blueprint for a single narrative block."""

    block_index: int
    beat_role: str
    shot_scale: str
    focal_mm: int
    camera_move_slug: str
    camera_motivation: str
    eyeline_axis: str
    staging: StagingPlanes
    color_script: ColorScriptCue
    audio_cut_mode: str
    prelap_s: float
    planned_hold_s: float
    micro_acting_beats: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_index": self.block_index,
            "beat_role": self.beat_role,
            "shot_scale": self.shot_scale,
            "focal_mm": self.focal_mm,
            "camera_move_slug": self.camera_move_slug,
            "camera_motivation": self.camera_motivation,
            "eyeline_axis": self.eyeline_axis,
            "staging": self.staging.to_dict(),
            "color_script": self.color_script.to_dict(),
            "audio_cut_mode": self.audio_cut_mode,
            "prelap_s": round(self.prelap_s, 3),
            "planned_hold_s": round(self.planned_hold_s, 3),
            "micro_acting_beats": list(self.micro_acting_beats),
        }


_ARCHETYPE_SCALE_PLANS: dict[str, tuple[str, ...]] = {
    "folklore_irony_satire": ("WS", "MCU", "MS", "OTS", "ECU", "WS"),
    "intimate_pov_micro_acting": ("MCU", "MCU", "CU", "MCU", "MCU", "CU"),
    "absurd_workplace_inversion": ("EWS", "MCU", "WS", "CU", "MS", "WS"),
    "optical_mystery_reversal": ("MS", "CU", "OTS", "ECU", "WS", "MCU"),
    "kinetic_chase_match_cut": ("WS", "MS", "MCU", "WS", "ECU", "MS"),
    "tactile_object_subtext": ("MS", "CU", "MCU", "OTS", "CU", "WS"),
}

_ARCHETYPE_CAMERA_PLANS: dict[str, tuple[tuple[str, ...], ...]] = {
    "folklore_irony_satire": (
        ("establishing-shot", "pan"),
        ("freeze-frame", "locked-off-shot", "tilt"),
        ("dolly-in", "pan"),
        ("over-the-shoulder", "rack-focus"),
        ("extreme-close-up", "dolly-in"),
        ("crane-up", "tilt"),
    ),
    "intimate_pov_micro_acting": (
        ("locked-off-shot", "pov-shot", "pan"),
        ("pov-shot", "locked-off-shot", "dolly-in"),
        ("locked-off-shot", "insert-shot", "rack-focus"),
        ("locked-off-shot", "pov-shot", "tilt"),
        ("dolly-in", "locked-off-shot"),
        ("locked-off-shot", "rack-focus"),
    ),
    "absurd_workplace_inversion": (
        ("low-angle", "dolly-in"),
        ("dolly-in", "pan"),
        ("smash-cut", "whip-pan"),
        ("insert-shot", "rack-focus"),
        ("dolly-zoom-vertigo", "dolly-in"),
        ("locked-off-shot", "pan"),
    ),
    "optical_mystery_reversal": (
        ("dolly-in", "pan"),
        ("rack-focus", "insert-shot"),
        ("over-the-shoulder", "dolly-in"),
        ("dutch-angle", "tilt"),
        ("dolly-zoom-vertigo", "crane-up"),
        ("locked-off-shot", "rack-focus"),
    ),
    "kinetic_chase_match_cut": (
        ("tracking-shot", "pan"),
        ("whip-pan", "tracking-shot"),
        ("follow-shot", "tracking-shot"),
        ("match-cut", "whip-pan"),
        ("speed-ramp", "dolly-in"),
        ("crane-up", "pan"),
    ),
    "tactile_object_subtext": (
        ("deep-focus", "locked-off-shot", "pan"),
        ("insert-shot", "rack-focus"),
        ("over-the-shoulder", "dolly-in"),
        ("rack-focus", "dolly-in"),
        ("extreme-close-up", "dolly-in"),
        ("pull-back", "crane-up", "tilt"),
    ),
}

_SCALE_FOCAL_MM: dict[str, int] = {
    "EWS": 21,
    "WS": 28,
    "MS": 40,
    "MCU": 50,
    "OTS": 65,
    "CU": 85,
    "ECU": 90,
}

_COLOR_SCRIPTS: dict[str, tuple[ColorScriptCue, ...]] = {
    "folklore_irony_satire": (
        ColorScriptCue(
            palette_name="woodblock_dusk_amber",
            dominant_hex="#D29D54",
            accent_hex="#B53E2A",
            shadow_hex="#26282A",
            key_temp_k=3900,
            rim_temp_k=5400,
            saturation_band="mineral_medium",
            contrast_mode="ukiyo_flat_woodblock",
            shift_reason="folklore cold open establishes warm dusk ink print",
        ),
        ColorScriptCue(
            palette_name="mineral_vermilion_title_drop",
            dominant_hex="#B53E2A",
            accent_hex="#EADBC2",
            shadow_hex="#1E1D1B",
            key_temp_k=4400,
            rim_temp_k=5200,
            saturation_band="mineral_bold",
            contrast_mode="poster_ink_jump",
            shift_reason="title-card drop jumps cleanly into vermilion & sumi ink",
        ),
        ColorScriptCue(
            palette_name="verdigris_courtyard_tension",
            dominant_hex="#4C736B",
            accent_hex="#C9643B",
            shadow_hex="#222C2A",
            key_temp_k=5100,
            rim_temp_k=3800,
            saturation_band="mineral_muted",
            contrast_mode="split_woodblock_cel",
            shift_reason="mineral verdigris cools the air before literal reversal",
        ),
        ColorScriptCue(
            palette_name="jade_gold_ots_payoff",
            dominant_hex="#3E5C5E",
            accent_hex="#D9A84E",
            shadow_hex="#1A2224",
            key_temp_k=4200,
            rim_temp_k=6200,
            saturation_band="mineral_rich",
            contrast_mode="high_depth_woodblock",
            shift_reason="climax OTS payoff separates foreground eaves from swarming rooftops",
        ),
    ),
    "intimate_pov_micro_acting": (
        ColorScriptCue(
            palette_name="pastel_3color_stage_a",
            dominant_hex="#E8DFD1",
            accent_hex="#D99B7B",
            shadow_hex="#8EA89D",
            key_temp_k=5200,
            rim_temp_k=4800,
            saturation_band="high_key_pastel",
            contrast_mode="soft_3color_stage",
            shift_reason="disciplined 3-color cream/sage/apricot stage keeps focus on micro-acting",
        ),
        ColorScriptCue(
            palette_name="pastel_3color_stage_b",
            dominant_hex="#E8DFD1",
            accent_hex="#E0916F",
            shadow_hex="#8EA89D",
            key_temp_k=5000,
            rim_temp_k=4600,
            saturation_band="high_key_pastel",
            contrast_mode="soft_3color_accent_lift",
            shift_reason="apricot accent warms slightly during the micro-expression gag",
        ),
        ColorScriptCue(
            palette_name="pastel_3color_stage_c",
            dominant_hex="#E5DCD0",
            accent_hex="#C9886B",
            shadow_hex="#819C91",
            key_temp_k=5300,
            rim_temp_k=4700,
            saturation_band="high_key_pastel",
            contrast_mode="soft_3color_close",
            shift_reason="sage shadow steadies the frame while corner gag pays off",
        ),
    ),
    "absurd_workplace_inversion": (
        ColorScriptCue(
            palette_name="epic_trailer_gold",
            dominant_hex="#C99A3B",
            accent_hex="#D6622A",
            shadow_hex="#1E242B",
            key_temp_k=3600,
            rim_temp_k=6200,
            saturation_band="cinematic_rich",
            contrast_mode="high_key_trailer_drama",
            shift_reason="mock-blockbuster opening grades mundane action as epic gold",
        ),
        ColorScriptCue(
            palette_name="fluorescent_grey_flop",
            dominant_hex="#9AA1A6",
            accent_hex="#C4B99B",
            shadow_hex="#5F666C",
            key_temp_k=5900,
            rim_temp_k=5600,
            saturation_band="desaturated_flat",
            contrast_mode="deadpan_office_wash",
            shift_reason="turn smash-cuts from epic gold into desaturated grey office reality",
        ),
        ColorScriptCue(
            palette_name="dry_beige_punchline",
            dominant_hex="#B5ADA0",
            accent_hex="#D69F3A",
            shadow_hex="#555A5E",
            key_temp_k=5500,
            rim_temp_k=5200,
            saturation_band="muted_neutral",
            contrast_mode="dry_comedy_flat",
            shift_reason="tiny gold accent returns strictly for the five-star punchline",
        ),
    ),
    "optical_mystery_reversal": (
        ColorScriptCue(
            palette_name="slate_observation",
            dominant_hex="#566B7A",
            accent_hex="#B8C3CA",
            shadow_hex="#232B33",
            key_temp_k=5800,
            rim_temp_k=6600,
            saturation_band="cool_restrained",
            contrast_mode="crisp_optical_mid",
            shift_reason="cool slate keeps geometric reflection cues readable",
        ),
        ColorScriptCue(
            palette_name="mercury_anomaly",
            dominant_hex="#8C9AA3",
            accent_hex="#6D9CB5",
            shadow_hex="#252E36",
            key_temp_k=6400,
            rim_temp_k=4800,
            saturation_band="silver_cool",
            contrast_mode="high_edge_separation",
            shift_reason="silver contrast heightens half-beat reflection lag",
        ),
        ColorScriptCue(
            palette_name="tungsten_flip_reveal",
            dominant_hex="#C88A4B",
            accent_hex="#E2C08D",
            shadow_hex="#292420",
            key_temp_k=3500,
            rim_temp_k=5800,
            saturation_band="warm_reveal",
            contrast_mode="warm_cool_reversal",
            shift_reason="tungsten shift announces perspective inversion at climax",
        ),
    ),
    "kinetic_chase_match_cut": (
        ColorScriptCue(
            palette_name="sunlit_terracotta_launch",
            dominant_hex="#B85A3A",
            accent_hex="#E3B261",
            shadow_hex="#2B2426",
            key_temp_k=4500,
            rim_temp_k=6000,
            saturation_band="energetic_warm",
            contrast_mode="cel_graphic_punch",
            shift_reason="warm terracotta drives forward chase velocity",
        ),
        ColorScriptCue(
            palette_name="cobalt_wipe_acceleration",
            dominant_hex="#315E8A",
            accent_hex="#E06D3B",
            shadow_hex="#182230",
            key_temp_k=6200,
            rim_temp_k=4200,
            saturation_band="high_contrast_sakuga",
            contrast_mode="complementary_split",
            shift_reason="cobalt background wipe sharpens silhouette speed lines",
        ),
        ColorScriptCue(
            palette_name="chalk_apex_release",
            dominant_hex="#D0CAC0",
            accent_hex="#C94A32",
            shadow_hex="#2A2B2E",
            key_temp_k=5300,
            rim_temp_k=5000,
            saturation_band="bright_accent_pop",
            contrast_mode="impact_frame_release",
            shift_reason="bright chalk backdrop isolates the apex hang-time pose",
        ),
    ),
    "tactile_object_subtext": (
        ColorScriptCue(
            palette_name="tea_paper_ochre",
            dominant_hex="#C7B18A",
            accent_hex="#8E6C52",
            shadow_hex="#46382E",
            key_temp_k=4700,
            rim_temp_k=5400,
            saturation_band="warm_natural",
            contrast_mode="kyoani_soft_cel",
            shift_reason="warm tea-paper tones keep handoff intimacy calm",
        ),
        ColorScriptCue(
            palette_name="cedar_quiet_turn",
            dominant_hex="#8C745D",
            accent_hex="#C9734B",
            shadow_hex="#352A22",
            key_temp_k=4100,
            rim_temp_k=5800,
            saturation_band="tactile_intimate",
            contrast_mode="window_shaft_cel",
            shift_reason="persimmon warmth lifts strictly when the hidden mark flips into view",
        ),
        ColorScriptCue(
            palette_name="amber_afterglow_hold",
            dominant_hex="#BFA074",
            accent_hex="#D18854",
            shadow_hex="#3E3229",
            key_temp_k=3900,
            rim_temp_k=5200,
            saturation_band="gentle_warm",
            contrast_mode="soft_afterglow",
            shift_reason="gentle amber holds the unspoken closing beat",
        ),
    ),
}

_AUDIO_RHYTHM_MODES: tuple[tuple[str, float], ...] = (
    ("hard_cut", 0.0),
    ("j_cut", 0.35),
    ("smash_cut", 0.0),
    ("l_cut", 0.25),
    ("breath_bridge", 0.20),
    ("silence_drop", 0.15),
)


def _resolve_camera_slug(
    lex: MotionLexicon,
    candidates: Sequence[str],
    fallback: str = "pan",
) -> str:
    for slug in candidates:
        entry = lex.resolve_term(slug)
        if entry is not None and entry.domain == "neural_video":
            return entry.slug
    fb_entry = lex.resolve_term(fallback)
    if fb_entry is not None and fb_entry.domain == "neural_video":
        return fb_entry.slug
    for entry in lex.entries:
        if entry.domain == "neural_video":
            return entry.slug
    return "pan"


def _build_staging(
    archetype: str,
    beat_role: str,
    setting: str,
    primary_prop: str,
    visual_action: str,
    is_climax: bool,
) -> StagingPlanes:
    if archetype == "folklore_irony_satire":
        fg = f"dark carved timber eaves edge and soft blurred {primary_prop}"
        bg = (
            "rows of tiny waiting silhouettes peeking across tiled rooftops under dusk ink clouds"
            if is_climax or beat_role in ("payoff", "reversal")
            else "layered woodblock rooftops and a distant low temple roof framing depth"
        )
    elif archetype == "intimate_pov_micro_acting":
        fg = f"close lower-frame {primary_prop} anchoring POV scale and hand placement"
        bg = (
            "pastel corner edge where a tiny secondary figure peeks in to steal the beat"
            if is_climax or beat_role in ("payoff", "reversal")
            else "clean high-key pastel room wall keeping the micro-acting silhouette crisp"
        )
    elif archetype == "absurd_workplace_inversion":
        fg = f"soft-focus binder spine framing {primary_prop} like a movie prop"
        bg = (
            "flat fluorescent office aisle with an unimpressed coworker and idle water cooler"
            if is_climax or beat_role in ("payoff", "reversal")
            else "symmetrical ceiling light bars mimicking grand cinema vanishing lines"
        )
    elif archetype == "optical_mystery_reversal":
        fg = f"crisp edge of {primary_prop} slicing across one third of the frame"
        bg = (
            "inverted shadow geometry across the far wall revealing the timing swap"
            if is_climax or beat_role in ("payoff", "reversal")
            else f"quiet sunlit wall planes inside {setting} preserving clean spatial cues"
        )
    elif archetype == "kinetic_chase_match_cut":
        fg = "vertical passing pillar sweeping across foreground to motivate wipe cut"
        bg = (
            "open sunlit horizon exposing the completed vault path and altitude gain"
            if is_climax or beat_role == "payoff"
            else f"layered structural lines of {setting} streaking with directional velocity"
        )
    else:
        fg = f"partial tabletop corner and rested hand near {primary_prop}"
        bg = (
            "quiet warm wall band framing the unguarded eye contact after the reveal"
            if is_climax or beat_role == "payoff"
            else f"slanted afternoon light crossing empty chairs inside {setting}"
        )

    return StagingPlanes(
        foreground_occluder=fg,
        midground_action=visual_action,
        background_story_payoff=bg,
    )


def _build_micro_acting_beats(archetype: str, beat_role: str, is_climax: bool) -> tuple[str, ...]:
    if archetype == "intimate_pov_micro_acting":
        if is_climax:
            return (
                "0.0-0.5s: micro-widening of pupils with frozen brow",
                "0.5-1.0s: suppressed smile presses lips flat, ear tips twitch",
                "1.0-1.6s: quick eye dart toward corner gag then calm snap back to lens",
            )
        return (
            "0.0-0.6s: soft breath expands shoulders beside prop",
            "0.6-1.1s: single brow lift with playful 0.5s hold",
            "1.1-1.7s: fingertips tap prop rim lightly and settle",
        )
    if is_climax:
        return (
            "0.0-0.5s: intake pause locks torso stillness before turn",
            "0.5-1.1s: deliberate eye shift lands on the payoff detail",
        )
    if beat_role == "cold_open":
        return (
            "0.0-0.6s: crisp opening posture establishes silhouette",
            "0.6-1.2s: small hand reset draws focus onto anchor prop",
        )
    return (
        "0.0-0.7s: natural weight shift precedes line delivery",
        "0.7-1.3s: subtle blink and chin adjustment release tension",
    )


def _planned_hold_for_beat(archetype: str, beat_role: str, duration_s: float, is_climax: bool) -> float:
    if archetype == "kinetic_chase_match_cut":
        raw = 0.55 if is_climax else 0.0
    elif beat_role == "title_drop":
        raw = 0.90
    elif is_climax:
        raw = 0.85
    elif beat_role == "payoff":
        raw = 0.65
    elif beat_role == "cold_open" and archetype == "folklore_irony_satire":
        raw = 0.55
    else:
        raw = 0.0
    cap = max(0.0, min(1.2, duration_s * 0.25))
    return round(min(raw, cap), 3)


def plan_directorial_shots(
    spec: Any,
    story_script: StoryScript,
    *,
    lexicon: MotionLexicon | None = None,
) -> tuple[ShotDesign, ...]:
    """Compile a StoryScript into motivated ShotDesign directives with valid MotionLexicon slugs."""
    del spec
    lex = lexicon if lexicon is not None else get_default_motion_lexicon()
    arch = story_script.archetype
    beats = story_script.beats
    n = len(beats)
    if n == 0:
        return ()

    scale_plan = _ARCHETYPE_SCALE_PLANS.get(arch, _ARCHETYPE_SCALE_PLANS["tactile_object_subtext"])
    cam_plan = _ARCHETYPE_CAMERA_PLANS.get(arch, _ARCHETYPE_CAMERA_PLANS["tactile_object_subtext"])
    color_plan = _COLOR_SCRIPTS.get(arch, _COLOR_SCRIPTS["tactile_object_subtext"])
    primary_prop = story_script.active_props[0] if story_script.active_props else "anchor prop"

    dialogue_by_block: dict[int, tuple[str, float]] = {}
    for turn in story_script.dialogue_turns:
        dialogue_by_block.setdefault(turn.block_index, (turn.audio_cut_mode, float(turn.prelap_s)))

    shots: list[ShotDesign] = []
    for idx, beat in enumerate(beats):
        scale_idx = min(len(scale_plan) - 1, idx)
        shot_scale = scale_plan[scale_idx]

        # Enforce no >2 consecutive identical scales except locked POV micro-acting stage.
        if (
            arch != "intimate_pov_micro_acting"
            and len(shots) >= 2
            and shots[-1].shot_scale == shot_scale
            and shots[-2].shot_scale == shot_scale
        ):
            for alt in VALID_SHOT_SCALES:
                if alt != shot_scale:
                    shot_scale = alt
                    break

        focal_mm = _SCALE_FOCAL_MM.get(shot_scale, 40)
        cam_cands = cam_plan[idx % len(cam_plan)]
        cam_slug = _resolve_camera_slug(lex, cam_cands)

        # Pick ColorScript cue so multi-block shorts visibly shift at turn/climax/title-drop.
        if beat.role == "title_drop" and len(color_plan) >= 2:
            color_cue = color_plan[1]
        elif arch == "absurd_workplace_inversion":
            if beat.role in ("cold_open", "setup"):
                color_cue = color_plan[0]
            elif beat.is_climax or beat.role in ("escalation", "reversal"):
                color_cue = color_plan[1]
            else:
                color_cue = color_plan[-1]
        elif beat.is_climax or beat.role == "payoff":
            color_cue = color_plan[-1]
        elif beat.role == "reversal" and len(color_plan) >= 3:
            color_cue = color_plan[-2]
        elif idx >= 1 and len(color_plan) >= 2 and n >= 2 and idx == max(1, n // 2 - 1):
            color_cue = color_plan[1]
        else:
            color_cue = color_plan[0]

        if arch == "intimate_pov_micro_acting":
            eyeline_axis = "direct_lens_pov"
        elif shot_scale == "OTS":
            eyeline_axis = "ots_locked_180"
        else:
            eyeline_axis = "left_to_right_180" if idx % 2 == 0 else "right_to_left_180"

        if beat.block_index in dialogue_by_block:
            cut_mode, prelap_s = dialogue_by_block[beat.block_index]
        else:
            cut_mode, prelap_s = _AUDIO_RHYTHM_MODES[idx % len(_AUDIO_RHYTHM_MODES)]

        staging = _build_staging(
            archetype=arch,
            beat_role=beat.role,
            setting=beat.setting_anchor,
            primary_prop=primary_prop,
            visual_action=beat.visual_action,
            is_climax=beat.is_climax,
        )
        hold_s = _planned_hold_for_beat(arch, beat.role, float(beat.duration_s), beat.is_climax)
        micro_acting = _build_micro_acting_beats(arch, beat.role, beat.is_climax)
        motivation = f"motivate {beat.role} ({beat.cognitive_stage}) via {shot_scale} {focal_mm}mm {cam_slug}"

        shots.append(
            ShotDesign(
                block_index=beat.block_index,
                beat_role=beat.role,
                shot_scale=shot_scale,
                focal_mm=focal_mm,
                camera_move_slug=cam_slug,
                camera_motivation=motivation,
                eyeline_axis=eyeline_axis,
                staging=staging,
                color_script=color_cue,
                audio_cut_mode=cut_mode,
                prelap_s=round(prelap_s, 3),
                planned_hold_s=hold_s,
                micro_acting_beats=micro_acting,
            )
        )

    return tuple(shots)


def export_planned_hold_windows(
    shot_designs: Sequence[ShotDesign],
    block_durations_s: Sequence[float],
) -> list[tuple[float, float]]:
    """Export sorted global `(start_s, end_s)` planned hold windows for `motion_qa.parse_freezedetect_log`."""
    windows: list[tuple[float, float]] = []
    cursor = 0.0
    for idx, dur_raw in enumerate(block_durations_s):
        dur = max(0.0, float(dur_raw))
        block_start = cursor
        block_end = cursor + dur
        cursor = block_end
        if idx >= len(shot_designs) or dur <= 0.0:
            continue
        shot = shot_designs[idx]
        hold_s = max(0.0, min(float(shot.planned_hold_s), dur * 0.5))
        if hold_s <= 1e-6:
            continue
        if shot.beat_role == "title_drop":
            st = block_start
            en = min(block_end, block_start + hold_s)
        else:
            st = max(block_start, block_end - hold_s)
            en = block_end
        if en > st + 1e-6:
            windows.append((round(st, 4), round(en, 4)))
    return sorted(windows, key=lambda pair: pair[0])


__all__ = [
    "ColorScriptCue",
    "ShotDesign",
    "StagingPlanes",
    "VALID_SHOT_SCALES",
    "export_planned_hold_windows",
    "plan_directorial_shots",
]
