"""3-plane directorial ShotDirector & ColorScript planner (pure stdlib, zero torch/numpy).

Translates a StoryScript into motivated shot scales, focal lengths, MotionLexicon-validated
camera slugs, 3-plane depth staging (background carries story payoff), archetype-specific
ColorScripts, and planned hold windows aligned to `koma_h3.critic.motion_qa`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import re
from typing import Any

from koma_h3.contracts import CameraOpticsSpec, DepthPlaneParallaxSpec
from koma_h3.wish_brain.motion_lexicon import MotionLexicon, get_default_motion_lexicon
from koma_h3.wish_brain.story_room import StoryScript

VALID_SHOT_SCALES: tuple[str, ...] = ("EWS", "WS", "MS", "MCU", "OTS", "CU", "ECU")

FLAT_2D_UNSAFE_MOVES: frozenset[str] = frozenset({
    "orbit",
    "360-orbit",
    "dolly-zoom-vertigo",
    "bullet-time",
    "fpv-drone",
})

_FLAT_2D_SAFE_REMAP: dict[str, tuple[str, ...]] = {
    "orbit": ("pan", "locked-off-shot"),
    "360-orbit": ("pan", "locked-off-shot"),
    "orbit-arc-shot": ("pan", "locked-off-shot"),
    "dolly-zoom-vertigo": ("dolly-in", "rack-focus"),
    "bullet-time": ("freeze-frame", "locked-off-shot"),
    "fpv-drone": ("tracking-shot", "pan"),
    "fpv-drone-shot": ("tracking-shot", "pan"),
}

RHYTHM_TEMPLATES: dict[str, dict[str, Any]] = {
    "rule_of_three_comedy": {
        "pattern": ("setup", "repeat", "subvert"),
        "hold_beats_s": (0.25, 0.25, 0.70),
        "recommended_cut": "smash_cut",
    },
    "ma_tension_pocket": {
        "pattern": ("stillness", "dead_air", "reveal"),
        "hold_beats_s": (0.60, 0.45, 0.35),
        "recommended_cut": "silence_drop",
    },
    "smash_flop_cut": {
        "pattern": ("epic_build", "instant_cut", "deadpan_hold"),
        "hold_beats_s": (0.20, 0.0, 0.85),
        "recommended_cut": "smash_cut",
    },
    "sakuga_velocity_peak": {
        "pattern": ("anticipation", "on1s_burst", "hang_time"),
        "hold_beats_s": (0.15, 0.0, 0.55),
        "recommended_cut": "j_cut",
    },
}

_AXIS_BRIDGE_SCALES: frozenset[str] = frozenset({"OTS", "EWS", "WS", "ESTABLISHING"})

VALID_SHOT_MODES: tuple[str, ...] = ("narrative", "studio_clean")
STUDIO_CLEAN_MAX_REFERENCES = 2

_TYPOGRAPHY_LEAK_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:zero\s+overlaid\s+text\.?)\s*", re.IGNORECASE), " "),
    (re.compile(r"\b(?:on[-\s]?screen\s+text|banner\s+text|text\s+overlays?|text\s+space|text\s+box(?:es)?|text\s+areas?|subtitle\s+space|caption\s+space|title\s+cards?|title\s+space|label\s+space)\b", re.IGNORECASE), "open negative space"),
    (re.compile(r"\b(?:typographic|typography|lettering|headlines?|taglines?|subtitles?|captions?|calligraphy|titles?)\b", re.IGNORECASE), "open negative space"),
    (re.compile(r"\b(?:wordmarks?|logotypes?|watermarks?|logos?)\b", re.IGNORECASE), "unmarked surface"),
    (re.compile(r"\b(?:ui\s+overlays?|hud)\b", re.IGNORECASE), "open negative space"),
    (re.compile(r"\btext\b", re.IGNORECASE), "open negative space"),
)
_DUP_NEG_SPACE_RE = re.compile(r"\bopen negative space(?:\s*(?:,|/|and)?\s*open negative space)+\b", re.IGNORECASE)
_DUP_UNMARKED_RE = re.compile(r"\bunmarked surface(?:\s*(?:,|/|and)?\s*unmarked surface)+\b", re.IGNORECASE)


def sanitize_negative_space_prompt(prompt: str) -> str:
    """Replace typography leak words with clean negative-space phrasing + 'Zero overlaid text.'.

    Idempotent: sanitizing an already-sanitized prompt produces the exact same string.
    """
    text = str(prompt or "").strip()
    if not text:
        return "Zero overlaid text."
    for pat, repl in _TYPOGRAPHY_LEAK_PATTERNS:
        text = pat.sub(repl, text)
    text = _DUP_NEG_SPACE_RE.sub("open negative space", text)
    text = _DUP_UNMARKED_RE.sub("unmarked surface", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = " ".join(text.split()).strip(" ,")
    if not text:
        return "Zero overlaid text."
    if text[-1] not in ".!?":
        text += "."
    return f"{text} Zero overlaid text."


def resolve_studio_clean_profile(
    reference_sheets: Sequence[str] = (),
    *,
    max_references: int = STUDIO_CLEAN_MAX_REFERENCES,
) -> dict[str, Any]:
    """Return a clean single-shot macro/product/still-life profile capped at 1-2 reference sheets."""
    cap = int(max_references)
    if isinstance(max_references, bool) or cap < 1 or cap > STUDIO_CLEAN_MAX_REFERENCES:
        raise ValueError(f"max_references for studio_clean must be 1 or 2, got {max_references!r}")
    cleaned_refs = [str(r).strip() for r in reference_sheets if str(r).strip()]
    capped = cleaned_refs[:cap]
    return {
        "shot_mode": "studio_clean",
        "single_shot_locked": True,
        "skip_multi_cut_action_lora": True,
        "skip_fight_rules": True,
        "max_references": cap,
        "input_reference_count": len(cleaned_refs),
        "reference_sheets": capped,
        "references_truncated": len(cleaned_refs) > cap,
        "recommended_scales": ["CU", "ECU", "MS"],
        "recommended_moves": ["locked-off-shot", "dolly-in", "rack-focus"],
    }


@dataclass(frozen=True)
class ActorBlockingBox:
    """Normalized screen-space blocking & facing descriptor for axis continuity checks."""

    actor_id: str
    bbox_norm: tuple[float, float, float, float]
    screen_side: str  # "left" | "center" | "right"
    facing: str  # "left" | "right" | "lens"

    def to_dict(self) -> dict[str, Any]:
        return {
            "actor_id": self.actor_id,
            "bbox_norm": [round(float(v), 4) for v in self.bbox_norm],
            "screen_side": self.screen_side,
            "facing": self.facing,
        }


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
    reads: tuple[str, ...] = ()
    rhythm_template: str = ""
    blocking_boxes: tuple[ActorBlockingBox, ...] = ()
    depth_parallax: DepthPlaneParallaxSpec | None = None
    shot_mode: str = "narrative"
    skip_action_lora: bool = False
    reference_sheets: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = {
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
            "reads": list(self.reads),
            "rhythm_template": self.rhythm_template,
            "blocking_boxes": [bb.to_dict() for bb in self.blocking_boxes],
        }
        if self.depth_parallax is not None:
            payload["depth_parallax"] = self.depth_parallax.to_dict()
        if self.shot_mode != "narrative" or self.skip_action_lora or self.reference_sheets:
            payload["shot_mode"] = self.shot_mode
            payload["skip_action_lora"] = self.skip_action_lora
            payload["reference_sheets"] = list(self.reference_sheets)
        return payload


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


def _select_rhythm_template(archetype: str, beat_role: str, is_climax: bool) -> str:
    if archetype == "absurd_workplace_inversion":
        return "smash_flop_cut" if (is_climax or beat_role in ("reversal", "payoff")) else "rule_of_three_comedy"
    if archetype == "kinetic_chase_match_cut":
        return "sakuga_velocity_peak"
    if archetype == "folklore_irony_satire":
        return "ma_tension_pocket" if (is_climax or beat_role == "title_drop") else "rule_of_three_comedy"
    if is_climax or beat_role in ("reversal", "title_drop"):
        return "ma_tension_pocket"
    return "ma_tension_pocket" if archetype in ("optical_mystery_reversal", "tactile_object_subtext") else "rule_of_three_comedy"


def _build_blocking_boxes(eyeline_axis: str, shot_scale: str) -> tuple[ActorBlockingBox, ...]:
    if eyeline_axis == "direct_lens_pov":
        return (
            ActorBlockingBox(actor_id="primary", bbox_norm=(0.30, 0.14, 0.72, 0.92), screen_side="center", facing="lens"),
        )
    if "right_to_left" in eyeline_axis:
        return (
            ActorBlockingBox(actor_id="primary", bbox_norm=(0.56, 0.16, 0.88, 0.90), screen_side="right", facing="left"),
            ActorBlockingBox(actor_id="secondary", bbox_norm=(0.12, 0.18, 0.42, 0.88), screen_side="left", facing="right"),
        )
    if shot_scale == "OTS":
        return (
            ActorBlockingBox(actor_id="foreground_shoulder", bbox_norm=(0.04, 0.25, 0.36, 0.98), screen_side="left", facing="right"),
            ActorBlockingBox(actor_id="target", bbox_norm=(0.52, 0.16, 0.86, 0.88), screen_side="right", facing="left"),
        )
    return (
        ActorBlockingBox(actor_id="primary", bbox_norm=(0.14, 0.16, 0.46, 0.90), screen_side="left", facing="right"),
        ActorBlockingBox(actor_id="secondary", bbox_norm=(0.58, 0.18, 0.88, 0.88), screen_side="right", facing="left"),
    )


def _axis_polarity(eyeline_axis: str) -> str:
    low = str(eyeline_axis or "").strip().lower()
    if "left_to_right" in low or low == "l2r":
        return "left_to_right"
    if "right_to_left" in low or low == "r2l":
        return "right_to_left"
    return "neutral"


def validate_axis_180_continuity(shot_designs: Sequence[ShotDesign | Mapping[str, Any]]) -> dict[str, Any]:
    """Detect unmotivated 180-degree line flips across consecutive same-scene shots."""
    violations: list[dict[str, Any]] = []
    axis_flips: list[dict[str, Any]] = []
    for idx in range(1, len(shot_designs)):
        prev = shot_designs[idx - 1]
        curr = shot_designs[idx]

        def _get(obj: ShotDesign | Mapping[str, Any], key: str, default: Any = "") -> Any:
            return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)

        prev_scene = str(_get(prev, "scene_id", "") or "")
        curr_scene = str(_get(curr, "scene_id", "") or "")
        if prev_scene and curr_scene and prev_scene != curr_scene:
            continue

        prev_axis = str(_get(prev, "eyeline_axis", ""))
        curr_axis = str(_get(curr, "eyeline_axis", ""))
        p_pol = _axis_polarity(prev_axis)
        c_pol = _axis_polarity(curr_axis)
        if p_pol == "neutral" or c_pol == "neutral" or p_pol == c_pol:
            continue

        prev_scale = str(_get(prev, "shot_scale", "")).strip().upper()
        curr_scale = str(_get(curr, "shot_scale", "")).strip().upper()
        bridged = (prev_scale in _AXIS_BRIDGE_SCALES) or (curr_scale in _AXIS_BRIDGE_SCALES) or ("neutral" in prev_axis.lower()) or ("neutral" in curr_axis.lower())
        if not bridged:
            rec = {
                "from_block": int(_get(prev, "block_index", idx - 1)),
                "to_block": int(_get(curr, "block_index", idx)),
                "from_axis": prev_axis,
                "to_axis": curr_axis,
                "from_scale": prev_scale,
                "to_scale": curr_scale,
                "reason": "unmotivated_180_axis_flip_without_bridge",
            }
            violations.append(rec)
            axis_flips.append(rec)

    valid = len(violations) == 0
    return {
        "valid": valid,
        "passed": valid,
        "violations": violations,
        "axis_flips": axis_flips,
        "defect_codes": [] if valid else ["axis_180_flip"],
    }


def plan_directorial_shots(
    spec: Any,
    story_script: StoryScript,
    *,
    lexicon: MotionLexicon | None = None,
    is_flat_2d_style: bool = False,
    shot_mode: str = "narrative",
    reference_sheets: Sequence[str] = (),
) -> tuple[ShotDesign, ...]:
    """Compile a StoryScript into motivated ShotDesign directives with valid MotionLexicon slugs."""
    del spec
    mode = str(shot_mode or "narrative").strip().lower()
    if mode not in VALID_SHOT_MODES:
        raise ValueError(f"Unsupported shot_mode {shot_mode!r}; expected one of {VALID_SHOT_MODES}")
    lex = lexicon if lexicon is not None else get_default_motion_lexicon()
    arch = story_script.archetype
    beats = story_script.beats
    n = len(beats)
    if n == 0:
        return ()

    if mode == "studio_clean":
        profile = resolve_studio_clean_profile(reference_sheets, max_references=STUDIO_CLEAN_MAX_REFERENCES)
        lead = beats[0]
        primary_prop = story_script.active_props[0] if story_script.active_props else "hero product"
        shot_scale = "CU"
        focal_mm = _SCALE_FOCAL_MM[shot_scale]
        cam_slug = _resolve_camera_slug(lex, profile["recommended_moves"], fallback="locked-off-shot")
        color_cue = ColorScriptCue(
            palette_name="studio_clean_neutral",
            dominant_hex="#ECEAE4",
            accent_hex="#B89B72",
            shadow_hex="#404347",
            key_temp_k=5400,
            rim_temp_k=5800,
            saturation_band="neutral_clean",
            contrast_mode="studio_softbox",
            shift_reason="single-shot studio macro/product framing with zero action cuts",
        )
        staging = StagingPlanes(
            foreground_occluder="clean unobstructed frame edge with generous negative space",
            midground_action=sanitize_negative_space_prompt(lead.visual_action or f"hero view of {primary_prop}"),
            background_story_payoff=f"seamless matte studio sweep framing {primary_prop}",
        )
        return (
            ShotDesign(
                block_index=lead.block_index,
                beat_role="studio_hero",
                shot_scale=shot_scale,
                focal_mm=focal_mm,
                camera_move_slug=cam_slug,
                camera_motivation=f"studio_clean single-shot macro/product framing via {shot_scale} {focal_mm}mm {cam_slug}",
                eyeline_axis="direct_lens_pov",
                staging=staging,
                color_script=color_cue,
                audio_cut_mode="hard_cut",
                prelap_s=0.0,
                planned_hold_s=round(min(1.0, max(0.0, float(lead.duration_s) * 0.25)), 3),
                micro_acting_beats=(),
                reads=("read_1:clean_silhouette",),
                rhythm_template="studio_clean_still",
                blocking_boxes=(
                    ActorBlockingBox(actor_id="hero_subject", bbox_norm=(0.24, 0.18, 0.76, 0.86), screen_side="center", facing="lens"),
                ),
                depth_parallax=plan_depth_parallax_spec(shot_scale, cam_slug, is_opening=True),
                shot_mode="studio_clean",
                skip_action_lora=True,
                reference_sheets=tuple(profile["reference_sheets"]),
            ),
        )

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
        if is_flat_2d_style and (cam_slug in FLAT_2D_UNSAFE_MOVES or cam_slug in _FLAT_2D_SAFE_REMAP):
            safe_alts = _FLAT_2D_SAFE_REMAP.get(cam_slug, ("pan", "locked-off-shot"))
            cam_slug = _resolve_camera_slug(lex, safe_alts, fallback="pan")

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
            eyeline_axis = "left_to_right_180"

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
        rhythm_tmpl = _select_rhythm_template(arch, beat.role, beat.is_climax)
        reads = tuple(
            f"read_{i + 1}:{item.split(':', 1)[0].strip()}"
            for i, item in enumerate(micro_acting)
        )
        blocking_boxes = _build_blocking_boxes(eyeline_axis, shot_scale)
        depth_parallax = plan_depth_parallax_spec(
            shot_scale,
            cam_slug,
            is_opening=(idx == 0),
        )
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
                reads=reads,
                rhythm_template=rhythm_tmpl,
                blocking_boxes=blocking_boxes,
                depth_parallax=depth_parallax,
            )
        )

    return tuple(shots)


def plan_depth_parallax_spec(
    shot_scale: str,
    camera_move: str,
    *,
    is_opening: bool = False,
) -> DepthPlaneParallaxSpec:
    """Plan deterministic 3-plane 2.5D depth parallax parameters from scale & camera move."""
    scale = str(shot_scale or "MS").strip().upper()
    move = str(camera_move or "locked-off-shot").strip().lower()
    if scale in ("EWS", "WS", "OTS"):
        mech = "window_aperture"
        speeds = (1.0, 1.55, 2.6)
        pocket = (0.08, 0.10, 0.44, 0.34)
    elif any(tok in move for tok in ("track", "dolly", "pan", "whip", "follow")):
        mech = "near_lens_edge"
        speeds = (1.0, 1.5, 2.4)
        pocket = (0.08, 0.12, 0.42, 0.36)
    else:
        mech = "midground_separation"
        speeds = (1.0, 1.4, 2.1)
        pocket = (0.56, 0.12, 0.92, 0.38)

    if "left" in move:
        direction = "left"
    elif "right" in move:
        direction = "right"
    elif "tilt-up" in move or "crane-up" in move:
        direction = "up"
    elif "tilt-down" in move or "crane-down" in move:
        direction = "down"
    elif "pull" in move:
        direction = "backward"
    else:
        direction = "forward"

    return DepthPlaneParallaxSpec(
        z_far_speed=speeds[0],
        z_mid_speed=speeds[1],
        z_near_speed=speeds[2],
        depth_mechanism=mech,
        open_copy_pocket_box=pocket,
        one_way_momentum_dir=direction,
        foreground_clears_viewport=True,
        z_sandwiched_title_allowed=bool(is_opening),
    )


_OPTICS_MOVEMENT_CLAUSES: dict[str, str] = {
    "dolly_in": (
        "physical dolly-in: the camera body travels toward the subject, so the foreground grows "
        "faster than the background (differential parallax) and perspective changes as planes "
        "separate"
    ),
    "dolly_out": (
        "physical dolly-out: the camera body travels away from the subject, so the foreground "
        "shrinks faster than the background (differential parallax) and perspective changes as "
        "planes converge"
    ),
    "track_lateral": (
        "lateral track: the camera body slides sideways, so near objects cross the frame faster "
        "than distant ones (parallax) and occlusion edges reveal what is behind them"
    ),
    "zoom_in": (
        "tripod-locked optical zoom-in: the camera does not move, focal length lengthens, every "
        "plane scales by the same factor, perspective stays constant, zero translation and zero "
        "parallax"
    ),
    "zoom_out": (
        "tripod-locked optical zoom-out: the camera does not move, focal length shortens, every "
        "plane scales by the same factor, perspective stays constant, zero translation and zero "
        "parallax"
    ),
    "dolly_zoom_vertigo": (
        "dolly-zoom (vertigo): camera travel and focal length counter-move, the subject holds its "
        "size while the background stretches the opposite way, so foreground and background scale "
        "in opposite directions"
    ),
    "static": "locked-off camera: no translation, no zoom, all planes stay put",
    "handheld_micro": (
        "handheld micro-drift: tiny irregular camera sway, no systematic zoom or push"
    ),
}


def compile_optics_prompt_clause(spec: CameraOpticsSpec) -> str:
    """Compile a concise 5-dimension optics clause for a video prompt.

    Dimensions: focal length + horizontal FoV, camera distance, framing, perspective behavior,
    camera movement. Physical `dolly_*`/`track_lateral` moves are contrasted with tripod-locked
    `zoom_*` moves so the model does not fake parallax with a flat scale.
    """
    if not isinstance(spec, CameraOpticsSpec):
        raise TypeError("spec must be a CameraOpticsSpec")
    behavior = spec.perspective_behavior.replace("_", " ")
    return (
        f"Lens: {spec.focal_length_mm:g}mm on a {spec.sensor_width_mm:g}mm sensor "
        f"({spec.horizontal_fov_deg:g} deg horizontal FoV, f/{spec.aperture_f_stop:g}). "
        f"Camera distance: {spec.subject_distance_m:g} m from the subject. "
        f"Framing: {spec.framing}. "
        f"Perspective: {behavior}. "
        f"Movement: {_OPTICS_MOVEMENT_CLAUSES[spec.camera_movement]}."
    )


_LOCAL_PATH_OR_URL_RE = re.compile(r"(?:[A-Za-z]:[\\/]\S*|https?://\S*|file:///\S*)")


def compile_reference_sheet_guard(
    *,
    extra_outfit_notes: str = "",
    preserve_headroom: bool = True,
) -> str:
    """Emit the anti-sheet-leak clause for Ref2V / I2V reference images.

    The reference is read only for identity and style; the clip must open on a new full-bleed
    scene instead of reproducing the sheet. `extra_outfit_notes` is sanitized (control
    characters, URLs, and local paths removed; whitespace collapsed; capped at 240 chars).
    """
    parts = [
        "Read the reference image strictly for face, hair, eyes, outfit, accessories, lineart style, "
        "and color palette.",
        "Open directly in a full-bleed new scene.",
        "Never render the reference-sheet background, turnaround poses, or grid lines.",
    ]
    if preserve_headroom:
        parts.append("Keep full headroom above the character.")
    notes = _LOCAL_PATH_OR_URL_RE.sub(" ", str(extra_outfit_notes or ""))
    notes = "".join(ch for ch in notes if ch.isprintable())
    notes = " ".join(notes.split())[:240].strip()
    if notes:
        parts.append(f"Outfit notes: {notes}")
    return " ".join(parts)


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


_WEAK_PACING_TOKENS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bmoves?\s+slowly\b", re.IGNORECASE), "delivers heavy kinetic force"),
    (re.compile(r"\bmoving\s+slowly\b", re.IGNORECASE), "driving forward with weighted momentum"),
    (re.compile(r"\bslowly\s+moves?\b", re.IGNORECASE), "lunges with grounded inertia"),
    (re.compile(r"动得慢", re.IGNORECASE), "蓄力重压带出地面碎裂反馈"),
    (re.compile(r"动作慢", re.IGNORECASE), "重击落地引发尘土与裂纹"),
    (re.compile(r"慢慢移动", re.IGNORECASE), "沉重踏步震裂地表"),
)

_IMPACT_RE = re.compile(
    r"\b(?:impact|strike|hit|clash|punch|kick|slam|collide|collision|slash|smash|crash)\b|击中|重击|撞击|劈中|打中|格挡|震开",
    re.IGNORECASE,
)
_KNOCKBACK_RE = re.compile(
    r"\b(?:knockback|knock(?:ed)?\s+back|recoil|skid|thrown\s+back|stagger|blast(?:ed)?\s+back)\b|击退|倒飞|后退|震退|滑退|弹开",
    re.IGNORECASE,
)
_SLOW_MO_MA_RE = re.compile(
    r"\b(?:slow[- ]?mo(?:tion)?|bullet[- ]?time|ma\s+vacuum|time\s+freeze|vacuum\s+hold)\b|慢动作|子弹时间|真空停顿|静止一拍",
    re.IGNORECASE,
)


def compile_kinetic_action_beats(
    action_beats: Sequence[str | Mapping[str, Any]],
    *,
    total_duration_s: float = 6.0,
    beat_duration_s: float = 1.25,
    surface_material: str = "cracked stone",
) -> dict[str, Any]:
    """Compile kinetic action choreography beats with strict anime fight-physics guardrails.

    Enforces:
      - 1.0-1.5s beat slicing (clamped to valid band when total_duration_s >= 1.0)
      - same-beat impact + knockback pairing (never deferring knockback to the next beat)
      - weight-via-destruction rewriting stripping weak tokens ('moves slowly' / '动得慢')
      - max 1 slow-mo + Ma vacuum beat per sequence
      - explicit open mid-exchange freedom window preserving kinetic spontaneity
    """
    dur = max(0.5, float(total_duration_s))
    if not math.isfinite(dur):
        raise ValueError("total_duration_s must be finite")
    step = max(1.0, min(1.5, float(beat_duration_s)))
    if dur < 1.0:
        n_slices = 1
        durations = [round(dur, 3)]
    else:
        n_slices = max(1, int(round(dur / step)))
        while dur / n_slices > 1.5 and n_slices < 120:
            n_slices += 1
        while n_slices > 1 and dur / n_slices < 1.0:
            n_slices -= 1
        base = round(dur / n_slices, 3)
        durations = [base] * n_slices
        # Adjust final slice within [1.0, 1.5] when feasible so sum matches total_duration_s.
        diff = round(dur - sum(durations), 3)
        if 1.0 <= durations[-1] + diff <= 1.5:
            durations[-1] = round(durations[-1] + diff, 3)

    src_list = list(action_beats) if action_beats else [{"action": "quick exchange across close range"}]
    raw_items: list[dict[str, Any]] = []
    for idx in range(len(durations)):
        entry = src_list[idx % len(src_list)]
        if isinstance(entry, Mapping):
            raw_items.append(dict(entry))
        else:
            raw_items.append({"action": str(entry or "")})

    # Identify slow-mo + Ma vacuum candidates; retain at most 1 (prefer explicit climax/middle beat).
    slow_candidates: list[int] = []
    for idx, item in enumerate(raw_items):
        txt = str(item.get("action") or item.get("description") or "")
        wants_slow = bool(item.get("slow_mo", False) or item.get("ma_vacuum", False) or _SLOW_MO_MA_RE.search(txt))
        if wants_slow:
            slow_candidates.append(idx)
    kept_slow_idx: int | None = None
    if slow_candidates:
        kept_slow_idx = next(
            (i for i in slow_candidates if bool(raw_items[i].get("is_climax", False))),
            slow_candidates[len(slow_candidates) // 2],
        )

    stripped_tokens: list[str] = []
    destruction_replacements: list[dict[str, Any]] = []
    compiled: list[dict[str, Any]] = []
    cursor = 0.0
    surface = str(surface_material or "ground").strip()

    for idx, b_dur in enumerate(durations):
        item = raw_items[idx]
        orig_text = str(item.get("action") or item.get("description") or "").strip()
        text = orig_text
        beat_stripped: list[str] = []
        for pat, repl in _WEAK_PACING_TOKENS:
            for m in pat.finditer(text):
                beat_stripped.append(m.group(0))
            if pat.search(text):
                weight_cue = f"{repl} (weight via destruction: shards and dust burst from {surface})"
                text = pat.sub(weight_cue, text)
                destruction_replacements.append({
                    "beat_index": idx,
                    "surface": surface,
                    "destruction_cue": weight_cue,
                })
        stripped_tokens.extend(beat_stripped)

        is_impact = bool(item.get("has_impact", False) or _IMPACT_RE.search(text))
        has_knockback = bool(item.get("has_knockback", False) or _KNOCKBACK_RE.search(text))
        if is_impact and not has_knockback:
            text = f"{text}; same-beat knockback skid cracks {surface} instantly"
            has_knockback = True

        slow_allowed = (kept_slow_idx is not None and idx == kept_slow_idx)
        raw_slow = bool(idx in slow_candidates)
        if raw_slow and not slow_allowed:
            text = _SLOW_MO_MA_RE.sub("full-speed on-1s snap", text)

        start_s = round(cursor, 3)
        end_s = round(cursor + b_dur, 3)
        cursor = end_s
        compiled.append({
            "beat_index": idx,
            "start_s": start_s,
            "end_s": end_s,
            "duration_s": round(b_dur, 3),
            "action_prompt": " ".join(text.split()),
            "has_impact": is_impact,
            "has_knockback": has_knockback,
            "same_beat_impact_knockback": (not is_impact) or has_knockback,
            "slow_mo_ma_vacuum": slow_allowed,
            "slow_mo_downgraded": bool(raw_slow and not slow_allowed),
            "stripped_weak_tokens": beat_stripped,
            "in_freedom_window": False,
        })

    # Open mid-exchange freedom window spanning central beat(s) without micromanaging micro-moves.
    if len(compiled) >= 3:
        w_start_i = max(1, len(compiled) // 3)
        w_end_i = min(len(compiled) - 2, max(w_start_i, (2 * len(compiled)) // 3 - 1))
    else:
        w_start_i = 0
        w_end_i = len(compiled) - 1
    for i in range(w_start_i, w_end_i + 1):
        compiled[i]["in_freedom_window"] = True

    freedom_window = {
        "start_beat_index": w_start_i,
        "end_beat_index": w_end_i,
        "start_s": compiled[w_start_i]["start_s"],
        "end_s": compiled[w_end_i]["end_s"],
        "beat_indices": list(range(w_start_i, w_end_i + 1)),
        "directive": "open_choreography_unconstrained: preserve footwork rhythm and impact clarity while letting mid-exchange transitions breathe",
    }

    payload = {
        "beat_count": len(compiled),
        "total_duration_s": round(sum(durations), 3),
        "surface_material": surface,
        "beats": compiled,
        "slow_mo_ma_beat_count": sum(1 for b in compiled if b["slow_mo_ma_vacuum"]),
        "max_slow_mo_ma_beats": 1,
        "stripped_weak_tokens": stripped_tokens,
        "weight_destruction_replacements": destruction_replacements,
        "mid_exchange_freedom_window": freedom_window,
    }
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


@dataclass(frozen=True)
class EnvironmentPanoramaSpec:
    """Architecture-agnostic 360-degree equirectangular environment anchor contract.

    Enables consistent multi-angle background crops across shots without binding to any
    non-commercial model weights or proprietary runtime.
    """

    panorama_id: str
    resolution_px: tuple[int, int] = (2048, 1024)
    projection: str = "equirectangular_360"
    fov_range_deg: tuple[float, float] = (35.0, 90.0)
    horizon_pitch_deg: float = 0.0
    anchor_lighting_kelvin: int = 5200
    yaw_anchors_deg: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)
    scene_description: str = ""
    license_policy: str = "architecture_agnostic_zero_nc_weights"
    architecture_agnostic: bool = True

    def __post_init__(self) -> None:
        if not str(self.panorama_id or "").strip():
            raise ValueError("panorama_id must be non-empty.")
        w, h = int(self.resolution_px[0]), int(self.resolution_px[1])
        if w <= 0 or h <= 0 or w != 2 * h:
            raise ValueError(f"Equirectangular panorama requires 2:1 aspect (width == 2 * height), got {self.resolution_px!r}.")
        f_min, f_max = float(self.fov_range_deg[0]), float(self.fov_range_deg[1])
        if not (math.isfinite(f_min) and math.isfinite(f_max) and 10.0 <= f_min <= f_max <= 150.0):
            raise ValueError(f"Invalid fov_range_deg: {self.fov_range_deg!r}")
        if not math.isfinite(float(self.horizon_pitch_deg)) or not (-89.0 <= float(self.horizon_pitch_deg) <= 89.0):
            raise ValueError(f"Invalid horizon_pitch_deg: {self.horizon_pitch_deg!r}")
        if not (1500 <= int(self.anchor_lighting_kelvin) <= 15000):
            raise ValueError(f"Invalid anchor_lighting_kelvin: {self.anchor_lighting_kelvin!r}")
        if not self.architecture_agnostic:
            raise ValueError("EnvironmentPanoramaSpec must remain architecture_agnostic=True.")
        if "non-commercial" in self.license_policy.lower() or "cc-by-nc" in self.license_policy.lower():
            raise ValueError("NC license policy rejected for EnvironmentPanoramaSpec.")

    def crop_for_camera(
        self,
        yaw_deg: float,
        pitch_deg: float = 0.0,
        fov_deg: float = 55.0,
    ) -> dict[str, Any]:
        """Compute normalized equirectangular crop window for a target camera angle."""
        yaw = float(yaw_deg) % 360.0
        pitch = max(-85.0, min(85.0, float(pitch_deg) - float(self.horizon_pitch_deg)))
        f_min, f_max = float(self.fov_range_deg[0]), float(self.fov_range_deg[1])
        fov = max(f_min, min(f_max, float(fov_deg)))
        u_center = yaw / 360.0
        v_center = 0.5 - (pitch / 180.0)
        w_frac = fov / 360.0
        h_frac = min(1.0, (fov * (9.0 / 16.0)) / 180.0)
        res = {
            "panorama_id": self.panorama_id,
            "yaw_deg": round(yaw, 2),
            "pitch_deg": round(pitch, 2),
            "fov_deg": round(fov, 2),
            "u_center": round(u_center, 4),
            "v_center": round(max(0.0, min(1.0, v_center)), 4),
            "width_frac": round(w_frac, 4),
            "height_frac": round(h_frac, 4),
            "pixel_box": [
                int(round(max(0.0, u_center - w_frac * 0.5) * self.resolution_px[0])),
                int(round(max(0.0, v_center - h_frac * 0.5) * self.resolution_px[1])),
                int(round(min(1.0, u_center + w_frac * 0.5) * self.resolution_px[0])),
                int(round(min(1.0, v_center + h_frac * 0.5) * self.resolution_px[1])),
            ],
        }
        json.dumps(res, ensure_ascii=False, allow_nan=False)
        return res

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "panorama_id": self.panorama_id,
            "equirectangular_aspect": "2:1",
            "resolution_px": [int(self.resolution_px[0]), int(self.resolution_px[1])],
            "projection": self.projection,
            "fov_range_deg": [round(float(self.fov_range_deg[0]), 2), round(float(self.fov_range_deg[1]), 2)],
            "horizon_pitch_deg": round(float(self.horizon_pitch_deg), 2),
            "anchor_lighting_kelvin": int(self.anchor_lighting_kelvin),
            "yaw_anchors_deg": [round(float(y) % 360.0, 2) for y in self.yaw_anchors_deg],
            "scene_description": self.scene_description,
            "license_policy": self.license_policy,
            "architecture_agnostic": self.architecture_agnostic,
            "crop_slots": [self.crop_for_camera(y) for y in self.yaw_anchors_deg],
        }
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


def _hex_to_rgb_sat(hex_color: str) -> tuple[float, float]:
    """Return (luma_0_255, hsv_saturation_0_1) for a #RRGGBB color string."""
    raw = str(hex_color or "").strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(c * 2 for c in raw)
    if len(raw) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in raw):
        raise ValueError(f"Invalid hex color: {hex_color!r}")
    r, g, b = int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    mx = max(r, g, b)
    mn = min(r, g, b)
    sat = 0.0 if mx == 0 else (mx - mn) / float(mx)
    return luma, sat


_REQUIRED_TURNAROUND_VIEWS: tuple[str, ...] = ("front", "side", "three_quarter")


@dataclass(frozen=True)
class PropTurnaroundSpec:
    """Neutral-grey 3-view turnaround contract for hero props, helmets, and uniforms."""

    prop_id: str
    display_name: str
    views: tuple[str, ...] = _REQUIRED_TURNAROUND_VIEWS
    background_hex: str = "#808080"
    bind_to_keyframe_and_video: bool = True
    material_notes: str = ""
    scale_ref_cm: float = 20.0
    allow_text_labels: bool = False

    def __post_init__(self) -> None:
        if not str(self.prop_id or "").strip():
            raise ValueError("prop_id must be non-empty.")
        norm_views = tuple(str(v).strip().lower() for v in self.views if str(v).strip())
        missing = [v for v in _REQUIRED_TURNAROUND_VIEWS if v not in norm_views]
        if missing:
            raise ValueError(f"PropTurnaroundSpec requires views {_REQUIRED_TURNAROUND_VIEWS}; missing {missing}")
        luma, sat = _hex_to_rgb_sat(self.background_hex)
        if sat > 0.08 or not (90.0 <= luma <= 170.0):
            raise ValueError(
                f"background_hex must be neutral mid-grey (sat<=0.08, luma 90..170), got {self.background_hex!r} "
                f"(sat={sat:.3f}, luma={luma:.1f})"
            )
        if not (math.isfinite(float(self.scale_ref_cm)) and float(self.scale_ref_cm) > 0.0):
            raise ValueError(f"scale_ref_cm must be finite and > 0, got {self.scale_ref_cm!r}")
        if self.allow_text_labels:
            raise ValueError("PropTurnaroundSpec forbids overlaid text labels on reference sheets.")

    def to_prompt_clause(self) -> str:
        raw = (
            f"Prop turnaround sheet for {self.display_name} ({self.prop_id}): "
            f"three orthographic views ({', '.join(self.views)}) on flat neutral grey {self.background_hex} backdrop, "
            f"scale reference {float(self.scale_ref_cm):g} cm"
            + (f", material: {self.material_notes.strip()}" if self.material_notes.strip() else "")
        )
        return sanitize_negative_space_prompt(raw)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "prop_id": self.prop_id,
            "display_name": self.display_name,
            "views": list(self.views),
            "background_hex": self.background_hex,
            "bind_to_keyframe_and_video": bool(self.bind_to_keyframe_and_video),
            "material_notes": self.material_notes,
            "scale_ref_cm": round(float(self.scale_ref_cm), 2),
            "allow_text_labels": False,
            "prompt_clause": self.to_prompt_clause(),
        }
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


_TELEPORT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:teleports?|cuts?\s+to|flash\s+cut\s+to|suddenly\s+appears?\s+in|then\s+switches?\s+location)\b", re.IGNORECASE),
    re.compile(r"瞬间转移|突然出现在|画面切到|场景切换到|镜头切换到|转眼来到"),
)

_EMPTY_SCALE_ADJECTIVES_RE = re.compile(
    r"\b(?:huge|giant|massive|colossal|enormous|gigantic|humongous)\b|巨大|庞大|巨型|超级大",
    re.IGNORECASE,
)


def validate_one_shot_one_intent(
    shot_spec: Mapping[str, Any] | ShotDesign,
    *,
    max_recommended_duration_s: float = 5.5,
) -> dict[str, Any]:
    """Ensure one ~5s shot carries a single continuous physical trajectory without teleport cuts."""
    if isinstance(shot_spec, ShotDesign):
        intents = [shot_spec.camera_motivation] if shot_spec.camera_motivation.strip() else []
        locations: list[str] = []
        action_text = " ".join([shot_spec.staging.midground_action, shot_spec.camera_motivation])
        dur_s = 5.0
    elif isinstance(shot_spec, Mapping):
        raw_intents = shot_spec.get("intents")
        if isinstance(raw_intents, Sequence) and not isinstance(raw_intents, (str, bytes)):
            intents = [str(x).strip() for x in raw_intents if str(x).strip()]
        elif shot_spec.get("intent"):
            intents = [str(shot_spec.get("intent")).strip()]
        else:
            intents = []
        raw_locs = shot_spec.get("locations")
        if isinstance(raw_locs, Sequence) and not isinstance(raw_locs, (str, bytes)):
            locations = [str(x).strip() for x in raw_locs if str(x).strip()]
        else:
            loc = str(shot_spec.get("location") or "").strip()
            locations = [loc] if loc else []
        action_text = " ".join(
            str(shot_spec.get(k) or "") for k in ("action", "description", "trajectory", "intent", "prompt")
        )
        dur_s = float(shot_spec.get("duration_s", 5.0) or 5.0)
    else:
        raise TypeError("shot_spec must be a Mapping or ShotDesign.")

    issues: list[str] = []
    teleport_hits: list[str] = []
    for pat in _TELEPORT_PATTERNS:
        for m in pat.finditer(action_text):
            teleport_hits.append(m.group(0))
    if len(intents) > 1:
        issues.append(f"multiple_intents:{len(intents)}>1")
    if len(locations) > 1:
        issues.append(f"multiple_locations:{len(locations)}>1")
    if teleport_hits:
        issues.append(f"teleport_or_cut_token:{','.join(dict.fromkeys(teleport_hits))}")
    if dur_s > float(max_recommended_duration_s) and len(intents) > 1:
        issues.append("duration_exceeds_single_intent_budget")

    valid = len(issues) == 0
    result = {
        "valid": valid,
        "passed": valid,
        "intent_count": max(1, len(intents)) if action_text.strip() else len(intents),
        "location_count": len(locations),
        "duration_s": round(dur_s, 3),
        "max_recommended_duration_s": round(float(max_recommended_duration_s), 3),
        "teleport_risks": list(dict.fromkeys(teleport_hits)),
        "issues": issues,
        "directive": "single_continuous_physical_trajectory" if valid else "split_into_separate_shots",
    }
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


def enforce_monumental_scale_ratio(
    description: str = "",
    *,
    foreground_height_ratio: float = 0.12,
    palette: Sequence[str] = ("#3E454C", "#8A8174", "#C9B89D"),
    max_foreground_ratio: float = 0.12,
    max_saturation: float = 0.40,
) -> dict[str, Any]:
    """Replace empty scale adjectives with <=0.12 foreground ratio + 3-color desaturated palette."""
    raw_ratio = float(foreground_height_ratio)
    cap_ratio = float(max_foreground_ratio)
    if not (math.isfinite(raw_ratio) and raw_ratio > 0.0 and math.isfinite(cap_ratio) and 0.01 <= cap_ratio <= 0.5):
        raise ValueError("Invalid scale ratio bounds.")
    enforced_ratio = min(raw_ratio, cap_ratio)
    ratio_clamped = raw_ratio > cap_ratio

    pal = [str(c).strip().upper() for c in palette if str(c).strip()]
    pal_issues: list[str] = []
    saturations: list[float] = []
    if len(pal) != 3:
        pal_issues.append(f"palette_requires_3_colors:got_{len(pal)}")
    for hx in pal:
        _, sat = _hex_to_rgb_sat(hx)
        saturations.append(round(sat, 4))
        if sat > float(max_saturation):
            pal_issues.append(f"palette_oversaturated:{hx}:{sat:.2f}>{max_saturation:.2f}")

    stripped_adjs = list(dict.fromkeys(m.group(0) for m in _EMPTY_SCALE_ADJECTIVES_RE.finditer(str(description or ""))))
    cleaned = _EMPTY_SCALE_ADJECTIVES_RE.sub("", str(description or ""))
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.;")
    scale_clause = (
        f"foreground figure occupies {enforced_ratio:.0%} of frame height against distant architecture; "
        f"disciplined 3-color desaturated palette ({', '.join(pal[:3])})"
    )
    compiled = f"{cleaned}. {scale_clause}." if cleaned else f"{scale_clause}."
    result = {
        "input_ratio": round(raw_ratio, 4),
        "enforced_ratio": round(enforced_ratio, 4),
        "max_foreground_ratio": round(cap_ratio, 4),
        "ratio_clamped": ratio_clamped,
        "palette": pal,
        "palette_saturations": saturations,
        "palette_compliant": len(pal_issues) == 0,
        "palette_issues": pal_issues,
        "stripped_adjectives": stripped_adjs,
        "prompt_clause": compiled,
    }
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


INTERACTIVE_LENS_MOVES: dict[str, dict[str, str]] = {
    "lens_tap_recoil": {
        "move_id": "lens_tap_recoil",
        "motion_clause": "fingertip taps the front glass edge triggering a crisp brief backward optical recoil before settling level",
        "recommended_post_cut": "impact_micro_shake",
    },
    "foot_over_lens_hard_cut": {
        "move_id": "foot_over_lens_hard_cut",
        "motion_clause": "sole swings smoothly across the foreground lens plane creating a full-frame dark wipe",
        "recommended_post_cut": "hard_cut_on_occlusion",
    },
    "palm_cover_blackout": {
        "move_id": "palm_cover_blackout",
        "motion_clause": "open palm closes smoothly toward the lens axis until frame turns matte dark",
        "recommended_post_cut": "blackout_match_cut",
    },
    "fisheye_peek_in": {
        "move_id": "fisheye_peek_in",
        "motion_clause": "subject leans closely into a wide 16mm-feel barrel curvature peering inquisitively toward the center axis",
        "recommended_post_cut": "snap_cut_to_normal_focal",
    },
    "finger_frame_gesture": {
        "move_id": "finger_frame_gesture",
        "motion_clause": "both hands form an open rectangular gesture close to the lens framing the distant subject cleanly",
        "recommended_post_cut": "aperture_match_cut",
    },
}


def compile_interactive_lens_beat(
    move_name: str,
    *,
    subject: str = "character",
    duration_s: float = 1.5,
    motivation: str = "",
) -> dict[str, Any]:
    """Compile one interactive-lens camera beat (positive phrasing, zero HUD/subtitle leaks)."""
    key = str(move_name or "").strip().lower()
    if key not in INTERACTIVE_LENS_MOVES:
        raise ValueError(f"Unknown interactive lens move {move_name!r}; expected one of {tuple(INTERACTIVE_LENS_MOVES)}")
    dur = max(0.4, min(5.0, float(duration_s)))
    if not math.isfinite(dur):
        raise ValueError("duration_s must be finite.")
    meta = INTERACTIVE_LENS_MOVES[key]
    subj = str(subject or "character").strip()
    raw_prompt = f"{subj}: {meta['motion_clause']}" + (f"; motivation: {motivation.strip()}" if motivation.strip() else "")
    clean_prompt = sanitize_negative_space_prompt(raw_prompt)
    payload = {
        "move_id": key,
        "subject": subj,
        "duration_s": round(dur, 3),
        "recommended_post_cut": meta["recommended_post_cut"],
        "ai_prompt": clean_prompt,
        "ai_prompt_hud_excluded": True,
        "positive_phrasing_only": True,
    }
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


def validate_multishot_i2v_anchor_policy(
    blocks: Sequence[Any],
    init_image_paths: Sequence[Any] | Mapping[Any, Any],
    *,
    allow_unanchored_t2v: bool = False,
) -> dict[str, Any]:
    """Enforce keyframe-anchored I2V across multi-shot character scenes (no unanchored T2V splices)."""
    if isinstance(blocks, (str, bytes)):
        raise ValueError("blocks must be a sequence of shot blocks, not str/bytes")
    block_list = list(blocks or ())
    if isinstance(init_image_paths, (str, bytes)):
        raise ValueError("init_image_paths must be a sequence or mapping, not str/bytes")

    unanchored_indices: list[int] = []
    if isinstance(init_image_paths, Mapping):
        for i, blk in enumerate(block_list):
            bid = getattr(blk, "block_id", blk.get("block_id") if isinstance(blk, Mapping) else None)
            cand = init_image_paths.get(i)
            if cand is None and bid is not None:
                cand = init_image_paths.get(bid)
            if cand is None or not str(cand).strip():
                unanchored_indices.append(i)
    else:
        anchor_list = list(init_image_paths or ())
        for i in range(len(block_list)):
            cand = anchor_list[i] if i < len(anchor_list) else None
            if cand is None or not str(cand).strip():
                unanchored_indices.append(i)

    is_multishot = len(block_list) >= 2
    fail = is_multishot and len(unanchored_indices) > 0 and (not bool(allow_unanchored_t2v))
    defect_codes = ["unanchored_t2v_splice"] if fail else []
    result = {
        "passed": not fail,
        "unanchored_indices": unanchored_indices,
        "defect_codes": defect_codes,
        "block_count": len(block_list),
        "anchored_count": len(block_list) - len(unanchored_indices),
        "allow_unanchored_t2v": bool(allow_unanchored_t2v),
    }
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


__all__ = [
    "ActorBlockingBox",
    "ColorScriptCue",
    "EnvironmentPanoramaSpec",
    "FLAT_2D_UNSAFE_MOVES",
    "INTERACTIVE_LENS_MOVES",
    "PropTurnaroundSpec",
    "RHYTHM_TEMPLATES",
    "STUDIO_CLEAN_MAX_REFERENCES",
    "ShotDesign",
    "StagingPlanes",
    "VALID_SHOT_MODES",
    "VALID_SHOT_SCALES",
    "compile_interactive_lens_beat",
    "compile_kinetic_action_beats",
    "compile_optics_prompt_clause",
    "compile_reference_sheet_guard",
    "enforce_monumental_scale_ratio",
    "export_planned_hold_windows",
    "plan_depth_parallax_spec",
    "plan_directorial_shots",
    "resolve_studio_clean_profile",
    "sanitize_negative_space_prompt",
    "validate_axis_180_continuity",
    "validate_multishot_i2v_anchor_policy",
    "validate_one_shot_one_intent",
]
