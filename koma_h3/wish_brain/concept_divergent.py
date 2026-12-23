"""K=5 structurally divergent concept generator with AI-slop cliché penalty scoring.

Optional integration with koma_h3.harness.video_blackboard when available on disk.
Zero torch imports; pure deterministic CPU logic.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Any

from koma_h3.wish_brain.intent_parser import WishSpec
from koma_h3.wish_brain.self_researcher import ResearchPrimitive
from koma_h3.wish_brain.story_room import run_story_room

_RAIN_WISH_RE = re.compile(
    r"rain|umbrella|corridor|rainy\s*station|雨夜|雨伞|撑伞|下雨|淋雨|走廊|站台|regen|schirm|korridor|雨の夜",
    re.IGNORECASE,
)

# Clean-room MIT-inspired anti-collision operators (manju-first-principles).
FIRST_PRINCIPLES_OPERATORS: dict[str, dict[str, str]] = {
    "single_axis_extremum": {
        "operator_id": "single_axis_extremum",
        "label": "Single-Axis Extremum",
        "principle": "Push one narrative or optical axis to an austere extreme while keeping all other rules grounded.",
        "anti_collision_axis": "scale_or_stillness_extremum",
    },
    "cross_axis_orthogonal_collision": {
        "operator_id": "cross_axis_orthogonal_collision",
        "label": "Cross-Axis Orthogonal Collision",
        "principle": "Collide two orthogonal staging axes so successive concepts occupy distinct structural quadrants.",
        "anti_collision_axis": "orthogonal_cue_collision",
    },
    "cross_media_physics_hybrid": {
        "operator_id": "cross_media_physics_hybrid",
        "label": "Cross-Media Physics Hybrid",
        "principle": "Borrow one physical rule from an adjacent craft medium and graft it onto flat 2D cel staging.",
        "anti_collision_axis": "adjacent_medium_physics",
    },
    "controlled_rule_break_dual_anchor": {
        "operator_id": "controlled_rule_break_dual_anchor",
        "label": "Controlled Rule Break (Dual Anchor)",
        "principle": "Break exactly one expected convention while locking two continuity anchors for readability.",
        "anti_collision_axis": "single_break_dual_anchor",
    },
}

_FIRST_PRINCIPLES_ORDER: tuple[str, ...] = tuple(FIRST_PRINCIPLES_OPERATORS.keys())


def apply_first_principles_operator(
    treatment: Mapping[str, Any],
    operator_name: str,
    *,
    seed_key: str = "",
) -> dict[str, Any]:
    """Attach a clean-room anti-collision first-principles operator spec to a treatment dict."""
    op_key = str(operator_name or "").strip()
    if op_key not in FIRST_PRINCIPLES_OPERATORS:
        valid = ", ".join(_FIRST_PRINCIPLES_ORDER)
        raise ValueError(f"Unknown first-principles operator {op_key!r}; expected one of: {valid}")
    meta_tpl = FIRST_PRINCIPLES_OPERATORS[op_key]
    out = dict(treatment)
    sig_payload = json.dumps(
        {
            "operator": op_key,
            "archetype": str(out.get("archetype") or ""),
            "physical_concept": str(out.get("physical_concept") or ""),
            "seed": str(seed_key or ""),
        },
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    )
    collision_key = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:10]
    if op_key == "single_axis_extremum":
        constraint_note = "push one focal/tempo axis to its clean extreme; hold remaining parameters steady"
    elif op_key == "cross_axis_orthogonal_collision":
        constraint_note = "pair two orthogonal sensory/narrative cues to avoid converging on prior templates"
    elif op_key == "cross_media_physics_hybrid":
        constraint_note = "graft one tactile physical rule from print/optical/stage craft onto 2D cel motion"
    else:
        constraint_note = "break exactly one convention while locking prop geometry and lighting continuity anchors"

    out["first_principles_operator"] = op_key
    out["first_principles_meta"] = {
        **meta_tpl,
        "collision_key": collision_key,
        "constraint_note": constraint_note,
        "license_origin": "clean_room_mit_manju_first_principles",
    }
    return out


@dataclass(frozen=True)
class ConceptTreatment:
    """One structurally distinct film treatment candidate."""

    treatment_id: str
    archetype: str
    title: str
    logline: str
    physical_concept: str
    visual_grammar: str
    camera_signature: str
    focal_length_mm: int
    transition_mechanic: str
    hook_design: str
    twist_design: str
    replay_anchor: str
    soundscape_anchor: str
    dialogue_seed_lines: tuple[dict[str, str], ...]
    score_breakdown: dict[str, float] = field(default_factory=dict)
    cliche_hits: tuple[str, ...] = ()
    rejected_reason: str = ""
    is_winner: bool = False
    blackboard_node_id: str = ""
    first_principles_operator: str = ""
    first_principles_meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "treatment_id": self.treatment_id,
            "archetype": self.archetype,
            "title": self.title,
            "logline": self.logline,
            "physical_concept": self.physical_concept,
            "visual_grammar": self.visual_grammar,
            "camera_signature": self.camera_signature,
            "focal_length_mm": self.focal_length_mm,
            "transition_mechanic": self.transition_mechanic,
            "hook_design": self.hook_design,
            "twist_design": self.twist_design,
            "replay_anchor": self.replay_anchor,
            "soundscape_anchor": self.soundscape_anchor,
            "dialogue_seed_lines": [dict(d) for d in self.dialogue_seed_lines],
            "score_breakdown": {k: round(float(v), 3) for k, v in self.score_breakdown.items()},
            "cliche_hits": list(self.cliche_hits),
            "rejected_reason": self.rejected_reason,
            "is_winner": self.is_winner,
            "blackboard_node_id": self.blackboard_node_id,
            "first_principles_operator": self.first_principles_operator,
            "first_principles_meta": dict(self.first_principles_meta),
        }


@dataclass(frozen=True)
class DivergentSelectionResult:
    """Output of K=5 divergent ideation, scoring, and winner selection."""

    winner: ConceptTreatment
    treatments: tuple[ConceptTreatment, ...]
    rejected_runner_ups: tuple[ConceptTreatment, ...]
    blackboard_nodes: tuple[dict[str, Any], ...] = ()
    blackboard_backend: str = "inline_dag"
    first_principles_operators_applied: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "winner": self.winner.to_dict(),
            "treatments": [t.to_dict() for t in self.treatments],
            "rejected_runner_ups": [t.to_dict() for t in self.rejected_runner_ups],
            "blackboard_nodes": list(self.blackboard_nodes),
            "blackboard_backend": self.blackboard_backend,
            "first_principles_operators_applied": list(self.first_principles_operators_applied),
        }


def _find_cliche_hits(text: str, blacklist: Sequence[str]) -> tuple[str, ...]:
    low = text.lower()
    hits: list[str] = []
    seen: set[str] = set()
    for term in blacklist:
        t = str(term).strip()
        tl = t.lower()
        if t and tl in low and tl not in seen:
            hits.append(t)
            seen.add(tl)
    return tuple(hits)


def _seed_hash(spec: WishSpec, suffix: str) -> str:
    raw = json.dumps({"wish": spec.raw_wish, "style": spec.style, "s": suffix}, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]


def _default_archetype_templates(
    spec: WishSpec,
    primitives: Sequence[ResearchPrimitive],
) -> list[dict[str, Any]]:
    primary_actor = spec.cast_ids[0] if spec.cast_ids else "akira_demo"
    secondary_actor = spec.cast_ids[1] if len(spec.cast_ids) > 1 else "ren_demo"
    prim_hint = primitives[0].abstract_pattern[:64] if primitives else "on-2s/on-3s limited-animation holds"
    is_viral = bool(spec.intent_flags.get("viral"))
    is_contest = bool(spec.intent_flags.get("contest_innovation"))
    is_rain_or_generic = bool(_RAIN_WISH_RE.search(spec.raw_wish))

    nonstd = list(spec.optical_spec.allowed_nonstandard_focals_mm) if spec.optical_spec else [21, 24, 28, 40, 65, 90]
    f_wide = 21 if 21 in nonstd else nonstd[0]
    f_tilt = 28 if 28 in nonstd else nonstd[0]
    f_obs = 65 if 65 in nonstd else nonstd[-1]
    f_tele = 90 if 90 in nonstd else nonstd[-1]
    f_mid = 40 if 40 in nonstd else 35

    if not is_rain_or_generic:
        script = run_story_room(spec)
        primary_prop = script.active_props[0] if script.active_props else "key_prop"
        dialogue_lines = tuple(
            {
                "speaker": d.speaker or primary_actor,
                "emotion": d.emotion or "calm",
                "text": d.surface_text,
            }
            for d in script.dialogue_turns
        ) or ({"speaker": primary_actor, "emotion": "calm", "text": "先看手里这个。"},)
        b_hook = script.beats[0].summary if script.beats else script.logline
        b_twist = script.beats[min(len(script.beats) - 1, script.single_climax_beat_idx)].summary if script.beats else script.logline
        b_end = script.beats[-1].summary if script.beats else script.theme_thesis
        alt_archetypes = [
            a
            for a in (
                "acoustic_first_mystery",
                "tactile_object_relay",
                "kinetic_momentum_chain",
                "telephoto_silhouette_foil",
            )
            if a != script.archetype
        ]
        # Keep exactly 5 distinct archetypes with the wish-grounded StoryRoom winner leading cleanly.
        return [
            {
                "archetype": script.archetype,
                "title": script.title,
                "logline": script.logline,
                "physical_concept": f"wish_grounded_{script.archetype}_{primary_prop}",
                "visual_grammar": f"flat cel ink linework, asymmetric framing, wish-native staging around {primary_prop}, {prim_hint}",
                "camera_signature": f"asymmetric_{f_mid}mm_motivated_story_progression",
                "focal_length_mm": f_mid,
                "transition_mechanic": "motivated_eyeline_and_object_match_cut",
                "hook_design": f"0-2.0s sudden opening hook: {b_hook}",
                "twist_design": b_twist,
                "replay_anchor": f"closing beat echoes opening {primary_prop} frame 0: {b_end}",
                "soundscape_anchor": f"clean diegetic room tone, tactile {primary_prop} foley, natural breath pauses",
                "dialogue_seed_lines": dialogue_lines,
                "wish_fit_bonus": 14.0,
            },
            {
                "archetype": alt_archetypes[0],
                "title": f"{script.title[:6]}·声画错拍版",
                "logline": f"声音先于画面半拍揭示{primary_prop}的变化，以延迟声桥推动悬念反转。",
                "physical_concept": f"delayed_acoustic_cue_around_{primary_prop}",
                "visual_grammar": "flat matte anime cel shading, off-axis framing, deep negative space, crisp shadow bands",
                "camera_signature": f"locked_asymmetric_{f_obs}mm_observation_frame",
                "focal_length_mm": f_obs,
                "transition_mechanic": "j_cut_sound_bridge_into_eyeline_cut",
                "hook_design": f"0-1.8s silence broken by crisp {primary_prop} tap before character enters",
                "twist_design": f"off-screen sound exposes hidden state of {primary_prop}",
                "replay_anchor": "final breath cue loops into opening sound tap",
                "soundscape_anchor": f"dry tactile {primary_prop} tap, soft room tone, breath pause",
                "dialogue_seed_lines": dialogue_lines,
            },
            {
                "archetype": alt_archetypes[1],
                "title": f"{script.title[:6]}·道具接力版",
                "logline": f"以{primary_prop}为轴心做极简静动对比，通过手部微动作与切镜推进潜台词。",
                "physical_concept": f"weighted_object_handoff_{primary_prop}",
                "visual_grammar": "flat hand-inked cel contours, on-3s holds punctuated by crisp on-1s gesture snaps",
                "camera_signature": f"off_center_{f_wide}mm_macro_to_shoulder_shift",
                "focal_length_mm": f_wide,
                "transition_mechanic": "object_axis_match_cut",
                "hook_design": f"0-2.0s macro insert of {primary_prop} stops mid-gesture",
                "twist_design": f"flipped angle exposes overlooked detail on {primary_prop}",
                "replay_anchor": f"closing placement returns {primary_prop} to frame 0 mark",
                "soundscape_anchor": f"close foley of {primary_prop}, cloth rustle, subtle room air",
                "dialogue_seed_lines": dialogue_lines,
            },
            {
                "archetype": alt_archetypes[2],
                "title": f"{script.title[:6]}·动能连切版",
                "logline": f"围绕{primary_prop}建立横向动势连续切镜，利用前景遮挡完成节奏翻面。",
                "physical_concept": f"parallax_wipe_velocity_around_{primary_prop}",
                "visual_grammar": "dynamic limited-animation smear frames on-2s, crisp silhouette arcs, zero airbrush haze",
                "camera_signature": f"asymmetric_{f_tilt}mm_lateral_tracking_match",
                "focal_length_mm": f_tilt,
                "transition_mechanic": "foreground_wipe_match_cut",
                "hook_design": f"0-1.6s crisp lateral whip introduces {primary_prop} in motion",
                "twist_design": "final wipe freezes momentum into deadpan stillness",
                "replay_anchor": "closing wipe momentum bridges back to opening entry",
                "soundscape_anchor": "crisp footsteps, paper flutter, sudden quiet hold",
                "dialogue_seed_lines": dialogue_lines,
            },
            {
                "archetype": "telephoto_silhouette_foil",
                "title": "霓虹慢动作特写炫技" if (is_contest or is_viral) else f"{script.title[:6]}·长焦剪影版",
                "logline": (
                    "赛博朋克霓虹光影里主角慢动作甩发独行，光斑满天飞，虚幻引擎质感镜头环绕特写。"
                    if (is_contest or is_viral)
                    else f"超长焦压缩空间纵深，仅借逆光剪影轮廓与{primary_prop}收束张力。"
                ),
                "physical_concept": (
                    "generic_neon_slow_motion_walk_cycle"
                    if (is_contest or is_viral)
                    else "compressed_telephoto_shadow_theater"
                ),
                "visual_grammar": (
                    "cyberpunk neon purple cyan glow, unreal engine bokeh overload, generic plastic 3D glossy skin, random lens flare washout, symmetrical dead-center passport framing"
                    if (is_contest or is_viral)
                    else "high-contrast flat cel silhouette, asymmetric rim light, clean negative space"
                ),
                "camera_signature": (
                    "centered_50mm_orbit_slow_motion"
                    if (is_contest or is_viral)
                    else f"compressed_{f_tele}mm_static_silhouette_hold"
                ),
                "focal_length_mm": 50 if (is_contest or is_viral) else f_tele,
                "transition_mechanic": (
                    "generic_cross_dissolve_flash"
                    if (is_contest or is_viral)
                    else "light_bar_wipe_cut"
                ),
                "hook_design": (
                    "slow fade-in walking silhouette under neon lights"
                    if (is_contest or is_viral)
                    else "0-2.1s key light narrows onto single silhouette edge"
                ),
                "twist_design": (
                    "dramatic look at camera with glowing floating particles everywhere"
                    if (is_contest or is_viral)
                    else "second silhouette shifts behind the focal frame"
                ),
                "replay_anchor": (
                    "fade to black"
                    if (is_contest or is_viral)
                    else "key slit returns to opening aperture"
                ),
                "soundscape_anchor": "quiet room air, soft step, held exhale",
                "dialogue_seed_lines": dialogue_lines,
            },
        ]

    return [
        {
            "archetype": "optical_mechanics_inversion",
            "title": "倒影里的干燥雨线",
            "logline": "积水倒影中雨滴停在半空，直到一把倾斜三十度的透明伞剪开水面，真实雨幕与倒影时间轴反向错位。",
            "physical_concept": "gravity_inverted_puddle_refraction_and_umbrella_aperture",
            "visual_grammar": f"flat cel ink linework, asymmetric lower-third composition, wet concrete cyan-slate bounce, {prim_hint}",
            "camera_signature": f"asymmetric_{f_wide}mm_low_angle_dolly_then_vertical_tilt_match",
            "focal_length_mm": f_wide,
            "transition_mechanic": "geometric_aperture_match_cut_through_puddle_edge",
            "hook_design": "0-2.0s sudden upward-falling raindrop snaps onto umbrella rib with crisp dry tap",
            "twist_design": "mid-point reveal: corridor puddle reflects tomorrow's dry chalk mark while rain pours overhead",
            "replay_anchor": "closing frame pulls back into the same puddle edge whose tilted angle exactly matches frame 0",
            "soundscape_anchor": "hollow vinyl umbrella drum, single concrete droplet echo, fluorescent ballast hum",
            "dialogue_seed_lines": (
                {"speaker": secondary_actor, "emotion": "calm", "text": "你右肩全湿了。"},
                {"speaker": primary_actor, "emotion": "restrained_tension", "text": "东南风，顺手挡一下。"},
                {"speaker": secondary_actor, "emotion": "sarcastic", "text": "风向标在楼顶，是西北风。"},
                {"speaker": primary_actor, "emotion": "whisper", "text": "下次我换左手撑。"},
                {"speaker": secondary_actor, "emotion": "calm", "text": "雨停了，线还在水里。"},
            ),
        },
        {
            "archetype": "acoustic_first_mystery",
            "title": "先到一步的关门声",
            "logline": "画面尚未动，走廊尽头的拉门声先响半秒，声音与物理动作持续错拍，揭开两人共用一把钥匙的时间差。",
            "physical_concept": "audio_preceding_cause_delayed_sliding_glass_resonance",
            "visual_grammar": "flat matte anime cel shading, off-axis corridor perspective, deep negative space left margin, crisp shadow bands",
            "camera_signature": f"locked_asymmetric_{f_obs}mm_observation_frame_with_micro_rack",
            "focal_length_mm": f_obs,
            "transition_mechanic": "j_cut_sound_bridge_into_hard_eyeline_match_cut",
            "hook_design": "0-1.8s dead silence broken by sliding door click before any character enters frame",
            "twist_design": "the footsteps arrive from behind the reflection glass while the physical corridor stays empty",
            "replay_anchor": "last breath plosive loops cleanly into the opening door click",
            "soundscape_anchor": "brass key clink, damp glass slide, restrained breathing pause, distant drainage pipe",
            "dialogue_seed_lines": (
                {"speaker": secondary_actor, "emotion": "restrained_tension", "text": "谁把门先拉开了。"},
                {"speaker": primary_actor, "emotion": "calm", "text": "卷子放在桌角了。"},
                {"speaker": secondary_actor, "emotion": "sarcastic", "text": "刚才的锁声慢了半拍。"},
                {"speaker": primary_actor, "emotion": "whisper", "text": "灯关前，别看玻璃。"},
                {"speaker": secondary_actor, "emotion": "calm", "text": "钥匙还剩最后一把。"},
            ),
        },
        {
            "archetype": "tactile_object_relay",
            "title": "三十度的偏斜账",
            "logline": "一支蓝墨笔、半张折角笔记和不断渗水的水杯依次传递，用极简日漫停顿与一次实拍感切镜讲完克制的试探。",
            "physical_concept": "condensation_ink_bleed_and_weighted_object_handoff",
            "visual_grammar": "flat hand-inked cel contours, on-3s quiet holds punctuated by sharp on-1s hand snap, cool overcast palette with single warm doorway edge",
            "camera_signature": f"intimate_off_center_{f_mid}mm_macro_to_shoulder_shift",
            "focal_length_mm": f_mid,
            "transition_mechanic": "object_axis_match_cut_blue_pen_to_rain_streak",
            "hook_design": "0-2.2s ink drop expands across folded paper edge while pen stops mid-stroke",
            "twist_design": "flipped page reveals the margin tally recorded every rain-night tilt angle for thirty days",
            "replay_anchor": "final ink cap snap resets straight onto frame 0 paper corner",
            "soundscape_anchor": "nib scratch on damp paper, cap click, ceramic cup damp drag, coat fabric rustle",
            "dialogue_seed_lines": (
                {"speaker": secondary_actor, "emotion": "calm", "text": "这一页算完了。"},
                {"speaker": primary_actor, "emotion": "calm", "text": "伞还干着，先拿走。"},
                {"speaker": secondary_actor, "emotion": "sarcastic", "text": "角标写了三十天。"},
                {"speaker": primary_actor, "emotion": "restrained_tension", "text": "你翻到背面了。"},
                {"speaker": secondary_actor, "emotion": "whisper", "text": "墨水还没干透。"},
            ),
        },
        {
            "archetype": "kinetic_momentum_chain",
            "title": "穿过三扇窗的雨步",
            "logline": "镜头贴着奔跑鞋底、翻飞书页和反光窗框连续接力，每次遮挡都是一次精准匹配剪辑，在急停时揭开无人站台。",
            "physical_concept": "parallax_window_shutter_velocity_continuity",
            "visual_grammar": "dynamic limited-animation smear frames on-2s, clean silhouette arcs, strong diagonal rain lines, zero soft airbrush blur",
            "camera_signature": f"asymmetric_{f_tilt}mm_lateral_tracking_whip_match",
            "focal_length_mm": f_tilt,
            "transition_mechanic": "foreground_pillar_wipe_match_cut_preserving_velocity",
            "hook_design": "0-1.6s sudden lateral rain splash bursts diagonally across lens edge as footsteps accelerate",
            "twist_design": "the final window wipe reveals she stopped three doors earlier while her scarf keeps moving",
            "replay_anchor": "terminal pillar wipe carries exact left-to-right momentum into opening frame",
            "soundscape_anchor": "wet rubber sole squeak, flapping notebook pages, gusts hitting sliding shutters, abrupt wind halt",
            "dialogue_seed_lines": (
                {"speaker": secondary_actor, "emotion": "urgent", "text": "别往那边跑了！"},
                {"speaker": primary_actor, "emotion": "calm", "text": "窗户没锁好。"},
                {"speaker": secondary_actor, "emotion": "urgent", "text": "第三格早空了！"},
                {"speaker": primary_actor, "emotion": "restrained_tension", "text": "风从前面吹过来。"},
                {"speaker": secondary_actor, "emotion": "calm", "text": "刚才那步声是谁。"},
            ),
        },
        {
            "archetype": "telephoto_silhouette_foil",
            "title": "霓虹雨夜慢动作独行" if (is_contest or is_viral) else "长焦孤灯剪影",
            "logline": (
                "赛博朋克霓虹雨夜里主角慢动作淋雨独行，光斑满天飞，虚幻引擎质感镜头环绕特写。"
                if (is_contest or is_viral)
                else "超长焦压缩走廊尽头唯一暖光门缝，人物只以剪影轮廓对话，极简舞台感收束悬念。"
            ),
            "physical_concept": (
                "generic_neon_puddle_walk_cycle"
                if (is_contest or is_viral)
                else "compressed_telephoto_aperture_shadow_theater"
            ),
            "visual_grammar": (
                "cyberpunk neon rain, unreal engine glossy plastic skin, generic lens flare, centered symmetry portrait"
                if (is_contest or is_viral)
                else "high-contrast flat cel silhouette, asymmetric edge lighting, restrained negative space"
            ),
            "camera_signature": (
                "centered_50mm_orbit_slow_motion"
                if (is_contest or is_viral)
                else f"compressed_{f_tele}mm_static_silhouette_hold"
            ),
            "focal_length_mm": 50 if (is_contest or is_viral) else f_tele,
            "transition_mechanic": (
                "generic_cross_dissolve_flash"
                if (is_contest or is_viral)
                else "light_bar_wipe_cut"
            ),
            "hook_design": (
                "slow fade-in walking silhouette under neon lights"
                if (is_contest or is_viral)
                else "0-2.1s fluorescent tube snaps off leaving one narrow amber doorway slit"
            ),
            "twist_design": (
                "dramatic look at camera with glowing floating particles everywhere"
                if (is_contest or is_viral)
                else "second shadow steps out from inside the locked doorframe"
            ),
            "replay_anchor": (
                "fade to black"
                if (is_contest or is_viral)
                else "amber slit widens back into the opening lamp flicker"
            ),
            "soundscape_anchor": "distant thunder hum, door latch click, quiet breath",
            "dialogue_seed_lines": (
                {"speaker": primary_actor, "emotion": "calm", "text": "你终于来了。"},
                {"speaker": secondary_actor, "emotion": "calm", "text": "灯一直开着。"},
                {"speaker": primary_actor, "emotion": "whisper", "text": "关掉吧。"},
                {"speaker": secondary_actor, "emotion": "calm", "text": "影子没动。"},
                {"speaker": primary_actor, "emotion": "whisper", "text": "因为我站在这里。"},
            ),
        },
    ]


def _score_treatment(raw: Mapping[str, Any], spec: WishSpec) -> tuple[dict[str, float], tuple[str, ...]]:
    corpus = " ".join(
        str(raw.get(k) or "")
        for k in (
            "title",
            "logline",
            "physical_concept",
            "visual_grammar",
            "camera_signature",
            "transition_mechanic",
            "hook_design",
            "twist_design",
            "replay_anchor",
        )
    )
    blacklist = list(spec.cliche_blacklist)
    if spec.optical_spec:
        blacklist.extend(spec.optical_spec.forbidden_ai_plastic_terms)
    cliche_hits = _find_cliche_hits(corpus, blacklist)

    focal = int(raw.get("focal_length_mm") or 50)
    nonstd = set(spec.optical_spec.allowed_nonstandard_focals_mm) if spec.optical_spec else {21, 24, 28, 40, 65, 90}
    trans = str(raw.get("transition_mechanic") or "").lower()
    vis = str(raw.get("visual_grammar") or "").lower()
    phys = str(raw.get("physical_concept") or "").lower()
    hook = str(raw.get("hook_design") or "").lower()
    replay = str(raw.get("replay_anchor") or "").lower()

    # Novelty score (0..100)
    novelty = 62.0
    if "generic" not in phys and "inversion" in phys or "refraction" in phys:
        novelty += 18.0
    elif "preceding_cause" in phys or "resonance" in phys:
        novelty += 14.0
    elif "condensation" in phys or "handoff" in phys:
        novelty += 11.0
    elif "parallax" in phys or "velocity" in phys:
        novelty += 12.0
    elif "shadow_theater" in phys:
        novelty += 9.0
    if focal in nonstd:
        novelty += 10.0
    elif focal == 50:
        novelty -= 8.0
    if "match_cut" in trans:
        novelty += 8.0
    if spec.intent_flags.get("contest_innovation") and "gravity_inverted" in phys:
        novelty += 4.0
    novelty = max(0.0, min(100.0, novelty))

    # Feasibility score on MiniMax-H3 8GB/24GB (0..100)
    feasibility = 80.0
    if "flat cel" in vis or "on-3s" in vis or "on-2s" in vis:
        feasibility += 8.0
    if "locked_asymmetric" in str(raw.get("camera_signature") or "").lower():
        feasibility += 4.0
    if "whip" in str(raw.get("camera_signature") or "").lower():
        feasibility -= 10.0
    if "slow motion" in vis or "particles everywhere" in corpus.lower():
        feasibility -= 12.0
    feasibility = max(0.0, min(100.0, feasibility))

    # Hook & retention score (0..100)
    hook_score = 60.0
    if "0-" in hook:
        hook_score += 20.0
    if any(tok in hook for tok in ("sudden", "silence broken", "expands", "splash", "snaps off")):
        hook_score += 8.0
    if "fade to black" not in replay and ("frame 0" in replay or "loops" in replay or "opening" in replay):
        hook_score += 10.0
    if spec.intent_flags.get("viral") and "0-2.0s" in hook:
        hook_score += 3.0
    if "slow fade-in" in hook:
        hook_score -= 22.0
    hook_score = max(0.0, min(100.0, hook_score))

    # Anti-slop alignment score (0..100) & explicit cliché penalty
    anti_slop = 82.0
    if "flat cel" in vis or "hand-inked" in vis or "matte anime" in vis:
        anti_slop += 10.0
    if "asymmetric" in vis or "off-center" in vis or "off-axis" in vis:
        anti_slop += 6.0
    penalty_per_hit = 18.0 if (spec.intent_flags.get("zero_ai_slop") or spec.intent_flags.get("contest_innovation")) else 10.0
    cliche_penalty = min(85.0, len(cliche_hits) * penalty_per_hit)
    anti_slop = max(0.0, min(100.0, anti_slop - cliche_penalty))

    if spec.intent_flags.get("contest_innovation"):
        w_nov, w_fea, w_hook, w_anti = 0.36, 0.18, 0.16, 0.30
    elif spec.intent_flags.get("viral"):
        w_nov, w_fea, w_hook, w_anti = 0.24, 0.20, 0.34, 0.22
    else:
        w_nov, w_fea, w_hook, w_anti = 0.25, 0.25, 0.25, 0.25

    fit_bonus = float(raw.get("wish_fit_bonus") or 0.0)
    total = max(0.0, (novelty * w_nov + feasibility * w_fea + hook_score * w_hook + anti_slop * w_anti) + fit_bonus - cliche_penalty * 0.35)
    breakdown = {
        "novelty": novelty,
        "feasibility": feasibility,
        "hook": hook_score,
        "anti_slop": anti_slop,
        "wish_fit_bonus": fit_bonus,
        "cliche_penalty": cliche_penalty,
        "total": total,
    }
    return breakdown, cliche_hits


def _record_in_blackboard(treatments: Sequence[ConceptTreatment], spec: WishSpec) -> tuple[list[dict[str, Any]], str]:
    nodes_out: list[dict[str, Any]] = []
    backend = "inline_dag"
    try:
        from koma_h3.harness import video_blackboard as vb_mod  # type: ignore[import-not-found]
    except Exception:
        vb_mod = None

    dag_obj = None
    node_cls = None
    if vb_mod is not None:
        dag_cls = getattr(vb_mod, "VideoBlackboardDAG", None)
        node_cls = getattr(vb_mod, "VideoBlackboardNode", None)
        if dag_cls is not None and node_cls is not None:
            try:
                dag_obj = dag_cls()
                backend = "koma_h3.harness.video_blackboard"
            except Exception:
                dag_obj = None

    for tr in treatments:
        payload = {
            "treatment_id": tr.treatment_id,
            "archetype": tr.archetype,
            "title": tr.title,
            "wish_hash": _seed_hash(spec, tr.treatment_id),
            "focal_length_mm": tr.focal_length_mm,
            "total": round(tr.score_breakdown.get("total", 0.0), 3),
        }
        canon = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        node_hash = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]
        record = {
            "node_id": tr.blackboard_node_id or f"concept_{tr.treatment_id}",
            "canon_hash": node_hash,
            "is_winner": tr.is_winner,
            "scores": {
                "quality": round(tr.score_breakdown.get("anti_slop", 0.0) / 100.0, 4),
                "originality": round(tr.score_breakdown.get("novelty", 0.0) / 100.0, 4),
                "identity": 1.0,
                "audio_acting": round(tr.score_breakdown.get("hook", 0.0) / 100.0, 4),
                "compute_cost": round(max(0.05, 1.0 - tr.score_breakdown.get("feasibility", 80.0) / 100.0), 4),
            },
        }
        # Register against VideoBlackboardDAG.add_node(...) when sibling module is available.
        if dag_obj is not None:
            add_fn = getattr(dag_obj, "add_node", None)
            if callable(add_fn):
                try:
                    bb_node, _ = add_fn(
                        stage="concept_divergent",
                        payload=payload,
                        objectives=record["scores"],
                        node_id=record["node_id"],
                        status="accepted" if tr.is_winner else "rejected",
                    )
                    record["canon_hash"] = str(getattr(bb_node, "canon_hash", node_hash))
                except Exception:
                    backend = "inline_dag"
        nodes_out.append(record)
    return nodes_out, backend


def generate_divergent_concepts(
    spec: WishSpec,
    *,
    research_primitives: Sequence[ResearchPrimitive] = (),
    candidate_overrides: Sequence[Mapping[str, Any]] | None = None,
    k: int = 5,
) -> DivergentSelectionResult:
    """Generate K structurally distinct treatments, penalize clichés, and pick the winner."""
    target_k = max(2, int(k))
    raw_pool = _default_archetype_templates(spec, research_primitives)
    if candidate_overrides:
        override_list = [dict(c) for c in candidate_overrides]
        raw_pool = override_list + raw_pool
    selected_raw = raw_pool[:target_k]

    scored_entries: list[tuple[float, ConceptTreatment]] = []
    operators_applied: list[str] = []
    for idx, raw_in in enumerate(selected_raw):
        chosen_op = str(raw_in.get("first_principles_operator") or "").strip()
        if chosen_op not in FIRST_PRINCIPLES_OPERATORS:
            chosen_op = _FIRST_PRINCIPLES_ORDER[idx % len(_FIRST_PRINCIPLES_ORDER)]
        raw = apply_first_principles_operator(
            raw_in,
            chosen_op,
            seed_key=_seed_hash(spec, f"op_{idx}_{raw_in.get('archetype', 'alt')}"),
        )
        operators_applied.append(chosen_op)
        tid = str(raw.get("treatment_id") or f"t{idx + 1}_{raw.get('archetype', 'alt')}")
        breakdown, hits = _score_treatment(raw, spec)
        dialogue_lines = tuple(
            {
                "speaker": str(d.get("speaker") or (spec.cast_ids[0] if spec.cast_ids else "akira_demo")),
                "emotion": str(d.get("emotion") or "calm"),
                "text": str(d.get("text") or ""),
            }
            for d in (raw.get("dialogue_seed_lines") or ())
        )
        tr = ConceptTreatment(
            treatment_id=tid,
            archetype=str(raw.get("archetype") or f"custom_{idx + 1}"),
            title=str(raw.get("title") or f"Treatment {idx + 1}"),
            logline=str(raw.get("logline") or ""),
            physical_concept=str(raw.get("physical_concept") or "custom_physical_concept"),
            visual_grammar=str(raw.get("visual_grammar") or "flat cel shading"),
            camera_signature=str(raw.get("camera_signature") or "asymmetric_28mm_frame"),
            focal_length_mm=int(raw.get("focal_length_mm") or 28),
            transition_mechanic=str(raw.get("transition_mechanic") or "match_cut"),
            hook_design=str(raw.get("hook_design") or ""),
            twist_design=str(raw.get("twist_design") or ""),
            replay_anchor=str(raw.get("replay_anchor") or ""),
            soundscape_anchor=str(raw.get("soundscape_anchor") or "diegetic ambience"),
            dialogue_seed_lines=dialogue_lines,
            score_breakdown=breakdown,
            cliche_hits=hits,
            blackboard_node_id=f"bb_{_seed_hash(spec, tid)}",
            first_principles_operator=str(raw.get("first_principles_operator") or ""),
            first_principles_meta=dict(raw.get("first_principles_meta") or {}),
        )
        scored_entries.append((breakdown["total"], tr))

    scored_entries.sort(key=lambda pair: (-pair[0], len(pair[1].cliche_hits), pair[1].treatment_id))
    winner_raw = scored_entries[0][1]
    winner_score = winner_raw.score_breakdown["total"]

    finalized: list[ConceptTreatment] = []
    rejected: list[ConceptTreatment] = []
    for idx, (_, tr) in enumerate(scored_entries):
        if idx == 0:
            win = ConceptTreatment(**{**tr.__dict__, "is_winner": True, "rejected_reason": ""})
            finalized.append(win)
        else:
            gap = winner_score - tr.score_breakdown["total"]
            if tr.cliche_hits:
                reason = f"cliche_penalty={tr.score_breakdown['cliche_penalty']:.1f} hits={list(tr.cliche_hits)}; score_gap={gap:.1f}"
            else:
                reason = f"lower_composite_score (gap={gap:.1f} vs winner {winner_raw.treatment_id})"
            rej = ConceptTreatment(**{**tr.__dict__, "is_winner": False, "rejected_reason": reason})
            finalized.append(rej)
            rejected.append(rej)

    bb_nodes, bb_backend = _record_in_blackboard(finalized, spec)
    return DivergentSelectionResult(
        winner=finalized[0],
        treatments=tuple(finalized),
        rejected_runner_ups=tuple(rejected),
        blackboard_nodes=tuple(bb_nodes),
        blackboard_backend=bb_backend,
        first_principles_operators_applied=tuple(dict.fromkeys(operators_applied)),
    )
