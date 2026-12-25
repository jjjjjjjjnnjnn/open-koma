# SPDX-License-Identifier: Apache-2.0
"""Concept treatment templates for K=5 divergent ideation (pure stdlib)."""

from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any

from koma_h3.wish_brain._intent_spec import WishSpec
from koma_h3.wish_brain.self_researcher import ResearchPrimitive
from koma_h3.wish_brain._story_room_runner import run_story_room

_RAIN_WISH_RE = re.compile(
    r"rain|umbrella|corridor|rainy\s*station|雨夜|雨伞|撑伞|下雨|淋雨|走廊|站台|regen|schirm|korridor|雨の夜",
    re.IGNORECASE,
)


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
            {"speaker": d.speaker or primary_actor, "emotion": d.emotion or "calm", "text": d.surface_text}
            for d in script.dialogue_turns
        ) or ({"speaker": primary_actor, "emotion": "calm", "text": "先看手里这个。"},)
        b_hook = script.beats[0].summary if script.beats else script.logline
        b_twist = script.beats[min(len(script.beats) - 1, script.single_climax_beat_idx)].summary if script.beats else script.logline
        b_end = script.beats[-1].summary if script.beats else script.theme_thesis
        alts = [a for a in ("acoustic_first_mystery", "tactile_object_relay", "kinetic_momentum_chain", "telephoto_silhouette_foil") if a != script.archetype]
        return [
            {
                "archetype": script.archetype, "title": script.title, "logline": script.logline,
                "physical_concept": f"wish_grounded_{script.archetype}_{primary_prop}",
                "visual_grammar": f"flat cel ink linework, asymmetric framing, wish-native staging around {primary_prop}, {prim_hint}",
                "camera_signature": f"asymmetric_{f_mid}mm_motivated_story_progression", "focal_length_mm": f_mid,
                "transition_mechanic": "motivated_eyeline_and_object_match_cut",
                "hook_design": f"0-2.0s sudden opening hook: {b_hook}", "twist_design": b_twist,
                "replay_anchor": f"closing beat echoes opening {primary_prop} frame 0: {b_end}",
                "soundscape_anchor": f"clean diegetic room tone, tactile {primary_prop} foley, natural breath pauses",
                "dialogue_seed_lines": dialogue_lines, "wish_fit_bonus": 14.0,
            },
            {
                "archetype": alts[0], "title": f"{script.title[:6]}·声画错拍版",
                "logline": f"声音先于画面半拍揭示{primary_prop}的变化，以延迟声桥推动悬念反转。",
                "physical_concept": f"delayed_acoustic_cue_around_{primary_prop}",
                "visual_grammar": "flat matte anime cel shading, off-axis framing, deep negative space, crisp shadow bands",
                "camera_signature": f"locked_asymmetric_{f_obs}mm_observation_frame", "focal_length_mm": f_obs,
                "transition_mechanic": "j_cut_sound_bridge_into_eyeline_cut",
                "hook_design": f"0-1.8s silence broken by crisp {primary_prop} tap before character enters",
                "twist_design": f"off-screen sound exposes hidden state of {primary_prop}",
                "replay_anchor": "final breath cue loops into opening sound tap",
                "soundscape_anchor": f"dry tactile {primary_prop} tap, soft room tone, breath pause",
                "dialogue_seed_lines": dialogue_lines,
            },
            {
                "archetype": alts[1], "title": f"{script.title[:6]}·道具接力版",
                "logline": f"以{primary_prop}为轴心做极简静动对比，通过手部微动作与切镜推进潜台词。",
                "physical_concept": f"weighted_object_handoff_{primary_prop}",
                "visual_grammar": "flat hand-inked cel contours, on-3s holds punctuated by crisp on-1s gesture snaps",
                "camera_signature": f"off_center_{f_wide}mm_macro_to_shoulder_shift", "focal_length_mm": f_wide,
                "transition_mechanic": "object_axis_match_cut",
                "hook_design": f"0-2.0s macro insert of {primary_prop} stops mid-gesture",
                "twist_design": f"flipped angle exposes overlooked detail on {primary_prop}",
                "replay_anchor": f"closing placement returns {primary_prop} to frame 0 mark",
                "soundscape_anchor": f"close foley of {primary_prop}, cloth rustle, subtle room air",
                "dialogue_seed_lines": dialogue_lines,
            },
            {
                "archetype": alts[2], "title": f"{script.title[:6]}·动能连切版",
                "logline": f"围绕{primary_prop}建立横向动势连续切镜，利用前景遮挡完成节奏翻面。",
                "physical_concept": f"parallax_wipe_velocity_around_{primary_prop}",
                "visual_grammar": "dynamic limited-animation smear frames on-2s, crisp silhouette arcs, zero airbrush haze",
                "camera_signature": f"asymmetric_{f_tilt}mm_lateral_tracking_match", "focal_length_mm": f_tilt,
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
                "physical_concept": "generic_neon_slow_motion_walk_cycle" if (is_contest or is_viral) else "compressed_telephoto_shadow_theater",
                "visual_grammar": (
                    "cyberpunk neon purple cyan glow, unreal engine bokeh overload, generic plastic 3D glossy skin, random lens flare washout, symmetrical dead-center passport framing"
                    if (is_contest or is_viral)
                    else "high-contrast flat cel silhouette, asymmetric rim light, clean negative space"
                ),
                "camera_signature": "centered_50mm_orbit_slow_motion" if (is_contest or is_viral) else f"compressed_{f_tele}mm_static_silhouette_hold",
                "focal_length_mm": 50 if (is_contest or is_viral) else f_tele,
                "transition_mechanic": "generic_cross_dissolve_flash" if (is_contest or is_viral) else "light_bar_wipe_cut",
                "hook_design": "slow fade-in walking silhouette under neon lights" if (is_contest or is_viral) else "0-2.1s key light narrows onto single silhouette edge",
                "twist_design": "dramatic look at camera with glowing floating particles everywhere" if (is_contest or is_viral) else "second silhouette shifts behind the focal frame",
                "replay_anchor": "fade to black" if (is_contest or is_viral) else "key slit returns to opening aperture",
                "soundscape_anchor": "quiet room air, soft step, held exhale",
                "dialogue_seed_lines": dialogue_lines,
            },
        ]

    return [
        {
            "archetype": "optical_mechanics_inversion", "title": "倒影里的干燥雨线",
            "logline": "积水倒影中雨滴停在半空，直到一把倾斜三十度的透明伞剪开水面，真实雨幕与倒影时间轴反向错位。",
            "physical_concept": "gravity_inverted_puddle_refraction_and_umbrella_aperture",
            "visual_grammar": f"flat cel ink linework, asymmetric lower-third composition, wet concrete cyan-slate bounce, {prim_hint}",
            "camera_signature": f"asymmetric_{f_wide}mm_low_angle_dolly_then_vertical_tilt_match", "focal_length_mm": f_wide,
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
            "archetype": "acoustic_first_mystery", "title": "先到一步的关门声",
            "logline": "画面尚未动，走廊尽头的拉门声先响半秒，声音与物理动作持续错拍，揭开两人共用一把钥匙的时间差。",
            "physical_concept": "audio_preceding_cause_delayed_sliding_glass_resonance",
            "visual_grammar": "flat matte anime cel shading, off-axis corridor perspective, deep negative space left margin, crisp shadow bands",
            "camera_signature": f"locked_asymmetric_{f_obs}mm_observation_frame_with_micro_rack", "focal_length_mm": f_obs,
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
            "archetype": "tactile_object_relay", "title": "三十度的偏斜账",
            "logline": "一支蓝墨笔、半张折角笔记和不断渗水的水杯依次传递，用极简日漫停顿与一次实拍感切镜讲完克制的试探。",
            "physical_concept": "condensation_ink_bleed_and_weighted_object_handoff",
            "visual_grammar": "flat hand-inked cel contours, on-3s quiet holds punctuated by sharp on-1s hand snap, cool overcast palette with single warm doorway edge",
            "camera_signature": f"intimate_off_center_{f_mid}mm_macro_to_shoulder_shift", "focal_length_mm": f_mid,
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
            "archetype": "kinetic_momentum_chain", "title": "穿过三扇窗的雨步",
            "logline": "镜头贴着奔跑鞋底、翻飞书页和反光窗框连续接力，每次遮挡都是一次精准匹配剪辑，在急停时揭开无人站台。",
            "physical_concept": "parallax_window_shutter_velocity_continuity",
            "visual_grammar": "dynamic limited-animation smear frames on-2s, clean silhouette arcs, strong diagonal rain lines, zero soft airbrush blur",
            "camera_signature": f"asymmetric_{f_tilt}mm_lateral_tracking_whip_match", "focal_length_mm": f_tilt,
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
            "logline": "赛博朋克霓虹雨夜里主角慢动作淋雨独行，光斑满天飞，虚幻引擎质感镜头环绕特写。" if (is_contest or is_viral) else "超长焦压缩走廊尽头唯一暖光门缝，人物只以剪影轮廓对话，极简舞台感收束悬念。",
            "physical_concept": "generic_neon_puddle_walk_cycle" if (is_contest or is_viral) else "compressed_telephoto_aperture_shadow_theater",
            "visual_grammar": "cyberpunk neon rain, unreal engine glossy plastic skin, generic lens flare, centered symmetry portrait" if (is_contest or is_viral) else "high-contrast flat cel silhouette, asymmetric edge lighting, restrained negative space",
            "camera_signature": "centered_50mm_orbit_slow_motion" if (is_contest or is_viral) else f"compressed_{f_tele}mm_static_silhouette_hold",
            "focal_length_mm": 50 if (is_contest or is_viral) else f_tele,
            "transition_mechanic": "generic_cross_dissolve_flash" if (is_contest or is_viral) else "light_bar_wipe_cut",
            "hook_design": "slow fade-in walking silhouette under neon lights" if (is_contest or is_viral) else "0-2.1s fluorescent tube snaps off leaving one narrow amber doorway slit",
            "twist_design": "dramatic look at camera with glowing floating particles everywhere" if (is_contest or is_viral) else "second shadow steps out from inside the locked doorframe",
            "replay_anchor": "fade to black" if (is_contest or is_viral) else "amber slit widens back into the opening lamp flicker",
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
