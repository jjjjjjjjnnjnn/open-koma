# SPDX-License-Identifier: Apache-2.0
"""Static catalogs, aliases, and fallback entries for MotionLexicon (pure stdlib)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

STUDIO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEXICON_PATH = STUDIO_ROOT / "config" / "motion_prompt_lexicon.json"

NEURAL_VIDEO_PACKS: frozenset[str] = frozenset({"camera", "camera2", "photo", "artstyle"})
CODE_RENDER_PACKS: frozenset[str] = frozenset({"motion", "motion2", "diagram"})
EXCLUDED_WEB_PACKS: frozenset[str] = frozenset({"ui", "lp", "lp2", "lp3"})

_CN_ALIASES: dict[str, str] = {
    "推镜头": "dolly-in",
    "推进镜头": "dolly-in",
    "慢推": "dolly-in",
    "拉镜头": "pull-back",
    "后拉镜头": "pull-back",
    "希区柯克变焦": "dolly-zoom-vertigo",
    "眩晕镜头": "dolly-zoom-vertigo",
    "滑动变焦": "dolly-zoom-vertigo",
    "跟拍": "tracking-shot",
    "横移跟拍": "tracking-shot",
    "追踪镜头": "tracking-shot",
    "逆光": "backlighting",
    "背光": "backlighting",
    "轮廓光": "rim-light",
    "边缘光": "rim-light",
    "摇镜头": "pan",
    "水平摇镜头": "pan",
    "横摇": "pan",
    "垂直摇镜头": "tilt",
    "俯仰摇镜头": "tilt",
    "竖摇": "tilt",
    "焦点转移": "rack-focus",
    "移焦": "rack-focus",
    "拉焦": "rack-focus",
    "甩镜头": "whip-pan",
    "快摇转场": "whip-pan",
    "手持": "handheld",
    "手持摄影": "handheld",
    "荷兰角": "dutch-angle",
    "倾斜构图": "dutch-angle",
    "环绕镜头": "orbit-arc-shot",
    "弧形运镜": "orbit-arc-shot",
    "升镜头": "crane-up",
    "定格": "freeze-frame",
    "跳切": "jump-cut",
    "匹配剪辑": "match-cut",
    "长镜头": "long-take",
    "过肩镜头": "over-the-shoulder",
    "低角度": "low-angle",
    "仰拍": "low-angle",
    "高角度": "high-angle",
    "俯拍": "high-angle",
    "剪影": "silhouette",
    "散景": "bokeh",
    "低调光": "low-key",
    "蓝调时刻": "blue-hour",
    "黄金时刻": "golden-hour",
}

_BUILTIN_FALLBACK_ENTRIES: tuple[dict[str, Any], ...] = (
    {"id": "025", "pack": "camera", "slug": "pan", "category": "camera-movement", "domain": "neural_video",
     "name": {"en": "Pan", "ja": "パン", "zh-Hans": "水平摇镜头"},
     "meaning": {"en": "Turn the camera left or right from a fixed spot", "ja": "定点からカメラを左右に振る", "zh-Hans": "相机原地左右水平转动"},
     "ask": {"en": "Slow horizontal pan across the scene.", "ja": "カメラをゆっくり水平パン。", "zh-Hans": "相机原地缓慢水平摇镜头。"},
     "optical_summary_en": "Turn the camera left or right from a fixed spot"},
    {"id": "026", "pack": "camera", "slug": "tilt", "category": "camera-movement", "domain": "neural_video",
     "name": {"en": "Tilt", "ja": "ティルト", "zh-Hans": "垂直摇镜头"},
     "meaning": {"en": "Turn the camera up or down from a fixed spot", "ja": "定点からカメラを上下に振る", "zh-Hans": "相机原地上下垂直转动"},
     "ask": {"en": "Slow tilt up from the floor to the subject.", "ja": "床から被写体へティルトアップ。", "zh-Hans": "相机从地面缓慢垂直摇至主体。"},
     "optical_summary_en": "Turn the camera up or down from a fixed spot"},
    {"id": "027", "pack": "camera", "slug": "dolly-in", "category": "camera-movement", "domain": "neural_video",
     "name": {"en": "Dolly in", "ja": "ドリーイン", "zh-Hans": "推镜头"},
     "meaning": {"en": "Move the camera toward the subject", "ja": "カメラごと被写体に近づく", "zh-Hans": "相机整体向主体靠近"},
     "ask": {"en": "Slow dolly in toward her face; move the camera, do not zoom.", "ja": "人物の顔へゆっくりドリーイン。", "zh-Hans": "缓慢推镜头靠近她的脸，移动相机，不要变焦。"},
     "optical_summary_en": "Move the camera toward the subject"},
    {"id": "029", "pack": "camera", "slug": "tracking-shot", "category": "camera-movement", "domain": "neural_video",
     "name": {"en": "Tracking shot", "ja": "トラッキング", "zh-Hans": "跟拍"},
     "meaning": {"en": "Move the camera alongside a moving subject", "ja": "動く被写体と並んでカメラを動かす", "zh-Hans": "相机随移动主体同步平移"},
     "ask": {"en": "Keep pace beside the walking character in a tracking shot.", "ja": "歩く人物に並んでトラッキング。", "zh-Hans": "保持与行走角色同速跟拍。"},
     "optical_summary_en": "Move the camera alongside a moving subject"},
    {"id": "033", "pack": "camera", "slug": "rack-focus", "category": "camera-movement", "domain": "neural_video",
     "name": {"en": "Rack focus", "ja": "ラックフォーカス", "zh-Hans": "焦点转移"},
     "meaning": {"en": "Shift sharp focus from foreground to background or vice versa", "ja": "ピントを手前から奥（または逆）へ移す", "zh-Hans": "焦点在前景与背景主体间平滑切换"},
     "ask": {"en": "Rack focus from the wet glass to the character behind it.", "ja": "濡れたガラスから奥の人物へラックフォーカス。", "zh-Hans": "焦点从雨滴玻璃转移到后方人物。"},
     "optical_summary_en": "Shift sharp focus from foreground to background or vice versa"},
    {"id": "043", "pack": "camera", "slug": "whip-pan", "category": "transitions", "domain": "neural_video",
     "name": {"en": "Whip pan", "ja": "ホイップパン", "zh-Hans": "甩镜头转场"},
     "meaning": {"en": "Fast horizontal camera whip with directional motion blur", "ja": "素早い横パンによるモーションブラー切り替え", "zh-Hans": "快速水平甩动产生方向性模糊转场"},
     "ask": {"en": "Cut to the next frame via a crisp horizontal whip pan.", "ja": "ホイップパンで次のカットへ切り替える。", "zh-Hans": "通过利落的水平甩镜头转场切换至下一镜。"},
     "optical_summary_en": "Fast horizontal camera whip with directional motion blur"},
    {"id": "097", "pack": "photo", "slug": "backlighting", "category": "light-time", "domain": "neural_video",
     "name": {"en": "Backlighting", "ja": "逆光", "zh-Hans": "逆光"},
     "meaning": {"en": "Strong light source placed behind the subject", "ja": "被写体の背後から当てる強い光", "zh-Hans": "主光源位于主体正后方"},
     "ask": {"en": "Use cool backlighting behind the subject.", "ja": "被写体の背後から逆光を当てる。", "zh-Hans": "在主体后方使用冷色逆光。"},
     "optical_summary_en": "Strong light source placed behind the subject"},
    {"id": "098", "pack": "photo", "slug": "rim-light", "category": "light-time", "domain": "neural_video",
     "name": {"en": "Rim light", "ja": "リムライト", "zh-Hans": "轮廓光"},
     "meaning": {"en": "Edge light tracing the subject silhouette from behind", "ja": "被写体の輪郭を背後から縁取る光", "zh-Hans": "从侧后方勾勒主体边缘的光线"},
     "ask": {"en": "Trace the hair and shoulders with a crisp rim light.", "ja": "髪と肩をシャープなリムライトで縁取る。", "zh-Hans": "用清晰轮廓光勾勒发丝与肩线。"},
     "optical_summary_en": "Edge light tracing the subject silhouette from behind"},
)

_BUILTIN_SUPPLEMENTARY_ENTRIES: tuple[dict[str, Any], ...] = (
    {"id": "sup-001", "pack": "camera", "slug": "pull-back", "category": "camera-movement", "domain": "neural_video",
     "name": {"en": "Pull back", "ja": "プルバック", "zh-Hans": "拉镜头"},
     "meaning": {"en": "Move the camera smoothly backward away from the subject", "ja": "カメラを被写体から後ろへ引く", "zh-Hans": "相机整体平滑向后退离主体"},
     "ask": {"en": "Slow pull back from the prop to reveal the wider room.", "ja": "小物から部屋全体が見えるまでゆっくりプルバック。", "zh-Hans": "从道具缓慢拉镜头退开，展现完整空间环境。"},
     "optical_summary_en": "Move the camera smoothly backward away from the subject to reveal surrounding context"},
)

MURCH_CUT_PRIORITIES: tuple[str, ...] = (
    "emotion",
    "story",
    "rhythm",
    "eye_trace",
    "two_d_plane",
    "three_d_continuity",
)

_AUDIO_CUT_SMASH_TOKENS: frozenset[str] = frozenset({
    "whip-pan", "smash-cut", "speed-ramp", "crash-zoom", "jump-cut", "match-cut",
})
_AUDIO_CUT_JCUT_TOKENS: frozenset[str] = frozenset({
    "dolly-in", "rack-focus", "over-the-shoulder", "establishing-shot", "pov-shot", "extreme-close-up", "insert-shot",
})
_AUDIO_CUT_LCUT_TOKENS: frozenset[str] = frozenset({
    "pull-back", "crane-up", "pan", "tilt", "long-take", "locked-off-shot", "tracking-shot", "follow-shot", "freeze-frame",
})
