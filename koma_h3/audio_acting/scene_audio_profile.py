"""Scene acoustic profile inference and continuous blueprint-to-preset synthesis.

Apache-2.0. Pure stdlib + `koma_h3.contracts_types`; zero heavy top-level imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

from koma_h3.audio_acting.adr_dsp import AcousticPreset
from koma_h3.contracts_types import SceneAudioBlueprint


def _finite_float(val: Any, default: float) -> float:
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return float(default)
    return fv if math.isfinite(fv) else float(default)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _has_any(text_low: str, tokens: Sequence[str]) -> bool:
    return any(tok in text_low for tok in tokens)


def infer_scene_audio_profile(
    wish_text: str,
    scene_context: str,
    bpm: float | None,
    duration_s: float,
    blocks: Sequence[Any],
) -> dict[str, Any]:
    """Infer continuous acoustic room, score, foley, and Ma silence parameters from scene cues."""
    blob = f"{wish_text} {scene_context}".lower()
    dur = max(0.5, _finite_float(duration_s, 10.0))

    if _has_any(blob, ("庙", "殿", "祠", "堂", "天庭", "法院", "站厅", "大厅", "temple", "hall", "court", "cathedral", "shrine", "concourse")):
        space_kind, t60, wet, bright_db, pan = "temple_hall", 0.88, 0.24, -1.0, 0.0
    elif _has_any(blob, ("雨", "伞", "站台", "雨棚", "rain", "umbrella", "platform")):
        space_kind, t60, wet, bright_db, pan = "sheltered_canopy", 0.29, 0.11, -2.0, -0.14
    elif _has_any(blob, ("天台", "屋顶", "山顶", "旷野", "海边", "街", "森林", "风", "rooftop", "street", "outdoor", "forest", "harbor", "wind")):
        space_kind, t60, wet, bright_db, pan = "outdoor_rooftop", 0.19, 0.08, -2.2, 0.04
    elif _has_any(blob, ("耳语", "贴近", "特写", "whisper", "intimate", "closeup")):
        space_kind, t60, wet, bright_db, pan = "intimate_closeup", 0.14, 0.06, -1.2, -0.04
    else:
        space_kind, t60, wet, bright_db, pan = "small_room", 0.31, 0.12, -0.9, -0.06

    if _has_any(blob, ("明亮", "清晨", "阳光", "温暖", "咖啡", "bright", "morning", "warm", "sunny")):
        bright_db = _clamp(bright_db + 0.7, -6.0, 4.0)
        wet = _clamp(wet + 0.015, 0.02, 0.40)
    elif _has_any(blob, ("阴暗", "悬疑", "夜", "暗", "noir", "dark", "shadow", "midnight", "gloom")):
        bright_db = _clamp(bright_db - 0.8, -6.0, 4.0)
        t60 = _clamp(t60 + 0.05, 0.05, 2.5)

    if _has_any(blob, ("讨封", "黄鼠狼", "怪谈", "讽刺", "雷公", "财神", "民间", "folk", "satire", "ghost", "weasel")):
        bgm_mood, default_bpm, bgm_key = "wry_folk_satire", 96.0, "D minor"
        instruments = ("pizzicato_strings", "bamboo_flute_pad", "soft_woodblock")
    elif _has_any(blob, ("追逐", "赛博", "雷", "爆发", "悬疑", "战斗", "机甲", "chase", "cyber", "thunder", "thriller", "action")):
        bgm_mood, default_bpm, bgm_key = "taut_kinetic", 118.0, "C minor"
        instruments = ("warm_bass_pulse", "muted_taiko", "dark_string_pad")
    elif _has_any(blob, ("温暖", "清晨", "面包", "咖啡", "治愈", "日常", "搞笑", "warm", "cozy", "cafe", "comedy", "morning")):
        bgm_mood, default_bpm, bgm_key = "playful_warm", 104.0, "G major"
        instruments = ("plucked_acoustic", "warm_electric_piano", "soft_brush")
    elif _has_any(blob, ("雨", "孤独", "告别", "晚自习", "站台", "忧郁", "rain", "quiet", "melancholy", "farewell")):
        bgm_mood, default_bpm, bgm_key = "tender_melancholic", 72.0, "F major"
        instruments = ("felt_piano", "muted_cello_pad", "warm_rhodes")
    else:
        bgm_mood, default_bpm, bgm_key = "reflective_cinematic", 86.0, "A minor"
        instruments = ("warm_piano_pad", "soft_cello", "gentle_pulse")

    resolved_bpm = _finite_float(bpm, default_bpm) if bpm is not None else default_bpm
    if resolved_bpm <= 0.0:
        resolved_bpm = default_bpm

    cue_kinds: list[tuple[str, float]] = []
    cue_rules = (
        (("木鱼", "讨封", "庙", "殿", "怪谈", "祠", "temple", "shrine", "folk", "woodblock"), "woodblock_tap", -16.0),
        (("雷", "闪电", "thunder", "lightning"), "distant_thud", -15.0),
        (("咖啡", "杯", "桌", "茶", "cafe", "cup", "tea", "coffee"), "cup_ceramic_tap", -17.0),
        (("纸", "书", "信", "卷轴", "paper", "scroll", "book", "letter"), "paper_rustle", -18.0),
        (("站台", "走", "石阶", "走廊", "platform", "hall", "step", "corridor", "street"), "footstep_soft", -18.0),
        (("门", "窗", "锁", "latch", "door", "window"), "latch_click", -17.0),
    )
    for tokens, kind_name, gain_db in cue_rules:
        if _has_any(blob, tokens):
            cue_kinds.append((kind_name, gain_db))

    foley_cues: list[dict[str, Any]] = []
    if cue_kinds and dur >= 0.8:
        block_times: list[float] = []
        cursor = 0.0
        for blk in blocks:
            b_dur = _finite_float(
                blk.get("duration_s", 0.0) if isinstance(blk, Mapping) else getattr(blk, "duration_s", 0.0),
                0.0,
            )
            if 0.15 <= cursor < dur - 0.15:
                block_times.append(cursor)
            cursor += max(0.0, b_dur)
        if not block_times:
            count = min(len(cue_kinds) + 1, 3)
            block_times = [dur * ((i + 1) / float(count + 1)) for i in range(count)]
        for idx, t_s in enumerate(block_times[:4]):
            kind_name, gain_db = cue_kinds[idx % len(cue_kinds)]
            foley_cues.append({
                "time_s": round(_clamp(t_s, 0.1, max(0.1, dur - 0.1)), 3),
                "kind": kind_name,
                "gain_db": round(gain_db, 2),
                "contact_surface": space_kind,
            })

    ma_pockets: list[dict[str, Any]] = []
    if dur >= 1.6:
        p1_start = round(dur * 0.44, 3)
        p1_end = round(min(dur - 0.1, p1_start + min(0.45, dur * 0.08)), 3)
        if p1_end > p1_start:
            ma_pockets.append({"start_s": p1_start, "end_s": p1_end, "reason": "mid_act_breath"})
    if dur >= 6.0:
        p2_start = round(dur * 0.80, 3)
        p2_end = round(min(dur - 0.1, p2_start + 0.42), 3)
        if p2_end > p2_start:
            ma_pockets.append({"start_s": p2_start, "end_s": p2_end, "reason": "closing_button_hold"})

    return {
        "scene_summary": (wish_text or scene_context or space_kind).strip()[:140],
        "acoustic_space_kind": space_kind,
        "room_t60_s": round(t60, 4),
        "wet_mix": round(wet, 4),
        "brightness_db": round(bright_db, 3),
        "stereo_pan": round(pan, 4),
        "bgm_mood": bgm_mood,
        "bgm_bpm": round(resolved_bpm, 2),
        "bgm_key": bgm_key,
        "bgm_instruments": instruments,
        "foley_cues": tuple(foley_cues),
        "ma_pockets": tuple(ma_pockets),
    }


def synthesize_scene_acoustic_preset(blueprint: SceneAudioBlueprint) -> AcousticPreset:
    """Build a continuous, scene-specific `AcousticPreset` directly from a `SceneAudioBlueprint`."""
    space = blueprint.acoustic_space_kind.lower()
    if "hall" in space or "temple" in space or "concourse" in space:
        peaking_hz, peaking_db, high_shelf_hz, bandpass = 3350.0, -2.1, 10800.0, (220.0, 6200.0)
    elif "outdoor" in space or "rooftop" in space or "wind" in space:
        peaking_hz, peaking_db, high_shelf_hz, bandpass = 3650.0, -2.5, 10400.0, (260.0, 5600.0)
    elif "closeup" in space or "whisper" in space:
        peaking_hz, peaking_db, high_shelf_hz, bandpass = 3700.0, -1.9, 11800.0, (250.0, 5800.0)
    else:
        peaking_hz, peaking_db, high_shelf_hz, bandpass = 3550.0, -2.3, 11200.0, (240.0, 6100.0)

    scale = _clamp(blueprint.room_t60_s / 0.25, 0.5, 3.8)
    taps = (
        (round(12.0 * scale, 1), 0.56),
        (round(23.0 * scale, 1), 0.40),
        (round(37.0 * scale, 1), 0.26),
    )
    return AcousticPreset(
        name=f"dynamic_{blueprint.acoustic_space_kind}",
        peaking_hz=peaking_hz,
        peaking_db=peaking_db,
        peaking_q=1.4,
        high_shelf_hz=high_shelf_hz,
        high_shelf_db=_clamp(blueprint.brightness_db, -6.0, 3.0),
        early_taps_ms=taps,
        t60_s=float(blueprint.room_t60_s),
        bandpass_hz=bandpass,
        wet_mix=float(blueprint.wet_mix),
        default_pan=float(_clamp(blueprint.stereo_pan, -1.0, 1.0)),
    )


__all__ = ["infer_scene_audio_profile", "synthesize_scene_acoustic_preset"]
