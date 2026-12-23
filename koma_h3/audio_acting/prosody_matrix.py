"""Deterministic 10-condition prosody & delivery regression matrix (Apache-2.0)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import re
from typing import Any

from koma_h3.audio_acting.audio_common import MASTER_SAMPLE_RATE_HZ
from koma_h3.audio_acting.spoken_delivery import (
    rewrite_line_for_spoken_delivery,
    smooth_emotion_arc,
    spoken_meaning_kept,
)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def build_prosody_regression_matrix(
    *,
    language: str = "zh",
    speaker_id: str = "synth_char",
    base_f0_band_hz: tuple[float, float] = (110.0, 185.0),
) -> list[dict[str, Any]]:
    """Build a 10-condition deterministic prosody & delivery regression matrix."""
    use_zh = str(language or "zh").lower().startswith("zh")
    clean_sid = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", str(speaker_id or "synth_char")).strip("_") or "synth_char"
    f_lo, f_hi = float(base_f0_band_hz[0]), float(base_f0_band_hz[1])
    soft_b = (_clamp(f_lo * 0.95, 40.0, 560.0), _clamp(f_hi * 0.94, 52.0, 600.0))
    bright_b = (_clamp(f_lo * 1.03, 40.0, 560.0), _clamp(f_hi * 1.07, 52.0, 600.0))
    specs = (
        ("neutral_declarative", "neutral_core", "neutral", "", "桌上的怀表还停在三点十分。" if use_zh else "The pocket watch on the table stopped at three ten.", False, True, (f_lo, f_hi)),
        ("warm_comfort_soft", "soft_intimate", "warm", "soft", "别急，你先坐下来歇一口气。" if use_zh else "Take your time, sit down and catch your breath.", False, True, soft_b),
        ("bright_playful_lift", "bright_expressive", "playful", "brisk", "这一回真的走通了，快来看看。" if use_zh else "That finally clicked into place, come take a look.", False, True, bright_b),
        ("question_rising_curiosity", "neutral_core", "curious", "", "你看这根秒针，是不是比刚才快了一点？" if use_zh else "Did that second hand just jump ahead of ours?", False, True, (f_lo, f_hi)),
        ("hesitation_breath_pause", "soft_intimate", "shy", "unhurried", "我其实刚才就想提醒你了。" if use_zh else "I almost told you before we walked in.", False, True, soft_b),
        ("low_mood_safety_valve", "soft_intimate", "bright", "", "我真的好累，感觉这次要搞砸了。" if use_zh else "I am exhausted and feel like I ruined this.", False, False, soft_b),
        ("decelerate_twist_turn", "neutral_core", "surprise", "decelerate", "不对，先动的是墙上那道影子。" if use_zh else "Wait, the shadow on the wall moved first.", True, True, (f_lo, f_hi)),
        ("rapid_short_bursts", "bright_expressive", "neutral", "", "好的。行。没问题。" if use_zh else "Okay. Sure. Got it.", False, True, bright_b),
        ("dangling_colon_cleanup", "neutral_core", "calm", "", "记住这个顺序：" if use_zh else "Remember this step:", False, True, (f_lo, f_hi)),
        ("long_multiclause_breath", "neutral_core", "calm", "", "把抽屉里的旧钥匙拿出来放在桌角。等门外那阵风停下来，我们再打开看看。" if use_zh else "Set the worn brass key beside the lamp on the desk. Once the draft eases outside, we can check the lock.", False, True, (f_lo, f_hi)),
    )
    lang_tag = "zh" if use_zh else "en"
    matrix = [
        {
            "index": idx, "condition_id": cid, "speaker_id": clean_sid, "register": reg,
            "emotion": emo, "cadence_hint": cad, "language": lang_tag, "raw_text": raw_txt,
            "rewritten_text": rewrite_line_for_spoken_delivery(raw_txt, emotion=emo, cadence_hint=cad, language=lang_tag),
            "expect_hard_jump": hard_j, "allow_brighten": allow_b,
            "expected_f0_band_hz": [round(band[0], 2), round(band[1], 2)],
            "expected_pause_range": [0.06, 0.55], "synthetic_only": True,
        }
        for idx, (cid, reg, emo, cad, raw_txt, hard_j, allow_b, band) in enumerate(specs)
    ]
    json.dumps(matrix, ensure_ascii=False, allow_nan=False)
    return matrix


def run_prosody_regression_matrix(
    matrix: Sequence[Mapping[str, Any]] | None = None,
    *,
    synth_fn: Any = None,
    language: str = "zh",
    speaker_id: str = "synth_char",
    base_f0_band_hz: tuple[float, float] = (110.0, 185.0),
    sample_rate: int = MASTER_SAMPLE_RATE_HZ,
) -> dict[str, Any]:
    """Execute deterministic 10-condition prosody & delivery regression checks."""
    from koma_h3.audio_acting.audition_scorer import score_ssr_audition_take

    items = list(matrix) if matrix is not None else build_prosody_regression_matrix(
        language=language, speaker_id=speaker_id, base_f0_band_hz=base_f0_band_hz,
    )
    smoothed_arc = smooth_emotion_arc(
        [
            {
                "block_id": f"cond_{i:02d}",
                "emotion": str(c.get("emotion", "neutral")),
                "role": "twist" if c.get("expect_hard_jump") else "dialogue",
                "pattern_interrupt": bool(c.get("expect_hard_jump", False)),
            }
            for i, c in enumerate(items)
        ],
        max_step_delta=0.35,
    ) if items else []
    results: list[dict[str, Any]] = []
    for idx, cond in enumerate(items):
        cid, raw_txt = str(cond.get("condition_id", f"cond_{idx:02d}")), str(cond.get("raw_text", ""))
        emo, cad, lng = str(cond.get("emotion", "neutral")), str(cond.get("cadence_hint", "")), str(cond.get("language", language))
        rewritten = rewrite_line_for_spoken_delivery(raw_txt, emotion=emo, cadence_hint=cad, language=lng)
        checks: dict[str, bool] = {
            "meaning_kept": spoken_meaning_kept(raw_txt, rewritten),
            "em_dash_bounded": rewritten.count("——") <= 1,
            "idempotent": rewritten == rewrite_line_for_spoken_delivery(rewritten, emotion=emo, cadence_hint=cad, language=lng),
        }
        if not bool(cond.get("allow_brighten", True)):
            checks["low_mood_not_brightened"] = "！" not in rewritten and "!" not in rewritten
        if cid == "rapid_short_bursts":
            checks["short_burst_pause_throttled"] = "……" not in rewritten and "..." not in rewritten
        if cid == "dangling_colon_cleanup":
            checks["dangling_colon_resolved"] = not rewritten.endswith(("：", ":"))
        if cid == "long_multiclause_breath":
            checks["long_sentence_breath_added"] = "……" in rewritten or "..." in rewritten
        if idx < len(smoothed_arc) and bool(cond.get("expect_hard_jump", False)):
            checks["hard_jump_preserved"] = bool(smoothed_arc[idx]["hard_jump_preserved"])

        audio_summary: dict[str, Any] | None = None
        if callable(synth_fn):
            out_a = synth_fn(dict(cond))
            wav_a, sr_a = out_a if (isinstance(out_a, tuple) and len(out_a) == 2) else (out_a, sample_rate)
            band_raw = cond.get("expected_f0_band_hz") or base_f0_band_hz
            ssr = score_ssr_audition_take(
                wav_a, int(sr_a), expected_f0_band_hz=(float(band_raw[0]), float(band_raw[1])),
                target_register=str(cond.get("register", "neutral_core")), band_is_base=False,
                expected_text=raw_txt, take_id=cid,
            )
            checks["audio_hard_gates"] = bool(ssr["passed_hard_gates"])
            audio_summary = {
                "tier": ssr["tier"], "total_score": ssr["total_score"],
                "passed_hard_gates": ssr["passed_hard_gates"],
                "intelligibility_passed": bool(ssr["intelligibility"]["passed"]) if ssr.get("intelligibility") else None,
            }
        results.append({"index": idx, "condition_id": cid, "passed": all(checks.values()), "rewritten_text": rewritten, "checks": checks, "audio": audio_summary})

    passed_count = sum(1 for r in results if r["passed"])
    report = {
        "mode": "audio_and_text_matrix" if callable(synth_fn) else "deterministic_text_and_arc",
        "total_conditions": len(results), "passed_count": passed_count,
        "all_passed": bool(results) and passed_count == len(results), "biometric_clones": 0, "results": results,
    }
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return report


__all__ = ["build_prosody_regression_matrix", "run_prosody_regression_matrix"]
