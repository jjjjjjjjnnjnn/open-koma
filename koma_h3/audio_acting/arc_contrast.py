# SPDX-License-Identifier: Apache-2.0
"""High-contrast line prompt planning and dramatic-arc winning take selector.

Guarantees multi-line vocal sequences pass `audit_dramatic_arc_contrast()`
(>= 2/3 non-flat axes across speech rate, active RMS loudness, and F0 median shift).
Apache-2.0. Pure stdlib + NumPy at import time (zero heavy top-level imports).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import itertools
import json
import math
from typing import Any

import numpy as np

from koma_h3.audio_acting.audio_common import count_spoken_syllables, to_mono_f64

_HIGH_CONTRAST_PROFILES: tuple[dict[str, Any], ...] = (
    {"emotion": "teasing_brisk", "pace_hint": "fast", "arousal": 0.85, "target_rms_db": -16.5, "delivery_note": "crisp energetic teasing attack with quick forward pace"},
    {"emotion": "whisper_sly", "pace_hint": "slow", "arousal": 0.25, "target_rms_db": -25.5, "delivery_note": "intimate hushed close-mic whisper with deliberate slow linger"},
    {"emotion": "panicked_burst", "pace_hint": "fast", "arousal": 0.92, "target_rms_db": -14.5, "delivery_note": "sharp startled spike with raised pitch and rapid punchy cadence"},
    {"emotion": "deadpan_calm", "pace_hint": "slow", "arousal": 0.22, "target_rms_db": -23.0, "delivery_note": "grounded low-register calm settle with unhurried pause"},
)


def build_high_contrast_line_prompts(
    lines: Sequence[Mapping[str, Any] | str],
    *,
    bible: Any = None,
    language: str = "zh",
) -> list[dict[str, Any]]:
    """Build maximally separated per-line acting prompts (rate, RMS, F0) for dramatic arcs."""
    from koma_h3.audio_acting.acting_dynamics import compile_per_line_acting_directive

    voice_bible = bible if bible is not None else {
        "age_years": 20,
        "role_archetype": "anime lead",
        "gender_register": "natural clear register",
    }
    n = len(lines)
    out: list[dict[str, Any]] = []
    for idx, entry in enumerate(lines):
        if isinstance(entry, Mapping):
            text = str(entry.get("text") or entry.get("surface_text") or "").strip()
            base_emo = str(entry.get("emotion") or "").strip()
            base_note = str(entry.get("delivery_note") or "").strip()
            pace = str(entry.get("pace_hint") or "").strip()
            arousal_in = entry.get("arousal")
        else:
            text, base_emo, base_note, pace, arousal_in = str(entry or "").strip(), "", "", "", None

        # Cycle contrasting acoustic poles (fast/loud <-> slow/whispered) across adjacent lines.
        pole = _HIGH_CONTRAST_PROFILES[idx % len(_HIGH_CONTRAST_PROFILES)]
        if n == 2 and idx == 1:
            pole = _HIGH_CONTRAST_PROFILES[1]
        emotion = base_emo or str(pole["emotion"])
        eff_pace = pace or str(pole["pace_hint"])
        eff_arousal = float(pole["arousal"]) if arousal_in is None else float(arousal_in)
        note = f"{base_note}; {pole['delivery_note']}".strip("; ") if base_note else str(pole["delivery_note"])
        directive = compile_per_line_acting_directive(
            voice_bible,
            emotion=emotion,
            delivery_note=note,
            arousal=eff_arousal,
            pace_hint=eff_pace,
            language=language,
        )
        out.append({
            "line_index": idx,
            "text": text,
            "emotion": emotion,
            "pace_hint": eff_pace,
            "arousal": round(eff_arousal, 3),
            "target_rms_dbfs": float(pole["target_rms_db"]),
            "acting_directive": directive,
        })
    json.dumps(out, ensure_ascii=False, allow_nan=False)
    return out


def _measure_take_features(wav_arr: Any, sr: int, text: str) -> dict[str, float]:
    from koma_h3.audio_acting.prosody_audit import _compute_frame_rms, audit_pcm_array
    from koma_h3.critic.thresholds import CANONICAL_MIN_F0_PITCH_IQR_ST

    mono = to_mono_f64(wav_arr)
    sr_i = max(1, int(sr))
    syllables = count_spoken_syllables(text, lang="zh") if text else 0
    audit = audit_pcm_array(mono, sr_i, min_f0_iqr_st=CANONICAL_MIN_F0_PITCH_IQR_ST)
    win, hop = max(16, int(round(sr_i * 0.020))), max(8, int(round(sr_i * 0.010)))
    frame_rms = _compute_frame_rms(mono, win, hop)
    frame_dbfs = 20.0 * np.log10(np.maximum(frame_rms, 1e-6))
    sil_db = max(-48.0, (float(np.max(frame_dbfs)) if frame_dbfs.size else -120.0) - 28.0)
    active_mask = frame_dbfs >= sil_db
    active_s = float(np.sum(active_mask)) * (float(hop) / float(sr_i))
    act_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(frame_rms[active_mask] ** 2))), 1e-6)) if bool(np.any(active_mask)) else -120.0
    rate_sps = (float(syllables) / active_s) if (syllables > 0 and active_s >= 0.08) else 0.0
    return {
        "rate_sps": rate_sps,
        "rms_db": act_db,
        "f0_hz": float(audit.f0_median_hz) if audit.voiced_frame_count >= 3 else 0.0,
        "clip_ratio": float(audit.clip_ratio),
    }


def _combo_contrast_score(feats: Sequence[dict[str, float]]) -> tuple[int, float, tuple[float, float, float]]:
    rates = [f["rate_sps"] for f in feats if f["rate_sps"] > 0.0]
    rms_vals = [f["rms_db"] for f in feats if f["rms_db"] > -110.0]
    f0s = [f["f0_hz"] for f in feats if f["f0_hz"] > 0.0]
    rate_span = (max(rates) - min(rates)) if len(rates) >= 2 else 0.0
    rms_span = (max(rms_vals) - min(rms_vals)) if len(rms_vals) >= 2 else 0.0
    f0_span_st = 12.0 * math.log2(max(f0s) / min(f0s)) if len(f0s) >= 2 and min(f0s) > 0.0 else 0.0
    non_flat = int(rate_span >= 1.0) + int(rms_span >= 3.5) + int(f0_span_st >= 2.0)
    clip_pen = sum(f["clip_ratio"] for f in feats) * 20.0
    norm_score = (rate_span / 1.0) + (rms_span / 3.5) + (f0_span_st / 2.0) - clip_pen
    return non_flat, norm_score, (rate_span, rms_span, f0_span_st)


def _greedy_or_exact_select(
    pool_feats: Sequence[Sequence[dict[str, float]]],
) -> tuple[list[int], int, float, tuple[float, float, float]]:
    total_combos = 1
    for pf in pool_feats:
        total_combos *= max(1, len(pf))
    if total_combos <= 1024:
        best_idx = [0] * len(pool_feats)
        best_key = (-1, -1e9, (0.0, 0.0, 0.0))
        for combo in itertools.product(*(range(len(pf)) for pf in pool_feats)):
            nf, sc, spans = _combo_contrast_score([pool_feats[i][c] for i, c in enumerate(combo)])
            if (nf, sc) > (best_key[0], best_key[1]):
                best_key = (nf, sc, spans)
                best_idx = list(combo)
        return best_idx, best_key[0], best_key[1], best_key[2]
    chosen = [0] * len(pool_feats)
    for _ in range(3):
        for i, pf in enumerate(pool_feats):
            best_c = chosen[i]
            best_key = _combo_contrast_score([pool_feats[j][chosen[j]] for j in range(len(pool_feats))])[:2]
            for c in range(len(pf)):
                cand = list(chosen)
                cand[i] = c
                key = _combo_contrast_score([pool_feats[j][cand[j]] for j in range(len(pool_feats))])[:2]
                if key > best_key:
                    best_key, best_c = key, c
            chosen[i] = best_c
    nf, sc, spans = _combo_contrast_score([pool_feats[j][chosen[j]] for j in range(len(pool_feats))])
    return chosen, nf, sc, spans


def select_arc_contrast_winning_takes(
    take_pools: Sequence[Sequence[tuple[np.ndarray, int]]],
    *,
    line_texts: Sequence[str] = (),
    expected_emotions: Sequence[str] = (),
) -> dict[str, Any]:
    """Select one winning take per line maximizing dramatic-arc contrast (>= 2/3 non-flat axes)."""
    from koma_h3.audio_acting.acting_dynamics import audit_dramatic_arc_contrast

    if not take_pools or any(len(pool) == 0 for pool in take_pools):
        raise ValueError("take_pools must be non-empty and every line pool must contain >= 1 take")
    texts = [str(line_texts[i] if i < len(line_texts) else "") for i in range(len(take_pools))]
    emos = [str(expected_emotions[i] if i < len(expected_emotions) else f"emo_{i}") for i in range(len(take_pools))]
    pool_feats = [
        [_measure_take_features(wav, sr, texts[i]) for wav, sr in pool]
        for i, pool in enumerate(take_pools)
    ]
    selected_idx, non_flat, norm_score, (r_span, rms_span, f0_span) = _greedy_or_exact_select(pool_feats)
    selected_wavs = [take_pools[i][selected_idx[i]] for i in range(len(take_pools))]
    arc_audit = audit_dramatic_arc_contrast(
        selected_wavs,
        texts,
        expected_emotions=emos,
        require_arc_contrast=True,
    )
    report = {
        "selected_indices": selected_idx,
        "selected_takes": selected_wavs,
        "non_flat_axes": non_flat,
        "passed": bool(arc_audit["passed"]),
        "contrast_score": round(norm_score, 4),
        "speech_rate_span_sps": round(r_span, 3),
        "active_rms_span_db": round(rms_span, 2),
        "f0_shift_span_st": round(f0_span, 3),
        "arc_audit": arc_audit,
    }
    json.dumps({k: v for k, v in report.items() if k != "selected_takes"}, ensure_ascii=False, allow_nan=False)
    return report


__all__ = [
    "build_high_contrast_line_prompts",
    "select_arc_contrast_winning_takes",
]
