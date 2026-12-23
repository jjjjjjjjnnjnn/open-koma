"""Spoken syllable budgeting, ending register parity, audio stream checks & source priors.

Apache-2.0. Pure stdlib; reuses canonical syllable counter from `audio_common.py`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

from koma_h3.audio_acting.audio_common import count_spoken_syllables

_SPEECH_RATE_BOUNDS: dict[str, tuple[float, float, float]] = {
    "zh": (2.2, 5.2, 3.8),
    "ja": (3.5, 8.0, 5.6),
    "en": (2.4, 5.5, 3.8),
    "de": (2.2, 5.0, 3.5),
}


def compute_adaptive_silence_threshold(
    loudnorm_input_thresh_db: float,
    margin_db: float = 0.0,
) -> float:
    """Compute adaptive silence gate from FFmpeg loudnorm `input_thresh`."""
    base, margin = float(loudnorm_input_thresh_db), float(margin_db)
    if not (math.isfinite(base) and math.isfinite(margin)):
        raise ValueError("loudnorm_input_thresh_db and margin_db must be finite")
    return round(max(-120.0, min(0.0, base + margin)), 4)


def check_spoken_syllable_budget(
    text: str,
    duration_s: float,
    lang: str = "zh",
) -> dict[str, Any]:
    """Check whether spoken text fits naturally inside `duration_s` for `lang`."""
    clean = str(text or "").strip()
    dur = float(duration_s)
    lang_key = str(lang or "zh").strip().lower().split("-")[0]
    if lang_key not in _SPEECH_RATE_BOUNDS:
        lang_key = "en"
    min_rate, max_rate, target_rate = _SPEECH_RATE_BOUNDS[lang_key]

    if not (math.isfinite(dur) and dur > 0.0):
        return {
            "lang": lang_key, "syllable_count": 0, "duration_s": 0.0, "syllables_per_s": 0.0,
            "min_rate": min_rate, "max_rate": max_rate, "recommended_min_duration_s": 0.0,
            "within_budget": False, "overflow_syllables": 0, "status": "invalid_duration",
        }
    if not clean:
        return {
            "lang": lang_key, "syllable_count": 0, "duration_s": round(dur, 4), "syllables_per_s": 0.0,
            "min_rate": min_rate, "max_rate": max_rate, "recommended_min_duration_s": 0.0,
            "within_budget": True, "overflow_syllables": 0, "status": "empty",
        }

    syllables = count_spoken_syllables(clean, lang=lang_key)
    rate = float(syllables) / dur
    overflow = max(0, syllables - max(1, int(math.floor(max_rate * dur))))
    min_dur = float(syllables) / max_rate if syllables > 0 else 0.0
    if rate > max_rate:
        status, ok = "too_fast", False
    elif rate < min_rate and dur >= 1.2:
        status, ok = "too_slow", False
    else:
        status, ok = "ok", True
    return {
        "lang": lang_key, "syllable_count": int(syllables), "duration_s": round(dur, 4),
        "syllables_per_s": round(rate, 4), "min_rate": min_rate, "max_rate": max_rate,
        "target_rate": target_rate, "recommended_min_duration_s": round(min_dur, 4),
        "within_budget": ok, "overflow_syllables": int(overflow), "status": status,
    }


def check_ending_form_parity(text: str, expected_form: str) -> dict[str, Any]:
    """Validate sentence-ending register or punctuation parity against `expected_form`."""
    raw = str(text or "").strip()
    stripped = raw.rstrip("。！？!?…「」』\"'）) ")
    exp = str(expected_form or "").strip().lower()
    if not raw:
        return {"text": raw, "expected_form": exp, "detected_form": "empty", "parity_ok": False, "matched_markers": [], "reason": "empty_text"}

    ja_keigo = ("でございます", "いたします", "ございます", "申し上げます", "いただけますか")
    ja_polite = ("でした", "ました", "ません", "ですか", "ますね", "ですね", "ますよ", "ですよ", "です", "ます")
    ja_casual = ("だよ", "だね", "だぜ", "だな", "かな", "かも", "じゃん", "だろう", "するよ", "ないよ", "だよな")
    zh_polite = ("您", "请问", "麻烦您", "谢谢您", "吗？", "吧？")
    matched: list[str] = []

    if exp in ("formal", "keigo"):
        matched = [m for m in ja_keigo if stripped.endswith(m)]
        detected = "keigo" if matched else ("polite" if any(stripped.endswith(m) for m in ja_polite) else "other")
        ok = bool(matched)
    elif exp in ("polite", "desu_masu"):
        matched = [m for m in ja_polite + ja_keigo if stripped.endswith(m)]
        detected = "polite" if matched else ("casual" if any(stripped.endswith(m) for m in ja_casual) else "plain")
        ok = bool(matched)
    elif exp in ("casual", "tameguchi"):
        polite_hits = [m for m in ja_polite + ja_keigo if stripped.endswith(m)]
        if polite_hits:
            detected, matched, ok = "polite", polite_hits, False
        else:
            detected, matched, ok = "casual", [m for m in ja_casual if stripped.endswith(m)], True
    elif exp == "polite_zh":
        matched = [m for m in zh_polite if m in raw]
        detected, ok = ("polite_zh" if matched else "plain_zh"), bool(matched)
    elif exp in ("casual_zh", "plain_zh"):
        polite_hits = [m for m in ("您", "敬请", "谨此") if m in raw]
        detected, matched, ok = ("polite_zh" if polite_hits else exp), polite_hits, not bool(polite_hits)
    elif exp == "question":
        ok = raw.endswith(("?", "？"))
        detected, matched = ("question" if ok else "non_question"), ([raw[-1]] if ok else [])
    elif exp == "exclamation":
        ok = raw.endswith(("!", "！"))
        detected, matched = ("exclamation" if ok else "non_exclamation"), ([raw[-1]] if ok else [])
    elif exp == "statement":
        ok = raw.endswith((".", "。", "…")) or not raw.endswith(("?", "？", "!", "！"))
        detected = "statement" if ok else ("question" if raw.endswith(("?", "？")) else "exclamation")
        matched = [raw[-1]] if raw[-1] in ".。…" else []
    else:
        ok = raw.endswith(expected_form) or stripped.endswith(expected_form)
        detected, matched = (exp if ok else "mismatch"), ([expected_form] if ok else [])

    return {
        "text": raw, "expected_form": exp, "detected_form": detected,
        "parity_ok": ok, "matched_markers": matched, "reason": "" if ok else f"expected_{exp}_got_{detected}",
    }


def assert_audio_stream_present(
    probe_or_meta: Mapping[str, Any] | None,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Inspect ffprobe-like metadata and confirm a valid audio stream exists."""
    def _fail(reason: str) -> dict[str, Any]:
        res = {"has_audio_stream": False, "audio_stream_count": 0, "sample_rate_hz": None, "channels": None, "codec_name": None, "ok": False, "reason": reason}
        if strict:
            raise ValueError(reason)
        return res

    if not isinstance(probe_or_meta, Mapping):
        return _fail("missing_probe_metadata")
    streams = probe_or_meta.get("streams")
    if isinstance(streams, Sequence) and not isinstance(streams, (str, bytes)):
        audio_streams = [s for s in streams if isinstance(s, Mapping) and str(s.get("codec_type", "")).strip().lower() == "audio"]
        if not audio_streams:
            return _fail("no_audio_stream_in_probe")
        first = audio_streams[0]
        sr_raw, ch_raw = first.get("sample_rate"), first.get("channels")
        sr = int(sr_raw) if (isinstance(sr_raw, int) or (sr_raw is not None and str(sr_raw).isdigit())) else None
        ch = int(ch_raw) if (isinstance(ch_raw, int) or (ch_raw is not None and str(ch_raw).isdigit())) else None
        ok = (sr is None or sr > 0) and (ch is None or ch > 0)
        res = {"has_audio_stream": True, "audio_stream_count": len(audio_streams), "sample_rate_hz": sr, "channels": ch, "codec_name": str(first.get("codec_name") or "").strip() or None, "ok": ok, "reason": "" if ok else "invalid_audio_stream_params"}
        if strict and not ok:
            raise ValueError(res["reason"])
        return res

    has_flag = bool(probe_or_meta.get("has_audio", False)) or int(probe_or_meta.get("audio_streams", 0) or 0) > 0
    codec_val = str(probe_or_meta.get("audio_codec") or probe_or_meta.get("codec_name") or "").strip() or None
    sr_val = probe_or_meta.get("audio_sample_rate") or probe_or_meta.get("sample_rate_hz")
    ch_val = probe_or_meta.get("audio_channels") or probe_or_meta.get("channels")
    has_audio = has_flag or bool(codec_val)
    res = {
        "has_audio_stream": has_audio, "audio_stream_count": int(probe_or_meta.get("audio_streams", 1 if has_audio else 0) or 0),
        "sample_rate_hz": int(sr_val) if isinstance(sr_val, (int, float)) and sr_val > 0 else None,
        "channels": int(ch_val) if isinstance(ch_val, (int, float)) and ch_val > 0 else None,
        "codec_name": codec_val, "ok": has_audio, "reason": "" if has_audio else "no_audio_stream_detected",
    }
    if strict and not has_audio:
        raise ValueError(res["reason"])
    return res


def tag_sound_source_prior(signals: Mapping[str, Any] | None) -> dict[str, Any]:
    """Assign a deterministic acoustic source prior tag from lightweight signal descriptors."""
    data = dict(signals or {})
    rms_db = float(data.get("rms_dbfs", -24.0))
    voiced = max(0.0, min(1.0, float(data.get("voiced_ratio", 0.0))))
    f0_hz = float(data.get("f0_median_hz", 0.0))
    crest_db = float(data.get("crest_factor_db", 10.0))
    flatness = max(0.0, min(1.0, float(data.get("spectral_flatness", 0.3))))
    transient = max(0.0, min(1.0, float(data.get("transient_density", 0.1))))
    tonal = max(0.0, min(1.0, float(data.get("tonal_ratio", 0.2))))
    pause_r = max(0.0, min(1.0, float(data.get("pause_ratio", 0.2))))

    if not math.isfinite(rms_db) or rms_db <= -65.0:
        return {
            "prior_tag": "silence_or_unknown", "confidence": 1.0,
            "scores": {"human_voice": 0.0, "foley_contact": 0.0, "ambience_bed": 0.0, "music_score": 0.0, "silence_or_unknown": 1.0},
            "signals_used": sorted(data.keys()),
        }

    raw_scores = {
        "human_voice": max(0.0, round((0.45 if 70.0 <= f0_hz <= 450.0 else 0.0) + 0.40 * voiced + 0.15 * (1.0 - min(1.0, abs(pause_r - 0.30) / 0.35)), 4)),
        "foley_contact": max(0.0, round(0.45 * transient + 0.35 * max(0.0, min(1.0, (crest_db - 8.0) / 14.0)) + 0.20 * (1.0 - voiced), 4)),
        "ambience_bed": max(0.0, round(0.45 * flatness + 0.35 * (1.0 - transient) + 0.20 * (1.0 - voiced), 4)),
        "music_score": max(0.0, round(0.55 * tonal + 0.25 * (1.0 - flatness) + 0.20 * (1.0 - pause_r), 4)),
        "silence_or_unknown": 0.05,
    }
    winner = max(raw_scores, key=lambda k: raw_scores[k])
    total = max(1e-6, sum(raw_scores.values()))
    norm_scores = {k: round(v / total, 4) for k, v in raw_scores.items()}
    return {"prior_tag": winner, "confidence": norm_scores[winner], "scores": norm_scores, "signals_used": sorted(data.keys())}


__all__ = [
    "assert_audio_stream_present",
    "check_ending_form_parity",
    "check_spoken_syllable_budget",
    "compute_adaptive_silence_threshold",
    "tag_sound_source_prior",
]
