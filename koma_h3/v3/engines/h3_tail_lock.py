# SPDX-License-Identifier: Apache-2.0
"""H3 tail-lock helpers: VoxCPM2 sanitization/guardrails, VAD tail trim, closure guides.

Pure stdlib at import (zero top-level heavy imports); NumPy is imported lazily inside DSP helpers.
All returned payloads are strict RFC-8259 JSON (`allow_nan=False`).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
import json
import math
import re
from typing import Any

DEFAULT_TAIL_HOLD_MS = 72.0
TAIL_HOLD_MIN_MS = 60.0
TAIL_HOLD_MAX_MS = 83.0
DEFAULT_TAIL_FLOOR_DBFS = -42.0
VOXCPM2_GUARDRAIL_DEFAULTS: dict[str, Any] = {"trim_silence_vad": True, "retry_badcase": True, "retry_badcase_max_times": 3,
                                              "retry_badcase_ratio_threshold": 6.0, "reference_only_lock": True}
_TAIL_TAG_RE = re.compile(r"\s*\[(breath|quick_breath|sigh|noise|vocalized-noise)\][\s.,!?;:，。！？；：、~—\-]*$", re.IGNORECASE)
_SPOKEN_UNSAFE_RE = re.compile(r"[*\-()（）]+")
_PARENS_RE = re.compile(r"[()（）]+")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?。！？]+")
_OPTIONAL_GUARDRAIL_KEYS = ("trim_silence_vad", "retry_badcase", "retry_badcase_max_times", "retry_badcase_ratio_threshold", "normalize", "denoise", "seed")
_PROMPT_LEAK_KEYS = ("prompt_wav_path", "prompt_text")
_PROMPT_LEAK_MSG = "VoxCPM2 H3 lock forbids prompt_wav_path/prompt_text; use reference_wav_path only to avoid 100-200ms tail leakage."

def sanitize_voxcpm2_line_for_h3(spoken_text: str, acting_instruction: str = "") -> dict[str, Any]:
    """Strip trailing breath/noise tags and unsafe chars from a VoxCPM2 lock line."""
    body, stripped = str(spoken_text or "").strip(), []
    while (match := _TAIL_TAG_RE.search(body)) is not None:
        stripped.append(match.group(1).lower())
        body = body[: match.start()].rstrip()
    stripped.reverse()
    removed_special = bool(_SPOKEN_UNSAFE_RE.search(body))
    body = " ".join(_SPOKEN_UNSAFE_RE.sub(" ", body).split())
    if not body:
        raise ValueError("VoxCPM2 spoken_text must be non-empty after H3 tail sanitization.")
    single_sentence = len([part for part in _SENTENCE_SPLIT_RE.split(body) if part.strip()]) <= 1
    payload: dict[str, Any] = {
        "spoken_text": body, "acting_instruction": " ".join(_PARENS_RE.sub(" ", str(acting_instruction or "")).split()),
        "stripped_tail_tags": stripped, "removed_special_chars": removed_special,
        "single_sentence": single_sentence, "single_sentence_recommended": not single_sentence,
    }
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload

def build_voxcpm2_guardrail_kwargs(
    text: str, *, reference_wav_path: str | None = None, seed: int | None = None, cfg_value: float = 2.0,
    inference_timesteps: int = 15, supported_params: Collection[str] | None = None,
    extra_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build VoxCPM2 generation kwargs with H3 tail-leakage guardrails enforced."""
    kwargs: dict[str, Any] = {}
    extras = {} if extra_kwargs is None else dict(extra_kwargs)
    if any(key in extras for key in _PROMPT_LEAK_KEYS):
        raise ValueError(_PROMPT_LEAK_MSG)
    kwargs.update(extras)
    kwargs.update({
        "text": str(text), "cfg_value": float(cfg_value), "inference_timesteps": int(inference_timesteps),
        "trim_silence_vad": True, "retry_badcase": True, "retry_badcase_max_times": 3, "retry_badcase_ratio_threshold": 6.0,
        "normalize": False, "denoise": False})
    if reference_wav_path: kwargs["reference_wav_path"] = str(reference_wav_path)
    if seed is not None: kwargs["seed"] = int(seed)
    if supported_params is not None:
        supported = set(supported_params)
        kwargs = {key: value for key, value in kwargs.items() if key not in _OPTIONAL_GUARDRAIL_KEYS or key in supported}
    return kwargs

def _synthesize_room_tone(shape: tuple[int, ...], sr: int, floor_dbfs: float, seed: int) -> Any:
    """Deterministic low-pass warm room tone normalized to `floor_dbfs` RMS."""
    import numpy as np

    rng = np.random.default_rng(abs(int(seed)) % (2 ** 32))
    white = rng.standard_normal(shape).astype(np.float64)
    kernel = max(2, int(round(sr * 0.0015)))
    def _boxcar(signal: Any, width: int) -> Any:
        width = min(width, max(1, signal.shape[0] - 1))
        if width <= 1 or signal.shape[0] <= 1:
            return signal
        pad = np.zeros((width,) + signal.shape[1:], dtype=np.float64)
        cs = np.cumsum(np.concatenate([pad, signal], axis=0), axis=0)
        return (cs[width:] - cs[:-width]) / float(width)
    tone = _boxcar(_boxcar(white, kernel), kernel)
    if tone.shape[0] > 1:
        tone = tone - tone.mean(axis=0, keepdims=True)
    rms = math.sqrt(float(np.mean(tone * tone)))
    if rms <= 1e-12:
        tone = white - (white.mean(axis=0, keepdims=True) if white.shape[0] > 1 else 0.0)
        rms = math.sqrt(float(np.mean(tone * tone)))
    target_rms = 10.0 ** (float(floor_dbfs) / 20.0)
    return tone * (target_rms / rms) if rms > 1e-12 else tone

def trim_guide_audio_tail_vad(
    samples: Any, sample_rate_hz: int, *, fps: float = 24.0, speech_gate_dbfs: float = -38.0,
    tail_hold_ms: float = DEFAULT_TAIL_HOLD_MS, tail_floor_dbfs: float = DEFAULT_TAIL_FLOOR_DBFS,
    fade_ms: float = 20.0, seed: int = 0,
) -> tuple[Any, dict[str, Any]]:
    """Trim guide-audio silence past speech + hold ms and lock the tail to safe room tone."""
    if isinstance(sample_rate_hz, bool) or int(sample_rate_hz) <= 0:
        raise ValueError(f"sample_rate_hz must be > 0, got {sample_rate_hz!r}")
    sr, fps_val, hold, fade = int(sample_rate_hz), float(fps), float(tail_hold_ms), float(fade_ms)
    gate, floor = float(speech_gate_dbfs), float(tail_floor_dbfs)
    if isinstance(fps, bool) or not math.isfinite(fps_val) or fps_val <= 0.0:
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    if not math.isfinite(hold) or hold < 0.0 or hold > 200.0:
        raise ValueError(f"tail_hold_ms must be finite in [0.0, 200.0], got {tail_hold_ms!r}")
    if not math.isfinite(fade) or fade < 0.0:
        raise ValueError(f"fade_ms must be finite and >= 0, got {fade_ms!r}")
    if not math.isfinite(gate) or not math.isfinite(floor):
        raise ValueError("speech_gate_dbfs and tail_floor_dbfs must be finite")

    import numpy as np
    raw = np.asarray(samples)
    if raw.ndim not in (1, 2) or (raw.ndim == 2 and raw.shape[1] < 1):
        raise ValueError("samples must be 1D mono or 2D [n_samples, channels]")
    orig_dtype = raw.dtype
    arr = np.nan_to_num(raw.astype(np.float64, copy=False), nan=0.0, posinf=1.0, neginf=-1.0)
    n_samples = int(arr.shape[0])

    speech_end_sample = 0
    if n_samples > 0:
        mono = arr.mean(axis=1) if arr.ndim == 2 else arr
        win_len, hop_len = max(1, int(round(sr * 0.020))), max(1, int(round(sr * 0.010)))
        starts = np.arange(0, n_samples, hop_len, dtype=np.int64)
        ends = np.minimum(n_samples, starts + win_len)
        cs = np.concatenate(([0.0], np.cumsum(mono * mono)))
        rms = np.sqrt(np.maximum(0.0, cs[ends] - cs[starts]) / np.maximum(1, ends - starts))
        active = np.nonzero(20.0 * np.log10(np.maximum(rms, 1e-12)) > gate)[0]
        if active.size:
            speech_end_sample = int(ends[int(active[-1])])

    cut_sample = min(n_samples, speech_end_sample + int(round(hold * sr / 1000.0)))
    processed = arr.copy()
    fade_samples = int(round(fade * sr / 1000.0))
    if cut_sample < n_samples and fade_samples > 0:
        fade_start = max(0, cut_sample - fade_samples)
        span = cut_sample - fade_start
        if span > 0:
            phase = np.pi * (np.arange(span, dtype=np.float64) + 1.0) / float(span)
            gain = 0.5 * (1.0 + np.cos(phase))
            if processed.ndim == 2:
                processed[fade_start:cut_sample, :] *= gain[:, None]
            else:
                processed[fade_start:cut_sample] *= gain

    if cut_sample < n_samples:
        tail_len = n_samples - cut_sample
        tail_shape = (tail_len, processed.shape[1]) if processed.ndim == 2 else (tail_len,)
        if floor <= -90.0:
            processed[cut_sample:] = 0.0
        else:
            tail_sig = _synthesize_room_tone(tail_shape, sr, floor - 3.5, int(seed))
            spf = max(1, int(round(sr / fps_val)))
            cap_rms = 10.0 ** ((floor - 0.5) / 20.0)
            for pos in range(0, tail_len, spf):
                seg = tail_sig[pos : pos + spf]
                s_rms = math.sqrt(float(np.mean(seg * seg)))
                if s_rms > cap_rms:
                    tail_sig[pos : pos + spf] = seg * (cap_rms / s_rms)
            processed[cut_sample:] = tail_sig

    tail_view = processed[cut_sample:]
    tail_rms_db = (
        20.0 * math.log10(max(math.sqrt(float(np.mean(tail_view * tail_view))), 1e-12)) if tail_view.size else -240.0
    )
    if tail_view.size and tail_rms_db > floor + 0.5:
        if float(np.max(np.abs(tail_view))) > 0.0:
            tail_view *= 10.0 ** ((floor - 0.05 - tail_rms_db) / 20.0)
            tail_rms_db = 20.0 * math.log10(max(math.sqrt(float(np.mean(tail_view * tail_view))), 1e-12))
        else:
            tail_rms_db = min(tail_rms_db, floor)
    if orig_dtype.kind == "f":
        processed = processed.astype(orig_dtype, copy=False)

    cut_s = cut_sample / float(sr)
    speech_end_frame = int(math.ceil(cut_s * fps_val))
    total_frames = max(1, int(round((n_samples / float(sr)) * fps_val)))
    report: dict[str, Any] = {
        "speech_end_s": round(speech_end_sample / float(sr), 6), "cut_s": round(cut_s, 6),
        "speech_end_frame": speech_end_frame, "total_frames": total_frames,
        "silent_tail_frames": max(0, total_frames - speech_end_frame), "tail_hold_ms": round(hold, 3),
        "tail_floor_dbfs": round(floor, 3), "tail_rms_dbfs_after": round(float(tail_rms_db), 3),
        "tail_trimmed": bool(cut_sample < n_samples),
    }
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return processed, report

def build_h3_tail_closure_guides(
    frame_count: int, *, speech_end_frame: int | None = None, closed_mouth_image: str = "",
    tail_silence_audio: str = "", include_terminal_anchor: bool = True,
    pin_static_image: bool = True, frame0_image: str = "",
) -> list[dict[str, Any]]:
    """Build validated MiniMaxH3AddGuide specs for closed-mouth and tail-silence closure."""
    from koma_h3.timing.temporal_grid import resolve_add_guide_frame_index
    img, aud = str(closed_mouth_image or "").strip(), str(tail_silence_audio or "").strip()
    if not pin_static_image or (img and frame0_image and img == str(frame0_image).strip()):
        img = ""
    if not img and not aud:
        return []
    total = int(frame_count)
    guides: list[dict[str, Any]] = []
    if speech_end_frame is not None:
        raw_idx = int(speech_end_frame)
        if raw_idx <= 0 or raw_idx >= total:
            raw_idx = max(1, min(total - 1, raw_idx)) if total >= 5 else raw_idx
        idx = int(resolve_add_guide_frame_index(raw_idx, total, guide_frames=1))
        guide: dict[str, Any] = {"frame_idx": idx}
        if img: guide["image"] = img
        if aud: guide["audio"] = aud
        guides.append(guide)
    if include_terminal_anchor and img:
        terminal_idx = int(resolve_add_guide_frame_index(-1, total, guide_frames=1))
        if not any(int(g.get("frame_idx", -2)) in (terminal_idx, -1) for g in guides):
            guide = {"frame_idx": -1, "image": img}
            if speech_end_frame is None and aud: guide["audio"] = aud
            guides.append(guide)
    json.dumps(guides, ensure_ascii=False, allow_nan=False)
    return guides

__all__ = [
    "DEFAULT_TAIL_FLOOR_DBFS", "DEFAULT_TAIL_HOLD_MS", "TAIL_HOLD_MAX_MS", "TAIL_HOLD_MIN_MS",
    "VOXCPM2_GUARDRAIL_DEFAULTS", "build_h3_tail_closure_guides", "build_voxcpm2_guardrail_kwargs",
    "sanitize_voxcpm2_line_for_h3", "trim_guide_audio_tail_vad",
]
