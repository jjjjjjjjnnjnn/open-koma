"""Canonical audio constants, WAV I/O, H3 boundary resampling, and syllable counting.

Apache-2.0. Pure stdlib + NumPy at import time; `scipy` is imported lazily strictly inside
resampling helpers. `MASTER_SAMPLE_RATE_HZ = 48000` is the single canonical master sample
rate definition repo-wide.
"""

from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path
import re
import struct
from typing import Any
import wave

import numpy as np

MASTER_SAMPLE_RATE_HZ: int = 48000
H3_BOUNDARY_SAMPLE_RATE_HZ: int = 32000

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
JA_MORA_RE = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u3400-\u4dbf\u4e00-\u9fff\u30fc]")
JA_SMALL_KANA = frozenset("ゃゅょぁぃぅぇぉャュョァィゥェォ")
LATIN_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")
VOWEL_GROUP_RE = re.compile(r"[aeiouyäöü]+", re.IGNORECASE)
DIGIT_RE = re.compile(r"\d")
ASCII_SLUG_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def lazy_scipy_signal() -> Any:
    """Import and return `scipy.signal` lazily with an actionable install hint."""
    try:
        from scipy import signal as _sig  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "scipy is required for audio DSP; install with: pip install 'open-koma[audio]'"
        ) from exc
    return _sig


class LazyScipySignal:
    """Attribute proxy that defers importing `scipy.signal` until first DSP use."""

    def __getattr__(self, name: str) -> Any:
        return getattr(lazy_scipy_signal(), name)


def sanitize_ascii_audition_slug(speaker_id: str) -> str:
    """Map any Unicode or arbitrary speaker_id to a deterministic ASCII-safe slug."""
    raw = str(speaker_id or "").strip()
    if raw and ASCII_SLUG_RE.fullmatch(raw):
        return raw
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    return f"spk_{digest}"


def to_mono_f64(samples: Any) -> np.ndarray:
    """Convert a 1D or 2D audio array into finite float64 mono."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    mono = arr.mean(axis=1) if arr.ndim == 2 else arr.reshape(-1)
    return np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0)


def to_stereo_f64(samples: Any) -> np.ndarray:
    """Convert a 1D or 2D audio array into finite float64 `[N, 2]` stereo."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if arr.ndim == 1:
        stereo = np.repeat(arr[:, None], 2, axis=1)
    elif arr.shape[1] == 1:
        stereo = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] == 2:
        stereo = arr.copy()
    else:
        mono = arr.mean(axis=1, keepdims=True)
        stereo = np.repeat(mono, 2, axis=1)
    return np.nan_to_num(stereo, nan=0.0, posinf=1.0, neginf=-1.0)


def decode_pcm_bytes(
    raw: bytes,
    sampwidth: int,
    channels: int,
    *,
    keep_channels: bool = False,
) -> np.ndarray:
    """Decode raw 8/16/24/32-bit PCM bytes into float64 samples in [-1, 1]."""
    ch = max(1, int(channels))
    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sampwidth == 3:
        arr = np.frombuffer(raw, dtype=np.uint8)
        n_samp = arr.size // 3
        tri = arr[: n_samp * 3].reshape(n_samp, 3)
        signed = (
            tri[:, 0].astype(np.int32)
            | (tri[:, 1].astype(np.int32) << 8)
            | (tri[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        data = signed.astype(np.float64) / 8388608.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported PCM sample width: {sampwidth} bytes")

    usable = (data.size // ch) * ch
    frames = data[:usable].reshape(-1, ch)
    if keep_channels:
        return frames
    return frames.mean(axis=1)


def decode_ieee_float_wav(
    payload: bytes,
    *,
    keep_channels: bool = False,
) -> tuple[np.ndarray, int, int] | None:
    """Parse RIFF WAVE_FORMAT_IEEE_FLOAT (tag=3) bytes when stdlib `wave` rejects them."""
    if len(payload) < 44 or payload[0:4] != b"RIFF" or payload[8:12] != b"WAVE":
        return None
    pos = 12
    audio_fmt = 0
    channels = 1
    sr = 0
    bits = 32
    data_bytes = b""
    while pos + 8 <= len(payload):
        chunk_id = payload[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", payload, pos + 4)[0]
        pos += 8
        chunk = payload[pos : pos + chunk_size]
        pos += chunk_size + (chunk_size & 1)
        if chunk_id == b"fmt " and len(chunk) >= 16:
            audio_fmt, channels, sr, _, _, bits = struct.unpack_from("<HHIIHH", chunk, 0)
        elif chunk_id == b"data":
            data_bytes = chunk
    if audio_fmt != 3 or sr <= 0 or bits not in (32, 64) or not data_bytes:
        return None
    ch = max(1, int(channels))
    dtype = "<f4" if bits == 32 else "<f8"
    data = np.frombuffer(data_bytes, dtype=dtype).astype(np.float64)
    usable = (data.size // ch) * ch
    frames = data[:usable].reshape(-1, ch)
    out = frames if keep_channels else frames.mean(axis=1)
    return out, int(sr), ch


def read_wav_bytes_float(
    payload: bytes,
    *,
    mono: bool = True,
) -> tuple[np.ndarray, int, int]:
    """Decode PCM or IEEE float WAV bytes into `(array, sample_rate_hz, channels)`."""
    try:
        with wave.open(io.BytesIO(payload), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        decoded = decode_pcm_bytes(raw, sw, ch, keep_channels=not mono)
    except wave.Error:
        ieee = decode_ieee_float_wav(payload, keep_channels=not mono)
        if ieee is None:
            raise
        decoded, sr, ch = ieee
    arr = to_mono_f64(decoded) if mono else to_stereo_f64(decoded)
    return arr, int(sr), int(ch)


def read_wav_mono_float(wav_path: Path | str) -> tuple[np.ndarray, int]:
    """Canonical WAV reader returning `(mono_f64, sample_rate_hz)`."""
    arr, sr, _ = read_wav_bytes_float(Path(wav_path).read_bytes(), mono=True)
    return arr, sr


def read_wav_stereo_float(wav_path: Path | str) -> tuple[np.ndarray, int]:
    """Canonical WAV reader returning `(stereo_f64_[N,2], sample_rate_hz)`."""
    arr, sr, _ = read_wav_bytes_float(Path(wav_path).read_bytes(), mono=False)
    return arr, sr


def write_pcm16_wav(
    path: Path | str,
    samples: Any,
    sample_rate_hz: int = MASTER_SAMPLE_RATE_HZ,
    *,
    stereo: bool = False,
) -> Path:
    """Write PCM16 WAV with 32766 headroom so rounded int16 never hits full-scale clipping."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float64)
    if stereo or (arr.ndim == 2 and arr.shape[1] == 2):
        data = to_stereo_f64(arr)
        nch = 2
    else:
        data = to_mono_f64(arr)
        nch = 1
    pcm = np.round(np.clip(data, -0.999, 0.999) * 32766.0).astype("<i2")
    with wave.open(str(dst), "wb") as wf:
        wf.setnchannels(nch)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate_hz))
        wf.writeframes(pcm.tobytes())
    return dst


def measure_stereo_stats(stereo: Any) -> dict[str, float]:
    """Measure RMS dBFS, peak dBFS, and full-scale clip ratio for an audio array."""
    arr = np.asarray(stereo, dtype=np.float64)
    if arr.size == 0:
        return {"rms_dbfs": -120.0, "peak_dbfs": -120.0, "clip_ratio": 0.0}
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    rms = float(np.sqrt(np.mean(arr * arr)))
    peak = float(np.max(np.abs(arr)))
    return {
        "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-6)), 3),
        "peak_dbfs": round(20.0 * math.log10(max(peak, 1e-6)), 3),
        "clip_ratio": round(float(np.mean(np.abs(arr) >= 0.999)), 6),
    }


def measure_dyn_p90_p10_db(mono: Any, sample_rate_hz: int) -> float:
    """Compute 20ms-frame dynamic spread (`p90 - p10`) in dB."""
    arr = to_mono_f64(mono)
    sr = max(1, int(sample_rate_hz))
    f_win = max(16, int(round(sr * 0.020)))
    f_hop = max(8, int(round(sr * 0.010)))
    if arr.size < f_win:
        return 0.0
    rms_vals = [
        math.sqrt(float(np.mean(arr[s : s + f_win] ** 2)))
        for s in range(0, arr.size - f_win + 1, f_hop)
    ]
    dbfs = 20.0 * np.log10(np.maximum(np.asarray(rms_vals, dtype=np.float64), 1e-6))
    p10, p90 = np.percentile(dbfs, [10.0, 90.0])
    val = float(max(0.0, p90 - p10))
    return val if math.isfinite(val) else 0.0


def resample_audio_poly(samples: Any, src_sr: int, dst_sr: int) -> np.ndarray:
    """Exact rational polyphase resampling for 1D mono or 2D `[N, C]` arrays."""
    s_sr = int(src_sr)
    d_sr = int(dst_sr)
    if s_sr <= 0 or d_sr <= 0:
        raise ValueError(f"Sample rates must be positive, got src={src_sr}, dst={dst_sr}")
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0 or s_sr == d_sr:
        return arr.copy()
    sig = lazy_scipy_signal()
    g = math.gcd(d_sr, s_sr)
    up = d_sr // g
    dn = s_sr // g
    if arr.ndim == 1:
        return np.asarray(sig.resample_poly(arr, up, dn), dtype=np.float64)
    cols = [np.asarray(sig.resample_poly(arr[:, c], up, dn), dtype=np.float64) for c in range(arr.shape[1])]
    n = min(c.size for c in cols)
    return np.stack([c[:n] for c in cols], axis=1)


def resample_to_h3_boundary(samples: Any, src_sr: int) -> tuple[np.ndarray, int]:
    """Explicit boundary resample from master/source rate to H3's 32 kHz interface."""
    return resample_audio_poly(samples, src_sr, H3_BOUNDARY_SAMPLE_RATE_HZ), H3_BOUNDARY_SAMPLE_RATE_HZ


def resample_to_master_rate(samples: Any, src_sr: int) -> tuple[np.ndarray, int]:
    """Explicit resample to canonical `MASTER_SAMPLE_RATE_HZ` (48 kHz)."""
    return resample_audio_poly(samples, src_sr, MASTER_SAMPLE_RATE_HZ), MASTER_SAMPLE_RATE_HZ


def count_latin_syllables(text: str) -> int:
    """Estimate syllable count across Latin-script words using vowel-group heuristic."""
    total = 0
    for word in LATIN_WORD_RE.findall(str(text or "")):
        groups = VOWEL_GROUP_RE.findall(word)
        count = len(groups)
        if len(word) > 3 and word.lower().endswith("e") and count > 1:
            count -= 1
        total += max(1, count)
    return total


def count_spoken_syllables(text: str, lang: str = "auto") -> int:
    """Single canonical spoken-unit counter across CJK characters, Japanese morae, Latin, and digits."""
    clean = str(text or "").strip()
    if not clean:
        return 0
    lang_key = str(lang or "auto").strip().lower().split("-")[0]
    digits = len(DIGIT_RE.findall(clean))
    latin = count_latin_syllables(clean)
    if lang_key == "ja":
        raw_chars = JA_MORA_RE.findall(clean)
        morae = sum(1 for ch in raw_chars if ch not in JA_SMALL_KANA)
        return int(morae + digits + latin)
    if lang_key == "zh":
        return int(len(CJK_RE.findall(clean)) + digits + latin)
    if lang_key == "auto":
        cjk_or_ja = sum(1 for ch in JA_MORA_RE.findall(clean) if ch not in JA_SMALL_KANA)
        return int(cjk_or_ja + digits + latin)
    return int(latin + digits + len(CJK_RE.findall(clean)))


__all__ = [
    "ASCII_SLUG_RE",
    "CJK_RE",
    "DIGIT_RE",
    "H3_BOUNDARY_SAMPLE_RATE_HZ",
    "JA_MORA_RE",
    "JA_SMALL_KANA",
    "LATIN_WORD_RE",
    "LazyScipySignal",
    "MASTER_SAMPLE_RATE_HZ",
    "VOWEL_GROUP_RE",
    "count_latin_syllables",
    "count_spoken_syllables",
    "decode_ieee_float_wav",
    "decode_pcm_bytes",
    "lazy_scipy_signal",
    "measure_dyn_p90_p10_db",
    "measure_stereo_stats",
    "read_wav_bytes_float",
    "read_wav_mono_float",
    "read_wav_stereo_float",
    "resample_audio_poly",
    "resample_to_h3_boundary",
    "resample_to_master_rate",
    "sanitize_ascii_audition_slug",
    "to_mono_f64",
    "to_stereo_f64",
    "write_pcm16_wav",
]
