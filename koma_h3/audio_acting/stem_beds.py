"""Four-bed immutable audio stems, Ma silence pockets, adaptive beds & vacuum blasts.

Apache-2.0. Pure stdlib + NumPy at import time (`scipy` strictly lazy). Uses canonical
`MASTER_SAMPLE_RATE_HZ = 48000` from `audio_common.py`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from koma_h3.audio_acting.adr_dsp import (
    apply_true_peak_ceiling,
    peaking_eq_sos,
)
from koma_h3.audio_acting.audio_common import (
    LazyScipySignal,
    MASTER_SAMPLE_RATE_HZ,
    measure_stereo_stats,
    to_stereo_f64,
)
from koma_h3.contracts_types import SceneAudioBlueprint

signal: Any = LazyScipySignal()

FROZEN_BACKGROUND_BEDS: tuple[str, ...] = ("mx", "amx")
_STEM_KEY_TO_FIELD: dict[str, str] = {
    "dx": "dx_sha256", "mx": "mx_sha256", "fx_base": "fx_base_sha256",
    "fx_additions": "fx_additions_sha256", "amx": "amx_sha256",
}
FORBIDDEN_FOLEY_EVENTS: frozenset[str] = frozenset({"air_swing", "subtitle_popup", "text_card"})

_KEY_ROOT_HZ: dict[str, float] = {
    "c": 130.81, "c#": 138.59, "db": 138.59, "d": 146.83, "d#": 155.56, "eb": 155.56,
    "e": 164.81, "f": 174.61, "f#": 185.00, "gb": 185.00, "g": 196.00, "g#": 207.65,
    "ab": 207.65, "a": 220.00, "a#": 233.08, "bb": 233.08, "b": 246.94,
}


@dataclass(frozen=True)
class FourBedStemManifest:
    """Immutable cryptographic manifest for DX/MX/FX/AMX four-bed audio stems."""

    dx_sha256: str
    mx_sha256: str
    fx_base_sha256: str
    fx_additions_sha256: str
    amx_sha256: str
    ma_silence_pockets: tuple[tuple[float, float], ...] = ()
    jl_cut_offsets: dict[str, int] = field(default_factory=dict)
    frozen_background_beds: tuple[str, ...] = FROZEN_BACKGROUND_BEDS

    def to_dict(self) -> dict[str, Any]:
        return {
            "dx_sha256": self.dx_sha256,
            "mx_sha256": self.mx_sha256,
            "fx_base_sha256": self.fx_base_sha256,
            "fx_additions_sha256": self.fx_additions_sha256,
            "amx_sha256": self.amx_sha256,
            "ma_silence_pockets": [[round(float(a), 4), round(float(b), 4)] for a, b in self.ma_silence_pockets],
            "jl_cut_offsets": {str(k): int(v) for k, v in self.jl_cut_offsets.items()},
            "frozen_background_beds": list(self.frozen_background_beds),
        }


def _digest_stem_input(value: Any) -> str:
    if value is None:
        return hashlib.sha256(b"").hexdigest()
    if isinstance(value, str):
        txt = value.strip()
        if len(txt) == 64 and all(ch in "0123456789abcdefABCDEF" for ch in txt):
            return txt.lower()
        p = Path(txt)
        if txt and len(txt) < 512 and p.is_file():
            return hashlib.sha256(p.read_bytes()).hexdigest()
        return hashlib.sha256(txt.encode("utf-8")).hexdigest()
    if isinstance(value, Path):
        return hashlib.sha256(value.read_bytes() if value.is_file() else str(value).encode("utf-8")).hexdigest()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return hashlib.sha256(bytes(value)).hexdigest()
    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        h = hashlib.sha256()
        h.update(f"{arr.dtype.str}:{arr.shape}".encode("ascii"))
        h.update(arr.tobytes())
        return h.hexdigest()
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _normalize_pockets(pockets: Sequence[Mapping[str, Any] | Sequence[float]]) -> tuple[tuple[float, float], ...]:
    out: list[tuple[float, float]] = []
    for item in pockets:
        if isinstance(item, Mapping):
            s, e = float(item.get("start_s", item.get("start", 0.0))), float(item.get("end_s", item.get("end", 0.0)))
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) >= 2:
            s, e = float(item[0]), float(item[1])
        else:
            raise ValueError(f"Unsupported silence pocket entry: {item!r}")
        if not (math.isfinite(s) and math.isfinite(e)):
            raise ValueError(f"Silence pocket bounds must be finite, got {(s, e)!r}")
        if e > s:
            out.append((max(0.0, s), max(0.0, e)))
    return tuple(out)


def build_four_bed_manifest(
    *, dx: Any = None, mx: Any = None, fx_base: Any = None, fx_additions: Any = None, amx: Any = None,
    ma_silence_pockets: Sequence[Mapping[str, Any] | Sequence[float]] = (),
    jl_cut_offsets: Mapping[str, int] | None = None,
    frozen_background_beds: Sequence[str] = FROZEN_BACKGROUND_BEDS,
) -> FourBedStemManifest:
    """Build a `FourBedStemManifest` from arrays, file paths, bytes, or hex digests."""
    frozen = tuple(str(b).strip().lower() for b in frozen_background_beds if str(b).strip()) or FROZEN_BACKGROUND_BEDS
    return FourBedStemManifest(
        dx_sha256=_digest_stem_input(dx), mx_sha256=_digest_stem_input(mx),
        fx_base_sha256=_digest_stem_input(fx_base), fx_additions_sha256=_digest_stem_input(fx_additions),
        amx_sha256=_digest_stem_input(amx), ma_silence_pockets=_normalize_pockets(ma_silence_pockets),
        jl_cut_offsets={str(k): int(v) for k, v in (jl_cut_offsets or {}).items()},
        frozen_background_beds=frozen,
    )


def verify_frozen_stem_immutability(
    before_manifest: FourBedStemManifest | Mapping[str, Any],
    after_manifest: FourBedStemManifest | Mapping[str, Any],
) -> dict[str, Any]:
    """Verify frozen background stems (default `mx`, `amx`) remain bit-identical."""
    before_d = before_manifest.to_dict() if isinstance(before_manifest, FourBedStemManifest) else dict(before_manifest)
    after_d = after_manifest.to_dict() if isinstance(after_manifest, FourBedStemManifest) else dict(after_manifest)
    frozen_beds = [str(b).strip().lower() for b in (before_d.get("frozen_background_beds") or FROZEN_BACKGROUND_BEDS) if str(b).strip()]
    mutated, before_h, after_h = [], {}, {}
    for bed in frozen_beds:
        key = _STEM_KEY_TO_FIELD.get(bed, f"{bed}_sha256")
        bh, ah = str(before_d.get(key, "")).strip().lower(), str(after_d.get(key, "")).strip().lower()
        before_h[bed], after_h[bed] = bh, ah
        if not bh or bh != ah:
            mutated.append(bed)
    return {"immutable": not mutated, "frozen_beds": frozen_beds, "mutated_beds": mutated, "before": before_h, "after": after_h}


def validate_contact_only_foley(foley_events: Sequence[Mapping[str, Any]], *, contact_event_only: bool = True) -> dict[str, Any]:
    """Reject non-diegetic UI/air sounds and ungrounded foley hits."""
    violations: list[dict[str, Any]] = []
    accepted = 0
    for idx, ev in enumerate(foley_events):
        if not isinstance(ev, Mapping):
            violations.append({"index": idx, "reason": "event_not_mapping"})
            continue
        raw_kind = str(ev.get("event_type") or ev.get("kind") or ev.get("type") or ev.get("name") or "").strip().lower()
        if raw_kind in FORBIDDEN_FOLEY_EVENTS:
            violations.append({"index": idx, "event_type": raw_kind, "reason": f"forbidden_foley_kind:{raw_kind}"})
            continue
        if contact_event_only:
            c_frame = ev.get("contact_frame")
            if not (isinstance(c_frame, int) and not isinstance(c_frame, bool) and c_frame >= 0):
                violations.append({"index": idx, "event_type": raw_kind, "reason": "missing_or_invalid_contact_frame"})
                continue
            if not str(ev.get("contact_surface") or "").strip():
                violations.append({"index": idx, "event_type": raw_kind, "reason": "missing_contact_surface"})
                continue
        accepted += 1
    return {"valid": not violations, "contact_event_only": bool(contact_event_only), "accepted_count": accepted, "rejected_count": len(violations), "violations": violations}


def apply_ma_silence_pockets(
    stereo: Any, sample_rate: int, pockets: Sequence[Mapping[str, Any] | Sequence[float]], *,
    fade_ms: float = 15.0, floor_db: float = -72.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Carve dramatic Ma silence pockets using click-free cosine fades down to `floor_db`."""
    sr, f_ms, fl_db = int(sample_rate), float(fade_ms), float(floor_db)
    if sr <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate!r}")
    if not (math.isfinite(f_ms) and f_ms >= 0.0 and math.isfinite(fl_db) and fl_db <= 0.0):
        raise ValueError("fade_ms must be finite >= 0 and floor_db must be finite <= 0.")
    arr = np.asarray(stereo, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    out = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).copy()
    n = int(out.shape[0])
    gain, floor_lin, req_fade = np.ones(n, dtype=np.float64), float(10.0 ** (fl_db / 20.0)), max(0, int(round(sr * (f_ms / 1000.0))))
    applied: list[dict[str, Any]] = []
    if n > 0:
        for s_sec, e_sec in _normalize_pockets(pockets):
            s_i, e_i = max(0, min(n, int(round(s_sec * sr)))), max(0, min(n, int(round(e_sec * sr))))
            span = e_i - s_i
            if span <= 0:
                continue
            eff_fade = min(req_fade, span // 2)
            env = np.full(span, floor_lin, dtype=np.float64)
            if eff_fade > 0:
                t_r = np.linspace(0.0, math.pi, eff_fade, endpoint=True)
                env[:eff_fade] = floor_lin + (1.0 - floor_lin) * (0.5 * (1.0 + np.cos(t_r)))
                env[span - eff_fade :] = floor_lin + (1.0 - floor_lin) * (0.5 * (1.0 - np.cos(t_r)))
            gain[s_i:e_i] = np.minimum(gain[s_i:e_i], env)
            applied.append({"start_s": round(s_i / float(sr), 4), "end_s": round(e_i / float(sr), 4), "start_sample": s_i, "end_sample": e_i, "fade_samples": eff_fade})
    out *= gain if out.ndim == 1 else gain[:, None]
    return out, {"sample_rate": sr, "num_samples": n, "fade_ms": f_ms, "floor_db": fl_db, "floor_linear": round(floor_lin, 8), "pockets_applied": len(applied), "applied": applied}


def _synth_foley_transient(kind: str, sr: int, rng: np.random.Generator) -> np.ndarray:
    k, nyq = kind.lower(), 0.5 * float(sr)
    if any(tok in k for tok in ("wood", "tap", "latch", "click")):
        n = max(16, int(round(0.065 * sr)))
        t = np.arange(n, dtype=np.float64) / float(sr)
        base_f = 620.0 if "wood" in k else (980.0 if "latch" in k or "click" in k else 460.0)
        return (np.sin(2.0 * math.pi * base_f * t) + 0.35 * np.sin(2.0 * math.pi * base_f * 1.9 * t)) * np.exp(-t * 58.0)
    if "thud" in k or "thunder" in k:
        n = max(32, int(round(0.32 * sr)))
        t = np.arange(n, dtype=np.float64) / float(sr)
        sos = signal.butter(3, min(190.0, nyq * 0.8) / nyq, btype="lowpass", output="sos")
        return signal.sosfilt(sos, rng.standard_normal(n) * np.exp(-t * 9.5)) + 0.35 * np.sin(2.0 * math.pi * 62.0 * t) * np.exp(-t * 11.0)
    if "paper" in k or "rustle" in k:
        n = max(24, int(round(0.16 * sr)))
        env = np.sin(np.pi * np.linspace(0.0, 1.0, n)) ** 1.4
        sos = signal.butter(2, [min(1400.0, nyq * 0.4) / nyq, min(4800.0, nyq * 0.88) / nyq], btype="bandpass", output="sos")
        return signal.sosfilt(sos, rng.standard_normal(n) * env)
    n = max(16, int(round(0.10 * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sos = signal.butter(2, min(420.0, nyq * 0.8) / nyq, btype="lowpass", output="sos")
    return signal.sosfilt(sos, rng.standard_normal(n) * np.exp(-t * 36.0)) + 0.45 * np.sin(2.0 * math.pi * 118.0 * t) * np.exp(-t * 32.0)


def synthesize_adaptive_scene_beds(
    blueprint: SceneAudioBlueprint,
    duration_s: float,
    sample_rate: int = MASTER_SAMPLE_RATE_HZ,
) -> dict[str, np.ndarray]:
    """Synthesize deterministic `[N, 2]` float32 stereo `mx`/`amx`/`fx` beds at master rate."""
    dur, sr = float(duration_s), int(sample_rate)
    if not (math.isfinite(dur) and dur > 0.0 and sr > 0):
        raise ValueError(f"Invalid duration_s={duration_s!r} or sample_rate={sample_rate!r}")
    n = max(1, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    seed_int = int(hashlib.sha256(json.dumps(blueprint.to_dict(), sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()[:12], 16)
    rng, nyq = np.random.default_rng(seed_int), 0.5 * float(sr)

    parts = str(blueprint.bgm_key or "D minor").strip().lower().split()
    root_hz = _KEY_ROOT_HZ.get(parts[0] if parts else "d", 146.83)
    is_minor = any(tok in " ".join(parts[1:]) for tok in ("min", "m")) if len(parts) > 1 else True
    ch_a = (root_hz, root_hz * (2.0 ** ((3 if is_minor else 4) / 12.0)), root_hz * (2.0 ** (7 / 12.0)))
    b_root = root_hz * (2.0 ** ((-4 if is_minor else 7) / 12.0))
    ch_b = (b_root, b_root * (2.0 ** (4 / 12.0)), b_root * (2.0 ** (7 / 12.0)))

    def _pad(freqs: tuple[float, ...], detune: float) -> np.ndarray:
        sig = np.zeros(n, dtype=np.float64)
        for idx, f0 in enumerate(freqs):
            f, ph = f0 * detune, 0.37 * idx
            sig += 0.65 * np.sin(2.0 * math.pi * f * t + ph) + 0.22 * np.sin(4.0 * math.pi * f * t + ph) + 0.08 * np.sin(6.0 * math.pi * f * t + ph)
        return sig / float(max(1, len(freqs)))

    mix_c = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, n))
    beat_s = 60.0 / float(blueprint.bgm_bpm)
    pulse = 0.82 + 0.18 * np.exp(-(np.mod(t, beat_s) / max(1e-6, beat_s)) * 5.5)
    mood_low = blueprint.bgm_mood.lower()
    lp_hz = 1350.0 if any(k in mood_low for k in ("bright", "warm", "playful")) else (920.0 if any(k in mood_low for k in ("melanchol", "tender")) else 1120.0)
    lp_sos = signal.butter(2, min(lp_hz, nyq * 0.85) / nyq, btype="lowpass", output="sos")
    pad_l = signal.sosfilt(lp_sos, ((1.0 - mix_c) * _pad(ch_a, 0.9965) + mix_c * _pad(ch_b, 0.9965)) * pulse)
    pad_r = signal.sosfilt(lp_sos, ((1.0 - mix_c) * _pad(ch_a, 1.0035) + mix_c * _pad(ch_b, 1.0035)) * pulse)

    edge_n, env_edge = min(n // 4, max(1, int(round(min(0.25, dur * 0.15) * sr)))), np.ones(n, dtype=np.float64)
    if edge_n > 1:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, edge_n))
        env_edge[:edge_n], env_edge[-edge_n:] = ramp, ramp[::-1]
    pan_b = max(-1.0, min(1.0, blueprint.stereo_pan)) * 0.18
    mx = np.stack([pad_l * env_edge * 0.055 * math.sqrt(1.0 - pan_b), pad_r * env_edge * 0.055 * math.sqrt(1.0 + pan_b)], axis=1)

    space_low = blueprint.acoustic_space_kind.lower()
    if any(tok in space_low for tok in ("outdoor", "rooftop", "wind", "street", "forest")):
        bp_lo, bp_hi, mod, amx_g = 180.0, 1200.0, 0.72 + 0.28 * np.sin(2.0 * math.pi * 0.23 * t + 0.4), 0.012
    elif any(tok in space_low for tok in ("hall", "temple", "station", "concourse", "shrine", "court")):
        bp_lo, bp_hi, mod, amx_g = 120.0, 720.0, 0.90 + 0.10 * np.sin(2.0 * math.pi * 0.14 * t), 0.010
    elif "canopy" in space_low or "rain" in space_low:
        bp_lo, bp_hi, mod, amx_g = 140.0, 920.0, 0.85 + 0.15 * np.sin(2.0 * math.pi * 0.19 * t + 0.7), 0.008
    else:
        bp_lo, bp_hi, mod, amx_g = 60.0, 420.0, np.ones(n, dtype=np.float64), 0.008
    raw_l, raw_r = rng.standard_normal(n), rng.standard_normal(n)
    hi_c, lo_c = min(bp_hi, nyq * 0.88), min(bp_lo, min(bp_hi, nyq * 0.88) * 0.5)
    if lo_c >= 15.0 and hi_c > lo_c + 20.0:
        amx_sos = signal.butter(2, [lo_c / nyq, hi_c / nyq], btype="bandpass", output="sos")
        amx = np.stack([signal.sosfilt(amx_sos, raw_l) * mod * env_edge * amx_g, signal.sosfilt(amx_sos, raw_r) * mod * env_edge * amx_g], axis=1)
    else:
        amx = np.stack([raw_l * env_edge * amx_g * 0.25, raw_r * env_edge * amx_g * 0.25], axis=1)

    fx = np.zeros((n, 2), dtype=np.float64)
    for cue in blueprint.foley_cues:
        kind = str(cue.get("kind") or cue.get("event_type") or "").strip().lower()
        t_s = float(cue.get("time_s", cue.get("start_s", -1.0)))
        if not kind or kind in FORBIDDEN_FOLEY_EVENTS or not (math.isfinite(t_s) and 0.0 <= t_s < dur):
            continue
        hit = _synth_foley_transient(kind, sr, rng)
        pk = float(np.max(np.abs(hit))) if hit.size else 0.0
        if pk > 1e-8:
            hit = (hit / pk) * (10.0 ** (max(-40.0, min(-3.0, float(cue.get("gain_db", -14.0)))) / 20.0))
        si = int(round(t_s * sr))
        take = min(hit.size, n - si)
        if take > 0:
            cp = max(-0.6, min(0.6, float(cue.get("pan", blueprint.stereo_pan))))
            fx[si : si + take, 0] += hit[:take] * math.sqrt(1.0 - cp * 0.5)
            fx[si : si + take, 1] += hit[:take] * math.sqrt(1.0 + cp * 0.5)
    return {
        "mx": np.nan_to_num(mx, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "amx": np.nan_to_num(amx, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "fx": np.nan_to_num(fx, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
    }


def apply_vacuum_blast_transition(
    stereo: Any, sample_rate: int, impact_time_s: float, *,
    vacuum_duration_s: float = 1.65, vacuum_floor_db: float = -72.0, fade_ms: float = 18.0,
    blast_duration_s: float = 0.85, harshness_cut_hz: float = 3200.0, harshness_cut_db: float = -4.5,
    target_lufs: float = -14.0, true_peak_dbtp: float = -1.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply pre-impact vacuum drop (-72 dB) + warm-blast 3.2 kHz harshness cut & EBU R 128 meta."""
    sr, imp_s, vac_dur, fl_db, b_dur = int(sample_rate), float(impact_time_s), float(vacuum_duration_s), float(vacuum_floor_db), max(0.05, float(blast_duration_s))
    if sr <= 0 or not (math.isfinite(imp_s) and imp_s >= 0.0 and math.isfinite(vac_dur) and vac_dur > 0.0 and math.isfinite(fl_db) and fl_db <= 0.0):
        raise ValueError("Invalid vacuum blast transition parameters.")
    arr = to_stereo_f64(stereo)
    n, dur_s = int(arr.shape[0]), arr.shape[0] / float(sr) if arr.shape[0] > 0 else 0.0
    vac_s, vac_e = max(0.0, min(dur_s, imp_s - vac_dur)), max(0.0, min(dur_s, imp_s))
    pocketed, pocket_report = apply_ma_silence_pockets(arr, sr, [(vac_s, vac_e)] if vac_e > vac_s else (), fade_ms=fade_ms, floor_db=fl_db)
    b_s, b_e = max(0.0, min(dur_s, imp_s)), max(0.0, min(dur_s, imp_s + b_dur))
    bs_i, be_i = int(round(b_s * sr)), int(round(b_e * sr))
    out, eq_applied = pocketed.copy(), False
    if be_i > bs_i + 8:
        sos = peaking_eq_sos(float(harshness_cut_hz), float(harshness_cut_db), 1.2, sr)
        if sos is not None:
            seg = out[bs_i:be_i]
            filt = np.stack([signal.sosfilt(sos, seg[:, 0]), signal.sosfilt(sos, seg[:, 1])], axis=1)
            cf = min(seg.shape[0] // 2, max(1, int(round(sr * (fade_ms / 1000.0)))))
            env = np.ones(seg.shape[0], dtype=np.float64)
            if cf > 1:
                env[:cf] = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, cf))
                env[-cf:] = env[:cf][::-1]
            out[bs_i:be_i] = seg * (1.0 - env[:, None]) + filt * env[:, None]
            eq_applied = True
    out = apply_true_peak_ceiling(out, limit_dbfs=float(true_peak_dbtp), sample_rate_hz=sr)
    report: dict[str, Any] = {
        "sample_rate_hz": sr, "duration_s": round(dur_s, 4), "impact_time_s": round(imp_s, 4),
        "vacuum_window_s": [round(vac_s, 4), round(vac_e, 4)], "vacuum_duration_s": round(vac_e - vac_s, 4),
        "vacuum_floor_db": round(fl_db, 2), "blast_window_s": [round(b_s, 4), round(b_e, 4)],
        "harshness_cut_hz": round(float(harshness_cut_hz), 1), "harshness_cut_db": round(float(harshness_cut_db), 2),
        "harshness_filter_applied": eq_applied, "pocket_report": pocket_report,
        "ebu_r128": {"standard": "EBU R 128", "target_lufs": round(float(target_lufs), 2), "true_peak_dbtp": round(float(true_peak_dbtp), 2), "ffmpeg_loudnorm_filter": f"loudnorm=I={float(target_lufs):.1f}:TP={float(true_peak_dbtp):.1f}:LRA=11"},
        "output_stats": measure_stereo_stats(out),
    }
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return out, report


def apply_layered_ma_pocket(
    dx: Any, mx: Any, fx: Any, amx: Any, sr: int,
    pockets: Sequence[Mapping[str, Any] | Sequence[float]], *,
    dx_mx_floor_db: float = -54.0, amx_floor_db: float = -48.0, fade_ms: float = 25.0,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Duck DX/MX/FX deeply (`-54 dB`) while preserving warm AMX room tone (`-48 dB`) inside Ma pockets."""
    sr_i = int(sr)
    if sr_i <= 0:
        raise ValueError(f"sample_rate must be positive, got {sr!r}")
    dx_o, dx_r = apply_ma_silence_pockets(dx, sr_i, pockets, fade_ms=fade_ms, floor_db=dx_mx_floor_db)
    mx_o, _ = apply_ma_silence_pockets(mx, sr_i, pockets, fade_ms=fade_ms, floor_db=dx_mx_floor_db)
    fx_o, _ = apply_ma_silence_pockets(fx, sr_i, pockets, fade_ms=fade_ms, floor_db=dx_mx_floor_db)
    amx_o, amx_r = apply_ma_silence_pockets(amx, sr_i, pockets, fade_ms=fade_ms, floor_db=amx_floor_db)
    return (
        {"dx": dx_o, "mx": mx_o, "fx": fx_o, "amx": amx_o},
        {
            "sample_rate": sr_i,
            "dx_mx_floor_db": float(dx_mx_floor_db),
            "amx_floor_db": float(amx_floor_db),
            "fade_ms": float(fade_ms),
            "pockets_applied": int(dx_r["pockets_applied"]),
            "amx_pockets_applied": int(amx_r["pockets_applied"]),
        },
    )


def blend_native_h3_foley_stem(
    native_foley_stereo: Any, sr: int, *,
    highpass_hz: float = 80.0, target_dbfs: float = -30.0, max_gain_db: float = 12.0,
    true_peak_dbtp: float = -1.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """High-pass filter (`80 Hz`) and level-match native MiniMax-H3 foley into the FX stem."""
    sr_i = int(sr)
    if sr_i <= 0:
        raise ValueError(f"sample_rate must be positive, got {sr!r}")
    arr = to_stereo_f64(native_foley_stereo)
    nyq = 0.5 * float(sr_i)
    hp_hz = max(10.0, min(float(highpass_hz), nyq * 0.85))
    hp_applied = False
    if arr.shape[0] >= 16:
        sos = signal.butter(2, hp_hz / nyq, btype="highpass", output="sos")
        arr = np.stack([signal.sosfilt(sos, arr[:, 0]), signal.sosfilt(sos, arr[:, 1])], axis=1)
        hp_applied = True
    rms_before = float(np.sqrt(np.mean(np.square(arr)))) if arr.size else 0.0
    before_db = 20.0 * math.log10(max(1e-7, rms_before))
    gain_db = 0.0
    if rms_before > 1e-7:
        raw_gain = float(target_dbfs) - before_db
        gain_db = max(-abs(float(max_gain_db)), min(abs(float(max_gain_db)), raw_gain))
        arr = arr * float(10.0 ** (gain_db / 20.0))
    arr = apply_true_peak_ceiling(arr, limit_dbfs=float(true_peak_dbtp), sample_rate_hz=sr_i)
    rms_after = float(np.sqrt(np.mean(np.square(arr)))) if arr.size else 0.0
    after_db = 20.0 * math.log10(max(1e-7, rms_after))
    report = {
        "sample_rate": sr_i,
        "highpass_hz": round(hp_hz, 2),
        "highpass_applied": hp_applied,
        "target_dbfs": float(target_dbfs),
        "before_rms_dbfs": round(before_db, 3),
        "after_rms_dbfs": round(after_db, 3),
        "applied_gain_db": round(gain_db, 3),
        "output_stats": measure_stereo_stats(arr),
    }
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return arr.astype(np.float32), report


def sanitize_non_dialogue_audio_block(
    pcm_stereo: Any, sr: int, *, shot_kind: str,
    room_tone_dbfs: float = -42.0, speech_band_vad_thresh: float = 0.35, seed: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Eliminate whisper hallucinations on non-dialogue shots using deterministic room tone."""
    sr_i = int(sr)
    if sr_i <= 0:
        raise ValueError(f"sample_rate must be positive, got {sr!r}")
    arr = to_stereo_f64(pcm_stereo)
    n, kind = int(arr.shape[0]), str(shot_kind or "").strip().lower()
    raw_rms = float(np.sqrt(np.mean(np.square(arr)))) if arr.size else 0.0
    raw_db = 20.0 * math.log10(max(1e-7, raw_rms))

    def _room_tone() -> np.ndarray:
        if n <= 0:
            return np.zeros((0, 2), dtype=np.float32)
        rng = np.random.default_rng(int(seed))
        k = max(8, int(round(sr_i / 1200.0)))
        kern = np.hanning(k); kern /= max(float(np.sum(kern)), 1e-8)
        nl = np.convolve(rng.standard_normal(n), kern, mode="same")
        nr = np.convolve(rng.standard_normal(n), kern, mode="same")
        bed = np.stack([nl, nr], axis=1)
        rms_b = float(np.sqrt(np.mean(np.square(bed))))
        tgt = float(10.0 ** (min(-6.0, float(room_tone_dbfs)) / 20.0))
        return (bed * (tgt / max(rms_b, 1e-8))).astype(np.float32)

    if kind == "silent_reaction":
        bed = _room_tone()
        return bed, {"shot_kind": kind, "action": "hard_mute_room_tone", "muted": True, "vad_suppressed": True, "speech_band_ratio": None, "before_rms_dbfs": round(raw_db, 3), "after_rms_dbfs": round(float(room_tone_dbfs), 3)}

    speech_ratio = 0.0
    if n >= 32 and raw_rms > 1e-6:
        mono = np.mean(arr, axis=1)
        spec = np.abs(np.fft.rfft(mono)) ** 2
        freqs = np.fft.rfftfreq(n, d=1.0 / float(sr_i))
        tot_e = float(np.sum(spec))
        if tot_e > 1e-12:
            speech_ratio = float(np.sum(spec[(freqs >= 300.0) & (freqs <= 3400.0)]) / tot_e)
    if kind == "dynamic_action_insert" and raw_db > -52.0 and speech_ratio >= float(speech_band_vad_thresh):
        bed = _room_tone()
        return bed, {"shot_kind": kind, "action": "vad_suppressed_room_tone", "muted": True, "vad_suppressed": True, "speech_band_ratio": round(speech_ratio, 4), "before_rms_dbfs": round(raw_db, 3), "after_rms_dbfs": round(float(room_tone_dbfs), 3)}
    return arr.astype(np.float32), {"shot_kind": kind, "action": "retained_foley", "muted": False, "vad_suppressed": False, "speech_band_ratio": round(speech_ratio, 4), "before_rms_dbfs": round(raw_db, 3), "after_rms_dbfs": round(raw_db, 3)}


__all__ = [
    "FORBIDDEN_FOLEY_EVENTS", "FROZEN_BACKGROUND_BEDS", "FourBedStemManifest",
    "apply_layered_ma_pocket", "apply_ma_silence_pockets", "apply_vacuum_blast_transition",
    "blend_native_h3_foley_stem", "build_four_bed_manifest", "sanitize_non_dialogue_audio_block",
    "synthesize_adaptive_scene_beds", "validate_contact_only_foley", "verify_frozen_stem_immutability",
]
