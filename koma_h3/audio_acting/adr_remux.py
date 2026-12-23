"""FFmpeg-backed ADR stem mixing, true-peak limiting & stream-copy video remuxing (Apache-2.0)."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import numpy as np

from koma_h3.audio_acting.audio_common import (
    H3_BOUNDARY_SAMPLE_RATE_HZ,
    LazyScipySignal,
    MASTER_SAMPLE_RATE_HZ,
    measure_stereo_stats,
    read_wav_stereo_float,
    resample_audio_poly,
    write_pcm16_wav,
)
from koma_h3.core.paths import find_ffmpeg

signal: Any = LazyScipySignal()


def _run_ffmpeg_deadlock_free(cmd: list[str]) -> tuple[int, str]:
    with tempfile.TemporaryFile(mode="w+b") as err_fh:
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=err_fh, check=False)
        err_fh.seek(0)
        return proc.returncode, err_fh.read().decode("utf-8", errors="replace")


def apply_ffmpeg_limiter_if_available(
    dst: Path,
    master: np.ndarray,
    sr: int,
    limit_dbfs: float,
) -> tuple[dict[str, float], bool, str]:
    """Apply FFmpeg `alimiter` when available, otherwise write lookahead-limited PCM16."""
    ffmpeg = find_ffmpeg()
    if ffmpeg is not None:
        limit_lin = 10.0 ** (float(limit_dbfs) / 20.0)
        with tempfile.TemporaryDirectory(prefix="koma_lim_") as tmp:
            stage = Path(tmp) / "prelimit.wav"
            write_pcm16_wav(stage, master, sr, stereo=True)
            dst.parent.mkdir(parents=True, exist_ok=True)
            rc, err = _run_ffmpeg_deadlock_free([
                str(ffmpeg), "-y", "-i", str(stage),
                "-af", f"alimiter=limit={limit_lin:.5f}:level=false:attack=5:release=50",
                "-c:a", "pcm_s16le", str(dst),
            ])
            if rc == 0 and dst.is_file():
                final_arr, _ = read_wav_stereo_float(dst)
                return measure_stereo_stats(final_arr), True, ""
            write_pcm16_wav(dst, master, sr, stereo=True)
            return measure_stereo_stats(master), False, err[-300:]
    write_pcm16_wav(dst, master, sr, stereo=True)
    return measure_stereo_stats(master), False, ""


def mix_anime_adr_stems(
    clean_vocal_wav: Path | str,
    ambience_bed_wav: Path | str,
    output_wav: Path | str,
    *,
    preset: str | None = None,
    pan: float = -0.16,
    vocal_gain_db: float = 0.0,
    ambience_gain_db: float = -3.0,
    sidechain_duck_db: float = -4.5,
    limit_dbfs: float | None = None,
    target_sr: int = MASTER_SAMPLE_RATE_HZ,
) -> dict[str, Any]:
    """Split-stem ADR mixer (U87 vocal EQ/comp, voice-only ER, ducked ambience, lookahead limiter)."""
    from koma_h3.audio_acting.adr_dsp import (
        ACOUSTIC_PRESETS,
        AcousticPreset,
        apply_true_peak_ceiling,
        build_stereo_early_ir,
        high_shelf_sos,
        passes_peak_and_clip,
        peaking_eq_sos,
        resolve_preset_name,
        smooth_sidechain_duck_gain,
        soft_knee_rms_compressor,
    )
    from koma_h3.critic.thresholds import CANONICAL_TRUE_PEAK_CEILING_DBTP

    eff_limit = CANONICAL_TRUE_PEAK_CEILING_DBTP if limit_dbfs is None else float(limit_dbfs)
    chosen = resolve_preset_name(preset)
    cfg = ACOUSTIC_PRESETS[chosen]
    sr = int(target_sr)
    v_raw, v_sr = read_wav_stereo_float(clean_vocal_wav)
    a_raw, a_sr = read_wav_stereo_float(ambience_bed_wav)
    v_arr, a_arr = resample_audio_poly(v_raw, v_sr, sr), resample_audio_poly(a_raw, a_sr, sr)
    n = max(v_arr.shape[0], a_arr.shape[0])
    v_arr = np.pad(v_arr, ((0, max(0, n - v_arr.shape[0])), (0, 0)))
    a_arr = np.pad(a_arr, ((0, max(0, n - a_arr.shape[0])), (0, 0)))

    nyq = 0.5 * float(sr)
    voc = v_arr.copy()
    for sos in (signal.butter(2, 90.0 / nyq, btype="highpass", output="sos"), peaking_eq_sos(3600.0, -2.0, 1.4, sr), peaking_eq_sos(6800.0, -1.8, 2.2, sr)):
        if sos is not None:
            voc[:, 0], voc[:, 1] = signal.sosfilt(sos, voc[:, 0]), signal.sosfilt(sos, voc[:, 1])
    voc = soft_knee_rms_compressor(voc, sr)
    air_sos = high_shelf_sos(9000.0, 1.6, sr)
    if air_sos is not None:
        voc[:, 0], voc[:, 1] = signal.sosfilt(air_sos, voc[:, 0]), signal.sosfilt(air_sos, voc[:, 1])
    cp = max(-0.30, min(0.30, float(pan)))
    vg = 10.0 ** (float(vocal_gain_db) / 20.0)
    voc[:, 0] *= math.sqrt(1.0 - cp) * vg
    voc[:, 1] *= math.sqrt(1.0 + cp) * vg

    er_cfg = AcousticPreset(
        name=f"{cfg.name}_adr_er", peaking_hz=cfg.peaking_hz, peaking_db=cfg.peaking_db,
        peaking_q=cfg.peaking_q, high_shelf_hz=cfg.high_shelf_hz, high_shelf_db=cfg.high_shelf_db,
        early_taps_ms=((14.0, 0.58), (27.0, 0.42), (41.0, 0.28)), t60_s=cfg.t60_s,
        bandpass_hz=(300.0, 5500.0), wet_mix=0.075, default_pan=cp,
    )
    ir = build_stereo_early_ir(er_cfg, sr)
    wet_l = signal.fftconvolve(voc[:, 0], ir[:, 0], mode="full")[:n]
    wet_r = signal.fftconvolve(voc[:, 1], ir[:, 1], mode="full")[:n]
    v_rms = float(np.sqrt(np.mean(voc * voc)))
    w_rms = math.sqrt(0.5 * (float(np.mean(wet_l * wet_l)) + float(np.mean(wet_r * wet_r))))
    if v_rms > 1e-8 and w_rms > 1e-8:
        wet_l *= v_rms / w_rms
        wet_r *= v_rms / w_rms
    voc_final = voc + 0.075 * np.stack([wet_l, wet_r], axis=1)
    duck_curve = smooth_sidechain_duck_gain(voc, sr, duck_db=float(sidechain_duck_db))
    amb = (a_arr * (10.0 ** (float(ambience_gain_db) / 20.0))) * duck_curve[:, None]
    master = apply_true_peak_ceiling(voc_final + amb, limit_dbfs=eff_limit, sample_rate_hz=sr)
    out_stats, ff_ok, _ = apply_ffmpeg_limiter_if_available(Path(output_wav), master, sr, eff_limit)
    return {
        "preset": chosen, "sample_rate_hz": sr, "pan": round(cp, 3), "er_wet": 0.075,
        "vocal_gain_db": round(float(vocal_gain_db), 2), "ambience_gain_db": round(float(ambience_gain_db), 2),
        "sidechain_duck_db": round(float(sidechain_duck_db), 2),
        "max_applied_duck_db": round(20.0 * math.log10(max(float(np.min(duck_curve)), 1e-6)), 3) if duck_curve.size else 0.0,
        "limit_dbfs": round(eff_limit, 2), "output_stats": out_stats,
        "passes_true_peak": passes_peak_and_clip(out_stats, eff_limit), "ffmpeg_limiter_applied": ff_ok,
    }


def mix_scene_audio_wav(
    input_wav: Path | str,
    output_wav: Path | str,
    *,
    preset: str | None = None,
    pan: float = -0.16,
    limit_dbfs: float | None = None,
) -> dict[str, Any]:
    """Mix a WAV file through the scene acoustic DSP chain and optional FFmpeg limiter."""
    from koma_h3.audio_acting.adr_dsp import mix_scene_audio_array, passes_peak_and_clip
    from koma_h3.critic.thresholds import CANONICAL_TRUE_PEAK_CEILING_DBTP

    eff_limit = CANONICAL_TRUE_PEAK_CEILING_DBTP if limit_dbfs is None else float(limit_dbfs)
    stereo, sr = read_wav_stereo_float(input_wav)
    mixed, report = mix_scene_audio_array(stereo, sr, preset=preset, pan=pan, limit_dbfs=eff_limit)
    out_stats, ff_ok, ff_warn = apply_ffmpeg_limiter_if_available(Path(output_wav), mixed, sr, eff_limit)
    report["output_stats"] = out_stats
    report["passes_true_peak"] = passes_peak_and_clip(out_stats, eff_limit)
    report["ffmpeg_limiter_applied"] = ff_ok
    if ff_warn:
        report["ffmpeg_warning"] = ff_warn
    return report


def remux_video_with_adr_stems(
    input_mp4: Path | str,
    clean_vocal_wav: Path | str,
    output_mp4: Path | str,
    *,
    ambience_wav: Path | str | None = None,
    speech_window_s: tuple[float, float] = (1.35, 3.85),
    preset: str | None = None,
    pan: float = -0.16,
    limit_dbfs: float | None = None,
    target_sr: int = H3_BOUNDARY_SAMPLE_RATE_HZ,
) -> dict[str, Any]:
    """Stream-copy video and remux split-stem ADR audio (AAC 256k)."""
    from koma_h3.audio_acting.adr_dsp import extract_clean_ambience_bed, resolve_preset_name

    chosen_preset = resolve_preset_name(preset)
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg executable not found; cannot remux ADR stems.")
    src, dst = Path(input_mp4), Path(output_mp4)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="koma_adrmux_") as tmp:
        raw_wav, bed_wav, master_wav = Path(tmp) / "raw.wav", Path(tmp) / "amb_bed.wav", Path(tmp) / "adr_master.wav"
        if ambience_wav is not None and Path(ambience_wav).is_file():
            use_amb, amb_report = Path(ambience_wav), {"status": "provided", "ambience_wav": Path(ambience_wav).name}
        else:
            rc1, err1 = _run_ffmpeg_deadlock_free([str(ffmpeg), "-y", "-i", str(src), "-vn", "-acodec", "pcm_s16le", "-ar", str(int(target_sr)), "-ac", "2", str(raw_wav)])
            if rc1 != 0 or not raw_wav.is_file():
                raise RuntimeError(f"Failed extracting raw audio from {src.name}: {err1[-300:]}")
            amb_report = extract_clean_ambience_bed(raw_wav, bed_wav, speech_window_s=speech_window_s, target_sr=int(target_sr))
            use_amb = bed_wav
        mix_report = mix_anime_adr_stems(clean_vocal_wav, use_amb, master_wav, preset=chosen_preset, pan=pan, limit_dbfs=limit_dbfs, target_sr=int(target_sr))
        rc2, err2 = _run_ffmpeg_deadlock_free([str(ffmpeg), "-y", "-i", str(src), "-i", str(master_wav), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest", str(dst)])
        if rc2 != 0 or not dst.is_file():
            raise RuntimeError(f"Failed remuxing ADR stems onto {src.name}: {err2[-300:]}")
    return {"status": "ok", "output_mp4": dst.name, "ambience_report": amb_report, "adr_mix_report": mix_report}


def remux_video_with_scene_audio(
    input_mp4: Path | str,
    output_mp4: Path | str,
    *,
    preset: str | None = None,
    pan: float = -0.16,
    limit_dbfs: float | None = None,
) -> dict[str, Any]:
    """Extract video audio, apply scene acoustic fusion, and remux with stream-copied video."""
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg executable not found; cannot remux video audio.")
    src, dst = Path(input_mp4), Path(output_mp4)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="koma_avmux_") as tmp:
        raw_wav, fused_wav = Path(tmp) / "raw.wav", Path(tmp) / "fused.wav"
        rc1, err1 = _run_ffmpeg_deadlock_free([str(ffmpeg), "-y", "-i", str(src), "-vn", "-acodec", "pcm_s16le", "-ar", str(MASTER_SAMPLE_RATE_HZ), "-ac", "2", str(raw_wav)])
        if rc1 != 0 or not raw_wav.is_file():
            raise RuntimeError(f"Failed extracting audio from {src.name}: {err1[-300:]}")
        mix_report = mix_scene_audio_wav(raw_wav, fused_wav, preset=preset, pan=pan, limit_dbfs=limit_dbfs)
        rc2, err2 = _run_ffmpeg_deadlock_free([str(ffmpeg), "-y", "-i", str(src), "-i", str(fused_wav), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(dst)])
        if rc2 != 0 or not dst.is_file():
            raise RuntimeError(f"Failed remuxing video {src.name}: {err2[-300:]}")
    return {"status": "ok", "output_mp4": dst.name, "audio_report": mix_report}


__all__ = [
    "apply_ffmpeg_limiter_if_available",
    "mix_anime_adr_stems",
    "mix_scene_audio_wav",
    "remux_video_with_adr_stems",
    "remux_video_with_scene_audio",
]
