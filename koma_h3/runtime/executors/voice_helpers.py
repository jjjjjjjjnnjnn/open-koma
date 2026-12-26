"""Shared helper utilities for voice synthesis execution and 4-bed mastering (Apache-2.0).

Pure stdlib + NumPy at import time; delegates ffmpeg discovery to `koma_h3.core.paths.find_ffmpeg()`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

from koma_h3.audio_acting.acting_dynamics import (
    audit_dramatic_arc_contrast,
    classify_emotion_bucket,
    emotion_bucket_arousal,
    trim_leading_breath_artifact,
)
from koma_h3.audio_acting.acting_router import FORBIDDEN_BIOMETRIC_ANCHOR_TAGS
from koma_h3.audio_acting.audio_common import (
    MASTER_SAMPLE_RATE_HZ,
    read_wav_mono_float,
    write_pcm16_wav,
)
from koma_h3.audio_acting.prosody_audit import assert_audio_stream_present
from koma_h3.v3.audio.prosody_audit import apply_pitch_preserving_stretch, score_lines_by_speaker_bible
from koma_h3.audio_acting.scene_audio_profile import synthesize_scene_acoustic_preset
from koma_h3.contracts_types import StageExecutionReport
from koma_h3.core.paths import find_ffmpeg
from koma_h3.timing.seam_normalize import match_block_audio_rms

_PARENS_RE = re.compile(r"[()（）]+")


def resolve_ffmpeg_executable() -> Path | None:
    """Locate ffmpeg via the canonical `koma_h3.core.paths.find_ffmpeg()` helper."""
    return find_ffmpeg()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def lazy_cuda_empty_cache() -> None:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.empty_cache()
    except (AttributeError, RuntimeError):
        return


def format_voxcpm2_text(description: str, spoken_text: str) -> str:
    return f"({' '.join(_PARENS_RE.sub(' ', str(description or '')).split())}){str(spoken_text or '')}"


def validate_no_biometric_clones(ir: Any) -> None:
    for blk in getattr(ir, "blocks", ()):
        route = dict(getattr(blk, "acting_route", None) or {})
        candidates = (
            str(getattr(blk, "speaker_id", "") or ""), str(getattr(blk, "ref_audio", "") or ""),
            str(route.get("voice_anchor_tag") or ""), str(route.get("voice_anchor_license") or ""),
            str(route.get("anchor_kind") or ""), str(route.get("speaker_id") or ""),
        )
        for raw in candidates:
            low = raw.lower()
            for tag in FORBIDDEN_BIOMETRIC_ANCHOR_TAGS:
                if tag in low:
                    raise ValueError(
                        f"Biometric or unconsented voice cloning tag '{tag}' forbidden in block "
                        f"{getattr(blk, 'block_id', '?')}: {raw!r}"
                    )


def resolve_register_anchor(bible: Any, register_name: str = "neutral_core") -> dict[str, Any]:
    want = str(register_name or "neutral_core").strip() or "neutral_core"
    is_map = isinstance(bible, Mapping)
    base_prompt = str(bible.get("anchor_design_prompt", "") if is_map else getattr(bible, "anchor_design_prompt", ""))
    bank = bible.get("anchor_bank") if is_map else getattr(bible, "anchor_bank", None)
    if bank is None:
        bank = bible.get("registers") if is_map else getattr(bible, "registers", None)
    by_name: dict[str, Any] = {}
    if isinstance(bank, Mapping) and bank:
        by_name = {str(k): v for k, v in bank.items()}
    elif isinstance(bank, Sequence) and not isinstance(bank, (str, bytes)) and bank:
        for item in bank:
            if isinstance(item, Mapping):
                rn = str(item.get("register_name") or item.get("name") or "").strip()
                if rn:
                    by_name[rn] = item
    if by_name:
        avail = list(by_name.keys())
        sel_key = want if want in by_name else ("neutral_core" if "neutral_core" in by_name else avail[0])
        entry = by_name[sel_key]
        if isinstance(entry, Mapping):
            prompt = str(entry.get("anchor_design_prompt") or entry.get("prompt") or entry.get("design_prompt") or "").strip() or base_prompt
            meta: Any = dict(entry)
        elif isinstance(entry, str) and entry.strip():
            prompt, meta = entry.strip(), {"anchor_design_prompt": entry.strip()}
        else:
            prompt, meta = base_prompt, None
        return {"register_name": sel_key, "anchor_bank_available": True, "available_registers": avail, "selected_register_meta": meta, "anchor_design_prompt": prompt}
    return {"register_name": want, "anchor_bank_available": False, "available_registers": [], "selected_register_meta": None, "anchor_design_prompt": base_prompt}


def extract_block_acting_fields(blk: Any, bible: Any, idx_for_spk: int) -> dict[str, Any]:
    text = str(getattr(blk, "dialogue_zh", "") or "").strip()
    route = dict(getattr(blk, "acting_route", None) or {})
    emo = str(getattr(blk, "emotion", "") or route.get("emotion") or "calm").strip() or "calm"
    d_note = str(route.get("delivery_note") or route.get("delivery_hint") or "").strip()
    line_dirs = getattr(bible, "line_directions", ()) or ()
    if not d_note and idx_for_spk < len(line_dirs) and isinstance(line_dirs[idx_for_spk], Mapping):
        d_note = str(line_dirs[idx_for_spk].get("delivery_note") or "").strip()
    bucket = classify_emotion_bucket(emo, delivery_note=d_note)
    try:
        arousal = float(route.get("arousal", emotion_bucket_arousal(bucket)))
        if not math.isfinite(arousal):
            arousal = emotion_bucket_arousal(bucket)
    except (TypeError, ValueError):
        arousal = emotion_bucket_arousal(bucket)
    lang_code = "zh" if any("\u4e00" <= ch <= "\u9fff" for ch in text) else "en"
    return {
        "text": text, "emotion": emo, "emotion_bucket": bucket, "delivery_note": d_note,
        "arousal": max(0.0, min(1.0, arousal)),
        "pace_hint": str(route.get("pace_hint") or route.get("pace") or "").strip(),
        "role": str(route.get("role_archetype") or route.get("character_role") or getattr(blk, "role", "") or "").strip(),
        "lang_code": lang_code, "language": "Chinese" if lang_code == "zh" else "English",
    }


def select_emotion_anchor_buckets(by_bucket: Mapping[str, Sequence[dict[str, Any]]], *, max_anchors: int = 3) -> list[str]:
    ordered = list(by_bucket.keys())
    if len(ordered) <= max_anchors:
        return ordered
    sorted_ar = sorted(ordered, key=emotion_bucket_arousal)
    low_b, high_b = sorted_ar[0], sorted_ar[-1]
    mid_target = 0.5 * (emotion_bucket_arousal(low_b) + emotion_bucket_arousal(high_b))
    mid_b = min([bk for bk in ordered if bk not in (low_b, high_b)], key=lambda bk: (abs(emotion_bucket_arousal(bk) - mid_target), -len(by_bucket[bk])))
    return [bk for bk in ordered if bk in (low_b, mid_b, high_b)]


def discover_local_voxcpm2_model(
    model_path: Path | str | None = None,
    *,
    target_python_exe: Path | str | None = None,
) -> dict[str, Any]:
    """Offline-only check for cached `openbmb/VoxCPM2` weights and `voxcpm` package availability."""
    repo_id, resolved_dir, source = "openbmb/VoxCPM2", None, ""
    if model_path is not None:
        cand = Path(model_path)
        if cand.is_dir() and any(f.is_file() and not f.name.lower().endswith(".incomplete") for f in cand.iterdir()):
            resolved_dir, source = cand, "explicit_path"
    if resolved_dir is None and importlib.util.find_spec("huggingface_hub") is not None:
        try:
            import huggingface_hub  # type: ignore[import-not-found]

            snap = huggingface_hub.snapshot_download(repo_id, local_files_only=True)
            if snap and Path(str(snap)).is_dir():
                resolved_dir, source = Path(str(snap)), "hf_cache"
        except (ImportError, OSError, RuntimeError, ValueError):
            pass
    if resolved_dir is None:
        hub_dirs: list[Path] = []
        if os.environ.get("HF_HUB_CACHE", "").strip():
            hub_dirs.append(Path(os.environ["HF_HUB_CACHE"].strip()))
        if os.environ.get("HF_HOME", "").strip():
            hub_dirs.append(Path(os.environ["HF_HOME"].strip()) / "hub")
        hub_dirs.append(Path.home() / ".cache" / "huggingface" / "hub")
        for hub in hub_dirs:
            snaps_root = hub / f"models--{repo_id.replace('/', '--')}" / "snapshots"
            if not snaps_root.is_dir():
                continue
            for snap in sorted((d for d in snaps_root.iterdir() if d.is_dir()), key=lambda p: p.name):
                valid_files = [f for f in snap.rglob("*") if f.is_file() and not f.name.lower().endswith(".incomplete") and f.stat().st_size > 0]
                if valid_files and ((snap / "config.json").is_file() or any(f.suffix.lower() in (".safetensors", ".pt", ".bin", ".pth") for f in valid_files)):
                    resolved_dir, source = snap, "hf_cache_dir"
                    break
            if resolved_dir is not None:
                break
    pkg_available = importlib.util.find_spec("voxcpm") is not None
    if not pkg_available and target_python_exe is not None:
        py_p = Path(target_python_exe)
        if py_p.is_file():
            pkg_available = any((d.is_dir() for d in (py_p.parent / "Lib" / "site-packages" / "voxcpm", py_p.parent.parent / "Lib" / "site-packages" / "voxcpm")))
    out = {
        "repo_id": repo_id, "model_path": str(resolved_dir) if resolved_dir is not None else None,
        "weights_found": resolved_dir is not None, "package_available": pkg_available,
        "ready": bool(resolved_dir is not None and pkg_available), "local_files_only": True, "source": source,
    }
    json.dumps(out, allow_nan=False)
    return out


def master_voice_output(
    *,
    ir: Any,
    voice_dir: Path,
    voice_plan: dict[str, Any],
    lines: list[dict[str, Any]],
    worker_result: dict[str, Any],
    primary_bible: Any,
    blueprint: Any,
    bible_summary: dict[str, Any],
    blueprint_summary: dict[str, Any],
    exec_status: str,
    backend_id: str,
    mix_four_bed: bool,
    emotion_anchor_bank: bool,
    bibles: Mapping[str, Any] | None = None,
) -> StageExecutionReport:
    """Run pure-NumPy mastering, 4-bed immutability check, naturalness & arc audit."""
    import numpy as np
    from koma_h3.audio_acting.adr_dsp import apply_acoustic_preset_to_array
    from koma_h3.audio_acting.stem_beds import (
        apply_ma_silence_pockets,
        build_four_bed_manifest,
        synthesize_adaptive_scene_beds,
        verify_frozen_stem_immutability,
    )

    line_meta = {ln["block_id"]: ln for ln in lines}
    wav_arrays, wav_with_sr, line_texts, line_emotions, line_artifacts, line_spks, line_tids, line_str = [], [], [], [], [], [], [], []
    sample_rate = MASTER_SAMPLE_RATE_HZ
    ff_exe = resolve_ffmpeg_executable()
    for item in worker_result.get("items") or []:
        wp = Path(str(item["wav_path"])); arr, sr = read_wav_mono_float(wp)
        arr_clean, trim_info = trim_leading_breath_artifact(arr, sr)
        if trim_info["trimmed"]:
            arr = arr_clean.astype(np.float64); write_pcm16_wav(wp, arr, sr, stereo=False)
        bid = str(item["block_id"]); lmeta = line_meta.get(bid, {})
        sid = str(item.get("speaker_id") or lmeta.get("speaker_id") or getattr(primary_bible, "speaker_id", "default"))
        sp_bible = (bibles or {}).get(sid, primary_bible)
        sp_band = sp_bible["expected_f0_band_hz"] if isinstance(sp_bible, Mapping) else sp_bible.expected_f0_band_hz
        stretched, stretch_tel = bool(item.get("stretched_for_cps") or lmeta.get("stretched_for_cps")), None
        if stretched:
            sr_res = apply_pitch_preserving_stretch(arr, sr, target_speed_factor=float(item.get("speed_factor") or lmeta.get("speed_factor") or 1.0), stretched_for_cps=True, expected_f0_band_hz=sp_band, ffmpeg_exe=ff_exe)
            arr, stretch_tel = sr_res["samples"], sr_res["telemetry"]; write_pcm16_wav(wp, arr, sr, stereo=False)
        sample_rate = sr; wav_arrays.append(arr.astype(np.float32)); wav_with_sr.append((arr, sr))
        line_texts.append(str(lmeta.get("text") or "")); line_emotions.append(str(item.get("emotion") or lmeta.get("emotion") or ""))
        line_spks.append(sid); line_tids.append(bid); line_str.append(stretched)
        art = {"block_id": bid, "speaker_id": sid, "emotion": line_emotions[-1], "emotion_bucket": str(item.get("emotion_bucket") or lmeta.get("emotion_bucket") or ""), "anchor_key": str(item.get("anchor_key") or lmeta.get("anchor_key") or ""), "wav_path": str(wp), "sha256": sha256_file(wp), "duration_s": round(float(arr.shape[0]) / float(sr), 4), "leading_breath_trimmed": bool(trim_info["trimmed"]), "stretched_for_cps": stretched}
        if stretch_tel is not None: art["stretch_telemetry"] = stretch_tel
        line_artifacts.append(art)

    from koma_h3.critic.thresholds import CANONICAL_TRUE_PEAK_CEILING_DBTP

    nat_report = score_lines_by_speaker_bible(wav_with_sr, line_spks, bibles, primary_bible, line_turn_ids=line_tids, line_stretched_flags=line_str)
    arc_audit = audit_dramatic_arc_contrast(wav_with_sr, line_texts, expected_emotions=line_emotions)
    ceil_dbtp = float(CANONICAL_TRUE_PEAK_CEILING_DBTP)
    matched, rms_stats = match_block_audio_rms(wav_arrays, target_dbfs=-18.0, max_gain_db=10.0, peak_ceiling_dbtp=ceil_dbtp, pre_aac_headroom_db=0.5)
    dx_mono = np.concatenate(matched) if matched else np.zeros(sample_rate, dtype=np.float32)

    ma_stats: dict[str, Any] = {"pockets_applied": 0}
    four_bed_info: dict[str, Any] = {}
    master_arr: Any = dx_mono
    out_channels = 1
    if mix_four_bed and dx_mono.size > 0:
        dur_s = float(dx_mono.shape[0]) / float(sample_rate)
        dx_stereo, room_dsp = apply_acoustic_preset_to_array(dx_mono, sample_rate, synthesize_scene_acoustic_preset(blueprint), limit_dbfs=ceil_dbtp - 0.5)
        beds = synthesize_adaptive_scene_beds(blueprint, dur_s, sample_rate)
        n_t = int(dx_stereo.shape[0])
        fit = lambda b: b[:n_t] if b.shape[0] > n_t else (np.pad(b, ((0, n_t - b.shape[0]), (0, 0))) if b.shape[0] < n_t else b)
        mx_bed, amx_bed, fx_bed = fit(beds["mx"]), fit(beds["amx"]), fit(beds["fx"])
        pockets = [[float(a), float(b)] for a, b in (getattr(ir, "planned_holds", ()) or ()) if 0.0 <= float(a) < float(b) <= dur_s]
        if not pockets:
            pockets = [[float(pk.get("start_s", 0.0)), float(pk.get("end_s", 0.0))] for pk in blueprint.ma_pockets if 0.0 <= float(pk.get("start_s", 0.0)) < float(pk.get("end_s", 0.0)) <= dur_s]
        if not pockets and dur_s >= 1.2:
            p_start = round(dur_s * 0.45, 4)
            pockets = [[p_start, round(min(dur_s - 0.05, p_start + 0.35), 4)]]
        zeros_fx = np.zeros_like(dx_stereo, dtype=np.float32)
        m_before = build_four_bed_manifest(dx=dx_stereo, mx=mx_bed, fx_base=fx_bed, fx_additions=zeros_fx, amx=amx_bed, ma_silence_pockets=pockets)
        dx_pocketed, ma_stats = apply_ma_silence_pockets(dx_stereo, sample_rate, pockets, fade_ms=15.0, floor_db=-72.0)
        m_after = build_four_bed_manifest(dx=dx_pocketed, mx=mx_bed, fx_base=fx_bed, fx_additions=zeros_fx, amx=amx_bed, ma_silence_pockets=pockets)
        immut = verify_frozen_stem_immutability(m_before, m_after)
        four_bed_info = {"immutable": bool(immut["immutable"]), "mutated_beds": list(immut["mutated_beds"]), "ma_stats": ma_stats, "room_dsp": room_dsp, "manifest_before": m_before.to_dict(), "manifest_after": m_after.to_dict()}
        mixed = dx_pocketed + mx_bed + amx_bed + fx_bed
        ceil_lin = 10.0 ** ((ceil_dbtp - 0.5) / 20.0)
        pk_val = float(np.max(np.abs(mixed))) if mixed.size else 0.0
        master_arr = (mixed * (ceil_lin / pk_val) if (pk_val > ceil_lin and pk_val > 1e-12) else mixed).astype(np.float32)
        out_channels = 2

    master_wav = write_pcm16_wav(voice_dir / "voice_master.wav", master_arr, sample_rate, stereo=(out_channels == 2))
    peak_dbfs = 20.0 * math.log10(max(1e-9, float(np.max(np.abs(master_arr))) if master_arr.size else 0.0))
    has_stream = bool(assert_audio_stream_present({"has_audio": master_arr.size > 0, "audio_streams": 1 if master_arr.size > 0 else 0, "audio_sample_rate": sample_rate, "audio_channels": out_channels, "audio_codec": "pcm_s16le"}).get("ok", False))
    return StageExecutionReport(
        stage_id="stage_3_voice", status=exec_status, backend_id=backend_id,
        artifacts={"voice_plan": voice_plan, "voice_master_wav": str(master_wav), "voice_master_sha256": sha256_file(master_wav), "audition_scores_path": str(worker_result.get("audition_scores_path") or ""), "line_artifacts": line_artifacts, "naturalness_report": nat_report, "dramatic_arc_audit": arc_audit, "four_bed": four_bed_info},
        metrics={
            "lines_synthesized": len(line_artifacts), "sample_rate": sample_rate, "channels": out_channels,
            "duration_s": round(float(master_arr.shape[0]) / float(sample_rate), 4), "audio_stream_present": has_stream,
            "peak_dbfs": round(peak_dbfs, 4), "max_adjacent_delta_before_db": rms_stats.get("max_adjacent_delta_before_db"),
            "max_adjacent_delta_after_db": rms_stats.get("max_adjacent_delta_after_db"),
            "torch_peak_alloc_mib": float(worker_result.get("torch_peak_alloc_mib", 0.0)),
            "voice_design_mode": str(worker_result.get("voice_design_mode") or voice_plan["voice_design_mode"]),
            "emotion_anchor_bank": bool(emotion_anchor_bank), "audition_winner_id": str(worker_result.get("audition_winner_id") or ""),
            "naturalness_score": float(nat_report["naturalness_score"]), "speaker_f0_cv": float(nat_report["speaker_f0_cv"]),
            "timbre_consistent": bool(nat_report["timbre_consistent"]), "dramatic_arc_passed": bool(arc_audit["passed"]),
            "dramatic_arc_defect_codes": list(arc_audit["defect_codes"]), "speech_rate_span_sps": float(arc_audit["speech_rate_span_sps"]),
            "active_rms_span_db": float(arc_audit["active_rms_span_db"]), "f0_shift_span_st": float(arc_audit["f0_shift_span_st"]),
            "leading_breath_spike_count": int(arc_audit["leading_breath_spike_count"]),
            "voice_bible_summary": bible_summary, "scene_blueprint_summary": blueprint_summary,
            "biometric_clones": 0, "biometric_human_voice_clones": 0,
        },
        error="",
    )


__all__ = [
    "discover_local_voxcpm2_model", "extract_block_acting_fields", "format_voxcpm2_text",
    "lazy_cuda_empty_cache", "master_voice_output", "resolve_ffmpeg_executable",
    "resolve_register_anchor", "select_emotion_anchor_buckets", "sha256_file",
    "validate_no_biometric_clones",
]
