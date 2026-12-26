"""Qwen3-TTS Design-Then-Lock subprocess worker (Apache-2.0).

Invoked via `python -X utf8 -B -m koma_h3._workers.tts_worker <job.json>`.
Reuses `koma_h3.audio_acting` DSP directly with zero duplicated trim/scoring logic and
zero heavy top-level imports.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

from koma_h3.audio_acting.acting_dynamics import trim_leading_breath_artifact
from koma_h3.audio_acting.audio_common import sanitize_ascii_audition_slug
from koma_h3.audio_acting.audition_scorer import score_cross_line_naturalness
from koma_h3.v3.audio.prosody_audit import resolve_base_speaker_lock, validate_base_lock_ready

_SLUG_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _resolve_local_model(ref: str) -> tuple[str, bool]:
    if ref and Path(ref).is_dir():
        return str(ref), True
    if not ref:
        return "", False
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

        return str(snapshot_download(ref, local_files_only=True)), True
    except (ImportError, OSError, RuntimeError, ValueError):
        return str(ref), False


def _score_candidate(wav_arr: Any, sample_rate: int, expected_band: list[float] | tuple[float, float]) -> dict[str, Any]:
    band = (float(expected_band[0]), float(expected_band[1]))
    nat = score_cross_line_naturalness([(wav_arr, int(sample_rate))], expected_f0_band_hz=band)
    line = nat["per_line"][0] if nat["per_line"] else {}
    return {
        "score": round(float(nat["naturalness_score"]), 3),
        "f0_median_hz": float(line.get("f0_median_hz", 0.0)),
        "f0_pitch_iqr_st": float(line.get("f0_pitch_iqr_st", 0.0)),
        "pause_ratio": float(line.get("pause_ratio", 0.0)),
        "dyn_p90_p10_db": float(line.get("dyn_p90_p10_db", 0.0)),
        "clip_ratio": float(line.get("clip_ratio", 0.0)),
    }


def _safe_slug(raw_slug: str, fallback_id: str) -> str:
    txt = str(raw_slug or "").strip()
    if txt and _SLUG_RE.fullmatch(txt):
        return txt
    return sanitize_ascii_audition_slug(fallback_id)


def run_tts_job(job_path: Path | str) -> dict[str, Any]:
    """Execute one Qwen3-TTS VoiceDesign + optional Base lock JSON job offline."""
    import soundfile as sf  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]

    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    vd_ref, _ = _resolve_local_model(str(job["model_id"]))
    design_then_lock = bool(job.get("design_then_lock", True))
    emotion_anchor_bank = bool(job.get("emotion_anchor_bank", True))
    audition_takes = max(1, int(job.get("audition_takes", 3)))
    base_id = str(job.get("base_model_id", ""))
    base_ref, base_cached = _resolve_local_model(base_id) if design_then_lock else ("", False)
    validate_base_lock_ready(design_then_lock, base_id, base_cached)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    peak_mib = 0.0
    t0 = time.monotonic()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    vd_model = Qwen3TTSModel.from_pretrained(vd_ref, device_map=device, dtype=dtype)
    load_s = round(time.monotonic() - t0, 3)

    audition_dir = Path(job["audition_dir"])
    audition_dir.mkdir(parents=True, exist_ok=True)
    winners: dict[str, dict[str, Any]] = {}
    winners_by_speaker: dict[str, dict[str, Any]] = {}
    audition_reports: list[dict[str, Any]] = []
    anchor_list = list(job.get("anchors", []))
    spk_counts: dict[str, int] = {}
    for anc in anchor_list:
        s_k = str(anc["speaker_id"])
        spk_counts[s_k] = spk_counts.get(s_k, 0) + 1

    items: list[dict[str, Any]] = []
    mode = "single_stage_voice_design_fallback" if design_then_lock else "single_stage_voice_design"
    try:
        for anc in anchor_list:
            sid = str(anc["speaker_id"])
            slug = _safe_slug(str(anc.get("speaker_slug") or ""), sid)
            reg_name = str(anc.get("register_name") or "neutral_core")
            reg_slug = sanitize_ascii_audition_slug(reg_name)
            anchor_key = str(anc.get("anchor_key") or f"{sid}::{reg_name}")
            prefix = f"{slug}_{reg_slug}" if spk_counts.get(sid, 1) > 1 else slug
            cands: list[dict[str, Any]] = []
            for k in range(audition_takes):
                seed = 20261222 + k * 131
                torch.manual_seed(seed)
                if device.startswith("cuda"):
                    torch.cuda.manual_seed_all(seed)
                wavs, sr = vd_model.generate_voice_design(
                    text=anc["anchor_text"],
                    language=anc["language"],
                    instruct=anc["anchor_design_prompt"],
                )
                clean_w, tr_info = trim_leading_breath_artifact(wavs[0], int(sr))
                take_id = f"{prefix}_take_{k + 1:02d}"
                cand_p = audition_dir / f"{take_id}.wav"
                sf.write(str(cand_p), clean_w, int(sr))
                metrics = _score_candidate(clean_w, int(sr), anc["expected_f0_band_hz"])
                cands.append({
                    "take_id": take_id,
                    "speaker_id": sid,
                    "speaker_slug": slug,
                    "register_name": reg_name,
                    "anchor_key": anchor_key,
                    "wav_path": str(cand_p),
                    "sample_rate": int(sr),
                    "seed": seed,
                    "trim_info": tr_info,
                    **metrics,
                })
            cands_sorted = sorted(cands, key=lambda c: c["score"], reverse=True)
            win = cands_sorted[0]
            win_entry = {
                "wav_path": win["wav_path"],
                "anchor_text": anc["anchor_text"],
                "take_id": win["take_id"],
                "score": win["score"],
                "speaker_slug": slug,
                "register_name": reg_name,
                "anchor_key": anchor_key,
                "speaker_id": sid,
            }
            winners[anchor_key] = win_entry
            winners_by_speaker.setdefault(sid, win_entry)
            audition_reports.append({
                "speaker_id": sid,
                "speaker_slug": slug,
                "register_name": reg_name,
                "anchor_key": anchor_key,
                "anchor_kind": "self_designed_synthetic_qwen3_vd",
                "biometric_clones": 0,
                "winner_take_id": win["take_id"],
                "winner_wav_path": win["wav_path"],
                "winner_score": win["score"],
                "takes": cands_sorted,
            })

        Path(job["audition_scores_path"]).write_text(
            json.dumps(
                {
                    "auditions": audition_reports,
                    "emotion_anchor_bank": emotion_anchor_bank,
                    "biometric_clones": 0,
                },
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )

        if not (design_then_lock and base_cached):
            for ln in job["lines"]:
                ts = time.monotonic()
                wavs, sr = vd_model.generate_voice_design(
                    text=ln["text"],
                    language=ln["language"],
                    instruct=ln["instruct"],
                )
                clean_w, tr_info = trim_leading_breath_artifact(wavs[0], int(sr))
                out_p = Path(ln["wav_path"])
                out_p.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(out_p), clean_w, int(sr))
                items.append({
                    "block_id": ln["block_id"],
                    "speaker_id": ln.get("speaker_id", ""),
                    "emotion": ln.get("emotion", ""),
                    "emotion_bucket": ln.get("emotion_bucket", ""),
                    "anchor_key": ln.get("anchor_key", ""),
                    "wav_path": str(out_p),
                    "sample_rate": int(sr),
                    "trim_info": tr_info,
                    "synth_wall_s": round(time.monotonic() - ts, 3),
                })

        if device.startswith("cuda"):
            peak_mib = max(peak_mib, round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2))
    finally:
        del vd_model
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    if design_then_lock and base_cached:
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        t1 = time.monotonic()
        base_model = Qwen3TTSModel.from_pretrained(base_ref, device_map=device, dtype=dtype)
        load_s = round(load_s + (time.monotonic() - t1), 3)
        try:
            prompt_cache: dict[str, Any] = {}
            spk_prompt_cache: dict[str, Any] = {}
            for ak, win in winners.items():
                p_obj = base_model.create_voice_clone_prompt(
                    ref_audio=win["wav_path"],
                    ref_text=win["anchor_text"],
                    x_vector_only_mode=False,
                )
                prompt_cache[ak] = p_obj
                spk_prompt_cache.setdefault(win["speaker_id"], p_obj)
            for ln in job["lines"]:
                ts = time.monotonic()
                sid = str(ln.get("speaker_id", ""))
                ak = str(ln.get("anchor_key", ""))
                p_items = resolve_base_speaker_lock(prompt_cache, spk_prompt_cache, ak, sid)
                wavs, sr = base_model.generate_voice_clone(
                    text=ln["text"],
                    language=ln["language"],
                    voice_clone_prompt=p_items,
                )
                clean_w, tr_info = trim_leading_breath_artifact(wavs[0], int(sr))
                out_p = Path(ln["wav_path"])
                out_p.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(out_p), clean_w, int(sr))
                items.append({
                    "block_id": ln["block_id"],
                    "speaker_id": sid,
                    "emotion": ln.get("emotion", ""),
                    "emotion_bucket": ln.get("emotion_bucket", ""),
                    "anchor_key": ak,
                    "wav_path": str(out_p),
                    "sample_rate": int(sr),
                    "trim_info": tr_info,
                    "synth_wall_s": round(time.monotonic() - ts, 3),
                })
            if device.startswith("cuda"):
                peak_mib = max(peak_mib, round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2))
            mode = "two_stage_design_then_lock"
        finally:
            del base_model
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

    first_win = audition_reports[0]["winner_take_id"] if audition_reports else ""
    speaker_slugs = {r["speaker_id"]: r["speaker_slug"] for r in audition_reports}
    result: dict[str, Any] = {
        "load_s": load_s,
        "torch_peak_alloc_mib": peak_mib,
        "voice_design_mode": mode,
        "emotion_anchor_bank": emotion_anchor_bank,
        "anchor_count": len(winners),
        "audition_winner_id": first_win,
        "audition_scores_path": str(job["audition_scores_path"]), "speaker_slugs": speaker_slugs,
        "base_cache_hit": bool(base_cached), "biometric_clones": 0, "items": items,
    }
    Path(job["result_path"]).write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        raise SystemExit("Usage: python -X utf8 -B -m koma_h3._workers.tts_worker <job.json>")
    run_tts_job(args[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
