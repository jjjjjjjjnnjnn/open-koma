"""VoxCPM2 single-model Design-Then-Lock subprocess worker (Apache-2.0).

Invoked via `python -X utf8 -B -m koma_h3._workers.voxcpm2_worker <job.json>`.
Reuses `koma_h3.audio_acting` DSP directly with zero duplicated trim/scoring logic and
zero heavy top-level imports.
"""

from __future__ import annotations

import gc
import inspect
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

from koma_h3.audio_acting.acting_dynamics import trim_leading_breath_artifact
from koma_h3.audio_acting.audio_common import MASTER_SAMPLE_RATE_HZ, sanitize_ascii_audition_slug
from koma_h3.audio_acting.audition_scorer import (
    audit_speech_intelligibility,
    score_cross_line_naturalness,
)

_PARENS_RE = re.compile(r"[()（）]+")
_SLUG_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _clean_parens(text: str) -> str:
    return " ".join(_PARENS_RE.sub(" ", str(text or "")).split())


def _safe_slug(raw_slug: str, fallback_id: str) -> str:
    txt = str(raw_slug or "").strip()
    if txt and _SLUG_RE.fullmatch(txt):
        return txt
    return sanitize_ascii_audition_slug(fallback_id)


def score_voxcpm2_take(
    wav_arr: Any,
    sample_rate: int,
    band: tuple[float, float] | list[float],
    expected_text: str = "",
) -> dict[str, Any]:
    """Score one VoxCPM2 candidate take, heavily penalizing tail cuts, swallowing, and F0 outliers."""
    f_lo, f_hi = float(band[0]), float(band[1])
    nat = score_cross_line_naturalness([(wav_arr, int(sample_rate))], expected_f0_band_hz=(f_lo, f_hi))
    intel = audit_speech_intelligibility(wav_arr, int(sample_rate), expected_text)
    line = nat["per_line"][0] if nat["per_line"] else {}
    f0_med = float(line.get("f0_median_hz", 0.0))
    oct_miss = (
        (math.log2(f_lo / f0_med) if f0_med < f_lo else (math.log2(f0_med / f_hi) if f0_med > f_hi else 0.0))
        if f0_med > 0.0
        else 0.0
    )
    f0_outlier = bool(oct_miss > 0.55)
    tail_trunc = bool(intel["tail_truncated"])
    swallowed = bool(intel["swallowed_syllables_suspected"])
    clean = not (tail_trunc or swallowed or f0_outlier)
    pen = (45.0 if tail_trunc else 0.0) + (40.0 if swallowed else 0.0) + (35.0 if f0_outlier else 0.0)
    return {
        "score": round(max(0.0, float(nat["naturalness_score"]) - pen), 3),
        "clean": clean,
        "f0_median_hz": round(f0_med, 2),
        "f0_pitch_iqr_st": float(line.get("f0_pitch_iqr_st", 0.0)),
        "pause_ratio": float(line.get("pause_ratio", 0.0)),
        "dyn_p90_p10_db": float(line.get("dyn_p90_p10_db", 0.0)),
        "tail_truncated": tail_trunc,
        "swallowed_syllables": swallowed,
        "f0_outlier": f0_outlier,
        "f0_octave_miss": round(oct_miss, 4),
    }


def run_voxcpm2_job(job_path: Path | str) -> dict[str, Any]:
    """Execute one VoxCPM2 offline design-then-controllable-lock JSON job."""
    import soundfile as sf  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    from voxcpm import VoxCPM  # type: ignore[import-not-found]

    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    local_ref = str(job["model_path"])
    audition_takes = max(1, int(job.get("audition_takes", 3)))
    line_audition_takes = max(1, int(job.get("line_audition_takes", 3)))

    t0 = time.monotonic()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model = VoxCPM.from_pretrained(local_ref, load_denoiser=False)
    sr = int(getattr(getattr(model, "tts_model", None), "sample_rate", MASTER_SAMPLE_RATE_HZ) or MASTER_SAMPLE_RATE_HZ)
    # Inspect the underlying `_generate` signature rather than the `**kwargs` facade.
    gen_sig = inspect.signature(getattr(model, "_generate", None) or model.generate)
    has_seed = "seed" in gen_sig.parameters
    has_norm = "normalize" in gen_sig.parameters
    has_denoise = "denoise" in gen_sig.parameters
    load_s = round(time.monotonic() - t0, 3)

    audition_dir = Path(job["audition_dir"])
    audition_dir.mkdir(parents=True, exist_ok=True)
    winners: dict[str, dict[str, Any]] = {}
    audition_reports: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []

    def _build_kwargs(text_val: str, seed_val: int, ref_wav: str | None = None) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "text": text_val,
            "cfg_value": 2.0,
            "inference_timesteps": 15,
            "normalize": False,
            "denoise": False,
        }
        if ref_wav is not None:
            kw["reference_wav_path"] = ref_wav
        if not has_norm:
            kw.pop("normalize", None)
        if not has_denoise:
            kw.pop("denoise", None)
        if has_seed:
            kw["seed"] = seed_val
        return kw

    try:
        for anc in job.get("anchors", []):
            sid = str(anc["speaker_id"])
            slug = _safe_slug(str(anc.get("speaker_slug") or ""), sid)
            desc = _clean_parens(anc["anchor_design_prompt"])
            cands: list[dict[str, Any]] = []
            for k in range(audition_takes):
                seed = 20261223 + k * 131
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                wav = model.generate(**_build_kwargs(f"({desc}){anc['anchor_text']}", seed))
                clean_w, tr_info = trim_leading_breath_artifact(wav, sr)
                take_id = f"{slug}_take_{k + 1:02d}"
                cand_p = audition_dir / f"{take_id}.wav"
                sf.write(str(cand_p), clean_w, sr)
                mt = score_voxcpm2_take(clean_w, sr, anc["expected_f0_band_hz"], anc["anchor_text"])
                cands.append({
                    "take_id": take_id,
                    "speaker_id": sid,
                    "speaker_slug": slug,
                    "wav_path": str(cand_p),
                    "sample_rate": sr,
                    "seed": seed,
                    "trim_info": tr_info,
                    **mt,
                })
            cands.sort(key=lambda c: (1 if c["clean"] else 0, c["score"]), reverse=True)
            win = cands[0]
            winners[sid] = win
            audition_reports.append({
                "speaker_id": sid,
                "speaker_slug": slug,
                "anchor_kind": "self_designed_synthetic_voxcpm2",
                "biometric_clones": 0,
                "winner_take_id": win["take_id"],
                "winner_wav_path": win["wav_path"],
                "winner_score": win["score"],
                "takes": cands,
            })

        Path(job["audition_scores_path"]).write_text(
            json.dumps({"auditions": audition_reports, "biometric_clones": 0}, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        for idx, ln in enumerate(job["lines"]):
            sid = str(ln.get("speaker_id", ""))
            win = winners.get(sid) or next(iter(winners.values()))
            ctrl = _clean_parens(ln.get("acting_ctrl") or ln.get("instruct") or "")
            band = ln.get("expected_f0_band_hz") or [110.0, 220.0]
            ts = time.monotonic()
            line_cands: list[tuple[Any, dict[str, Any], dict[str, Any], int, int]] = []
            for k in range(line_audition_takes):
                line_seed = 20262000 + idx * 97 + k * 131
                torch.manual_seed(line_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(line_seed)
                wav = model.generate(**_build_kwargs(f"({ctrl}){ln['text']}", line_seed, ref_wav=win["wav_path"]))
                clean_w, tr_info = trim_leading_breath_artifact(wav, sr)
                mt = score_voxcpm2_take(clean_w, sr, band, ln["text"])
                line_cands.append((clean_w, tr_info, mt, line_seed, k + 1))
            line_cands.sort(key=lambda t: (1 if t[2]["clean"] else 0, t[2]["score"]), reverse=True)
            best_w, best_tr, best_m, best_seed, best_k = line_cands[0]
            out_p = Path(ln["wav_path"])
            out_p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_p), best_w, sr)
            items.append({
                "block_id": ln["block_id"],
                "speaker_id": sid,
                "emotion": ln.get("emotion", ""),
                "emotion_bucket": ln.get("emotion_bucket", ""),
                "wav_path": str(out_p),
                "sample_rate": sr,
                "selected_take": best_k,
                "takes_tried": len(line_cands),
                "seed": best_seed,
                "audition_metrics": best_m,
                "trim_info": best_tr,
                "synth_wall_s": round(time.monotonic() - ts, 3),
            })

        peak_mib = (
            round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
            if torch.cuda.is_available()
            else 0.0
        )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    first_win = audition_reports[0]["winner_take_id"] if audition_reports else ""
    speaker_slugs = {r["speaker_id"]: r["speaker_slug"] for r in audition_reports}
    result: dict[str, Any] = {
        "load_s": load_s,
        "torch_peak_alloc_mib": peak_mib,
        "voice_design_mode": "voxcpm2_design_then_controllable_lock",
        "line_audition_takes": line_audition_takes,
        "audition_winner_id": first_win,
        "audition_scores_path": str(job["audition_scores_path"]),
        "speaker_slugs": speaker_slugs,
        "base_cache_hit": True,
        "biometric_clones": 0,
        "sample_rate": sr,
        "items": items,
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
        raise SystemExit("Usage: python -X utf8 -B -m koma_h3._workers.voxcpm2_worker <job.json>")
    run_voxcpm2_job(args[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
