"""Atomic Protocol-based stage executors for open-koma (zero top-level torch/ML imports).

Provides clean dependency-injected implementations for:
- Stage 1 Keyframe (`PlanOnlyKeyframeExecutor`)
- Stage 2 AV Diffusion (`PlanOnlyAVDiffusionExecutor`)
- Stage 3 Voice Synthesis & 4-bed mastering (`NativeVoiceSynthesisExecutor`)
- Stage 3 Cadence & Real-CUGAN 4K Finish (`NativeVideoFinishExecutor`)

No HTTP/WebSocket daemon calls are ever issued. When optional heavy runtimes live in an
isolated local Python environment, subprocess execution passes strict RFC-8259 JSON job
files via `argv` (`shell=False`, zero f-string path interpolation).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import gc
import glob
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from typing import Any

from koma_h3.audio_acting.acting_dynamics import (
    audit_dramatic_arc_contrast,
    classify_emotion_bucket,
    compile_per_line_acting_directive,
    emotion_bucket_arousal,
    trim_leading_breath_artifact,
)
from koma_h3.audio_acting.acting_router import FORBIDDEN_BIOMETRIC_ANCHOR_TAGS
from koma_h3.audio_acting.prosody_audit import assert_audio_stream_present
from koma_h3.audio_acting.voice_designer import (
    AutonomousAudioDesigner,
    audit_speech_intelligibility,
    score_cross_line_naturalness,
    synthesize_scene_acoustic_preset,
)
from koma_h3.contracts import StageExecutionReport
from koma_h3.runtime.chain_bridge import match_block_audio_rms
from koma_h3.runtime.native_av_ops import (
    LayerStreamBudgetPlanner,
    MOSAICacheScheduler,
    NativePrefixMaskSchedule,
    SinkFrameRoPEPhaseShift,
)
from koma_h3.runtime.native_vram_stage import NativeExecutionPolicy
from koma_h3.wish_brain.anime_acting_grammar import EFF_DPS_TARGET_BAND

_NEGATION_WORD_RE = re.compile(
    r"\b(?:not|no|never|without|don't|avoid|zero|\d+\s*hz)\b|不要|不能|没有|禁止|避免|毫无|播音腔",
    re.IGNORECASE,
)

_EMOTION_INSTRUCT_ZH: dict[str, str] = {
    "neutral": "自然克制的年轻声线，语气平实松弛，句间带自然停顿与呼吸感。",
    "calm": "沉稳温和的年轻声线，节奏舒缓清晰，尾音轻落自然。",
    "polite_sly": "表面礼貌克制的青年声线，语尾带一丝狡黠笑意，句间留自然气口。",
    "wary_flat": "压低嗓音警惕回应的成年声线，干脆克制，略带小心翼翼的呼吸。",
    "deadpan_triumph": "从容礼貌的青年声线，语调平稳沉着，暗含冷幽默分寸。",
    "ironic_calm": "冷静淡然的成年声线，吐字利落，语尾微扬带荒诞留白。",
    "sarcastic": "轻描淡写的反讽青年声线，停顿精准，节奏松弛。",
    "whisper": "贴近耳语的柔和声线，气声轻柔清晰，节奏缓慢。",
    "urgent": "紧凑利落的年轻声线，语速略快，咬字干脆有张力。",
    "restrained_tension": "克制紧绷的年轻声线，句首微顿，呼吸沉稳。",
    "grief": "低缓克制的青年声线，气息略沉，尾音带柔和余韵。",
    "angry_shout": "有力果断的年轻声线，字句清晰饱满，爆发收放利落。",
    "burst_laugh": "明快松弛的年轻声线，尾音轻扬带自然笑意。",
}

_WORKER_TRIM_BREATH_SRC = (
    "def _trim_leading_breath(wav_arr, sr, max_trim_ms=260.0, fade_in_ms=10.0):\n"
    "    mono = np.asarray(wav_arr, dtype=np.float64)\n"
    "    if mono.ndim == 2:\n"
    "        mono = mono.mean(axis=1)\n"
    "    mono = np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0).reshape(-1)\n"
    "    win_len = max(32, int(round(sr * 0.016)))\n"
    "    hop_len = max(16, int(round(sr * 0.005)))\n"
    "    if mono.size < max(64, int(round(sr * 0.12))) or mono.size < win_len:\n"
    "        return mono.astype(np.float32), {'trimmed': False, 'trimmed_ms': 0.0}\n"
    "    hop_ms = 1000.0 * hop_len / float(sr)\n"
    "    starts = np.arange(0, mono.size - win_len + 1, hop_len, dtype=np.int64)\n"
    "    rms = np.array([math.sqrt(float(np.mean(mono[s:s+win_len]**2))) for s in starts], dtype=np.float64)\n"
    "    dbfs = 20.0 * np.log10(np.maximum(rms, 1e-6))\n"
    "    p90 = float(np.percentile(dbfs, 90.0))\n"
    "    if p90 < -55.0:\n"
    "        return mono.astype(np.float32), {'trimmed': False, 'trimmed_ms': 0.0}\n"
    "    scan_n = min(int(starts.size), int(math.ceil((max_trim_ms + 240.0) * sr / 1000.0 / hop_len)) + 1)\n"
    "    max_tr_f = max(1, int(math.floor(max_trim_ms * sr / 1000.0 / hop_len)))\n"
    "    max_tr_s = min(mono.size, int(round(max_trim_ms * sr / 1000.0)))\n"
    "    b_floor = max(-52.0, p90 - 36.0)\n"
    "    b_start = next((i for i in range(min(scan_n, max_tr_f)) if dbfs[i] >= b_floor), -1)\n"
    "    if b_start < 0:\n"
    "        return mono.astype(np.float32), {'trimmed': False, 'trimmed_ms': 0.0}\n"
    "    b_end, dips = b_start, 0\n"
    "    for i in range(b_start, scan_n):\n"
    "        if dbfs[i] >= b_floor:\n"
    "            b_end, dips = i, 0\n"
    "        else:\n"
    "            dips += 1\n"
    "            if dips >= 2:\n"
    "                break\n"
    "    if (b_end + 1) * hop_ms > max_trim_ms:\n"
    "        return mono.astype(np.float32), {'trimmed': False, 'trimmed_ms': 0.0}\n"
    "    b_pk = float(np.max(dbfs[b_start:b_end+1]))\n"
    "    v_thr = max(-58.0, min(p90 - 20.0, b_pk - 6.0))\n"
    "    v_start = b_end + 1\n"
    "    v_end = v_start\n"
    "    while v_end < scan_n and dbfs[v_end] < v_thr:\n"
    "        v_end += 1\n"
    "    if (v_end - v_start) * hop_ms < 30.0 or v_end >= scan_n:\n"
    "        return mono.astype(np.float32), {'trimmed': False, 'trimmed_ms': 0.0}\n"
    "    min_lag, max_lag = max(2, int(math.floor(sr / 450.0))), min(win_len - 2, int(math.ceil(sr / 70.0)))\n"
    "    hann = np.hanning(win_len)\n"
    "    freqs = np.fft.rfftfreq(win_len, d=1.0 / float(sr))\n"
    "    def _vp(seg):\n"
    "        c = seg - np.mean(seg)\n"
    "        if float(np.dot(c, c)) <= 1e-10:\n"
    "            return 0.0\n"
    "        nf = 1 << (2 * win_len - 1).bit_length()\n"
    "        sp = np.fft.rfft(c * hann, n=nf)\n"
    "        ac = np.fft.irfft(sp * np.conj(sp), n=nf)[:win_len]\n"
    "        return float(np.max(ac[min_lag:max_lag+1] / ac[0])) if ac[0] > 1e-12 else 0.0\n"
    "    b_v, b_z, b_hf = [], [], []\n"
    "    for i in range(b_start, b_end + 1):\n"
    "        seg = mono[int(starts[i]):int(starts[i])+win_len]\n"
    "        c = seg - np.mean(seg)\n"
    "        b_v.append(_vp(seg))\n"
    "        sg = np.signbit(c)\n"
    "        b_z.append(float(np.mean(sg[1:] != sg[:-1])) if c.size > 1 else 0.0)\n"
    "        pw = np.abs(np.fft.rfft(c * hann)) ** 2\n"
    "        tot = float(np.sum(pw[freqs > 20.0]))\n"
    "        b_hf.append(float(np.sum(pw[freqs >= 2000.0])) / tot if tot > 1e-12 else 0.0)\n"
    "    if not ((float(np.median(b_v)) < 0.45 and float(np.max(b_v)) < 0.62) or float(np.mean(b_z)) >= 0.22 or float(np.mean(b_hf)) >= 0.40):\n"
    "        return mono.astype(np.float32), {'trimmed': False, 'trimmed_ms': 0.0}\n"
    "    on_floor = max(-48.0, p90 - 24.0)\n"
    "    on_idx, vc = v_end, 0\n"
    "    found = False\n"
    "    for i in range(v_end, min(int(starts.size), v_end + max(6, int(math.ceil(180.0 / hop_ms))))):\n"
    "        if dbfs[i] >= on_floor and _vp(mono[int(starts[i]):int(starts[i])+win_len]) >= 0.42:\n"
    "            if not found:\n"
    "                on_idx, found = i, True\n"
    "            vc += 1\n"
    "            if vc >= 3:\n"
    "                break\n"
    "    if vc < 2:\n"
    "        return mono.astype(np.float32), {'trimmed': False, 'trimmed_ms': 0.0}\n"
    "    tr = min(max_tr_s, max(0, int(starts[on_idx]) - int(round(sr * 0.010))))\n"
    "    be = min(mono.size, int(starts[b_end]) + win_len)\n"
    "    if tr < be:\n"
    "        tr = min(max_tr_s, be)\n"
    "    if tr <= 0 or (mono.size - tr) < max(32, int(round(sr * 0.08))):\n"
    "        return mono.astype(np.float32), {'trimmed': False, 'trimmed_ms': 0.0}\n"
    "    out = mono[tr:].copy()\n"
    "    fn = min(out.size, max(0, int(round(sr * fade_in_ms / 1000.0))))\n"
    "    if fn >= 2:\n"
    "        out[:fn] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fn, dtype=np.float64)))\n"
    "    return out.astype(np.float32), {'trimmed': True, 'trimmed_ms': round(1000.0 * tr / float(sr), 2)}\n"
)

_TTS_WORKER_CODE = (
    "import gc, hashlib, json, math, re, sys, time\n"
    "from pathlib import Path\n"
    "import numpy as np\n"
    "import soundfile as sf\n"
    "import torch\n"
    "from qwen_tts import Qwen3TTSModel\n"
    "def _ascii_slug(raw_id):\n"
    "    s = str(raw_id or '').strip()\n"
    "    if s and re.fullmatch(r'[A-Za-z0-9_-]{1,64}', s):\n"
    "        return s\n"
    "    return 'spk_' + hashlib.sha256(s.encode('utf-8')).hexdigest()[:8]\n"
    "def _resolve_local(ref):\n"
    "    if Path(ref).is_dir():\n"
    "        return str(ref), True\n"
    "    try:\n"
    "        from huggingface_hub import snapshot_download\n"
    "        return str(snapshot_download(ref, local_files_only=True)), True\n"
    "    except Exception:\n"
    "        return str(ref), False\n"
    + _WORKER_TRIM_BREATH_SRC
    + "def _score_candidate(wav_arr, sr, band):\n"
    "    mono = np.asarray(wav_arr, dtype=np.float64)\n"
    "    if mono.ndim == 2:\n"
    "        mono = mono.mean(axis=1)\n"
    "    mono = np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0).reshape(-1)\n"
    "    if mono.size < max(64, int(sr * 0.15)):\n"
    "        return {'score': 0.0, 'f0_median_hz': 0.0, 'f0_pitch_iqr_st': 0.0, 'pause_ratio': 1.0, 'dyn_p90_p10_db': 0.0, 'clip_ratio': 0.0}\n"
    "    clip_r = float(np.mean(np.abs(mono) >= 0.999))\n"
    "    p_win = max(16, int(round(sr * 0.020)))\n"
    "    p_hop = max(8, int(round(sr * 0.010)))\n"
    "    rms_list = [math.sqrt(float(np.mean(mono[s:s+p_win]**2))) for s in range(0, mono.size - p_win + 1, p_hop)]\n"
    "    dbfs = 20.0 * np.log10(np.maximum(np.asarray(rms_list, dtype=np.float64), 1e-6))\n"
    "    pk_db = float(np.max(dbfs)) if dbfs.size else -120.0\n"
    "    sil_db = max(-48.0, pk_db - 28.0)\n"
    "    pause_r = float(np.mean(dbfs < sil_db)) if dbfs.size else 1.0\n"
    "    p10, p90 = np.percentile(dbfs, [10.0, 90.0])\n"
    "    dyn_db = float(max(0.0, p90 - p10))\n"
    "    f_win = max(64, int(round(sr * 0.036)))\n"
    "    min_lag = max(2, int(math.floor(sr / 450.0)))\n"
    "    max_lag = min(f_win - 2, int(math.ceil(sr / 70.0)))\n"
    "    win_fn = np.hanning(f_win)\n"
    "    sil_lin = 10.0 ** (sil_db / 20.0)\n"
    "    f0s = []\n"
    "    for s in range(0, mono.size - f_win + 1, p_hop):\n"
    "        seg = mono[s:s+f_win]\n"
    "        if math.sqrt(float(np.mean(seg*seg))) < max(sil_lin, 1e-4):\n"
    "            continue\n"
    "        x = (seg - np.mean(seg)) * win_fn\n"
    "        nfft = 1 << (2 * f_win - 1).bit_length()\n"
    "        sp = np.fft.rfft(x, n=nfft)\n"
    "        ac = np.fft.irfft(sp * np.conj(sp), n=nfft)[:f_win]\n"
    "        if ac[0] <= 1e-12:\n"
    "            continue\n"
    "        nac = ac / ac[0]\n"
    "        sl = nac[min_lag:max_lag+1]\n"
    "        if sl.size == 0:\n"
    "            continue\n"
    "        pk = int(np.argmax(sl))\n"
    "        if float(sl[pk]) < 0.45:\n"
    "            continue\n"
    "        lag = min_lag + pk\n"
    "        if 0 < lag < f_win - 1:\n"
    "            den = nac[lag-1] - 2.0*nac[lag] + nac[lag+1]\n"
    "            if abs(den) > 1e-12:\n"
    "                lag = lag + max(-0.5, min(0.5, 0.5*(nac[lag-1]-nac[lag+1])/den))\n"
    "        hz = float(sr) / float(lag)\n"
    "        if 70.0 <= hz <= 450.0:\n"
    "            f0s.append(hz)\n"
    "    if len(f0s) >= 3:\n"
    "        arr = np.asarray(f0s, dtype=np.float64)\n"
    "        f0_med = float(np.median(arr))\n"
    "        st = 12.0 * np.log2(arr / max(f0_med, 1e-6))\n"
    "        q25, q75 = np.percentile(st, [25.0, 75.0])\n"
    "        iqr_st = float(q75 - q25)\n"
    "    else:\n"
    "        f0_med = float(np.median(f0s)) if f0s else 0.0\n"
    "        iqr_st = 0.0\n"
    "    lo, hi = float(band[0]), float(band[1])\n"
    "    mid = 0.5 * (lo + hi)\n"
    "    half = max(10.0, 0.5 * (hi - lo))\n"
    "    s_reg = max(0.0, 35.0 * (1.0 - 0.55 * min(2.0, abs(f0_med - mid) / half))) if len(f0s) >= 3 else 0.0\n"
    "    s_iqr = min(25.0, 25.0 * (iqr_st / 3.0))\n"
    "    s_dyn = min(20.0, 20.0 * (dyn_db / 50.0))\n"
    "    s_p = 20.0 if 0.08 <= pause_r <= 0.55 else max(0.0, 20.0 * (1.0 - min(abs(pause_r - 0.08), abs(pause_r - 0.55)) / 0.30))\n"
    "    pen = 0.0\n"
    "    if len(f0s) >= 3 and (f0_med < lo or f0_med > hi):\n"
    "        pen += min(50.0, 18.0 + 0.25 * ((lo - f0_med) if f0_med < lo else (f0_med - hi)))\n"
    "    if clip_r > 0.0:\n"
    "        pen += 35.0\n"
    "    sc = max(0.0, min(100.0, s_reg + s_iqr + s_dyn + s_p - pen))\n"
    "    return {'score': round(sc, 3), 'f0_median_hz': round(f0_med, 2), 'f0_pitch_iqr_st': round(iqr_st, 4), 'pause_ratio': round(pause_r, 4), 'dyn_p90_p10_db': round(dyn_db, 2), 'clip_ratio': round(clip_r, 6)}\n"
    "job = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
    "vd_ref, _ = _resolve_local(job['model_id'])\n"
    "design_then_lock = bool(job.get('design_then_lock', True))\n"
    "emotion_anchor_bank = bool(job.get('emotion_anchor_bank', True))\n"
    "audition_takes = max(1, int(job.get('audition_takes', 3)))\n"
    "base_ref, base_cached = _resolve_local(job.get('base_model_id', '')) if design_then_lock else ('', False)\n"
    "device = 'cuda:0' if torch.cuda.is_available() else 'cpu'\n"
    "dtype = torch.bfloat16 if device.startswith('cuda') else torch.float32\n"
    "peak_mib = 0.0\n"
    "t0 = time.monotonic()\n"
    "if device.startswith('cuda'):\n"
    "    torch.cuda.reset_peak_memory_stats()\n"
    "vd_model = Qwen3TTSModel.from_pretrained(vd_ref, device_map=device, dtype=dtype)\n"
    "load_s = round(time.monotonic() - t0, 3)\n"
    "audition_dir = Path(job['audition_dir'])\n"
    "audition_dir.mkdir(parents=True, exist_ok=True)\n"
    "winners = {}\n"
    "winners_by_speaker = {}\n"
    "audition_reports = []\n"
    "anchor_list = list(job.get('anchors', []))\n"
    "spk_counts = {}\n"
    "for anc in anchor_list:\n"
    "    s_k = str(anc['speaker_id'])\n"
    "    spk_counts[s_k] = spk_counts.get(s_k, 0) + 1\n"
    "for anc in anchor_list:\n"
    "    sid = str(anc['speaker_id'])\n"
    "    slug = str(anc.get('speaker_slug') or _ascii_slug(sid))\n"
    "    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', slug):\n"
    "        slug = _ascii_slug(sid)\n"
    "    reg_name = str(anc.get('register_name') or 'neutral_core')\n"
    "    reg_slug = _ascii_slug(reg_name)\n"
    "    anchor_key = str(anc.get('anchor_key') or f'{sid}::{reg_name}')\n"
    "    prefix = f'{slug}_{reg_slug}' if spk_counts.get(sid, 1) > 1 else slug\n"
    "    cands = []\n"
    "    for k in range(audition_takes):\n"
    "        seed = 20261222 + k * 131\n"
    "        torch.manual_seed(seed)\n"
    "        if device.startswith('cuda'):\n"
    "            torch.cuda.manual_seed_all(seed)\n"
    "        wavs, sr = vd_model.generate_voice_design(text=anc['anchor_text'], language=anc['language'], instruct=anc['anchor_design_prompt'])\n"
    "        clean_w, tr_info = _trim_leading_breath(wavs[0], int(sr))\n"
    "        take_id = f'{prefix}_take_{k+1:02d}'\n"
    "        cand_p = audition_dir / f'{take_id}.wav'\n"
    "        sf.write(str(cand_p), clean_w, int(sr))\n"
    "        metrics = _score_candidate(clean_w, int(sr), anc['expected_f0_band_hz'])\n"
    "        cands.append({'take_id': take_id, 'speaker_id': sid, 'speaker_slug': slug, 'register_name': reg_name, 'anchor_key': anchor_key, 'wav_path': str(cand_p), 'sample_rate': int(sr), 'seed': seed, 'trim_info': tr_info, **metrics})\n"
    "    cands_sorted = sorted(cands, key=lambda c: c['score'], reverse=True)\n"
    "    win = cands_sorted[0]\n"
    "    win_entry = {'wav_path': win['wav_path'], 'anchor_text': anc['anchor_text'], 'take_id': win['take_id'], 'score': win['score'], 'speaker_slug': slug, 'register_name': reg_name, 'anchor_key': anchor_key, 'speaker_id': sid}\n"
    "    winners[anchor_key] = win_entry\n"
    "    winners_by_speaker.setdefault(sid, win_entry)\n"
    "    audition_reports.append({'speaker_id': sid, 'speaker_slug': slug, 'register_name': reg_name, 'anchor_key': anchor_key, 'anchor_kind': 'self_designed_synthetic_qwen3_vd', 'biometric_clones': 0, 'winner_take_id': win['take_id'], 'winner_wav_path': win['wav_path'], 'winner_score': win['score'], 'takes': cands_sorted})\n"
    "Path(job['audition_scores_path']).write_text(json.dumps({'auditions': audition_reports, 'emotion_anchor_bank': emotion_anchor_bank, 'biometric_clones': 0}, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8', newline='\\n')\n"
    "items = []\n"
    "mode = 'single_stage_voice_design_fallback' if design_then_lock else 'single_stage_voice_design'\n"
    "if not (design_then_lock and base_cached):\n"
    "    for ln in job['lines']:\n"
    "        ts = time.monotonic()\n"
    "        wavs, sr = vd_model.generate_voice_design(text=ln['text'], language=ln['language'], instruct=ln['instruct'])\n"
    "        clean_w, tr_info = _trim_leading_breath(wavs[0], int(sr))\n"
    "        out_p = Path(ln['wav_path'])\n"
    "        out_p.parent.mkdir(parents=True, exist_ok=True)\n"
    "        sf.write(str(out_p), clean_w, int(sr))\n"
    "        items.append({'block_id': ln['block_id'], 'speaker_id': ln.get('speaker_id', ''), 'emotion': ln.get('emotion', ''), 'emotion_bucket': ln.get('emotion_bucket', ''), 'anchor_key': ln.get('anchor_key', ''), 'wav_path': str(out_p), 'sample_rate': int(sr), 'trim_info': tr_info, 'synth_wall_s': round(time.monotonic() - ts, 3)})\n"
    "if device.startswith('cuda'):\n"
    "    peak_mib = max(peak_mib, round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2))\n"
    "del vd_model\n"
    "gc.collect()\n"
    "if device.startswith('cuda'):\n"
    "    torch.cuda.empty_cache()\n"
    "if design_then_lock and base_cached:\n"
    "    if device.startswith('cuda'):\n"
    "        torch.cuda.reset_peak_memory_stats()\n"
    "    t1 = time.monotonic()\n"
    "    base_model = Qwen3TTSModel.from_pretrained(base_ref, device_map=device, dtype=dtype)\n"
    "    load_s = round(load_s + (time.monotonic() - t1), 3)\n"
    "    prompt_cache = {}\n"
    "    spk_prompt_cache = {}\n"
    "    for ak, win in winners.items():\n"
    "        p_obj = base_model.create_voice_clone_prompt(ref_audio=win['wav_path'], ref_text=win['anchor_text'], x_vector_only_mode=False)\n"
    "        prompt_cache[ak] = p_obj\n"
    "        spk_prompt_cache.setdefault(win['speaker_id'], p_obj)\n"
    "    for ln in job['lines']:\n"
    "        ts = time.monotonic()\n"
    "        sid = str(ln.get('speaker_id', ''))\n"
    "        ak = str(ln.get('anchor_key', ''))\n"
    "        p_items = prompt_cache.get(ak) or spk_prompt_cache.get(sid) or next(iter(prompt_cache.values()))\n"
    "        wavs, sr = base_model.generate_voice_clone(text=ln['text'], language=ln['language'], voice_clone_prompt=p_items)\n"
    "        clean_w, tr_info = _trim_leading_breath(wavs[0], int(sr))\n"
    "        out_p = Path(ln['wav_path'])\n"
    "        out_p.parent.mkdir(parents=True, exist_ok=True)\n"
    "        sf.write(str(out_p), clean_w, int(sr))\n"
    "        items.append({'block_id': ln['block_id'], 'speaker_id': sid, 'emotion': ln.get('emotion', ''), 'emotion_bucket': ln.get('emotion_bucket', ''), 'anchor_key': ak, 'wav_path': str(out_p), 'sample_rate': int(sr), 'trim_info': tr_info, 'synth_wall_s': round(time.monotonic() - ts, 3)})\n"
    "    if device.startswith('cuda'):\n"
    "        peak_mib = max(peak_mib, round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2))\n"
    "    del base_model\n"
    "    gc.collect()\n"
    "    if device.startswith('cuda'):\n"
    "        torch.cuda.empty_cache()\n"
    "    mode = 'two_stage_design_then_lock'\n"
    "first_win = audition_reports[0]['winner_take_id'] if audition_reports else ''\n"
    "speaker_slugs = {r['speaker_id']: r['speaker_slug'] for r in audition_reports}\n"
    "Path(job['result_path']).write_text(json.dumps({'load_s': load_s, 'torch_peak_alloc_mib': peak_mib, 'voice_design_mode': mode, 'emotion_anchor_bank': emotion_anchor_bank, 'anchor_count': len(winners), 'audition_winner_id': first_win, 'audition_scores_path': str(job['audition_scores_path']), 'speaker_slugs': speaker_slugs, 'base_cache_hit': bool(base_cached), 'biometric_clones': 0, 'items': items}, ensure_ascii=False, allow_nan=False), encoding='utf-8', newline='\\n')\n"
)

_UPSCALE_WORKER_CODE = (
    "import json, sys\n"
    "from pathlib import Path\n"
    "job = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
    "sys.path.insert(0, job['repo_root'])\n"
    "from koma_h3.runtime.upscale_4k import upscale_video_real_cugan_streaming\n"
    "import torch\n"
    "if torch.cuda.is_available():\n"
    "    torch.cuda.reset_peak_memory_stats()\n"
    "res = upscale_video_real_cugan_streaming(\n"
    "    job['input_mp4'], job['output_mp4'],\n"
    "    model_path=job['model_path'],\n"
    "    target_width=int(job['target_width']),\n"
    "    target_height=int(job['target_height']),\n"
    "    satsuei_polish=bool(job['satsuei_polish']),\n"
    "    use_gpu=bool(job['use_gpu']),\n"
    ")\n"
    "res['torch_peak_alloc_mib'] = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0\n"
    "Path(job['result_path']).write_text(json.dumps(res, ensure_ascii=False, allow_nan=False), encoding='utf-8', newline='\\n')\n"
)


_ASCII_SLUG_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def resolve_ffmpeg_executable() -> Path | None:
    """Locate ffmpeg via PATH, lazy `imageio_ffmpeg`, and common Windows install paths.

    Ensures `post_aac_dbtp` and MP4 export succeed even when ffmpeg is absent from global PATH.
    """
    on_path = shutil.which("ffmpeg")
    if on_path:
        p = Path(on_path)
        if p.is_file():
            return p
    try:
        from koma_h3._compat.io_utils import find_ffmpeg

        found = find_ffmpeg()
        if found is not None and found.is_file():
            return found
    except Exception:
        pass
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe:
            p = Path(str(exe))
            if p.is_file():
                return p
    except Exception:
        pass

    candidate_patterns: list[str] = []
    comfy_root = os.environ.get("COMFYUI_ROOT", "").strip()
    if comfy_root:
        candidate_patterns.append(
            str(Path(comfy_root) / "python_embeded" / "Lib" / "site-packages" / "imageio_ffmpeg" / "binaries" / "ffmpeg*.exe")
        )
    candidate_patterns.extend([
        str(Path.home() / "Desktop" / "ComfyUI_windows_portable" / "python_embeded" / "Lib" / "site-packages" / "imageio_ffmpeg" / "binaries" / "ffmpeg*.exe"),
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        r"C:\ProgramData\chocolatey\bin\ffmpeg.exe",
    ])
    for pattern in candidate_patterns:
        matches = sorted(glob.glob(pattern)) if any(ch in pattern for ch in "*?[") else [pattern]
        for raw in reversed(matches):
            p = Path(raw)
            if p.is_file():
                return p
    return None


def sanitize_ascii_audition_slug(speaker_id: str) -> str:
    """Map any Unicode/arbitrary speaker_id to a deterministic ASCII-safe filename slug."""
    raw = str(speaker_id or "").strip()
    if raw and _ASCII_SLUG_RE.fullmatch(raw):
        return raw
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    return f"spk_{digest}"


def _resolve_register_anchor(bible: Any, register_name: str = "neutral_core") -> dict[str, Any]:
    """Read optional multi-register `anchor_bank` / `registers` metadata without hard-coupling."""
    want = str(register_name or "neutral_core").strip() or "neutral_core"
    is_map = isinstance(bible, Mapping)
    base_prompt = str(bible.get("anchor_design_prompt", "") if is_map else getattr(bible, "anchor_design_prompt", ""))
    bank = bible.get("anchor_bank") if is_map else getattr(bible, "anchor_bank", None)
    if bank is None:
        bank = bible.get("registers") if is_map else getattr(bible, "registers", None)

    if isinstance(bank, Mapping) and bank:
        avail = [str(k) for k in bank.keys()]
        sel_key = want if want in bank else ("neutral_core" if "neutral_core" in bank else avail[0])
        entry = bank[sel_key]
        prompt = base_prompt
        meta: Any = None
        if isinstance(entry, Mapping):
            cand_p = str(
                entry.get("anchor_design_prompt")
                or entry.get("prompt")
                or entry.get("design_prompt")
                or ""
            ).strip()
            if cand_p:
                prompt = cand_p
            meta = dict(entry)
        elif isinstance(entry, str) and entry.strip():
            prompt = entry.strip()
            meta = {"anchor_design_prompt": prompt}
        return {
            "register_name": sel_key,
            "anchor_bank_available": True,
            "available_registers": avail,
            "selected_register_meta": meta,
            "anchor_design_prompt": prompt,
        }

    if isinstance(bank, Sequence) and not isinstance(bank, (str, bytes)) and bank:
        by_name: dict[str, Mapping[str, Any]] = {}
        for item in bank:
            if isinstance(item, Mapping):
                rn = str(item.get("register_name") or item.get("name") or "").strip()
                if rn:
                    by_name[rn] = item
        if by_name:
            avail = list(by_name.keys())
            sel_key = want if want in by_name else ("neutral_core" if "neutral_core" in by_name else avail[0])
            entry = by_name[sel_key]
            cand_p = str(
                entry.get("anchor_design_prompt")
                or entry.get("prompt")
                or entry.get("design_prompt")
                or ""
            ).strip()
            return {
                "register_name": sel_key,
                "anchor_bank_available": True,
                "available_registers": avail,
                "selected_register_meta": dict(entry),
                "anchor_design_prompt": cand_p or base_prompt,
            }

    return {
        "register_name": want,
        "anchor_bank_available": False,
        "available_registers": [],
        "selected_register_meta": None,
        "anchor_design_prompt": base_prompt,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _lazy_cuda_empty_cache() -> None:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.empty_cache()
    except Exception:
        return


def _positive_voice_instruct(emotion: str, acting_cue: str) -> str:
    emo_key = str(emotion or "neutral").strip().lower()
    base = _EMOTION_INSTRUCT_ZH.get(emo_key, _EMOTION_INSTRUCT_ZH["neutral"])
    cue = _NEGATION_WORD_RE.sub("", str(acting_cue or "")).strip()
    if cue and cue.isascii():
        return f"{base} Delivery nuance: {cue}."
    return base


def _validate_no_biometric_clones(ir: Any) -> None:
    for blk in getattr(ir, "blocks", ()):
        route = dict(getattr(blk, "acting_route", None) or {})
        candidates = [
            str(getattr(blk, "speaker_id", "") or ""),
            str(getattr(blk, "ref_audio", "") or ""),
            str(route.get("voice_anchor_tag") or ""),
            str(route.get("voice_anchor_license") or ""),
            str(route.get("anchor_kind") or ""),
            str(route.get("speaker_id") or ""),
        ]
        for raw in candidates:
            low = raw.lower()
            for tag in FORBIDDEN_BIOMETRIC_ANCHOR_TAGS:
                if tag in low:
                    raise ValueError(
                        f"Biometric or unconsented voice cloning tag '{tag}' forbidden in block "
                        f"{getattr(blk, 'block_id', '?')}: {raw!r}"
                    )


def _read_wav_mono_f32(path: Path) -> tuple[Any, int]:
    import numpy as np

    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw}")
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    return arr.astype(np.float32), int(sr)


def _write_wav_pcm16(path: Path, samples: Any, sample_rate: int) -> None:
    import numpy as np

    arr = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    if arr.ndim == 2:
        nch = int(arr.shape[1])
        pcm = (arr * 32767.0).astype(np.int16).tobytes()
    else:
        nch = 1
        pcm = (arr.reshape(-1) * 32767.0).astype(np.int16).tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(nch)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm)


class PlanOnlyKeyframeExecutor:
    """Honest Stage 1 planner emitting keyframe geometry & palette metadata without pixels."""

    def execute_keyframe(
        self,
        ir: Any,
        *,
        out_dir: Path | None = None,
        dry_run: bool = True,
    ) -> StageExecutionReport:
        _ = out_dir
        first_cs = ir.color_script[0]["color_script"] if ir.color_script else {}
        keyframe_plan = {
            "backend_mode": "native_in_process_keyframe",
            "width": int(ir.width),
            "height": int(ir.height),
            "target_width": int(ir.target_width),
            "target_height": int(ir.target_height),
            "primary_palette": str(first_cs.get("palette_name") or ""),
            "dominant_hex": str(first_cs.get("dominant_hex") or ""),
            "active_props": list((ir.story_script or {}).get("active_props") or ()),
            "dry_run": bool(dry_run),
        }
        return StageExecutionReport(
            stage_id="stage_1_keyframe",
            status="plan_only",
            backend_id="native_keyframe_planner",
            artifacts={"keyframe_plan": keyframe_plan},
            metrics={"pixels_rendered": 0},
            error="",
        )


class PlanOnlyAVDiffusionExecutor:
    """Honest Stage 2 planner emitting streaming VRAM, prefix mask, RoPE, and cache plans."""

    def __init__(self, policy: NativeExecutionPolicy | None = None) -> None:
        self.policy = policy if policy is not None else NativeExecutionPolicy()

    def execute_diffusion(
        self,
        ir: Any,
        *,
        keyframe_report: StageExecutionReport | None = None,
        out_dir: Path | None = None,
        dry_run: bool = True,
    ) -> StageExecutionReport:
        _ = (keyframe_report, out_dir, dry_run)
        layer_plan = LayerStreamBudgetPlanner.plan_layer_streaming(
            vram_budget_mib=self.policy.vram_budget_mib
        )
        cuda_kernels = LayerStreamBudgetPlanner.probe_native_cuda_kernels()
        prefix_plans: list[dict[str, Any]] = []
        rope_plans: list[dict[str, Any]] = []
        mosaic_plans: list[dict[str, Any]] = []
        for idx, blk in enumerate(ir.blocks):
            ov = min(39, max(0, blk.frame_count - 1))
            prefix_plans.append(
                NativePrefixMaskSchedule.build_prefix_mask(
                    total_frames=blk.frame_count,
                    overlap_frames=ov,
                    fps=blk.fps,
                )
            )
            rope_plans.append(
                SinkFrameRoPEPhaseShift.compute_block_phase_offsets(
                    block_index=idx,
                    frames_per_block=blk.frame_count,
                    overlap_frames=ov,
                )
            )
            mosaic_plans.append(
                MOSAICacheScheduler.compute_cache_schedule(
                    steps=ir.steps,
                    flat_cel_hint=0.80,
                    max_consecutive_skip=1,
                )
            )
        return StageExecutionReport(
            stage_id="stage_2_av_diffusion",
            status="plan_only",
            backend_id="native_av_stream_planner",
            artifacts={
                "layer_stream_plan": layer_plan,
                "prefix_mask_plan": prefix_plans,
                "rope_phase_plan": rope_plans,
                "mosaic_cache_plan": mosaic_plans,
                "native_cuda_kernels": cuda_kernels,
            },
            metrics={
                "block_count": len(ir.blocks),
                "cuda_kernels_ready": bool(cuda_kernels.get("comfy_kitchen_available", False)),
            },
            error="",
        )


_VALID_VOICE_BACKENDS: tuple[str, ...] = ("auto", "voxcpm2", "qwen3_tts")

_VOXCPM2_WORKER_CODE = (
    "import gc, hashlib, inspect, json, math, re, sys, time\n"
    "from pathlib import Path\n"
    "import numpy as np\n"
    "import soundfile as sf\n"
    "import torch\n"
    "from voxcpm import VoxCPM\n"
    "def _ascii_slug(raw_id):\n"
    "    s = str(raw_id or '').strip()\n"
    "    if s and re.fullmatch(r'[A-Za-z0-9_-]{1,64}', s):\n"
    "        return s\n"
    "    return 'spk_' + hashlib.sha256(s.encode('utf-8')).hexdigest()[:8]\n"
    "def _clean_parens(txt):\n"
    "    return ' '.join(re.sub(r'[()（）]+', ' ', str(txt or '')).split())\n"
    + _WORKER_TRIM_BREATH_SRC
    + "def _count_units(txt):\n"
    "    s = str(txt or '').strip()\n"
    "    cjk = len(re.findall(r'[\\u3041-\\u3096\\u30a1-\\u30fa\\u3400-\\u4dbf\\u4e00-\\u9fff\\u30fc]', s))\n"
    "    lat = 0\n"
    "    for w in re.findall(r'[A-Za-z]+', s):\n"
    "        cnt = len(re.findall(r'[aeiouy]+', w, flags=re.IGNORECASE))\n"
    "        if len(w) > 3 and w.lower().endswith('e') and cnt > 1:\n"
    "            cnt -= 1\n"
    "        lat += max(1, cnt)\n"
    "    return cjk + lat + len(re.findall(r'\\d', s))\n"
    "def _score_candidate(wav_arr, sr, band, expected_text=''):\n"
    "    mono = np.asarray(wav_arr, dtype=np.float64)\n"
    "    if mono.ndim == 2:\n"
    "        mono = mono.mean(axis=1)\n"
    "    mono = np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0).reshape(-1)\n"
    "    if mono.size < max(64, int(sr * 0.15)):\n"
    "        return {'score': 0.0, 'f0_median_hz': 0.0, 'clip_ratio': 0.0, 'tail_truncated': True, 'swallowed_syllables': bool(expected_text), 'f0_outlier': False}\n"
    "    clip_r = float(np.mean(np.abs(mono) >= 0.999))\n"
    "    p_win = max(16, int(round(sr * 0.025)))\n"
    "    p_hop = max(8, int(round(sr * 0.010)))\n"
    "    rms_list = [math.sqrt(float(np.mean(mono[s:s+p_win]**2))) for s in range(0, mono.size - p_win + 1, p_hop)]\n"
    "    dbfs = 20.0 * np.log10(np.maximum(np.asarray(rms_list, dtype=np.float64), 1e-6))\n"
    "    env = np.convolve(dbfs, np.array([0.25, 0.50, 0.25]), mode='same') if dbfs.size >= 3 else dbfs\n"
    "    pk_db = float(np.max(env)) if env.size else -120.0\n"
    "    p15, p85, p95 = np.percentile(env, [15.0, 85.0, 95.0]) if env.size else (-120.0, -120.0, -120.0)\n"
    "    sil_db = max(-48.0, pk_db - 28.0)\n"
    "    pause_r = float(np.mean(dbfs < sil_db)) if dbfs.size else 1.0\n"
    "    p10, p90 = np.percentile(dbfs, [10.0, 90.0]) if dbfs.size else (-120.0, -120.0)\n"
    "    dyn_db = float(max(0.0, p90 - p10))\n"
    "    f_win = max(64, int(round(sr * 0.036)))\n"
    "    min_lag, max_lag = max(2, int(math.floor(sr / 450.0))), min(f_win - 2, int(math.ceil(sr / 70.0)))\n"
    "    win_fn = np.hanning(f_win)\n"
    "    sil_lin = 10.0 ** (sil_db / 20.0)\n"
    "    f0s = []\n"
    "    for s in range(0, mono.size - f_win + 1, p_hop):\n"
    "        seg = mono[s:s+f_win]\n"
    "        if math.sqrt(float(np.mean(seg*seg))) < max(sil_lin, 1e-4):\n"
    "            continue\n"
    "        x = (seg - np.mean(seg)) * win_fn\n"
    "        nf = 1 << (2 * f_win - 1).bit_length()\n"
    "        sp = np.fft.rfft(x, n=nf)\n"
    "        ac = np.fft.irfft(sp * np.conj(sp), n=nf)[:f_win]\n"
    "        if ac[0] <= 1e-12:\n"
    "            continue\n"
    "        nac = ac / ac[0]\n"
    "        sl = nac[min_lag:max_lag+1]\n"
    "        if sl.size == 0:\n"
    "            continue\n"
    "        pk = int(np.argmax(sl))\n"
    "        if float(sl[pk]) < 0.45:\n"
    "            continue\n"
    "        lag = min_lag + pk\n"
    "        hz = float(sr) / float(lag)\n"
    "        if 70.0 <= hz <= 450.0:\n"
    "            f0s.append(hz)\n"
    "    if len(f0s) >= 3:\n"
    "        arr = np.asarray(f0s, dtype=np.float64)\n"
    "        f0_med = float(np.median(arr))\n"
    "        st = 12.0 * np.log2(arr / max(f0_med, 1e-6))\n"
    "        q25, q75 = np.percentile(st, [25.0, 75.0])\n"
    "        iqr_st = float(q75 - q25)\n"
    "    else:\n"
    "        f0_med = float(np.median(f0s)) if f0s else 0.0\n"
    "        iqr_st = 0.0\n"
    "    lo, hi = float(band[0]), float(band[1])\n"
    "    oct_miss = (math.log2(lo / f0_med) if f0_med < lo else (math.log2(f0_med / hi) if f0_med > hi else 0.0)) if (len(f0s) >= 3 and f0_med > 0.0) else 0.0\n"
    "    f0_outlier = bool(oct_miss > 0.55)\n"
    "    t40 = max(1, min(mono.size, int(round(sr * 0.040))))\n"
    "    t10 = max(1, min(mono.size, int(round(sr * 0.010))))\n"
    "    t40_db = 20.0 * math.log10(max(math.sqrt(float(np.mean(mono[-t40:]**2))), 1e-6))\n"
    "    t10_db = 20.0 * math.log10(max(math.sqrt(float(np.mean(mono[-t10:]**2))), 1e-6))\n"
    "    tail_trunc = bool(p85 > -35.0 and t40_db > -32.0 and t10_db > -34.0 and (p85 - t40_db) < 10.0)\n"
    "    swallowed = False\n"
    "    units = _count_units(expected_text)\n"
    "    if units >= 4 and env.size >= 3:\n"
    "        line_db = 20.0 * math.log10(max(math.sqrt(float(np.mean(mono*mono))), 1e-6))\n"
    "        act_thr = -50.0 if pk_db <= -52.0 else max(-54.0, min(max(min(line_db - 16.0, pk_db - 32.0, p95 - 30.0), p15 + 6.0 if (p15 > -55.0 and (p95 - p15) > 12.0) else -54.0), p85 - 10.0))\n"
    "        act_mask = env >= act_thr\n"
    "        hop_s = float(p_hop) / float(sr)\n"
    "        act_s = float(np.sum(act_mask)) * hop_s\n"
    "        gap = max(2, int(round(0.090 / hop_s)))\n"
    "        onsets = []\n"
    "        for i in range(1, env.size - 1):\n"
    "            if not act_mask[i] or not (env[i] >= env[i-1] and env[i] >= env[i+1] and (env[i] > env[i-1] or env[i] > env[i+1])):\n"
    "                continue\n"
    "            dip = float(np.min(env[max(0, i - 8):i]))\n"
    "            req = 1.8 if env[i] <= p85 - 8.0 else 2.8\n"
    "            if (env[i] - dip) < req and onsets:\n"
    "                continue\n"
    "            if onsets and (i - onsets[-1]) < gap:\n"
    "                if env[i] > env[onsets[-1]]:\n"
    "                    onsets[-1] = i\n"
    "                continue\n"
    "            onsets.append(i)\n"
    "        swallowed = bool((float(len(onsets)) / float(units)) < 0.45 or (units >= 6 and act_s < units * 0.085))\n"
    "    s_iqr = min(30.0, 30.0 * (iqr_st / 3.0))\n"
    "    s_dyn = min(30.0, 30.0 * (dyn_db / 50.0))\n"
    "    s_p = 25.0 if 0.08 <= pause_r <= 0.55 else max(0.0, 25.0 * (1.0 - min(abs(pause_r - 0.08), abs(pause_r - 0.55)) / 0.30))\n"
    "    s_ok = 15.0 if clip_r == 0.0 else 0.0\n"
    "    pen = (45.0 if tail_trunc else 0.0) + (40.0 if swallowed else 0.0) + (35.0 if f0_outlier else 0.0) + (35.0 if clip_r > 0.005 else 0.0)\n"
    "    sc = max(0.0, min(100.0, s_iqr + s_dyn + s_p + s_ok - pen))\n"
    "    return {'score': round(sc, 3), 'f0_median_hz': round(f0_med, 2), 'f0_pitch_iqr_st': round(iqr_st, 4), 'pause_ratio': round(pause_r, 4), 'dyn_p90_p10_db': round(dyn_db, 2), 'clip_ratio': round(clip_r, 6), 'tail_truncated': tail_trunc, 'swallowed_syllables': swallowed, 'f0_outlier': f0_outlier, 'f0_octave_miss': round(oct_miss, 4)}\n"
    "job = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
    "local_ref = str(job['model_path'])\n"
    "audition_takes = max(1, int(job.get('audition_takes', 3)))\n"
    "line_audition_takes = max(1, int(job.get('line_audition_takes', 3)))\n"
    "t0 = time.monotonic()\n"
    "if torch.cuda.is_available():\n"
    "    torch.cuda.reset_peak_memory_stats()\n"
    "model = VoxCPM.from_pretrained(local_ref, load_denoiser=False)\n"
    "sr = int(getattr(getattr(model, 'tts_model', None), 'sample_rate', 48000) or 48000)\n"
    "gen_sig = inspect.signature(getattr(model, '_generate', None) or model.generate)\n"
    "has_seed = 'seed' in gen_sig.parameters\n"
    "has_norm = 'normalize' in gen_sig.parameters\n"
    "has_denoise = 'denoise' in gen_sig.parameters\n"
    "load_s = round(time.monotonic() - t0, 3)\n"
    "audition_dir = Path(job['audition_dir'])\n"
    "audition_dir.mkdir(parents=True, exist_ok=True)\n"
    "winners = {}\n"
    "audition_reports = []\n"
    "for anc in job.get('anchors', []):\n"
    "    sid = str(anc['speaker_id'])\n"
    "    slug = str(anc.get('speaker_slug') or _ascii_slug(sid))\n"
    "    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', slug):\n"
    "        slug = _ascii_slug(sid)\n"
    "    desc = _clean_parens(anc['anchor_design_prompt'])\n"
    "    cands = []\n"
    "    for k in range(audition_takes):\n"
    "        seed = 20261223 + k * 131\n"
    "        torch.manual_seed(seed)\n"
    "        if torch.cuda.is_available():\n"
    "            torch.cuda.manual_seed_all(seed)\n"
    "        kw = {'text': f'({desc}){anc[\"anchor_text\"]}', 'cfg_value': 2.0, 'inference_timesteps': 15, 'normalize': False, 'denoise': False}\n"
    "        if not has_norm:\n"
    "            kw.pop('normalize', None)\n"
    "        if not has_denoise:\n"
    "            kw.pop('denoise', None)\n"
    "        if has_seed:\n"
    "            kw['seed'] = seed\n"
    "        wav = model.generate(**kw)\n"
    "        clean_w, tr_info = _trim_leading_breath(wav, sr)\n"
    "        take_id = f'{slug}_take_{k+1:02d}'\n"
    "        cand_p = audition_dir / f'{take_id}.wav'\n"
    "        sf.write(str(cand_p), clean_w, sr)\n"
    "        metrics = _score_candidate(clean_w, sr, anc['expected_f0_band_hz'], anc['anchor_text'])\n"
    "        cands.append({'take_id': take_id, 'speaker_id': sid, 'speaker_slug': slug, 'wav_path': str(cand_p), 'sample_rate': sr, 'seed': seed, 'trim_info': tr_info, **metrics})\n"
    "    cands.sort(key=lambda c: (0 if (c['tail_truncated'] or c['swallowed_syllables'] or c['f0_outlier']) else 1, c['score']), reverse=True)\n"
    "    win = cands[0]\n"
    "    winners[sid] = win\n"
    "    audition_reports.append({'speaker_id': sid, 'speaker_slug': slug, 'anchor_kind': 'self_designed_synthetic_voxcpm2', 'biometric_clones': 0, 'winner_take_id': win['take_id'], 'winner_wav_path': win['wav_path'], 'winner_score': win['score'], 'takes': cands})\n"
    "Path(job['audition_scores_path']).write_text(json.dumps({'auditions': audition_reports, 'biometric_clones': 0}, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8', newline='\\n')\n"
    "items = []\n"
    "for idx, ln in enumerate(job['lines']):\n"
    "    sid = str(ln.get('speaker_id', ''))\n"
    "    win = winners.get(sid) or next(iter(winners.values()))\n"
    "    ctrl = _clean_parens(ln.get('acting_ctrl') or ln.get('instruct') or '')\n"
    "    band = ln.get('expected_f0_band_hz') or [110.0, 220.0]\n"
    "    ts = time.monotonic()\n"
    "    line_cands = []\n"
    "    for k in range(line_audition_takes):\n"
    "        line_seed = 20262000 + idx * 97 + k * 131\n"
    "        torch.manual_seed(line_seed)\n"
    "        if torch.cuda.is_available():\n"
    "            torch.cuda.manual_seed_all(line_seed)\n"
    "        kw = {'text': f'({ctrl}){ln[\"text\"]}', 'reference_wav_path': win['wav_path'], 'cfg_value': 2.0, 'inference_timesteps': 15, 'normalize': False, 'denoise': False}\n"
    "        if not has_norm:\n"
    "            kw.pop('normalize', None)\n"
    "        if not has_denoise:\n"
    "            kw.pop('denoise', None)\n"
    "        if has_seed:\n"
    "            kw['seed'] = line_seed\n"
    "        wav = model.generate(**kw)\n"
    "        clean_w, tr_info = _trim_leading_breath(wav, sr)\n"
    "        mt = _score_candidate(clean_w, sr, band, ln['text'])\n"
    "        line_cands.append((clean_w, tr_info, mt, line_seed, k + 1))\n"
    "    line_cands.sort(key=lambda t: (0 if (t[2]['tail_truncated'] or t[2]['swallowed_syllables'] or t[2]['f0_outlier']) else 1, t[2]['score']), reverse=True)\n"
    "    best_w, best_tr, best_m, best_seed, best_k = line_cands[0]\n"
    "    out_p = Path(ln['wav_path'])\n"
    "    out_p.parent.mkdir(parents=True, exist_ok=True)\n"
    "    sf.write(str(out_p), best_w, sr)\n"
    "    items.append({'block_id': ln['block_id'], 'speaker_id': sid, 'emotion': ln.get('emotion', ''), 'emotion_bucket': ln.get('emotion_bucket', ''), 'wav_path': str(out_p), 'sample_rate': sr, 'selected_take': best_k, 'takes_tried': len(line_cands), 'seed': best_seed, 'audition_metrics': best_m, 'trim_info': best_tr, 'synth_wall_s': round(time.monotonic() - ts, 3)})\n"
    "peak_mib = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0\n"
    "del model\n"
    "gc.collect()\n"
    "if torch.cuda.is_available():\n"
    "    torch.cuda.empty_cache()\n"
    "first_win = audition_reports[0]['winner_take_id'] if audition_reports else ''\n"
    "speaker_slugs = {r['speaker_id']: r['speaker_slug'] for r in audition_reports}\n"
    "Path(job['result_path']).write_text(json.dumps({'load_s': load_s, 'torch_peak_alloc_mib': peak_mib, 'voice_design_mode': 'voxcpm2_design_then_controllable_lock', 'line_audition_takes': line_audition_takes, 'audition_winner_id': first_win, 'audition_scores_path': str(job['audition_scores_path']), 'speaker_slugs': speaker_slugs, 'base_cache_hit': True, 'biometric_clones': 0, 'sample_rate': sr, 'items': items}, ensure_ascii=False, allow_nan=False), encoding='utf-8', newline='\\n')\n"
)


def _format_voxcpm2_text(description: str, spoken_text: str) -> str:
    clean_desc = " ".join(re.sub(r"[()（）]+", " ", str(description or "")).split())
    return f"({clean_desc}){str(spoken_text or '')}"


def _extract_block_acting_fields(blk: Any, bible: Any, idx_for_spk: int) -> dict[str, Any]:
    """Single source of truth for per-block emotion, bucket, arousal, pace, role, and language."""
    text = str(getattr(blk, "dialogue_zh", "") or "").strip()
    route = dict(getattr(blk, "acting_route", None) or {})
    emo = str(getattr(blk, "emotion", "") or route.get("emotion") or "calm").strip() or "calm"
    d_note = str(route.get("delivery_note") or route.get("delivery_hint") or "").strip()
    line_dirs = getattr(bible, "line_directions", ()) or ()
    if not d_note and idx_for_spk < len(line_dirs) and isinstance(line_dirs[idx_for_spk], Mapping):
        d_note = str(line_dirs[idx_for_spk].get("delivery_note") or "").strip()
    bucket = classify_emotion_bucket(emo, delivery_note=d_note)
    raw_arousal = route.get("arousal", emotion_bucket_arousal(bucket))
    try:
        arousal = float(raw_arousal)
        if not math.isfinite(arousal):
            arousal = emotion_bucket_arousal(bucket)
    except (TypeError, ValueError):
        arousal = emotion_bucket_arousal(bucket)
    lang_code = "zh" if any("\u4e00" <= ch <= "\u9fff" for ch in text) else "en"
    return {
        "text": text,
        "emotion": emo,
        "emotion_bucket": bucket,
        "delivery_note": d_note,
        "arousal": max(0.0, min(1.0, arousal)),
        "pace_hint": str(route.get("pace_hint") or route.get("pace") or "").strip(),
        "role": str(route.get("role_archetype") or route.get("character_role") or getattr(blk, "role", "") or "").strip(),
        "lang_code": lang_code,
        "language": "Chinese" if lang_code == "zh" else "English",
    }


def _select_emotion_anchor_buckets(
    by_bucket: Mapping[str, Sequence[dict[str, Any]]],
    *,
    max_anchors: int = 3,
) -> list[str]:
    """Choose up to `max_anchors` contrast-spanning emotion buckets (low / mid / high arousal)."""
    ordered = list(by_bucket.keys())
    if len(ordered) <= max_anchors:
        return ordered
    sorted_ar = sorted(ordered, key=emotion_bucket_arousal)
    low_b, high_b = sorted_ar[0], sorted_ar[-1]
    mid_target = 0.5 * (emotion_bucket_arousal(low_b) + emotion_bucket_arousal(high_b))
    mid_pool = [bk for bk in ordered if bk not in (low_b, high_b)]
    mid_b = min(
        mid_pool,
        key=lambda bk: (abs(emotion_bucket_arousal(bk) - mid_target), -len(by_bucket[bk])),
    )
    return [bk for bk in ordered if bk in (low_b, mid_b, high_b)]


def _score_voxcpm2_take(
    wav_arr: Any,
    rate: int,
    band: tuple[float, float],
    expected_text: str,
) -> dict[str, Any]:
    """Score one VoxCPM2 candidate take, heavily penalizing tail cut, swallowing, and >0.55-oct F0 outliers."""
    nat = score_cross_line_naturalness([(wav_arr, rate)], expected_f0_band_hz=band)
    intel = audit_speech_intelligibility(wav_arr, rate, expected_text)
    f0_med = float(nat["per_line"][0]["f0_median_hz"]) if nat["per_line"] else 0.0
    f_lo, f_hi = float(band[0]), float(band[1])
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
        "tail_truncated": tail_trunc,
        "swallowed_syllables": swallowed,
        "f0_outlier": f0_outlier,
        "f0_octave_miss": round(oct_miss, 4),
        "f0_median_hz": f0_med,
    }


def _trim_and_write_wav(sf_mod: Any, out_path: Path | str, wav_arr: Any, sr: int) -> tuple[Any, dict[str, Any]]:
    import numpy as np

    clean_w, tr_info = trim_leading_breath_artifact(np.asarray(wav_arr, dtype=np.float32), int(sr))
    sf_mod.write(str(out_path), clean_w, int(sr))
    return clean_w, tr_info


def discover_local_voxcpm2_model(
    model_path: Path | str | None = None,
    *,
    target_python_exe: Path | str | None = None,
) -> dict[str, Any]:
    """Offline-only check for cached `openbmb/VoxCPM2` weights and `voxcpm` package availability."""
    repo_id = "openbmb/VoxCPM2"
    resolved_dir: Path | None = None
    source = ""

    if model_path is not None:
        cand = Path(model_path)
        if cand.is_dir() and any(
            f.is_file() and not f.name.lower().endswith(".incomplete") for f in cand.iterdir()
        ):
            resolved_dir = cand
            source = "explicit_path"

    if resolved_dir is None:
        if importlib.util.find_spec("huggingface_hub") is not None:
            try:
                import huggingface_hub  # type: ignore[import-not-found]

                snap = huggingface_hub.snapshot_download(repo_id, local_files_only=True)
                if snap and Path(str(snap)).is_dir():
                    resolved_dir = Path(str(snap))
                    source = "hf_cache"
            except Exception:
                pass

    if resolved_dir is None:
        hub_dirs: list[Path] = []
        for raw_env in (os.environ.get("HF_HUB_CACHE", ""),):
            if raw_env.strip():
                hub_dirs.append(Path(raw_env.strip()))
        hf_home = os.environ.get("HF_HOME", "").strip()
        if hf_home:
            hub_dirs.append(Path(hf_home) / "hub")
        hub_dirs.append(Path.home() / ".cache" / "huggingface" / "hub")
        for hub in hub_dirs:
            snaps_root = hub / f"models--{repo_id.replace('/', '--')}" / "snapshots"
            if not snaps_root.is_dir():
                continue
            for snap in sorted((d for d in snaps_root.iterdir() if d.is_dir()), key=lambda p: p.name):
                valid_files = [
                    f
                    for f in snap.rglob("*")
                    if f.is_file() and not f.name.lower().endswith(".incomplete") and f.stat().st_size > 0
                ]
                if valid_files and ((snap / "config.json").is_file() or any(f.suffix.lower() in (".safetensors", ".pt", ".bin", ".pth") for f in valid_files)):
                    resolved_dir = snap
                    source = "hf_cache_dir"
                    break
            if resolved_dir is not None:
                break

    pkg_available = importlib.util.find_spec("voxcpm") is not None
    if (not pkg_available) and target_python_exe is not None:
        py_p = Path(target_python_exe)
        if py_p.is_file():
            pkg_dirs = [
                py_p.parent / "Lib" / "site-packages" / "voxcpm",
                py_p.parent.parent / "Lib" / "site-packages" / "voxcpm",
            ]
            pkg_available = any(d.is_dir() for d in pkg_dirs)

    weights_found = resolved_dir is not None
    out = {
        "repo_id": repo_id,
        "model_path": str(resolved_dir) if resolved_dir is not None else None,
        "weights_found": weights_found,
        "package_available": pkg_available,
        "ready": bool(weights_found and pkg_available),
        "local_files_only": True,
        "source": source,
    }
    json.dumps(out, allow_nan=False)
    return out


class NativeVoiceSynthesisExecutor:
    """Zero-daemon Stage 3 Design-Then-Lock synthetic voice & adaptive 4-bed mastering executor."""

    def __init__(
        self,
        *,
        policy: NativeExecutionPolicy | None = None,
        model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        base_model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        tts_python_exe: Path | str | None = None,
        mix_four_bed: bool = True,
        require_synthetic_or_cc0_anchor: bool = True,
        ambient_preset: str = "outdoor_rooftop_wind",
        writer: Any = None,
        design_then_lock: bool = True,
        audition_takes: int = 3,
        register_name: str = "neutral_core",
        voice_backend: str = "auto",
        voxcpm2_model_path: Path | str | None = None,
        emotion_anchor_bank: bool = True,
        line_audition_takes: int = 3,
    ) -> None:
        self.policy = policy if policy is not None else NativeExecutionPolicy()
        vb = str(voice_backend or "auto").strip().lower()
        if vb not in _VALID_VOICE_BACKENDS:
            raise ValueError(f"voice_backend must be one of {_VALID_VOICE_BACKENDS}, got {voice_backend!r}")
        self.voice_backend = vb
        if voxcpm2_model_path is not None:
            raw_v = str(voxcpm2_model_path).strip()
            self.policy.assert_no_external_url(raw_v)
            self.voxcpm2_model_path: Path | None = Path(raw_v) if raw_v else None
        else:
            self.voxcpm2_model_path = None
        self.model_id = str(model_id or "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
        self.base_model_id = str(base_model_id or "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        if tts_python_exe is not None:
            raw_exe = str(tts_python_exe).strip()
            self.policy.assert_no_external_url(raw_exe)
            self.tts_python_exe: Path | None = Path(raw_exe) if raw_exe else None
        else:
            self.tts_python_exe = None
        self.mix_four_bed = bool(mix_four_bed)
        self.require_synthetic_or_cc0_anchor = bool(require_synthetic_or_cc0_anchor)
        self.ambient_preset = str(ambient_preset or "outdoor_rooftop_wind")
        self.writer = writer
        self.design_then_lock = bool(design_then_lock)
        self.audition_takes = max(1, int(audition_takes))
        self.register_name = str(register_name or "neutral_core").strip() or "neutral_core"
        self.emotion_anchor_bank = bool(emotion_anchor_bank)
        self.line_audition_takes = max(1, int(line_audition_takes))
        self._designer = AutonomousAudioDesigner()

    def _design_audio_context(
        self,
        ir: Any,
        *,
        selected_backend: str = "qwen3_tts",
    ) -> tuple[dict[str, Any], Any, Any, list[dict[str, Any]], dict[tuple[str, str], str]]:
        story_script = dict(getattr(ir, "story_script", None) or {})
        color_list = list(getattr(ir, "color_script", None) or ())
        first_cs = dict(color_list[0].get("color_script") or {}) if color_list and isinstance(color_list[0], dict) else {}
        blocks = list(getattr(ir, "blocks", ()) or ())

        wish_text = str(
            getattr(ir, "wish_text", "")
            or story_script.get("wish_text")
            or story_script.get("logline")
            or story_script.get("title")
            or self.ambient_preset
        ).strip()
        scene_parts = [
            str(story_script.get("setting") or "").strip(),
            str(story_script.get("scene_summary") or "").strip(),
            str(story_script.get("mood") or "").strip(),
            str(first_cs.get("palette_name") or "").strip(),
            str(first_cs.get("lighting_note") or "").strip(),
        ]
        scene_context = " | ".join(p for p in scene_parts if p) or self.ambient_preset

        spoken_by_speaker: dict[str, list[str]] = {}
        role_by_speaker: dict[str, str] = {}
        all_lines: list[str] = []
        for blk in blocks:
            txt = str(getattr(blk, "dialogue_zh", "") or "").strip()
            if not txt:
                continue
            sid = str(getattr(blk, "speaker_id", "") or "hero_synth").strip() or "hero_synth"
            spoken_by_speaker.setdefault(sid, []).append(txt)
            if sid not in role_by_speaker:
                route = dict(getattr(blk, "acting_route", None) or {})
                role_by_speaker[sid] = str(route.get("role_archetype") or route.get("character_role") or "")
            all_lines.append(txt)

        if not spoken_by_speaker:
            spoken_by_speaker["hero_synth"] = []

        lang_probe = f"{wish_text} {' '.join(all_lines)}"
        lang_code = "zh" if any("\u4e00" <= ch <= "\u9fff" for ch in lang_probe) else "en"

        bibles: dict[str, Any] = {}
        for sid, s_lines in spoken_by_speaker.items():
            bibles[sid] = self._designer.design_character_voice_bible(
                wish_text=wish_text,
                speaker_id=sid,
                role_hint=role_by_speaker.get(sid, ""),
                scene_context=scene_context,
                dialogue_lines=s_lines,
                writer=self.writer,
                language=lang_code,
            )

        primary_sid = next(iter(bibles.keys()))
        primary_bible = bibles[primary_sid]

        total_dur_s = sum(
            float(getattr(b, "duration_s", 0.0) or 0.0) for b in blocks
        )
        if total_dur_s <= 0.0:
            total_dur_s = max(4.0, len(blocks) * 3.0)
        blueprint = self._designer.design_scene_audio_blueprint(
            wish_text=wish_text,
            scene_context=scene_context,
            bpm=getattr(ir, "bpm", None),
            duration_s=total_dur_s,
            blocks=blocks,
            writer=self.writer,
        )

        anchors: list[dict[str, Any]] = []
        anchor_route_map: dict[tuple[str, str], str] = {}
        use_multi_anchor = bool(self.design_then_lock and self.emotion_anchor_bank and selected_backend != "voxcpm2")
        for sid, s_lines in spoken_by_speaker.items():
            if not s_lines:
                continue
            bible = bibles[sid]
            reg_info = _resolve_register_anchor(bible, self.register_name)
            speaker_blocks = [
                b for b in blocks
                if str(getattr(b, "dialogue_zh", "") or "").strip()
                and (str(getattr(b, "speaker_id", "") or "hero_synth").strip() or "hero_synth") == sid
            ]
            if use_multi_anchor and speaker_blocks:
                by_bucket: dict[str, list[dict[str, Any]]] = {}
                for b_idx, blk in enumerate(speaker_blocks):
                    af = _extract_block_acting_fields(blk, bible, b_idx)
                    by_bucket.setdefault(af["emotion_bucket"], []).append(af)
                chosen_buckets = _select_emotion_anchor_buckets(by_bucket, max_anchors=3)
                if len(chosen_buckets) >= 2:
                    for bk in chosen_buckets:
                        ref = max(by_bucket[bk], key=lambda item: len(item["text"]))
                        bk_prompt = compile_per_line_acting_directive(
                            bible,
                            emotion=bk,
                            delivery_note=ref["delivery_note"],
                            role=ref["role"],
                            arousal=ref["arousal"],
                            pace_hint=ref["pace_hint"],
                            language=ref["lang_code"],
                        )
                        ak = f"{sid}::{bk}"
                        anchor_route_map[(sid, bk)] = ak
                        anchors.append({
                            "speaker_id": sid,
                            "speaker_slug": sanitize_ascii_audition_slug(sid),
                            "register_name": bk,
                            "emotion_bucket": bk,
                            "anchor_key": ak,
                            "available_registers": list(chosen_buckets),
                            "anchor_text": ref["text"],
                            "language": ref["language"],
                            "anchor_design_prompt": bk_prompt,
                            "expected_f0_band_hz": [bible.expected_f0_band_hz[0], bible.expected_f0_band_hz[1]],
                            "anchor_kind": bible.anchor_kind,
                        })
                    for bk in by_bucket:
                        if bk not in chosen_buckets:
                            bk_ar = emotion_bucket_arousal(bk)
                            nearest = min(chosen_buckets, key=lambda c: abs(emotion_bucket_arousal(c) - bk_ar))
                            anchor_route_map[(sid, bk)] = f"{sid}::{nearest}"
                    continue

            anchor_text = s_lines[0]
            a_lang = "Chinese" if any("\u4e00" <= ch <= "\u9fff" for ch in anchor_text) else "English"
            single_key = f"{sid}::{reg_info['register_name']}"
            anchor_entry: dict[str, Any] = {
                "speaker_id": sid,
                "speaker_slug": sanitize_ascii_audition_slug(sid),
                "register_name": reg_info["register_name"],
                "emotion_bucket": "neutral_core",
                "anchor_key": single_key,
                "available_registers": reg_info["available_registers"],
                "anchor_text": anchor_text,
                "language": a_lang,
                "anchor_design_prompt": reg_info["anchor_design_prompt"],
                "expected_f0_band_hz": [bible.expected_f0_band_hz[0], bible.expected_f0_band_hz[1]],
                "anchor_kind": bible.anchor_kind,
            }
            if reg_info["anchor_bank_available"]:
                anchor_entry["anchor_bank_selected"] = reg_info["selected_register_meta"]
            anchors.append(anchor_entry)
            anchor_route_map[(sid, "*")] = single_key

        return bibles, primary_bible, blueprint, anchors, anchor_route_map

    def _build_line_specs(
        self,
        ir: Any,
        *,
        bibles: dict[str, Any],
        primary_bible: Any,
        anchors: list[dict[str, Any]],
        anchor_route_map: dict[tuple[str, str], str],
        voice_dir: Path | None = None,
    ) -> list[dict[str, Any]]:
        lines: list[dict[str, Any]] = []
        speaker_line_idx: dict[str, int] = {}
        fallback_key_by_sid: dict[str, str] = {}
        for anc in anchors:
            fallback_key_by_sid.setdefault(str(anc["speaker_id"]), str(anc.get("anchor_key") or f"{anc['speaker_id']}::{anc.get('register_name', 'neutral_core')}"))
        for blk in getattr(ir, "blocks", ()) or ():
            text = str(getattr(blk, "dialogue_zh", "") or "").strip()
            if not text:
                continue
            sid = str(getattr(blk, "speaker_id", "") or "hero_synth").strip() or "hero_synth"
            idx_for_spk = speaker_line_idx.get(sid, 0)
            speaker_line_idx[sid] = idx_for_spk + 1
            bible = bibles.get(sid, primary_bible)
            af = _extract_block_acting_fields(blk, bible, idx_for_spk)
            acting_ctrl = compile_per_line_acting_directive(
                bible,
                emotion=af["emotion"],
                delivery_note=af["delivery_note"],
                role=af["role"],
                arousal=af["arousal"],
                pace_hint=af["pace_hint"],
                language=af["lang_code"],
            )
            routed_key = (
                anchor_route_map.get((sid, af["emotion_bucket"]))
                or anchor_route_map.get((sid, "*"))
                or fallback_key_by_sid.get(sid, f"{sid}::neutral_core")
            )
            block_id = str(getattr(blk, "block_id", f"blk_{len(lines) + 1:02d}"))
            lines.append({
                "block_id": block_id,
                "speaker_id": sid,
                "text": af["text"],
                "language": af["language"],
                "emotion": af["emotion"],
                "emotion_bucket": af["emotion_bucket"],
                "role": af["role"],
                "arousal": round(af["arousal"], 3),
                "pace_hint": af["pace_hint"],
                "anchor_key": routed_key,
                "instruct": acting_ctrl,
                "acting_ctrl": acting_ctrl,
                "expected_f0_band_hz": [float(bible.expected_f0_band_hz[0]), float(bible.expected_f0_band_hz[1])],
                "wav_path": str(voice_dir / f"{block_id}.wav") if voice_dir is not None else "",
            })
        return lines

    def _resolve_voice_backend(self) -> tuple[str, dict[str, Any]]:
        vox_info = discover_local_voxcpm2_model(
            self.voxcpm2_model_path,
            target_python_exe=self.tts_python_exe,
        )
        if self.voice_backend == "qwen3_tts":
            return "qwen3_tts", vox_info
        if self.voice_backend == "voxcpm2":
            return "voxcpm2", vox_info
        return ("voxcpm2" if vox_info["ready"] else "qwen3_tts"), vox_info

    def _build_voice_plan(
        self,
        ir: Any,
        *,
        bibles: dict[str, Any],
        primary_bible: Any,
        blueprint: Any,
        anchors: list[dict[str, Any]],
        selected_backend: str = "qwen3_tts",
        voxcpm2_discovery: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        mode = (
            "voxcpm2_design_then_controllable_lock"
            if selected_backend == "voxcpm2"
            else ("two_stage_design_then_lock" if self.design_then_lock else "single_stage_voice_design")
        )
        return {
            "voice_backend_requested": self.voice_backend,
            "selected_voice_backend": selected_backend,
            "voxcpm2_discovery": voxcpm2_discovery or {"ready": False, "local_files_only": True},
            "design_then_lock": self.design_then_lock,
            "emotion_anchor_bank": self.emotion_anchor_bank,
            "line_audition_takes": self.line_audition_takes,
            "voice_design_mode": mode,
            "base_model_id": self.base_model_id,
            "audition_takes": self.audition_takes,
            "voice_bible": primary_bible.to_dict(),
            "voice_bibles": {sid: b.to_dict() for sid, b in bibles.items()},
            "scene_blueprint": blueprint.to_dict(),
            "anchors": anchors,
            "voice_policy": {
                "require_synthetic_or_cc0_anchor": self.require_synthetic_or_cc0_anchor,
                "biometric_human_voice_clones": 0,
                "model_id": self.model_id,
                "base_model_id": self.base_model_id,
                "anchor_kind": primary_bible.anchor_kind,
                "emopilot_cues": [
                    str((getattr(b, "acting_route", None) or {}).get("acting_cue_emopilot") or "")
                    for b in getattr(ir, "blocks", ())
                ],
            },
            "chain_bridge_audio": {
                "target_dbfs": -18.0,
                "max_gain_db": 10.0,
                "peak_ceiling_dbtp": -2.0,
                "pre_aac_headroom_db": 0.5,
                "effective_peak_ceiling_dbfs": -2.5,
            },
            "four_bed_spec": {
                "enabled": self.mix_four_bed,
                "frozen_beds": ["mx", "amx"],
                "ambient_preset": f"dynamic_{blueprint.acoustic_space_kind}",
                "planned_holds": [
                    [round(float(a), 4), round(float(b), 4)]
                    for a, b in (getattr(ir, "planned_holds", ()) or ())
                ],
            },
        }

    def execute_voice(
        self,
        ir: Any,
        *,
        out_dir: Path | None = None,
        dry_run: bool = True,
    ) -> StageExecutionReport:
        if self.require_synthetic_or_cc0_anchor:
            _validate_no_biometric_clones(ir)

        selected_backend, vox_info = self._resolve_voice_backend()
        bibles, primary_bible, blueprint, anchors, anchor_route_map = self._design_audio_context(
            ir, selected_backend=selected_backend
        )
        voice_plan = self._build_voice_plan(
            ir,
            bibles=bibles,
            primary_bible=primary_bible,
            blueprint=blueprint,
            anchors=anchors,
            selected_backend=selected_backend,
            voxcpm2_discovery=vox_info,
        )
        planned_lines = self._build_line_specs(
            ir,
            bibles=bibles,
            primary_bible=primary_bible,
            anchors=anchors,
            anchor_route_map=anchor_route_map,
            voice_dir=None,
        )
        voice_plan["line_directives"] = [
            {
                "block_id": ln["block_id"],
                "speaker_id": ln["speaker_id"],
                "emotion": ln["emotion"],
                "emotion_bucket": ln["emotion_bucket"],
                "anchor_key": ln["anchor_key"],
                "instruct": ln["instruct"],
            }
            for ln in planned_lines
        ]
        bible_summary = {
            "speaker_id": primary_bible.speaker_id,
            "role_archetype": primary_bible.role_archetype,
            "age_years": primary_bible.age_years,
            "gender_register": primary_bible.gender_register,
            "expected_f0_band_hz": [round(primary_bible.expected_f0_band_hz[0], 1), round(primary_bible.expected_f0_band_hz[1], 1)],
            "anchor_kind": primary_bible.anchor_kind,
            "synthetic_only": primary_bible.synthetic_only,
        }
        blueprint_summary = {
            "acoustic_space_kind": blueprint.acoustic_space_kind,
            "room_t60_s": round(blueprint.room_t60_s, 3),
            "wet_mix": round(blueprint.wet_mix, 3),
            "bgm_mood": blueprint.bgm_mood,
            "bgm_bpm": round(blueprint.bgm_bpm, 1),
            "bgm_key": blueprint.bgm_key,
            "foley_count": len(blueprint.foley_cues),
            "ma_pocket_count": len(blueprint.ma_pockets),
        }

        if dry_run:
            return StageExecutionReport(
                stage_id="stage_3_voice",
                status="plan_only",
                backend_id="native_voice_planner",
                artifacts={"voice_plan": voice_plan},
                metrics={
                    "voice_design_mode": voice_plan["voice_design_mode"],
                    "biometric_clones": 0,
                    "biometric_human_voice_clones": 0,
                    "voice_bible_summary": bible_summary,
                    "scene_blueprint_summary": blueprint_summary,
                },
                error="",
            )

        work_root = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="koma_voice_"))
        voice_dir = work_root / "voice"
        audition_dir = voice_dir / "auditions"
        voice_dir.mkdir(parents=True, exist_ok=True)
        lines = self._build_line_specs(
            ir,
            bibles=bibles,
            primary_bible=primary_bible,
            anchors=anchors,
            anchor_route_map=anchor_route_map,
            voice_dir=voice_dir,
        )

        if not lines:
            return StageExecutionReport(
                stage_id="stage_3_voice",
                status="plan_only",
                backend_id="native_voice_planner",
                artifacts={"voice_plan": voice_plan},
                metrics={
                    "lines_synthesized": 0,
                    "voice_design_mode": voice_plan["voice_design_mode"],
                    "biometric_clones": 0,
                    "biometric_human_voice_clones": 0,
                    "voice_bible_summary": bible_summary,
                    "scene_blueprint_summary": blueprint_summary,
                },
                error="no_spoken_dialogue_lines",
            )

        worker_result: dict[str, Any] | None = None
        exec_status = "blocked_dependency"
        backend_id = "voxcpm2_design_then_lock" if selected_backend == "voxcpm2" else "qwen3_tts_voicedesign"
        err_msg = ""
        audition_scores_path = voice_dir / "audition_scores.json"

        # Path V: Apache-2.0 VoxCPM2 single-model design-then-controllable-lock (48 kHz, offline-only)
        if selected_backend == "voxcpm2":
            vox_model_ref = vox_info.get("model_path")
            if not vox_model_ref:
                return StageExecutionReport(
                    stage_id="stage_3_voice",
                    status="blocked_dependency",
                    backend_id=backend_id,
                    artifacts={"voice_plan": voice_plan},
                    metrics={
                        "voice_design_mode": voice_plan["voice_design_mode"],
                        "selected_voice_backend": selected_backend,
                        "biometric_clones": 0,
                        "biometric_human_voice_clones": 0,
                        "voice_bible_summary": bible_summary,
                        "scene_blueprint_summary": blueprint_summary,
                    },
                    error="voxcpm2_weights_not_found_locally",
                )
            if importlib.util.find_spec("voxcpm") is not None and importlib.util.find_spec("soundfile") is not None:
                try:
                    import inspect as _inspect
                    import numpy as np
                    import soundfile as sf  # type: ignore[import-not-found]
                    import torch  # type: ignore[import-not-found]
                    from voxcpm import VoxCPM  # type: ignore[import-not-found]

                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    model = VoxCPM.from_pretrained(str(vox_model_ref), load_denoiser=False)
                    sr = int(getattr(getattr(model, "tts_model", None), "sample_rate", 48000) or 48000)
                    # `VoxCPM.generate(*args, **kwargs)` forwards to `_generate`, which has no `seed`
                    # parameter in voxcpm 2.0.3; inspect the real target, not the **kwargs facade.
                    gen_sig = _inspect.signature(getattr(model, "_generate", None) or model.generate)
                    has_seed = "seed" in gen_sig.parameters
                    has_norm = "normalize" in gen_sig.parameters
                    has_denoise = "denoise" in gen_sig.parameters
                    audition_dir.mkdir(parents=True, exist_ok=True)
                    winners: dict[str, dict[str, Any]] = {}
                    audition_reports: list[dict[str, Any]] = []
                    items: list[dict[str, Any]] = []
                    try:
                        for anc in anchors:
                            sid = str(anc["speaker_id"])
                            slug = sanitize_ascii_audition_slug(str(anc.get("speaker_slug") or sid))
                            band_t = (float(anc["expected_f0_band_hz"][0]), float(anc["expected_f0_band_hz"][1]))
                            cands: list[dict[str, Any]] = []
                            for k in range(self.audition_takes):
                                seed = 20261223 + k * 131
                                torch.manual_seed(seed)
                                if torch.cuda.is_available():
                                    torch.cuda.manual_seed_all(seed)
                                kw: dict[str, Any] = {
                                    "text": _format_voxcpm2_text(anc["anchor_design_prompt"], anc["anchor_text"]),
                                    "cfg_value": 2.0,
                                    "inference_timesteps": 15,
                                    "normalize": False,
                                    "denoise": False,
                                }
                                if not has_norm:
                                    kw.pop("normalize", None)
                                if not has_denoise:
                                    kw.pop("denoise", None)
                                if has_seed:
                                    kw["seed"] = seed
                                wav = model.generate(**kw)
                                take_id = f"{slug}_take_{k + 1:02d}"
                                cand_p = audition_dir / f"{take_id}.wav"
                                clean_w, tr_info = _trim_and_write_wav(sf, cand_p, wav, sr)
                                mt = _score_voxcpm2_take(clean_w, sr, band_t, anc["anchor_text"])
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
                        audition_scores_path.write_text(
                            json.dumps({"auditions": audition_reports, "biometric_clones": 0}, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8",
                            newline="\n",
                        )
                        for idx, ln in enumerate(lines):
                            sid = ln["speaker_id"]
                            win = winners.get(sid) or next(iter(winners.values()))
                            band_l = (float(ln["expected_f0_band_hz"][0]), float(ln["expected_f0_band_hz"][1]))
                            line_cands: list[tuple[Any, dict[str, Any], dict[str, Any], int, int]] = []
                            for k in range(self.line_audition_takes):
                                line_seed = 20262000 + idx * 97 + k * 131
                                torch.manual_seed(line_seed)
                                if torch.cuda.is_available():
                                    torch.cuda.manual_seed_all(line_seed)
                                kw = {
                                    "text": _format_voxcpm2_text(ln["acting_ctrl"], ln["text"]),
                                    "reference_wav_path": win["wav_path"],
                                    "cfg_value": 2.0,
                                    "inference_timesteps": 15,
                                    "normalize": False,
                                    "denoise": False,
                                }
                                if not has_norm:
                                    kw.pop("normalize", None)
                                if not has_denoise:
                                    kw.pop("denoise", None)
                                if has_seed:
                                    kw["seed"] = line_seed
                                wav = model.generate(**kw)
                                clean_w, tr_info = trim_leading_breath_artifact(np.asarray(wav, dtype=np.float32), sr)
                                mt = _score_voxcpm2_take(clean_w, sr, band_l, ln["text"])
                                line_cands.append((clean_w, tr_info, mt, line_seed, k + 1))
                            line_cands.sort(key=lambda t: (1 if t[2]["clean"] else 0, t[2]["score"]), reverse=True)
                            best_w, best_tr, best_m, best_seed, best_k = line_cands[0]
                            sf.write(ln["wav_path"], best_w, sr)
                            items.append({
                                "block_id": ln["block_id"],
                                "speaker_id": sid,
                                "emotion": ln["emotion"],
                                "emotion_bucket": ln["emotion_bucket"],
                                "wav_path": ln["wav_path"],
                                "sample_rate": sr,
                                "selected_take": best_k,
                                "takes_tried": len(line_cands),
                                "seed": best_seed,
                                "audition_metrics": best_m,
                                "trim_info": best_tr,
                            })
                        peak_mib = (
                            round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
                            if torch.cuda.is_available()
                            else 0.0
                        )
                    finally:
                        del model
                        gc.collect()
                        _lazy_cuda_empty_cache()

                    worker_result = {
                        "torch_peak_alloc_mib": peak_mib,
                        "voice_design_mode": "voxcpm2_design_then_controllable_lock",
                        "line_audition_takes": self.line_audition_takes,
                        "audition_winner_id": audition_reports[0]["winner_take_id"] if audition_reports else "",
                        "audition_scores_path": str(audition_scores_path),
                        "speaker_slugs": {r["speaker_id"]: r["speaker_slug"] for r in audition_reports},
                        "base_cache_hit": True,
                        "biometric_clones": 0,
                        "sample_rate": sr,
                        "items": items,
                    }
                    exec_status = "executed_in_process"
                except ImportError as exc:
                    err_msg = f"in_process_voxcpm2_unavailable: {type(exc).__name__}: {exc}"
            else:
                err_msg = "in_process_voxcpm2_unavailable: voxcpm not installed"

            if worker_result is None and self.tts_python_exe is not None and self.tts_python_exe.is_file():
                job_path = voice_dir / "voxcpm2_job.json"
                res_path = voice_dir / "voxcpm2_result.json"
                job_payload = {
                    "model_path": str(vox_model_ref),
                    "audition_takes": self.audition_takes,
                    "line_audition_takes": self.line_audition_takes,
                    "audition_dir": str(audition_dir),
                    "audition_scores_path": str(audition_scores_path),
                    "anchors": anchors,
                    "lines": lines,
                    "result_path": str(res_path),
                }
                job_path.write_text(
                    json.dumps(job_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )
                env = dict(os.environ)
                env["PYTHONIOENCODING"] = "utf-8"
                if not self.policy.allow_network_downloads:
                    env["HF_HUB_OFFLINE"] = "1"
                    env["TRANSFORMERS_OFFLINE"] = "1"
                proc = subprocess.run(
                    [str(self.tts_python_exe), "-X", "utf8", "-B", "-c", _VOXCPM2_WORKER_CODE, str(job_path)],
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                    timeout=300,
                )
                if proc.returncode != 0 or not res_path.is_file():
                    tail = (proc.stderr or proc.stdout or "").strip()[-400:]
                    return StageExecutionReport(
                        stage_id="stage_3_voice",
                        status="blocked_dependency",
                        backend_id=backend_id,
                        artifacts={"voice_plan": voice_plan},
                        metrics={
                            "voice_design_mode": voice_plan["voice_design_mode"],
                            "selected_voice_backend": selected_backend,
                            "biometric_clones": 0,
                            "biometric_human_voice_clones": 0,
                            "voice_bible_summary": bible_summary,
                            "scene_blueprint_summary": blueprint_summary,
                        },
                        error=f"voxcpm2_subprocess_failed(rc={proc.returncode}): {tail}",
                    )
                worker_result = json.loads(res_path.read_text(encoding="utf-8"))
                exec_status = "executed_local_subprocess"
                err_msg = ""

            if worker_result is None:
                return StageExecutionReport(
                    stage_id="stage_3_voice",
                    status="blocked_dependency",
                    backend_id=backend_id,
                    artifacts={"voice_plan": voice_plan},
                    metrics={
                        "voice_design_mode": voice_plan["voice_design_mode"],
                        "selected_voice_backend": selected_backend,
                        "biometric_clones": 0,
                        "biometric_human_voice_clones": 0,
                        "voice_bible_summary": bible_summary,
                        "scene_blueprint_summary": blueprint_summary,
                    },
                    error=err_msg or "voxcpm2_runtime_not_installed",
                )

        # Path A: In-process qwen_tts (check spec first so torch is never imported when absent)
        if worker_result is None and importlib.util.find_spec("qwen_tts") is not None and importlib.util.find_spec("soundfile") is not None:
            try:
                import numpy as np
                import soundfile as sf  # type: ignore[import-not-found]
                import torch  # type: ignore[import-not-found]
                from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]

                def _resolve_in_proc(ref: str) -> tuple[str, bool]:
                    if Path(ref).is_dir():
                        return str(ref), True
                    try:
                        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
                        return str(snapshot_download(ref, local_files_only=True)), True
                    except Exception:
                        return str(ref), not self.policy.allow_network_downloads and False

                vd_ref, _ = _resolve_in_proc(self.model_id)
                base_ref, base_cached = _resolve_in_proc(self.base_model_id) if self.design_then_lock else ("", False)
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
                dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
                peak_mib = 0.0
                if device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats()
                vd_model = Qwen3TTSModel.from_pretrained(vd_ref, device_map=device, dtype=dtype)
                audition_dir.mkdir(parents=True, exist_ok=True)
                winners: dict[str, dict[str, Any]] = {}
                winners_by_speaker: dict[str, dict[str, Any]] = {}
                audition_reports: list[dict[str, Any]] = []
                items: list[dict[str, Any]] = []
                resolved_mode = (
                    "single_stage_voice_design_fallback"
                    if self.design_then_lock
                    else "single_stage_voice_design"
                )
                spk_anchor_counts: dict[str, int] = {}
                for anc in anchors:
                    sk = str(anc["speaker_id"])
                    spk_anchor_counts[sk] = spk_anchor_counts.get(sk, 0) + 1
                try:
                    for anc in anchors:
                        sid = str(anc["speaker_id"])
                        slug = sanitize_ascii_audition_slug(str(anc.get("speaker_slug") or sid))
                        reg_name = str(anc.get("register_name") or self.register_name)
                        reg_slug = sanitize_ascii_audition_slug(reg_name)
                        anchor_key = str(anc.get("anchor_key") or f"{sid}::{reg_name}")
                        prefix = f"{slug}_{reg_slug}" if spk_anchor_counts.get(sid, 1) > 1 else slug
                        cands: list[dict[str, Any]] = []
                        for k in range(self.audition_takes):
                            seed = 20261222 + k * 131
                            torch.manual_seed(seed)
                            if device.startswith("cuda"):
                                torch.cuda.manual_seed_all(seed)
                            wavs, sr = vd_model.generate_voice_design(
                                text=anc["anchor_text"],
                                language=anc["language"],
                                instruct=anc["anchor_design_prompt"],
                            )
                            take_id = f"{prefix}_take_{k + 1:02d}"
                            cand_p = audition_dir / f"{take_id}.wav"
                            clean_w, tr_info = _trim_and_write_wav(sf, cand_p, wavs[0], int(sr))
                            nat = score_cross_line_naturalness(
                                [(clean_w, int(sr))],
                                expected_f0_band_hz=(
                                    float(anc["expected_f0_band_hz"][0]),
                                    float(anc["expected_f0_band_hz"][1]),
                                ),
                            )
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
                                "score": float(nat["naturalness_score"]),
                                "metrics": nat["per_line"][0] if nat["per_line"] else {},
                            })
                        cands.sort(key=lambda c: c["score"], reverse=True)
                        win = cands[0]
                        win_entry = {
                            "wav_path": win["wav_path"],
                            "anchor_text": anc["anchor_text"],
                            "take_id": win["take_id"],
                            "score": win["score"],
                            "speaker_id": sid,
                            "speaker_slug": slug,
                            "register_name": reg_name,
                            "anchor_key": anchor_key,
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
                            "takes": cands,
                        })
                    audition_scores_path.write_text(
                        json.dumps({"auditions": audition_reports, "emotion_anchor_bank": self.emotion_anchor_bank, "biometric_clones": 0}, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8",
                        newline="\n",
                    )
                    if not (self.design_then_lock and base_cached):
                        for ln in lines:
                            wavs, sr = vd_model.generate_voice_design(
                                text=ln["text"],
                                language=ln["language"],
                                instruct=ln["instruct"],
                            )
                            _, tr_info = _trim_and_write_wav(sf, ln["wav_path"], wavs[0], int(sr))
                            items.append({
                                "block_id": ln["block_id"],
                                "speaker_id": ln["speaker_id"],
                                "emotion": ln["emotion"],
                                "emotion_bucket": ln["emotion_bucket"],
                                "anchor_key": ln["anchor_key"],
                                "wav_path": ln["wav_path"],
                                "sample_rate": int(sr),
                                "trim_info": tr_info,
                            })
                    if device.startswith("cuda"):
                        peak_mib = max(peak_mib, round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2))
                finally:
                    del vd_model
                    gc.collect()
                    _lazy_cuda_empty_cache()

                if self.design_then_lock and base_cached:
                    if device.startswith("cuda"):
                        torch.cuda.reset_peak_memory_stats()
                    base_model = Qwen3TTSModel.from_pretrained(base_ref, device_map=device, dtype=dtype)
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
                        for ln in lines:
                            ak = ln["anchor_key"]
                            p_items = prompt_cache.get(ak) or spk_prompt_cache.get(ln["speaker_id"]) or next(iter(prompt_cache.values()))
                            wavs, sr = base_model.generate_voice_clone(
                                text=ln["text"],
                                language=ln["language"],
                                voice_clone_prompt=p_items,
                            )
                            _, tr_info = _trim_and_write_wav(sf, ln["wav_path"], wavs[0], int(sr))
                            items.append({
                                "block_id": ln["block_id"],
                                "speaker_id": ln["speaker_id"],
                                "emotion": ln["emotion"],
                                "emotion_bucket": ln["emotion_bucket"],
                                "anchor_key": ak,
                                "wav_path": ln["wav_path"],
                                "sample_rate": int(sr),
                                "trim_info": tr_info,
                            })
                        if device.startswith("cuda"):
                            peak_mib = max(peak_mib, round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2))
                        resolved_mode = "two_stage_design_then_lock"
                    finally:
                        del base_model
                        gc.collect()
                        _lazy_cuda_empty_cache()

                first_win = audition_reports[0]["winner_take_id"] if audition_reports else ""
                speaker_slugs = {r["speaker_id"]: r["speaker_slug"] for r in audition_reports}
                worker_result = {
                    "torch_peak_alloc_mib": peak_mib,
                    "voice_design_mode": resolved_mode,
                    "emotion_anchor_bank": self.emotion_anchor_bank,
                    "anchor_count": len(winners),
                    "audition_winner_id": first_win,
                    "audition_scores_path": str(audition_scores_path),
                    "speaker_slugs": speaker_slugs,
                    "base_cache_hit": bool(base_cached),
                    "biometric_clones": 0,
                    "items": items,
                }
                exec_status = "executed_in_process"
            except ImportError as exc:
                err_msg = f"in_process_tts_unavailable: {type(exc).__name__}: {exc}"
        else:
            err_msg = "in_process_tts_unavailable: qwen_tts not installed"

        # Path B: Isolated local Python venv subprocess (zero HTTP daemons)
        if worker_result is None and self.tts_python_exe is not None and self.tts_python_exe.is_file():
            job_path = voice_dir / "tts_job.json"
            res_path = voice_dir / "tts_result.json"
            job_payload = {
                "model_id": self.model_id,
                "base_model_id": self.base_model_id,
                "design_then_lock": self.design_then_lock,
                "emotion_anchor_bank": self.emotion_anchor_bank,
                "audition_takes": self.audition_takes,
                "audition_dir": str(audition_dir),
                "audition_scores_path": str(audition_scores_path),
                "anchors": anchors,
                "lines": lines,
                "result_path": str(res_path),
            }
            job_path.write_text(
                json.dumps(job_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            env = dict(os.environ)
            env["PYTHONIOENCODING"] = "utf-8"
            if not self.policy.allow_network_downloads:
                env["HF_HUB_OFFLINE"] = "1"
                env["TRANSFORMERS_OFFLINE"] = "1"
            proc = subprocess.run(
                [str(self.tts_python_exe), "-X", "utf8", "-B", "-c", _TTS_WORKER_CODE, str(job_path)],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
                timeout=300,
            )
            if proc.returncode != 0 or not res_path.is_file():
                tail = (proc.stderr or proc.stdout or "").strip()[-400:]
                return StageExecutionReport(
                    stage_id="stage_3_voice",
                    status="blocked_dependency",
                    backend_id=backend_id,
                    artifacts={"voice_plan": voice_plan},
                    metrics={
                        "voice_design_mode": voice_plan["voice_design_mode"],
                        "biometric_clones": 0,
                        "biometric_human_voice_clones": 0,
                        "voice_bible_summary": bible_summary,
                        "scene_blueprint_summary": blueprint_summary,
                    },
                    error=f"tts_subprocess_failed(rc={proc.returncode}): {tail}",
                )
            worker_result = json.loads(res_path.read_text(encoding="utf-8"))
            exec_status = "executed_local_subprocess"
            err_msg = ""

        if worker_result is None:
            return StageExecutionReport(
                stage_id="stage_3_voice",
                status="blocked_dependency",
                backend_id=backend_id,
                artifacts={"voice_plan": voice_plan},
                metrics={
                    "voice_design_mode": voice_plan["voice_design_mode"],
                    "biometric_clones": 0,
                    "biometric_human_voice_clones": 0,
                    "voice_bible_summary": bible_summary,
                    "scene_blueprint_summary": blueprint_summary,
                },
                error=err_msg or "qwen_tts_runtime_not_installed",
            )

        # Post-synthesis pure-NumPy/SciPy mastering: naturalness critic + RMS + dynamic room DSP + 4-bed + Ma pocket
        import numpy as np
        from koma_h3.audio_acting.scene_acoustic_mixer import (
            apply_acoustic_preset_to_array,
            apply_ma_silence_pockets,
            build_four_bed_manifest,
            synthesize_adaptive_scene_beds,
            verify_frozen_stem_immutability,
        )

        line_meta_by_block = {ln["block_id"]: ln for ln in lines}
        wav_arrays: list[Any] = []
        wav_with_sr: list[tuple[Any, int]] = []
        line_texts: list[str] = []
        line_emotions: list[str] = []
        sample_rate = 24000
        line_artifacts: list[dict[str, Any]] = []
        for item in worker_result.get("items") or []:
            wp = Path(str(item["wav_path"]))
            arr, sr = _read_wav_mono_f32(wp)
            arr_clean, trim_info = trim_leading_breath_artifact(arr, sr)
            if trim_info["trimmed"]:
                arr = arr_clean.astype(np.float32)
                _write_wav_pcm16(wp, arr, sr)
            sample_rate = sr
            bid = str(item["block_id"])
            lmeta = line_meta_by_block.get(bid, {})
            wav_arrays.append(arr)
            wav_with_sr.append((arr, sr))
            line_texts.append(str(lmeta.get("text") or ""))
            line_emotions.append(str(item.get("emotion") or lmeta.get("emotion") or ""))
            line_artifacts.append({
                "block_id": bid,
                "emotion": str(item.get("emotion") or lmeta.get("emotion") or ""),
                "emotion_bucket": str(item.get("emotion_bucket") or lmeta.get("emotion_bucket") or ""),
                "anchor_key": str(item.get("anchor_key") or lmeta.get("anchor_key") or ""),
                "wav_path": str(wp),
                "sha256": _sha256_file(wp),
                "duration_s": round(float(arr.shape[0]) / float(sr), 4),
                "leading_breath_trimmed": bool(trim_info["trimmed"]),
            })

        nat_report = score_cross_line_naturalness(
            wav_with_sr,
            expected_f0_band_hz=primary_bible.expected_f0_band_hz,
        )
        arc_audit = audit_dramatic_arc_contrast(
            wav_with_sr,
            line_texts,
            expected_emotions=line_emotions,
        )

        matched, rms_stats = match_block_audio_rms(
            wav_arrays,
            target_dbfs=-18.0,
            max_gain_db=10.0,
            peak_ceiling_dbtp=-2.0,
            pre_aac_headroom_db=0.5,
        )
        dx_mono = np.concatenate(matched) if matched else np.zeros(sample_rate, dtype=np.float32)

        ma_stats: dict[str, Any] = {"pockets_applied": 0}
        four_bed_info: dict[str, Any] = {}
        room_dsp_report: dict[str, Any] = {}
        master_arr: Any = dx_mono
        out_channels = 1

        if self.mix_four_bed and dx_mono.size > 0:
            dur_s = float(dx_mono.shape[0]) / float(sample_rate)
            dyn_preset = synthesize_scene_acoustic_preset(blueprint)
            dx_stereo, room_dsp_report = apply_acoustic_preset_to_array(
                dx_mono, sample_rate, dyn_preset, limit_dbfs=-2.5
            )
            beds = synthesize_adaptive_scene_beds(blueprint, dur_s, sample_rate)
            mx_bed = beds["mx"]
            amx_bed = beds["amx"]
            fx_bed = beds["fx"]
            n_target = int(dx_stereo.shape[0])
            def _fit_bed(bed: Any) -> Any:
                if bed.shape[0] > n_target:
                    return bed[:n_target]
                if bed.shape[0] < n_target:
                    return np.pad(bed, ((0, n_target - bed.shape[0]), (0, 0)))
                return bed
            mx_bed = _fit_bed(mx_bed)
            amx_bed = _fit_bed(amx_bed)
            fx_bed = _fit_bed(fx_bed)

            pockets: list[list[float]] = []
            for a, b in (getattr(ir, "planned_holds", ()) or ()):
                sa, sb = float(a), float(b)
                if 0.0 <= sa < sb <= dur_s:
                    pockets.append([sa, sb])
            if not pockets:
                for pk in blueprint.ma_pockets:
                    sa = float(pk.get("start_s", 0.0))
                    sb = float(pk.get("end_s", 0.0))
                    if 0.0 <= sa < sb <= dur_s:
                        pockets.append([sa, sb])
            if not pockets and dur_s >= 1.2:
                p_start = round(dur_s * 0.45, 4)
                pockets.append([p_start, round(min(dur_s - 0.05, p_start + 0.35), 4)])

            manifest_before = build_four_bed_manifest(
                dx=dx_stereo,
                mx=mx_bed,
                fx_base=fx_bed,
                fx_additions=np.zeros_like(dx_stereo, dtype=np.float32),
                amx=amx_bed,
                ma_silence_pockets=pockets,
            )
            dx_pocketed, ma_stats = apply_ma_silence_pockets(
                dx_stereo,
                sample_rate,
                pockets,
                fade_ms=15.0,
                floor_db=-72.0,
            )
            manifest_after = build_four_bed_manifest(
                dx=dx_pocketed,
                mx=mx_bed,
                fx_base=fx_bed,
                fx_additions=np.zeros_like(dx_stereo, dtype=np.float32),
                amx=amx_bed,
                ma_silence_pockets=pockets,
            )
            immut = verify_frozen_stem_immutability(manifest_before, manifest_after)
            four_bed_info = {
                "immutable": bool(immut["immutable"]),
                "mutated_beds": list(immut["mutated_beds"]),
                "ma_stats": ma_stats,
                "room_dsp": room_dsp_report,
                "manifest_before": manifest_before.to_dict(),
                "manifest_after": manifest_after.to_dict(),
            }
            mixed = dx_pocketed + mx_bed + amx_bed + fx_bed
            ceil_lin = 10.0 ** (-2.5 / 20.0)
            pk_val = float(np.max(np.abs(mixed))) if mixed.size else 0.0
            if pk_val > ceil_lin and pk_val > 1e-12:
                mixed = mixed * (ceil_lin / pk_val)
            master_arr = mixed.astype(np.float32)
            out_channels = 2

        master_wav = voice_dir / "voice_master.wav"
        _write_wav_pcm16(master_wav, master_arr, sample_rate)
        peak_lin = float(np.max(np.abs(master_arr))) if master_arr.size else 0.0
        peak_dbfs = 20.0 * math.log10(max(1e-9, peak_lin))
        stream_check = assert_audio_stream_present(
            {
                "has_audio": master_arr.size > 0,
                "audio_streams": 1 if master_arr.size > 0 else 0,
                "audio_sample_rate": sample_rate,
                "audio_channels": out_channels,
                "audio_codec": "pcm_s16le",
            }
        )
        has_stream = bool(stream_check.get("ok", False))
        dur_out = round(float(master_arr.shape[0]) / float(sample_rate), 4)

        return StageExecutionReport(
            stage_id="stage_3_voice",
            status=exec_status,
            backend_id=backend_id,
            artifacts={
                "voice_plan": voice_plan,
                "voice_master_wav": str(master_wav),
                "voice_master_sha256": _sha256_file(master_wav),
                "audition_scores_path": str(worker_result.get("audition_scores_path") or ""),
                "line_artifacts": line_artifacts,
                "naturalness_report": nat_report,
                "dramatic_arc_audit": arc_audit,
                "four_bed": four_bed_info,
            },
            metrics={
                "lines_synthesized": len(line_artifacts),
                "sample_rate": sample_rate,
                "channels": out_channels,
                "duration_s": dur_out,
                "audio_stream_present": has_stream,
                "peak_dbfs": round(peak_dbfs, 4),
                "max_adjacent_delta_before_db": rms_stats.get("max_adjacent_delta_before_db"),
                "max_adjacent_delta_after_db": rms_stats.get("max_adjacent_delta_after_db"),
                "torch_peak_alloc_mib": float(worker_result.get("torch_peak_alloc_mib", 0.0)),
                "voice_design_mode": str(worker_result.get("voice_design_mode") or voice_plan["voice_design_mode"]),
                "emotion_anchor_bank": bool(self.emotion_anchor_bank),
                "audition_winner_id": str(worker_result.get("audition_winner_id") or ""),
                "naturalness_score": float(nat_report["naturalness_score"]),
                "speaker_f0_cv": float(nat_report["speaker_f0_cv"]),
                "timbre_consistent": bool(nat_report["timbre_consistent"]),
                "dramatic_arc_passed": bool(arc_audit["passed"]),
                "dramatic_arc_defect_codes": list(arc_audit["defect_codes"]),
                "speech_rate_span_sps": float(arc_audit["speech_rate_span_sps"]),
                "active_rms_span_db": float(arc_audit["active_rms_span_db"]),
                "f0_shift_span_st": float(arc_audit["f0_shift_span_st"]),
                "leading_breath_spike_count": int(arc_audit["leading_breath_spike_count"]),
                "voice_bible_summary": bible_summary,
                "scene_blueprint_summary": blueprint_summary,
                "biometric_clones": 0,
                "biometric_human_voice_clones": 0,
            },
            error="",
        )


class NativeVideoFinishExecutor:
    """Zero-daemon Stage 3 anime cadence & neural Real-CUGAN 4K finish executor."""

    def __init__(
        self,
        *,
        policy: NativeExecutionPolicy | None = None,
        upscale_model_path: Path | str | None = None,
        apply_cadence: bool = True,
        satsuei_polish: bool = True,
        use_gpu: bool = True,
        upscale_python_exe: Path | str | None = None,
    ) -> None:
        self.policy = policy if policy is not None else NativeExecutionPolicy()
        self.upscale_model_path: Path | None = Path(upscale_model_path) if upscale_model_path is not None else None
        self.apply_cadence = bool(apply_cadence)
        self.satsuei_polish = bool(satsuei_polish)
        self.use_gpu = bool(use_gpu)
        if upscale_python_exe is not None:
            raw_exe = str(upscale_python_exe).strip()
            self.policy.assert_no_external_url(raw_exe)
            self.upscale_python_exe: Path | None = Path(raw_exe) if raw_exe else None
        else:
            self.upscale_python_exe = None

    def _build_finish_plan(self, ir: Any, *, dry_run: bool) -> dict[str, Any]:
        return {
            "cadence_target": {
                "mode": "on-2s",
                "apply_cadence": self.apply_cadence,
                "target_eff_dps_band": [EFF_DPS_TARGET_BAND[0], EFF_DPS_TARGET_BAND[1]],
            },
            "upscale_4k_backend": "spandrel_in_process",
            "target_resolution": [int(ir.target_width), int(ir.target_height)],
            "satsuei_polish": self.satsuei_polish,
            "planned_holds": [[round(float(a), 4), round(float(b), 4)] for a, b in ir.planned_holds],
            "dry_run": bool(dry_run),
        }

    def execute_finish(
        self,
        ir: Any,
        *,
        input_video: Path | None = None,
        voice_report: StageExecutionReport | None = None,
        out_dir: Path | None = None,
        dry_run: bool = True,
    ) -> StageExecutionReport:
        _ = voice_report
        finish_plan = self._build_finish_plan(ir, dry_run=dry_run)
        if dry_run or input_video is None:
            return StageExecutionReport(
                stage_id="stage_3_finish",
                status="plan_only",
                backend_id="native_video_finish_planner",
                artifacts={"finish_plan": finish_plan},
                metrics={"frames_upscaled": 0},
                error="" if dry_run else "no_input_video_supplied",
            )

        src = Path(input_video)
        if not src.is_file():
            return StageExecutionReport(
                stage_id="stage_3_finish",
                status="blocked_dependency",
                backend_id="spandrel_real_cugan_4k",
                artifacts={"finish_plan": finish_plan},
                metrics={"frames_upscaled": 0},
                error=f"input_video_missing: {src.name}",
            )

        model_p = self.upscale_model_path
        if self.use_gpu and (model_p is None or not model_p.is_file()):
            return StageExecutionReport(
                stage_id="stage_3_finish",
                status="blocked_dependency",
                backend_id="spandrel_real_cugan_4k",
                artifacts={"finish_plan": finish_plan},
                metrics={"frames_upscaled": 0},
                error="upscale_model_path_missing",
            )

        work_root = Path(out_dir) if out_dir is not None else src.parent
        work_root.mkdir(parents=True, exist_ok=True)
        cur_src = src
        cadence_metrics: dict[str, Any] = {}

        if self.apply_cadence:
            try:
                from koma_h3.runtime.anime_cadence_engine import apply_anime_cadence

                cad_mp4 = work_root / f"{src.stem}_cadence.mp4"
                cad_res = apply_anime_cadence(cur_src, cad_mp4, mode="on-2s", target_eff_dps=11.65)
                if cad_mp4.is_file():
                    cur_src = cad_mp4
                cadence_metrics = dict(cad_res) if isinstance(cad_res, dict) else {"status": "ok"}
            except Exception as exc:
                cadence_metrics = {"skipped_reason": f"{type(exc).__name__}: {exc}"}

        out_mp4 = work_root / f"{src.stem}_{int(ir.target_width)}x{int(ir.target_height)}.mp4"

        # Path A: In-process spandrel + torch (check spec first so torch is never imported when absent)
        in_proc_err = ""
        if importlib.util.find_spec("spandrel") is not None:
            try:
                import spandrel  # type: ignore[import-not-found]  # noqa: F401
                import torch  # type: ignore[import-not-found]
                from koma_h3.runtime.upscale_4k import upscale_video_real_cugan_streaming

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                res = upscale_video_real_cugan_streaming(
                    cur_src,
                    out_mp4,
                    model_path=model_p,
                    target_width=int(ir.target_width),
                    target_height=int(ir.target_height),
                    satsuei_polish=self.satsuei_polish,
                    use_gpu=self.use_gpu,
                )
                peak_mib = (
                    round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
                    if torch.cuda.is_available()
                    else 0.0
                )
                gc.collect()
                _lazy_cuda_empty_cache()
                return StageExecutionReport(
                    stage_id="stage_3_finish",
                    status="executed_in_process",
                    backend_id=str(res.get("mode") or "spandrel_real_cugan_4k"),
                    artifacts={
                        "finish_plan": finish_plan,
                        "output_mp4": str(out_mp4),
                        "output_sha256": _sha256_file(out_mp4),
                    },
                    metrics={
                        "frame_count": int(res.get("frame_count", 0)),
                        "width": int(res.get("width", ir.target_width)),
                        "height": int(res.get("height", ir.target_height)),
                        "wall_s": float(res.get("wall_s", 0.0)),
                        "torch_peak_alloc_mib": peak_mib,
                        "mode": str(res.get("mode") or ""),
                        "cadence": cadence_metrics,
                    },
                    error="",
                )
            except ImportError as exc:
                in_proc_err = f"in_process_upscale_unavailable: {type(exc).__name__}: {exc}"
        else:
            in_proc_err = "in_process_upscale_unavailable: spandrel not installed"

        # Path B: Local isolated Python subprocess (e.g., ComfyUI embedded Python with spandrel)
        if self.upscale_python_exe is not None and self.upscale_python_exe.is_file():
            job_path = work_root / "upscale_job.json"
            res_path = work_root / "upscale_result.json"
            repo_root = str(Path(__file__).resolve().parents[2])
            job_payload = {
                "repo_root": repo_root,
                "input_mp4": str(cur_src),
                "output_mp4": str(out_mp4),
                "model_path": str(model_p) if model_p is not None else None,
                "target_width": int(ir.target_width),
                "target_height": int(ir.target_height),
                "satsuei_polish": self.satsuei_polish,
                "use_gpu": self.use_gpu,
                "result_path": str(res_path),
            }
            job_path.write_text(
                json.dumps(job_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            env = dict(os.environ)
            env["PYTHONIOENCODING"] = "utf-8"
            proc = subprocess.run(
                [str(self.upscale_python_exe), "-X", "utf8", "-B", "-c", _UPSCALE_WORKER_CODE, str(job_path)],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
                timeout=300,
            )
            if proc.returncode != 0 or not res_path.is_file() or not out_mp4.is_file():
                tail = (proc.stderr or proc.stdout or "").strip()[-400:]
                return StageExecutionReport(
                    stage_id="stage_3_finish",
                    status="blocked_dependency",
                    backend_id="spandrel_real_cugan_4k",
                    artifacts={"finish_plan": finish_plan},
                    metrics={"frames_upscaled": 0},
                    error=f"upscale_subprocess_failed(rc={proc.returncode}): {tail}",
                )
            res = json.loads(res_path.read_text(encoding="utf-8"))
            return StageExecutionReport(
                stage_id="stage_3_finish",
                status="executed_local_subprocess",
                backend_id=str(res.get("mode") or "spandrel_real_cugan_4k"),
                artifacts={
                    "finish_plan": finish_plan,
                    "output_mp4": str(out_mp4),
                    "output_sha256": _sha256_file(out_mp4),
                },
                metrics={
                    "frame_count": int(res.get("frame_count", 0)),
                    "width": int(res.get("width", ir.target_width)),
                    "height": int(res.get("height", ir.target_height)),
                    "wall_s": float(res.get("wall_s", 0.0)),
                    "torch_peak_alloc_mib": float(res.get("torch_peak_alloc_mib", 0.0)),
                    "mode": str(res.get("mode") or ""),
                    "cadence": cadence_metrics,
                },
                error="",
            )

        return StageExecutionReport(
            stage_id="stage_3_finish",
            status="blocked_dependency",
            backend_id="spandrel_real_cugan_4k",
            artifacts={"finish_plan": finish_plan},
            metrics={"frames_upscaled": 0},
            error=in_proc_err or "spandrel_runtime_not_installed",
        )


__all__ = [
    "NativeVideoFinishExecutor",
    "NativeVoiceSynthesisExecutor",
    "PlanOnlyAVDiffusionExecutor",
    "PlanOnlyKeyframeExecutor",
    "discover_local_voxcpm2_model",
    "resolve_ffmpeg_executable",
    "sanitize_ascii_audition_slug",
]
