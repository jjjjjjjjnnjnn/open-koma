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

from collections.abc import Sequence
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import wave
from typing import Any

from koma_h3.audio_acting.acting_router import FORBIDDEN_BIOMETRIC_ANCHOR_TAGS
from koma_h3.audio_acting.prosody_audit import assert_audio_stream_present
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

_TTS_WORKER_CODE = (
    "import gc, json, sys, time\n"
    "from pathlib import Path\n"
    "import soundfile as sf\n"
    "import torch\n"
    "from qwen_tts import Qwen3TTSModel\n"
    "job = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
    "model_ref = job['model_id']\n"
    "if not Path(model_ref).is_dir():\n"
    "    try:\n"
    "        from huggingface_hub import snapshot_download\n"
    "        model_ref = snapshot_download(model_ref, local_files_only=True)\n"
    "    except Exception:\n"
    "        pass\n"
    "t0 = time.monotonic()\n"
    "device = 'cuda:0' if torch.cuda.is_available() else 'cpu'\n"
    "dtype = torch.bfloat16 if device.startswith('cuda') else torch.float32\n"
    "if device.startswith('cuda'):\n"
    "    torch.cuda.reset_peak_memory_stats()\n"
    "model = Qwen3TTSModel.from_pretrained(model_ref, device_map=device, dtype=dtype)\n"
    "load_s = round(time.monotonic() - t0, 3)\n"
    "items = []\n"
    "for ln in job['lines']:\n"
    "    ts = time.monotonic()\n"
    "    wavs, sr = model.generate_voice_design(\n"
    "        text=ln['text'], language=ln['language'], instruct=ln['instruct']\n"
    "    )\n"
    "    out_p = Path(ln['wav_path'])\n"
    "    out_p.parent.mkdir(parents=True, exist_ok=True)\n"
    "    sf.write(str(out_p), wavs[0], int(sr))\n"
    "    items.append({'block_id': ln['block_id'], 'wav_path': str(out_p), 'sample_rate': int(sr), 'synth_wall_s': round(time.monotonic() - ts, 3)})\n"
    "peak_mib = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2) if device.startswith('cuda') else 0.0\n"
    "del model\n"
    "gc.collect()\n"
    "if device.startswith('cuda'):\n"
    "    torch.cuda.empty_cache()\n"
    "Path(job['result_path']).write_text(json.dumps({'load_s': load_s, 'torch_peak_alloc_mib': peak_mib, 'items': items}, ensure_ascii=False, allow_nan=False), encoding='utf-8', newline='\\n')\n"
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


class NativeVoiceSynthesisExecutor:
    """Zero-daemon Stage 3 synthetic-anchor voice synthesis and 4-bed mastering executor."""

    def __init__(
        self,
        *,
        policy: NativeExecutionPolicy | None = None,
        model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        tts_python_exe: Path | str | None = None,
        mix_four_bed: bool = True,
        require_synthetic_or_cc0_anchor: bool = True,
        ambient_preset: str = "outdoor_rooftop_wind",
    ) -> None:
        self.policy = policy if policy is not None else NativeExecutionPolicy()
        self.model_id = str(model_id or "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
        if tts_python_exe is not None:
            raw_exe = str(tts_python_exe).strip()
            self.policy.assert_no_external_url(raw_exe)
            self.tts_python_exe: Path | None = Path(raw_exe) if raw_exe else None
        else:
            self.tts_python_exe = None
        self.mix_four_bed = bool(mix_four_bed)
        self.require_synthetic_or_cc0_anchor = bool(require_synthetic_or_cc0_anchor)
        self.ambient_preset = str(ambient_preset or "outdoor_rooftop_wind")

    def _build_voice_plan(self, ir: Any) -> dict[str, Any]:
        return {
            "voice_policy": {
                "require_synthetic_or_cc0_anchor": self.require_synthetic_or_cc0_anchor,
                "biometric_human_voice_clones": 0,
                "model_id": self.model_id,
                "emopilot_cues": [
                    str(b.acting_route.get("acting_cue_emopilot") or "") for b in ir.blocks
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
                "ambient_preset": self.ambient_preset,
                "planned_holds": [[round(float(a), 4), round(float(b), 4)] for a, b in ir.planned_holds],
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

        voice_plan = self._build_voice_plan(ir)
        if dry_run:
            return StageExecutionReport(
                stage_id="stage_3_voice",
                status="plan_only",
                backend_id="native_voice_planner",
                artifacts={"voice_plan": voice_plan},
                metrics={"biometric_human_voice_clones": 0},
                error="",
            )

        lines: list[dict[str, str]] = []
        work_root = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="koma_voice_"))
        voice_dir = work_root / "voice"
        voice_dir.mkdir(parents=True, exist_ok=True)
        for blk in ir.blocks:
            text = str(blk.dialogue_zh or "").strip()
            if not text:
                continue
            cue = str(blk.acting_route.get("acting_cue_emopilot") or "")
            lang = "Chinese" if any("\u4e00" <= ch <= "\u9fff" for ch in text) else "English"
            lines.append({
                "block_id": blk.block_id,
                "text": text,
                "language": lang,
                "instruct": _positive_voice_instruct(blk.emotion, cue),
                "wav_path": str(voice_dir / f"{blk.block_id}.wav"),
            })

        if not lines:
            return StageExecutionReport(
                stage_id="stage_3_voice",
                status="plan_only",
                backend_id="native_voice_planner",
                artifacts={"voice_plan": voice_plan},
                metrics={"lines_synthesized": 0, "biometric_human_voice_clones": 0},
                error="no_spoken_dialogue_lines",
            )

        worker_result: dict[str, Any] | None = None
        exec_status = "blocked_dependency"
        backend_id = "qwen3_tts_voicedesign"
        err_msg = ""

        # Path A: In-process qwen_tts (check spec first so torch is never imported when absent)
        if importlib.util.find_spec("qwen_tts") is not None and importlib.util.find_spec("soundfile") is not None:
            try:
                import soundfile as sf  # type: ignore[import-not-found]
                import torch  # type: ignore[import-not-found]
                from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]

                device = "cuda:0" if torch.cuda.is_available() else "cpu"
                dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
                if device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats()
                model = Qwen3TTSModel.from_pretrained(self.model_id, device_map=device, dtype=dtype)
                items: list[dict[str, Any]] = []
                try:
                    for ln in lines:
                        wavs, sr = model.generate_voice_design(
                            text=ln["text"],
                            language=ln["language"],
                            instruct=ln["instruct"],
                        )
                        sf.write(ln["wav_path"], wavs[0], int(sr))
                        items.append({
                            "block_id": ln["block_id"],
                            "wav_path": ln["wav_path"],
                            "sample_rate": int(sr),
                        })
                    peak_mib = (
                        round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
                        if device.startswith("cuda")
                        else 0.0
                    )
                finally:
                    del model
                    gc.collect()
                    _lazy_cuda_empty_cache()
                worker_result = {"torch_peak_alloc_mib": peak_mib, "items": items}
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
                    metrics={"biometric_human_voice_clones": 0},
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
                metrics={"biometric_human_voice_clones": 0},
                error=err_msg or "qwen_tts_runtime_not_installed",
            )

        # Post-synthesis pure-NumPy/SciPy mastering: cross-block RMS + 4-bed + Ma pocket
        import numpy as np
        from koma_h3.audio_acting.scene_acoustic_mixer import (
            apply_ma_silence_pockets,
            build_four_bed_manifest,
            verify_frozen_stem_immutability,
        )

        wav_arrays: list[Any] = []
        sample_rate = 24000
        line_artifacts: list[dict[str, Any]] = []
        for item in worker_result.get("items") or []:
            wp = Path(str(item["wav_path"]))
            arr, sr = _read_wav_mono_f32(wp)
            sample_rate = sr
            wav_arrays.append(arr)
            line_artifacts.append({
                "block_id": str(item["block_id"]),
                "wav_path": str(wp),
                "sha256": _sha256_file(wp),
                "duration_s": round(float(arr.shape[0]) / float(sr), 4),
            })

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
        if self.mix_four_bed and dx_mono.size > 0:
            dur_s = float(dx_mono.shape[0]) / float(sample_rate)
            mx_bed = np.zeros_like(dx_mono, dtype=np.float32)
            amx_bed = np.zeros_like(dx_mono, dtype=np.float32)
            pockets: list[list[float]] = []
            for a, b in ir.planned_holds:
                sa, sb = float(a), float(b)
                if 0.0 <= sa < sb <= dur_s:
                    pockets.append([sa, sb])
            if not pockets and dur_s >= 1.2:
                # Carve one subtle dramatic Ma pocket between tail blocks when holds exceed DX clip length.
                p_start = round(dur_s * 0.45, 4)
                pockets.append([p_start, round(min(dur_s - 0.05, p_start + 0.35), 4)])
            manifest_before = build_four_bed_manifest(
                dx=dx_mono,
                mx=mx_bed,
                fx_base=np.zeros_like(dx_mono, dtype=np.float32),
                fx_additions=np.zeros_like(dx_mono, dtype=np.float32),
                amx=amx_bed,
                ma_silence_pockets=pockets,
            )
            dx_mono, ma_stats = apply_ma_silence_pockets(
                dx_mono,
                sample_rate,
                pockets,
                fade_ms=15.0,
                floor_db=-72.0,
            )
            manifest_after = build_four_bed_manifest(
                dx=dx_mono,
                mx=mx_bed,
                fx_base=np.zeros_like(dx_mono, dtype=np.float32),
                fx_additions=np.zeros_like(dx_mono, dtype=np.float32),
                amx=amx_bed,
                ma_silence_pockets=pockets,
            )
            immut = verify_frozen_stem_immutability(manifest_before, manifest_after)
            four_bed_info = {
                "immutable": bool(immut["immutable"]),
                "mutated_beds": list(immut["mutated_beds"]),
                "ma_stats": ma_stats,
                "manifest_before": manifest_before.to_dict(),
                "manifest_after": manifest_after.to_dict(),
            }

        master_wav = voice_dir / "voice_master.wav"
        _write_wav_pcm16(master_wav, dx_mono, sample_rate)
        # Validate peak & non-silence against pure-NumPy prosody check.
        peak_lin = float(np.max(np.abs(dx_mono))) if dx_mono.size else 0.0
        peak_dbfs = 20.0 * math.log10(max(1e-9, peak_lin))
        stream_check = assert_audio_stream_present(
            {
                "has_audio": dx_mono.size > 0,
                "audio_streams": 1 if dx_mono.size > 0 else 0,
                "audio_sample_rate": sample_rate,
                "audio_channels": 1,
                "audio_codec": "pcm_s16le",
            }
        )
        has_stream = bool(stream_check.get("ok", False))

        return StageExecutionReport(
            stage_id="stage_3_voice",
            status=exec_status,
            backend_id=backend_id,
            artifacts={
                "voice_plan": voice_plan,
                "voice_master_wav": str(master_wav),
                "voice_master_sha256": _sha256_file(master_wav),
                "line_artifacts": line_artifacts,
                "four_bed": four_bed_info,
            },
            metrics={
                "lines_synthesized": len(line_artifacts),
                "sample_rate": sample_rate,
                "duration_s": round(float(dx_mono.shape[0]) / float(sample_rate), 4),
                "audio_stream_present": has_stream,
                "peak_dbfs": round(peak_dbfs, 4),
                "max_adjacent_delta_before_db": rms_stats.get("max_adjacent_delta_before_db"),
                "max_adjacent_delta_after_db": rms_stats.get("max_adjacent_delta_after_db"),
                "torch_peak_alloc_mib": float(worker_result.get("torch_peak_alloc_mib", 0.0)),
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
]
