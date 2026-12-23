"""MiniMax-H3 manifest loaders, Turbo/shift profiles, and graph assembly helpers.

Pure stdlib at module load (zero top-level heavy imports).
MiniMax-H3 weights are opt-in only under MiniMax-H3 Community License (excludes EU/UK/KR/US).
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

from koma_h3.runtime.h3.h3_prompt import (
    H3_FPS,
    MINIMAX_H3_EXCLUDED_TERRITORIES,
    MINIMAX_H3_LICENSE_DISCLAIMER,
    MINIMAX_H3_LICENSE_ID,
)

TRUE_PEAK_LIMIT_DBFS = -1.0
TRUE_PEAK_LIMIT_LINEAR = 0.89125
H3_SHIFT_PROFILES: dict[str, tuple[float, float]] = {
    "default": (12.0, 3.0),
    "v1_768p": (6.0, 3.0),
    "v1.0_768p": (6.0, 3.0),
    "cold_zone_turbo": (6.0, 4.0),
    "cold_zone_10_12": (6.0, 4.0),
}
MINIMAX_H3_LICENSE_INFO: dict[str, Any] = {
    "license_id": MINIMAX_H3_LICENSE_ID,
    "opt_in_only": True,
    "excluded_territories": list(MINIMAX_H3_EXCLUDED_TERRITORIES),
    "disclaimer": MINIMAX_H3_LICENSE_DISCLAIMER,
}
_MODEL_DIR_PREFIXES = (
    "models/diffusion_models/", "models/text_encoders/", "models/vae/", "models/loras/", "models/model_patches/",
    "diffusion_models/", "text_encoders/", "vae/", "loras/", "model_patches/",
)


def _extract_entry(manifest: dict[str, Any], *candidate_keys: str) -> dict[str, Any] | None:
    containers: list[dict[str, Any]] = []
    for ck in ("models", "roles", "files", "components"):
        sub = manifest.get(ck)
        if isinstance(sub, dict):
            containers.append(sub)
        elif isinstance(sub, list):
            mapped = {
                str(item.get("role") or item.get("name") or item.get("id") or "").strip().lower(): item
                for item in sub if isinstance(item, dict)
            }
            mapped.pop("", None)
            if mapped:
                containers.append(mapped)
    containers.append(manifest)
    for container in containers:
        for key in candidate_keys:
            if key in container and isinstance(container[key], dict):
                return container[key]
            kl = key.lower()
            for k, v in container.items():
                if str(k).lower() == kl and isinstance(v, dict):
                    return v
    return None


def _entry_filename(entry: dict[str, Any]) -> str:
    for field in ("comfy_name", "filename", "name", "rel_path", "path"):
        val = entry.get(field)
        if isinstance(val, str) and val.strip():
            norm = val.strip().replace("\\", "/")
            for prefix in _MODEL_DIR_PREFIXES:
                if norm.startswith(prefix):
                    return norm[len(prefix):]
            return norm
    return ""


def _entry_loader(entry: dict[str, Any], default_loader: str) -> str:
    for field in ("loader", "loader_node", "node_class", "comfy_loader"):
        val = entry.get(field)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return default_loader


def format_grouped_bytes(num_bytes: int) -> dict[str, Any]:
    """Return audit-safe byte metadata (no raw 11-digit phone-like integer literals)."""
    sz = max(0, int(num_bytes))
    return {"size_bytes_grouped": f"{sz:_}", "size_mib": round(sz / 1048576.0, 2), "size_gib": round(sz / 1073741824.0, 4)}


def build_audio_limiter_ffmpeg_filter(limit_dbfs: float = TRUE_PEAK_LIMIT_DBFS, *, attack_ms: float = 5.0, release_ms: float = 50.0) -> str:
    """Return FFmpeg alimiter filter string enforcing a true-peak ceiling without auto-makeup."""
    lin = min(0.999, max(0.01, 10.0 ** (float(limit_dbfs) / 20.0)))
    return f"alimiter=limit={lin:.5f}:level=false:attack={float(attack_ms):.1f}:release={float(release_ms):.1f}"


def measure_wav_peaks(wav_path: str | Any) -> dict[str, Any]:
    """Measure WAV peak/RMS dBFS and clip ratio using stdlib wave + numpy."""
    from pathlib import Path
    import wave
    import numpy as np

    with wave.open(str(Path(wav_path)), "rb") as wf:
        ch, sr, sw, nframes = wf.getnchannels(), wf.getframerate(), wf.getsampwidth(), wf.getnframes()
        raw = wf.readframes(nframes)
    if sw == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if pcm.size == 0:
        return {"ok": False, "reason": "empty_wav"}
    rms = float(np.sqrt(np.mean(np.square(pcm))))
    peak = float(np.max(np.abs(pcm)))
    clip_ratio = float(np.mean(np.abs(pcm) >= 0.995))
    rms_db = round(20.0 * math.log10(max(1e-7, rms)), 3)
    peak_db = round(20.0 * math.log10(max(1e-7, peak)), 3)
    return {
        "ok": True, "sample_rate": sr, "channels": ch, "num_frames": nframes,
        "duration_s": round(nframes / float(sr), 3), "rms_dbfs": rms_db, "peak_dbfs": peak_db,
        "clip_ratio": round(clip_ratio, 6), "passes_true_peak": bool(peak_db <= -0.5 and clip_ratio == 0.0),
        "is_near_silent": bool(rms_db < -60.0),
    }


def apply_true_peak_limiter(
    input_audio: str | Any, output_wav: str | Any, *, limit_dbfs: float = TRUE_PEAK_LIMIT_DBFS,
    sample_rate: int = 32000, channels: int = 2, attack_ms: float = 5.0, release_ms: float = 50.0,
) -> dict[str, Any]:
    """Extract/process audio to PCM WAV with true-peak limiter and verify."""
    from pathlib import Path
    import subprocess
    from koma_h3._compat.io_utils import find_ffmpeg

    src, dst = Path(input_audio), Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    afilter = build_audio_limiter_ffmpeg_filter(limit_dbfs, attack_ms=attack_ms, release_ms=release_ms)
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        return {"ok": False, "reason": "ffmpeg_not_found"}
    cmd = [str(ffmpeg), "-y", "-i", str(src), "-vn", "-af", afilter, "-ac", str(int(channels)), "-ar", str(int(sample_rate)), "-c:a", "pcm_s16le", str(dst)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not dst.is_file() or dst.stat().st_size <= 44:
        return {"ok": False, "reason": f"ffmpeg_limiter_rc_{res.returncode}", "stderr_tail": res.stderr[-400:]}
    stats = measure_wav_peaks(dst)
    stats.update({"limiter_filter": afilter, "limit_dbfs": float(limit_dbfs)})
    return stats


def resolve_h3_sigma_shifts(
    manifest: dict[str, Any] | None = None, *, shift_video: float | None = None,
    shift_audio: float | None = None, profile: str | None = None,
) -> tuple[float, float]:
    """Resolve `(shift_video, shift_audio)` from explicit args, manifest, or profile."""
    prof_key = str(profile or "").strip().lower()
    m_sv: float | None = None
    m_sa: float | None = None
    if isinstance(manifest, dict):
        prof_key = prof_key or str(manifest.get("shift_profile") or manifest.get("model_version") or "").strip().lower()
        dit = _extract_entry(manifest, "dit", "ref2va_dit", "diffusion_model", "unet", "transformer") or {}
        prof_key = prof_key or str(dit.get("shift_profile") or dit.get("model_version") or "").strip().lower()
        raw_sv = dit.get("shift_video", manifest.get("shift_video"))
        raw_sa = dit.get("shift_audio", manifest.get("shift_audio"))
        m_sv = float(raw_sv) if raw_sv is not None else None
        m_sa = float(raw_sa) if raw_sa is not None else None
    if prof_key in H3_SHIFT_PROFILES:
        base_sv, base_sa = H3_SHIFT_PROFILES[prof_key]
    elif "v1.0" in prof_key or "v1_0" in prof_key or "768p" in prof_key:
        base_sv, base_sa = H3_SHIFT_PROFILES["v1_768p"]
    elif "cold_zone" in prof_key or "10_12" in prof_key:
        base_sv, base_sa = H3_SHIFT_PROFILES["cold_zone_turbo"]
    else:
        base_sv, base_sa = H3_SHIFT_PROFILES["default"]
    eff_sv = float(shift_video) if shift_video is not None else (m_sv if m_sv is not None else base_sv)
    eff_sa = float(shift_audio) if shift_audio is not None else (m_sa if m_sa is not None else base_sa)
    if not (math.isfinite(eff_sv) and eff_sv > 0.0 and math.isfinite(eff_sa) and eff_sa > 0.0):
        raise ValueError(f"sigma shifts must be finite and > 0, got ({eff_sv!r}, {eff_sa!r})")
    return eff_sv, eff_sa


def resolve_h3_turbo_profile(steps: int) -> dict[str, Any]:
    """Recommend H3 Turbo schedule/shifts (includes Cold_Zone332 10-12 step audio fix)."""
    s = int(steps)
    if s <= 4:
        return {"use_turbo": True, "tier": "turbo_4step", "shift_video": 12.0, "shift_audio": 3.0, "sampler": "euler", "scheduler": "simple"}
    if s <= 9:
        return {"use_turbo": True, "tier": "turbo_8step", "shift_video": 12.0, "shift_audio": 3.0, "sampler": "euler", "scheduler": "simple"}
    if s <= 12:
        return {"use_turbo": True, "tier": "cold_zone_10_12", "shift_video": 6.0, "shift_audio": 4.0, "sampler": "euler", "scheduler": "beta"}
    return {"use_turbo": False, "tier": "base_dense", "shift_video": 12.0, "shift_audio": 3.0, "sampler": "res_multistep", "scheduler": "simple"}


def select_turbo_lora_for_steps(
    loaders: dict[str, Any], steps: int, *, use_turbo: bool = True, allow_turbo_at_12: bool = False,
) -> dict[str, Any] | None:
    """Auto-select Turbo LoRA (4->4step, 5..11->8step/turbo, 12->optional Cold_Zone332)."""
    s = int(steps)
    if not use_turbo or s > (12 if allow_turbo_at_12 else 11):
        return None
    if s <= 4:
        return loaders.get("turbo_lora_4step") or loaders.get("turbo_lora")
    return loaders.get("turbo_lora_8step") or loaders.get("turbo_lora")


def resolve_portable_gguf_loader(dit_entry: dict[str, Any]) -> str:
    """Return upstream-portable `UnetLoaderGGUF` for GGUF checkpoints."""
    return "UnetLoaderGGUF" if str(dit_entry.get("filename") or "").lower().endswith(".gguf") else str(dit_entry.get("loader") or "UNETLoader")


def resolve_manifest_loaders(
    manifest: dict[str, Any], *, prefer_dynamic_vram_dit: bool = True,
    portable_gguf: bool = False, dit_loader_override: str | None = None,
) -> dict[str, Any]:
    """Resolve MiniMax-H3 filenames and ComfyUI loader node classes from manifest dict."""
    if not isinstance(manifest, dict):
        raise TypeError("manifest must be a dict")
    dit = _extract_entry(manifest, "dit", "ref2va_dit", "diffusion_model", "unet", "transformer")
    clip = _extract_entry(manifest, "text_encoder", "clip", "qwen3vl", "encoder")
    vvae = _extract_entry(manifest, "video_vae", "vae_video", "vae")
    avae = _extract_entry(manifest, "audio_vae", "vae_audio")
    if dit is None:
        raise KeyError("Manifest missing required DiT entry ('dit' / 'diffusion_model' / 'unet')")
    if clip is None:
        raise KeyError("Manifest missing required text encoder entry ('text_encoder' / 'clip')")
    if vvae is None:
        raise KeyError("Manifest missing required video VAE entry ('video_vae' / 'vae')")
    if avae is None:
        raise KeyError("Manifest missing required audio VAE entry ('audio_vae')")
    dit_name, clip_name, vvae_name, avae_name = _entry_filename(dit), _entry_filename(clip), _entry_filename(vvae), _entry_filename(avae)
    if not (dit_name and clip_name and vvae_name and avae_name):
        raise ValueError("Manifest entries for dit, text_encoder, video_vae, and audio_vae must include a filename")

    use_dyn = bool(prefer_dynamic_vram_dit) and not bool(portable_gguf)
    is_gguf = dit_name.lower().endswith(".gguf")
    dit_loader = _entry_loader(dit, ("UnetLoaderGGUFDynamicVRAM" if use_dyn else "UnetLoaderGGUF") if is_gguf else "UNETLoader")
    if is_gguf and not dit_loader_override:
        if portable_gguf and dit_loader == "UnetLoaderGGUFDynamicVRAM":
            dit_loader = "UnetLoaderGGUF"
        elif use_dyn and dit_loader == "UnetLoaderGGUF":
            dit_loader = "UnetLoaderGGUFDynamicVRAM"
    if dit_loader_override:
        dit_loader = str(dit_loader_override).strip()

    def _pack_lora(entry: dict[str, Any] | None) -> dict[str, Any] | None:
        if entry is None or not _entry_filename(entry):
            return None
        return {"filename": _entry_filename(entry), "loader": _entry_loader(entry, "LoraLoaderModelOnly"), "default_strength": float(entry.get("strength", entry.get("default_strength", 1.0))), "sha256": str(entry.get("sha256") or "")}

    def _pack_aux(entry: dict[str, Any] | None, dflt: str, subdir: str, *, include_dtype: bool = False) -> dict[str, Any] | None:
        if entry is None or not _entry_filename(entry):
            return None
        fn = _entry_filename(entry)
        gguf_dflt = "VAELoaderGGUF" if (dflt == "VAELoader" and fn.lower().endswith(".gguf")) else ("UnetLoaderGGUF" if (dflt == "UNETLoader" and fn.lower().endswith(".gguf")) else dflt)
        out: dict[str, Any] = {"filename": fn, "loader": _entry_loader(entry, gguf_dflt), "subdir": str(entry.get("subdir") or subdir), "sha256": str(entry.get("sha256") or "")}
        if include_dtype:
            out["weight_dtype"] = str(entry.get("weight_dtype") or "default")
        return out

    return {
        "dit": {"filename": dit_name, "loader": dit_loader, "fallback_loader": "UnetLoaderGGUF" if is_gguf else "UNETLoader", "weight_dtype": str(dit.get("weight_dtype") or "default"), "sha256": str(dit.get("sha256") or "")},
        "text_encoder": {"filename": clip_name, "loader": _entry_loader(clip, "CLIPLoaderGGUF" if clip_name.lower().endswith(".gguf") else "CLIPLoader"), "clip_type": str(clip.get("clip_type") or "minimax"), "device": str(clip.get("device") or "default"), "sha256": str(clip.get("sha256") or "")},
        "video_vae": {"filename": vvae_name, "loader": _entry_loader(vvae, "VAELoaderGGUF" if vvae_name.lower().endswith(".gguf") else "VAELoader"), "sha256": str(vvae.get("sha256") or "")},
        "audio_vae": {"filename": avae_name, "loader": _entry_loader(avae, "VAELoaderGGUF" if avae_name.lower().endswith(".gguf") else "VAELoader"), "sha256": str(avae.get("sha256") or "")},
        "turbo_lora": _pack_lora(_extract_entry(manifest, "turbo_lora", "lora_turbo", "lora")),
        "turbo_lora_4step": _pack_lora(_extract_entry(manifest, "turbo_lora_4step")),
        "turbo_lora_8step": _pack_lora(_extract_entry(manifest, "turbo_lora_8step")),
        "taehv": _pack_aux(_extract_entry(manifest, "taehv", "taeh3", "draft_vae", "preview_vae"), "VAELoader", "vae_approx"),
        "fun_controlnet": _pack_aux(_extract_entry(manifest, "fun_controlnet", "controlnet", "model_patch"), "ModelPatchLoader", "model_patches"),
        "seedvr2_dit": _pack_aux(_extract_entry(manifest, "seedvr2_dit"), "UNETLoader", "diffusion_models", include_dtype=True),
        "seedvr2_vae": _pack_aux(_extract_entry(manifest, "seedvr2_vae"), "VAELoader", "vae"),
        "real_cugan_2x": _pack_aux(_extract_entry(manifest, "real_cugan_2x", "real_cugan"), "UpscaleModelLoader", "upscale_models"),
        "license": dict(MINIMAX_H3_LICENSE_INFO),
    }


class _GraphBuilder:
    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self._next_id = 1

    def add(self, class_type: str, inputs: dict[str, Any], *, node_id: str | None = None, title: str | None = None) -> str:
        nid = str(node_id) if node_id is not None else str(self._next_id)
        if node_id is None:
            self._next_id += 1
        node: dict[str, Any] = {"class_type": class_type, "inputs": inputs}
        if title:
            node["_meta"] = {"title": title}
        self.nodes[nid] = node
        return nid


def _add_model_loaders(
    gb: _GraphBuilder, loaders: dict[str, Any], *, use_turbo: bool, turbo_strength: float,
    shift_video: float, shift_audio: float, use_taehv_draft: bool, steps: int = 4,
    apg_config: dict[str, Any] | None = None, pag_config: dict[str, Any] | None = None,
    cfg: float = 1.0, extra_loras: Sequence[tuple[str, float]] = (), allow_turbo_at_12: bool = False,
) -> dict[str, str]:
    dit = loaders["dit"]
    dit_inputs: dict[str, Any] = {"unet_name": dit["filename"]}
    if dit["loader"] == "UNETLoader":
        dit_inputs["weight_dtype"] = dit["weight_dtype"]
    elif dit["loader"] == "UnetLoaderGGUFAdvanced":
        dit_inputs.update({"dequant_dtype": "default", "patch_dtype": "default", "patch_on_device": False})
    model_id = gb.add(dit["loader"], dit_inputs, title="Load MiniMax-H3 DiT")

    tl = select_turbo_lora_for_steps(loaders, steps, use_turbo=use_turbo, allow_turbo_at_12=allow_turbo_at_12)
    if tl is not None:
        strength = float(tl["default_strength"] if turbo_strength is None else turbo_strength)
        model_id = gb.add(tl["loader"], {"model": [model_id, 0], "lora_name": tl["filename"], "strength_model": strength}, title="Apply MiniMax-H3 Turbo LoRA")

    if isinstance(extra_loras, (str, bytes)):
        raise ValueError("extra_loras must be a sequence of (lora_name, strength) pairs, not a string")
    for idx, entry in enumerate(extra_loras or ()):
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError(f"extra_loras[{idx}] must be a (lora_name, strength) pair, got {entry!r}")
        lora_name, raw_strength = str(entry[0] or "").strip(), entry[1]
        if not lora_name:
            raise ValueError(f"extra_loras[{idx}] lora_name must be non-empty")
        if isinstance(raw_strength, bool) or not math.isfinite(float(raw_strength)):
            raise ValueError(f"extra_loras[{idx}] strength must be a finite number, got {raw_strength!r}")
        model_id = gb.add("LoraLoaderModelOnly", {"model": [model_id, 0], "lora_name": lora_name, "strength_model": float(raw_strength)}, title=f"Apply Extra LoRA {idx + 1}: {lora_name}")

    model_id = gb.add("MiniMaxH3SigmaShift", {"model": [model_id, 0], "shift_video": float(shift_video), "shift_audio": float(shift_audio)}, title="ModelSamplingMiniMaxH3")
    if cfg > 1.0 and apg_config and apg_config.get("enabled", True):
        model_id = gb.add("APG", {"model": [model_id, 0], "eta": float(apg_config.get("eta", 1.0)), "norm_threshold": float(apg_config.get("norm_threshold", 5.0)), "momentum": float(apg_config.get("momentum", 0.0))}, title="APG")
    if cfg > 1.0 and pag_config and pag_config.get("enabled", True):
        model_id = gb.add("PerturbedAttentionGuidance", {"model": [model_id, 0], "scale": float(pag_config.get("scale", 2.0))}, title="PAG")

    te = loaders["text_encoder"]
    te_inputs: dict[str, Any] = {"clip_name": te["filename"], "type": te["clip_type"]}
    if te["loader"] == "CLIPLoader" and te.get("device") in ("default", "cpu"):
        te_inputs["device"] = te["device"]
    clip_id = gb.add(te["loader"], te_inputs, title="Load Qwen3-VL-32B H3 Encoder")
    vvae = loaders["video_vae"]
    vvae_id = gb.add(vvae["loader"], {"vae_name": vvae["filename"]}, title="Load MiniMax-H3 Video VAE")
    decode_vvae_id = gb.add(loaders["taehv"]["loader"], {"vae_name": loaders["taehv"]["filename"]}, title="Load TAEHV 24ch Draft VAE") if (use_taehv_draft and loaders.get("taehv") is not None) else vvae_id
    avae = loaders["audio_vae"]
    avae_id = gb.add(avae["loader"], {"vae_name": avae["filename"]}, title="Load MiniMax-H3 Audio VAE")
    return {"model": model_id, "clip": clip_id, "video_vae": vvae_id, "decode_video_vae": decode_vvae_id, "audio_vae": avae_id}


def _add_guides_chain(gb: _GraphBuilder, pos_id: str, latent_id: str, video_vae_id: str, audio_vae_id: str, add_guides: list[dict[str, Any]] | None) -> str:
    cur_pos = pos_id
    for idx, guide in enumerate(add_guides or []):
        g_inputs: dict[str, Any] = {"positive": [cur_pos, 0], "latent": [latent_id, int(guide.get("latent_ref_slot", 1))], "frame_idx": int(guide.get("frame_idx", 0))}
        if guide.get("image"):
            g_inputs.update({"vae": [video_vae_id, 0], "image": [gb.add("LoadImage", {"image": str(guide["image"])}, title=f"Guide Image {idx + 1}"), 0]})
        if guide.get("audio"):
            g_inputs.update({"audio_vae": [audio_vae_id, 0], "audio": [gb.add("LoadAudio", {"audio": str(guide["audio"])}, title=f"Guide Audio {idx + 1}"), 0]})
        cur_pos = gb.add("MiniMaxH3AddGuide", g_inputs, title=f"MiniMaxH3AddGuide {idx + 1}")
    return cur_pos


def _add_sampling_and_save(
    gb: _GraphBuilder, *, model_id: str, pos_id: str, latent_ref: list[Any], decode_video_vae_id: str,
    audio_vae_id: str, seed: int, steps: int, cfg: float, sampler_name: str, scheduler: str,
    filename_prefix: str, negative_prompt: str = "", clip_id: str | None = None, save_audio_flac: bool = True, video_crf: float = 18.0,
) -> dict[str, str]:
    noise_id = gb.add("RandomNoise", {"noise_seed": int(seed)}, title="RandomNoise")
    if float(cfg) <= 1.0 + 1e-6:
        guider_id = gb.add("BasicGuider", {"model": [model_id, 0], "conditioning": [pos_id, 0]}, title="BasicGuider (CFG=1.0)")
    else:
        neg_id = gb.add("CLIPTextEncode", {"text": negative_prompt, "clip": [clip_id, 0]}, title="Negative Prompt") if (negative_prompt and clip_id is not None) else gb.add("ConditioningZeroOut", {"conditioning": [pos_id, 0]}, title="Negative ZeroOut")
        guider_id = gb.add("CFGGuider", {"model": [model_id, 0], "positive": [pos_id, 0], "negative": [neg_id, 0], "cfg": float(cfg)}, title="CFGGuider")
    sampler_id = gb.add("KSamplerSelect", {"sampler_name": str(sampler_name)}, title="KSamplerSelect")
    sigmas_id = gb.add("BasicScheduler", {"model": [model_id, 0], "scheduler": str(scheduler), "steps": int(steps), "denoise": 1.0}, title="BasicScheduler")
    sample_id = gb.add("SamplerCustomAdvanced", {"noise": [noise_id, 0], "guider": [guider_id, 0], "sampler": [sampler_id, 0], "sigmas": [sigmas_id, 0], "latent_image": latent_ref}, title="SamplerCustomAdvanced")
    vdec_id = gb.add("VAEDecode", {"samples": [sample_id, 0], "vae": [decode_video_vae_id, 0]}, title="Decode MiniMax-H3 Video")
    adec_id = gb.add("VAEDecodeAudio", {"samples": [sample_id, 0], "vae": [audio_vae_id, 0]}, title="Decode MiniMax-H3 Audio")
    create_id = gb.add("CreateVideo", {"images": [vdec_id, 0], "audio": [adec_id, 0], "fps": float(H3_FPS), "bit_depth": "auto", "color_space": "sRGB", "codec": "none"}, title="CreateVideo (24fps AV)")
    save_vid_id = gb.add("SaveVideo", {"video": [create_id, 0], "filename_prefix": str(filename_prefix), "format": "mp4", "format.codec": "h264", "format.codec.encoding": "re-encode", "format.codec.encoding.crf": float(video_crf)}, title="SaveVideo (MP4 H.264)")
    out = {"sampler": sample_id, "decode_video": vdec_id, "decode_audio": adec_id, "create_video": create_id, "save_video": save_vid_id}
    if save_audio_flac:
        out["save_audio"] = gb.add("SaveAudio", {"audio": [adec_id, 0], "filename_prefix": f"{filename_prefix}_audio"}, title="SaveAudio (32kHz FLAC)")
    return out
