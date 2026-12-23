"""MiniMax-H3 ComfyUI v0.37.0 prompt compiler & modular workflow JSON builders.

Pure stdlib implementation (zero top-level torch import) aligned verbatim with:
- ComfyUI/comfy_extras/nodes_minimax_h3.py
- ComfyUI/comfy/ldm/minimax/model.py
- ComfyUI/comfy/text_encoders/minimax.py
- ComfyUI/comfy_extras/nodes_video.py
- ComfyUI/comfy_extras/nodes_audio.py
- ComfyUI/comfy_api/latest/_io.py (Autogrow & DynamicCombo dotted API keys)
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

_SOUNDSCAPE_SPEECH_PATTERNS = (
    r"\b(?:close-mic\s+)?dry\s+(?:mandarin\s+|chinese\s+|japanese\s+|english\s+)?(?:speech|voice|vocals?)\b",
    r"\b(?:spoken\s+)?(?:dialogue|speech|voiceover|voice-over|narration|monologue|mandarin\s+voice|mandarin\s+speech|human\s+voice|vocals?)\b",
    r"\bclear(?:ly)?\s+above\s+the\s+rain\s+bed\b",
    r"(?:人声|对白|台词|旁白|干声|说话声|念白)",
)
_SOUNDSCAPE_SPEECH_RE = re.compile("|".join(_SOUNDSCAPE_SPEECH_PATTERNS), re.IGNORECASE)


def find_soundscape_speech_terms(text: str) -> list[str]:
    """Return any speech/dialogue/dry-voice terms found inside overall_soundscape."""
    return [m.group(0) for m in _SOUNDSCAPE_SPEECH_RE.finditer(str(text or ""))]


def sanitize_soundscape_no_speech(text: str) -> str:
    """Strip speech/dialogue/dry-voice terms from overall_soundscape (Comfy-Org rule)."""
    cleaned = _SOUNDSCAPE_SPEECH_RE.sub("", str(text or ""))
    # Collapse dangling conjunctions/punctuation produced by removal
    cleaned = re.sub(r"\s*[,;，；、]+\s*(?:and|与|和)?\s*(?=[.,;。；]|$)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\band\s*(?=[.,;]|$)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*[,;，；]{2,}", ", ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;，；、")
    return cleaned or "Subtle natural room tone and environmental ambience."

H3_FPS = 24
H3_AUDIO_LATENT_FPS = 40
H3_CANVAS_MULTIPLE = 32
H3_BASE_SHORT_EDGE = 768
H3_MAX_PIXELS = 768 * 1344
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0

MINIMAX_EXTRA_TOKENS = (
    "<d>",
    "</d>",
    "<|cutoff|>",
    "<|lyrics_start|>",
    "<|lyrics_end|>",
    "<|caption_start|>",
    "<|caption_end|>",
)

REF2VA_SECTIONS = (
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
)


def align_h3_frames(n: int) -> int:
    """Snap frame count UP to MiniMax-H3's 17k+5 grid at 24 fps (minimum 5)."""
    count = max(5, int(n))
    while count % 17 != 5:
        count += 1
    return count


def video_latent_t(frame_count: int) -> int:
    """Return video latent temporal length matching nodes_minimax_h3.video_latent_t."""
    fc = int(frame_count)
    if fc <= 5:
        return 2
    return ((fc - 5) // 17) * 5 + 2


def h3_temporal_shape(length: int) -> dict[str, int | float]:
    """Return snapped frame count, video/audio latent lengths, and clip duration."""
    frame_count = align_h3_frames(length)
    duration_s = frame_count / float(H3_FPS)
    return {
        "frame_count": frame_count,
        "video_latent_t": video_latent_t(frame_count),
        "audio_latent_t": round(duration_s * H3_AUDIO_LATENT_FPS),
        "duration_s": round(duration_s, 6),
    }


def align_h3_canvas(width: int, height: int, *, max_pixels: int = H3_MAX_PIXELS) -> tuple[int, int]:
    """Round canvas dimensions to multiples of 32 and clamp area to max_pixels."""
    w = max(H3_CANVAS_MULTIPLE, int(width))
    h = max(H3_CANVAS_MULTIPLE, int(height))
    if w * h > max_pixels:
        scale = math.sqrt(max_pixels / float(w * h))
        w = max(H3_CANVAS_MULTIPLE, int(round((w * scale) / H3_CANVAS_MULTIPLE)) * H3_CANVAS_MULTIPLE)
        h = max(H3_CANVAS_MULTIPLE, int(round((h * scale) / H3_CANVAS_MULTIPLE)) * H3_CANVAS_MULTIPLE)
    else:
        w = max(H3_CANVAS_MULTIPLE, int(round(w / H3_CANVAS_MULTIPLE)) * H3_CANVAS_MULTIPLE)
        h = max(H3_CANVAS_MULTIPLE, int(round(h / H3_CANVAS_MULTIPLE)) * H3_CANVAS_MULTIPLE)
    while w * h > max_pixels and max(w, h) > H3_CANVAS_MULTIPLE:
        if w >= h:
            w -= H3_CANVAS_MULTIPLE
        else:
            h -= H3_CANVAS_MULTIPLE
    return w, h


def _clean_line(text: str) -> str:
    return " ".join(str(text or "").strip().split())


def format_dialogue_utterance(
    speaker_label: str,
    text: str,
    *,
    tone: str = "",
    cutoff: bool = False,
) -> str:
    """Wrap spoken dialogue with MiniMax-H3 native <d>...</d> and optional <|cutoff|>."""
    cleaned = _clean_line(text)
    if not cleaned:
        return ""
    if not cleaned.startswith("<d>"):
        inner = f"<d>{cleaned}</d>"
    else:
        inner = cleaned
    if cutoff and "<|cutoff|>" not in inner:
        inner = inner + "<|cutoff|>"
    prefix = f"{_clean_line(speaker_label)} ({_clean_line(tone)}) speaks: " if tone else f"{_clean_line(speaker_label)} speaks: "
    return prefix + inner


def compile_h3_ref2va_prompt(
    *,
    subject_definitions: list[str] | str,
    summary: str,
    retention_analysis: list[str] | str,
    detailed_description: list[str] | str,
    overall_soundscape: str,
    non_diegetic_music: str = "None; pure diegetic ambience and dialogue.",
    dialogue_lines: list[dict[str, Any]] | None = None,
    use_cutoff_marker: bool = True,
    enforce_no_speech_in_soundscape: bool = True,
) -> str:
    """Compile the official 6-section MiniMax-H3 Ref2VA prompt protocol.

    Guarantees all 6 named sections appear in canonical order, wraps structured
    `dialogue_lines` in `<d>...</d>` (plus `<|cutoff|>` when requested), and
    optionally strips speech/dry-voice terms from `overall_soundscape` per
    Comfy-Org's separation rule.
    """
    def _join_block(value: list[str] | str) -> str:
        if isinstance(value, str):
            return value.strip()
        lines = [_clean_line(item) for item in value if _clean_line(item)]
        return "\n".join(lines)

    subj_text = _join_block(subject_definitions)
    sum_text = _clean_line(summary)
    ret_text = _join_block(retention_analysis)
    det_text = _join_block(detailed_description)

    rendered_dialogues: list[str] = []
    for entry in dialogue_lines or []:
        speaker = str(entry.get("speaker") or "Speaker")
        line = str(entry.get("text") or "")
        tone = str(entry.get("tone") or "")
        cutoff = bool(entry.get("cutoff", False))
        t_start = entry.get("t_start_s")
        t_end = entry.get("t_end_s")
        utt = format_dialogue_utterance(speaker, line, tone=tone, cutoff=cutoff)
        if not utt:
            continue
        if t_start is not None and t_end is not None:
            utt = f"[{float(t_start):.2f}s-{float(t_end):.2f}s] {utt}"
        rendered_dialogues.append(utt)

    if rendered_dialogues:
        det_text = (det_text + "\n" + "\n".join(rendered_dialogues)).strip()

    if use_cutoff_marker and "<d>" in det_text and "<|cutoff|>" not in det_text:
        det_text = det_text.rstrip() + "<|cutoff|>"

    sound_raw = _clean_line(overall_soundscape) or "Subtle natural room tone and environmental ambience."
    sound_text = sanitize_soundscape_no_speech(sound_raw) if enforce_no_speech_in_soundscape else sound_raw
    music_text = _clean_line(non_diegetic_music) or "None; pure diegetic ambience."

    sections = (
        ("subject_definitions", subj_text),
        ("summary", sum_text),
        ("retention_analysis", ret_text),
        ("detailed_description", det_text),
        ("overall_soundscape", sound_text),
        ("non_diegetic_music", music_text),
    )
    return "\n\n".join(f"{name}:\n{body}" for name, body in sections)


def _extract_entry(manifest: dict[str, Any], *candidate_keys: str) -> dict[str, Any] | None:
    containers: list[dict[str, Any]] = []
    for container_key in ("models", "roles", "files", "components"):
        sub = manifest.get(container_key)
        if isinstance(sub, dict):
            containers.append(sub)
        elif isinstance(sub, list):
            mapped: dict[str, Any] = {}
            for item in sub:
                if isinstance(item, dict):
                    role = str(item.get("role") or item.get("name") or item.get("id") or "").strip().lower()
                    if role:
                        mapped[role] = item
            if mapped:
                containers.append(mapped)
    containers.append(manifest)

    for container in containers:
        for key in candidate_keys:
            if key in container and isinstance(container[key], dict):
                return container[key]
            # case-insensitive fallback
            key_l = key.lower()
            for k, v in container.items():
                if str(k).lower() == key_l and isinstance(v, dict):
                    return v
    return None


def _entry_filename(entry: dict[str, Any]) -> str:
    for field in ("comfy_name", "filename", "name", "rel_path", "path"):
        val = entry.get(field)
        if isinstance(val, str) and val.strip():
            # ComfyUI loaders resolve relative to their category dir (e.g. diffusion_models/)
            norm = val.strip().replace("\\", "/")
            for prefix in (
                "models/diffusion_models/",
                "models/text_encoders/",
                "models/vae/",
                "models/loras/",
                "models/model_patches/",
                "diffusion_models/",
                "text_encoders/",
                "vae/",
                "loras/",
                "model_patches/",
            ):
                if norm.startswith(prefix):
                    norm = norm[len(prefix):]
                    break
            return norm
    return ""


TRUE_PEAK_LIMIT_DBFS = -1.0
TRUE_PEAK_LIMIT_LINEAR = 0.89125


def format_grouped_bytes(num_bytes: int) -> dict[str, Any]:
    """Return audit-safe byte metadata (no raw 11-digit phone-like integer literals)."""
    sz = max(0, int(num_bytes))
    return {
        "size_bytes_grouped": f"{sz:_}",
        "size_mib": round(sz / (1024.0 * 1024.0), 2),
        "size_gib": round(sz / (1024.0 * 1024.0 * 1024.0), 4),
    }


def build_audio_limiter_ffmpeg_filter(
    limit_dbfs: float = TRUE_PEAK_LIMIT_DBFS,
    *,
    attack_ms: float = 5.0,
    release_ms: float = 50.0,
) -> str:
    """Return FFmpeg alimiter filter string enforcing a true-peak ceiling without auto-makeup."""
    lin = min(0.999, max(0.01, 10.0 ** (float(limit_dbfs) / 20.0)))
    return f"alimiter=limit={lin:.5f}:level=false:attack={float(attack_ms):.1f}:release={float(release_ms):.1f}"


def measure_wav_peaks(wav_path: str | Any) -> dict[str, Any]:
    """Measure WAV peak/RMS dBFS and clip ratio using stdlib wave + numpy."""
    import wave
    from pathlib import Path
    import numpy as np

    p = Path(wav_path)
    with wave.open(str(p), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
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
    rms_dbfs = round(20.0 * math.log10(max(1e-7, rms)), 3)
    peak_dbfs = round(20.0 * math.log10(max(1e-7, peak)), 3)
    return {
        "ok": True,
        "sample_rate": sr,
        "channels": ch,
        "num_frames": nframes,
        "duration_s": round(nframes / float(sr), 3),
        "rms_dbfs": rms_dbfs,
        "peak_dbfs": peak_dbfs,
        "clip_ratio": round(clip_ratio, 6),
        "passes_true_peak": bool(peak_dbfs <= -0.5 and clip_ratio == 0.0),
        "is_near_silent": bool(rms_dbfs < -60.0),
    }


def apply_true_peak_limiter(
    input_audio: str | Any,
    output_wav: str | Any,
    *,
    limit_dbfs: float = TRUE_PEAK_LIMIT_DBFS,
    sample_rate: int = 32000,
    channels: int = 2,
    attack_ms: float = 5.0,
    release_ms: float = 50.0,
) -> dict[str, Any]:
    """Extract/process audio to PCM WAV with `-1.0 dBFS` true-peak limiter and verify."""
    import subprocess
    from pathlib import Path
    from koma_h3._compat.io_utils import find_ffmpeg

    src = Path(input_audio)
    dst = Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    afilter = build_audio_limiter_ffmpeg_filter(limit_dbfs, attack_ms=attack_ms, release_ms=release_ms)
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        return {"ok": False, "reason": "ffmpeg_not_found"}

    cmd = [
        str(ffmpeg),
        "-y",
        "-i",
        str(src),
        "-vn",
        "-af",
        afilter,
        "-ac",
        str(int(channels)),
        "-ar",
        str(int(sample_rate)),
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not dst.is_file() or dst.stat().st_size <= 44:
        return {"ok": False, "reason": f"ffmpeg_limiter_rc_{res.returncode}", "stderr_tail": res.stderr[-400:]}
    stats = measure_wav_peaks(dst)
    stats["limiter_filter"] = afilter
    stats["limit_dbfs"] = float(limit_dbfs)
    return stats


def _entry_loader(entry: dict[str, Any], default_loader: str) -> str:
    for field in ("loader", "loader_node", "node_class", "comfy_loader"):
        val = entry.get(field)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return default_loader


def select_turbo_lora_for_steps(
    loaders: dict[str, Any],
    steps: int,
    *,
    use_turbo: bool = True,
) -> dict[str, Any] | None:
    """Auto-select Turbo LoRA matching sampling steps (4->4step, 8->8step, 12->base)."""
    s = int(steps)
    if not use_turbo or s >= 12:
        return None
    if s <= 4:
        return loaders.get("turbo_lora_4step") or loaders.get("turbo_lora")
    if s <= 10:
        return loaders.get("turbo_lora_8step") or loaders.get("turbo_lora")
    return None


def resolve_manifest_loaders(
    manifest: dict[str, Any],
    *,
    prefer_dynamic_vram_dit: bool = True,
    dit_loader_override: str | None = None,
) -> dict[str, Any]:
    """Resolve MiniMax-H3 filenames and ComfyUI loader node classes from manifest dict.

    Supports flexible manifest shapes (`models`, `roles`, `components`, `files`
    dict or role-tagged list, or top-level role dicts) with zero hardcoded user paths.
    """
    if not isinstance(manifest, dict):
        raise TypeError("manifest must be a dict")

    dit = _extract_entry(manifest, "dit", "ref2va_dit", "diffusion_model", "unet", "transformer")
    if dit is None:
        raise KeyError("Manifest missing required DiT entry ('dit' / 'diffusion_model' / 'unet')")

    clip = _extract_entry(manifest, "text_encoder", "clip", "qwen3vl", "encoder")
    if clip is None:
        raise KeyError("Manifest missing required text encoder entry ('text_encoder' / 'clip')")

    video_vae = _extract_entry(manifest, "video_vae", "vae_video", "vae")
    if video_vae is None:
        raise KeyError("Manifest missing required video VAE entry ('video_vae' / 'vae')")

    audio_vae = _extract_entry(manifest, "audio_vae", "vae_audio")
    if audio_vae is None:
        raise KeyError("Manifest missing required audio VAE entry ('audio_vae')")

    turbo_lora = _extract_entry(manifest, "turbo_lora", "lora_turbo", "lora")
    turbo_4 = _extract_entry(manifest, "turbo_lora_4step")
    turbo_8 = _extract_entry(manifest, "turbo_lora_8step")
    taehv = _extract_entry(manifest, "taehv", "taeh3", "draft_vae", "preview_vae")
    fun_control = _extract_entry(manifest, "fun_controlnet", "controlnet", "model_patch")
    seedvr2_dit = _extract_entry(manifest, "seedvr2_dit")
    seedvr2_vae = _extract_entry(manifest, "seedvr2_vae")
    real_cugan = _extract_entry(manifest, "real_cugan_2x", "real_cugan")

    dit_name = _entry_filename(dit)
    clip_name = _entry_filename(clip)
    vvae_name = _entry_filename(video_vae)
    avae_name = _entry_filename(audio_vae)
    if not (dit_name and clip_name and vvae_name and avae_name):
        raise ValueError("Manifest entries for dit, text_encoder, video_vae, and audio_vae must include a filename")

    default_dit_loader = (
        ("UnetLoaderGGUFDynamicVRAM" if prefer_dynamic_vram_dit else "UnetLoaderGGUF")
        if dit_name.lower().endswith(".gguf")
        else "UNETLoader"
    )
    resolved_dit_loader = _entry_loader(dit, default_dit_loader)
    if prefer_dynamic_vram_dit and resolved_dit_loader == "UnetLoaderGGUF" and dit_name.lower().endswith(".gguf"):
        resolved_dit_loader = "UnetLoaderGGUFDynamicVRAM"
    if dit_loader_override:
        resolved_dit_loader = str(dit_loader_override).strip()

    default_clip_loader = "CLIPLoaderGGUF" if clip_name.lower().endswith(".gguf") else "CLIPLoader"
    default_vvae_loader = "VAELoaderGGUF" if vvae_name.lower().endswith(".gguf") else "VAELoader"
    default_avae_loader = "VAELoaderGGUF" if avae_name.lower().endswith(".gguf") else "VAELoader"

    resolved: dict[str, Any] = {
        "dit": {
            "filename": dit_name,
            "loader": resolved_dit_loader,
            "weight_dtype": str(dit.get("weight_dtype") or "default"),
            "sha256": str(dit.get("sha256") or ""),
        },
        "text_encoder": {
            "filename": clip_name,
            "loader": _entry_loader(clip, default_clip_loader),
            "clip_type": str(clip.get("clip_type") or "minimax"),
            "device": str(clip.get("device") or "default"),
            "sha256": str(clip.get("sha256") or ""),
        },
        "video_vae": {
            "filename": vvae_name,
            "loader": _entry_loader(video_vae, default_vvae_loader),
            "sha256": str(video_vae.get("sha256") or ""),
        },
        "audio_vae": {
            "filename": avae_name,
            "loader": _entry_loader(audio_vae, default_avae_loader),
            "sha256": str(audio_vae.get("sha256") or ""),
        },
        "turbo_lora": None,
        "turbo_lora_4step": None,
        "turbo_lora_8step": None,
        "taehv": None,
        "fun_controlnet": None,
        "seedvr2_dit": None,
        "seedvr2_vae": None,
        "real_cugan_2x": None,
    }

    def _pack_lora(entry: dict[str, Any] | None) -> dict[str, Any] | None:
        if entry is None or not _entry_filename(entry):
            return None
        return {
            "filename": _entry_filename(entry),
            "loader": _entry_loader(entry, "LoraLoaderModelOnly"),
            "default_strength": float(entry.get("strength", entry.get("default_strength", 1.0))),
            "sha256": str(entry.get("sha256") or ""),
        }

    resolved["turbo_lora"] = _pack_lora(turbo_lora)
    resolved["turbo_lora_4step"] = _pack_lora(turbo_4)
    resolved["turbo_lora_8step"] = _pack_lora(turbo_8)

    if taehv is not None and _entry_filename(taehv):
        tae_name = _entry_filename(taehv)
        resolved["taehv"] = {
            "filename": tae_name,
            "loader": _entry_loader(taehv, "VAELoaderGGUF" if tae_name.lower().endswith(".gguf") else "VAELoader"),
            "subdir": str(taehv.get("subdir") or "vae_approx"),
            "sha256": str(taehv.get("sha256") or ""),
        }
    if fun_control is not None and _entry_filename(fun_control):
        resolved["fun_controlnet"] = {
            "filename": _entry_filename(fun_control),
            "loader": _entry_loader(fun_control, "ModelPatchLoader"),
            "sha256": str(fun_control.get("sha256") or ""),
        }
    if seedvr2_dit is not None and _entry_filename(seedvr2_dit):
        fn = _entry_filename(seedvr2_dit)
        resolved["seedvr2_dit"] = {
            "filename": fn,
            "loader": _entry_loader(seedvr2_dit, "UnetLoaderGGUF" if fn.lower().endswith(".gguf") else "UNETLoader"),
            "weight_dtype": str(seedvr2_dit.get("weight_dtype") or "default"),
            "subdir": str(seedvr2_dit.get("subdir") or "diffusion_models"),
            "sha256": str(seedvr2_dit.get("sha256") or ""),
        }
    if seedvr2_vae is not None and _entry_filename(seedvr2_vae):
        fn = _entry_filename(seedvr2_vae)
        resolved["seedvr2_vae"] = {
            "filename": fn,
            "loader": _entry_loader(seedvr2_vae, "VAELoader"),
            "subdir": str(seedvr2_vae.get("subdir") or "vae"),
            "sha256": str(seedvr2_vae.get("sha256") or ""),
        }
    if real_cugan is not None and _entry_filename(real_cugan):
        fn = _entry_filename(real_cugan)
        resolved["real_cugan_2x"] = {
            "filename": fn,
            "loader": _entry_loader(real_cugan, "UpscaleModelLoader"),
            "subdir": str(real_cugan.get("subdir") or "upscale_models"),
            "sha256": str(real_cugan.get("sha256") or ""),
        }
    return resolved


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
    gb: _GraphBuilder,
    loaders: dict[str, Any],
    *,
    use_turbo: bool,
    turbo_strength: float,
    shift_video: float,
    shift_audio: float,
    use_taehv_draft: bool,
    steps: int = 4,
    apg_config: dict[str, Any] | None = None,
    pag_config: dict[str, Any] | None = None,
    cfg: float = 1.0,
) -> dict[str, str]:
    dit = loaders["dit"]
    dit_inputs: dict[str, Any] = {"unet_name": dit["filename"]}
    if dit["loader"] == "UNETLoader":
        dit_inputs["weight_dtype"] = dit["weight_dtype"]
    elif dit["loader"] == "UnetLoaderGGUFAdvanced":
        dit_inputs["dequant_dtype"] = "default"
        dit_inputs["patch_dtype"] = "default"
        dit_inputs["patch_on_device"] = False
    model_id = gb.add(dit["loader"], dit_inputs, title="Load MiniMax-H3 DiT")

    tl = select_turbo_lora_for_steps(loaders, steps, use_turbo=use_turbo)
    if tl is not None:
        strength = float(tl["default_strength"] if turbo_strength is None else turbo_strength)
        model_id = gb.add(
            tl["loader"],
            {
                "model": [model_id, 0],
                "lora_name": tl["filename"],
                "strength_model": strength,
            },
            title="Apply MiniMax-H3 Turbo LoRA",
        )

    model_id = gb.add(
        "MiniMaxH3SigmaShift",
        {
            "model": [model_id, 0],
            "shift_video": float(shift_video),
            "shift_audio": float(shift_audio),
        },
        title="ModelSamplingMiniMaxH3",
    )

    # Guard: APG / PAG only take effect with CFG > 1.0
    if cfg > 1.0 and apg_config and apg_config.get("enabled", True):
        model_id = gb.add(
            "APG",
            {
                "model": [model_id, 0],
                "eta": float(apg_config.get("eta", 1.0)),
                "norm_threshold": float(apg_config.get("norm_threshold", 5.0)),
                "momentum": float(apg_config.get("momentum", 0.0)),
            },
            title="APG",
        )
    if cfg > 1.0 and pag_config and pag_config.get("enabled", True):
        model_id = gb.add(
            "PerturbedAttentionGuidance",
            {
                "model": [model_id, 0],
                "scale": float(pag_config.get("scale", 2.0)),
            },
            title="PAG",
        )

    te = loaders["text_encoder"]
    te_inputs: dict[str, Any] = {
        "clip_name": te["filename"],
        "type": te["clip_type"],
    }
    if te["loader"] == "CLIPLoader" and te.get("device") in ("default", "cpu"):
        te_inputs["device"] = te["device"]
    clip_id = gb.add(te["loader"], te_inputs, title="Load Qwen3-VL-32B H3 Encoder")

    vvae = loaders["video_vae"]
    vvae_id = gb.add(vvae["loader"], {"vae_name": vvae["filename"]}, title="Load MiniMax-H3 Video VAE")

    decode_vvae_id = vvae_id
    if use_taehv_draft and loaders.get("taehv") is not None:
        tae = loaders["taehv"]
        decode_vvae_id = gb.add(tae["loader"], {"vae_name": tae["filename"]}, title="Load TAEHV 24ch Draft VAE")

    avae = loaders["audio_vae"]
    avae_id = gb.add(avae["loader"], {"vae_name": avae["filename"]}, title="Load MiniMax-H3 Audio VAE")

    return {
        "model": model_id,
        "clip": clip_id,
        "video_vae": vvae_id,
        "decode_video_vae": decode_vvae_id,
        "audio_vae": avae_id,
    }


def _add_guides_chain(
    gb: _GraphBuilder,
    pos_id: str,
    latent_id: str,
    video_vae_id: str,
    audio_vae_id: str,
    add_guides: list[dict[str, Any]] | None,
) -> str:
    cur_pos = pos_id
    for idx, guide in enumerate(add_guides or []):
        g_inputs: dict[str, Any] = {
            "positive": [cur_pos, 0],
            "latent": [latent_id, 1],
            "frame_idx": int(guide.get("frame_idx", 0)),
        }
        if guide.get("latent_ref_slot") is not None:
            g_inputs["latent"] = [latent_id, int(guide["latent_ref_slot"])]
        if guide.get("image"):
            img_node = gb.add("LoadImage", {"image": str(guide["image"])}, title=f"Guide Image {idx + 1}")
            g_inputs["vae"] = [video_vae_id, 0]
            g_inputs["image"] = [img_node, 0]
        if guide.get("audio"):
            aud_node = gb.add("LoadAudio", {"audio": str(guide["audio"])}, title=f"Guide Audio {idx + 1}")
            g_inputs["audio_vae"] = [audio_vae_id, 0]
            g_inputs["audio"] = [aud_node, 0]
        cur_pos = gb.add("MiniMaxH3AddGuide", g_inputs, title=f"MiniMaxH3AddGuide {idx + 1}")
    return cur_pos


def _add_sampling_and_save(
    gb: _GraphBuilder,
    *,
    model_id: str,
    pos_id: str,
    latent_ref: list[Any],
    decode_video_vae_id: str,
    audio_vae_id: str,
    seed: int,
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    filename_prefix: str,
    negative_prompt: str = "",
    clip_id: str | None = None,
    save_audio_flac: bool = True,
    video_crf: float = 18.0,
) -> dict[str, str]:
    noise_id = gb.add("RandomNoise", {"noise_seed": int(seed)}, title="RandomNoise")
    if float(cfg) <= 1.0 + 1e-6:
        guider_id = gb.add(
            "BasicGuider",
            {
                "model": [model_id, 0],
                "conditioning": [pos_id, 0],
            },
            title="BasicGuider (CFG=1.0)",
        )
    else:
        if negative_prompt and clip_id is not None:
            neg_id = gb.add(
                "CLIPTextEncode",
                {"text": negative_prompt, "clip": [clip_id, 0]},
                title="Negative Prompt",
            )
        else:
            neg_id = gb.add("ConditioningZeroOut", {"conditioning": [pos_id, 0]}, title="Negative ZeroOut")
        guider_id = gb.add(
            "CFGGuider",
            {
                "model": [model_id, 0],
                "positive": [pos_id, 0],
                "negative": [neg_id, 0],
                "cfg": float(cfg),
            },
            title="CFGGuider",
        )

    sampler_id = gb.add("KSamplerSelect", {"sampler_name": str(sampler_name)}, title="KSamplerSelect")
    sigmas_id = gb.add(
        "BasicScheduler",
        {
            "model": [model_id, 0],
            "scheduler": str(scheduler),
            "steps": int(steps),
            "denoise": 1.0,
        },
        title="BasicScheduler",
    )
    sample_id = gb.add(
        "SamplerCustomAdvanced",
        {
            "noise": [noise_id, 0],
            "guider": [guider_id, 0],
            "sampler": [sampler_id, 0],
            "sigmas": [sigmas_id, 0],
            "latent_image": latent_ref,
        },
        title="SamplerCustomAdvanced",
    )

    vdec_id = gb.add(
        "VAEDecode",
        {"samples": [sample_id, 0], "vae": [decode_video_vae_id, 0]},
        title="Decode MiniMax-H3 Video",
    )
    adec_id = gb.add(
        "VAEDecodeAudio",
        {"samples": [sample_id, 0], "vae": [audio_vae_id, 0]},
        title="Decode MiniMax-H3 Audio",
    )
    create_id = gb.add(
        "CreateVideo",
        {
            "images": [vdec_id, 0],
            "audio": [adec_id, 0],
            "fps": float(H3_FPS),
            "bit_depth": "auto",
            "color_space": "sRGB",
            "codec": "none",
        },
        title="CreateVideo (24fps AV)",
    )
    save_vid_id = gb.add(
        "SaveVideo",
        {
            "video": [create_id, 0],
            "filename_prefix": str(filename_prefix),
            "format": "mp4",
            "format.codec": "h264",
            "format.codec.encoding": "re-encode",
            "format.codec.encoding.crf": float(video_crf),
        },
        title="SaveVideo (MP4 H.264)",
    )
    out = {
        "sampler": sample_id,
        "decode_video": vdec_id,
        "decode_audio": adec_id,
        "create_video": create_id,
        "save_video": save_vid_id,
    }
    if save_audio_flac:
        save_aud_id = gb.add(
            "SaveAudio",
            {
                "audio": [adec_id, 0],
                "filename_prefix": f"{filename_prefix}_audio",
            },
            title="SaveAudio (32kHz FLAC)",
        )
        out["save_audio"] = save_aud_id
    return out


def build_ref2va_workflow(
    manifest: dict[str, Any],
    prompt: str,
    *,
    width: int = 832,
    height: int = 480,
    length: int = 124,
    steps: int = 8,
    seed: int = 42,
    cfg: float = 1.0,
    shift_video: float = 12.0,
    shift_audio: float = 3.0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    ref_images: list[str] | None = None,
    ref_videos: list[str] | None = None,
    ref_video_audios: list[str] | None = None,
    ref_audios: list[str] | None = None,
    ref_image_size: str = "match",
    use_turbo: bool = True,
    turbo_strength: float = 1.0,
    use_taehv_draft: bool = False,
    prefer_dynamic_vram_dit: bool = True,
    dit_loader_override: str | None = None,
    filename_prefix: str = "koma_h3/ref2va",
    save_audio_flac: bool = True,
    negative_prompt: str = "",
    add_guides: list[dict[str, Any]] | None = None,
    apg_config: dict[str, Any] | None = None,
    pag_config: dict[str, Any] | None = None,
    video_crf: float = 18.0,
) -> dict[str, dict[str, Any]]:
    """Build a ComfyUI v0.37.0 MiniMaxH3ReferenceToVideo API workflow dict."""
    if ref_image_size not in ("match", "max"):
        raise ValueError(f"ref_image_size must be 'match' or 'max', got {ref_image_size!r}")
    w, h = align_h3_canvas(width, height)
    frames = align_h3_frames(length)
    loaders = resolve_manifest_loaders(
        manifest,
        prefer_dynamic_vram_dit=prefer_dynamic_vram_dit,
        dit_loader_override=dit_loader_override,
    )
    gb = _GraphBuilder()
    ids = _add_model_loaders(
        gb,
        loaders,
        use_turbo=use_turbo,
        turbo_strength=turbo_strength,
        shift_video=shift_video,
        shift_audio=shift_audio,
        use_taehv_draft=use_taehv_draft,
        steps=int(steps),
        apg_config=apg_config,
        pag_config=pag_config,
        cfg=cfg,
    )

    ref_inputs: dict[str, Any] = {
        "clip": [ids["clip"], 0],
        "vae": [ids["video_vae"], 0],
        "audio_vae": [ids["audio_vae"], 0],
        "prompt": str(prompt),
        "width": w,
        "height": h,
        "length": frames,
        "ref_image_size": ref_image_size,
    }
    for i, img_name in enumerate((ref_images or [])[:9]):
        lid = gb.add("LoadImage", {"image": str(img_name)}, title=f"Ref Image {i + 1}")
        ref_inputs[f"ref_images.ref_image_{i}"] = [lid, 0]
    for i, vid_name in enumerate((ref_videos or [])[:3]):
        lid = gb.add("LoadVideo", {"file": str(vid_name)}, title=f"Ref Video {i + 1}")
        comp_id = gb.add("GetVideoComponents", {"video": [lid, 0]}, title=f"Ref Video Components {i + 1}")
        ref_inputs[f"ref_videos.ref_video_{i}"] = [comp_id, 0]
    for i, vaud_name in enumerate((ref_video_audios or [])[:3]):
        lid = gb.add("LoadAudio", {"audio": str(vaud_name)}, title=f"Ref Video Audio {i + 1}")
        ref_inputs[f"ref_video_audios.ref_video_audio_{i}"] = [lid, 0]
    for i, aud_name in enumerate((ref_audios or [])[:3]):
        lid = gb.add("LoadAudio", {"audio": str(aud_name)}, title=f"Ref Audio {i + 1}")
        ref_inputs[f"ref_audios.ref_audio_{i}"] = [lid, 0]

    cond_id = gb.add("MiniMaxH3ReferenceToVideo", ref_inputs, title="MiniMaxH3ReferenceToVideo")
    pos_id = _add_guides_chain(gb, cond_id, cond_id, ids["video_vae"], ids["audio_vae"], add_guides)

    _add_sampling_and_save(
        gb,
        model_id=ids["model"],
        pos_id=pos_id,
        latent_ref=[cond_id, 1],
        decode_video_vae_id=ids["decode_video_vae"],
        audio_vae_id=ids["audio_vae"],
        seed=seed,
        steps=steps,
        cfg=cfg,
        sampler_name=sampler_name,
        scheduler=scheduler,
        filename_prefix=filename_prefix,
        negative_prompt=negative_prompt,
        clip_id=ids["clip"],
        save_audio_flac=save_audio_flac,
        video_crf=video_crf,
    )
    return gb.nodes


def build_ref2va_with_frame0_guide_workflow(
    manifest: dict[str, Any],
    prompt: str,
    *,
    frame0_image: str,
    frame0_audio: str | None = None,
    width: int = 832,
    height: int = 480,
    length: int = 124,
    steps: int = 12,
    seed: int = 42,
    cfg: float = 1.0,
    shift_video: float = 12.0,
    shift_audio: float = 3.0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    ref_images: list[str] | None = None,
    ref_audios: list[str] | None = None,
    ref_image_size: str = "match",
    use_turbo: bool | None = None,
    turbo_strength: float = 1.0,
    prefer_dynamic_vram_dit: bool = True,
    dit_loader_override: str | None = None,
    extra_guides: list[dict[str, Any]] | None = None,
    filename_prefix: str = "koma_h3/ref2va_f0",
    save_audio_flac: bool = True,
    negative_prompt: str = "",
    video_crf: float = 18.0,
) -> dict[str, dict[str, Any]]:
    """Build Ref2VA workflow anchored with Frame-0 MiniMaxH3AddGuide lighting/pose lock."""
    if not str(frame0_image or "").strip():
        raise ValueError("build_ref2va_with_frame0_guide_workflow requires frame0_image")
    guides: list[dict[str, Any]] = [{"frame_idx": 0, "image": str(frame0_image)}]
    if frame0_audio:
        guides[0]["audio"] = str(frame0_audio)
    guides.extend(extra_guides or [])
    auto_turbo = (int(steps) < 12) if use_turbo is None else bool(use_turbo)
    return build_ref2va_workflow(
        manifest,
        prompt,
        width=width,
        height=height,
        length=length,
        steps=steps,
        seed=seed,
        cfg=cfg,
        shift_video=shift_video,
        shift_audio=shift_audio,
        sampler_name=sampler_name,
        scheduler=scheduler,
        ref_images=ref_images,
        ref_audios=ref_audios,
        ref_image_size=ref_image_size,
        use_turbo=auto_turbo,
        turbo_strength=turbo_strength,
        prefer_dynamic_vram_dit=prefer_dynamic_vram_dit,
        dit_loader_override=dit_loader_override,
        filename_prefix=filename_prefix,
        save_audio_flac=save_audio_flac,
        negative_prompt=negative_prompt,
        add_guides=guides,
        video_crf=video_crf,
    )


def build_fl2va_workflow(
    manifest: dict[str, Any],
    prompt: str,
    *,
    first_frame: str | None = None,
    last_frame: str | None = None,
    width: int = 832,
    height: int = 480,
    length: int = 124,
    steps: int = 8,
    seed: int = 42,
    cfg: float = 1.0,
    shift_video: float = 12.0,
    shift_audio: float = 3.0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    use_turbo: bool = True,
    turbo_strength: float = 1.0,
    use_taehv_draft: bool = False,
    filename_prefix: str = "koma_h3/fl2va",
    save_audio_flac: bool = True,
    negative_prompt: str = "",
    video_crf: float = 18.0,
) -> dict[str, dict[str, Any]]:
    """Build a ComfyUI v0.37.0 MiniMaxH3ImageToVideo (t2va/fl2va) workflow dict."""
    w, h = align_h3_canvas(width, height)
    frames = align_h3_frames(length)
    loaders = resolve_manifest_loaders(manifest)
    gb = _GraphBuilder()
    ids = _add_model_loaders(
        gb,
        loaders,
        use_turbo=use_turbo,
        turbo_strength=turbo_strength,
        shift_video=shift_video,
        shift_audio=shift_audio,
        use_taehv_draft=use_taehv_draft,
        steps=int(steps),
        cfg=cfg,
    )
    i2v_inputs: dict[str, Any] = {
        "clip": [ids["clip"], 0],
        "vae": [ids["video_vae"], 0],
        "prompt": str(prompt),
        "width": w,
        "height": h,
        "length": frames,
    }
    if first_frame:
        ff_id = gb.add("LoadImage", {"image": str(first_frame)}, title="First Frame")
        i2v_inputs["first_frame"] = [ff_id, 0]
    if last_frame:
        lf_id = gb.add("LoadImage", {"image": str(last_frame)}, title="Last Frame")
        i2v_inputs["last_frame"] = [lf_id, 0]

    cond_id = gb.add("MiniMaxH3ImageToVideo", i2v_inputs, title="MiniMaxH3ImageToVideo")
    _add_sampling_and_save(
        gb,
        model_id=ids["model"],
        pos_id=cond_id,
        latent_ref=[cond_id, 1],
        decode_video_vae_id=ids["decode_video_vae"],
        audio_vae_id=ids["audio_vae"],
        seed=seed,
        steps=steps,
        cfg=cfg,
        sampler_name=sampler_name,
        scheduler=scheduler,
        filename_prefix=filename_prefix,
        negative_prompt=negative_prompt,
        clip_id=ids["clip"],
        save_audio_flac=save_audio_flac,
        video_crf=video_crf,
    )
    return gb.nodes


def build_add_guide_bridge_workflow(
    manifest: dict[str, Any],
    prompt: str,
    *,
    guide_image: str | None = None,
    guide_audio: str | None = None,
    guide_frame_idx: int = 0,
    ref_images: list[str] | None = None,
    ref_audios: list[str] | None = None,
    extra_guides: list[dict[str, Any]] | None = None,
    width: int = 832,
    height: int = 480,
    length: int = 124,
    steps: int = 8,
    seed: int = 42,
    cfg: float = 1.0,
    shift_video: float = 12.0,
    shift_audio: float = 3.0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    use_turbo: bool = True,
    turbo_strength: float = 1.0,
    use_taehv_draft: bool = False,
    filename_prefix: str = "koma_h3/bridge",
    save_audio_flac: bool = True,
    video_crf: float = 18.0,
) -> dict[str, dict[str, Any]]:
    """Build a tail-frame/tail-audio MiniMaxH3AddGuide continuation workflow dict."""
    if not guide_image and not guide_audio and not extra_guides:
        raise ValueError("build_add_guide_bridge_workflow requires guide_image, guide_audio, or extra_guides")
    guides: list[dict[str, Any]] = []
    if guide_image or guide_audio:
        guides.append({
            "frame_idx": int(guide_frame_idx),
            "image": guide_image,
            "audio": guide_audio,
        })
    guides.extend(extra_guides or [])

    if ref_images or ref_audios:
        return build_ref2va_workflow(
            manifest,
            prompt,
            width=width,
            height=height,
            length=length,
            steps=steps,
            seed=seed,
            cfg=cfg,
            shift_video=shift_video,
            shift_audio=shift_audio,
            sampler_name=sampler_name,
            scheduler=scheduler,
            ref_images=ref_images,
            ref_audios=ref_audios,
            use_turbo=use_turbo,
            turbo_strength=turbo_strength,
            use_taehv_draft=use_taehv_draft,
            filename_prefix=filename_prefix,
            save_audio_flac=save_audio_flac,
            add_guides=guides,
            video_crf=video_crf,
        )

    w, h = align_h3_canvas(width, height)
    frames = align_h3_frames(length)
    loaders = resolve_manifest_loaders(manifest)
    gb = _GraphBuilder()
    ids = _add_model_loaders(
        gb,
        loaders,
        use_turbo=use_turbo,
        turbo_strength=turbo_strength,
        shift_video=shift_video,
        shift_audio=shift_audio,
        use_taehv_draft=use_taehv_draft,
        steps=int(steps),
        cfg=cfg,
    )
    cond_id = gb.add(
        "MiniMaxH3ImageToVideo",
        {
            "clip": [ids["clip"], 0],
            "vae": [ids["video_vae"], 0],
            "prompt": str(prompt),
            "width": w,
            "height": h,
            "length": frames,
        },
        title="Base Conditioning (Bridge)",
    )
    pos_id = _add_guides_chain(gb, cond_id, cond_id, ids["video_vae"], ids["audio_vae"], guides)
    _add_sampling_and_save(
        gb,
        model_id=ids["model"],
        pos_id=pos_id,
        latent_ref=[cond_id, 1],
        decode_video_vae_id=ids["decode_video_vae"],
        audio_vae_id=ids["audio_vae"],
        seed=seed,
        steps=steps,
        cfg=cfg,
        sampler_name=sampler_name,
        scheduler=scheduler,
        filename_prefix=filename_prefix,
        clip_id=ids["clip"],
        save_audio_flac=save_audio_flac,
        video_crf=video_crf,
    )
    return gb.nodes


def build_fun_controlnet_inpaint_workflow(
    manifest: dict[str, Any],
    prompt: str,
    *,
    control_patch_name: str | None = None,
    control_video: str | None = None,
    source_video: str | None = None,
    mask_image: str | None = None,
    strength: float = 1.0,
    start_percent: float = 0.0,
    end_percent: float = 1.0,
    ref_images: list[str] | None = None,
    width: int = 832,
    height: int = 480,
    length: int = 124,
    steps: int = 8,
    seed: int = 42,
    cfg: float = 1.0,
    shift_video: float = 12.0,
    shift_audio: float = 3.0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    use_turbo: bool = True,
    turbo_strength: float = 1.0,
    use_taehv_draft: bool = False,
    filename_prefix: str = "koma_h3/inpaint",
    save_audio_flac: bool = True,
    video_crf: float = 18.0,
) -> dict[str, dict[str, Any]]:
    """Build a MiniMaxH3FunControlNetApply surgical inpaint/control workflow dict."""
    if not control_video and not mask_image:
        raise ValueError("build_fun_controlnet_inpaint_workflow requires control_video or mask_image")

    w, h = align_h3_canvas(width, height)
    frames = align_h3_frames(length)
    loaders = resolve_manifest_loaders(manifest)
    patch_entry = loaders.get("fun_controlnet")
    patch_file = str(control_patch_name or (patch_entry["filename"] if patch_entry else ""))
    if not patch_file:
        raise ValueError("Missing Fun ControlNet patch filename (pass control_patch_name or manifest['fun_controlnet'])")
    patch_loader = str(patch_entry["loader"]) if patch_entry else "ModelPatchLoader"

    gb = _GraphBuilder()
    ids = _add_model_loaders(
        gb,
        loaders,
        use_turbo=use_turbo,
        turbo_strength=turbo_strength,
        shift_video=shift_video,
        shift_audio=shift_audio,
        use_taehv_draft=use_taehv_draft,
        steps=int(steps),
        cfg=cfg,
    )
    mp_id = gb.add(patch_loader, {"name": patch_file}, title="Load MiniMax-H3 Fun ControlNet")

    apply_inputs: dict[str, Any] = {
        "model": [ids["model"], 0],
        "model_patch": [mp_id, 0],
        "vae": [ids["video_vae"], 0],
        "strength": float(strength),
        "start_percent": float(start_percent),
        "end_percent": float(end_percent),
    }
    if control_video:
        cv_id = gb.add("LoadVideo", {"file": str(control_video)}, title="Control Video")
        cv_comp = gb.add("GetVideoComponents", {"video": [cv_id, 0]}, title="Control Video Components")
        apply_inputs["control_video"] = [cv_comp, 0]
    if source_video:
        sv_id = gb.add("LoadVideo", {"file": str(source_video)}, title="Source Video")
        sv_comp = gb.add("GetVideoComponents", {"video": [sv_id, 0]}, title="Source Video Components")
        apply_inputs["source_video"] = [sv_comp, 0]
    if mask_image:
        mk_id = gb.add("LoadImageMask", {"image": str(mask_image), "channel": "red"}, title="Inpaint Mask")
        apply_inputs["mask"] = [mk_id, 0]

    patched_model_id = gb.add("MiniMaxH3FunControlNetApply", apply_inputs, title="MiniMaxH3FunControlNetApply")

    if ref_images:
        ref_inputs: dict[str, Any] = {
            "clip": [ids["clip"], 0],
            "vae": [ids["video_vae"], 0],
            "audio_vae": [ids["audio_vae"], 0],
            "prompt": str(prompt),
            "width": w,
            "height": h,
            "length": frames,
            "ref_image_size": "match",
        }
        for i, img_name in enumerate(ref_images[:9]):
            lid = gb.add("LoadImage", {"image": str(img_name)}, title=f"Ref Image {i + 1}")
            ref_inputs[f"ref_images.ref_image_{i}"] = [lid, 0]
        cond_id = gb.add("MiniMaxH3ReferenceToVideo", ref_inputs, title="Ref2VA Conditioning")
    else:
        cond_id = gb.add(
            "MiniMaxH3ImageToVideo",
            {
                "clip": [ids["clip"], 0],
                "vae": [ids["video_vae"], 0],
                "prompt": str(prompt),
                "width": w,
                "height": h,
                "length": frames,
            },
            title="ImageToVideo Conditioning",
        )

    _add_sampling_and_save(
        gb,
        model_id=patched_model_id,
        pos_id=cond_id,
        latent_ref=[cond_id, 1],
        decode_video_vae_id=ids["decode_video_vae"],
        audio_vae_id=ids["audio_vae"],
        seed=seed,
        steps=steps,
        cfg=cfg,
        sampler_name=sampler_name,
        scheduler=scheduler,
        filename_prefix=filename_prefix,
        clip_id=ids["clip"],
        save_audio_flac=save_audio_flac,
        video_crf=video_crf,
    )
    return gb.nodes


def validate_workflow_json(workflow: dict[str, Any]) -> list[str]:
    """Validate graph topology, links, and strict RFC-8259 serializability offline."""
    errors: list[str] = []
    if not isinstance(workflow, dict) or not workflow:
        return ["Workflow must be a non-empty dict"]

    try:
        json.dumps(workflow, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        errors.append(f"Workflow is not strict RFC-8259 JSON: {exc}")

    for nid, node in workflow.items():
        if not isinstance(node, dict):
            errors.append(f"Node {nid!r} must be a dict")
            continue
        cls = node.get("class_type")
        inputs = node.get("inputs")
        if not isinstance(cls, str) or not cls.strip():
            errors.append(f"Node {nid!r} missing valid class_type")
        if not isinstance(inputs, dict):
            errors.append(f"Node {nid!r} missing inputs dict")
            continue
        for key, value in inputs.items():
            if isinstance(value, list):
                if len(value) != 2 or not isinstance(value[0], str) or not isinstance(value[1], int) or value[1] < 0:
                    errors.append(f"Node {nid}.{key} has malformed link {value!r}")
                elif value[0] not in workflow:
                    errors.append(f"Node {nid}.{key} references missing node {value[0]!r}")
    return errors


from dataclasses import dataclass as _dataclass


@_dataclass(frozen=True)
class LatentUpscaleRefineSpec:
    """Clean-room two-stage latent-space upscale + partial-noise refine spec (no VAE round-trip)."""

    base_width: int = 832
    base_height: int = 480
    scale_factor: float = 1.5
    base_steps: int = 8
    refine_steps: int = 4
    refine_sigma: float = 0.35
    alignment_multiple: int = 16
    use_step_cache: bool = True
    use_low_rank_mod_cache: bool = True
    intermediate_vae_roundtrip: bool = False

    def __post_init__(self) -> None:
        for name in ("base_width", "base_height", "base_steps", "refine_steps", "alignment_multiple"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be an int >= 1, got {val!r}")
        if not (math.isfinite(float(self.scale_factor)) and 1.0 < float(self.scale_factor) <= 2.5):
            raise ValueError(f"scale_factor must lie in (1.0, 2.5], got {self.scale_factor!r}")
        if not (math.isfinite(float(self.refine_sigma)) and 0.0 < float(self.refine_sigma) < 1.0):
            raise ValueError(f"refine_sigma must lie in (0.0, 1.0), got {self.refine_sigma!r}")
        if self.intermediate_vae_roundtrip:
            raise ValueError("intermediate_vae_roundtrip must be False for pure latent-space upscale")

    @property
    def target_width(self) -> int:
        m = self.alignment_multiple
        return max(m, int(round((self.base_width * self.scale_factor) / m)) * m)

    @property
    def target_height(self) -> int:
        m = self.alignment_multiple
        return max(m, int(round((self.base_height * self.scale_factor) / m)) * m)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "base_width": self.base_width,
            "base_height": self.base_height,
            "target_width": self.target_width,
            "target_height": self.target_height,
            "scale_factor": round(float(self.scale_factor), 4),
            "base_steps": self.base_steps,
            "refine_steps": self.refine_steps,
            "refine_sigma": round(float(self.refine_sigma), 4),
            "alignment_multiple": self.alignment_multiple,
            "use_step_cache": bool(self.use_step_cache),
            "use_low_rank_mod_cache": bool(self.use_low_rank_mod_cache),
            "intermediate_vae_roundtrip": False,
        }
        json.dumps(payload, allow_nan=False)
        return payload


def plan_latent_upscale_refine_schedule(spec: LatentUpscaleRefineSpec) -> dict[str, Any]:
    """Build Stage A base denoise -> latent spatial upsample -> partial re-noise Stage B refine plan."""
    if not isinstance(spec, LatentUpscaleRefineSpec):
        raise TypeError("spec must be a LatentUpscaleRefineSpec")
    n_ref = spec.refine_steps
    sigma_start = float(spec.refine_sigma)
    refine_sigmas = [round(sigma_start * (1.0 - float(i) / float(n_ref)), 6) for i in range(n_ref)] + [0.0]
    base_sigmas = [round(1.0 - float(i) / float(spec.base_steps), 6) for i in range(spec.base_steps)] + [0.0]
    base_pixels = spec.base_width * spec.base_height
    target_pixels = spec.target_width * spec.target_height
    naive_cost = float(target_pixels) * float(spec.base_steps + n_ref)
    staged_cost = float(base_pixels) * float(spec.base_steps) + float(target_pixels) * float(n_ref)
    plan = {
        "schema_version": "1.0",
        "spec": spec.to_dict(),
        "stage_a_base": {
            "resolution": [spec.base_width, spec.base_height],
            "steps": spec.base_steps,
            "sigmas": base_sigmas,
            "step_cache_enabled": bool(spec.use_step_cache),
            "low_rank_mod_cache_enabled": bool(spec.use_low_rank_mod_cache),
        },
        "latent_bridge": {
            "mode": "latent_spatial_interpolate",
            "scale_factor": round(float(spec.scale_factor), 4),
            "intermediate_vae_roundtrip": False,
            "memory_saved_vs_vae_roundtrip": True,
        },
        "stage_b_refine": {
            "resolution": [spec.target_width, spec.target_height],
            "partial_renoise_sigma": round(sigma_start, 4),
            "steps": n_ref,
            "sigmas": refine_sigmas,
        },
        "estimated_compute_ratio_vs_full_target": round(staged_cost / naive_cost, 4) if naive_cost > 0 else 1.0,
    }
    json.dumps(plan, allow_nan=False)
    return plan


def plan_reference_token_pruning(
    ref_token_count: int,
    *,
    prune_ratio: float = 0.75,
    base_video_tokens: int = 4096,
    attention_heads: int = 24,
) -> dict[str, Any]:
    """CodecOPSD-inspired static-reference token pruning budget preserving reference resolution."""
    if isinstance(ref_token_count, bool) or not isinstance(ref_token_count, int) or ref_token_count < 0:
        raise ValueError(f"ref_token_count must be an int >= 0, got {ref_token_count!r}")
    if isinstance(base_video_tokens, bool) or not isinstance(base_video_tokens, int) or base_video_tokens < 1:
        raise ValueError(f"base_video_tokens must be an int >= 1, got {base_video_tokens!r}")
    if isinstance(attention_heads, bool) or not isinstance(attention_heads, int) or attention_heads < 1:
        raise ValueError(f"attention_heads must be an int >= 1, got {attention_heads!r}")
    pr = float(prune_ratio)
    if not (math.isfinite(pr) and 0.0 <= pr <= 0.90):
        raise ValueError(f"prune_ratio must lie in [0.0, 0.90], got {prune_ratio!r}")

    pruned_ref = int(round(ref_token_count * pr))
    kept_ref = max(0, ref_token_count - pruned_ref)
    baseline_kv = base_video_tokens + ref_token_count
    pruned_kv = base_video_tokens + kept_ref
    # Video-query cross/self attention FLOPs scale linearly with KV length; full seq^2 also reported.
    base_attn_ops = float(base_video_tokens * baseline_kv)
    pruned_attn_ops = float(base_video_tokens * pruned_kv)
    full_base_ops = float(baseline_kv * baseline_kv)
    full_pruned_ops = float(pruned_kv * pruned_kv)
    plan = {
        "schema_version": "1.0",
        "ref_token_count": ref_token_count,
        "prune_ratio": round(pr, 4),
        "in_recommended_band": 0.70 <= pr <= 0.80,
        "reference_resolution_preserved": True,
        "kept_ref_tokens": kept_ref,
        "pruned_ref_tokens": pruned_ref,
        "base_video_tokens": base_video_tokens,
        "attention_heads": attention_heads,
        "baseline_kv_tokens": baseline_kv,
        "pruned_kv_tokens": pruned_kv,
        "estimated_video_attn_flops_ratio": round(pruned_attn_ops / base_attn_ops, 4),
        "estimated_video_attn_speedup": round(base_attn_ops / pruned_attn_ops, 4),
        "estimated_full_self_attn_flops_ratio": round(full_pruned_ops / full_base_ops, 4),
        "estimated_full_self_attn_speedup": round(full_base_ops / full_pruned_ops, 4),
    }
    json.dumps(plan, allow_nan=False)
    return plan
