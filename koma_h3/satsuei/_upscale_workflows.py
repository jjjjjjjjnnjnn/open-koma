"""Pure-stdlib SeedVR2 / Real-CUGAN ComfyUI workflow & poster prepend builders (Apache-2.0).

Zero heavy top-level imports; `koma_h3.runtime.h3_graph` is imported lazily inside functions
to avoid circular imports between `koma_h3.satsuei` and `koma_h3.runtime`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def build_seedvr2_upscale_workflow(
    manifest: dict[str, Any],
    video_filename: str,
    *,
    target_width: int = 3840,
    target_height: int = 2160,
    fps: float = 24.0,
    chunking_mode: str = "auto",
    frames_per_chunk: int | None = None,
    temporal_overlap: int = 1,
    steps: int = 1,
    cfg: float = 1.0,
    seed: int = 20261220,
    color_correction: str = "lab",
    tile_decode: bool = True,
    filename_prefix: str = "koma_h3/seedvr2_4k",
    video_crf: float = 16.0,
) -> dict[str, dict[str, Any]]:
    """Build ComfyUI SeedVR2 workflow (`chunking_mode='auto'` default; snaps manual `4n+1`)."""
    from koma_h3.runtime.h3_graph import resolve_manifest_loaders

    if color_correction not in ("lab", "wavelet", "adain", "none"):
        raise ValueError(f"Unsupported color_correction: {color_correction!r}")
    mode = str(chunking_mode or "auto").strip().lower()
    if mode not in ("auto", "manual"):
        raise ValueError(f"Unsupported chunking_mode: {chunking_mode!r}; expected auto|manual")
    chunk_inputs: dict[str, Any] = {"latent": ["7", 0], "temporal_overlap": max(0, int(temporal_overlap))}
    if frames_per_chunk is not None:
        fpc = max(1, int(frames_per_chunk))
        if fpc > 1 and (fpc - 1) % 4 != 0:
            fpc = ((fpc - 1) // 4) * 4 + 1
        chunk_inputs["chunking_mode"] = "manual"
        chunk_inputs["chunking_mode.frames_per_chunk"] = fpc
    elif mode == "manual":
        raise ValueError("chunking_mode='manual' requires explicit frames_per_chunk.")
    else:
        chunk_inputs["chunking_mode"] = "auto"

    loaders = resolve_manifest_loaders(manifest)
    dit_info, vae_info = loaders.get("seedvr2_dit"), loaders.get("seedvr2_vae")
    if not dit_info or not vae_info:
        raise KeyError("Manifest missing required 'seedvr2_dit' and/or 'seedvr2_vae' entries")
    dit_inputs: dict[str, Any] = {"unet_name": dit_info["filename"]}
    if dit_info["loader"] == "UNETLoader":
        dit_inputs["weight_dtype"] = dit_info.get("weight_dtype", "default")
    dec_node = (
        {
            "class_type": "VAEDecodeTiled",
            "inputs": {
                "samples": ["11", 0], "vae": ["2", 0],
                "tile_size": 512, "overlap": 64, "temporal_size": 8, "temporal_overlap": 4,
            },
        }
        if tile_decode
        else {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["2", 0]}}
    )
    return {
        "1": {"class_type": dit_info["loader"], "inputs": dit_inputs},
        "2": {"class_type": vae_info["loader"], "inputs": {"vae_name": vae_info["filename"]}},
        "3": {"class_type": "LoadVideo", "inputs": {"file": str(video_filename)}},
        "4": {"class_type": "GetVideoComponents", "inputs": {"video": ["3", 0]}},
        "5": {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["4", 0], "upscale_method": "lanczos",
                "width": int(target_width), "height": int(target_height), "crop": "center",
            },
        },
        "6": {"class_type": "SeedVR2Preprocess", "inputs": {"resized_images": ["5", 0]}},
        "7": {"class_type": "VAEEncode", "inputs": {"pixels": ["6", 0], "vae": ["2", 0]}},
        "8": {"class_type": "SeedVR2TemporalChunk", "inputs": chunk_inputs},
        "9": {"class_type": "SeedVR2Conditioning", "inputs": {"model": ["1", 0], "vae_conditioning": ["8", 0]}},
        "10": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0], "seed": int(seed), "steps": int(steps), "cfg": float(cfg),
                "sampler_name": "euler", "scheduler": "simple",
                "positive": ["9", 0], "negative": ["9", 1], "latent_image": ["8", 0], "denoise": 1.0,
            },
        },
        "11": {"class_type": "SeedVR2TemporalMerge", "inputs": {"latents": ["10", 0], "temporal_overlap": ["8", 1]}},
        "12": dec_node,
        "13": {
            "class_type": "SeedVR2PostProcessing",
            "inputs": {
                "images": ["12", 0], "original_resized_images": ["5", 0],
                "color_correction_method": color_correction,
            },
        },
        "14": {
            "class_type": "CreateVideo",
            "inputs": {
                "images": ["13", 0], "audio": ["4", 1], "fps": float(fps),
                "bit_depth": "auto", "color_space": "sRGB", "codec": "none",
            },
        },
        "15": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["14", 0], "filename_prefix": str(filename_prefix),
                "format": "mp4", "format.codec": "h264",
                "format.codec.encoding": "re-encode", "format.codec.encoding.crf": float(video_crf),
            },
        },
    }


def build_real_cugan_upscale_workflow(
    manifest: dict[str, Any],
    video_filename: str,
    *,
    target_width: int = 3840,
    target_height: int = 2160,
    passes: int = 2,
    fps: float = 24.0,
    filename_prefix: str = "koma_h3/cugan_4k",
    video_crf: float = 16.0,
) -> dict[str, dict[str, Any]]:
    """Build ComfyUI Real-CUGAN tiled 2x (1- or 2-pass) upscale workflow."""
    from koma_h3.runtime.h3_graph import resolve_manifest_loaders

    loaders = resolve_manifest_loaders(manifest)
    cugan_info = loaders.get("real_cugan_2x") or {
        "filename": "2xHFA2kReal-CUGAN.safetensors",
        "loader": "UpscaleModelLoader",
    }
    wf: dict[str, dict[str, Any]] = {
        "1": {"class_type": cugan_info["loader"], "inputs": {"model_name": cugan_info["filename"]}},
        "2": {"class_type": "LoadVideo", "inputs": {"file": str(video_filename)}},
        "3": {"class_type": "GetVideoComponents", "inputs": {"video": ["2", 0]}},
        "4": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["1", 0], "image": ["3", 0]}},
    }
    img_ref, nid = ["4", 0], 5
    for _ in range(max(0, int(passes) - 1)):
        wf[str(nid)] = {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["1", 0], "image": img_ref}}
        img_ref, nid = [str(nid), 0], nid + 1
    wf[str(nid)] = {
        "class_type": "ImageScale",
        "inputs": {
            "image": img_ref, "upscale_method": "lanczos",
            "width": int(target_width), "height": int(target_height), "crop": "center",
        },
    }
    wf[str(nid + 1)] = {
        "class_type": "CreateVideo",
        "inputs": {
            "images": [str(nid), 0], "audio": ["3", 1], "fps": float(fps),
            "bit_depth": "auto", "color_space": "sRGB", "codec": "none",
        },
    }
    wf[str(nid + 2)] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": [str(nid + 1), 0], "filename_prefix": str(filename_prefix),
            "format": "mp4", "format.codec": "h264",
            "format.codec.encoding": "re-encode", "format.codec.encoding.crf": float(video_crf),
        },
    }
    return wf


def _escape_concat_path(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "'\\''")


def build_lossless_poster_prepend_plan(
    poster_image: str | Path,
    main_video_mp4: str | Path,
    output_mp4: str | Path,
    *,
    duration_s: float = 0.5,
    width: int = 1920,
    height: int = 1080,
    fps: float = 24.0,
    pix_fmt: str = "yuv420p",
    video_profile: str = "high",
    video_level: str = "4.1",
    crf: int = 18,
    timescale: int = 24000,
    x264_params: str = "",
    ffmpeg_exe: str | Path = "ffmpeg",
    audio_sample_rate: int = 32000,
    audio_channels: int = 2,
    work_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build lossless frame-0 poster prepend ffmpeg argv plans with matching avcC parameters."""
    dur, fps_f, w, h = float(duration_s), float(fps), int(width), int(height)
    if not (math.isfinite(dur) and dur > 0.0 and math.isfinite(fps_f) and fps_f > 0.0):
        raise ValueError("duration_s and fps must be finite and > 0")
    if w < 2 or h < 2 or (w % 2) != 0 or (h % 2) != 0:
        raise ValueError(f"width/height must be positive even integers, got {(w, h)}")
    if isinstance(crf, bool) or not isinstance(crf, int) or not (0 <= crf <= 51):
        raise ValueError(f"crf must be int in [0, 51], got {crf!r}")
    if isinstance(timescale, bool) or not isinstance(timescale, int) or timescale < 1:
        raise ValueError(f"timescale must be int >= 1, got {timescale!r}")
    poster_p, main_p, out_p = Path(poster_image), Path(main_video_mp4), Path(output_mp4)
    work_p = Path(work_dir) if work_dir is not None else out_p.parent
    poster_clip, concat_list = work_p / "poster_frame0_aligned.mp4", work_p / "poster_prepend_concat.txt"
    poster_frames = max(1, int(round(dur * fps_f)))
    ch_layout = "mono" if int(audio_channels) == 1 else "stereo"
    vf = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1,format={pix_fmt}"
    poster_cmd = [
        str(ffmpeg_exe), "-y", "-loop", "1", "-framerate", f"{fps_f:.6f}", "-i", str(poster_p),
        "-f", "lavfi", "-i", f"anullsrc=channel_layout={ch_layout}:sample_rate={int(audio_sample_rate)}",
        "-vf", vf, "-frames:v", str(poster_frames), "-c:v", "libx264", "-profile:v", str(video_profile),
        "-level:v", str(video_level), "-pix_fmt", str(pix_fmt), "-crf", str(crf), "-r", f"{fps_f:.6f}",
        "-video_track_timescale", str(timescale),
    ]
    if x264_params.strip():
        poster_cmd.extend(["-x264-params", x264_params.strip()])
    poster_cmd.extend([
        "-c:a", "aac", "-b:a", "192k", "-ar", str(int(audio_sample_rate)),
        "-ac", str(int(audio_channels)), "-shortest", "-movflags", "+faststart", str(poster_clip),
    ])
    concat_content = f"file '{_escape_concat_path(poster_clip)}'\nfile '{_escape_concat_path(main_p)}'\n"
    concat_cmd = [
        str(ffmpeg_exe), "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c:v", "copy", "-c:a", "copy", "-movflags", "+faststart", str(out_p),
    ]
    plan = {
        "schema_version": "1.0", "main_film_reencoded": False, "poster_frames": poster_frames,
        "poster_duration_s": round(poster_frames / fps_f, 6), "poster_clip_path": str(poster_clip),
        "concat_list_path": str(concat_list), "concat_list_content": concat_content, "output_mp4": str(out_p),
        "avcc_alignment": {
            "width": w, "height": h, "fps": round(fps_f, 6), "sar": "1:1",
            "pix_fmt": str(pix_fmt), "profile": str(video_profile), "level": str(video_level),
            "timescale": int(timescale), "audio_sample_rate": int(audio_sample_rate), "audio_channels": int(audio_channels),
        },
        "poster_encode_cmd": poster_cmd, "concat_cmd": concat_cmd,
    }
    json.dumps(plan, allow_nan=False)
    return plan


__all__ = [
    "build_lossless_poster_prepend_plan",
    "build_real_cugan_upscale_workflow",
    "build_seedvr2_upscale_workflow",
]
