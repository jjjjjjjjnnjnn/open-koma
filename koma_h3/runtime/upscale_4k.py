"""Dual-tier 4K (`3840x2160`) video upscaling & Satsuei polish for MiniMax-H3.

Zero top-level torch import. Supports:
- `4K-Ultra` (`seedvr2`): ComfyUI graph builder aligned with `comfy_extras/nodes_seedvr.py`
  (`SeedVR2Preprocess`, `SeedVR2Conditioning`, `SeedVR2TemporalChunk`,
  `SeedVR2TemporalMerge`, `SeedVR2PostProcessing`).
- `4K-Fast` (`real_cugan`): streaming chunked 2-pass `2xHFA2kReal-CUGAN.safetensors`
  (keeps peak host RAM low even at `3840x2160`, avoiding 12-21 GB full-clip tensors).
- Satsuei 4K polish: subtle Tokako highlight bloom, edge-gated lineart sharpening,
  chroma denoising, subtle organic grain, and `-1.0 dBFS` audio limiter remux.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any

from koma_h3.runtime.h3_graph import (
    TRUE_PEAK_LIMIT_DBFS,
    build_audio_limiter_ffmpeg_filter,
    resolve_manifest_loaders,
)

RESOLUTION_TIERS: dict[str, tuple[int, int]] = {
    "480p": (832, 480),
    "720p": (1280, 720),
    "768p": (1344, 768),
    "1080p": (1920, 1080),
    "4k": (3840, 2160),
}


def resolve_target_resolution(tier_or_pair: str | tuple[int, int]) -> tuple[int, int]:
    """Resolve named tier (`480p|720p|768p|1080p|4k`) or explicit `(width, height)`."""
    if isinstance(tier_or_pair, tuple) and len(tier_or_pair) == 2:
        w, h = int(tier_or_pair[0]), int(tier_or_pair[1])
        return max(32, w - (w % 2)), max(32, h - (h % 2))
    key = str(tier_or_pair).strip().lower()
    if key in RESOLUTION_TIERS:
        return RESOLUTION_TIERS[key]
    raise ValueError(f"Unknown resolution tier {tier_or_pair!r}; expected one of {tuple(RESOLUTION_TIERS)}")


def build_seedvr2_upscale_workflow(
    manifest: dict[str, Any],
    video_filename: str,
    *,
    target_width: int = 3840,
    target_height: int = 2160,
    fps: float = 24.0,
    frames_per_chunk: int = 5,
    temporal_overlap: int = 1,
    steps: int = 1,
    cfg: float = 1.0,
    seed: int = 20261220,
    color_correction: str = "lab",
    tile_decode: bool = True,
    filename_prefix: str = "koma_h3/seedvr2_4k",
    video_crf: float = 16.0,
) -> dict[str, dict[str, Any]]:
    """Build ComfyUI v0.37.0 native SeedVR2 video upscale API workflow dict.

    Matches `comfy_extras/nodes_seedvr.py` verbatim (`SeedVR2Preprocess`,
    `SeedVR2TemporalChunk` `4n+1` frames_per_chunk, `SeedVR2Conditioning`,
    `SeedVR2TemporalMerge`, `SeedVR2PostProcessing`).
    """
    if color_correction not in ("lab", "wavelet", "adain", "none"):
        raise ValueError(f"Unsupported color_correction: {color_correction!r}")
    fpc = max(1, int(frames_per_chunk))
    if fpc > 1 and (fpc - 1) % 4 != 0:
        fpc = ((fpc - 1) // 4) * 4 + 1

    loaders = resolve_manifest_loaders(manifest)
    dit_info = loaders.get("seedvr2_dit")
    vae_info = loaders.get("seedvr2_vae")
    if not dit_info or not vae_info:
        raise KeyError("Manifest missing required 'seedvr2_dit' and/or 'seedvr2_vae' entries")

    dit_inputs: dict[str, Any] = {"unet_name": dit_info["filename"]}
    if dit_info["loader"] == "UNETLoader":
        dit_inputs["weight_dtype"] = dit_info.get("weight_dtype", "default")

    wf: dict[str, dict[str, Any]] = {
        "1": {"class_type": dit_info["loader"], "inputs": dit_inputs},
        "2": {"class_type": vae_info["loader"], "inputs": {"vae_name": vae_info["filename"]}},
        "3": {"class_type": "LoadVideo", "inputs": {"file": str(video_filename)}},
        "4": {"class_type": "GetVideoComponents", "inputs": {"video": ["3", 0]}},
        "5": {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["4", 0],
                "upscale_method": "lanczos",
                "width": int(target_width),
                "height": int(target_height),
                "crop": "center",
            },
        },
        "6": {"class_type": "SeedVR2Preprocess", "inputs": {"resized_images": ["5", 0]}},
        "7": {"class_type": "VAEEncode", "inputs": {"pixels": ["6", 0], "vae": ["2", 0]}},
        "8": {
            "class_type": "SeedVR2TemporalChunk",
            "inputs": {
                "latent": ["7", 0],
                "temporal_overlap": max(0, int(temporal_overlap)),
                "chunking_mode": "manual",
                "chunking_mode.frames_per_chunk": fpc,
            },
        },
        "9": {
            "class_type": "SeedVR2Conditioning",
            "inputs": {
                "model": ["1", 0],
                "vae_conditioning": ["8", 0],
            },
        },
        "10": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "seed": int(seed),
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["9", 0],
                "negative": ["9", 1],
                "latent_image": ["8", 0],
                "denoise": 1.0,
            },
        },
        "11": {
            "class_type": "SeedVR2TemporalMerge",
            "inputs": {
                "latents": ["10", 0],
                "temporal_overlap": ["8", 1],
            },
        },
        "12": (
            {
                "class_type": "VAEDecodeTiled",
                "inputs": {
                    "samples": ["11", 0],
                    "vae": ["2", 0],
                    "tile_size": 512,
                    "overlap": 64,
                    "temporal_size": 8,
                    "temporal_overlap": 4,
                },
            }
            if tile_decode
            else {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["11", 0], "vae": ["2", 0]},
            }
        ),
        "13": {
            "class_type": "SeedVR2PostProcessing",
            "inputs": {
                "images": ["12", 0],
                "original_resized_images": ["5", 0],
                "color_correction_method": color_correction,
            },
        },
        "14": {
            "class_type": "CreateVideo",
            "inputs": {
                "images": ["13", 0],
                "audio": ["4", 1],
                "fps": float(fps),
                "bit_depth": "auto",
                "color_space": "sRGB",
                "codec": "none",
            },
        },
        "15": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["14", 0],
                "filename_prefix": str(filename_prefix),
                "format": "mp4",
                "format.codec": "h264",
                "format.codec.encoding": "re-encode",
                "format.codec.encoding.crf": float(video_crf),
            },
        },
    }
    return wf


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
    """Build ComfyUI v0.37.0 Real-CUGAN tiled 2x (1- or 2-pass) upscale workflow."""
    loaders = resolve_manifest_loaders(manifest)
    cugan_info = loaders.get("real_cugan_2x") or {"filename": "2xHFA2kReal-CUGAN.safetensors", "loader": "UpscaleModelLoader"}
    wf: dict[str, dict[str, Any]] = {
        "1": {"class_type": cugan_info["loader"], "inputs": {"model_name": cugan_info["filename"]}},
        "2": {"class_type": "LoadVideo", "inputs": {"file": str(video_filename)}},
        "3": {"class_type": "GetVideoComponents", "inputs": {"video": ["2", 0]}},
        "4": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["1", 0], "image": ["3", 0]}},
    }
    img_ref = ["4", 0]
    nid = 5
    for _ in range(max(0, int(passes) - 1)):
        wf[str(nid)] = {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["1", 0], "image": img_ref}}
        img_ref = [str(nid), 0]
        nid += 1

    scale_id = str(nid)
    wf[scale_id] = {
        "class_type": "ImageScale",
        "inputs": {
            "image": img_ref,
            "upscale_method": "lanczos",
            "width": int(target_width),
            "height": int(target_height),
            "crop": "center",
        },
    }
    cv_id = str(nid + 1)
    wf[cv_id] = {
        "class_type": "CreateVideo",
        "inputs": {
            "images": [scale_id, 0],
            "audio": ["3", 1],
            "fps": float(fps),
            "bit_depth": "auto",
            "color_space": "sRGB",
            "codec": "none",
        },
    }
    sv_id = str(nid + 2)
    wf[sv_id] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": [cv_id, 0],
            "filename_prefix": str(filename_prefix),
            "format": "mp4",
            "format.codec": "h264",
            "format.codec.encoding": "re-encode",
            "format.codec.encoding.crf": float(video_crf),
        },
    }
    return wf


def apply_satsuei_4k_polish_frame(
    frame_rgb: Any,
    *,
    bloom_strength: float = 0.055,
    bloom_thresh: float = 0.80,
    sharpen_amount: float = 0.16,
    chroma_clean: bool = True,
    grain_std: float = 0.0035,
    seed: int = 0,
) -> Any:
    """Apply subtle anime Satsuei 4K finish: Tokako highlight bloom, edge-gated lineart, grain."""
    import cv2
    import numpy as np

    img = np.asarray(frame_rgb, dtype=np.float32)
    is_u8 = img.max() > 1.5
    x = img / 255.0 if is_u8 else img.copy()
    x = np.clip(x, 0.0, 1.0)

    # 1. Subtle chroma denoise preserving sharp luma lineart
    if chroma_clean:
        ycrcb = cv2.cvtColor((x * 255.0).astype(np.uint8), cv2.COLOR_RGB2YCrCb)
        ycrcb[..., 1] = cv2.GaussianBlur(ycrcb[..., 1], (0, 0), sigmaX=0.8)
        ycrcb[..., 2] = cv2.GaussianBlur(ycrcb[..., 2], (0, 0), sigmaX=0.8)
        x = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 255.0

    # 2. Tokako soft highlight bloom (calibrated near Watanare highlight_bloom_tokako=0.057)
    if bloom_strength > 0.0:
        luma = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
        mask = np.clip((luma - float(bloom_thresh)) / max(1e-4, 1.0 - float(bloom_thresh)), 0.0, 1.0)[..., None]
        bright = x * mask
        glow = cv2.GaussianBlur(bright, (0, 0), sigmaX=14.0)
        x = np.clip(x + float(bloom_strength) * glow, 0.0, 1.0)

    # 3. Edge-gated unsharp mask for crisp anime ink lines without ringing flat cel fills
    if sharpen_amount > 0.0:
        gray = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge = np.clip(np.sqrt(gx * gx + gy * gy) * 2.5, 0.0, 1.0)[..., None]
        blur = cv2.GaussianBlur(x, (0, 0), sigmaX=1.0)
        x = np.clip(x + (x - blur) * float(sharpen_amount) * edge, 0.0, 1.0)

    # 4. Ultra-subtle organic film grain preventing 8-bit sky/shadow banding
    if grain_std > 0.0:
        rng = np.random.default_rng(int(seed))
        noise = rng.normal(0.0, float(grain_std), size=x.shape[:2]).astype(np.float32)[..., None]
        x = np.clip(x + noise, 0.0, 1.0)

    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8) if is_u8 else x


def _cover_resize_rgb(frame_rgb: Any, target_w: int, target_h: int) -> Any:
    import cv2

    h, w = frame_rgb.shape[:2]
    if w == target_w and h == target_h:
        return frame_rgb
    scale = max(target_w / float(w), target_h / float(h))
    rw = max(target_w, int(round(w * scale)))
    rh = max(target_h, int(round(h * scale)))
    resized = cv2.resize(frame_rgb, (rw, rh), interpolation=cv2.INTER_LANCZOS4)
    x0 = (rw - target_w) // 2
    y0 = (rh - target_h) // 2
    return resized[y0:y0 + target_h, x0:x0 + target_w]


def blend_upscaled_with_lanczos(neural_rgb: Any, lanczos_rgb: Any, alpha: float = 0.0) -> Any:
    """Pure-NumPy anti-plastic detail blend between neural upscale and Lanczos reference.

    `alpha` is clamped to `[0.0, 0.5]`, returning `(1 - alpha) * neural + alpha * lanczos`.
    Preserves `uint8` or floating dtype semantics without requiring OpenCV or torch.
    """
    import numpy as np

    a_raw = float(alpha)
    if not math.isfinite(a_raw):
        raise ValueError(f"alpha must be finite, got {alpha!r}")
    a = max(0.0, min(0.5, a_raw))

    n_arr = np.asarray(neural_rgb)
    l_arr = np.asarray(lanczos_rgb)
    if n_arr.shape != l_arr.shape:
        raise ValueError(f"Shape mismatch: neural_rgb={n_arr.shape}, lanczos_rgb={l_arr.shape}")
    if a == 0.0:
        return n_arr.copy()

    is_u8 = n_arr.dtype == np.uint8
    nf = n_arr.astype(np.float32)
    lf = l_arr.astype(np.float32)
    blended = (1.0 - a) * nf + a * lf
    if is_u8:
        return np.clip(np.round(blended), 0, 255).astype(np.uint8)
    max_val = max(float(np.max(nf)) if nf.size else 0.0, float(np.max(lf)) if lf.size else 0.0)
    if max_val <= 1.5:
        return np.clip(blended, 0.0, 1.0).astype(np.float32)
    return np.clip(blended, 0.0, 255.0).astype(np.float32)


def _gray_thumb_64x36(rgb: Any) -> Any:
    import cv2
    import numpy as np

    small = cv2.resize(rgb, (64, 36), interpolation=cv2.INTER_AREA)
    gray = 0.2126 * small[..., 0] + 0.7152 * small[..., 1] + 0.0722 * small[..., 2]
    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


def _estimate_max_frame_offset(
    src_thumbs: list[Any],
    out_thumbs: list[Any],
    *,
    static_delta_thresh: float = 2.5,
    static_corr_margin: float = 0.05,
) -> int:
    import numpy as np

    n = min(len(src_thumbs), len(out_thumbs))
    if n == 0:
        return abs(len(out_thumbs) - len(src_thumbs))
    if n <= 64:
        indices = list(range(n))
    else:
        step = max(1, n // 24)
        indices = list(range(0, n, step))

    def _corr(a: Any, b: Any) -> float:
        af = a.astype(np.float32).ravel()
        bf = b.astype(np.float32).ravel()
        af = af - float(af.mean())
        bf = bf - float(bf.mean())
        denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
        if denom <= 1e-6:
            return 1.0 if float(np.mean(np.abs(af - bf))) < 1e-3 else 0.0
        return float(np.dot(af, bf) / denom)

    max_off = 0
    for i in indices:
        src_i_f = src_thumbs[i].astype(np.float32)
        base_c = _corr(src_thumbs[i], out_thumbs[i])
        best_c = base_c
        best_d = 0
        for d in (-3, -2, -1, 1, 2, 3):
            j = i + d
            if 0 <= j < len(src_thumbs):
                c = _corr(src_thumbs[j], out_thumbs[i])
                if c <= base_c + 1e-4:
                    continue
                pair_mad = float(np.mean(np.abs(src_i_f - src_thumbs[j].astype(np.float32))))
                if pair_mad < static_delta_thresh and c <= base_c + static_corr_margin:
                    continue
                if c > best_c + 1e-4:
                    best_c = c
                    best_d = d
        if base_c >= best_c - 1e-4:
            best_d = 0
        if abs(best_d) > max_off:
            max_off = abs(best_d)
    return int(max_off)


def upscale_video_real_cugan_streaming(
    input_mp4: str | Path,
    output_mp4: str | Path,
    *,
    model_path: str | Path | None = None,
    target_width: int = 3840,
    target_height: int = 2160,
    tile: int = 512,
    overlap: int = 32,
    passes: int = 2,
    satsuei_polish: bool = True,
    audio_limit_dbfs: float = TRUE_PEAK_LIMIT_DBFS,
    crf: int = 16,
    use_gpu: bool = True,
    lanczos_detail_blend: float = 0.0,
) -> dict[str, Any]:
    """Stream frame-by-frame tiled Real-CUGAN 2x (x2 -> 4K) directly into FFmpeg pipe.

    When `model_path` is supplied and `spandrel` + `torch` are available (e.g. run
    under ComfyUI portable Python), runs true neural `2xHFA2kReal-CUGAN` inference.
    Uses tiny streaming RAM (< 2 GB even at 3840x2160) instead of buffering all frames.
    """
    import time
    import cv2
    import numpy as np
    from koma_h3._compat.io_utils import find_ffmpeg

    blend_raw = float(lanczos_detail_blend)
    if not math.isfinite(blend_raw):
        raise ValueError(f"lanczos_detail_blend must be finite, got {lanczos_detail_blend!r}")
    blend_alpha = max(0.0, min(0.5, blend_raw))

    src = Path(input_mp4)
    dst = Path(output_mp4)
    if not src.is_file():
        raise FileNotFoundError(f"Input video not found: {src.name}")
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found")

    t0 = time.monotonic()
    neural_mode = "lanczos_fallback"
    upscale_fn = None

    if model_path is not None and Path(model_path).is_file() and use_gpu:
        import torch
        from spandrel import ModelLoader

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sd = None
        try:
            from safetensors.torch import load_file

            sd = load_file(str(model_path), device="cpu")
        except Exception:
            sd = torch.load(str(model_path), map_location="cpu", weights_only=True)
        desc = ModelLoader().load_from_state_dict(sd).eval().to(device)
        scale = int(getattr(desc, "scale", 2))
        neural_mode = f"spandrel_{type(desc.model).__name__}_x{scale}_p{passes}"

        def _tiled_run(rgb_u8: Any) -> Any:
            x = torch.from_numpy(rgb_u8).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
            with torch.inference_mode():
                for _ in range(max(1, int(passes))):
                    _, c, h, w = x.shape
                    if h * w <= tile * tile:
                        x = desc(x).clamp(0.0, 1.0)
                    else:
                        out = torch.zeros((1, c, h * scale, w * scale), device=device, dtype=torch.float32)
                        weight = torch.zeros((1, 1, h * scale, w * scale), device=device, dtype=torch.float32)
                        step = max(64, tile - overlap * 2)
                        for y in range(0, h, step):
                            y0 = max(0, min(y, max(0, h - tile)))
                            y1 = min(h, y0 + tile)
                            for xx in range(0, w, step):
                                x0 = max(0, min(xx, max(0, w - tile)))
                                x1 = min(w, x0 + tile)
                                patch = desc(x[:, :, y0:y1, x0:x1]).clamp(0.0, 1.0)
                                out[:, :, y0 * scale:y1 * scale, x0 * scale:x1 * scale] += patch
                                weight[:, :, y0 * scale:y1 * scale, x0 * scale:x1 * scale] += 1.0
                        x = out / weight.clamp(min=1.0)
                    # Cap intermediate before second pass to keep memory predictable
                    if x.shape[-2] > target_height * 2 or x.shape[-1] > target_width * 2:
                        break
            res_np = (x[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            return res_np

        upscale_fn = _tiled_run

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {src.name}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    dst.parent.mkdir(parents=True, exist_ok=True)
    afilter = build_audio_limiter_ffmpeg_filter(audio_limit_dbfs)
    cmd = [
        str(ffmpeg),
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{int(target_width)}x{int(target_height)}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        "-i",
        str(src),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(int(crf)),
        "-pix_fmt",
        "yuv420p",
        "-r",
        f"{fps:.6f}",
        "-af",
        afilter,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "32000",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    import tempfile

    count = 0
    inter_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    inter_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    src_thumbs: list[Any] = []
    with tempfile.TemporaryFile() as err_fh:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_fh)
        assert proc.stdin is not None
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                orig_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if len(src_thumbs) < 512:
                    src_thumbs.append(_gray_thumb_64x36(orig_rgb))
                rgb = orig_rgb
                if upscale_fn is not None:
                    rgb = upscale_fn(orig_rgb)
                inter_h, inter_w = int(rgb.shape[0]), int(rgb.shape[1])
                rgb = _cover_resize_rgb(rgb, int(target_width), int(target_height))
                if blend_alpha > 0.0 and upscale_fn is not None:
                    lanczos_rgb = _cover_resize_rgb(orig_rgb, int(target_width), int(target_height))
                    rgb = blend_upscaled_with_lanczos(rgb, lanczos_rgb, alpha=blend_alpha)
                if satsuei_polish:
                    rgb = apply_satsuei_4k_polish_frame(rgb, seed=count)
                proc.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
                count += 1
        except BrokenPipeError:
            pass
        finally:
            cap.release()
            try:
                proc.stdin.close()
            except OSError:
                pass
        rc = proc.wait()
        err_fh.seek(0)
        err = err_fh.read()
    if rc != 0 or not dst.is_file():
        raise RuntimeError(f"4K encode failed (rc={rc}): {err.decode('utf-8', 'replace')[-400:]}")

    # Post-upscale frame-alignment check (0 drop / 0 shift).
    out_cap = cv2.VideoCapture(str(dst))
    out_frame_count = 0
    out_thumbs: list[Any] = []
    if out_cap.isOpened():
        try:
            while True:
                ok_o, bgr_o = out_cap.read()
                if not ok_o:
                    break
                if len(out_thumbs) < 512:
                    out_thumbs.append(_gray_thumb_64x36(cv2.cvtColor(bgr_o, cv2.COLOR_BGR2RGB)))
                out_frame_count += 1
        finally:
            out_cap.release()
    frame_count_exact = out_frame_count == count
    max_frame_offset_detected = (
        _estimate_max_frame_offset(src_thumbs, out_thumbs)
        if src_thumbs and out_thumbs
        else abs(out_frame_count - count)
    )

    return {
        "mode": neural_mode,
        "output_mp4": dst.name,
        "frame_count": count,
        "decoded_output_frame_count": out_frame_count,
        "frame_count_exact": bool(frame_count_exact),
        "max_frame_offset_detected": int(max_frame_offset_detected),
        "lanczos_detail_blend": float(blend_alpha),
        "width": int(target_width),
        "height": int(target_height),
        "intermediate_canvas": [int(inter_w), int(inter_h)],
        "target_canvas": [int(target_width), int(target_height)],
        "fps": round(fps, 3),
        "satsuei_polish": bool(satsuei_polish),
        "audio_limit_dbfs": float(audio_limit_dbfs),
        "wall_s": round(time.monotonic() - t0, 3),
    }


def upscale_to_target(
    input_mp4: str | Path,
    output_mp4: str | Path,
    *,
    target_resolution: str | tuple[int, int] = "4k",
    upscaler: str = "auto",
    manifest: dict[str, Any] | None = None,
    manifest_path: str | Path | None = None,
    comfy_models_dir: str | Path | None = None,
    satsuei_polish: bool = True,
    audio_limit_dbfs: float = TRUE_PEAK_LIMIT_DBFS,
    use_gpu: bool = True,
) -> dict[str, Any]:
    """Unified upscale dispatcher matching `anytime_director.py` 1:1."""
    import json

    tw, th = resolve_target_resolution(target_resolution)
    loaded_manifest = manifest
    if loaded_manifest is None and manifest_path is not None:
        mp = Path(manifest_path)
        if mp.is_file():
            loaded_manifest = json.loads(mp.read_text(encoding="utf-8"))

    choice = str(upscaler or "auto").strip().lower()
    if choice == "auto":
        # Prefer SeedVR2 workflow when manifest declares compatible weights, else Real-CUGAN fast path
        has_seedvr2 = False
        if loaded_manifest:
            try:
                ld = resolve_manifest_loaders(loaded_manifest)
                has_seedvr2 = bool(ld.get("seedvr2_dit") and ld.get("seedvr2_vae"))
            except Exception:
                has_seedvr2 = False
        # When called from anytime_director without separate SeedVR2 execution loop, Real-CUGAN produces real MP4 directly
        choice = "real_cugan" if not has_seedvr2 else "seedvr2"

    if choice == "seedvr2":
        if not loaded_manifest:
            raise ValueError("upscaler='seedvr2' requires manifest or manifest_path")
        wf = build_seedvr2_upscale_workflow(loaded_manifest, Path(input_mp4).name, target_width=tw, target_height=th)
        return {
            "status": "workflow_built",
            "upscaler": "seedvr2",
            "target": {"width": tw, "height": th},
            "workflow": wf,
        }

    models_dir = Path(comfy_models_dir) if comfy_models_dir is not None else (Path(__file__).resolve().parents[3] / "ComfyUI_windows_portable" / "ComfyUI" / "models")
    model_path = None
    cand = models_dir / "upscale_models" / "2xHFA2kReal-CUGAN.safetensors"
    if cand.is_file():
        model_path = cand
    res = upscale_video_real_cugan_streaming(
        input_mp4,
        output_mp4,
        model_path=model_path,
        target_width=tw,
        target_height=th,
        satsuei_polish=satsuei_polish,
        audio_limit_dbfs=audio_limit_dbfs,
        use_gpu=use_gpu,
    )
    res["status"] = "success"
    res["upscaler"] = "real_cugan"
    return res


def build_4k_crop_ab_sheet(
    panels: list[tuple[str, str | Path]],
    out_png: str | Path,
    *,
    frame_index: int = 62,
    norm_crop_boxes: list[tuple[str, tuple[float, float, float, float]]] | None = None,
    tile_size: int = 320,
) -> dict[str, Any]:
    """Generate side-by-side 1:1 zoomed crop A/B PNG comparing video resolutions/upscalers."""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    if not panels:
        raise ValueError("panels must be non-empty")
    boxes = norm_crop_boxes or [
        ("eyes_mole", (0.50, 0.24, 0.64, 0.44)),
        ("hairpins", (0.20, 0.34, 0.34, 0.56)),
        ("umbrella_lineart", (0.36, 0.14, 0.52, 0.34)),
    ]

    loaded: list[tuple[str, Any]] = []
    for label, path in panels:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video for crop sheet: {Path(path).name}")
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        idx = min(total - 1, max(0, int(frame_index)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"Failed reading frame {idx} from {Path(path).name}")
        loaded.append((label, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    pad = 10
    hdr = 30
    cols = len(loaded)
    rows = len(boxes)
    canvas = Image.new("RGB", (cols * tile_size + (cols + 1) * pad, rows * (tile_size + hdr) + (rows + 1) * pad), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)

    for r, (box_label, (x0n, y0n, x1n, y1n)) in enumerate(boxes):
        for c, (panel_label, rgb) in enumerate(loaded):
            h, w = rgb.shape[:2]
            x0, x1 = int(round(x0n * w)), int(round(x1n * w))
            y0, y1 = int(round(y0n * h)), int(round(y1n * h))
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = max(x0 + 8, min(w, x1)), max(y0 + 8, min(h, y1))
            crop = rgb[y0:y1, x0:x1]
            # Use nearest-neighbor upscale only when enlarging low-res source for honest pixel inspection
            interp = cv2.INTER_NEAREST if (crop.shape[1] < tile_size or crop.shape[0] < tile_size) else cv2.INTER_AREA
            zoom = cv2.resize(crop, (tile_size, tile_size), interpolation=interp)
            px = pad + c * (tile_size + pad)
            py = pad + r * (tile_size + hdr + pad)
            draw.text((px + 4, py + 7), f"{panel_label} | {box_label} ({crop.shape[1]}x{crop.shape[0]})", fill=(232, 238, 246))
            canvas.paste(Image.fromarray(zoom), (px, py + hdr))

    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_p), format="PNG")
    return {
        "output_png": out_p.name,
        "width": canvas.size[0],
        "height": canvas.size[1],
        "panels": [p[0] for p in panels],
        "crops": [b[0] for b in boxes],
        "frame_index": int(frame_index),
    }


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
    """Build lossless frame-0 poster prepend ffmpeg argv plans with matching avcC parameters.

    Re-encodes only the short poster clip with `setsar=1` and matching profile/level/pix_fmt/fps/
    timescale, then joins via `-f concat -c copy` so the main film is NEVER re-encoded.
    """
    import json

    dur = float(duration_s)
    fps_f = float(fps)
    w, h = int(width), int(height)
    if not (math.isfinite(dur) and dur > 0.0):
        raise ValueError(f"duration_s must be finite and > 0, got {duration_s!r}")
    if not (math.isfinite(fps_f) and fps_f > 0.0):
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    if w < 2 or h < 2 or (w % 2) != 0 or (h % 2) != 0:
        raise ValueError(f"width and height must be positive even integers, got {(w, h)}")
    if isinstance(crf, bool) or not isinstance(crf, int) or crf < 0 or crf > 51:
        raise ValueError(f"crf must be an int in [0, 51], got {crf!r}")
    if isinstance(timescale, bool) or not isinstance(timescale, int) or timescale < 1:
        raise ValueError(f"timescale must be an int >= 1, got {timescale!r}")

    poster_p = Path(poster_image)
    main_p = Path(main_video_mp4)
    out_p = Path(output_mp4)
    work_p = Path(work_dir) if work_dir is not None else out_p.parent
    poster_clip = work_p / "poster_frame0_aligned.mp4"
    concat_list = work_p / "poster_prepend_concat.txt"
    poster_frames = max(1, int(round(dur * fps_f)))
    ch_layout = "mono" if int(audio_channels) == 1 else "stereo"

    vf = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1,format={pix_fmt}"
    poster_cmd = [
        str(ffmpeg_exe),
        "-y",
        "-loop",
        "1",
        "-framerate",
        f"{fps_f:.6f}",
        "-i",
        str(poster_p),
        "-f",
        "lavfi",
        "-i",
        f"anullsrc=channel_layout={ch_layout}:sample_rate={int(audio_sample_rate)}",
        "-vf",
        vf,
        "-frames:v",
        str(poster_frames),
        "-c:v",
        "libx264",
        "-profile:v",
        str(video_profile),
        "-level:v",
        str(video_level),
        "-pix_fmt",
        str(pix_fmt),
        "-crf",
        str(crf),
        "-r",
        f"{fps_f:.6f}",
        "-video_track_timescale",
        str(timescale),
    ]
    if x264_params.strip():
        poster_cmd.extend(["-x264-params", x264_params.strip()])
    poster_cmd.extend([
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        str(int(audio_sample_rate)),
        "-ac",
        str(int(audio_channels)),
        "-shortest",
        "-movflags",
        "+faststart",
        str(poster_clip),
    ])

    concat_list_content = (
        f"file '{_escape_concat_path(poster_clip)}'\n"
        f"file '{_escape_concat_path(main_p)}'\n"
    )
    concat_cmd = [
        str(ffmpeg_exe),
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list),
        "-c:v",
        "copy",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(out_p),
    ]

    plan = {
        "schema_version": "1.0",
        "main_film_reencoded": False,
        "poster_frames": poster_frames,
        "poster_duration_s": round(poster_frames / fps_f, 6),
        "poster_clip_path": str(poster_clip),
        "concat_list_path": str(concat_list),
        "concat_list_content": concat_list_content,
        "output_mp4": str(out_p),
        "avcc_alignment": {
            "width": w,
            "height": h,
            "fps": round(fps_f, 6),
            "sar": "1:1",
            "pix_fmt": str(pix_fmt),
            "profile": str(video_profile),
            "level": str(video_level),
            "timescale": int(timescale),
            "audio_sample_rate": int(audio_sample_rate),
            "audio_channels": int(audio_channels),
        },
        "poster_encode_cmd": poster_cmd,
        "concat_cmd": concat_cmd,
    }
    json.dumps(plan, allow_nan=False)
    return plan
