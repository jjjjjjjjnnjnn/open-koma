"""Canonical dual-tier 4K (`3840x2160`) streaming upscale & Satsuei polish (`ND-09` fix).

Uses `fp16`/`bf16` tiled Real-CUGAN by default (no forced `torch.float32`), removes duplicate
hardcoded `bloom_strength=0.055`, reports explicit `fallback_severity` when weights are absent,
and delegates workflow builders to `_upscale_workflows`. Zero heavy top-level imports.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

from koma_h3.satsuei._upscale_workflows import (
    build_lossless_poster_prepend_plan,
    build_real_cugan_upscale_workflow,
    build_seedvr2_upscale_workflow,
)

RESOLUTION_TIERS: dict[str, tuple[int, int]] = {
    "480p": (832, 480), "720p": (1280, 720), "768p": (1344, 768),
    "1080p": (1920, 1080), "4k": (3840, 2160),
}
DEFAULT_TRUE_PEAK_LIMIT_DBFS = -1.0


def resolve_target_resolution(tier_or_pair: str | tuple[int, int]) -> tuple[int, int]:
    """Resolve named tier (`480p|720p|768p|1080p|4k`) or explicit `(width, height)`."""
    if isinstance(tier_or_pair, tuple) and len(tier_or_pair) == 2:
        w, h = int(tier_or_pair[0]), int(tier_or_pair[1])
        return max(32, w - (w % 2)), max(32, h - (h % 2))
    key = str(tier_or_pair).strip().lower()
    if key in RESOLUTION_TIERS:
        return RESOLUTION_TIERS[key]
    raise ValueError(f"Unknown resolution tier {tier_or_pair!r}; expected {tuple(RESOLUTION_TIERS)}")


def resolve_upscale_torch_dtype(device_type: str = "cuda", prefer_dtype: str = "auto") -> str:
    """Select canonical tiled upscale compute dtype (`float16`/`bfloat16` default, never float32 on CUDA)."""
    pref = str(prefer_dtype or "auto").strip().lower()
    if pref in ("fp16", "float16"):
        return "float16"
    if pref in ("bf16", "bfloat16"):
        return "bfloat16"
    if pref in ("fp32", "float32"):
        return "float32"
    if pref != "auto":
        raise ValueError(f"Unsupported prefer_dtype {prefer_dtype!r}; expected auto|fp16|bf16|fp32.")
    return "float16" if str(device_type).lower().startswith("cuda") else "bfloat16"


def apply_satsuei_4k_polish_frame(
    frame_rgb: Any,
    *,
    bloom_strength: float = 0.0,
    bloom_thresh: float = 0.80,
    sharpen_amount: float = 0.16,
    chroma_clean: bool = True,
    grain_std: float = 0.0035,
    seed: int = 0,
    range_hint: str | None = None,
) -> Any:
    """Apply chroma denoise, edge-gated sharpening, grain, and opt-in highlight bloom.

    Bloom defaults to `0.0` so `SatsueiFilmConfig` remains the single bloom source of truth.
    """
    import cv2
    import numpy as np

    arr = np.asarray(frame_rgb)
    hint = str(range_hint).lower() if range_hint is not None else ("unit_float" if np.issubdtype(arr.dtype, np.floating) else "uint8")
    if hint not in ("uint8", "unit_float"):
        raise ValueError(f"Unsupported range_hint {range_hint!r}")
    x = np.clip(arr.astype(np.float32) / (255.0 if hint == "uint8" else 1.0), 0.0, 1.0)
    if chroma_clean:
        ycrcb = cv2.cvtColor((x * 255.0).astype(np.uint8), cv2.COLOR_RGB2YCrCb)
        ycrcb[..., 1] = cv2.GaussianBlur(ycrcb[..., 1], (0, 0), sigmaX=0.8)
        ycrcb[..., 2] = cv2.GaussianBlur(ycrcb[..., 2], (0, 0), sigmaX=0.8)
        x = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 255.0
    if bloom_strength > 0.0:
        luma = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
        mask = np.clip((luma - float(bloom_thresh)) / max(1e-4, 1.0 - float(bloom_thresh)), 0.0, 1.0)[..., None]
        x = np.clip(x + float(bloom_strength) * cv2.GaussianBlur(x * mask, (0, 0), sigmaX=14.0), 0.0, 1.0)
    if sharpen_amount > 0.0:
        gray = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
        gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge = np.clip(np.sqrt(gx * gx + gy * gy) * 2.5, 0.0, 1.0)[..., None]
        x = np.clip(x + (x - cv2.GaussianBlur(x, (0, 0), sigmaX=1.0)) * float(sharpen_amount) * edge, 0.0, 1.0)
    if grain_std > 0.0:
        noise = np.random.default_rng(int(seed)).normal(0.0, float(grain_std), size=x.shape[:2]).astype(np.float32)[..., None]
        x = np.clip(x + noise, 0.0, 1.0)
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8) if hint == "uint8" else x


def _cover_resize_rgb(frame_rgb: Any, target_w: int, target_h: int) -> Any:
    import cv2

    h, w = frame_rgb.shape[:2]
    if w == target_w and h == target_h:
        return frame_rgb
    scale = max(target_w / float(w), target_h / float(h))
    rw, rh = max(target_w, int(round(w * scale))), max(target_h, int(round(h * scale)))
    resized = cv2.resize(frame_rgb, (rw, rh), interpolation=cv2.INTER_LANCZOS4)
    x0, y0 = (rw - target_w) // 2, (rh - target_h) // 2
    return resized[y0 : y0 + target_h, x0 : x0 + target_w]


def blend_upscaled_with_lanczos(neural_rgb: Any, lanczos_rgb: Any, alpha: float = 0.0, *, range_hint: str | None = None) -> Any:
    """Pure-NumPy anti-plastic blend clamped to `[0.0, 0.5]`."""
    import numpy as np

    a_raw = float(alpha)
    if not math.isfinite(a_raw):
        raise ValueError(f"alpha must be finite, got {alpha!r}")
    a = max(0.0, min(0.5, a_raw))
    n_arr, l_arr = np.asarray(neural_rgb), np.asarray(lanczos_rgb)
    if n_arr.shape != l_arr.shape:
        raise ValueError(f"Shape mismatch: neural_rgb={n_arr.shape}, lanczos_rgb={l_arr.shape}")
    if a == 0.0:
        return n_arr.copy()
    hint = str(range_hint).lower() if range_hint is not None else ("uint8" if n_arr.dtype == np.uint8 else "unit_float")
    blended = (1.0 - a) * n_arr.astype(np.float32) + a * l_arr.astype(np.float32)
    if hint == "uint8":
        return np.clip(np.round(blended), 0, 255).astype(np.uint8) if n_arr.dtype == np.uint8 else np.clip(blended, 0.0, 255.0).astype(np.float32)
    return np.clip(blended, 0.0, 1.0).astype(np.float32)


def _gray_thumb_64x36(rgb: Any) -> Any:
    import cv2
    import numpy as np

    small = cv2.resize(rgb, (64, 36), interpolation=cv2.INTER_AREA)
    gray = 0.2126 * small[..., 0] + 0.7152 * small[..., 1] + 0.0722 * small[..., 2]
    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


def _estimate_max_frame_offset(src_thumbs: list[Any], out_thumbs: list[Any], *, static_delta_thresh: float = 2.5, static_corr_margin: float = 0.05) -> int:
    import numpy as np

    n = min(len(src_thumbs), len(out_thumbs))
    if n == 0:
        return abs(len(out_thumbs) - len(src_thumbs))
    indices = list(range(n)) if n <= 64 else list(range(0, n, max(1, n // 24)))

    def _corr(a: Any, b: Any) -> float:
        af, bf = a.astype(np.float32).ravel(), b.astype(np.float32).ravel()
        af, bf = af - float(af.mean()), bf - float(bf.mean())
        denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
        return (1.0 if float(np.mean(np.abs(af - bf))) < 1e-3 else 0.0) if denom <= 1e-6 else float(np.dot(af, bf) / denom)

    max_off = 0
    for i in indices:
        src_i_f = src_thumbs[i].astype(np.float32)
        base_c = best_c = _corr(src_thumbs[i], out_thumbs[i])
        best_d = 0
        for d in (-3, -2, -1, 1, 2, 3):
            j = i + d
            if not (0 <= j < len(src_thumbs)):
                continue
            c = _corr(src_thumbs[j], out_thumbs[i])
            if c <= base_c + 1e-4:
                continue
            if float(np.mean(np.abs(src_i_f - src_thumbs[j].astype(np.float32)))) < static_delta_thresh and c <= base_c + static_corr_margin:
                continue
            if c > best_c + 1e-4:
                best_c, best_d = c, d
        max_off = max(max_off, abs(0 if base_c >= best_c - 1e-4 else best_d))
    return int(max_off)


def resolve_real_cugan_passes(passes: int | str = "auto", *, input_height: int, target_height: int = 2160) -> int:
    """Resolve `passes='auto'` -> `1` when `input_height >= 720` and `target_height <= 2160`, else `2`."""
    if isinstance(passes, str):
        if passes.strip().lower() == "auto":
            return 1 if (int(input_height) >= 720 and int(target_height) <= 2160) else 2
        raise ValueError(f"Unsupported passes string {passes!r}; expected 'auto' or an int >= 1.")
    if isinstance(passes, bool) or not isinstance(passes, int) or passes < 1:
        raise ValueError(f"passes must be 'auto' or an int >= 1, got {passes!r}")
    return int(passes)


def upscale_video_real_cugan_streaming(
    input_mp4: str | Path, output_mp4: str | Path, *,
    model_path: str | Path | None = None, target_width: int = 3840, target_height: int = 2160,
    tile: int = 512, overlap: int = 32, passes: int | str = "auto", satsuei_polish: bool = True,
    audio_limit_dbfs: float = DEFAULT_TRUE_PEAK_LIMIT_DBFS, crf: int = 16,
    use_gpu: bool = True, prefer_dtype: str = "auto", lanczos_detail_blend: float = 0.0,
) -> dict[str, Any]:
    """Stream tiled `fp16`/`bf16` Real-CUGAN 2x -> 4K into FFmpeg with explicit `fallback_severity`."""
    import cv2
    import numpy as np
    from koma_h3._compat.io_utils import find_ffmpeg
    from koma_h3.runtime.h3_graph import build_audio_limiter_ffmpeg_filter

    blend_raw = float(lanczos_detail_blend)
    if not math.isfinite(blend_raw):
        raise ValueError(f"lanczos_detail_blend must be finite, got {lanczos_detail_blend!r}")
    blend_alpha = max(0.0, min(0.5, blend_raw))
    src, dst = Path(input_mp4), Path(output_mp4)
    if not src.is_file():
        raise FileNotFoundError(f"Input video not found: {src.name}")
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found")

    t0 = time.monotonic()
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {src.name}")
    eff_passes = resolve_real_cugan_passes(passes, input_height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0), target_height=int(target_height))
    neural_mode, fallback_severity, fallback_reason, compute_dtype_name, upscale_fn = "lanczos_fallback", "warning_degraded_lanczos", "", "none", None

    if model_path is None or not Path(model_path).is_file():
        fallback_reason = "weights_missing"
    elif not use_gpu:
        fallback_reason = "gpu_disabled"
    else:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Real-CUGAN requested use_gpu=True but torch.cuda.is_available() is False "
                f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}); "
                "refusing silent CPU float16 stall. Clear CUDA_VISIBLE_DEVICES or pass use_gpu=False."
            )
        from spandrel import ModelLoader

        device = torch.device("cuda")
        compute_dtype_name = resolve_upscale_torch_dtype(device.type, prefer_dtype)
        t_dtype = getattr(torch, compute_dtype_name)
        try:
            from safetensors.torch import load_file
            sd = load_file(str(model_path), device="cpu")
        except (ImportError, OSError, RuntimeError):
            sd = torch.load(str(model_path), map_location="cpu", weights_only=True)
        desc = ModelLoader().load_from_state_dict(sd).eval().to(device=device, dtype=t_dtype)
        scale = int(getattr(desc, "scale", 2))
        neural_mode = f"spandrel_{type(desc.model).__name__}_x{scale}_p{eff_passes}_{compute_dtype_name}"
        fallback_severity, fallback_reason = "none", ""

        def _tiled_run(rgb_u8: Any) -> Any:
            x = torch.from_numpy(rgb_u8).to(device=device, dtype=t_dtype).permute(2, 0, 1).unsqueeze(0) / 255.0
            with torch.inference_mode():
                for _ in range(eff_passes):
                    _, c, hh, ww = x.shape
                    if hh * ww <= tile * tile:
                        x = desc(x).clamp(0.0, 1.0)
                    else:
                        out = torch.zeros((1, c, hh * scale, ww * scale), device=device, dtype=t_dtype)
                        wt = torch.zeros((1, 1, hh * scale, ww * scale), device=device, dtype=t_dtype)
                        step = max(64, tile - overlap * 2)
                        for y in range(0, hh, step):
                            y0, y1 = max(0, min(y, max(0, hh - tile))), min(hh, max(0, min(y, max(0, hh - tile))) + tile)
                            for xx in range(0, ww, step):
                                x0, x1 = max(0, min(xx, max(0, ww - tile))), min(ww, max(0, min(xx, max(0, ww - tile))) + tile)
                                out[:, :, y0 * scale : y1 * scale, x0 * scale : x1 * scale] += desc(x[:, :, y0:y1, x0:x1]).clamp(0.0, 1.0)
                                wt[:, :, y0 * scale : y1 * scale, x0 * scale : x1 * scale] += 1.0
                        x = out / wt.clamp(min=1.0)
                    if x.shape[-2] > target_height * 2 or x.shape[-1] > target_width * 2:
                        break
            return (x[0].to(dtype=torch.float32).permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)

        upscale_fn = _tiled_run

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ffmpeg), "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{int(target_width)}x{int(target_height)}", "-r", f"{fps:.6f}", "-i", "-", "-i", str(src),
        "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "medium", "-crf", str(int(crf)),
        "-pix_fmt", "yuv420p", "-r", f"{fps:.6f}", "-af", build_audio_limiter_ffmpeg_filter(audio_limit_dbfs),
        "-c:a", "aac", "-b:a", "192k", "-ar", "32000", "-movflags", "+faststart", str(dst),
    ]
    count, inter_w, inter_h, src_thumbs = 0, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0), []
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
                rgb = upscale_fn(orig_rgb) if upscale_fn is not None else orig_rgb
                inter_h, inter_w = int(rgb.shape[0]), int(rgb.shape[1])
                rgb = _cover_resize_rgb(rgb, int(target_width), int(target_height))
                if blend_alpha > 0.0 and upscale_fn is not None:
                    rgb = blend_upscaled_with_lanczos(rgb, _cover_resize_rgb(orig_rgb, int(target_width), int(target_height)), alpha=blend_alpha)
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

    out_cap, out_frame_count, out_thumbs = cv2.VideoCapture(str(dst)), 0, []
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
    res = {
        "mode": neural_mode, "compute_dtype": compute_dtype_name,
        "passes_requested": passes, "resolved_passes": int(eff_passes),
        "fallback_severity": fallback_severity, "fallback_reason": fallback_reason,
        "output_mp4": dst.name, "frame_count": count, "decoded_output_frame_count": out_frame_count,
        "frame_count_exact": out_frame_count == count,
        "max_frame_offset_detected": _estimate_max_frame_offset(src_thumbs, out_thumbs) if (src_thumbs and out_thumbs) else abs(out_frame_count - count),
        "lanczos_detail_blend": float(blend_alpha), "width": int(target_width), "height": int(target_height),
        "intermediate_canvas": [int(inter_w), int(inter_h)], "target_canvas": [int(target_width), int(target_height)],
        "fps": round(fps, 3), "satsuei_polish": bool(satsuei_polish),
        "audio_limit_dbfs": float(audio_limit_dbfs), "wall_s": round(time.monotonic() - t0, 3),
    }
    json.dumps(res, allow_nan=False)
    return res


def upscale_to_target(
    input_mp4: str | Path, output_mp4: str | Path, *,
    target_resolution: str | tuple[int, int] = "4k", upscaler: str = "auto",
    manifest: dict[str, Any] | None = None, manifest_path: str | Path | None = None,
    comfy_models_dir: str | Path | None = None, satsuei_polish: bool = True,
    audio_limit_dbfs: float = DEFAULT_TRUE_PEAK_LIMIT_DBFS, use_gpu: bool = True, prefer_dtype: str = "auto",
) -> dict[str, Any]:
    """Unified upscale dispatcher."""
    from koma_h3.runtime.h3_graph import resolve_manifest_loaders

    tw, th = resolve_target_resolution(target_resolution)
    loaded = manifest
    if loaded is None and manifest_path is not None and Path(manifest_path).is_file():
        loaded = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    choice = str(upscaler or "auto").strip().lower()
    if choice == "auto":
        has_svr2 = False
        if loaded:
            try:
                ld = resolve_manifest_loaders(loaded)
                has_svr2 = bool(ld.get("seedvr2_dit") and ld.get("seedvr2_vae"))
            except (KeyError, ValueError, TypeError):
                has_svr2 = False
        choice = "seedvr2" if has_svr2 else "real_cugan"
    if choice == "seedvr2":
        if not loaded:
            raise ValueError("upscaler='seedvr2' requires manifest or manifest_path")
        wf = build_seedvr2_upscale_workflow(loaded, Path(input_mp4).name, target_width=tw, target_height=th)
        return {"status": "workflow_built", "upscaler": "seedvr2", "target": {"width": tw, "height": th}, "workflow": wf}
    models_dir = Path(comfy_models_dir) if comfy_models_dir is not None else (Path(__file__).resolve().parents[3] / "ComfyUI_windows_portable" / "ComfyUI" / "models")
    cand = models_dir / "upscale_models" / "2xHFA2kReal-CUGAN.safetensors"
    res = upscale_video_real_cugan_streaming(input_mp4, output_mp4, model_path=cand if cand.is_file() else None, target_width=tw, target_height=th, satsuei_polish=satsuei_polish, audio_limit_dbfs=audio_limit_dbfs, use_gpu=use_gpu, prefer_dtype=prefer_dtype)
    res["status"], res["upscaler"] = "success", "real_cugan"
    return res


def build_4k_crop_ab_sheet(
    panels: list[tuple[str, str | Path]], out_png: str | Path, *,
    frame_index: int = 62, norm_crop_boxes: list[tuple[str, tuple[float, float, float, float]]] | None = None,
    tile_size: int = 320,
) -> dict[str, Any]:
    """Generate side-by-side zoomed crop A/B PNG comparing resolutions/upscalers."""
    import cv2
    from PIL import Image, ImageDraw

    if not panels:
        raise ValueError("panels must be non-empty")
    boxes = norm_crop_boxes or [("eyes_mole", (0.50, 0.24, 0.64, 0.44)), ("hairpins", (0.20, 0.34, 0.34, 0.56)), ("umbrella_lineart", (0.36, 0.14, 0.52, 0.34))]
    loaded: list[tuple[str, Any]] = []
    for label, path in panels:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video for crop sheet: {Path(path).name}")
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(total - 1, max(0, int(frame_index))))
        ok, bgr = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"Failed reading frame from {Path(path).name}")
        loaded.append((label, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    pad, hdr, cols, rows = 10, 30, len(loaded), len(boxes)
    canvas = Image.new("RGB", (cols * tile_size + (cols + 1) * pad, rows * (tile_size + hdr) + (rows + 1) * pad), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for r, (blabel, (x0n, y0n, x1n, y1n)) in enumerate(boxes):
        for c, (plabel, rgb) in enumerate(loaded):
            hh, ww = rgb.shape[:2]
            x0, y0 = max(0, int(round(x0n * ww))), max(0, int(round(y0n * hh)))
            x1, y1 = max(x0 + 8, min(ww, int(round(x1n * ww)))), max(y0 + 8, min(hh, int(round(y1n * hh))))
            crop = rgb[y0:y1, x0:x1]
            zoom = cv2.resize(crop, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST if min(crop.shape[:2]) < tile_size else cv2.INTER_AREA)
            px, py = pad + c * (tile_size + pad), pad + r * (tile_size + hdr + pad)
            draw.text((px + 4, py + 7), f"{plabel} | {blabel} ({crop.shape[1]}x{crop.shape[0]})", fill=(232, 238, 246))
            canvas.paste(Image.fromarray(zoom), (px, py + hdr))
    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_p), format="PNG")
    return {"output_png": out_p.name, "width": canvas.size[0], "height": canvas.size[1], "panels": [p[0] for p in panels], "crops": [b[0] for b in boxes], "frame_index": int(frame_index)}


__all__ = [
    "RESOLUTION_TIERS", "_estimate_max_frame_offset", "apply_satsuei_4k_polish_frame",
    "blend_upscaled_with_lanczos", "build_4k_crop_ab_sheet", "build_lossless_poster_prepend_plan",
    "build_real_cugan_upscale_workflow", "build_seedvr2_upscale_workflow",
    "resolve_real_cugan_passes", "resolve_target_resolution", "resolve_upscale_torch_dtype", "upscale_to_target",
    "upscale_video_real_cugan_streaming",
]
