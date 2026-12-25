"""Video frame encoding (MP4 / PNG strip) and zero-VAE latent upsampling."""

from __future__ import annotations

import logging
import math
from pathlib import Path
import struct
import sys
import tempfile
from typing import Any
import zlib

logger = logging.getLogger(__name__)


def _unwrap_video_frames(frames: Any) -> Any:
    """Unwrap batch dim for 5D `(B, T, H, W, C)` arrays or nested lists of frames."""
    if frames is None:
        return None
    if getattr(frames, "ndim", 0) == 5 and len(frames) > 0:
        return frames[0]
    if isinstance(frames, list) and frames and (isinstance(frames[0], list) or getattr(frames[0], "ndim", 0) == 4):
        return frames[0]
    return frames


def _write_video_frames_png_strip(frames: Any, out_png: Path) -> int:
    """Pure-stdlib horizontal RGB PNG strip fallback (zero PIL/cv2/ffmpeg imports)."""
    import numpy as np

    unwrapped = _unwrap_video_frames(frames)
    seq = list(unwrapped) if unwrapped is not None else []
    if not seq:
        return 0
    norm: list[np.ndarray] = []
    for f in seq:
        arr = np.asarray(f)
        if arr.dtype != np.uint8:
            mx = float(np.max(arr)) if arr.size else 0.0
            scaled = arr * 255.0 if mx <= 1.5 else arr
            arr = np.clip(np.round(scaled), 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        norm.append(np.ascontiguousarray(arr, dtype=np.uint8))
    h = int(norm[0].shape[0])
    strip = np.concatenate(norm, axis=1)
    total_w = int(strip.shape[1])
    raw_rows = b"".join(b"\x00" + strip[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", total_w, h, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.write_bytes(png_bytes)
    return len(norm)


def _write_video_frames_mp4(frames: Any, out_mp4: Path, *, fps: float = 24.0) -> int:
    """Encode decoded RGB frames to MP4 lazily via ffmpeg (zero top-level imports)."""
    import subprocess
    import numpy as np
    from koma_h3.runtime.executors.voice_helpers import resolve_ffmpeg_executable

    unwrapped = _unwrap_video_frames(frames)
    seq = list(unwrapped) if unwrapped is not None else []
    if not seq:
        return 0
    arr_list: list[np.ndarray] = []
    for f in seq:
        arr = np.asarray(f)
        if arr.dtype != np.uint8:
            mx = float(np.max(arr)) if arr.size else 0.0
            scaled = arr * 255.0 if mx <= 1.5 else arr
            arr = np.clip(np.round(scaled), 0, 255).astype(np.uint8)
        arr_list.append(arr)
    h, w = int(arr_list[0].shape[0]), int(arr_list[0].shape[1])
    ffmpeg = resolve_ffmpeg_executable()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found for MP4 encoding")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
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
        f"{w}x{h}",
        "-r",
        f"{float(fps):.6f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    with tempfile.TemporaryFile() as err_fh:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_fh)
        assert proc.stdin is not None
        try:
            for frame in arr_list:
                proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        except BrokenPipeError as exc:
            logger.debug("ffmpeg stdin closed early while writing frames: %s", exc)
        finally:
            try:
                proc.stdin.close()
            except OSError as exc:
                logger.debug("ffmpeg stdin close raised OSError: %s", exc)
        rc = proc.wait()
        err_fh.seek(0)
        err = err_fh.read()
    if rc != 0 or not out_mp4.is_file():
        raise RuntimeError(f"stage2 encode failed (rc={rc}): {err.decode('utf-8', 'replace')[-400:]}")
    return len(arr_list)


def _bilinear_resize_np_spatial(arr: Any, new_h: int, new_w: int, *, mode: str = "bilinear") -> Any:
    import numpy as np

    h, w = int(arr.shape[-2]), int(arr.shape[-1])
    if h == new_h and w == new_w:
        return arr.copy()
    if mode == "nearest":
        ys = np.clip(np.round(np.linspace(0.0, max(0, h - 1), new_h)).astype(np.int64), 0, max(0, h - 1))
        xs = np.clip(np.round(np.linspace(0.0, max(0, w - 1), new_w)).astype(np.int64), 0, max(0, w - 1))
        return arr[..., ys[:, None], xs[None, :]]
    ys = np.linspace(0.0, max(0, h - 1), new_h, dtype=np.float64)
    xs = np.linspace(0.0, max(0, w - 1), new_w, dtype=np.float64)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, max(0, h - 1))
    x1 = np.minimum(x0 + 1, max(0, w - 1))
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    c00 = arr[..., y0[:, None], x0[None, :]]
    c01 = arr[..., y0[:, None], x1[None, :]]
    c10 = arr[..., y1[:, None], x0[None, :]]
    c11 = arr[..., y1[:, None], x1[None, :]]
    out = (
        c00 * (1.0 - wy) * (1.0 - wx)
        + c01 * (1.0 - wy) * wx
        + c10 * wy * (1.0 - wx)
        + c11 * wy * wx
    )
    return out.astype(arr.dtype, copy=False)


def upsample_video_latent_numpy_or_torch(
    latents: Any,
    *,
    scale_factor: float = 1.5,
    target_hw: tuple[int, int] | None = None,
    mode: str = "bilinear",
) -> Any:
    """Spatially upsample 4D `[C, T, H, W]` or 5D `[B, C, T, H, W]` video latents without VAE decode."""
    if mode not in ("bilinear", "nearest"):
        raise ValueError(f"Unsupported latent upsample mode {mode!r}; expected 'bilinear' or 'nearest'")
    sf = float(scale_factor)
    if not (math.isfinite(sf) and sf > 0.0):
        raise ValueError(f"scale_factor must be finite and > 0, got {scale_factor!r}")
    shape = tuple(getattr(latents, "shape", ()))
    if len(shape) not in (4, 5):
        raise ValueError(f"latents must be 4D [C,T,H,W] or 5D [B,C,T,H,W], got shape {shape}")
    h_in, w_in = int(shape[-2]), int(shape[-1])
    if target_hw is not None:
        new_h, new_w = int(target_hw[0]), int(target_hw[1])
    else:
        new_h = max(1, int(round(h_in * sf)))
        new_w = max(1, int(round(w_in * sf)))
    if new_h < 1 or new_w < 1:
        raise ValueError(f"target latent size must be positive, got {(new_h, new_w)}")

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(latents, torch_mod.Tensor):
        f_mod = torch_mod.nn.functional
        is_4d = latents.ndim == 4
        x5 = latents.unsqueeze(0) if is_4d else latents
        b, c, t_len, _, _ = x5.shape
        x4 = x5.permute(0, 2, 1, 3, 4).reshape(b * t_len, c, h_in, w_in)
        kw: dict[str, Any] = {"size": (new_h, new_w), "mode": mode}
        if mode == "bilinear":
            kw["align_corners"] = False
        y4 = f_mod.interpolate(x4, **kw)
        y5 = y4.reshape(b, t_len, c, new_h, new_w).permute(0, 2, 1, 3, 4)
        return y5.squeeze(0) if is_4d else y5

    import numpy as np

    arr = np.asarray(latents)
    if not np.all(np.isfinite(arr)):
        raise ValueError("latents contains non-finite values")
    return _bilinear_resize_np_spatial(arr, new_h, new_w, mode=mode)
