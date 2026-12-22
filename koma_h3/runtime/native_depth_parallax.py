"""Zero-daemon native 2.5D depth-parallax executor (stage 2 alternative, no diffusion).

Turns one keyframe into a short on-twos camera move by splitting it into three planes
(`z_far`, `z_mid`, `z_near`) and shifting each at a different speed along a one-way
trajectory. Depth comes from Depth-Anything-V2-Small and the foreground cutout from
BiRefNet-Lite, both as local ONNX files (no HTTP, no ComfyUI, no daemon); both maps can
also be injected, which is how the CPU tests run.

Heavy dependencies (`numpy`, `cv2`, `onnxruntime`, `huggingface_hub`) are imported inside
methods only, so importing this module never pulls in torch, onnxruntime, cv2 or PIL.

Plane speeds default to 0.25x / 0.60x / 1.00x of `pan_px`. Content shifts opposite to the
camera move, so nearer planes slide further.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

from koma_h3.contracts import CameraOpticsSpec, DepthPlaneParallaxSpec, StageExecutionReport

DEPTH_REPO_ID = "onnx-community/depth-anything-v2-small"
MATTE_REPO_ID = "onnx-community/BiRefNet_lite-ONNX"
DEPTH_INPUT_SIZE = 518
MATTE_INPUT_SIZE = 1024
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_LAYER_FACTORS = {"far": 0.25, "mid": 0.60, "near": 1.0}
STAGE_ID = "stage_2_5d_parallax"

_DIRECTION_VECTORS: dict[str, tuple[float, float]] = {
    "forward": (1.0, 0.0),
    "right": (1.0, 0.0),
    "backward": (-1.0, 0.0),
    "left": (-1.0, 0.0),
    "up": (0.0, -1.0),
    "down": (0.0, 1.0),
}


def _peak_rss_mib() -> float | None:
    """Peak resident set size in MiB (psutil if present, else stdlib; `None` if unknown)."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class _Counters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            counters = _Counters()
            counters.cb = ctypes.sizeof(_Counters)
            if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
            return None
        import resource

        peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return peak / (1024.0 * 1024.0) if sys.platform == "darwin" else peak / 1024.0
    except Exception:
        pass
    try:
        import psutil

        return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        return None


def _smoothstep(np_mod: Any, x: Any, edge0: float, edge1: float) -> Any:
    t = np_mod.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class NativeDepthParallaxAnimator:
    """Depth + matte driven three-plane parallax renderer (CPU, in-process)."""

    def __init__(self, *, providers: list[str] | None = None) -> None:
        self._providers = list(providers) if providers else ["CPUExecutionProvider"]
        self._sessions: dict[str, Any] = {}
        self.last_depth_model: str = ""
        self.last_matte_model: str = ""

    # ------------------------------------------------------------------ models
    @staticmethod
    def _find_onnx_in_snapshot(root: Path) -> Path | None:
        for rel in ("onnx/model.onnx", "model.onnx"):
            cand = root / rel
            if cand.is_file():
                return cand
        return None

    @classmethod
    def _locate_cached(cls, repo_id: str) -> Path | None:
        try:
            from huggingface_hub import snapshot_download

            snap = snapshot_download(repo_id=repo_id, local_files_only=True)
        except Exception:
            return None
        return cls._find_onnx_in_snapshot(Path(snap))

    def locate_local_onnx_models(
        self,
        depth_model_path: str | Path | None = None,
        matte_model_path: str | Path | None = None,
    ) -> dict[str, Path | None]:
        """Find local ONNX files: explicit paths first, then the local Hugging Face cache.

        Never touches the network (`local_files_only=True`). Missing models map to `None`.
        """
        depth = Path(depth_model_path) if depth_model_path else self._locate_cached(DEPTH_REPO_ID)
        matte = Path(matte_model_path) if matte_model_path else self._locate_cached(MATTE_REPO_ID)
        if depth is not None and not depth.is_file():
            depth = None
        if matte is not None and not matte.is_file():
            matte = None
        return {"depth": depth, "matte": matte}

    def _session(self, model_path: Path) -> Any:
        key = str(model_path)
        sess = self._sessions.get(key)
        if sess is None:
            import onnxruntime as ort

            sess = ort.InferenceSession(key, providers=self._providers)
            self._sessions[key] = sess
        return sess

    @staticmethod
    def _input_spec(session: Any, fallback_hw: int) -> tuple[str, int, int, Any]:
        """Return `(input_name, height, width, np_dtype)` from the session's first input."""
        import numpy as np

        inp = session.get_inputs()[0]
        shape = list(getattr(inp, "shape", []) or [])
        height = shape[2] if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0 else fallback_hw
        width = shape[3] if len(shape) == 4 and isinstance(shape[3], int) and shape[3] > 0 else fallback_hw
        dtype = np.float16 if "float16" in str(getattr(inp, "type", "")) else np.float32
        return str(inp.name), int(height), int(width), dtype

    def _run_model(self, rgb: Any, model_path: Path, fallback_hw: int) -> Any:
        """Resize + ImageNet-normalize `rgb`, run the ONNX model, return its raw 2D output."""
        import cv2
        import numpy as np

        session = self._session(model_path)
        name, in_h, in_w, dtype = self._input_spec(session, fallback_hw)
        small = cv2.resize(np.asarray(rgb, dtype=np.uint8), (in_w, in_h), interpolation=cv2.INTER_CUBIC)
        x = small.astype(np.float32) / 255.0
        x = (x - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...]).astype(dtype)
        out = np.asarray(session.run(None, {name: x})[0], dtype=np.float32)
        while out.ndim > 2:
            out = out[0]
        return out

    def estimate_depth_map(self, rgb: Any, model_path: str | Path | None = None) -> Any:
        """Depth-Anything-V2-Small: `(H, W)` float32 in `[0, 1]`, `1.0` = nearest."""
        import cv2
        import numpy as np

        path = Path(model_path) if model_path else self.locate_local_onnx_models()["depth"]
        if path is None or not Path(path).is_file():
            raise FileNotFoundError(
                "Depth-Anything-V2-Small ONNX not found locally; pass depth_model_path or cache "
                f"{DEPTH_REPO_ID} in the Hugging Face hub cache"
            )
        h, w = np.asarray(rgb).shape[:2]
        raw = self._run_model(rgb, Path(path), DEPTH_INPUT_SIZE)
        depth = cv2.resize(raw, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        lo, hi = float(depth.min()), float(depth.max())
        self.last_depth_model = Path(path).name
        if hi - lo < 1e-8:
            return np.zeros((h, w), dtype=np.float32)
        return ((depth - lo) / (hi - lo)).astype(np.float32)

    def estimate_foreground_matte(self, rgb: Any, model_path: str | Path | None = None) -> Any:
        """BiRefNet-Lite: `(H, W)` float32 foreground alpha in `[0, 1]`."""
        import cv2
        import numpy as np

        path = Path(model_path) if model_path else self.locate_local_onnx_models()["matte"]
        if path is None or not Path(path).is_file():
            raise FileNotFoundError(
                "BiRefNet-Lite ONNX not found locally; pass matte_model_path or cache "
                f"{MATTE_REPO_ID} in the Hugging Face hub cache"
            )
        h, w = np.asarray(rgb).shape[:2]
        raw = self._run_model(rgb, Path(path), MATTE_INPUT_SIZE)
        if float(raw.min()) < 0.0 or float(raw.max()) > 1.0:
            raw = 1.0 / (1.0 + np.exp(-np.clip(raw, -60.0, 60.0)))
        matte = cv2.resize(raw, (w, h), interpolation=cv2.INTER_CUBIC)
        self.last_matte_model = Path(path).name
        return np.clip(matte, 0.0, 1.0).astype(np.float32)

    # ------------------------------------------------------------------ layers
    @staticmethod
    def _inpaint_far_plane(rgb: Any, hole_u8: Any) -> Any:
        """Fill the (dilated) foreground hole in the far plane with `cv2.INPAINT_TELEA`."""
        import cv2
        import numpy as np

        h, w = rgb.shape[:2]
        if not bool(hole_u8.any()):
            return rgb
        scale = min(1.0, 640.0 / float(max(h, w)))
        if scale < 1.0:
            sw, sh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
            small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
            small_mask = cv2.resize(hole_u8, (sw, sh), interpolation=cv2.INTER_NEAREST)
            filled = cv2.inpaint(small, small_mask, 5, cv2.INPAINT_TELEA)
            filled = cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC)
        else:
            filled = cv2.inpaint(rgb, hole_u8, 5, cv2.INPAINT_TELEA)
        soft = cv2.GaussianBlur(hole_u8.astype(np.float32) / 255.0, (0, 0), 2.0)[..., None]
        out = rgb.astype(np.float32) * (1.0 - soft) + filled.astype(np.float32) * soft
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    def _build_planes(self, rgb: Any, depth: Any, matte: Any, *, hole_dilate_px: int = 9) -> tuple[Any, Any, Any]:
        """Return `(far_rgb, mid_alpha, near_alpha)`; `near_alpha` is the feathered matte."""
        import cv2
        import numpy as np

        near_alpha = cv2.GaussianBlur(np.clip(matte, 0.0, 1.0).astype(np.float32), (0, 0), 1.2)
        hole = (matte > 0.35).astype(np.uint8) * 255
        if hole_dilate_px > 0:
            k = 2 * int(hole_dilate_px) + 1
            hole = cv2.dilate(hole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        far_rgb = self._inpaint_far_plane(rgb, hole)
        mid_alpha = (1.0 - near_alpha) * _smoothstep(np, depth, 0.35, 0.60)
        return far_rgb, mid_alpha.astype(np.float32), near_alpha.astype(np.float32)

    @staticmethod
    def _warp(img: Any, dx: float, dy: float, scale: float, *, constant_border: bool) -> Any:
        import cv2
        import numpy as np

        h, w = img.shape[:2]
        cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
        m = np.array(
            [[scale, 0.0, (1.0 - scale) * cx + dx], [0.0, scale, (1.0 - scale) * cy + dy]],
            dtype=np.float32,
        )
        return cv2.warpAffine(
            img,
            m,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT if constant_border else cv2.BORDER_REPLICATE,
        )

    # ------------------------------------------------------------------ render
    @staticmethod
    def _resolve_trajectory(spec: DepthPlaneParallaxSpec | None) -> tuple[dict[str, float], tuple[float, float], str]:
        if spec is None:
            return dict(DEFAULT_LAYER_FACTORS), _DIRECTION_VECTORS["forward"], "forward"
        near = float(spec.z_near_speed)
        factors = {
            "far": float(spec.z_far_speed) / near,
            "mid": float(spec.z_mid_speed) / near,
            "near": 1.0,
        }
        direction = spec.one_way_momentum_dir
        return factors, _DIRECTION_VECTORS[direction], direction

    @staticmethod
    def _build_motion(
        factors: dict[str, float],
        vx: float,
        vy: float,
        pan: float,
        zoom: float,
        optics_spec: CameraOpticsSpec | None,
    ) -> tuple[dict[str, Callable[[float], tuple[float, float, float]]], str]:
        """Per-plane motion `t in [0, 1] -> (dx_px, dy_px, scale)` and the movement name.

        Without `optics_spec` this is the legacy one-way pan + subtle zoom. With one:
        `zoom_in`/`zoom_out` scale every plane identically with zero translation (no differential
        parallax); `dolly_in`/`dolly_out` scale near > mid > far (about 1.14 / 1.07 / 1.02 at the
        default `zoom_end`) with a small lateral shift; `track_lateral` translates near > mid > far;
        `dolly_zoom_vertigo` shrinks the foreground while the background grows; `static` and
        `handheld_micro` barely move. `dolly_out` plays the `dolly_in` curve backwards, so the clip
        never samples outside the keyframe.
        """
        planes = ("far", "mid", "near")
        if optics_spec is None:
            return (
                {
                    p: (lambda t, f=factors[p]: (-vx * pan * f * t, -vy * pan * f * t, 1.0 + (zoom - 1.0) * f * t))
                    for p in planes
                },
                "default_pan",
            )
        move = optics_spec.camera_movement
        strength = max(0.0, (zoom - 1.0) / 0.06)
        lateral_x = vx if abs(vx) > 1e-9 else 1.0
        dolly_scale = {"near": 0.14, "mid": 0.07, "far": 0.02}
        vertigo_scale = {"near": -0.04, "mid": 0.06, "far": 0.12}
        amp = min(0.03 * abs(pan), 1.0)

        def _dolly_in(p: str) -> Callable[[float], tuple[float, float, float]]:
            f = factors[p]
            return lambda t: (-lateral_x * pan * 0.25 * f * t, 0.0, 1.0 + dolly_scale[p] * strength * t)

        motion: dict[str, Callable[[float], tuple[float, float, float]]] = {}
        for p in planes:
            f = factors[p]
            if move == "zoom_in":
                motion[p] = lambda t: (0.0, 0.0, 1.0 + (zoom - 1.0) * t)
            elif move == "zoom_out":
                motion[p] = lambda t: (0.0, 0.0, zoom - (zoom - 1.0) * t)
            elif move == "static":
                motion[p] = lambda t: (0.0, 0.0, 1.0)
            elif move == "handheld_micro":
                motion[p] = lambda t, f=f: (
                    amp * f * math.sin(2.0 * math.pi * 1.7 * t + 0.3),
                    amp * f * math.cos(2.0 * math.pi * 2.3 * t),
                    1.0,
                )
            elif move == "track_lateral":
                motion[p] = lambda t, f=f: (-lateral_x * pan * f * t, 0.0, 1.0)
            elif move == "dolly_in":
                motion[p] = _dolly_in(p)
            elif move == "dolly_out":
                inner = _dolly_in(p)
                motion[p] = lambda t, inner=inner: inner(1.0 - t)
            else:  # dolly_zoom_vertigo
                motion[p] = lambda t, p=p: (0.0, 0.0, 1.0 + vertigo_scale[p] * strength * t)
        return motion, move

    def render_parallax_frames(
        self,
        keyframe_rgb: Any,
        parallax_spec: DepthPlaneParallaxSpec | None = None,
        *,
        num_frames: int = 48,
        fps: float = 24.0,
        on_twos: bool = True,
        depth_map: Any = None,
        fg_matte: Any = None,
        pan_px: float = 36.0,
        zoom_end: float = 1.06,
        depth_model_path: str | Path | None = None,
        matte_model_path: str | Path | None = None,
        optics_spec: CameraOpticsSpec | None = None,
    ) -> tuple[list[Any], dict[str, Any]]:
        """Render the full frame sequence (uint8 RGB arrays) plus JSON-safe metadata."""
        import cv2
        import numpy as np

        n = int(num_frames)
        fps_f = float(fps)
        pan = float(pan_px)
        zoom = float(zoom_end)
        if n < 1:
            raise ValueError(f"num_frames must be >= 1, got {num_frames!r}")
        if not (math.isfinite(fps_f) and fps_f > 0.0):
            raise ValueError(f"fps must be finite and > 0, got {fps!r}")
        if not (math.isfinite(pan) and math.isfinite(zoom) and zoom > 0.0):
            raise ValueError("pan_px must be finite and zoom_end must be finite and > 0")

        if isinstance(keyframe_rgb, (str, Path)):
            bgr = cv2.imread(str(keyframe_rgb), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Could not read keyframe image: {Path(keyframe_rgb).name}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            rgb = np.asarray(keyframe_rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"keyframe_rgb must be (H, W, 3), got shape {tuple(rgb.shape)}")
        if rgb.dtype != np.uint8:
            scaled = rgb.astype(np.float32) * (255.0 if float(rgb.max()) <= 1.0 else 1.0)
            rgb = np.clip(scaled, 0.0, 255.0).astype(np.uint8)
        h0, w0 = rgb.shape[:2]
        h, w = h0 - (h0 % 2), w0 - (w0 % 2)
        if h < 2 or w < 2:
            raise ValueError("keyframe is too small")

        depth_source = "injected"
        matte_source = "injected"
        used_model = False
        if depth_map is None:
            depth = self.estimate_depth_map(rgb, depth_model_path)
            depth_source = "onnx"
            used_model = True
        else:
            depth = np.asarray(depth_map, dtype=np.float32)
        if depth.shape[:2] != (h0, w0):
            depth = cv2.resize(depth, (w0, h0), interpolation=cv2.INTER_LINEAR)
        if fg_matte is None:
            try:
                matte = self.estimate_foreground_matte(rgb, matte_model_path)
                matte_source = "onnx"
                used_model = True
            except FileNotFoundError:
                matte = _smoothstep(np, depth, 0.62, 0.82)
                matte_source = "depth_derived"
        else:
            matte = np.asarray(fg_matte, dtype=np.float32)
        if matte.shape[:2] != (h0, w0):
            matte = cv2.resize(matte, (w0, h0), interpolation=cv2.INTER_LINEAR)

        rgb = np.ascontiguousarray(rgb[:h, :w])
        depth = np.clip(depth[:h, :w], 0.0, 1.0).astype(np.float32)
        matte = np.clip(matte[:h, :w], 0.0, 1.0).astype(np.float32)

        far_rgb, mid_alpha, near_alpha = self._build_planes(rgb, depth, matte)
        factors, (vx, vy), direction = self._resolve_trajectory(parallax_spec)
        motion, movement = self._build_motion(factors, vx, vy, pan, zoom, optics_spec)

        hold = 2 if on_twos else 1
        unique = (n + hold - 1) // hold
        rgb_f = rgb.astype(np.float32)
        far_f = far_rgb.astype(np.float32)
        drawings: list[Any] = []
        for k in range(unique):
            t = (k / float(unique - 1)) if unique > 1 else 0.0
            canvas = None
            for plane in ("far", "mid", "near"):
                dx, dy, s = motion[plane](t)
                s = max(0.05, s)
                if plane == "far":
                    canvas = self._warp(far_f, dx, dy, s, constant_border=False)
                    continue
                layer = self._warp(rgb_f, dx, dy, s, constant_border=False)
                alpha_src = mid_alpha if plane == "mid" else near_alpha
                alpha = self._warp(alpha_src, dx, dy, s, constant_border=True)[..., None]
                canvas = canvas * (1.0 - alpha) + layer * alpha
            drawings.append(np.clip(np.rint(canvas), 0.0, 255.0).astype(np.uint8))

        frames = [drawings[min(i // hold, unique - 1)] for i in range(n)]
        elapsed_hint = float(n) / fps_f
        start_pose = {p: motion[p](0.0) for p in factors}
        end_pose = {p: motion[p](1.0) for p in factors}
        shift_end = {
            p: math.hypot(end_pose[p][0] - start_pose[p][0], end_pose[p][1] - start_pose[p][1]) for p in factors
        }
        scale_ratio = {p: max(0.05, end_pose[p][2]) / max(0.05, start_pose[p][2]) for p in factors}
        meta: dict[str, Any] = {
            "num_frames": n,
            "fps": fps_f,
            "on_twos": bool(on_twos),
            "unique_drawings": unique,
            "eff_dps": round(unique / elapsed_hint, 4),
            "width": w,
            "height": h,
            "direction": direction,
            "layer_speed_factors": {k: round(v, 6) for k, v in factors.items()},
            "shift_px_end": {k: round(shift_end[k], 4) for k in factors},
            "parallax_delta_px": round(shift_end["near"] - shift_end["far"], 4),
            "camera_movement": movement,
            "parallax_expected": True if optics_spec is None else bool(optics_spec.parallax_expected),
            "bg_scale_end": round(scale_ratio["far"], 6),
            "fg_scale_end": round(scale_ratio["near"], 6),
            "fg_pan_px": round(shift_end["near"], 4),
            "bg_pan_px": round(shift_end["far"], 4),
            "zoom_end": zoom,
            "depth_source": depth_source,
            "matte_source": matte_source,
            "used_onnx_model": used_model,
        }
        return frames, meta

    @staticmethod
    def _encode_mp4(frames: list[Any], fps: float, out_mp4: Path) -> None:
        import numpy as np

        from koma_h3._compat.io_utils import find_ffmpeg

        ffmpeg = find_ffmpeg()
        if ffmpeg is None:
            raise FileNotFoundError("ffmpeg not found")
        h, w = frames[0].shape[:2]
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(ffmpeg),
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{fps:.6f}",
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
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=err_fh,
                shell=False,
            )
            assert proc.stdin is not None
            try:
                for frame in frames:
                    proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
            except BrokenPipeError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            rc = proc.wait()
            err_fh.seek(0)
            err = err_fh.read()
        if rc != 0 or not out_mp4.is_file():
            raise RuntimeError(f"parallax encode failed (rc={rc}): {err.decode('utf-8', 'replace')[-400:]}")

    def render_parallax_sequence(
        self,
        keyframe_rgb: Any,
        parallax_spec: DepthPlaneParallaxSpec | None = None,
        *,
        num_frames: int = 48,
        fps: float = 24.0,
        on_twos: bool = True,
        depth_map: Any = None,
        fg_matte: Any = None,
        pan_px: float = 36.0,
        zoom_end: float = 1.06,
        out_mp4: str | Path | None = None,
        depth_model_path: str | Path | None = None,
        matte_model_path: str | Path | None = None,
        optics_spec: CameraOpticsSpec | None = None,
    ) -> StageExecutionReport:
        """Render the move and report honestly.

        Status is `executed_in_process` for frames only, `executed_local_subprocess` when an
        MP4 was encoded through ffmpeg, and `blocked_dependency` when a model, `onnxruntime`,
        `cv2` or ffmpeg is missing (the error text names what).
        """
        t0 = time.perf_counter()
        try:
            frames, meta = self.render_parallax_frames(
                keyframe_rgb,
                parallax_spec,
                num_frames=num_frames,
                fps=fps,
                on_twos=on_twos,
                depth_map=depth_map,
                fg_matte=fg_matte,
                pan_px=pan_px,
                zoom_end=zoom_end,
                depth_model_path=depth_model_path,
                matte_model_path=matte_model_path,
                optics_spec=optics_spec,
            )
            artifacts: dict[str, Any] = {"frame_count": len(frames)}
            status = "executed_in_process"
            if out_mp4 is not None:
                dst = Path(out_mp4)
                self._encode_mp4(frames, float(fps), dst)
                artifacts["output_mp4"] = dst.name
                status = "executed_local_subprocess"
        except (ImportError, FileNotFoundError) as exc:
            return StageExecutionReport(
                stage_id=STAGE_ID,
                status="blocked_dependency",
                backend_id="native_depth_parallax_onnx",
                artifacts={},
                metrics={"zero_http_daemons": True},
                error=f"{type(exc).__name__}: {exc}",
            )

        backend_id = "native_depth_parallax_onnx" if meta["used_onnx_model"] else "native_depth_parallax_injected"
        peak_rss = _peak_rss_mib()
        metrics: dict[str, Any] = {
            "eff_dps": float(meta["eff_dps"]),
            "unique_drawings": int(meta["unique_drawings"]),
            "frames_rendered": len(frames),
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "zero_http_daemons": True,
            "peak_rss_mib": None if peak_rss is None else round(peak_rss, 2),
            "fps": float(meta["fps"]),
            "on_twos": bool(meta["on_twos"]),
            "width": int(meta["width"]),
            "height": int(meta["height"]),
            "direction": str(meta["direction"]),
            "layer_speed_factors": dict(meta["layer_speed_factors"]),
            "shift_px_end": dict(meta["shift_px_end"]),
            "parallax_delta_px": float(meta["parallax_delta_px"]),
            "depth_source": str(meta["depth_source"]),
            "matte_source": str(meta["matte_source"]),
            "camera_movement": str(meta["camera_movement"]),
            "parallax_expected": bool(meta["parallax_expected"]),
            "bg_scale_end": float(meta["bg_scale_end"]),
            "fg_scale_end": float(meta["fg_scale_end"]),
            "fg_pan_px": float(meta["fg_pan_px"]),
            "bg_pan_px": float(meta["bg_pan_px"]),
        }
        return StageExecutionReport(
            stage_id=STAGE_ID,
            status=status,
            backend_id=backend_id,
            artifacts=artifacts,
            metrics=metrics,
            error="",
        )


__all__ = [
    "DEFAULT_LAYER_FACTORS",
    "DEPTH_REPO_ID",
    "MATTE_REPO_ID",
    "NativeDepthParallaxAnimator",
    "STAGE_ID",
]
