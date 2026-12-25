"""Three-plane 2.5D depth-parallax renderer and MP4 encoder (Apache-2.0).

Zero heavy top-level imports (`numpy`, `cv2`, `onnxruntime` imported lazily inside methods).
"""

from __future__ import annotations

from collections.abc import Callable
import math
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

from koma_h3.contracts_types import CameraOpticsSpec, DepthPlaneParallaxSpec, StageExecutionReport
from koma_h3.runtime._parallax_onnx import (
    DEFAULT_LAYER_FACTORS,
    STAGE_ID,
    DepthMatteOnnxMixin,
    _DIRECTION_VECTORS,
    _peak_rss_mib,
    _smoothstep,
)


class NativeDepthParallaxAnimator(DepthMatteOnnxMixin):
    """Depth + matte driven three-plane parallax renderer (CPU, in-process)."""

    def __init__(self, *, providers: list[str] | None = None) -> None:
        self._providers = list(providers) if providers else ["CPUExecutionProvider"]
        self._sessions: dict[str, Any] = {}
        self.last_depth_model: str = ""
        self.last_matte_model: str = ""

    @staticmethod
    def _inpaint_far_plane(rgb: Any, hole_u8: Any) -> Any:
        import cv2
        import numpy as np

        h, w = rgb.shape[:2]
        if not bool(hole_u8.any()):
            return rgb
        scale = min(1.0, 640.0 / float(max(h, w)))
        if scale < 1.0:
            sw, sh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
            filled = cv2.inpaint(
                cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA),
                cv2.resize(hole_u8, (sw, sh), interpolation=cv2.INTER_NEAREST),
                5, cv2.INPAINT_TELEA,
            )
            filled = cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC)
        else:
            filled = cv2.inpaint(rgb, hole_u8, 5, cv2.INPAINT_TELEA)
        soft = cv2.GaussianBlur(hole_u8.astype(np.float32) / 255.0, (0, 0), 2.0)[..., None]
        return np.clip(rgb.astype(np.float32) * (1.0 - soft) + filled.astype(np.float32) * soft, 0.0, 255.0).astype(np.uint8)

    def _build_planes(self, rgb: Any, depth: Any, matte: Any, *, hole_dilate_px: int = 9) -> tuple[Any, Any, Any]:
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
        m = np.array([[scale, 0.0, (1.0 - scale) * cx + dx], [0.0, scale, (1.0 - scale) * cy + dy]], dtype=np.float32)
        return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT if constant_border else cv2.BORDER_REPLICATE)

    @staticmethod
    def _resolve_trajectory(spec: DepthPlaneParallaxSpec | None) -> tuple[dict[str, float], tuple[float, float], str]:
        if spec is None:
            return dict(DEFAULT_LAYER_FACTORS), _DIRECTION_VECTORS["forward"], "forward"
        near = float(spec.z_near_speed)
        factors = {"far": float(spec.z_far_speed) / near, "mid": float(spec.z_mid_speed) / near, "near": 1.0}
        return factors, _DIRECTION_VECTORS[spec.one_way_momentum_dir], spec.one_way_momentum_dir

    @staticmethod
    def _build_motion(
        factors: dict[str, float],
        vx: float,
        vy: float,
        pan: float,
        zoom: float,
        optics_spec: CameraOpticsSpec | None,
    ) -> tuple[dict[str, Callable[[float], tuple[float, float, float]]], str]:
        planes = ("far", "mid", "near")
        if optics_spec is None:
            return ({p: (lambda t, f=factors[p]: (-vx * pan * f * t, -vy * pan * f * t, 1.0 + (zoom - 1.0) * f * t)) for p in planes}, "default_pan")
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
                motion[p] = lambda t, f=f: (amp * f * math.sin(2.0 * math.pi * 1.7 * t + 0.3), amp * f * math.cos(2.0 * math.pi * 2.3 * t), 1.0)
            elif move == "track_lateral":
                motion[p] = lambda t, f=f: (-lateral_x * pan * f * t, 0.0, 1.0)
            elif move == "dolly_in":
                motion[p] = _dolly_in(p)
            elif move == "dolly_out":
                inner = _dolly_in(p)
                motion[p] = lambda t, inner=inner: inner(1.0 - t)
            else:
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
        range_hint: str | None = None,
    ) -> tuple[list[Any], dict[str, Any]]:
        """Render full uint8 RGB frame sequence plus JSON-safe metadata."""
        import cv2
        import numpy as np

        n, fps_f, pan, zoom = int(num_frames), float(fps), float(pan_px), float(zoom_end)
        if n < 1 or not (math.isfinite(fps_f) and fps_f > 0.0 and math.isfinite(pan) and math.isfinite(zoom) and zoom > 0.0):
            raise ValueError("Invalid render_parallax_frames numeric parameters.")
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
            hint = str(range_hint).lower() if range_hint is not None else ("unit_float" if np.issubdtype(rgb.dtype, np.floating) else "uint8")
            rgb = np.clip(rgb.astype(np.float32) * (255.0 if hint == "unit_float" else 1.0), 0.0, 255.0).astype(np.uint8)
        h0, w0 = rgb.shape[:2]
        h, w = h0 - (h0 % 2), w0 - (w0 % 2)
        if h < 2 or w < 2:
            raise ValueError("keyframe is too small")

        depth_source, matte_source, used_model = "injected", "injected", False
        if depth_map is None:
            depth, depth_source, used_model = self.estimate_depth_map(rgb, depth_model_path), "onnx", True
        else:
            depth = np.asarray(depth_map, dtype=np.float32)
        if depth.shape[:2] != (h0, w0):
            depth = cv2.resize(depth, (w0, h0), interpolation=cv2.INTER_LINEAR)
        if fg_matte is None:
            try:
                matte, matte_source, used_model = self.estimate_foreground_matte(rgb, matte_model_path), "onnx", True
            except FileNotFoundError:
                matte, matte_source = _smoothstep(np, depth, 0.62, 0.82), "depth_derived"
        else:
            matte = np.asarray(fg_matte, dtype=np.float32)
        if matte.shape[:2] != (h0, w0):
            matte = cv2.resize(matte, (w0, h0), interpolation=cv2.INTER_LINEAR)

        rgb, depth, matte = np.ascontiguousarray(rgb[:h, :w]), np.clip(depth[:h, :w], 0.0, 1.0).astype(np.float32), np.clip(matte[:h, :w], 0.0, 1.0).astype(np.float32)
        far_rgb, mid_alpha, near_alpha = self._build_planes(rgb, depth, matte)
        factors, (vx, vy), direction = self._resolve_trajectory(parallax_spec)
        motion, movement = self._build_motion(factors, vx, vy, pan, zoom, optics_spec)

        hold = 2 if on_twos else 1
        unique = (n + hold - 1) // hold
        rgb_f, far_f = rgb.astype(np.float32), far_rgb.astype(np.float32)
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
                alpha = self._warp(mid_alpha if plane == "mid" else near_alpha, dx, dy, s, constant_border=True)[..., None]
                canvas = canvas * (1.0 - alpha) + layer * alpha
            drawings.append(np.clip(np.rint(canvas), 0.0, 255.0).astype(np.uint8))

        frames = [drawings[min(i // hold, unique - 1)] for i in range(n)]
        start_pose, end_pose = {p: motion[p](0.0) for p in factors}, {p: motion[p](1.0) for p in factors}
        shift_end = {p: math.hypot(end_pose[p][0] - start_pose[p][0], end_pose[p][1] - start_pose[p][1]) for p in factors}
        scale_ratio = {p: max(0.05, end_pose[p][2]) / max(0.05, start_pose[p][2]) for p in factors}
        meta: dict[str, Any] = {
            "num_frames": n, "fps": fps_f, "on_twos": bool(on_twos), "unique_drawings": unique,
            "eff_dps": round(unique / (float(n) / fps_f), 4), "width": w, "height": h,
            "direction": direction, "layer_speed_factors": {k: round(v, 6) for k, v in factors.items()},
            "shift_px_end": {k: round(shift_end[k], 4) for k in factors},
            "parallax_delta_px": round(shift_end["near"] - shift_end["far"], 4),
            "camera_movement": movement, "parallax_expected": True if optics_spec is None else bool(optics_spec.parallax_expected),
            "bg_scale_end": round(scale_ratio["far"], 6), "fg_scale_end": round(scale_ratio["near"], 6),
            "fg_pan_px": round(shift_end["near"], 4), "bg_pan_px": round(shift_end["far"], 4),
            "zoom_end": zoom, "depth_source": depth_source, "matte_source": matte_source, "used_onnx_model": used_model,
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
        cmd = [str(ffmpeg), "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)]
        with tempfile.TemporaryFile() as err_fh:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_fh, shell=False)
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
        num_frames: int = 48, fps: float = 24.0, on_twos: bool = True,
        depth_map: Any = None, fg_matte: Any = None, pan_px: float = 36.0, zoom_end: float = 1.06,
        out_mp4: str | Path | None = None, depth_model_path: str | Path | None = None,
        matte_model_path: str | Path | None = None, optics_spec: CameraOpticsSpec | None = None,
    ) -> StageExecutionReport:
        """Render the move and return an honest `StageExecutionReport`."""
        t0 = time.perf_counter()
        try:
            frames, meta = self.render_parallax_frames(
                keyframe_rgb, parallax_spec, num_frames=num_frames, fps=fps, on_twos=on_twos,
                depth_map=depth_map, fg_matte=fg_matte, pan_px=pan_px, zoom_end=zoom_end,
                depth_model_path=depth_model_path, matte_model_path=matte_model_path, optics_spec=optics_spec,
            )
            artifacts: dict[str, Any] = {"frame_count": len(frames)}
            status = "executed_in_process"
            if out_mp4 is not None:
                dst = Path(out_mp4)
                self._encode_mp4(frames, float(fps), dst)
                artifacts["output_mp4"] = dst.name
                status = "executed_local_subprocess"
        except (ImportError, FileNotFoundError) as exc:
            return StageExecutionReport(stage_id=STAGE_ID, status="blocked_dependency", backend_id="native_depth_parallax_onnx", artifacts={}, metrics={"zero_http_daemons": True}, error=f"{type(exc).__name__}: {exc}")

        peak_rss = _peak_rss_mib()
        metrics = {
            "eff_dps": float(meta["eff_dps"]), "unique_drawings": int(meta["unique_drawings"]),
            "frames_rendered": len(frames), "elapsed_s": round(time.perf_counter() - t0, 4),
            "zero_http_daemons": True, "peak_rss_mib": None if peak_rss is None else round(peak_rss, 2),
            "fps": float(meta["fps"]), "on_twos": bool(meta["on_twos"]), "width": int(meta["width"]),
            "height": int(meta["height"]), "direction": str(meta["direction"]),
            "layer_speed_factors": dict(meta["layer_speed_factors"]), "shift_px_end": dict(meta["shift_px_end"]),
            "parallax_delta_px": float(meta["parallax_delta_px"]), "depth_source": str(meta["depth_source"]),
            "matte_source": str(meta["matte_source"]), "camera_movement": str(meta["camera_movement"]),
            "parallax_expected": bool(meta["parallax_expected"]), "bg_scale_end": float(meta["bg_scale_end"]),
            "fg_scale_end": float(meta["fg_scale_end"]), "fg_pan_px": float(meta["fg_pan_px"]), "bg_pan_px": float(meta["bg_pan_px"]),
        }
        return StageExecutionReport(
            stage_id=STAGE_ID, status=status,
            backend_id="native_depth_parallax_onnx" if meta["used_onnx_model"] else "native_depth_parallax_injected",
            artifacts=artifacts, metrics=metrics, error="",
        )


__all__ = ["NativeDepthParallaxAnimator"]
