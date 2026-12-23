"""ONNX depth/matte inference mixin and helpers for 2.5D parallax rendering (Apache-2.0).

Zero heavy top-level imports (`numpy`, `cv2`, `onnxruntime`, `huggingface_hub` imported lazily).
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

DEPTH_REPO_ID = "onnx-community/depth-anything-v2-small"
MATTE_REPO_ID = "onnx-community/BiRefNet_lite-ONNX"
DEPTH_INPUT_SIZE = 518
MATTE_INPUT_SIZE = 1024
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_LAYER_FACTORS = {"far": 0.25, "mid": 0.60, "near": 1.0}
STAGE_ID = "stage_2_5d_parallax"

_DIRECTION_VECTORS: dict[str, tuple[float, float]] = {
    "forward": (1.0, 0.0), "right": (1.0, 0.0),
    "backward": (-1.0, 0.0), "left": (-1.0, 0.0),
    "up": (0.0, -1.0), "down": (0.0, 1.0),
}


def _peak_rss_mib() -> float | None:
    """Peak resident set size in MiB (stdlib first, psutil fallback; `None` if unavailable)."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class _Counters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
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
    except (OSError, AttributeError, ImportError, ValueError):
        try:
            import psutil

            return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
        except (ImportError, OSError, AttributeError):
            return None


def _smoothstep(np_mod: Any, x: Any, edge0: float, edge1: float) -> Any:
    t = np_mod.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class DepthMatteOnnxMixin:
    """Local-only ONNX model discovery and inference for depth + foreground matting."""

    _providers: list[str]
    _sessions: dict[str, Any]
    last_depth_model: str
    last_matte_model: str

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
        except (ImportError, OSError, ValueError, RuntimeError):
            return None
        return cls._find_onnx_in_snapshot(Path(snap))

    def locate_local_onnx_models(
        self,
        depth_model_path: str | Path | None = None,
        matte_model_path: str | Path | None = None,
    ) -> dict[str, Path | None]:
        """Find local ONNX files without network access (`local_files_only=True`)."""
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
        import numpy as np

        inp = session.get_inputs()[0]
        shape = list(getattr(inp, "shape", []) or [])
        height = shape[2] if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0 else fallback_hw
        width = shape[3] if len(shape) == 4 and isinstance(shape[3], int) and shape[3] > 0 else fallback_hw
        dtype = np.float16 if "float16" in str(getattr(inp, "type", "")) else np.float32
        return str(inp.name), int(height), int(width), dtype

    def _run_model(self, rgb: Any, model_path: Path, fallback_hw: int) -> Any:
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
                f"Depth-Anything-V2-Small ONNX not found locally; pass depth_model_path or cache {DEPTH_REPO_ID}"
            )
        h, w = np.asarray(rgb).shape[:2]
        depth = cv2.resize(self._run_model(rgb, Path(path), DEPTH_INPUT_SIZE), (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        lo, hi = float(depth.min()), float(depth.max())
        self.last_depth_model = Path(path).name
        return np.zeros((h, w), dtype=np.float32) if hi - lo < 1e-8 else ((depth - lo) / (hi - lo)).astype(np.float32)

    def estimate_foreground_matte(self, rgb: Any, model_path: str | Path | None = None) -> Any:
        """BiRefNet-Lite: `(H, W)` float32 foreground alpha in `[0, 1]`."""
        import cv2
        import numpy as np

        path = Path(model_path) if model_path else self.locate_local_onnx_models()["matte"]
        if path is None or not Path(path).is_file():
            raise FileNotFoundError(
                f"BiRefNet-Lite ONNX not found locally; pass matte_model_path or cache {MATTE_REPO_ID}"
            )
        h, w = np.asarray(rgb).shape[:2]
        raw = self._run_model(rgb, Path(path), MATTE_INPUT_SIZE)
        if float(raw.min()) < 0.0 or float(raw.max()) > 1.0:
            raw = 1.0 / (1.0 + np.exp(-np.clip(raw, -60.0, 60.0)))
        self.last_matte_model = Path(path).name
        return np.clip(cv2.resize(raw, (w, h), interpolation=cv2.INTER_CUBIC), 0.0, 1.0).astype(np.float32)


__all__ = [
    "DEFAULT_LAYER_FACTORS", "DEPTH_INPUT_SIZE", "DEPTH_REPO_ID",
    "DepthMatteOnnxMixin", "IMAGENET_MEAN", "IMAGENET_STD",
    "MATTE_INPUT_SIZE", "MATTE_REPO_ID", "STAGE_ID",
    "_DIRECTION_VECTORS", "_peak_rss_mib", "_smoothstep",
]
