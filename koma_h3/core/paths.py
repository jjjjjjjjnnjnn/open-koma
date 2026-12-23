"""Environment-aware path, FFmpeg, and CUDA probes (Apache-2.0, stdlib only).

Never imports `torch` or other heavy ML runtimes at module load or probe time.
"""

from __future__ import annotations

from collections.abc import Sequence
import ctypes.util
import glob
import importlib.util
import logging
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def resolve_studio_root(explicit: Path | str | None = None) -> Path:
    """Resolve the active open-koma studio root without hardcoded user paths."""
    if explicit is not None and str(explicit).strip():
        return Path(explicit).expanduser().resolve()
    for env_key in ("OPEN_KOMA_STUDIO_ROOT", "KOMA_STUDIO_ROOT"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            return Path(env_val).expanduser().resolve()
    repo_candidate = _PACKAGE_ROOT.parent
    if (repo_candidate / "config" / "taste_cliche_rules.json").is_file() or (
        repo_candidate / "pyproject.toml"
    ).is_file():
        return repo_candidate
    return Path.cwd()


def find_ffmpeg(extra_dirs: Sequence[Path | str] = ()) -> Path | None:
    """Locate an ffmpeg binary via env overrides, PATH, imageio-ffmpeg, or standard dirs."""
    for env_key in ("OPEN_KOMA_FFMPEG", "FFMPEG_BIN"):
        raw = os.environ.get(env_key, "").strip()
        if raw and Path(raw).expanduser().is_file():
            return Path(raw).expanduser()
    on_path = shutil.which("ffmpeg")
    if on_path and Path(on_path).is_file():
        return Path(on_path)
    for extra in extra_dirs:
        base = Path(extra).expanduser()
        for name in ("ffmpeg.exe", "ffmpeg"):
            cand = base / name if base.is_dir() else base
            if cand.is_file():
                return cand
    if importlib.util.find_spec("imageio_ffmpeg") is not None:
        try:
            import imageio_ffmpeg  # type: ignore[import-not-found]

            exe = imageio_ffmpeg.get_ffmpeg_exe()
            if exe and Path(str(exe)).is_file():
                return Path(str(exe))
        except (ImportError, OSError, RuntimeError, AttributeError) as exc:
            logging.getLogger(__name__).debug("imageio_ffmpeg lookup failed: %s", exc)
    patterns: list[str] = []
    comfy_root = os.environ.get("COMFYUI_ROOT", "").strip()
    if comfy_root:
        patterns.append(str(Path(comfy_root) / "python_embeded/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg*.exe"))
    if os.name == "nt":
        patterns.append(str(Path.home() / "AppData/Local/ms-playwright/ffmpeg*/ffmpeg-win64.exe"))
        patterns.extend(["C:/ffmpeg/bin/ffmpeg.exe", "C:/Program Files/ffmpeg/bin/ffmpeg.exe", "C:/ProgramData/chocolatey/bin/ffmpeg.exe"])
    else:
        patterns.extend(["/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"])
    for pat in patterns:
        matches = sorted(glob.glob(pat)) if any(ch in pat for ch in "*?[") else [pat]
        for match in reversed(matches):
            if Path(match).is_file():
                return Path(match)
    return None


def probe_cuda_runtime(*, timeout_s: float = 5.0) -> dict[str, Any]:
    """Probe CUDA driver and GPUs via nvidia-smi/ctypes without importing torch."""
    cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    cuda_disabled = cuda_env is not None and cuda_env.strip() in ("-1", "")
    nvidia_smi = shutil.which("nvidia-smi")
    driver_lib = ctypes.util.find_library("nvcuda") or ctypes.util.find_library("cuda")
    info: dict[str, Any] = {
        "torch_cuda_called": False,
        "cuda_visible_devices": cuda_env,
        "cuda_visible_devices_disabled": cuda_disabled,
        "nvidia_smi_found": nvidia_smi is not None,
        "cuda_driver_lib_found": bool(driver_lib),
        "gpu_detected": False,
        "gpus": [],
        "note": "",
    }
    if not nvidia_smi:
        info["note"] = "nvidia-smi not found on PATH; GPU probe skipped (zero torch.cuda call)."
        return info
    try:
        proc = subprocess.run(
            [nvidia_smi, "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", timeout=float(timeout_s), check=False,
        )
    except Exception as exc:
        info["note"] = f"nvidia-smi probe failed: {type(exc).__name__}"
        return info
    if proc.returncode != 0:
        info["note"] = f"nvidia-smi exited with code {proc.returncode}"
        return info
    gpus: list[dict[str, Any]] = []
    for raw_line in (proc.stdout or "").splitlines():
        parts = [p.strip() for p in raw_line.strip().split(",")]
        if len(parts) < 4:
            continue
        try:
            total_mib: float | None = float(parts[1])
            free_mib: float | None = float(parts[2])
        except ValueError:
            total_mib = free_mib = None
        gpus.append({"name": parts[0], "memory_total_mib": total_mib, "memory_free_mib": free_mib, "driver_version": parts[3]})
    info["gpus"] = gpus
    info["gpu_detected"] = bool(gpus)
    if cuda_disabled:
        info["note"] = "Hardware GPU reported by nvidia-smi, but CUDA_VISIBLE_DEVICES disables CUDA for this process."
    elif gpus:
        info["note"] = "Detected via nvidia-smi without importing torch or calling torch.cuda."
    else:
        info["note"] = "nvidia-smi returned no GPU rows."
    return info


__all__ = ["find_ffmpeg", "probe_cuda_runtime", "resolve_studio_root"]
