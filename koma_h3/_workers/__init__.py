"""Isolated subprocess worker package invoked via `python -X utf8 -B -m koma_h3._workers.<name>`.

Apache-2.0. Eliminates inline Python-in-string worker blobs while keeping heavy ML imports
strictly inside worker execution functions.
"""

from __future__ import annotations

from pathlib import Path

VALID_WORKER_MODULES: tuple[str, ...] = (
    "tts_worker",
    "voxcpm2_worker",
    "upscale_worker",
)


def build_worker_command(python_exe: Path | str, module_name: str, job_path: Path | str) -> list[str]:
    """Build a safe argv command running `koma_h3._workers.<module_name>` without `-c`."""
    mod = str(module_name or "").strip()
    if mod not in VALID_WORKER_MODULES:
        raise ValueError(f"Unknown worker module {module_name!r}; expected one of {VALID_WORKER_MODULES}")
    return [str(python_exe), "-X", "utf8", "-B", "-m", f"koma_h3._workers.{mod}", str(job_path)]


__all__ = ["VALID_WORKER_MODULES", "build_worker_command"]
