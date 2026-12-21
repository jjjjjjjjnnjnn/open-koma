"""Safe filesystem, FFmpeg discovery, and deterministic strict JSON I/O."""

from __future__ import annotations

from contextlib import contextmanager
import glob
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterator


def find_ffmpeg() -> Path | None:
    """Locate ffmpeg executable from PATH or Playwright local cache."""
    on_path = shutil.which("ffmpeg")
    if on_path:
        return Path(on_path)
    candidates = sorted(
        glob.glob(str(Path.home() / "AppData" / "Local" / "ms-playwright" / "ffmpeg*" / "ffmpeg-win64.exe"))
    )
    for raw in reversed(candidates):
        p = Path(raw)
        if p.is_file():
            return p
    return None


@contextmanager
def ascii_temp_dir(prefix: str = "koma_") -> Iterator[Path]:
    """Yield a temporary pure-ASCII directory and clean it up afterwards."""
    with tempfile.TemporaryDirectory(prefix=prefix) as tmp:
        yield Path(tmp)


def safe_save_image(img: Any, dst: Path, **kwargs: Any) -> Path:
    """Save image via PIL ensuring parent directory exists."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(dst), **kwargs)
    return dst


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {token}")


def load_json_strict(path: Path) -> Any:
    """Load strict RFC-8259 JSON rejecting NaN/Infinity constants."""
    text = Path(path).read_text(encoding="utf-8")
    return json.loads(text, parse_constant=_reject_nonfinite)


def write_json_deterministic(path: Path, data: Any) -> Path:
    """Write deterministic UTF-8 (no BOM, LF) strict RFC-8259 JSON."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    dst.write_text(payload, encoding="utf-8", newline="\n")
    return dst
