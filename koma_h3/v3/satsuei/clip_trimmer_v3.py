# SPDX-License-Identifier: Apache-2.0
"""Executable Action-Match-Cut Trimmer: pure-NumPy slicing + lazy FFmpeg trim/concat builder."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
import json
import math
from pathlib import Path
import re
from typing import Any

__all__ = [
    "DEFAULT_AUDIO_SAMPLE_RATE",
    "DEFAULT_CONCAT_PROTOCOL_WHITELIST",
    "compute_movie_timescale",
    "trim_frames_numpy",
    "build_ffmpeg_trim_command",
    "build_ffmpeg_concat_manifest",
    "build_ffmpeg_concat_command",
    "execute_ffmpeg_trim_or_concat",
    "trim_and_concat_plan",
]

DEFAULT_AUDIO_SAMPLE_RATE = 48000
DEFAULT_CONCAT_PROTOCOL_WHITELIST = "file,pipe"
_UNSAFE_SCHEME_RE = re.compile(r"^(?:https?|ftp|rtmp|rtsp|concat|subfile|data):", re.IGNORECASE)
_DIGITS_RE = re.compile(r"(\d+)")


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


def _validate_media_path(path: str | Path, name: str) -> str:
    raw = str(path or "").strip()
    if not raw or any(ord(c) < 32 for c in raw) or _UNSAFE_SCHEME_RE.match(raw):
        raise ValueError(f"{name} must be a safe local file path, got {path!r}")
    return raw


def _natural_sort_key(item: str) -> tuple[Any, ...]:
    return tuple(int(tok) if tok.isdigit() else tok.lower() for tok in _DIGITS_RE.split(item))


def compute_movie_timescale(fps: float | int, sample_rate: int = DEFAULT_AUDIO_SAMPLE_RATE) -> int:
    """Compute exact `-movie_timescale lcm(sample_rate, fps)` for drift-free AV concat."""
    if isinstance(fps, bool) or not math.isfinite(float(fps)) or float(fps) <= 0.0:
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be a positive int, got {sample_rate!r}")
    fps_f = float(fps)
    fps_num = int(round(fps_f)) if abs(fps_f - round(fps_f)) < 1e-6 else Fraction(fps_f).limit_denominator(1001).numerator
    return int(math.lcm(int(sample_rate), max(1, fps_num)))


def trim_frames_numpy(
    frames: Any,
    *,
    trim_in_frames: int = 0,
    trim_out_frames: int = 0,
    target_out_frame: int | None = None,
) -> Any:
    """Slice a 4D frame tensor `[T,H,W,C]` or frame sequence without mutating source frames."""
    import numpy as np

    for val, label in ((trim_in_frames, "trim_in_frames"), (trim_out_frames, "trim_out_frames")):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{label} must be an integer >= 0")
    if isinstance(frames, np.ndarray):
        total = int(frames.shape[0])
        is_seq = False
    else:
        seq = list(frames)
        total = len(seq)
        is_seq = True
    if total < 1:
        raise ValueError("frames must be non-empty")
    if target_out_frame is not None and (isinstance(target_out_frame, bool) or not isinstance(target_out_frame, int)):
        raise ValueError("target_out_frame must be an integer or None")
    end = (total - trim_out_frames) if target_out_frame is None else target_out_frame
    if end > total or trim_in_frames >= end:
        raise ValueError(f"Invalid trim slice [{trim_in_frames}:{end}] for total_frames={total}")
    return seq[trim_in_frames:end].copy() if (is_seq and hasattr(seq, "copy")) else (list(seq[trim_in_frames:end]) if is_seq else frames[trim_in_frames:end].copy())


def build_ffmpeg_trim_command(
    input_path: str | Path,
    output_path: str | Path,
    *,
    trim_in_frames: int = 0,
    trim_out_frames: int = 0,
    total_frames: int | None = None,
    fps: float = 24.0,
    sample_rate: int = DEFAULT_AUDIO_SAMPLE_RATE,
    has_audio: bool = True,
    ffmpeg_bin: str = "ffmpeg",
    pixel_format: str = "yuv420p10le",
) -> list[str]:
    """Build deterministic frame-exact FFmpeg trim command with `-bf 0` and LCM timescale."""
    src = _validate_media_path(input_path, "input_path")
    dst = _validate_media_path(output_path, "output_path")
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (trim_in_frames, trim_out_frames)):
        raise ValueError("trim_in_frames and trim_out_frames must be ints >= 0")
    if trim_out_frames > 0 and total_frames is None:
        raise ValueError("total_frames is required when trim_out_frames > 0")
    timescale = compute_movie_timescale(fps, sample_rate)
    end_frame: int | None = None
    if total_frames is not None:
        if isinstance(total_frames, bool) or not isinstance(total_frames, int) or total_frames <= 0:
            raise ValueError("total_frames must be a positive int")
        end_frame = total_frames - trim_out_frames
        if trim_in_frames >= end_frame:
            raise ValueError(f"Trim removes entire clip: in={trim_in_frames}, end={end_frame}, total={total_frames}")
    vf = f"trim=start_frame={trim_in_frames}:end_frame={end_frame},setpts=PTS-STARTPTS" if end_frame is not None else f"trim=start_frame={trim_in_frames},setpts=PTS-STARTPTS"
    cmd = [str(ffmpeg_bin), "-hide_banner", "-y", "-protocol_whitelist", DEFAULT_CONCAT_PROTOCOL_WHITELIST, "-i", src, "-vf", vf]
    if has_audio:
        t_in = trim_in_frames / float(fps)
        af = f"atrim=start={t_in:.6f}:end={end_frame / float(fps):.6f},asetpts=PTS-STARTPTS" if end_frame is not None else f"atrim=start={t_in:.6f},asetpts=PTS-STARTPTS"
        cmd.extend(["-af", af])
    cmd.extend(["-bf", "0", "-movie_timescale", str(timescale), "-pix_fmt", str(pixel_format), "-movflags", "+faststart", dst])
    return cmd


def build_ffmpeg_concat_manifest(clip_paths: Sequence[str | Path], *, sort_numeric: bool = True) -> str:
    """Build numeric-ordered FFmpeg concat demuxer manifest with safe local paths only."""
    if not clip_paths:
        raise ValueError("clip_paths must be non-empty")
    cleaned = [_validate_media_path(p, "clip_paths[]") for p in clip_paths]
    ordered = sorted(cleaned, key=_natural_sort_key) if sort_numeric else cleaned
    lines = [f"file '{p.replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'" for p in ordered]
    return "\n".join(lines) + "\n"


def build_ffmpeg_concat_command(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Build `-c copy` concat command locked to `-protocol_whitelist file,pipe`."""
    manifest = _validate_media_path(manifest_path, "manifest_path")
    dst = _validate_media_path(output_path, "output_path")
    return [
        str(ffmpeg_bin), "-hide_banner", "-y",
        "-protocol_whitelist", DEFAULT_CONCAT_PROTOCOL_WHITELIST,
        "-f", "concat", "-safe", "0", "-i", manifest,
        "-c", "copy", "-movflags", "+faststart", dst,
    ]


def execute_ffmpeg_trim_or_concat(
    cmd: Sequence[str],
    *,
    runner: Callable[..., Any] | None = None,
    dry_run: bool = True,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Validate and optionally execute an FFmpeg trim/concat argv list (zero shell=True)."""
    argv = [str(x) for x in cmd]
    if not argv or "-protocol_whitelist" not in argv:
        raise ValueError("FFmpeg command must specify -protocol_whitelist file,pipe")
    idx = argv.index("-protocol_whitelist")
    if idx + 1 >= len(argv) or argv[idx + 1] != DEFAULT_CONCAT_PROTOCOL_WHITELIST:
        raise ValueError(f"-protocol_whitelist must be {DEFAULT_CONCAT_PROTOCOL_WHITELIST!r}")
    if dry_run:
        return _dump({"ok": True, "dry_run": True, "executed": False, "returncode": 0, "cmd": argv})
    if runner is None:
        import subprocess
        proc = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=float(timeout_s), shell=False)
    else:
        proc = runner(argv, timeout=float(timeout_s), shell=False)
    rc = int(getattr(proc, "returncode", 0))
    return _dump({"ok": rc == 0, "dry_run": False, "executed": True, "returncode": rc, "cmd": argv})


def trim_and_concat_plan(
    clips: Sequence[Mapping[str, Any]],
    *,
    manifest_path: str | Path = "concat_list.txt",
    output_path: str | Path = "master_cut.mp4",
    fps: float = 24.0,
    sample_rate: int = DEFAULT_AUDIO_SAMPLE_RATE,
    ffmpeg_bin: str = "ffmpeg",
) -> dict[str, Any]:
    """Produce deterministic per-clip trim commands, manifest text, and stream-copy concat command."""
    if not clips:
        raise ValueError("clips must be non-empty")
    trim_cmds: list[dict[str, Any]] = []
    trimmed_paths: list[str] = []
    for idx, c in enumerate(clips):
        cid = str(c.get("clip_id") or f"clip_{idx + 1:04d}")
        in_p = str(c["input_path"])
        out_p = str(c.get("output_path") or f"trimmed/{idx + 1:04d}_{cid}.mp4")
        cmd = build_ffmpeg_trim_command(
            in_p, out_p,
            trim_in_frames=int(c.get("trim_in_frames", 0)),
            trim_out_frames=int(c.get("trim_out_frames", 0)),
            total_frames=c.get("total_frames"),
            fps=fps, sample_rate=sample_rate,
            has_audio=bool(c.get("has_audio", True)),
            ffmpeg_bin=ffmpeg_bin,
        )
        trim_cmds.append({"clip_id": cid, "output_path": out_p, "cmd": cmd})
        trimmed_paths.append(out_p)
    manifest_text = build_ffmpeg_concat_manifest(trimmed_paths, sort_numeric=True)
    concat_cmd = build_ffmpeg_concat_command(manifest_path, output_path, ffmpeg_bin=ffmpeg_bin)
    return _dump({
        "schema_version": "1.0",
        "fps": float(fps),
        "sample_rate": int(sample_rate),
        "movie_timescale": compute_movie_timescale(fps, sample_rate),
        "trim_commands": trim_cmds,
        "concat_manifest": manifest_text,
        "concat_command": concat_cmd,
    })
