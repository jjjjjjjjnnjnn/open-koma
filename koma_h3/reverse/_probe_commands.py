"""Pure ffmpeg command-list builders for VIDEO.md contact sheets and scrubbing (Apache-2.0)."""

from __future__ import annotations

import math

from koma_h3.reverse._probe_common import _safe_float


def build_storyboard_grid_cmd(
    video_path: str,
    out_jpg: str,
    duration: float,
    *,
    max_frames: int = 20,
    cols: int = 4,
    scale_width: int = 420,
) -> list[str]:
    """Build an ffmpeg command list rendering an overview grid contact sheet."""
    dur = max(0.5, _safe_float(duration, 0.5))
    n = min(max(1, int(max_frames)), max(6, int(math.ceil(dur / 1.5))))
    c = max(1, int(cols))
    rows = int(math.ceil(n / float(c)))
    fps_sample = max(0.1, n / dur)
    w = max(64, int(scale_width))
    return [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps_sample:.4f},scale={w}:-2,tile={c}x{rows}",
        "-frames:v",
        "1",
        "-q:v",
        "3",
        str(out_jpg),
    ]


def build_shot_triptych_cmd(
    video_path: str,
    start_s: float,
    end_s: float,
    out_jpg: str,
    *,
    scale_width: int = 480,
) -> list[str]:
    """Build an ffmpeg command extracting first/mid/last frames tiled horizontally."""
    s = max(0.0, _safe_float(start_s, 0.0))
    e = max(s + 0.05, _safe_float(end_s, s + 0.05))
    dur = e - s
    t1 = min(e, s + min(0.12, dur * 0.12))
    t2 = s + dur * 0.50
    t3 = max(s, e - min(0.12, dur * 0.12))
    w = max(64, int(scale_width))
    return [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{t1:.3f}",
        "-i",
        str(video_path),
        "-ss",
        f"{t2:.3f}",
        "-i",
        str(video_path),
        "-ss",
        f"{t3:.3f}",
        "-i",
        str(video_path),
        "-filter_complex",
        f"[0:v]frames=1,scale={w}:-2[v0];"
        f"[1:v]frames=1,scale={w}:-2[v1];"
        f"[2:v]frames=1,scale={w}:-2[v2];"
        "[v0][v1][v2]hstack=inputs=3[out]",
        "-map",
        "[out]",
        "-frames:v",
        "1",
        "-q:v",
        "3",
        str(out_jpg),
    ]


def build_dense_tiles_cmd(
    video_path: str,
    start_s: float,
    end_s: float,
    out_jpg: str,
    *,
    every_s: float = 0.08,
    scale_width: int = 384,
) -> list[str]:
    """Build an ffmpeg dense contact-sheet command for 0.05-0.1s reveal inspection."""
    s = max(0.0, _safe_float(start_s, 0.0))
    e = max(s + 0.05, _safe_float(end_s, s + 0.1))
    dur = e - s
    step = max(0.03, min(1.0, _safe_float(every_s, 0.08)))
    count = max(1, int(math.ceil(dur / step)))
    cols = min(5, count)
    rows = int(math.ceil(count / float(cols)))
    fps_val = 1.0 / step
    w = max(64, int(scale_width))
    return [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{s:.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps_val:.4f},scale={w}:-2,tile={cols}x{rows}",
        "-frames:v",
        "1",
        "-q:v",
        "3",
        str(out_jpg),
    ]


def build_whitelist_scrub_cmd(
    src: str,
    dst: str,
    *,
    video_codec: str = "copy",
    audio_codec: str = "copy",
) -> list[str]:
    """Build an ffmpeg whitelist stream-copy metadata-scrub command."""
    return [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        "-map_metadata",
        "-1",
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c:v",
        str(video_codec),
        "-c:a",
        str(audio_codec),
        str(dst),
    ]
