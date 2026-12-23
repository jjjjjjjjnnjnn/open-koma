"""CLI runner and optional ffmpeg/ffprobe subprocess wrappers for VIDEO.md probing (Apache-2.0)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from typing import Any, Mapping, Sequence

from koma_h3.reverse._probe_commands import build_dense_tiles_cmd, build_storyboard_grid_cmd
from koma_h3.reverse._probe_common import LICENSE_GUARD_TAG, sanitize_source_label
from koma_h3.reverse._probe_parsers import (
    extract_structural_priors,
    parse_ffprobe_json,
    parse_scene_cuts,
    parse_volumedetect_silencedetect,
)
from koma_h3.reverse._probe_render import render_video_md_scaffold


def _run_cmd(cmd: Sequence[str]) -> tuple[int, str, str]:
    proc = subprocess.run(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.returncode, proc.stdout, proc.stderr


def _locate_binary(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    if name == "ffmpeg":
        try:
            from koma_h3._compat.io_utils import find_ffmpeg
        except ImportError:
            return None
        fallback = find_ffmpeg()
        if fallback is not None:
            return str(fallback)
    return None


def _probe_media_cli(ffprobe_bin: str, video_path: str) -> dict[str, Any]:
    code, out, err = _run_cmd([
        ffprobe_bin,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        video_path,
    ])
    if code != 0:
        raise RuntimeError(f"ffprobe failed: {err.strip()}")
    meta = parse_ffprobe_json(out)
    meta["source_name"] = sanitize_source_label(os.path.basename(video_path))
    return meta


def _probe_audio_cli(ffmpeg_bin: str, video_path: str) -> dict[str, Any]:
    _, _, err = _run_cmd([
        ffmpeg_bin,
        "-v",
        "info",
        "-i",
        video_path,
        "-af",
        "volumedetect,silencedetect=noise=-35dB:d=0.45",
        "-f",
        "null",
        "-",
    ])
    return parse_volumedetect_silencedetect(err)


def _detect_cuts_cli(
    ffmpeg_bin: str,
    video_path: str,
    duration: float,
    *,
    threshold: float,
    min_shot_sec: float,
    fps: float,
) -> list[dict[str, Any]]:
    _, _, err = _run_cmd([
        ffmpeg_bin,
        "-i",
        video_path,
        "-filter:v",
        f"select='gt(scene,{threshold})',showinfo",
        "-f",
        "null",
        "-",
    ])
    return parse_scene_cuts(err, duration, min_shot_sec=min_shot_sec, fps=fps)


def _extract_shot_strip_cli(ffmpeg_bin: str, video_path: str, shot: Mapping[str, Any], out_jpg: str) -> None:
    s = float(shot["start"])
    e = float(shot["end"])
    dur = max(0.05, e - s)
    timestamps = (
        min(e, s + min(0.12, dur * 0.12)),
        s + dur * 0.50,
        max(s, e - min(0.12, dur * 0.12)),
    )
    tmp_dir = os.path.dirname(out_jpg)
    frame_paths: list[str] = []
    for k, ts in enumerate(timestamps, 1):
        fp = os.path.join(tmp_dir, f"_tmp_{shot['index']}_{k}.jpg")
        _run_cmd([
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-ss",
            f"{ts:.3f}",
            "-i",
            video_path,
            "-frames:v",
            "1",
            "-vf",
            "scale=480:-2",
            "-q:v",
            "3",
            fp,
        ])
        if os.path.exists(fp):
            frame_paths.append(fp)

    try:
        if len(frame_paths) == 3:
            _run_cmd([
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                frame_paths[0],
                "-i",
                frame_paths[1],
                "-i",
                frame_paths[2],
                "-filter_complex",
                "hstack=inputs=3",
                "-q:v",
                "3",
                out_jpg,
            ])
        elif frame_paths:
            shutil.copy2(frame_paths[0], out_jpg)
    finally:
        for fp in frame_paths:
            if os.path.exists(fp):
                os.remove(fp)


def _render_storyboard_cli(ffmpeg_bin: str, video_path: str, duration: float, out_jpg: str, max_frames: int = 20) -> None:
    cmd = build_storyboard_grid_cmd(video_path, out_jpg, duration, max_frames=max_frames)
    cmd[0] = ffmpeg_bin
    _run_cmd(cmd)


def _render_dense_tiles_cli(
    ffmpeg_bin: str,
    video_path: str,
    start_s: float,
    end_s: float,
    every_s: float,
    out_jpg: str,
) -> None:
    cmd = build_dense_tiles_cmd(video_path, start_s, end_s, out_jpg, every_s=every_s)
    cmd[0] = ffmpeg_bin
    _run_cmd(cmd)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m koma_h3.reverse.video_probe``."""
    parser = argparse.ArgumentParser(
        description="Clean-room VIDEO.md probe generating storyboard, shot strips, shots_manifest.json, and VIDEO.md."
    )
    parser.add_argument("video", help="Input reference video file path")
    parser.add_argument("-o", "--output", default="out/video_reverse", help="Output directory")
    parser.add_argument("--scene-threshold", type=float, default=0.30, help="ffmpeg scene cut threshold (default 0.30)")
    parser.add_argument("--min-shot", type=float, default=0.35, help="Minimum shot duration in seconds (default 0.35)")
    parser.add_argument("--tiles-start", type=float, default=None, help="Optional dense tile start time (seconds)")
    parser.add_argument("--tiles-end", type=float, default=None, help="Optional dense tile end time (seconds)")
    parser.add_argument("--tiles-every", type=float, default=0.1, help="Optional dense tile step (seconds)")
    args = parser.parse_args(argv)

    if not os.path.isfile(args.video):
        print(f"Error: input video not found: {sanitize_source_label(args.video)}", file=sys.stderr)
        return 1

    ffmpeg_bin = _locate_binary("ffmpeg")
    ffprobe_bin = _locate_binary("ffprobe")
    if ffmpeg_bin is None or ffprobe_bin is None:
        print("Error: ffmpeg and ffprobe are required for CLI media probing.", file=sys.stderr)
        return 2

    os.makedirs(args.output, exist_ok=True)
    if args.tiles_start is not None and args.tiles_end is not None:
        tile_out = os.path.join(args.output, f"tiles_{args.tiles_start:.1f}_{args.tiles_end:.1f}.jpg")
        _render_dense_tiles_cli(ffmpeg_bin, args.video, args.tiles_start, args.tiles_end, args.tiles_every, tile_out)
        print(f"Wrote dense tiles: {os.path.basename(tile_out)}")
        return 0

    shots_dir = os.path.join(args.output, "shots")
    os.makedirs(shots_dir, exist_ok=True)

    meta = _probe_media_cli(ffprobe_bin, args.video)
    audio = (
        _probe_audio_cli(ffmpeg_bin, args.video)
        if meta["has_audio"]
        else {"mean_volume_db": None, "max_volume_db": None, "silences": []}
    )
    shots = _detect_cuts_cli(
        ffmpeg_bin,
        args.video,
        meta["duration"],
        threshold=args.scene_threshold,
        min_shot_sec=args.min_shot,
        fps=meta["fps"],
    )

    _render_storyboard_cli(ffmpeg_bin, args.video, meta["duration"], os.path.join(args.output, "storyboard.jpg"))
    for sh in shots:
        _extract_shot_strip_cli(ffmpeg_bin, args.video, sh, os.path.join(shots_dir, f"shot_{sh['index']:03d}.jpg"))

    priors = extract_structural_priors(meta, shots, audio)
    manifest = {
        "schema_version": "1.0",
        "license_guard": LICENSE_GUARD_TAG,
        "metadata": meta,
        "audio": audio,
        "shots": shots,
        "structural_priors": priors,
    }
    manifest_path = os.path.join(args.output, "shots_manifest.json")
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

    videomd_text = render_video_md_scaffold(
        meta,
        shots,
        audio,
        source_label=meta["source_name"],
    )
    videomd_path = os.path.join(args.output, "VIDEO.md")
    with open(videomd_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(videomd_text)

    print(
        f"Probe complete: {meta['width']}x{meta['height']} @ {meta['fps']}fps, "
        f"{meta['duration']}s, {len(shots)} shots."
    )
    return 0
