# SPDX-License-Identifier: Apache-2.0
"""Stage-1.5 free CPU/FFmpeg animatic gate, SVG 180-axis map & 3-style still gate.

Pure stdlib at import time; delegates FFmpeg lookup strictly to `koma_h3.core.paths.find_ffmpeg()`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import html
import json
from pathlib import Path
import subprocess
import time
from typing import Any

from koma_h3.core.paths import find_ffmpeg
from koma_h3.timing.subshot_composer import (
    ComposedSubShot,
    ComposedTimeline,
    build_unified_shot_dialogue_guide,
    compose_subshots_from_director_ir,
)

_AXIS_BRIDGE_SCALES = frozenset({"OTS", "EWS", "WS", "ESTABLISHING"})
_PALETTE_HEX = ("243447", "2E4A52", "3D314A", "2F3E46", "4A3B32", "1F3A3D")


def _axis_polarity(eyeline_axis: str) -> str:
    low = str(eyeline_axis or "").strip().lower()
    if "left_to_right" in low or low == "l2r":
        return "left_to_right"
    if "right_to_left" in low or low == "r2l":
        return "right_to_left"
    return "neutral"


def _normalize_shots_for_svg(shots: Sequence[ComposedSubShot | Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(shots):
        d = item.to_dict() if isinstance(item, ComposedSubShot) else dict(item)
        if d.get("kind") == "ma_gap":
            continue
        rows.append({
            "shot_id": str(d.get("subshot_id") or d.get("shot_id") or d.get("block_id") or f"shot_{idx + 1:02d}"),
            "scene_id": str(d.get("scene_id") or "scene_01"),
            "eyeline_axis": str(d.get("eyeline_axis") or "left_to_right_180"),
            "framing": str(d.get("framing") or d.get("shot_scale") or "MCU").split()[0].upper(),
            "camera_movement": str(d.get("camera_movement") or d.get("camera_move_slug") or "static"),
            "speaker_id": str(d.get("speaker_id") or "A"),
            "duration_s": float(d.get("duration_s") or 0.0),
        })
    return rows


def render_overhead_180_axis_svg(
    shots: Sequence[ComposedSubShot | Mapping[str, Any]],
    *,
    width: int = 960,
    height: int = 360,
    title: str = "180-Degree Axis Overhead Blocking Map",
) -> tuple[str, dict[str, Any]]:
    """Render deterministic stdlib SVG overhead 180-axis map and flag crossings."""
    w, h = max(480, int(width)), max(260, int(height))
    rows = _normalize_shots_for_svg(shots)
    axis_y = h // 2
    crossings: list[dict[str, Any]] = []
    crossed_indices: set[int] = set()
    for i in range(1, len(rows)):
        prev, curr = rows[i - 1], rows[i]
        if prev["scene_id"] != curr["scene_id"]:
            continue
        pp, cp = _axis_polarity(prev["eyeline_axis"]), _axis_polarity(curr["eyeline_axis"])
        if pp == "neutral" or cp == "neutral" or pp == cp:
            continue
        if prev["framing"] in _AXIS_BRIDGE_SCALES or curr["framing"] in _AXIS_BRIDGE_SCALES:
            continue
        crossed_indices.add(i)
        crossings.append({
            "from_index": i - 1, "to_index": i,
            "from_shot": prev["shot_id"], "to_shot": curr["shot_id"],
            "from_axis": prev["eyeline_axis"], "to_axis": curr["eyeline_axis"],
            "reason": "unmotivated_180_axis_crossing",
        })

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{html.escape(title, quote=True)}">',
        '<rect width="100%" height="100%" fill="#10151C"/>',
        f'<text x="24" y="30" fill="#E8EEF5" font-family="sans-serif" font-size="16" font-weight="600">{html.escape(title, quote=True)}</text>',
        f'<line x1="60" y1="{axis_y}" x2="{w - 60}" y2="{axis_y}" stroke="#6C8AA8" stroke-width="2" stroke-dasharray="8,6"/>',
        f'<text x="64" y="{axis_y - 10}" fill="#9BB3CC" font-family="sans-serif" font-size="11">180-DEGREE LINE OF ACTION</text>',
        f'<circle cx="{int(w * 0.22)}" cy="{axis_y}" r="14" fill="#2A7B88" stroke="#E8EEF5" stroke-width="1.5"/>',
        f'<text x="{int(w * 0.22)}" y="{axis_y + 4}" text-anchor="middle" fill="#FFFFFF" font-family="sans-serif" font-size="11">A</text>',
        f'<circle cx="{int(w * 0.78)}" cy="{axis_y}" r="14" fill="#B56E3A" stroke="#E8EEF5" stroke-width="1.5"/>',
        f'<text x="{int(w * 0.78)}" y="{axis_y + 4}" text-anchor="middle" fill="#FFFFFF" font-family="sans-serif" font-size="11">B</text>',
    ]
    n = max(1, len(rows))
    pts: list[tuple[int, int]] = []
    for i, row in enumerate(rows):
        pol = _axis_polarity(row["eyeline_axis"])
        cx = int(120 + (w - 240) * (i / float(max(1, n - 1)))) if n > 1 else w // 2
        cy = axis_y + (92 if pol != "right_to_left" else -92)
        if pol == "neutral":
            cy = axis_y + 62
        pts.append((cx, cy))
        is_bad = i in crossed_indices
        color = "#D9382E" if is_bad else "#4FB3A9"
        cone_y = axis_y + (16 if cy > axis_y else -16)
        parts.append(f'<polygon points="{cx},{cy} {cx - 24},{cone_y} {cx + 24},{cone_y}" fill="{color}" fill-opacity="0.22"/>')
        parts.append(f'<circle cx="{cx}" cy="{cy}" r="11" fill="{color}" stroke="#FFFFFF" stroke-width="1.5"/>')
        parts.append(f'<text x="{cx}" y="{cy + 4}" text-anchor="middle" fill="#FFFFFF" font-family="sans-serif" font-size="10">C{i + 1}</text>')
        lbl_y = cy + (26 if cy > axis_y else -20)
        parts.append(f'<text x="{cx}" y="{lbl_y}" text-anchor="middle" fill="#D5DFEA" font-family="sans-serif" font-size="10">{html.escape(row["framing"], quote=True)} {row["duration_s"]:.1f}s</text>')
        if is_bad:
            parts.append(f'<text x="{cx}" y="{lbl_y + (14 if cy > axis_y else -13)}" text-anchor="middle" fill="#FF8A80" font-family="sans-serif" font-size="10" font-weight="700">AXIS CROSSING</text>')
    for i in range(1, len(pts)):
        x0, y0 = pts[i - 1]
        x1, y1 = pts[i]
        stroke = "#D9382E" if i in crossed_indices else "#4FB3A9"
        dash = ' stroke-dasharray="5,4"' if i in crossed_indices else ""
        parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="{stroke}" stroke-width="2"{dash}/>')

    status_color = "#D9382E" if crossings else "#4FB3A9"
    status_text = f"FLAGGED: {len(crossings)} axis crossing(s)" if crossings else "OK: 180-degree axis preserved"
    parts.append(f'<text x="{w - 24}" y="30" text-anchor="end" fill="{status_color}" font-family="sans-serif" font-size="12" font-weight="700">{html.escape(status_text, quote=True)}</text>')
    parts.append("</svg>")
    report = {
        "valid": not crossings,
        "shot_count": len(rows),
        "crossing_count": len(crossings),
        "crossings": crossings,
        "defect_codes": [] if not crossings else ["axis_180_flip"],
    }
    return "\n".join(parts) + "\n", report


def evaluate_style_frame_gate(
    style_candidates: Sequence[Mapping[str, Any]],
    *,
    selected_style_id: str = "",
) -> dict[str, Any]:
    """Optional 3-style still-frame gate hook before Stage-2 diffusion spend."""
    cands = [dict(c) for c in style_candidates]
    if not cands:
        return {
            "enabled": False, "status": "skipped", "gate_passed": True,
            "required_before_stage2": False, "candidate_count": 0,
            "exact_three_pack": False, "selected_style_id": "", "candidates": [],
        }
    ids = [str(c.get("style_id") or "").strip() for c in cands]
    if any(not sid for sid in ids):
        raise ValueError("Each style candidate must specify a non-empty style_id")
    if len(set(ids)) != len(ids):
        raise ValueError("style_candidates contain duplicate style_id values")
    sel = str(selected_style_id or "").strip()
    if sel and sel not in ids:
        raise ValueError(f"selected_style_id {sel!r} not found in style_candidates {ids}")
    passed = bool(sel)
    return {
        "enabled": True,
        "status": "approved" if passed else "awaiting_selection",
        "gate_passed": passed,
        "required_before_stage2": True,
        "candidate_count": len(cands),
        "exact_three_pack": len(cands) == 3,
        "selected_style_id": sel,
        "candidates": cands,
    }


def _ensure_timeline(timeline_or_ir: Any) -> ComposedTimeline:
    if isinstance(timeline_or_ir, ComposedTimeline):
        return timeline_or_ir
    return compose_subshots_from_director_ir(timeline_or_ir)


def _render_animatic_ffmpeg(
    ffmpeg_path: Path, timeline: ComposedTimeline, guide_wav_path: Path, out_mp4: Path, *, width: int, height: int, timeout_s: float = 30.0,
) -> tuple[bool, str]:
    subshots = list(timeline.subshots)
    if not subshots:
        return False, "empty_timeline"
    cmd: list[str] = [str(ffmpeg_path), "-y", "-loglevel", "error"]
    filter_parts: list[str] = []
    inputs_count = 0
    for idx, ss in enumerate(subshots):
        dur = max(0.04, float(ss.duration_s))
        if ss.still_image_path and Path(ss.still_image_path).is_file():
            cmd.extend(["-loop", "1", "-t", f"{dur:.4f}", "-i", str(ss.still_image_path)])
            filter_parts.append(f"[{inputs_count}:v]scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,fps={timeline.fps},format=yuv420p,setsar=1[v{idx}]")
        else:
            hex_c = "0E1116" if ss.kind == "ma_gap" else _PALETTE_HEX[idx % len(_PALETTE_HEX)]
            cmd.extend(["-f", "lavfi", "-i", f"color=c=0x{hex_c}:s={width}x{height}:d={dur:.4f}:r={timeline.fps}"])
            filter_parts.append(f"[{inputs_count}:v]format=yuv420p,setsar=1[v{idx}]")
        inputs_count += 1
    audio_idx = inputs_count
    if guide_wav_path.is_file():
        cmd.extend(["-i", str(guide_wav_path)])
    else:
        cmd.extend(["-f", "lavfi", "-i", f"anullsrc=channel_layout=mono:sample_rate=48000:d={max(0.1, timeline.total_duration_s):.4f}"])
    concat_in = "".join(f"[v{i}]" for i in range(len(subshots)))
    filter_parts.append(f"{concat_in}concat=n={len(subshots)}:v=1:a=0[vout]")
    cmd.extend([
        "-filter_complex", ";".join(filter_parts),
        "-map", "[vout]", "-map", f"{audio_idx}:a",
        "-c:v", "libx264", "-preset", "ultrafast", "-tune", "stillimage", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(out_mp4),
    ])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=float(timeout_s), check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"ffmpeg_exec_failed:{type(exc).__name__}"
    if proc.returncode != 0 or not out_mp4.is_file():
        return False, f"ffmpeg_exit_{proc.returncode}:{(proc.stderr or '').strip()[:160]}"
    return True, ""


def run_stage15_animatic_gate(
    timeline_or_ir: Any,
    *,
    out_dir: Path | str,
    dry_run: bool = False,
    ffmpeg_bin: Path | str | None = None,
    width: int = 640,
    height: int = 360,
    style_candidates: Sequence[Mapping[str, Any]] = (),
    selected_style_id: str = "",
    render_video: bool = True,
) -> dict[str, Any]:
    """Run Stage-1.5 animatic gate producing manifest, SVG axis map, guide WAV & optional MP4."""
    t0 = time.perf_counter()
    timeline = _ensure_timeline(timeline_or_ir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    w, h = max(160, (int(width) // 2) * 2), max(120, (int(height) // 2) * 2)

    svg_text, axis_report = render_overhead_180_axis_svg(timeline.subshots, title=f"{timeline.title} — 180-Axis Map")
    svg_file = out_path / "overhead_180_axis_map.svg"
    svg_file.write_bytes(svg_text.encode("utf-8"))

    style_gate = evaluate_style_frame_gate(style_candidates, selected_style_id=selected_style_id)
    style_file = ""
    if style_gate["enabled"]:
        sf = out_path / "style_gate_manifest.json"
        sf.write_bytes((json.dumps(style_gate, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        style_file = str(sf)

    ma_gaps = [(s.start_s, s.end_s) for s in timeline.subshots if s.kind == "ma_gap"]
    guide_wav_file = out_path / "unified_dialogue_guide.wav"
    guide_spec = build_unified_shot_dialogue_guide(
        timeline.subshots,
        shot_duration_s=timeline.total_duration_s,
        out_wav_path=guide_wav_file if not dry_run else None,
        ma_gaps=ma_gaps,
    )

    ff_path = Path(ffmpeg_bin) if ffmpeg_bin is not None else find_ffmpeg()
    video_rendered = False
    mp4_path_str = ""
    fallback_reason = ""
    if dry_run:
        fallback_reason = "dry_run"
    elif not render_video:
        fallback_reason = "render_disabled"
    elif ff_path is None or not ff_path.is_file():
        fallback_reason = "ffmpeg_not_found"
    else:
        mp4_candidate = out_path / "animatic_stage15.mp4"
        ok, err = _render_animatic_ffmpeg(ff_path, timeline, guide_wav_file, mp4_candidate, width=w, height=h)
        if ok:
            video_rendered = True
            mp4_path_str = str(mp4_candidate)
        else:
            fallback_reason = err

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    manifest: dict[str, Any] = {
        "schema_version": "2.0",
        "stage": "stage_1_5_animatic",
        "timeline_id": timeline.timeline_id,
        "title": timeline.title,
        "mode": "ffmpeg_rendered" if video_rendered else "manifest_fallback",
        "fallback_reason": fallback_reason,
        "dry_run": bool(dry_run),
        "ffmpeg_available": bool(ff_path is not None and ff_path.is_file()),
        "video_rendered": video_rendered,
        "animatic_mp4_path": mp4_path_str,
        "svg_map_path": str(svg_file),
        "style_gate_path": style_file,
        "unified_guide_wav_path": guide_spec["output_wav_path"],
        "unified_guide_rule": guide_spec["single_guide_rule"],
        "fps": timeline.fps,
        "total_frames": timeline.total_frames,
        "total_duration_s": round(timeline.total_duration_s, 6),
        "pacing_cv": timeline.pacing_cv,
        "clipped_turns_count": timeline.clipped_turns_count,
        "ma_gap_count": timeline.ma_gap_count,
        "visible_mouth_desync_count": timeline.visible_mouth_desync_count,
        "axis_report": axis_report,
        "axis_valid": bool(axis_report["valid"]),
        "style_gate": style_gate,
        "elapsed_ms": elapsed_ms,
        "within_10s_target": elapsed_ms < 10000.0,
        "passed": bool(style_gate["gate_passed"] and timeline.clipped_turns_count == 0 and timeline.visible_mouth_desync_count == 0),
        "clips": [s.to_dict() for s in timeline.subshots],
    }
    manifest_file = out_path / "animatic_manifest.json"
    manifest["manifest_path"] = str(manifest_file)
    manifest_file.write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    return manifest


__all__ = [
    "evaluate_style_frame_gate",
    "render_overhead_180_axis_svg",
    "run_stage15_animatic_gate",
]
