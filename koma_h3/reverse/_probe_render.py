"""VIDEO.md scaffold and layered sub-document bundle renderers (Apache-2.0)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from koma_h3.reverse._probe_common import (
    AI_EDIT_KINDS_7,
    LICENSE_GUARD_TAG,
    TRANSITION_KINDS_10,
    VISUAL_TAXONOMY_11,
    _format_timestamp,
    _safe_float,
    _safe_int,
    _sanitize_text_value,
    _shot_timing,
    _unpack_probe_context,
    sanitize_source_label,
)
from koma_h3.reverse._probe_evidence import evaluate_provenance_evidence
from koma_h3.reverse._probe_parsers import extract_structural_priors


def render_video_md_scaffold(
    metadata: Mapping[str, Any],
    shots: Sequence[Mapping[str, Any]],
    audio_stats: Mapping[str, Any],
    *,
    source_label: str = "reference_clip",
) -> str:
    """Render an open VIDEO.md starter scaffold strictly tagged ideas_only_do_not_copy."""
    safe_label = sanitize_source_label(source_label)
    duration = round(max(0.0, _safe_float(metadata.get("duration"), 0.0)), 3)
    width = max(0, _safe_int(metadata.get("width"), 0))
    height = max(0, _safe_int(metadata.get("height"), 0))
    fps = _safe_float(metadata.get("fps"), 30.0)
    if fps <= 0.0:
        fps = 30.0
    total_frames = _safe_int(metadata.get("total_frames_est"), int(round(duration * fps)))
    video_codec = _sanitize_text_value(metadata.get("video_codec") or "unknown")
    pix_fmt = _sanitize_text_value(metadata.get("pix_fmt") or "unknown")
    bitrate_kbps = round(max(0.0, _safe_float(metadata.get("bitrate_kbps"), 0.0)), 1)
    has_audio = bool(metadata.get("has_audio", False))
    audio_codec = metadata.get("audio_codec")
    audio_sr = metadata.get("audio_sample_rate")
    audio_ch = metadata.get("audio_channels")
    transcoded_hints = [_sanitize_text_value(h) for h in (metadata.get("transcoded_hints") or ())]
    aigc_hints = [_sanitize_text_value(h) for h in (metadata.get("aigc_hints") or ())]

    mean_db = audio_stats.get("mean_volume_db")
    max_db = audio_stats.get("max_volume_db")
    silences = list(audio_stats.get("silences") or ())

    hints: list[str] = []
    if transcoded_hints:
        hints.append(
            f"Platform transcode marker(s): {', '.join(transcoded_hints)} "
            "(sensor noise evidence invalidated; rely on cadence and visual review)."
        )
    if aigc_hints:
        hints.append(f"AIGC metadata key(s): {', '.join(aigc_hints)}.")
    if fps >= 48.0:
        hints.append(f"High frame rate ({fps:.3f} fps): check native live-action vs sharp code render.")
    elif abs(fps - 24.0) < 0.6:
        hints.append("24 fps source rate: common for AI video, 3D CG, film, or cel animation.")

    audio_summary = (
        f"present ({_sanitize_text_value(audio_codec)}, {audio_sr} Hz, {audio_ch} ch)"
        if has_audio
        else "none"
    )
    if mean_db is not None:
        audio_summary += f"; mean {mean_db} dB / max {max_db} dB"

    lines = [
        "---",
        f"source_label: {safe_label}",
        f"duration_sec: {duration}",
        f"resolution: {width}x{height}",
        f"fps: {round(fps, 3)}",
        f"shots_detected: {len(shots)}",
        f"has_audio: {str(has_audio).lower()}",
        f"audio_mean_db: {mean_db if mean_db is not None else 'null'}",
        f"license_guard: {LICENSE_GUARD_TAG}",
        "review_status: pending_visual_review",
        "---",
        "",
        f"# VIDEO.md — `{safe_label}` Structural Breakdown Scaffold",
        "",
        f"> **License Guard (`{LICENSE_GUARD_TAG}`):** Extract structural pacing, "
        "camera rhythm, and taxonomy priors only. Do not copy pixels, dialogue, "
        "identities, or protected brand assets from the source clip.",
        "",
        "## 1. Technical Metadata & Deterministic Hints",
        "",
        f"- **Resolution / FPS / Duration:** `{width}x{height}` @ `{round(fps, 3)} fps`, `{duration}s` (~`{total_frames}` frames)",
        f"- **Codec / Bitrate:** `{video_codec}` (`{pix_fmt}`), `{bitrate_kbps} kbps`",
        f"- **Audio:** {audio_summary}",
        f"- **Silence windows detected:** `{len(silences)}`",
    ]
    for hint in hints:
        lines.append(f"- **Hint:** {hint}")

    lines.extend([
        "",
        "## 2. Package Map",
        "",
        "| Path | Purpose |",
        "|---|---|",
        "| `storyboard.jpg` | Uniform overview grid across the clip |",
        "| `shots/shot_XXX.jpg` | Per-shot first / mid / last contact strip |",
        "| `shots_manifest.json` | Deterministic cut points, frame indices, and audio stats |",
        "",
        "## 3. Structural Review Checklist",
        "",
        f"- **Visual taxonomy (11 classes):** `{', '.join(VISUAL_TAXONOMY_11)}`",
        f"- **AI secondary edits (7 kinds):** `{', '.join(AI_EDIT_KINDS_7)}`",
        f"- **Transitions (10 kinds):** `{', '.join(TRANSITION_KINDS_10)}`",
        "- **Real material vs reference asset:** separate real captures/photos from generative references.",
        "- **Visual review status:** do not declare live-action vs AI without inspecting frames.",
        "",
        "## 4. Shot Timeline",
        "",
        "| # | Time (`@start-@end`) | Duration | Contact Strip | `made~` | Transition | Notes |",
        "|---:|---|---:|---|---|---|---|",
    ])

    for idx, sh in enumerate(shots, 1):
        sh_idx, s, e, d, sf, ef = _shot_timing(sh, idx, fps)
        lines.append(
            f"| {sh_idx} | {_format_timestamp(s)}-{_format_timestamp(e)} (`@{sf}-@{ef}`) "
            f"| {d:.2f}s | `shots/shot_{sh_idx:03d}.jpg` | `<pending>` | `<pending>` | `<pending>` |"
        )

    lines.extend([
        "",
        "## 5. Per-Shot Structural Notes (Remake Ideas Only)",
        "",
    ])
    for idx, sh in enumerate(shots, 1):
        sh_idx, s, e, d, sf, ef = _shot_timing(sh, idx, fps)
        lines.extend([
            f"### Shot #{sh_idx:02d} ({_format_timestamp(s)}-{_format_timestamp(e)} / `@{sf}-@{ef}` / {d:.2f}s)",
            f"- **Contact strip:** `shots/shot_{sh_idx:03d}.jpg`",
            "- **Taxonomy (`made~`):** `<one of 11 classes + confidence + evidence>`",
            "- **Narrative beat (`story`):** `<hook / setup / evidence / turn / climax / payoff>`",
            "- **Clean-room visual intent:** `<original composition, lighting, and camera motion>`",
            "- **Code render spec (if `code_render`):** `<engine, palette roles, @frame easing>`",
            "",
        ])

    return "\n".join(lines).rstrip("\n") + "\n"


def render_layered_video_md_bundle(
    probe_result: Mapping[str, Any],
    out_dir: Path | str | None = None,
) -> dict[str, str]:
    """Emit compact VIDEO.md plus 6 lazy sub-docs under video/*.md (UTF-8 LF)."""
    meta, audio_raw, shots, cadence, source_label, fps = _unpack_probe_context(probe_result)
    priors = extract_structural_priors(meta, shots, audio_raw, cadence_report=cadence)
    prov = evaluate_provenance_evidence({
        **dict(meta),
        "shots": shots,
        "shot_count": len(shots),
        "cadence_24_to_30_detected": bool(cadence.get("detected", False)) if cadence else False,
        "assets": list(probe_result.get("assets") or ()),
        "visual_reviewed": bool(probe_result.get("visual_reviewed", False)),
    })

    timeline_lines = [
        "# Timeline (`video/timeline.md`)",
        "",
        "| # | Time (`@start-@end`) | Duration | Story Beat | `made~` | Transition |",
        "|---:|---|---:|---|---|---|",
    ]
    if shots:
        for idx, sh in enumerate(shots, 1):
            sh_idx, s, e, d, sf, ef = _shot_timing(sh, idx, fps)
            beat = _sanitize_text_value(sh.get("story_beat") or "<pending>")
            made = _sanitize_text_value(sh.get("made_class") or "<pending>")
            tr = _sanitize_text_value(sh.get("transition") or "<pending>")
            timeline_lines.append(
                f"| {sh_idx} | {_format_timestamp(s)}-{_format_timestamp(e)} (`@{sf}-@{ef}`) | {d:.2f}s | {beat} | `{made}` | `{tr}` |"
            )
    else:
        timeline_lines.append("| 0 | 0:00.00-0:00.00 (`@0-@0`) | 0.00s | `<pending>` | `<pending>` | `<pending>` |")

    cast_lines = [
        "# Cast & Material Separation (`video/cast.md`)",
        "",
        f"- **License Guard:** `{LICENSE_GUARD_TAG}`",
        f"- **Evidence Confidence:** `{prov['evidence_confidence']}`",
        f"- **Real Materials Required (do not AI-generate):** `{prov['real_materials_required'] or ['<none_flagged>']}`",
        f"- **AI Reference Assets:** `{prov['ai_reference_assets'] or ['<none_flagged>']}`",
        "- **Cast / Setting Notes:** `<pending_visual_review>`",
    ]

    rhythm_lines = [
        "# Rhythm & Frame Anchors (`video/rhythm.md`)",
        "",
        f"- **FPS:** `{priors['fps']}` | **Shots:** `{priors['shot_count']}` | **Cuts/min:** `{priors['cuts_per_minute']}`",
        f"- **Shot Duration Stats (s):** `{json.dumps(priors['shot_duration_stats'], allow_nan=False)}`",
        f"- **Normalized Cut Points:** `{priors['normalized_cut_points']}`",
        f"- **Likely 24->30 Pulldown:** `{str(priors['cadence_hints']['likely_24_to_30']).lower()}`",
    ]

    sound_lines = [
        "# Sound & Silence Map (`video/sound.md`)",
        "",
        f"- **Has Audio:** `{str(bool(meta.get('has_audio', False))).lower()}`",
        f"- **Mean / Max Volume (dB):** `{audio_raw.get('mean_volume_db')}` / `{audio_raw.get('max_volume_db')}`",
        f"- **Silence Count / Ratio:** `{priors['silence_count']}` / `{priors['silence_ratio']}`",
        f"- **Silence Windows:** `{json.dumps(priors['silence_windows'], allow_nan=False)}`",
        "- **Source Prior:** `<pending_audio_review>`",
    ]

    packaging_lines = [
        "# Packaging Layer Isolation (`video/packaging.md`)",
        "",
        "- **Isolation Rule:** Keep subtitles, corner marks, UI cards, and stickers strictly out of generative video prompts.",
        f"- **Overlay Items Flagged:** `{len(probe_result.get('packaging') or ())}`",
        "- **Notes:** Overlay timing stays aligned to `@frame` markers in `video/rhythm.md`.",
    ]

    remake_lines = [
        "# Clean-Room Remake Plan (`video/remake.md`)",
        "",
        f"- **License Guard:** `{LICENSE_GUARD_TAG}` (structural rhythm and taxonomy ideas only; zero copied pixels or dialogue).",
        f"- **Suggested Source FPS:** `{priors['cadence_hints']['suggested_source_fps']}`",
        "- **Generation Unit Grouping:** Merge short contiguous same-setting shots only when camera axis and cast remain locked.",
        "- **Real vs Reference Rule:** Original captures require user-supplied files; generative shots take clean-room `cast` references.",
    ]

    summary_md = render_video_md_scaffold(meta, shots, audio_raw, source_label=source_label)
    layered_index = (
        "\n## 6. Layered Sub-Documents (Lazy Load)\n\n"
        "- [`video/timeline.md`](video/timeline.md)\n"
        "- [`video/cast.md`](video/cast.md)\n"
        "- [`video/rhythm.md`](video/rhythm.md)\n"
        "- [`video/sound.md`](video/sound.md)\n"
        "- [`video/packaging.md`](video/packaging.md)\n"
        "- [`video/remake.md`](video/remake.md)\n"
    )
    bundle: dict[str, str] = {
        "VIDEO.md": summary_md.rstrip("\n") + "\n" + layered_index,
        "video/timeline.md": "\n".join(timeline_lines).rstrip("\n") + "\n",
        "video/cast.md": "\n".join(cast_lines).rstrip("\n") + "\n",
        "video/rhythm.md": "\n".join(rhythm_lines).rstrip("\n") + "\n",
        "video/sound.md": "\n".join(sound_lines).rstrip("\n") + "\n",
        "video/packaging.md": "\n".join(packaging_lines).rstrip("\n") + "\n",
        "video/remake.md": "\n".join(remake_lines).rstrip("\n") + "\n",
    }

    if out_dir is not None:
        base = Path(out_dir)
        for rel_path, content in bundle.items():
            dst = base / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding="utf-8", newline="\n")

    return bundle
