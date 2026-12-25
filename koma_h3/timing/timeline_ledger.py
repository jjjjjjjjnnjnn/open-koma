# SPDX-License-Identifier: Apache-2.0
"""OP blueprint compiler, transition duration ledger, and cut frame identity verifier.

Pure stdlib (zero torch/numpy imports).
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
import json
import math
from typing import Any

from koma_h3.contracts_types import BeatGridSpec, CameraOpticsSpec, CutFramePlan
from koma_h3.timing.temporal_grid import plan_cuts

OP_TYPOGRAPHY_MODES: tuple[str, ...] = ("native_overlay_safe", "prompt_embedded_slots")


def _sanitize_overlay_text(text: Any, *, max_len: int = 48) -> str:
    cleaned = "".join(ch for ch in str(text) if ch.isprintable()).strip()
    return " ".join(cleaned.split())[:max_len]


def compile_op_blueprint_timeline(
    beat_grid: BeatGridSpec,
    *,
    text_slots: Sequence[str] = ("CUTE", "COOL", "CHARM", "CHEER", "CURIOUS", "CHAOS"),
    title_logo: str = "OPEN KOMA!",
    fps: int = 24,
    stride: int = 4,
    offset: int = 1,
    typography_mode: str = "native_overlay_safe",
) -> dict[str, Any]:
    """Compile a 4-act anime-OP rhythm-escalation blueprint on an exact beat grid."""
    if not isinstance(beat_grid, BeatGridSpec):
        raise TypeError("beat_grid must be a BeatGridSpec")
    if typography_mode not in OP_TYPOGRAPHY_MODES:
        raise ValueError(f"typography_mode must be one of {OP_TYPOGRAPHY_MODES}, got {typography_mode!r}")
    if isinstance(text_slots, str) or len(text_slots) < 1:
        raise ValueError("text_slots must be a non-empty sequence of strings")
    cards = [_sanitize_overlay_text(t) for t in text_slots]
    if any(not c for c in cards):
        raise ValueError("text_slots entries must be non-empty printable text")
    logo = _sanitize_overlay_text(title_logo)
    embedded = typography_mode == "prompt_embedded_slots"

    def _optics(focal: float, framing: str, move: str, dist: float, behavior: str) -> CameraOpticsSpec:
        return CameraOpticsSpec(
            focal_length_mm=focal,
            subject_distance_m=dist,
            framing=framing,
            perspective_behavior=behavior,
            camera_movement=move,
        )

    act1_cycle = (
        _optics(24.0, "WS", "static", 3.5, "wide_stable_locked"),
        _optics(50.0, "MCU", "handheld_micro", 1.5, "natural_micro_drift"),
        _optics(35.0, "MS", "static", 2.4, "mid_stable_locked"),
    )
    act3_cycle = (
        _optics(100.0, "ECU", "static", 0.6, "compressed_telephoto_locked"),
        _optics(85.0, "CU", "zoom_in", 0.9, "constant_perspective_zoom"),
    )
    act2_optics = _optics(35.0, "MS", "track_lateral", 2.5, "parallax_depth_layers")
    act4_optics = _optics(35.0, "MCU", "dolly_in", 1.2, "snap_push_in_perspective_change")

    act_defs: list[tuple[str, str, list[int], str]] = [
        ("act1_staccato_cards", "staccato text cards", [2] * len(cards), "hard_cut"),
        ("act2_continuous_sakuga", "continuous sakuga", [8], "continuous"),
        ("act3_insert_climax", "rapid insert climax", [1] * 6, "hard_cut"),
        ("act4_hero_button", "hero snap-zoom button", [4], "snap_zoom"),
    ]
    flat_beats = [b for _aid, _n, beats, _t in act_defs for b in beats]
    total_beats = sum(flat_beats)
    beat_s = beat_grid.beat_duration_s
    db_offset = Fraction(str(beat_grid.downbeat_offset_s))
    times = [Fraction(0)]
    cum = 0
    for b in flat_beats:
        cum += b
        times.append(db_offset + beat_s * cum)
    plans = plan_cuts(times, int(fps), int(stride), offset=int(offset))

    cuts: list[dict[str, Any]] = []
    acts: list[dict[str, Any]] = []
    overlay_slots: list[dict[str, Any]] = []
    cut_idx = 0
    beat_cursor = 0
    for act_id, act_name, beat_list, transition in act_defs:
        first_cut = cut_idx
        for local_idx, beats in enumerate(beat_list):
            plan = plans[cut_idx]
            text = ""
            kind = ""
            if act_id == "act1_staccato_cards":
                optics = act1_cycle[local_idx % len(act1_cycle)]
                text, kind = cards[local_idx], "text_card"
                cue = f"staccato card {local_idx + 1}: {text}"
            elif act_id == "act2_continuous_sakuga":
                optics = act2_optics
                cue = "single continuous sakuga take with layered lateral parallax"
            elif act_id == "act3_insert_climax":
                optics = act3_cycle[local_idx % len(act3_cycle)]
                cue = f"rapid insert {local_idx + 1} of {len(beat_list)}"
            else:
                optics = act4_optics
                text, kind = logo, "title_logo"
                cue = "hero snap-zoom, title logo, wink on the final beat"
            fps_frac = Fraction(int(fps))
            start_s = Fraction(plan.start_frame) / fps_frac
            end_s = Fraction(plan.start_frame + plan.keep_frames) / fps_frac
            cuts.append({
                "cut_index": cut_idx,
                "act": act_id,
                "act_cut_index": local_idx,
                "transition": transition,
                "beats": beats,
                "start_beat": beat_cursor,
                "bar_index": beat_cursor // beat_grid.beats_per_bar,
                "start_s": round(float(start_s), 6),
                "end_s": round(float(end_s), 6),
                "start_frame": plan.start_frame,
                "keep_frames": plan.keep_frames,
                "generate_frames": plan.generate_frames,
                "extra_frames": plan.extra_frames,
                "action_cue": cue,
                "camera_optics": optics.to_dict(),
                "prompt_text_slot": text if (embedded and text) else "",
            })
            if text and not embedded:
                overlay_slots.append({
                    "slot_id": f"{act_id}_{local_idx}",
                    "kind": kind,
                    "text": text,
                    "cut_index": cut_idx,
                    "start_s": round(float(start_s), 6),
                    "end_s": round(float(end_s), 6),
                    "start_frame": plan.start_frame,
                    "end_frame": plan.start_frame + plan.keep_frames,
                })
            beat_cursor += beats
            cut_idx += 1
        acts.append({
            "act_id": act_id,
            "name": act_name,
            "beats": sum(beat_list),
            "duration_s": round(float(beat_s * sum(beat_list)), 6),
            "cut_indices": list(range(first_cut, cut_idx)),
        })

    result = {
        "bpm": float(beat_grid.bpm),
        "fps": int(fps),
        "stride": int(stride),
        "typography_mode": typography_mode,
        "total_beats": total_beats,
        "total_duration_s": round(float(db_offset + beat_s * total_beats), 6),
        "acts": acts,
        "cuts": cuts,
        "overlay_slots": overlay_slots,
    }
    json.dumps(result, allow_nan=False)
    return result


def compute_timeline_duration_ledger(
    clip_durations_s: list[float] | tuple[float, ...],
    transitions: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
) -> dict[str, Any]:
    """Track net master duration distinguishing overlap transitions vs additive overlays."""
    durs = [float(d) for d in clip_durations_s]
    for idx, d in enumerate(durs):
        if not (math.isfinite(d) and d >= 0.0):
            raise ValueError(f"clip_durations_s[{idx}] must be finite and >= 0, got {d!r}")

    raw_sum = sum(durs)
    total_overlap_reduction = 0.0
    additive_overlay_span = 0.0
    rows: list[dict[str, Any]] = []
    for idx, tr in enumerate(list(transitions or ())):
        kind_raw = str(tr.get("kind") or tr.get("type") or "hard_cut").strip().lower()
        dur_raw = float(tr.get("duration_s", tr.get("overlap_s", 0.0)))
        if not (math.isfinite(dur_raw) and dur_raw >= 0.0):
            raise ValueError(f"transitions[{idx}] duration must be finite and >= 0, got {dur_raw!r}")
        if kind_raw in ("overlap_transition", "crossfade", "dissolve", "wipe"):
            from_i = int(tr.get("from_index", idx))
            clamped = (
                min(dur_raw, durs[from_i], durs[from_i + 1])
                if 0 <= from_i < len(durs) - 1
                else (min(dur_raw, durs[0]) if len(durs) == 1 else 0.0)
            )
            total_overlap_reduction += clamped
            rows.append({"index": idx, "kind": "overlap_transition", "raw_duration_s": round(dur_raw, 6), "applied_delta_s": round(-clamped, 6), "preserves_duration": False})
        elif kind_raw in ("additive_overlay", "overlay", "flash_overlay", "j_cut", "l_cut"):
            additive_overlay_span += dur_raw
            rows.append({"index": idx, "kind": "additive_overlay", "raw_duration_s": round(dur_raw, 6), "applied_delta_s": 0.0, "preserves_duration": True})
        else:
            rows.append({"index": idx, "kind": kind_raw, "raw_duration_s": round(dur_raw, 6), "applied_delta_s": 0.0, "preserves_duration": True})

    return {
        "clip_count": len(durs),
        "raw_sum_duration_s": round(raw_sum, 6),
        "overlap_reduction_s": round(total_overlap_reduction, 6),
        "additive_overlay_span_s": round(additive_overlay_span, 6),
        "effective_duration_s": round(max(0.0, raw_sum - total_overlap_reduction), 6),
        "transition_count": len(rows),
        "transitions": rows,
    }


def verify_cut_frame_identities(
    frame_ids: Sequence[Any],
    cut_plans: Sequence[CutFramePlan],
    *,
    surplus_marker: int = 1023,
    expected_frame_ids: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Verify assembled cut frame identities against `cut_plans` and surplus leakage."""
    if isinstance(surplus_marker, bool):
        raise ValueError("surplus_marker must be an int, not bool")
    marker = int(surplus_marker)
    plans = list(cut_plans)
    actual = list(frame_ids)

    boundary_errors: list[str] = []
    expected_cursor = 0
    for idx, p in enumerate(plans):
        if p.start_frame != expected_cursor:
            boundary_errors.append(f"shot_{p.shot_index}_boundary_mismatch:expected_{expected_cursor}_got_{p.start_frame}")
        if idx > 0 and p.start_frame < plans[idx - 1].start_frame + plans[idx - 1].keep_frames:
            boundary_errors.append(f"shot_{p.shot_index}_overlaps_previous")
        expected_cursor = p.start_frame + p.keep_frames

    expected_total = sum(p.keep_frames for p in plans)
    if expected_frame_ids is not None:
        expected = list(expected_frame_ids)
    elif actual and isinstance(actual[0], (tuple, list)):
        expected = [(p.shot_index, local_i) for p in plans for local_i in range(p.keep_frames)]
    else:
        expected = list(range(expected_total))

    actual_total = len(actual)
    count_match = actual_total == len(expected)

    def _is_marker(val: Any) -> bool:
        return (not isinstance(val, bool)) and isinstance(val, (int, float)) and val == marker

    leaked_indices: list[int] = []
    mismatched_positions: list[int] = []
    compare_n = min(actual_total, len(expected))
    for i in range(compare_n):
        if _is_marker(actual[i]) and not _is_marker(expected[i]):
            leaked_indices.append(i)
        if actual[i] != expected[i]:
            mismatched_positions.append(i)
    for i in range(compare_n, actual_total):
        if _is_marker(actual[i]):
            leaked_indices.append(i)
        mismatched_positions.append(i)
    mismatched_positions.extend(range(compare_n, len(expected)))

    leaked_shots: set[int] = set()
    shifted_cuts: list[dict[str, Any]] = []
    for p in plans:
        st, en = p.start_frame, p.start_frame + p.keep_frames
        shot_leaks = [i for i in leaked_indices if st <= i < en]
        if shot_leaks:
            leaked_shots.add(p.shot_index)
        shot_mismatches = [i for i in mismatched_positions if st <= i < en]
        if shot_mismatches:
            exp_first = expected[st] if st < len(expected) else None
            act_first = actual[st] if st < actual_total else None
            exp_last = expected[en - 1] if (en - 1) < len(expected) else None
            act_last = actual[en - 1] if (en - 1) < actual_total else None
            shifted_cuts.append({
                "shot_index": p.shot_index,
                "start_frame": st,
                "end_frame_exclusive": en,
                "expected_first": list(exp_first) if isinstance(exp_first, tuple) else exp_first,
                "actual_first": list(act_first) if isinstance(act_first, tuple) else act_first,
                "expected_last": list(exp_last) if isinstance(exp_last, tuple) else exp_last,
                "actual_last": list(act_last) if isinstance(act_last, tuple) else act_last,
                "mismatch_count": len(shot_mismatches),
                "leaked_surplus_count": len(shot_leaks),
            })

    passed = count_match and not boundary_errors and not leaked_indices and not mismatched_positions
    result = {
        "passed": passed,
        "expected_total_frames": len(expected),
        "actual_total_frames": actual_total,
        "count_match": count_match,
        "surplus_marker": marker,
        "leaked_surplus_indices": leaked_indices,
        "leaked_surplus_shots": sorted(leaked_shots),
        "shifted_cuts": shifted_cuts,
        "mismatched_positions": mismatched_positions,
        "total_mismatches": len(mismatched_positions),
        "plan_boundary_errors": boundary_errors,
    }
    json.dumps(result, allow_nan=False)
    return result
