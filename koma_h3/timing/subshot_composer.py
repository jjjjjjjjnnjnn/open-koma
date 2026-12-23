# SPDX-License-Identifier: Apache-2.0
"""Audio-first sub-shot composer, Ma breathing gaps, J/L cut guard & unified dialogue guide.

Pure stdlib at import time; NumPy and audio_common load lazily inside WAV/beat helpers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any
import wave

from koma_h3.ir.shot_graph import FLAT_2D_BANNED_CAMERA_MOVES, AssetRef, CameraOpticsRig, Clip, Gap, RationalTime, ShotGraph, TimeRange, Track
from koma_h3.timing.temporal_grid import snap_frames_to_grid

MIN_OFFSCREEN_MA_BREATHING_S = 0.5
DEFAULT_TARGET_MIN_PACING_CV = 0.22
VALID_KOMA_UCHI: tuple[str, ...] = ("on-1s", "on-2s", "on-3s", "tome")
_CHAR_RATE_FALLBACK: dict[str, float] = {"zh": 3.8, "ja": 5.6, "en": 3.8, "de": 3.5}
_GRID_PARAMS: dict[str, tuple[int, int]] = {"17k+5": (5, 17), "4n+1": (1, 4), "8n+1": (1, 8)}


def _finite_nonneg(val: float, name: str) -> float:
    fv = float(val)
    if not (math.isfinite(fv) and fv >= 0.0):
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return fv


def _probe_wav_duration_s(wav_path: str) -> float | None:
    if not wav_path or not (p := Path(wav_path)).is_file(): return None
    try:
        with wave.open(str(p), "rb") as wf:
            return (float(wf.getnframes()) / float(wf.getframerate())) if wf.getframerate() > 0 else None
    except (wave.Error, OSError):
        from koma_h3.audio_acting.audio_common import read_wav_mono_float

        samples, sr = read_wav_mono_float(p)
        return (float(samples.size) / float(sr)) if sr > 0 else None


def estimate_dialogue_duration_s(
    text: str, *, lang: str = "zh", wav_path: str = "", wav_duration_s: float | None = None,
) -> tuple[float, str]:
    """Return `(duration_s, source_kind)` preferring synthesized WAV duration over char rate."""
    if wav_duration_s is not None:
        return _finite_nonneg(wav_duration_s, "wav_duration_s"), "explicit_wav_duration"
    if (probed := _probe_wav_duration_s(wav_path)) is not None:
        return probed, "wav_file"
    clean = str(text or "").strip()
    if not clean: return 0.0, "silent"
    lang_key = str(lang or "zh").strip().lower().split("-")[0]
    try:
        from koma_h3.audio_acting.audio_common import count_spoken_syllables

        units = count_spoken_syllables(clean, lang=lang_key)
    except ImportError:
        units = len([ch for ch in clean if ch.isalnum() or "\u3400" <= ch <= "\u9fff"])
    return (round(max(0.4, float(units) / _CHAR_RATE_FALLBACK.get(lang_key, 3.8)), 4) if units > 0 else 0.0), "char_rate_estimate"


def assign_koma_uchi(role: str, *, planned_hold_s: float = 0.0, motion_intensity: str = "normal") -> str:
    """Assign per-subshot animation cadence (`on-1s`, `on-2s`, `on-3s`, `tome`)."""
    r_low, m_low = str(role or "").strip().lower(), str(motion_intensity or "normal").strip().lower()
    if r_low in ("ma_hold", "ma_gap", "tome", "hold", "establishing_hold") or planned_hold_s >= 0.45:
        return "tome"
    if r_low in ("action", "climax", "impact", "sakuga", "fast_cut", "fight") or m_low in ("high", "fast", "burst"):
        return "on-1s"
    if r_low in ("reaction", "listener_uke_reaction", "closeout_anchor", "cutaway", "ambient", "settle") or m_low in ("low", "quiet", "slow"):
        return "on-3s"
    return "on-2s"


def compute_pacing_cv(durations_s: Sequence[float]) -> float:
    """Compute population coefficient of variation (`std / mean`) for shot durations."""
    vals = [float(d) for d in durations_s if float(d) > 0.0]
    if len(vals) < 2: return 0.0
    mean = sum(vals) / float(len(vals))
    return 0.0 if mean <= 0.0 else round(math.sqrt(sum((v - mean) ** 2 for v in vals) / float(len(vals))) / mean, 6)


@dataclass(frozen=True)
class DialogueTurnSpec:
    """Input dialogue or silent action beat fed into `compose_audio_first_subshots`."""

    turn_id: str; speaker_id: str; text: str = ""; voice_mode: str = "on_screen"
    lang: str = "zh"; wav_path: str = ""; wav_duration_s: float | None = None
    role: str = "dialogue"; emotion: str = "calm"; planned_hold_s: float = 0.0
    reaction_after_s: float = 0.0; offscreen_breathing: bool = False
    allow_j_cut: bool = False; allow_l_cut: bool = False
    camera_movement: str = "static"; framing: str = "MCU"; focal_length_mm: float = 40.0
    motion_intensity: str = "normal"; eyeline_axis: str = "left_to_right_180"
    scene_id: str = "scene_01"; still_image_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.voice_mode not in ("on_screen", "O.S."):
            raise ValueError(f"voice_mode must be 'on_screen' or 'O.S.', got {self.voice_mode!r}")
        _finite_nonneg(self.planned_hold_s, "planned_hold_s"); _finite_nonneg(self.reaction_after_s, "reaction_after_s")


@dataclass(frozen=True)
class ComposedSubShot:
    """Frame-locked audio-first sub-shot or explicit Ma gap."""

    subshot_id: str; index: int; kind: str; start_frame: int; duration_frames: int; fps: int
    start_s: float; end_s: float; duration_s: float; speaker_id: str; voice_mode: str
    dialogue_text: str; utterance_duration_s: float; duration_source: str; clipped: bool
    koma_uchi: str; role: str; emotion: str; audio_lead_s: float = 0.0; audio_lag_s: float = 0.0
    cut_type: str = "hard_cut"; av_decoupled: bool = False; downbeat_snapped: bool = False
    ma_reason: str = ""; framing: str = "MCU"; focal_length_mm: float = 40.0
    camera_movement: str = "static"; eyeline_axis: str = "left_to_right_180"
    scene_id: str = "scene_01"; wav_path: str = ""; still_image_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        for k in ("start_s", "end_s", "duration_s", "utterance_duration_s", "audio_lead_s", "audio_lag_s"):
            d[k] = round(float(d[k]), 6)
        return d


@dataclass(frozen=True)
class ComposedTimeline:
    """Composed audio-first timeline paired with an OTIO-aligned `ShotGraph`."""

    timeline_id: str; title: str; fps: int; total_frames: int; total_duration_s: float
    grid_rule: str; aligned_generation_frames: int; subshots: tuple[ComposedSubShot, ...]
    pacing_cv: float; clipped_turns_count: int; ma_gap_count: int; min_offscreen_ma_s: float
    visible_mouth_desync_count: int; downbeats_s: tuple[float, ...]; bpm: float | None
    j_l_cuts: tuple[dict[str, Any], ...]; shot_graph: ShotGraph

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "timeline_id": self.timeline_id, "title": self.title, "fps": self.fps, "total_frames": self.total_frames,
            "total_duration_s": round(self.total_duration_s, 6), "grid_rule": self.grid_rule,
            "aligned_generation_frames": self.aligned_generation_frames, "subshots": [s.to_dict() for s in self.subshots],
            "pacing_cv": self.pacing_cv, "clipped_turns_count": self.clipped_turns_count, "ma_gap_count": self.ma_gap_count,
            "min_offscreen_ma_s": round(self.min_offscreen_ma_s, 6), "visible_mouth_desync_count": self.visible_mouth_desync_count,
            "downbeats_s": [round(b, 6) for b in self.downbeats_s], "bpm": self.bpm,
            "j_l_cuts": [dict(j) for j in self.j_l_cuts], "shot_graph_counts": self.shot_graph.three_way_counts(),
        }
        json.dumps(payload, allow_nan=False)
        return payload


def _has_visible_mouth(turn: DialogueTurnSpec) -> bool:
    return turn.voice_mode == "on_screen" and bool(turn.text.strip())


def _safe_move(move: str, is_flat_2d: bool) -> str:
    norm = str(move or "static").strip().lower().replace("-", "_").replace(" ", "_") or "static"
    return "pan" if (is_flat_2d and norm in FLAT_2D_BANNED_CAMERA_MOVES) else norm


def _rebalance_for_cv(items: list[dict[str, Any]], fps: int, min_cv: float) -> None:
    clip_idxs = [i for i, it in enumerate(items) if it["kind"] == "clip"]
    if len(clip_idxs) < 2 or min_cv <= 0.0: return
    for _ in range(19):
        if compute_pacing_cv([items[i]["frames"] / float(fps) for i in clip_idxs]) >= min_cv:
            return
        for pos, idx in enumerate(clip_idxs):
            if pos % 2 == 1:
                items[idx]["frames"] += max(2, int(round(fps * 0.125)))
            elif pos == len(clip_idxs) - 1:
                items[idx]["frames"] += max(3, int(round(fps * 0.2)))


def _resolve_downbeats(bpm: float | None, downbeats_s: Sequence[float], music_samples: Any, sr: int) -> tuple[list[float], float | None]:
    beats = sorted(float(b) for b in downbeats_s if math.isfinite(float(b)) and float(b) >= 0.0)
    est_bpm = float(bpm) if (bpm is not None and math.isfinite(float(bpm)) and float(bpm) > 0.0) else None
    if not beats and music_samples is not None:
        from koma_h3.timing.audio_beat_tracker import track_spectral_flux_beats

        bt = track_spectral_flux_beats(music_samples, int(sr))
        beats = [float(b) for b in bt.get("downbeats_s") or ()]
        est_bpm = est_bpm or (float(bt["estimated_bpm"]) if bt.get("estimated_bpm") else None)
    if not beats and est_bpm is not None:
        bar_s = (60.0 / est_bpm) * 4.0
        beats = [round(bar_s * k, 6) for k in range(1, 64)]
    return beats, est_bpm


def _resample_linear(arr: Any, src_sr: int, dst_sr: int) -> Any:
    import numpy as np

    if src_sr == dst_sr or arr.size == 0: return arr
    n_out = max(1, int(round(arr.size * dst_sr / float(src_sr))))
    return np.interp(np.linspace(0.0, max(0.0, arr.size - 1.0), n_out), np.arange(arr.size, dtype=np.float64), arr)


def compose_audio_first_subshots(
    turns: Sequence[DialogueTurnSpec], *, title: str = "Untitled", timeline_id: str = "tl_01", fps: int = 24,
    bpm: float | None = None, downbeats_s: Sequence[float] = (), music_samples: Any = None,
    music_sample_rate: int = 48000, grid_rule: str = "17k+5",
    min_ma_breathing_s: float = MIN_OFFSCREEN_MA_BREATHING_S, min_pacing_cv: float = DEFAULT_TARGET_MIN_PACING_CV,
    is_flat_2d_style: bool = False, planned_holds: Sequence[tuple[float, float]] = (),
) -> ComposedTimeline:
    """Compose non-uniform, downbeat-aware, AV-safe sub-shots with explicit Ma gaps."""
    fps_i = int(fps)
    if fps_i <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")
    ma_floor = max(MIN_OFFSCREEN_MA_BREATHING_S, _finite_nonneg(min_ma_breathing_s, "min_ma_breathing_s"))
    beats, est_bpm = _resolve_downbeats(bpm, downbeats_s, music_samples, music_sample_rate)

    raw_items: list[dict[str, Any]] = []
    cursor_est_s = 0.0
    for idx, turn in enumerate(turns):
        prev_t = turns[idx - 1] if idx > 0 else None
        needs_off_ma = turn.offscreen_breathing or (turn.voice_mode == "O.S." and (prev_t is None or prev_t.speaker_id != turn.speaker_id or prev_t.voice_mode == "on_screen"))
        hold_pad = max(float(turn.planned_hold_s), 0.0)
        ma_entry = None
        if needs_off_ma:
            ma_entry = (max(ma_floor, hold_pad if hold_pad >= ma_floor else 0.6), "offscreen_speaker_breathing")
        elif hold_pad > 0.0:
            ma_entry = (hold_pad, "planned_ma_hold")
        else:
            for hs, he in planned_holds:
                if float(hs) <= cursor_est_s <= float(he) and float(he) - float(hs) >= 0.25:
                    ma_entry = (float(he) - float(hs), "planned_hold_window")
                    break
        if ma_entry is not None:
            ma_f = max(1, int(math.ceil(ma_entry[0] * fps_i)))
            raw_items.append({"kind": "ma_gap", "frames": ma_f, "speaker_id": turn.speaker_id, "reason": ma_entry[1], "eyeline_axis": turn.eyeline_axis, "scene_id": turn.scene_id})
            cursor_est_s += ma_f / float(fps_i)

        utt_s, src_kind = estimate_dialogue_duration_s(turn.text, lang=turn.lang, wav_path=turn.wav_path, wav_duration_s=turn.wav_duration_s)
        target_s = max(utt_s + (0.22 if utt_s > 0.0 else 0.0), 0.85 if turn.role == "reaction" else (1.2 if utt_s == 0.0 else utt_s)) + float(turn.reaction_after_s)
        min_f = max(1, int(math.ceil(utt_s * fps_i))) if utt_s > 0.0 else 1
        frames, snapped = max(min_f, int(math.ceil(target_s * fps_i))), False
        if beats:
            end_est = cursor_est_s + (frames / float(fps_i))
            nearest = min(beats, key=lambda b: abs(b - end_est))
            if abs(nearest - end_est) <= 0.45 and (nearest - cursor_est_s) * fps_i >= min_f:
                frames, snapped = max(min_f, int(round((nearest - cursor_est_s) * fps_i))), True
        raw_items.append({"kind": "clip", "turn": turn, "frames": frames, "utt_s": utt_s, "src_kind": src_kind, "snapped": snapped, "has_mouth": _has_visible_mouth(turn)})
        cursor_est_s += frames / float(fps_i)

    _rebalance_for_cv(raw_items, fps_i, float(min_pacing_cv))
    subshots: list[ComposedSubShot] = []
    children: list[Clip | Gap] = []
    assets: dict[str, AssetRef] = {}
    j_l_records: list[dict[str, Any]] = []
    off_ma_durs: list[float] = []
    cursor_f = clipped_cnt = ma_cnt = desync_cnt = 0
    for idx, it in enumerate(raw_items):
        fc = int(it["frames"])
        s_s, d_s, e_s = cursor_f / float(fps_i), fc / float(fps_i), (cursor_f + fc) / float(fps_i)
        tr = TimeRange(RationalTime(cursor_f, fps_i), RationalTime(fc, fps_i))
        if it["kind"] == "ma_gap":
            sid = f"{timeline_id}_gap_{idx + 1:02d}"
            ma_cnt += 1
            if it["reason"] == "offscreen_speaker_breathing": off_ma_durs.append(d_s)
            subshots.append(ComposedSubShot(sid, idx, "ma_gap", cursor_f, fc, fps_i, s_s, e_s, d_s, str(it["speaker_id"]), "O.S.", "", 0.0, "ma_breathing", False, "tome", "ma_hold", "still", cut_type="ma_pause", ma_reason=str(it["reason"]), eyeline_axis=str(it["eyeline_axis"]), scene_id=str(it["scene_id"])))
            children.append(Gap(sid, sid, tr, reason=str(it["reason"])))
        else:
            t, sid, utt_s = it["turn"], it["turn"].turn_id or f"{timeline_id}_clip_{idx + 1:02d}", float(it["utt_s"])
            clipped = utt_s > d_s + 1e-6
            clipped_cnt += int(clipped)
            prev_it, next_it = (raw_items[idx - 1] if idx > 0 else None), (raw_items[idx + 1] if idx + 1 < len(raw_items) else None)
            prev_mouth = bool(prev_it and prev_it["kind"] == "clip" and prev_it["has_mouth"])
            next_mouth = bool(next_it and next_it["kind"] == "clip" and next_it["has_mouth"])
            lead_s = round(min(0.45, (prev_it["frames"] / float(fps_i)) * 0.4, d_s * 0.4), 4) if (t.allow_j_cut and not it["has_mouth"] and not prev_mouth and prev_it is not None) else 0.0
            lag_s = round(min(0.45, (next_it["frames"] / float(fps_i)) * 0.4, d_s * 0.4), 4) if (t.allow_l_cut and not it["has_mouth"] and not next_mouth and next_it is not None) else 0.0
            cut_type = "j_cut" if lead_s > 0.0 else ("l_cut" if lag_s > 0.0 else "hard_cut")
            av_dec = lead_s > 0.0 or lag_s > 0.0
            desync_cnt += int(av_dec and it["has_mouth"])
            if av_dec:
                j_l_records.append({"subshot_id": sid, "cut_type": cut_type, "audio_lead_s": lead_s, "audio_lag_s": lag_s, "voice_mode": t.voice_mode})
            ku, move = assign_koma_uchi(t.role, planned_hold_s=t.planned_hold_s, motion_intensity=t.motion_intensity), _safe_move(t.camera_movement, is_flat_2d_style)
            aid_list = (f"wav_{sid}",) if t.wav_path else ()
            if t.wav_path:
                assets[aid_list[0]] = AssetRef.from_payload(aid_list[0], t.wav_path, media_type="audio")
            subshots.append(ComposedSubShot(sid, idx, "clip", cursor_f, fc, fps_i, s_s, e_s, d_s, t.speaker_id, t.voice_mode, t.text, utt_s, str(it["src_kind"]), clipped, ku, t.role, t.emotion, lead_s, lag_s, cut_type, av_dec, bool(it["snapped"]), "", t.framing, float(t.focal_length_mm), move, t.eyeline_axis, t.scene_id, t.wav_path, t.still_image_path))
            rig = CameraOpticsRig(focal_length_mm=float(t.focal_length_mm), framing=t.framing, camera_movement=move, is_flat_2d_style=is_flat_2d_style)
            children.append(Clip(sid, sid, tr, rig, voice_mode=t.voice_mode, speaker_id=t.speaker_id, dialogue_text=t.text, emotion=t.emotion, koma_uchi=ku, asset_ids=aid_list, keyframe_id=f"kf_{sid}", generation_unit_id=f"gu_{sid}", metadata={"cut_type": cut_type, "audio_lead_s": lead_s, "audio_lag_s": lag_s, "eyeline_axis": t.eyeline_axis, "scene_id": t.scene_id}))
        cursor_f += fc

    aligned_f = snap_frames_to_grid(max(1, cursor_f), offset=_GRID_PARAMS[grid_rule][0], step=_GRID_PARAMS[grid_rule][1]) if grid_rule in _GRID_PARAMS else max(1, cursor_f)
    clip_ids = tuple(s.subshot_id for s in subshots if s.kind == "clip")
    sg = ShotGraph(f"sg_{timeline_id}", title, float(fps_i), (Track("v1", "Video", "Video", tuple(children)),), tuple(assets.values()), (), tuple(f"kf_{c}" for c in clip_ids), clip_ids, tuple(f"gu_{c}" for c in clip_ids), is_flat_2d_style=is_flat_2d_style)
    return ComposedTimeline(timeline_id, title, fps_i, cursor_f, cursor_f / float(fps_i), grid_rule, aligned_f, tuple(subshots), compute_pacing_cv([s.duration_s for s in subshots if s.kind == "clip"]), clipped_cnt, ma_cnt, min(off_ma_durs) if off_ma_durs else 0.0, desync_cnt, tuple(beats), est_bpm, tuple(j_l_records), sg)


def build_unified_shot_dialogue_guide(
    turns: Sequence[Mapping[str, Any] | ComposedSubShot], *, shot_duration_s: float | None = None,
    out_wav_path: Path | str | None = None, sample_rate_hz: int | None = None,
    ma_gaps: Sequence[tuple[float, float]] = (), fade_ms: float = 5.0,
) -> dict[str, Any]:
    """Build a single unified full-shot dialogue guide spec & optional stitched WAV."""
    import numpy as np
    from koma_h3.audio_acting.audio_common import MASTER_SAMPLE_RATE_HZ, read_wav_mono_float, write_pcm16_wav

    sr = int(sample_rate_hz) if sample_rate_hz is not None else int(MASTER_SAMPLE_RATE_HZ)
    if sr <= 0:
        raise ValueError(f"sample_rate_hz must be > 0, got {sr}")
    norm_segs: list[dict[str, Any]] = []
    max_end_s = 0.0
    for idx, raw in enumerate(turns):
        if isinstance(raw, ComposedSubShot) and raw.kind != "clip":
            continue
        d = raw.to_dict() if isinstance(raw, ComposedSubShot) else dict(raw)
        start_s = _finite_nonneg(float(d.get("start_s", 0.0)) - float(d.get("audio_lead_s", 0.0)), "start_s")
        dur_s = _finite_nonneg(float(d.get("duration_s", d.get("utterance_duration_s", 0.0))), "duration_s")
        end_s = _finite_nonneg(float(d.get("end_s", start_s + dur_s)) + float(d.get("audio_lag_s", 0.0)), "end_s")
        max_end_s = max(max_end_s, end_s)
        norm_segs.append({"idx": idx, "speaker_id": str(d.get("speaker_id") or "speaker"), "voice_mode": str(d.get("voice_mode") or "on_screen"), "start_s": start_s, "end_s": end_s, "wav_path": str(d.get("wav_path") or ""), "samples": d.get("samples"), "sample_rate": d.get("sample_rate")})

    total_s = _finite_nonneg(float(shot_duration_s) if shot_duration_s is not None else max(max_end_s, 0.5), "shot_duration_s")
    total_samples = max(1, int(round(total_s * sr)))
    buf = np.zeros(total_samples, dtype=np.float64) if out_wav_path is not None else None
    fade_n = max(1, int(round(sr * max(0.0, float(fade_ms)) / 1000.0)))
    segments_out: list[dict[str, Any]] = []
    speakers: list[str] = []
    for seg in norm_segs:
        spk = seg["speaker_id"]
        if spk not in speakers:
            speakers.append(spk)
        s0, s1 = int(round(seg["start_s"] * sr)), min(total_samples, int(round(seg["end_s"] * sr)))
        pcm, src_kind = None, "placeholder_silence"
        if seg["samples"] is not None:
            pcm, src_kind = _resample_linear(np.asarray(seg["samples"], dtype=np.float64).reshape(-1), int(seg["sample_rate"] or sr), sr), "pcm_samples"
        elif seg["wav_path"] and Path(seg["wav_path"]).is_file():
            arr, src_sr = read_wav_mono_float(seg["wav_path"])
            pcm, src_kind = _resample_linear(arr, src_sr, sr), "wav_file"
        clipped = False
        if pcm is not None and buf is not None and s0 < total_samples:
            avail = max(0, total_samples - s0)
            clipped, pcm = (pcm.size > avail), (pcm[:avail] if pcm.size > avail else pcm)
            if pcm.size > 0:
                piece, fn = pcm.copy(), min(fade_n, pcm.size // 2)
                if fn >= 2:
                    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fn)))
                    piece[:fn] *= ramp; piece[-fn:] *= ramp[::-1]
                buf[s0 : s0 + piece.size] += piece
                s1 = max(s1, s0 + piece.size)
        segments_out.append({"segment_index": seg["idx"], "speaker_id": spk, "voice_mode": seg["voice_mode"], "start_s": round(seg["start_s"], 6), "end_s": round(seg["end_s"], 6), "start_sample": s0, "end_sample": s1, "source_kind": src_kind, "clipped": clipped})

    written_path = wav_sha = ""
    if out_wav_path is not None and buf is not None:
        peak = float(np.max(np.abs(buf))) if buf.size else 0.0
        dst = write_pcm16_wav(out_wav_path, buf * (0.98 / peak) if peak > 0.98 else buf, sample_rate_hz=sr, stereo=False)
        written_path, wav_sha = str(dst), hashlib.sha256(dst.read_bytes()).hexdigest()
    result = {"single_guide_rule": "unified_full_shot_multi_speaker_guide", "sample_rate_hz": sr, "shot_duration_s": round(total_s, 6), "total_samples": total_samples, "speakers": speakers, "segment_count": len(segments_out), "segments": segments_out, "silence_windows": [[round(float(a), 6), round(float(b), 6)] for a, b in ma_gaps], "output_wav_path": written_path, "wav_sha256": wav_sha}
    json.dumps(result, allow_nan=False)
    return result


def compose_subshots_from_director_ir(ir: Any, *, min_ma_breathing_s: float = MIN_OFFSCREEN_MA_BREATHING_S, min_pacing_cv: float = DEFAULT_TARGET_MIN_PACING_CV) -> ComposedTimeline:
    """Bridge a compiled `DirectorIR` into a `ComposedTimeline` for Stage-1.5 & NLE export."""
    turns: list[DialogueTurnSpec] = []
    cs_list = list(getattr(ir, "color_script", ()) or ())
    for idx, blk in enumerate(getattr(ir, "blocks", ())):
        cs = cs_list[idx] if idx < len(cs_list) else {}
        eyeline, move = str(cs.get("eyeline_axis") or "left_to_right_180"), str(cs.get("camera_move_slug") or "static")
        scale, hold_s = str(cs.get("shot_scale") or getattr(blk, "camera_framing", "MCU")).split()[0], float(cs.get("planned_hold_s") or 0.0)
        subs = list(getattr(blk, "sub_shots", ()) or ())
        if subs:
            for si, ss in enumerate(subs):
                v_mode = "O.S." if getattr(ss, "voice_mode", "") == "O.S." or getattr(ss, "reaction_relay_role", "") == "listener_uke_reaction" else "on_screen"
                dlg = str(getattr(blk, "dialogue_zh", "")) if si == 0 else ""
                turns.append(DialogueTurnSpec(str(ss.sub_shot_id), str(getattr(ss, "subject_focus", "") or getattr(blk, "speaker_id", "speaker")), dlg, "on_screen" if si == 0 else v_mode, wav_duration_s=(min(float(ss.duration_s), max(0.4, len(dlg) / 3.8)) if dlg.strip() else 0.0), role=str(getattr(ss, "reaction_relay_role", "dialogue")), emotion=str(getattr(blk, "emotion", "calm")), planned_hold_s=hold_s if si == 0 else 0.0, offscreen_breathing=(v_mode == "O.S." and si == 1), allow_j_cut=(v_mode == "O.S." and si > 0), camera_movement=move, framing=scale, focal_length_mm=float(getattr(blk, "focal_length_mm", 40.0)), eyeline_axis=eyeline))
        else:
            turns.append(DialogueTurnSpec(str(blk.block_id), str(getattr(blk, "speaker_id", "speaker")), str(getattr(blk, "dialogue_zh", "")), role=str(getattr(blk, "role", "dialogue")), emotion=str(getattr(blk, "emotion", "calm")), planned_hold_s=hold_s, camera_movement=move, framing=scale, focal_length_mm=float(getattr(blk, "focal_length_mm", 40.0)), eyeline_axis=eyeline))
    return compose_audio_first_subshots(turns, title=str(getattr(ir, "title_zh", "Untitled")), timeline_id=str(getattr(ir, "ir_id", "tl_ir")), fps=int(getattr(ir, "fps", 24)), grid_rule=str(getattr(ir, "temporal_grid_rule", "17k+5")), min_ma_breathing_s=min_ma_breathing_s, min_pacing_cv=min_pacing_cv, is_flat_2d_style=bool(getattr(ir, "is_flat_2d_style", False)), planned_holds=tuple(getattr(ir, "planned_holds", ()) or ()))


__all__ = ["ComposedSubShot", "ComposedTimeline", "DEFAULT_TARGET_MIN_PACING_CV", "DialogueTurnSpec", "MIN_OFFSCREEN_MA_BREATHING_S", "VALID_KOMA_UCHI", "assign_koma_uchi", "build_unified_shot_dialogue_guide", "compose_audio_first_subshots", "compose_subshots_from_director_ir", "compute_pacing_cv", "estimate_dialogue_duration_s"]
