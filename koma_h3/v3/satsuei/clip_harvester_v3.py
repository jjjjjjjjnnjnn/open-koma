# SPDX-License-Identifier: Apache-2.0
"""Clean-room AI clip micro-slice harvester and beat/story EDL planner (zero heavy top-level imports)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any

from koma_h3.v3.satsuei.cel_purify_v3 import _bool, _cv_np, _dump, _int, _normalize_frame_seq, _num

VALID_ENERGY_TIERS: tuple[str, ...] = ("low", "mid", "high")


@dataclass(frozen=True)
class KeyMomentSpec:
    """Harvested contiguous micro-slice with impact peak, settle point, and color signature."""
    moment_id: str
    source_id: str
    start_frame: int
    impact_peak_frame: int
    settled_frame: int
    end_frame: int
    start_s: float
    peak_s: float
    settled_s: float
    end_s: float
    duration_s: float
    energy_tier: str
    peak_motion_score: float
    mean_motion_score: float
    mean_luma_255: float
    artifact_tail_trimmed: bool
    signature: tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.moment_id, str) or not self.moment_id.strip(): raise ValueError("moment_id must be non-empty str")
        if not isinstance(self.source_id, str) or not self.source_id.strip(): raise ValueError("source_id must be non-empty str")
        _int(self.start_frame, "start_frame", lo=0)
        _int(self.end_frame, "end_frame", lo=self.start_frame + 1)
        _int(self.impact_peak_frame, "impact_peak_frame", lo=self.start_frame, hi=self.end_frame - 1)
        _int(self.settled_frame, "settled_frame", lo=self.impact_peak_frame, hi=self.end_frame - 1)
        if self.energy_tier not in VALID_ENERGY_TIERS: raise ValueError(f"invalid energy_tier: {self.energy_tier!r}")
        for nm in ("start_s", "peak_s", "settled_s", "end_s", "duration_s", "peak_motion_score", "mean_motion_score", "mean_luma_255"):
            _num(getattr(self, nm), nm, lo=0.0)
        if not (self.start_s < self.end_s and self.start_s <= self.peak_s <= self.settled_s <= self.end_s):
            raise ValueError("moment timestamps must satisfy start_s <= peak_s <= settled_s <= end_s and start_s < end_s")
        if abs(self.duration_s - (self.end_s - self.start_s)) > 0.002:
            raise ValueError(f"duration_s ({self.duration_s}) inconsistent with end_s - start_s ({self.end_s - self.start_s})")
        _bool(self.artifact_tail_trimmed, "artifact_tail_trimmed")
        if isinstance(self.signature, (str, bytes)) or not isinstance(self.signature, Sequence) or not self.signature:
            raise ValueError("signature must be non-empty numeric sequence")
        for v in self.signature: _num(v, "signature_val", lo=0.0, hi=1.0)

    def to_dict(self) -> dict[str, Any]:
        return _dump({**asdict(self), "signature": [round(float(v), 4) for v in self.signature]})


def _extract_clip_map(frames_or_clips: Any) -> dict[str, list[Any]]:
    if isinstance(frames_or_clips, Mapping):
        if not frames_or_clips: raise ValueError("frames_or_clips mapping must be non-empty")
        out: dict[str, list[Any]] = {}
        for k, v in frames_or_clips.items():
            if not isinstance(k, str) or not k.strip(): raise ValueError("clip source_id must be non-empty str")
            out[k.strip()] = _seq_list(v)
        return out
    return {"clip_0": _seq_list(frames_or_clips)}


def _seq_list(frames: Any) -> list[Any]:
    _, np = _cv_np()
    if isinstance(frames, np.ndarray) and frames.ndim == 4:
        if frames.shape[0] == 0: raise ValueError("clip frames must be non-empty")
        return [frames[i] for i in range(frames.shape[0])]
    if isinstance(frames, (str, bytes)) or not isinstance(frames, Sequence) or not frames:
        raise ValueError("clip frames must be a non-empty 4D array or sequence")
    return list(frames)


def _trim_tail(
    seg_s: int, seg_e: int, min_f: int, motion: list[float], luma: list[float],
    sharp: list[float], seg_med_luma: float, seg_med_sharp: float,
    blur_ratio: float, black_thr: float,
) -> tuple[int, bool]:
    """Trim trailing blackout, whip-blur collapse, and braking-stall frames from [seg_s, seg_e)."""
    end = seg_e
    trimmed = False
    peak_m = max(motion[seg_s + 1:seg_e], default=0.0)
    stall_thr = max(0.35, 0.08 * peak_m)
    while end - seg_s > 1:
        k = end - 1
        is_black = (seg_med_luma > black_thr * 2.0) and (luma[k] <= black_thr)
        is_blur = (seg_med_sharp >= 1.0) and (sharp[k] < seg_med_sharp * blur_ratio)
        if is_black or is_blur:
            end -= 1; trimmed = True
        else:
            break
    # Trim trailing consecutive braking/freeze stall (>= 2 frames) after a real motion peak.
    if peak_m >= 1.0 and end - seg_s >= min_f + 2:
        stall_end = end
        while stall_end - 1 > seg_s and motion[stall_end - 1] <= stall_thr:
            stall_end -= 1
        if end - stall_end >= 2 and stall_end - seg_s >= min_f:
            end = stall_end; trimmed = True
    return end, trimmed


def _tier(peak_motion: float) -> str:
    if peak_motion >= 10.0: return "high"
    if peak_motion >= 3.0: return "mid"
    return "low"


def _signature(frame_u8: Any, np: Any) -> tuple[float, ...]:
    arr = frame_u8.astype(np.float32) / 255.0
    means = [float(arr[..., c].mean()) for c in range(3)]
    stds = [float(arr[..., c].std()) for c in range(3)]
    return tuple(round(v, 4) for v in (*means, *stds))


def harvest_ai_clip_moments(
    frames_or_clips: Any, *, fps: float = 24.0, min_moment_s: float = 0.25, max_moment_s: float = 2.5,
    trim_artifact_tail: bool = True, cut_threshold: float = 22.0,
    artifact_tail_blur_ratio: float = 0.55, blackout_luma_thresh: float = 14.0,
) -> dict[str, Any]:
    """Harvest clean anti-grain micro-slices from one or more AI video clips."""
    cv2, np = _cv_np()
    fps_f = _num(fps, "fps", lo=1.0, hi=240.0)
    min_s = _num(min_moment_s, "min_moment_s", lo=0.04, hi=30.0)
    max_s = _num(max_moment_s, "max_moment_s", lo=min_s, hi=60.0)
    _bool(trim_artifact_tail, "trim_artifact_tail")
    cut_thr = _num(cut_threshold, "cut_threshold", lo=0.5, hi=255.0)
    blur_r = _num(artifact_tail_blur_ratio, "artifact_tail_blur_ratio", lo=0.1, hi=0.95)
    black_thr = _num(blackout_luma_thresh, "blackout_luma_thresh", lo=0.0, hi=80.0)

    clips = _extract_clip_map(frames_or_clips)
    min_f = max(2, int(round(min_s * fps_f)))
    max_f = max(min_f, int(round(max_s * fps_f)))
    moments: list[KeyMomentSpec] = []
    cut_indices_by_source: dict[str, list[int]] = {}
    trimmed_tail_count = 0

    for src_id, raw_seq in clips.items():
        u8_seq, _ = _normalize_frame_seq(raw_seq, np)
        n = len(u8_seq)
        blur_lumas: list[Any] = []
        luma_means: list[float] = []
        sharp_vars: list[float] = []
        for fr in u8_seq:
            gray = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
            bg = cv2.GaussianBlur(gray, (9, 9), 2.0)
            blur_lumas.append(bg.astype(np.float32))
            luma_means.append(float(bg.mean()))
            sharp_vars.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

        motion: list[float] = [0.0]
        cuts: list[int] = []
        for t in range(1, n):
            mad = float(np.mean(np.abs(blur_lumas[t] - blur_lumas[t - 1])))
            motion.append(mad)
            if mad >= cut_thr: cuts.append(t)
        cut_indices_by_source[src_id] = cuts

        bounds = [0, *cuts, n]
        m_idx = 0
        clip_med_sharp = float(np.median(sharp_vars))
        for s0, s1 in zip(bounds[:-1], bounds[1:]):
            seg_med_luma = float(np.median(luma_means[s0:s1]))
            seg_med_sharp = float(np.median(sharp_vars[s0:s1]))
            if s1 - s0 < min_f:
                if trim_artifact_tail and s1 == n and len(bounds) > 2:
                    if seg_med_luma <= black_thr * 2.5 or (clip_med_sharp >= 1.0 and seg_med_sharp < clip_med_sharp * blur_r):
                        trimmed_tail_count += 1
                continue
            if seg_med_luma <= black_thr:
                if trim_artifact_tail and s1 == n: trimmed_tail_count += 1
                continue
            was_trimmed = False
            eff_e = s1
            if trim_artifact_tail:
                eff_e, was_trimmed = _trim_tail(
                    s0, s1, min_f, motion, luma_means, sharp_vars,
                    seg_med_luma, seg_med_sharp, blur_r, black_thr,
                )
            if was_trimmed: trimmed_tail_count += 1
            if eff_e - s0 < min_f: continue
            c0 = s0
            while c0 < eff_e:
                c1 = min(eff_e, c0 + max_f)
                if eff_e - c1 < min_f: c1 = eff_e
                if c1 - c0 < min_f: break
                if c1 - c0 > max_f:
                    # Split evenly so no oversized chunk escapes max_moment_s.
                    c1 = c0 + max_f
                trans_m = motion[c0 + 1:c1]
                peak_rel = int(np.argmax(trans_m)) + 1 if trans_m else 0
                peak_f = c0 + peak_rel
                peak_m = float(max(trans_m)) if trans_m else 0.0
                mean_m = float(sum(trans_m) / len(trans_m)) if trans_m else 0.0
                settle_f = c1 - 1
                settle_thr = max(0.35, 0.35 * peak_m)
                for k in range(peak_f + 1, c1):
                    if motion[k] <= settle_thr: settle_f = k; break
                m_idx += 1
                moments.append(KeyMomentSpec(
                    moment_id=f"{src_id}_m{m_idx:02d}",
                    source_id=src_id,
                    start_frame=c0,
                    impact_peak_frame=peak_f,
                    settled_frame=settle_f,
                    end_frame=c1,
                    start_s=round(c0 / fps_f, 4),
                    peak_s=round(peak_f / fps_f, 4),
                    settled_s=round(settle_f / fps_f, 4),
                    end_s=round(c1 / fps_f, 4),
                    duration_s=round((c1 - c0) / fps_f, 4),
                    energy_tier=_tier(peak_m),
                    peak_motion_score=round(peak_m, 4),
                    mean_motion_score=round(mean_m, 4),
                    mean_luma_255=round(float(np.mean(luma_means[c0:c1])), 3),
                    artifact_tail_trimmed=was_trimmed if c1 == eff_e else False,
                    signature=_signature(u8_seq[peak_f], np),
                ))
                if c1 >= eff_e: break
                c0 = c1

    defects = [] if moments else ["no_valid_moments_harvested"]
    return _dump({
        "passed": not defects,
        "defects": defects,
        "fps": fps_f,
        "source_count": len(clips),
        "moment_count": len(moments),
        "trimmed_tail_count": trimmed_tail_count,
        "cut_indices_by_source": cut_indices_by_source,
        "moments": [m.to_dict() for m in moments],
    })


def _as_moment(item: KeyMomentSpec | Mapping[str, Any]) -> KeyMomentSpec:
    if isinstance(item, KeyMomentSpec): return item
    if not isinstance(item, Mapping): raise ValueError("moment must be KeyMomentSpec or mapping")
    data = dict(item)
    if "signature" in data and isinstance(data["signature"], Sequence):
        data["signature"] = tuple(float(v) for v in data["signature"])
    try: return KeyMomentSpec(**data)
    except TypeError as exc: raise ValueError(f"invalid KeyMomentSpec mapping: {exc}") from exc


def _sig_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def plan_harvested_edl(
    moments: Sequence[KeyMomentSpec | Mapping[str, Any]],
    target_slots: Sequence[Mapping[str, Any]], *,
    pin: Mapping[str, str] | None = None,
    exclude: Sequence[str] = (),
    lead_s: float = 0.0,
    max_recycle_ratio: float = 0.35,
    snap_to_host_boundary: bool = True,
) -> dict[str, Any]:
    """Map harvested moments onto narrative or beat-synced target slots with peak alignment and recycle control."""
    if isinstance(moments, (str, bytes)) or not isinstance(moments, Sequence) or not moments:
        raise ValueError("moments must be a non-empty sequence")
    if isinstance(target_slots, (str, bytes)) or not isinstance(target_slots, Sequence) or not target_slots:
        raise ValueError("target_slots must be a non-empty sequence")
    lead_f = _num(lead_s, "lead_s", lo=-2.0, hi=2.0)
    max_rec = _num(max_recycle_ratio, "max_recycle_ratio", lo=0.0, hi=1.0)
    _bool(snap_to_host_boundary, "snap_to_host_boundary")
    if isinstance(exclude, (str, bytes)) or not isinstance(exclude, Sequence):
        raise ValueError("exclude must be a sequence of strings")
    excl_set: set[str] = set()
    for x in exclude:
        if not isinstance(x, str) or not x.strip(): raise ValueError("exclude entries must be non-empty strings")
        excl_set.add(x.strip())
    pin_map: dict[str, str] = {}
    if pin is not None:
        if not isinstance(pin, Mapping): raise ValueError("pin must be a mapping")
        for k, v in pin.items():
            if not isinstance(k, str) or not isinstance(v, str) or not k.strip() or not v.strip():
                raise ValueError("pin entries must be non-empty str -> str")
            pin_map[k.strip()] = v.strip()

    all_m = [_as_moment(m) for m in moments]
    pool = [m for m in all_m if m.moment_id not in excl_set and m.source_id not in excl_set]
    by_id = {m.moment_id: m for m in pool}
    defects: list[str] = []
    if not pool:
        return _dump({
            "passed": False, "defects": ["no_candidate_moments"], "slot_count": len(target_slots),
            "assignment_count": 0, "recycle_ratio": 0.0, "source_recycle_ratio": 0.0,
            "unique_sources": 0, "assignments": [],
        })

    norm_slots: list[dict[str, Any]] = []
    seen_sids: set[str] = set()
    prev_t: float | None = None; prev_end: float | None = None
    for raw_s in target_slots:
        if not isinstance(raw_s, Mapping): raise ValueError("each target slot must be a mapping")
        sid = raw_s.get("slot_id")
        if not isinstance(sid, str) or not sid.strip(): raise ValueError("slot_id must be non-empty str")
        sid = sid.strip()
        if sid in seen_sids and "duplicate_slot_id" not in defects: defects.append("duplicate_slot_id")
        seen_sids.add(sid)
        t_raw = raw_s["target_s"] if "target_s" in raw_s else raw_s.get("start_s")
        t_s = _num(t_raw, "target_s", lo=0.0)
        dur_s = _num(raw_s.get("duration_s"), "duration_s", lo=0.04, hi=60.0)
        if prev_t is not None and (t_s < prev_t - 1e-9 or (prev_end is not None and t_s < prev_end - 1e-9)):
            if "slot_out_of_order_or_overlap" not in defects: defects.append("slot_out_of_order_or_overlap")
        prev_t, prev_end = t_s, t_s + dur_s
        tier = raw_s.get("energy_tier")
        if tier is not None and tier not in VALID_ENERGY_TIERS: raise ValueError(f"invalid slot energy_tier: {tier!r}")
        hs = _num(raw_s["host_start_s"], "host_start_s", lo=0.0) if raw_s.get("host_start_s") is not None else None
        he = _num(raw_s["host_end_s"], "host_end_s", lo=0.0) if raw_s.get("host_end_s") is not None else None
        if hs is not None and he is not None and he <= hs: raise ValueError("host_end_s must be > host_start_s")
        prefer_settled = _bool(raw_s["prefer_settled"], "prefer_settled") if "prefer_settled" in raw_s else False
        norm_slots.append({"slot_id": sid, "target_s": t_s, "duration_s": dur_s, "energy_tier": tier, "host_start_s": hs, "host_end_s": he, "prefer_settled": prefer_settled})

    used_m: set[str] = set(); used_src: set[str] = set()
    recycled_m = 0; recycled_src = 0
    prev_sig: tuple[float, ...] | None = None
    assignments: list[dict[str, Any]] = []
    for sl in norm_slots:
        sid, dur_s, t_s = sl["slot_id"], sl["duration_s"], sl["target_s"]
        chosen: KeyMomentSpec | None = None
        if sid in pin_map:
            chosen = by_id.get(pin_map[sid])
            if chosen is None:
                if "pinned_moment_unavailable" not in defects: defects.append("pinned_moment_unavailable")
                continue
        else:
            def _score(m: KeyMomentSpec) -> tuple[float, ...]:
                unused_m = 1.0 if m.moment_id not in used_m else 0.0
                unused_s = 1.0 if m.source_id not in used_src else 0.0
                tier_match = 1.0 if (sl["energy_tier"] is None or m.energy_tier == sl["energy_tier"]) else 0.0
                dur_fit = -abs(m.duration_s - dur_s)
                col_pen = -_sig_dist(prev_sig, m.signature) if prev_sig is not None else 0.0
                return (unused_m, unused_s, tier_match, dur_fit, 0.25 * col_pen)
            chosen = max(pool, key=_score)
        if chosen.moment_id in used_m: recycled_m += 1
        if chosen.source_id in used_src: recycled_src += 1
        used_m.add(chosen.moment_id); used_src.add(chosen.source_id)

        anchor_src_s = chosen.settled_s if sl["prefer_settled"] else chosen.peak_s
        desired_anchor_dst = t_s + lead_s
        dst_s = max(0.0, desired_anchor_dst - (anchor_src_s - chosen.start_s)) if lead_s != 0.0 else t_s
        dst_e = dst_s + dur_s
        snapped = False
        if snap_to_host_boundary:
            hs, he = sl["host_start_s"], sl["host_end_s"]
            can_fit = (hs is None or he is None or dur_s <= (he - hs) + 1e-9)
            if can_fit:
                if hs is not None and abs(dst_s - hs) <= 0.15:
                    dst_s = hs; dst_e = dst_s + dur_s; snapped = True
                if he is not None and (dst_e > he + 1e-9 or abs(dst_e - he) <= 0.15):
                    cand_s = he - dur_s
                    if cand_s >= -1e-9 and (hs is None or cand_s >= hs - 1e-9):
                        dst_s = max(0.0, cand_s); dst_e = he; snapped = True
        src_s = max(chosen.start_s, min(anchor_src_s, chosen.end_s - min(dur_s, chosen.duration_s)))
        if not sl["prefer_settled"]:
            src_s = max(chosen.start_s, min(chosen.peak_s - min(0.2 * dur_s, chosen.duration_s * 0.25), chosen.end_s - min(dur_s, chosen.duration_s)))
        src_e = min(chosen.end_s, src_s + dur_s)
        assignments.append({
            "slot_id": sid, "moment_id": chosen.moment_id, "source_id": chosen.source_id,
            "energy_tier": chosen.energy_tier, "pinned": sid in pin_map,
            "dst_start_s": round(dst_s, 4), "dst_end_s": round(dst_e, 4),
            "src_start_s": round(src_s, 4), "src_end_s": round(src_e, 4),
            "peak_offset_s": round(max(0.0, chosen.peak_s - src_s), 4),
            "anchor_offset_s": round(max(0.0, anchor_src_s - src_s), 4),
            "snapped_to_host": snapped,
        })
        prev_sig = chosen.signature

    n_asg = len(assignments)
    n_denom = max(1, len(norm_slots))
    rec_ratio = recycled_m / float(n_denom)
    src_rec_ratio = recycled_src / float(n_denom)
    if rec_ratio > max_rec + 1e-9: defects.append("excess_shot_recycling")
    return _dump({
        "passed": not defects, "defects": defects, "slot_count": len(norm_slots),
        "assignment_count": n_asg, "recycle_ratio": round(rec_ratio, 4),
        "source_recycle_ratio": round(src_rec_ratio, 4), "unique_sources": len(used_src),
        "assignments": assignments,
    })
