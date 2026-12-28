# SPDX-License-Identifier: Apache-2.0
"""Clean-room 60fps beat-sync FX, act color grade, comic inset compositor, and EDL audit (lazy cv2/numpy)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any

from koma_h3.v3.satsuei.cel_purify_v3 import _cv_np, _dump, _int, _normalize_frame_seq, _num

VALID_COLOR_GRADES: tuple[str, ...] = ("neutral", "cool", "warm", "neon", "punch")
_GRADE_PARAMS: dict[str, tuple[tuple[float, float, float], float, float]] = {
    "neutral": ((1.0, 1.0, 1.0), 1.0, 0.0),
    "cool": ((0.94, 0.99, 1.08), 1.04, -3.0),
    "warm": ((1.08, 1.01, 0.91), 1.04, 2.0),
    "neon": ((1.06, 0.95, 1.12), 1.12, -2.0),
    "punch": ((1.04, 1.00, 1.04), 1.15, -4.0),
}


@dataclass(frozen=True)
class BeatFxShotSpec:
    """Per-shot deterministic 60fps beat-sync FX specification."""
    shot_id: str
    act_id: str
    start_s: float
    duration_s: float
    source_shot_id: str
    punch_zoom: float = 0.0
    shake_px: float = 0.0
    rgb_split_px: float = 0.0
    bloom_flash: float = 0.0
    bloom_tint_rgb: tuple[int, int, int] = (255, 255, 255)
    speed_ramp_start: float = 1.0
    speed_ramp_end: float = 1.0
    color_grade: str = "neutral"
    inset_box_norm: tuple[float, float, float, float] | None = None
    inset_border_px: int = 3
    decay_rate: float = 5.0

    def __post_init__(self) -> None:
        for nm in ("shot_id", "act_id", "source_shot_id"):
            v = getattr(self, nm)
            if not isinstance(v, str) or not v.strip(): raise ValueError(f"{nm} must be non-empty str")
        if self.color_grade not in VALID_COLOR_GRADES: raise ValueError(f"invalid color_grade: {self.color_grade!r}")
        _num(self.start_s, "start_s", lo=0.0)
        _num(self.duration_s, "duration_s", lo=0.01, hi=120.0)
        _num(self.punch_zoom, "punch_zoom", lo=0.0, hi=0.5)
        _num(self.shake_px, "shake_px", lo=0.0, hi=40.0)
        _num(self.rgb_split_px, "rgb_split_px", lo=0.0, hi=24.0)
        _num(self.bloom_flash, "bloom_flash", lo=0.0, hi=1.0)
        _num(self.speed_ramp_start, "speed_ramp_start", lo=0.2, hi=2.2)
        _num(self.speed_ramp_end, "speed_ramp_end", lo=0.2, hi=2.2)
        _num(self.decay_rate, "decay_rate", lo=0.1, hi=30.0)
        _int(self.inset_border_px, "inset_border_px", lo=0, hi=24)
        if isinstance(self.bloom_tint_rgb, (str, bytes)) or not isinstance(self.bloom_tint_rgb, Sequence) or len(self.bloom_tint_rgb) != 3:
            raise ValueError("bloom_tint_rgb must be 3 ints in [0, 255]")
        for c in self.bloom_tint_rgb: _int(c, "bloom_tint_channel", lo=0, hi=255)
        if self.inset_box_norm is not None:
            if isinstance(self.inset_box_norm, (str, bytes)) or not isinstance(self.inset_box_norm, Sequence) or len(self.inset_box_norm) != 4:
                raise ValueError("inset_box_norm must be (y0,y1,x0,x1) in [0,1]")
            y0, y1, x0, x1 = (_num(v, "inset_box_norm", lo=0.0, hi=1.0) for v in self.inset_box_norm)
            if not (y0 < y1 and x0 < x1): raise ValueError("inset_box_norm requires y0 < y1 and x0 < x1")

    def to_dict(self) -> dict[str, Any]: return _dump(asdict(self))


def _apply_grade(f: Any, grade: str, np: Any) -> Any:
    gains, contrast, bias = _GRADE_PARAMS[grade]
    out = (f - 127.5) * contrast + 127.5 + bias
    return np.clip(out * np.asarray(gains, dtype=np.float32).reshape(1, 1, 3), 0.0, 255.0)


def render_beat_fx_shot(
    frames: Any, spec: BeatFxShotSpec, *, fps: float = 60.0, inset_frames: Any = None,
) -> dict[str, Any]:
    """Render deterministic 60fps beat-sync FX + optional comic inset panel (consistent uint8/float32)."""
    cv2, np = _cv_np()
    if not isinstance(spec, BeatFxShotSpec): raise ValueError("spec must be BeatFxShotSpec")
    fps_f = _num(fps, "fps", lo=1.0, hi=240.0)
    is_4d = isinstance(frames, np.ndarray) and frames.ndim == 4
    seq_in = [frames[i] for i in range(frames.shape[0])] if is_4d else (list(frames) if isinstance(frames, Sequence) and not isinstance(frames, (str, bytes)) else [frames])
    if not seq_in: raise ValueError("frames must be non-empty")
    is_flt = np.issubdtype(np.asarray(seq_in[0]).dtype, np.floating)
    u8_seq, is_unit = _normalize_frame_seq(seq_in, np)
    in_n = len(u8_seq)
    out_n = max(1, int(round(spec.duration_s * fps_f)))

    inset_u8: list[Any] | None = None
    if inset_frames is not None:
        if spec.inset_box_norm is None: raise ValueError("inset_box_norm required when inset_frames provided")
        inset_u8, _ = _normalize_frame_seq(inset_frames, np)

    # Monotonic speed-ramp integration maps output frame t in [0..out_n-1] onto [0..in_n-1].
    rates = [spec.speed_ramp_start + (spec.speed_ramp_end - spec.speed_ramp_start) * (i / float(max(out_n - 1, 1))) for i in range(out_n)]
    cum: list[float] = [0.0]
    for r in rates[1:]: cum.append(cum[-1] + r)
    tot = cum[-1] if cum[-1] > 1e-6 else 1.0
    src_map = [min(in_n - 1, int(round((c / tot) * max(in_n - 1, 0)))) if out_n > 1 else 0 for c in cum]

    tint = np.asarray(spec.bloom_tint_rgb, dtype=np.float32).reshape(1, 1, 3)
    out_frames: list[Any] = []; inset_drawn = False
    for i in range(out_n):
        t_norm = i / float(max(out_n - 1, 1)) if out_n > 1 else 0.0
        env = math.exp(-spec.decay_rate * t_norm)
        f = _apply_grade(u8_seq[src_map[i]].astype(np.float32), spec.color_grade, np)
        h, w = f.shape[:2]
        zoom = 1.0 + spec.punch_zoom * env
        sx = spec.shake_px * env * math.sin(i * 1.9)
        sy = spec.shake_px * env * math.cos(i * 2.3)
        if zoom > 1.0005 or abs(sx) > 0.05 or abs(sy) > 0.05:
            m = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, zoom)
            m[0, 2] += sx; m[1, 2] += sy
            f = cv2.warpAffine(f, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        dx = spec.rgb_split_px * env
        if dx > 0.05:
            shift = max(1, int(round(dx)))
            r_ch = np.pad(f[..., 0], ((0, 0), (shift, 0)), mode="edge")[:, :w]
            b_ch = np.pad(f[..., 2], ((0, 0), (0, shift)), mode="edge")[:, shift:]
            f = np.stack([r_ch, f[..., 1], b_ch], axis=-1)
        if spec.bloom_flash > 0.001:
            a = float(min(1.0, spec.bloom_flash * env))
            f = np.clip(f + a * (tint * (1.0 - f / 255.0)), 0.0, 255.0)
        res = np.clip(np.round(f), 0.0, 255.0).astype(np.uint8)
        if inset_u8 is not None and spec.inset_box_norm is not None:
            y0n, y1n, x0n, x1n = spec.inset_box_norm
            y0, y1 = int(round(y0n * h)), max(int(round(y0n * h)) + 2, int(round(y1n * h)))
            x0, x1 = int(round(x0n * w)), max(int(round(x0n * w)) + 2, int(round(x1n * w)))
            y1, x1 = min(h, y1), min(w, x1)
            ih, iw = y1 - y0, x1 - x0
            if ih >= 4 and iw >= 4:
                ins = cv2.resize(inset_u8[i % len(inset_u8)], (iw, ih), interpolation=cv2.INTER_AREA)
                b = min(spec.inset_border_px, ih // 4, iw // 4)
                if b > 0:
                    ins[:b, :] = 12; ins[-b:, :] = 12; ins[:, :b] = 12; ins[:, -b:] = 12
                res[y0:y1, x0:x1] = ins; inset_drawn = True
        if is_flt:
            out_frames.append((res.astype(np.float32) / 255.0) if is_unit else res.astype(np.float32))
        else:
            out_frames.append(res)

    meta = _dump({
        "shot_id": spec.shot_id, "act_id": spec.act_id, "fps": fps_f,
        "input_frame_count": in_n, "output_frame_count": out_n,
        "source_indices": src_map, "inset_applied": inset_drawn,
    })
    return {**meta, "frames": out_frames}


def audit_beat_fx_edl(
    shots: Sequence[BeatFxShotSpec | Mapping[str, Any]], *, bpm: float,
    beat_times_s: Sequence[float] | None = None, max_recycle_ratio: float = 0.35,
    max_mean_beat_err_ms: float = 20.0, wcag_max_flashes_per_s: float = 3.0,
) -> dict[str, Any]:
    """Audit shot recycling, beat-grid sync precision, WCAG <=3Hz flash rate, and multi-act progression."""
    if isinstance(shots, (str, bytes)) or not isinstance(shots, Sequence) or not shots:
        raise ValueError("shots must be non-empty sequence")
    bpm_f = _num(bpm, "bpm", lo=40.0, hi=240.0)
    max_rec = _num(max_recycle_ratio, "max_recycle_ratio", lo=0.0, hi=1.0)
    max_err = _num(max_mean_beat_err_ms, "max_mean_beat_err_ms", lo=0.0, hi=500.0)
    max_fl = _num(wcag_max_flashes_per_s, "wcag_max_flashes_per_s", lo=0.5, hi=10.0)

    specs: list[BeatFxShotSpec] = []
    for s in shots:
        if isinstance(s, BeatFxShotSpec): specs.append(s)
        elif isinstance(s, Mapping):
            try: specs.append(BeatFxShotSpec(**dict(s)))
            except TypeError as exc: raise ValueError(f"invalid BeatFxShotSpec mapping: {exc}") from exc
        else: raise ValueError("each shot must be BeatFxShotSpec or mapping")

    recycled = 0; seen_sources: set[str] = set(); seen_sids: set[str] = set()
    acts: set[str] = set(); flash_ts: list[float] = []; cut_ts: list[float] = []
    defects: list[str] = []
    prev_start: float | None = None; prev_end: float | None = None
    for i, sp in enumerate(specs):
        acts.add(sp.act_id)
        if sp.shot_id in seen_sids and "duplicate_shot_id" not in defects: defects.append("duplicate_shot_id")
        seen_sids.add(sp.shot_id)
        if prev_start is not None and (sp.start_s < prev_start - 1e-9 or (prev_end is not None and sp.start_s < prev_end - 1e-9)):
            if "edl_out_of_order_or_overlap" not in defects: defects.append("edl_out_of_order_or_overlap")
        prev_start, prev_end = sp.start_s, sp.start_s + sp.duration_s
        if sp.source_shot_id in seen_sources: recycled += 1
        seen_sources.add(sp.source_shot_id)
        if sp.bloom_flash >= 0.25: flash_ts.append(sp.start_s)
        if i > 0: cut_ts.append(sp.start_s)

    n = len(specs)
    recycle_ratio = recycled / float(n)
    period = 60.0 / bpm_f
    if beat_times_s is not None:
        if isinstance(beat_times_s, (str, bytes)) or not isinstance(beat_times_s, Sequence) or not beat_times_s:
            raise ValueError("beat_times_s must be non-empty sequence")
        beats = [_num(b, "beat_time_s", lo=0.0) for b in beat_times_s]
        errs_ms = [min(abs(t - bt) for bt in beats) * 1000.0 for t in cut_ts]
    else:
        errs_ms = [abs(t - round(t / period) * period) * 1000.0 for t in cut_ts]
    mean_err_ms = (sum(errs_ms) / float(len(errs_ms))) if errs_ms else 0.0

    flash_ts.sort()
    max_window_flashes = 0
    for j, t0 in enumerate(flash_ts):
        cnt = sum(1 for tk in flash_ts[j:] if tk < t0 + 1.0 - 1e-9)
        if cnt > max_window_flashes: max_window_flashes = cnt

    if recycle_ratio > max_rec + 1e-9: defects.append("beat_fx_excess_shot_recycling")
    if mean_err_ms > max_err + 1e-9: defects.append("beat_fx_grid_drift")
    if max_window_flashes > max_fl + 1e-9: defects.append("beat_fx_wcag_flash_violation")
    if len(acts) < 2: defects.append("beat_fx_single_act_flat")

    return _dump({
        "passed": not defects, "defects": defects, "shot_count": n,
        "distinct_acts": len(acts), "recycle_ratio": round(recycle_ratio, 4),
        "mean_beat_err_ms": round(mean_err_ms, 3), "max_flashes_per_1s": max_window_flashes,
    })
