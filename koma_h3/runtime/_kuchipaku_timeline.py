"""Audio-driven on-2s anime Kuchipaku lip-sync timeline and protocols (Apache-2.0)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

KUCHIPAKU_STATES: tuple[str, ...] = ("closed", "half", "open")
_STATE_TO_ACTIVITY: dict[str, float] = {"closed": 0.0, "half": 0.5, "open": 1.0}


@dataclass(frozen=True)
class KuchipakuSpec:
    """Configuration for audio-driven on-2s anime Kuchipaku lip-sync and blinks."""

    fps: float = 24.0
    on_twos: bool = True
    closed_thresh: float = 0.08
    open_thresh: float = 0.38
    silence_gate_dbfs: float = -42.0
    hysteresis_frames: int = 2
    blink_interval_s_range: tuple[float, float] = (3.2, 4.5)
    feather_px: int = 6
    seed: int = 42

    def __post_init__(self) -> None:
        fps_f = float(self.fps)
        if not (math.isfinite(fps_f) and fps_f > 0.0):
            raise ValueError(f"KuchipakuSpec.fps must be finite and > 0, got {self.fps!r}")
        c_thr, o_thr = float(self.closed_thresh), float(self.open_thresh)
        if not (math.isfinite(c_thr) and math.isfinite(o_thr) and 0.0 <= c_thr < o_thr <= 1.0):
            raise ValueError(f"Require 0 <= closed_thresh < open_thresh <= 1, got ({self.closed_thresh!r}, {self.open_thresh!r})")
        sg = float(self.silence_gate_dbfs)
        if not (math.isfinite(sg) and sg <= 0.0):
            raise ValueError(f"silence_gate_dbfs must be finite and <= 0.0, got {self.silence_gate_dbfs!r}")
        if isinstance(self.hysteresis_frames, bool) or int(self.hysteresis_frames) < 0:
            raise ValueError(f"hysteresis_frames must be an int >= 0, got {self.hysteresis_frames!r}")
        if not isinstance(self.blink_interval_s_range, (tuple, list)) or len(self.blink_interval_s_range) != 2:
            raise ValueError(f"blink_interval_s_range must be a 2-tuple (min_s, max_s), got {self.blink_interval_s_range!r}")
        b_lo, b_hi = float(self.blink_interval_s_range[0]), float(self.blink_interval_s_range[1])
        if not (math.isfinite(b_lo) and math.isfinite(b_hi) and 0.0 < b_lo <= b_hi):
            raise ValueError(f"blink_interval_s_range must satisfy 0 < lo <= hi, got {self.blink_interval_s_range!r}")
        if isinstance(self.feather_px, bool) or int(self.feather_px) < 0:
            raise ValueError(f"feather_px must be an int >= 0, got {self.feather_px!r}")
        if isinstance(self.seed, bool):
            raise ValueError("seed must be an int, not bool")
        object.__setattr__(self, "fps", fps_f)
        object.__setattr__(self, "on_twos", bool(self.on_twos))
        object.__setattr__(self, "closed_thresh", c_thr)
        object.__setattr__(self, "open_thresh", o_thr)
        object.__setattr__(self, "silence_gate_dbfs", sg)
        object.__setattr__(self, "hysteresis_frames", int(self.hysteresis_frames))
        object.__setattr__(self, "blink_interval_s_range", (b_lo, b_hi))
        object.__setattr__(self, "feather_px", int(self.feather_px))
        object.__setattr__(self, "seed", int(self.seed))

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "fps": self.fps,
            "on_twos": self.on_twos,
            "closed_thresh": self.closed_thresh,
            "open_thresh": self.open_thresh,
            "silence_gate_dbfs": self.silence_gate_dbfs,
            "hysteresis_frames": self.hysteresis_frames,
            "blink_interval_s_range": list(self.blink_interval_s_range),
            "feather_px": self.feather_px,
            "seed": self.seed,
        }
        json.dumps(payload, allow_nan=False)
        return payload


@runtime_checkable
class KuchipakuMouthGeneratorProtocol(Protocol):
    """Pluggable backend protocol for anime mouth/blink cel generation."""

    @property
    def backend_id(self) -> str:
        """Identifier of the mouth-cel backend."""
        ...

    def generate_mouth_cels(
        self,
        ref_image_path: Path | str,
        *,
        out_dir: Path | str,
        seed: int = 20266101,
        expressions: Sequence[str] = KUCHIPAKU_STATES,
    ) -> Mapping[str, Any]:
        """Generate aligned closed/half/open mouth cels (and optional blink cel)."""
        ...


def compute_audio_kuchipaku_timeline(
    mono_f32: Any,
    sr: int,
    *,
    spec: KuchipakuSpec | None = None,
    num_frames: int | None = None,
) -> dict[str, Any]:
    """Map mono float audio onto closed/half/open anime Kuchipaku states with silence lock and blinks."""
    cfg = spec if spec is not None else KuchipakuSpec()
    sr_i = int(sr)
    if isinstance(sr, bool) or sr_i <= 0:
        raise ValueError(f"sr must be a positive int, got {sr!r}")

    audio = np.asarray(mono_f32, dtype=np.float32)
    if audio.ndim == 2 and audio.shape[1] == 1:
        audio = audio[:, 0]
    if audio.ndim != 1:
        raise ValueError(f"mono_f32 must be 1-D mono audio, got shape {tuple(audio.shape)}")
    if audio.size > 0 and not np.all(np.isfinite(audio)):
        raise ValueError("mono_f32 contains non-finite values")

    if num_frames is not None:
        if isinstance(num_frames, bool) or int(num_frames) < 1:
            raise ValueError(f"num_frames must be an int >= 1, got {num_frames!r}")
        n_frames = int(num_frames)
    elif audio.size == 0:
        n_frames = 1
    else:
        n_frames = max(1, int(math.ceil((float(audio.size) / float(sr_i)) * cfg.fps)))

    samples_per_frame = float(sr_i) / cfg.fps
    rms_dbfs_list: list[float] = []
    centroid_hz_list: list[float] = []
    for i in range(n_frames):
        s0 = int(round(i * samples_per_frame))
        s1 = max(s0 + 1, int(round((i + 1) * samples_per_frame)))
        seg = np.zeros((0,), dtype=np.float32) if s0 >= audio.size else audio[s0 : min(audio.size, s1)]
        if seg.size == 0:
            rms, centroid_hz = 0.0, 0.0
        else:
            rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
            if rms < 1e-9 or seg.size < 4:
                centroid_hz = 0.0
            else:
                win = np.hanning(seg.size).astype(np.float64)
                spec_mag = np.abs(np.fft.rfft(seg.astype(np.float64) * win))
                mag_sum = float(np.sum(spec_mag))
                centroid_hz = 0.0 if mag_sum <= 1e-12 else float(np.sum(np.fft.rfftfreq(seg.size, d=1.0 / float(sr_i)) * spec_mag) / mag_sum)
        rms_dbfs_list.append(20.0 * math.log10(max(rms, 1e-12)))
        centroid_hz_list.append(centroid_hz)

    rms_db_arr = np.asarray(rms_dbfs_list, dtype=np.float64)
    noise_p15_dbfs = float(np.percentile(rms_db_arr, 15.0)) if n_frames >= 8 else -96.0
    adaptive_floor_dbfs = max(cfg.silence_gate_dbfs, noise_p15_dbfs + 6.0) if noise_p15_dbfs <= -30.0 else cfg.silence_gate_dbfs
    max_rms_dbfs = float(np.max(rms_db_arr)) if rms_db_arr.size else -240.0
    dyn_range_db = max(12.0, max(max_rms_dbfs, adaptive_floor_dbfs + 18.0) - adaptive_floor_dbfs)

    hard_silent: list[bool] = []
    openness: list[float] = []
    raw_states: list[str] = []
    for i in range(n_frames):
        db = rms_dbfs_list[i]
        is_sil = db <= adaptive_floor_dbfs
        hard_silent.append(is_sil)
        if is_sil:
            openness.append(0.0)
            raw_states.append("closed")
        else:
            norm_e = max(0.0, min(1.0, (db - adaptive_floor_dbfs) / dyn_range_db))
            cent_norm = max(0.0, min(1.0, (centroid_hz_list[i] - 250.0) / 2200.0))
            val = max(0.0, min(1.0, 0.75 * norm_e + 0.25 * cent_norm * min(1.0, norm_e * 2.0)))
            openness.append(val)
            raw_states.append("closed" if val < cfg.closed_thresh else ("open" if val >= cfg.open_thresh else "half"))

    hyst_req = max(1, cfg.hysteresis_frames)
    hyst_states: list[str] = []
    cur_state, pending_state, pending_count = raw_states[0], None, 0
    for i in range(n_frames):
        if hard_silent[i]:
            cur_state, pending_state, pending_count = "closed", None, 0
            hyst_states.append("closed")
            continue
        target = raw_states[i]
        if i == 0 or target == cur_state or hyst_req <= 1:
            cur_state, pending_state, pending_count = target, None, 0
        else:
            if target == pending_state:
                pending_count += 1
            else:
                pending_state, pending_count = target, 1
            if pending_count >= hyst_req:
                cur_state, pending_state, pending_count = target, None, 0
        hyst_states.append(cur_state)

    if cfg.on_twos:
        final_states = list(hyst_states)
        for i in range(0, n_frames, 2):
            if i + 1 >= n_frames:
                break
            if hard_silent[i] and hard_silent[i + 1]:
                final_states[i] = final_states[i + 1] = "closed"
            elif hard_silent[i]:
                final_states[i] = "closed"
            elif hard_silent[i + 1]:
                final_states[i + 1] = "closed"
            else:
                final_states[i + 1] = final_states[i]
    else:
        final_states = hyst_states

    activity = [_STATE_TO_ACTIVITY[s] for s in final_states]
    sil_indices = [i for i, flag in enumerate(hard_silent) if flag]
    silent_twitch = float(sum(1 for i in sil_indices if activity[i] > 0.0)) / float(len(sil_indices)) if sil_indices else 0.0

    rng = np.random.default_rng(cfg.seed)
    lo_s, hi_s = cfg.blink_interval_s_range
    blink_starts: list[int] = []
    blink_frames_set: set[int] = set()
    blink_hold = 3
    t_s = float(rng.uniform(lo_s, hi_s))
    dur_s = float(n_frames) / cfg.fps
    while t_s < dur_s:
        idx = int(round(t_s * cfg.fps))
        if 0 <= idx < n_frames:
            blink_starts.append(idx)
            for k in range(idx, min(n_frames, idx + blink_hold)):
                blink_frames_set.add(k)
        t_s += max(float(rng.uniform(lo_s, hi_s)), float(blink_hold + 1) / cfg.fps)

    result = {
        "fps": cfg.fps, "on_twos": cfg.on_twos, "num_frames": n_frames,
        "states": final_states, "mouth_open_activity": activity,
        "openness_curve": [round(float(v), 5) for v in openness],
        "rms_dbfs": [round(float(v), 3) for v in rms_dbfs_list],
        "centroid_hz": [round(float(v), 2) for v in centroid_hz_list],
        "hard_silent_mask": hard_silent,
        "adaptive_silence_floor_dbfs": round(float(adaptive_floor_dbfs), 3),
        "blink_frames": sorted(blink_frames_set), "blink_starts": blink_starts,
        "blink_hold_frames": blink_hold, "silent_mouth_twitch": round(silent_twitch, 6),
    }
    json.dumps(result, allow_nan=False)
    return result


__all__ = [
    "KUCHIPAKU_STATES",
    "KuchipakuMouthGeneratorProtocol",
    "KuchipakuSpec",
    "_STATE_TO_ACTIVITY",
    "compute_audio_kuchipaku_timeline",
]
