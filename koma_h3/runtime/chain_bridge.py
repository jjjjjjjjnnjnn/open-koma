"""Chain bridge alignment & seam normalization helpers (`H3ChainNormalize`).

Zero top-level torch import. Matches `MiniMaxH3AddGuide` exact frame-index and
clip-length rules from `ComfyUI/comfy_extras/nodes_minimax_h3.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from koma_h3.contracts import BeatGridSpec, CameraOpticsSpec, CutFramePlan
from koma_h3.runtime.h3_graph import FRAME_RESCALE, H3_AUDIO_LATENT_FPS, H3_FPS, align_h3_frames


@dataclass(frozen=True)
class RationalCutFramePlan(CutFramePlan):
    """`CutFramePlan` preserving exact rational `delivery_fps: Fraction` (e.g. `24000/1001`)."""

    delivery_fps: Fraction = Fraction(24, 1)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        frac = self.delivery_fps if isinstance(self.delivery_fps, Fraction) else Fraction(self.delivery_fps)
        if frac <= 0:
            raise ValueError(f"delivery_fps must be > 0, got {self.delivery_fps!r}")
        object.__setattr__(self, "delivery_fps", float(frac))
        super().__post_init__()
        object.__setattr__(self, "delivery_fps", frac)

    @property
    def delivery_fps_rational(self) -> str:
        return f"{self.delivery_fps.numerator}/{self.delivery_fps.denominator}"

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "shot_index": self.shot_index,
            "start_frame": self.start_frame,
            "keep_frames": self.keep_frames,
            "generate_frames": self.generate_frames,
            "extra_frames": self.extra_frames,
            "conditioning_fps": self.conditioning_fps,
            "delivery_fps": float(self.delivery_fps),
            "delivery_fps_rational": self.delivery_fps_rational,
        }
        json.dumps(payload, allow_nan=False)
        return payload


def align_guide_clip_length(n_frames: int) -> int:
    """Match MiniMaxH3AddGuide cropping rule (rounds DOWN to 17k+5, or 1 if < 5)."""
    n = int(n_frames)
    if n < 5:
        return 1
    while n % 17 != 5:
        n -= 1
    return n


def resolve_add_guide_frame_index(frame_idx: int, target_frame_count: int, guide_frames: int = 1) -> int:
    """Resolve and validate positive/negative AddGuide anchor indices."""
    total = int(target_frame_count)
    if total < 5:
        raise ValueError(f"target_frame_count must be >= 5, got {total}")
    gf = align_guide_clip_length(guide_frames)
    resolved = int(frame_idx) if int(frame_idx) >= 0 else total + int(frame_idx)
    if resolved < 0 or resolved + gf > total:
        raise ValueError(
            f"Guide clip of {gf} frames at frame_idx={frame_idx} (resolved={resolved}) "
            f"does not fit in target video of {total} frames"
        )
    return resolved


def compute_tail_audio_window(
    source_frame_count: int,
    overlap_frames: int,
    *,
    sample_rate: int = 32000,
    fps: int = H3_FPS,
) -> dict[str, int | float]:
    """Compute exact sample slice & H3 audio latent budget for tail-audio continuation."""
    src_frames = max(1, int(source_frame_count))
    ov = align_guide_clip_length(max(1, min(src_frames, int(overlap_frames))))
    start_frame = src_frames - ov
    start_s = start_frame / float(fps)
    dur_s = ov / float(fps)
    audio_latent_frames = max(1, round(dur_s * H3_AUDIO_LATENT_FPS))
    # Verify remaining audio track alignment using H3 FRAME_RESCALE = 5/3
    max_latent_at_tail = math.floor(round((src_frames / float(fps)) * H3_AUDIO_LATENT_FPS) - FRAME_RESCALE * start_frame)
    return {
        "source_frame_count": src_frames,
        "overlap_frames": ov,
        "start_frame": start_frame,
        "start_s": round(start_s, 6),
        "duration_s": round(dur_s, 6),
        "sample_rate": int(sample_rate),
        "start_sample": int(round(start_s * sample_rate)),
        "num_samples": int(round(dur_s * sample_rate)),
        "audio_latent_frames": audio_latent_frames,
        "max_remaining_latent_frames": max(0, max_latent_at_tail),
    }


def build_chain_segment_plan(
    total_target_frames: int,
    *,
    segment_frames: int = 124,
    overlap_frames: int = 22,
) -> list[dict[str, int]]:
    """Plan sequential chained AddGuide segments covering `total_target_frames`."""
    target = max(5, int(total_target_frames))
    seg_len = align_h3_frames(max(22, int(segment_frames)))
    ov = align_guide_clip_length(min(seg_len - 17, max(5, int(overlap_frames))))
    stride = max(1, seg_len - ov)

    plan: list[dict[str, int]] = []
    cursor = 0
    idx = 0
    while cursor < target:
        is_first = idx == 0
        guide_ov = 0 if is_first else ov
        render_start = max(0, cursor - guide_ov)
        render_len = seg_len
        net_new = min(target - cursor, seg_len - guide_ov)
        plan.append({
            "segment_index": idx,
            "global_start_frame": render_start,
            "trim_leading_frames": guide_ov,
            "guide_overlap_frames": guide_ov,
            "render_frames": render_len,
            "net_new_frames": net_new,
            "global_emit_start": cursor,
            "global_emit_end": cursor + net_new,
        })
        cursor += net_new if is_first else min(net_new, stride)
        idx += 1
        if idx > 200:
            raise RuntimeError("Chain segment plan exceeded 200 segments; check overlap/segment settings")
    return plan


def compute_luminance_match_params(
    ref_luma_mean: float,
    ref_luma_std: float,
    cur_luma_mean: float,
    cur_luma_std: float,
    *,
    max_gain: float = 1.25,
    max_bias: float = 24.0,
) -> dict[str, float]:
    """Compute clamped affine gain/bias matching current seam luminance to reference."""
    eps = 1e-4
    raw_gain = float(ref_luma_std) / max(eps, float(cur_luma_std)) if float(cur_luma_std) > eps else 1.0
    gain = max(1.0 / float(max_gain), min(float(max_gain), raw_gain))
    raw_bias = float(ref_luma_mean) - gain * float(cur_luma_mean)
    bias = max(-float(max_bias), min(float(max_bias), raw_bias))
    return {"gain": round(gain, 6), "bias": round(bias, 6)}


def normalize_seam_frames_luma(
    prev_tail_rgb: Any,
    next_head_rgb: Any,
    *,
    blend_frames: int = 6,
    max_gain: float = 1.25,
    max_bias: float = 24.0,
) -> tuple[Any, dict[str, float]]:
    """Apply decaying affine luminance normalization to the head of a continued clip.

    Works on numpy `[T, H, W, 3]` float/uint8 arrays (imported lazily inside).
    """
    import numpy as np

    prev = np.asarray(prev_tail_rgb, dtype=np.float32)
    nxt = np.asarray(next_head_rgb, dtype=np.float32)
    scale_255 = 255.0 if (nxt.max() <= 1.5 and prev.max() <= 1.5) else 1.0
    prev_l = (0.2126 * prev[..., 0] + 0.7152 * prev[..., 1] + 0.0722 * prev[..., 2]) * scale_255
    nxt_l = (0.2126 * nxt[..., 0] + 0.7152 * nxt[..., 1] + 0.0722 * nxt[..., 2]) * scale_255

    k = max(1, min(int(blend_frames), prev_l.shape[0], nxt_l.shape[0]))
    params = compute_luminance_match_params(
        float(prev_l[-k:].mean()),
        float(prev_l[-k:].std()),
        float(nxt_l[:k].mean()),
        float(nxt_l[:k].std()),
        max_gain=max_gain,
        max_bias=max_bias,
    )
    out = nxt.copy()
    bias_unit = params["bias"] / scale_255
    for i in range(k):
        alpha = 1.0 - (i / float(k))
        frame = out[i]
        gain_i = 1.0 + (params["gain"] - 1.0) * alpha
        bias_i = bias_unit * alpha
        out[i] = frame * gain_i + bias_i

    clip_hi = 1.0 if scale_255 == 255.0 else 255.0
    out = np.clip(out, 0.0, clip_hi)
    return out, {
        **params,
        "blend_frames": float(k),
        "prev_tail_luma_mean": round(float(prev_l[-k:].mean()), 4),
        "next_head_luma_mean_before": round(float(nxt_l[:k].mean()), 4),
    }


def compute_rms_match_gain_db(ref_rms: float, cur_rms: float, *, max_abs_db: float = 6.0) -> float:
    """Compute clamped gain in dB to align continuation audio RMS to tail RMS."""
    eps = 1e-6
    r = max(eps, float(ref_rms))
    c = max(eps, float(cur_rms))
    db = 20.0 * math.log10(r / c)
    bound = abs(float(max_abs_db))
    return round(max(-bound, min(bound, db)), 4)


def normalize_seam_audio_rms(
    prev_tail_pcm: Any,
    next_head_pcm: Any,
    *,
    crossfade_samples: int = 1600,
    max_abs_db: float = 6.0,
) -> tuple[Any, dict[str, float]]:
    """Apply clamped RMS gain matching + raised-cosine seam crossfade on PCM arrays."""
    import numpy as np

    prev = np.asarray(prev_tail_pcm, dtype=np.float32)
    nxt = np.asarray(next_head_pcm, dtype=np.float32)
    if prev.ndim != nxt.ndim:
        raise ValueError(f"Mismatched PCM ndim: {prev.ndim} vs {nxt.ndim}")

    cf = max(0, min(int(crossfade_samples), prev.shape[0], nxt.shape[0]))
    ref_rms = float(np.sqrt(np.mean(np.square(prev[-cf:] if cf > 0 else prev))))
    cur_rms = float(np.sqrt(np.mean(np.square(nxt[:cf] if cf > 0 else nxt))))
    gain_db = compute_rms_match_gain_db(ref_rms, cur_rms, max_abs_db=max_abs_db)
    gain_lin = float(10.0 ** (gain_db / 20.0))

    nxt_adj = nxt * gain_lin
    if cf > 0:
        t = np.linspace(0.0, 1.0, cf, dtype=np.float32)
        fade_in = 0.5 - 0.5 * np.cos(np.pi * t)
        fade_out = 1.0 - fade_in
        if prev.ndim == 2:
            fade_in = fade_in[:, None]
            fade_out = fade_out[:, None]
        overlap = prev[-cf:] * fade_out + nxt_adj[:cf] * fade_in
        joined = np.concatenate([prev[:-cf], overlap, nxt_adj[cf:]], axis=0)
    else:
        joined = np.concatenate([prev, nxt_adj], axis=0)

    joined = np.clip(joined, -1.0, 1.0)
    return joined, {
        "gain_db": gain_db,
        "gain_linear": round(gain_lin, 6),
        "ref_rms": round(ref_rms, 6),
        "cur_rms_before": round(cur_rms, 6),
        "crossfade_samples": float(cf),
    }


def match_block_audio_rms(
    wav_blocks: Any,
    *,
    target_dbfs: float = -18.0,
    max_gain_db: float = 10.0,
    peak_ceiling_dbtp: float = -2.0,
    pre_aac_headroom_db: float = 0.5,
    silence_rms_floor: float = 1e-7,
) -> tuple[list[Any], dict[str, Any]]:
    """Normalize per-block PCM RMS toward a peak-feasible chain target with pre-AAC headroom.

    Computes `effective_peak_ceiling_dbfs = peak_ceiling_dbtp - pre_aac_headroom_db`
    (default `-2.5 dBFS` pre-AAC to absorb encoder overshoot) and aligns active blocks
    to `min(target_dbfs, min(max_feasible_rms))` across the chain so peaky and smooth
    blocks converge instead of diverging under per-block peak clamping. Handles silent
    or empty blocks safely without NaN/Inf/division-by-zero.
    """
    import numpy as np

    tgt = float(target_dbfs)
    gain_cap = abs(float(max_gain_db))
    ceil_db = float(peak_ceiling_dbtp)
    headroom = float(pre_aac_headroom_db)
    floor = float(silence_rms_floor)
    if not (
        math.isfinite(tgt)
        and math.isfinite(gain_cap)
        and math.isfinite(ceil_db)
        and math.isfinite(headroom)
        and math.isfinite(floor)
    ):
        raise ValueError("match_block_audio_rms parameters must be finite")
    if ceil_db > 0.0:
        raise ValueError(f"peak_ceiling_dbtp must be <= 0.0, got {ceil_db}")
    if headroom < 0.0:
        raise ValueError(f"pre_aac_headroom_db must be >= 0.0, got {headroom}")
    if floor <= 0.0:
        raise ValueError(f"silence_rms_floor must be > 0.0, got {floor}")

    effective_peak_ceiling_db = ceil_db - headroom
    peak_lin_ceil = float(10.0 ** (effective_peak_ceiling_db / 20.0))

    # Pass 1: decode, validate finiteness, detect silence, and measure peak-feasible RMS ceiling.
    decoded_blocks: list[Any] = []
    block_stats: list[tuple[float, float] | None] = []
    feasible_rms_list: list[float] = []
    silent_indices: list[int] = []

    for idx, raw_blk in enumerate(wav_blocks):
        arr = np.asarray(raw_blk)
        if np.issubdtype(arr.dtype, np.integer):
            info = np.iinfo(arr.dtype)
            scale = float(max(abs(info.min), info.max))
            pcm = arr.astype(np.float32) / scale
        else:
            pcm = arr.astype(np.float32, copy=True)

        if pcm.size == 0:
            decoded_blocks.append(pcm)
            block_stats.append(None)
            silent_indices.append(idx)
            continue

        if not np.all(np.isfinite(pcm)):
            raise ValueError(f"Non-finite audio sample in block {idx}")

        rms_before = float(np.sqrt(np.mean(np.square(pcm))))
        if rms_before <= floor:
            decoded_blocks.append(pcm)
            block_stats.append(None)
            silent_indices.append(idx)
            continue

        cur_db = 20.0 * math.log10(rms_before)
        peak_before = max(floor, float(np.max(np.abs(pcm))))
        peak_db = 20.0 * math.log10(peak_before)
        max_feasible_rms = cur_db + min(gain_cap, effective_peak_ceiling_db - peak_db)
        decoded_blocks.append(pcm)
        block_stats.append((cur_db, peak_db))
        feasible_rms_list.append(max_feasible_rms)

    chain_target_db: float | None = (
        min(tgt, min(feasible_rms_list)) if feasible_rms_list else None
    )

    # Pass 2: apply bounded gain toward shared chain target + safety peak ceiling.
    matched: list[Any] = []
    before_dbfs: list[float | None] = []
    after_dbfs: list[float | None] = []
    applied_gains_db: list[float] = []
    peak_limited_indices: list[int] = []

    for idx, (pcm, stats) in enumerate(zip(decoded_blocks, block_stats)):
        if stats is None or chain_target_db is None:
            matched.append(pcm)
            before_dbfs.append(None)
            after_dbfs.append(None)
            applied_gains_db.append(0.0)
            continue

        cur_db, _peak_db = stats
        desired_db = chain_target_db - cur_db
        gain_db = max(-gain_cap, min(gain_cap, desired_db))
        gain_lin = float(10.0 ** (gain_db / 20.0))
        out = pcm * gain_lin

        peak_after = float(np.max(np.abs(out)))
        if peak_after > peak_lin_ceil and peak_after > 0.0:
            trim = peak_lin_ceil / peak_after
            out = out * trim
            gain_db = 20.0 * math.log10(max(floor, gain_lin * trim))
            peak_limited_indices.append(idx)

        rms_after = float(np.sqrt(np.mean(np.square(out))))
        before_dbfs.append(round(cur_db, 4))
        after_dbfs.append(round(20.0 * math.log10(max(floor, rms_after)), 4))
        applied_gains_db.append(round(gain_db, 4))
        matched.append(out)

    def _max_adj_delta(vals: list[float | None]) -> float:
        active = [v for v in vals if v is not None]
        if len(active) < 2:
            return 0.0
        return round(max(abs(active[i + 1] - active[i]) for i in range(len(active) - 1)), 4)

    return matched, {
        "target_dbfs": tgt,
        "chain_target_rms_dbfs": None if chain_target_db is None else round(chain_target_db, 4),
        "max_gain_db": gain_cap,
        "peak_ceiling_dbtp": ceil_db,
        "pre_aac_headroom_db": headroom,
        "effective_peak_ceiling_dbfs": round(effective_peak_ceiling_db, 4),
        "block_count": len(matched),
        "before_rms_dbfs": before_dbfs,
        "after_rms_dbfs": after_dbfs,
        "applied_gains_db": applied_gains_db,
        "max_adjacent_delta_before_db": _max_adj_delta(before_dbfs),
        "max_adjacent_delta_after_db": _max_adj_delta(after_dbfs),
        "silent_block_indices": silent_indices,
        "peak_limited_indices": peak_limited_indices,
    }


def plan_cuts(
    cut_times: Any,
    fps: Any,
    stride: int,
    *,
    conditioning_fps: Any = None,
) -> list[RationalCutFramePlan]:
    """Plan per-shot frame budgets with exact cumulative edge rounding.

    `cut_times` are shot boundaries in seconds (`int`, `str`, or `Fraction` values keep
    arithmetic exact; floats are converted exactly via `Fraction`). The first boundary
    must be 0. Edges are `round(Fraction(t) * Fraction(fps))`, so per-shot rounding
    error never accumulates: `sum(keep_frames) == edges[-1]`.

    Preserves exact rational `delivery_fps: Fraction` on each returned plan (for example
    `Fraction(24000, 1001)` alongside integer `24` / `16`). `stride` is the backend
    temporal grid step (4 for `4n+1`, 8 for `8n+1`); each shot generates
    `1 + stride * ceil((keep - 1) / stride)` frames and the surplus is trimmed.
    """
    times = [Fraction(t) for t in cut_times]
    fps_frac = fps if isinstance(fps, Fraction) else Fraction(fps)
    if fps_frac <= 0:
        raise ValueError(f"fps must be > 0, got {fps!r}")
    if isinstance(stride, bool) or int(stride) < 1:
        raise ValueError(f"stride must be >= 1, got {stride!r}")
    step = int(stride)
    if len(times) < 2:
        raise ValueError("cut_times must contain at least 2 boundaries")
    if times[0] != 0:
        raise ValueError(f"cut_times[0] must be 0, got {times[0]}")
    for idx in range(1, len(times)):
        if times[idx] <= times[idx - 1]:
            raise ValueError(f"cut_times must be strictly increasing (index {idx})")

    cond_fps = float(fps_frac) if conditioning_fps is None else float(
        conditioning_fps if isinstance(conditioning_fps, Fraction) else Fraction(conditioning_fps)
    )
    if not (math.isfinite(cond_fps) and cond_fps > 0.0):
        raise ValueError(f"conditioning_fps must be finite and > 0, got {conditioning_fps!r}")

    edges = [round(t * fps_frac) for t in times]
    plans: list[RationalCutFramePlan] = []
    for idx in range(len(edges) - 1):
        keep = edges[idx + 1] - edges[idx]
        if keep < 1:
            raise ValueError(f"shot {idx} rounds to {keep} frames at fps={fps!r}; cuts are too close together")
        generate = 1 + step * (-(-(keep - 1) // step))
        plans.append(
            RationalCutFramePlan(
                shot_index=idx,
                start_frame=edges[idx],
                keep_frames=keep,
                generate_frames=generate,
                extra_frames=generate - keep,
                conditioning_fps=cond_fps,
                delivery_fps=fps_frac,
            )
        )
    return plans


def plan_bpm_cuts(
    bpm: Any,
    num_cuts: int,
    *,
    bars_per_cut: Any = 1,
    beats_per_bar: int = 4,
    fps: Any = 24,
    stride: int = 4,
    downbeat_offset_s: Any = 0.0,
    conditioning_fps: Any = None,
) -> list[CutFramePlan]:
    """Plan `num_cuts` beat-locked cuts with zero cumulative drift.

    One cut lasts `60 / bpm * beats_per_bar * bars_per_cut` seconds, computed as an exact
    `Fraction` (floats are read through `str`, so `128.0` is exactly 128) and fed to
    `plan_cuts`. Frame edges are rounded cumulatively from exact boundary times, so the total
    never drifts from `num_cuts * cut_duration * fps`, even over a long music video.

    `downbeat_offset_s > 0` (audio whose first downbeat is not at t=0): `plan_cuts` requires the
    first boundary at 0, so the pre-roll is absorbed by the FIRST cut. Boundaries become
    `[0, offset + cut, offset + 2*cut, ...]`: shot 0 lasts `offset + cut` and every later cut
    still starts exactly on a bar boundary counted from the downbeat.
    """
    bpm_frac = Fraction(str(bpm))
    if bpm_frac <= 0:
        raise ValueError(f"bpm must be > 0, got {bpm!r}")
    if isinstance(num_cuts, bool) or int(num_cuts) < 1:
        raise ValueError(f"num_cuts must be an int >= 1, got {num_cuts!r}")
    if isinstance(beats_per_bar, bool) or int(beats_per_bar) < 1:
        raise ValueError(f"beats_per_bar must be an int >= 1, got {beats_per_bar!r}")
    bars = Fraction(str(bars_per_cut))
    if bars <= 0:
        raise ValueError(f"bars_per_cut must be > 0, got {bars_per_cut!r}")
    offset = Fraction(str(downbeat_offset_s))
    if offset < 0:
        raise ValueError(f"downbeat_offset_s must be >= 0, got {downbeat_offset_s!r}")
    cut_s = Fraction(60, 1) / bpm_frac * int(beats_per_bar) * bars
    times = [Fraction(0)] + [offset + cut_s * i for i in range(1, int(num_cuts) + 1)]
    return plan_cuts(times, fps, stride, conditioning_fps=conditioning_fps)


def _wav_to_mono_float(samples: Any) -> Any:
    import numpy as np

    arr = np.asarray(samples)
    if arr.ndim == 0 or arr.ndim > 2:
        raise ValueError(f"samples must be 1-D (mono) or 2-D (stereo), got ndim={arr.ndim}")
    if arr.dtype.kind == "i":
        pcm = arr.astype(np.float64) / float(max(abs(np.iinfo(arr.dtype).min), np.iinfo(arr.dtype).max))
    elif arr.dtype.kind == "u":
        half = (float(np.iinfo(arr.dtype).max) + 1.0) / 2.0
        pcm = (arr.astype(np.float64) - half) / half
    else:
        pcm = arr.astype(np.float64)
    if pcm.ndim == 2:
        # (frames, channels) or (channels, frames): the short axis is the channel axis.
        pcm = pcm.mean(axis=1) if pcm.shape[1] <= pcm.shape[0] else pcm.mean(axis=0)
    if pcm.size and not np.all(np.isfinite(pcm)):
        raise ValueError("samples contain non-finite values")
    return pcm


def estimate_wav_bpm_pure_numpy(
    samples: Any,
    sample_rate: int,
    *,
    min_bpm: float = 70.0,
    max_bpm: float = 180.0,
) -> dict[str, Any]:
    """Estimate tempo from PCM samples with a 4 ms RMS onset-flux autocorrelation (NumPy only).

    Returns `estimated_bpm`, `confidence` (peak autocorrelation / zero-lag energy, `0..1`),
    `beat_period_s`, `sample_rate`, and `duration_s`. Clips shorter than three beat periods at
    `min_bpm`, silence, and flat signals return zeros rather than a guess. Tempo octave errors
    (60 vs 120) are only resolved by the `[min_bpm, max_bpm]` window.
    """
    import numpy as np

    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate!r}")
    lo, hi = float(min_bpm), float(max_bpm)
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi):
        raise ValueError(f"require finite 0 < min_bpm < max_bpm, got {min_bpm!r}, {max_bpm!r}")

    pcm = _wav_to_mono_float(samples)
    duration_s = float(pcm.size) / float(sr)
    empty = {
        "estimated_bpm": 0.0,
        "confidence": 0.0,
        "beat_period_s": 0.0,
        "sample_rate": sr,
        "duration_s": round(duration_s, 6),
    }
    if duration_s < 3.0 * 60.0 / lo:
        return empty

    hop = max(1, int(round(sr * 0.004)))
    n_hops = pcm.size // hop
    env = np.sqrt(np.mean(np.square(pcm[: n_hops * hop].reshape(n_hops, hop)), axis=1))
    flux = np.maximum(np.diff(env), 0.0)
    if flux.size < 8 or float(flux.max()) <= 1e-12:
        return empty
    flux = flux - float(flux.mean())
    n = int(flux.size)
    size = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(flux, size)
    ac = np.fft.irfft(spec * np.conj(spec), size)[:n]
    if float(ac[0]) <= 0.0:
        return empty
    unbiased = ac * (float(n) / (float(n) - np.arange(n)))

    env_rate = float(sr) / float(hop)
    lag_min = max(2, int(math.floor(env_rate * 60.0 / hi)))
    lag_max = min(n // 2, int(math.ceil(env_rate * 60.0 / lo)))
    if lag_max < lag_min + 2:
        return empty
    lags = np.arange(lag_min, lag_max + 1)
    score = unbiased[lags].copy()
    for mult, weight in ((2, 0.5), (4, 0.25)):
        idx = lags * mult
        valid = idx < n
        score[valid] += weight * unbiased[idx[valid]]
    pos = int(np.argmax(score))
    delta = 0.0
    if 0 < pos < score.size - 1:
        denom = float(score[pos - 1] - 2.0 * score[pos] + score[pos + 1])
        if denom < 0.0:
            delta = max(-0.5, min(0.5, 0.5 * float(score[pos - 1] - score[pos + 1]) / denom))
    best_lag = int(lags[pos])
    period_s = (best_lag + delta) * float(hop) / float(sr)
    if not (math.isfinite(period_s) and period_s > 0.0):
        return empty
    confidence = max(0.0, min(1.0, float(unbiased[best_lag]) / float(ac[0])))
    return {
        "estimated_bpm": round(60.0 / period_s, 3),
        "confidence": round(confidence, 4),
        "beat_period_s": round(period_s, 6),
        "sample_rate": sr,
        "duration_s": round(duration_s, 6),
    }


def _optics_to_dict(spec: Any) -> dict[str, Any] | None:
    if spec is None:
        return None
    if isinstance(spec, CameraOpticsSpec):
        return spec.to_dict()
    if isinstance(spec, Mapping):
        return dict(spec)
    raise TypeError(f"optics spec must be CameraOpticsSpec, mapping, or None; got {type(spec).__name__}")


def build_choreography_timeline(
    beat_grid: BeatGridSpec,
    cut_plans: Sequence[CutFramePlan],
    *,
    actions: Sequence[str] | Mapping[int, str] | None = None,
    optics_specs: Sequence[Any] | CameraOpticsSpec | None = None,
) -> list[dict[str, Any]]:
    """Join beat-locked cut plans with per-cut action cues and camera optics.

    `start_s`/`end_s` are frame-exact (`frame / delivery_fps`). `end_error_ms` is the gap between
    the frame-quantized cut end and the ideal beat boundary `offset + (i + 1) * cut_duration`
    (as built by `plan_bpm_cuts`); it never exceeds half a frame.
    `optics_specs` may be one spec (applied to every cut) or one entry per cut.
    """
    if not isinstance(beat_grid, BeatGridSpec):
        raise TypeError("beat_grid must be a BeatGridSpec")
    plans = list(cut_plans)
    if isinstance(optics_specs, (CameraOpticsSpec, Mapping)):
        per_cut_optics: list[Any] = [optics_specs] * len(plans)
    else:
        per_cut_optics = list(optics_specs or ())
    offset = Fraction(str(beat_grid.downbeat_offset_s))
    cut_s = beat_grid.cut_duration_s

    rows: list[dict[str, Any]] = []
    for idx, plan in enumerate(plans):
        fps_frac = plan.delivery_fps if isinstance(plan.delivery_fps, Fraction) else Fraction(str(plan.delivery_fps))
        start_s = Fraction(plan.start_frame) / fps_frac
        end_s = Fraction(plan.start_frame + plan.keep_frames) / fps_frac
        ideal_end = offset + cut_s * (idx + 1)
        if isinstance(actions, Mapping):
            cue = str(actions.get(idx, ""))
        elif actions is not None and idx < len(actions):
            cue = str(actions[idx])
        else:
            cue = ""
        optics = _optics_to_dict(per_cut_optics[idx]) if idx < len(per_cut_optics) else None
        rows.append({
            "cut_index": idx,
            "start_s": round(float(start_s), 6),
            "end_s": round(float(end_s), 6),
            "start_frame": plan.start_frame,
            "keep_frames": plan.keep_frames,
            "generate_frames": plan.generate_frames,
            "end_error_ms": round(abs(float(end_s - ideal_end)) * 1000.0, 4),
            "action_cue": cue,
            "camera_optics": optics,
        })
    json.dumps(rows, allow_nan=False)
    return rows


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
    typography_mode: str = "native_overlay_safe",
) -> dict[str, Any]:
    """Compile a 4-act anime-OP rhythm-escalation blueprint on an exact beat grid.

    Acts: (1) staccato text cards, one 2-beat hard cut per slot; (2) one 8-beat continuous
    sakuga shot; (3) six 1-beat insert cuts; (4) one 4-beat hero snap-zoom with title logo and a
    final-beat wink. With 6 slots at 120 BPM that is 30 beats = 15.0 s. Cut edges come from
    `plan_cuts`, so frames stay drift-free.

    Typography: `native_overlay_safe` (default for 8 GB DiTs, which cannot spell reliably) keeps
    all text in `overlay_slots` for the compositor and leaves every `prompt_text_slot` empty.
    `prompt_embedded_slots` exposes the text as `prompt_text_slot` on the card and hero cuts and
    returns no `overlay_slots`, so the text is not drawn twice.
    """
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

    # (act_id, name, per-cut beat lengths, per-cut transition)
    act_defs: list[tuple[str, str, list[int], str]] = [
        ("act1_staccato_cards", "staccato text cards", [2] * len(cards), "hard_cut"),
        ("act2_continuous_sakuga", "continuous sakuga", [8], "continuous"),
        ("act3_insert_climax", "rapid insert climax", [1] * 6, "hard_cut"),
        ("act4_hero_button", "hero snap-zoom button", [4], "snap_zoom"),
    ]
    flat_beats = [b for _aid, _n, beats, _t in act_defs for b in beats]
    total_beats = sum(flat_beats)
    beat_s = beat_grid.beat_duration_s
    offset = Fraction(str(beat_grid.downbeat_offset_s))
    times = [Fraction(0)]
    cum = 0
    for b in flat_beats:
        cum += b
        times.append(offset + beat_s * cum)
    plans = plan_cuts(times, int(fps), int(stride))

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
        "total_duration_s": round(float(offset + beat_s * total_beats), 6),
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
    """Track net master duration distinguishing overlap transitions vs additive overlays.

    `overlap_transition` (or crossfade/dissolve) shortens total timeline duration by
    the clamped overlap duration, while `additive_overlay` (and hard cut) preserves
    timeline duration unchanged.
    """
    durs = [float(d) for d in clip_durations_s]
    for idx, d in enumerate(durs):
        if not (math.isfinite(d) and d >= 0.0):
            raise ValueError(f"clip_durations_s[{idx}] must be finite and >= 0, got {d!r}")

    raw_sum = sum(durs)
    total_overlap_reduction = 0.0
    additive_overlay_span = 0.0
    rows: list[dict[str, Any]] = []

    tr_list = list(transitions or ())
    for idx, tr in enumerate(tr_list):
        kind_raw = str(tr.get("kind") or tr.get("type") or "hard_cut").strip().lower()
        dur_raw = float(tr.get("duration_s", tr.get("overlap_s", 0.0)))
        if not (math.isfinite(dur_raw) and dur_raw >= 0.0):
            raise ValueError(f"transitions[{idx}] duration must be finite and >= 0, got {dur_raw!r}")

        if kind_raw in ("overlap_transition", "crossfade", "dissolve", "wipe"):
            from_i = int(tr.get("from_index", idx))
            if 0 <= from_i < len(durs) - 1:
                clamped = min(dur_raw, durs[from_i], durs[from_i + 1])
            elif len(durs) == 1:
                clamped = min(dur_raw, durs[0])
            else:
                clamped = 0.0
            total_overlap_reduction += clamped
            rows.append({
                "index": idx,
                "kind": "overlap_transition",
                "raw_duration_s": round(dur_raw, 6),
                "applied_delta_s": round(-clamped, 6),
                "preserves_duration": False,
            })
        elif kind_raw in ("additive_overlay", "overlay", "flash_overlay", "j_cut", "l_cut"):
            additive_overlay_span += dur_raw
            rows.append({
                "index": idx,
                "kind": "additive_overlay",
                "raw_duration_s": round(dur_raw, 6),
                "applied_delta_s": 0.0,
                "preserves_duration": True,
            })
        else:
            rows.append({
                "index": idx,
                "kind": kind_raw,
                "raw_duration_s": round(dur_raw, 6),
                "applied_delta_s": 0.0,
                "preserves_duration": True,
            })

    effective = max(0.0, raw_sum - total_overlap_reduction)
    return {
        "clip_count": len(durs),
        "raw_sum_duration_s": round(raw_sum, 6),
        "overlap_reduction_s": round(total_overlap_reduction, 6),
        "additive_overlay_span_s": round(additive_overlay_span, 6),
        "effective_duration_s": round(effective, 6),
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
    """Verify assembled cut frame identities against `cut_plans` and surplus leakage.

    Catches three failure classes even when total assembled frame count matches:
    1. Leaked surplus frames carrying `surplus_marker` (default `1023`).
    2. Mid-timeline cut shifts where one shot drops a frame and another keeps an extra frame.
    3. Non-contiguous or overlapping `cut_plans` start/keep boundaries.
    """
    if isinstance(surplus_marker, bool):
        raise ValueError("surplus_marker must be an int, not bool")
    marker = int(surplus_marker)
    plans = list(cut_plans)
    actual = list(frame_ids)

    boundary_errors: list[str] = []
    expected_cursor = 0
    for idx, p in enumerate(plans):
        if p.start_frame != expected_cursor:
            boundary_errors.append(
                f"shot_{p.shot_index}_boundary_mismatch:expected_{expected_cursor}_got_{p.start_frame}"
            )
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
    for i in range(compare_n, len(expected)):
        mismatched_positions.append(i)

    leaked_shots: set[int] = set()
    shifted_cuts: list[dict[str, Any]] = []
    for p in plans:
        st = p.start_frame
        en = p.start_frame + p.keep_frames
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

    passed = (
        count_match
        and len(boundary_errors) == 0
        and len(leaked_indices) == 0
        and len(mismatched_positions) == 0
    )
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


def detect_music_energy_events(
    samples: Any,
    sample_rate: int,
    step_s: float = 0.25,
) -> dict[str, Any]:
    """Detect low-frequency downbeat spikes and sustained energy drops (pure NumPy)."""
    import numpy as np

    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate!r}")
    step = float(step_s)
    if not (math.isfinite(step) and step > 0.0):
        raise ValueError(f"step_s must be finite and > 0, got {step_s!r}")

    pcm = _wav_to_mono_float(samples)
    duration_s = float(pcm.size) / float(sr)
    empty = {
        "sample_rate": sr,
        "step_s": round(step, 6),
        "duration_s": round(duration_s, 6),
        "events": [],
        "downbeats_s": [],
        "drops_s": [],
    }
    hop = max(1, int(round(sr * step)))
    n_frames = pcm.size // hop
    if n_frames < 3:
        return empty

    frames = pcm[: n_frames * hop].reshape(n_frames, hop)
    e_total = np.sqrt(np.mean(np.square(frames), axis=1))
    max_total = float(e_total.max())
    if max_total <= 1e-6:
        return empty

    window = np.hanning(hop) if hop >= 4 else np.ones(hop, dtype=np.float64)
    freqs = np.fft.rfftfreq(hop, d=1.0 / float(sr))
    low_mask = (freqs >= 20.0) & (freqs <= 180.0)
    if not np.any(low_mask):
        low_mask = freqs <= min(250.0, float(freqs[-1]))
    spec_mag = np.abs(np.fft.rfft(frames * window[None, :], axis=1))
    win_norm = max(1e-9, float(np.sum(window)) / 2.0)
    e_low = np.sqrt(np.mean(np.square(spec_mag[:, low_mask] / win_norm), axis=1))
    # Also retain band-power fraction so pure high-frequency clicks do not register as bass downbeats.
    total_spec_pow = np.sum(np.square(spec_mag), axis=1) + 1e-18
    low_spec_frac = np.sum(np.square(spec_mag[:, low_mask]), axis=1) / total_spec_pow

    med_low = float(np.median(e_low))
    std_low = float(np.std(e_low))
    max_low = float(e_low.max())
    low_thresh = max(1e-4, med_low + max(1.2 * std_low, 0.35 * med_low), 0.35 * max_low)

    events: list[dict[str, Any]] = []
    downbeats_s: list[float] = []
    drops_s: list[float] = []

    if max_low > 1e-5:
        for k in range(n_frames):
            cur = float(e_low[k])
            if cur < low_thresh or float(low_spec_frac[k]) < 0.15:
                continue
            left_ok = (k == 0) or (cur > float(e_low[k - 1]))
            right_ok = (k == n_frames - 1) or (cur >= float(e_low[k + 1]))
            if not (left_ok and right_ok):
                continue
            t_k = round(float(k * hop) / float(sr), 6)
            strength = round(min(1.0, cur / max(max_low, 1e-9)), 4)
            downbeats_s.append(t_k)
            events.append({
                "time_s": t_k,
                "kind": "downbeat",
                "energy": round(float(e_total[k]), 5),
                "low_energy": round(cur, 5),
                "strength": strength,
            })

    # Edge-triggered sustained drops: require a multi-frame active baseline before dropping <= 40%.
    in_drop = False
    for k in range(2, n_frames):
        win_start = max(0, k - 4)
        prev_window = e_total[win_start:k]
        prev_level = float(np.median(prev_window))
        active_baseline = prev_level >= max(0.03, 0.25 * max_total)
        cur_tot = float(e_total[k])
        is_low_now = active_baseline and (cur_tot <= 0.40 * prev_level)
        if is_low_now and not in_drop:
            t_k = round(float(k * hop) / float(sr), 6)
            drop_strength = round(min(1.0, max(0.0, 1.0 - (cur_tot / max(prev_level, 1e-9)))), 4)
            drops_s.append(t_k)
            events.append({
                "time_s": t_k,
                "kind": "drop",
                "energy": round(cur_tot, 5),
                "low_energy": round(float(e_low[k]), 5),
                "strength": drop_strength,
            })
            in_drop = True
        elif not is_low_now and cur_tot > 0.55 * max(prev_level, 1e-9):
            in_drop = False

    events.sort(key=lambda e: (e["time_s"], 0 if e["kind"] == "downbeat" else 1))
    result = {
        "sample_rate": sr,
        "step_s": round(step, 6),
        "duration_s": round(duration_s, 6),
        "events": events,
        "downbeats_s": downbeats_s,
        "drops_s": drops_s,
    }
    json.dumps(result, allow_nan=False)
    return result


def _subtract_intervals(
    start_s: float,
    end_s: float,
    pockets: Sequence[tuple[float, float]],
    *,
    edge_tol_s: float = 0.015,
) -> list[tuple[float, float]]:
    remaining = [(start_s, end_s)]
    for ps, pe in pockets:
        lo = ps - edge_tol_s
        hi = pe + edge_tol_s
        nxt: list[tuple[float, float]] = []
        for rs, re_ in remaining:
            if hi <= rs or lo >= re_:
                nxt.append((rs, re_))
            else:
                if rs < lo:
                    nxt.append((rs, lo))
                if hi < re_:
                    nxt.append((hi, re_))
        remaining = nxt
        if not remaining:
            break
    return remaining


def audit_music_continuity_silences(
    samples: Any,
    sample_rate: int,
    planned_ma_pockets: Sequence[tuple[float, float]] = (),
    threshold_db: float = -35.0,
    min_duration_s: float = 0.08,
) -> dict[str, Any]:
    """Flag accidental mid-track silences outside planned `Ma` stillness pockets."""
    import numpy as np

    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate!r}")
    thr_db = float(threshold_db)
    if not (math.isfinite(thr_db) and thr_db <= 0.0):
        raise ValueError(f"threshold_db must be finite and <= 0.0, got {threshold_db!r}")
    min_dur = float(min_duration_s)
    if not (math.isfinite(min_dur) and min_dur > 0.0):
        raise ValueError(f"min_duration_s must be finite and > 0.0, got {min_duration_s!r}")

    pockets: list[tuple[float, float]] = []
    for idx, pair in enumerate(planned_ma_pockets):
        if len(pair) != 2:
            raise ValueError(f"planned_ma_pockets[{idx}] must be a (start_s, end_s) pair")
        ps, pe = float(pair[0]), float(pair[1])
        if not (math.isfinite(ps) and math.isfinite(pe) and ps <= pe):
            raise ValueError(f"Invalid planned Ma pocket at index {idx}: {pair!r}")
        pockets.append((ps, pe))
    pockets.sort()

    pcm = _wav_to_mono_float(samples)
    duration_s = float(pcm.size) / float(sr)
    amp_thr = float(10.0 ** (thr_db / 20.0))

    hop = max(1, int(round(sr * 0.01)))
    n_hops = pcm.size // hop
    if n_hops == 0:
        rms = np.array([float(np.sqrt(np.mean(np.square(pcm))))], dtype=np.float64) if pcm.size else np.zeros(0)
        hop_s = duration_s
    else:
        rms = np.sqrt(np.mean(np.square(pcm[: n_hops * hop].reshape(n_hops, hop)), axis=1))
        hop_s = float(hop) / float(sr)

    active_idx = np.nonzero(rms > amp_thr)[0]
    detected: list[dict[str, Any]] = []
    planned_hits: list[dict[str, Any]] = []
    accidental: list[dict[str, Any]] = []
    all_silent = active_idx.size == 0

    if all_silent:
        uncovered = _subtract_intervals(0.0, duration_s, pockets)
        fully_planned = all((b - a) < min_dur for a, b in uncovered)
        if duration_s >= min_dur:
            rec = {"start_s": 0.0, "end_s": round(duration_s, 4), "duration_s": round(duration_s, 4)}
            detected.append(rec)
            if fully_planned:
                planned_hits.append(rec)
            else:
                for a, b in uncovered:
                    if (b - a) >= min_dur:
                        accidental.append({
                            "start_s": round(a, 4),
                            "end_s": round(b, 4),
                            "duration_s": round(b - a, 4),
                        })
        passed = fully_planned
    else:
        first_act = int(active_idx[0])
        last_act = int(active_idx[-1])
        run_start: int | None = None
        for idx in range(first_act, last_act + 1):
            if rms[idx] <= amp_thr:
                if run_start is None:
                    run_start = idx
            elif run_start is not None:
                s_t = run_start * hop_s
                e_t = idx * hop_s
                if (e_t - s_t) + 1e-9 >= min_dur:
                    rec = {"start_s": round(s_t, 4), "end_s": round(e_t, 4), "duration_s": round(e_t - s_t, 4)}
                    detected.append(rec)
                    uncovered = _subtract_intervals(s_t, e_t, pockets)
                    bad_parts = [(a, b) for a, b in uncovered if (b - a) + 1e-9 >= min_dur]
                    if not bad_parts:
                        planned_hits.append(rec)
                    else:
                        for a, b in bad_parts:
                            accidental.append({
                                "start_s": round(a, 4),
                                "end_s": round(b, 4),
                                "duration_s": round(b - a, 4),
                            })
                run_start = None
        passed = len(accidental) == 0

    result = {
        "passed": passed,
        "threshold_db": thr_db,
        "min_duration_s": min_dur,
        "sample_rate": sr,
        "duration_s": round(duration_s, 6),
        "track_is_silent": all_silent,
        "planned_ma_pockets": [[round(ps, 4), round(pe, 4)] for ps, pe in pockets],
        "detected_silences": detected,
        "planned_silences": planned_hits,
        "accidental_silences": accidental,
    }
    json.dumps(result, allow_nan=False)
    return result


def align_cuts_to_downbeats(
    cut_times_s: Sequence[float],
    downbeats_s: Sequence[float],
    max_error_ms: float = 20.0,
) -> dict[str, Any]:
    """Measure and snap cut boundaries against detected music downbeats."""
    tol_ms = float(max_error_ms)
    if not (math.isfinite(tol_ms) and tol_ms >= 0.0):
        raise ValueError(f"max_error_ms must be finite and >= 0, got {max_error_ms!r}")
    cuts = [float(t) for t in cut_times_s]
    beats = sorted(float(b) for b in downbeats_s)
    for t in cuts:
        if not math.isfinite(t):
            raise ValueError(f"cut_times_s contains non-finite value: {t!r}")
    for b in beats:
        if not math.isfinite(b):
            raise ValueError(f"downbeats_s contains non-finite value: {b!r}")

    if cuts and not beats:
        result = {
            "passed": False,
            "reason": "no_downbeats",
            "max_error_ms": tol_ms,
            "worst_error_ms": 0.0,
            "aligned_count": 0,
            "total_cuts": len(cuts),
            "snapped_cut_times_s": [],
            "alignments": [],
            "misaligned_cuts": [],
        }
        json.dumps(result, allow_nan=False)
        return result

    alignments: list[dict[str, Any]] = []
    snapped: list[float] = []
    for idx, ct in enumerate(cuts):
        nearest = min(beats, key=lambda b: abs(ct - b))
        signed_ms = (ct - nearest) * 1000.0
        err_ms = abs(signed_ms)
        ok = err_ms <= tol_ms + 1e-9
        snapped.append(round(nearest, 6))
        alignments.append({
            "cut_index": idx,
            "cut_time_s": round(ct, 6),
            "nearest_downbeat_s": round(nearest, 6),
            "signed_error_ms": round(signed_ms, 4),
            "error_ms": round(err_ms, 4),
            "aligned": ok,
        })

    misaligned = [r for r in alignments if not r["aligned"]]
    result = {
        "passed": len(misaligned) == 0,
        "reason": "ok" if not misaligned else "cut_downbeat_misalignment",
        "max_error_ms": tol_ms,
        "worst_error_ms": round(max((r["error_ms"] for r in alignments), default=0.0), 4),
        "aligned_count": len(alignments) - len(misaligned),
        "total_cuts": len(alignments),
        "snapped_cut_times_s": snapped,
        "alignments": alignments,
        "misaligned_cuts": misaligned,
    }
    json.dumps(result, allow_nan=False)
    return result
