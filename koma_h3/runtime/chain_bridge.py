"""Chain bridge alignment & seam normalization helpers (`H3ChainNormalize`).

Zero top-level torch import. Matches `MiniMaxH3AddGuide` exact frame-index and
clip-length rules from `ComfyUI/comfy_extras/nodes_minimax_h3.py`.
"""

from __future__ import annotations

import math
from typing import Any

from koma_h3.runtime.h3_graph import FRAME_RESCALE, H3_AUDIO_LATENT_FPS, H3_FPS, align_h3_frames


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
