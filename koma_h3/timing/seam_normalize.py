# SPDX-License-Identifier: Apache-2.0
"""Seam luminance and audio RMS normalization helpers (lazy NumPy imports)."""

from __future__ import annotations

import math
from typing import Any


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
    """Apply decaying affine luminance normalization to the head of a continued clip."""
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
        out[i] = out[i] * (1.0 + (params["gain"] - 1.0) * alpha) + bias_unit * alpha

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
    db = 20.0 * math.log10(max(eps, float(ref_rms)) / max(eps, float(cur_rms)))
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
            fade_in, fade_out = fade_in[:, None], fade_out[:, None]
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
    block_roles: Any = None,
    dialogue_rms_floor_dbfs: float = -38.0,
    ambient_target_dbfs: float = -36.0,
    ambient_max_gain_db: float = 6.0,
) -> tuple[list[Any], dict[str, Any]]:
    """Normalize per-block PCM RMS toward a role-aware peak-feasible chain target.

    Only dialogue blocks (`role == "dialogue"`, or when `block_roles is None`,
    blocks with `cur_db >= dialogue_rms_floor_dbfs`) enter `feasible_rms_list` so
    quiet ambient/foley shots never drag down the dialogue chain target.
    """
    import numpy as np

    tgt, gain_cap, ceil_db, headroom, floor = (
        float(target_dbfs), abs(float(max_gain_db)), float(peak_ceiling_dbtp),
        float(pre_aac_headroom_db), float(silence_rms_floor),
    )
    dlg_floor, amb_tgt, amb_cap = float(dialogue_rms_floor_dbfs), float(ambient_target_dbfs), abs(float(ambient_max_gain_db))
    if not all(math.isfinite(x) for x in (tgt, gain_cap, ceil_db, headroom, floor, dlg_floor, amb_tgt, amb_cap)):
        raise ValueError("match_block_audio_rms parameters must be finite")
    if ceil_db > 0.0:
        raise ValueError(f"peak_ceiling_dbtp must be <= 0.0, got {ceil_db}")
    if headroom < 0.0:
        raise ValueError(f"pre_aac_headroom_db must be >= 0.0, got {headroom}")
    if floor <= 0.0:
        raise ValueError(f"silence_rms_floor must be > 0.0, got {floor}")

    effective_peak_ceiling_db = ceil_db - headroom
    peak_lin_ceil = float(10.0 ** (effective_peak_ceiling_db / 20.0))

    raw_blocks = list(wav_blocks)
    if block_roles is not None:
        roles_norm = [str(r or "dialogue").strip().lower() for r in block_roles]
        if len(roles_norm) != len(raw_blocks):
            raise ValueError(f"block_roles length ({len(roles_norm)}) must match wav_blocks ({len(raw_blocks)})")
    else:
        roles_norm = None

    decoded_blocks: list[Any] = []
    block_stats: list[tuple[float, float] | None] = []
    resolved_roles: list[str] = []
    feasible_rms_list: list[float] = []
    silent_indices: list[int] = []

    for idx, raw_blk in enumerate(raw_blocks):
        arr = np.asarray(raw_blk)
        if np.issubdtype(arr.dtype, np.integer):
            info = np.iinfo(arr.dtype)
            pcm = arr.astype(np.float32) / float(max(abs(info.min), info.max))
        else:
            pcm = arr.astype(np.float32, copy=True)
        if pcm.size == 0:
            decoded_blocks.append(pcm)
            block_stats.append(None)
            resolved_roles.append(roles_norm[idx] if roles_norm is not None else "silent")
            silent_indices.append(idx)
            continue
        if not np.all(np.isfinite(pcm)):
            raise ValueError(f"Non-finite audio sample in block {idx}")
        rms_before = float(np.sqrt(np.mean(np.square(pcm))))
        if rms_before <= floor:
            decoded_blocks.append(pcm)
            block_stats.append(None)
            resolved_roles.append(roles_norm[idx] if roles_norm is not None else "silent")
            silent_indices.append(idx)
            continue
        cur_db = 20.0 * math.log10(rms_before)
        peak_db = 20.0 * math.log10(max(floor, float(np.max(np.abs(pcm)))))
        role = roles_norm[idx] if roles_norm is not None else ("dialogue" if cur_db >= dlg_floor else "ambient")
        decoded_blocks.append(pcm)
        block_stats.append((cur_db, peak_db))
        resolved_roles.append(role)
        if role == "dialogue":
            feasible_rms_list.append(cur_db + min(gain_cap, effective_peak_ceiling_db - peak_db))

    chain_target_db: float | None = min(tgt, min(feasible_rms_list)) if feasible_rms_list else None
    matched: list[Any] = []
    before_dbfs: list[float | None] = []
    after_dbfs: list[float | None] = []
    applied_gains_db: list[float] = []
    peak_limited_indices: list[int] = []

    for idx, (pcm, stats, role) in enumerate(zip(decoded_blocks, block_stats, resolved_roles)):
        if stats is None:
            matched.append(pcm)
            before_dbfs.append(None)
            after_dbfs.append(None)
            applied_gains_db.append(0.0)
            continue
        cur_db, _peak_db = stats
        if role in ("silent", "muted"):
            matched.append(pcm)
            before_dbfs.append(round(cur_db, 4))
            after_dbfs.append(round(cur_db, 4))
            applied_gains_db.append(0.0)
            continue
        if role == "dialogue" and chain_target_db is not None:
            gain_db = max(-gain_cap, min(gain_cap, chain_target_db - cur_db))
        elif role == "dialogue":
            gain_db = 0.0
        else:
            gain_db = max(-amb_cap, min(amb_cap, amb_tgt - cur_db))
            if cur_db + gain_db > amb_tgt:
                gain_db = amb_tgt - cur_db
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

    dialogue_indices = [i for i, r in enumerate(resolved_roles) if r == "dialogue" and block_stats[i] is not None]
    ambient_indices = [i for i, r in enumerate(resolved_roles) if r != "dialogue" and block_stats[i] is not None]
    return matched, {
        "target_dbfs": tgt,
        "chain_target_rms_dbfs": None if chain_target_db is None else round(chain_target_db, 4),
        "max_gain_db": gain_cap,
        "peak_ceiling_dbtp": ceil_db,
        "pre_aac_headroom_db": headroom,
        "effective_peak_ceiling_dbfs": round(effective_peak_ceiling_db, 4),
        "block_count": len(matched),
        "block_roles": resolved_roles,
        "dialogue_block_indices": dialogue_indices,
        "ambient_block_indices": ambient_indices,
        "dialogue_rms_floor_dbfs": dlg_floor,
        "ambient_target_dbfs": amb_tgt,
        "ambient_max_gain_db": amb_cap,
        "before_rms_dbfs": before_dbfs,
        "after_rms_dbfs": after_dbfs,
        "applied_gains_db": applied_gains_db,
        "max_adjacent_delta_before_db": _max_adj_delta(before_dbfs),
        "max_adjacent_delta_after_db": _max_adj_delta(after_dbfs),
        "silent_block_indices": silent_indices,
        "peak_limited_indices": peak_limited_indices,
    }
