"""Clean-room pure-stdlib native AV math & streaming planners (zero top-level torch).

Implements algorithmic schedules modeled on published open papers/repos without
calling any external daemon:
- `SinkFrameRoPEPhaseShift` (arXiv:2612.21777 + RePhase 2612.15158)
- `NativePrefixMaskSchedule` (MIT PrefixStream 39f cosine-feathered AV mask math)
- `LayerStreamBudgetPlanner` (MIT h3.c / Apache-2.0 h3-ncnn-vulkan & comfy-kitchen)
- `MOSAICacheScheduler` (arXiv:2612.23678)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import importlib.util
import math
import os
from typing import Any

from koma_h3.runtime.h3_graph import H3_AUDIO_LATENT_FPS, H3_FPS


class SinkFrameRoPEPhaseShift:
    """Block-chained RoPE phase-offset schedule preventing frame-0 snapback."""

    @staticmethod
    def compute_block_phase_offsets(
        block_index: int,
        frames_per_block: int = 124,
        overlap_frames: int = 39,
        *,
        head_dim: int = 128,
        theta_base: float = 10000.0,
    ) -> dict[str, Any]:
        idx = int(block_index)
        fpb = int(frames_per_block)
        ov = int(overlap_frames)
        hd = int(head_dim)
        tb = float(theta_base)
        if idx < 0:
            raise ValueError(f"block_index must be >= 0, got {idx}")
        if fpb < 1:
            raise ValueError(f"frames_per_block must be >= 1, got {fpb}")
        if ov < 0 or ov >= fpb:
            raise ValueError(f"overlap_frames must satisfy 0 <= overlap < {fpb}, got {ov}")
        if hd < 2 or hd % 2 != 0:
            raise ValueError(f"head_dim must be a positive even integer, got {hd}")
        if not (math.isfinite(tb) and tb > 1.0):
            raise ValueError(f"theta_base must be finite and > 1.0, got {tb}")

        stride = fpb - ov
        frame_offset = idx * stride
        num_pairs = hd // 2
        two_pi = 2.0 * math.pi
        raw_offsets: list[float] = []
        wrapped_offsets: list[float] = []
        for pair_i in range(num_pairs):
            inv_freq = tb ** (-2.0 * pair_i / float(hd))
            phase = float(frame_offset) * inv_freq
            # Wrap into [-pi, pi) for bounded numeric stability.
            wrapped = ((phase + math.pi) % two_pi) - math.pi
            raw_offsets.append(round(phase, 8))
            wrapped_offsets.append(round(wrapped, 8))

        return {
            "block_index": idx,
            "frames_per_block": fpb,
            "overlap_frames": ov,
            "stride_frames": stride,
            "frame_offset": frame_offset,
            "head_dim": hd,
            "theta_base": tb,
            "pair_count": num_pairs,
            "max_abs_phase_rad": round(max(abs(x) for x in raw_offsets), 8),
            "phase_offsets_rad": wrapped_offsets,
            "raw_phase_offsets_rad": raw_offsets,
        }


class NativePrefixMaskSchedule:
    """Cosine-feathered temporal AV prefix protection mask schedule."""

    @staticmethod
    def build_prefix_mask(
        total_frames: int = 124,
        overlap_frames: int = 39,
        *,
        feather_frames: int = 8,
        dit_feature_guard: float = 0.55,
        ref_lighting_balance: float = 1.6,
        fps: int = H3_FPS,
    ) -> dict[str, Any]:
        total = int(total_frames)
        ov = int(overlap_frames)
        feather = int(feather_frames)
        guard = float(dit_feature_guard)
        light_bal = float(ref_lighting_balance)
        fps_i = int(fps)
        if total < 1:
            raise ValueError(f"total_frames must be >= 1, got {total}")
        if ov < 0 or ov > total:
            raise ValueError(f"overlap_frames must lie in [0, {total}], got {ov}")
        if feather < 0:
            raise ValueError(f"feather_frames must be >= 0, got {feather}")
        if not (math.isfinite(guard) and 0.0 <= guard <= 1.0):
            raise ValueError(f"dit_feature_guard must lie in [0.0, 1.0], got {guard}")
        if not (math.isfinite(light_bal) and light_bal > 0.0):
            raise ValueError(f"ref_lighting_balance must be finite and > 0.0, got {light_bal}")
        if fps_i < 1:
            raise ValueError(f"fps must be >= 1, got {fps_i}")

        eff_feather = min(feather, ov)
        hard_end = ov - eff_feather
        weights: list[float] = []
        for f_idx in range(total):
            if f_idx < hard_end:
                w = 1.0
            elif f_idx < ov:
                j = f_idx - hard_end
                # Strictly monotonic cosine decay inside (0.0, 1.0).
                w = 0.5 * (1.0 + math.cos(math.pi * float(j + 1) / float(eff_feather + 1)))
            else:
                w = 0.0
            weights.append(round(w, 6))

        audio_context_ticks = int(round((ov / float(fps_i)) * float(H3_AUDIO_LATENT_FPS)))
        return {
            "total_frames": total,
            "overlap_frames": ov,
            "overlap_seconds": round(ov / float(fps_i), 6),
            "feather_frames": eff_feather,
            "hard_protected_frames": hard_end,
            "fps": fps_i,
            "audio_latent_fps": H3_AUDIO_LATENT_FPS,
            "audio_context_ticks": audio_context_ticks,
            "dit_feature_guard": round(guard, 4),
            "ref_lighting_balance": round(light_bal, 4),
            "weights": weights,
        }


class LayerStreamBudgetPlanner:
    """Block-resident vs mmap-streamed VRAM budget planner and optional CUDA kernel probe."""

    @staticmethod
    def plan_layer_streaming(
        vram_budget_mib: int = 7400,
        *,
        total_blocks: int = 50,
        block_bytes_mib: float = 218.0,
        activation_reserve_mib: float = 2200.0,
        text_encoder_mib: float = 0.0,
    ) -> dict[str, Any]:
        budget = int(vram_budget_mib)
        n_blocks = int(total_blocks)
        blk_mib = float(block_bytes_mib)
        act_mib = float(activation_reserve_mib)
        te_mib = float(text_encoder_mib)
        if budget <= 0:
            raise ValueError(f"vram_budget_mib must be > 0, got {budget}")
        if n_blocks < 1:
            raise ValueError(f"total_blocks must be >= 1, got {n_blocks}")
        if not (math.isfinite(blk_mib) and blk_mib > 0.0):
            raise ValueError(f"block_bytes_mib must be finite and > 0, got {blk_mib}")
        if not (math.isfinite(act_mib) and act_mib >= 0.0 and math.isfinite(te_mib) and te_mib >= 0.0):
            raise ValueError("Reserve MiB values must be finite and non-negative")

        usable_weights = max(0.0, float(budget) - act_mib - te_mib)
        resident = min(n_blocks, int(usable_weights // blk_mib))
        streamed = n_blocks - resident
        # When streaming blocks from host mmap, reserve 1 streaming slot only if room allows.
        active_weight_mib = float(resident) * blk_mib
        peak_est = act_mib + te_mib + active_weight_mib
        return {
            "vram_budget_mib": budget,
            "total_blocks": n_blocks,
            "block_bytes_mib": round(blk_mib, 2),
            "activation_reserve_mib": round(act_mib, 2),
            "text_encoder_mib": round(te_mib, 2),
            "resident_blocks": resident,
            "mmap_streamed_blocks": streamed,
            "streaming_required": streamed > 0,
            "peak_vram_est_mib": round(peak_est, 2),
            "fits_budget": peak_est <= float(budget),
        }

    @staticmethod
    def probe_native_cuda_kernels() -> dict[str, Any]:
        """Safely probe `comfy_kitchen` CUDA kernels without loading a ComfyUI server.

        Skips importing `comfy_kitchen` when `CUDA_VISIBLE_DEVICES=-1` so offline CPU
        runs never accidentally pull `torch` into `sys.modules`.
        """
        spec_found = importlib.util.find_spec("comfy_kitchen") is not None
        if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() == "-1":
            return {
                "comfy_kitchen_installed": spec_found,
                "comfy_kitchen_available": False,
                "probe_skipped_reason": "CUDA_VISIBLE_DEVICES=-1",
                "kernels": {},
            }
        if not spec_found:
            return {
                "comfy_kitchen_installed": False,
                "comfy_kitchen_available": False,
                "probe_skipped_reason": "not_installed",
                "kernels": {},
            }
        try:
            import comfy_kitchen as ck  # type: ignore[import-not-found]

            kernel_flags = {
                "sol_attn": bool(hasattr(ck, "sol_attn_chunked")),
                "scaled_mm_nvfp4": bool(hasattr(ck, "scaled_mm_nvfp4")),
                "gemv_awq_w4a16": bool(hasattr(ck, "gemv_awq_w4a16")),
                "w4a8_int8_linear": bool(hasattr(ck, "w4a8_int8_linear")),
                "vsa2_attn": bool(hasattr(ck, "vsa2_attn")),
            }
            return {
                "comfy_kitchen_installed": True,
                "comfy_kitchen_available": True,
                "probe_skipped_reason": "",
                "kernels": kernel_flags,
            }
        except Exception as exc:
            return {
                "comfy_kitchen_installed": True,
                "comfy_kitchen_available": False,
                "probe_skipped_reason": f"{type(exc).__name__}: {exc}",
                "kernels": {},
            }


class MOSAICacheScheduler:
    """Conservative step-level attention-cache reuse scheduler for flat cel sequences."""

    @staticmethod
    def compute_cache_schedule(
        steps: int = 8,
        *,
        flat_cel_hint: float = 0.80,
        max_consecutive_skip: int = 1,
    ) -> dict[str, Any]:
        n_steps = int(steps)
        hint = float(flat_cel_hint)
        max_skip = int(max_consecutive_skip)
        if n_steps < 1:
            raise ValueError(f"steps must be >= 1, got {n_steps}")
        if not (math.isfinite(hint) and 0.0 <= hint <= 1.0):
            raise ValueError(f"flat_cel_hint must lie in [0.0, 1.0], got {hint}")
        if max_skip < 0:
            raise ValueError(f"max_consecutive_skip must be >= 0, got {max_skip}")

        can_reuse = hint >= 0.65 and max_skip >= 1
        schedule: list[str] = []
        consec_skip = 0
        for s_idx in range(n_steps):
            if s_idx == 0 or s_idx == n_steps - 1:
                schedule.append("compute")
                consec_skip = 0
            elif can_reuse and consec_skip < max_skip:
                schedule.append("reuse_cache")
                consec_skip += 1
            else:
                schedule.append("compute")
                consec_skip = 0

        compute_count = sum(1 for a in schedule if a == "compute")
        reuse_count = n_steps - compute_count
        return {
            "steps": n_steps,
            "flat_cel_hint": round(hint, 4),
            "max_consecutive_skip": max_skip,
            "schedule": schedule,
            "compute_steps": compute_count,
            "reused_steps": reuse_count,
            "estimated_compute_ratio": round(compute_count / float(n_steps), 4),
        }


class MultiShotNarrativeRoPE:
    """Disjoint RoPE coordinate schedule separating multi-shot scenes via inter-shot jumps."""

    @staticmethod
    def compute_narrative_rope_schedule(
        shot_frame_counts: Sequence[int],
        inter_shot_jump: int = 64,
        head_dim: int = 128,
        theta_base: float = 10000.0,
    ) -> dict[str, Any]:
        counts = [int(c) for c in shot_frame_counts]
        if not counts:
            raise ValueError("shot_frame_counts must be non-empty")
        for idx, c in enumerate(counts):
            if c < 1:
                raise ValueError(f"shot_frame_counts[{idx}] must be >= 1, got {c}")
        jump = int(inter_shot_jump)
        hd = int(head_dim)
        tb = float(theta_base)
        if jump < 0:
            raise ValueError(f"inter_shot_jump must be >= 0, got {jump}")
        if hd < 2 or hd % 2 != 0:
            raise ValueError(f"head_dim must be a positive even integer, got {hd}")
        if not (math.isfinite(tb) and tb > 1.0):
            raise ValueError(f"theta_base must be finite and > 1.0, got {tb}")

        num_pairs = hd // 2
        two_pi = 2.0 * math.pi
        cursor = 0
        shots: list[dict[str, Any]] = []
        for idx, frame_count in enumerate(counts):
            start_pos = cursor
            end_pos = start_pos + frame_count
            raw_offsets: list[float] = []
            wrapped_offsets: list[float] = []
            for pair_i in range(num_pairs):
                inv_freq = tb ** (-2.0 * pair_i / float(hd))
                phase = float(start_pos) * inv_freq
                wrapped = ((phase + math.pi) % two_pi) - math.pi
                raw_offsets.append(round(phase, 8))
                wrapped_offsets.append(round(wrapped, 8))
            shots.append({
                "shot_index": idx,
                "frame_count": frame_count,
                "rope_start_pos": start_pos,
                "rope_end_pos": end_pos,
                "gap_before": 0 if idx == 0 else jump,
                "phase_offsets_rad": wrapped_offsets,
                "raw_phase_offsets_rad": raw_offsets,
            })
            cursor = end_pos + jump

        total_virtual_span = shots[-1]["rope_end_pos"]
        return {
            "shot_count": len(shots),
            "inter_shot_jump": jump,
            "head_dim": hd,
            "theta_base": tb,
            "total_virtual_span": total_virtual_span,
            "shots": shots,
        }

    @staticmethod
    def build_act2cut_shot_causal_mask(
        frame_counts: Sequence[int],
        overlap_carry: int = 1,
    ) -> dict[str, Any]:
        """Build Act2Cut shot-causal attention mask with trailing-frame momentum carry.

        Each shot attends freely within its own `[start, end)` span plus the last
        `min(overlap_carry, prev_len)` frames of the immediately preceding shot so
        physical momentum crosses the cut without leaking future shots or older context.
        """
        counts: list[int] = []
        for idx, raw in enumerate(frame_counts):
            if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
                raise ValueError(f"frame_counts[{idx}] must be an int >= 1, got {raw!r}")
            counts.append(raw)
        if not counts:
            raise ValueError("frame_counts must be non-empty")
        if isinstance(overlap_carry, bool) or not isinstance(overlap_carry, int) or overlap_carry < 0:
            raise ValueError(f"overlap_carry must be an int >= 0, got {overlap_carry!r}")

        shot_spans: list[tuple[int, int]] = []
        cursor = 0
        for c in counts:
            shot_spans.append((cursor, cursor + c))
            cursor += c
        total_frames = cursor

        mask: list[list[int]] = [[0] * total_frames for _ in range(total_frames)]
        carry_edges: list[dict[str, Any]] = []
        for s_idx, (start, end) in enumerate(shot_spans):
            carried: list[int] = []
            if s_idx > 0 and overlap_carry > 0:
                prev_start, prev_end = shot_spans[s_idx - 1]
                eff_carry = min(overlap_carry, prev_end - prev_start)
                carried = list(range(prev_end - eff_carry, prev_end))
                carry_edges.append({
                    "from_shot": s_idx - 1,
                    "to_shot": s_idx,
                    "carried_frames": carried,
                })
            for q in range(start, end):
                for k in range(start, end):
                    mask[q][k] = 1
                for k in carried:
                    mask[q][k] = 1

        return {
            "shot_count": len(shot_spans),
            "total_frames": total_frames,
            "overlap_carry": overlap_carry,
            "shot_spans": [{"shot_index": i, "start": a, "end": b} for i, (a, b) in enumerate(shot_spans)],
            "carry_edges": carry_edges,
            "mask": mask,
        }


class WindowPromptSpanPlanner:
    """Contiguous temporal prompt-window planner mapping per-shot prompts onto frame spans."""

    @staticmethod
    def build_temporal_prompt_windows(
        shot_specs: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        if not shot_specs:
            raise ValueError("shot_specs must be non-empty")
        windows: list[dict[str, Any]] = []
        cursor = 0
        for idx, spec in enumerate(shot_specs):
            if not isinstance(spec, Mapping):
                raise TypeError(f"shot_specs[{idx}] must be a mapping")
            raw_fc = spec.get("frame_count", spec.get("frames", 0))
            fc = int(raw_fc)
            if fc < 1:
                raise ValueError(f"shot_specs[{idx}] frame_count must be >= 1, got {raw_fc!r}")
            overlap = max(0, int(spec.get("overlap_frames", 0))) if idx > 0 else 0
            start_f = max(0, cursor - min(overlap, cursor))
            end_f = start_f + fc
            shot_id = str(spec.get("shot_id") or spec.get("id") or f"shot_{idx:02d}").strip()
            prompt = str(spec.get("prompt") or spec.get("text") or "").strip()
            weight = float(spec.get("token_weight_hint", 1.0))
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(f"shot_specs[{idx}] token_weight_hint must be finite and >= 0")
            windows.append({
                "window_index": idx,
                "shot_id": shot_id,
                "start_frame": start_f,
                "end_frame": end_f,
                "frame_count": fc,
                "overlap_prev_frames": overlap if idx > 0 else 0,
                "prompt": prompt,
                "token_weight_hint": round(weight, 4),
            })
            cursor = end_f
        return {
            "window_count": len(windows),
            "total_timeline_frames": cursor,
            "windows": windows,
        }


__all__ = [
    "LayerStreamBudgetPlanner",
    "MOSAICacheScheduler",
    "MultiShotNarrativeRoPE",
    "NativePrefixMaskSchedule",
    "SinkFrameRoPEPhaseShift",
    "WindowPromptSpanPlanner",
]
