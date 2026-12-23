"""Fixed-schedule whole-stack step cache for diffusion transformers (clean-room).

Zero top-level torch import; hidden states are duck-typed, so NumPy arrays and
`torch.Tensor` both work (only `-`, `+`, `.shape`, and optional `.detach()` are used).

Idea: consecutive denoising steps produce near-identical transformer-stack outputs once
the coarse layout has settled. On a fixed schedule, a "compute" step runs the full stack
and stores ONE whole-stack residual `delta = out - hidden_states`; a "reuse" step skips
the stack and returns `hidden_states + delta`. The first `keep_first_steps` and last
`keep_last_steps` steps always run in full, because early steps set structure and late
steps set detail. The schedule is fixed up front (no per-step similarity probe), so the
saving is deterministic: for `every=2` roughly half of the middle steps are skipped.

This is an approximation (reused steps ignore the new timestep), so keep `every` small
for hero shots. Call `reset()` between clips and at a Wan 2.2 MoE high-noise to
low-noise expert switch, because the two experts have unrelated residuals.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
from typing import Any


@dataclass(frozen=True)
class StepCacheConfig:
    """Schedule parameters. `every=2` computes every 2nd middle step."""

    every: int = 2
    keep_first_steps: int = 2
    keep_last_steps: int = 2
    total_steps: int = 30

    def __post_init__(self) -> None:
        for name in ("every", "keep_first_steps", "keep_last_steps", "total_steps"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"StepCacheConfig.{name} must be an int, got {val!r}")
        if self.every < 2:
            raise ValueError(f"StepCacheConfig.every must be >= 2, got {self.every}")
        if self.total_steps < 1:
            raise ValueError(f"StepCacheConfig.total_steps must be >= 1, got {self.total_steps}")
        if self.keep_first_steps < 0:
            raise ValueError(f"StepCacheConfig.keep_first_steps must be >= 0, got {self.keep_first_steps}")
        if self.keep_last_steps < 0:
            raise ValueError(f"StepCacheConfig.keep_last_steps must be >= 0, got {self.keep_last_steps}")

    def to_dict(self) -> dict[str, int]:
        return {
            "every": self.every,
            "keep_first_steps": self.keep_first_steps,
            "keep_last_steps": self.keep_last_steps,
            "total_steps": self.total_steps,
        }


class FixedScheduleStepCache:
    """Whole-stack residual cache driven by a fixed compute/reuse mask.

    When `expert_switch_step` is set (e.g. a Wan 2.2 MoE high-noise -> low-noise
    expert boundary), calling `step(expert_switch_step, ...)` clears the cached
    residual via `reset()` and forces full stack computation across
    `[expert_switch_step, expert_switch_step + post_switch_warmup_steps)`.
    """

    def __init__(
        self,
        config: StepCacheConfig | None = None,
        *,
        expert_switch_step: int | None = None,
        post_switch_warmup_steps: int = 2,
    ) -> None:
        self.config = config if config is not None else StepCacheConfig()
        if expert_switch_step is not None:
            if isinstance(expert_switch_step, bool) or not isinstance(expert_switch_step, int):
                raise ValueError(
                    f"expert_switch_step must be an int or None, got {expert_switch_step!r}"
                )
            if expert_switch_step < 0:
                raise ValueError(
                    f"expert_switch_step must be >= 0, got {expert_switch_step}"
                )
        if isinstance(post_switch_warmup_steps, bool) or not isinstance(post_switch_warmup_steps, int):
            raise ValueError(
                f"post_switch_warmup_steps must be an int, got {post_switch_warmup_steps!r}"
            )
        if post_switch_warmup_steps < 0:
            raise ValueError(
                f"post_switch_warmup_steps must be >= 0, got {post_switch_warmup_steps}"
            )
        self.expert_switch_step: int | None = expert_switch_step
        self.post_switch_warmup_steps: int = post_switch_warmup_steps
        self._schedule: list[bool] = self.plan_schedule()
        self._residuals: dict[str, Any] = {}
        self._total_calls = 0
        self._computed_calls = 0
        self._reused_calls = 0
        self._reset_count = 0
        self._last_switch_step_reset: int | None = None

    def _in_post_switch_warmup(self, step_idx: int) -> bool:
        if self.expert_switch_step is None or self.post_switch_warmup_steps <= 0:
            return False
        return self.expert_switch_step <= step_idx < (
            self.expert_switch_step + self.post_switch_warmup_steps
        )

    def plan_schedule(self, total_steps: int | None = None) -> list[bool]:
        """Return the mask: `True` = run the full stack, `False` = reuse the cached residual."""
        n = self.config.total_steps if total_steps is None else int(total_steps)
        if n < 1:
            raise ValueError(f"total_steps must be >= 1, got {total_steps!r}")
        first = self.config.keep_first_steps
        last_start = n - self.config.keep_last_steps
        every = self.config.every
        mask: list[bool] = []
        for idx in range(n):
            if idx < first or idx >= last_start or self._in_post_switch_warmup(idx):
                mask.append(True)
            else:
                mask.append((idx - first) % every == 0)
        return mask

    @property
    def schedule(self) -> list[bool]:
        return list(self._schedule)

    @property
    def has_cached_residual(self) -> bool:
        return bool(self._residuals)

    def has_cached_branch(self, branch: str = "cond") -> bool:
        key = str(branch or "cond").strip() or "cond"
        return key in self._residuals

    def step(
        self,
        step_idx: int,
        compute_fn: Callable[[Any], Any],
        hidden_states: Any,
        branch: str = "cond",
    ) -> Any:
        """Run or skip the whole transformer stack for `step_idx` and CFG `branch`.

        `compute_fn(hidden_states)` must return the stack output with the same shape.
        CFG branches (e.g. `"cond"` vs `"uncond"`) keep separate residual slots at the
        same step index; `reset()` and `expert_switch_step` clear all branches.
        A reuse step falls back to a full compute when no residual is cached for that
        branch or its shape no longer matches (e.g. a new resolution).
        """
        idx = int(step_idx)
        branch_key = str(branch or "cond").strip() or "cond"
        if self.expert_switch_step is not None:
            if idx == self.expert_switch_step and self._last_switch_step_reset != idx:
                self.reset()
                self._last_switch_step_reset = idx
            elif idx < self.expert_switch_step:
                self._last_switch_step_reset = None
        in_warmup = self._in_post_switch_warmup(idx)
        run_full = (
            True
            if in_warmup
            else (self._schedule[idx] if 0 <= idx < len(self._schedule) else True)
        )
        self._total_calls += 1

        cached = self._residuals.get(branch_key)
        if not run_full and cached is not None and self._shape_matches(cached, hidden_states):
            self._reused_calls += 1
            return self._align_like(hidden_states, cached) + cached

        out = compute_fn(hidden_states)
        residual = out - self._align_like(hidden_states, out)
        detach = getattr(residual, "detach", None)
        self._residuals[branch_key] = detach() if callable(detach) else residual
        self._computed_calls += 1
        return out

    def _align_like(self, tensor: Any, ref: Any) -> Any:
        ref_dev = getattr(ref, "device", None)
        cur_dev = getattr(tensor, "device", None)
        ref_dt = getattr(ref, "dtype", None)
        cur_dt = getattr(tensor, "dtype", None)
        to_fn = getattr(tensor, "to", None)
        if not callable(to_fn) or ref_dev is None:
            return tensor
        kwargs: dict[str, Any] = {}
        if cur_dev != ref_dev:
            kwargs["device"] = ref_dev
        if ref_dt is not None and cur_dt != ref_dt:
            kwargs["dtype"] = ref_dt
        return to_fn(**kwargs) if kwargs else tensor

    def _shape_matches(self, cached_residual: Any, hidden_states: Any) -> bool:
        want = getattr(cached_residual, "shape", None)
        have = getattr(hidden_states, "shape", None)
        return want is None or have is None or tuple(want) == tuple(have)

    def release_tensors(self) -> None:
        """Drop cached residual tensors to free VRAM without counting as an algorithmic MoE reset."""
        self._residuals.clear()

    def reset(self, *, clear_stats: bool = False) -> None:
        """Drop all cached CFG branch residuals (new clip, or Wan 2.2 MoE boundary)."""
        self._residuals.clear()
        self._last_switch_step_reset = None
        if clear_stats:
            self._total_calls = 0
            self._computed_calls = 0
            self._reused_calls = 0
            self._reset_count = 0
        else:
            self._reset_count += 1

    @property
    def cache_events(self) -> dict[str, Any]:
        full_steps = self._computed_calls
        total = self._total_calls
        scheduled_reuses = sum(1 for run_full in self._schedule if not run_full)
        speedup = round(total / full_steps, 6) if (total > 0 and full_steps > 0) else 1.0
        return {
            "resets": self._reset_count,
            "full_steps": full_steps,
            "reused_steps": self._reused_calls,
            "scheduled_reuses": scheduled_reuses,
            "actual_reuses": self._reused_calls,
            "theoretical_speedup_ratio": speedup,
        }

    def telemetry(self) -> dict[str, Any]:
        total = self._total_calls
        events = self.cache_events
        return {
            "total_calls": total,
            "computed_calls": self._computed_calls,
            "reused_calls": self._reused_calls,
            "scheduled_reuses": events["scheduled_reuses"],
            "actual_reuses": events["actual_reuses"],
            "saved_fraction": round(self._reused_calls / total, 6) if total else 0.0,
            "has_cached_residual": self.has_cached_residual,
            "cached_branches": sorted(self._residuals.keys()),
            "expert_switch_step": self.expert_switch_step,
            "post_switch_warmup_steps": self.post_switch_warmup_steps,
            "cache_events": events,
        }


class LowRankModulationCache:
    """Clean-room LiteCa-inspired rank-r temporal cache for AdaLN modulation gates.

    Projects a `[T, D]` modulation trajectory across denoising steps onto a
    deterministic rank-r basis via subspace power iteration + compact SVD
    (lazy pure NumPy, zero top-level torch import).
    """

    def __init__(self, *, rank: int = 4, power_iters: int = 4, seed: int = 42) -> None:
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError(f"LowRankModulationCache.rank must be an int >= 1, got {rank!r}")
        if isinstance(power_iters, bool) or not isinstance(power_iters, int) or power_iters < 1:
            raise ValueError(
                f"LowRankModulationCache.power_iters must be an int >= 1, got {power_iters!r}"
            )
        self.rank = rank
        self.power_iters = power_iters
        self.seed = int(seed)
        self._entries: dict[str, dict[str, Any]] = {}

    def fit_and_compress(self, key: str, mod_trajectory: Any) -> dict[str, Any]:
        """Factorize a `[T, ...]` AdaLN modulation trajectory into rank-r `(coords, basis)`."""
        import numpy as np

        slot = str(key or "").strip()
        if not slot:
            raise ValueError("key must be non-empty")
        raw_arr = np.asarray(mod_trajectory)
        if raw_arr.ndim < 2 or raw_arr.shape[0] < 1:
            raise ValueError(
                f"mod_trajectory must have shape [T>=1, D...], got {tuple(raw_arr.shape)}"
            )
        orig_dtype = raw_arr.dtype
        work_dtype = np.float32 if orig_dtype in (np.float16, np.float32) else np.float64
        x64 = raw_arr.astype(np.float64, copy=False)
        if not np.all(np.isfinite(x64)):
            raise ValueError(f"mod_trajectory for {slot!r} contains non-finite values")
        t_len = int(x64.shape[0])
        trailing_shape = tuple(int(d) for d in x64.shape[1:])
        mat = x64.reshape(t_len, -1)
        d_dim = int(mat.shape[1])
        if d_dim < 1:
            raise ValueError(f"mod_trajectory feature dimension must be >= 1, got {d_dim}")

        eff_rank = min(self.rank, t_len, d_dim)
        x_norm = float(np.linalg.norm(mat))
        if x_norm <= 1e-12:
            coords = np.zeros((t_len, eff_rank), dtype=work_dtype)
            basis = np.zeros((eff_rank, d_dim), dtype=work_dtype)
            rel_err = 0.0
        else:
            rng = np.random.default_rng(self.seed)
            q_right = rng.standard_normal((d_dim, eff_rank))
            q_right, _ = np.linalg.qr(q_right, mode="reduced")
            q_left = np.zeros((t_len, eff_rank), dtype=np.float64)
            for _ in range(self.power_iters):
                z_mat = mat @ q_right
                q_left, _ = np.linalg.qr(z_mat, mode="reduced")
                w_mat = mat.T @ q_left
                q_right, _ = np.linalg.qr(w_mat, mode="reduced")
            q_left, _ = np.linalg.qr(mat @ q_right, mode="reduced")
            proj = q_left.T @ mat
            u_small, s_vals, vt_small = np.linalg.svd(proj, full_matrices=False)
            coords_64 = (q_left @ u_small) * s_vals[None, :]
            basis_64 = vt_small
            recon_64 = coords_64 @ basis_64
            rel_err = float(np.linalg.norm(mat - recon_64) / x_norm)
            coords = coords_64.astype(work_dtype, copy=False)
            basis = basis_64.astype(work_dtype, copy=False)

        raw_bytes = int(raw_arr.nbytes)
        comp_bytes = int(coords.nbytes + basis.nbytes)
        comp_ratio = (float(raw_bytes) / float(comp_bytes)) if comp_bytes > 0 else 1.0
        reduction_pct = (1.0 - (float(comp_bytes) / float(raw_bytes))) * 100.0 if raw_bytes > 0 else 0.0

        meta = {
            "key": slot,
            "shape": [t_len, *trailing_shape],
            "effective_rank": eff_rank,
            "raw_bytes": raw_bytes,
            "compressed_bytes": comp_bytes,
            "compression_ratio": round(comp_ratio, 4),
            "cache_memory_reduction_pct": round(reduction_pct, 4),
            "relative_frobenius_error": round(rel_err, 6),
        }
        self._entries[slot] = {
            "coords": coords,
            "basis": basis,
            "trailing_shape": trailing_shape,
            "orig_dtype": orig_dtype,
            "meta": meta,
        }
        json.dumps(meta, allow_nan=False)
        return dict(meta)

    def reconstruct(self, key: str, step_idx: int | None = None) -> Any:
        """Reconstruct full trajectory `[T, ...]` or a single denoising step slice."""
        slot = str(key or "").strip()
        if slot not in self._entries:
            raise KeyError(f"Unknown modulation cache key: {slot!r}")
        entry = self._entries[slot]
        coords = entry["coords"]
        basis = entry["basis"]
        trailing = entry["trailing_shape"]
        out_dtype = entry["orig_dtype"]
        if step_idx is None:
            recon = (coords @ basis).reshape((coords.shape[0], *trailing))
        else:
            idx = int(step_idx)
            recon = (coords[idx] @ basis).reshape(trailing)
        return recon.astype(out_dtype, copy=False)

    def reset(self) -> None:
        """Clear all stored low-rank modulation entries."""
        self._entries.clear()

    def telemetry(self) -> dict[str, Any]:
        """Return strict JSON-safe compression and reconstruction error telemetry."""
        raw_total = sum(int(e["meta"]["raw_bytes"]) for e in self._entries.values())
        comp_total = sum(int(e["meta"]["compressed_bytes"]) for e in self._entries.values())
        ratio = (float(raw_total) / float(comp_total)) if comp_total > 0 else 1.0
        red_pct = (1.0 - (float(comp_total) / float(raw_total))) * 100.0 if raw_total > 0 else 0.0
        mean_err = (
            sum(float(e["meta"]["relative_frobenius_error"]) for e in self._entries.values())
            / float(len(self._entries))
            if self._entries
            else 0.0
        )
        out = {
            "rank": self.rank,
            "power_iters": self.power_iters,
            "cached_keys": sorted(self._entries.keys()),
            "raw_bytes": raw_total,
            "compressed_bytes": comp_total,
            "compression_ratio": round(ratio, 4),
            "cache_memory_reduction_pct": round(red_pct, 4),
            "mean_relative_error": round(mean_err, 6),
            "per_key": {k: dict(self._entries[k]["meta"]) for k in sorted(self._entries)},
        }
        json.dumps(out, allow_nan=False)
        return out


from koma_h3.runtime.fsc_step_cache import (
    FSCCacheConfig,
    FrequencyStepCache,
    compute_frequency_energy_profile,
)


def create_step_cache(
    config: StepCacheConfig | None = None,
    *,
    fsc_config: FSCCacheConfig | None = None,
    expert_switch_step: int | None = None,
    post_switch_warmup_steps: int = 2,
) -> FixedScheduleStepCache | FrequencyStepCache:
    """Instantiate either fixed-schedule step cache or Frequency-Step Cache (FSC)."""
    if fsc_config is not None:
        return FrequencyStepCache(
            fsc_config,
            expert_switch_step=expert_switch_step,
            post_switch_warmup_steps=post_switch_warmup_steps,
        )
    return FixedScheduleStepCache(
        config,
        expert_switch_step=expert_switch_step,
        post_switch_warmup_steps=post_switch_warmup_steps,
    )


__all__ = [
    "FSCCacheConfig",
    "FixedScheduleStepCache",
    "FrequencyStepCache",
    "LowRankModulationCache",
    "StepCacheConfig",
    "compute_frequency_energy_profile",
    "create_step_cache",
]
