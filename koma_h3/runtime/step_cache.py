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
    """Whole-stack residual cache driven by a fixed compute/reuse mask."""

    def __init__(self, config: StepCacheConfig | None = None) -> None:
        self.config = config if config is not None else StepCacheConfig()
        self._schedule: list[bool] = self.plan_schedule()
        self._residual: Any = None
        self._total_calls = 0
        self._computed_calls = 0
        self._reused_calls = 0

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
            if idx < first or idx >= last_start:
                mask.append(True)
            else:
                mask.append((idx - first) % every == 0)
        return mask

    @property
    def schedule(self) -> list[bool]:
        return list(self._schedule)

    @property
    def has_cached_residual(self) -> bool:
        return self._residual is not None

    def step(
        self,
        step_idx: int,
        compute_fn: Callable[[Any], Any],
        hidden_states: Any,
    ) -> Any:
        """Run or skip the whole transformer stack for `step_idx`.

        `compute_fn(hidden_states)` must return the stack output with the same shape.
        A reuse step falls back to a full compute when no residual is cached yet or the
        cached residual's shape no longer matches (e.g. a new resolution).
        """
        idx = int(step_idx)
        run_full = self._schedule[idx] if 0 <= idx < len(self._schedule) else True
        self._total_calls += 1

        if not run_full and self._residual is not None and self._shape_matches(hidden_states):
            self._reused_calls += 1
            return hidden_states + self._residual

        out = compute_fn(hidden_states)
        residual = out - hidden_states
        detach = getattr(residual, "detach", None)
        self._residual = detach() if callable(detach) else residual
        self._computed_calls += 1
        return out

    def _shape_matches(self, hidden_states: Any) -> bool:
        want = getattr(self._residual, "shape", None)
        have = getattr(hidden_states, "shape", None)
        return want is None or have is None or tuple(want) == tuple(have)

    def reset(self, *, clear_stats: bool = False) -> None:
        """Drop the cached residual (new clip, or Wan 2.2 MoE high->low noise boundary)."""
        self._residual = None
        if clear_stats:
            self._total_calls = 0
            self._computed_calls = 0
            self._reused_calls = 0

    def telemetry(self) -> dict[str, Any]:
        total = self._total_calls
        return {
            "total_calls": total,
            "computed_calls": self._computed_calls,
            "reused_calls": self._reused_calls,
            "saved_fraction": round(self._reused_calls / total, 6) if total else 0.0,
            "has_cached_residual": self.has_cached_residual,
        }


__all__ = ["FixedScheduleStepCache", "StepCacheConfig"]
