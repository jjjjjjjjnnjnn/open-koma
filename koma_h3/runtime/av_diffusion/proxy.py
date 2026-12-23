"""Step-cache transformer proxy keeping accelerate group-offload hooks on inner model."""

from __future__ import annotations

import logging
from typing import Any

from koma_h3.runtime.av_diffusion.utils import _extract_timestep_key
from koma_h3.runtime.step_cache import FixedScheduleStepCache

logger = logging.getLogger(__name__)


class _StepCacheTransformerProxy:
    """Proxy installed on `pipe.transformer` so group-offload hooks stay on the real inner model.

    Routes both `__call__` and `.forward` through `step_cache.step(...)` and
    auto-infers `(step_idx, branch)` from the `timestep` tensor/scalar unless an explicit
    `cfg_branch` kwarg is supplied.
    """

    def __init__(self, inner: Any, step_cache: FixedScheduleStepCache | Any) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_step_cache", step_cache)
        object.__setattr__(self, "_step_idx", -1)
        object.__setattr__(self, "_has_seen_ts", False)
        object.__setattr__(self, "_last_ts_key", None)
        object.__setattr__(self, "_ts_pair_count", 0)
        object.__setattr__(self, "_wrapper_meta", {})

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_inner"), name)

    def _resolve_step_and_branch(
        self,
        args: tuple[Any, ...],
        call_kwargs: dict[str, Any],
    ) -> tuple[int, str]:
        explicit_branch: str | None = None
        if "cfg_branch" in call_kwargs:
            raw_br = call_kwargs.pop("cfg_branch")
            explicit_branch = str(raw_br).strip() or "cond"

        ts_raw: Any = None
        if "timestep" in call_kwargs:
            ts_raw = call_kwargs.get("timestep")
        elif "hidden_states" not in call_kwargs and len(args) >= 2:
            ts_raw = args[1]

        has_ts, ts_key = _extract_timestep_key(ts_raw)
        step_idx = object.__getattribute__(self, "_step_idx")
        has_seen_ts = object.__getattribute__(self, "_has_seen_ts")
        last_ts_key = object.__getattribute__(self, "_last_ts_key")
        pair_count = object.__getattribute__(self, "_ts_pair_count")

        if has_ts:
            if (not has_seen_ts) or ts_key != last_ts_key:
                step_idx += 1
                object.__setattr__(self, "_step_idx", step_idx)
                object.__setattr__(self, "_has_seen_ts", True)
                object.__setattr__(self, "_last_ts_key", ts_key)
                object.__setattr__(self, "_ts_pair_count", 1)
                auto_branch = "cond"
            else:
                auto_branch = "uncond" if pair_count == 1 else f"cfg_{pair_count}"
                object.__setattr__(self, "_ts_pair_count", pair_count + 1)
            branch = explicit_branch if explicit_branch is not None else auto_branch
        else:
            step_idx += 1
            object.__setattr__(self, "_step_idx", step_idx)
            branch = explicit_branch if explicit_branch is not None else "cond"
        return step_idx, branch

    def _invoke(self, orig_fn: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        call_kwargs = dict(kwargs)
        cur_idx, br = self._resolve_step_and_branch(args, call_kwargs)
        ret_dict = call_kwargs.get("return_dict", None)
        step_cache = object.__getattribute__(self, "_step_cache")
        wrapper_meta: dict[str, tuple[str, Any, Any]] = object.__getattribute__(self, "_wrapper_meta")

        hidden_is_kw = "hidden_states" in call_kwargs
        if hidden_is_kw:
            hidden_states = call_kwargs["hidden_states"]
        elif args:
            hidden_states = args[0]
        else:
            return orig_fn(*args, **call_kwargs)

        def _unwrap_compute(h: Any) -> Any:
            if hidden_is_kw:
                kw_run = dict(call_kwargs)
                kw_run["hidden_states"] = h
                raw = orig_fn(*args, **kw_run)
            else:
                raw = orig_fn(h, *args[1:], **call_kwargs)
            if isinstance(raw, tuple) and raw:
                sample = raw[0]
                wrapper_meta[br] = ("tuple", raw[1:], getattr(sample, "dtype", None))
                return sample
            if hasattr(raw, "sample"):
                sample = raw.sample
                wrapper_meta[br] = ("sample", type(raw), getattr(sample, "dtype", None))
                return sample
            wrapper_meta[br] = ("raw", None, getattr(raw, "dtype", None))
            return raw

        out = step_cache.step(cur_idx, _unwrap_compute, hidden_states, branch=br)
        kind, extra, out_dtype = wrapper_meta.get(br, ("raw", None, None))
        if out_dtype is not None and getattr(out, "dtype", None) != out_dtype:
            to_fn = getattr(out, "to", None)
            if callable(to_fn):
                try:
                    out = to_fn(dtype=out_dtype)
                except TypeError as exc:
                    logger.debug("Proxy dtype restoration skipped for %r: %s", out_dtype, exc)
        if kind == "tuple":
            return (out, *extra)
        if ret_dict is False:
            return (out,)
        if kind == "sample":
            try:
                return extra(sample=out)
            except Exception as exc:
                logger.debug("Sample wrapper re-instantiation fell back to tuple: %s", exc)
                return (out,)
        return out

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        inner = object.__getattribute__(self, "_inner")
        target = inner if callable(inner) else inner.forward
        return self._invoke(target, args, kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        inner = object.__getattribute__(self, "_inner")
        return self._invoke(inner.forward, args, kwargs)


__all__ = ["_StepCacheTransformerProxy"]
