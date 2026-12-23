"""Shared helpers, dtype resolution, prompt cache, and ND-03-safe offload utilities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import importlib.util
import inspect
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

logger = logging.getLogger(__name__)

_HF_WAN22_REPOS: tuple[tuple[str, str], ...] = (
    ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", "wan22_ti2v_5b"),
    ("QuantStack/Wan2.2-TI2V-5B-GGUF", "wan22_ti2v_5b"),
)

_HF_LTX2_REPOS: tuple[tuple[str, str], ...] = (
    ("Lightricks/LTX-2", "ltx2"),
    ("Lightricks/LTX-Video", "ltx2"),
)

_WAN_KEYWORDS: tuple[str, ...] = ("wan2.2", "wan22", "ti2v", "wan_2", "wan2")
_LTX_KEYWORDS: tuple[str, ...] = ("ltx-2", "ltx2", "ltx_2", "ltx-video", "ltxv")

_DEFAULT_NEGATIVE_PROMPT = (
    "blurry deformed hands, extra fingers, flicker, subtitle text, captions, watermark"
)

_WAN22_TI2V_5B_LATENT_CHANNELS = 48

_VAE_TILING_DEFAULTS: dict[str, int] = {
    "tile_sample_min_height": 256,
    "tile_sample_min_width": 320,
    "tile_sample_stride_height": 192,
    "tile_sample_stride_width": 256,
}

_DTYPE_ALIASES: dict[str, str] = {
    "fp16": "float16",
    "float16": "float16",
    "torch.float16": "float16",
    "half": "float16",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "torch.bfloat16": "bfloat16",
    "fp32": "float32",
    "float32": "float32",
    "torch.float32": "float32",
}


def resolve_configured_dtype_name(configured: Any = None, *, fallback_obj: Any = None, default: str = "bfloat16") -> str:
    """Normalize configured fp16/bf16/float32 dtype name without hardcoding float32."""
    for candidate in (configured, getattr(fallback_obj, "dtype", None) if fallback_obj is not None else None, default):
        if candidate is None:
            continue
        raw = str(candidate).strip().lower()
        if raw in _DTYPE_ALIASES:
            return _DTYPE_ALIASES[raw]
    return "bfloat16"


def compute_prompt_pair_cache_key(
    positive_prompt: str,
    negative_prompt: str,
    *,
    encoder_revision: str = "",
    max_length: int = 512,
    dtype: str = "bfloat16",
) -> str:
    """Deterministic SHA-256 cache key for a cleaned `[positive, negative]` prompt pair."""
    payload = {
        "positive": " ".join(str(positive_prompt or "").split()),
        "negative": " ".join(str(negative_prompt or "").split()),
        "encoder_revision": str(encoder_revision or ""),
        "max_length": int(max_length),
        "dtype": str(dtype or "bfloat16"),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_wan22_ti2v_5b_channel_contract(model: Any, vae: Any) -> dict[str, Any]:
    """Verify `vae.config.z_dim == model.config.in_channels == model.config.out_channels == 48`."""
    m_cfg = getattr(model, "config", None) if model is not None else None
    v_cfg = getattr(vae, "config", None) if vae is not None else None
    z_dim = getattr(v_cfg, "z_dim", None) if v_cfg is not None else None
    m_in = getattr(m_cfg, "in_channels", None) if m_cfg is not None else None
    m_out = getattr(m_cfg, "out_channels", None) if m_cfg is not None else None
    v_in = getattr(v_cfg, "in_channels", None) if v_cfg is not None else None

    observed = {
        "vae_z_dim": None if z_dim is None else int(z_dim),
        "vae_in_channels": None if v_in is None else int(v_in),
        "model_in_channels": None if m_in is None else int(m_in),
        "model_out_channels": None if m_out is None else int(m_out),
        "expected_latent_channels": _WAN22_TI2V_5B_LATENT_CHANNELS,
    }
    if z_dim is None or m_in is None or m_out is None:
        return {"status": "skipped_no_config", "ok": True, **observed}

    ok = (
        int(z_dim) == _WAN22_TI2V_5B_LATENT_CHANNELS
        and int(m_in) == _WAN22_TI2V_5B_LATENT_CHANNELS
        and int(m_out) == _WAN22_TI2V_5B_LATENT_CHANNELS
    )
    return {"status": "ok" if ok else "mismatch", "ok": ok, **observed}


def _zero_padded_tokens(embeds: Any, attention_mask: Any) -> Any:
    """Zero embedding positions where `attention_mask == 0` (duck-typed for NumPy/torch)."""
    if embeds is None or attention_mask is None:
        return embeds
    try:
        if hasattr(attention_mask, "unsqueeze"):
            return embeds * attention_mask.unsqueeze(-1).to(embeds.dtype)
        import numpy as np

        mask = np.asarray(attention_mask)
        arr = np.asarray(embeds)
        return arr * mask[..., None].astype(arr.dtype, copy=False)
    except Exception as exc:
        logger.warning("Failed to zero padded prompt tokens: %s", exc)
        return embeds


def _module_available(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    return importlib.util.find_spec(name) is not None


def check_module_available(name: str) -> bool:
    """Honor test patches applied to `koma_h3.runtime.native_av_diffusion._module_available`."""
    facade = sys.modules.get("koma_h3.runtime.native_av_diffusion")
    patched = getattr(facade, "_module_available", None) if facade is not None else None
    if callable(patched) and patched is not _module_available:
        return bool(patched(name))
    return _module_available(name)


def _infer_video_family(path_or_name: Path | str) -> str | None:
    low = str(path_or_name or "").lower()
    for token in _WAN_KEYWORDS:
        if token in low:
            return "wan22_ti2v_5b"
    for token in _LTX_KEYWORDS:
        if token in low:
            return "ltx2"
    return None


def _lazy_cuda_empty_cache() -> None:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.empty_cache()
    except Exception as exc:
        logger.warning("CUDA empty_cache failed during cleanup: %s", exc)


def _strip_subtitles(text: str, forbidden: Sequence[str]) -> str:
    cleaned = str(text or "")
    for line in forbidden:
        s = line.strip()
        if len(s) >= 2 and s in cleaned:
            cleaned = cleaned.replace(s, " ")
    return " ".join(cleaned.split())


def _offload_module(
    owner: Any,
    attr_name: str,
    *,
    clear_attr: bool = True,
    errors: list[dict[str, str]] | None = None,
    raise_on_error: bool = False,
) -> bool:
    """Move a submodule off CUDA to CPU and surface offload failures cleanly (ND-03)."""
    mod = getattr(owner, attr_name, None)
    if mod is None:
        return False
    local_errors: list[dict[str, str]] = []
    to_fn = getattr(mod, "to", None)
    if callable(to_fn):
        try:
            to_fn("cpu")
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            logger.error("VRAM offload failed for %s.to('cpu'): %s", attr_name, msg)
            entry = {"module": attr_name, "op": "to_cpu", "error": msg}
            local_errors.append(entry)
            if errors is not None:
                errors.append(entry)
    if clear_attr:
        try:
            setattr(owner, attr_name, None)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            logger.error("Clearing reference %s failed during offload: %s", attr_name, msg)
            entry = {"module": attr_name, "op": "clear_attr", "error": msg}
            local_errors.append(entry)
            if errors is not None:
                errors.append(entry)
    if local_errors and raise_on_error:
        joined = "; ".join(f"{e['module']}.{e['op']}: {e['error']}" for e in local_errors)
        raise RuntimeError(f"Offload failed: {joined}")
    return not local_errors


def _hf_cache_hub_dirs() -> list[Path]:
    """Return existing offline HF hub cache directories without triggering network access."""
    dirs: list[Path] = []
    seen: set[str] = set()
    candidates: list[Path] = []
    hub_env = os.environ.get("HF_HUB_CACHE", "").strip()
    if hub_env:
        candidates.append(Path(hub_env))
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        candidates.append(Path(hf_home) / "hub")
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub")
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        if cand.is_dir():
            dirs.append(cand)
    return dirs


def _supports_kwarg(fn: Any, kw_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if name == kw_name or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _extract_timestep_key(ts: Any) -> tuple[bool, Any]:
    """Extract a hashable canonical key for a scalar/tensor `timestep` value."""
    if ts is None:
        return (False, None)
    if isinstance(ts, bool):
        return (True, float(int(ts)))
    if isinstance(ts, (int, float)):
        return (True, round(float(ts), 6))
    try:
        det = ts.detach() if hasattr(ts, "detach") and callable(ts.detach) else ts
        if hasattr(det, "reshape"):
            flat = det.reshape(-1)
            n = int(len(flat)) if hasattr(flat, "__len__") else int(getattr(flat, "numel", lambda: 0)())
            if n == 0:
                return (False, None)
            if n == 1:
                first = flat[0]
                val = first.item() if hasattr(first, "item") and callable(first.item) else first
                return (True, round(float(val), 6))
            if all(callable(getattr(flat, fn, None)) for fn in ("min", "max")):
                mn = float(flat.min().item())
                mx = float(flat.max().item())
                if callable(getattr(flat, "mean", None)):
                    try:
                        avg = float(flat.mean().item())
                    except Exception as exc:
                        logger.debug("Falling back to float mean for timestep tensor: %s", exc)
                        avg = float(flat.float().mean().item())
                    return (True, (n, round(mn, 6), round(mx, 6), round(avg, 6)))
                return (True, (n, round(mn, 6), round(mx, 6)))
            cpu_obj = flat.cpu() if hasattr(flat, "cpu") and callable(flat.cpu) else flat
            if hasattr(cpu_obj, "tolist"):
                vals = [float(v) for v in cpu_obj.tolist()]
                return (True, (len(vals), round(min(vals), 6), round(max(vals), 6), round(sum(vals) / len(vals), 6)))
        if hasattr(det, "item") and callable(det.item):
            return (True, round(float(det.item()), 6))
    except Exception as exc:
        logger.debug("Timestep tensor inspection fallback for %r: %s", type(ts).__name__, exc)
    if isinstance(ts, (list, tuple)) and ts:
        try:
            vals = [float(v) for v in ts]
            return (True, (len(vals), round(min(vals), 6), round(max(vals), 6), round(sum(vals) / len(vals), 6)))
        except Exception as exc:
            logger.debug("Timestep sequence fallback to str: %s", exc)
            return (True, str(ts))
    return (True, str(ts))


def _move_to_cpu_detached(obj: Any) -> Any:
    if obj is None:
        return None
    out = obj
    detach_fn = getattr(out, "detach", None)
    if callable(detach_fn):
        try:
            out = detach_fn()
        except Exception as exc:
            logger.debug("detach() skipped while moving prompt embeds to CPU: %s", exc)
    cpu_fn = getattr(out, "cpu", None)
    if callable(cpu_fn):
        try:
            out = cpu_fn()
        except Exception as exc:
            logger.warning("cpu() failed while staging prompt embeds: %s", exc)
    return out


def _load_prompt_pair_cache(cache_path: Path, torch_mod: Any) -> tuple[Any, Any] | None:
    """Load cached `{prompt_embeds, negative_prompt_embeds}` via `weights_only=True`."""
    if torch_mod is None or not cache_path.is_file():
        return None
    load_fn = getattr(torch_mod, "load", None)
    if not callable(load_fn):
        return None
    try:
        payload = load_fn(str(cache_path), map_location="cpu", weights_only=True)
    except Exception as exc:
        logger.warning("Prompt pair cache load failed for %s: %s", cache_path, exc)
        return None
    if not isinstance(payload, Mapping):
        return None
    pos = payload.get("prompt_embeds")
    if pos is None:
        return None
    return pos, payload.get("negative_prompt_embeds")


def _save_prompt_pair_cache_atomic(
    cache_path: Path,
    prompt_embeds: Any,
    negative_prompt_embeds: Any,
    torch_mod: Any,
) -> bool:
    """Atomically write `{prompt_embeds, negative_prompt_embeds}` `.pt` cache entry."""
    if torch_mod is None or prompt_embeds is None:
        return False
    save_fn = getattr(torch_mod, "save", None)
    if not callable(save_fn):
        return False
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{cache_path.stem[:12]}_",
        suffix=".pt.tmp",
        dir=str(cache_path.parent),
    )
    os.close(fd)
    try:
        save_fn(
            {
                "prompt_embeds": _move_to_cpu_detached(prompt_embeds),
                "negative_prompt_embeds": _move_to_cpu_detached(negative_prompt_embeds),
            },
            tmp_name,
        )
        os.replace(tmp_name, cache_path)
        return True
    except Exception as exc:
        logger.warning("Atomic prompt cache save failed for %s: %s", cache_path, exc)
        try:
            os.unlink(tmp_name)
        except OSError as rm_exc:
            logger.warning("Temp cache cleanup failed for %s: %s", tmp_name, rm_exc)
        return False
