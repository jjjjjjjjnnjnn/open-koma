"""Native in-process Stage 2 diffusers Video DiT executor (zero top-level ML imports).

Targets 8 GB VRAM GPUs via strictly sequential 3-phase staging:
  (a) text encode -> immediately offload/unload text encoder off CUDA
  (b) DiT denoise wired to `FixedScheduleStepCache` (safe default `use_stream=False`)
  (c) tiled VAE decode (`vae.enable_tiling()`) with separate decode peak telemetry

Offline-only discovery: every HF cache probe and diffusers load uses
`local_files_only=True`. Zero HTTP/WebSocket daemon calls. Zero downloads.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
import gc
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
from typing import Any
import zlib

from koma_h3.contracts import StageExecutionReport
from koma_h3.runtime.native_av_ops import (
    LayerStreamBudgetPlanner,
    MOSAICacheScheduler,
    NativePrefixMaskSchedule,
    SinkFrameRoPEPhaseShift,
)
from koma_h3.runtime.native_vram_stage import (
    NativeExecutionPolicy,
    VRAMStageGuard,
)
from koma_h3.runtime.step_cache import FixedScheduleStepCache, StepCacheConfig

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
    """Verify `vae.config.z_dim == model.config.in_channels == model.config.out_channels == 48`.

    Note: `vae.config.in_channels` is 12 (pixel-unshuffled RGB input) and MUST NOT be
    compared against the 48-channel latent dimension (`z_dim`).
    """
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
    return {
        "status": "ok" if ok else "mismatch",
        "ok": ok,
        **observed,
    }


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
    except Exception:
        return embeds


def _module_available(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    return importlib.util.find_spec(name) is not None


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
    except Exception:
        return


def _strip_subtitles(text: str, forbidden: Sequence[str]) -> str:
    cleaned = str(text or "")
    for line in forbidden:
        s = line.strip()
        if len(s) >= 2 and s in cleaned:
            cleaned = cleaned.replace(s, " ")
    return " ".join(cleaned.split())


def _offload_module(owner: Any, attr_name: str, *, clear_attr: bool = True) -> bool:
    """Move a submodule off CUDA to CPU and optionally release the attribute reference."""
    mod = getattr(owner, attr_name, None)
    if mod is None:
        return False
    to_fn = getattr(mod, "to", None)
    if callable(to_fn):
        try:
            to_fn("cpu")
        except Exception:
            pass
    if clear_attr:
        try:
            setattr(owner, attr_name, None)
        except Exception:
            pass
    return True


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


def _unwrap_video_frames(frames: Any) -> Any:
    """Unwrap batch dim for 5D `(B, T, H, W, C)` arrays or nested lists of frames."""
    if frames is None:
        return None
    if getattr(frames, "ndim", 0) == 5 and len(frames) > 0:
        return frames[0]
    if isinstance(frames, list) and frames and (isinstance(frames[0], list) or getattr(frames[0], "ndim", 0) == 4):
        return frames[0]
    return frames


def _write_video_frames_png_strip(frames: Any, out_png: Path) -> int:
    """Pure-stdlib horizontal RGB PNG strip fallback (zero PIL/cv2/ffmpeg imports)."""
    import numpy as np

    unwrapped = _unwrap_video_frames(frames)
    seq = list(unwrapped) if unwrapped is not None else []
    if not seq:
        return 0
    norm: list[np.ndarray] = []
    for f in seq:
        arr = np.asarray(f)
        if arr.dtype != np.uint8:
            mx = float(np.max(arr)) if arr.size else 0.0
            scaled = arr * 255.0 if mx <= 1.5 else arr
            arr = np.clip(np.round(scaled), 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        norm.append(np.ascontiguousarray(arr, dtype=np.uint8))
    h, w = int(norm[0].shape[0]), int(norm[0].shape[1])
    strip = np.concatenate(norm, axis=1)
    total_w = int(strip.shape[1])
    raw_rows = b"".join(b"\x00" + strip[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", total_w, h, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.write_bytes(png_bytes)
    _ = w
    return len(norm)


def _write_video_frames_mp4(frames: Any, out_mp4: Path, *, fps: float = 24.0) -> int:
    """Encode decoded RGB frames to MP4 lazily via ffmpeg (zero top-level imports)."""
    import numpy as np
    from koma_h3.runtime.native_executors import resolve_ffmpeg_executable
    import subprocess

    unwrapped = _unwrap_video_frames(frames)
    seq = list(unwrapped) if unwrapped is not None else []
    if not seq:
        return 0
    arr_list: list[np.ndarray] = []
    for f in seq:
        arr = np.asarray(f)
        if arr.dtype != np.uint8:
            mx = float(np.max(arr)) if arr.size else 0.0
            scaled = arr * 255.0 if mx <= 1.5 else arr
            arr = np.clip(np.round(scaled), 0, 255).astype(np.uint8)
        arr_list.append(arr)
    h, w = int(arr_list[0].shape[0]), int(arr_list[0].shape[1])
    ffmpeg = resolve_ffmpeg_executable()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found for MP4 encoding")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ffmpeg),
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{float(fps):.6f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    with tempfile.TemporaryFile() as err_fh:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_fh)
        assert proc.stdin is not None
        try:
            for frame in arr_list:
                proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        except BrokenPipeError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass
        rc = proc.wait()
        err_fh.seek(0)
        err = err_fh.read()
    if rc != 0 or not out_mp4.is_file():
        raise RuntimeError(f"stage2 encode failed (rc={rc}): {err.decode('utf-8', 'replace')[-400:]}")
    return len(arr_list)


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
            # Multi-element vector (e.g. expand_timesteps=True I2V where frame-0 tokens are 0).
            if all(callable(getattr(flat, fn, None)) for fn in ("min", "max")):
                mn = float(flat.min().item())
                mx = float(flat.max().item())
                if callable(getattr(flat, "mean", None)):
                    try:
                        avg = float(flat.mean().item())
                    except Exception:
                        avg = float(flat.float().mean().item())
                    return (True, (n, round(mn, 6), round(mx, 6), round(avg, 6)))
                return (True, (n, round(mn, 6), round(mx, 6)))
            cpu_obj = flat.cpu() if hasattr(flat, "cpu") and callable(flat.cpu) else flat
            if hasattr(cpu_obj, "tolist"):
                vals = [float(v) for v in cpu_obj.tolist()]
                return (True, (len(vals), round(min(vals), 6), round(max(vals), 6), round(sum(vals) / len(vals), 6)))
        if hasattr(det, "item") and callable(det.item):
            return (True, round(float(det.item()), 6))
    except Exception:
        pass
    if isinstance(ts, (list, tuple)) and ts:
        try:
            vals = [float(v) for v in ts]
            return (True, (len(vals), round(min(vals), 6), round(max(vals), 6), round(sum(vals) / len(vals), 6)))
        except Exception:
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
        except Exception:
            pass
    cpu_fn = getattr(out, "cpu", None)
    if callable(cpu_fn):
        try:
            out = cpu_fn()
        except Exception:
            pass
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
    except Exception:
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
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        return False


class _StepCacheTransformerProxy:
    """Proxy installed on `pipe.transformer` so group-offload hooks stay on the real inner model.

    Routes both `__call__` and `.forward` through `FixedScheduleStepCache.step(...)` and
    auto-infers `(step_idx, branch)` from the `timestep` tensor/scalar unless an explicit
    `cfg_branch` kwarg is supplied.
    """

    def __init__(self, inner: Any, step_cache: FixedScheduleStepCache) -> None:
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
        step_cache: FixedScheduleStepCache = object.__getattribute__(self, "_step_cache")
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

        out = step_cache.step(
            cur_idx,
            _unwrap_compute,
            hidden_states,
            branch=br,
        )
        kind, extra, out_dtype = wrapper_meta.get(br, ("raw", None, None))
        if out_dtype is not None and getattr(out, "dtype", None) != out_dtype:
            to_fn = getattr(out, "to", None)
            if callable(to_fn):
                try:
                    out = to_fn(dtype=out_dtype)
                except TypeError:
                    pass
        if kind == "tuple":
            return (out, *extra)
        if ret_dict is False:
            return (out,)
        if kind == "sample":
            try:
                return extra(sample=out)
            except Exception:
                return (out,)
        return out

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        inner = object.__getattribute__(self, "_inner")
        target = inner if callable(inner) else inner.forward
        return self._invoke(target, args, kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        inner = object.__getattribute__(self, "_inner")
        return self._invoke(inner.forward, args, kwargs)


class NativeDiffusersAVExecutor:
    """Atomic Stage 2 Video DiT executor running local diffusers models strictly in-process."""

    def __init__(
        self,
        *,
        policy: NativeExecutionPolicy | None = None,
        model_path: Path | str | None = None,
        diffusers_base_path: Path | str | None = None,
        search_dirs: Sequence[Path | str] | None = None,
        enable_ltx2: bool = False,
        use_stream: bool = False,
        low_cpu_mem_usage: bool = True,
        record_stream: bool = False,
        num_blocks_per_group: int = 1,
        prompt_max_length: int = 512,
        prompt_cache_dir: Path | str | None = None,
        step_cache_config: StepCacheConfig | None = None,
        expert_switch_step: int | None = None,
        post_switch_warmup_steps: int = 2,
        vram_probe_fn: Any | None = None,
        rss_probe_fn: Any | None = None,
        device_used_probe_fn: Any | None = None,
        private_bytes_probe_fn: Any | None = None,
        _pipeline_factory: Any | None = None,
        _video_writer_fn: Any | None = None,
    ) -> None:
        self.policy = policy if policy is not None else NativeExecutionPolicy()
        if model_path is not None:
            self.policy.assert_no_external_url(str(model_path))
            self._model_path: Path | None = Path(model_path)
        else:
            self._model_path = None
        if diffusers_base_path is not None:
            self.policy.assert_no_external_url(str(diffusers_base_path))
            self._diffusers_base_path: Path | None = Path(diffusers_base_path)
        else:
            self._diffusers_base_path = None
        self._search_dirs: tuple[Path, ...] = tuple(Path(d) for d in (search_dirs or ()))
        self.enable_ltx2 = bool(enable_ltx2)
        # Safe group-offload defaults (John6666 HF t/194350 #3).
        self.use_stream = bool(use_stream)
        self.low_cpu_mem_usage = bool(low_cpu_mem_usage)
        self.record_stream = bool(record_stream)
        self.num_blocks_per_group = max(1, int(num_blocks_per_group))
        self.prompt_max_length = max(1, int(prompt_max_length))
        if prompt_cache_dir is not None and str(prompt_cache_dir).strip():
            self.policy.assert_no_external_url(str(prompt_cache_dir))
            self._prompt_cache_dir: Path | None = Path(prompt_cache_dir)
        else:
            self._prompt_cache_dir = None
        self.step_cache_config = step_cache_config
        self.expert_switch_step = expert_switch_step
        self.post_switch_warmup_steps = int(post_switch_warmup_steps)
        self._vram_probe_fn = vram_probe_fn
        self._rss_probe_fn = rss_probe_fn
        self._device_used_probe_fn = device_used_probe_fn
        self._private_bytes_probe_fn = private_bytes_probe_fn
        self._pipeline_factory = _pipeline_factory
        self._video_writer_fn = _video_writer_fn

    def discover_local_video_models(
        self,
        search_dirs: Sequence[Path | str] | None = None,
    ) -> list[dict[str, Any]]:
        """Offline-only scan of HF cache (`local_files_only=True`) and local directories."""
        found: list[dict[str, Any]] = []
        seen: set[str] = set()

        repos: list[tuple[str, str]] = list(_HF_WAN22_REPOS)
        if self.enable_ltx2:
            repos.extend(_HF_LTX2_REPOS)

        hf_api_queried = False
        if _module_available("huggingface_hub"):
            try:
                import huggingface_hub  # type: ignore[import-not-found]

                snap_fn = getattr(huggingface_hub, "snapshot_download", None)
                if callable(snap_fn):
                    hf_api_queried = True
                    for repo_id, family in repos:
                        try:
                            cached = snap_fn(repo_id, local_files_only=True)
                        except Exception:
                            continue
                        if not cached:
                            continue
                        p = Path(str(cached))
                        key = str(p.resolve()) if p.exists() else str(p)
                        if key in seen:
                            continue
                        seen.add(key)
                        found.append({
                            "path": str(p),
                            "family": family,
                            "repo_id": repo_id,
                            "source": "hf_cache",
                            "format": "diffusers_dir",
                            "local_files_only": True,
                        })
                        if p.is_dir():
                            try:
                                snap_files = sorted(p.rglob("*"), key=lambda item: str(item).lower())
                            except OSError:
                                snap_files = []
                            for item in snap_files:
                                if not item.is_file() or item.name.lower().endswith(".incomplete"):
                                    continue
                                suffix = item.suffix.lower()
                                if suffix not in (".gguf", ".safetensors"):
                                    continue
                                try:
                                    if item.stat().st_size <= 0:
                                        continue
                                except OSError:
                                    continue
                                fkey = str(item.resolve())
                                if fkey in seen:
                                    continue
                                seen.add(fkey)
                                found.append({
                                    "path": str(item),
                                    "family": family,
                                    "repo_id": repo_id,
                                    "source": "hf_cache",
                                    "format": suffix.lstrip("."),
                                    "local_files_only": True,
                                })
            except Exception:
                pass

        # Direct offline HF hub cache scan when huggingface_hub is unavailable/unusable.
        if not hf_api_queried:
            for hub_dir in _hf_cache_hub_dirs():
                for repo_id, family in repos:
                    cache_folder = hub_dir / f"models--{repo_id.replace('/', '--')}" / "snapshots"
                    if not cache_folder.is_dir():
                        continue
                    try:
                        snap_dirs = sorted(
                            (d for d in cache_folder.iterdir() if d.is_dir()),
                            key=lambda item: item.name,
                        )
                    except OSError:
                        continue
                    for snap in snap_dirs:
                        model_idx = snap / "model_index.json"
                        if model_idx.is_file():
                            key = str(snap.resolve())
                            if key not in seen:
                                seen.add(key)
                                found.append({
                                    "path": str(snap),
                                    "family": family,
                                    "repo_id": repo_id,
                                    "source": "hf_cache_dir",
                                    "format": "diffusers_dir",
                                    "local_files_only": True,
                                })
                        try:
                            snap_files = sorted(snap.rglob("*"), key=lambda item: str(item).lower())
                        except OSError:
                            continue
                        for item in snap_files:
                            if not item.is_file() or item.name.lower().endswith(".incomplete"):
                                continue
                            suffix = item.suffix.lower()
                            if suffix not in (".gguf", ".safetensors"):
                                continue
                            try:
                                if item.stat().st_size <= 0:
                                    continue
                            except OSError:
                                continue
                            key = str(item.resolve())
                            if key in seen:
                                continue
                            seen.add(key)
                            found.append({
                                "path": str(item),
                                "family": family,
                                "repo_id": repo_id,
                                "source": "hf_cache_dir",
                                "format": suffix.lstrip("."),
                                "local_files_only": True,
                            })

        dirs_to_scan: list[Path] = list(self._search_dirs)
        if search_dirs is not None:
            dirs_to_scan.extend(Path(d) for d in search_dirs)
        for root in dirs_to_scan:
            if not root.is_dir():
                continue
            try:
                entries = sorted(root.rglob("*"), key=lambda item: str(item).lower())
            except OSError:
                continue
            for item in entries:
                if not item.is_file() or item.name.lower().endswith(".incomplete"):
                    continue
                suffix = item.suffix.lower()
                if suffix not in (".gguf", ".safetensors"):
                    continue
                family = _infer_video_family(item.name)
                if family is None:
                    continue
                if family == "ltx2" and not self.enable_ltx2:
                    continue
                key = str(item.resolve())
                if key in seen:
                    continue
                seen.add(key)
                found.append({
                    "path": str(item),
                    "family": family,
                    "source": "local_dir",
                    "format": suffix.lstrip("."),
                    "local_files_only": True,
                })

        return found

    def _build_av_prompts(self, ir: Any) -> tuple[str, str]:
        blocks = list(getattr(ir, "blocks", None) or ())
        forbidden = [str(getattr(b, "dialogue_zh", "") or "").strip() for b in blocks]
        forbidden = [x for x in forbidden if x]
        concept = _strip_subtitles(str(getattr(ir, "physical_concept", "") or ""), forbidden)
        b0 = blocks[0] if blocks else None
        framing = str(getattr(b0, "camera_framing", "") or "MS") if b0 is not None else "MS"
        focal = getattr(b0, "focal_length_mm", None) if b0 is not None else None
        parts: list[str] = []
        if concept:
            parts.append(concept)
        if focal is not None:
            parts.append(f"{framing} framing, {int(focal)}mm lens")
        parts.append("No subtitles, no captions, no text overlays.")
        prompt = _strip_subtitles(". ".join(p.strip().rstrip(".") for p in parts if p.strip()) + ".", forbidden)
        neg = str(getattr(b0, "negative_prompt_safe", "") or "").strip() if b0 is not None else ""
        return prompt, (neg or _DEFAULT_NEGATIVE_PROMPT)

    def _build_plans(self, ir: Any, *, eff_use_stream: bool) -> dict[str, Any]:
        blocks = list(getattr(ir, "blocks", None) or ())
        steps = max(1, int(getattr(ir, "steps", 8) or 8))
        layer_plan = LayerStreamBudgetPlanner.plan_layer_streaming(
            vram_budget_mib=self.policy.vram_budget_mib
        )
        cuda_kernels = LayerStreamBudgetPlanner.probe_native_cuda_kernels()
        prefix_plans: list[dict[str, Any]] = []
        rope_plans: list[dict[str, Any]] = []
        mosaic_plans: list[dict[str, Any]] = []
        for idx, blk in enumerate(blocks):
            fc = max(1, int(getattr(blk, "frame_count", 25) or 25))
            fps = max(1, int(getattr(blk, "fps", 24) or 24))
            ov = min(39, max(0, fc - 1))
            prefix_plans.append(
                NativePrefixMaskSchedule.build_prefix_mask(
                    total_frames=fc,
                    overlap_frames=ov,
                    fps=fps,
                )
            )
            rope_plans.append(
                SinkFrameRoPEPhaseShift.compute_block_phase_offsets(
                    block_index=idx,
                    frames_per_block=fc,
                    overlap_frames=ov,
                )
            )
            mosaic_plans.append(
                MOSAICacheScheduler.compute_cache_schedule(
                    steps=steps,
                    flat_cel_hint=0.80,
                    max_consecutive_skip=1,
                )
            )
        return {
            "layer_stream_plan": layer_plan,
            "prefix_mask_plan": prefix_plans,
            "rope_phase_plan": rope_plans,
            "mosaic_cache_plan": mosaic_plans,
            "native_cuda_kernels": cuda_kernels,
            "use_stream": bool(eff_use_stream),
            "low_cpu_mem_usage": self.low_cpu_mem_usage,
            "record_stream": self.record_stream,
            "num_blocks_per_group": self.num_blocks_per_group,
            "enable_ltx2": self.enable_ltx2,
            "ltx_backend_profiles": {
                "ltx_video_09x": {
                    "mode": "dialogue_first_external_tts",
                    "audio_source": "external_qwen3_tts",
                    "joint_av_native": False,
                    "opt_in_required": False,
                    "separate_connector_vocoder_budget": False,
                },
                "ltx_2": {
                    "mode": "joint_av_native",
                    "audio_source": "integrated_audio_branch",
                    "joint_av_native": True,
                    "opt_in_required": True,
                    "separate_connector_vocoder_budget": True,
                    "enabled": self.enable_ltx2,
                },
            },
            "local_files_only": True,
            "sub_stage_plan": ["text_encode", "dit_denoise", "vae_decode"],
        }

    def _resolve_wan_diffusers_base_dir(self) -> Path | None:
        if self._diffusers_base_path is not None and (self._diffusers_base_path / "model_index.json").is_file():
            return self._diffusers_base_path
        for item in self.discover_local_video_models():
            if item.get("family") == "wan22_ti2v_5b" and item.get("format") == "diffusers_dir":
                cand = Path(str(item["path"]))
                if (cand / "model_index.json").is_file():
                    return cand
        return None

    def _load_wan22_gguf_recipe(
        self,
        gguf_path: Path,
        base_dir: Path,
        torch_mod: Any,
        diffusers_mod: Any,
        *,
        init_image_path: Path | str | None = None,
        skip_text_encoder: bool = False,
    ) -> tuple[Any, str]:
        """John6666 HF t/194350 #3 exact offline recipe for Wan2.2-TI2V-5B-Q4_K_M.gguf."""
        want_i2v = bool(init_image_path is not None and str(init_image_path).strip())
        pipe_cls_name = "WanImageToVideoPipeline" if want_i2v else "WanPipeline"
        qcfg_cls = getattr(diffusers_mod, "GGUFQuantizationConfig", None)
        tr_cls = getattr(diffusers_mod, "WanTransformer3DModel", None)
        vae_cls = getattr(diffusers_mod, "AutoencoderKLWan", None)
        sched_cls = getattr(diffusers_mod, "UniPCMultistepScheduler", None)
        pipe_cls = getattr(diffusers_mod, pipe_cls_name, None)
        if None in (qcfg_cls, tr_cls, vae_cls, sched_cls, pipe_cls):
            return None, f"missing_wan22_gguf_recipe_classes:{pipe_cls_name}"

        import transformers  # type: ignore[import-not-found]

        tok_cls = getattr(transformers, "AutoTokenizer", None)
        umt5_cls = getattr(transformers, "UMT5EncoderModel", None)
        if tok_cls is None or (not skip_text_encoder and umt5_cls is None):
            return None, "missing_transformers_umt5_classes"

        cuda_ok = bool(getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available())
        bf16 = getattr(torch_mod, "bfloat16", getattr(torch_mod, "float32", None))
        fp32 = getattr(torch_mod, "float32", bf16)
        compute_dtype = bf16 if cuda_ok else fp32

        tokenizer = tok_cls.from_pretrained(str(base_dir), subfolder="tokenizer", local_files_only=True)
        text_encoder = (
            None
            if skip_text_encoder
            else umt5_cls.from_pretrained(
                str(base_dir),
                subfolder="text_encoder",
                torch_dtype=compute_dtype,
                local_files_only=True,
            )
        )
        vae = vae_cls.from_pretrained(
            str(base_dir),
            subfolder="vae",
            torch_dtype=fp32,
            local_files_only=True,
        )
        scheduler = sched_cls.from_pretrained(str(base_dir), subfolder="scheduler", local_files_only=True)
        qcfg = qcfg_cls(compute_dtype=compute_dtype)
        try:
            transformer = tr_cls.from_single_file(
                str(gguf_path),
                config=str(base_dir),
                subfolder="transformer",
                quantization_config=qcfg,
                torch_dtype=compute_dtype,
                device="cpu",
                local_files_only=True,
            )
        except TypeError as exc:
            if "device" not in str(exc):
                raise
            transformer = tr_cls.from_single_file(
                str(gguf_path),
                config=str(base_dir),
                subfolder="transformer",
                quantization_config=qcfg,
                torch_dtype=compute_dtype,
                local_files_only=True,
            )
        pipe = pipe_cls(
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            vae=vae,
            scheduler=scheduler,
            transformer=transformer,
            expand_timesteps=True,
        )
        return pipe, ""

    def _load_diffusers_pipeline(
        self,
        resolved_path: Path,
        family: str,
        torch_mod: Any,
        *,
        init_image_path: Path | str | None = None,
        skip_text_encoder: bool = False,
    ) -> tuple[Any, str]:
        import diffusers  # type: ignore[import-not-found]

        want_i2v = bool(init_image_path is not None and str(init_image_path).strip())
        if family == "wan22_ti2v_5b" and resolved_path.suffix.lower() == ".gguf":
            recipe_pipe_name = "WanImageToVideoPipeline" if want_i2v else "WanPipeline"
            has_recipe = all(
                getattr(diffusers, name, None) is not None
                for name in (
                    recipe_pipe_name,
                    "WanTransformer3DModel",
                    "AutoencoderKLWan",
                    "UniPCMultistepScheduler",
                    "GGUFQuantizationConfig",
                )
            )
            if has_recipe:
                base_dir = self._resolve_wan_diffusers_base_dir()
                if base_dir is None:
                    return None, "missing_companion_diffusers_dir: Wan-AI/Wan2.2-TI2V-5B-Diffusers"
                return self._load_wan22_gguf_recipe(
                    resolved_path,
                    base_dir,
                    torch_mod,
                    diffusers,
                    init_image_path=init_image_path,
                    skip_text_encoder=skip_text_encoder,
                )

        if family == "ltx2":
            if not self.enable_ltx2:
                return None, "ltx2_opt_in_required"
            pipe_candidates = ("LTX2ImageToVideoPipeline",)
        elif want_i2v:
            pipe_candidates = ("WanImageToVideoPipeline",)
        else:
            pipe_candidates = ("Wan22ImageToVideoModularPipeline", "WanImageToVideoPipeline")

        pipe_cls = None
        pipe_name = ""
        for cand in pipe_candidates:
            cls_obj = getattr(diffusers, cand, None)
            if cls_obj is not None:
                pipe_cls = cls_obj
                pipe_name = cand
                break
        if pipe_cls is None:
            return None, f"missing_pipeline_class: {'|'.join(pipe_candidates)}"

        cuda_ok = bool(getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available())
        dtype = torch_mod.bfloat16 if cuda_ok else torch_mod.float32
        suffix = resolved_path.suffix.lower()

        if suffix == ".gguf":
            qcfg_cls = getattr(diffusers, "GGUFQuantizationConfig", None)
            from_single = getattr(pipe_cls, "from_single_file", None)
            if qcfg_cls is None or not callable(from_single):
                return None, f"gguf_loading_unsupported_for: {pipe_name}"
            qcfg = qcfg_cls(compute_dtype=dtype)
            pipe = from_single(
                str(resolved_path),
                quantization_config=qcfg,
                torch_dtype=dtype,
                local_files_only=True,
            )
            return pipe, ""
        if suffix == ".safetensors":
            from_single = getattr(pipe_cls, "from_single_file", None)
            if not callable(from_single):
                return None, f"single_file_loading_unsupported_for: {pipe_name}"
            pipe = from_single(
                str(resolved_path),
                torch_dtype=dtype,
                local_files_only=True,
            )
            return pipe, ""

        pipe = pipe_cls.from_pretrained(
            str(resolved_path),
            torch_dtype=dtype,
            local_files_only=True,
        )
        return pipe, ""

    def execute_diffusion(
        self,
        ir: Any,
        *,
        keyframe_report: StageExecutionReport | None = None,
        out_dir: Path | None = None,
        dry_run: bool = True,
        model_path: Path | str | None = None,
        use_stream: bool | None = None,
        init_image_path: Path | str | None = None,
        prompt_cache_dir: Path | str | None = None,
    ) -> StageExecutionReport:
        raw_model: Path | str | None = model_path if model_path is not None else self._model_path
        if raw_model is not None:
            self.policy.assert_no_external_url(str(raw_model))

        init_img_path: Path | None = None
        if init_image_path is not None and str(init_image_path).strip():
            self.policy.assert_no_external_url(str(init_image_path))
            init_img_path = Path(init_image_path)
        mode = "i2v" if init_img_path is not None else "t2v"
        init_image_str = str(init_img_path) if init_img_path is not None else ""

        eff_cache_dir: Path | None = self._prompt_cache_dir
        if prompt_cache_dir is not None and str(prompt_cache_dir).strip():
            self.policy.assert_no_external_url(str(prompt_cache_dir))
            eff_cache_dir = Path(prompt_cache_dir)

        eff_use_stream = self.use_stream if use_stream is None else bool(use_stream)
        plans = self._build_plans(ir, eff_use_stream=eff_use_stream)
        discovered = self.discover_local_video_models()
        prompt, neg_prompt = self._build_av_prompts(ir)
        keyframe_path = ""
        if keyframe_report is not None:
            kp = keyframe_report.artifacts.get("output_path")
            if isinstance(kp, str) and kp.strip():
                keyframe_path = kp.strip()

        blocks = list(getattr(ir, "blocks", None) or ())
        eff_steps = max(1, int(getattr(ir, "steps", 8) or 8))
        eff_w = int(getattr(ir, "width", 832) or 832)
        eff_h = int(getattr(ir, "height", 480) or 480)
        eff_frames = int(getattr(blocks[0], "frame_count", 25) or 25) if blocks else 25
        eff_fps = float(getattr(blocks[0], "fps", 24) or 24) if blocks else 24.0

        cache_cfg = (
            self.step_cache_config
            if self.step_cache_config is not None
            else StepCacheConfig(
                every=2,
                keep_first_steps=min(2, eff_steps),
                keep_last_steps=min(2, eff_steps),
                total_steps=eff_steps,
            )
        )
        base_artifacts: dict[str, Any] = {
            **plans,
            "mode": mode,
            "init_image_path": init_image_str,
            "prompt_cache_hit": False,
            "prompt_cache_path": "",
            "compiled_prompt": prompt,
            "negative_prompt": neg_prompt,
            "keyframe_input_path": keyframe_path,
            "discovered_models": discovered,
            "step_cache_config": cache_cfg.to_dict(),
            "expert_switch_step": self.expert_switch_step,
            "post_switch_warmup_steps": self.post_switch_warmup_steps,
        }

        if dry_run:
            return StageExecutionReport(
                stage_id="stage_2_av_diffusion",
                status="plan_only",
                backend_id="native_diffusers_av",
                artifacts=base_artifacts,
                metrics={
                    "block_count": len(blocks),
                    "mode": mode,
                    "init_image_path": init_image_str,
                    "prompt_cache_hit": False,
                    "prompt_cache_path": "",
                    "pixels_rendered": 0,
                    "use_stream": eff_use_stream,
                    "enable_ltx2": self.enable_ltx2,
                    "local_files_only": True,
                    "zero_http_daemons": True,
                },
                error="",
            )

        if init_img_path is not None and not init_img_path.is_file():
            return StageExecutionReport(
                stage_id="stage_2_av_diffusion",
                status="blocked_dependency",
                backend_id="native_diffusers_av",
                artifacts=base_artifacts,
                metrics={
                    "block_count": len(blocks),
                    "mode": mode,
                    "init_image_path": init_image_str,
                    "prompt_cache_hit": False,
                    "prompt_cache_path": "",
                    "pixels_rendered": 0,
                    "use_stream": eff_use_stream,
                    "zero_http_daemons": True,
                },
                error=f"init_image_not_found: {init_img_path}",
            )

        resolved_path: Path | None
        if raw_model is not None:
            resolved_path = Path(raw_model)
        elif discovered:
            resolved_path = Path(str(discovered[0]["path"]))
        else:
            resolved_path = None

        family = _infer_video_family(resolved_path) if resolved_path is not None else "wan22_ti2v_5b"
        family = family or "wan22_ti2v_5b"
        if family == "ltx2" and not self.enable_ltx2:
            return StageExecutionReport(
                stage_id="stage_2_av_diffusion",
                status="blocked_dependency",
                backend_id="native_diffusers_av",
                artifacts=base_artifacts,
                metrics={
                    "block_count": len(blocks),
                    "mode": mode,
                    "init_image_path": init_image_str,
                    "prompt_cache_hit": False,
                    "prompt_cache_path": "",
                    "pixels_rendered": 0,
                    "use_stream": eff_use_stream,
                    "zero_http_daemons": True,
                },
                error="ltx2_opt_in_required",
            )

        torch_mod: Any = None
        pipe: Any = None
        if self._pipeline_factory is None:
            missing = [dep for dep in ("torch", "diffusers") if not _module_available(dep)]
            if missing:
                return StageExecutionReport(
                    stage_id="stage_2_av_diffusion",
                    status="blocked_dependency",
                    backend_id="native_diffusers_av",
                    artifacts=base_artifacts,
                    metrics={
                        "block_count": len(blocks),
                        "mode": mode,
                        "init_image_path": init_image_str,
                        "prompt_cache_hit": False,
                        "prompt_cache_path": "",
                        "pixels_rendered": 0,
                        "use_stream": eff_use_stream,
                        "zero_http_daemons": True,
                    },
                    error=f"missing_dependency: {', '.join(missing)}",
                )
            if resolved_path is None or not resolved_path.exists():
                err = (
                    f"model_path_not_found: {resolved_path}"
                    if resolved_path is not None
                    else "no_local_video_model_found"
                )
                return StageExecutionReport(
                    stage_id="stage_2_av_diffusion",
                    status="blocked_dependency",
                    backend_id="native_diffusers_av",
                    artifacts=base_artifacts,
                    metrics={
                        "block_count": len(blocks),
                        "mode": mode,
                        "init_image_path": init_image_str,
                        "prompt_cache_hit": False,
                        "prompt_cache_path": "",
                        "pixels_rendered": 0,
                        "use_stream": eff_use_stream,
                        "zero_http_daemons": True,
                    },
                    error=err,
                )

        sub_guard = VRAMStageGuard(
            policy=self.policy,
            vram_probe_fn=self._vram_probe_fn,
            rss_probe_fn=self._rss_probe_fn,
            device_used_probe_fn=self._device_used_probe_fn,
            private_bytes_probe_fn=self._private_bytes_probe_fn,
        )
        step_cache = FixedScheduleStepCache(
            cache_cfg,
            expert_switch_step=self.expert_switch_step,
            post_switch_warmup_steps=self.post_switch_warmup_steps,
        )
        out_root = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="koma_av_"))
        out_root.mkdir(parents=True, exist_ok=True)
        out_mp4 = out_root / "stage2_av.mp4"

        encoder_rev = str(resolved_path.name) if resolved_path is not None else family
        prompt_dtype = "bfloat16"
        prompt_pair_cache_key = compute_prompt_pair_cache_key(
            prompt,
            neg_prompt,
            encoder_revision=encoder_rev,
            max_length=self.prompt_max_length,
            dtype=prompt_dtype,
        )
        prompt_cache_file: Path | None = (
            (eff_cache_dir / f"{prompt_pair_cache_key}.pt") if eff_cache_dir is not None else None
        )
        prompt_cache_path_str = str(prompt_cache_file) if prompt_cache_file is not None else ""
        base_artifacts["prompt_cache_path"] = prompt_cache_path_str
        prompt_cache_hit = False

        encoded_state: dict[str, Any] = {
            "prompt_embeds": None,
            "negative_prompt_embeds": None,
            "text_encoder_unloaded": False,
            "prompt_pair_batched": False,
            "prompt_pair_cache_key": prompt_pair_cache_key,
            "prompt_max_length": self.prompt_max_length,
            "prompt_cache_hit": False,
            "prompt_cache_path": prompt_cache_path_str,
        }
        denoise_state: dict[str, Any] = {
            "latents": None,
            "frames": None,
            "group_offload_kwargs": None,
            "vae_parked_on_cpu": False,
            "channel_contract": {"status": "skipped_non_wan", "ok": True},
        }
        decode_state: dict[str, Any] = {
            "tiling_enabled": False,
            "tiling_kwargs": {},
            "vae_moved_to_cuda": False,
            "decode_mode": "none",
            "frames": None,
        }

        try:
            # Check on-disk UMT5 prompt-pair cache BEFORE loading pipeline/text_encoder.
            if prompt_cache_file is not None and prompt_cache_file.is_file():
                cache_torch = sys.modules.get("torch")
                if cache_torch is None and _module_available("torch"):
                    import torch as _cache_torch  # type: ignore[import-not-found]

                    cache_torch = _cache_torch
                loaded_pair = _load_prompt_pair_cache(prompt_cache_file, cache_torch)
                if loaded_pair is not None:
                    encoded_state["prompt_embeds"] = loaded_pair[0]
                    encoded_state["negative_prompt_embeds"] = loaded_pair[1]
                    encoded_state["text_encoder_unloaded"] = True
                    encoded_state["prompt_cache_hit"] = True
                    prompt_cache_hit = True
                    torch_mod = cache_torch

            if self._pipeline_factory is not None:
                fac_kwargs: dict[str, Any] = {
                    "model_path": str(resolved_path) if resolved_path is not None else "",
                    "family": family,
                    "local_files_only": True,
                }
                if _supports_kwarg(self._pipeline_factory, "init_image_path"):
                    fac_kwargs["init_image_path"] = init_image_str or None
                if _supports_kwarg(self._pipeline_factory, "skip_text_encoder"):
                    fac_kwargs["skip_text_encoder"] = prompt_cache_hit
                pipe = self._pipeline_factory(**fac_kwargs)
            else:
                if torch_mod is None:
                    import torch as _torch  # type: ignore[import-not-found]

                    torch_mod = _torch
                assert resolved_path is not None
                pipe, load_err = self._load_diffusers_pipeline(
                    resolved_path,
                    family,
                    torch_mod,
                    init_image_path=init_img_path,
                    skip_text_encoder=prompt_cache_hit,
                )
                if pipe is None:
                    return StageExecutionReport(
                        stage_id="stage_2_av_diffusion",
                        status="blocked_dependency",
                        backend_id="native_diffusers_av",
                        artifacts={
                            **base_artifacts,
                            "prompt_cache_hit": prompt_cache_hit,
                        },
                        metrics={
                            "block_count": len(blocks),
                            "mode": mode,
                            "init_image_path": init_image_str,
                            "prompt_cache_hit": prompt_cache_hit,
                            "prompt_cache_path": prompt_cache_path_str,
                            "pixels_rendered": 0,
                            "use_stream": eff_use_stream,
                            "zero_http_daemons": True,
                        },
                        error=load_err or "diffusers_video_pipeline_unavailable",
                    )

            cuda_ok = bool(torch_mod is not None and getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available())
            model_obj = getattr(pipe, "transformer", None) or getattr(pipe, "model", None)
            vae_obj = getattr(pipe, "vae", None)

            # Verify Wan2.2-TI2V-5B 48-channel contract (`vae.config.z_dim == model.config.in/out == 48`).
            if family == "wan22_ti2v_5b":
                ch_check = verify_wan22_ti2v_5b_channel_contract(model_obj, vae_obj)
                denoise_state["channel_contract"] = ch_check
                if not ch_check["ok"]:
                    return StageExecutionReport(
                        stage_id="stage_2_av_diffusion",
                        status="blocked_dependency",
                        backend_id="native_diffusers_av",
                        artifacts={
                            **base_artifacts,
                            "prompt_cache_hit": prompt_cache_hit,
                            "channel_contract": ch_check,
                        },
                        metrics={
                            "block_count": len(blocks),
                            "mode": mode,
                            "init_image_path": init_image_str,
                            "prompt_cache_hit": prompt_cache_hit,
                            "prompt_cache_path": prompt_cache_path_str,
                            "pixels_rendered": 0,
                            "use_stream": eff_use_stream,
                            "zero_http_daemons": True,
                        },
                        error=(
                            "wan22_channel_contract_mismatch: "
                            f"z_dim={ch_check['vae_z_dim']}, "
                            f"model_in={ch_check['model_in_channels']}, "
                            f"model_out={ch_check['model_out_channels']}"
                        ),
                    )

            # Sub-stage (a): CPU UMT5 prompt-pair encoding ([pos, neg], padded 512, mask-zeroed)
            # or skip completely when on-disk `.pt` prompt-pair cache hits.
            def _unload_text_encoder() -> None:
                unloaded = _offload_module(pipe, "text_encoder", clear_attr=True)
                _offload_module(pipe, "text_encoder_2", clear_attr=True)
                _offload_module(pipe, "tokenizer", clear_attr=False)
                encoded_state["text_encoder_unloaded"] = bool(unloaded or prompt_cache_hit)

            with sub_guard.stage(
                "stage_2a_text_encode",
                f"{family}_text_encoder",
                unload_fn=_unload_text_encoder,
            ):
                if prompt_cache_hit:
                    sub_guard.note_op("prompt_pair_cache_hit")
                else:
                    sub_guard.note_op("encode_prompt_cpu_pair")
                    # Keep UMT5 text encoder on CPU during encoding.
                    _offload_module(pipe, "text_encoder", clear_attr=False)
                    _offload_module(pipe, "text_encoder_2", clear_attr=False)
                sub_guard.record_planner_decision(
                    stage="stage_2a_text_encode",
                    padded_shape=(2, self.prompt_max_length),
                    input_dtype=prompt_dtype,
                    planner_free_bytes=int(self.policy.vram_budget_mib * 1024 * 1024),
                    extra_reserved_bytes=0,
                    working_bytes=0,
                    slice_bytes=0,
                    groups_requested=1,
                    groups_selected=1,
                    head_frames=eff_frames,
                    cache_offload=True,
                    cache_compiled=False,
                    actual_call_lengths=(len(prompt), len(neg_prompt)),
                )
                encode_fn = getattr(pipe, "encode_prompt", None)
                if (not prompt_cache_hit) and callable(encode_fn):
                    enc_kwargs: dict[str, Any] = {}
                    if _supports_kwarg(encode_fn, "max_sequence_length"):
                        enc_kwargs["max_sequence_length"] = self.prompt_max_length
                    elif _supports_kwarg(encode_fn, "max_length"):
                        enc_kwargs["max_length"] = self.prompt_max_length
                    if _supports_kwarg(encode_fn, "padding"):
                        enc_kwargs["padding"] = "max_length"
                    if _supports_kwarg(encode_fn, "device"):
                        enc_kwargs["device"] = "cpu"
                    if _supports_kwarg(encode_fn, "negative_prompt"):
                        enc_kwargs["prompt"] = prompt
                        enc_kwargs["negative_prompt"] = neg_prompt
                    else:
                        enc_kwargs["prompt"] = [prompt, neg_prompt]
                        encoded_state["prompt_pair_batched"] = True
                    enc_out = encode_fn(**enc_kwargs)
                    if isinstance(enc_out, Mapping):
                        pos_e = enc_out.get("prompt_embeds")
                        attn_m = enc_out.get("attention_mask")
                        pos_e = _zero_padded_tokens(pos_e, attn_m)
                        encoded_state["prompt_embeds"] = pos_e
                        encoded_state["negative_prompt_embeds"] = enc_out.get("negative_prompt_embeds")
                    elif isinstance(enc_out, tuple) and len(enc_out) >= 2:
                        first_e, second_e = enc_out[0], enc_out[1]
                        if len(enc_out) >= 3:
                            first_e = _zero_padded_tokens(first_e, enc_out[2])
                        encoded_state["prompt_embeds"] = first_e
                        encoded_state["negative_prompt_embeds"] = second_e
                    else:
                        encoded_state["prompt_embeds"] = enc_out
                    if prompt_cache_file is not None and encoded_state["prompt_embeds"] is not None:
                        save_torch = torch_mod if torch_mod is not None else sys.modules.get("torch")
                        if save_torch is None and _module_available("torch"):
                            import torch as _save_torch  # type: ignore[import-not-found]

                            save_torch = _save_torch
                        _save_prompt_pair_cache_atomic(
                            prompt_cache_file,
                            encoded_state["prompt_embeds"],
                            encoded_state["negative_prompt_embeds"],
                            save_torch,
                        )

            # Sub-stage (b): Keep VAE parked on CPU, register block-level group offload (NEVER pipe.to("cuda")),
            # and run DiT denoise wired to FixedScheduleStepCache.
            layer_plan = plans["layer_stream_plan"]

            def _unload_dit() -> None:
                step_cache.release_tensors()
                encoded_state["prompt_embeds"] = None
                encoded_state["negative_prompt_embeds"] = None
                group_offloaded = denoise_state.get("group_offload_kwargs") is not None
                remove_hook = None
                if group_offloaded and _module_available("accelerate"):
                    try:
                        from accelerate.hooks import remove_hook_from_module  # type: ignore[import-not-found]

                        remove_hook = remove_hook_from_module
                    except Exception:
                        remove_hook = None
                for attr_name in ("transformer", "model"):
                    mod = getattr(pipe, attr_name, None)
                    if mod is None:
                        continue
                    hooks_removed = False
                    if callable(remove_hook):
                        try:
                            remove_hook(mod, recurse=True)
                            hooks_removed = True
                        except Exception:
                            hooks_removed = False
                    if (not group_offloaded) or hooks_removed:
                        to_fn = getattr(mod, "to", None)
                        if callable(to_fn):
                            try:
                                to_fn("cpu")
                            except Exception:
                                pass
                    try:
                        setattr(pipe, attr_name, None)
                    except Exception:
                        pass

            with sub_guard.stage(
                "stage_2b_dit_denoise",
                f"{family}_dit",
                unload_fn=_unload_dit,
            ):
                sub_guard.note_op("dit_denoise")
                # Park VAE on CPU throughout denoising to reserve 8 GB VRAM for DiT blocks.
                if _offload_module(pipe, "vae", clear_attr=False):
                    denoise_state["vae_parked_on_cpu"] = True
                sub_guard.record_planner_decision(
                    stage="stage_2b_dit_denoise",
                    padded_shape=(1, eff_frames, eff_h, eff_w),
                    input_dtype="bfloat16",
                    planner_free_bytes=int(self.policy.vram_budget_mib * 1024 * 1024),
                    extra_reserved_bytes=int(layer_plan["activation_reserve_mib"] * 1024 * 1024),
                    working_bytes=int(layer_plan["peak_vram_est_mib"] * 1024 * 1024),
                    slice_bytes=int(layer_plan["block_bytes_mib"] * 1024 * 1024),
                    groups_requested=int(layer_plan["total_blocks"]),
                    groups_selected=int(layer_plan["resident_blocks"]),
                    head_frames=eff_frames,
                    cache_offload=eff_use_stream or self.low_cpu_mem_usage,
                    cache_compiled=False,
                    actual_call_lengths=(eff_steps,),
                )
                model_obj = getattr(pipe, "transformer", None) or getattr(pipe, "model", None)
                group_offload_fn = getattr(model_obj, "enable_group_offload", None) if model_obj is not None else None
                if callable(group_offload_fn):
                    go_kwargs: dict[str, Any] = {
                        "onload_device": "cuda",
                        "offload_device": "cpu",
                        "offload_type": "block_level",
                        "num_blocks_per_group": self.num_blocks_per_group,
                        "use_stream": eff_use_stream,
                        "low_cpu_mem_usage": self.low_cpu_mem_usage,
                        "record_stream": self.record_stream,
                    }
                    group_offload_fn(**go_kwargs)
                    denoise_state["group_offload_kwargs"] = go_kwargs
                elif eff_use_stream and hasattr(pipe, "enable_sequential_cpu_offload"):
                    pipe.enable_sequential_cpu_offload()
                elif hasattr(pipe, "enable_model_cpu_offload"):
                    pipe.enable_model_cpu_offload()

                denoise_step_fn = getattr(pipe, "denoise_step", None)
                if callable(denoise_step_fn):
                    latents: Any = getattr(pipe, "initial_latents", None)
                    for s_idx in range(eff_steps):
                        latents = step_cache.step(
                            s_idx,
                            lambda h, _s=s_idx: denoise_step_fn(
                                _s,
                                h,
                                prompt_embeds=encoded_state["prompt_embeds"],
                                negative_prompt_embeds=encoded_state["negative_prompt_embeds"],
                            ),
                            latents,
                            branch="cond",
                        )
                    denoise_state["latents"] = latents
                else:
                    orig_transformer = getattr(pipe, "transformer", None)
                    orig_pipe_cls = type(pipe)
                    orig_exec_device = None
                    pipe_cls_swapped = False
                    proxy_installed = False
                    if orig_transformer is not None:
                        try:
                            orig_exec_device = getattr(pipe, "_execution_device", None)
                        except Exception:
                            orig_exec_device = None
                        proxy = _StepCacheTransformerProxy(orig_transformer, step_cache)
                        setattr(pipe, "transformer", proxy)
                        proxy_installed = True
                        if orig_exec_device is not None and isinstance(
                            getattr(orig_pipe_cls, "_execution_device", None), property
                        ):
                            _pinned_dev = orig_exec_device

                            class _PinnedExecDevicePipe(orig_pipe_cls):  # type: ignore[misc,valid-type]
                                @property
                                def _execution_device(self) -> Any:
                                    return _pinned_dev

                            _PinnedExecDevicePipe.__name__ = orig_pipe_cls.__name__
                            _PinnedExecDevicePipe.__qualname__ = orig_pipe_cls.__qualname__
                            pipe.__class__ = _PinnedExecDevicePipe
                            pipe_cls_swapped = True
                    vae_encode_patched: Any = None
                    try:
                        call_kwargs: dict[str, Any] = {
                            "num_inference_steps": eff_steps,
                            "num_frames": eff_frames,
                            "width": eff_w,
                            "height": eff_h,
                        }
                        if init_img_path is not None:
                            from PIL import Image  # type: ignore[import-not-found]

                            with Image.open(init_img_path) as _init_im:
                                call_kwargs["image"] = _init_im.convert("RGB")
                            # I2V `prepare_latents` VAE-encodes the init image while the VAE is parked on
                            # CPU for denoise; borrow the input's device for that one encode, then re-park.
                            _vae_enc = getattr(pipe, "vae", None)
                            _orig_enc = getattr(_vae_enc, "encode", None) if _vae_enc is not None else None
                            if callable(_orig_enc) and callable(getattr(_vae_enc, "to", None)):

                                def _encode_on_input_device(x: Any, *e_args: Any, **e_kwargs: Any) -> Any:
                                    tgt = getattr(x, "device", None)
                                    moved = False
                                    if tgt is not None and str(tgt) != "cpu":
                                        _vae_enc.to(tgt)
                                        moved = True
                                    try:
                                        return _orig_enc(x, *e_args, **e_kwargs)
                                    finally:
                                        if moved:
                                            _vae_enc.to("cpu")
                                            _lazy_cuda_empty_cache()

                                try:
                                    setattr(_vae_enc, "encode", _encode_on_input_device)
                                    vae_encode_patched = _vae_enc
                                except Exception:
                                    vae_encode_patched = None
                        if encoded_state["prompt_embeds"] is not None and _supports_kwarg(pipe, "prompt_embeds"):
                            call_kwargs["prompt_embeds"] = encoded_state["prompt_embeds"]
                            if encoded_state["negative_prompt_embeds"] is not None and _supports_kwarg(pipe, "negative_prompt_embeds"):
                                call_kwargs["negative_prompt_embeds"] = encoded_state["negative_prompt_embeds"]
                        else:
                            call_kwargs["prompt"] = prompt
                            if _supports_kwarg(pipe, "negative_prompt"):
                                call_kwargs["negative_prompt"] = neg_prompt
                        if _supports_kwarg(pipe, "output_type"):
                            call_kwargs["output_type"] = "latent"
                        pipe_out = pipe(**call_kwargs)
                        frames_maybe = getattr(pipe_out, "frames", None)
                        if hasattr(pipe_out, "latents"):
                            denoise_state["latents"] = pipe_out.latents
                        elif frames_maybe is not None:
                            if call_kwargs.get("output_type") == "latent":
                                denoise_state["latents"] = frames_maybe
                            else:
                                denoise_state["frames"] = frames_maybe[0] if (isinstance(frames_maybe, list) and frames_maybe and isinstance(frames_maybe[0], list)) else frames_maybe
                        else:
                            denoise_state["latents"] = pipe_out
                    finally:
                        if vae_encode_patched is not None:
                            try:
                                if "encode" in getattr(vae_encode_patched, "__dict__", {}):
                                    del vae_encode_patched.__dict__["encode"]
                            except Exception:
                                pass
                        if pipe_cls_swapped:
                            pipe.__class__ = orig_pipe_cls
                        if proxy_installed:
                            setattr(pipe, "transformer", orig_transformer)

            # Sub-stage (c): Move VAE to CUDA ONLY here with explicit spatial tiling under inference_mode.
            def _unload_vae() -> None:
                denoise_state["latents"] = None
                _offload_module(pipe, "vae", clear_attr=False)

            with sub_guard.stage("stage_2c_vae_decode", f"{family}_vae", unload_fn=_unload_vae):
                sub_guard.note_op("vae_decode")
                vae = getattr(pipe, "vae", None)
                if vae is not None:
                    if hasattr(vae, "enable_tiling"):
                        tile_fn = vae.enable_tiling
                        if all(_supports_kwarg(tile_fn, k) for k in _VAE_TILING_DEFAULTS):
                            tile_fn(**_VAE_TILING_DEFAULTS)
                            decode_state["tiling_kwargs"] = dict(_VAE_TILING_DEFAULTS)
                        else:
                            tile_fn()
                            decode_state["tiling_kwargs"] = {}
                        decode_state["tiling_enabled"] = True
                    vae_to = getattr(vae, "to", None)
                    if callable(vae_to) and (cuda_ok or torch_mod is None):
                        vae_to("cuda")
                        decode_state["vae_moved_to_cuda"] = True
                sub_guard.record_planner_decision(
                    stage="stage_2c_vae_decode",
                    padded_shape=(1, eff_frames, eff_h, eff_w),
                    input_dtype="float32",
                    planner_free_bytes=int(self.policy.vram_budget_mib * 1024 * 1024),
                    extra_reserved_bytes=0,
                    working_bytes=int(eff_w * eff_h * 4 * max(1, min(eff_frames, 8))),
                    slice_bytes=int(320 * 256 * 4),
                    groups_requested=1,
                    groups_selected=1,
                    head_frames=eff_frames,
                    cache_offload=False,
                    cache_compiled=False,
                    actual_call_lengths=(eff_frames,),
                )
                if denoise_state["latents"] is not None and vae is not None and callable(getattr(vae, "decode", None)):
                    eff_torch = torch_mod if torch_mod is not None else sys.modules.get("torch")
                    infer_ctx_fn = getattr(eff_torch, "inference_mode", None) if eff_torch is not None else None
                    infer_ctx = infer_ctx_fn() if callable(infer_ctx_fn) else nullcontext()
                    latents_dec = denoise_state["latents"]
                    raw_video: Any = None
                    with infer_ctx:
                        v_cfg = getattr(vae, "config", None)
                        if (
                            torch_mod is not None
                            and v_cfg is not None
                            and getattr(v_cfg, "latents_mean", None) is not None
                            and getattr(v_cfg, "latents_std", None) is not None
                            and hasattr(latents_dec, "to")
                        ):
                            vae_dtype = getattr(vae, "dtype", getattr(latents_dec, "dtype", None))
                            if vae_dtype is not None:
                                latents_dec = latents_dec.to(vae_dtype)
                            z_dim = int(getattr(v_cfg, "z_dim", _WAN22_TI2V_5B_LATENT_CHANNELS))
                            l_mean = torch_mod.tensor(v_cfg.latents_mean).view(1, z_dim, 1, 1, 1).to(
                                latents_dec.device, latents_dec.dtype
                            )
                            l_std = (1.0 / torch_mod.tensor(v_cfg.latents_std)).view(1, z_dim, 1, 1, 1).to(
                                latents_dec.device, latents_dec.dtype
                            )
                            latents_dec = latents_dec / l_std + l_mean
                        if _supports_kwarg(vae.decode, "return_dict"):
                            dec_out = vae.decode(latents_dec, return_dict=False)
                            raw_video = dec_out[0] if isinstance(dec_out, tuple) else getattr(dec_out, "sample", dec_out)
                        else:
                            dec_out = vae.decode(latents_dec)
                            raw_video = getattr(dec_out, "sample", dec_out)
                        latents_dec = None
                        vp = getattr(pipe, "video_processor", None)
                        post_fn = getattr(vp, "postprocess_video", None) if vp is not None else None
                        if callable(post_fn):
                            processed = post_fn(raw_video, output_type="np")
                            decode_state["frames"] = _unwrap_video_frames(processed)
                        else:
                            decode_state["frames"] = _unwrap_video_frames(raw_video)
                    raw_video = None
                    decode_state["decode_mode"] = "tiled_vae_decode"
                elif denoise_state["frames"] is not None:
                    decode_state["frames"] = denoise_state["frames"]
                    decode_state["decode_mode"] = "pipeline_integrated"
                else:
                    decode_state["frames"] = None
                    decode_state["decode_mode"] = "no_frames_emitted"
        finally:
            if pipe is not None:
                del pipe
            gc.collect()
            _lazy_cuda_empty_cache()

        sub_telemetry = [r.to_dict() for r in sub_guard.records]
        planner_decisions = [d.to_dict() for d in sub_guard.planner_decisions]
        step_tel = step_cache.telemetry()
        decode_peak_mib = next(
            (r["vram_peak_mib"] for r in sub_telemetry if r["stage_name"] == "stage_2c_vae_decode"),
            None,
        )
        handoff_rss_mib = next(
            (r["host_rss_after_unload_mib"] for r in sub_telemetry if r["stage_name"] == "stage_2a_text_encode"),
            None,
        )

        def _max_metric(field: str) -> float | None:
            vals = [float(r[field]) for r in sub_telemetry if r.get(field) is not None]
            return round(max(vals), 2) if vals else None

        artifacts: dict[str, Any] = {
            **base_artifacts,
            "mode": mode,
            "init_image_path": init_image_str,
            "prompt_cache_hit": bool(prompt_cache_hit),
            "prompt_cache_path": prompt_cache_path_str,
            "sub_stages": sub_telemetry,
            "planner_decisions": planner_decisions,
            "step_cache_telemetry": step_tel,
            "text_encoder_unloaded": bool(encoded_state["text_encoder_unloaded"]),
            "prompt_pair_cache_key": str(encoded_state["prompt_pair_cache_key"]),
            "prompt_pair_batched": bool(encoded_state["prompt_pair_batched"]),
            "prompt_max_length": int(encoded_state["prompt_max_length"]),
            "text_encode_handoff_rss_mib": handoff_rss_mib,
            "channel_contract": denoise_state["channel_contract"],
            "group_offload_kwargs": denoise_state["group_offload_kwargs"],
            "vae_parked_on_cpu_during_denoise": bool(denoise_state["vae_parked_on_cpu"]),
            "vae_moved_to_cuda_for_decode": bool(decode_state["vae_moved_to_cuda"]),
            "vae_tiling_enabled": bool(decode_state["tiling_enabled"]),
            "vae_tiling_kwargs": dict(decode_state["tiling_kwargs"]),
            "decode_mode": str(decode_state["decode_mode"]),
        }
        metrics: dict[str, Any] = {
            "block_count": len(blocks),
            "mode": mode,
            "init_image_path": init_image_str,
            "prompt_cache_hit": bool(prompt_cache_hit),
            "prompt_cache_path": prompt_cache_path_str,
            "use_stream": eff_use_stream,
            "low_cpu_mem_usage": self.low_cpu_mem_usage,
            "record_stream": self.record_stream,
            "enable_ltx2": self.enable_ltx2,
            "local_files_only": True,
            "zero_http_daemons": True,
            "vae_decode_peak_mib": decode_peak_mib,
            "device_used_peak_mib": _max_metric("device_used_peak_mib"),
            "torch_allocated_peak_mib": _max_metric("torch_allocated_peak_mib"),
            "torch_reserved_peak_mib": _max_metric("torch_reserved_peak_mib"),
            "host_rss_peak_mib": _max_metric("host_rss_peak_mib"),
            "host_private_bytes_mib": _max_metric("host_private_bytes_mib"),
            "guard_counter_sources": {
                r["stage_name"]: r.get("guard_counter_source", "cpu_fallback")
                for r in sub_telemetry
            },
            "text_encode_handoff_rss_mib": handoff_rss_mib,
            "step_cache_total_calls": int(step_tel["total_calls"]),
            "step_cache_events": step_tel["cache_events"],
            "pixels_rendered": 0,
            "frames_written": 0,
        }

        frames_out = decode_state["frames"]
        if frames_out is None:
            return StageExecutionReport(
                stage_id="stage_2_av_diffusion",
                status="blocked_dependency",
                backend_id="native_diffusers_av",
                artifacts=artifacts,
                metrics=metrics,
                error="no_video_frames_decoded",
            )

        out_strip = out_root / "stage2_av_strip.png"
        export_format = "mp4"
        try:
            if self._video_writer_fn is not None:
                n_written = int(self._video_writer_fn(frames_out, out_mp4, fps=eff_fps))
            else:
                from koma_h3.runtime.native_executors import resolve_ffmpeg_executable

                if resolve_ffmpeg_executable() is not None:
                    n_written = _write_video_frames_mp4(frames_out, out_mp4, fps=eff_fps)
                else:
                    export_format = "png_strip"
                    n_written = _write_video_frames_png_strip(frames_out, out_strip)
        except Exception as exc:
            return StageExecutionReport(
                stage_id="stage_2_av_diffusion",
                status="blocked_dependency",
                backend_id="native_diffusers_av",
                artifacts=artifacts,
                metrics=metrics,
                error=f"video_encode_unavailable: {type(exc).__name__}: {exc}",
            )

        out_file = out_mp4 if export_format == "mp4" else out_strip
        if n_written <= 0 or not out_file.is_file():
            return StageExecutionReport(
                stage_id="stage_2_av_diffusion",
                status="blocked_dependency",
                backend_id="native_diffusers_av",
                artifacts=artifacts,
                metrics=metrics,
                error="no_video_frames_written",
            )

        artifacts["export_format"] = export_format
        if export_format == "mp4":
            artifacts["output_mp4"] = str(out_mp4)
        else:
            artifacts["output_png_strip"] = str(out_strip)
        metrics["frames_written"] = n_written
        metrics["pixels_rendered"] = int(eff_w * eff_h * n_written)
        json.dumps({"artifacts": artifacts, "metrics": metrics}, ensure_ascii=False, allow_nan=False)
        return StageExecutionReport(
            stage_id="stage_2_av_diffusion",
            status="executed_in_process",
            backend_id="native_diffusers_av",
            artifacts=artifacts,
            metrics=metrics,
            error="",
        )


from koma_h3.runtime.h3_graph import (
    LatentUpscaleRefineSpec,
    plan_latent_upscale_refine_schedule,
    plan_reference_token_pruning,
)
from koma_h3.wish_brain.shot_director import validate_multishot_i2v_anchor_policy


def _bilinear_resize_np_spatial(arr: Any, new_h: int, new_w: int, *, mode: str = "bilinear") -> Any:
    import numpy as np

    h, w = int(arr.shape[-2]), int(arr.shape[-1])
    if h == new_h and w == new_w:
        return arr.copy()
    if mode == "nearest":
        ys = np.clip(np.round(np.linspace(0.0, max(0, h - 1), new_h)).astype(np.int64), 0, max(0, h - 1))
        xs = np.clip(np.round(np.linspace(0.0, max(0, w - 1), new_w)).astype(np.int64), 0, max(0, w - 1))
        return arr[..., ys[:, None], xs[None, :]]
    ys = np.linspace(0.0, max(0, h - 1), new_h, dtype=np.float64)
    xs = np.linspace(0.0, max(0, w - 1), new_w, dtype=np.float64)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, max(0, h - 1))
    x1 = np.minimum(x0 + 1, max(0, w - 1))
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    c00 = arr[..., y0[:, None], x0[None, :]]
    c01 = arr[..., y0[:, None], x1[None, :]]
    c10 = arr[..., y1[:, None], x0[None, :]]
    c11 = arr[..., y1[:, None], x1[None, :]]
    out = (
        c00 * (1.0 - wy) * (1.0 - wx)
        + c01 * (1.0 - wy) * wx
        + c10 * wy * (1.0 - wx)
        + c11 * wy * wx
    )
    return out.astype(arr.dtype, copy=False)


def upsample_video_latent_numpy_or_torch(
    latents: Any,
    *,
    scale_factor: float = 1.5,
    target_hw: tuple[int, int] | None = None,
    mode: str = "bilinear",
) -> Any:
    """Spatially upsample 4D `[C, T, H, W]` or 5D `[B, C, T, H, W]` video latents without VAE decode."""
    if mode not in ("bilinear", "nearest"):
        raise ValueError(f"Unsupported latent upsample mode {mode!r}; expected 'bilinear' or 'nearest'")
    sf = float(scale_factor)
    if not (math.isfinite(sf) and sf > 0.0):
        raise ValueError(f"scale_factor must be finite and > 0, got {scale_factor!r}")
    shape = tuple(getattr(latents, "shape", ()))
    if len(shape) not in (4, 5):
        raise ValueError(f"latents must be 4D [C,T,H,W] or 5D [B,C,T,H,W], got shape {shape}")
    h_in, w_in = int(shape[-2]), int(shape[-1])
    if target_hw is not None:
        new_h, new_w = int(target_hw[0]), int(target_hw[1])
    else:
        new_h = max(1, int(round(h_in * sf)))
        new_w = max(1, int(round(w_in * sf)))
    if new_h < 1 or new_w < 1:
        raise ValueError(f"target latent size must be positive, got {(new_h, new_w)}")

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(latents, torch_mod.Tensor):
        f_mod = torch_mod.nn.functional
        is_4d = latents.ndim == 4
        x5 = latents.unsqueeze(0) if is_4d else latents
        b, c, t_len, _, _ = x5.shape
        x4 = x5.permute(0, 2, 1, 3, 4).reshape(b * t_len, c, h_in, w_in)
        kw = {"size": (new_h, new_w), "mode": mode}
        if mode == "bilinear":
            kw["align_corners"] = False
        y4 = f_mod.interpolate(x4, **kw)
        y5 = y4.reshape(b, t_len, c, new_h, new_w).permute(0, 2, 1, 3, 4)
        return y5.squeeze(0) if is_4d else y5

    import numpy as np

    arr = np.asarray(latents)
    if not np.all(np.isfinite(arr)):
        raise ValueError("latents contains non-finite values")
    return _bilinear_resize_np_spatial(arr, new_h, new_w, mode=mode)


__all__ = [
    "LatentUpscaleRefineSpec",
    "NativeDiffusersAVExecutor",
    "_StepCacheTransformerProxy",
    "compute_prompt_pair_cache_key",
    "plan_latent_upscale_refine_schedule",
    "plan_reference_token_pruning",
    "upsample_video_latent_numpy_or_torch",
    "validate_multishot_i2v_anchor_policy",
    "verify_wan22_ti2v_5b_channel_contract",
]
