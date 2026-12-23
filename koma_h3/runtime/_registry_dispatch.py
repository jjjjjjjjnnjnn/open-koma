"""Workflow builder dispatchers for registered video backends (zero torch)."""

from __future__ import annotations

from typing import Any

from koma_h3.runtime.h3_graph import (
    build_add_guide_bridge_workflow,
    build_fl2va_workflow,
    build_fun_controlnet_inpaint_workflow,
    build_ref2va_with_frame0_guide_workflow,
    build_ref2va_workflow,
)
from koma_h3.runtime.ltx_graph import build_ltx_t2v_workflow
from koma_h3.runtime.pi_h3_graph import build_pi_h3_workflow
from koma_h3.runtime.prefix_stream_graph import build_prefix_stream_workflow
from koma_h3.runtime.wan_graph import build_wan_i2v_workflow


def _build_minimax_h3_dispatch(
    manifest: dict[str, Any] | None,
    prompt: str,
    *,
    vram_gb: float = 8.0,
    mode: str = "ref2va",
    upscaler: str | None = None,
    frames: int | None = None,
    **kwargs: Any,
) -> dict[str, dict[str, Any]]:
    del vram_gb
    if not isinstance(manifest, dict):
        raise ValueError("minimax_h3 backend requires a manifest dict")
    if upscaler and str(upscaler).strip().lower() not in ("", "none"):
        from koma_h3.runtime.backend_registry import DEFAULT_BACKEND_REGISTRY

        spec = DEFAULT_BACKEND_REGISTRY.get("minimax_h3")
        up_key = str(upscaler).strip().lower()
        if up_key not in spec.supported_upscalers:
            raise ValueError(
                f"Unsupported upscaler {upscaler!r} for minimax_h3; expected {spec.supported_upscalers}"
            )
    call_kw = dict(kwargs)
    if frames is not None and "length" not in call_kw:
        call_kw["length"] = int(frames)
    mode_key = str(mode or "ref2va").strip().lower()
    if mode_key == "ref2va":
        return build_ref2va_workflow(manifest, prompt, **call_kw)
    if mode_key in ("ref2va_f0", "ref2va_frame0"):
        return build_ref2va_with_frame0_guide_workflow(manifest, prompt, **call_kw)
    if mode_key in ("fl2va", "i2v", "t2va"):
        return build_fl2va_workflow(manifest, prompt, **call_kw)
    if mode_key == "bridge":
        return build_add_guide_bridge_workflow(manifest, prompt, **call_kw)
    if mode_key in ("inpaint", "fun_controlnet"):
        return build_fun_controlnet_inpaint_workflow(manifest, prompt, **call_kw)
    raise ValueError(f"Unsupported minimax_h3 mode {mode!r}")


def _build_wan22_apache_dispatch(
    manifest: dict[str, Any] | None,
    prompt: str,
    *,
    vram_gb: float = 8.0,
    mode: str = "i2v",
    upscaler: str | None = None,
    frames: int | None = None,
    ref_images: list[str] | None = None,
    ref_audios: list[str] | None = None,
    **kwargs: Any,
) -> dict[str, dict[str, Any]]:
    del mode
    call_kw = dict(kwargs)
    if frames is not None and "length" not in call_kw:
        call_kw["length"] = int(frames)
    if ref_images and not call_kw.get("start_image"):
        call_kw["start_image"] = ref_images[0]
    if ref_audios and not call_kw.get("voice_adr_audio"):
        call_kw["voice_adr_audio"] = ref_audios[0]
    if "vram_tier_gb" not in call_kw:
        call_kw["vram_tier_gb"] = float(vram_gb)
    if upscaler is not None:
        call_kw["upscaler"] = upscaler
    return build_wan_i2v_workflow(prompt, manifest=manifest, **call_kw)


def _build_pi_h3_dispatch(
    manifest: dict[str, Any] | None,
    prompt: str,
    *,
    vram_gb: float = 8.0,
    upscaler: str | None = None,
    frames: int | None = None,
    **kwargs: Any,
) -> dict[str, dict[str, Any]]:
    del vram_gb, upscaler
    call_kw = dict(kwargs)
    if frames is not None and "length" not in call_kw:
        call_kw["length"] = int(frames)
    return build_pi_h3_workflow(manifest, prompt, **call_kw)


def _build_prefix_stream_dispatch(
    manifest: dict[str, Any] | None,
    prompt: str,
    *,
    vram_gb: float = 8.0,
    upscaler: str | None = None,
    frames: int | None = None,
    **kwargs: Any,
) -> dict[str, dict[str, Any]]:
    del vram_gb, upscaler
    call_kw = dict(kwargs)
    if frames is not None and "length" not in call_kw:
        call_kw["length"] = int(frames)
    return build_prefix_stream_workflow(manifest, prompt, **call_kw)


def _build_ltx_video_dispatch(
    manifest: dict[str, Any] | None,
    prompt: str,
    *,
    vram_gb: float = 8.0,
    mode: str = "t2v",
    upscaler: str | None = None,
    frames: int | None = None,
    ref_images: list[str] | None = None,
    ref_audios: list[str] | None = None,
    **kwargs: Any,
) -> dict[str, dict[str, Any]]:
    del vram_gb, mode, upscaler, ref_images, ref_audios
    call_kw = dict(kwargs)
    if frames is not None and "requested_frames" not in call_kw:
        call_kw["requested_frames"] = int(frames)
    if "length" in call_kw and "requested_frames" not in call_kw:
        call_kw["requested_frames"] = int(call_kw.pop("length"))
    return build_ltx_t2v_workflow(prompt, manifest=manifest, **call_kw)


__all__ = [
    "_build_ltx_video_dispatch",
    "_build_minimax_h3_dispatch",
    "_build_pi_h3_dispatch",
    "_build_prefix_stream_dispatch",
    "_build_wan22_apache_dispatch",
]
