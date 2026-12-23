"""Pluggable video backend registry for open-koma (zero top-level torch import).

Decouples licensing (Apache-2.0 vs Community License), temporal frame grids
(`17k+5` vs `4n+1`), VRAM tiers, native audio support, and upscaler handoffs
across MiniMax-H3, Wan 2.1/2.2, and LTX ComfyUI workflow compilers.
"""

from __future__ import annotations

from typing import Any

from koma_h3.runtime._registry_dispatch import (
    _build_ltx_video_dispatch,
    _build_minimax_h3_dispatch,
    _build_pi_h3_dispatch,
    _build_prefix_stream_dispatch,
    _build_wan22_apache_dispatch,
)
from koma_h3.runtime._registry_types import (
    BackendRegistry,
    VALID_BACKEND_STATUSES,
    VideoBackendSpec,
    WorkflowBuilder,
    _planned_stub_response,
)
from koma_h3.runtime.code_render_spec import build_code_render_workflow
from koma_h3.runtime.h3_graph import H3_FPS
from koma_h3.runtime.ltx_graph import LTX_WEIGHT_LICENSE, ltx_runtime_metadata
from koma_h3.runtime.pi_h3_graph import pi_h3_runtime_metadata
from koma_h3.runtime.prefix_stream_graph import prefix_stream_runtime_metadata
from koma_h3.runtime.wan_graph import WAN_FPS


def _create_default_registry() -> BackendRegistry:
    reg = BackendRegistry()
    reg.register(
        VideoBackendSpec(
            backend_id="minimax_h3",
            display_name="MiniMax-H3 (Ref2VA Native AV)",
            weight_license="MiniMax-H3 Community License",
            is_apache_only=False,
            frame_rule="17k+5",
            default_fps=H3_FPS,
            min_vram_gb=8.0,
            recommended_vram_gb=16.0,
            supported_upscalers=("real_cugan", "seedvr2"),
            supports_native_audio=True,
            default_steps=8,
            auto_eligible=True,
            auto_priority=10,
        ),
        builder=_build_minimax_h3_dispatch,
    )
    reg.register(
        VideoBackendSpec(
            backend_id="pi_h3_dwd",
            display_name="pi-H3 1.5 (pi-Flow v2 + DWD Direct Pixel Head)",
            weight_license="MiniMax-H3 Community License",
            is_apache_only=False,
            frame_rule="17k+5",
            default_fps=H3_FPS,
            min_vram_gb=8.0,
            recommended_vram_gb=16.0,
            supported_upscalers=("real_cugan", "seedvr2"),
            supports_native_audio=True,
            default_steps=4,
            auto_eligible=True,
            auto_priority=20,
            runtime_metadata=pi_h3_runtime_metadata(),
        ),
        builder=_build_pi_h3_dispatch,
    )
    reg.register(
        VideoBackendSpec(
            backend_id="h3_prefix_stream",
            display_name="MiniMax-H3 PrefixStream (Masked AV Tail Continuation)",
            weight_license="MiniMax-H3 Community License",
            is_apache_only=False,
            frame_rule="17k+5",
            default_fps=H3_FPS,
            min_vram_gb=8.0,
            recommended_vram_gb=16.0,
            supported_upscalers=("real_cugan", "seedvr2"),
            supports_native_audio=True,
            default_steps=8,
            auto_eligible=True,
            auto_priority=30,
            runtime_metadata=prefix_stream_runtime_metadata(),
        ),
        builder=_build_prefix_stream_dispatch,
    )
    reg.register(
        VideoBackendSpec(
            backend_id="wan22_apache",
            display_name="Wan 2.2 (Apache-2.0, GGUF/FP8 + Voice-First ADR)",
            weight_license="Apache-2.0",
            is_apache_only=True,
            frame_rule="4n+1",
            default_fps=WAN_FPS,
            min_vram_gb=8.0,
            recommended_vram_gb=24.0,
            supported_upscalers=("real_cugan", "seedvr2"),
            supports_native_audio=False,
            default_steps=20,
            auto_eligible=True,
            auto_priority=10,
        ),
        builder=_build_wan22_apache_dispatch,
    )
    reg.register(
        VideoBackendSpec(
            backend_id="longlive_v2_apache",
            display_name="LongLive-2.0 (Apache-2.0, NVFP4 Blackwell sm_120 Autoregressive, Planned Stub)",
            weight_license="Apache-2.0",
            is_apache_only=True,
            frame_rule="4n+1",
            default_fps=WAN_FPS,
            min_vram_gb=8.0,
            recommended_vram_gb=24.0,
            supported_upscalers=("real_cugan", "seedvr2"),
            supports_native_audio=False,
            default_steps=4,
            auto_eligible=False,
            auto_priority=20,
            status="planned_stub",
            runtime_metadata={
                "status": "planned_stub",
                "quantization": "NVFP4",
                "target_sm": "sm_120",
                "gpu_arch": "Blackwell",
                "streaming_mode": "autoregressive_kv_cache",
                "notes": [
                    "Autoregressive NVFP4 KV-cache streaming builder is not yet implemented.",
                    "Prior alias redirecting longlive_v2_apache to wan22_apache 4-step was removed.",
                ],
            },
        )
    )
    reg.register(
        VideoBackendSpec(
            backend_id="ltx_video",
            display_name="LTX-Video (8n+1 Grid, T5-XXL ltxv, Explicit-Opt-In)",
            weight_license=LTX_WEIGHT_LICENSE,
            is_apache_only=False,
            frame_rule="8n+1",
            default_fps=24,
            min_vram_gb=8.0,
            recommended_vram_gb=16.0,
            supported_upscalers=(),
            supports_native_audio=False,
            default_steps=20,
            auto_eligible=False,
            auto_priority=50,
            runtime_metadata=ltx_runtime_metadata(),
        ),
        builder=_build_ltx_video_dispatch,
    )
    reg.register(
        VideoBackendSpec(
            backend_id="ltx_2_5",
            display_name="LTX-2.5 (Distilled INT8 Joint-AV, Explicit Opt-In, Planned Stub)",
            weight_license=LTX_WEIGHT_LICENSE,
            is_apache_only=False,
            frame_rule="8n+1",
            default_fps=24,
            min_vram_gb=8.0,
            recommended_vram_gb=16.0,
            supported_upscalers=(),
            supports_native_audio=True,
            default_steps=8,
            auto_eligible=False,
            auto_priority=60,
            status="planned_stub",
            runtime_metadata={
                "status": "planned_stub",
                "engine": "ltx_2_5_distilled",
                "quantization": "INT8",
                "joint_av_native": True,
                "distilled": True,
                "separate_connector_vocoder_budget": True,
                "opt_in_required": True,
                "notes": [
                    "Full bf16 weights (~66 GiB) carry LTX-2.x Community License (non-Apache-2.0) and require heavy quantization plus 64-128 GB pagefile.",
                    "No live ComfyUI workflow builder is wired yet.",
                ],
            },
        )
    )
    reg.register(
        VideoBackendSpec(
            backend_id="h3_ncnn_vulkan",
            display_name="H3-ncnn-Vulkan (C++ Vulkan 6 GB Cross-Vendor, Opt-In, Planned Stub)",
            weight_license="MiniMax-H3 Community License",
            is_apache_only=False,
            frame_rule="17k+5",
            default_fps=H3_FPS,
            min_vram_gb=6.0,
            recommended_vram_gb=8.0,
            supported_upscalers=("real_cugan",),
            supports_native_audio=True,
            default_steps=8,
            auto_eligible=False,
            auto_priority=70,
            status="planned_stub",
            runtime_metadata={
                "status": "planned_stub",
                "engine": "ncnn_vulkan_cpp",
                "wrapper_license": "Apache-2.0",
                "cross_vendor_gpu": True,
                "zero_python_runtime": True,
                "opt_in_required": True,
                "approx_disk_streaming_gb": 128,
                "observed_rtx3060_s_per_step": 40.4,
                "notes": [
                    "Requires ~128 GB disk streaming and runs ~40.4s/step on RTX 3060 (BF16 VRAM ~4,608 MiB at 1280x736 5s).",
                    "C++ wrapper is Apache-2.0; MiniMax-H3 weights remain non-Apache opt-in with territory restrictions (EU/UK/KR/US excluded).",
                ],
            },
        )
    )
    reg.register(
        VideoBackendSpec(
            backend_id="tela_cpp",
            display_name="Tela.cpp (C++ NVFP4/INT4 Low-VRAM Engine, Opt-In, Planned Stub)",
            weight_license="Model-Dependent (Opt-In)",
            is_apache_only=False,
            frame_rule="4n+1",
            default_fps=WAN_FPS,
            min_vram_gb=4.0,
            recommended_vram_gb=8.0,
            supported_upscalers=(),
            supports_native_audio=False,
            default_steps=8,
            auto_eligible=False,
            auto_priority=80,
            status="planned_stub",
            runtime_metadata={
                "status": "planned_stub",
                "engine": "tela_cpp",
                "quantization": ["NVFP4", "INT4"],
                "low_vram_tier": True,
                "zero_python_runtime": True,
                "opt_in_required": True,
                "notes": [
                    "C++ NVFP4/INT4 low-VRAM engine integration is not yet implemented.",
                    "Weight licensing depends on the loaded model checkpoint (opt-in only).",
                ],
            },
        )
    )
    reg.register(
        VideoBackendSpec(
            backend_id="code_render_spec",
            display_name="Code Render Spec (Apache-2.0, Closed-Form f(t) Isolated)",
            weight_license="Apache-2.0",
            is_apache_only=True,
            frame_rule="exact_fps",
            default_fps=H3_FPS,
            min_vram_gb=0.5,
            recommended_vram_gb=1.0,
            supported_upscalers=(),
            supports_native_audio=False,
            default_steps=1,
            auto_eligible=False,
            auto_priority=99,
            runtime_metadata={
                "render_domain": "code_render_isolated",
                "zero_gpu": True,
            },
        ),
        builder=build_code_render_workflow,
    )
    return reg


DEFAULT_BACKEND_REGISTRY = _create_default_registry()


def select_backend(
    backend: str = "auto",
    vram_gb: float = 8.0,
    apache_only: bool = False,
    *,
    registry: BackendRegistry | None = None,
) -> VideoBackendSpec:
    """Select a registered video backend honoring VRAM and license flags."""
    reg = registry if registry is not None else DEFAULT_BACKEND_REGISTRY
    return reg.select(backend=backend, vram_gb=vram_gb, apache_only=apache_only)


def build_backend_workflow(
    backend_id: str,
    manifest: dict[str, Any] | None = None,
    prompt: str = "",
    *,
    vram_gb: float = 8.0,
    apache_only: bool = False,
    upscaler: str | None = None,
    registry: BackendRegistry | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build a ComfyUI API workflow dict via the selected backend compiler."""
    reg = registry if registry is not None else DEFAULT_BACKEND_REGISTRY
    return reg.build_workflow(
        backend_id,
        manifest=manifest,
        prompt=prompt,
        vram_gb=vram_gb,
        apache_only=apache_only,
        upscaler=upscaler,
        **kwargs,
    )


__all__ = [
    "BackendRegistry",
    "DEFAULT_BACKEND_REGISTRY",
    "VALID_BACKEND_STATUSES",
    "VideoBackendSpec",
    "WorkflowBuilder",
    "_planned_stub_response",
    "build_backend_workflow",
    "select_backend",
]
