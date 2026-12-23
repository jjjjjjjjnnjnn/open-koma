"""Pluggable video backend registry for open-koma (zero top-level torch import).

Decouples licensing (Apache-2.0 vs Community License), temporal frame grids
(`17k+5` vs `4n+1`), VRAM tiers, native audio support, and upscaler handoffs
across MiniMax-H3 and Wan 2.1/2.2 ComfyUI workflow compilers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from koma_h3.contracts import TemporalGrid
from koma_h3.runtime.code_render_spec import build_code_render_workflow
from koma_h3.runtime.h3_graph import (
    H3_FPS,
    align_h3_frames,
    build_add_guide_bridge_workflow,
    build_fl2va_workflow,
    build_fun_controlnet_inpaint_workflow,
    build_ref2va_with_frame0_guide_workflow,
    build_ref2va_workflow,
)
from koma_h3.runtime.ltx_graph import (
    LTX_WEIGHT_LICENSE,
    align_ltx_frames,
    build_ltx_t2v_workflow,
    ltx_runtime_metadata,
)
from koma_h3.runtime.pi_h3_graph import build_pi_h3_workflow, pi_h3_runtime_metadata
from koma_h3.runtime.prefix_stream_graph import (
    build_prefix_stream_workflow,
    prefix_stream_runtime_metadata,
)
from koma_h3.runtime.wan_graph import WAN_FPS, align_wan_frames, build_wan_i2v_workflow

WorkflowBuilder = Callable[..., dict[str, dict[str, Any]]]


VALID_BACKEND_STATUSES: tuple[str, ...] = ("ready", "planned_stub")


@dataclass(frozen=True)
class VideoBackendSpec:
    """Declarative capability & licensing contract for a video generation backend."""

    backend_id: str
    display_name: str
    weight_license: str
    is_apache_only: bool
    frame_rule: str
    min_vram_gb: float
    recommended_vram_gb: float
    supported_upscalers: tuple[str, ...]
    supports_native_audio: bool
    default_steps: int
    default_fps: int = 24
    auto_eligible: bool = True
    auto_priority: int = 100
    status: str = "ready"
    runtime_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.backend_id).strip():
            raise ValueError("backend_id must be non-empty")
        if not str(self.frame_rule).strip():
            raise ValueError("frame_rule must be non-empty")
        if float(self.min_vram_gb) <= 0.0:
            raise ValueError("min_vram_gb must be positive")
        if float(self.recommended_vram_gb) < float(self.min_vram_gb):
            raise ValueError("recommended_vram_gb must be >= min_vram_gb")
        if int(self.default_steps) < 1:
            raise ValueError("default_steps must be >= 1")
        if int(self.default_fps) < 1:
            raise ValueError("default_fps must be >= 1")
        norm_status = str(self.status or "").strip().lower()
        if norm_status not in VALID_BACKEND_STATUSES:
            raise ValueError(f"Unsupported backend status {self.status!r}; expected {VALID_BACKEND_STATUSES}")
        object.__setattr__(self, "status", norm_status)
        object.__setattr__(self, "runtime_metadata", dict(self.runtime_metadata))

    def temporal_grid(self, fps: int | None = None) -> TemporalGrid:
        """Return this backend's native TemporalGrid contract."""
        return TemporalGrid(rule=self.frame_rule, fps=int(self.default_fps if fps is None else fps))

    def align_frames(self, n: int) -> int:
        """Snap frame count UP to this backend's native temporal grid."""
        rule = self.frame_rule.strip().lower().replace(" ", "")
        if rule == "17k+5":
            return align_h3_frames(n)
        if rule == "4n+1":
            return align_wan_frames(n)
        if rule == "8n+1":
            return align_ltx_frames(n)
        if rule == "exact_fps":
            return max(1, int(n))
        raise ValueError(f"Unsupported frame_rule {self.frame_rule!r} on backend {self.backend_id!r}")

    def to_dict(self) -> dict[str, Any]:
        """Return a strict RFC-8259 JSON-serializable summary dict."""
        return {
            "backend_id": self.backend_id,
            "display_name": self.display_name,
            "weight_license": self.weight_license,
            "is_apache_only": bool(self.is_apache_only),
            "frame_rule": self.frame_rule,
            "default_fps": int(self.default_fps),
            "min_vram_gb": float(self.min_vram_gb),
            "recommended_vram_gb": float(self.recommended_vram_gb),
            "supported_upscalers": list(self.supported_upscalers),
            "supports_native_audio": bool(self.supports_native_audio),
            "default_steps": int(self.default_steps),
            "auto_eligible": bool(self.auto_eligible),
            "auto_priority": int(self.auto_priority),
            "status": self.status,
            "runtime_metadata": dict(self.runtime_metadata),
        }


def _planned_stub_response(spec: VideoBackendSpec) -> dict[str, Any]:
    """Return honest structured metadata for unimplemented `planned_stub` backends."""
    notes = spec.runtime_metadata.get("notes") or ()
    return {
        "status": "planned_stub",
        "backend_id": spec.backend_id,
        "display_name": spec.display_name,
        "weight_license": spec.weight_license,
        "is_apache_only": bool(spec.is_apache_only),
        "frame_rule": spec.frame_rule,
        "workflow_available": False,
        "reason": (
            f"Backend {spec.backend_id!r} is registered as planned_stub; "
            "no live workflow builder is implemented."
        ),
        "notes": [str(n) for n in notes],
        "runtime_metadata": dict(spec.runtime_metadata),
    }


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
        spec = DEFAULT_BACKEND_REGISTRY.get("minimax_h3")
        up_key = str(upscaler).strip().lower()
        if up_key not in spec.supported_upscalers:
            raise ValueError(f"Unsupported upscaler {upscaler!r} for minimax_h3; expected {spec.supported_upscalers}")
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


class BackendRegistry:
    """Registry holding declarative video backend specs and workflow builders."""

    def __init__(self) -> None:
        self._specs: dict[str, VideoBackendSpec] = {}
        self._builders: dict[str, WorkflowBuilder] = {}

    def register(self, spec: VideoBackendSpec, builder: WorkflowBuilder | None = None) -> None:
        key = spec.backend_id.strip().lower()
        self._specs[key] = spec
        if builder is not None:
            self._builders[key] = builder

    def register_builder(self, backend_id: str, builder: WorkflowBuilder) -> None:
        key = str(backend_id).strip().lower()
        if key not in self._specs:
            raise KeyError(f"Cannot attach builder to unregistered backend {backend_id!r}")
        self._builders[key] = builder

    def ids(self) -> tuple[str, ...]:
        return tuple(self._specs.keys())

    def get(self, backend_id: str) -> VideoBackendSpec:
        key = str(backend_id).strip().lower()
        if key not in self._specs:
            raise KeyError(f"Unknown backend {backend_id!r}; registered: {tuple(self._specs.keys())}")
        return self._specs[key]

    def list_specs(self, *, apache_only: bool = False) -> tuple[VideoBackendSpec, ...]:
        specs = tuple(self._specs.values())
        if apache_only:
            specs = tuple(s for s in specs if s.is_apache_only)
        return specs

    def select(
        self,
        backend: str = "auto",
        vram_gb: float = 8.0,
        apache_only: bool = False,
    ) -> VideoBackendSpec:
        """Select a backend satisfying VRAM and license constraints."""
        req = str(backend or "auto").strip().lower()
        avail_vram = float(vram_gb)
        if req == "auto":
            candidates = [
                s
                for s in self._specs.values()
                if s.status == "ready"
                and s.auto_eligible
                and s.min_vram_gb <= avail_vram
                and (not apache_only or s.is_apache_only)
            ]
            if not candidates:
                raise ValueError(
                    f"No registered backend fits vram_gb={avail_vram} with apache_only={bool(apache_only)}"
                )
            # Prefer minimax_h3 when unrestricted; prefer wan22_apache when apache_only=True.
            candidates.sort(
                key=lambda s: (
                    0 if s.supports_native_audio else 1,
                    0 if s.is_apache_only else 1,
                    s.auto_priority,
                    s.min_vram_gb,
                    s.backend_id,
                )
            )
            return candidates[0]

        spec = self.get(req)
        if apache_only and not spec.is_apache_only:
            raise ValueError(
                f"Backend {spec.backend_id!r} ({spec.weight_license}) violates apache_only=True"
            )
        if avail_vram < spec.min_vram_gb:
            raise ValueError(
                f"Backend {spec.backend_id!r} requires >= {spec.min_vram_gb} GB VRAM (got {avail_vram} GB)"
            )
        return spec

    def build_workflow(
        self,
        backend_id: str,
        manifest: dict[str, Any] | None = None,
        prompt: str = "",
        *,
        vram_gb: float = 8.0,
        apache_only: bool = False,
        upscaler: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        spec = self.select(backend_id, vram_gb=vram_gb, apache_only=apache_only)
        if spec.status == "planned_stub":
            return _planned_stub_response(spec)
        key = spec.backend_id.strip().lower()
        builder = self._builders.get(key)
        if builder is None:
            raise KeyError(f"Backend {spec.backend_id!r} has no registered workflow builder")
        if upscaler is not None and str(upscaler).strip().lower() not in ("", "none"):
            up_key = str(upscaler).strip().lower()
            if up_key not in spec.supported_upscalers:
                raise ValueError(
                    f"Upscaler {upscaler!r} unsupported by {spec.backend_id!r}; expected {spec.supported_upscalers}"
                )
        return builder(
            manifest,
            prompt,
            vram_gb=vram_gb,
            upscaler=upscaler,
            **kwargs,
        )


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
    "build_backend_workflow",
    "select_backend",
]
