"""Declarative backend spec and registry container (zero top-level torch import)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from koma_h3.contracts import TemporalGrid
from koma_h3.runtime.h3_graph import align_h3_frames
from koma_h3.runtime.ltx_graph import align_ltx_frames
from koma_h3.runtime.wan_graph import align_wan_frames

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


__all__ = [
    "BackendRegistry",
    "VALID_BACKEND_STATUSES",
    "VideoBackendSpec",
    "WorkflowBuilder",
    "_planned_stub_response",
]
