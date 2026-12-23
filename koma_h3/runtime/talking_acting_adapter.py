"""Backward-compatible facade over `koma_h3.runtime.talking` + opt-in H3 adapter.

Refactored in v2.0 Phase 0 into:
- `koma_h3.runtime.talking.ditto_cuda_backend` (Apache-2.0, fail-fast CUDA)
- `koma_h3.runtime.talking.infinitetalk_adapter` (Apache-2.0, 2-speaker mask)
- `koma_h3.runtime.talking.kuchipaku_draft` (Apache-2.0, CPU draft fallback)

`MiniMaxH3Ref2VAAdapter` is the default when `apache_only=False` and available
(MiniMax-H3 Community License excludes EU, UK, KR, US); `apache_only=True`
strictly enforces Apache-2.0 Ditto/InfiniteTalk/Kuchipaku adapters.
Zero top-level heavy imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

from koma_h3.runtime.h3 import MINIMAX_H3_EXCLUDED_TERRITORIES, MINIMAX_H3_LICENSE_DISCLAIMER, MINIMAX_H3_LICENSE_ID
from koma_h3.runtime.talking import (
    APACHE_2_LICENSE_ID,
    DITTO_CORE_CONFIG_FILES,
    DITTO_CORE_ONNX_FILES,
    FORBIDDEN_DITTO_MODEL_SUBSTRINGS,
    INFINITETALK_NODE,
    DittoPyTorchCudaContract,
    DittoTalkingHeadAdapter,
    InfiniteTalkTalkingActingAdapter,
    KuchipakuFallbackAdapter,
    TalkingActingBackendProtocol,
    TalkingActingRequest,
    TalkingActingResult,
    build_infinitetalk_workflow,
    discover_local_ditto_models,
    quantize_talking_frames_on_twos,
    require_cuda_onnx_providers,
    validate_ditto_model_path,
)
from koma_h3.runtime.talking.ditto_cuda_backend import _validate_extra_loras

_H3_ALIASES = frozenset({"minimax_h3", "minimax_h3_ref2va", "h3", "h3_ref2va", "ref2va"})
_DITTO_ALIASES = frozenset({"ditto", "ditto_talkinghead", "ditto_talking_head"})
_INFINITETALK_ALIASES = frozenset({"infinitetalk", "wan_infinitetalk", "wan_infinitetalk_to_video"})
_KUCHIPAKU_ALIASES = frozenset({"kuchipaku", "kuchipaku_fallback", "anime_kuchipaku"})


class MiniMaxH3Ref2VAAdapter:
    """Opt-in wrapper over `h3` Ref2VA workflow builders (`fast_disk=False`)."""

    def __init__(
        self,
        *,
        manifest: Mapping[str, Any] | None = None,
        extra_loras: Sequence[tuple[str, float]] = (),
        fast_disk: bool = False,
        port: int = 8188,
    ) -> None:
        self._manifest = dict(manifest) if manifest is not None else None
        self._extra_loras = _validate_extra_loras(extra_loras)
        self._fast_disk = bool(fast_disk)
        self._port = int(port)

    @property
    def backend_id(self) -> str:
        return "minimax_h3_ref2va"

    @property
    def license_id(self) -> str:
        return MINIMAX_H3_LICENSE_ID

    @property
    def is_apache_only_compatible(self) -> bool:
        return False

    @property
    def fast_disk(self) -> bool:
        return self._fast_disk

    @property
    def extra_loras(self) -> tuple[tuple[str, float], ...]:
        return self._extra_loras

    def build_workflow(
        self,
        request: TalkingActingRequest,
        *,
        manifest: Mapping[str, Any] | None = None,
        extra_loras: Sequence[tuple[str, float]] | None = None,
        filename_prefix: str = "koma_h3/talking_ref2va",
    ) -> dict[str, dict[str, Any]]:
        from koma_h3.runtime.h3 import (
            build_ref2va_with_frame0_guide_workflow,
            build_ref2va_workflow,
            validate_workflow_json,
        )

        eff_manifest = dict(manifest) if manifest is not None else self._manifest
        if eff_manifest is None:
            raise ValueError("MiniMaxH3Ref2VAAdapter requires a model manifest dict to build workflows")
        merged_loras = _validate_extra_loras(extra_loras) if extra_loras is not None else (request.extra_loras or self._extra_loras)
        ref_imgs = list(request.ref_images) or ([request.source_image] if request.source_image else [])
        ref_auds = list(request.ref_audios) or ([request.driving_audio] if request.driving_audio else [])
        if request.frame0_image:
            wf = build_ref2va_with_frame0_guide_workflow(
                eff_manifest, request.prompt, frame0_image=request.frame0_image,
                width=request.width, height=request.height, length=request.length,
                steps=request.steps, seed=request.seed, ref_images=ref_imgs or None,
                ref_audios=ref_auds or None, filename_prefix=filename_prefix, extra_loras=merged_loras,
            )
        else:
            wf = build_ref2va_workflow(
                eff_manifest, request.prompt, width=request.width, height=request.height,
                length=request.length, steps=request.steps, seed=request.seed,
                ref_images=ref_imgs or None, ref_audios=ref_auds or None,
                filename_prefix=filename_prefix, extra_loras=merged_loras,
            )
        errors = validate_workflow_json(wf)
        if errors:
            raise ValueError(f"Generated MiniMax-H3 workflow failed validation: {errors}")
        return wf

    def build_launch_args(self) -> list[str]:
        from koma_h3.runtime.memory_orchestrator import build_comfy_launch_args

        return build_comfy_launch_args(port=self._port, fast_disk=self._fast_disk)

    def run(self, request: TalkingActingRequest, *, dry_run: bool = True) -> TalkingActingResult:
        warnings = [MINIMAX_H3_LICENSE_DISCLAIMER]
        if not dry_run:
            warnings.append("Live HTTP dispatch is disabled in adapter; returning compiled plan.")
        metadata: dict[str, Any] = {
            "status": "plan_only",
            "opt_in_only": True,
            "apache_only_compatible": False,
            "excluded_territories": list(MINIMAX_H3_EXCLUDED_TERRITORIES),
            "fast_disk": self._fast_disk,
            "launch_args": self.build_launch_args(),
            "extra_loras": [[n, s] for n, s in (request.extra_loras or self._extra_loras)],
            "workflow_compiled": False,
        }
        if self._manifest is not None:
            wf = self.build_workflow(request)
            metadata.update({"workflow": wf, "workflow_node_count": len(wf), "workflow_compiled": True})
        else:
            warnings.append("No manifest supplied; skipped workflow graph compilation.")
        result = TalkingActingResult(
            backend_id=self.backend_id, license_id=self.license_id, output_path=request.out_path,
            frames=None, metadata=metadata, warnings=tuple(warnings),
        )
        json.dumps(result.to_dict(), ensure_ascii=False, allow_nan=False)
        return result


def select_talking_acting_backend(
    requested: str = "auto",
    *,
    apache_only: bool = False,
    h3_available: bool | None = None,
    ditto_available: bool | None = None,
    search_dirs: Sequence[str | Path] | None = None,
    h3_manifest: Mapping[str, Any] | None = None,
    extra_loras: Sequence[tuple[str, float]] = (),
    fast_disk: bool = False,
) -> TalkingActingBackendProtocol:
    """Deterministically select a talking/acting adapter honoring license guards."""
    req = str(requested or "auto").strip().lower().replace("-", "_")
    valid = {"auto"} | _H3_ALIASES | _DITTO_ALIASES | _INFINITETALK_ALIASES | _KUCHIPAKU_ALIASES
    if req not in valid:
        raise ValueError(f"Unknown talking/acting backend {requested!r}; expected 'auto' or one of {sorted(valid)}")

    def _ditto_ready() -> bool:
        return bool(ditto_available) if ditto_available is not None else bool(discover_local_ditto_models(search_dirs=search_dirs)["core_ready"])

    def _h3_ready() -> bool:
        return bool(h3_available) if h3_available is not None else (h3_manifest is not None)

    if req in _H3_ALIASES:
        if apache_only:
            raise ValueError("MiniMax-H3 Ref2VA requires MiniMax-H3 Community License and cannot be selected when apache_only=True")
        if _h3_ready():
            return MiniMaxH3Ref2VAAdapter(manifest=h3_manifest, extra_loras=extra_loras, fast_disk=fast_disk)
        return DittoTalkingHeadAdapter(search_dirs=search_dirs) if _ditto_ready() else KuchipakuFallbackAdapter()
    if req in _INFINITETALK_ALIASES:
        return InfiniteTalkTalkingActingAdapter()
    if req in _DITTO_ALIASES:
        return DittoTalkingHeadAdapter(search_dirs=search_dirs) if _ditto_ready() else KuchipakuFallbackAdapter()
    if req in _KUCHIPAKU_ALIASES:
        return KuchipakuFallbackAdapter()
    if (not apache_only) and _h3_ready():
        return MiniMaxH3Ref2VAAdapter(manifest=h3_manifest, extra_loras=extra_loras, fast_disk=fast_disk)
    return DittoTalkingHeadAdapter(search_dirs=search_dirs) if _ditto_ready() else KuchipakuFallbackAdapter()


__all__ = [
    "APACHE_2_LICENSE_ID",
    "DITTO_CORE_CONFIG_FILES",
    "DITTO_CORE_ONNX_FILES",
    "FORBIDDEN_DITTO_MODEL_SUBSTRINGS",
    "INFINITETALK_NODE",
    "MINIMAX_H3_EXCLUDED_TERRITORIES",
    "MINIMAX_H3_LICENSE_DISCLAIMER",
    "MINIMAX_H3_LICENSE_ID",
    "DittoPyTorchCudaContract",
    "DittoTalkingHeadAdapter",
    "InfiniteTalkTalkingActingAdapter",
    "KuchipakuFallbackAdapter",
    "MiniMaxH3Ref2VAAdapter",
    "TalkingActingBackendProtocol",
    "TalkingActingRequest",
    "TalkingActingResult",
    "build_infinitetalk_workflow",
    "discover_local_ditto_models",
    "quantize_talking_frames_on_twos",
    "require_cuda_onnx_providers",
    "select_talking_acting_backend",
    "validate_ditto_model_path",
]
