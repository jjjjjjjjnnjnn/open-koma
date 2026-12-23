# SPDX-License-Identifier: Apache-2.0
"""Typed runtime-checkable Protocol boundaries replacing loose `Any` contracts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from koma_h3.contracts_types.defect_types import StageExecutionReport


@runtime_checkable
class AnchorRecordProtocol(Protocol):
    """Typed immutable character/world anchor contract."""

    @property
    def anchor_id(self) -> str: ...

    @property
    def kind(self) -> str: ...

    @property
    def immutable_traits(self) -> Mapping[str, Any]: ...


@runtime_checkable
class WorldSnapshotProtocol(Protocol):
    """Typed mutable point-in-time world-state snapshot contract."""

    @property
    def block_id(self) -> str: ...

    @property
    def active_location(self) -> str: ...

    @property
    def lighting_state(self) -> str: ...

    @property
    def active_props(self) -> Sequence[str]: ...

    def to_dict(self) -> dict[str, Any]: ...


@runtime_checkable
class StoryWriterProtocol(Protocol):
    """Typed freeform creative writer interface decoupled from rigid JSON/tool schemas."""

    @property
    def writer_kind(self) -> str: ...

    def draft_creative_treatment(
        self,
        wish_text: str,
        *,
        archetype_hint: str = "",
        reflection_notes: str = "",
    ) -> str: ...

    def rewrite_with_editorial_notes(
        self,
        draft_text: str,
        editorial_notes: str,
    ) -> str: ...


@runtime_checkable
class SeedPrunerProtocol(Protocol):
    """Typed early-stopping interface for candidate seed pruning."""

    def decide_step(self, score: float, step_k: int, max_k: int) -> str: ...


@runtime_checkable
class ClipCriticProtocol(Protocol):
    """Typed per-block critic gate evaluator."""

    def evaluate(
        self,
        block_id: str,
        metrics: Mapping[str, Any],
        *,
        border_luma_ceiling: float = 215.0,
    ) -> tuple[bool, list[str]]: ...


@runtime_checkable
class RepairRouterProtocol(Protocol):
    """Typed deterministic defect-to-repair action router."""

    def route(self, defect_code: str, *, block_id: str | None = None) -> str: ...


@runtime_checkable
class BackendCompilerProtocol(Protocol):
    """Typed ComfyUI workflow graph compiler."""

    def build_workflow(
        self,
        manifest: dict[str, Any] | None,
        prompt: str,
        **kwargs: Any,
    ) -> dict[str, dict[str, Any]]: ...


@runtime_checkable
class WorldMemoryProtocol(Protocol):
    """Typed interface uniting immutable cast anchors and mutable per-block world state."""

    def resolve_anchors(
        self,
        cast_ids: Sequence[str],
        *,
        include_worlds: bool = True,
    ) -> Sequence[AnchorRecordProtocol]: ...

    def advance_block(
        self,
        block_id: str,
        transitions: Mapping[str, Any] | None = None,
        reason: str = "",
    ) -> WorldSnapshotProtocol: ...

    def validate_continuity(self) -> dict[str, Any]: ...


@runtime_checkable
class KeyframeExecutorProtocol(Protocol):
    """Atomic Stage 1 keyframe executor interface."""

    def execute_keyframe(
        self,
        ir: Any,
        *,
        out_dir: Path | None = None,
        dry_run: bool = True,
    ) -> StageExecutionReport: ...


@runtime_checkable
class AVDiffusionExecutorProtocol(Protocol):
    """Atomic Stage 2 AV diffusion executor interface."""

    def execute_diffusion(
        self,
        ir: Any,
        *,
        keyframe_report: StageExecutionReport | None = None,
        out_dir: Path | None = None,
        dry_run: bool = True,
    ) -> StageExecutionReport: ...


@runtime_checkable
class VoiceSynthesisExecutorProtocol(Protocol):
    """Atomic Stage 3 voice synthesis & stem mastering executor interface."""

    def execute_voice(
        self,
        ir: Any,
        *,
        out_dir: Path | None = None,
        dry_run: bool = True,
    ) -> StageExecutionReport: ...


@runtime_checkable
class VideoFinishExecutorProtocol(Protocol):
    """Atomic Stage 3 cadence & 4K upscale finish executor interface."""

    def execute_finish(
        self,
        ir: Any,
        *,
        input_video: Path | None = None,
        voice_report: StageExecutionReport | None = None,
        out_dir: Path | None = None,
        dry_run: bool = True,
    ) -> StageExecutionReport: ...
