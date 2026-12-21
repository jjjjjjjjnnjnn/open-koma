"""Atomic contracts and typed Protocol boundaries for open-koma (pure stdlib).

Zero torch imports. Zero NumPy imports. Defines immutable temporal, clock,
and directing contracts alongside runtime-checkable typing.Protocol interfaces.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Protocol, runtime_checkable

VALID_TEMPORAL_RULES: tuple[str, ...] = ("17k+5", "4n+1", "exact_fps")
VALID_CLOCK_SOURCES: tuple[str, ...] = ("voice_first", "beat_grid", "duration_budget")


def _require_finite(val: float, name: str) -> float:
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fv


def _require_pos_int_pair(pair: tuple[int, int], name: str) -> tuple[int, int]:
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise ValueError(f"{name} must be a 2-tuple of positive ints, got {pair!r}")
    w, h = pair
    if isinstance(w, bool) or isinstance(h, bool):
        raise ValueError(f"{name} entries must be ints, not bool")
    wi, hi = int(w), int(h)
    if wi <= 0 or hi <= 0:
        raise ValueError(f"{name} entries must be positive, got {(wi, hi)!r}")
    return (wi, hi)


@dataclass(frozen=True)
class TemporalGrid:
    """Backend-native frame quantization rule."""

    rule: str = "17k+5"
    fps: int = 24

    def __post_init__(self) -> None:
        norm_rule = str(self.rule or "").strip().lower().replace(" ", "")
        if norm_rule not in VALID_TEMPORAL_RULES:
            raise ValueError(
                f"Unsupported TemporalGrid.rule {self.rule!r}; expected one of {VALID_TEMPORAL_RULES}"
            )
        if isinstance(self.fps, bool) or int(self.fps) <= 0:
            raise ValueError(f"TemporalGrid.fps must be a positive int, got {self.fps!r}")
        object.__setattr__(self, "rule", norm_rule)
        object.__setattr__(self, "fps", int(self.fps))

    def align(self, frames: int) -> int:
        """Snap frame count UP onto this grid."""
        if isinstance(frames, bool):
            raise ValueError("frames must be an int, not bool")
        n = int(frames)
        if self.rule == "17k+5":
            count = max(5, n)
            rem = (count - 5) % 17
            return count if rem == 0 else count + (17 - rem)
        if self.rule == "4n+1":
            count = max(1, n)
            rem = (count - 1) % 4
            return count if rem == 0 else count + (4 - rem)
        return max(1, n)

    def frames_for_duration(self, duration_s: float) -> int:
        """Convert wall-clock seconds into an aligned integer frame count."""
        dur = _require_finite(duration_s, "duration_s")
        if dur < 0.0:
            raise ValueError(f"duration_s must be non-negative, got {dur}")
        raw = max(1, int(round(dur * float(self.fps))))
        return self.align(raw)

    def validate(self, frames: int) -> bool:
        """Return True iff `frames` is a strictly valid integer on this grid."""
        if isinstance(frames, bool) or not isinstance(frames, int):
            return False
        if self.rule == "17k+5":
            return frames >= 5 and (frames - 5) % 17 == 0
        if self.rule == "4n+1":
            return frames >= 1 and (frames - 1) % 4 == 0
        return frames >= 1

    def to_dict(self) -> dict[str, Any]:
        return {"rule": self.rule, "fps": self.fps}


@dataclass(frozen=True)
class MasterClock:
    """Single source of truth for shot timing, audio peak ceiling, and RMS continuity."""

    source: str = "duration_budget"
    bpm: float | None = None
    block_durations_ms: tuple[int, ...] = ()
    audio_peak_ceiling_dbtp: float = -2.0
    cross_block_rms_tolerance_db: float = 2.5

    def __post_init__(self) -> None:
        src = str(self.source or "").strip().lower()
        if src not in VALID_CLOCK_SOURCES:
            raise ValueError(
                f"Unsupported MasterClock.source {self.source!r}; expected one of {VALID_CLOCK_SOURCES}"
            )
        object.__setattr__(self, "source", src)

        if self.bpm is not None:
            bpm_val = _require_finite(self.bpm, "bpm")
            if bpm_val <= 0.0:
                raise ValueError(f"MasterClock.bpm must be > 0, got {bpm_val}")
            object.__setattr__(self, "bpm", bpm_val)
        elif src == "beat_grid":
            raise ValueError("MasterClock.bpm is required when source='beat_grid'")

        normalized_ms: list[int] = []
        for item in self.block_durations_ms:
            if isinstance(item, bool):
                raise ValueError("block_durations_ms entries must be ints, not bool")
            ms = int(item)
            if ms <= 0:
                raise ValueError(f"block_durations_ms entries must be > 0, got {ms}")
            normalized_ms.append(ms)
        object.__setattr__(self, "block_durations_ms", tuple(normalized_ms))

        ceil = _require_finite(self.audio_peak_ceiling_dbtp, "audio_peak_ceiling_dbtp")
        if ceil > 0.0:
            raise ValueError(f"audio_peak_ceiling_dbtp must be <= 0.0, got {ceil}")
        object.__setattr__(self, "audio_peak_ceiling_dbtp", ceil)

        tol = _require_finite(self.cross_block_rms_tolerance_db, "cross_block_rms_tolerance_db")
        if tol <= 0.0:
            raise ValueError(f"cross_block_rms_tolerance_db must be > 0.0, got {tol}")
        object.__setattr__(self, "cross_block_rms_tolerance_db", tol)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "bpm": self.bpm,
            "block_durations_ms": list(self.block_durations_ms),
            "audio_peak_ceiling_dbtp": self.audio_peak_ceiling_dbtp,
            "cross_block_rms_tolerance_db": self.cross_block_rms_tolerance_db,
        }


@dataclass(frozen=True)
class StyleContract:
    """Numeric directing defaults shared across Wish-Brain, Critic, and Renderers."""

    focal_mm: int = 28
    key_temp_k: int = 5600
    rim_temp_k: int = 4200
    spring_damping_ratio: float = 0.72
    hero_min_px_1080p: int = 220
    max_border_luma: float = 215.0
    max_same_gag_count: int = 2
    clean_first_frame_no_text: bool = True
    draft_resolution: tuple[int, int] = (832, 480)
    hero_resolution: tuple[int, int] = (3840, 2160)

    def __post_init__(self) -> None:
        if isinstance(self.focal_mm, bool) or int(self.focal_mm) <= 0:
            raise ValueError(f"focal_mm must be positive, got {self.focal_mm!r}")
        if isinstance(self.key_temp_k, bool) or int(self.key_temp_k) <= 0:
            raise ValueError(f"key_temp_k must be positive, got {self.key_temp_k!r}")
        if isinstance(self.rim_temp_k, bool) or int(self.rim_temp_k) <= 0:
            raise ValueError(f"rim_temp_k must be positive, got {self.rim_temp_k!r}")
        zeta = _require_finite(self.spring_damping_ratio, "spring_damping_ratio")
        if zeta <= 0.0:
            raise ValueError(f"spring_damping_ratio must be > 0, got {zeta}")
        if isinstance(self.hero_min_px_1080p, bool) or int(self.hero_min_px_1080p) <= 0:
            raise ValueError(f"hero_min_px_1080p must be positive, got {self.hero_min_px_1080p!r}")
        max_luma = _require_finite(self.max_border_luma, "max_border_luma")
        if not (0.0 < max_luma <= 255.0):
            raise ValueError(f"max_border_luma must lie in (0, 255], got {max_luma}")
        if isinstance(self.max_same_gag_count, bool) or int(self.max_same_gag_count) < 1:
            raise ValueError(f"max_same_gag_count must be >= 1, got {self.max_same_gag_count!r}")
        object.__setattr__(self, "focal_mm", int(self.focal_mm))
        object.__setattr__(self, "key_temp_k", int(self.key_temp_k))
        object.__setattr__(self, "rim_temp_k", int(self.rim_temp_k))
        object.__setattr__(self, "spring_damping_ratio", zeta)
        object.__setattr__(self, "hero_min_px_1080p", int(self.hero_min_px_1080p))
        object.__setattr__(self, "max_border_luma", max_luma)
        object.__setattr__(self, "max_same_gag_count", int(self.max_same_gag_count))
        object.__setattr__(self, "clean_first_frame_no_text", bool(self.clean_first_frame_no_text))
        object.__setattr__(
            self,
            "draft_resolution",
            _require_pos_int_pair(self.draft_resolution, "draft_resolution"),
        )
        object.__setattr__(
            self,
            "hero_resolution",
            _require_pos_int_pair(self.hero_resolution, "hero_resolution"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "focal_mm": self.focal_mm,
            "key_temp_k": self.key_temp_k,
            "rim_temp_k": self.rim_temp_k,
            "spring_damping_ratio": self.spring_damping_ratio,
            "hero_min_px_1080p": self.hero_min_px_1080p,
            "max_border_luma": self.max_border_luma,
            "max_same_gag_count": self.max_same_gag_count,
            "clean_first_frame_no_text": self.clean_first_frame_no_text,
            "draft_resolution": list(self.draft_resolution),
            "hero_resolution": list(self.hero_resolution),
        }


@dataclass(frozen=True)
class CreativeModelProfile:
    """Sampling and model-selection preferences for unconstrained creative story writing."""

    temperature: float = 0.90
    top_p: float = 0.92
    min_p: float = 0.05
    repeat_penalty: float = 1.08
    require_tool_calling: bool = False
    preferred_creative_families: tuple[str, ...] = (
        "gemma",
        "qwen3",
        "glm",
        "mistral-nemo",
        "deepseek-v3",
        "llama-3.3",
        "yi",
    )
    deprioritized_stem_tokens: tuple[str, ...] = (
        "coder",
        "codellama",
        "starcoder",
        "math",
        "sql",
        "embed",
        "rerank",
    )

    def __post_init__(self) -> None:
        temp = _require_finite(self.temperature, "temperature")
        if not (0.0 <= temp <= 2.0):
            raise ValueError(f"temperature must lie in [0.0, 2.0], got {temp}")
        tp = _require_finite(self.top_p, "top_p")
        if not (0.0 < tp <= 1.0):
            raise ValueError(f"top_p must lie in (0.0, 1.0], got {tp}")
        mp = _require_finite(self.min_p, "min_p")
        if not (0.0 <= mp <= 1.0):
            raise ValueError(f"min_p must lie in [0.0, 1.0], got {mp}")
        rp = _require_finite(self.repeat_penalty, "repeat_penalty")
        if rp < 1.0:
            raise ValueError(f"repeat_penalty must be >= 1.0, got {rp}")
        object.__setattr__(self, "temperature", temp)
        object.__setattr__(self, "top_p", tp)
        object.__setattr__(self, "min_p", mp)
        object.__setattr__(self, "repeat_penalty", rp)
        object.__setattr__(self, "require_tool_calling", bool(self.require_tool_calling))
        object.__setattr__(
            self,
            "preferred_creative_families",
            tuple(str(x).strip().lower() for x in self.preferred_creative_families if str(x).strip()),
        )
        object.__setattr__(
            self,
            "deprioritized_stem_tokens",
            tuple(str(x).strip().lower() for x in self.deprioritized_stem_tokens if str(x).strip()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "min_p": self.min_p,
            "repeat_penalty": self.repeat_penalty,
            "require_tool_calling": self.require_tool_calling,
            "preferred_creative_families": list(self.preferred_creative_families),
            "deprioritized_stem_tokens": list(self.deprioritized_stem_tokens),
        }


@runtime_checkable
class StoryWriterProtocol(Protocol):
    """Typed freeform creative writer interface decoupled from rigid JSON/tool schemas."""

    @property
    def writer_kind(self) -> str:
        """Identifier of the backing story writer implementation."""
        ...

    def draft_creative_treatment(
        self,
        wish_text: str,
        *,
        archetype_hint: str = "",
        reflection_notes: str = "",
    ) -> str:
        """Draft a creative treatment as unconstrained prose with lightweight headings."""
        ...

    def rewrite_with_editorial_notes(
        self,
        draft_text: str,
        editorial_notes: str,
    ) -> str:
        """Revise an existing draft using editorial audit / reflection feedback."""
        ...


@runtime_checkable
class SeedPrunerProtocol(Protocol):
    """Typed early-stopping interface for candidate seed pruning."""

    def decide_step(self, score: float, step_k: int, max_k: int) -> str:
        """Return 'accept', 'continue', or 'abort'."""
        ...


@runtime_checkable
class ClipCriticProtocol(Protocol):
    """Typed per-block critic gate evaluator."""

    def evaluate(
        self,
        block_id: str,
        metrics: Mapping[str, Any],
        *,
        border_luma_ceiling: float = 215.0,
    ) -> tuple[bool, list[str]]:
        """Return (overall_pass, defect_codes)."""
        ...


@runtime_checkable
class RepairRouterProtocol(Protocol):
    """Typed deterministic defect-to-repair action router."""

    def route(self, defect_code: str, *, block_id: str | None = None) -> str:
        """Return canonical surgical repair action string."""
        ...


@runtime_checkable
class BackendCompilerProtocol(Protocol):
    """Typed ComfyUI workflow graph compiler."""

    def build_workflow(
        self,
        manifest: dict[str, Any] | None,
        prompt: str,
        **kwargs: Any,
    ) -> dict[str, dict[str, Any]]:
        """Compile a strict RFC-8259 workflow graph dict."""
        ...


@runtime_checkable
class WorldMemoryProtocol(Protocol):
    """Typed interface uniting immutable cast anchors and mutable per-block world state."""

    def resolve_anchors(
        self,
        cast_ids: Sequence[str],
        *,
        include_worlds: bool = True,
    ) -> list[Any]:
        """Resolve immutable character/world anchor definitions."""
        ...

    def advance_block(
        self,
        block_id: str,
        transitions: Mapping[str, Any] | None = None,
        reason: str = "",
    ) -> Any:
        """Advance mutable world state for `block_id` and record transitions."""
        ...

    def validate_continuity(self) -> dict[str, Any]:
        """Validate cross-block state retention and report unmotivated resets."""
        ...


__all__ = [
    "BackendCompilerProtocol",
    "ClipCriticProtocol",
    "CreativeModelProfile",
    "MasterClock",
    "RepairRouterProtocol",
    "SeedPrunerProtocol",
    "StoryWriterProtocol",
    "StyleContract",
    "TemporalGrid",
    "VALID_CLOCK_SOURCES",
    "VALID_TEMPORAL_RULES",
    "WorldMemoryProtocol",
]
