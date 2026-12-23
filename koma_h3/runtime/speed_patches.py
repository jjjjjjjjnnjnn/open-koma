"""Config/spec layer for MiniMax-H3 speed & attention optimizations.

Pure stdlib (zero top-level torch import). Reflects ComfyUI v0.37.0 realities:
- `comfy/ldm/minimax/model.py` exposes unused `to_gate_compress` per DiT block
  and `PackedLayout` segment order `[text | cond/ref_img/ref_audio | audio | video]`.
- `comfy/sd.py` supports 24-channel `taeh3` / TAEHV draft decoding.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Any

from koma_h3.runtime.sparse_exempt import (
    build_dense_exempt_plan,
    enforce_cache_spec_exemption,
)


@dataclass(frozen=True)
class SageAttention2Spec:
    enabled: bool = True
    cli_flag: str = "--use-sage-attention"
    kernel_mode: str = "auto"
    target_arch: str = "sm_120"
    qk_int8_pv_fp16: bool = True


@dataclass(frozen=True)
class VsaSparseSpec:
    """Video Sparse Attention spec leveraging H3's native `to_gate_compress` gate."""

    enabled: bool = False
    gate_module_name: str = "to_gate_compress"
    sparsity_ratio: float = 0.65
    block_size: int = 64
    dense_exempt_kinds: tuple[str, ...] = ("text", "cond", "cond_audio", "ref_img", "ref_audio")
    dense_first_steps: int = 2
    dense_last_steps: int = 1
    preserve_audio_target_dense: bool = True

    def is_step_dense(self, step_idx: int, total_steps: int) -> bool:
        if not self.enabled:
            return True
        if step_idx < self.dense_first_steps:
            return True
        if step_idx >= max(0, total_steps - self.dense_last_steps):
            return True
        return False


@dataclass(frozen=True)
class AudioProtectedCacheSpec:
    """Step-wise feature cache policy protecting audio & lip-sync streams."""

    enabled: bool = False
    strategy: str = "residual_delta_audio_exempt"
    rel_l1_thresh: float = 0.12
    max_consecutive_skip: int = 2
    exempt_segment_kinds: tuple[str, ...] = ("audio", "ref_audio", "cond_audio")
    force_refresh_first_steps: int = 2
    force_refresh_last_steps: int = 2

    def allow_reuse_video_step(self, step_idx: int, total_steps: int, *, consecutive_skips: int, rel_l1: float) -> bool:
        if not self.enabled:
            return False
        if step_idx < self.force_refresh_first_steps:
            return False
        if step_idx >= max(0, total_steps - self.force_refresh_last_steps):
            return False
        if consecutive_skips >= self.max_consecutive_skip:
            return False
        return float(rel_l1) <= self.rel_l1_thresh

    def allow_reuse_segment(
        self,
        segment_kind: str,
        step_idx: int,
        total_steps: int,
        *,
        consecutive_skips: int,
        rel_l1: float,
    ) -> bool:
        """Enforce 100% dense exemption on audio/text/ref segments via `sparse_exempt`."""
        return enforce_cache_spec_exemption(
            self,
            segment_kind,
            step_idx=step_idx,
            total_steps=total_steps,
            consecutive_skips=consecutive_skips,
            rel_l1=rel_l1,
        )

    def build_exempt_plan(
        self,
        segments: list[tuple[int, int, str]],
        *,
        include_target_audio: bool = True,
    ) -> dict[str, Any]:
        """Return Spark-H3 exemption audit dictionary honoring this cache policy."""
        return build_dense_exempt_plan(
            segments,
            include_target_audio=include_target_audio,
            cache_spec=self,
        ).to_dict()


@dataclass(frozen=True)
class TaehvDraftSpec:
    """24-ch TAEHV (`taeh3`) draft decoder configuration for fast preview screening."""

    enabled: bool = False
    latent_channels: int = 24
    spatial_stride: int = 16
    temporal_formula: str = "max(1, (latent_t - 2) // 5 * 17 + 5)"
    promote_full_vae_for_hero: bool = True


@dataclass(frozen=True)
class H3SpeedPatchBundle:
    profile_name: str
    sage_attention2: SageAttention2Spec
    vsa: VsaSparseSpec
    feature_cache: AudioProtectedCacheSpec
    taehv_draft: TaehvDraftSpec

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "sage_attention2": asdict(self.sage_attention2),
            "vsa": asdict(self.vsa),
            "feature_cache": asdict(self.feature_cache),
            "taehv_draft": asdict(self.taehv_draft),
        }

    def comfy_cli_flags(self) -> list[str]:
        flags: list[str] = []
        if self.sage_attention2.enabled and self.sage_attention2.cli_flag:
            flags.append(self.sage_attention2.cli_flag)
        return flags


def compute_packed_prefix_exempt_bounds(
    segments: list[tuple[int, int, str]],
    *,
    exempt_kinds: tuple[str, ...] = ("text", "cond", "cond_audio", "ref_img", "ref_audio"),
    include_target_audio: bool = True,
    cache_spec: AudioProtectedCacheSpec | None = None,
) -> dict[str, Any]:
    """Compute dense-exempt row ranges for H3 PackedLayout `[text | ref | audio | video]`.

    Delegates to `sparse_exempt.build_dense_exempt_plan` so audio/text/ref tokens
    stay 100% dense-exempt across both sparse attention and feature caching.
    """
    plan = build_dense_exempt_plan(
        segments,
        exempt_kinds=exempt_kinds,
        include_target_audio=include_target_audio,
        cache_spec=cache_spec,
    )
    return plan.to_bounds_dict()


def validate_sparse_exemption_bundle(
    bundle: H3SpeedPatchBundle,
    segments: list[tuple[int, int, str]],
) -> dict[str, Any]:
    """Validate audio/text/ref dense-exemption coverage for a speed-patch bundle."""
    plan = build_dense_exempt_plan(
        segments,
        exempt_kinds=bundle.vsa.dense_exempt_kinds,
        include_target_audio=bundle.vsa.preserve_audio_target_dense,
        cache_spec=bundle.feature_cache,
    )
    out = {"profile_name": bundle.profile_name, **plan.to_dict()}
    json.dumps(out, allow_nan=False)
    return out


def build_speed_patch_bundle(
    profile_name: str = "rtx5060_8gb_32gb_ram",
    *,
    draft_mode: bool = False,
    enable_vsa_patch: bool = False,
    enable_feature_cache: bool = False,
) -> H3SpeedPatchBundle:
    """Build hardware-appropriate MiniMax-H3 speed patch configuration."""
    prof = str(profile_name).strip().lower()
    if prof in ("rtx5060_8gb_32gb_ram", "8gb", "local"):
        return H3SpeedPatchBundle(
            profile_name="rtx5060_8gb_32gb_ram",
            sage_attention2=SageAttention2Spec(enabled=True, target_arch="sm_120", qk_int8_pv_fp16=True),
            vsa=VsaSparseSpec(enabled=bool(enable_vsa_patch), sparsity_ratio=0.65, block_size=64),
            feature_cache=AudioProtectedCacheSpec(enabled=bool(enable_feature_cache), rel_l1_thresh=0.12),
            taehv_draft=TaehvDraftSpec(enabled=bool(draft_mode), promote_full_vae_for_hero=True),
        )
    if prof in ("tier_24gb_l4_4090", "24gb", "l4"):
        return H3SpeedPatchBundle(
            profile_name="tier_24gb_l4_4090",
            sage_attention2=SageAttention2Spec(enabled=True, target_arch="sm_89", qk_int8_pv_fp16=True),
            vsa=VsaSparseSpec(enabled=bool(enable_vsa_patch), sparsity_ratio=0.60, block_size=64),
            feature_cache=AudioProtectedCacheSpec(enabled=bool(enable_feature_cache), rel_l1_thresh=0.10),
            taehv_draft=TaehvDraftSpec(enabled=bool(draft_mode), promote_full_vae_for_hero=True),
        )
    return H3SpeedPatchBundle(
        profile_name=profile_name or "default",
        sage_attention2=SageAttention2Spec(enabled=True, target_arch="auto", qk_int8_pv_fp16=True),
        vsa=VsaSparseSpec(enabled=bool(enable_vsa_patch), sparsity_ratio=0.55, block_size=64),
        feature_cache=AudioProtectedCacheSpec(enabled=bool(enable_feature_cache), rel_l1_thresh=0.08),
        taehv_draft=TaehvDraftSpec(enabled=bool(draft_mode), promote_full_vae_for_hero=True),
    )
