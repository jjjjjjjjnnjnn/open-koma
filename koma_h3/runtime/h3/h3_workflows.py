"""MiniMax-H3 ComfyUI workflow builders and latent-upscale/pruning planners.

Pure stdlib implementation (zero top-level heavy imports).
All workflows are strict RFC-8259 JSON and enforce MiniMax-H3 Autogrow caps
(`ref_images<=9`, `ref_videos<=3`, `ref_video_audios<=3`, `ref_audios<=3`).
MiniMax-H3 weights are opt-in only under MiniMax-H3 Community License (excludes EU/UK/KR/US).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from typing import Any

from koma_h3.runtime.h3.h3_loaders import (
    _GraphBuilder, _add_guides_chain, _add_model_loaders, _add_sampling_and_save,
    resolve_h3_sigma_shifts, resolve_h3_turbo_profile, resolve_manifest_loaders,
)
from koma_h3.runtime.h3.h3_prompt import align_h3_canvas, align_h3_frames
from koma_h3.runtime.h3.h3_shot_router import deduplicate_ref_and_guide_audios


def _build_ref_conditioning_inputs(
    gb: _GraphBuilder, ids: dict[str, str], prompt: str, width: int, height: int, frames: int, *,
    ref_image_size: str = "match", ref_images: list[str] | None = None, ref_videos: list[str] | None = None,
    ref_video_audios: list[str] | None = None, ref_audios: list[str] | None = None,
) -> dict[str, Any]:
    ref_inputs: dict[str, Any] = {
        "clip": [ids["clip"], 0], "vae": [ids["video_vae"], 0], "audio_vae": [ids["audio_vae"], 0],
        "prompt": str(prompt), "width": width, "height": height, "length": frames, "ref_image_size": ref_image_size,
    }
    for i, img_name in enumerate((ref_images or [])[:9]):
        ref_inputs[f"ref_images.ref_image_{i}"] = [gb.add("LoadImage", {"image": str(img_name)}, title=f"Ref Image {i + 1}"), 0]
    for i, vid_name in enumerate((ref_videos or [])[:3]):
        lid = gb.add("LoadVideo", {"file": str(vid_name)}, title=f"Ref Video {i + 1}")
        ref_inputs[f"ref_videos.ref_video_{i}"] = [gb.add("GetVideoComponents", {"video": [lid, 0]}, title=f"Ref Video Components {i + 1}"), 0]
    for i, vaud_name in enumerate((ref_video_audios or [])[:3]):
        ref_inputs[f"ref_video_audios.ref_video_audio_{i}"] = [gb.add("LoadAudio", {"audio": str(vaud_name)}, title=f"Ref Video Audio {i + 1}"), 0]
    for i, aud_name in enumerate((ref_audios or [])[:3]):
        ref_inputs[f"ref_audios.ref_audio_{i}"] = [gb.add("LoadAudio", {"audio": str(aud_name)}, title=f"Ref Audio {i + 1}"), 0]
    return ref_inputs


def build_ref2va_workflow(
    manifest: dict[str, Any], prompt: str, *, width: int = 832, height: int = 480, length: int = 124,
    steps: int = 8, seed: int = 42, cfg: float = 1.0, shift_video: float | None = None,
    shift_audio: float | None = None, shift_profile: str | None = None, sampler_name: str = "euler",
    scheduler: str = "simple", ref_images: list[str] | None = None, ref_videos: list[str] | None = None,
    ref_video_audios: list[str] | None = None, ref_audios: list[str] | None = None,
    ref_image_size: str = "match", use_turbo: bool = True, turbo_strength: float = 1.0,
    allow_turbo_at_12: bool = False, use_taehv_draft: bool = False, prefer_dynamic_vram_dit: bool = True,
    portable_gguf: bool = False, dit_loader_override: str | None = None, filename_prefix: str = "koma_h3/ref2va",
    save_audio_flac: bool = True, negative_prompt: str = "", add_guides: list[dict[str, Any]] | None = None,
    apg_config: dict[str, Any] | None = None, pag_config: dict[str, Any] | None = None,
    video_crf: float = 18.0, extra_loras: Sequence[tuple[str, float]] = (),
) -> dict[str, dict[str, Any]]:
    """Build a ComfyUI MiniMaxH3ReferenceToVideo API workflow dict."""
    if ref_image_size not in ("match", "max"):
        raise ValueError(f"ref_image_size must be 'match' or 'max', got {ref_image_size!r}")
    w, h = align_h3_canvas(width, height)
    frames = align_h3_frames(length)
    sv, sa = resolve_h3_sigma_shifts(manifest, shift_video=shift_video, shift_audio=shift_audio, profile=shift_profile)
    loaders = resolve_manifest_loaders(manifest, prefer_dynamic_vram_dit=prefer_dynamic_vram_dit, portable_gguf=portable_gguf, dit_loader_override=dit_loader_override)
    gb = _GraphBuilder()
    ids = _add_model_loaders(
        gb, loaders, use_turbo=use_turbo, turbo_strength=turbo_strength, shift_video=sv, shift_audio=sa,
        use_taehv_draft=use_taehv_draft, steps=int(steps), apg_config=apg_config, pag_config=pag_config,
        cfg=cfg, extra_loras=extra_loras, allow_turbo_at_12=allow_turbo_at_12,
    )
    ref_inputs = _build_ref_conditioning_inputs(gb, ids, prompt, w, h, frames, ref_image_size=ref_image_size, ref_images=ref_images, ref_videos=ref_videos, ref_video_audios=ref_video_audios, ref_audios=ref_audios)
    cond_id = gb.add("MiniMaxH3ReferenceToVideo", ref_inputs, title="MiniMaxH3ReferenceToVideo")
    pos_id = _add_guides_chain(gb, cond_id, cond_id, ids["video_vae"], ids["audio_vae"], add_guides)
    _add_sampling_and_save(
        gb, model_id=ids["model"], pos_id=pos_id, latent_ref=[cond_id, 1],
        decode_video_vae_id=ids["decode_video_vae"], audio_vae_id=ids["audio_vae"], seed=seed, steps=steps,
        cfg=cfg, sampler_name=sampler_name, scheduler=scheduler, filename_prefix=filename_prefix,
        negative_prompt=negative_prompt, clip_id=ids["clip"], save_audio_flac=save_audio_flac, video_crf=video_crf,
    )
    return gb.nodes


def build_ref2va_with_frame0_guide_workflow(
    manifest: dict[str, Any], prompt: str, *, frame0_image: str, frame0_audio: str | None = None,
    width: int = 832, height: int = 480, length: int = 124, steps: int = 12, seed: int = 42, cfg: float = 1.0,
    shift_video: float | None = None, shift_audio: float | None = None, shift_profile: str | None = None,
    sampler_name: str = "euler", scheduler: str = "simple", ref_images: list[str] | None = None,
    ref_audios: list[str] | None = None, ref_image_size: str = "match", use_turbo: bool | None = None,
    turbo_strength: float = 1.0, allow_turbo_at_12: bool = False, prefer_dynamic_vram_dit: bool = True,
    portable_gguf: bool = False, dit_loader_override: str | None = None, extra_guides: list[dict[str, Any]] | None = None,
    filename_prefix: str = "koma_h3/ref2va_f0", save_audio_flac: bool = True, negative_prompt: str = "",
    video_crf: float = 18.0, extra_loras: Sequence[tuple[str, float]] = (),
    deduplicate_audio_guide: bool = True, audio_bind_mode: str = "guide_only",
) -> dict[str, dict[str, Any]]:
    """Build Ref2VA workflow anchored with Frame-0 MiniMaxH3AddGuide lighting/pose lock."""
    if not str(frame0_image or "").strip():
        raise ValueError("build_ref2va_with_frame0_guide_workflow requires frame0_image")
    eff_ref_audios, eff_guide_audio = deduplicate_ref_and_guide_audios(
        ref_audios, frame0_audio,
        audio_bind_mode=audio_bind_mode,
        deduplicate_audio_guide=deduplicate_audio_guide,
    )
    guides: list[dict[str, Any]] = [{"frame_idx": 0, "image": str(frame0_image)}]
    if eff_guide_audio:
        guides[0]["audio"] = eff_guide_audio
    guides.extend(extra_guides or [])
    auto_turbo = (int(steps) < 12 or allow_turbo_at_12) if use_turbo is None else bool(use_turbo)
    eff_sv, eff_sa = shift_video, shift_audio
    if auto_turbo and 10 <= int(steps) <= 12 and shift_profile is None and eff_sv is None and eff_sa is None:
        tp = resolve_h3_turbo_profile(int(steps))
        eff_sv, eff_sa = float(tp["shift_video"]), float(tp["shift_audio"])
    return build_ref2va_workflow(
        manifest, prompt, width=width, height=height, length=length, steps=steps, seed=seed, cfg=cfg,
        shift_video=eff_sv, shift_audio=eff_sa, shift_profile=shift_profile, sampler_name=sampler_name,
        scheduler=scheduler, ref_images=ref_images, ref_audios=eff_ref_audios or None, ref_image_size=ref_image_size,
        use_turbo=auto_turbo, turbo_strength=turbo_strength, allow_turbo_at_12=allow_turbo_at_12,
        prefer_dynamic_vram_dit=prefer_dynamic_vram_dit, portable_gguf=portable_gguf,
        dit_loader_override=dit_loader_override, filename_prefix=filename_prefix,
        save_audio_flac=save_audio_flac, negative_prompt=negative_prompt, add_guides=guides,
        video_crf=video_crf, extra_loras=extra_loras,
    )


def build_fl2va_workflow(
    manifest: dict[str, Any], prompt: str, *, first_frame: str | None = None, last_frame: str | None = None,
    width: int = 832, height: int = 480, length: int = 124, steps: int = 8, seed: int = 42, cfg: float = 1.0,
    shift_video: float | None = None, shift_audio: float | None = None, shift_profile: str | None = None,
    sampler_name: str = "euler", scheduler: str = "simple", use_turbo: bool = True, turbo_strength: float = 1.0,
    use_taehv_draft: bool = False, portable_gguf: bool = False, filename_prefix: str = "koma_h3/fl2va",
    save_audio_flac: bool = True, negative_prompt: str = "", video_crf: float = 18.0,
    extra_loras: Sequence[tuple[str, float]] = (),
) -> dict[str, dict[str, Any]]:
    """Build a ComfyUI MiniMaxH3ImageToVideo (t2va/fl2va) workflow dict."""
    w, h = align_h3_canvas(width, height)
    frames = align_h3_frames(length)
    sv, sa = resolve_h3_sigma_shifts(manifest, shift_video=shift_video, shift_audio=shift_audio, profile=shift_profile)
    loaders = resolve_manifest_loaders(manifest, portable_gguf=portable_gguf)
    gb = _GraphBuilder()
    ids = _add_model_loaders(gb, loaders, use_turbo=use_turbo, turbo_strength=turbo_strength, shift_video=sv, shift_audio=sa, use_taehv_draft=use_taehv_draft, steps=int(steps), cfg=cfg, extra_loras=extra_loras)
    i2v_inputs: dict[str, Any] = {"clip": [ids["clip"], 0], "vae": [ids["video_vae"], 0], "prompt": str(prompt), "width": w, "height": h, "length": frames}
    if first_frame:
        i2v_inputs["first_frame"] = [gb.add("LoadImage", {"image": str(first_frame)}, title="First Frame"), 0]
    if last_frame:
        i2v_inputs["last_frame"] = [gb.add("LoadImage", {"image": str(last_frame)}, title="Last Frame"), 0]
    cond_id = gb.add("MiniMaxH3ImageToVideo", i2v_inputs, title="MiniMaxH3ImageToVideo")
    _add_sampling_and_save(
        gb, model_id=ids["model"], pos_id=cond_id, latent_ref=[cond_id, 1],
        decode_video_vae_id=ids["decode_video_vae"], audio_vae_id=ids["audio_vae"], seed=seed, steps=steps,
        cfg=cfg, sampler_name=sampler_name, scheduler=scheduler, filename_prefix=filename_prefix,
        negative_prompt=negative_prompt, clip_id=ids["clip"], save_audio_flac=save_audio_flac, video_crf=video_crf,
    )
    return gb.nodes


def build_add_guide_bridge_workflow(
    manifest: dict[str, Any], prompt: str, *, guide_image: str | None = None, guide_audio: str | None = None,
    guide_frame_idx: int = 0, ref_images: list[str] | None = None, ref_audios: list[str] | None = None,
    extra_guides: list[dict[str, Any]] | None = None, width: int = 832, height: int = 480, length: int = 124,
    steps: int = 8, seed: int = 42, cfg: float = 1.0, shift_video: float | None = None,
    shift_audio: float | None = None, shift_profile: str | None = None, sampler_name: str = "euler",
    scheduler: str = "simple", use_turbo: bool = True, turbo_strength: float = 1.0, use_taehv_draft: bool = False,
    portable_gguf: bool = False, filename_prefix: str = "koma_h3/bridge", save_audio_flac: bool = True,
    video_crf: float = 18.0,
) -> dict[str, dict[str, Any]]:
    """Build a tail-frame/tail-audio MiniMaxH3AddGuide continuation workflow dict."""
    if not guide_image and not guide_audio and not extra_guides:
        raise ValueError("build_add_guide_bridge_workflow requires guide_image, guide_audio, or extra_guides")
    guides: list[dict[str, Any]] = []
    if guide_image or guide_audio:
        guides.append({"frame_idx": int(guide_frame_idx), "image": guide_image, "audio": guide_audio})
    guides.extend(extra_guides or [])
    if ref_images or ref_audios:
        return build_ref2va_workflow(
            manifest, prompt, width=width, height=height, length=length, steps=steps, seed=seed, cfg=cfg,
            shift_video=shift_video, shift_audio=shift_audio, shift_profile=shift_profile, sampler_name=sampler_name,
            scheduler=scheduler, ref_images=ref_images, ref_audios=ref_audios, use_turbo=use_turbo,
            turbo_strength=turbo_strength, use_taehv_draft=use_taehv_draft, portable_gguf=portable_gguf,
            filename_prefix=filename_prefix, save_audio_flac=save_audio_flac, add_guides=guides, video_crf=video_crf,
        )
    w, h = align_h3_canvas(width, height)
    frames = align_h3_frames(length)
    sv, sa = resolve_h3_sigma_shifts(manifest, shift_video=shift_video, shift_audio=shift_audio, profile=shift_profile)
    loaders = resolve_manifest_loaders(manifest, portable_gguf=portable_gguf)
    gb = _GraphBuilder()
    ids = _add_model_loaders(gb, loaders, use_turbo=use_turbo, turbo_strength=turbo_strength, shift_video=sv, shift_audio=sa, use_taehv_draft=use_taehv_draft, steps=int(steps), cfg=cfg)
    cond_id = gb.add("MiniMaxH3ImageToVideo", {"clip": [ids["clip"], 0], "vae": [ids["video_vae"], 0], "prompt": str(prompt), "width": w, "height": h, "length": frames}, title="Base Conditioning (Bridge)")
    pos_id = _add_guides_chain(gb, cond_id, cond_id, ids["video_vae"], ids["audio_vae"], guides)
    _add_sampling_and_save(
        gb, model_id=ids["model"], pos_id=pos_id, latent_ref=[cond_id, 1],
        decode_video_vae_id=ids["decode_video_vae"], audio_vae_id=ids["audio_vae"], seed=seed, steps=steps,
        cfg=cfg, sampler_name=sampler_name, scheduler=scheduler, filename_prefix=filename_prefix,
        clip_id=ids["clip"], save_audio_flac=save_audio_flac, video_crf=video_crf,
    )
    return gb.nodes


def build_fun_controlnet_inpaint_workflow(
    manifest: dict[str, Any], prompt: str, *, control_patch_name: str | None = None,
    control_video: str | None = None, source_video: str | None = None, mask_image: str | None = None,
    strength: float = 1.0, start_percent: float = 0.0, end_percent: float = 1.0, ref_images: list[str] | None = None,
    width: int = 832, height: int = 480, length: int = 124, steps: int = 8, seed: int = 42, cfg: float = 1.0,
    shift_video: float | None = None, shift_audio: float | None = None, shift_profile: str | None = None,
    sampler_name: str = "euler", scheduler: str = "simple", use_turbo: bool = True, turbo_strength: float = 1.0,
    use_taehv_draft: bool = False, portable_gguf: bool = False, filename_prefix: str = "koma_h3/inpaint",
    save_audio_flac: bool = True, video_crf: float = 18.0,
) -> dict[str, dict[str, Any]]:
    """Build a MiniMaxH3FunControlNetApply surgical inpaint/control workflow dict."""
    if not control_video and not mask_image:
        raise ValueError("build_fun_controlnet_inpaint_workflow requires control_video or mask_image")
    w, h = align_h3_canvas(width, height)
    frames = align_h3_frames(length)
    sv, sa = resolve_h3_sigma_shifts(manifest, shift_video=shift_video, shift_audio=shift_audio, profile=shift_profile)
    loaders = resolve_manifest_loaders(manifest, portable_gguf=portable_gguf)
    patch_entry = loaders.get("fun_controlnet")
    patch_file = str(control_patch_name or (patch_entry["filename"] if patch_entry else ""))
    if not patch_file:
        raise ValueError("Missing Fun ControlNet patch filename (pass control_patch_name or manifest['fun_controlnet'])")
    gb = _GraphBuilder()
    ids = _add_model_loaders(gb, loaders, use_turbo=use_turbo, turbo_strength=turbo_strength, shift_video=sv, shift_audio=sa, use_taehv_draft=use_taehv_draft, steps=int(steps), cfg=cfg)
    mp_id = gb.add(str(patch_entry["loader"]) if patch_entry else "ModelPatchLoader", {"name": patch_file}, title="Load MiniMax-H3 Fun ControlNet")
    apply_inputs: dict[str, Any] = {"model": [ids["model"], 0], "model_patch": [mp_id, 0], "vae": [ids["video_vae"], 0], "strength": float(strength), "start_percent": float(start_percent), "end_percent": float(end_percent)}
    if control_video:
        cv_id = gb.add("LoadVideo", {"file": str(control_video)}, title="Control Video")
        apply_inputs["control_video"] = [gb.add("GetVideoComponents", {"video": [cv_id, 0]}, title="Control Video Components"), 0]
    if source_video:
        sv_id = gb.add("LoadVideo", {"file": str(source_video)}, title="Source Video")
        apply_inputs["source_video"] = [gb.add("GetVideoComponents", {"video": [sv_id, 0]}, title="Source Video Components"), 0]
    if mask_image:
        apply_inputs["mask"] = [gb.add("LoadImageMask", {"image": str(mask_image), "channel": "red"}, title="Inpaint Mask"), 0]
    patched_model_id = gb.add("MiniMaxH3FunControlNetApply", apply_inputs, title="MiniMaxH3FunControlNetApply")
    if ref_images:
        cond_id = gb.add("MiniMaxH3ReferenceToVideo", _build_ref_conditioning_inputs(gb, ids, prompt, w, h, frames, ref_images=ref_images), title="Ref2VA Conditioning")
    else:
        cond_id = gb.add("MiniMaxH3ImageToVideo", {"clip": [ids["clip"], 0], "vae": [ids["video_vae"], 0], "prompt": str(prompt), "width": w, "height": h, "length": frames}, title="ImageToVideo Conditioning")
    _add_sampling_and_save(
        gb, model_id=patched_model_id, pos_id=cond_id, latent_ref=[cond_id, 1],
        decode_video_vae_id=ids["decode_video_vae"], audio_vae_id=ids["audio_vae"], seed=seed, steps=steps,
        cfg=cfg, sampler_name=sampler_name, scheduler=scheduler, filename_prefix=filename_prefix,
        clip_id=ids["clip"], save_audio_flac=save_audio_flac, video_crf=video_crf,
    )
    return gb.nodes


def validate_workflow_json(workflow: dict[str, Any]) -> list[str]:
    """Validate graph topology, links, and strict RFC-8259 serializability offline."""
    errors: list[str] = []
    if not isinstance(workflow, dict) or not workflow:
        return ["Workflow must be a non-empty dict"]
    try:
        json.dumps(workflow, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        errors.append(f"Workflow is not strict RFC-8259 JSON: {exc}")
    for nid, node in workflow.items():
        if not isinstance(node, dict):
            errors.append(f"Node {nid!r} must be a dict")
            continue
        if not isinstance(node.get("class_type"), str) or not node["class_type"].strip():
            errors.append(f"Node {nid!r} missing valid class_type")
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            errors.append(f"Node {nid!r} missing inputs dict")
            continue
        for key, value in inputs.items():
            if isinstance(value, list):
                if len(value) != 2 or not isinstance(value[0], str) or not isinstance(value[1], int) or value[1] < 0:
                    errors.append(f"Node {nid}.{key} has malformed link {value!r}")
                elif value[0] not in workflow:
                    errors.append(f"Node {nid}.{key} references missing node {value[0]!r}")
    return errors


@dataclass(frozen=True)
class LatentUpscaleRefineSpec:
    """Two-stage latent-space upscale + partial-noise refine spec (no VAE round-trip)."""

    base_width: int = 832
    base_height: int = 480
    scale_factor: float = 1.5
    base_steps: int = 8
    refine_steps: int = 4
    refine_sigma: float = 0.35
    alignment_multiple: int = 16
    use_step_cache: bool = True
    use_low_rank_mod_cache: bool = True
    intermediate_vae_roundtrip: bool = False

    def __post_init__(self) -> None:
        for name in ("base_width", "base_height", "base_steps", "refine_steps", "alignment_multiple"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be an int >= 1, got {val!r}")
        if not (math.isfinite(float(self.scale_factor)) and 1.0 < float(self.scale_factor) <= 2.5):
            raise ValueError(f"scale_factor must lie in (1.0, 2.5], got {self.scale_factor!r}")
        if not (math.isfinite(float(self.refine_sigma)) and 0.0 < float(self.refine_sigma) < 1.0):
            raise ValueError(f"refine_sigma must lie in (0.0, 1.0), got {self.refine_sigma!r}")
        if self.intermediate_vae_roundtrip:
            raise ValueError("intermediate_vae_roundtrip must be False for pure latent-space upscale")

    @property
    def target_width(self) -> int:
        m = self.alignment_multiple
        return max(m, int(round((self.base_width * self.scale_factor) / m)) * m)

    @property
    def target_height(self) -> int:
        m = self.alignment_multiple
        return max(m, int(round((self.base_height * self.scale_factor) / m)) * m)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "base_width": self.base_width, "base_height": self.base_height,
            "target_width": self.target_width, "target_height": self.target_height,
            "scale_factor": round(float(self.scale_factor), 4), "base_steps": self.base_steps,
            "refine_steps": self.refine_steps, "refine_sigma": round(float(self.refine_sigma), 4),
            "alignment_multiple": self.alignment_multiple, "use_step_cache": bool(self.use_step_cache),
            "use_low_rank_mod_cache": bool(self.use_low_rank_mod_cache), "intermediate_vae_roundtrip": False,
        }
        json.dumps(payload, allow_nan=False)
        return payload


def plan_latent_upscale_refine_schedule(spec: LatentUpscaleRefineSpec) -> dict[str, Any]:
    """Build Stage A base denoise -> latent spatial upsample -> partial re-noise Stage B plan."""
    if not isinstance(spec, LatentUpscaleRefineSpec):
        raise TypeError("spec must be a LatentUpscaleRefineSpec")
    n_ref, sigma_start = spec.refine_steps, float(spec.refine_sigma)
    refine_sigmas = [round(sigma_start * (1.0 - float(i) / float(n_ref)), 6) for i in range(n_ref)] + [0.0]
    base_sigmas = [round(1.0 - float(i) / float(spec.base_steps), 6) for i in range(spec.base_steps)] + [0.0]
    naive_cost = float(spec.target_width * spec.target_height) * float(spec.base_steps + n_ref)
    staged_cost = float(spec.base_width * spec.base_height) * float(spec.base_steps) + float(spec.target_width * spec.target_height) * float(n_ref)
    plan = {
        "schema_version": "1.0", "spec": spec.to_dict(),
        "stage_a_base": {"resolution": [spec.base_width, spec.base_height], "steps": spec.base_steps, "sigmas": base_sigmas, "step_cache_enabled": bool(spec.use_step_cache), "low_rank_mod_cache_enabled": bool(spec.use_low_rank_mod_cache)},
        "latent_bridge": {"mode": "latent_spatial_interpolate", "scale_factor": round(float(spec.scale_factor), 4), "intermediate_vae_roundtrip": False, "memory_saved_vs_vae_roundtrip": True},
        "stage_b_refine": {"resolution": [spec.target_width, spec.target_height], "partial_renoise_sigma": round(sigma_start, 4), "steps": n_ref, "sigmas": refine_sigmas},
        "estimated_compute_ratio_vs_full_target": round(staged_cost / naive_cost, 4) if naive_cost > 0 else 1.0,
    }
    json.dumps(plan, allow_nan=False)
    return plan


def plan_reference_token_pruning(
    ref_token_count: int, *, prune_ratio: float = 0.75, base_video_tokens: int = 4096, attention_heads: int = 24,
) -> dict[str, Any]:
    """Static-reference token pruning budget preserving reference resolution."""
    if isinstance(ref_token_count, bool) or not isinstance(ref_token_count, int) or ref_token_count < 0:
        raise ValueError(f"ref_token_count must be an int >= 0, got {ref_token_count!r}")
    if isinstance(base_video_tokens, bool) or not isinstance(base_video_tokens, int) or base_video_tokens < 1:
        raise ValueError(f"base_video_tokens must be an int >= 1, got {base_video_tokens!r}")
    if isinstance(attention_heads, bool) or not isinstance(attention_heads, int) or attention_heads < 1:
        raise ValueError(f"attention_heads must be an int >= 1, got {attention_heads!r}")
    pr = float(prune_ratio)
    if not (math.isfinite(pr) and 0.0 <= pr <= 0.90):
        raise ValueError(f"prune_ratio must lie in [0.0, 0.90], got {prune_ratio!r}")
    pruned_ref = int(round(ref_token_count * pr))
    kept_ref = max(0, ref_token_count - pruned_ref)
    baseline_kv, pruned_kv = base_video_tokens + ref_token_count, base_video_tokens + kept_ref
    base_ops, pruned_ops = float(base_video_tokens * baseline_kv), float(base_video_tokens * pruned_kv)
    full_base, full_pruned = float(baseline_kv * baseline_kv), float(pruned_kv * pruned_kv)
    plan = {
        "schema_version": "1.0", "ref_token_count": ref_token_count, "prune_ratio": round(pr, 4),
        "in_recommended_band": 0.70 <= pr <= 0.80, "reference_resolution_preserved": True,
        "kept_ref_tokens": kept_ref, "pruned_ref_tokens": pruned_ref, "base_video_tokens": base_video_tokens,
        "attention_heads": attention_heads, "baseline_kv_tokens": baseline_kv, "pruned_kv_tokens": pruned_kv,
        "estimated_video_attn_flops_ratio": round(pruned_ops / base_ops, 4), "estimated_video_attn_speedup": round(base_ops / pruned_ops, 4),
        "estimated_full_self_attn_flops_ratio": round(full_pruned / full_base, 4), "estimated_full_self_attn_speedup": round(full_base / full_pruned, 4),
    }
    json.dumps(plan, allow_nan=False)
    return plan
