"""Keyframe prompt compilation, model discovery & NetaYume ComfyUI workflow (Apache-2.0)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

from koma_h3.contracts_types import CameraOpticsSpec
from koma_h3.wish_brain._shot_director_optics import compile_optics_prompt_clause, compile_reference_sheet_guard

_HF_KEYFRAME_REPOS: tuple[tuple[str, str], ...] = (
    ("duongve/NetaYume-Lumina-Image-2.0", "lumina2"),
    ("Tongyi-MAI/Z-Image-Turbo", "z_image"),
    ("stabilityai/stable-diffusion-xl-base-1.0", "sdxl"),
)
_LOCAL_MODEL_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("netayume", "lumina2"), ("lumina", "lumina2"),
    ("z-image", "z_image"), ("z_image", "z_image"), ("zimage", "z_image"),
    ("sdxl", "sdxl"),
)
_SUBTITLE_EXCLUSION_CLAUSE = "No subtitles, no captions, no speech bubbles, no text overlays, no watermark."
_DEFAULT_NEGATIVE_PROMPT = (
    "blurry deformed hands, extra fingers, duplicate mole, washed out haze, "
    "subtitles, captions, speech bubbles, text overlays, watermark"
)


def _module_available(name: str) -> bool:
    return (sys.modules[name] is not None) if name in sys.modules else (importlib.util.find_spec(name) is not None)


def _infer_model_family(path_or_name: Path | str) -> str | None:
    low = str(path_or_name or "").lower()
    for token, family in _LOCAL_MODEL_KEYWORDS:
        if token in low:
            return family
    return None


def _extract_shot0_entries(ir: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_list = getattr(ir, "color_script", None) or ()
    if not raw_list or not isinstance(raw_list[0], Mapping):
        return {}, {}
    first = raw_list[0]
    nested = first.get("color_script")
    return (dict(first), dict(nested)) if isinstance(nested, Mapping) else (dict(first), dict(first))


def _extract_camera_optics(ir: Any, shot0: Mapping[str, Any], block0: Any) -> CameraOpticsSpec | None:
    valid_fields = {"focal_length_mm", "sensor_width_mm", "subject_distance_m", "framing", "perspective_behavior", "camera_movement", "aperture_f_stop"}
    for cand in (shot0.get("camera_optics") if shot0 else None, getattr(block0, "camera_optics", None) if block0 is not None else None, getattr(ir, "camera_optics", None)):
        if isinstance(cand, CameraOpticsSpec):
            return cand
        if isinstance(cand, Mapping):
            kwargs = {k: cand[k] for k in valid_fields if k in cand}
            if kwargs:
                try:
                    return CameraOpticsSpec(**kwargs)
                except (TypeError, ValueError):
                    continue
    return None


def _strip_subtitles(text: str, forbidden: Sequence[str]) -> str:
    cleaned = str(text or "")
    for line in forbidden:
        s = line.strip()
        if len(s) >= 2 and s in cleaned:
            cleaned = cleaned.replace(s, " ")
    return " ".join(cleaned.split())


def discover_local_keyframe_models(search_dirs: Sequence[Path | str] = ()) -> list[dict[str, Any]]:
    """Scan local HF cache (`local_files_only=True`) and explicit dirs for keyframe weights."""
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    if _module_available("huggingface_hub"):
        try:
            import huggingface_hub  # type: ignore[import-not-found]

            snap_fn = getattr(huggingface_hub, "snapshot_download", None)
        except (ImportError, OSError):
            snap_fn = None
        if callable(snap_fn):
            for repo_id, family in _HF_KEYFRAME_REPOS:
                try:
                    cached = snap_fn(repo_id, local_files_only=True)
                except (OSError, ValueError, RuntimeError):
                    continue
                if not cached:
                    continue
                p = Path(str(cached))
                key = str(p.resolve()) if p.exists() else str(p)
                if key not in seen:
                    seen.add(key)
                    found.append({"path": str(p), "kind": family, "repo_id": repo_id, "source": "hf_cache", "format": "diffusers_dir"})

    for root in (Path(d) for d in search_dirs):
        if not root.is_dir():
            continue
        try:
            entries = sorted(root.rglob("*"), key=lambda item: str(item).lower())
        except OSError:
            continue
        for item in entries:
            if not item.is_file() or item.suffix.lower() not in (".gguf", ".safetensors"):
                continue
            family = _infer_model_family(item.name)
            if family is None:
                continue
            key = str(item.resolve())
            if key not in seen:
                seen.add(key)
                found.append({"path": str(item), "kind": family, "source": "local_dir", "format": item.suffix.lower().lstrip(".")})
    return found


def build_keyframe_prompt_text(ir: Any) -> str:
    """Compile Stage 1 keyframe prompt with ColorScript, optics, sheet guard & no subtitles."""
    blocks = list(getattr(ir, "blocks", None) or ())
    block0 = blocks[0] if blocks else None
    shot0, cs0 = _extract_shot0_entries(ir)
    forbidden = [str(getattr(blk, "dialogue_zh", "") or "").strip() for blk in blocks if str(getattr(blk, "dialogue_zh", "") or "").strip()]
    parts: list[str] = []
    concept = _strip_subtitles(str(getattr(ir, "physical_concept", "") or ""), forbidden)
    if concept:
        parts.append(f"Keyframe illustration: {concept}.")
    staging = shot0.get("staging")
    if isinstance(staging, Mapping):
        bits = [_strip_subtitles(str(staging.get(k) or ""), forbidden) for k in ("foreground_occluder", "midground_action", "background_story_payoff")]
        bits = [b for b in bits if b]
        if bits:
            parts.append(f"Staging planes: {'; '.join(bits)}.")
    color_bits = [f"{lbl} {cs0[key]}" for key, lbl in (("palette_name", "palette"), ("dominant_hex", "dominant"), ("accent_hex", "accent"), ("shadow_hex", "shadow")) if str(cs0.get(key) or "").strip()]
    if cs0.get("key_temp_k") is not None:
        color_bits.append(f"key light {int(cs0['key_temp_k'])}K")
    if color_bits:
        parts.append(f"ColorScript: {', '.join(color_bits)}.")
    optics = _extract_camera_optics(ir, shot0, block0)
    if optics is not None:
        parts.append(compile_optics_prompt_clause(optics))
    else:
        framing = str(shot0.get("shot_scale") or (getattr(block0, "camera_framing", "") if block0 is not None else "") or "MS").strip()
        focal_mm = shot0.get("focal_mm") if shot0.get("focal_mm") is not None else (getattr(block0, "focal_length_mm", None) if block0 is not None else None)
        parts.append(f"ShotDesign: {framing} framing, {int(focal_mm)}mm lens." if focal_mm is not None else f"ShotDesign: {framing} framing.")
    parts.append(compile_reference_sheet_guard(preserve_headroom=True))
    parts.append(_SUBTITLE_EXCLUSION_CLAUSE)
    return _strip_subtitles(" ".join(p.strip() for p in parts if p.strip()), forbidden)


def build_negative_prompt_text(ir: Any) -> str:
    blocks = list(getattr(ir, "blocks", None) or ())
    base = str(getattr(blocks[0], "negative_prompt_safe", "") or "").strip() if blocks else ""
    if not base:
        return _DEFAULT_NEGATIVE_PROMPT
    low = base.lower()
    extras = [tok for tok in ("subtitles", "captions", "speech bubbles", "text overlays") if tok not in low]
    return f"{base}, {', '.join(extras)}" if extras else base


def build_netayume_comfy_keyframe_workflow(
    *,
    positive_prompt: str,
    negative_prompt: str = _DEFAULT_NEGATIVE_PROMPT,
    seed: int = 20266101,
    width: int = 1344,
    height: int = 768,
    steps: int = 28,
    cfg: float = 4.5,
    shift: float = 6.0,
    sampler_name: str = "res_multistep",
    scheduler: str = "linear_quadratic",
    system_prompt: str = "superior",
    unet_name: str = "NetaYumev4_unet-Q8_0.gguf",
    clip_name: str = "gemma_2_2b_fp16.safetensors",
    vae_name: str = "FLUX_Anime_VAE_B2.safetensors",
    filename_prefix: str = "koma_stage1/netayume_v4",
) -> dict[str, dict[str, Any]]:
    """Build pure-stdlib ComfyUI API graph for Stage 1 NetaYume-Lumina-Image-2.0 v4 keyframes."""
    pos_str = str(positive_prompt or "").strip()
    if not pos_str:
        raise ValueError("positive_prompt must be non-empty.")
    w_i, h_i = int(width), int(height)
    if w_i <= 0 or h_i <= 0 or w_i % 16 != 0 or h_i % 16 != 0:
        raise ValueError(f"Lumina2 dimensions must be positive multiples of 16, got {width}x{height}.")
    if system_prompt not in ("superior", "alignment"):
        raise ValueError(f"CLIPTextEncodeLumina2 system_prompt must be 'superior' or 'alignment', got {system_prompt!r}.")
    steps_i, cfg_f, shift_f = int(steps), float(cfg), float(shift)
    if steps_i < 1 or not (math.isfinite(cfg_f) and cfg_f >= 0.0 and math.isfinite(shift_f) and shift_f > 0.0):
        raise ValueError("Invalid steps, cfg, or shift.")
    unet_node = (
        {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": str(unet_name)}}
        if str(unet_name).lower().endswith(".gguf")
        else {"class_type": "UNETLoader", "inputs": {"unet_name": str(unet_name), "weight_dtype": "default"}}
    )
    wf: dict[str, dict[str, Any]] = {
        "1": unet_node,
        "2": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": shift_f}},
        "3": {"class_type": "RenormCFG", "inputs": {"model": ["2", 0], "cfg_trunc": 100.0, "renorm_cfg": 1.0}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": str(clip_name), "type": "lumina2", "device": "default"}},
        "5": {"class_type": "CLIPTextEncodeLumina2", "inputs": {"system_prompt": system_prompt, "user_prompt": pos_str, "clip": ["4", 0]}},
        "6": {"class_type": "CLIPTextEncodeLumina2", "inputs": {"system_prompt": system_prompt, "user_prompt": str(negative_prompt), "clip": ["4", 0]}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w_i, "height": h_i, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["3", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0], "seed": int(seed), "steps": steps_i, "cfg": cfg_f, "sampler_name": str(sampler_name), "scheduler": str(scheduler), "denoise": 1.0}},
        "9": {"class_type": "VAELoader", "inputs": {"vae_name": str(vae_name)}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["9", 0]}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": str(filename_prefix)}},
    }
    json.dumps(wf, ensure_ascii=False, allow_nan=False)
    return wf


__all__ = [
    "_extract_shot0_entries",
    "_infer_model_family",
    "_module_available",
    "build_keyframe_prompt_text",
    "build_negative_prompt_text",
    "build_netayume_comfy_keyframe_workflow",
    "discover_local_keyframe_models",
]
