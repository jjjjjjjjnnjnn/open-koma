"""Native in-process Stage 1 keyframe executor backed by local diffusers pipelines.

Zero top-level torch, diffusers, transformers, PIL, cv2, or onnxruntime imports.
Never issues network calls: all Hugging Face cache probes and pipeline loads use
`local_files_only=True`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import gc
import importlib.util
from pathlib import Path
import sys
import tempfile
from typing import Any

from koma_h3.contracts import CameraOpticsSpec, StageExecutionReport
from koma_h3.runtime.native_vram_stage import NativeExecutionPolicy
from koma_h3.wish_brain.shot_director import (
    compile_optics_prompt_clause,
    compile_reference_sheet_guard,
)

_HF_KEYFRAME_REPOS: tuple[tuple[str, str], ...] = (
    ("duongve/NetaYume-Lumina-Image-2.0", "lumina2"),
    ("Tongyi-MAI/Z-Image-Turbo", "z_image"),
    ("stabilityai/stable-diffusion-xl-base-1.0", "sdxl"),
)

_LOCAL_MODEL_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("netayume", "lumina2"),
    ("lumina", "lumina2"),
    ("z-image", "z_image"),
    ("z_image", "z_image"),
    ("zimage", "z_image"),
    ("sdxl", "sdxl"),
)

_SUBTITLE_EXCLUSION_CLAUSE = (
    "No subtitles, no captions, no speech bubbles, no text overlays, no watermark."
)

_DEFAULT_NEGATIVE_PROMPT = (
    "blurry deformed hands, extra fingers, duplicate mole, washed out haze, "
    "subtitles, captions, speech bubbles, text overlays, watermark"
)


def _module_available(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    return importlib.util.find_spec(name) is not None


def _infer_model_family(path_or_name: Path | str) -> str | None:
    low = str(path_or_name or "").lower()
    for token, family in _LOCAL_MODEL_KEYWORDS:
        if token in low:
            return family
    return None


def _extract_shot0_entries(ir: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_list = getattr(ir, "color_script", None) or ()
    if not raw_list:
        return {}, {}
    first = raw_list[0]
    if not isinstance(first, Mapping):
        return {}, {}
    nested = first.get("color_script")
    if isinstance(nested, Mapping):
        return dict(first), dict(nested)
    return dict(first), dict(first)


def _extract_camera_optics(ir: Any, shot0: Mapping[str, Any], block0: Any) -> CameraOpticsSpec | None:
    candidates = [
        shot0.get("camera_optics") if shot0 else None,
        getattr(block0, "camera_optics", None) if block0 is not None else None,
        getattr(ir, "camera_optics", None),
    ]
    valid_fields = {
        "focal_length_mm",
        "sensor_width_mm",
        "subject_distance_m",
        "framing",
        "perspective_behavior",
        "camera_movement",
        "aperture_f_stop",
    }
    for cand in candidates:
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


class NativeDiffusersKeyframeExecutor:
    """Atomic Stage 1 keyframe executor running local diffusers models strictly in-process."""

    def __init__(
        self,
        *,
        policy: NativeExecutionPolicy | None = None,
        model_path: Path | str | None = None,
        search_dirs: Sequence[Path | str] | None = None,
        _pipeline_factory: Any | None = None,
    ) -> None:
        self.policy = policy if policy is not None else NativeExecutionPolicy()
        if model_path is not None:
            self.policy.assert_no_external_url(str(model_path))
            self._model_path: Path | None = Path(model_path)
        else:
            self._model_path = None
        self._search_dirs: tuple[Path, ...] = tuple(Path(d) for d in (search_dirs or ()))
        self._pipeline_factory = _pipeline_factory

    def discover_local_keyframe_models(
        self,
        search_dirs: Sequence[Path | str] | None = None,
    ) -> list[dict[str, Any]]:
        """Scan local HF cache and explicit directories for keyframe weights without network access."""
        found: list[dict[str, Any]] = []
        seen: set[str] = set()

        # Local HF cache probe (strictly local_files_only=True).
        if _module_available("huggingface_hub"):
            try:
                import huggingface_hub  # type: ignore[import-not-found]

                snap_fn = getattr(huggingface_hub, "snapshot_download", None)
                if callable(snap_fn):
                    for repo_id, family in _HF_KEYFRAME_REPOS:
                        try:
                            cached = snap_fn(repo_id, local_files_only=True)
                        except Exception:
                            continue
                        if not cached:
                            continue
                        p = Path(str(cached))
                        key = str(p.resolve()) if p.exists() else str(p)
                        if key in seen:
                            continue
                        seen.add(key)
                        found.append({
                            "path": str(p),
                            "kind": family,
                            "repo_id": repo_id,
                            "source": "hf_cache",
                            "format": "diffusers_dir",
                        })
            except Exception:
                pass

        # Explicit local directory scan for .gguf / .safetensors checkpoints.
        dirs_to_scan: list[Path] = list(self._search_dirs)
        if search_dirs is not None:
            dirs_to_scan.extend(Path(d) for d in search_dirs)
        for root in dirs_to_scan:
            if not root.is_dir():
                continue
            try:
                entries = sorted(root.rglob("*"), key=lambda item: str(item).lower())
            except OSError:
                continue
            for item in entries:
                if not item.is_file():
                    continue
                suffix = item.suffix.lower()
                if suffix not in (".gguf", ".safetensors"):
                    continue
                family = _infer_model_family(item.name)
                if family is None:
                    continue
                key = str(item.resolve())
                if key in seen:
                    continue
                seen.add(key)
                found.append({
                    "path": str(item),
                    "kind": family,
                    "source": "local_dir",
                    "format": suffix.lstrip("."),
                })

        return found

    def build_keyframe_prompt(self, ir: Any) -> str:
        """Compile Stage 1 keyframe prompt with ColorScript, ShotDesign, optics, and sheet guard.

        Dialogue subtitles and text overlays are strictly excluded from image generation prompts.
        """
        blocks = list(getattr(ir, "blocks", None) or ())
        block0 = blocks[0] if blocks else None
        shot0, cs0 = _extract_shot0_entries(ir)

        forbidden_subtitles: list[str] = []
        for blk in blocks:
            dlg = str(getattr(blk, "dialogue_zh", "") or "").strip()
            if dlg:
                forbidden_subtitles.append(dlg)

        parts: list[str] = []

        # Core visual scene context (stripped of any dialogue subtitle text).
        concept = _strip_subtitles(str(getattr(ir, "physical_concept", "") or ""), forbidden_subtitles)
        if concept:
            parts.append(f"Keyframe illustration: {concept}.")

        staging = shot0.get("staging")
        if isinstance(staging, Mapping):
            fg = _strip_subtitles(str(staging.get("foreground_occluder") or ""), forbidden_subtitles)
            mg = _strip_subtitles(str(staging.get("midground_action") or ""), forbidden_subtitles)
            bg = _strip_subtitles(str(staging.get("background_story_payoff") or ""), forbidden_subtitles)
            stage_bits = [b for b in (fg, mg, bg) if b]
            if stage_bits:
                parts.append(f"Staging planes: {'; '.join(stage_bits)}.")

        # ColorScript palette & dominant hex.
        palette_name = str(cs0.get("palette_name") or "").strip()
        dominant_hex = str(cs0.get("dominant_hex") or "").strip()
        accent_hex = str(cs0.get("accent_hex") or "").strip()
        shadow_hex = str(cs0.get("shadow_hex") or "").strip()
        color_bits: list[str] = []
        if palette_name:
            color_bits.append(f"palette {palette_name}")
        if dominant_hex:
            color_bits.append(f"dominant {dominant_hex}")
        if accent_hex:
            color_bits.append(f"accent {accent_hex}")
        if shadow_hex:
            color_bits.append(f"shadow {shadow_hex}")
        key_temp = cs0.get("key_temp_k")
        if key_temp is not None:
            color_bits.append(f"key light {int(key_temp)}K")
        if color_bits:
            parts.append(f"ColorScript: {', '.join(color_bits)}.")

        # Optics clause (if CameraOpticsSpec present on shot 0) or ShotDesign framing & lens.
        optics_spec = _extract_camera_optics(ir, shot0, block0)
        if optics_spec is not None:
            parts.append(compile_optics_prompt_clause(optics_spec))
        else:
            framing = str(
                shot0.get("shot_scale")
                or (getattr(block0, "camera_framing", "") if block0 is not None else "")
                or "MS"
            ).strip()
            focal_mm = shot0.get("focal_mm")
            if focal_mm is None and block0 is not None:
                focal_mm = getattr(block0, "focal_length_mm", None)
            if focal_mm is not None:
                parts.append(f"ShotDesign: {framing} framing, {int(focal_mm)}mm lens.")
            else:
                parts.append(f"ShotDesign: {framing} framing.")

        # Reference-sheet anti-leak guard.
        parts.append(compile_reference_sheet_guard(preserve_headroom=True))

        # Final subtitle/text exclusion directive.
        parts.append(_SUBTITLE_EXCLUSION_CLAUSE)

        joined = _strip_subtitles(" ".join(p.strip() for p in parts if p.strip()), forbidden_subtitles)
        return joined

    def _build_negative_prompt(self, ir: Any) -> str:
        blocks = list(getattr(ir, "blocks", None) or ())
        base = str(getattr(blocks[0], "negative_prompt_safe", "") or "").strip() if blocks else ""
        if not base:
            return _DEFAULT_NEGATIVE_PROMPT
        low = base.lower()
        extras = [tok for tok in ("subtitles", "captions", "speech bubbles", "text overlays") if tok not in low]
        return f"{base}, {', '.join(extras)}" if extras else base

    def _load_diffusers_pipeline(self, resolved_path: Path, family: str, torch_mod: Any) -> tuple[Any, str]:
        import diffusers  # type: ignore[import-not-found]

        pipe_attr = {
            "lumina2": "Lumina2Pipeline",
            "z_image": "ZImagePipeline",
            "sdxl": "StableDiffusionXLPipeline",
        }.get(family, "StableDiffusionXLPipeline")
        pipe_cls = getattr(diffusers, pipe_attr, None)
        if pipe_cls is None:
            return None, f"missing_pipeline_class: {pipe_attr}"

        cuda_ok = bool(getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available())
        dtype = torch_mod.bfloat16 if cuda_ok else torch_mod.float32
        suffix = resolved_path.suffix.lower()

        if suffix == ".gguf":
            qcfg_cls = getattr(diffusers, "GGUFQuantizationConfig", None)
            from_single = getattr(pipe_cls, "from_single_file", None)
            if qcfg_cls is None or not callable(from_single):
                return None, f"gguf_loading_unsupported_for: {pipe_attr}"
            qcfg = qcfg_cls(compute_dtype=dtype)
            pipe = from_single(
                str(resolved_path),
                quantization_config=qcfg,
                torch_dtype=dtype,
                local_files_only=True,
            )
            return pipe, ""
        if suffix == ".safetensors":
            from_single = getattr(pipe_cls, "from_single_file", None)
            if not callable(from_single):
                return None, f"single_file_loading_unsupported_for: {pipe_attr}"
            pipe = from_single(
                str(resolved_path),
                torch_dtype=dtype,
                local_files_only=True,
            )
            return pipe, ""

        pipe = pipe_cls.from_pretrained(
            str(resolved_path),
            torch_dtype=dtype,
            local_files_only=True,
        )
        return pipe, ""

    def execute_keyframe(
        self,
        ir: Any,
        *,
        out_dir: Path | None = None,
        dry_run: bool = True,
        model_path: Path | str | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int = 8,
        seed: int = 42,
    ) -> StageExecutionReport:
        raw_model: Path | str | None = model_path if model_path is not None else self._model_path
        if raw_model is not None:
            self.policy.assert_no_external_url(str(raw_model))

        eff_w = int(width if width is not None else getattr(ir, "width", 1280))
        eff_h = int(height if height is not None else getattr(ir, "height", 720))
        eff_steps = max(1, int(steps))
        eff_seed = int(seed)

        _shot0, cs0 = _extract_shot0_entries(ir)
        compiled_prompt = self.build_keyframe_prompt(ir)
        discovered = self.discover_local_keyframe_models()

        keyframe_plan = {
            "backend_mode": "native_diffusers_keyframe",
            "width": eff_w,
            "height": eff_h,
            "target_width": int(getattr(ir, "target_width", eff_w)),
            "target_height": int(getattr(ir, "target_height", eff_h)),
            "primary_palette": str(cs0.get("palette_name") or ""),
            "dominant_hex": str(cs0.get("dominant_hex") or ""),
            "active_props": list((getattr(ir, "story_script", None) or {}).get("active_props") or ()),
            "steps": eff_steps,
            "seed": eff_seed,
            "subtitles_excluded": True,
            "dry_run": bool(dry_run),
        }

        if dry_run:
            return StageExecutionReport(
                stage_id="stage_1_keyframe",
                status="plan_only",
                backend_id="native_diffusers_keyframe",
                artifacts={
                    "keyframe_plan": keyframe_plan,
                    "compiled_prompt": compiled_prompt,
                    "discovered_models": discovered,
                },
                metrics={"pixels_rendered": 0, "zero_http_daemons": True},
                error="",
            )

        resolved_path: Path | None
        if raw_model is not None:
            resolved_path = Path(raw_model)
        elif discovered:
            resolved_path = Path(str(discovered[0]["path"]))
        else:
            resolved_path = None

        torch_mod: Any = None
        pipe: Any = None
        if self._pipeline_factory is None:
            missing = [dep for dep in ("torch", "diffusers") if not _module_available(dep)]
            if missing:
                return StageExecutionReport(
                    stage_id="stage_1_keyframe",
                    status="blocked_dependency",
                    backend_id="native_diffusers_keyframe",
                    artifacts={
                        "keyframe_plan": keyframe_plan,
                        "compiled_prompt": compiled_prompt,
                        "discovered_models": discovered,
                    },
                    metrics={"pixels_rendered": 0, "zero_http_daemons": True},
                    error=f"missing_dependency: {', '.join(missing)}",
                )
            if resolved_path is None or not resolved_path.exists():
                err = (
                    f"model_path_not_found: {resolved_path}"
                    if resolved_path is not None
                    else "no_local_keyframe_model_found"
                )
                return StageExecutionReport(
                    stage_id="stage_1_keyframe",
                    status="blocked_dependency",
                    backend_id="native_diffusers_keyframe",
                    artifacts={
                        "keyframe_plan": keyframe_plan,
                        "compiled_prompt": compiled_prompt,
                        "discovered_models": discovered,
                    },
                    metrics={"pixels_rendered": 0, "zero_http_daemons": True},
                    error=err,
                )

        family = _infer_model_family(resolved_path) if resolved_path is not None else "sdxl"
        family = family or "sdxl"
        negative_prompt = self._build_negative_prompt(ir)
        out_root = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="koma_keyframe_"))
        out_root.mkdir(parents=True, exist_ok=True)
        out_file = out_root / "keyframe_s01.png"

        peak_mib = 0.0
        try:
            if self._pipeline_factory is not None:
                pipe = self._pipeline_factory(
                    model_path=str(resolved_path) if resolved_path is not None else "",
                    family=family,
                    local_files_only=True,
                )
            else:
                import torch as _torch  # type: ignore[import-not-found]

                torch_mod = _torch
                assert resolved_path is not None
                pipe, load_err = self._load_diffusers_pipeline(resolved_path, family, torch_mod)
                if pipe is None:
                    return StageExecutionReport(
                        stage_id="stage_1_keyframe",
                        status="blocked_dependency",
                        backend_id="native_diffusers_keyframe",
                        artifacts={
                            "keyframe_plan": keyframe_plan,
                            "compiled_prompt": compiled_prompt,
                            "discovered_models": discovered,
                        },
                        metrics={"pixels_rendered": 0, "zero_http_daemons": True},
                        error=load_err or "diffusers_pipeline_unavailable",
                    )

            if hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            vae = getattr(pipe, "vae", None)
            if vae is not None and hasattr(vae, "enable_tiling"):
                vae.enable_tiling()

            generator: Any = None
            cuda_ok = bool(torch_mod is not None and getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available())
            if torch_mod is not None:
                if cuda_ok:
                    torch_mod.cuda.reset_peak_memory_stats()
                gen_device = "cuda" if cuda_ok else "cpu"
                generator = torch_mod.Generator(device=gen_device).manual_seed(eff_seed)

            output = pipe(
                prompt=compiled_prompt,
                negative_prompt=negative_prompt,
                width=eff_w,
                height=eff_h,
                num_inference_steps=eff_steps,
                generator=generator,
            )
            image = output.images[0]
            image.save(str(out_file))

            if cuda_ok:
                peak_mib = round(float(torch_mod.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
        finally:
            if pipe is not None:
                del pipe
            gc.collect()
            if torch_mod is not None and getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()

        return StageExecutionReport(
            stage_id="stage_1_keyframe",
            status="executed_in_process",
            backend_id="native_diffusers_keyframe",
            artifacts={
                "keyframe_plan": keyframe_plan,
                "compiled_prompt": compiled_prompt,
                "discovered_models": discovered,
                "output_path": str(out_file),
            },
            metrics={
                "pixels_rendered": int(eff_w * eff_h),
                "width": eff_w,
                "height": eff_h,
                "torch_peak_alloc_mib": peak_mib,
                "zero_http_daemons": True,
            },
            error="",
        )


__all__ = [
    "NativeDiffusersKeyframeExecutor",
]
