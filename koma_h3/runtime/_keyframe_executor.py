"""Native in-process Stage 1 diffusers keyframe executor and asset hashing (Apache-2.0)."""

from __future__ import annotations

from collections.abc import Sequence
import gc
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

from koma_h3.contracts_types import StageExecutionReport
from koma_h3.runtime._keyframe_prompts import (
    _extract_shot0_entries,
    _infer_model_family,
    _module_available,
    build_keyframe_prompt_text,
    build_negative_prompt_text,
    discover_local_keyframe_models,
)
from koma_h3.runtime.native_vram_stage import NativeExecutionPolicy

_MEDIA_EXTENSIONS: frozenset[str] = frozenset({
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp",
    ".mp4", ".mov", ".webm", ".mkv", ".avi",
})
_SKIP_HASH_DIRS: frozenset[str] = frozenset({".git", "__pycache__", "node_modules", ".venv", "venv"})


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

    def discover_local_keyframe_models(self, search_dirs: Sequence[Path | str] | None = None) -> list[dict[str, Any]]:
        dirs: list[Path | str] = list(self._search_dirs)
        if search_dirs is not None:
            dirs.extend(search_dirs)
        return discover_local_keyframe_models(dirs)

    def build_keyframe_prompt(self, ir: Any) -> str:
        return build_keyframe_prompt_text(ir)

    def _build_negative_prompt(self, ir: Any) -> str:
        return build_negative_prompt_text(ir)

    def _load_diffusers_pipeline(self, resolved_path: Path, family: str, torch_mod: Any) -> tuple[Any, str]:
        import diffusers  # type: ignore[import-not-found]

        pipe_attr = {"lumina2": "Lumina2Pipeline", "z_image": "ZImagePipeline", "sdxl": "StableDiffusionXLPipeline"}.get(family, "StableDiffusionXLPipeline")
        pipe_cls = getattr(diffusers, pipe_attr, None)
        if pipe_cls is None:
            return None, f"missing_pipeline_class: {pipe_attr}"
        cuda_ok = bool(getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available())
        dtype = torch_mod.bfloat16 if cuda_ok else torch_mod.float32
        suffix = resolved_path.suffix.lower()
        if suffix == ".gguf":
            qcfg_cls, from_single = getattr(diffusers, "GGUFQuantizationConfig", None), getattr(pipe_cls, "from_single_file", None)
            if qcfg_cls is None or not callable(from_single):
                return None, f"gguf_loading_unsupported_for: {pipe_attr}"
            return from_single(str(resolved_path), quantization_config=qcfg_cls(compute_dtype=dtype), torch_dtype=dtype, local_files_only=True), ""
        if suffix == ".safetensors":
            from_single = getattr(pipe_cls, "from_single_file", None)
            if not callable(from_single):
                return None, f"single_file_loading_unsupported_for: {pipe_attr}"
            return from_single(str(resolved_path), torch_dtype=dtype, local_files_only=True), ""
        return pipe_cls.from_pretrained(str(resolved_path), torch_dtype=dtype, local_files_only=True), ""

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
        raw_model = model_path if model_path is not None else self._model_path
        if raw_model is not None:
            self.policy.assert_no_external_url(str(raw_model))
        eff_w = int(width if width is not None else getattr(ir, "width", 1280))
        eff_h = int(height if height is not None else getattr(ir, "height", 720))
        eff_steps, eff_seed = max(1, int(steps)), int(seed)
        _shot0, cs0 = _extract_shot0_entries(ir)
        compiled_prompt = self.build_keyframe_prompt(ir)
        discovered = self.discover_local_keyframe_models()
        keyframe_plan = {
            "backend_mode": "native_diffusers_keyframe", "width": eff_w, "height": eff_h,
            "target_width": int(getattr(ir, "target_width", eff_w)), "target_height": int(getattr(ir, "target_height", eff_h)),
            "primary_palette": str(cs0.get("palette_name") or ""), "dominant_hex": str(cs0.get("dominant_hex") or ""),
            "active_props": list((getattr(ir, "story_script", None) or {}).get("active_props") or ()),
            "steps": eff_steps, "seed": eff_seed, "subtitles_excluded": True, "dry_run": bool(dry_run),
        }
        if dry_run:
            return StageExecutionReport(
                stage_id="stage_1_keyframe", status="plan_only", backend_id="native_diffusers_keyframe",
                artifacts={"keyframe_plan": keyframe_plan, "compiled_prompt": compiled_prompt, "discovered_models": discovered},
                metrics={"pixels_rendered": 0, "zero_http_daemons": True}, error="",
            )

        resolved_path = Path(raw_model) if raw_model is not None else (Path(str(discovered[0]["path"])) if discovered else None)
        if self._pipeline_factory is None:
            missing = [dep for dep in ("torch", "diffusers") if not _module_available(dep)]
            if missing:
                return StageExecutionReport(
                    stage_id="stage_1_keyframe", status="blocked_dependency", backend_id="native_diffusers_keyframe",
                    artifacts={"keyframe_plan": keyframe_plan, "compiled_prompt": compiled_prompt, "discovered_models": discovered},
                    metrics={"pixels_rendered": 0, "zero_http_daemons": True}, error=f"missing_dependency: {', '.join(missing)}",
                )
            if resolved_path is None or not resolved_path.exists():
                err = f"model_path_not_found: {resolved_path}" if resolved_path is not None else "no_local_keyframe_model_found"
                return StageExecutionReport(
                    stage_id="stage_1_keyframe", status="blocked_dependency", backend_id="native_diffusers_keyframe",
                    artifacts={"keyframe_plan": keyframe_plan, "compiled_prompt": compiled_prompt, "discovered_models": discovered},
                    metrics={"pixels_rendered": 0, "zero_http_daemons": True}, error=err,
                )

        family = (_infer_model_family(resolved_path) if resolved_path is not None else None) or "sdxl"
        out_root = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="koma_keyframe_"))
        out_root.mkdir(parents=True, exist_ok=True)
        out_file = out_root / "keyframe_s01.png"
        torch_mod: Any = None
        pipe: Any = None
        peak_mib = 0.0
        try:
            if self._pipeline_factory is not None:
                pipe = self._pipeline_factory(model_path=str(resolved_path) if resolved_path is not None else "", family=family, local_files_only=True)
            else:
                import torch as _torch  # type: ignore[import-not-found]

                torch_mod = _torch
                assert resolved_path is not None
                pipe, load_err = self._load_diffusers_pipeline(resolved_path, family, torch_mod)
                if pipe is None:
                    return StageExecutionReport(
                        stage_id="stage_1_keyframe", status="blocked_dependency", backend_id="native_diffusers_keyframe",
                        artifacts={"keyframe_plan": keyframe_plan, "compiled_prompt": compiled_prompt, "discovered_models": discovered},
                        metrics={"pixels_rendered": 0, "zero_http_daemons": True}, error=load_err or "diffusers_pipeline_unavailable",
                    )
            if hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            vae = getattr(pipe, "vae", None)
            if vae is not None and hasattr(vae, "enable_tiling"):
                vae.enable_tiling()
            cuda_ok = bool(torch_mod is not None and getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available())
            generator = None
            if torch_mod is not None:
                if cuda_ok:
                    torch_mod.cuda.reset_peak_memory_stats()
                generator = torch_mod.Generator(device="cuda" if cuda_ok else "cpu").manual_seed(eff_seed)
            pipe(prompt=compiled_prompt, negative_prompt=self._build_negative_prompt(ir), width=eff_w, height=eff_h, num_inference_steps=eff_steps, generator=generator).images[0].save(str(out_file))
            if cuda_ok:
                peak_mib = round(float(torch_mod.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
        finally:
            if pipe is not None:
                del pipe
            gc.collect()
            if torch_mod is not None and getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()

        return StageExecutionReport(
            stage_id="stage_1_keyframe", status="executed_in_process", backend_id="native_diffusers_keyframe",
            artifacts={"keyframe_plan": keyframe_plan, "compiled_prompt": compiled_prompt, "discovered_models": discovered, "output_path": str(out_file)},
            metrics={"pixels_rendered": int(eff_w * eff_h), "width": eff_w, "height": eff_h, "torch_peak_alloc_mib": peak_mib, "zero_http_daemons": True},
            error="",
        )


def _sha256_file_stream(path: Path, chunk_size: int = 65536) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_recycled_asset_hashes(repo_or_assets_dir: Path | str, *, extensions: Sequence[str] | None = None) -> dict[str, str]:
    """Return sorted `{sha256_hex: rel_posix_path}` for image/video files under `repo_or_assets_dir`."""
    root = Path(repo_or_assets_dir)
    if not root.exists():
        raise FileNotFoundError(f"Asset directory does not exist: {root}")
    ext_set = frozenset(str(e).lower() if str(e).startswith(".") else f".{str(e).lower()}" for e in extensions) if extensions is not None else _MEDIA_EXTENSIONS
    if root.is_file():
        return {} if root.suffix.lower() not in ext_set else {_sha256_file_stream(root): root.name}
    pairs: list[tuple[str, str]] = []
    for item in sorted(root.rglob("*"), key=lambda p: p.as_posix().lower()):
        if not item.is_file() or any(part in _SKIP_HASH_DIRS for part in item.relative_to(root).parts) or item.suffix.lower() not in ext_set:
            continue
        pairs.append((_sha256_file_stream(item), item.relative_to(root).as_posix()))
    out: dict[str, str] = {}
    for digest, rel_path in sorted(pairs, key=lambda pair: (pair[0], pair[1])):
        out.setdefault(digest, rel_path)
    json.dumps(out, ensure_ascii=False, allow_nan=False)
    return out


__all__ = ["NativeDiffusersKeyframeExecutor", "compute_recycled_asset_hashes"]
