"""Offline-only HF cache / local directory model discovery and diffusers loader."""

from __future__ import annotations

from collections.abc import Sequence
import logging
from pathlib import Path
from typing import Any

from koma_h3.runtime.av_diffusion.utils import (
    _HF_LTX2_REPOS,
    _HF_WAN22_REPOS,
    _hf_cache_hub_dirs,
    _infer_video_family,
    check_module_available,
)

logger = logging.getLogger(__name__)


def _scan_dir_weights(root: Path, *, family: str, repo_id: str | None, source: str, seen: set[str], found: list[dict[str, Any]]) -> None:
    try:
        entries = sorted(root.rglob("*"), key=lambda item: str(item).lower())
    except OSError as exc:
        logger.debug("Skipping unreadable snapshot dir %s: %s", root, exc)
        return
    for item in entries:
        if not item.is_file() or item.name.lower().endswith(".incomplete"):
            continue
        suffix = item.suffix.lower()
        if suffix not in (".gguf", ".safetensors"):
            continue
        try:
            if item.stat().st_size <= 0:
                continue
        except OSError:
            continue
        fkey = str(item.resolve())
        if fkey in seen:
            continue
        seen.add(fkey)
        rec: dict[str, Any] = {
            "path": str(item),
            "family": family,
            "source": source,
            "format": suffix.lstrip("."),
            "local_files_only": True,
        }
        if repo_id is not None:
            rec["repo_id"] = repo_id
        found.append(rec)


def discover_local_video_models(
    *,
    enable_ltx2: bool = False,
    base_search_dirs: Sequence[Path] = (),
    search_dirs: Sequence[Path | str] | None = None,
) -> list[dict[str, Any]]:
    """Offline-only scan of HF cache (`local_files_only=True`) and local directories."""
    found: list[dict[str, Any]] = []
    seen: set[str] = set()

    repos: list[tuple[str, str]] = list(_HF_WAN22_REPOS)
    if enable_ltx2:
        repos.extend(_HF_LTX2_REPOS)

    hf_api_queried = False
    if check_module_available("huggingface_hub"):
        try:
            import huggingface_hub  # type: ignore[import-not-found]

            snap_fn = getattr(huggingface_hub, "snapshot_download", None)
            if callable(snap_fn):
                hf_api_queried = True
                for repo_id, family in repos:
                    try:
                        cached = snap_fn(repo_id, local_files_only=True)
                    except Exception as exc:
                        logger.debug("Offline HF cache miss for %s: %s", repo_id, exc)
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
                        "family": family,
                        "repo_id": repo_id,
                        "source": "hf_cache",
                        "format": "diffusers_dir",
                        "local_files_only": True,
                    })
                    if p.is_dir():
                        _scan_dir_weights(p, family=family, repo_id=repo_id, source="hf_cache", seen=seen, found=found)
        except Exception as exc:
            logger.warning("huggingface_hub offline probe failed: %s", exc)

    if not hf_api_queried:
        for hub_dir in _hf_cache_hub_dirs():
            for repo_id, family in repos:
                cache_folder = hub_dir / f"models--{repo_id.replace('/', '--')}" / "snapshots"
                if not cache_folder.is_dir():
                    continue
                try:
                    snap_dirs = sorted((d for d in cache_folder.iterdir() if d.is_dir()), key=lambda item: item.name)
                except OSError as exc:
                    logger.debug("Cannot iterate HF snapshots %s: %s", cache_folder, exc)
                    continue
                for snap in snap_dirs:
                    if (snap / "model_index.json").is_file():
                        key = str(snap.resolve())
                        if key not in seen:
                            seen.add(key)
                            found.append({
                                "path": str(snap),
                                "family": family,
                                "repo_id": repo_id,
                                "source": "hf_cache_dir",
                                "format": "diffusers_dir",
                                "local_files_only": True,
                            })
                    _scan_dir_weights(snap, family=family, repo_id=repo_id, source="hf_cache_dir", seen=seen, found=found)

    dirs_to_scan: list[Path] = list(base_search_dirs)
    if search_dirs is not None:
        dirs_to_scan.extend(Path(d) for d in search_dirs)
    for root in dirs_to_scan:
        if not root.is_dir():
            continue
        try:
            entries = sorted(root.rglob("*"), key=lambda item: str(item).lower())
        except OSError as exc:
            logger.debug("Skipping unreadable search dir %s: %s", root, exc)
            continue
        for item in entries:
            if not item.is_file() or item.name.lower().endswith(".incomplete"):
                continue
            suffix = item.suffix.lower()
            if suffix not in (".gguf", ".safetensors"):
                continue
            family = _infer_video_family(item.name)
            if family is None or (family == "ltx2" and not enable_ltx2):
                continue
            key = str(item.resolve())
            if key in seen:
                continue
            seen.add(key)
            found.append({
                "path": str(item),
                "family": family,
                "source": "local_dir",
                "format": suffix.lstrip("."),
                "local_files_only": True,
            })
    return found


def load_wan22_gguf_recipe(
    gguf_path: Path,
    base_dir: Path,
    torch_mod: Any,
    diffusers_mod: Any,
    *,
    init_image_path: Path | str | None = None,
    skip_text_encoder: bool = False,
) -> tuple[Any, str]:
    """Offline recipe for Wan2.2-TI2V-5B-Q4_K_M.gguf with companion diffusers dir."""
    want_i2v = bool(init_image_path is not None and str(init_image_path).strip())
    pipe_cls_name = "WanImageToVideoPipeline" if want_i2v else "WanPipeline"
    qcfg_cls = getattr(diffusers_mod, "GGUFQuantizationConfig", None)
    tr_cls = getattr(diffusers_mod, "WanTransformer3DModel", None)
    vae_cls = getattr(diffusers_mod, "AutoencoderKLWan", None)
    sched_cls = getattr(diffusers_mod, "UniPCMultistepScheduler", None)
    pipe_cls = getattr(diffusers_mod, pipe_cls_name, None)
    if None in (qcfg_cls, tr_cls, vae_cls, sched_cls, pipe_cls):
        return None, f"missing_wan22_gguf_recipe_classes:{pipe_cls_name}"

    import transformers  # type: ignore[import-not-found]

    tok_cls = getattr(transformers, "AutoTokenizer", None)
    umt5_cls = getattr(transformers, "UMT5EncoderModel", None)
    if tok_cls is None or (not skip_text_encoder and umt5_cls is None):
        return None, "missing_transformers_umt5_classes"

    cuda_ok = bool(getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available())
    bf16 = getattr(torch_mod, "bfloat16", getattr(torch_mod, "float32", None))
    fp32 = getattr(torch_mod, "float32", bf16)
    compute_dtype = bf16 if cuda_ok else fp32

    tokenizer = tok_cls.from_pretrained(str(base_dir), subfolder="tokenizer", local_files_only=True)
    text_encoder = (
        None
        if skip_text_encoder
        else umt5_cls.from_pretrained(
            str(base_dir),
            subfolder="text_encoder",
            torch_dtype=compute_dtype,
            local_files_only=True,
        )
    )
    vae = vae_cls.from_pretrained(str(base_dir), subfolder="vae", torch_dtype=fp32, local_files_only=True)
    scheduler = sched_cls.from_pretrained(str(base_dir), subfolder="scheduler", local_files_only=True)
    qcfg = qcfg_cls(compute_dtype=compute_dtype)
    try:
        transformer = tr_cls.from_single_file(
            str(gguf_path),
            config=str(base_dir),
            subfolder="transformer",
            quantization_config=qcfg,
            torch_dtype=compute_dtype,
            device="cpu",
            local_files_only=True,
        )
    except TypeError as exc:
        if "device" not in str(exc):
            raise
        transformer = tr_cls.from_single_file(
            str(gguf_path),
            config=str(base_dir),
            subfolder="transformer",
            quantization_config=qcfg,
            torch_dtype=compute_dtype,
            local_files_only=True,
        )
    pipe = pipe_cls(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        vae=vae,
        scheduler=scheduler,
        transformer=transformer,
        expand_timesteps=True,
    )
    return pipe, ""


def load_diffusers_pipeline(
    resolved_path: Path,
    family: str,
    torch_mod: Any,
    *,
    enable_ltx2: bool,
    resolve_wan_base_dir_fn: Any,
    init_image_path: Path | str | None = None,
    skip_text_encoder: bool = False,
) -> tuple[Any, str]:
    """Load an offline-only diffusers video pipeline."""
    import diffusers  # type: ignore[import-not-found]

    want_i2v = bool(init_image_path is not None and str(init_image_path).strip())
    if family == "wan22_ti2v_5b" and resolved_path.suffix.lower() == ".gguf":
        recipe_pipe_name = "WanImageToVideoPipeline" if want_i2v else "WanPipeline"
        has_recipe = all(
            getattr(diffusers, name, None) is not None
            for name in (
                recipe_pipe_name,
                "WanTransformer3DModel",
                "AutoencoderKLWan",
                "UniPCMultistepScheduler",
                "GGUFQuantizationConfig",
            )
        )
        if has_recipe:
            base_dir = resolve_wan_base_dir_fn()
            if base_dir is None:
                return None, "missing_companion_diffusers_dir: Wan-AI/Wan2.2-TI2V-5B-Diffusers"
            return load_wan22_gguf_recipe(
                resolved_path,
                base_dir,
                torch_mod,
                diffusers,
                init_image_path=init_image_path,
                skip_text_encoder=skip_text_encoder,
            )

    if family == "ltx2":
        if not enable_ltx2:
            return None, "ltx2_opt_in_required"
        pipe_candidates = ("LTX2ImageToVideoPipeline",)
    elif want_i2v:
        pipe_candidates = ("WanImageToVideoPipeline",)
    else:
        pipe_candidates = ("Wan22ImageToVideoModularPipeline", "WanImageToVideoPipeline")

    pipe_cls = None
    pipe_name = ""
    for cand in pipe_candidates:
        cls_obj = getattr(diffusers, cand, None)
        if cls_obj is not None:
            pipe_cls = cls_obj
            pipe_name = cand
            break
    if pipe_cls is None:
        return None, f"missing_pipeline_class: {'|'.join(pipe_candidates)}"

    cuda_ok = bool(getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available())
    dtype = torch_mod.bfloat16 if cuda_ok else torch_mod.float32
    suffix = resolved_path.suffix.lower()

    if suffix == ".gguf":
        qcfg_cls = getattr(diffusers, "GGUFQuantizationConfig", None)
        from_single = getattr(pipe_cls, "from_single_file", None)
        if qcfg_cls is None or not callable(from_single):
            return None, f"gguf_loading_unsupported_for: {pipe_name}"
        pipe = from_single(
            str(resolved_path),
            quantization_config=qcfg_cls(compute_dtype=dtype),
            torch_dtype=dtype,
            local_files_only=True,
        )
        return pipe, ""
    if suffix == ".safetensors":
        from_single = getattr(pipe_cls, "from_single_file", None)
        if not callable(from_single):
            return None, f"single_file_loading_unsupported_for: {pipe_name}"
        pipe = from_single(str(resolved_path), torch_dtype=dtype, local_files_only=True)
        return pipe, ""
    return pipe_cls.from_pretrained(str(resolved_path), torch_dtype=dtype, local_files_only=True), ""
