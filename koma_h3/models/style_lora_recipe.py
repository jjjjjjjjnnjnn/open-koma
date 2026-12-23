"""Clean-room style LoRA dataset auditor and training recipe compiler.

Uses only Python stdlib, NumPy, and Pillow (zero ``torch`` dependency).
All emitted paths and reports are relative POSIX placeholders with zero local
OS user paths or PII literals.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

SUPPORTED_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
SUPPORTED_CAPTION_EXTS = (".txt", ".caption")
SKIP_DIRS = frozenset({"__pycache__", ".git", ".ipynb_checkpoints"})

SUPPORTED_FAMILIES = ("minimax_h3", "wan22_apache", "z_image_turbo")
SUPPORTED_TRAINERS = ("musubi_tuner", "ai_toolkit", "kohya_ss")

GENERIC_TRIGGER_TOKENS = frozenset({
    "style",
    "anime",
    "image",
    "video",
    "lora",
    "art",
    "cel",
    "test",
    "demo",
    "default",
    "model",
})

FORBIDDEN_AI_PLASTIC_TERMS: tuple[str, ...] = (
    "3d glossy",
    "plastic skin",
    "glossy plastic",
    "unreal engine",
    "octane render",
    "photorealistic cgi",
    "over-rendered",
    "ai plastic",
    "rainbow latent soup",
    "pure white blowout",
    "neon cyberpunk glow",
    "floating hologram",
    "stock sunrise",
    "black bars",
    "dark vignette",
    "muddy shadows",
)

TRIGGER_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{2,47}$")
LOCAL_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[/\\]{1,2}[^\s,;\"']+|file:///[A-Za-z0-9_.:/-]+|(?:/[Uu]sers|/home)/[A-Za-z0-9_.-]+)"
)
CN_PHONE_RE = re.compile(r"\b(?:1[3-9]\d{9})\b")

FAMILY_SPECS: dict[str, dict[str, Any]] = {
    "minimax_h3": {
        "display_name": "MiniMax-H3 (Ref2VA / FL2VA)",
        "weight_license": "MiniMax-H3 Community License",
        "is_apache_only": False,
        "modality": "video",
        "base_model_hint": "MiniMaxAI/MiniMax-H3",
        "frame_rule": "17k+5 (use 1-frame still buckets for pure style images)",
        "target_modules": ("qkv_proj", "out_proj", "fc1", "fc2"),
        "bucket_step": 32,
        "res_8gb": (768, 448),
        "res_16gb": (960, 544),
        "res_24gb": (1280, 720),
        "frames_8gb": 49,
        "frames_16gb": 65,
        "frames_24gb": 81,
        "blocks_to_swap_8gb": 16,
        "blocks_to_swap_16gb": 8,
        "blocks_to_swap_24gb": 0,
        "recommended_trainers": ("musubi_tuner", "ai_toolkit"),
    },
    "wan22_apache": {
        "display_name": "Wan 2.2 (Apache-2.0 TI2V-5B / I2V)",
        "weight_license": "Apache-2.0",
        "is_apache_only": True,
        "modality": "video",
        "base_model_hint": "Wan-AI/Wan2.2-TI2V-5B",
        "frame_rule": "4n+1",
        "target_modules": ("q", "k", "v", "o", "ffn.0", "ffn.2"),
        "bucket_step": 16,
        "res_8gb": (832, 480),
        "res_16gb": (1024, 576),
        "res_24gb": (1280, 704),
        "frames_8gb": 49,
        "frames_16gb": 65,
        "frames_24gb": 81,
        "blocks_to_swap_8gb": 16,
        "blocks_to_swap_16gb": 6,
        "blocks_to_swap_24gb": 0,
        "recommended_trainers": ("musubi_tuner", "ai_toolkit", "kohya_ss"),
    },
    "z_image_turbo": {
        "display_name": "Z-Image-Turbo (Apache-2.0 Still Keyframe DiT)",
        "weight_license": "Apache-2.0",
        "is_apache_only": True,
        "modality": "image",
        "base_model_hint": "Tongyi-MAI/Z-Image-Turbo",
        "frame_rule": "still_image (1 frame)",
        "target_modules": ("to_q", "to_k", "to_v", "to_out.0", "w1", "w2", "w3"),
        "bucket_step": 16,
        "res_8gb": (1024, 1024),
        "res_16gb": (1024, 1024),
        "res_24gb": (1024, 1024),
        "frames_8gb": 1,
        "frames_16gb": 1,
        "frames_24gb": 1,
        "blocks_to_swap_8gb": 8,
        "blocks_to_swap_16gb": 0,
        "blocks_to_swap_24gb": 0,
        "recommended_trainers": ("ai_toolkit", "kohya_ss", "musubi_tuner"),
    },
}


def _validate_trigger_token(trigger_token: str) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not isinstance(trigger_token, str):
        return False, ["trigger_token must be a string"]
    tok = trigger_token.strip()
    if not tok:
        return False, ["trigger_token is empty"]
    if LOCAL_PATH_RE.search(tok):
        errors.append("trigger_token contains a local filesystem path")
    if CN_PHONE_RE.search(tok):
        errors.append("trigger_token matches phone-number PII pattern")
    if not TRIGGER_TOKEN_RE.match(tok):
        errors.append(
            "trigger_token must be 3-48 ASCII chars matching ^[A-Za-z][A-Za-z0-9_]{2,47}$"
        )
    if tok.lower() in GENERIC_TRIGGER_TOKENS:
        errors.append(f"trigger_token '{tok}' is too generic; pick a unique token")
    tok_space = tok.lower().replace("_", " ")
    for term in FORBIDDEN_AI_PLASTIC_TERMS:
        if term in tok_space:
            errors.append(f"trigger_token contains forbidden AI-plastic term '{term}'")
    return (len(errors) == 0), errors


def _compute_dhash64(img: Any) -> int:
    from PIL import Image

    gray = img.convert("L").resize((9, 8), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def _hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _aspect_bucket(width: int, height: int) -> str:
    ratio = width / max(1, height)
    if ratio < 0.9:
        return "portrait"
    if ratio > 1.1:
        return "landscape"
    return "square"


def _border_luma_stats(rgb: np.ndarray, border_px: int) -> tuple[float, float, float]:
    h, w, _ = rgb.shape
    bp = max(1, min(border_px, h // 4 if h >= 4 else 1, w // 4 if w >= 4 else 1))
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    top = luma[:bp, :].reshape(-1)
    bottom = luma[-bp:, :].reshape(-1)
    if h > 2 * bp:
        left = luma[bp:-bp, :bp].reshape(-1)
        right = luma[bp:-bp, -bp:].reshape(-1)
        ring = np.concatenate([top, bottom, left, right])
    else:
        ring = np.concatenate([top, bottom])
    return (
        round(float(ring.mean()), 3),
        round(float(ring.min()), 3),
        round(float(ring.max()), 3),
    )


def _palette_metrics(rgb: np.ndarray) -> tuple[float, float, int, np.ndarray]:
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    luma_std = float(luma.std())
    rgb_std = float(rgb.std(axis=(0, 1)).mean())
    q = (rgb.astype(np.uint16) >> 4)
    codes = (q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2]
    unique_4bit = int(np.unique(codes).size)
    # Compact hue histogram (12 bins on saturated pixels) for dataset diversity
    rf = rgb.astype(np.float32) / 255.0
    cmax = rf.max(axis=2)
    cmin = rf.min(axis=2)
    delta = cmax - cmin
    sat_mask = delta > 0.12
    hist = np.zeros(12, dtype=np.float64)
    if np.any(sat_mask):
        r = rf[..., 0][sat_mask]
        g = rf[..., 1][sat_mask]
        b = rf[..., 2][sat_mask]
        d = delta[sat_mask]
        mx = cmax[sat_mask]
        hue = np.zeros_like(d)
        m_r = mx == r
        m_g = (~m_r) & (mx == g)
        m_b = (~m_r) & (~m_g)
        hue[m_r] = ((g[m_r] - b[m_r]) / d[m_r]) % 6.0
        hue[m_g] = ((b[m_g] - r[m_g]) / d[m_g]) + 2.0
        hue[m_b] = ((r[m_b] - g[m_b]) / d[m_b]) + 4.0
        bins = np.clip((hue * 2.0).astype(np.int32), 0, 11)
        counts = np.bincount(bins, minlength=12)
        hist = counts.astype(np.float64)
    return luma_std, rgb_std, unique_4bit, hist


def _find_caption_path(image_path: Path) -> Path | None:
    for ext in SUPPORTED_CAPTION_EXTS:
        cand = image_path.with_suffix(ext)
        if cand.is_file():
            return cand
    return None


def _contains_trigger(caption_text: str, trigger_token: str) -> bool:
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(trigger_token)}(?![A-Za-z0-9_])")
    return bool(pat.search(caption_text))


def audit_style_dataset(
    dataset_dir: str | Path,
    trigger_token: str,
    min_images: int = 12,
    max_images: int = 40,
    *,
    border_px: int = 4,
    border_luma_blowout_min: float = 245.0,
    border_luma_mean_max: float = 215.0,
    near_dup_hamming_max: int = 6,
    min_short_edge: int = 512,
    min_palette_luma_std: float = 12.0,
    min_unique_colors_4bit: int = 8,
) -> dict[str, Any]:
    """Audit a local style-LoRA training dataset without importing ``torch``.

    Checks image count bounds, resolution/aspect coverage, dHash near-duplicates,
    border-luma blowout halos, palette variance, caption presence, and trigger /
    AI-plastic / local-path / PII hygiene.
    """
    if min_images < 1 or max_images < min_images:
        raise ValueError(f"Invalid image count bounds: min={min_images}, max={max_images}")

    root = Path(dataset_dir)
    dataset_label = root.name or "dataset"
    errors: list[str] = []
    warnings: list[str] = []

    tok_ok, tok_errors = _validate_trigger_token(trigger_token)
    errors.extend(tok_errors)
    clean_tok = trigger_token.strip() if isinstance(trigger_token, str) else ""

    if not root.exists() or not root.is_dir():
        errors.append("dataset_dir does not exist or is not a directory")
        return {
            "schema_version": "1.0",
            "pass": False,
            "dataset_label": dataset_label,
            "trigger_token": clean_tok,
            "trigger_token_valid": tok_ok,
            "image_count": 0,
            "min_images": min_images,
            "max_images": max_images,
            "errors": errors,
            "warnings": warnings,
            "aspect_coverage": {"portrait": 0, "square": 0, "landscape": 0},
            "resolution_stats": {},
            "near_duplicate_pairs": [],
            "border_blowout_images": [],
            "low_palette_images": [],
            "blank_frame_images": [],
            "limited_palette_advisory_images": [],
            "low_resolution_images": [],
            "palette_stats": {},
            "caption_stats": {},
            "images": [],
        }

    image_paths = sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and not any(part in SKIP_DIRS for part in p.relative_to(root).parts)
        and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    )

    image_count = len(image_paths)
    if image_count < min_images:
        errors.append(f"image_count {image_count} < min_images {min_images}")
    elif image_count > max_images:
        errors.append(f"image_count {image_count} > max_images {max_images}")

    aspect_counts = {"portrait": 0, "square": 0, "landscape": 0}
    widths: list[int] = []
    heights: list[int] = []
    short_edges: list[int] = []
    luma_stds: list[float] = []
    rgb_stds: list[float] = []
    unique_color_counts: list[int] = []
    total_hue_hist = np.zeros(12, dtype=np.float64)
    dhashes: list[tuple[str, int]] = []

    border_blowout_images: list[str] = []
    blank_frame_images: list[str] = []
    limited_palette_advisory_images: list[str] = []
    low_resolution_images: list[str] = []
    missing_captions: list[str] = []
    empty_captions: list[str] = []
    missing_trigger_captions: list[str] = []
    forbidden_term_hits: list[dict[str, Any]] = []
    local_path_hits: list[str] = []
    pii_phone_hits: list[str] = []
    unreadable_images: list[str] = []
    image_records: list[dict[str, Any]] = []

    for img_path in image_paths:
        rel_name = img_path.relative_to(root).as_posix()
        try:
            from PIL import Image

            with Image.open(img_path) as im:
                rgb_im = im.convert("RGB")
                width, height = rgb_im.size
                rgb = np.asarray(rgb_im, dtype=np.uint8)
                dhash_val = _compute_dhash64(rgb_im)
        except Exception as exc:
            unreadable_images.append(rel_name)
            errors.append(f"unreadable image '{rel_name}': {type(exc).__name__}")
            continue

        short_edge = min(width, height)
        bucket = _aspect_bucket(width, height)
        aspect_counts[bucket] += 1
        widths.append(width)
        heights.append(height)
        short_edges.append(short_edge)
        dhashes.append((rel_name, dhash_val))

        is_low_res = short_edge < min_short_edge
        if is_low_res:
            low_resolution_images.append(rel_name)

        b_mean, b_min, b_max = _border_luma_stats(rgb, border_px=border_px)
        is_border_blowout = (b_mean >= border_luma_mean_max) or (b_min >= border_luma_blowout_min)
        if is_border_blowout:
            border_blowout_images.append(rel_name)

        l_std, r_std, uniq_4b, hue_hist = _palette_metrics(rgb)
        luma_stds.append(l_std)
        rgb_stds.append(r_std)
        unique_color_counts.append(uniq_4b)
        total_hue_hist += hue_hist
        # Blank / near-flat frames (luma_std below floor) are hard errors. A frame with
        # real tonal contrast but few 4-bit colors is legitimate flat-cel art: advisory only.
        is_blank_frame = bool(l_std < min_palette_luma_std)
        is_limited_palette = (not is_blank_frame) and bool(uniq_4b < min_unique_colors_4bit)
        if is_blank_frame:
            blank_frame_images.append(rel_name)
        if is_limited_palette:
            limited_palette_advisory_images.append(rel_name)

        cap_path = _find_caption_path(img_path)
        has_caption = cap_path is not None
        cap_has_trigger = False
        cap_forbidden: list[str] = []
        cap_has_path = False
        cap_has_phone = False
        if not has_caption:
            missing_captions.append(rel_name)
        else:
            try:
                cap_text = cap_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                errors.append(f"caption for '{rel_name}' is not valid UTF-8")
                cap_text = ""
            stripped = cap_text.strip()
            if not stripped:
                empty_captions.append(rel_name)
            else:
                if clean_tok and _contains_trigger(stripped, clean_tok):
                    cap_has_trigger = True
                else:
                    missing_trigger_captions.append(rel_name)
                low_text = stripped.lower()
                for term in FORBIDDEN_AI_PLASTIC_TERMS:
                    if term in low_text:
                        cap_forbidden.append(term)
                if cap_forbidden:
                    forbidden_term_hits.append({"image": rel_name, "terms": cap_forbidden})
                if LOCAL_PATH_RE.search(stripped):
                    cap_has_path = True
                    local_path_hits.append(rel_name)
                if CN_PHONE_RE.search(stripped):
                    cap_has_phone = True
                    pii_phone_hits.append(rel_name)

        image_records.append({
            "rel_path": rel_name,
            "width": width,
            "height": height,
            "short_edge": short_edge,
            "aspect_ratio": round(width / max(1, height), 4),
            "aspect_bucket": bucket,
            "dhash64_hex": f"{dhash_val:016x}",
            "border_luma_mean": b_mean,
            "border_luma_min": b_min,
            "border_luma_max": b_max,
            "border_blowout": is_border_blowout,
            "luma_std": round(l_std, 3),
            "rgb_std": round(r_std, 3),
            "unique_colors_4bit": uniq_4b,
            "low_palette": is_blank_frame,
            "blank_frame": is_blank_frame,
            "limited_palette_advisory": is_limited_palette,
            "low_resolution": is_low_res,
            "caption_present": has_caption,
            "caption_has_trigger": cap_has_trigger,
            "caption_forbidden_terms": cap_forbidden,
            "caption_has_local_path": cap_has_path,
            "caption_has_pii_phone": cap_has_phone,
        })

    near_duplicate_pairs: list[dict[str, Any]] = []
    for i in range(len(dhashes)):
        name_a, hash_a = dhashes[i]
        for j in range(i + 1, len(dhashes)):
            name_b, hash_b = dhashes[j]
            dist = _hamming_distance(hash_a, hash_b)
            if dist <= near_dup_hamming_max:
                near_duplicate_pairs.append({"a": name_a, "b": name_b, "hamming": dist})

    if near_duplicate_pairs:
        errors.append(
            f"detected {len(near_duplicate_pairs)} near-duplicate pair(s) (hamming <= {near_dup_hamming_max})"
        )
    if border_blowout_images:
        errors.append(f"border_luma blowout detected in {len(border_blowout_images)} image(s)")
    # Backward-compatible alias: `low_palette_images` lists the hard-failing blank frames.
    low_palette_images = list(blank_frame_images)
    if blank_frame_images:
        errors.append(f"low palette variance / blank frame detected in {len(blank_frame_images)} image(s)")
    if limited_palette_advisory_images:
        warnings.append(
            f"limited_palette_advisory: {len(limited_palette_advisory_images)} image(s) have fewer than "
            f"{min_unique_colors_4bit} 4-bit colors but sufficient tonal contrast; this is typical of flat cel "
            "art, so review a contact sheet to confirm they are intentional rather than degenerate"
        )
    if low_resolution_images:
        errors.append(f"low resolution (short_edge < {min_short_edge}px) in {len(low_resolution_images)} image(s)")
    if missing_captions:
        errors.append(f"missing captions for {len(missing_captions)} image(s)")
    if empty_captions:
        errors.append(f"empty captions for {len(empty_captions)} image(s)")
    if missing_trigger_captions and tok_ok:
        errors.append(f"trigger_token '{clean_tok}' missing from {len(missing_trigger_captions)} caption(s)")
    if forbidden_term_hits:
        errors.append(f"forbidden AI-plastic term(s) found in {len(forbidden_term_hits)} caption(s)")
    if local_path_hits:
        errors.append(f"hardcoded local path(s) found in {len(local_path_hits)} caption(s)")
    if pii_phone_hits:
        errors.append(f"phone-number PII pattern found in {len(pii_phone_hits)} caption(s)")

    nonzero_buckets = sum(1 for v in aspect_counts.values() if v > 0)
    if image_count >= min_images and nonzero_buckets < 2:
        warnings.append("single aspect bucket only; consider mixing portrait/landscape/square plates")

    resolution_stats: dict[str, Any] = {}
    if widths:
        resolution_stats = {
            "min_width": min(widths),
            "max_width": max(widths),
            "min_height": min(heights),
            "max_height": max(heights),
            "min_short_edge": min(short_edges),
            "median_short_edge": float(np.median(short_edges)),
            "buckets_covered": nonzero_buckets,
        }

    hue_entropy = 0.0
    hist_sum = float(total_hue_hist.sum())
    if hist_sum > 0.0:
        probs = total_hue_hist / hist_sum
        hue_entropy = float(-sum(p * math.log2(p) for p in probs if p > 0.0))

    palette_stats: dict[str, Any] = {}
    if luma_stds:
        palette_stats = {
            "mean_luma_std": round(float(np.mean(luma_stds)), 3),
            "min_luma_std": round(float(np.min(luma_stds)), 3),
            "mean_rgb_std": round(float(np.mean(rgb_stds)), 3),
            "mean_unique_colors_4bit": round(float(np.mean(unique_color_counts)), 2),
            "hue_entropy_bits": round(hue_entropy, 3),
            "hue_entropy_max_bits": round(math.log2(12), 3),
        }
        if hue_entropy < 1.2 and image_count >= min_images:
            warnings.append(f"low dataset hue diversity ({hue_entropy:.2f} bits < 1.20)")

    caption_stats = {
        "captioned_count": len(image_records) - len(missing_captions),
        "missing_captions": missing_captions,
        "empty_captions": empty_captions,
        "missing_trigger_captions": missing_trigger_captions,
        "forbidden_term_hits": forbidden_term_hits,
        "local_path_hits": local_path_hits,
        "pii_phone_hits": pii_phone_hits,
    }

    return {
        "schema_version": "1.0",
        "pass": len(errors) == 0,
        "dataset_label": dataset_label,
        "trigger_token": clean_tok,
        "trigger_token_valid": tok_ok,
        "image_count": image_count,
        "unreadable_images": unreadable_images,
        "min_images": min_images,
        "max_images": max_images,
        "errors": errors,
        "warnings": warnings,
        "aspect_coverage": aspect_counts,
        "resolution_stats": resolution_stats,
        "near_duplicate_pairs": near_duplicate_pairs,
        "border_blowout_images": border_blowout_images,
        "low_palette_images": low_palette_images,
        "blank_frame_images": blank_frame_images,
        "limited_palette_advisory_images": limited_palette_advisory_images,
        "low_resolution_images": low_resolution_images,
        "palette_stats": palette_stats,
        "caption_stats": caption_stats,
        "images": image_records,
    }


def _select_vram_tier(vram_tier_gb: float) -> str:
    if vram_tier_gb <= 0:
        raise ValueError(f"vram_tier_gb must be positive; got {vram_tier_gb}")
    if vram_tier_gb <= 12.0:
        return "8gb"
    if vram_tier_gb < 20.0:
        return "16gb"
    return "24gb"


def _render_toml(data: dict[str, Any]) -> str:
    lines: list[str] = []
    scalar_items = [(k, v) for k, v in data.items() if not isinstance(v, dict)]
    dict_items = [(k, v) for k, v in data.items() if isinstance(v, dict)]
    for key, val in scalar_items:
        lines.append(f"{key} = {_toml_value(val)}")
    for section, table in dict_items:
        if lines:
            lines.append("")
        lines.append(f"[{section}]")
        for key, val in table.items():
            lines.append(f"{key} = {_toml_value(val)}")
    return "\n".join(lines) + "\n"


def _toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    if isinstance(val, str):
        return json.dumps(val, ensure_ascii=False, allow_nan=False)
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in val) + "]"
    return json.dumps(str(val), ensure_ascii=False, allow_nan=False)


def _render_yaml(data: dict[str, Any], indent: int = 0) -> str:
    pad = " " * indent
    lines: list[str] = []
    for key, val in data.items():
        if isinstance(val, dict):
            lines.append(f"{pad}{key}:")
            lines.append(_render_yaml(val, indent + 2).rstrip("\n"))
        elif isinstance(val, (list, tuple)):
            lines.append(f"{pad}{key}:")
            for item in val:
                if isinstance(item, dict):
                    first = True
                    for ik, iv in item.items():
                        prefix = f"{pad}  - " if first else f"{pad}    "
                        lines.append(f"{prefix}{ik}: {_yaml_scalar(iv)}")
                        first = False
                else:
                    lines.append(f"{pad}  - {_yaml_scalar(item)}")
        else:
            lines.append(f"{pad}{key}: {_yaml_scalar(val)}")
    return "\n".join(lines) + "\n"


def _yaml_scalar(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    return json.dumps(str(val), ensure_ascii=False, allow_nan=False)


def compile_lora_training_recipe(
    target_family: str,
    vram_tier_gb: float,
    trigger_token: str,
    dataset_summary: dict[str, Any],
    trainer: str = "musubi_tuner",
) -> dict[str, Any]:
    """Compile a trainer config for style LoRA fine-tuning (zero ``torch``).

    Supports ``minimax_h3``, ``wan22_apache``, and ``z_image_turbo`` across
    8 GB (``rank=16``, fp8, ``blocks_to_swap``, ``gradient_checkpointing=True``),
    16 GB, and 24 GB+ (``rank=32``, ``bf16``) VRAM tiers for ``musubi_tuner``,
    ``ai_toolkit``, and ``kohya_ss``.
    """
    fam_key = str(target_family).strip().lower()
    if fam_key not in FAMILY_SPECS:
        raise ValueError(
            f"Unsupported target_family '{target_family}'; expected one of {SUPPORTED_FAMILIES}"
        )
    tr_key = str(trainer).strip().lower()
    if tr_key not in SUPPORTED_TRAINERS:
        raise ValueError(
            f"Unsupported trainer '{trainer}'; expected one of {SUPPORTED_TRAINERS}"
        )
    if not isinstance(dataset_summary, dict):
        raise TypeError("dataset_summary must be a dict")

    tok_ok, tok_errors = _validate_trigger_token(trigger_token)
    if not tok_ok:
        raise ValueError("Invalid trigger_token: " + "; ".join(tok_errors))
    clean_tok = trigger_token.strip()

    tier = _select_vram_tier(float(vram_tier_gb))
    spec = FAMILY_SPECS[fam_key]
    image_count = max(1, int(dataset_summary.get("image_count") or 12))
    dataset_ready = bool(dataset_summary.get("pass", False))
    audit_errors = list(dataset_summary.get("errors") or [])
    audit_warnings = list(dataset_summary.get("warnings") or [])
    if tr_key not in spec["recommended_trainers"]:
        audit_warnings.append(
            f"trainer '{tr_key}' is supported via generic template; recommended for "
            f"{fam_key}: {list(spec['recommended_trainers'])}"
        )

    if tier == "8gb":
        rank = 16
        alpha = 16
        precision = "fp8"
        mixed_precision = "bf16"
        grad_ckpt = True
        blocks_to_swap = int(spec["blocks_to_swap_8gb"])
        batch_size = 1
        grad_accum = 4
        width, height = spec["res_8gb"]
        target_frames = int(spec["frames_8gb"])
        optimizer = "adamw8bit"
        lr = 1e-4
    elif tier == "16gb":
        rank = 24
        alpha = 24
        precision = "bf16"
        mixed_precision = "bf16"
        grad_ckpt = True
        blocks_to_swap = int(spec["blocks_to_swap_16gb"])
        batch_size = 1
        grad_accum = 2
        width, height = spec["res_16gb"]
        target_frames = int(spec["frames_16gb"])
        optimizer = "adamw8bit"
        lr = 1e-4
    else:
        rank = 32
        alpha = 32
        precision = "bf16"
        mixed_precision = "bf16"
        grad_ckpt = False
        blocks_to_swap = int(spec["blocks_to_swap_24gb"])
        batch_size = 2 if spec["modality"] == "image" else 1
        grad_accum = 2
        width, height = spec["res_24gb"]
        target_frames = int(spec["frames_24gb"])
        optimizer = "adamw8bit"
        lr = 1.2e-4

    # Aim ~1,200 optimizer steps total across the curated style plates
    effective_batch = max(1, batch_size * grad_accum)
    steps_per_epoch = max(1, math.ceil(image_count / effective_batch))
    epochs = max(6, min(40, math.ceil(1200 / (steps_per_epoch * 4))))

    rel_dataset_dir = f"./datasets/{clean_tok}"
    rel_output_dir = f"./outputs/{clean_tok}_{fam_key}_{tier}"
    output_name = f"{clean_tok}_{fam_key}_r{rank}"

    hyperparams = {
        "rank": rank,
        "network_alpha": alpha,
        "precision": precision,
        "mixed_precision": mixed_precision,
        "gradient_checkpointing": grad_ckpt,
        "blocks_to_swap": blocks_to_swap,
        "optimizer": optimizer,
        "learning_rate": lr,
        "lr_scheduler": "cosine_with_restarts",
        "lr_warmup_ratio": 0.05,
        "train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "max_train_epochs": epochs,
        "resolution": [width, height],
        "target_frames": target_frames,
        "bucket_step": spec["bucket_step"],
        "cache_latents_to_disk": True,
        "cache_text_encoder_outputs_to_disk": True,
        "target_modules": list(spec["target_modules"]),
        "save_every_n_epochs": max(2, epochs // 4),
    }

    if tr_key == "musubi_tuner":
        config_format = "toml"
        trainer_config: dict[str, Any] = {
            "general": {
                "target_family": fam_key,
                "output_dir": rel_output_dir,
                "output_name": output_name,
                "mixed_precision": mixed_precision,
                "fp8_base": precision == "fp8",
                "gradient_checkpointing": grad_ckpt,
                "blocks_to_swap": blocks_to_swap,
                "cache_latents_to_disk": True,
                "cache_text_encoder_outputs_to_disk": True,
                "save_precision": "bf16",
                "save_every_n_epochs": hyperparams["save_every_n_epochs"],
            },
            "network": {
                "network_module": "networks.lora",
                "network_dim": rank,
                "network_alpha": alpha,
                "target_modules": list(spec["target_modules"]),
            },
            "optimizer": {
                "optimizer_type": optimizer,
                "learning_rate": lr,
                "lr_scheduler": "cosine_with_restarts",
                "lr_warmup_ratio": 0.05,
                "max_train_epochs": epochs,
            },
            "dataset": {
                "dataset_dir": rel_dataset_dir,
                "caption_extension": ".txt",
                "trigger_token": clean_tok,
                "resolution": [width, height],
                "target_frames": target_frames,
                "frame_rule": spec["frame_rule"],
                "batch_size": batch_size,
                "gradient_accumulation_steps": grad_accum,
                "enable_bucket": True,
                "bucket_reso_steps": spec["bucket_step"],
            },
        }
        rendered_config = _render_toml(trainer_config)
    elif tr_key == "ai_toolkit":
        config_format = "yaml"
        trainer_config = {
            "job": "extension",
            "config": {
                "name": output_name,
                "output_folder": rel_output_dir,
                "device": "cuda:0",
                "model": {
                    "name_or_path": spec["base_model_hint"],
                    "quantize": precision == "fp8",
                    "dtype": precision,
                    "blocks_to_swap": blocks_to_swap,
                },
                "network": {
                    "type": "lora",
                    "linear": rank,
                    "linear_alpha": alpha,
                    "target_modules": list(spec["target_modules"]),
                },
                "train": {
                    "batch_size": batch_size,
                    "gradient_accumulation_steps": grad_accum,
                    "epochs": epochs,
                    "optimizer": optimizer,
                    "lr": lr,
                    "dtype": mixed_precision,
                    "gradient_checkpointing": grad_ckpt,
                    "cache_latents_to_disk": True,
                    "cache_text_encoder_outputs_to_disk": True,
                },
                "datasets": [
                    {
                        "folder_path": rel_dataset_dir,
                        "caption_ext": "txt",
                        "trigger_word": clean_tok,
                        "resolution": [width, height],
                        "num_frames": target_frames,
                    }
                ],
            },
        }
        rendered_config = _render_yaml(trainer_config)
    else:
        config_format = "toml"
        trainer_config = {
            "model_arguments": {
                "target_family": fam_key,
                "pretrained_model_hint": spec["base_model_hint"],
                "mixed_precision": mixed_precision,
                "fp8_base": precision == "fp8",
            },
            "network_arguments": {
                "network_module": "networks.lora",
                "network_dim": rank,
                "network_alpha": alpha,
                "target_modules": list(spec["target_modules"]),
            },
            "training_arguments": {
                "output_dir": rel_output_dir,
                "output_name": output_name,
                "train_batch_size": batch_size,
                "gradient_accumulation_steps": grad_accum,
                "max_train_epochs": epochs,
                "optimizer_type": optimizer,
                "learning_rate": lr,
                "gradient_checkpointing": grad_ckpt,
                "blocks_to_swap": blocks_to_swap,
                "cache_latents_to_disk": True,
                "cache_text_encoder_outputs_to_disk": True,
                "save_model_as": "safetensors",
            },
            "dataset_arguments": {
                "train_data_dir": rel_dataset_dir,
                "caption_extension": ".txt",
                "trigger_token": clean_tok,
                "resolution": f"{width},{height}",
                "enable_bucket": True,
                "bucket_reso_steps": spec["bucket_step"],
            },
        }
        rendered_config = _render_toml(trainer_config)

    return {
        "schema_version": "1.0",
        "target_family": fam_key,
        "family_display_name": spec["display_name"],
        "weight_license": spec["weight_license"],
        "is_apache_only": spec["is_apache_only"],
        "trainer": tr_key,
        "vram_tier": tier,
        "vram_tier_gb": float(vram_tier_gb),
        "trigger_token": clean_tok,
        "dataset_ready": dataset_ready,
        "dataset_image_count": image_count,
        "audit_errors": audit_errors,
        "audit_warnings": audit_warnings,
        "paths": {
            "dataset_dir": rel_dataset_dir,
            "output_dir": rel_output_dir,
            "output_name": output_name,
        },
        "hyperparams": hyperparams,
        "config_format": config_format,
        "trainer_config": trainer_config,
        "rendered_config": rendered_config,
    }


REQUIRED_TURNAROUND_VIEWS: tuple[str, ...] = (
    "front",
    "three_quarter",
    "side_profile",
    "back",
)
_VIEW_ALIASES: dict[str, str] = {
    "front": "front",
    "frontal": "front",
    "three_quarter": "three_quarter",
    "three-quarter": "three_quarter",
    "3/4": "three_quarter",
    "3q": "three_quarter",
    "side_profile": "side_profile",
    "side": "side_profile",
    "profile": "side_profile",
    "back": "back",
    "rear": "back",
}
_NON_NEUTRAL_LIGHT_TOKENS: tuple[str, ...] = (
    "neon",
    "dramatic",
    "chiaroscuro",
    "harsh",
    "backlit",
    "colored_gel",
    "strobe",
    "sunset_rim",
    "colored",
)


def audit_turnaround_sheet_set(
    records: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    min_expressions: int = 2,
) -> dict[str, Any]:
    """Audit character turnaround sheet records for views, expressions, light, and 1x/2x/3x thumbnails."""
    present_views: set[str] = set()
    expressions: set[str] = set()
    issues: list[str] = []
    warnings: list[str] = []
    light_ok = True
    scale_flags: dict[str, bool] = {"1x": True, "2x": True, "3x": True}
    saw_thumb_info = False

    if not records:
        return {
            "valid": False,
            "record_count": 0,
            "required_views": list(REQUIRED_TURNAROUND_VIEWS),
            "present_views": [],
            "missing_views": list(REQUIRED_TURNAROUND_VIEWS),
            "expression_count": 0,
            "expressions": [],
            "expression_coverage_ok": False,
            "neutral_studio_light_ok": False,
            "thumbnail_legibility_ok": False,
            "thumbnail_scales": {"1x": False, "2x": False, "3x": False},
            "issues": ["empty_turnaround_record_set"],
            "warnings": [],
        }

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            issues.append(f"record_{idx}_not_dict")
            continue
        raw_view = str(rec.get("view") or "").strip().lower()
        canonical = _VIEW_ALIASES.get(raw_view, raw_view)
        if canonical:
            present_views.add(canonical)
        else:
            issues.append(f"record_{idx}_missing_view")

        expr_single = str(rec.get("expression") or "").strip()
        if expr_single:
            expressions.add(expr_single.lower())
        expr_multi = rec.get("expressions")
        if isinstance(expr_multi, (list, tuple)):
            for e in expr_multi:
                txt = str(e or "").strip()
                if txt:
                    expressions.add(txt.lower())

        # Check neutral studio lighting contract.
        if "neutral_studio_light" in rec and not bool(rec["neutral_studio_light"]):
            light_ok = False
            issues.append(f"record_{idx}_non_neutral_light_flag")
        lighting_txt = str(rec.get("lighting") or rec.get("lighting_mode") or "").strip().lower()
        if lighting_txt and any(tok in lighting_txt for tok in _NON_NEUTRAL_LIGHT_TOKENS):
            light_ok = False
            issues.append(f"record_{idx}_non_neutral_lighting:{lighting_txt}")

        # Check 1x / 2x / 3x thumbnail legibility flags.
        thumb_map = rec.get("thumbnail_legibility")
        if isinstance(thumb_map, dict):
            saw_thumb_info = True
            for sc in ("1x", "2x", "3x"):
                if sc in thumb_map and not bool(thumb_map[sc]):
                    scale_flags[sc] = False
                    issues.append(f"record_{idx}_thumb_{sc}_illegible")
        for sc in ("1x", "2x", "3x"):
            key = f"thumb_{sc}_legible"
            if key in rec:
                saw_thumb_info = True
                if not bool(rec[key]):
                    scale_flags[sc] = False
                    issues.append(f"record_{idx}_thumb_{sc}_illegible")

    missing_views = [v for v in REQUIRED_TURNAROUND_VIEWS if v not in present_views]
    for mv in missing_views:
        issues.append(f"missing_view:{mv}")

    expr_ok = len(expressions) >= max(1, int(min_expressions))
    if not expr_ok:
        issues.append(f"insufficient_expressions:{len(expressions)}<{max(1, int(min_expressions))}")

    if not saw_thumb_info:
        scale_flags = {"1x": False, "2x": False, "3x": False}
        warnings.append("thumbnail_legibility_flags_missing")
    thumb_ok = saw_thumb_info and all(scale_flags.values())

    return {
        "valid": len(missing_views) == 0 and expr_ok and light_ok and thumb_ok and not issues,
        "record_count": len(records),
        "required_views": list(REQUIRED_TURNAROUND_VIEWS),
        "present_views": sorted(present_views),
        "missing_views": missing_views,
        "expression_count": len(expressions),
        "expressions": sorted(expressions),
        "expression_coverage_ok": expr_ok,
        "neutral_studio_light_ok": light_ok,
        "thumbnail_legibility_ok": thumb_ok,
        "thumbnail_scales": scale_flags,
        "issues": issues,
        "warnings": warnings,
    }
