"""Style-LoRA dataset auditor with lazy Pillow import and zero torch dependency (Apache-2.0)."""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from ._lora_specs import (
    CN_PHONE_RE,
    FORBIDDEN_AI_PLASTIC_TERMS,
    LOCAL_PATH_RE,
    SKIP_DIRS,
    SUPPORTED_CAPTION_EXTS,
    SUPPORTED_IMAGE_EXTS,
    _validate_trigger_token,
)


def _compute_dhash64(img: Any) -> int:
    # Keep Pillow strictly lazy so importing style_lora_recipe stays NumPy-only.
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


def _compute_luma(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def _border_luma_stats(rgb: np.ndarray, border_px: int, luma: np.ndarray | None = None) -> tuple[float, float, float]:
    h, w, _ = rgb.shape
    bp = max(1, min(border_px, h // 4 if h >= 4 else 1, w // 4 if w >= 4 else 1))
    luma_map = _compute_luma(rgb) if luma is None else luma
    top = luma_map[:bp, :].reshape(-1)
    bottom = luma_map[-bp:, :].reshape(-1)
    if h > 2 * bp:
        left = luma_map[bp:-bp, :bp].reshape(-1)
        right = luma_map[bp:-bp, -bp:].reshape(-1)
        ring = np.concatenate([top, bottom, left, right])
    else:
        ring = np.concatenate([top, bottom])
    return (
        round(float(ring.mean()), 3),
        round(float(ring.min()), 3),
        round(float(ring.max()), 3),
    )


def _palette_metrics(rgb: np.ndarray, luma: np.ndarray | None = None) -> tuple[float, float, int, np.ndarray]:
    luma_map = _compute_luma(rgb) if luma is None else luma
    luma_std = float(luma_map.std())
    rgb_std = float(rgb.std(axis=(0, 1)).mean())
    q = (rgb.astype(np.uint16) >> 4)
    codes = (q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2]
    unique_4bit = int(np.unique(codes).size)
    # Compact hue histogram (12 bins on saturated pixels) for dataset diversity.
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
        hist = np.bincount(bins, minlength=12).astype(np.float64)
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


def _audit_caption(
    img_path: Path,
    rel_name: str,
    clean_tok: str,
    errors: list[str],
) -> tuple[bool, bool, list[str], bool, bool, bool, bool]:
    cap_path = _find_caption_path(img_path)
    if cap_path is None:
        return False, False, [], False, False, True, False
    try:
        cap_text = cap_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        errors.append(f"caption for '{rel_name}' is not valid UTF-8")
        cap_text = ""
    stripped = cap_text.strip()
    if not stripped:
        return True, False, [], False, False, False, True
    has_trigger = bool(clean_tok and _contains_trigger(stripped, clean_tok))
    low_text = stripped.lower()
    cap_forbidden = [term for term in FORBIDDEN_AI_PLASTIC_TERMS if term in low_text]
    has_path = bool(LOCAL_PATH_RE.search(stripped))
    has_phone = bool(CN_PHONE_RE.search(stripped))
    return True, has_trigger, cap_forbidden, has_path, has_phone, False, False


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

        luma_map = _compute_luma(rgb)
        b_mean, b_min, b_max = _border_luma_stats(rgb, border_px=border_px, luma=luma_map)
        is_border_blowout = (b_mean >= border_luma_mean_max) or (b_min >= border_luma_blowout_min)
        if is_border_blowout:
            border_blowout_images.append(rel_name)

        l_std, r_std, uniq_4b, hue_hist = _palette_metrics(rgb, luma=luma_map)
        luma_stds.append(l_std)
        rgb_stds.append(r_std)
        unique_color_counts.append(uniq_4b)
        total_hue_hist += hue_hist
        # Blank/near-flat frames are hard errors; low 4-bit colors with real contrast are advisory only.
        is_blank_frame = bool(l_std < min_palette_luma_std)
        is_limited_palette = (not is_blank_frame) and bool(uniq_4b < min_unique_colors_4bit)
        if is_blank_frame:
            blank_frame_images.append(rel_name)
        if is_limited_palette:
            limited_palette_advisory_images.append(rel_name)

        (
            has_caption,
            cap_has_trigger,
            cap_forbidden,
            cap_has_path,
            cap_has_phone,
            is_missing_cap,
            is_empty_cap,
        ) = _audit_caption(img_path, rel_name, clean_tok, errors)
        if is_missing_cap:
            missing_captions.append(rel_name)
        elif is_empty_cap:
            empty_captions.append(rel_name)
        else:
            if not cap_has_trigger:
                missing_trigger_captions.append(rel_name)
            if cap_forbidden:
                forbidden_term_hits.append({"image": rel_name, "terms": cap_forbidden})
            if cap_has_path:
                local_path_hits.append(rel_name)
            if cap_has_phone:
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
