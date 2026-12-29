# SPDX-License-Identifier: Apache-2.0
"""v3 real-video authenticity gates and anti-stiffness prompt compiler (zero top-level heavy imports)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import PurePosixPath
import re
from typing import Any

__all__ = [
    "FORBIDDEN_FINAL_VIDEO_SOURCES", "REAL_VIDEO_DIFFUSION_BACKENDS",
    "audit_non_affine_interior_motion", "audit_video_provenance", "compile_anti_stiffness_video_prompt",
]

REAL_VIDEO_DIFFUSION_BACKENDS: frozenset[str] = frozenset({
    "minimax_h3_a2", "minimax_h3_a3", "minimax_h3_prefix_stream",
    "wan22_ti2v_5b", "wan22_i2v_a14b", "framepack_local",
    "google_flow_veo", "byo_multishot_api", "infinitetalk_wan",
})
FORBIDDEN_FINAL_VIDEO_SOURCES: frozenset[str] = frozenset({
    "pillow_affine", "static_keyframe", "2.5d_parallax", "pil_imagedraw",
    "ken_burns_fallback", "animatic_draft", "sticker_composite",
})
_ANIMATIC_NAME_RE = re.compile(r"(?:^|[_\-.])(animatic|draft)(?:$|[_\-.])")
_CLAUSE_SPLIT_RE = re.compile(
    r"[,.;:!?，。；：！？\n]+|\b(?:but|however|instead|yet|then|while|and\s+then)\b|但|然而|却|而是|然后",
    re.IGNORECASE,
)
_EN_NEG_RE = re.compile(
    r"\b(?:no|not|never|without|zero|avoid|ban|banned|forbid|forbidden|don't|doesn't|didn't|won't|can't|cannot|refuse\s+to)\b",
    re.IGNORECASE,
)
_ZH_NEG_RE = re.compile(
    r"(?:不要|不用|不得|禁止|严禁|勿|无|没有|别|并未|未曾|并非|不曾|不能|不会|绝不|毫不|静止|不(?!(?:断|停|仅|少|止|只|禁)))"
)
_FORBIDDEN_CUTOUT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (tok, re.compile(rf"\b{pat}\b", re.IGNORECASE))
    for tok, pat in (
        ("empty background", r"empty\s+background"), ("paste sprite", r"paste\s+sprite"),
        ("cutout", "cutout"), ("cut-out", "cut-out"), ("sticker overlay", r"sticker\s+overlay"),
        ("pil draw", r"pil\s+draw"), ("imagedraw", "imagedraw"), ("sprite composite", r"sprite\s+composite"),
    )
)
_EN_MOMENTUM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(pat, re.IGNORECASE))
    for label, pat in (
        ("shift", r"\bshift(?:s|ed|ing)?\b"), ("pivot", r"\bpivot(?:s|ed|ing)?\b"),
        ("recoil", r"\brecoil(?:s|ed|ing)?\b"), ("lean", r"\blean(?:s|ed|ing)?\b"),
        ("swing", r"\bswing(?:s|ing)?\b|\bswung\b"), ("whip", r"\bwhip(?:s|ped|ping)?\b"),
        ("flutter", r"\bflutter(?:s|ed|ing)?\b"), ("bounce", r"\bbounc(?:e|es|ed|ing)\b"),
        ("squash", r"\bsquash(?:es|ed|ing)?\b"), ("stretch", r"\bstretch(?:es|ed|ing)?\b"),
        ("stride", r"\bstrid(?:e|es|ing)\b|\bstrode\b"), ("snap", r"\bsnap(?:s|ped|ping)?\b"),
        ("dash", r"\bdash(?:es|ed|ing)?\s+(?:forward|across|away|out|past|through|into|off|back)\b|\bdashes\b"),
        ("tumble", r"\btumbl(?:e|es|ed|ing)\b"), ("burst", r"\bburst(?:s|ed|ing)?\b"),
        ("sway", r"\bsway(?:s|ed|ing)?\b"), ("leap", r"\bleap(?:s|ed|t|ing)?\b"),
        ("rush", r"\brush(?:es|ed|ing)?\b"),
        ("spring", r"\bspring(?:s|ing)?\s+(?:forward|up|back|away|out|open|alive|into)\b|\bsprings\b|\bsprang\b|\bsprung\b"),
        ("flick", r"\bflick(?:s|ed|ing)?\b"),
    )
)
_ZH_MOMENTUM_TOKENS: tuple[str, ...] = (
    "重心", "甩", "飘", "蹬", "前冲", "冲刺", "猛冲", "冲出", "飞冲",
    "回弹", "弹跳", "弹起", "反弹", "蓄力", "扑", "闪", "颤", "转身", "摆动", "跃", "挥",
)


def _add_unique(bucket: list[str], code: str) -> None:
    if code not in bucket:
        bucket.append(code)


def _num(v: Any, name: str, *, lo: float | None = None, hi: float | None = None, strict_lo: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{name} must be a real finite number, got {v!r}")
    fv = float(v)
    if lo is not None and (fv <= lo if strict_lo else fv < lo):
        raise ValueError(f"{name} must be {'>' if strict_lo else '>='} {lo}, got {v!r}")
    if hi is not None and fv > hi:
        raise ValueError(f"{name} must be <= {hi}, got {v!r}")
    return fv


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


def _opt_str(val: Any, name: str) -> str:
    if val is None:
        return ""
    if not isinstance(val, str):
        raise ValueError(f"{name} must be a string, got {type(val).__name__}")
    return val.strip().lower()


def _is_negated_prefix(prefix: str) -> bool:
    return bool(_EN_NEG_RE.search(prefix) or _ZH_NEG_RE.search(prefix))


def audit_video_provenance(
    shot_manifest: Sequence[Mapping[str, Any]], *, deliverable_kind: str = "final_video",
    min_real_video_ratio: float = 1.0, output_name: str = "",
    allow_diegetic_inserts: bool = False, max_diegetic_insert_ratio: float = 0.35,
) -> dict[str, Any]:
    """Fail-closed provenance audit banning non-diffusion fallbacks (optional bounded diegetic homography inserts)."""
    if isinstance(shot_manifest, (str, bytes)) or not isinstance(shot_manifest, Sequence) or not shot_manifest:
        raise ValueError("shot_manifest must be a non-empty sequence of mappings")
    if not isinstance(deliverable_kind, str) or deliverable_kind not in ("final_video", "animatic"):
        raise ValueError(f"deliverable_kind must be 'final_video' or 'animatic', got {deliverable_kind!r}")
    if not isinstance(output_name, str): raise ValueError(f"output_name must be a string, got {type(output_name).__name__}")
    if not isinstance(allow_diegetic_inserts, bool): raise ValueError("allow_diegetic_inserts must be a bool")
    min_ratio = _num(min_real_video_ratio, "min_real_video_ratio", lo=0.0, hi=1.0)
    max_d_ratio = _num(max_diegetic_insert_ratio, "max_diegetic_insert_ratio", lo=0.0, hi=0.5)
    real_video_count = used_fallback_count = diegetic_count = 0
    defects: list[str] = []
    for idx, shot in enumerate(shot_manifest):
        if not isinstance(shot, Mapping): raise ValueError(f"shot_manifest[{idx}] must be a mapping, got {type(shot).__name__}")
        rs = _opt_str(shot.get("render_source"), f"shot_manifest[{idx}].render_source")
        bid = _opt_str(shot.get("backend_id"), f"shot_manifest[{idx}].backend_id")
        if "used_fallback" in shot:
            if not isinstance(shot["used_fallback"], bool): raise ValueError(f"shot_manifest[{idx}].used_fallback must be a bool, got {shot['used_fallback']!r}")
            used_fb = shot["used_fallback"]
        else: used_fb = False
        used_fallback_count += int(used_fb)
        if rs == "video_diffusion" and bid in REAL_VIDEO_DIFFUSION_BACKENDS and not used_fb:
            real_video_count += 1
        elif allow_diegetic_inserts and rs == "diegetic_homography_insert":
            diegetic_count += 1
            qar = shot.get("quad_area_ratio")
            ok_q = not isinstance(qar, bool) and isinstance(qar, (int, float)) and math.isfinite(float(qar)) and 0.0 < float(qar) <= 0.65
            if bid != "diegetic_homography_insert" or used_fb or not ok_q or shot.get("has_painted_plate") is not True:
                _add_unique(defects, "diegetic_insert_invalid_metadata")
                if bid != "diegetic_homography_insert" and deliverable_kind == "final_video":
                    _add_unique(defects, "non_diffusion_backend_in_final_video")
            continue
        if deliverable_kind == "final_video":
            if rs in FORBIDDEN_FINAL_VIDEO_SOURCES or used_fb:
                _add_unique(defects, "fake_video_fallback_forbidden")
            elif rs != "video_diffusion" or bid not in REAL_VIDEO_DIFFUSION_BACKENDS:
                _add_unique(defects, "non_diffusion_backend_in_final_video")
    shot_count = len(shot_manifest)
    real_video_ratio = real_video_count / float(shot_count)
    diegetic_ratio = diegetic_count / float(shot_count)
    is_final_video = deliverable_kind == "final_video"
    if is_final_video:
        if allow_diegetic_inserts and diegetic_ratio > max_d_ratio + 1e-9:
            _add_unique(defects, "diegetic_insert_ratio_exceeded")
        req_real = max(0.0, 1.0 - max_d_ratio) if (allow_diegetic_inserts and min_ratio == 1.0) else min_ratio
        if real_video_ratio < req_real - 1e-9:
            _add_unique(defects, "real_video_ratio_below_threshold")
    else:
        basename = PurePosixPath(output_name.replace("\\", "/")).name.strip().lower()
        if not basename or not _ANIMATIC_NAME_RE.search(basename):
            _add_unique(defects, "animatic_misleading_filename")
    payload: dict[str, Any] = {
        "shot_count": shot_count, "real_video_count": real_video_count,
        "used_fallback_count": used_fallback_count, "real_video_ratio": round(real_video_ratio, 6),
        "is_final_video": is_final_video, "deliverable_kind": deliverable_kind, "passed": not defects, "defects": defects,
    }
    if allow_diegetic_inserts:
        payload["diegetic_insert_count"] = diegetic_count
    return _dump(payload)


def _conv1d_edge(np: Any, arr: Any, k: Any, axis: int) -> Any:
    r = len(k) // 2
    pw = [(0, 0)] * arr.ndim
    pw[axis] = (r, r)
    p = np.pad(arr, pw, mode="edge")
    out = np.zeros_like(arr, dtype=np.float64)
    for i, wt in enumerate(k):
        sl = [slice(None)] * arr.ndim
        sl[axis] = slice(i, i + arr.shape[axis])
        out += wt * p[tuple(sl)]
    return out


def _downsample_gauss_luma(np: Any, gray: Any) -> Any:
    _, h, w = gray.shape
    cur = gray.astype(np.float64)
    bfac = max(1, min(int(math.ceil(max(h, w) / 256.0)), h // 16, w // 16))
    if bfac > 1:
        hc, wc = (h // bfac) * bfac, (w // bfac) * bfac
        cur = cur[:, :hc, :wc].reshape(cur.shape[0], hc // bfac, bfac, wc // bfac, bfac).mean(axis=(2, 4))
    k5 = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    k3 = np.array([1.0, 2.0, 1.0]) / 4.0
    for _ in range(2):
        cur = _conv1d_edge(np, _conv1d_edge(np, cur, k5, -1), k5, -2)
    _, ch, cw = cur.shape
    sfac = max(1, min(int(math.ceil(max(ch, cw) / 128.0)), ch // 8, cw // 8))
    if sfac > 1:
        cur = cur[:, : (ch // sfac) * sfac : sfac, : (cw // sfac) * sfac : sfac]
    return _conv1d_edge(np, _conv1d_edge(np, cur, k3, -1), k3, -2)


def _warp_affine(np: Any, bilinear_fn: Any, img: Any, p: Any, yy: Any, xx: Any, cy: float, cx: float) -> tuple[Any, Any]:
    u, v = xx - cx, yy - cy
    sx, sy = cx + p[0] * u + p[1] * v + p[2], cy + p[3] * u + p[4] * v + p[5]
    sh, sw = img.shape
    valid = (sy >= 0.0) & (sy <= sh - 1.0) & (sx >= 0.0) & (sx <= sw - 1.0)
    return bilinear_fn(img, np.clip(sy, 0.0, sh - 1.0), np.clip(sx, 0.0, sw - 1.0)), valid


def _fit_affine_6dof(np: Any, sim_fn: Any, bilinear_fn: Any, g0: Any, g1: Any, mask: Any, max_shift: int) -> dict[str, Any]:
    sh, sw = g0.shape
    if float(np.std(g0[mask])) < 1.0:
        return {"ok": False, "p": np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])}
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float64)
    cy, cx = (sh - 1) / 2.0, (sw - 1) / 2.0
    u, v = xx - cx, yy - cy

    def _mae(pv: Any) -> float:
        wp, val = _warp_affine(np, bilinear_fn, g0, pv, yy, xx, cy, cx)
        vm = val & mask
        return float("inf") if int(vm.sum()) < 64 else float(np.mean(np.abs(g1 - wp)[vm]))

    cands = [np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])]
    sim = sim_fn(g0, g1, mask, max_shift)
    if sim["ok"]:
        sc, dx, dy = float(sim["scale"]), float(sim["dx"]), float(sim["dy"])
        cands.append(np.array([1.0 / sc, 0.0, -dx / sc, 0.0, 1.0 / sc, -dy / sc]))
    for deg in (-14.0, -9.0, -4.5, 4.5, 9.0, 14.0):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        cands.append(np.array([c, s, 0.0, -s, c, 0.0]))
        if sim["ok"]:
            sc, dx, dy = float(sim["scale"]), float(sim["dx"]), float(sim["dy"])
            cands.append(np.array([c / sc, s / sc, -dx / sc, -s / sc, c / sc, -dy / sc]))
    p = min(cands, key=_mae)
    cur_loss = _mae(p)
    if not math.isfinite(cur_loss):
        return {"ok": False, "p": p}
    g0_y, g0_x = np.gradient(g0)
    lam = 1e-2
    for _ in range(10):
        wp, val = _warp_affine(np, bilinear_fn, g0, p, yy, xx, cy, cx)
        gx, _ = _warp_affine(np, bilinear_fn, g0_x, p, yy, xx, cy, cx)
        gy, _ = _warp_affine(np, bilinear_fn, g0_y, p, yy, xx, cy, cx)
        vm = val & mask
        if int(vm.sum()) < 64:
            break
        gmag2 = gx * gx + gy * gy
        am = vm & (gmag2 >= max(0.5, float(np.percentile(gmag2[vm], 35))))
        if int(am.sum()) < 64:
            am = vm
        err = (g1 - wp)[am]
        wt = 1.0 / np.maximum(np.abs(err), 2.5)  # Robust Huber/IRLS keeps moving foreground off BG fit.
        ua, va, gxa, gya = u[am], v[am], gx[am], gy[am]
        jac = np.stack([gxa * ua, gxa * va, gxa, gya * ua, gya * va, gya], axis=1)
        jw = jac * wt[:, None]
        hess = jw.T @ jac
        try:
            dp = np.linalg.solve(hess + lam * np.diag(np.diag(hess) + 1e-3), jw.T @ err)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dp)):
            break
        pn = p + dp
        det = float(pn[0] * pn[4] - pn[1] * pn[3])
        if 0.4 <= det <= 2.5 and abs(pn[2]) <= sw * 0.45 and abs(pn[5]) <= sh * 0.45:
            new_loss = _mae(pn)
            if new_loss < cur_loss:
                p, cur_loss, lam = pn, new_loss, max(1e-5, lam * 0.5)
                if float(np.max(np.abs(dp[:2]))) < 1e-4 and float(abs(dp[2])) < 1e-3 and float(abs(dp[5])) < 1e-3:
                    break
                continue
        lam *= 5.0
        if lam > 1e6:
            break
    return {"ok": 0.4 <= float(p[0] * p[4] - p[1] * p[3]) <= 2.5, "p": p}


def audit_non_affine_interior_motion(
    frames: Any, *, fps: float = 24.0, min_residual_mae_255: float = 1.15,
    min_residual_to_raw_ratio: float = 0.28, min_deforming_pixel_frac: float = 0.06,
    intentional_ma_tome: bool = False, assume_255: bool = False,
) -> dict[str, Any]:
    """Detect affine slideshows (zoom/pan/rot/shear) and stiff/grain plates via 6-DOF LK residuals.

    Float frames auto-scale to [0, 255] only when ``assume_255=False`` and ``max <= 1.0 + 1e-6``.
    """
    import numpy as np
    from koma_h3.critic.optics_audit import _optics_bilinear, _optics_masked_fit

    _num(fps, "fps", lo=0.0, strict_lo=True)
    min_res_mae = _num(min_residual_mae_255, "min_residual_mae_255", lo=0.0)
    min_res_ratio = _num(min_residual_to_raw_ratio, "min_residual_to_raw_ratio", lo=0.0)
    min_deform_frac = _num(min_deforming_pixel_frac, "min_deforming_pixel_frac", lo=0.0, hi=1.0)
    if not isinstance(intentional_ma_tome, bool) or not isinstance(assume_255, bool):
        raise ValueError("intentional_ma_tome and assume_255 must be bool")
    arr = np.asarray(frames)
    if arr.dtype == np.bool_ or not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)):
        raise ValueError(f"frames must be real numeric (non-bool), got dtype {arr.dtype}")
    if arr.ndim != 4 or arr.shape[-1] != 3 or arr.shape[0] < 6 or arr.shape[1] < 16 or arr.shape[2] < 16:
        raise ValueError(f"frames must have shape [T>=6, H>=16, W>=16, 3], got {tuple(arr.shape)}")
    is_int, arr_f = np.issubdtype(arr.dtype, np.integer), arr.astype(np.float64)
    if not np.all(np.isfinite(arr_f)):
        raise ValueError("frames contains non-finite values")
    if not assume_255 and not is_int and float(np.max(arr_f)) <= 1.0 + 1e-6:
        arr_f = arr_f * 255.0
    arr_f = np.clip(arr_f, 0.0, 255.0)
    g = _downsample_gauss_luma(np, 0.2126 * arr_f[..., 0] + 0.7152 * arr_f[..., 1] + 0.0722 * arr_f[..., 2])
    t_len, sh, sw = g.shape
    step = max(2, min(8, t_len // 5))
    max_start = t_len - 1 - step
    n_pairs = min(4, max(1, max_start + 1))
    starts = [0] if n_pairs == 1 else list(dict.fromkeys(int(round(k * max_start / float(n_pairs - 1))) for k in range(n_pairs)))
    my, mx = max(1, int(round(0.06 * sh))), max(1, int(round(0.06 * sw)))
    mask = np.zeros((sh, sw), dtype=bool)
    mask[my : sh - my, mx : sw - mx] = True
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float64)
    cy, cx, max_shift = (sh - 1) / 2.0, (sw - 1) / 2.0, max(4, min(12, max(sh, sw) // 8))
    raw_all, raw_maes, res_maes, env_maes, res_ratios, deform_fracs = [], [], [], [], [], []
    fit_failures = flat_pairs = 0

    for i0 in starts:
        g0, g1 = g[i0], g[i0 + step]
        raw_all.append(float(np.mean(np.abs(g1 - g0)[mask])))
        if float(np.std(g0[mask])) < 1.0 and float(np.std(g1[mask])) < 1.0:
            flat_pairs += 1
            fit_failures += 1
            continue
        fit = _fit_affine_6dof(np, _optics_masked_fit, _optics_bilinear, g0, g1, mask, max_shift)
        if not fit["ok"]:
            fit_failures += 1
            continue
        warped, valid_b = _warp_affine(np, _optics_bilinear, g0, fit["p"], yy, xx, cy, cx)
        valid = valid_b & mask
        if int(valid.sum()) < 64:
            fit_failures += 1
            continue
        # 3x3 intensity envelope suppresses resampling aliasing & residual grain while preserving real deformation.
        pad_w = np.pad(warped, 1, mode="edge")
        nbrs = [pad_w[oy : oy + sh, ox : ox + sw] for oy in range(3) for ox in range(3)]
        w_lo, w_hi = np.minimum.reduce(nbrs), np.maximum.reduce(nbrs)
        env_err = np.where(g1 < w_lo, w_lo - g1, np.where(g1 > w_hi, g1 - w_hi, 0.0))[valid]
        raw_mae, res_mae = float(np.mean(np.abs(g1 - g0)[valid])), float(np.mean(np.abs(g1 - warped)[valid]))
        raw_maes.append(raw_mae); res_maes.append(res_mae); env_maes.append(float(np.mean(env_err)))
        res_ratios.append(res_mae / max(raw_mae, 1e-6)); deform_fracs.append(float(np.mean(env_err >= 4.0)))

    defects: list[str] = []
    if not raw_maes:
        med_raw, med_res, med_env, med_ratio, med_deform = float(np.median(raw_all)), 0.0, 0.0, 0.0, 0.0
        if not intentional_ma_tome:
            defects.append("stiff_mannequin_low_nonrigid_motion")
    else:
        med_raw, med_res = float(np.median(raw_maes)), float(np.median(res_maes))
        med_env, med_ratio = float(np.median(env_maes)), float(np.median(res_ratios))
        med_deform = float(np.median(deform_fracs))
        if not intentional_ma_tome:
            if flat_pairs == len(starts) or med_raw < 0.5:
                defects.append("stiff_mannequin_low_nonrigid_motion")
            elif med_raw >= 1.2 and med_ratio < min_res_ratio and (med_res < min_res_mae or med_env < min_res_mae):
                defects.append("affine_slideshow_detected")
            elif med_env < min_res_mae or med_deform < min_deform_frac or fit_failures >= max(1, (len(starts) + 1) // 2):
                defects.append("stiff_mannequin_low_nonrigid_motion")
    return _dump({
        "passed": not defects, "defects": defects,
        "median_raw_mae_255": round(med_raw, 4), "median_residual_mae_255": round(med_res, 4),
        "median_env_residual_mae_255": round(med_env, 4), "median_residual_to_raw_ratio": round(med_ratio, 4),
        "median_deforming_pixel_frac": round(med_deform, 4), "pairs_checked": len(starts),
        "valid_pairs": len(raw_maes), "fit_failures": fit_failures, "flat_pairs": flat_pairs,
        "intentional_ma_tome": intentional_ma_tome,
    })


def compile_anti_stiffness_video_prompt(
    *, style_clause: str, subject_clause: str, action_physics: str, camera_behavior: str,
    lighting_clause: str, backend_id: str = "google_flow_veo", lock_camera: bool = False,
    max_clip_s: float = 5.0,
) -> dict[str, Any]:
    """Compile and lint a unified full-frame prompt enforcing momentum and zero cutouts."""
    cleaned: dict[str, str] = {}
    for key, val in (
        ("style_clause", style_clause), ("subject_clause", subject_clause), ("action_physics", action_physics),
        ("camera_behavior", camera_behavior), ("lighting_clause", lighting_clause), ("backend_id", backend_id),
    ):
        if not isinstance(val, str):
            raise ValueError(f"{key} must be a string, got {type(val).__name__}")
        cleaned[key] = val.strip()
    for req_key in ("style_clause", "subject_clause", "camera_behavior", "lighting_clause"):
        if not cleaned[req_key]:
            raise ValueError(f"{req_key} must be a non-empty string")
    if not isinstance(lock_camera, bool):
        raise ValueError(f"lock_camera must be a bool, got {lock_camera!r}")
    max_s = _num(max_clip_s, "max_clip_s", lo=0.0, strict_lo=True)
    bid = cleaned["backend_id"].lower()
    if not bid:
        raise ValueError("backend_id must be a non-empty string")
    defects: list[str] = []
    for k in ("style_clause", "subject_clause", "action_physics", "camera_behavior", "lighting_clause"):
        for clause in _CLAUSE_SPLIT_RE.split(cleaned[k]):
            if clause.strip():
                for _tok, pat in _FORBIDDEN_CUTOUT_PATTERNS:
                    if any(not _is_negated_prefix(clause[: m.start()]) for m in pat.finditer(clause)):
                        _add_unique(defects, "forbidden_cutout_compositing_language")
    momentum_hits: list[str] = []
    for clause in _CLAUSE_SPLIT_RE.split(cleaned["action_physics"]):
        if not clause.strip():
            continue
        for label, pat in _EN_MOMENTUM_PATTERNS:
            if any(not _is_negated_prefix(clause[: m.start()]) for m in pat.finditer(clause)):
                _add_unique(momentum_hits, label)
        for tok in _ZH_MOMENTUM_TOKENS:
            pos = clause.find(tok)
            while pos != -1:
                if not _is_negated_prefix(clause[:pos]):
                    _add_unique(momentum_hits, tok)
                    break
                pos = clause.find(tok, pos + len(tok))
    if not momentum_hits:
        _add_unique(defects, "static_pose_stiffness_risk")
    if bid.startswith("google_flow_veo") and max_s > 6.0:
        _add_unique(defects, "veo_clip_too_long_stiffness_risk")
    cam_part = "locked-off static 2D composition, zero camera zoom, no perspective drift" if lock_camera else cleaned["camera_behavior"]
    compiled_prompt = " | ".join((
        f"[2D Cel Style] {cleaned['style_clause']}, flat ink linework, zero 3D CGI",
        "[Unified Scene] unified full-frame 2D illustration with grounded contact shadows",
        f"[Camera] {cam_part}",
        f"[Subject & Action Physics] {cleaned['subject_clause']}; {cleaned['action_physics']}; explicit weight shift with secondary hair and cloth follow-through",
        f"[Lighting] {cleaned['lighting_clause']}, natural directional cel lighting",
    ))
    return _dump({
        "passed": not defects, "defects": defects, "compiled_prompt": compiled_prompt,
        "backend_id": bid, "max_clip_s": round(max_s, 4), "lock_camera": lock_camera,
        "momentum_hits": momentum_hits,
    })
