#!/usr/bin/env python3
"""Clean-room preflight release audit for open-koma.

Checks:
1. Pure UTF-8 (no BOM), LF line endings only (no CRLF/CR).
2. Zero binary model weights or media assets inside repository tree.
3. Zero literal OS user-home paths, CN phone numbers, or email addresses.
4. Zero private/internal tokens (checked via irreversible SHA-256 digests so
   the audit script itself contains zero plaintext private identifiers).
5. Required governance & packaging files present (LICENSE, NOTICE,
   THIRD_PARTY_LICENSES.md, CONTRIBUTING.md, CODE_OF_CONDUCT.md, SECURITY.md,
   ROADMAP.md, pyproject.toml, .gitignore).
6. All 4 READMEs mutually cross-linked.
7. Strict RFC-8259 JSON under config/ (and YAML syntax under docs/promotion/ if PyYAML installed).
8. Anti-slop marketing cliché check across README*.md and launch docs.
9. Standalone offline CPU unittest pass (CUDA_VISIBLE_DEVICES=-1) & zero top-level torch.
10. Critic adversarial fuzz gate: AWE == 0.0 and false_rejects == 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "build"}
ALLOWED_PROMO_BINARIES = {
    "promo_video/dist/open_koma_readme_teaser_12s.gif",
    "promo_video/dist/cover_16x9.png",
    "promo_video/dist/cover_9x16.png",
}
ALLOWED_DOCS_IMAGES = {
    "docs/images/hero-live-demo.webp",
    "docs/images/gallery-01-rooftop-train.webp",
    "docs/images/gallery-02-shoulder-turn.webp",
    "docs/images/gallery-03-ribbon-wind.webp",
    "docs/images/gallery-04-smile-4k.webp",
    "docs/images/gallery-05-local-zap-chain.webp",
    "docs/images/gallery-06-local-chase-rl.webp",
    "docs/images/gallery-07-local-parry-afro.webp",
    "docs/images/gallery-08-local-boop-finale.webp",
    "docs/images/method.webp",
    "docs/images/step01-storyboard.webp",
    "docs/images/step02-repair.webp",
    "docs/images/step03-voice-adr.webp",
    "docs/images/step04-4k-loupe.webp",
}
ALLOWED_PROMO_ASSETS = {
    "promo_video/assets/shot_01_wide_station.webp",
    "promo_video/assets/shot_02_dusk_light.webp",
    "promo_video/assets/shot_03_quiet_glance.webp",
    "promo_video/assets/shot_04_rain_detail.webp",
    "promo_video/assets/shot_05_warm_glow.webp",
    "promo_video/assets/shot_06_soft_ending.webp",
    "promo_video/assets/repair_before.webp",
    "promo_video/assets/repair_after.webp",
    "promo_video/assets/loupe_base_576p.webp",
    "promo_video/assets/loupe_4k_real_cugan.webp",
}
ALLOWED_CURATED_BINARIES = ALLOWED_PROMO_BINARIES | ALLOWED_DOCS_IMAGES | ALLOWED_PROMO_ASSETS
GITIGNORED_LOCAL_MEDIA = {
    "promo_video/assets/hero_live_clip.mp4",
}
MAX_CURATED_BINARY_BYTES = 18 * 1024 * 1024
ALLOWED_PROMO_TEXT = {
    "promo_video/dist/render_manifest_v2.json",
}
FORBIDDEN_BINARY_EXTS = {
    ".safetensors",
    ".gguf",
    ".ckpt",
    ".pt",
    ".pth",
    ".bin",
    ".onnx",
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
    ".avi",
    ".wav",
    ".flac",
    ".mp3",
    ".tar",
    ".gz",
    ".zip",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
}

REQUIRED_FILES = (
    "LICENSE",
    "NOTICE",
    "THIRD_PARTY_LICENSES.md",
    "CONTRIBUTING.md",
    "CODE_OF_CONDUCT.md",
    "SECURITY.md",
    "ROADMAP.md",
    "pyproject.toml",
    ".gitignore",
    "README.md",
    "README.de.md",
    "README.zh-CN.md",
    "README.ja.md",
    "docs/huggingface/HF_README.md",
    "docs/promotion/project_open_koma.yaml",
    "docs/promotion/LAUNCH_PLAYBOOK.md",
)

READMES = ("README.md", "README.de.md", "README.zh-CN.md", "README.ja.md")

# Irreversible SHA-256 digests of lowercase private/internal tokens that must never appear.
# Keyed by exact character length. Zero plaintext secrets stored here.
_FORBIDDEN_DIGESTS_BY_LEN: dict[int, set[str]] = {
    2: {"c0fb1bf32ba02e8f4a3413afe6f415f54039f643e9b0322b4bcd33c639657ab2"},
    3: {"454418c042c284505f1739f48ac8be6c9230990b728cb4ad7153147cba742d60"},
    4: {"c3d3125c2251dd9d2b7c04d6a36200f1b8e0863d337f128561d6d06298f19ac9"},
    7: {"faf3f03c10502555b73719ec737889f0c95a4104e49262e6561857bb20c1a8f1"},
    8: {
        "fb00f76a8e727b032088090b579058c781cf53cb8a7a722c74423a315139f292",
        "94cfebe368dce72503d763281fe1d64792648c70692296c14aa608fb04bc9f6c",
    },
    9: {"3dd09524fa961b68d71b0cae7b92bbc22bf8c80a1f8520002616899c53d0ebfe"},
    12: {"d8b2e6919aa8e9a44c21625cff1cfd015ae32d986428adb40ddf67071d58427a"},
    13: {"118017519e66c1dfbfc72f48176453924b9dc756a7c3a3e251828211fb7be9bf"},
    16: {"414e2a0f6107998dfbfbaa6d3ffc06b8f1297a5f80e8fd8bb0629d3dbd14271e"},
    17: {
        "b9de3101a085f9310e114687582fddd89fc4641d124204efd379f82ce4eb8ce0",
        "ac8ace2ae2eeb1b70cf29937767e0b5dc545d069cec22f80669598cd40085015",
    },
    19: {"72584f9f347e4fda40a9e7e289fda9b4345f6fca6ecfa512e94433869a5fb3fa"},
    27: {
        "abfdeadd982207f24fdea68bc9e20ee636e48d03018db208d695485aa3b08d47",
        "36de1b88176199033c6f77fcb3e2930d642bd12d9df241126cea6e35a4677b2e",
    },
    28: {"56100031996a5c1c0449a36b5c1beff3790cf350c691a83536ba772f25370f03"},
}

# Literal OS user-home path detectors (ignoring regex character classes).
_HOME_LITERAL_RE = re.compile(r"(?:[A-Za-z]:\\+Users\\+[A-Za-z0-9_.\-]|/Users/[A-Za-z0-9_.\-]+|/home/[A-Za-z0-9_.\-]+)")
_PHONE_RE = re.compile(r"\b1[3-9]\d{9}\b")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_TOP_LEVEL_TORCH_RE = re.compile(r"^(?:import\s+torch\b|from\s+torch\b)", re.MULTILINE)


def _check_stale_build_lib(root: Path) -> list[str]:
    """Return any `.py` files left in stale `build/lib/koma_h3` missing from `koma_h3/`."""
    build_koma = root / "build" / "lib" / "koma_h3"
    if not build_koma.is_dir():
        return []
    stale: list[str] = []
    for py_path in sorted(build_koma.rglob("*.py")):
        rel = Path("koma_h3") / py_path.relative_to(build_koma)
        if not (root / rel).is_file():
            stale.append(rel.as_posix())
    return stale

_SLOP_TERMS = (
    "颠覆",
    "赋能",
    "重磅",
    "一站式",
    "全方位",
    "无缝集成",
    "game-changer",
    "revolutionize",
    "delve",
    "empower",
    "seamless",
    "comprehensive",
    "unlock",
    "testament to",
    "usher in",
)


def _iter_repo_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for dp, dn, fn in os.walk(root):
        dp_path = Path(dp)
        rel_dp = dp_path.relative_to(root).as_posix()
        dn[:] = sorted(
            d
            for d in dn
            if d not in SKIP_DIRS
            and not d.endswith(".egg-info")
            and not (d == "dist" and rel_dp == ".")
        )
        for name in sorted(fn):
            p = dp_path / name
            rel = p.relative_to(root).as_posix()
            # Skip gitignored local promo renders, QA sheets & local hero motion clip.
            if rel in GITIGNORED_LOCAL_MEDIA:
                continue
            if rel.startswith("promo_video/dist/") and rel not in ALLOWED_PROMO_BINARIES and rel not in ALLOWED_PROMO_TEXT:
                continue
            _ = rel_dp
            files.append(p)
    return files


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-RFC8259 constant rejected: {token}")


def _check_digest_leaks(text: str, *, extra_plain: list[str] | None = None) -> list[str]:
    low = text.lower()
    hits: list[str] = []
    n = len(low)
    for win_len, digest_set in _FORBIDDEN_DIGESTS_BY_LEN.items():
        if n < win_len:
            continue
        # Only check small CJK-sized windows if non-ASCII characters exist.
        if win_len in (2, 3) and low.isascii():
            continue
        for i in range(n - win_len + 1):
            sub = low[i : i + win_len]
            if win_len in (2, 3) and sub.isascii():
                continue
            digest = hashlib.sha256(sub.encode("utf-8")).hexdigest()
            if digest in digest_set:
                hits.append(f"sha256:{digest[:12]}(len={win_len})")
    if extra_plain:
        for tok in extra_plain:
            if tok and tok.lower() in low:
                hits.append(f"extra_token_len={len(tok)}")
    return hits


def run_audit(
    *,
    skip_tests: bool = False,
    extra_forbidden_file: Path | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    all_files = _iter_repo_files(REPO_ROOT)

    extra_plain: list[str] = []
    if extra_forbidden_file and extra_forbidden_file.is_file():
        extra_plain = [
            ln.strip()
            for ln in extra_forbidden_file.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]

    # 1. Governance & required files
    missing_req = [rel for rel in REQUIRED_FILES if not (REPO_ROOT / rel).is_file()]
    if missing_req:
        errors.append(f"missing_required_files:{missing_req}")
    lic_path = REPO_ROOT / "LICENSE"
    if lic_path.is_file():
        lic_head = lic_path.read_text(encoding="utf-8")[:240]
        if "Apache License" not in lic_head or "Version 2.0" not in lic_head:
            errors.append("license_not_apache_2_0")

    # 2. Binary media/weight ban (curated README/promo previews explicitly allowlisted)
    binaries = [
        p.relative_to(REPO_ROOT).as_posix()
        for p in all_files
        if p.suffix.lower() in FORBIDDEN_BINARY_EXTS
        and p.relative_to(REPO_ROOT).as_posix() not in ALLOWED_CURATED_BINARIES
    ]
    if binaries:
        errors.append(f"forbidden_binary_files:{binaries}")

    curated_breakdown: dict[str, dict[str, Any]] = {
        "docs_images": {"count": 0, "bytes": 0, "mib": 0.0},
        "promo_assets": {"count": 0, "bytes": 0, "mib": 0.0},
        "promo_dist": {"count": 0, "bytes": 0, "mib": 0.0},
    }
    curated_total_count = 0
    curated_total_bytes = 0
    for p in all_files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        if rel not in ALLOWED_CURATED_BINARIES:
            continue
        sz = p.stat().st_size
        curated_total_count += 1
        curated_total_bytes += sz
        if rel in ALLOWED_DOCS_IMAGES:
            grp = "docs_images"
        elif rel in ALLOWED_PROMO_ASSETS:
            grp = "promo_assets"
        else:
            grp = "promo_dist"
        curated_breakdown[grp]["count"] += 1
        curated_breakdown[grp]["bytes"] += sz
    for grp in curated_breakdown.values():
        grp["mib"] = round(grp["bytes"] / (1024 * 1024), 3)
    if curated_total_bytes >= MAX_CURATED_BINARY_BYTES:
        errors.append(
            f"curated_binary_over_budget:{curated_total_bytes}>={MAX_CURATED_BINARY_BYTES}"
        )

    # 3. Text hygiene, PII, home paths, hashed token leaks, top-level torch
    bom_files: list[str] = []
    crlf_files: list[str] = []
    bad_utf8: list[str] = []
    home_hits: list[str] = []
    phone_hits: list[str] = []
    email_hits: list[str] = []
    token_hits: list[str] = []
    torch_hits: list[str] = []

    pending_hits: list[str] = []
    for p in all_files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        if rel in ALLOWED_CURATED_BINARIES:
            continue
        raw = p.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            bom_files.append(rel)
        if b"\r" in raw:
            crlf_files.append(rel)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            bad_utf8.append(rel)
            continue

        # Regex definitions inside scanners themselves use character classes, not literal paths.
        if rel not in ("koma_h3/harness/flywheel_exporter.py", "scripts/oss_preflight_audit.py"):
            if _HOME_LITERAL_RE.search(text):
                home_hits.append(rel)
        if _PHONE_RE.search(text):
            phone_hits.append(rel)
        if _EMAIL_RE.search(text):
            email_hits.append(rel)
        if rel != "scripts/oss_preflight_audit.py" and ("PENDING_WAVE6_" + "VERIFIED") in text:
            pending_hits.append(rel)

        leaks = _check_digest_leaks(text, extra_plain=extra_plain)
        if leaks:
            token_hits.append(f"{rel}:{sorted(set(leaks))}")

        if p.suffix == ".py" and rel.startswith(("koma_h3/", "scripts/")):
            if _TOP_LEVEL_TORCH_RE.search(text):
                torch_hits.append(rel)

    if bom_files:
        errors.append(f"bom_detected:{bom_files}")
    if crlf_files:
        errors.append(f"crlf_or_cr_detected:{crlf_files}")
    if bad_utf8:
        errors.append(f"invalid_utf8:{bad_utf8}")
    if home_hits:
        errors.append(f"user_home_path_detected:{home_hits}")
    if phone_hits:
        errors.append(f"phone_regex_detected:{phone_hits}")
    if email_hits:
        errors.append(f"email_detected:{email_hits}")
    if token_hits:
        errors.append(f"private_token_detected:{token_hits}")
    if torch_hits:
        errors.append(f"top_level_torch_detected:{torch_hits}")
    if pending_hits:
        errors.append(f"pending_wave6_markers_remaining:{pending_hits}")

    # 3b. Stale retired files inside build/lib/koma_h3 (if build/lib exists)
    stale_build_files = _check_stale_build_lib(REPO_ROOT)
    if stale_build_files:
        errors.append(f"stale_build_lib_files:{stale_build_files}")

    # 4. All 4 READMEs mutually linked
    readme_link_errors: list[str] = []
    for rm in READMES:
        rp = REPO_ROOT / rm
        if not rp.is_file():
            continue
        txt = rp.read_text(encoding="utf-8")
        for target in READMES:
            if f"({target})" not in txt and f'href="{target}"' not in txt:
                readme_link_errors.append(f"{rm}->{target}")
    if readme_link_errors:
        errors.append(f"readme_crosslink_missing:{readme_link_errors}")

    # 5. Strict JSON configs & YAML promotion files
    json_checked = 0
    for jp in sorted((REPO_ROOT / "config").glob("*.json")):
        try:
            json.loads(jp.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
            json_checked += 1
        except Exception as exc:  # noqa: BLE001
            errors.append(f"invalid_json:{jp.name}:{exc}")

    yaml_checked = 0
    yaml_status = "skipped_no_pyyaml"
    try:
        import yaml  # type: ignore[import-untyped]

        yaml_status = "checked"
        for yp in sorted((REPO_ROOT / "docs/promotion").glob("*.yaml")):
            data = yaml.safe_load(yp.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or "type" not in data:
                errors.append(f"invalid_promo_yaml:{yp.name}")
            yaml_checked += 1
    except ImportError:
        pass

    # 6. Anti-slop marketing check on public copy (skip audit script itself)
    slop_hits: list[str] = []
    copy_files = [REPO_ROOT / r for r in READMES]
    copy_files += sorted((REPO_ROOT / "docs/huggingface").glob("*.md"))
    copy_files += sorted((REPO_ROOT / "docs/promotion").glob("*.md"))
    for cf in copy_files:
        if not cf.is_file():
            continue
        txt = cf.read_text(encoding="utf-8")
        low = txt.lower()
        for term in _SLOP_TERMS:
            if term.lower() in low:
                slop_hits.append(f"{cf.relative_to(REPO_ROOT).as_posix()}:{term}")
    if slop_hits:
        errors.append(f"anti_slop_hits:{slop_hits}")

    # 7. Standalone CPU unittest + AWE == 0.0 critic fuzz gate
    unittest_summary = "skipped"
    unittest_rc = 0
    awe_value: float | None = None
    fuzz_summary: dict[str, Any] | None = None
    if not skip_tests:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        unittest_rc = proc.returncode
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        unittest_summary = next((ln for ln in reversed(tail) if ln.startswith("Ran ")), tail[-1] if tail else "")
        if proc.returncode != 0:
            errors.append(f"unittest_failed:rc={proc.returncode}:{unittest_summary}")

        fuzz_probe = (
            "import json, sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "from koma_h3.critic import run_critic_fuzz_gate; "
            "r = run_critic_fuzz_gate(); "
            "assert 'torch' not in sys.modules, 'torch leaked'; "
            "print(json.dumps({'awe': r['awe'], 'false_rejects': r['false_rejects'], "
            "'exploits_caught': r['exploits_caught'], 'exploits_total': r['exploits_total'], "
            "'benign_total': r['benign_total'], 'all_passed': r['all_passed'], "
            "'torch_loaded': 'torch' in sys.modules}))"
        )
        fproc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", fuzz_probe],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if fproc.returncode != 0:
            errors.append(f"critic_fuzz_failed:{(fproc.stderr or fproc.stdout).strip()[:200]}")
        else:
            fuzz_summary = json.loads(fproc.stdout.strip())
            awe_value = float(fuzz_summary["awe"])
            if awe_value != 0.0 or fuzz_summary["false_rejects"] != 0 or not fuzz_summary["all_passed"]:
                errors.append(f"critic_fuzz_gate_violation:{fuzz_summary}")

    report = {
        "schema_version": "1.0",
        "repo": REPO_ROOT.name,
        "status": "PASS" if not errors else "FAIL",
        "file_count": len(all_files),
        "binary_count": len(binaries),
        "curated_binary_count": curated_total_count,
        "curated_binary_bytes": curated_total_bytes,
        "curated_binary_mib": round(curated_total_bytes / (1024 * 1024), 3),
        "curated_binary_breakdown": curated_breakdown,
        "pending_marker_count": len(pending_hits),
        "stale_build_lib_files": stale_build_files,
        "json_checked": json_checked,
        "yaml_status": yaml_status,
        "yaml_checked": yaml_checked,
        "unittest_rc": unittest_rc,
        "unittest_summary": unittest_summary,
        "awe": awe_value,
        "critic_fuzz": fuzz_summary,
        "error_count": len(errors),
        "errors": errors,
    }
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Clean-room OSS preflight audit for open-koma.")
    ap.add_argument("--skip-tests", action="store_true", help="Skip unittest & critic fuzz execution.")
    ap.add_argument("--extra-forbidden-file", type=Path, default=None, help="Optional local newline-delimited token file.")
    ap.add_argument("--json", action="store_true", help="Print strict JSON report to stdout.")
    args = ap.parse_args(argv)

    env_file = os.environ.get("OSS_FORBIDDEN_TOKENS_FILE")
    extra_file = args.extra_forbidden_file or (Path(env_file) if env_file else None)
    report = run_audit(skip_tests=args.skip_tests, extra_forbidden_file=extra_file)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(
            f"[oss-audit] status={report['status']} files={report['file_count']} "
            f"binaries={report['binary_count']} curated={report['curated_binary_mib']:.3f}MiB "
            f"json={report['json_checked']} "
            f"yaml={report['yaml_checked']}({report['yaml_status']}) "
            f"unittest='{report['unittest_summary']}' awe={report['awe']} errors={report['error_count']}"
        )
        for err in report["errors"]:
            print(f"  FAIL: {err}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
