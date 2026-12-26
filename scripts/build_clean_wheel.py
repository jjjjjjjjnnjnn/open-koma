#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build a clean wheel from `git archive HEAD` without touching in-tree `build/lib/`."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]


def _git_ls_koma_py(root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "ls-files", "-z", "koma_h3"],
        cwd=str(root),
        capture_output=True,
        check=True,
    )
    items = [p.decode("utf-8") for p in proc.stdout.split(b"\x00") if p]
    return sorted(p for p in items if p.endswith(".py"))


def _safe_extract_tar(tar_bytes: bytes, dest: Path) -> None:
    dest_resolved = dest.resolve()
    use_data_filter = hasattr(tarfile, "data_filter")
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                raise ValueError(f"Refusing special file/link in git archive: {member.name}")
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Refusing unsupported tar member type in git archive: {member.name}")
            if member.name.startswith(("/", "\\")) or ":" in member.name.split("/")[0]:
                raise ValueError(f"Refusing absolute path in git archive: {member.name}")
            target = (dest_resolved / member.name).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise ValueError(f"Refusing path traversal in git archive: {member.name}")
            if use_data_filter:
                tf.extract(member, path=dest_resolved, filter="data")
            else:
                tf.extract(member, path=dest_resolved)


def _inspect_wheel(wheel_path: Path) -> tuple[list[dict[str, Any]], set[str]]:
    entries: list[dict[str, Any]] = []
    actual_py: set[str] = set()
    with zipfile.ZipFile(wheel_path, "r") as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            if info.is_dir():
                continue
            data = zf.read(info.filename)
            digest = hashlib.sha256(data).hexdigest()
            entries.append({"path": info.filename, "bytes": len(data), "sha256": digest})
            if info.filename.startswith("koma_h3/") and info.filename.endswith(".py"):
                actual_py.add(info.filename)
    return entries, actual_py


def build_and_verify_clean_wheel(
    *,
    root: Path = REPO_ROOT,
    verify_only: bool = True,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Build wheel from `git archive HEAD` in a temp dir and assert exact `koma_h3/**/*.py` parity."""
    root = root.resolve()
    expected_list = _git_ls_koma_py(root)
    expected_py = set(expected_list)
    archive_proc = subprocess.run(
        ["git", "archive", "--format=tar", "HEAD"],
        cwd=str(root),
        capture_output=True,
        check=True,
    )
    head_proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    head_sha = head_proc.stdout.strip()
    pre_build_exists = (root / "build" / "lib" / "koma_h3").exists()

    with tempfile.TemporaryDirectory(prefix="open_koma_clean_wheel_") as tmp:
        tmp_path = Path(tmp)
        src_dir = tmp_path / "src"
        whl_dir = tmp_path / "wheelhouse"
        src_dir.mkdir(parents=True, exist_ok=True)
        whl_dir.mkdir(parents=True, exist_ok=True)
        _safe_extract_tar(archive_proc.stdout, src_dir)

        build_proc = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-B",
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "--wheel-dir",
                str(whl_dir),
                str(src_dir),
            ],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if build_proc.returncode != 0:
            raise RuntimeError(
                f"clean wheel build failed (rc={build_proc.returncode}): "
                f"{(build_proc.stderr or build_proc.stdout).strip()[-600:]}"
            )

        wheels = sorted(whl_dir.glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"expected exactly 1 wheel in temp wheelhouse, found {len(wheels)}")
        wheel_path = wheels[0]
        wheel_bytes = wheel_path.read_bytes()
        wheel_sha256 = hashlib.sha256(wheel_bytes).hexdigest()
        entries, actual_py = _inspect_wheel(wheel_path)

        missing = sorted(expected_py - actual_py)
        extra = sorted(actual_py - expected_py)
        copied_to: str | None = None
        if not verify_only and not missing and not extra:
            dest_dir = (out_dir or (root / "dist")).resolve()
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_whl = dest_dir / wheel_path.name
            shutil.copy2(wheel_path, dest_whl)
            copied_to = dest_whl.name

    post_build_exists = (root / "build" / "lib" / "koma_h3").exists()
    touched_in_tree_build = (not pre_build_exists) and post_build_exists
    passed = (not missing) and (not extra) and (not touched_in_tree_build)
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "PASS" if passed else "FAIL",
        "head_sha": head_sha,
        "wheel_name": wheel_path.name,
        "wheel_bytes": len(wheel_bytes),
        "wheel_sha256": wheel_sha256,
        "verify_only": bool(verify_only),
        "copied_to": copied_to,
        "expected_py_count": len(expected_py),
        "actual_py_count": len(actual_py),
        "missing_py": missing,
        "extra_py": extra,
        "touched_in_tree_build_lib": touched_in_tree_build,
        "entries": entries,
    }
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build and verify clean wheel from git archive HEAD.")
    ap.add_argument("--verify-only", action="store_true", help="Delete temp wheel after verification.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output dir when not --verify-only (default: dist/).")
    ap.add_argument("--json", action="store_true", help="Emit strict RFC-8259 JSON report to stdout.")
    args = ap.parse_args(list(argv) if argv is not None else None)

    report = build_and_verify_clean_wheel(verify_only=bool(args.verify_only), out_dir=args.out_dir)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        for ent in report["entries"]:
            print(f"{ent['path']}  {ent['bytes']}  {ent['sha256']}")
        print(
            f"[clean-wheel] status={report['status']} head={report['head_sha']} "
            f"wheel={report['wheel_name']} bytes={report['wheel_bytes']} "
            f"py={report['actual_py_count']}/{report['expected_py_count']} "
            f"missing={len(report['missing_py'])} extra={len(report['extra_py'])} "
            f"in_tree_build_touched={report['touched_in_tree_build_lib']}"
        )
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
