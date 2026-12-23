#!/usr/bin/env python3
"""Permanent zero-trust full-file auditor for open-koma (pure stdlib)."""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LOC_LIMIT = 550
HEAVY_MODULES = frozenset({"torch", "scipy", "cv2", "PIL", "onnxruntime", "diffusers", "transformers"})
_BLOCKLIST_KEYS = ("FORBIDDEN", "BANNED", "BLOCKLIST", "EXCLUDED", "DENY")
_BANNED_ALL = (
    "insightface" + "_det",
    "det_" + "10g",
    "2d106" + "det",
    "libgrid_sample" + "_3d_plugin",
    "wan_FP4" + "_Modifications",
    "rain_station" + "_demo_anchor",
)
_BANNED_KOMA = ("bench_h3" + "_roofline",)
_SA3_TOK = "sageattn3" + "_blackwell"
_VS_TOK = "video" + "_" + "studio"
_CANON_CONSTS = ("MASTER_SAMPLE_RATE_HZ", "min_f0_pitch_iqr_st", "max_clip_ratio")
_CANON_ALIASES = {"min_f0_iqr_st": "min_f0_pitch_iqr_st"}
_PHASE2_MODS = ("animatic_gate.py", "repair_dag.py", "nle_exporter.py", "world_ledger.py")
_PHASE3_MODS = ("residency_guard.py", "attn_policy.py", "fsc_step_cache.py", "pill_camera_proxy.py")
_PHASE1_SPINE_PREFIXES = (
    "koma_h3/_workers/", "koma_h3/runtime/executors/", "koma_h3/audio_acting/",
    "koma_h3/ir/", "koma_h3/timing/", "koma_h3/contracts_types/",
    "koma_h3/wish_brain/", "koma_h3/critic/", "koma_h3/_compat/",
)
_PHASE1_SPINE_FILES = frozenset({
    "koma_h3/runtime/native_executors.py",
    "koma_h3/runtime/chain_bridge.py",
    "koma_h3/contracts.py",
})


def _is_phase1_spine(rel: str) -> bool:
    return rel in _PHASE1_SPINE_FILES or rel.startswith(_PHASE1_SPINE_PREFIXES)

_HOME_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\+" + "Users" + r"\\+[A-Za-z0-9_.\-]|"
    + "file" + ":///|/" + "home" + r"/[A-Za-z0-9_.\-]|/" + "Users" + r"/[A-Za-z0-9_.\-])"
)
_API_TOKEN_RE = re.compile(
    r"(?:\b" + "sk-" + r"[A-Za-z0-9]{16,}\b|\b" + "hf_" + r"[A-Za-z0-9]{16,}\b|"
    r"\b" + "ghp_" + r"[A-Za-z0-9]{16,}\b|\b" + "AIza" + r"[A-Za-z0-9_\-]{20,}\b|\b" + "AKIA" + r"[0-9A-Z]{16}\b)"
)
_PY_C_RE = re.compile(r"\bpython(?:3(?:\.\d+)?)?\s+(?:-[A-Za-z]+\s+)*-c\b")


def _reject_nonfinite(tok: str) -> Any:
    raise ValueError(f"Non-RFC8259 constant rejected: {tok}")


def _cstr(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _cint(node: ast.AST | None) -> int | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool) else None


def _is_num(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return True
    return isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) and _is_num(node.operand)


def _str_span(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return max(len(node.value.splitlines()), getattr(node, "end_lineno", node.lineno) - node.lineno + 1)
    if isinstance(node, ast.JoinedStr):
        return getattr(node, "end_lineno", node.lineno) - node.lineno + 1
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        if _str_span(node.left) is not None or _str_span(node.right) is not None:
            return getattr(node, "end_lineno", node.lineno) - node.lineno + 1
    return None


def _span_lines(node: ast.AST) -> range:
    return range(node.lineno, getattr(node, "end_lineno", node.lineno) + 1)


def _collect_sets(tree: ast.AST) -> tuple[set[int], set[int], set[int]]:
    blocklist: set[int] = set()
    for node in getattr(tree, "body", ()):
        name = (
            node.targets[0].id if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
            else node.target.id if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) else ""
        )
        if name and any(k in name.upper() for k in _BLOCKLIST_KEYS):
            blocklist.update(_span_lines(node))
    re_lines: set[int] = set()
    doc_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "compile":
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "re":
                re_lines.update(_span_lines(node))
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", ())
            if body and isinstance(body[0], ast.Expr) and _cstr(body[0].value) is not None:
                doc_lines.update(_span_lines(body[0]))
    return blocklist, re_lines, doc_lines


def _is_ref_audios(node: ast.AST) -> bool:
    return (
        (isinstance(node, ast.Name) and node.id == "ref_audios")
        or (isinstance(node, ast.Attribute) and node.attr == "ref_audios")
        or (isinstance(node, ast.BoolOp) and any(_is_ref_audios(v) for v in node.values))
        or (isinstance(node, ast.Call) and any(_is_ref_audios(a) for a in node.args))
    )


def _is_py_c_call(node: ast.Call) -> bool:
    if not node.args or not isinstance(node.args[0], (ast.List, ast.Tuple)):
        return False
    elts = [_cstr(e) for e in node.args[0].elts]
    if "-c" not in elts:
        return False
    idx = elts.index("-c")
    head = " ".join(s or "" for s in elts[:idx]).lower()
    return "python" in head or (idx > 0 and isinstance(node.args[0].elts[0], ast.Attribute) and node.args[0].elts[0].attr == "executable")


def _is_noop_body(body: list[ast.stmt]) -> bool:
    if len(body) != 1:
        return False
    st = body[0]
    if isinstance(st, ast.Pass):
        return True
    if isinstance(st, ast.Return):
        v = st.value
        return v is None or (isinstance(v, ast.Constant) and v.value in (None, False, "")) or (isinstance(v, (ast.List, ast.Tuple, ast.Dict)) and not getattr(v, "elts", getattr(v, "keys", None)))
    return False


def _canon_const(name: str | None) -> str | None:
    if not name:
        return None
    mapped = _CANON_ALIASES.get(name, name)
    return mapped if mapped in _CANON_CONSTS else None


def _check_backend_registry(path: Path, rel: str) -> dict[str, list[dict[str, Any]]]:
    missing: list[dict[str, Any]] = []
    aliases: list[dict[str, Any]] = []
    if not path.is_file():
        return {"missing_builder": missing, "fake_alias": aliases}
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), rel)
    except (SyntaxError, UnicodeDecodeError):
        return {"missing_builder": missing, "fake_alias": aliases}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_build_longlive_v2_dispatch":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "_build_wan22_apache_dispatch":
                    aliases.append({"file": rel, "line": sub.lineno, "detail": "longlive_v2_apache aliases wan22_apache"})
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "register":
            if not node.args or not isinstance(node.args[0], ast.Call):
                continue
            sc = node.args[0]
            if not (isinstance(sc.func, ast.Name) and sc.func.id == "VideoBackendSpec"):
                continue
            skw = {kw.arg: kw.value for kw in sc.keywords if kw.arg}
            rkw = {kw.arg: kw.value for kw in node.keywords if kw.arg}
            bid = _cstr(skw.get("backend_id")) or "<dynamic>"
            has_builder = "builder" in rkw and not (isinstance(rkw["builder"], ast.Constant) and rkw["builder"].value is None)
            status = _cstr(skw.get("status"))
            meta = skw.get("runtime_metadata")
            if status is None and isinstance(meta, ast.Dict):
                for k, v in zip(meta.keys, meta.values):
                    if _cstr(k) == "status":
                        status = _cstr(v)
            if not has_builder and status != "planned_stub":
                missing.append({"file": rel, "line": node.lineno, "backend_id": bid, "status": status or "unspecified"})
    return {"missing_builder": missing, "fake_alias": aliases}


def _check_optics_mapping(root: Path) -> list[dict[str, Any]]:
    cp, rp = root / "koma_h3" / "contracts.py", root / "koma_h3" / "harness" / "surgical_repair.py"
    if not (cp.is_file() and rp.is_file()):
        return []
    try:
        ctree = ast.parse(cp.read_text(encoding="utf-8"), "contracts.py")
        rtree = ast.parse(rp.read_text(encoding="utf-8"), "surgical_repair.py")
    except (SyntaxError, UnicodeDecodeError):
        return []
    codes: set[str] = set()
    mapping: dict[str, str] = {}
    for node in ctree.body:
        tgt = node.target if isinstance(node, ast.AnnAssign) else (node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None)
        if isinstance(tgt, ast.Name) and tgt.id == "OPTICS_DEFECT_CODES" and node.value is not None:
            codes.update(s for sub in ast.walk(node.value) if (s := _cstr(sub)) and s.startswith("DEFECT_"))
    for node in rtree.body:
        tgt = node.target if isinstance(node, ast.AnnAssign) else (node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None)
        if isinstance(tgt, ast.Name) and tgt.id == "DEFECT_TO_REPAIR_ACTION" and isinstance(node.value, ast.Dict):
            for k, v in zip(node.value.keys, node.value.values):
                if (ks := _cstr(k)) and (vs := _cstr(v)):
                    mapping[ks] = vs
    out: list[dict[str, Any]] = []
    for code in sorted(codes):
        act = mapping.get(code)
        if act is None:
            out.append({"code": code, "issue": "missing_from_DEFECT_TO_REPAIR_ACTION"})
        elif act == "fun_controlnet_masked_inpaint":
            out.append({"code": code, "issue": "routed_to_masked_inpaint"})
    return out


def _check_subprocess_imports(root: Path) -> dict[str, Any]:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"}
    heavy = sorted(HEAVY_MODULES)
    probe = "\n".join([
        "import importlib, json, sys",
        f"sys.path.insert(0, {str(root)!r})",
        "loaded = {}",
        "for mod in ('koma_h3', 'koma_h3.cli'):",
        "    importlib.import_module(mod)",
        f"    loaded[mod] = [m for m in {heavy!r} if m in sys.modules]",
        "print(json.dumps(loaded))",
    ])
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", "-c", probe],
        cwd=str(root), env=env, capture_output=True, text=True, encoding="utf-8", check=False,
    )
    if proc.returncode != 0:
        return {"ok": False, "error": (proc.stderr or proc.stdout).strip()[:400], "leaked": {}}
    loaded = json.loads(proc.stdout.strip())
    leaked = {k: v for k, v in loaded.items() if v}
    return {"ok": not leaked, "error": "", "leaked": leaked}


def _scan_text_lines(rel: str, text: str, f: dict[str, list[Any]], block: set[int], re_ln: set[int], is_koma: bool) -> None:
    for ln_no, line in enumerate(text.splitlines(), 1):
        low = line.lower()
        if _VS_TOK in low:
            f["internal_repo_leaks"].append({"file": rel, "line": ln_no})
        if ln_no not in re_ln and _HOME_PATH_RE.search(line):
            f["local_user_paths"].append({"file": rel, "line": ln_no, "snippet": line.strip()[:100]})
        if _API_TOKEN_RE.search(line):
            f["api_token_leaks"].append({"file": rel, "line": ln_no})
        if ln_no not in block:
            for tok in _BANNED_ALL + (_BANNED_KOMA if is_koma else ()):
                if tok.lower() in low:
                    f["banned_tokens"].append({"file": rel, "line": ln_no, "token": tok})


def _scan_py(rel: str, text: str, f: dict[str, list[Any]]) -> None:
    try:
        tree = ast.parse(text, rel)
    except SyntaxError as exc:
        f["syntax_errors"].append({"file": rel, "line": exc.lineno or 0, "error": exc.msg})
        return
    is_koma, is_critic = rel.startswith("koma_h3/"), rel.startswith("koma_h3/critic/")
    block, re_ln, doc_ln = _collect_sets(tree)
    _scan_text_lines(rel, text, f, block, re_ln, is_koma)
    for node in tree.body:
        if not is_koma:
            continue
        if isinstance(node, ast.Import):
            for a in node.names:
                if (top := a.name.split(".")[0]) in HEAVY_MODULES:
                    f["top_level_heavy_imports"].append({"file": rel, "line": node.lineno, "module": top})
        elif isinstance(node, ast.ImportFrom) and node.module and (top := node.module.split(".")[0]) in HEAVY_MODULES:
            f["top_level_heavy_imports"].append({"file": rel, "line": node.lineno, "module": top})
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _SA3_TOK in node.value.lower() and node.lineno not in block and node.lineno not in doc_ln:
                f["sageattn3_defaults"].append({"file": rel, "line": node.lineno, "snippet": node.value[:80]})
            if is_koma and node.lineno not in doc_ln and _PY_C_RE.search(node.value):
                f["inline_workers"].append({"file": rel, "line": node.lineno, "kind": "python_c_string"})
        elif isinstance(node, ast.Call):
            if is_koma and _is_py_c_call(node):
                f["inline_workers"].append({"file": rel, "line": node.lineno, "kind": "subprocess_python_c"})
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr in ("dump", "dumps") and isinstance(fn.value, ast.Name) and fn.value.id == "json":
                kw = {k.arg: k.value for k in node.keywords}
                if "allow_nan" not in kw:
                    f["json_missing_allow_nan"].append({"file": rel, "line": node.lineno})
                elif isinstance(kw["allow_nan"], ast.Constant) and kw["allow_nan"].value is not False:
                    f["json_allow_nan_true"].append({"file": rel, "line": node.lineno})
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            if (up := _cint(node.slice.upper)) is not None and up > 3 and _is_ref_audios(node.value):
                f["ref_audios_overflow"].append({"file": rel, "line": node.lineno, "slice_upper": up})
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and "WORKER" in t.id and ("SRC" in t.id or "CODE" in t.id):
                    if (sp := _str_span(node.value)) is not None and sp >= 5:
                        f["inline_workers"].append({"file": rel, "line": node.lineno, "kind": t.id, "lines": sp})
                if is_koma and isinstance(t, ast.Name) and (cc := _canon_const(t.id)):
                    f["constant_defs"].append({"name": cc, "file": rel, "line": node.lineno})
                if is_koma and isinstance(t, ast.Subscript) and _is_num(node.value) and (cc := _canon_const(_cstr(t.slice))):
                    f["constant_defs"].append({"name": cc, "file": rel, "line": node.lineno})
        elif isinstance(node, ast.AnnAssign) and is_koma and isinstance(node.target, ast.Name) and node.value is not None:
            if cc := _canon_const(node.target.id):
                f["constant_defs"].append({"name": cc, "file": rel, "line": node.lineno})
        elif isinstance(node, ast.Dict) and is_koma:
            for k, v in zip(node.keys, node.values):
                if _is_num(v) and (cc := _canon_const(_cstr(k))):
                    f["constant_defs"].append({"name": cc, "file": rel, "line": k.lineno})
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and is_koma:
            defs = list(node.args.defaults)
            names = [a.arg for a in node.args.args[-len(defs):]] if defs else []
            for an, dv in list(zip(names, defs)) + [(a.arg, d) for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults) if d is not None]:
                if _is_num(dv) and (cc := _canon_const(an)) and cc != "MASTER_SAMPLE_RATE_HZ":
                    f["constant_defs"].append({"name": cc, "file": rel, "line": dv.lineno})
        elif isinstance(node, ast.ExceptHandler) and _is_noop_body(node.body):
            excs = [node.type.id] if isinstance(node.type, ast.Name) else ([e.id for e in node.type.elts if isinstance(e, ast.Name)] if isinstance(node.type, ast.Tuple) else (["BARE"] if node.type is None else []))
            if is_critic and any(e in ("FileNotFoundError", "Exception", "BARE") for e in excs):
                f["critic_silent_except_pass"].append({"file": rel, "line": node.lineno, "exc": excs})
            elif is_koma and len(node.body) == 1 and isinstance(node.body[0], ast.Pass) and any(e in ("Exception", "BARE") for e in excs):
                f["silent_except_pass"].append({"file": rel, "line": node.lineno, "exc": excs})


def run_audit(*, root: Path = REPO_ROOT, mode: str = "baseline", phase: int = 0, skip_subprocess: bool = False) -> dict[str, Any]:
    root = root.resolve()
    py_files = (sorted((root / "koma_h3").rglob("*.py")) if (root / "koma_h3").is_dir() else []) + (sorted((root / "scripts").glob("*.py")) if (root / "scripts").is_dir() else [])
    toml_p = root / "pyproject.toml"
    targets = py_files + ([toml_p] if toml_p.is_file() else [])
    cfgs = sorted((root / "config").glob("*.json")) if (root / "config").is_dir() else []
    keys = (
        "encoding_issues", "syntax_errors", "json_config_issues", "json_allow_nan_true", "json_missing_allow_nan",
        "internal_repo_leaks", "local_user_paths", "api_token_leaks", "banned_tokens", "sageattn3_defaults",
        "top_level_heavy_imports", "inline_workers", "ref_audios_overflow", "critic_silent_except_pass",
        "silent_except_pass", "constant_defs", "files_over_550_loc", "missing_phase2_modules", "missing_phase3_modules",
    )
    findings: dict[str, list[Any]] = {k: [] for k in keys}
    file_table: list[dict[str, Any]] = []
    for p in targets:
        rel, raw = p.relative_to(root).as_posix(), p.read_bytes()
        bom, crlf = raw.startswith(b"\xef\xbb\xbf"), b"\r" in raw
        try:
            text, u8 = raw.decode("utf-8"), True
        except UnicodeDecodeError:
            text, u8 = raw.decode("utf-8", errors="replace"), False
        loc = len(text.splitlines())
        file_table.append({"path": rel, "loc": loc, "bytes": len(raw), "bom": bom, "crlf": crlf, "utf8_ok": u8})
        if bom or crlf or not u8:
            findings["encoding_issues"].append({"file": rel, "bom": bom, "crlf": crlf, "utf8_ok": u8})
        if loc > LOC_LIMIT:
            findings["files_over_550_loc"].append({"file": rel, "loc": loc})
        if p.suffix == ".py":
            _scan_py(rel, text, findings)
        else:
            _scan_text_lines(rel, text, findings, set(), set(), False)
    for jp in cfgs:
        rel, raw = jp.relative_to(root).as_posix(), jp.read_bytes()
        try:
            if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw:
                findings["encoding_issues"].append({"file": rel, "bom": raw.startswith(b"\xef\xbb\xbf"), "crlf": b"\r" in raw, "utf8_ok": True})
            json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite)
        except Exception as exc:  # noqa: BLE001
            findings["json_config_issues"].append({"file": rel, "error": str(exc)[:160]})
    by_const: dict[str, set[str]] = {}
    for entry in findings["constant_defs"]:
        by_const.setdefault(entry["name"], set()).add(f"{entry['file']}:{entry['line']}")
    dup_consts = {k: sorted(v) for k, v in sorted(by_const.items()) if len({x.split(":")[0] for x in v}) > 1 or (k != "min_f0_pitch_iqr_st" and len(v) > 1)}
    reg = _check_backend_registry(root / "koma_h3" / "runtime" / "backend_registry.py", "koma_h3/runtime/backend_registry.py")
    optics = _check_optics_mapping(root)
    subproc = {"ok": True, "skipped": True, "error": "", "leaked": {}} if skip_subprocess else _check_subprocess_imports(root)
    koma_root = root / "koma_h3"
    koma_names = {p.name for p in koma_root.rglob("*.py")} if koma_root.is_dir() else set()
    findings["missing_phase2_modules"] = [m for m in _PHASE2_MODS if m not in koma_names]
    findings["missing_phase3_modules"] = [m for m in _PHASE3_MODS if m not in koma_names]
    if not ((koma_root / "satsuei").is_dir() and any(p.name != "__init__.py" for p in (koma_root / "satsuei").glob("*.py"))):
        findings["missing_phase3_modules"].append("satsuei/")
    koma_over = [x for x in findings["files_over_550_loc"] if x["file"].startswith("koma_h3/")]
    phase1_over = [x for x in koma_over if _is_phase1_spine(x["file"])]
    pv: dict[str, list[str]] = {f"phase_{i}": [] for i in range(4)}
    for k in ("encoding_issues", "syntax_errors", "json_config_issues", "json_allow_nan_true", "internal_repo_leaks", "local_user_paths", "api_token_leaks", "banned_tokens", "sageattn3_defaults", "ref_audios_overflow"):
        if findings[k]:
            pv["phase_0"].append(f"{k}:{len(findings[k])}")
    for lbl, seq in (("backend_missing_builder", reg["missing_builder"]), ("backend_fake_alias", reg["fake_alias"]), ("optics_mapping_issues", optics)):
        if seq:
            pv["phase_0"].append(f"{lbl}:{len(seq)}")
    for lbl, seq in (("inline_workers", findings["inline_workers"]), ("critic_silent_except_pass", findings["critic_silent_except_pass"]), ("duplicate_constants", dup_consts), ("koma_phase1_files_over_550_loc", phase1_over)):
        if seq:
            pv["phase_1"].append(f"{lbl}:{len(seq)}")
    if findings["missing_phase2_modules"]:
        pv["phase_2"].append(f"missing_phase2_modules:{len(findings['missing_phase2_modules'])}")
    if findings["missing_phase3_modules"]:
        pv["phase_3"].append(f"missing_phase3_modules:{len(findings['missing_phase3_modules'])}")
    if koma_over:
        pv["phase_3"].append(f"koma_files_over_550_loc:{len(koma_over)}")
    if not subproc["ok"]:
        pv["phase_3"].append("subprocess_heavy_import_leak")
    if findings["top_level_heavy_imports"]:
        pv["phase_3"].append(f"top_level_heavy_imports:{len(findings['top_level_heavy_imports'])}")
    active = [e for i in range(phase + 1) for e in pv[f"phase_{i}"]]
    return {
        "schema_version": "2.0", "mode": mode, "phase": phase, "root": root.name,
        "status": "PASS" if not active else "FAIL", "files_scanned": len(targets),
        "config_jsons_scanned": len(cfgs), "total_loc": sum(x["loc"] for x in file_table),
        "files_over_550_loc_count": len(findings["files_over_550_loc"]),
        "koma_files_over_550_loc_count": len(koma_over), "active_error_count": len(active),
        "active_errors": active, "phase_violations": pv,
        "violation_counts": {**{k: len(v) for k, v in findings.items() if k != "constant_defs"}, "duplicate_constants": len(dup_consts), "backend_missing_builder": len(reg["missing_builder"]), "backend_fake_alias": len(reg["fake_alias"]), "optics_mapping_issues": len(optics)},
        "subprocess_import_check": subproc, "backend_registry": reg,
        "optics_mapping_issues": optics, "duplicate_constants": dup_consts,
        "findings": findings, "files": sorted(file_table, key=lambda x: (-x["loc"], x["path"])),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-trust full-file auditor for open-koma v2.0.")
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--mode", choices=("baseline", "strict"), default="baseline")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--phase", type=int, choices=(0, 1, 2, 3), default=0)
    ap.add_argument("--skip-subprocess", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    mode = "strict" if args.strict else args.mode
    report = run_audit(root=args.root, mode=mode, phase=args.phase, skip_subprocess=args.skip_subprocess)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes((json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print(f"[zero-trust] mode={mode} phase={args.phase} status={report['status']} files={report['files_scanned']} configs={report['config_jsons_scanned']} total_loc={report['total_loc']} over550={report['files_over_550_loc_count']} active_errors={report['active_error_count']}")
    for err in report["active_errors"]:
        print(f"  GATE: {err}")
    return 0 if (mode == "baseline" or report["status"] == "PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
