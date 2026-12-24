#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""LOC ratchet and strangler-convergence auditor for open-koma (pure stdlib, offline)."""
from __future__ import annotations
import argparse, ast, json, re
from pathlib import Path
from typing import Any
REPO_ROOT = Path(__file__).resolve().parents[1]
BUDGET_REL = "config/loc_ratchet_budget.json"
HEAVY_MODULES = frozenset({"torch", "cv2", "scipy", "PIL", "onnxruntime", "diffusers", "transformers", "insightface", "numpy"})
_KOMA_MODULE_RE = re.compile(r"\bkoma_h3(?:\.[A-Za-z_]\w*)+")
_SKIP_DOC_DIRS = frozenset({".git", "build", "work", "__pycache__", ".venv", "node_modules"})


def _reject_constant(token: str) -> Any:
    raise ValueError(f"non-RFC8259 JSON constant rejected: {token}")
def _loc(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())
def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()
def _module_name(path: Path, root: Path) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)
def _string_values(node: ast.AST | None) -> list[str]:
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return _string_values(node.args[0]) if isinstance(node, ast.Call) and node.args else []


def _load_budget(root: Path) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    try:
        raw = (root / BUDGET_REL).read_bytes()
        if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw: errors.append("config_encoding: BOM or CRLF in budget JSON")
        budget = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except Exception as exc:  # noqa: BLE001
        return {}, [f"config: cannot load {BUDGET_REL}: {exc}"]
    if not isinstance(budget, dict): return {}, ["config: budget root must be a JSON object"]
    if budget.get("schema_version") != "1.0": errors.append("config: schema_version must be '1.0'")
    for key, fallback in (("v3_core_max_loc", 6500), ("v3_per_file_max_loc", 450), ("legacy_max_loc", 51200)):
        val = budget.get(key)
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            errors.append(f"config: {key} must be a positive integer"); budget[key] = fallback
    band = budget.get("legacy_phase3_target_band")
    if not (isinstance(band, list) and len(band) == 2 and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in band) and band[0] <= band[1]):
        errors.append("config: legacy_phase3_target_band must be [low, high] positive ints"); budget["legacy_phase3_target_band"] = [12000, 16000]
    forbidden = budget.get("forbidden_v3_legacy_imports")
    if not (isinstance(forbidden, list) and all(isinstance(x, str) and x for x in forbidden)):
        errors.append("config: forbidden_v3_legacy_imports must be a string list"); budget["forbidden_v3_legacy_imports"] = []
    if budget.get("allow_legacy_facade_growth") is not False: errors.append("config: allow_legacy_facade_growth must be false")
    return budget, errors
def _resolve_from(path: Path, root: Path, node: ast.ImportFrom) -> str:
    base = node.module or ""
    if not node.level:
        return base
    mod = _module_name(path, root)
    pkg = mod.split(".") if path.name == "__init__.py" else mod.split(".")[:-1]
    up = node.level - 1
    return ".".join((pkg[: max(0, len(pkg) - up)] if up else pkg) + ([base] if base else []))


def _add_prefix_refs(text: str, rel: str, refs: dict[str, set[str]], koma_mods: set[str]) -> None:
    for match in _KOMA_MODULE_RE.findall(text):
        parts = match.split(".")
        for idx in range(3, len(parts) + 1):
            prefix = ".".join(parts[:idx])
            if prefix in koma_mods:
                refs.setdefault(prefix, set()).add(rel)
def _collect_refs(root: Path, py_files: list[Path], koma_mods: set[str]) -> dict[str, set[str]]:
    refs: dict[str, set[str]] = {}
    def add(mod: str, src: str) -> None:
        refs.setdefault(mod, set()).add(src)
    for path in py_files:
        rel = _rel(path, root)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), rel)
        except (SyntaxError, UnicodeDecodeError): continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    add(alias.name, rel)
            elif isinstance(node, ast.ImportFrom):
                base = _resolve_from(path, root, node)
                add(base, rel)
                for alias in node.names:
                    if alias.name != "*":
                        add(f"{base}.{alias.name}" if base else alias.name, rel)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "koma_h3." in node.value:
                _add_prefix_refs(node.value, rel, refs, koma_mods)
    for path in sorted(root.rglob("*.md")):
        if not any(part in _SKIP_DOC_DIRS for part in path.relative_to(root).parts):
            try:
                _add_prefix_refs(path.read_text(encoding="utf-8"), _rel(path, root), refs, koma_mods)
            except (OSError, UnicodeDecodeError):
                pass
    return refs


def _zero_trust_whitelist(root: Path) -> tuple[set[str], set[str], set[str]]:
    files, names, prefixes = set(), set(), {"koma_h3/satsuei/"}
    path = root / "scripts" / "zero_trust_audit.py"
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), "zero_trust_audit.py") if path.is_file() else None
    except (SyntaxError, UnicodeDecodeError): tree = None
    for node in (tree.body if tree is not None else ()):
        target, value = None, getattr(node, "value", None)
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target = node.target.id
        if not target:
            continue
        vals = _string_values(value)
        if "MODS" in target: names.update(vals)
        elif "SPINE_FILES" in target: files.update(vals)
        elif "SPINE_PREFIXES" in target: prefixes.update(vals)
    return files, names, prefixes


def _is_doc_expr(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)
def _is_main_guard(stmt: ast.If) -> bool:
    test = stmt.test
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)):
        return False
    left, right = test.left, test.comparators[0]
    return isinstance(left, ast.Name) and left.id == "__name__" and isinstance(right, ast.Constant) and right.value == "__main__"
def _thin_callable(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    body = list(node.body)
    if body and _is_doc_expr(body[0]):
        body = body[1:]
    return (len(body) <= 3 and any(isinstance(s, ast.Return) for s in body)
            and all(isinstance(s, (ast.Assign, ast.AnnAssign, ast.Return, ast.Raise, ast.Expr, ast.Pass)) for s in body))
def _thin_class(node: ast.ClassDef) -> bool:
    body = list(node.body)
    if body and _is_doc_expr(body[0]):
        body = body[1:]
    return (len(body) <= 2 and all(isinstance(s, (ast.Assign, ast.AnnAssign, ast.Pass, ast.Expr))
            or (isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and _thin_callable(s)) for s in body))
def _is_compat_facade(path: Path, root: Path) -> bool:
    if path.name == "__init__.py" or "v3" in path.relative_to(root).parts: return False
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError): return False
    body = list(tree.body)
    if body and _is_doc_expr(body[0]):
        body = body[1:]
    has_reexport = has_all = False
    callables = 0
    for stmt in body:
        if isinstance(stmt, ast.Import):
            continue
        if isinstance(stmt, ast.ImportFrom):
            if ((stmt.module or "").startswith("koma_h3") or stmt.level > 0) and any(a.name != "annotations" for a in stmt.names):
                has_reexport = True
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            has_all = has_all or any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            callables += 1
            if not _thin_callable(stmt): return False
        elif isinstance(stmt, ast.ClassDef):
            callables += 1
            if not _thin_class(stmt): return False
        elif isinstance(stmt, ast.If):
            if not _is_main_guard(stmt) and not (len(stmt.body) <= 2 and all(isinstance(s, ast.Raise) for s in stmt.body)): return False
        else:
            return False
    return bool(has_reexport and has_all and callables <= 1)
def _v3_ast_findings(v3_files: list[Path], root: Path, forbidden: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    legacy_hits, heavy_hits = [], []
    prefixes = tuple(p.rstrip(".") for p in forbidden if isinstance(p, str) and p.strip())
    def hit_forbidden(mod: str) -> bool:
        return any(mod == pref or mod.startswith(pref + ".") for pref in prefixes)
    for path in v3_files:
        rel = _rel(path, root)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), rel)
        except (SyntaxError, UnicodeDecodeError): continue
        for node in ast.walk(tree):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else ([_resolve_from(path, root, node)] if isinstance(node, ast.ImportFrom) else [])
            for mod in mods:
                if hit_forbidden(mod): legacy_hits.append({"file": rel, "line": node.lineno, "module": mod})
        for node in tree.body:
            tops = ([a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import)
                    else ([node.module.split(".")[0]] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else []))
            for top in tops:
                if top in HEAVY_MODULES: heavy_hits.append({"file": rel, "line": node.lineno, "module": top})
    return legacy_hits, heavy_hits


def run_audit(root: Path = REPO_ROOT, *, mode: str = "baseline") -> dict[str, Any]:
    root = root.resolve()
    budget, violations = _load_budget(root)
    koma_root = root / "koma_h3"
    koma_files = sorted(koma_root.rglob("*.py")) if koma_root.is_dir() else []
    v3_files = [p for p in koma_files if p.relative_to(koma_root).parts[:1] == ("v3",)]
    v3_set = set(v3_files)
    legacy_files = [p for p in koma_files if p not in v3_set]
    v3_locs = {_rel(p, root): _loc(p) for p in v3_files}
    legacy_locs = {_rel(p, root): _loc(p) for p in legacy_files}
    v3_loc, legacy_loc = sum(v3_locs.values()), sum(legacy_locs.values())
    total_loc = v3_loc + legacy_loc
    max_file = max(v3_locs, key=lambda k: (v3_locs[k], k), default="")
    max_file_loc = v3_locs.get(max_file, 0)
    core_max, per_file_max = budget.get("v3_core_max_loc", 6500), budget.get("v3_per_file_max_loc", 450)
    legacy_max = budget.get("legacy_max_loc", 51200)
    band, forbidden = budget.get("legacy_phase3_target_band", [12000, 16000]), budget.get("forbidden_v3_legacy_imports", [])
    legacy_hits, heavy_hits = _v3_ast_findings(v3_files, root, forbidden)
    over_files = [{"file": rel, "loc": loc} for rel, loc in sorted(v3_locs.items()) if loc > per_file_max]
    if v3_loc > core_max:
        violations.append(f"v3_core_loc:{v3_loc}>{core_max}")
    violations.extend(f"v3_per_file_loc:{x['file']}:{x['loc']}>{per_file_max}" for x in over_files)
    if legacy_loc > legacy_max:
        violations.append(f"legacy_loc:{legacy_loc}>{legacy_max}")
    violations.extend(f"forbidden_v3_legacy_import:{x['file']}:{x['line']}:{x['module']}" for x in legacy_hits)
    violations.extend(f"v3_top_level_heavy_import:{x['file']}:{x['line']}:{x['module']}" for x in heavy_hits)
    compat_details = [{"path": _rel(p, root), "loc": legacy_locs[_rel(p, root)]} for p in legacy_files if _is_compat_facade(p, root)]
    compat_paths = [item["path"] for item in compat_details]
    py_files = list(koma_files)
    for sub in ("scripts", "tests"):
        folder = root / sub
        if folder.is_dir(): py_files.extend(sorted(folder.rglob("*.py")))
    koma_mods = {_module_name(p, root) for p in koma_files}
    refs = _collect_refs(root, py_files, koma_mods)
    wl_files, wl_names, wl_prefixes = _zero_trust_whitelist(root)
    islands: list[str] = []
    for path in koma_files:
        rel = _rel(path, root)
        if path.name in ("__init__.py", "__main__.py", "cli.py") or "_workers" in path.relative_to(root).parts:
            continue
        if rel in wl_files or path.name in wl_names or any(rel.startswith(pref) for pref in wl_prefixes):
            continue
        if not any(src != rel for src in refs.get(_module_name(path, root), set())):
            islands.append(rel)
    islands = sorted(islands)
    status = "PASS" if not violations else "FAIL"
    ratio = v3_loc / total_loc if total_loc else 0.0
    v3_section = {"files": len(v3_files), "loc": v3_loc, "max_file_loc": max_file_loc, "max_file": max_file, "core_max_loc": core_max, "per_file_max_loc": per_file_max, "within_core_budget": v3_loc <= core_max, "within_per_file_budget": not over_files, "files_over_per_file_budget": over_files, "forbidden_legacy_imports": legacy_hits, "top_level_heavy_imports": heavy_hits}
    legacy_section = {"files": len(legacy_files), "loc": legacy_loc, "max_loc": legacy_max, "headroom_loc": legacy_max - legacy_loc, "within_budget": legacy_loc <= legacy_max, "phase3_target_band": band, "above_phase3_target_band": legacy_loc > band[1], "allow_facade_growth": budget.get("allow_legacy_facade_growth")}
    inventory = {"compat_facade_count": len(compat_paths), "compat_facades": compat_paths, "compat_facade_details": compat_details, "compat_facade_loc": sum(item["loc"] for item in compat_details), "zero_ref_island_count": len(islands), "zero_ref_islands": islands}
    return {
        "schema_version": "1.0", "mode": mode, "status": status, "budget_file": BUDGET_REL,
        "v3_loc": v3_loc, "legacy_loc": legacy_loc, "total_koma_loc": total_loc, "total_koma_file_count": len(koma_files), "v3_adoption_ratio": ratio,
        "compat_facade_count": len(compat_paths), "compat_facades": compat_paths, "compat_facade_loc": sum(item["loc"] for item in compat_details), "compat_facade_details": compat_details,
        "zero_ref_island_count": len(islands), "zero_ref_islands": islands, "v3": v3_section, "legacy": legacy_section, "inventory": inventory,
        "violations": violations, "violation_count": len(violations),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LOC ratchet and strangler convergence auditor for open-koma.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--json", action="store_true", help="Emit strict RFC-8259 JSON report.")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on any ratchet violation.")
    args = parser.parse_args(argv)
    mode = "strict" if args.strict else "baseline"
    report = run_audit(root=args.root, mode=mode)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    else:
        print(f"[loc-ratchet] mode={mode} status={report['status']} v3_loc={report['v3_loc']} legacy_loc={report['legacy_loc']} adoption={report['v3_adoption_ratio']:.4f} facades={report['compat_facade_count']} islands={report['zero_ref_island_count']} violations={report['violation_count']}")
        for item in report["violations"]:
            print(f"  GATE: {item}")
    return 0 if (not args.strict or report["status"] == "PASS") else 1
if __name__ == "__main__":
    raise SystemExit(main())
