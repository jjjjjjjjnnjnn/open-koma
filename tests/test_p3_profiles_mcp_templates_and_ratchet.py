# SPDX-License-Identifier: Apache-2.0
"""Phase 3 (0.5.4.dev0) offline tests: profiles, stdio MCP, CLI run, Apache templates, LOC ratchet."""

from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

from koma_h3 import __version__
from koma_h3.cli import main
from koma_h3.v3.brain import QDCreativeBrain, lint_shot_graph_playability
from koma_h3.v3.compiler import HybridShotGraphCompiler
from koma_h3.v3.funnel import shot_graph_v3_from_dict
from koma_h3.v3.mcp_server import (
    MCP_PROTOCOL_VERSION,
    MCP_TOOL_SPECS,
    handle_jsonrpc_request,
    serve_stdio,
)
from koma_h3.v3.profiles import RUNTIME_PROFILES, resolve_runtime_profile

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATES_DIR = REPO_ROOT / "examples" / "templates"
WISH = "古天文台日晷悬案"
ALL_SHOTS = ["S01", "S02", "S03", "S04", "S05"]
EXPECTED_TOOLS = ["koma_wish_draft", "koma_inspect_graph", "koma_patch_shot", "koma_render_hero", "koma_job_submit", "koma_job_status", "koma_draft_review_packet", "koma_apply_critic_patch", "koma_select_scene_take", "koma_retry_scene"]
BAD_PATHS = ("../secret.json", "/etc/passwd", "C:\\Windows\\win.ini", "a\x00b")

def _reject_constant(token: str) -> object:
    raise ValueError(f"non-RFC8259 constant: {token}")

def _strict_dumps(payload: object) -> str:
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    json.loads(text, parse_constant=_reject_constant)
    return text

def _call(req_id: int, name: str, arguments: dict) -> dict:
    req = {"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    return handle_jsonrpc_request(req)

def _payload(response: dict) -> dict:
    if "error" in response:
        raise AssertionError(f"unexpected JSON-RPC error: {response['error']}")
    result = response["result"]
    parsed = json.loads(result["content"][0]["text"], parse_constant=_reject_constant)
    if parsed != result["structuredContent"]:
        raise AssertionError("structuredContent and text payload diverged")
    _strict_dumps(parsed)
    return parsed

def _assert_error(test: unittest.TestCase, response: dict, code: int, req_id: int | None = None) -> dict:
    test.assertIn("error", response, response)
    test.assertNotIn("result", response)
    err = response["error"]
    test.assertEqual(set(err), {"code", "message"})
    test.assertEqual(err["code"], code)
    test.assertIsInstance(err["message"], str)
    test.assertTrue(err["message"].strip())
    if req_id is not None:
        test.assertEqual(response["id"], req_id)
    test.assertEqual(response["jsonrpc"], "2.0")
    return err

@contextmanager
def _chdir(path: Path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)

class TestRuntimeProfiles(unittest.TestCase):
    def test_colab_l4_and_local_8gb_parameters_and_forbidden_flags(self) -> None:
        expected = {
            "colab-l4": ("sm_89", 22, 1024, "w6a8", "primary_rd_and_hero"),
            "local-8gb": ("sm_120", 8, 512, "Q4_K", "offline_tests_and_coprocessor"),
            "sm120_8gb_safe": ("sm_120", 8, 512, "Q4_K", "sm120_safe_local_hero"),
            "l4_22gb_hero": ("sm_89", 22, 1024, "w6a8", "l4_22gb_hero_render"),
        }
        self.assertEqual(set(RUNTIME_PROFILES), set(expected))
        self.assertEqual(resolve_runtime_profile(), resolve_runtime_profile("local-8gb"))
        for name, (arch, vram, tile, quant, role) in expected.items():
            cfg = resolve_runtime_profile(name)
            self.assertEqual((cfg["profile"], cfg["gpu_arch"], cfg["vram_gb"], cfg["real_cugan_tile"], cfg["real_cugan_passes"], cfg["default_h3_quant"], cfg["voxcpm2_sample_rate"], cfg["target_canvas"], cfg["preferred_role"]),
                             (name, arch, vram, tile, 1, quant, 48000, [3840, 2160], role))
            self.assertTrue({"--highvram", "--normalvram"} <= set(cfg["forbidden_flags"]))
            self.assertFalse({"--highvram", "--normalvram"} & set(cfg["comfyui_args"]))
            self.assertIn("--reserve-vram", cfg["comfyui_args"])
            self.assertEqual(cfg["hardware_budget"]["real_cugan_tile"], tile)
            _strict_dumps(cfg)
        colab_args = resolve_runtime_profile("colab-l4")["comfyui_args"]
        self.assertEqual(colab_args[:4], ["--reserve-vram", "1.5", "--fast", "fp16_accumulation"])
        self.assertEqual(resolve_runtime_profile("local-8gb")["comfyui_args"], ["--reserve-vram", "1.0"])

    def test_fail_closed_license_and_region_gates(self) -> None:
        blocked_cases = (({"apache_only": True}, ""), ({"region": ""}, ""), ({"region": "DE"}, "EU"), ({"region": "EU"}, "EU"), ({"region": "UK"}, "UK"), ({"region": "US"}, "US"), ({"region": "KR"}, "KR"), ({"apache_only": True, "region": "CN"}, "CN"))
        for profile in RUNTIME_PROFILES:
            for kwargs, expected_region in blocked_cases:
                with self.subTest(profile=profile, kwargs=kwargs):
                    cfg = resolve_runtime_profile(profile, **kwargs)
                    self.assertEqual((cfg["h3_permitted"], cfg["license_policy"], cfg["h3_backends"], cfg["region"], cfg["requested_apache_only"], "minimax_h3_" in cfg["safe_prompt"]),
                                     (False, "apache_only", [], expected_region, bool(kwargs.get("apache_only")), True))
                    self.assertFalse(any(b.startswith("minimax_h3_") for b in cfg["allowed_backends"]))
                    _strict_dumps(cfg)
            for region in ("CN", "JP", "SG"):
                with self.subTest(profile=profile, opt_in_region=region):
                    cfg = resolve_runtime_profile(profile, apache_only=False, region=region)
                    self.assertEqual((cfg["h3_permitted"], cfg["license_policy"], cfg["requested_license_policy"]), (True, "regional_community_opt_in", "regional_community_opt_in"))
                    self.assertTrue("minimax_h3_a2" in cfg["h3_backends"] and "minimax_h3_a3" in cfg["allowed_backends"])
                    _strict_dumps(cfg)
        for bad_profile in ("unknown-gpu", "", "L4", None):
            with self.subTest(bad_profile=bad_profile):
                with self.assertRaises(ValueError):
                    resolve_runtime_profile(bad_profile)  # type: ignore[arg-type]
        for bad_kwargs in ({"apache_only": "yes"}, {"region": 123}):
            with self.assertRaises(ValueError):
                resolve_runtime_profile("local-8gb", **bad_kwargs)  # type: ignore[arg-type]

class TestStdioMcpServer(unittest.TestCase):
    def test_initialize_ping_tools_list_and_protocol_errors(self) -> None:
        init = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": MCP_PROTOCOL_VERSION}})
        res = init["result"]
        self.assertEqual((res["protocolVersion"], res["capabilities"], res["serverInfo"]), (MCP_PROTOCOL_VERSION, {"tools": {"listChanged": False}}, {"name": "open-koma-v3-mcp", "version": __version__}))
        self.assertTrue(res["instructions"])
        _strict_dumps(init)
        self.assertEqual(handle_jsonrpc_request({"jsonrpc": "2.0", "id": "p", "method": "ping"}), {"jsonrpc": "2.0", "id": "p", "result": {}})
        listed = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tools = listed["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], EXPECTED_TOOLS)
        self.assertEqual([t["name"] for t in MCP_TOOL_SPECS], EXPECTED_TOOLS)
        for tool in tools:
            self.assertEqual((tool["inputSchema"]["type"], tool["inputSchema"]["additionalProperties"]), ("object", False))
            self.assertTrue(tool["description"])
        _strict_dumps(listed)
        _assert_error(self, handle_jsonrpc_request("not-a-dict"), -32600)  # type: ignore[arg-type]
        _assert_error(self, handle_jsonrpc_request({"jsonrpc": "2.0", "id": True, "method": "ping"}), -32600)
        _assert_error(self, handle_jsonrpc_request({"jsonrpc": "1.0", "id": 3, "method": "ping"}), -32600, 3)
        _assert_error(self, handle_jsonrpc_request({"jsonrpc": "2.0", "id": 4}), -32600, 4)
        _assert_error(self, handle_jsonrpc_request({"jsonrpc": "2.0", "id": 5, "method": "ping", "params": []}), -32602, 5)
        _assert_error(self, handle_jsonrpc_request({"jsonrpc": "2.0", "id": 6, "method": "no/such"}), -32601, 6)
        _assert_error(self, _call(7, "koma_missing_tool", {}), -32602, 7)
        _assert_error(self, _call(8, "koma_inspect_graph", {"graph": [], "graph_path": "x.json"}), -32602, 8)

    def test_end_to_end_draft_inspect_patch_render_chain(self) -> None:
        draft = _payload(_call(1, "koma_wish_draft", {"wish": WISH, "profile": "local-8gb", "apache_only": True, "region": "DE", "style": "auto", "seed": 42}))
        self.assertEqual((draft["status"], draft["playability_passed"], draft["shot_count"], draft["checkpoint_dir"], draft["profile"]), ("paused_after_draft", True, 5, None, "local-8gb"))
        graph = draft["draft_graph"]
        self.assertEqual(graph["license_policy"], "apache_only")
        self.assertFalse(any(s["backend_id"].startswith("minimax_h3_") for s in graph["shots"]))
        _strict_dumps(draft)
        inspected = _payload(_call(2, "koma_inspect_graph", {"graph": graph, "apache_only": True, "region": "DE"}))
        self.assertTrue(inspected["valid"] and inspected["dag_valid"] and inspected["license_ok"] and inspected["region_ok"] and inspected["playability_passed"])
        self.assertEqual((inspected["render_order"], inspected["license_policy"], inspected["region"], inspected["graph_id"], inspected["contract_hash"], inspected["target_canvas"]),
                         (ALL_SHOTS, "apache_only", "EU", graph["graph_id"], graph["contract_hash"], [3840, 2160]))
        self.assertEqual((inspected["net_duration_budget"]["fps"], len(inspected["per_shot_budget"])), (24.0, 5))
        self.assertGreater(inspected["net_duration_budget"]["total_net_frames"], 0)
        self.assertFalse(any(b.startswith("minimax_h3_") for b in inspected["allowed_backends"]))
        _strict_dumps(inspected)
        rationale = _payload(_call(3, "koma_patch_shot", {"graph": graph, "shot_id": "S03", "patch": {"director_rationale": "只在监视器上改注释。"}}))
        self.assertEqual((rationale["rerender_required"], rationale["changed_shots"], rationale["unchanged_shots"], rationale["content_hash_changed"], rationale["contract_hash"], rationale["patched_graph"]["contract_hash"]),
                         (False, [], ALL_SHOTS, False, graph["contract_hash"], graph["contract_hash"]))
        _strict_dumps(rationale)
        dialogue = _payload(_call(4, "koma_patch_shot", {"graph": graph, "shot_id": "S03", "patch": {"dialogue_text": "Put the dial down and hold still."}}))
        self.assertEqual((dialogue["rerender_required"], dialogue["changed_shots"], dialogue["unchanged_shots"], dialogue["content_hash_changed"], dialogue["patched_shot"]["dialogue_text"]),
                         (True, ["S03"], ["S01", "S02", "S04", "S05"], True, "Put the dial down and hold still."))
        self.assertNotEqual(dialogue["contract_hash"], graph["contract_hash"])
        rebuilt = shot_graph_v3_from_dict(dialogue["patched_graph"])
        self.assertEqual(rebuilt.contract_hash, dialogue["contract_hash"])
        self.assertTrue(lint_shot_graph_playability(rebuilt)["passed"])
        denied = _call(5, "koma_patch_shot", {"graph": graph, "shot_id": "S03", "patch": {"backend_id": "minimax_h3_a2"}})
        err = _assert_error(self, denied, -32602, 5)
        self.assertIn("backend_id", err["message"])
        _strict_dumps(denied)
        hero = _payload(_call(6, "koma_render_hero", {"graph": dialogue["patched_graph"], "profile": "local-8gb", "apache_only": True, "region": "DE", "dry_run": True}))
        self.assertEqual((hero["status"], hero["hero_executed"], hero["profile"], hero["runtime_profile"]["license_policy"], hero["apache_only"], hero["region"], hero["graph_id"], hero["contract_hash"]),
                         ("completed_hero", True, "local-8gb", "apache_only", True, "EU", graph["graph_id"], dialogue["contract_hash"]))
        self.assertEqual((hero["rendered_shots"], hero["cached_shots"], len(hero["plan_hash"]), hero["hero_ledger"]["rendered_shots"]), (ALL_SHOTS, [], 64, ALL_SHOTS))
        self.assertTrue(all(not v for v in hero["hero_ledger"]["prompt_lint"].values()))
        _strict_dumps(hero)

    def test_security_adversarial_paths_and_h3_license_region_blocks(self) -> None:
        for bad in BAD_PATHS:
            with self.subTest(field="graph_path", bad=bad):
                resp = _call(10, "koma_inspect_graph", {"graph_path": bad, "apache_only": True})
                err = _assert_error(self, resp, -32602)
                self.assertNotIn("Traceback", err["message"])
                self.assertNotIn(bad, err["message"])
            with self.subTest(field="out_dir", bad=bad):
                resp = _call(11, "koma_wish_draft", {"wish": WISH, "out_dir": bad})
                _assert_error(self, resp, -32602)
            with self.subTest(field="checkpoint_dir", bad=bad):
                resp = _call(12, "koma_render_hero", {"checkpoint_dir": bad})
                _assert_error(self, resp, -32602)

        h3_graph = QDCreativeBrain().plan(
            WISH, license_policy="regional_community_opt_in", region="CN", seed=42,
        ).graph.to_dict()
        self.assertIn("minimax_h3_a2", {s["backend_id"] for s in h3_graph["shots"]})
        for args in (
            {"graph": h3_graph, "apache_only": True, "region": "DE"},
            {"graph": h3_graph, "apache_only": False, "region": "DE"},
            {"graph": h3_graph, "apache_only": True, "region": ""},
        ):
            with self.subTest(args={k: v for k, v in args.items() if k != "graph"}):
                resp = _call(13, "koma_inspect_graph", args)
                err = _assert_error(self, resp, -32001)
                self.assertIn("minimax_h3", err["message"])
        hero_resp = _call(14, "koma_render_hero", {
            "graph": h3_graph, "profile": "local-8gb", "apache_only": True, "region": "DE",
        })
        err = _assert_error(self, hero_resp, -32001, 14)
        self.assertTrue(err["message"])

    def test_serve_stdio_line_protocol_and_parse_errors(self) -> None:
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            "",
            "{not valid json",
            {"jsonrpc": "1.0", "id": 4, "method": "ping"},
            {"jsonrpc": "2.0", "id": 5, "method": "unknown/method"},
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {
                "name": "koma_inspect_graph", "arguments": {"graph_path": "../secret.json"}}},
        ]
        lines = [json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False) if isinstance(r, dict) else r for r in reqs]
        lines.append("\ufeff" + _strict_dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}))
        stdin = io.StringIO("\n".join(lines) + "\n")
        stdout = io.StringIO()
        self.assertEqual(serve_stdio(stdin, stdout), 0)
        raw_out = stdout.getvalue()
        self.assertNotIn("\r", raw_out)
        responses = [json.loads(line, parse_constant=_reject_constant) for line in raw_out.splitlines()]
        self.assertEqual(len(responses), 8)
        self.assertEqual([r["id"] for r in responses], [1, 2, 3, None, 4, 5, 6, 7])
        self.assertEqual([r["jsonrpc"] for r in responses], ["2.0"] * 8)
        self.assertEqual([r.get("error", {}).get("code") for r in responses], [None, None, None, -32700, -32600, -32601, -32602, None])
        self.assertEqual(responses[0]["result"]["protocolVersion"], MCP_PROTOCOL_VERSION)
        self.assertEqual([t["name"] for t in responses[2]["result"]["tools"]], EXPECTED_TOOLS)
        self.assertEqual(responses[7]["result"], {})
        for resp in responses:
            _strict_dumps(resp)

def _read_pyproject_version(path: Path) -> str:
    try:
        import tomllib
    except ModuleNotFoundError:
        text = path.read_text(encoding="utf-8")
        m = re.search(r'(?ms)^\[project\]\s.*?^version\s*=\s*"([^"]+)"', text)
        if not m:
            raise AssertionError(f"Could not find [project].version in {path}")
        return m.group(1)
    with path.open("rb") as handle:
        return tomllib.load(handle)["project"]["version"]


class TestCliAndVersion(unittest.TestCase):
    def test_cli_run_pause_json_and_version_consistency(self) -> None:
        self.assertEqual(__version__, "0.6.0a0")
        self.assertEqual(_read_pyproject_version(REPO_ROOT / "pyproject.toml"), __version__)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["run", WISH, "--profile", "local-8gb", "--apache-only", "--region", "DE",
                       "--pause-after-draft", "--dry-run", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue(), parse_constant=_reject_constant)
        _strict_dumps(payload)
        self.assertEqual(payload["status"], "paused_after_draft")
        self.assertFalse(payload["hero_executed"])
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["profile"], "local-8gb")
        self.assertEqual(payload["runtime_profile"]["license_policy"], "apache_only")
        self.assertFalse(payload["runtime_profile"]["h3_permitted"])
        self.assertEqual(payload["runtime_profile"]["region"], "EU")
        self.assertEqual(payload["graph"]["license_policy"], "apache_only")
        self.assertEqual(payload["graph"]["region"], "EU")
        self.assertEqual(len(payload["graph"]["shots"]), 5)
        self.assertTrue(payload["playability_passed"])
        backends = {s["backend_id"] for s in payload["graph"]["shots"]}
        self.assertFalse(any(b.startswith("minimax_h3_") for b in backends))
        self.assertIsNone(payload["checkpoint_dir"])
        ver_buf = io.StringIO()
        with redirect_stdout(ver_buf):
            with self.assertRaises(SystemExit) as ctx:
                main(["--version"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertEqual(ver_buf.getvalue().strip(), f"open-koma {__version__}")
        self.assertEqual(ver_buf.getvalue().strip(), "open-koma 0.6.0a0")

class TestOriginalTemplatesAndRatchet(unittest.TestCase):
    def test_exactly_four_apache_templates_all_compile_and_inspect_clean(self) -> None:
        files = sorted(TEMPLATES_DIR.glob("*.json"))
        self.assertEqual(
            [p.name for p in files],
            ["01_ink_wash_parable.json", "02_matte_cel_suspense.json",
             "03_woodblock_folklore_satire.json", "04_modern_cel_kinetic_duel.json"],
        )
        with _chdir(REPO_ROOT):
            for path in files:
                with self.subTest(template=path.name):
                    raw = path.read_bytes()
                    self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
                    self.assertNotIn(b"\r", raw)
                    data = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
                    self.assertEqual(data["schema_version"], "3.0")
                    self.assertEqual(data["license_spdx"], "Apache-2.0")
                    self.assertEqual(data["license_policy"], "apache_only")
                    graph = shot_graph_v3_from_dict(data)
                    self.assertEqual(graph.contract_hash, data["contract_hash"])
                    self.assertEqual(shot_graph_v3_from_dict(graph.to_dict()).contract_hash, graph.contract_hash)
                    backends = {s.backend_id for s in graph.shots}
                    self.assertFalse(any(b.startswith("minimax_h3_") for b in backends))
                    self.assertTrue(backends <= {"hyperframes_html", "liveportrait_silent", "wan22_ti2v_5b"})
                    self.assertGreaterEqual(len(graph.shots), 3)
                    playable = lint_shot_graph_playability(graph)
                    self.assertTrue(playable["passed"])
                    self.assertTrue(playable["callback_prop_closed"])
                    self.assertGreaterEqual(playable["duration_cv"], 0.02)
                    self.assertEqual(playable["failed_shots"], [])
                    _strict_dumps(playable)
                    ledger = HybridShotGraphCompiler().compile(graph, apache_only=True, region="DE")
                    self.assertEqual(ledger["license_policy"], "apache_only")
                    self.assertEqual(ledger["region"], "DE")
                    self.assertEqual(len(ledger["rendered_shots"]), len(graph.shots))
                    self.assertEqual(ledger["cached_shots"], [])
                    self.assertTrue(all(not issues for issues in ledger["prompt_lint"].values()))
                    self.assertEqual(ledger["contract_hash"], graph.contract_hash)
                    _strict_dumps(ledger)
                    inspected = _payload(_call(1, "koma_inspect_graph", {
                        "graph_path": path.relative_to(REPO_ROOT).as_posix(),
                        "apache_only": True, "region": "DE",
                    }))
                    self.assertTrue(inspected["valid"] and inspected["playability_passed"])
                    self.assertEqual(inspected["license_policy"], "apache_only")
                    self.assertEqual(inspected["region"], "EU")
                    self.assertEqual(inspected["graph_id"], graph.graph_id)
                    self.assertEqual(inspected["contract_hash"], graph.contract_hash)
                    self.assertFalse(any(b.startswith("minimax_h3_") for b in inspected["allowed_backends"]))
                    _strict_dumps(inspected)

    def test_loc_ratchet_audit_strict_passes(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "scripts/loc_ratchet_audit.py", "--strict", "--json"],
            cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", env=env, timeout=180,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout, parse_constant=_reject_constant)
        _strict_dumps(report)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["violations"], [])
        self.assertEqual(report["violation_count"], 0)
        self.assertEqual(report["zero_ref_island_count"], 0)
        self.assertEqual(report["zero_ref_islands"], [])
        self.assertEqual(report["inventory"]["zero_ref_island_count"], 0)
        self.assertEqual(report["v3"]["top_level_heavy_imports"], [])
        self.assertEqual(report["v3"]["forbidden_legacy_imports"], [])
        self.assertTrue(report["v3"]["within_core_budget"])
        self.assertTrue(report["v3"]["within_per_file_budget"])
        self.assertTrue(report["legacy"]["within_budget"])

if __name__ == "__main__":
    unittest.main()
