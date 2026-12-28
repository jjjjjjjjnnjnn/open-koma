# Copyleft & Community-License Isolation Boundary

This directory defines the air-gap boundary between `open-koma` (`koma_h3/`, `Apache-2.0` Python wheel) and optional external ComfyUI ecosystem plugins governed by GPL-3.0, community-licensed, or any future CC-BY-SA licenses (`MiniMax-H3 Community License`, etc.).

## Hard Rules

1. **No in-process Python imports**: Modules inside `koma_h3/` never `import` from `integrations/`, `comfy`, `folder_paths`, or top-level ComfyUI `nodes`. This invariant is enforced by AST check in `tests/test_phase5_offline_demo_and_license_isolation.py`.
2. **Boundary protocol only**: Communication with external ComfyUI servers or plugins occurs strictly over HTTP JSON (`/prompt`, `/free`, `/history`), isolated subprocess CLI invocations, or user-supplied external weight files loaded by the external server.
3. **Wheel exclusion**: `pyproject.toml` configures `include = ["koma_h3*"]`, excluding `integrations/` completely from built Python wheels and sdists.
4. **No re-licensing & no bundled weights**: Upstream GPL-3.0, MIT, Apache-2.0, and Community-licensed plugins keep their original upstream licenses. Zero weights, plugin source trees, or derived artifacts are bundled in this repository.
