# ComfyUI Copyleft Bridge (Isolated Contract)

Declarative boundary manifest isolating optional GPL-3.0, MIT, Apache-2.0, and Community-licensed ComfyUI plugins from the `Apache-2.0` `koma_h3/` package.

- Boundary rules: [LICENSE_BOUNDARY.md](LICENSE_BOUNDARY.md)
- Component registry: [bridge_manifest.json](bridge_manifest.json)
- Wheel status: excluded (`pyproject.toml` sets `include = ["koma_h3*"]`)
- Import status: zero imports from `integrations/`, `comfy`, `folder_paths`, or top-level `nodes` inside `koma_h3/`

Verify the manifest and AST isolation guard offline:

```bash
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest tests/test_phase5_offline_demo_and_license_isolation.py -v
```
