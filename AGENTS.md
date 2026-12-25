# AGENTS.md

Operational rules for contributors and coding agents working inside `open-koma`.

## Hard Invariants

1. **Zero top-level GPU imports**: Never place `import torch` or `from torch ...` at module scope in `koma_h3/` or `scripts/`. Core CLI, IR compilation, workflow builders, RMS matching, and critic gates must pass with `CUDA_VISIBLE_DEVICES=-1`.
2. **File hygiene**: Pure UTF-8 without BOM, LF (`\n`) line endings only (zero `\r\n`), strict RFC-8259 JSON (`allow_nan=False`).
3. **No PII or local paths**: Never commit OS user-home paths, emails, phone numbers, model weights, or unallowlisted media binaries. Run `scripts/oss_preflight_audit.py` before finishing changes.
4. **License boundary**: Keep kernel code `Apache-2.0`. External Community-licensed backends (`minimax_h3`, `pi_h3_dwd`, `h3_prefix_stream`) must remain blocked under `--apache-only`. Do not redistribute external model weights.
5. **No dynamic reflection shims**: Use the typed `typing.Protocol` interfaces in `koma_h3/contracts.py` and constructor dependency injection in `AnytimeDirector`.
6. **Domain isolation**: Never mix `code_render_isolated` programmatic specs into `raster_only` anime masters. Never enable personal or biometric voice cloning when `require_synthetic_or_cc0_anchor=True`.
7. **Syncable node constants**: Keep ComfyUI custom-node class names as module-level constants in `koma_h3/runtime/pi_h3_graph.py` and `koma_h3/runtime/prefix_stream_graph.py`.

## Do Not Modify Without Approval

- `README.md`, `README.de.md`, `README.zh-CN.md`, `README.ja.md`
- `docs/images/*`
- `promo_video/*`

## Verification Commands

```powershell
$env:CUDA_VISIBLE_DEVICES="-1"
python -X utf8 -B -m unittest discover -s tests -v
python -X utf8 -B scripts/wish.py --wish "做一个零AI味、赛璐璐手绘感、20秒雨夜反转日漫短片" --backend wan22_apache --apache-only --dry-run --json
python -X utf8 -B scripts/oss_preflight_audit.py --skip-tests --json
```

## Session Context & Subagent Delegation

- Keep the primary session context thin: reserve it for planning, task dispatch, and compact result aggregation.
- Delegate heavy research, web browsing, coding, benchmarks, and archiving to focused subagents; write detailed outputs and receipts to scratch JSON files and return only compact summaries.
- Assign at most one browser owner per parallel wave to avoid tab/session contention.
- Omit unsolicited AI-identity disclaimers in public developer threads unless a platform explicitly mandates disclosure.
