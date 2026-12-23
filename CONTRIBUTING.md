# Contributing to open-koma

Thank you for contributing to `open-koma`. You do not need a GPU or 35 GiB of model weights to work on the Wish-Brain, Harness, Critic Gates, or documentation.

## 1. Five-Minute Offline CPU Setup (No GPU Required)

```bash
git clone https://github.com/jjjjjjjjnnjnn/open-koma.git
cd open-koma
python -m pip install -e ".[dev]"
```

Run the offline test suite with CUDA disabled:

```bash
# Linux / macOS
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests -v

# Windows PowerShell
$env:CUDA_VISIBLE_DEVICES='-1'
python -X utf8 -B -m unittest discover -s tests -v
```

Run the clean-room preflight audit and a deterministic dry-run CLI call:

```bash
python -X utf8 -B scripts/oss_preflight_audit.py
open-koma --version
open-koma doctor --json
open-koma --wish "Create a 40s cel-shaded rain station mystery short" --resolution 4k --upscaler auto --blocks 1 --steps 8 --dry-run --json
```

All tests and offline imports must keep `torch` out of `sys.modules`.

## 2. How to Add Extensions

### New Video Backend
1. Add a workflow builder or callable adapter that implements the `renderer_fn(block, attempt, seed, route, repair_action) -> dict` contract documented in `koma_h3/harness/anytime_director.py`.
2. Keep optional GPU imports (`torch`, `spandrel`, `safetensors.torch`) lazy inside runtime functions so CPU CI stays clean.
3. Add an offline unit test verifying graph schema validity without downloading weights.
4. Document the backend's exact upstream license in `THIRD_PARTY_LICENSES.md` if referenced in configs or scripts.

### New Critic Gate or Adversarial Exploit
1. Add the gate check in `koma_h3/critic/critic_gates.py` and map its `defect_code` in `koma_h3/harness/surgical_repair.py`.
2. Add at least one exploit fixture and one benign control fixture in `koma_h3/critic/verifier_fuzzer.py`.
3. Verify `run_critic_fuzz_gate()` still achieves **`awe == 0.0`** and **`false_rejects == 0`**.

### New Acting Grammar / Cadence Target
1. Add only abstract numeric statistical priors (no copyrighted frames, scripts, or assets) marked `"license_guard": "ideas_only_do_not_copy"` in `config/taste_cliche_rules.json` and `koma_h3/wish_brain/anime_acting_grammar.py`.
2. Add tests in `tests/test_anime_acting_grammar.py`.

## 3. Hardware Benchmark (`KomaBench` / `VRAMStageGuard`) Contribution Guide

Verified single-GPU measurements help calibrate `VRAMStageGuard` budgets across 8 GB, 12 GB, 16 GB, and 24 GB cards. Strip absolute user-home paths (`<USER_HOME>`) before posting, and report `null` for any counter your runtime did not expose rather than estimating it.

Copy and fill out this telemetry template in an issue using [`.github/ISSUE_TEMPLATE/good_first_issue.md`](.github/ISSUE_TEMPLATE/good_first_issue.md) or a PR description:

```markdown
### Hardware Benchmark (`KomaBench` / `VRAMStageGuard`)

- **GPU model**: <e.g., RTX 5060 Laptop 8 GB / RTX 3060 12 GB / RTX 4090 24 GB>
- **OS / Python**: <e.g., Windows 11 / Python 3.12.8>
- **Model / quant**: <e.g., Wan2.2-TI2V-5B-Q4_K_M.gguf (local_files_only=True)>
- **Resolution x frames**: <e.g., 512x288 x 17f>
- **Steps**: <e.g., 5 or 20>
- **`use_stream`**: <true | false>
- **`step_cache`**: <e.g., FixedScheduleStepCache (total_calls=10)>
- **Avg `s/step`**: <measured float>
- **Driver VRAM peak (`device_used_peak_mib`)**: <MiB or null>
- **Torch alloc / reserved peak (MiB)**: <alloc / reserved>
- **Torch alloc-to-reserved gap (MiB)**: <reserved - alloc>
- **Driver-to-alloc gap (MiB)**: <driver_peak - alloc>
- **`host_rss_peak_mib`**: <MiB or null>
- **`host_private_bytes_mib`**: <MiB or null>
- **Command run**: `<exact command>`
- **Notes**: <OOMs, visual artifacts, or under-denoising notes>

<details>
<summary><code>open-koma doctor --json</code> summary</summary>

```json
{
  "open_koma_version": "0.6.1",
  "python": { "version": "<major.minor.micro>" },
  "ffmpeg": { "available": true },
  "gpu": { "gpus": [{ "name": "<GPU>", "memory_total_mib": 0, "driver_version": "<ver>" }] },
  "optional_dependencies": {},
  "local_models": { "targets": {} }
}
```

</details>
```

## 4. Good First Issues

Start with [`.github/ISSUE_TEMPLATE/good_first_issue.md`](.github/ISSUE_TEMPLATE/good_first_issue.md) or pick one of these scoped tasks:

- Submit a real GPU `KomaBench` / `VRAMStageGuard` telemetry row using the template above.
- Add a dry-run adapter skeleton for a second Apache-2.0 video model backend (e.g., Wan-series) implementing `renderer_fn`.
- Add unit tests for malformed or truncated JSON manifests in `scripts/download_h3_models.py`.
- Add Japanese and German phrase coverage to `koma_h3/wish_brain/intent_parser.py` regexes (duration, aspect ratio, style flags).
- Improve `scripts/oss_preflight_audit.py` with optional SPDX header verification.
- Add a lightweight CLI subcommand that renders `hero_package.json` into a readable plain-text storyboard table.

## 5. PR Checklist

- [ ] `python -X utf8 -B -m unittest discover -s tests -v` passes with `CUDA_VISIBLE_DEVICES=-1`.
- [ ] `python -X utf8 -B scripts/oss_preflight_audit.py` exits `0` (`PASS`).
- [ ] Critic fuzz gate keeps `AWE == 0.0` and `false_rejects == 0`.
- [ ] No top-level `torch` import added anywhere under `koma_h3/` or `scripts/`.
- [ ] Files are UTF-8 (no BOM) with LF line endings.
- [ ] No model weights, media binaries, absolute user-home paths, PII, or private story IP committed.
- [ ] **Claim-Evidence & Anti-Slop rule**: Every benchmark number or speedup claim in docs/PR text cites the exact command, hardware, and raw JSON output (or is labeled `TBD` until measured). Skip hype adjectives and em-dash padding.
