# Security Policy

## Reporting a Vulnerability

Do not open a public GitHub issue for security vulnerabilities, credential leaks, or unsafe deserialization findings.

Instead, report issues privately via GitHub **Security Advisories** (`Security -> Report a vulnerability`) on the repository page.

Include:
1. Affected file and line range.
2. Minimal offline reproduction command (`CUDA_VISIBLE_DEVICES=-1`).
3. Expected vs. observed behavior.

## Supported Versions

Only the latest release tag on `main` receives security fixes (`0.1.x` alpha).

## Built-In Safety Boundaries

- **No pickled weights loaded by default**: `scripts/download_h3_models.py` validates GGUF / safetensors headers directly via `stdlib` `struct` parsing and verifies SHA-256 checksums before use.
- **No model weights bundled**: Users download weights directly from upstream repositories under their own verification and license review.
- **Strict JSON hygiene**: Configs and outputs reject `NaN`/`Infinity` constants (`allow_nan=False`).
- **Path containment**: `CastWorldVault` rejects absolute paths and `..` parent traversal in anchor definitions.
- **PII / path scrubbing**: `koma_h3/harness/flywheel_exporter.py` and `scripts/oss_preflight_audit.py` block OS user-home paths and phone-like tokens before export or release.
- **External subprocesses**: `ffmpeg` is invoked with argument lists (`shell=False`). Never pass untrusted raw shell strings to wrapper utilities.
