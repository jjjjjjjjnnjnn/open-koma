## Summary

State the concrete problem, root cause, and change. Keep claims bound to commands, files, and line numbers.

## Verification

- [ ] `CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests -v`
- [ ] `python -X utf8 -B scripts/oss_preflight_audit.py` (`PASS`, exit `0`)
- [ ] Critic fuzz gate keeps `AWE == 0.0` and `false_rejects == 0` (paste summary if touching `critic/` or `harness/`)
- [ ] No top-level `torch` imports added
- [ ] No model weights, media binaries, absolute home paths, PII, or private IP committed
- [ ] Any unmeasured live GPU figures are explicitly labeled `TBD` (never fabricated)

## License Impact

- [ ] Code changes are original / `Apache-2.0` compatible
- [ ] Any new external model references are documented in `THIRD_PARTY_LICENSES.md`
