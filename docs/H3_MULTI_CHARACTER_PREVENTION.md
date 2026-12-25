# Multi-Character MiniMax-H3 Failure Prevention Standard (`open-koma 0.5.9.dev0`)

This document codifies the 7 architectural root causes discovered during multi-character 30-second dialogue stress testing and the permanent fail-closed invariants that prevent them from recurring.

## 1. Root-Cause Map & Permanent Guards

| # | Failure Mode | Root Cause | Permanent Prevention (Code Gate) |
| --- | --- | --- | --- |
| 0 | `<Image N>`, `<d>...</d>`, and `<|cutoff|>` silently vanished from compiled H3 prompts | `h3_adapter._strip_internal_scaffolds()` ran greedy `re.sub(r"<[^>]+>", " ", raw)` stripping ALL angle-bracket tokens including official MiniMax-H3 slot and dialogue markers. | Regex allowlist preserves `<Image N>`, `<Picture N>`, `<d>`, `</d>`, `<\|cutoff\|>`, `<\|lyrics_*\|>`, `<\|caption_*\|>` while still stripping HTML/script tags; locked by `test_wave5_h3_fidelity_and_identity_guard.py`. |
| 1 | Missing character morphs into wrong gender / 3rd person appears | Reference images passed unnumbered without `<Image 1..N>` definitions, or OTS foreground character omitted from `ref_images`. | `ref_binding_guard.py`: `RefImageSlot`, `compile_strict_subject_definitions()`, and `audit_shot_ref_binding()` fail closed on `unbound_ref_image` and `missing_present_character_ref`. |
| 2 | Partner's sleeve color bleeds onto lead / background snaps to daylight | Close-up prop reference containing another character's sleeve (`exclusive_owner_id`) and a competing bright background (`clean_isolated_bg=False`) fed into a two-shot closing frame. | `audit_shot_ref_binding()` blocks `foreign_sleeve_prop_contamination` and `competing_bg_ref_contamination`; `identity_guard.py` deterministically rejects `foreign_sleeve_color_bleed` and `bg_daylight_desaturation_drift` / `bg_day_night_luma_jump`. |
| 3 | Wardrobe/footwear contradicts spoken dialogue (e.g., loafers when line says slippers) | Waist-up portrait refs omit pants and shoes, letting diffusion priors invent footwear/bottoms on wide shots. | Use full-body head-to-toe canonical refs for `WS`/`MS` shots (`CharacterPortraitRegistry`) + per-shot VLM `footwear_match` & `wardrobe_match` veto. |
| 4 | Premature prop spoiler & sealed prop steaming | Global floorplan state injected future props into earlier shots, and sealed prop prompt said `steaming`. | `SceneFloorplanLock.to_prompt_lock_clause(..., active_props=...)` scopes prop state strictly to visible props; maintain distinct `sealed` vs `open` isolated prop refs. |
| 5 | Overlong shot freezes (`>5.8s`) & `static_hold` phrasing | Hard `static_hold camera` literal plus `175f` single-take dialogue exceeds H3's kinetic sweet spot. | `sanitize_camera_move_clause()` rewrites `static hold` to living tripod-locked breathing/blink motion; `audit_cinema_grammar(..., max_dialogue_shot_s=5.8)` forces reaction/reverse-shot splits. |
| 6 | Timbre drift, muffled Audio-VAE vocals & flat distance acoustics | Re-rolling pure text-instruct TTS per line, feeding H3 `AddGuide` audio back out of the compressed Audio VAE as the final vocal master, and applying identical `wet_mix` to wide shots and ECUs. | Anchor each character once with a synthetic VoiceDesign clip -> lock timbre via synthetic-only Base voice cloning (`biometric_clones=0`); use `guide_S0X.wav` ONLY for lip-sync conditioning; master final film from **pristine 48 kHz dry stems** routed through `apply_wave4_dialogue_ma_and_room_mix(..., shot_scale_spans=...)`. |
| 7 | 7B omni-model generic `0.0s` ratings, refusal loop & hallucinated shot IDs | Sending a 30s multi-shot reel with an 8-axis giant schema and no explicit EOS stopping criteria. | Use `build_per_shot_vlm_audit_prompt()` (3-4 frames per shot, concrete binary fields) + `StoppingCriteria` on `<|im_end|>` / `\nHuman:` / balanced JSON close + `audit_per_shot_vlm_veto()` rejecting hallucinated shot IDs. |

## 2. Mandatory Pre-Flight Checklist (Every Multi-Character Production)

1. Generate **full-body** head-to-toe refs for any character appearing in `WS`/`MS` shots, plus **pure isolated** prop refs (zero hands, zero sleeves, neutral matte backdrop matching scene time-of-day).
2. Run `audit_shot_ref_binding()` on EVERY shot before queuing ComfyUI; require `passed=True`.
3. Pass explicit `ref_slots`, `active_props_in_shot`, and (for multi-speaker shots) `dialogue_turns` into `compile_h3_shot_request()`.
4. Keep every dialogue shot `<= 5.2s` (`<= 124f` at 24 fps), splitting longer lines via OTS reverse + L-Cut listener reaction (`MCU`).
5. Never reuse a Draft `832x480` seed blindly at `1024x576` without per-shot pre-flight strip + `identity_guard` checks BEFORE upscaling.
6. Run `audit_outfit_sleeve_bleed()`, `audit_background_night_consistency()`, and `audit_per_shot_vlm_veto()` per shot; re-roll any failed shot before final assembly.
7. Master audio exclusively from pristine 48 kHz dialogue stems (zero H3 Audio-VAE round-trip in final mix) with scale-coupled distance acoustics (`WS` far/wet -> `ECU` close/dry).
