# open-koma Staged Launch Playbook (Wave 6/6B Verified)

**Hard Gate**: Wave 6/6B live RTX 5060 benchmarks are verified (`60/60` standalone CPU tests, `349/349` upstream studio tests, `AWE = 0.0`, zero pending placeholder markers). Keep repo creation, pushes, uploads, and community posts strictly human-approved and staggered across days.

Do not create the repo, push, upload, or post to multiple communities on the same day.

## 1. Rollout Schedule & Cooldowns

| Phase | Day | Channel | Gate / Pre-Check | Cooldown |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0: Staging** | D-1 | GitHub `jjjjjjjjnnjnn/open-koma` + `JiajunRong/open-koma` (HF) | `scripts/oss_preflight_audit.py` exit `0`; `60/60` CPU tests; `AWE == 0.0`; zero weights; Release `v0.1.1` placeholder-free Obsidian & Antique-Gold (`113 BPM`) MP4s uploaded | — |
| **Phase 1: Peer Builders** | D0 | Banodoco Discord (`discord.gg/8Wx9dFu5tP`) | Human-authored; attach raw workflow JSON + VRAM/RAM trace + honest limits | 14 d |
| **Phase 1: Peer Builders** | D1 | Hugging Face Discussions (`huggingface-discuss`) | Explicit `Apache-2.0` vs `MiniMax-H3 Community License` split | 14 d |
| **Phase 2: Technical Launch** | D3 | `Show HN` (`hacker-news`) | **Human-written, zero AI polish (`ai_text_policy: forbidden`)**; link code + live CPU tests + real failure modes | 30 d |
| **Phase 2: Technical Launch** | D5 | `r/ComfyUI` / `r/StableDiffusion` | Check flair & self-promo rules; no duplicate cross-post on same day | 7 d |
| **Phase 3: Long-Form & Social** | D7 | DEV.to (`devto`) | Set explicit AI-disclosure tag (`Hand Written` or `AI-Assisted`); `<= 4` tags; technical post-mortem value even without repo link | 7 d |
| **Phase 3: Long-Form & Social** | D8 | X thread (`x`) | Attach screenshots/crops to root post; verify no media mis-attachment across thread items | 1 d |
| **Phase 4: Karma-Gated & CN** | D10+ | `r/LocalLLaMA` | **Hard gate: `>= 5` subreddit comment karma** in `r/LocalLLaMA` first, plus natural-voice `stylome-ai-detection` review | 7 d |
| **Phase 4: CN & Video** | D11 | Bilibili (`45-60s`) + YouTube Shorts (`45-60s`) | Enable **`GB 45438-2025`** native AI disclosure on Bilibili (`作者声明：该视频使用人工智能合成技术`) | 2 d / 1 d |
| **Phase 4: CN Developer** | D14 | V2EX (`v2ex`) | **Human-written only (`ai_text_policy: forbidden`)**; post in `/go/create` with concrete limits | 30 d |
| **Phase 5: Catalogs** | D16–D28 | `awesome-*` PRs, ComfyUI Registry, HelloGitHub, Ruanyf Weekly | Check each repo for duplicates before opening a PR/Issue; **1 catalog submission per week max** | 90 d |

## 2. Channel-Specific Gates

### Reddit (`r/LocalLLaMA`, `r/ComfyUI`, `r/StableDiffusion`)
- **Karma gate**: Do NOT post to `r/LocalLLaMA` until the account holds **`>= 5` comment karma earned specifically inside `r/LocalLLaMA`** through useful technical replies.
- **Natural voice (`stylome-ai-detection`)**: Rewrite drafts in your own phrasing before posting. Check for bursty sentence lengths, concrete bugs hit, exact CLI flags, and zero symmetrical AI list cadence.
- **Anti-spam rule**: Never cross-post the same body across subreddits on the same day. If a post is filtered (`removed_by_category`), do NOT delete and repost with a different title.

### Hacker News (`Show HN`) & V2EX
- Both channels prohibit AI-generated or AI-polished body copy. Use `draft_show_hn.md` strictly as a **fact sheet and outline**, then type the final post yourself.

### Bilibili & YouTube Shorts (`45-60s`)
- Follow `draft_bilibili_youtube_script.md` (placeholder-free Obsidian & Antique-Gold `113 BPM` MP4s: `50s` `16:9` EN/ZH, `42s` `9:16` EN/ZH, `-1.012 dBFS` peak, `clip_ratio=0.0`, silence `-240.0 dBFS`, uploaded as GitHub Release `v0.1.1` assets; README uses `docs/images/hero-live-demo.webp`, `docs/images/method.webp`, and `docs/images/step04-4k-loupe.webp`).
- Keep the Bilibili native AI synthesis label enabled (`GB 45438-2025`).
- Pin one comment listing the exact upstream license split (`open-koma` = Apache-2.0; `MiniMax-H3` = Community License; zero weights bundled).

### Mature Ecosystem Synergy (Zero Cold Spam)
- Only open PRs or share notes in `ModelTC/lightx2v`, `Wan-Video/Wan2.2`, `ByteDance-Seed/SeedVR`, or `comfyorg/comfyui_seedvr2` if reporting a concrete bug, reproducible benchmark JSON, or verified `UnetLoaderGGUFDynamicVRAM` / `SeedVR2TemporalChunk` integration patch.

## 3. Echo Tracking (No Vanity KPIs)
Track real signals at `24h` and `1w` post-launch:
- Substantive technical replies / repro confirmations.
- External GitHub issues or PRs referencing an actual failure mode.
- Catalog PR merges.
- Record unreachable metrics as `unreachable`, never `0`.
