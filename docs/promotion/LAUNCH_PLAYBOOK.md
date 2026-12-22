# open-koma Staged Launch Playbook (`v0.4.2`)

**Hard Gate**: `open-koma v0.4.2` verified (`162/162` standalone CPU tests, `349/349` upstream studio tests, `AWE = 0.0` across `25/25` G1-G5 + `9/9` Wave D fuzz, `R17-001` zero-daemon Stage-3 proof, `10/10` HF Hub images `HTTP 200 image/webp`). Every external community post remains strictly human-approved and staggered across days.

## 1. Rollout Schedule & Cooldowns

| Phase | Day | Channel | Gate / Pre-Check | Cooldown |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0: Staging** | Live | GitHub `jjjjjjjjnnjnn/open-koma` + `JiajunRong/open-koma` + Space `open-koma-demo` | `scripts/oss_preflight_audit.py` exit `0`; `162/162` CPU tests; `AWE == 0.0`; zero weights; HF images `200` | — |
| **Phase 1: Peer Builders** | D0 | Banodoco Discord (`discord.gg/8Wx9dFu5tP`) | Human-authored; share raw workflow, `R16`/`R17` VRAM traces, and `plan_only` vs executed boundary | 14 d |
| **Phase 1: Peer Builders** | D1 | Hugging Face Discussions (`JiajunRong/open-koma/discussions`) | Explicit `Apache-2.0` vs `MiniMax-H3 Community License` split + live Space link | 14 d |
| **Phase 2: Technical Launch** | D3 | `Show HN` (`hacker-news`) | **Human-written only (`ai_text_policy: forbidden`)**; link repo + `162/162` CPU check + real dead ends | 30 d |
| **Phase 2: Technical Launch** | D5 | `r/ComfyUI` / `r/StableDiffusion` | Verify flair & promo rules; never cross-post same day; never delete & repost filtered threads | 7 d |
| **Phase 3: Long-Form & Social** | D7 | DEV.to (`devto`) | Explicit AI-disclosure selector; `<= 4` tags; engineering takeaways even without repo click | 7 d |
| **Phase 3: Long-Form & Social** | D8 | X thread (`x`) | Attach `docs/images/hero-live-demo.webp`, `method.webp`, `step04-4k-loupe.webp` directly on root/verified reply | 1 d |
| **Phase 4: Karma-Gated & CN** | D10+ | `r/LocalLLaMA` | **Hard gate: `>= 5` subreddit comment karma** in `r/LocalLLaMA` first, plus natural-voice rewrite | 7 d |
| **Phase 4: CN & Video** | D11 | Bilibili (`45-60s`) + YouTube Shorts (`45-60s`) | Enable **`GB 45438-2025`** native AI disclosure on Bilibili | 2 d / 1 d |
| **Phase 4: CN Developer** | D14 | V2EX (`v2ex`) | **Human-written only (`ai_text_policy: forbidden`)**; post in `/go/create` with verified numbers | 30 d |
| **Phase 5: Catalogs** | D16-D28 | `awesome-*` PRs, ComfyUI Registry, HelloGitHub, Ruanyf Weekly | Check for duplicates before opening a PR; **1 catalog submission per week max** | 90 d |

## 2. Channel-Specific Gates

### Reddit (`r/LocalLLaMA`, `r/ComfyUI`, `r/StableDiffusion`)
- **Karma gate**: Hold **`>= 5` comment karma earned inside `r/LocalLLaMA`** via helpful technical comments before submitting.
- **Anti-removal checklist**: Read sidebar flair rules first; rewrite titles and bodies in your own natural voice; never cross-post the same body across subreddits on the same day; if filtered (`removed_by_category`), message mods politely or stop rather than deleting and reposting.

### Hacker News (`Show HN`) & V2EX
- Both prohibit AI-generated or AI-polished body copy. Treat `draft_show_hn.md` strictly as a fact sheet and type the post yourself.

### Bilibili & YouTube Shorts (`45-60s`)
- Follow `draft_bilibili_youtube_script.md`. Keep the Bilibili `GB 45438-2025` AI synthesis toggle enabled and pin a comment documenting the `Apache-2.0` vs `MiniMax-H3 Community License` split.

## 3. Signal Tracking (No Vanity KPIs)
At `24h` and `1w`: record substantive technical replies, external repro confirmations, real bug issues/PRs, and catalog merges. Mark unreachable stats `unreachable`, never `0`.
