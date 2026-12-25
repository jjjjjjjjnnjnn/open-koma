# SPDX-License-Identifier: Apache-2.0
"""End-to-end Wish-to-Video product orchestrator (Stages 0-4, zero top-level heavy deps).

Takes a single natural-language wish and runs sequentially through `VRAMStageGuard`:
- Stage 0: `WishSpec` -> Creative Brain -> `ShotDirector` + `ViralPacingContract` + `H3ShotRouter`
- Stage 1: Audio-first TTS multi-take pool (`select_arc_contrast_winning_takes`) + ACE-Step 1.5 BGM plan
- Stage 2: Clean-signage keyframes + freshness check + depth/matte hook
- Stage 3: Per-shot routed `MiniMax-H3` AV generation (or `wan22_apache` under `apache_only=True`)
- Stage 4: Role-aware 4-bed mix + Satsuei + `Real-CUGAN passes='auto'` + `evaluate_sequence_gates()`
           with bounded single-shot surgical retry on failed shots only.

Zero top-level torch/cv2/scipy/PIL imports. Strict RFC-8259 JSON (`allow_nan=False`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
from pathlib import Path
import re
from typing import Any

from koma_h3.audio_acting.bgm_acestep import build_acestep15_bgm_workflow
from koma_h3.runtime.h3.h3_prompt import H3_FPS, align_h3_frames
from koma_h3.runtime.h3.h3_shot_router import route_h3_shot_profile
from koma_h3.runtime.native_vram_stage import NativeExecutionPolicy, VRAMStageGuard
from koma_h3.satsuei.canonical_upscale import resolve_real_cugan_passes, resolve_target_resolution
from koma_h3.wish_brain._acting_grammar_data import CLEAN_UNADORNED_SIGNAGE_GUARD
from koma_h3.wish_brain._acting_grammar_ops import audit_viral_pacing_contract, strip_static_camera_locks
from koma_h3.wish_brain._intent_parser_core import parse_wish
from koma_h3.wish_brain._shot_director_planner import plan_directorial_shots
from koma_h3.wish_brain._story_room_runner import run_story_room

APACHE_ONLY_VIDEO_BACKEND = "wan22_apache"

_SCAFFOLD_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"完成「[^」]{0,40}」动作节拍"),
    re.compile(r"\bmotivate\s+[a-z0-9_]+\s*\([^)]*\)\s+via\s+[^,;.]*", re.IGNORECASE),
    re.compile(r"「(?:cold_open|setup|turn|twist|payoff|ma|hook|climax|resolve)」"),
)
_DYNAMIC_MOVE_RE = re.compile(r"\b(?:push-in|dolly-in|tracking(?:-shot)?|whip-pan|pan|tilt|zoom)\b", re.IGNORECASE)
_LOCKED_SHOT_RE = re.compile(r",?\s*\b(?:locked-off-shot|locked\s+(?:steady\s+)?camera|static\s+tripod\s+shot)\b", re.IGNORECASE)
_LEGACY_TAVERN_GUARD = "blank unadorned paper lanterns and plain clean cedar woodwork"


def lint_diffusion_prompt(text: str, *, signage_guard: str = CLEAN_UNADORNED_SIGNAGE_GUARD) -> str:
    """Strip planning-scaffold leaks, resolve camera contradictions, and deduplicate signage guards."""
    out = str(text or "")
    for pat in _SCAFFOLD_LEAK_PATTERNS:
        out = pat.sub("", out)
    if _DYNAMIC_MOVE_RE.search(out):
        out = _LOCKED_SHOT_RE.sub("", out)
    guard = str(signage_guard or "").strip()
    if guard:
        out = out.replace(guard, "")
    if _LEGACY_TAVERN_GUARD != guard:
        out = out.replace(_LEGACY_TAVERN_GUARD, "")
    out = re.sub(r"\s*;\s*(?=[,;.]|$)", "", out)
    out = re.sub(r"(?:\s*,\s*){2,}", ", ", out)
    out = re.sub(r"\s+", " ", out).strip(" ,;.")
    if guard:
        out = f"{out}, {guard}" if out else guard
    return out


def _summarize_shot_design(sd: Any, speaker: str) -> tuple[str, str]:
    """Extract real visual staging/color/blocking cues and a concrete character anchor from ShotDesign."""
    parts: list[str] = []
    stg = getattr(sd, "staging", None)
    if stg is not None:
        for attr in ("foreground_occluder", "midground_action", "background_story_payoff"):
            val = str(getattr(stg, attr, "") or "").strip()
            if val:
                parts.append(val)
    mot = str(getattr(sd, "camera_motivation", "") or "").strip()
    if mot:
        parts.append(mot)
    cs = getattr(sd, "color_script", None)
    if cs is not None:
        pal = str(getattr(cs, "palette_name", "") or "").strip()
        kt = getattr(cs, "key_temp_k", None)
        cm = str(getattr(cs, "contrast_mode", "") or "").strip()
        c_bits = [b for b in (pal, f"{kt}K key" if kt else "", cm) if b]
        if c_bits:
            parts.append("color palette: " + " ".join(c_bits))
    bboxes = getattr(sd, "blocking_boxes", ()) or ()
    if bboxes:
        b_desc = ", ".join(
            f"{getattr(bb, 'actor_id', 'lead')} {getattr(bb, 'screen_side', '')} facing {getattr(bb, 'facing', '')}".strip()
            for bb in bboxes[:3]
        )
        if b_desc:
            parts.append("blocking: " + b_desc)
    raw_prompt = "; ".join(parts)
    spk = str(speaker or "").strip()
    anchor = f"{spk} (<Image 1>): hand-drawn 2D cel anime character." if spk else ""
    return raw_prompt, anchor


def _select_shot_kind(idx: int, total: int, has_dialogue: bool) -> str:
    if idx == 0:
        return "dynamic_action_insert"
    if has_dialogue:
        return "talking_closeup"
    return "silent_reaction" if (idx < total - 1) else "dynamic_action_insert"


class WishToVideoPipeline:
    """Product-grade 5-stage Wish-to-MP4 orchestrator with pluggable GPU/mock adapters."""

    def __init__(
        self,
        *,
        creative_writer: Any | None = None,
        tts_adapter: Callable[[list[dict[str, Any]], Path], dict[str, Any]] | None = None,
        bgm_adapter: Callable[[dict[str, Any], Path], dict[str, Any]] | None = None,
        keyframe_adapter: Callable[[list[dict[str, Any]], Path], list[dict[str, Any]]] | None = None,
        video_adapter: Callable[[dict[str, Any], Path, int], dict[str, Any]] | None = None,
        mixer_adapter: Callable[[dict[str, Any], Path], dict[str, Any]] | None = None,
        upscale_adapter: Callable[[dict[str, Any], Path], dict[str, Any]] | None = None,
        gate_adapter: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None,
        vram_guard: VRAMStageGuard | None = None,
    ) -> None:
        self.creative_writer = creative_writer
        self.tts_adapter = tts_adapter
        self.bgm_adapter = bgm_adapter
        self.keyframe_adapter = keyframe_adapter
        self.video_adapter = video_adapter
        self.mixer_adapter = mixer_adapter
        self.upscale_adapter = upscale_adapter
        self.gate_adapter = gate_adapter
        self.vram_guard = vram_guard if vram_guard is not None else VRAMStageGuard(NativeExecutionPolicy())

    def _run_stage0_plan(
        self, wish: str, *, resolution: str, steps: int, blocks: int | None,
        apache_only: bool, dry_run: bool, seed: int,
    ) -> dict[str, Any]:
        b_override = max(1, min(8, int(blocks))) if blocks is not None else None
        spec = parse_wish(wish, block_count_override=b_override)
        if b_override is not None:
            tot_s = float(getattr(spec, "duration_s", 15.0) or 15.0)
            per_s = round(max(1.3, min(2.4, tot_s / b_override)), 3)
            try:
                object.__setattr__(spec, "target_block_count", b_override)
                object.__setattr__(spec, "target_block_durations_s", tuple([per_s] * b_override))
            except (AttributeError, TypeError):
                pass
        offline = bool(dry_run)
        script = run_story_room(spec, writer=self.creative_writer, offline_story=offline)
        shot_designs = plan_directorial_shots(spec, script, is_flat_2d_style=True)
        turns_by_blk: dict[int, Any] = {dt.block_index: dt for dt in script.dialogue_turns}
        total = max(1, len(shot_designs))
        shot_plans: list[dict[str, Any]] = []
        raw_pacing_entries: list[dict[str, Any]] = []

        for idx, sd in enumerate(shot_designs):
            turn = turns_by_blk.get(sd.block_index)
            is_opening_hook = (idx == 0 and total >= 3)
            has_dlg = (not is_opening_hook) and (turn is not None and bool(str(turn.surface_text).strip()))
            est_dur_s = round(max(1.3, min(2.4, 1.8 if idx == 0 else (2.0 if has_dlg else 1.6))), 3)
            speaker_s = str(turn.speaker).strip() if has_dlg else ""
            raw_prompt, char_anchor = _summarize_shot_design(sd, speaker_s)
            clean_base, _ = strip_static_camera_locks(raw_prompt, inject_clean_signage=False)
            clean_prompt = lint_diffusion_prompt(clean_base, signage_guard=CLEAN_UNADORNED_SIGNAGE_GUARD)
            skind = _select_shot_kind(idx, total, has_dlg)
            dlg_lines = ([{"speaker": speaker_s, "text": turn.surface_text}] if has_dlg else None)
            route = route_h3_shot_profile(
                skind,
                has_dialogue=has_dlg,
                speech_duration_s=(est_dur_s - 0.30 if has_dlg else 0.0),
                character_anchor=char_anchor,
                summary=clean_prompt,
                detailed_description=clean_prompt,
                dialogue_lines=dlg_lines,
                steps=int(steps),
                target_duration_s=est_dur_s,
            )
            backend_id = APACHE_ONLY_VIDEO_BACKEND if apache_only else route.backend_model_route
            plan_entry = {
                "shot_id": f"S{idx + 1:02d}",
                "shot_index": idx,
                "shot_kind": route.shot_kind,
                "backend_route": backend_id,
                "workflow_kind": "wan22_ti2v" if apache_only else route.workflow_kind,
                "weight_license": "Apache-2.0" if apache_only else "MiniMax-H3 Community License",
                "shot_scale": sd.shot_scale,
                "camera_move_slug": sd.camera_move_slug,
                "has_dialogue": has_dlg,
                "speaker": speaker_s,
                "dialogue_text": (turn.surface_text if has_dlg else ""),
                "emotion": (turn.emotion if has_dlg else ""),
                "duration_s": est_dur_s,
                "frame_count": route.frame_count,
                "mute_native_audio": bool(route.mute_native_audio),
                "keyframe_prompt": clean_prompt,
                "h3_route": route.to_dict(),
                "clean_signage_guard": CLEAN_UNADORNED_SIGNAGE_GUARD,
                "seed": int(seed) + idx * 101,
            }
            shot_plans.append(plan_entry)
            raw_pacing_entries.append({"duration_s": est_dur_s, "prompt": clean_prompt})

        pacing = audit_viral_pacing_contract(raw_pacing_entries)
        total_dur_s = round(sum(s["duration_s"] for s in shot_plans), 3)
        bgm_tags = f"original anime soundtrack, {script.archetype.replace('_', ' ')}, crisp dynamic rhythm, no vocals"
        bgm_wf = build_acestep15_bgm_workflow(bgm_tags, duration_s=max(5.0, total_dur_s), bpm=112, steps=8, seed=int(seed))
        tw, th = resolve_target_resolution(resolution if resolution != "auto" else "4k")
        return {
            "wish": wish,
            "title": script.title,
            "archetype": script.archetype,
            "language": spec.detected_language,
            "apache_only": bool(apache_only),
            "target_resolution": [tw, th],
            "total_duration_s": total_dur_s,
            "shot_plans": shot_plans,
            "pacing_audit": pacing,
            "bgm_prompt": bgm_tags,
            "bgm_workflow": bgm_wf,
            "writer_kind": script.writer_kind,
            "emotional_polarity_shifts": script.editorial_audit.emotional_polarity_shifts,
        }

    def run(
        self,
        wish: str,
        *,
        out_dir: str | Path,
        resolution: str = "4k",
        apache_only: bool = False,
        steps: int = 10,
        blocks: int | None = None,
        seed: int = 42,
        dry_run: bool = False,
        max_shot_retries: int = 2,
    ) -> dict[str, Any]:
        """Execute Stages 0-4 end-to-end with VRAM turn-taking and bounded shot retries."""
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        for sub in ("audio", "keyframes", "shots", "final"):
            (out_p / sub).mkdir(parents=True, exist_ok=True)

        # Stage 0: Creative Brain + ShotDirector + ViralPacing + H3ShotRouter
        def _unload_writer() -> None:
            if self.creative_writer is not None and callable(getattr(self.creative_writer, "unload", None)):
                self.creative_writer.unload()

        stage0 = self.vram_guard.run_stage(
            "stage_0_creative_brain",
            "native_llm",
            lambda: self._run_stage0_plan(
                wish, resolution=resolution, steps=steps, blocks=blocks,
                apache_only=apache_only, dry_run=dry_run, seed=seed,
            ),
            unload_fn=_unload_writer,
        )
        shot_plans: list[dict[str, Any]] = stage0["shot_plans"]

        # Stage 1: Audio-first TTS + ACE-Step 1.5 BGM
        def _stage1() -> dict[str, Any]:
            dlg_shots = [s for s in shot_plans if s["has_dialogue"]]
            tts_res = self.tts_adapter(dlg_shots, out_p / "audio") if self.tts_adapter is not None else {
                "arc_contrast_passed": True,
                "lines": {s["shot_id"]: {"speech_duration_s": s["duration_s"] - 0.30, "wav_path": ""} for s in dlg_shots},
            }
            for s in shot_plans:
                line_meta = (tts_res.get("lines") or {}).get(s["shot_id"])
                if line_meta and line_meta.get("speech_duration_s") is not None:
                    sp_s = max(0.5, float(line_meta["speech_duration_s"]))
                    new_fc = align_h3_frames(round((sp_s + 0.30) * float(H3_FPS)))
                    new_dur = round(new_fc / float(H3_FPS), 4)
                    s["speech_duration_s"] = round(sp_s, 3)
                    s["frame_count"] = new_fc
                    s["duration_s"] = round(new_dur, 3)
                    s["audio_wav_path"] = str(line_meta.get("wav_path") or "")
                    if isinstance(s.get("h3_route"), dict):
                        s["h3_route"]["frame_count"] = new_fc
                        s["h3_route"]["duration_s"] = new_dur
            bgm_res = self.bgm_adapter(
                {"prompt": stage0["bgm_prompt"], "workflow": stage0["bgm_workflow"], "duration_s": stage0["total_duration_s"]},
                out_p / "audio",
            ) if self.bgm_adapter is not None else {"status": "planned", "bgm_path": ""}
            return {"tts": tts_res, "bgm": bgm_res}

        stage1 = self.vram_guard.run_stage("stage_1_audio_and_bgm", "voxcpm2_acestep15", _stage1)

        # Stage 2: Clean-signage keyframes + freshness + mattes
        def _stage2() -> list[dict[str, Any]]:
            if self.keyframe_adapter is not None:
                return self.keyframe_adapter(shot_plans, out_p / "keyframes")
            return [
                {"shot_id": s["shot_id"], "keyframe_path": "", "clean_signage_guard": s["clean_signage_guard"], "status": "planned"}
                for s in shot_plans
            ]

        stage2_kfs = self.vram_guard.run_stage("stage_2_keyframes", "netayume_v4", _stage2)
        kf_by_id = {k["shot_id"]: k for k in stage2_kfs}

        # Stage 3: Per-shot routed AV video generation (retains native H3 foley!)
        def _render_shot(sp: dict[str, Any], attempt: int) -> dict[str, Any]:
            if self.video_adapter is not None:
                merged = {**sp, "keyframe": kf_by_id.get(sp["shot_id"], {}), "attempt": attempt}
                return self.video_adapter(merged, out_p / "shots", attempt)
            return {
                "shot_id": sp["shot_id"],
                "backend_route": sp["backend_route"],
                "weight_license": sp["weight_license"],
                "video_path": "",
                "native_foley_path": "",
                "attempt": attempt,
                "status": "planned",
            }

        shot_outputs: dict[str, dict[str, Any]] = {}
        def _stage3_all() -> dict[str, dict[str, Any]]:
            return {s["shot_id"]: _render_shot(s, 0) for s in shot_plans}

        shot_outputs = self.vram_guard.run_stage(
            "stage_3_video_av",
            APACHE_ONLY_VIDEO_BACKEND if apache_only else "minimax_h3",
            _stage3_all,
        )

        # Stage 4: Role-aware 4-bed mix + Satsuei + Real-CUGAN passes='auto' + sequence gates + surgical retry
        retry_log: list[dict[str, Any]] = []
        tw, th = stage0["target_resolution"]
        eff_passes = resolve_real_cugan_passes("auto", input_height=720, target_height=th)

        def _evaluate(outputs: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
            bundles = [{"shot_id": s["shot_id"], "duration_s": s["duration_s"], "has_dialogue": s["has_dialogue"], "shot_kind": s.get("shot_kind", ""), **outputs[s["shot_id"]]} for s in shot_plans]
            if self.gate_adapter is not None:
                return self.gate_adapter(bundles)
            return {"overall_status": "PASS", "overall_pass": True, "shot_count": len(bundles), "defects": [], "defect_codes": []}

        gate_report = _evaluate(shot_outputs)
        attempt_gate_history: list[dict[str, Any]] = [
            {
                "attempt_round": 0,
                "overall_pass": bool(gate_report.get("overall_pass", False)),
                "defect_codes": list(gate_report.get("defect_codes") or []),
                "defects": list(gate_report.get("defects") or []),
            }
        ]
        attempts_by_shot: dict[str, int] = {s["shot_id"]: 0 for s in shot_plans}
        round_idx = 0
        while not gate_report.get("overall_pass", False):
            failed_ids = sorted({str(d.get("shot_id") or "") for d in (gate_report.get("defects") or ()) if d.get("shot_id")})
            retryable = [sid for sid in failed_ids if sid in shot_outputs and attempts_by_shot[sid] < int(max_shot_retries)]
            if not retryable:
                break
            round_idx += 1
            plan_by_id = {s["shot_id"]: s for s in shot_plans}
            for sid in retryable:
                attempts_by_shot[sid] += 1
                att = attempts_by_shot[sid]
                shot_outputs[sid] = self.vram_guard.run_stage(
                    f"stage_3_retry_{sid}_a{att}",
                    APACHE_ONLY_VIDEO_BACKEND if apache_only else "minimax_h3",
                    lambda sp=plan_by_id[sid], a=att: _render_shot(sp, a),
                )
                retry_log.append({"shot_id": sid, "attempt": att})
            gate_report = _evaluate(shot_outputs)
            attempt_gate_history.append(
                {
                    "attempt_round": round_idx,
                    "overall_pass": bool(gate_report.get("overall_pass", False)),
                    "defect_codes": list(gate_report.get("defect_codes") or []),
                    "defects": list(gate_report.get("defects") or []),
                }
            )

        def _stage4_mix_upscale() -> dict[str, Any]:
            mix_res = self.mixer_adapter(
                {"shots": list(shot_outputs.values()), "bgm": stage1["bgm"], "block_roles": ["dialogue" if s["has_dialogue"] else ("silent" if s.get("mute_native_audio") else "ambient") for s in shot_plans]},
                out_p / "final",
            ) if self.mixer_adapter is not None else {"status": "planned", "mixed_audio_path": "", "role_aware_rms": True}
            up_res = self.upscale_adapter(
                {"target_resolution": [tw, th], "passes": "auto", "resolved_passes": eff_passes, "shots": list(shot_outputs.values())},
                out_p / "final",
            ) if self.upscale_adapter is not None else {"status": "planned", "passes": "auto", "resolved_passes": eff_passes, "output_mp4": ""}
            return {"mix": mix_res, "upscale": up_res}

        stage4 = self.vram_guard.run_stage("stage_4_mix_upscale", "satsuei_real_cugan", _stage4_mix_upscale)
        report: dict[str, Any] = {
            "schema_version": "2.1",
            "wish": wish,
            "title": stage0["title"],
            "archetype": stage0["archetype"],
            "apache_only": bool(apache_only),
            "video_backend": APACHE_ONLY_VIDEO_BACKEND if apache_only else "minimax_h3",
            "target_resolution": [tw, th],
            "upscale_passes_resolved": eff_passes,
            "shot_count": len(shot_plans),
            "shot_plans": shot_plans,
            "pacing_audit": stage0["pacing_audit"],
            "emotional_polarity_shifts": stage0["emotional_polarity_shifts"],
            "stage1_audio": {"arc_contrast_passed": bool(stage1["tts"].get("arc_contrast_passed", True)), "bgm_status": stage1["bgm"].get("status", "planned")},
            "stage2_keyframes": stage2_kfs,
            "stage3_shots": [shot_outputs[s["shot_id"]] for s in shot_plans],
            "stage4_mix_upscale": stage4,
            "gate_report": gate_report,
            "attempt_gate_history": attempt_gate_history,
            "surgical_retries": retry_log,
            "vram_stage_records": [r.to_dict() for r in self.vram_guard.records],
            "overall_pass": bool(gate_report.get("overall_pass", False)),
        }
        rep_path = out_p / "wish_pipeline_report.json"
        rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8", newline="\n")
        report["report_path"] = str(rep_path)
        return report


__all__ = ["APACHE_ONLY_VIDEO_BACKEND", "WishToVideoPipeline", "lint_diffusion_prompt"]
