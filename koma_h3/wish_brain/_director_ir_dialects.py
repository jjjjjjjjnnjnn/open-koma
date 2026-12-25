# SPDX-License-Identifier: Apache-2.0
"""DirectorIR validation, prompt dialect compilers, and generation-unit grouping."""

from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any

from koma_h3.contracts_types import TemporalGrid
from koma_h3.wish_brain._director_ir_prompts import _strip_packaging_terms
from koma_h3.wish_brain._director_ir_types import FORBIDDEN_NEG_PROMPT_TOKENS, DirectorIR, NarrativeBlock
from koma_h3.wish_brain._intent_rules import (
    MAX_BLOCK_SECONDS,
    MAX_NARRATIVE_BLOCKS,
    MIN_BLOCK_SECONDS,
    MIN_NARRATIVE_BLOCKS,
)

_SEEDANCE_NEG_LEAK_RE = re.compile(r"\b(?:don't|do\s+not|no\s+change|never\s+change)\b", re.IGNORECASE)
_DIALOGUE_TAG_RE = re.compile(r"<d>.*?</d>", re.DOTALL | re.IGNORECASE)


def validate_director_ir(ir: DirectorIR) -> dict[str, Any]:
    errors: list[str] = []
    n = len(ir.blocks)
    grid = TemporalGrid(ir.temporal_grid_rule, ir.fps)
    if ir.block_count_override is None and ir.total_duration_s >= 15.0 and not (MIN_NARRATIVE_BLOCKS <= n <= MAX_NARRATIVE_BLOCKS):
        errors.append(f"block_count={n} outside [{MIN_NARRATIVE_BLOCKS}, {MAX_NARRATIVE_BLOCKS}]")
    if not ir.anti_ai_lint.get("valid", False):
        errors.append(f"anti_ai_lint failed: {ir.anti_ai_lint.get('violation_count')} violations")
    required_sections = ("subject_definitions", "summary", "retention_analysis", "detailed_description", "overall_soundscape", "non_diegetic_music")
    for b in ir.blocks:
        if not grid.validate(b.frame_count):
            errors.append(f"{b.block_id}: frame_count={b.frame_count} not aligned to {grid.rule}")
        if grid.rule != "exact_fps" and ir.total_duration_s >= 15.0 and not (MIN_BLOCK_SECONDS <= b.duration_s <= MAX_BLOCK_SECONDS):
            errors.append(f"{b.block_id}: duration_s={b.duration_s} outside [{MIN_BLOCK_SECONDS}, {MAX_BLOCK_SECONDS}]")
        pdict = b.prompt_sections.to_dict()
        for sec in required_sections:
            if not str(pdict.get(sec) or "").strip():
                errors.append(f"{b.block_id}: empty section '{sec}'")
        det = pdict["detailed_description"]
        if "<d>" not in det or "</d>" not in det or "<|cutoff|>" not in det:
            errors.append(f"{b.block_id}: missing <d>...</d> or <|cutoff|> marker")
        for bad in FORBIDDEN_NEG_PROMPT_TOKENS:
            if bad in b.negative_prompt_safe.lower():
                errors.append(f"{b.block_id}: unsafe negative prompt token '{bad}'")
    if not ir.world_state_valid:
        errors.append("world_state continuity validation failed")
    return {"valid": not errors, "errors": errors, "block_count": n, "total_frames": ir.total_frames, "temporal_grid_rule": grid.rule, "world_state_valid": bool(ir.world_state_valid)}


def compile_block_prompt_dialect(block: NarrativeBlock, dialect: str = "minimax_h3") -> dict[str, Any]:
    mode = str(dialect or "minimax_h3").strip().lower()
    sec = block.prompt_sections
    lighting_world = _strip_packaging_terms(block.consistency_locks.get("lighting_lock", "consistent frame-0 world lighting"))
    camera_light = f"{block.focal_length_mm}mm {block.camera_framing}, subtle lens highlight control, steady exposure"
    if mode == "minimax_h3":
        guard_line = "preserve locked hairclip/mole orientation, steady frame-0 shadow continuity, active listener micro-acting, clean unobstructed frame"
        prompt = f"{sec.render()}\n\n[world_lighting]\n{lighting_world}\n\n[camera_lighting]\n{camera_light}\n\n[continuity_guard]\n{guard_line}"
        return {"dialect": mode, "prompt": prompt, "sections": {"world_lighting": lighting_world, "camera_lighting": camera_light, "continuity_guard": guard_line}, "word_count": len(prompt.split()), "warnings": [], "packaging_excluded": True}
    if mode == "wan22_apache":
        subj = _strip_packaging_terms(f"{block.speaker_id} in steady cel silhouette, {block.cadence}")
        motion = _strip_packaging_terms(_DIALOGUE_TAG_RE.sub("", f"{block.emotion} micro-acting, controlled hand and eye follow-through"))
        cam = _strip_packaging_terms(f"{block.focal_length_mm}mm {block.camera_framing}, steady axis")
        light = _strip_packaging_terms(lighting_world.split("(")[0].strip() or "consistent frame-0 natural light")
        joined = _DIALOGUE_TAG_RE.sub("", f"Subject: {subj}. Motion: {motion}. Camera: {cam}. Lighting: {light}.")
        words = joined.split()
        prompt = " ".join(words[:100])
        return {"dialect": mode, "prompt": prompt, "sections": {"subject": subj, "motion": motion, "camera": cam, "lighting": light}, "word_count": len(words[:100]), "warnings": [] if len(words) <= 100 else ["trimmed_to_100_words"], "packaging_excluded": True}
    if mode == "seedance_style":
        s_anchor = _strip_packaging_terms(f"Maintain locked {block.speaker_id} traits, outfit, and prop geometry across frames.")
        s_action = _strip_packaging_terms(f"Advance {block.role} action with {block.emotion} posture and responsive listener glance.")
        s_cam = _strip_packaging_terms(f"Hold {block.focal_length_mm}mm {block.camera_framing} moving smoothly along axis to {block.transition_out}.")
        s_light = _strip_packaging_terms(f"Keep steady exposure and shadow tone matching frame 0 throughout ({lighting_world}).")
        prompt = "\n".join([f"[Subject Anchor] {s_anchor}", f"[Action Progression] {s_action}", f"[Camera & Space] {s_cam}", f"[Lighting Continuity] {s_light}"])
        hits = _SEEDANCE_NEG_LEAK_RE.findall(prompt)
        warnings = [f"banned_negative_phrase:{h.lower()}" for h in hits]
        if hits:
            prompt = _SEEDANCE_NEG_LEAK_RE.sub("keep steady", prompt)
        return {"dialect": mode, "prompt": prompt, "sections": {"subject_anchor": s_anchor, "action_progression": s_action, "camera_space": s_cam, "lighting_continuity": s_light}, "word_count": len(prompt.split()), "warnings": warnings, "positive_only_clean": not hits, "packaging_excluded": True}
    if mode == "kling_style":
        voice_tag = f"@{block.speaker_id}"
        lines = []
        if block.sub_shots:
            for i, ss in enumerate(block.sub_shots, start=1):
                cue = _strip_packaging_terms(ss.prompt_directive)
                vbit = f' {voice_tag}: "{block.dialogue_zh}"' if (ss.reaction_relay_role == "speaker_action" and i == 1 and block.dialogue_zh) else ""
                lines.append(f"Shot {i} [{block.start_s + ss.start_s:.2f}-{block.start_s + ss.end_s:.2f}s] {block.focal_length_mm}mm {ss.reaction_relay_role}: {cue}{vbit}")
        else:
            lines.append(f'Shot 1 [{block.start_s:.2f}-{block.start_s + block.duration_s:.2f}s] {block.focal_length_mm}mm {block.camera_framing}: {block.role} {block.emotion} {voice_tag}: "{block.dialogue_zh}"')
        prompt = "\n".join(lines)
        return {"dialect": mode, "prompt": prompt, "sections": {"voice_tag": voice_tag, "shot_count": len(lines)}, "word_count": len(prompt.split()), "warnings": [], "packaging_excluded": True}
    raise ValueError(f"Unsupported prompt dialect '{dialect}'. Expected minimax_h3|wan22_apache|seedance_style|kling_style.")


def _extract_scene_key(block: NarrativeBlock) -> str:
    m = re.search(r"\(World:([^/\s\)]+)", block.prompt_sections.subject_definitions)
    return m.group(1).strip() if m else "default_scene"


def group_generation_units(blocks: Sequence[NarrativeBlock], *, max_blocks_per_unit: int = 2) -> list[dict[str, Any]]:
    if not blocks:
        return []
    cap = max(1, int(max_blocks_per_unit))
    groups: list[list[NarrativeBlock]] = []
    for blk in blocks:
        key = (tuple(sorted(blk.ref_images)), _extract_scene_key(blk))
        if groups and key == (tuple(sorted(groups[-1][-1].ref_images)), _extract_scene_key(groups[-1][-1])) and len(groups[-1]) < cap and "scene_cut" not in groups[-1][-1].transition_out.lower():
            groups[-1].append(blk)
        else:
            groups.append([blk])
    units: list[dict[str, Any]] = []
    for u_idx, grp in enumerate(groups, start=1):
        head = grp[0]
        first_frame = _strip_packaging_terms(f"{head.prompt_sections.subject_definitions} | {head.consistency_locks.get('lighting_lock', '')} | {head.focal_length_mm}mm {head.camera_framing}")
        static_tokens = {tok for tok in re.findall(r"[A-Za-z0-9_#=-]{6,}", head.prompt_sections.subject_definitions) if "=" in tok or tok.startswith("#")}
        deltas = []
        for blk in grp:
            cleaned = _strip_packaging_terms(f"{blk.block_id} ({blk.role}): {blk.emotion} action, {blk.cadence}, cut->{blk.transition_out}")
            for st_tok in static_tokens:
                cleaned = cleaned.replace(st_tok, "")
            deltas.append(" ".join(cleaned.split()))
        units.append({"unit_id": f"G{u_idx}", "block_ids": [b.block_id for b in grp], "scene_key": _extract_scene_key(head), "ref_images": list(head.ref_images), "first_frame_prompt": first_frame, "motion_delta_prompt": " | ".join(deltas), "packaging_excluded": True})
    return units
