"""Stage 3 Design-Then-Lock synthetic voice & adaptive 4-bed executor (Apache-2.0).

Invokes isolated workers via `python -X utf8 -B -m koma_h3._workers.<name>` (zero inline
Python-in-string scripts, zero heavy top-level imports, zero dead boolean-false guards).
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from koma_h3._workers import build_worker_command
from koma_h3.audio_acting.acting_dynamics import (
    compile_per_line_acting_directive,
    emotion_bucket_arousal,
)
from koma_h3.audio_acting.audio_common import (
    MASTER_SAMPLE_RATE_HZ,
    sanitize_ascii_audition_slug,
)
from koma_h3.audio_acting.voice_bible import AutonomousAudioDesigner
from koma_h3.contracts_types import StageExecutionReport
from koma_h3.runtime.executors.voice_helpers import (
    discover_local_voxcpm2_model,
    extract_block_acting_fields,
    master_voice_output,
    resolve_register_anchor,
    select_emotion_anchor_buckets,
    validate_no_biometric_clones,
)
from koma_h3.runtime.native_vram_stage import NativeExecutionPolicy

_VALID_VOICE_BACKENDS: tuple[str, ...] = ("auto", "voxcpm2", "qwen3_tts")


class NativeVoiceSynthesisExecutor:
    """Zero-daemon Stage 3 Design-Then-Lock synthetic voice & adaptive 4-bed mastering executor."""

    def __init__(
        self,
        *,
        policy: NativeExecutionPolicy | None = None,
        model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        base_model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        tts_python_exe: Path | str | None = None,
        mix_four_bed: bool = True,
        require_synthetic_or_cc0_anchor: bool = True,
        ambient_preset: str = "neutral_room",
        writer: Any = None,
        design_then_lock: bool = True,
        audition_takes: int = 3,
        register_name: str = "neutral_core",
        voice_backend: str = "auto",
        voxcpm2_model_path: Path | str | None = None,
        emotion_anchor_bank: bool = True,
        line_audition_takes: int = 3,
    ) -> None:
        self.policy = policy if policy is not None else NativeExecutionPolicy()
        vb = str(voice_backend or "auto").strip().lower()
        if vb not in _VALID_VOICE_BACKENDS:
            raise ValueError(f"voice_backend must be one of {_VALID_VOICE_BACKENDS}, got {voice_backend!r}")
        self.voice_backend = vb
        if voxcpm2_model_path is not None:
            raw_v = str(voxcpm2_model_path).strip()
            self.policy.assert_no_external_url(raw_v)
            self.voxcpm2_model_path: Path | None = Path(raw_v) if raw_v else None
        else:
            self.voxcpm2_model_path = None
        self.model_id = str(model_id or "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
        self.base_model_id = str(base_model_id or "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        if tts_python_exe is not None:
            raw_exe = str(tts_python_exe).strip()
            self.policy.assert_no_external_url(raw_exe)
            self.tts_python_exe: Path | None = Path(raw_exe) if raw_exe else None
        else:
            self.tts_python_exe = None
        self.mix_four_bed = bool(mix_four_bed)
        self.require_synthetic_or_cc0_anchor = bool(require_synthetic_or_cc0_anchor)
        self.ambient_preset = str(ambient_preset or "neutral_room")
        self.writer = writer
        self.design_then_lock = bool(design_then_lock)
        self.audition_takes = max(1, int(audition_takes))
        self.register_name = str(register_name or "neutral_core").strip() or "neutral_core"
        self.emotion_anchor_bank = bool(emotion_anchor_bank)
        self.line_audition_takes = max(1, int(line_audition_takes))
        self._designer = AutonomousAudioDesigner()

    def _design_audio_context(
        self, ir: Any, *, selected_backend: str = "qwen3_tts",
    ) -> tuple[dict[str, Any], Any, Any, list[dict[str, Any]], dict[tuple[str, str], str]]:
        story_script = dict(getattr(ir, "story_script", None) or {})
        color_list = list(getattr(ir, "color_script", None) or ())
        first_cs = dict(color_list[0].get("color_script") or {}) if color_list and isinstance(color_list[0], dict) else {}
        blocks = list(getattr(ir, "blocks", ()) or ())
        wish_text = str(
            getattr(ir, "wish_text", "") or story_script.get("wish_text")
            or story_script.get("logline") or story_script.get("title") or self.ambient_preset
        ).strip()
        scene_context = " | ".join(
            p for p in (
                str(story_script.get("setting") or "").strip(),
                str(story_script.get("scene_summary") or "").strip(),
                str(story_script.get("mood") or "").strip(),
                str(first_cs.get("palette_name") or "").strip(),
                str(first_cs.get("lighting_note") or "").strip(),
            ) if p
        ) or self.ambient_preset

        spoken_by_spk: dict[str, list[str]] = {}
        role_by_spk: dict[str, str] = {}
        all_lines: list[str] = []
        for blk in blocks:
            txt = str(getattr(blk, "dialogue_zh", "") or "").strip()
            if not txt:
                continue
            sid = str(getattr(blk, "speaker_id", "") or "hero_synth").strip() or "hero_synth"
            spoken_by_spk.setdefault(sid, []).append(txt)
            if sid not in role_by_spk:
                route = dict(getattr(blk, "acting_route", None) or {})
                role_by_spk[sid] = str(route.get("role_archetype") or route.get("character_role") or "")
            all_lines.append(txt)
        if not spoken_by_spk:
            spoken_by_spk["hero_synth"] = []

        lang_code = "zh" if any("\u4e00" <= ch <= "\u9fff" for ch in f"{wish_text} {' '.join(all_lines)}") else "en"
        bibles = {
            sid: self._designer.design_character_voice_bible(
                wish_text=wish_text, speaker_id=sid, role_hint=role_by_spk.get(sid, ""),
                scene_context=scene_context, dialogue_lines=s_lines, writer=self.writer, language=lang_code,
            )
            for sid, s_lines in spoken_by_spk.items()
        }
        primary_bible = bibles[next(iter(bibles.keys()))]
        total_dur_s = sum(float(getattr(b, "duration_s", 0.0) or 0.0) for b in blocks) or max(4.0, len(blocks) * 3.0)
        blueprint = self._designer.design_scene_audio_blueprint(
            wish_text=wish_text, scene_context=scene_context, bpm=getattr(ir, "bpm", None),
            duration_s=total_dur_s, blocks=blocks, writer=self.writer,
        )

        anchors: list[dict[str, Any]] = []
        route_map: dict[tuple[str, str], str] = {}
        use_multi = bool(self.design_then_lock and self.emotion_anchor_bank and selected_backend != "voxcpm2")
        for sid, s_lines in spoken_by_spk.items():
            if not s_lines:
                continue
            bible = bibles[sid]
            reg_info = resolve_register_anchor(bible, self.register_name)
            spk_blocks = [
                b for b in blocks
                if str(getattr(b, "dialogue_zh", "") or "").strip()
                and (str(getattr(b, "speaker_id", "") or "hero_synth").strip() or "hero_synth") == sid
            ]
            if use_multi and spk_blocks:
                by_bucket: dict[str, list[dict[str, Any]]] = {}
                for b_idx, blk in enumerate(spk_blocks):
                    af = extract_block_acting_fields(blk, bible, b_idx)
                    by_bucket.setdefault(af["emotion_bucket"], []).append(af)
                chosen = select_emotion_anchor_buckets(by_bucket, max_anchors=3)
                if len(chosen) >= 2:
                    for bk in chosen:
                        ref = max(by_bucket[bk], key=lambda item: len(item["text"]))
                        ak = f"{sid}::{bk}"
                        route_map[(sid, bk)] = ak
                        anchors.append({
                            "speaker_id": sid, "speaker_slug": sanitize_ascii_audition_slug(sid),
                            "register_name": bk, "emotion_bucket": bk, "anchor_key": ak,
                            "available_registers": list(chosen), "anchor_text": ref["text"], "language": ref["language"],
                            "anchor_design_prompt": compile_per_line_acting_directive(
                                bible, emotion=bk, delivery_note=ref["delivery_note"], role=ref["role"],
                                arousal=ref["arousal"], pace_hint=ref["pace_hint"], language=ref["lang_code"],
                            ),
                            "expected_f0_band_hz": [bible.expected_f0_band_hz[0], bible.expected_f0_band_hz[1]],
                            "anchor_kind": bible.anchor_kind,
                        })
                    for bk in by_bucket:
                        if bk not in chosen:
                            nearest = min(chosen, key=lambda c: abs(emotion_bucket_arousal(c) - emotion_bucket_arousal(bk)))
                            route_map[(sid, bk)] = f"{sid}::{nearest}"
                    continue

            a_text = s_lines[0]
            single_key = f"{sid}::{reg_info['register_name']}"
            entry: dict[str, Any] = {
                "speaker_id": sid, "speaker_slug": sanitize_ascii_audition_slug(sid),
                "register_name": reg_info["register_name"], "emotion_bucket": "neutral_core",
                "anchor_key": single_key, "available_registers": reg_info["available_registers"],
                "anchor_text": a_text, "language": "Chinese" if any("\u4e00" <= ch <= "\u9fff" for ch in a_text) else "English",
                "anchor_design_prompt": reg_info["anchor_design_prompt"],
                "expected_f0_band_hz": [bible.expected_f0_band_hz[0], bible.expected_f0_band_hz[1]],
                "anchor_kind": bible.anchor_kind,
            }
            if reg_info["anchor_bank_available"]:
                entry["anchor_bank_selected"] = reg_info["selected_register_meta"]
            anchors.append(entry)
            route_map[(sid, "*")] = single_key
        return bibles, primary_bible, blueprint, anchors, route_map

    def _build_line_specs(
        self, ir: Any, *, bibles: dict[str, Any], primary_bible: Any,
        anchors: list[dict[str, Any]], route_map: dict[tuple[str, str], str], voice_dir: Path | None = None,
    ) -> list[dict[str, Any]]:
        lines, spk_idx = [], {}
        fb_key = {str(a["speaker_id"]): str(a["anchor_key"]) for a in reversed(anchors)}
        for blk in getattr(ir, "blocks", ()) or ():
            if not str(getattr(blk, "dialogue_zh", "") or "").strip():
                continue
            sid = str(getattr(blk, "speaker_id", "") or "hero_synth").strip() or "hero_synth"
            idx_s = spk_idx.get(sid, 0)
            spk_idx[sid] = idx_s + 1
            bible = bibles.get(sid, primary_bible)
            af = extract_block_acting_fields(blk, bible, idx_s)
            ctrl = compile_per_line_acting_directive(
                bible, emotion=af["emotion"], delivery_note=af["delivery_note"], role=af["role"],
                arousal=af["arousal"], pace_hint=af["pace_hint"], language=af["lang_code"],
            )
            bid = str(getattr(blk, "block_id", f"blk_{len(lines) + 1:02d}"))
            lines.append({
                "block_id": bid, "speaker_id": sid, "text": af["text"], "language": af["language"],
                "emotion": af["emotion"], "emotion_bucket": af["emotion_bucket"], "role": af["role"],
                "arousal": round(af["arousal"], 3), "pace_hint": af["pace_hint"],
                "anchor_key": route_map.get((sid, af["emotion_bucket"])) or route_map.get((sid, "*")) or fb_key.get(sid, f"{sid}::neutral_core"),
                "instruct": ctrl, "acting_ctrl": ctrl,
                "expected_f0_band_hz": [float(bible.expected_f0_band_hz[0]), float(bible.expected_f0_band_hz[1])],
                "wav_path": str(voice_dir / f"{bid}.wav") if voice_dir is not None else "",
            })
        return lines

    def _resolve_voice_backend(self) -> tuple[str, dict[str, Any]]:
        vox_info = discover_local_voxcpm2_model(self.voxcpm2_model_path, target_python_exe=self.tts_python_exe)
        if self.voice_backend in ("qwen3_tts", "voxcpm2"):
            return self.voice_backend, vox_info
        return ("voxcpm2" if vox_info["ready"] else "qwen3_tts"), vox_info

    def _build_voice_plan(
        self, ir: Any, *, bibles: dict[str, Any], primary_bible: Any, blueprint: Any,
        anchors: list[dict[str, Any]], selected_backend: str, vox_info: dict[str, Any],
    ) -> dict[str, Any]:
        from koma_h3.critic.thresholds import CANONICAL_TRUE_PEAK_CEILING_DBTP

        mode = "voxcpm2_design_then_controllable_lock" if selected_backend == "voxcpm2" else ("two_stage_design_then_lock" if self.design_then_lock else "single_stage_voice_design")
        ceil_dbtp = float(CANONICAL_TRUE_PEAK_CEILING_DBTP)
        return {
            "voice_backend_requested": self.voice_backend, "selected_voice_backend": selected_backend,
            "voxcpm2_discovery": vox_info, "design_then_lock": self.design_then_lock,
            "emotion_anchor_bank": self.emotion_anchor_bank, "line_audition_takes": self.line_audition_takes,
            "voice_design_mode": mode, "base_model_id": self.base_model_id, "audition_takes": self.audition_takes,
            "master_sample_rate_hz": MASTER_SAMPLE_RATE_HZ,
            "voice_bible": primary_bible.to_dict(), "voice_bibles": {sid: b.to_dict() for sid, b in bibles.items()},
            "scene_blueprint": blueprint.to_dict(), "anchors": anchors,
            "voice_policy": {
                "require_synthetic_or_cc0_anchor": self.require_synthetic_or_cc0_anchor,
                "biometric_human_voice_clones": 0, "model_id": self.model_id, "base_model_id": self.base_model_id,
                "anchor_kind": primary_bible.anchor_kind,
                "emopilot_cues": [str((getattr(b, "acting_route", None) or {}).get("acting_cue_emopilot") or "") for b in getattr(ir, "blocks", ())],
            },
            "chain_bridge_audio": {
                "target_dbfs": -18.0, "max_gain_db": 10.0,
                "peak_ceiling_dbtp": ceil_dbtp, "pre_aac_headroom_db": 0.5,
                "effective_peak_ceiling_dbfs": round(ceil_dbtp - 0.5, 2),
            },
            "four_bed_spec": {
                "enabled": self.mix_four_bed, "frozen_beds": ["mx", "amx"],
                "ambient_preset": f"dynamic_{blueprint.acoustic_space_kind}",
                "planned_holds": [[round(float(a), 4), round(float(b), 4)] for a, b in (getattr(ir, "planned_holds", ()) or ())],
            },
        }

    def _run_worker_module(self, worker_name: str, job_path: Path, job_payload: dict[str, Any], res_path: Path) -> tuple[dict[str, Any] | None, str]:
        assert self.tts_python_exe is not None
        job_path.write_text(json.dumps(job_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
        repo_root = str(Path(__file__).resolve().parents[3])
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        existing_pp = env.get("PYTHONPATH", "").strip()
        env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
        if not self.policy.allow_network_downloads:
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
        proc = subprocess.run(
            build_worker_command(self.tts_python_exe, worker_name, job_path),
            env=env, capture_output=True, text=True, encoding="utf-8", check=False, timeout=300,
        )
        if proc.returncode != 0 or not res_path.is_file():
            tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            return None, f"{worker_name}_subprocess_failed(rc={proc.returncode}): {tail}"
        return json.loads(res_path.read_text(encoding="utf-8")), ""

    def execute_voice(self, ir: Any, *, out_dir: Path | None = None, dry_run: bool = True) -> StageExecutionReport:
        if self.require_synthetic_or_cc0_anchor:
            validate_no_biometric_clones(ir)
        selected_backend, vox_info = self._resolve_voice_backend()
        bibles, primary_bible, blueprint, anchors, route_map = self._design_audio_context(ir, selected_backend=selected_backend)
        voice_plan = self._build_voice_plan(
            ir, bibles=bibles, primary_bible=primary_bible, blueprint=blueprint,
            anchors=anchors, selected_backend=selected_backend, vox_info=vox_info,
        )
        planned = self._build_line_specs(ir, bibles=bibles, primary_bible=primary_bible, anchors=anchors, route_map=route_map)
        voice_plan["line_directives"] = [
            {k: ln[k] for k in ("block_id", "speaker_id", "emotion", "emotion_bucket", "anchor_key", "instruct")}
            for ln in planned
        ]
        bible_summary = {
            "speaker_id": primary_bible.speaker_id, "role_archetype": primary_bible.role_archetype,
            "age_years": primary_bible.age_years, "gender_register": primary_bible.gender_register,
            "expected_f0_band_hz": [round(primary_bible.expected_f0_band_hz[0], 1), round(primary_bible.expected_f0_band_hz[1], 1)],
            "anchor_kind": primary_bible.anchor_kind, "synthetic_only": primary_bible.synthetic_only,
        }
        blueprint_summary = {
            "acoustic_space_kind": blueprint.acoustic_space_kind, "room_t60_s": round(blueprint.room_t60_s, 3),
            "wet_mix": round(blueprint.wet_mix, 3), "bgm_mood": blueprint.bgm_mood,
            "bgm_bpm": round(blueprint.bgm_bpm, 1), "bgm_key": blueprint.bgm_key,
            "foley_count": len(blueprint.foley_cues), "ma_pocket_count": len(blueprint.ma_pockets),
        }
        if dry_run:
            return StageExecutionReport(
                stage_id="stage_3_voice", status="plan_only", backend_id="native_voice_planner",
                artifacts={"voice_plan": voice_plan},
                metrics={"voice_design_mode": voice_plan["voice_design_mode"], "biometric_clones": 0, "biometric_human_voice_clones": 0, "voice_bible_summary": bible_summary, "scene_blueprint_summary": blueprint_summary},
                error="",
            )

        work_root = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="koma_voice_"))
        voice_dir, audition_dir = work_root / "voice", work_root / "voice" / "auditions"
        voice_dir.mkdir(parents=True, exist_ok=True)
        lines = self._build_line_specs(ir, bibles=bibles, primary_bible=primary_bible, anchors=anchors, route_map=route_map, voice_dir=voice_dir)
        if not lines:
            return StageExecutionReport(
                stage_id="stage_3_voice", status="plan_only", backend_id="native_voice_planner",
                artifacts={"voice_plan": voice_plan},
                metrics={"lines_synthesized": 0, "voice_design_mode": voice_plan["voice_design_mode"], "biometric_clones": 0, "biometric_human_voice_clones": 0, "voice_bible_summary": bible_summary, "scene_blueprint_summary": blueprint_summary},
                error="no_spoken_dialogue_lines",
            )

        backend_id = "voxcpm2_design_then_lock" if selected_backend == "voxcpm2" else "qwen3_tts_voicedesign"
        audition_scores_path = voice_dir / "audition_scores.json"
        worker_name = "voxcpm2_worker" if selected_backend == "voxcpm2" else "tts_worker"
        pkg_name = "voxcpm" if selected_backend == "voxcpm2" else "qwen_tts"
        job_payload: dict[str, Any] = {
            "audition_takes": self.audition_takes, "audition_dir": str(audition_dir),
            "audition_scores_path": str(audition_scores_path), "anchors": anchors, "lines": lines,
            "result_path": str(voice_dir / f"{worker_name}_result.json"),
        }
        if selected_backend == "voxcpm2":
            if not vox_info.get("model_path"):
                return StageExecutionReport(
                    stage_id="stage_3_voice", status="blocked_dependency", backend_id=backend_id,
                    artifacts={"voice_plan": voice_plan},
                    metrics={"voice_design_mode": voice_plan["voice_design_mode"], "selected_voice_backend": selected_backend, "biometric_clones": 0, "biometric_human_voice_clones": 0, "voice_bible_summary": bible_summary, "scene_blueprint_summary": blueprint_summary},
                    error="voxcpm2_weights_not_found_locally",
                )
            job_payload.update({"model_path": str(vox_info["model_path"]), "line_audition_takes": self.line_audition_takes})
        else:
            job_payload.update({"model_id": self.model_id, "base_model_id": self.base_model_id, "design_then_lock": self.design_then_lock, "emotion_anchor_bank": self.emotion_anchor_bank})

        worker_result: dict[str, Any] | None = None
        exec_status, err_msg = "blocked_dependency", ""
        if importlib.util.find_spec(pkg_name) is not None and importlib.util.find_spec("soundfile") is not None:
            job_path = voice_dir / f"{worker_name}_job.json"
            job_path.write_text(json.dumps(job_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
            try:
                if selected_backend == "voxcpm2":
                    from koma_h3._workers.voxcpm2_worker import run_voxcpm2_job

                    worker_result = run_voxcpm2_job(job_path)
                else:
                    from koma_h3._workers.tts_worker import run_tts_job

                    worker_result = run_tts_job(job_path)
                exec_status = "executed_in_process"
            except ImportError as exc:
                err_msg = f"in_process_{selected_backend}_unavailable: {type(exc).__name__}: {exc}"
        else:
            err_msg = f"in_process_{selected_backend}_unavailable: {pkg_name} not installed"

        if worker_result is None and self.tts_python_exe is not None and self.tts_python_exe.is_file():
            worker_result, err_msg = self._run_worker_module(
                worker_name, voice_dir / f"{worker_name}_job.json", job_payload, Path(job_payload["result_path"]),
            )
            if worker_result is not None:
                exec_status = "executed_local_subprocess"

        if worker_result is None:
            return StageExecutionReport(
                stage_id="stage_3_voice", status="blocked_dependency", backend_id=backend_id,
                artifacts={"voice_plan": voice_plan},
                metrics={"voice_design_mode": voice_plan["voice_design_mode"], "selected_voice_backend": selected_backend, "biometric_clones": 0, "biometric_human_voice_clones": 0, "voice_bible_summary": bible_summary, "scene_blueprint_summary": blueprint_summary},
                error=err_msg or f"{pkg_name}_runtime_not_installed",
            )

        return master_voice_output(
            ir=ir, voice_dir=voice_dir, voice_plan=voice_plan, lines=lines, worker_result=worker_result,
            primary_bible=primary_bible, blueprint=blueprint, bible_summary=bible_summary,
            blueprint_summary=blueprint_summary, exec_status=exec_status, backend_id=backend_id,
            mix_four_bed=self.mix_four_bed, emotion_anchor_bank=self.emotion_anchor_bank, bibles=bibles,
        )


__all__ = ["NativeVoiceSynthesisExecutor"]
