"""Phase 0 (`0.5.0.dev0`) tests: version reset, story routing, speaker guard & chat mode."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import koma_h3
from koma_h3.runtime.native_llm import NativeLocalCreativeWriter
from koma_h3.wish_brain._acting_grammar_data import CLEAN_UNADORNED_SIGNAGE_GUARD
from koma_h3.wish_brain._intent_parser_core import parse_wish
from koma_h3.wish_brain._intent_roles import infer_speaking_protagonist, resolve_speaker_role_alignment
from koma_h3.wish_brain._story_room_models import select_story_archetype
from koma_h3.wish_brain._story_room_runner import run_story_room


class _MetaTitleFailingWriter:
    """Simulates a local LLM emitting a meta-title and no valid JSON scene craft."""

    writer_kind = "native_llama_cpp"

    def draft_creative_treatment(self, wish_text: str, **kwargs: object) -> str:
        del wish_text, kwargs
        return (
            "【标题】光学谜题反转：视觉欺骗与事实真相之间的张力，通过镜头语言揭示被掩盖的真相\n"
            "【主题】拆穿谎言。\n"
            "【冲突】拉面馆里的试探。\n"
            "【台词】\n"
        )

    def complete(self, prompt: str) -> str:
        del prompt
        return "Here is my thinking without valid JSON."


class _LiveJsonWriter:
    writer_kind = "native_llama_cpp"

    def draft_creative_treatment(self, wish_text: str, **kwargs: object) -> str:
        del wish_text, kwargs
        return "【标题】一碗热面拆穿谎言\n【台词】\n- 你嘴硬什么？\n- 汤都凉了。\n"

    def complete(self, prompt: str) -> str:
        del prompt
        return json.dumps(
            {
                "dialogue_lines": [
                    {"block_index": 0, "speaker": "女生", "emotion": "teasing", "text": "你刚才没说实话吧？", "subtext": "早就看穿了"},
                    {"block_index": 2, "speaker": "对方", "emotion": "guarded", "text": "我哪有骗你。", "subtext": "有点心虚"},
                ],
                "foley_cues": [],
                "ma_pockets": [],
            },
            ensure_ascii=False,
        )


class TestP0StoryAndVersion(unittest.TestCase):
    def test_version_reset_to_0_5_x_dev0_and_alpha_classifier(self) -> None:
        self.assertRegex(koma_h3.__version__, r"^(?:0\.5\.\d+\.dev0|0\.6\.0a\d+)$")
        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
        self.assertIsNotNone(m)
        assert m is not None
        self.assertEqual(m.group(1), koma_h3.__version__)
        self.assertIn("Development Status :: 3 - Alpha", pyproject)

    def test_ramen_bluff_wish_not_optical_mystery_and_speaker_guard(self) -> None:
        wish = "深夜日式木质拉面馆里的识破谎言反转短剧：15秒、7个快切镜头，女生狡黠调侃质问对方嘴硬"
        arch = select_story_archetype(wish)
        self.assertNotEqual(arch, "optical_mystery_reversal")

        prot = infer_speaking_protagonist(wish)
        self.assertLessEqual(len(prot), 12)
        self.assertNotIn("拉面馆", prot)
        self.assertEqual(prot, "女生")

        aligned = resolve_speaker_role_alignment("深夜日式木质拉面馆里的识破谎言", wish)
        self.assertNotIn("拉面馆", aligned["speaker_id"])
        self.assertLessEqual(len(aligned["speaker_id"]), 12)

        spec = parse_wish(wish)
        script = run_story_room(spec, offline_story=True)
        self.assertNotEqual(script.archetype, "optical_mystery_reversal")
        self.assertNotIn("光学谜题反转", script.title)
        self.assertTrue(script.used_fallback_lines)
        self.assertTrue(script.fallback_reason)
        for dt in script.dialogue_turns:
            self.assertLessEqual(len(dt.speaker), 12)
            self.assertNotIn("拉面馆里的识破谎言", dt.speaker)

        # Genuine optical mystery still routes properly.
        self.assertEqual(select_story_archetype("镜子里的倒影比我快了半拍"), "optical_mystery_reversal")

    def test_meta_title_rejected_and_fallback_flags_honest(self) -> None:
        spec = parse_wish("深夜拉面馆里女生识破谎言反转短剧")
        fb = run_story_room(spec, writer=_MetaTitleFailingWriter(), offline_story=False)
        self.assertNotIn("光学谜题反转", fb.title)
        self.assertTrue(fb.used_fallback_lines)
        self.assertTrue(fb.fallback_reason)
        json.dumps(fb.to_dict(), ensure_ascii=False, allow_nan=False)

        live = run_story_room(spec, writer=_LiveJsonWriter(), offline_story=False)
        self.assertFalse(live.used_fallback_lines)
        self.assertEqual(live.fallback_reason, "")
        self.assertEqual(live.scene_details_source, "live_local_writer")

    def test_signage_guard_is_domain_neutral(self) -> None:
        low = CLEAN_UNADORNED_SIGNAGE_GUARD.lower()
        self.assertNotIn("lantern", low)
        self.assertNotIn("cedar", low)
        self.assertIn("unmarked matte walls and surfaces", low)
        self.assertIn("zero text", low)

    def test_native_llm_prefers_create_chat_completion(self) -> None:
        captured: dict[str, object] = {}

        class _ChatHandle:
            def create_chat_completion(self, *, messages: list[dict[str, str]], **kwargs: object) -> dict[str, object]:
                captured["messages"] = messages
                captured["kwargs"] = kwargs
                return {"choices": [{"message": {"content": "【标题】测试\n【台词】\n- 你好。"}}]}

            def __call__(self, *args: object, **kwargs: object) -> dict[str, object]:
                raise AssertionError("Raw completion should not be called when create_chat_completion succeeds")

        writer = NativeLocalCreativeWriter(backend="deterministic")
        writer._handle = _ChatHandle()
        writer._active_backend = "llama_cpp"
        out = writer._generate_prose("draft scene")
        self.assertIn("【标题】测试", out)
        msgs = captured["messages"]
        assert isinstance(msgs, list)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("<think>", msgs[0]["content"])

        class _RawOnlyHandle:
            def __call__(self, prompt: str, **kwargs: object) -> dict[str, object]:
                captured["raw_prompt"] = prompt
                return {"choices": [{"text": "raw fallback ok"}]}

        writer._handle = _RawOnlyHandle()
        self.assertEqual(writer._generate_prose("raw scene"), "raw fallback ok")


if __name__ == "__main__":
    unittest.main()
