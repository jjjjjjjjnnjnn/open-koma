# SPDX-License-Identifier: Apache-2.0
"""Compact deterministic offline creative writer across JA/DE/ZH/EN (pure stdlib)."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import re

from koma_h3.wish_brain._story_room_models import STORY_ARCHETYPES, _detect_story_lang, select_story_archetype
from koma_h3.wish_brain._story_room_parser import _pick_wish_focus, extract_wish_anchors, parse_freeform_creative_draft

_ZH_ACTION_WORDS = ("摔", "推", "拉", "敲", "眨", "笑", "藏", "夺", "翻", "挡", "揭", "撒谎", "识破", "追", "跳", "倒", "递", "拍", "瞪", "顿")
_EN_ACTION_RE = re.compile(r"\b(slam|push|pull|hide|grab|reveal|bluff|smirk|freeze|chase|leap|pour|tap|drop|catch|whisper|laugh|glare|turn|reach)\b", re.IGNORECASE)


def _extract_wish_nuances(wish_text: str, lang: str, prop: str) -> tuple[str, str, int]:
    raw = str(wish_text or "").strip()
    h = int(hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8], 16)
    if lang == "zh":
        verb = next((w for w in _ZH_ACTION_WORDS if w in raw), "按住")
        mood = "急转" if any(k in raw for k in ("反转", "识破", "谎言", "骗", "悬疑")) else ("俏皮" if any(k in raw for k in ("搞笑", "可爱", "猫", "摸鱼", "逗")) else "克制")
    else:
        m = _EN_ACTION_RE.search(raw)
        verb = m.group(1).lower() if m else "steadies"
        mood = "sharp twist" if any(k in raw.lower() for k in ("twist", "bluff", "lie", "mystery")) else ("playful" if any(k in raw.lower() for k in ("cat", "comedy", "cute", "funny")) else "restrained")
    return verb, mood, h

_ZH_SCENES: dict[str, dict[str, object]] = {
    "folklore_irony_satire": {
        "title": "{s}讨口彩", "theme": "把字面规矩执行过头，反而掀翻旧体面。",
        "conflict": "{s}蹲在{l}讨一句好话，对方随口应了，规矩反过来压住整片屋瓦。",
        "setups": "开场先给{p}和旧规矩的特写；屋檐阴影里早藏着一排竖起的影子。",
        "reversal": "一句应付式的夸奖按字面兑现，原本受惊的{s}反客为主，抬手接过礼数。",
        "climax": "过肩镜头拉开，{l}后方屋脊密密麻麻全是照样学样的同行。",
        "lines": ("你看我像什么？", "别抬头，顺着话说。", "这句彩头，我先收下了。", "屋顶上那几位，也等着呢。"),
        "beats": ("冷开场：{s}正经立在{l}前，手里按着{p}等一句答复。", "片名落板：{p}轻轻一磕，水墨色块铺开，标题利落落下。", "规矩试探：{s}往前挪半步，拿话头逼对方先开口。", "错位反讽：对方随口一夸，{s}真按大礼回拜，气势倒过来。", "单一高潮：过肩镜头拉远，整排屋檐后面挤满同样的身影。", "余韵收尾：{p}留在木门槛上，远处又传来一声轻叩。"),
        "ending": "风卷起一点纸灰，{l}恢复安静，只剩门槛多出个小印子。",
    },
    "intimate_pov_micro_acting": {
        "title": "{s}贴近麦边", "theme": "越想装成冷静大人，小动作越出卖心里那点得意。",
        "conflict": "固定高角度桌面机位下，{s}借着{p}一本正经营业，边缘总有小破绽抢戏。",
        "setups": "前景始终压着{p}作尺寸锚点；桌角留出半寸空隙，埋下后段的意外露脸。",
        "reversal": "{s}刚清好嗓子，身后那只耳朵和爪尖悄悄冒出，把认真人设戳破。",
        "climax": "极近特写里{s}瞳孔一跳，憋住笑把嘴角往下压，耳尖却抖个不停。",
        "lines": ("收音还稳吗？", "刚才那声，你剪掉吧。", "别盯着我耳朵看。", "好啦，就录这一条。"),
        "beats": ("锁定机位：{s}手指搭在{p}边，先低眼试了试音量。", "微表情接力：半秒挑眉接一秒抿嘴，故意往镜头凑近半寸。", "道具互动：指尖轻敲{p}外壳，身后边缘掠过一抹晃动。", "小破绽露馅：桌角那只小家伙探出头，抢走半帧注意力。", "单一高潮：极近眼神卡停半拍，{s}把笑意咽下去装作淡定。", "软收尾：伸手轻轻挡住半边镜头，留下一声轻哼。"),
        "ending": "{p}轻晃一下，桌角露出一截翘起的尾巴尖。",
    },
    "absurd_workplace_inversion": {
        "title": "{s}五星大片", "theme": "把日常小把戏拍出史诗架势，落差越狠越好笑。",
        "conflict": "前两秒用大片气场包装{s}在{l}的绝活，下一镜直接切回冷清现实。",
        "setups": "史诗旁白吹嘘{p}是秘密装备；镜头角落早露出一截工位牌或半凉饭盒。",
        "reversal": "气势拉满的一击落下，画面猛切到毫无波澜的白炽灯工位与呆滞同事。",
        "climax": "全片唯一高潮：慢动作甩开{p}，其实只是稳稳按住暂停键躲开例会。",
        "lines": ("这一步，筹备了三天。", "动作放轻，别被巡检看到。", "五星好评，我自己先点了。", "行，现在去倒杯温水。"),
        "beats": ("假史诗开场：金光扫过{s}侧脸，{p}被拍成传世武器。", "排面堆砌：低角度推近，脚步卡着重鼓点走进{l}。", "细节露馅：桌面边缘掠过松开的领带和未发出的草稿。", "色调急转：冷灰荧光灯接管画面，大动作变成小心翼翼摸鱼。", "单一高潮：反手扣住{p}躲过查岗，脸上依旧绷着宗师表情。", "冷面收口：喝一口温水，屏幕右下角跳出五颗亮晶晶的小星。"),
        "ending": "风扇慢悠悠转过半圈，{s}把椅子滑回原位。",
    },
    "optical_mystery_reversal": {
        "title": "{l}里的慢半拍", "theme": "眼神信任的顺序一旦错位，真相就站在背面。",
        "conflict": "{s}在{l}发现{p}和自己的动作差了半拍，越核对越发觉不对。",
        "setups": "开场先给{p}的清晰反光；背景角落的阴影位置从第一镜就不太合拍。",
        "reversal": "当{s}刻意抬起左手验证时，对面先动的是原本静止的轮廓。",
        "climax": "焦点猛拉到前景之外，真正停住不动的其实是观察者自己。",
        "lines": ("刚才那一下，快了吧？", "别数秒，看边角。", "它先抬的手。", "换个位置再看一次。"),
        "beats": ("细微异常：{s}擦亮{p}，指尖停了，倒影晚了一拍。", "近距核验：把{p}放正，盯住反光里的边缘线。", "错位加深：屋角阴影朝反方向偏开半寸。", "视角倒置：绕到侧后方一看，顺序恰好反过来。", "单一高潮：拉焦切出真相，站错位置的人早就换了。", "安静收尾：{p}扣回桌面，光带慢慢退到墙边。"),
        "ending": "指针重新咔哒走动，{l}恢复原来的角度。",
    },
    "kinetic_chase_match_cut": {
        "title": "越过{l}的{s}", "theme": "速度靠方向连续，停顿那半拍才显出分量。",
        "conflict": "{s}护着{p}穿过{l}，每道柱影都把空间切进下一段加速。",
        "setups": "起步动作先向右划出弧线，记住{p}在手中的握持角度。",
        "reversal": "前方封死看似无路，{s}借墙反蹬把障碍转成捷径。",
        "climax": "匹配剪辑接力腾空最高点，风声抽空半拍后干脆落稳。",
        "lines": ("跟紧，拐角不减。", "抓稳了别松手。", "上面还有一条道。", "落地，算时间刚刚好。"),
        "beats": ("加速起跳：{s}拎稳{p}沿{l}右侧斜切出去。", "前景扫屏：立柱横扫遮挡，动作线无缝接到下一段奔跑。", "折返压迫：低机位贴地推进，鞋底擦过边缘带出风声。", "路径反转：借斜坡横跃，甩开正面堵路。", "单一高潮：腾空顶点短停半拍，{p}在空中画满弧线。", "余势收束：滑停转身，呼吸还带着急促节拍。"),
        "ending": "衣角轻轻回落，{p}稳稳卡进掌心。",
    },
    "tactile_object_subtext": {
        "title": "{p}留给{s}", "theme": "没说出口的话，全落在一次递接的停顿里。",
        "conflict": "两人在{l}只隔一张木桌，谁都不先提离开，只好围绕{p}打转。",
        "setups": "开场特写{p}上的旧折痕；桌面另一端放着已经凉了的半盏茶。",
        "reversal": "表面是在归还普通物件，翻转底部才露出一早留好的短记号。",
        "climax": "指尖相擦后停住半秒，谁都没再客套推让。",
        "lines": ("这个你先拿着。", "折痕压得挺平啊。", "下次路过再还吧。", "门外风大，披着走。"),
        "beats": ("克制入场：{s}在{l}把{p}推到桌子正中偏左。", "细部凝视：手背轻蹭桌沿，目光落在旧痕迹上。", "轻声交锋：话只说半句，手却迟迟没收回去。", "小处翻转：翻过{p}背面，露出一道早刻好的记号。", "单一高潮：两人视线穿过桌面短停，默契就此落定。", "温和留白：{p}被揣进口袋，空桌留下一道暖斜光。"),
        "ending": "木门轻轻合上，光线慢慢挪过桌角。",
    },
}

_EN_SCENES: dict[str, tuple[str, str, str, str, str, str, tuple[str, ...]]] = {
    "folklore_irony_satire": ("{s} Takes the Literal Compliment", "Obeying polite folklore rules too literally turns status upside down.", "{s} stands by {l} clutching {p}, waiting for one careless answer.", "Plant {p} and a suspicious silhouette behind the upper eaves early.", "A casual flattering reply triggers literal transformation and flips the hierarchy.", "An over-the-shoulder reveal uncovers rows of waiting figures across the roofline.", ("Tell me what I look like.", "Answer carefully.", "Good, I accept the honor.", "The others on the roof heard you too.")),
    "intimate_pov_micro_acting": ("{s} on the Locked Desk Mic", "Trying to sound poised makes every tiny twitch betray delight.", "In one locked high-angle POV frame at {l}, {s} relies on {p} while holding back a grin.", "Anchor foreground depth with {p} and leave one quiet corner edge for a late reveal.", "Just as composure peaks, an unscripted edge gag breaks into the frame.", "A tight beat catches the suppressed smile as {s} blinks twice and leans closer.", ("Levels look steady?", "Cut that last breath.", "Eyes off the corner, please.", "Fine, keep this take.")),
    "absurd_workplace_inversion": ("Five-Star Trailer for {s}", "Grand cinema grammar applied to tiny daily slacking multiplies the joke.", "Epic preview framing glorifies {s} in {l} before cold reality cuts in.", "Treat {p} like a legendary artifact while hiding a deadpan office cue at frame edge.", "The booming hero build-up smash-cuts into flat fluorescent silence.", "In dramatic slow weight, {s} deploys {p} purely to dodge one routine meeting.", ("Three days of preparation.", "Move quiet past the aisle.", "Five stars from me.", "Now back to lukewarm water.")),
    "optical_mystery_reversal": ("Half a Beat Late at {l}", "Once timing splits from reflection, the observer loses certainty.", "{s} spots {p} lagging half a beat inside {l}.", "Plant clean surface geometry on {p} and an off-angle background shadow.", "When {s} lifts a hand to test it, the opposite side moves first.", "A crisp rack focus reveals the quiet inversion across the room.", ("Did that lag?", "Check the edge, not the center.", "It moved before I did.", "Step around and look again.")),
    "kinetic_chase_match_cut": ("{s} Across {l}", "Momentum travels through matched direction; one short hang-time sells the landing.", "{s} carries {p} across {l} using every upright edge as a wipe.", "Establish a left-to-right arc and lock how {p} sits in hand.", "A blocked lane turns into a vault angle instead of a stop.", "At the apex of the match-cut leap, wind cuts out for half a beat before touchdown.", ("Hold the corner line.", "Keep grip on it.", "Higher route stays open.", "Right on time.")),
    "tactile_object_subtext": ("{p} Left for {s}", "What goes unsaid fits inside one paused handoff.", "At {l}, two people circle {p} without naming the goodbye.", "Plant the worn crease on {p} before anyone touches it.", "Flipping {p} reveals a quiet mark prepared long before this meeting.", "Fingers brush and hold half a second longer than polite habit allows.", ("Take this with you.", "Still kept the crease neat.", "Return it next pass.", "Draft outside is cold.")),
}


def _pack(labels: tuple[str, ...], vals: dict[str, object]) -> str:
    title, theme, conflict, props, setup, rev, climax, lines, beats, ending = (
        vals["title"], vals["theme"], vals["conflict"], vals["props"], vals["setup"],
        vals["reversal"], vals["climax"], vals["lines"], vals["beats"], vals["ending"],
    )
    return "\n".join([
        f"【{labels[0]}】{title}", f"【{labels[1]}】{theme}", f"【{labels[2]}】{conflict}",
        f"【{labels[3]}】{props}", f"【{labels[4]}】{setup}", f"【{labels[5]}】{rev}",
        f"【{labels[6]}】{climax}", f"【{labels[7]}】", *[f"- {ln}" for ln in lines],
        f"【{labels[8]}】", *[f"- {b}" for b in beats], f"【{labels[9]}】{ending}",
    ])


class DeterministicCreativeWriter:
    """100% offline zero-network creative writer covering JA/DE/ZH/EN across 6 archetypes."""

    @property
    def writer_kind(self) -> str:
        return "deterministic_offline_creative"

    def draft_creative_treatment(
        self, wish_text: str, *, archetype_hint: str = "", reflection_notes: str = "",
        archetype: str = "", block_count: int = 4, block_durations_s: Sequence[float] = (),
        language: str = "zh", constraints_brief: str = "",
    ) -> str:
        del block_durations_s, constraints_brief
        arch = (archetype or archetype_hint) if (archetype or archetype_hint) in STORY_ARCHETYPES else select_story_archetype(wish_text)
        lang = _detect_story_lang(wish_text, language)
        s, l, p = _pick_wish_focus(wish_text, language=lang)
        anchors = extract_wish_anchors(wish_text)
        a_tag, n = ("、".join(anchors[:3]) if anchors else s), max(1, int(block_count))
        if lang == "ja":
            t_map = {"folklore_irony_satire": f"{s}と{p}の皮肉", "intimate_pov_micro_acting": f"{s}と{p}", "absurd_workplace_inversion": f"{s}の職場逆転劇", "optical_mystery_reversal": f"{l}の半拍ずれ", "kinetic_chase_match_cut": f"{l}を抜ける{s}", "tactile_object_subtext": f"{s}に渡した{p}"}
            beats = [f"導入：{l}で{s}が{p}に指先を添えて静止する。", f"仕込み：{p}の細部と画面端の小さな動きを静かに見せる。", f"揺らぎ：{s}が平静を保つほど微表情が本音を漏らす。", f"反転：予想外の動きで空気が切り替わり、主導権が移る。", f"山場：短い間のあと、視線と呼吸がきれいに決まる。", f"余韻：{p}が静かに揺れ、最初の構図へ戻る。"][:n]
            beats += [f"つなぎ：{s}が{p}を置き直し、呼吸を整える。"] * max(0, n - len(beats))
            out = _pack(("标题", "主题", "冲突", "道具", "伏笔", "反转", "高潮", "台词", "节拍", "结局"), {"title": t_map.get(arch, f"{s}と{p}"), "theme": f"{s}と{p}の小さな間合いで関係が反転する。", "conflict": f"{l}で{s}は{p}を前に落ち着こうとするが、細部の違和感が隠せない。", "props": f"{p}, {a_tag}", "setup": f"冒頭で{p}を前景に置き、画面端に後から回収する小さな手がかりを残す。", "reversal": f"余裕を装った直後、{p}の向きひとつで立場がひっくり返る。", "climax": f"一瞬の静寂のあと、{s}の本音が視線と呼吸の揺れだけで露わになる。", "lines": ("音量、大丈夫かな。", "今のところ、もう一回だけ。", "端っこ、見ないで。", "よし、この一カットで行こう。"), "beats": beats, "ending": f"{p}に柔らかな光が残る。"})
        elif lang == "de":
            t_map = {"folklore_irony_satire": f"{s} mit {p}", "intimate_pov_micro_acting": f"{s} am {p}", "absurd_workplace_inversion": f"{s} im {l}", "optical_mystery_reversal": f"Halber Takt an {p}", "kinetic_chase_match_cut": f"{s} über {l}", "tactile_object_subtext": f"{s} und {p}"}
            beats = [f"Auftakt: {s} setzt {p} in {l} mit klarem Halt.", f"Hinweis: Ein kleines Detail an {p} bereitet die Wende vor.", "Spannung: Ruhige Haltung trifft auf knappe Blickwechsel.", f"Wende: Die erwartete Ordnung kippt über {p} ins Gegenteil.", "Höhepunkt: Kurze Pause, dann sitzt die trockene Pointe.", f"Nachklang: Ruhiges Ausklingen auf {p} ({a_tag})."][:n]
            beats += [f"Übergang: {s} rückt {p} in {l} zurecht."] * max(0, n - len(beats))
            out = _pack(("Title", "Theme", "Conflict", "Props", "Setup", "Reversal", "Climax", "Dialogue", "Beats", "Ending"), {"title": t_map.get(arch, f"{s} und {p}"), "theme": f"Ein kleiner Bruch rund um {p} kippt die Rolle von {s}.", "conflict": f"In {l} hält {s} an {p} fest, bis ein beiläufiges Detail alles dreht.", "props": f"{p}, {a_tag}", "setup": f"Setze {p} früh in den Vordergrund und halte einen ruhigen Randhinweis bereit.", "reversal": "Gerade als die Szene geordnet wirkt, dreht ein trockener Blick die Erwartung um.", "climax": f"Nach einem kurzen Stillstand zeigt {s} ohne Pathos die eigentliche Pointe.", "lines": ("Passt der Ton so?", "Lass das ruhig noch kurz stehen.", "Schau mal an den Rand.", "Gut, genau diese Einstellung behalten."), "beats": beats, "ending": f"Ruhiges Bild auf {p}."})
        elif lang == "zh":
            sc = _ZH_SCENES.get(arch, _ZH_SCENES["tactile_object_subtext"])
            verb, mood, h = _extract_wish_nuances(wish_text, lang, p)
            fmt = lambda x: str(x).format(s=s, l=l, p=p)
            base_lines = list(sc["lines"])  # type: ignore[arg-type]
            wish_tag = anchors[0] if (anchors and anchors[0] not in (s, l, p)) else p
            rot = h % max(1, len(base_lines))
            varied_lines = [
                f"{wish_tag}，刚才你{verb}的时候我就看见了。",
                base_lines[(rot + 1) % len(base_lines)],
                f"这股{mood}劲儿，倒挺合{l}的。",
                base_lines[(rot + 3) % len(base_lines)],
            ]
            beats = [fmt(b) for b in sc["beats"]][:n]  # type: ignore[index]
            if beats:
                beats[0] = f"高能钩子：{s}在{l}{verb}{p}，{wish_tag}细节瞬间抢占视线。"
            beats += [f"衔接拍点：{s}握着{p}在{l}换了个站位，留出呼吸余白。"] * max(0, n - len(beats))
            title_zh = f"{wish_tag}·{fmt(sc['title'])}" if wish_tag != p else fmt(sc["title"])
            out = _pack(("标题", "主题", "冲突", "道具", "伏笔", "反转", "高潮", "台词", "节拍", "结局"), {"title": title_zh, "theme": fmt(sc["theme"]), "conflict": fmt(sc["conflict"]), "props": f"{p}, {a_tag}", "setup": fmt(sc["setups"]), "reversal": fmt(sc["reversal"]), "climax": fmt(sc["climax"]), "lines": tuple(varied_lines), "beats": beats, "ending": fmt(sc["ending"])})
        else:
            title_t, theme_t, conf_t, set_t, rev_t, cli_t, lines = _EN_SCENES.get(arch, _EN_SCENES["tactile_object_subtext"])
            verb, mood, h = _extract_wish_nuances(wish_text, lang, p)
            fmt = lambda x: x.format(s=s, l=l, p=p)
            wish_tag = anchors[0] if (anchors and anchors[0] not in (s, l, p)) else p
            rot = h % max(1, len(lines))
            varied_lines = [
                f"Wait—when you {verb} {p}, {wish_tag} gave it away.",
                lines[(rot + 1) % len(lines)],
                f"Not bad for a {mood} bluff at {l}.",
                lines[(rot + 3) % len(lines)],
            ]
            beats = [f"Cold open at {l}: {s} {verb} {p} in a kinetic hook revealing {wish_tag}.", f"Setup: {fmt(set_t)}", f"Pressure turn: {fmt(conf_t)}", f"Reversal: {fmt(rev_t)}", f"Single climax: {fmt(cli_t)}", f"Button beat: quiet follow-through resting on {p} ({a_tag})."][:n]
            beats += [f"Transition beat: {s} repositions {p} across {l} for breathing room."] * max(0, n - len(beats))
            title_en = f"{fmt(title_t)} ({wish_tag})" if wish_tag != p else fmt(title_t)
            out = _pack(("Title", "Theme", "Conflict", "Props", "Setup", "Reversal", "Climax", "Dialogue", "Beats", "Ending"), {"title": title_en, "theme": fmt(theme_t), "conflict": fmt(conf_t), "props": f"{p}, {a_tag}", "setup": fmt(set_t), "reversal": fmt(rev_t), "climax": fmt(cli_t), "lines": tuple(varied_lines), "beats": beats, "ending": f"Clean visual rest holding on {p}."})
        if reflection_notes and "wish_fidelity" in reflection_notes and anchors:
            out = out.replace("【主题】", f"【主题】围绕「{anchors[0]}」的")
        return out

    def rewrite_with_editorial_notes(
        self, draft_text: str, editorial_notes: str, *, wish_text: str = "",
        archetype: str = "", block_count: int = 4, block_durations_s: Sequence[float] = (), language: str = "zh",
    ) -> str:
        eff_wish = wish_text.strip() or parse_freeform_creative_draft(draft_text).get("title") or draft_text.strip()[:80]
        return self.draft_creative_treatment(eff_wish, archetype=archetype, block_count=block_count, block_durations_s=block_durations_s, language=language, reflection_notes=editorial_notes)
