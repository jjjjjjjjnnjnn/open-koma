# SPDX-License-Identifier: Apache-2.0
"""Non-template 3-stage Quality-Diversity creative brain compiling wishes into ShotGraphV3 (pure stdlib)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import random
import re
from typing import Any

from koma_h3.v3.brain.playable_linter import lint_playable_text, lint_shot_graph_playability
from koma_h3.v3.ir.capabilities import LICENSE_POLICIES, resolve_allowed_backends
from koma_h3.v3.ir.continuity_state import (
    ActionPhysicsSpec, VisualStateHandover, VoiceIdentitySpec,
    lint_keyframe_instant_prompt, lint_motion_process_prompt,
)
from koma_h3.v3.ir.shot_graph_v3 import (
    STYLE_PRESETS, CanonicalAssetLock, DependencyEdgeV3, DiegeticSignageSpec,
    ShotGraphV3, ShotNodeV3,
)

_TONES = ("wry_tender_irony", "cold_hushed_dread", "quiet_stubborn_warmth", "reverent_wonder_with_grief", "dry_absurdist_heat", "fierce_tender_defiance")
_PACINGS = ("slow_burn_held_then_snap", "staccato_interrupt_escalation", "tableau_pulse_then_burst", "inverted_static_to_chase", "double_hold_release_cascade", "syncopated_breath_then_climax")
_MEDIUMS = ("vector_emblem_vs_hand_painted_ink", "flat_cel_title_glyph_vs_gouache_texture", "woodblock_motif_vs_matte_cel_face", "kinetic_graphic_card_vs_ink_closeup", "symbolic_print_cutaway_vs_painted_skin", "geometric_vector_frame_vs_woodblock_texture")
_TWISTS = ("reversed_observer_out_of_frame", "scale_reveal_second_reader", "evidence_reframed_as_mirror", "offscreen_sound_reassigns_cause", "double_exposure_temporal_overlap", "prop_returns_changed_in_other_hand")
_TWIST_ZH = ("真正按下机关的人一直站在画外", "物件上的第二道刻痕指向更早的来访者", "原本被当作证据的痕迹其实由{c}自己留下", "声音先到一步，说明来者早已在暗处", "同一件器物在两个人手里露出不同的磨损面", "被追查的人始终在替另一个人保管秘密")
_TWIST_EN = ("the hand that moved it has been standing just out of frame", "a second mark on the object points to an earlier visitor", "the trace read as evidence was left by the {c} alone", "the sound arrives early, placing someone already in the dark", "the same object shows a different worn face in two pairs of hands", "the one being questioned has been holding another person's secret")
_ZH_PROP = "日晷 指针 古钟 怀表 铜铃 铃铛 提灯 油灯 灯笼 铜镜 镜子 钥匙 铜锁 书信 地图 图纸 海图 药瓶 瓷瓶 茶壶 瓷碗 短刀 长剑 笛子 古琴 战鼓 木盒 铁箱 木匣 铜环 玉盘 齿轮 舵轮 铁锚 缆绳 声呐 继电器 阀门 水泵 线圈 电池 石碑 玉佩 印章 卷轴 卷宗 档案 毛笔 油纸伞 木杖 旗帜 弓箭 长枪 铜炉 香炉 铜鼎 银针 绣线 布袋 草鞋 铜扣 铁钉 铁锤 扳手 锯子 钻头 焊枪 琴弦 灯丝 齿轮组 罗盘 沙漏 铜钱 号角 铁链 门闩 玉尺 铜针 铜盘 铁盒 木牌 竹简 帛书 陶罐 木桶 铁钩 绳索 铁环 铜壶 银铃 玉簪 风筝 纸鸢 气球 风向标 气压计 温度计 南瓜 面粉 面团 面包 烤炉 烤盘 种子 水壶 铁锹 篱笆 木船 渔网 船桨 望远镜 玻璃瓶 火把 煤油灯 电报机 磁带 胶片 相机 画笔 颜料 陶碗 铜盆 木勺 钟摆 风铃 邮包 铜锁扣 竹篮 麻袋 铁镐 地质锤 采样瓶 潜水面罩 氧气瓶 潜水刀 示波器 焊条 保险丝 电闸 配电箱".split()
_ZH_PLACE = "古天文台 天文台 观星台 观象台 气象台 钟楼 信号塔 灯塔 码头 港口 车站 驿站 客栈 茶馆 酒馆 书院 藏书楼 地窖 地宫 密室 长廊 石桥 拱桥 山谷 森林 集市 广场 庭院 阁楼 船舱 甲板 机舱 工坊 作坊 铁匠铺 药铺 画室 琴房 祭坛 神殿 庙宇 城墙 城门 街巷 巷口 海底 深海 海面 湖岸 河滩 雪原 荒漠 矿洞 洞穴 墓室 塔顶 塔底 屋顶 檐下 石阶 回廊 大厅 走廊 舱室 控制室 机房 实验室 气象站 观景台 火山口 火山 山顶 山腰 山脚 悬崖 海滩 面馆 饭馆 面包店 厨房 烤房 菜园 果园 农场 牧场 谷仓 磨坊 水车 风车 渡口 栈桥 天文馆 博物馆 画廊 剧院 戏台 船坞 船厂 温室 花房 鼓楼 牌楼 石巷 老街 早市 夜市".split()
_ZH_ROLE = "守夜人 观测员 记录员 潜水员 修理工 机械师 工程师 侦探 警探 船长 船员 水手 医生 护士 工匠 铁匠 画师 琴师 剑客 侠客 僧侣 修士 孩童 少女 少年 老人 妇人 男子 女子 旅人 信使 邮差 司机 厨师 店主 学徒 哨兵 士兵 将军 国王 女王 公主 王子 旅者 行者 匠人 主角 飞行员 收发员 接线员 守塔人 钟表匠 锁匠 摆渡人 采珠人 打更人 气象员 园丁 花匠 面包师 糕点师 渔夫 猎人 牧人 农夫 商贩 掌柜 船夫 舵手 焊工 电工 测绘员 绘图员 抄写员 巡夜人 更夫 车夫 邮递员 送货员 乐师 鼓手 驯兽师 采药人 看守".split()
_ZH_MODS, _ZH_STOP = set("古旧新老小大破残铜铁木石金银玉纸布深蓝暗红白黑"), set("的了在是被把和与及于向从对为个名位座条根块张片只枚一这那其并又也很不没要将能可中里上下前后时着得地之而或就才")
_CJK_RE, _ROLE_SUFFIX_RE = re.compile(r"[\u4e00-\u9fff]"), re.compile(r"[\u4e00-\u9fff]{1,2}(?:人|员|者|师|手|客|侠|匠)")
_EN_PROP_WORDS = "astrolabe sundial clock bell lantern lamp mirror key lock book letter map bottle cup sword blade ring compass lens valve relay sonar gear coil antenna beacon cable chain seal drum flute mask crown coin medallion tablet scroll chart telescope sextant barometer pendulum pulley lever hammer wrench saw drill torch scale gauge meter probe sensor battery wire fuse switch dial needle plate disc kite balloon vane thermometer bread loaf dough oven tray seed spade bucket net oar paddle rope anchor chisel mallet trowel ladder crate basket barrel pot pan knife spoon fork bowl plate cloth coat hat boot glove magnet pump piston turbine rotor diode resistor capacitor transistor circuit board radar transmitter receiver radio recorder tape film camera brush canvas easel anvil bellows kiln".split()
_EN_PLACE_WORDS = "observatory signal tower lighthouse station harbor dock pier bridge plaza alley market chamber vault lab workshop cabin deck engine room hall corridor cellar attic temple shrine archive library gallery studio kitchen garden orchard valley forest canyon island reef seabed ocean shore river bank cliff mine cave roof stairs courtyard bakery pantry volcano crater summit ridge beach quay wharf boathouse greenhouse barn mill windmill farm ranch meadow pasture bazaar square lane street weather planetarium museum theater stage arena forge smithy pottery dockyard shipyard belfry".split()
_EN_ROLE_RE = re.compile(r"\b(?:" + "|".join(sorted("night watchman|watchman|watchkeeper|keeper|detective|diver|mechanic|engineer|astronomer|captain|pilot|sailor|cook|chef|thief|monk|smith|guard|sentinel|apprentice|courier|archivist|scientist|repairman|operator|technician|clockmaker|locksmith|fisher|fisherman|girl|boy|woman|man|stranger|child|baker|gardener|farmer|shepherd|hunter|boatman|ferryman|welder|electrician|surveyor|cartographer|clerk|inspector|constable|sheriff|ranger|postman|messenger|driver|musician|drummer|astronaut|biologist|geologist|botanist".split("|"), key=len, reverse=True)) + r")\b", re.IGNORECASE)
def _en_word_re(words: Sequence[str]) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(re.escape(w) for w in sorted(set(words), key=len, reverse=True)) + r")\b", re.IGNORECASE)
_EN_PROP_RE, _EN_PLACE_RE = _en_word_re(_EN_PROP_WORDS), _en_word_re(_EN_PLACE_WORDS)
_GENRES = (("mystery", ("悬案", "谜案", "侦探", "查明", "真相", "线索", "失窃", "失踪", "mystery", "detective", "clue", "truth")), ("scifi", ("信号", "机械", "声呐", "继电器", "故障", "修复", "修补", "未来", "星舰", "机器人", "signal", "repair", "machine", "sonar", "relay", "fault", "sci-fi")), ("adventure", ("冒险", "远航", "探索", "海底", "深海", "adventure", "voyage", "explore", "underwater")), ("fantasy", ("魔法", "龙", "仙", "巫", "dragon", "magic", "spell")), ("horror", ("恐怖", "鬼", "尸", "魂", "尖叫", "haunted", "ghost", "horror")), ("romance", ("告白", "恋爱", "婚礼", "romance", "wedding")), ("comedy", ("喜剧", "搞笑", "尴尬", "误会", "comedy", "funny", "awkward")))
_PARTS_ZH, _PARTS_EN = ("底座", "边角", "刻痕", "触点", "外壳"), ("base", "rim", "scratch", "latch", "casing")

_HOOKS_ZH = ("{c}蹲在{st}的阴影里，指节压住{p}的边沿，呼吸停住，一粒灰顺着下巴落在地面。", "{c}半跪在{st}的灯下，掌心扣着{p}，目光越过灯焰停向画外，嘴唇抿成一条线。", "{c}背靠{st}的石柱，拇指抵住{p}的刻痕，肩膀微微前倾，灯光只照到半张脸。")
_HOOKS_EN = ("The {c} crouches in the shadow of the {st}, knuckles pressed white on the rim of the {p}, breath held as one grain of dust drops past the jaw.", "The {c} kneels under the lamp at the {st}, palm clamped over the {p}, eyes fixed past the flame, lips pressed into a thin line.", "The {c} leans back against a stone pillar at the {st}, thumb braced on the groove of the {p}, shoulders drawn forward, lamp glow cutting across half the face.")
_BEATS_ZH = (
    ("{c}把{p}按在{st}的石面上，指尖沿着刻痕来回轻推，呼吸放浅。", "远处传来一声金属回响，{c}的手停在半空，{p}的边缘轻轻颤动，灰尘簌簌落下。", "{c}掀开{p}的底座，露出反扣的另一枚刻度，暖光扫过手背，嘴角绷紧。"),
    ("{c}用袖口擦过{p}表面，指节忽然收紧，把{p}往灯下推了半寸。", "灯焰猛地一晃，{c}的肩膀僵住，{p}在掌心轻轻震颤，一粒灰落进领口。", "{c}翻开{p}背面的暗扣，露出第二道刻痕，呼吸卡住半拍，眼神钉在刻痕上。"),
    ("{c}把{p}贴在耳边轻轻一敲，听见空响后眉头压低，指尖停在边缘。", "门外传来两下脚步，{c}立刻用手掌盖住{p}，身体前倾，灯光从肩后扫过。", "{c}用指甲挑开{p}的夹层，抽出一片反卷的薄片，手背青筋绷起，呼吸变沉。"),
)
_BEATS_EN = (
    ("The {c} presses the {p} flat on the {st} ledge and drags one fingertip along its groove while breath shortens.", "A metal echo rolls in from offscreen; the {c}'s hand freezes mid-reach as the {p} trembles and dust sifts from the stone.", "The {c} lifts the {p} base to expose a reversed twin mark while warm lamp glow cuts across the knuckles."),
    ("The {c} wipes a cuff across the {p} surface, knuckles tightening as the wrist slides the {p} half a span toward the lamp.", "The lamp flame dips hard; the {c}'s shoulder locks as the {p} shivers in the palm and one grain of dust drops past the collar.", "The {c} flips a hidden catch on the back of the {p}, revealing a second groove while breath stalls and eyes pin to the mark."),
    ("The {c} taps the {p} once with one knuckle, listening to the hollow ring, then presses two fingers flat along its rim.", "Two footsteps sound beyond the doorway; the {c} palms the {p} flat, leans forward, and lets the lamp sweep across one shoulder.", "The {c} pries a seam on the {p} with one nail and draws out a curled shaving as the tendons on the hand stand out."),
)
_DLG_ZH = (("别碰{p}的刻痕。昨晚它偏了一格。", "把手举到灯下——{st}不会替任何人圆谎。"), ("{p}的边角是凉的。你刚才动过它。", "先别解释，把掌心摊在灯下让我看。"), ("听这声空响，{p}里面少了一层。", "把暗扣合回去之前，先告诉我谁碰过它。"))
_DLG_EN = (("Keep your thumb off the groove in the {p}. It sat one notch off last night.", "Hold your hand under the lamp. The {st} keeps honest marks."), ("The rim of the {p} runs cold. You moved it just now.", "Skip the excuse and turn your palm up under the lamp."), ("Listen to that hollow ring. The {p} is missing a layer inside.", "Before you close that latch, tell me who handled it."))
_PREMISE_ZH, _PREMISE_EN = "在{s}，{c}守着{p}过完最后一班；{tw}，灯灭之前必须让{p}归位。", "In the {s}, the {c} keeps watch over the {p} through one last shift; {tw}, and the {p} must be set right before the lamp dies."
_HANDOVER_ZH = ("主体停在画面左侧，{p}压在前景下三分之一", "重心落在后脚，肩膀保持微微内收", "目光落向{p}边缘", "{p}横放在石台上，边缘沾着细灰", "浮尘在灯束里缓慢飘散")
_HANDOVER_EN = ("subject held frame left with the {p} anchored in the lower foreground", "weight resting on the back foot with shoulders slightly drawn in", "eyes held on the {p} rim", "{p} resting flat on the ledge with fine dust along its rim", "fine dust drifting through the lamp beam")
_PHYSICS_ZH = {"windup": "肩膀向{p}一侧收拢，手腕下沉", "contact_point": "指尖扣住{p}边缘并向下压实", "environment_consequence": "{p}轻颤，灰尘从石台边缘簌簌落下", "recovery_balance": "重心缓缓落回脚跟，空着的手扶住台面"}
_PHYSICS_EN = {"windup": "shoulders coil toward the {p} as the wrist sinks", "contact_point": "fingertips hook the {p} rim and press it flat", "environment_consequence": "the {p} shivers and dust sifts off the ledge", "recovery_balance": "weight settles back onto both heels while the free hand braces on the stone"}
_LISTENER_ZH, _LISTENER_EN = "听者嘴唇保持闭合，只让一次轻眨和一次浅呼吸落在侧脸上，指尖在袖口内收紧。", "listener keeps lips closed and lets a single slow blink and one shallow breath cross the profile while fingertips tighten inside the cuff."
_ONGOING_ZH = ("", "", "", "袖口布料还留着指节收紧后的细褶。", "掌心离开石台后，指尖还留着一下轻颤。")
_ONGOING_EN = ("", "", "", "A fine crease remains in the cuff after the fingers tighten.", "A faint tremor stays in the fingertips after the palm lifts from the ledge.")
_AMBIENT_ZH = ("纸纹背景的细微沙沙声", "远处低沉回响与灯芯细响", "灯芯细响压在近处，远处风声低沉", "灯芯细响与远处低沉的风声", "远处风声压低，灯芯轻响")
_AMBIENT_EN = ("soft paper-grain rustle", "low distant metal echo with soft lamp wick hiss", "soft lamp wick hiss with muted wind beyond the wall", "soft lamp wick hiss and low distant wind", "soft lamp wick hiss with low distant wind")
_SHOT_TEXT = {
    "zh": (
        ("{topic}主题的极简片头图形：{p}的线描轮廓压在画面中央，一道细亮线停在轮廓边沿。", "深色纸纹背景上，{p}的线描轮廓与一道细亮线并置，片名《{title}》悬在上方。", "一道细亮线沿{p}的轮廓缓缓描亮，标题字块从纸纹里浮起并稳稳停住。", "用零显存的矢量片头先立起{p}的轮廓，让观众在第一秒记住核心器物的形状。", "片头图形居中，{p}线描轮廓占据画面中央，标题压在画面上三分之一。", "深色纸纹底上以暖色细亮线勾边"),
        ("{beat}", "低角度近景，{c}的指节压住{p}边缘，灰尘悬在石缝上方，灯光从低位擦过手背。", "肩膀先向内收拢，指尖抵住{p}的边沿发力，{p}轻轻一颤，灰尘从台面簌簌落下，重心缓缓回落到脚跟。", "动作钩子镜把蓄力、接触、灰尘反馈和重心回收压在同一个镜头里，让力气看得见。", "{c}位于画面左侧，{p}压在画面下三分之一，手肘朝画面右下方发力。", "低位暖灯从画面右侧擦过指节与{p}边缘"),
        ("{c}半侧身立在{st}的灯下，一只手按住{p}边缘，目光越过镜头落向画外。", "中近景，{c}停在灯下，掌心压着{p}，眼神偏向画外，嘴角抿紧，灯焰在瞳孔里停成一粒亮点。", "{c}缓缓抬起下巴，拇指在{p}边缘轻轻一抹，呼吸滞后半拍，灯影顺着手背滑到袖口。", "对白英雄镜把{p}压在掌心，灯焰只照半张脸，让台词从停顿里挤出来。", "{c}半侧身位于画面右侧，{p}贴在画面下三分之一，目光落向画面左前方。", "暖色壁灯余光从画面左侧照亮半张脸与{p}边缘"),
        ("特写，{c}的侧脸停在画框左侧，嘴唇闭紧，目光落向{p}，一次缓慢眨眼后眉毛轻轻压低。", "安静的特写，{c}侧脸位于画面左侧，双唇合拢，目光停在{p}上，睫毛投下细影，背景墙面平整洁净。", "{c}的眼珠先向{p}滑去，随后一次轻眨，胸口缓慢起伏，指尖在袖口里微微收紧。", "静默反应镜用一次眨眼和一次浅呼吸把{p}的重量压在侧脸上，嘴部保持闭合。", "{c}侧脸位于画面左侧三分之一，{p}在画面右下角前景虚化处。", "柔和侧光从画面右侧贴近脸颊，背景墙面保持平整洁净"),
        ("{c}把{p}转向灯下，另一只手摊开在石台上，目光从{p}边缘抬起来直视前方，嘴角绷成一条线。", "中近景，{c}一手托住{p}，另一只手掌心朝上摊在石台，眼神直直望向前方，下唇收紧，背景只留一盏暖灯。", "{c}把{p}移到灯下后指尖缓缓松开，掌心在石台上轻轻一拍，呼气从齿缝漏出，灯焰随之一晃。", "收束镜把{p}顶到光里，答案落在摊开的掌心而不是台词里。", "{c}位于画面中央偏右，{p}托在胸前，摊开的手掌位于画面左下方。", "单一暖灯从画面上方偏右照向{p}与掌心"),
    ),
    "en": (
        ("Minimal {topic} title-card graphic on dark paper grain: a line-drawn {p} outline rests at frame center as a thin accent line stops along its rim.", "On dark paper grain, a line-drawn {p} emblem sits beside one thin accent stroke with the title banner held above.", "A thin accent line traces the {p} outline and settles, while the title block rises from the paper grain and locks in place.", "The zero-VRAM vector title card plants the {p} silhouette first so the audience learns its shape in the opening second.", "Centered title graphic with the {p} line emblem at frame center and the title held in the upper third.", "Warm accent line glow over dark grained paper."),
        ("{beat}", "Low-angle close shot, the {c}'s knuckles pressed against the {p} rim, dust suspended above the seam, low lamp grazing the back of the hand.", "Shoulders coil inward first, fingertips brace against the {p} rim, the {p} shivers once, dust sifts off the ledge, and weight eases back onto both heels.", "The action hook packs windup, contact, dust consequence and balance recovery into one readable physical chain.", "The {c} held frame left with the {p} in the lower third, elbow driving toward frame right.", "Low warm lamp grazing the knuckles and the {p} rim from frame right."),
        ("The {c} stands half-turned under the lamp at the {st}, one palm pressed on the {p} edge, eyes fixed just past the lens.", "Medium close-up, the {c} held still under the lamp, palm flat on the {p}, gaze cut to offscreen left, lips pressed thin, lamp flame pinned as one bright point in each eye.", "The {c} lifts the chin a fraction, thumb brushing once along the {p} rim, breath lagging half a beat as lamplight slides from knuckles to cuff.", "The dialogue hero shot pins the {p} under one palm and lights half the face, letting the line drop out of a held pause.", "The {c} half-turned frame right with the {p} in the lower third, eyes aimed offscreen left.", "Warm practical side light grazing the face and the edge of {p}"),
        ("Close-up, the {c}'s profile held at frame left, lips sealed, eyes resting on the {p}, brows lowering a fraction after one slow blink.", "Still close-up, the {c}'s profile anchored frame left, lips closed, eyes settled on the {p}, lashes casting fine shadows against a clean flat wall.", "The {c}'s eyes slide first toward the {p}, then one small blink lands, chest rising in a slow breath while fingertips tighten inside the cuff.", "A silent reaction shot lets one blink and one shallow breath carry the weight of the {p} across the profile while lips stay sealed.", "The {c}'s profile anchored in the left third with the {p} soft in the lower-right foreground.", "Soft side light close to the cheek from frame right against a clean flat wall."),
        ("The {c} angles the {p} under the lamp, other palm open on the ledge, eyes lifting from the rim straight ahead, mouth set in a hard line.", "Medium close-up, the {c} cradles the {p} in one hand, other palm turned up on the ledge, eyes locked straight ahead, lower lip drawn tight against a single warm lamp.", "The {c} slides the {p} into the lamplight and lets the fingers open, one soft palm tap on the ledge as an exhale slips through the teeth and the lamp flame dips.", "The closing shot pushes the {p} into the light and lets the open palm carry the turn instead of the line.", "The {c} center-right with the {p} held at chest height and the open palm in the lower-left foreground.", "A single warm lamp lighting the {p} and the open palm from upper right."),
    ),
}
_WEIGHTS = {"playability": 0.28, "hook_concreteness": 0.20, "emotion_polarity_flip": 0.14, "escalation_clarity": 0.16, "medium_contrast": 0.12, "zero_template": 0.10}
_TWIST_MARKERS = ("out of frame", "second", "mirror", "sound", "overlap", "other hand", "second groove", "twin", "画外", "第二", "自己", "先到", "不同", "另一")
_MEDIUM_MARKERS = ("code", "symbolic", "title", "graphic", "emblem", "vector", "raster", "ink", "paint", "cel", "woodblock", "texture", "face", "closeup", "glyph", "print")
def _nonempty(v: Any, name: str) -> str:
    s = str(v or "").strip()
    if not s: raise ValueError(f"{name} must be non-empty")
    return s
def _sha_text(text: str) -> str: return hashlib.sha256(text.encode("utf-8")).hexdigest()

def _uniq(items: Sequence[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        if item and item not in out: out.append(item)
    return out
@dataclass(frozen=True)
class CreativeProposal:
    """One divergent film proposal scored along orthogonal tone, pacing, medium and twist axes."""

    proposal_id: str
    title: str
    premise: str
    style_preset_id: str
    tone_axis: str
    pacing_axis: str
    medium_contrast_axis: str
    twist_axis: str
    callback_prop_label: str
    hook_visual: str
    escalation_beats: tuple[str, ...]
    dialogue_beats: tuple[dict[str, str], ...]
    qd_scores: dict[str, float]
    composite_score: float

    def __post_init__(self) -> None:
        for name in ("proposal_id", "title", "premise", "style_preset_id", "tone_axis", "pacing_axis", "medium_contrast_axis", "twist_axis", "callback_prop_label", "hook_visual"):
            object.__setattr__(self, name, _nonempty(getattr(self, name), f"CreativeProposal.{name}"))
        if self.style_preset_id not in STYLE_PRESETS: raise ValueError(f"Unknown style_preset_id {self.style_preset_id!r}; expected one of {tuple(STYLE_PRESETS)}")
        beats = tuple(str(b or "").strip() for b in self.escalation_beats)
        if len(beats) != 3 or any(not b for b in beats): raise ValueError("CreativeProposal.escalation_beats must contain exactly 3 non-empty beats.")
        if any(not isinstance(d, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in d.items()) for d in self.dialogue_beats):
            raise ValueError("CreativeProposal.dialogue_beats must be a tuple of dict[str, str].")
        scores: dict[str, float] = {}
        for k, v in dict(self.qd_scores).items():
            if not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)): raise ValueError(f"CreativeProposal.qd_scores[{k!r}] must be a finite float.")
            scores[k] = float(v)
        if isinstance(self.composite_score, bool) or not isinstance(self.composite_score, (int, float)) or not math.isfinite(float(self.composite_score)): raise ValueError("CreativeProposal.composite_score must be a finite float.")
        object.__setattr__(self, "escalation_beats", beats); object.__setattr__(self, "dialogue_beats", tuple(dict(d) for d in self.dialogue_beats))
        object.__setattr__(self, "qd_scores", scores); object.__setattr__(self, "composite_score", float(self.composite_score))

    def to_dict(self) -> dict[str, Any]:
        return {"proposal_id": self.proposal_id, "title": self.title, "premise": self.premise, "style_preset_id": self.style_preset_id, "tone_axis": self.tone_axis, "pacing_axis": self.pacing_axis, "medium_contrast_axis": self.medium_contrast_axis, "twist_axis": self.twist_axis, "callback_prop_label": self.callback_prop_label, "hook_visual": self.hook_visual, "escalation_beats": list(self.escalation_beats), "dialogue_beats": [dict(d) for d in self.dialogue_beats], "qd_scores": {str(k): float(v) for k, v in self.qd_scores.items()}, "composite_score": float(self.composite_score)}
@dataclass(frozen=True)
class QDBrainResult:
    """Complete three-stage QD brain outcome with compiled ShotGraphV3 and playability audit."""

    wish_raw: str
    winner: CreativeProposal
    elites: tuple[CreativeProposal, ...]
    rejected_proposals: tuple[CreativeProposal, ...]
    graph: ShotGraphV3
    playability_report: dict[str, Any]
    writer_mode: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "wish_raw", _nonempty(self.wish_raw, "QDBrainResult.wish_raw"))
        if not isinstance(self.winner, CreativeProposal): raise ValueError("QDBrainResult.winner must be a CreativeProposal")
        if not isinstance(self.graph, ShotGraphV3): raise ValueError("QDBrainResult.graph must be a ShotGraphV3")
        object.__setattr__(self, "elites", tuple(self.elites)); object.__setattr__(self, "rejected_proposals", tuple(self.rejected_proposals))
        object.__setattr__(self, "playability_report", json.loads(json.dumps(dict(self.playability_report), ensure_ascii=False, allow_nan=False)))
        mode = str(self.writer_mode or "").strip()
        if mode not in ("offline_qd", "llm_assisted"): raise ValueError(f"Unknown writer_mode {self.writer_mode!r}; expected 'offline_qd' or 'llm_assisted'")
        object.__setattr__(self, "writer_mode", mode)

    def to_dict(self) -> dict[str, Any]:
        payload = {"wish_raw": self.wish_raw, "winner": self.winner.to_dict(), "elites": [p.to_dict() for p in self.elites], "rejected_proposals": [p.to_dict() for p in self.rejected_proposals], "graph": self.graph.to_dict(), "playability_report": dict(self.playability_report), "writer_mode": self.writer_mode}
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload
def _raw_hits(text: str, vocab: Sequence[str]) -> list[tuple[int, int, str]]:
    hits: set[tuple[int, int, str]] = set()
    for w in set(vocab):
        i = text.find(w)
        while i >= 0:
            hits.add((i, i + len(w), w)); i = text.find(w, i + 1)
    return sorted(hits, key=lambda x: (x[0], -x[1]))
def _raw_hits_re(text: str, pat: re.Pattern[str]) -> list[tuple[int, int, str]]:
    return sorted(((m.start(), m.end(), m.group(0)) for m in pat.finditer(text)), key=lambda x: (x[0], -x[1]))
def _merge_hits(wish: str, hits: list[tuple[int, int, str]], *, zh: bool) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int]] = []
    for s, e, _ in hits:
        merged = bool(spans) and ((zh and s <= spans[-1][1]) or (not zh and s >= spans[-1][1] and bool(re.fullmatch(r"[\s-]*", wish[spans[-1][1]:s]))))
        if merged: spans[-1] = (spans[-1][0], max(spans[-1][1], e))
        else: spans.append((s, e))
    out: list[tuple[int, int, str]] = []
    for s, e in spans:
        s = s - 1 if zh and s > 0 and wish[s - 1] in _ZH_MODS else s
        out.append((s, e, wish[s:e]))
    return out
def _fallback_props(wish: str, exclude: Sequence[str]) -> list[str]:
    chunks = [c for c in re.findall(r"[\u4e00-\u9fff]{2,4}|[A-Za-z]{4,}", wish) if c not in exclude and not any(ch in _ZH_STOP for ch in c) and lint_playable_text(c).passed]
    fallback = "信物" if _CJK_RE.search(wish) else "keepsake"
    return sorted(_uniq(chunks), key=len, reverse=True)[:4] or [fallback]
def _extract_entities(wish: str) -> dict[str, Any]:
    """Dynamically extract language, genre topic, character alias, setting and concrete props from the wish."""
    zh = len(_CJK_RE.findall(wish)) >= 2
    low = wish.lower(); hay = wish if zh else low
    matched = sorted((hay.find(k), k) for _, kws in _GENRES for k in kws if k in hay)
    genres = tuple(tag for tag, kws in _GENRES if any(k in hay for k in kws)) or ("drama",)
    topic = matched[0][1] if matched else ("主题" if zh else "motif")
    if zh:
        ph, qh = _raw_hits(wish, _ZH_PROP), _raw_hits(wish, _ZH_PLACE)
        props = _uniq([x[2] for x in _merge_hits(wish, ph, zh=True)] + [wish[s:e] for s, e, _ in sorted(ph, key=lambda x: (-(x[1] - x[0]), x[0]))])
        qc = _merge_hits(wish, qh, zh=True); setting = "·".join(_uniq([x[2] for x in qc]))
        role = next((w for w in sorted(_ZH_ROLE, key=len, reverse=True) if w in wish), "")
        m = None if role else _ROLE_SUFFIX_RE.search(wish)
        lang, role, places = "zh", (role or (m.group(0) if m else "") or "主角"), _uniq([x[2] for x in qc])
    else:
        ph, qh = _raw_hits_re(wish, _EN_PROP_RE), _raw_hits_re(wish, _EN_PLACE_RE)
        props = _uniq([x[2] for x in _merge_hits(wish, ph, zh=False)] + [x[2] for x in sorted(ph, key=lambda x: (-(x[1] - x[0]), x[0]))])
        qc = _merge_hits(wish, qh, zh=False); setting = " / ".join(_uniq([x[2] for x in qc]))
        m = _EN_ROLE_RE.search(wish); lang, role, places = "en", (m.group(0) if m else "lead figure"), _uniq([x[2] for x in qc])
    props = props or places or _fallback_props(wish, [role, setting])
    return {"lang": lang, "char": role, "setting": setting or ("旧屋" if lang == "zh" else "old room"), "props": props, "core_prop": props[0], "genres": genres, "topic": topic}
def _prop_labels(entities: dict[str, Any], count: int) -> list[str]:
    pool = _uniq(entities["props"]); zh = entities["lang"] == "zh"
    core, parts, join = pool[0], (_PARTS_ZH if zh else _PARTS_EN), ("" if zh else " ")
    labels: list[str] = []
    for i in range(count):
        label, k = (pool[i] if i < len(pool) else ""), 0
        while not label or label in labels: label, k = f"{core}{join}{parts[(i + k) % len(parts)]}", k + 1
        labels.append(label)
    return labels
def _clamp01(x: float) -> float: return round(max(0.0, min(1.0, float(x))), 4)

def _score_payload(p: dict[str, Any]) -> tuple[dict[str, float], float]:
    beats, hook = [str(b) for b in p.get("escalation_beats", ())], str(p.get("hook_visual") or "")
    reps = [lint_playable_text(s) for s in (hook, str(p.get("premise") or ""), *beats)]
    play = _clamp01((sum(r.actionability_score for r in reps) / max(1, len(reps))) * (1.0 if all(r.passed for r in reps) else 0.25))
    prop = str(p.get("callback_prop_label") or "")
    hooking = _clamp01(0.30 + (0.30 if reps[0].has_concrete_visual_verb else 0.0) + (0.20 if prop and prop in hook else 0.0) + (0.20 if len(hook) >= 24 else 0.0))
    blob = " ".join([str(p.get("twist_axis") or ""), *beats, hook]).lower()
    flip = _clamp01(0.35 + 0.18 * min(3, sum(1 for m in _TWIST_MARKERS if m.lower() in blob)) + (0.10 if str(p.get("pacing_axis") or "") else 0.0))
    beat_reps = [lint_playable_text(b) for b in beats]
    esc = _clamp01((0.25 if len(beats) == 3 else 0.0) + 0.25 * (len(set(beats)) / 3.0) + 0.5 * (sum(r.has_concrete_visual_verb for r in beat_reps) / max(1, len(beat_reps))))
    med = _clamp01(0.35 + 0.09 * min(5, sum(1 for m in _MEDIUM_MARKERS if m in str(p.get("medium_contrast_axis") or "").lower())) + (0.15 if p.get("style_preset_id") in STYLE_PRESETS else 0.0))
    viol = sum(len(r.violations) for r in reps) + sum(len(lint_playable_text(str(d.get("text") or "")).violations) for d in p.get("dialogue_beats", ()) if isinstance(d, dict))
    scores = {"playability": play, "hook_concreteness": hooking, "emotion_polarity_flip": flip, "escalation_clarity": esc, "medium_contrast": med, "zero_template": _clamp01(1.0 if viol == 0 else max(0.0, 1.0 - 0.3 * viol))}
    return scores, _clamp01(sum(scores[k] * _WEIGHTS[k] for k in _WEIGHTS))
def _compose_proposal(e: dict[str, Any], idx: int, style_id: str, tone: str, pacing: str, medium: str, twist: str, prop: str, seed: int) -> CreativeProposal:
    zh, c, st, ti = e["lang"] == "zh", e["char"], e["setting"], _TWISTS.index(twist)
    tw_ph = (_TWIST_ZH if zh else _TWIST_EN)[ti].format(c=e["char"])
    def fill(t: str) -> str: return t.format(c=c, p=prop, st=st, s=st, tw=tw_ph, topic=e["topic"], title="")
    hook = fill((_HOOKS_ZH if zh else _HOOKS_EN)[(idx + ti) % 3])
    beats = tuple(fill(b) for b in (_BEATS_ZH if zh else _BEATS_EN)[(idx + ti) % 3])
    dialog = tuple({"speaker": c, "text": fill(t), "emotion_tag": tone} for t in (_DLG_ZH if zh else _DLG_EN)[idx % 3])
    title = f"{st}·{prop}" if zh else (f"{st} · {prop}" if st != "old room" else f"{c} · {prop}")
    payload = {"proposal_id": f"qd_{seed}_{idx}_{tone.split('_')[0]}_{style_id}", "title": title, "premise": fill(_PREMISE_ZH if zh else _PREMISE_EN), "style_preset_id": style_id, "tone_axis": tone, "pacing_axis": pacing, "medium_contrast_axis": medium, "twist_axis": twist, "callback_prop_label": prop, "hook_visual": hook, "escalation_beats": beats, "dialogue_beats": dialog}
    scores, comp = _score_payload(payload)
    return CreativeProposal(**payload, qd_scores=scores, composite_score=comp)
def _llm_prompt(wish: str, style_override: str, count: int) -> str:
    return (f"Clean-room film idea task. Return strict RFC-8259 JSON only with key 'proposals' holding {count} distinct proposals for this wish: {wish}\n"
            f"Allowed style_preset_id values: {', '.join(STYLE_PRESETS)}. Style override: {style_override}. Each proposal needs keys: proposal_id, title, premise, style_preset_id, tone_axis, pacing_axis, medium_contrast_axis, twist_axis, callback_prop_label, hook_visual, escalation_beats, dialogue_beats, qd_scores. hook_visual is one static photographable picture; escalation_beats has exactly 3 filmable physical beats; dialogue_beats is a list of {{speaker,text,emotion_tag}}; no inner feelings, no camera-move wording, no template props.")
def _llm_item(item: Any, e: dict[str, Any], style_override: str, seed: int, idx: int) -> CreativeProposal | None:
    if not isinstance(item, dict): return None
    style = style_override if style_override != "auto" else str(item.get("style_preset_id") or "").strip()
    title, premise, hook = str(item.get("title") or "").strip(), str(item.get("premise") or "").strip(), str(item.get("hook_visual") or "").strip()
    raw_beats = item.get("escalation_beats")
    if style not in STYLE_PRESETS or not (title and premise and hook) or not isinstance(raw_beats, (list, tuple)) or len(raw_beats) != 3: return None
    beats = tuple(str(b or "").strip() for b in raw_beats)
    if any(not b for b in beats) or not all(lint_playable_text(t).passed for t in (title, premise, hook, *beats)): return None
    if any(not lint_playable_text(v).has_concrete_visual_verb or lint_keyframe_instant_prompt(v) or lint_motion_process_prompt(v) for v in (hook, *beats)): return None
    dialog: list[dict[str, str]] = []
    raw_d = item.get("dialogue_beats")
    for d in (raw_d if isinstance(raw_d, (list, tuple)) else ()):
        if isinstance(d, dict) and d and all(isinstance(k, str) and isinstance(v, str) and lint_playable_text(v).passed for k, v in d.items()):
            dialog.append({str(k): str(v) for k, v in d.items()})
        elif isinstance(d, str) and d.strip() and lint_playable_text(d).passed:
            dialog.append({"speaker": e["char"], "text": d.strip(), "emotion_tag": "natural"})
    prop = str(item.get("callback_prop_label") or e["core_prop"]).strip() or e["core_prop"]
    if not lint_playable_text(prop).passed: return None
    if not dialog: dialog = [{"speaker": e["char"], "text": t.format(c=e["char"], p=prop, st=e["setting"], s=e["setting"]), "emotion_tag": "natural"} for t in (_DLG_ZH if e["lang"] == "zh" else _DLG_EN)[0]]
    axes = [str(item.get(k) or "llm_freeform").strip() or "llm_freeform" for k in ("tone_axis", "pacing_axis", "medium_contrast_axis", "twist_axis")]
    payload = {"proposal_id": str(item.get("proposal_id") or f"llm_{seed}_{idx}_{style}").strip() or f"llm_{seed}_{idx}", "title": title, "premise": premise, "style_preset_id": style, "tone_axis": axes[0], "pacing_axis": axes[1], "medium_contrast_axis": axes[2], "twist_axis": axes[3], "callback_prop_label": prop, "hook_visual": hook, "escalation_beats": beats, "dialogue_beats": tuple(dialog)}
    scores, comp = _score_payload(payload)
    try: return CreativeProposal(**payload, qd_scores=scores, composite_score=comp)
    except ValueError: return None
def _parse_llm_proposals(raw: Any, entities: dict[str, Any], style_override: str, seed: int, limit: int) -> list[CreativeProposal]:
    if not isinstance(raw, str) or limit <= 0: return []
    try: data = json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    except Exception: return []
    items = data.get("proposals") if isinstance(data, dict) and isinstance(data.get("proposals"), list) else ([data] if isinstance(data, dict) else (data if isinstance(data, list) else []))
    out: list[CreativeProposal] = []
    for item in items:
        if len(out) >= limit: break
        p = _llm_item(item, entities, style_override, seed, len(out))
        if p is not None: out.append(p)
    return out
def _dialogue_texts(e: dict[str, Any], proposal: CreativeProposal, prop: str) -> list[str]:
    texts = [str(d.get("text") or "").strip() for d in proposal.dialogue_beats if str(d.get("text") or "").strip()]
    return texts or [t.format(c=e["char"], p=prop, st=e["setting"], s=e["setting"]) for t in (_DLG_ZH if e["lang"] == "zh" else _DLG_EN)[0]]
class QDCreativeBrain:
    """Three-stage Quality-Diversity creative brain: diverge, anti-homogeneous select, compile to ShotGraphV3."""
    def __init__(self, llm_writer: Callable[[str], str] | None = None) -> None:
        if llm_writer is not None and not callable(llm_writer): raise TypeError("llm_writer must be callable or None")
        self._llm_writer, self._last_writer_mode = llm_writer, "offline_qd"
        self.last_writer_error: str = ""

    def diverge_proposals(self, wish: str, *, style_override: str = "auto", count: int = 4, seed: int = 42) -> list[CreativeProposal]:
        """Stage 1: dynamically extract entities and diverge along tone x pacing x medium x twist axes."""
        wish_s = _nonempty(wish, "wish")
        if isinstance(count, bool) or not isinstance(count, int) or not 4 <= count <= 6: raise ValueError(f"count must be an int in [4, 6], got {count!r}")
        if style_override != "auto" and style_override not in STYLE_PRESETS: raise ValueError(f"Unknown style_override {style_override!r}; expected 'auto' or one of {tuple(STYLE_PRESETS)}")
        if isinstance(seed, bool) or not isinstance(seed, int): raise ValueError(f"seed must be an int, got {seed!r}")
        self._last_writer_mode, self.last_writer_error, entities = "offline_qd", "", _extract_entities(wish_s)
        rng = random.Random(seed); offs, styles = [rng.randrange(6) for _ in range(4)], list(STYLE_PRESETS)
        shift = (seed + rng.randrange(len(styles))) % len(styles); props = _prop_labels(entities, count)
        proposals = [_compose_proposal(entities, i, style_override if style_override != "auto" else styles[(i + shift) % len(styles)], _TONES[(i + offs[0]) % len(_TONES)], _PACINGS[(i + offs[1]) % len(_PACINGS)], _MEDIUMS[(i + offs[2]) % len(_MEDIUMS)], _TWISTS[(i + offs[3]) % len(_TWISTS)], props[i], seed) for i in range(count)]
        if self._llm_writer is not None:
            try: raw = self._llm_writer(_llm_prompt(wish_s, style_override, count))
            except Exception as exc: raw = None; self.last_writer_error = f"{type(exc).__name__}: {exc}"
            accepted = _parse_llm_proposals(raw, entities, style_override, seed, max(1, 6 - len(proposals)))
            if accepted: proposals, self._last_writer_mode = proposals[:max(0, 6 - len(accepted))] + accepted, "llm_assisted"
            elif not self.last_writer_error: self.last_writer_error = "llm_writer returned no valid proposals"
        return proposals

    def select_qd_elite(self, proposals: Sequence[CreativeProposal]) -> tuple[CreativeProposal, list[CreativeProposal]]:
        """Stage 2: anti-homogeneity multi-axis QD selection returning (winner, runner_ups)."""
        items = list(proposals)
        if not items: raise ValueError("proposals must be non-empty")
        if any(not isinstance(p, CreativeProposal) for p in items): raise TypeError("proposals must contain only CreativeProposal instances")
        def base_score(p: CreativeProposal) -> float: return float(p.composite_score) if (p.qd_scores and math.isfinite(float(p.composite_score))) else _score_payload(p.to_dict())[1]
        ranked = []
        for idx, p in enumerate(items):
            sim = sum(sum([p.style_preset_id == q.style_preset_id, p.pacing_axis == q.pacing_axis, p.twist_axis == q.twist_axis, p.callback_prop_label == q.callback_prop_label]) / 4.0 for j, q in enumerate(items) if j != idx)
            ranked.append((base_score(p) + 0.05 * (1.0 - sim / (len(items) - 1) if len(items) > 1 else 1.0), base_score(p), -idx, p))
        ranked.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        winner, runners, cap = ranked[0][3], [], min(2, len(ranked) - 1)
        for _, _, _, cand in ranked[1:]:
            if len(runners) < cap and (cand.style_preset_id, cand.pacing_axis, cand.twist_axis, cand.callback_prop_label) != (winner.style_preset_id, winner.pacing_axis, winner.twist_axis, winner.callback_prop_label): runners.append(cand)
        for _, _, _, cand in ranked[1:]:
            if len(runners) < cap and cand not in runners: runners.append(cand)
        return winner, runners

    def compile_proposal_to_graph(self, proposal: CreativeProposal, *, wish_raw: str, license_policy: str = "apache_only", region: str = "", seed: int = 42) -> ShotGraphV3:
        """Stage 3: compile a proposal into a 5-shot continuity-complete ShotGraphV3 respecting license/region routes."""
        if not isinstance(proposal, CreativeProposal): raise TypeError("proposal must be a CreativeProposal")
        wish_s = _nonempty(wish_raw, "wish_raw")
        if license_policy not in LICENSE_POLICIES: raise ValueError(f"Unknown license_policy {license_policy!r}; expected one of {LICENSE_POLICIES}")
        if not isinstance(region, str): raise ValueError(f"region must be a string, got {region!r}")
        if isinstance(seed, bool) or not isinstance(seed, int): raise ValueError(f"seed must be an int, got {seed!r}")
        allowed = resolve_allowed_backends(apache_only=(license_policy == "apache_only"), region=region)
        if any(r not in allowed for r in ("hyperframes_html", "liveportrait_silent", "wan22_ti2v_5b")): raise PermissionError(f"Required permissive backend unavailable under {license_policy!r} region={region!r}")
        h3_ok = "minimax_h3_a3" in allowed and "minimax_h3_a2" in allowed
        action_backend, dialogue_backend = ("minimax_h3_a3", "minimax_h3_a2") if h3_ok else ("wan22_ti2v_5b", "wan22_ti2v_5b")
        e = _extract_entities(wish_s); zh, lang, prop, cast = e["lang"] == "zh", e["lang"], proposal.callback_prop_label, e["char"]
        texts = _dialogue_texts(e, proposal, prop)
        def fill(t: str) -> str: return t.format(c=cast, p=prop, st=e["setting"], title=proposal.title, topic=e["topic"], beat=proposal.escalation_beats[0])
        prompts = [tuple(fill(x) for x in row) for row in _SHOT_TEXT[lang]]
        h_vals = tuple(fill(x) for x in (_HANDOVER_ZH if zh else _HANDOVER_EN))
        physics = ActionPhysicsSpec(**{k: fill(v) for k, v in (_PHYSICS_ZH if zh else _PHYSICS_EN).items()})
        backends = ("hyperframes_html", action_backend, dialogue_backend, "liveportrait_silent", dialogue_backend)
        roles = ("symbolic_title_hook", "action_escalation", "dialogue_hero", "silent_reaction", "dialogue_payoff")
        cadences, frames = ("on_ones", "on_twos", "on_twos", "hold_ma", "on_twos"), (24, 73, 90, 24, 73)
        ongoing, ambient = (_ONGOING_ZH if zh else _ONGOING_EN), (_AMBIENT_ZH if zh else _AMBIENT_EN)
        code_spec = {"scene_kind": "title_hook_card", "title": proposal.title, "subtitle": e["setting"] or cast, "lines": [x for x in (e["setting"], prop) if x], "motif_shape": "rings"}
        sign = DiegeticSignageSpec("sg_plate", f"{e['setting'] or cast} / {prop}", ((0.08, 0.08), (0.46, 0.08), (0.46, 0.17), (0.08, 0.17)), "旧铜铭牌刻字" if zh else "worn brass stencil plate", prompt_isolated=True)
        shots: list[ShotNodeV3] = []
        for i in range(5):
            clean, kf, mp, rationale, blocking, light = prompts[i]
            dialog_shot = i in (2, 4)
            mood = proposal.tone_axis.split("_")[0][:16]
            bidx = max(0, min(i - 2, len(proposal.dialogue_beats) - 1)) if proposal.dialogue_beats else 0
            tag = str((proposal.dialogue_beats[bidx] if proposal.dialogue_beats else {}).get("emotion_tag") or mood).replace("_", " ").strip()[:32] or "measured"
            voice = VoiceIdentitySpec(speaker_id="char_lead", fixed_voiceprint_descriptor="low clear mid-range voice with dry consonants and steady breath", language_dialect="Mandarin Chinese" if zh else "English", delivery_style=tag, acoustic_environment="dry interior with soft lamp room tone", emotion_intensity=0.62 if i == 2 else 0.74) if dialog_shot else None
            spec = {
                "shot_id": f"S{i + 1:02d}", "beat_role": roles[i], "frame_count": frames[i], "engine_tier": "tier_1_code_only" if i == 0 else "tier_4_pure_diffusion", "backend_id": backends[i],
                "clean_visual_prompt": clean, "cadence_mode": cadences[i], "keyframe_instant_prompt": kf, "motion_process_prompt": mp, "director_rationale": rationale,
                "blocking_geometry": blocking, "practical_light_source": light, "callback_prop_id": "prop_core", "emotion_arc_tag": mood,
                "has_dialogue": dialog_shot, "speaker_id": "char_lead" if dialog_shot else "", "dialogue_text": (texts[0] if i == 2 else texts[-1]) if dialog_shot else "",
                "audio_in_offset_ms": -250 if i == 2 else (-200 if i == 1 else 0), "audio_out_tail_ms": 300 if i == 2 else (350 if i == 4 else 0),
                "trim_head_frames": 4 if i in (1, 2, 4) else 0, "trim_tail_frames": 2 if i in (1, 2, 4) else 0,
                "visual_handover_in": VisualStateHandover(f"S{i:02d}", *h_vals) if i > 0 else None, "voice_identity": voice,
                "action_physics": physics if i == 1 else None, "impact_frame_at_ms": (1500,) if i == 1 else (), "hitstop_frames": 2 if i == 1 else 0,
                "signage_overlays": (sign,) if i == 2 else (), "listener_silent_action": (_LISTENER_ZH if zh else _LISTENER_EN) if i == 3 else "",
                "end_state_ongoing_motion": ongoing[i], "continuity_ambient_bed": ambient[i], "code_scene_spec": code_spec if i == 0 else {},
            }
            shots.append(ShotNodeV3(**spec))
        char_anchor = f"{cast}，穿旧石板灰外套，双手沉稳，短发利落" if zh else f"{cast} in a worn slate coat with steady hands and close-cropped hair"; prop_anchor = f"磨损的{prop}，边缘带细密刻痕与局部氧化" if zh else f"a weathered {prop} with fine engraved marks and a worn edge"
        vault = (
            CanonicalAssetLock("char_lead", "character", cast, char_anchor, _sha_text(f"char:{cast}:{proposal.style_preset_id}")),
            CanonicalAssetLock("prop_core", "prop", prop, prop_anchor, _sha_text(f"prop:{prop}:{proposal.style_preset_id}")),
        )
        edges = (
            DependencyEdgeV3("S01", "S02", "eye_trace"), DependencyEdgeV3("S02", "S03", "last_frame"), DependencyEdgeV3("S02", "S04", "callback_prop"),
            DependencyEdgeV3("S03", "S04", "eye_trace"), DependencyEdgeV3("S03", "S05", "audio_jcut"), DependencyEdgeV3("S04", "S05", "callback_prop"),
        )
        graph_id = "qd_" + _sha_text(f"{proposal.proposal_id}|{proposal.title}|{prop}|{license_policy}|{region}|{seed}")[:12]
        return ShotGraphV3(graph_id=graph_id, title=proposal.title, wish_raw=wish_s, license_policy=license_policy, region=region, style_preset_id=proposal.style_preset_id, asset_vault=vault, shots=tuple(shots), edges=edges)

    def plan(self, wish: str, *, license_policy: str = "apache_only", region: str = "", style_override: str = "auto", seed: int = 42) -> QDBrainResult:
        """Unified three-stage entry: diverge -> select elite -> compile graph -> playability audit."""
        wish_s = _nonempty(wish, "wish")
        if license_policy not in LICENSE_POLICIES: raise ValueError(f"Unknown license_policy {license_policy!r}; expected one of {LICENSE_POLICIES}")
        proposals = self.diverge_proposals(wish_s, style_override=style_override, count=4, seed=seed)
        winner, runners = self.select_qd_elite(proposals)
        graph = self.compile_proposal_to_graph(winner, wish_raw=wish_s, license_policy=license_policy, region=region, seed=seed)
        elites = (winner, *runners); elite_ids = {id(p) for p in elites}
        return QDBrainResult(wish_raw=wish_s, winner=winner, elites=elites, rejected_proposals=tuple(p for p in proposals if id(p) not in elite_ids), graph=graph, playability_report=lint_shot_graph_playability(graph), writer_mode=self._last_writer_mode)

__all__ = ["CreativeProposal", "QDBrainResult", "QDCreativeBrain"]
