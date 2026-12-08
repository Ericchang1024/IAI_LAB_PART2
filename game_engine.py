import json
import os
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from llm_tasks import (
    assign_ai_personas,
    decide_ai_action,
    digest_and_detect_contradictions,
    generate_ai_speech,
    generate_post_game_review,
)

ROLE_META: Dict[str, Tuple[str, str]] = {
    "seer": ("預言家", "好人"),
    "witch": ("女巫", "好人"),
    "hunter": ("獵人", "好人"),
    "knight": ("騎士", "好人"),
    "villager": ("平民", "好人"),
    "werewolf": ("普通狼人", "狼人"),
    "wolf_king": ("狼王", "狼人"),
}

DEFAULT_ROLES = {
    "seer": 1, "witch": 1, "hunter": 1, "knight": 1,
    "villager": 3, "werewolf": 2, "wolf_king": 1,
}

DEFAULT_ANGLES = ["分析某位玩家的投票流向是否合理", "追問某位玩家一個具體問題", "說明自己今天傾向投誰的理由"]

# 沒有被點名之前，不應該主動公開的神職
QUIET_CLAIMS = ("女巫", "獵人", "騎士")
# 評論他人發言的關鍵字（用來抓「評論尚未發言的人」）
CRITIC_WORDS = r"語氣|發言|沉默|說法|態度|話術|跟風|像狼|可疑|矛盾|不連貫|急著|急於"
DEFAULT_BANNED = ["留白", "測水", "系統紀錄", "系統事實", "鏡像", "對拉", "風向", "測風向", "穩定風向", "連貫性", "用字穩健", "穩健度"]   # 已被 AI 用爛的詞
# 「前面的人都在等／觀望／棄票」這類沒有資訊量的概述
RECAP_PAT = (r"(?:前面|前[兩二三四五六七八九]位|前幾位|大家|[\d、,，\-~]+號)[^。，；]{0,4}"
             r"(?:都|皆|多數|大多|多)[^。，；]{0,3}(?:在)?(?:等|觀望|棄票|暫不投|觀察)")
# 報驗與跳身份的句型（含「我查10號是狼」「我才是預言家」「我驗的查殺就是6號」）
CHECK_RE = r"我[^。；！？]{0,10}(?:驗|查)(?:了|到|過|驗)?\s*(\d+)\s*號[^。；！？]{0,8}?(好人|金水|狼人|查殺|狼)"
CHECK_RE2 = r"我[^。；！？]{0,10}(?:驗|查)[^。；！？]{0,6}?(查殺|金水|狼人|好人)[^。；！？]{0,6}?(?:是|就是|為)\s*(\d+)\s*號"
CHECK_RE3 = r"(\d+)\s*號[^。；！？]{0,6}(?:是|為)我[^。；！？]{0,4}(?:驗|查)[^。；！？]{0,4}(查殺|金水|狼人|好人)"
CHECK_RE_B = r"(?:驗|查)(?:了|到|過|驗)?(?:的是|的)?\s*(\d+)\s*號(?:(?!號)[^。；！？]){0,12}?(好人|金水|狼人|查殺|狼)"
CLAIM_RE = r"我(?:才|就|真的|其實)?是\s*(?:真的?|真正的?)?\s*(預言家|女巫|獵人|騎士|平民)"


def says_abstain(text: str) -> bool:
    """發言者「自己」說要棄票／不投（引述別人的『暫不投』不算）。"""
    for sent in re.split(r"[。！？；]", text):
        for clause in re.split(r"[，,]", sent):
            c = clause.strip()
            if not re.search(r"棄票|不投票|不投(?!給?\s*\d)", c):
                continue
            if "我" in c or re.match(r"^(?:今天|今日|目前|所以|因此|那麼?|先|暫)*(?:決定|打算|會)?(?:棄票|不投票?|暫不投)", c):
                return True
    return False


def claims_in(text: str) -> set:
    return {m.group(1) for m in re.finditer(CLAIM_RE, text)}


def parse_checks(text: str) -> List[Tuple[int, str]]:
    """回傳發言中報出的 (座位, 好人/狼人)。"""
    raw = [(int(m.group(1)), m.group(2)) for m in re.finditer(CHECK_RE, text)]
    raw += [(int(m.group(2)), m.group(1)) for m in re.finditer(CHECK_RE2, text)]
    raw += [(int(m.group(1)), m.group(2)) for m in re.finditer(CHECK_RE3, text)]
    raw += [(int(m.group(1)), m.group(2)) for m in re.finditer(CHECK_RE_B, text)]
    out: List[Tuple[int, str]] = []
    for t, w in raw:
        r = "好人" if w in ("好人", "金水") else "狼人"
        if (t, r) not in out:
            out.append((t, r))
    return out


KILL_WORDS = ("狼人", "查殺", "狼")
# 投票理由裡出現「看好／穩健／凝聚…」＝把投票當成表達好感
POSITIVE_REASON = r"看好|信任他|相信他|支持他|最穩健|穩健表現|凝聚(?:共識|票型|人心)|穩定風向|共同票型|避免平票"
NEGATIVE_REASON = r"懷疑|可疑|矛盾|查殺|悍跳|假預言|對跳|狼"
CN_NUM = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
EXTRA_ANGLES = [
    "對照預言家的報驗與昨夜死訊，推演誰是真預言家",
    "根據幾神幾民幾狼做陣營推演：還剩幾隻狼、可能藏在誰身上",
    "針對某位已發言者的具體說法提出質疑或追問",
    "檢視昨夜死亡的人代表什麼（誰被刀、是否有人被毒）",
]
TEST_REASON = r"測試|試探|測風向|測出|測一下|測他|逼出|看看是否|看他是否|觀察(?:他|其|他們|對方)?(?:的)?反應"
NIGHT_CAUSES = ("狼人襲擊", "女巫毒殺")
NOSPEAK_WORDS = r"(?:尚未|還沒|沒有|沒)(?:發言|說話)|還沒開口|沉默"
NOT_YET_WORDS = ("尚未", "還沒", "沒發言", "等", "待", "之後")


# 「8號」「8、10號」「8和10號」這類座位寫法
SEAT_GROUP = re.compile(r"(\d+(?:\s*[、,，和及與跟]\s*\d+)*)\s*號")
VOTE_VERB = r"(?:投(?:票)?(?:給|向)?|放逐|票投|把票(?:投)?(?:給|向)?)"
# 「之後才會發生」的等待用語（最後一位發言者不該說）
WAIT_FORWARD = r"等.{0,10}(?:發言|說完).{0,4}(?:再|後|才)|先聽後面|聽後面"


def seat_groups(text: str) -> List[Tuple[List[int], int, int]]:
    res: List[Tuple[List[int], int, int]] = []
    for m in SEAT_GROUP.finditer(text):
        res.append(([int(x) for x in re.findall(r"\d+", m.group(1))], m.start(), m.end()))
    return res


def fmt_tally(tally: Dict[int, float]) -> str:
    return "、".join(f"{s}號 {v:g}票" for s, v in tally.items())


class WerewolfGame:
    def __init__(self, config: Dict[str, Any], output_dir: str = "outputs", run_id: int = 1):
        self.config = config
        self.model = config.get("model", "gpt-5-nano")
        self.temperature = float(config.get("temperature", 1))
        self.max_days = int(config.get("max_days", 6))
        self.win_rule = config.get("win_rule", "side_kill")  # "side_kill" 屠邊 / "city_kill" 屠城
        self.speech_max_chars = int(config.get("speech_max_chars", 110))
        # 哪幾天允許棄票（預設只有第一天）
        # 哪幾個夜晚女巫不能用毒（預設只有第一夜）
        self.poison_block_nights = [int(x) for x in config.get("poison_block_nights", [])]   # 預設不限制用毒
        self.poison_block_silver = bool(config.get("poison_block_silver", False))          # 預設不擋「毒銀水」
        # 女巫哪幾夜不能自救（預設第一夜被刀不能自救）
        self.witch_no_self_save_nights = [int(x) for x in config.get("witch_no_self_save_nights", [1])]
        self.abstain_days = [int(x) for x in config.get("abstain_days", [1])]
        cfg_banned = list(config.get("banned_phrases", []))
        self.banned_words = cfg_banned + [w for w in DEFAULT_BANNED if w not in cfg_banned]
        self.output_dir = output_dir
        self.run_id = run_id

        os.makedirs(self.output_dir, exist_ok=True)
        self.state_path = os.path.join(self.output_dir, f"run_{run_id}_state.json")
        self.log_path = os.path.join(self.output_dir, f"run_{run_id}_log.txt")
        self.review_path = os.path.join(self.output_dir, f"run_{run_id}_review.txt")

        # (類型, 文字)，類型為 "pub" 公開 / "sec" 幕後
        self.log_lines: List[Tuple[str, str]] = []
        self.state: Dict[str, Any] = {}
        self.game_over = False
        self.last_reason = ""
        self._used_angles: List[str] = []

    # ------------------------------------------------------------------ log
    def render_log(self, include_secret: bool) -> str:
        return "\n".join(t for kind, t in self.log_lines if include_secret or kind == "pub") + "\n"

    def _flush_log(self) -> None:
        # 遊戲進行中，log 檔只寫公開內容，避免玩家偷看幕後資訊；結束後才寫入完整版
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write(self.render_log(include_secret=self.game_over))

    def log(self, public_msg: str, private_msg: Optional[str] = None) -> None:
        print(public_msg)
        self.log_lines.append(("pub", public_msg))
        if private_msg:
            self.log_lines.append(("sec", f"  [幕後/內心] {private_msg}"))
        self._flush_log()

    def log_secret(self, msg: str, show_to_human: bool = False) -> None:
        """只寫入幕後紀錄；除非 show_to_human 為 True，否則不會印在畫面上。"""
        if show_to_human:
            print(msg)
        self.log_lines.append(("sec", f"  [幕後] {msg}"))
        self._flush_log()

    def add_fact(self, text: str) -> None:
        """寫入『系統客觀事實紀錄』，之後所有 LLM 任務都會看到。"""
        self.state["public_facts"].append(text)

    def save_state(self) -> None:
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump(self.state, f, ensure_ascii=False, indent=2)

    # --------------------------------------------------------------- helpers
    def get_player(self, seat: int) -> Dict[str, Any]:
        for p in self.state["players"]:
            if p["seat"] == seat:
                return p
        raise ValueError(f"找不到座位 {seat}")

    def alive_players(self) -> List[Dict[str, Any]]:
        return [p for p in self.state["players"] if p["alive"]]

    def alive_seats(self) -> List[int]:
        return [p["seat"] for p in self.alive_players()]

    def human_player(self) -> Dict[str, Any]:
        return next(p for p in self.state["players"] if p["is_human"])

    def stage_speech_text(self, n: int = 16) -> str:
        return "\n".join(self.state["stage_speeches"][-n:])

    def pick_angle(self) -> str:
        base = self.config.get("speech_angles") or DEFAULT_ANGLES
        # 「發言順序」角度常讓 AI 亂編誰是第一位發言者，直接移除；改加入有根據的角度
        angles = [a for a in base if "發言順序" not in a] + [a for a in EXTRA_ANGLES if a not in base]
        unused = [a for a in angles if a not in self._used_angles]
        angle = random.choice(unused or angles)
        self._used_angles.append(angle)
        return angle

    def lean_counts(self) -> Dict[int, int]:
        """目前發言中，各座位被多少位存活玩家表示傾向放逐（公開資訊）。"""
        out: Dict[int, int] = {}
        for p in self.alive_players():
            t = p.get("vote_lean")
            if t:
                out[t] = out.get(t, 0) + 1
        return out

    def sole_seer_protected(self, voter: Dict[str, Any]) -> Tuple[set, Optional[int]]:
        """只有一位預言家跳出時，好人不該投的人：他本人與他報的金水。"""
        seers, gold, _ = self.claimed_check_info()
        if len(seers) != 1 or seers[0]["seat"] == voter["seat"]:
            return set(), None
        return set(gold) | {seers[0]["seat"]}, seers[0]["seat"]

    def max_wolves_remaining(self) -> int:
        known = [r for r in self.state.get("revealed", {}).values() if r in ("狼人", "狼王")]
        return 3 - len(known)

    def pressure_on(self, seat: int) -> int:
        """目前有幾位『已發言』的存活玩家表示傾向放逐這個座位。"""
        return sum(1 for p in self.alive_players() if p["seat"] != seat and p.get("vote_lean") == seat)

    def claimed_seers(self, exclude: Optional[int] = None) -> List[int]:
        return [p["seat"] for p in self.alive_players() if p.get("claimed_role") == "預言家" and p["seat"] != exclude]

    def wolf_king_revealed(self) -> bool:
        return (any(v == "狼王" for v in self.state.get("revealed", {}).values())
                or any("狼王" in f and ("自爆" in f or "開槍" in f) for f in self.state["public_facts"]))

    @staticmethod
    def seer_results(player: Dict[str, Any], camp_cn: str) -> List[int]:
        return [s for s, c in player.get("check_results", {}).items() if c == camp_cn]

    # ----------------------------------------------------------------- setup
    def setup_game(self) -> None:
        role_counts = self.config.get("roles") or DEFAULT_ROLES
        role_pool: List[str] = []
        for r_key, cnt in role_counts.items():
            role_pool.extend([r_key] * int(cnt))
        if len(role_pool) != 10:
            raise ValueError(f"10 人局角色總數應為 10，目前為 {len(role_pool)}")

        random.shuffle(role_pool)
        human_seat = random.randint(1, 10)
        ai_seats = [s for s in range(1, 11) if s != human_seat]

        personas = assign_ai_personas(
            ai_seats=ai_seats,
            persona_pool=self.config.get("personas", []),
            model=self.model,
            temperature=self.temperature,
        )

        wolf_detail = "、".join(f"{i + 1}號（{ROLE_META[r][0]}）" for i, r in enumerate(role_pool) if ROLE_META[r][1] == "狼人")

        players: List[Dict[str, Any]] = []
        for idx in range(10):
            seat = idx + 1
            r_key = role_pool[idx]
            r_cn, camp_cn = ROLE_META[r_key]
            is_human = seat == human_seat
            known_info: List[str] = []
            if camp_cn == "狼人":
                known_info.append(f"狼人陣營成員（含自己）：{wolf_detail}")

            players.append({
                "seat": seat,
                "name": f"玩家_{seat}號" if is_human else f"AI_{seat}號",
                "is_human": is_human,
                "role": r_key,
                "role_cn": r_cn,
                "camp": "wolf" if camp_cn == "狼人" else "good",
                "camp_cn": camp_cn,
                "alive": True,
                "poisoned": False,
                "persona": "玩家親自扮演" if is_human else personas[seat],
                "known_info": known_info,
            })

        self.state = {
            "run_id": self.run_id,
            "day": 0,
            "phase": "init",
            "witch_has_antidote": True,
            "witch_has_poison": True,
            "knight_duel_used": False,
            "players": players,
            "public_digest": "",
            "public_facts": [],
            "stage_speeches": [],
            "contradictions": [],
            "history": [],
            "vote_log": {},
            "revealed": {},
            "winner": None,
        }

        human_p = self.get_player(human_seat)
        self.log("=" * 60)
        self.log(f"狼人殺 10 人局啟動（第 {self.run_id} 局）")
        self.log(f"你的座位是【{human_seat} 號】，抽到的角色是【{human_p['role_cn']}】（{human_p['camp_cn']}陣營）。")
        if human_p["camp_cn"] == "狼人":
            self.log(f"狼人陣營成員：{wolf_detail}")
        self.log("=" * 60)
        self.save_state()

    def check_winner(self) -> Optional[str]:
        alive = self.alive_players()
        wolves = [p for p in alive if p["camp"] == "wolf"]
        goods = [p for p in alive if p["camp"] == "good"]
        gods = [p for p in goods if p["role"] in ("seer", "witch", "hunter", "knight")]
        villagers = [p for p in goods if p["role"] == "villager"]

        if not wolves:
            return "好人陣營獲勝（所有狼人已出局）"
        if not goods:
            return "狼人陣營獲勝（好人全員出局）"

        if self.win_rule == "side_kill":
            if not gods:
                return "狼人陣營獲勝（好人神職全滅，屠邊成立）"
            if not villagers:
                return "狼人陣營獲勝（好人平民全滅，屠邊成立）"

        if self.state["day"] >= self.max_days:
            return f"達到最大天數 {self.max_days} 天，狼人陣營獲勝（未能於期限內清場）"

        return None

    # ---------------------------------------------------------------- speech
    VALID_CLAIMS = ("預言家", "女巫", "獵人", "騎士", "平民")

    def record_claim(self, player: Dict[str, Any], text: str) -> None:
        """偵測發言中的『我是XXX』，寫入公開事實紀錄（僅為宣稱）。"""
        found = claims_in(text)
        if found:
            role_c = "預言家" if "預言家" in found else sorted(found)[0]
            if player.get("claimed_role") != role_c:
                player["claimed_role"] = role_c
                self.add_fact(f"第{self.state['day']}天{player['seat']}號公開自稱{role_c}（僅為玩家宣稱，真偽未知）。")
        mc = re.search(r"(?:我是|身為|作為)\s*(?:普通)?狼人|我就是狼", text)
        if (mc and not player.get("confessed")
                and not re.search(r"(?:如果|若是|假如|假設|要是|就算|如果說|即使)$", text[max(0, mc.start() - 4):mc.start()])
                and not re.search(r"(?:報|說|稱|指|指控|宣稱|認為|查殺|判定|驗出|驗到|聲稱|質疑|懷疑)[^。，；]{0,4}$", text[max(0, mc.start() - 6):mc.start()])):
            player["confessed"] = True
            self.add_fact(f"第{self.state['day']}天{player['seat']}號公開承認自己是狼人。")
        if player.get("claimed_role") == "預言家":
            for t, r in parse_checks(text):
                lst = player.setdefault("claimed_checks", [])
                if [t, r] not in lst:
                    lst.append([t, r])
                    self.add_fact(f"第{self.state['day']}天{player['seat']}號報驗：{t}號是{r}（預言家宣稱，真偽未知）。")

    def claimed_check_info(self) -> Tuple[List[Dict[str, Any]], Dict[int, List[int]], Dict[int, List[int]]]:
        """回傳 (自稱預言家的人, {被報好人的座位: [報驗者]}, {被報狼人的座位: [報驗者]})。"""
        exposed = {int(k) for k, v in self.state.get("revealed", {}).items() if v in ("狼人", "狼王")}
        seers = [p for p in self.state["players"] if p.get("claimed_role") == "預言家" and p["seat"] not in exposed]
        gold: Dict[int, List[int]] = {}
        kill: Dict[int, List[int]] = {}
        for sp in seers:
            for t, r in sp.get("claimed_checks", []):
                (gold if r == "好人" else kill).setdefault(t, []).append(sp["seat"])
        return seers, gold, kill

    def check_claim_text(self, voter: Dict[str, Any]) -> str:
        seers, gold, kill = self.claimed_check_info()
        if not seers:
            return ""
        parts = [f"公開報驗（僅為宣稱）：自稱預言家者 {[x['seat'] for x in seers]} 號。"]
        for t, by in gold.items():
            parts.append(f"{by} 號稱驗 {t} 號是好人（金水）。")
        for t, by in kill.items():
            parts.append(f"{by} 號稱驗 {t} 號是狼人（查殺）。")
        if len(seers) == 1 and voter["camp"] == "good" and voter["role"] != "seer":
            parts.append("目前只有一位預言家跳出來，好人應傾向相信他：不要投他報的金水，優先考慮他報的查殺；除非你有強烈理由認為他是假預言家。")
        return "".join(parts)
    def teammates_of(self, player: Dict[str, Any]) -> List[int]:
        if player["camp"] != "wolf":
            return []
        return [x["seat"] for x in self.state["players"] if x["camp"] == "wolf" and x["seat"] != player["seat"]]

    @staticmethod
    def _parse_lean(raw: Any, seat: int, alive: List[int]) -> Optional[int]:
        try:
            lean = int(raw)
        except (ValueError, TypeError):
            return None
        return lean if lean in alive and lean != seat else None

    @staticmethod
    def _cn_day(sd: str) -> Optional[int]:
        m = re.search(r"第\s*([一二三四五六七八九十\d]+)\s*天", sd)
        if not m:
            return None
        v = m.group(1)
        return int(v) if v.isdigit() else CN_NUM.get(v)

    def check_vote_claims(self, player: Dict[str, Any], text: str) -> str:
        """檢查「X號第N天投了Y號」這類說法是否與票型紀錄一致；一致或無法判斷回傳空字串。"""
        log = self.state.get("vote_log", {})
        today = self.state["day"]
        pat = (r"((?:\d+\s*[、,，和及與跟]\s*)*\d+)\s*號[，,]?(?:你|你們)?(?:都|皆)?(?:在)?"
               r"(第\s*[一二三四五六七八九十\d]+\s*天|昨天|昨日|前一天|上一輪)[^。，；？\d]{0,6}?投(?:了)?(?:給|向)?\s*(\d+)\s*號")
        pat_self = (r"我(?:在)?(第\s*[一二三四五六七八九十\d]+\s*天|昨天|昨日|前一天|上一輪)"
                    r"[^。，；？\d]{0,6}?投(?:了)?(?:給|向)?\s*(\d+)\s*號")
        claims: List[Tuple[List[int], str, int]] = []
        for m in re.finditer(pat, text):
            claims.append(([int(x) for x in re.findall(r"\d+", m.group(1))], m.group(2), int(m.group(3))))
        for m in re.finditer(pat_self, text):
            claims.append(([player["seat"]], m.group(1), int(m.group(2))))
        for voters, dphrase, target in claims:
            d = self._cn_day(dphrase) if "第" in dphrase else today - 1
            day_votes = log.get(str(d))
            if not day_votes:
                continue
            for vs in voters:
                actual = day_votes.get(str(vs))
                if actual is None:
                    continue   # 那天他沒有投票權（已出局）或無紀錄
                if actual != target:
                    shown = "棄票" if actual == 0 else f"{actual} 號"
                    return (f"你說第{d}天 {vs} 號投給 {target} 號，但票型紀錄顯示他當天實際投的是{shown}。"
                            "請務必依【系統客觀事實紀錄】更正，不要記錯或改寫別人的投票。")
        return ""

    @staticmethod
    def fix_self_refs(text: str, seat: int) -> str:
        """把發言裡「自己的座位號」改成「我」（例如「3號投9號」→「3號投我」），清單中的自己則移除。"""
        def sub(m: "re.Match[str]") -> str:
            nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
            if seat not in nums or text[max(0, m.start() - 2):m.start()] == "我是":
                return m.group(0)
            rest = [n for n in nums if n != seat]
            return "我" if not rest else "、".join(str(n) for n in rest) + "號"
        return SEAT_GROUP.sub(sub, text)

    @staticmethod
    def strip_catchphrase(text: str, persona: str) -> str:
        """AI 常在句尾硬塞口頭禪（「加油」「冷靜點」），拿掉讓發言自然一點。"""
        m = re.search(r"口頭禪[：:]\s*[「『]?([^。，；」』\s]{2,8})", persona or "")
        if not m:
            return text
        cp = m.group(1)
        core = text.rstrip().rstrip("。！？!? ")
        if core.endswith(cp) and len(core) - len(cp) >= 15:
            return core[: -len(cp)].rstrip("，、 ") + "。"
        return text

    @staticmethod
    def try_repair(text: str) -> str:
        """多次違規後，先嘗試刪掉違規的子句（試探投票、避免平票、保底棄票），再決定要不要用備用發言。"""
        kept = [x for x in re.split(r"(?<=[。！？；])", text) if not re.search(RECAP_PAT, x)]
        if kept and sum(len(x) for x in kept) >= 15:
            text = "".join(kept)
        parts = re.split(r"(?<=[。！？；])", text)
        out = []
        for sent in parts:
            if re.search(VOTE_VERB, sent):
                sent = re.sub(r"[，,]?\s*(?:看看|觀察|先看|測試|試探|檢驗|驗證|逼出)[^。！？；]*", "", sent)
            out.append(sent)
        t = "".join(out)
        t = re.sub(r"[，,]?\s*(?:與\s*\d+(?:\s*[、,，和]\s*\d+)*\s*(?:號)?的?傾向一致)", "", t)
        t = re.sub(r"[，,]?\s*(?:為了)?避免平票", "", t)
        t = re.sub(r"[，,]?\s*(?:若|如果)[^。！？；]{0,12}(?:就|則)?棄票", "", t)
        t = re.sub(r"[，,]?\s*暫時棄票[^。！？；]*", "", t)
        return t.replace("風向", "走向")

    def reveal(self, seat: int, role_cn: str) -> None:
        """公開確認的身份（騎士決鬥、狼王自爆／開槍、獵人開槍）。"""
        self.state.setdefault("revealed", {})[str(seat)] = role_cn

    @staticmethod
    def _bigrams(t: str) -> set:
        t = re.sub(r"[\s，。、！？,.：:；;「」（）()\d號]", "", t)
        return {t[i:i + 2] for i in range(len(t) - 1)}

    def similar_to_recent(self, text: str, recent: str, threshold: float = 0.55) -> Optional[str]:
        """和本輪前面某位發言幾乎一樣就回傳該座位（或「前面」）。"""
        a = self._bigrams(text)
        if len(a) < 8:
            return None
        for line in (recent or "").split("\n"):
            m = re.match(r"\s*(\d+)\s*號[^：:]*[：:](.*)", line)
            body = m.group(2) if m else line
            b = self._bigrams(body)
            if len(b) < 8:
                continue
            if len(a & b) / min(len(a), len(b)) > threshold:
                return m.group(1) if m else "前面"
        return None

    def validate_speech(
        self,
        player: Dict[str, Any],
        text: str,
        lean: Optional[int] = None,
        unspoken: Optional[List[int]] = None,
        mode: str = "白天發言",
        recent: str = "",
    ) -> str:
        """檢查發言是否違規；回傳警告文字（空字串代表通過）。"""
        seat = player["seat"]
        head = "【上次輸出違規】"
        unspoken = unspoken or []
        groups = seat_groups(text)
        # 自己報出的（或自己驗到的）查殺對象：預言家就是要號召大家投他，即使他還沒發言
        own_kills = {t for t, r in parse_checks(text) if r == "狼人"}
        if player["role"] == "seer":
            own_kills |= set(self.seer_results(player, "狼人"))
        own_kills |= {t for t, r in player.get("claimed_checks", []) if r == "狼人"}
        claimed_kills = set(self.claimed_check_info()[2].keys())   # 任何預言家（宣稱）查殺的對象

        # 1. 投自己（提到自己的座位號本身不擋，通過後會自動改寫成「我」）
        # （只擋「我…投自己」或句首省略主詞的投自己；「3號傾向投9號」這種描述別人投你的說法是正常的）
        if (re.search(rf"我[^。，；！？\d]{{0,6}}{VOTE_VERB}\s*(?<!\d){seat}\s*號", text)
                or re.search(rf"(?:^|[。！？；])\s*(?:今天|今日)?(?:我)?(?:傾向|打算|決定|會|想)?{VOTE_VERB}\s*(?<!\d){seat}\s*號", text)):
            return f"{head}你是 {seat} 號，卻說要投自己。請改成傾向投其他存活玩家。"

        # 2. 時間用語：放逐投票在白天
        if re.search(r"今晚[^。，；！？]{0,8}(?:投|放逐)", text):
            return f"{head}放逐投票是在白天進行，請說「今天投給X號」，不要說「今晚投」。"

        # 3. 狼王身份未公開前，不可使用「狼王」一詞
        if "狼王" in text and not self.wolf_king_revealed():
            return f"{head}狼王身份尚未公開，沒有人知道誰是狼王。請把「狼王」改成「狼人」，也不要暗示誰是狼王。"

        # 4. 狼人不可點名隊友
        for t in self.teammates_of(player):
            if re.search(rf"(狼王|狼人|同伴|隊友|狼隊).{{0,8}}(?<!\d){t}\s*號|(?<!\d){t}\s*號.{{0,8}}(狼王|狼人|同伴|隊友|狼隊)", text):
                return f"{head}你在發言中點名了狼隊友 {t} 號。狼人絕對不可暴露、確認或暗示隊友身份，請重寫且不要提及隊友與狼的關聯。"

        # 5. 神職沒被點名前不要亮牌（預言家、平民不受限；遺言與 PK 不受限）
        if mode == "白天發言":
            quiet = [r for r in claims_in(text) if r in QUIET_CLAIMS]
            m_role = quiet[0] if quiet else None
            silver_pressed = (
                m_role == "女巫" and player["role"] == "witch"
                and any(self.pressure_on(x) > 0 for x in self.state.get("witch_saved", []) if self.get_player(x)["alive"])
            )
            if m_role and self.pressure_on(seat) == 0 and not silver_pressed:
                return (f"{head}目前沒有任何人表示要放逐你，不需要公開「{m_role}」身份（亮牌只會被狼人針對）。"
                        "請不要說「我是女巫／獵人／騎士」，claim_role 填 null，像普通好人一樣發言。")

        if re.search(r"現在就跳|請[^。，；]{0,8}(?:先)?跳身[份分]|請[^。，；]{0,8}先發言|先跳出來", text):
            return f"{head}不要叫別人跳身份或先發言，請改成針對已發生的發言、票型或死訊表態。"

        if mode == "白天發言":
            # 5b. 不可把「他還沒輪到發言」當成投他的理由（任何一天都一樣）
            reason_seats = set()
            for nums, s0, e0 in groups:
                if re.search(NOSPEAK_WORDS, text[max(0, s0 - 12): e0 + 14]):
                    reason_seats.update(u for u in nums if u in unspoken)
            if reason_seats:
                for nums, s0, e0 in groups:
                    if set(nums) & reason_seats and re.search(VOTE_VERB + r"\s*$", text[max(0, s0 - 8): s0]):
                        return (f"{head}{sorted(reason_seats)[0]} 號只是還沒輪到發言，不能拿「尚未發言」當作投他的理由。"
                                "請根據已發生的發言、票型或死訊表態，或說今天打算棄票。")

            # 6. 最後一位發言者後面沒有人了，不能說「等後面的人發言再決定」
            if not unspoken and re.search(WAIT_FORWARD, text):
                return (f"{head}你是本輪最後一位發言者，之後沒有任何人要發言了。"
                        "請根據已經聽到的發言直接表態，不要說「等別人發言再決定」。")

            # 7. 第一天：不可把票投給尚未發言的人，也不可評論他們的發言
            if self.state["day"] == 1 and unspoken:
                if lean in unspoken and lean not in (own_kills | claimed_kills):
                    return (f"{head}{lean} 號今天還沒有發言，第一天你不可以把票投向尚未發言的人。"
                            "vote_lean 請填 null（打算棄票或資訊不足），或只選已發言的人。")
                for nums, s0, e0 in groups:
                    hit = [u for u in nums if u in unspoken and u not in (own_kills | claimed_kills)]
                    if not hit:
                        continue
                    if re.search(VOTE_VERB + r"\s*$", text[max(0, s0 - 8): s0]):
                        return (f"{head}{hit[0]} 號今天還沒有發言，你不可以說要投他。"
                                "資訊不足時請坦白說先聽後面、今天可能棄票。")
                    ctx = text[max(0, s0 - 6): e0 + 10]
                    if not any(k in ctx for k in NOT_YET_WORDS) and re.search(CRITIC_WORDS, ctx):
                        return (f"{head}{hit[0]} 號今天還沒有發言，你不可以評論他的語氣、態度或說法。"
                                "請只評論已發言的人，或坦白說資訊不足、先聽後面。")

        day = self.state["day"]

        # 10. 已出局者沒有投票權，遺言不可說自己要投誰／棄票
        if mode == "遺言" and re.search(
            r"我(?:今天|今日|會|打算|傾向|準備|想|也)(?:先|暫)?(?:投|棄票|不投)|打算棄票|(?:今天|今日)(?:我)?(?:先)?棄票|暫不投|傾向投|打算投|準備投|決定投", text
        ):
            return (f"{head}你已經出局，沒有投票權了，遺言不可以說自己要投誰或要棄票。"
                    "請改成說出你的資訊與最懷疑的人，並建議活著的人今天投誰。")

        if mode in ("白天發言", "PK發言"):
            has_abstain = says_abstain(text)
            # 11. 只有指定的日子可以棄票
            if has_abstain and day not in self.abstain_days:
                return f"{head}今天不能棄票，每個人都必須投一位。請明確說出你今天傾向投誰（理由不足也要選最可疑的一位）。"
            # 12. 不可同時說要投某人又說要棄票
            has_vote = lean is not None or any(
                re.search(VOTE_VERB + r"\s*$", text[max(0, s0 - 8): s0]) for _, s0, _ in groups
            )
            if has_abstain and has_vote:
                return (f"{head}你同時說了要投某人又說要棄票（包含「若證據不足就棄票」這種保底說法）。請二選一："
                        "要投就明確說投誰（vote_lean 填座位），要棄票就不要點名要投誰（vote_lean 填 null）。")

        # 13. 報驗預言家（真或悍跳）報出查殺後，必須號召全場今天投那個人
        if mode == "白天發言" and (player.get("claimed_role") == "預言家" or "預言家" in claims_in(text)):
            kills = {t for t, r in parse_checks(text) if r == "狼人"}
            if player["role"] == "seer":
                kills |= set(self.seer_results(player, "狼人"))
            kills |= {t for t, r in player.get("claimed_checks", []) if r == "狼人"}
            kills = {k for k in kills if k != seat and self.get_player(k)["alive"]}
            if kills and lean not in kills:
                k0 = sorted(kills)[0]
                return (f"{head}你報出了 {k0} 號是狼人（查殺），而他還活著，你必須明確號召全場今天投他，"
                        f"vote_lean 填 {k0}，不可以說棄票或投別人。")

        # 14. 已被用爛的詞
        for b in self.banned_words:
            if b and b in text:
                return f"{head}請不要使用「{b}」這個說法，換成你自己的話。"

        # 15. 講查驗結果必須先公開身份（不可半透露）
        if (re.search(r"(?:^|[，。；！？、])\s*(?:我)?(?:昨晚|昨夜|昨天晚上)?(?:我)?(?:驗|查)(?:了|到|過)?\s*\d+\s*號[^。；！？]{0,8}(?:好人|狼人|金水|查殺|狼)", text)
                and "預言家" not in claims_in(text) and player.get("claimed_role") != "預言家"):
            return (f"{head}你在講查驗結果，就必須先公開身份：「我是預言家，昨晚驗了X號，結果是…」。"
                    "不要說「根據系統紀錄」這種話；如果你不想跳身份，就完全不要提到任何查驗結果。")

        # 16. 不要用英文 Day1
        if re.search(r"\bDay\s*\d", text, re.I):
            return f"{head}請用「第一天」「第二天」，不要寫 Day1、Day2。"

        # 17. 不概述前面的人在做什麼、不跟前面的發言雷同
        if mode == "白天發言":
            if re.search(RECAP_PAT, text):
                return (f"{head}不要概述「前面的人都在等／觀望／棄票」，這沒有任何資訊量。"
                        "請直接說你自己的判斷：你對某位『已經發言的人』的具體說法有什麼疑問，或你今天的投票原則。")
            sim = (self.similar_to_recent(text, recent)
                   if self.state["day"] == 1 and not claims_in(text) and not parse_checks(text) else None)
            if sim:
                return (f"{head}你的發言和{'前面的人' if sim == '前面' else sim + ' 號'}幾乎一樣，沒有新內容。"
                        "請針對某個人的具體說法提出你自己的疑問或觀點。")

        # 18. 不同天的投票傾向改變不是矛盾
        for sent in re.split(r"[。！？；]", text):
            if (re.search(r"昨天|昨日|前一天|上一輪|第[一二三四五六七八九十\d]+天", sent)
                    and re.search(r"矛盾|前後不一|改口|變卦|反覆|搖擺", sent) and "投" in sent):
                return (f"{head}不同天的投票傾向改變不是矛盾（情勢變了，傾向自然會變）。"
                        "只有「同一天之內」自己說的話互相衝突才算矛盾。請換一個有根據的理由，或不要提這點。")

        # 19. 被預言家（宣稱）查殺時，必須正面回應、自證
        accusers = [a for a in self.claimed_check_info()[2].get(seat, []) if a != seat]
        if accusers and mode in ("白天發言", "遺言", "PK發言") and not re.search(
                r"預言家|查殺|報驗|悍跳|假的|冤枉|驗|查", text):
            return (f"{head}{accusers} 號（自稱預言家）報你是狼人（查殺）。你必須在發言中正面回應並自證，"
                    "例如質疑他是假預言家、說明你自己的立場與投票理由，不可以沉默或轉移話題。")

        # 20. 女巫不可半透露銀水
        if (player["role"] == "witch"
                and ("銀水" in text or re.search(r"我(?:昨晚|第[一二三四五六七八九十\d]+晚)?救(?:了|過)\s*\d+\s*號", text))
                and "女巫" not in claims_in(text)
                and player.get("claimed_role") != "女巫"):
            can_claim = self.pressure_on(seat) > 0 or any(
                self.pressure_on(x) > 0 for x in self.state.get("witch_saved", []) if self.get_player(x)["alive"])
            if can_claim:
                return (f"{head}你提到了銀水或自己救過人，這等於公開女巫身份。目前你（或你的銀水）被點名，可以跳身份：請明確說"
                        "「我是女巫，第N晚救了X號」，不要半遮半掩。")
            return (f"{head}你提到了銀水或自己救過人，這等於公開女巫身份。但現在沒有人點名你或你的銀水，不適合跳女巫（會被狼刀），"
                    "所以請完全不要提銀水、也不要提自己救過誰，像普通好人那樣只談你的懷疑對象與理由。")

        # 21. 「看好／信任／支持 X 號」又說要投他：投票是放逐，不是好感表達
        for sent in re.split(r"[。！？；]", text):
            for n in re.findall(r"(?:看好|信任|相信|支持|認同|站在)\s*(\d+)\s*號", sent):
                if (re.search(VOTE_VERB + r"\s*(?:他|她|該玩家)", sent)
                        or re.search(rf"{VOTE_VERB}\s*(?<!\d){n}\s*號", sent) or lean == int(n)):
                    return (f"{head}你說你看好／信任／支持 {n} 號，卻又說要投他。放逐投票是把人票出局，"
                            "不是表達好感；你看好的人不能投。請投你真正懷疑的人。")

        # 22. 不要為了避免平票或跟別人一致而投票；不要問全場抽象問題
        if mode in ("白天發言", "PK發言"):
            if re.search(r"避免平票|與\s*\d+(?:\s*[、,，和]\s*\d+)*\s*(?:號)?的?傾向一致|跟(?:著)?\s*\d+\s*號"
                         r"|為(?:了)?(?:維持|保持)[^。，；]{0,6}(?:一致|凝聚)", text):
                return f"{head}不要為了「避免平票」或「和某某傾向一致」而投票，請根據你自己的懷疑對象表態。"
            if re.search(r"請問(?:在場|場上|大家|每位|各位)", text):
                return f"{head}提問要指名、具體（問某一位已發言的人某個具體說法），不要問全場抽象問題。"
            # 投票不是試探工具
            for sent in re.split(r"[。！？；]", text):
                if re.search(VOTE_VERB, sent) and re.search(
                        r"(?:測試|試探|看看|觀察|逼出|檢驗|先看|驗證)[^。，；]{0,10}(?:反應|回應|回答|是否|能否|說法|表現)", sent):
                    return (f"{head}放逐投票是把人票出局，不是拿來試探反應。只投你真正懷疑的人，並說出具體理由"
                            "（他哪句話、哪次投票、哪個矛盾讓你懷疑），不要說「投他看看反應」。")

        # 23. 別人（或自己）過去投了誰，必須和票型紀錄一致
        wrong = self.check_vote_claims(player, text)
        if wrong:
            return f"{head}{wrong}"

        # 24. 唯一預言家的查殺：投查殺是正確的，不要質疑「為何投查殺」
        seers_k, _, kill_k = self.claimed_check_info()
        if len(seers_k) == 1:
            for t in kill_k:
                if re.search(rf"(?:為何|為什麼|為甚麼|怎麼|何以)[^。？！]{{0,12}}投(?:向|給)?\s*(?<!\d){t}\s*號"
                             rf"|投(?:向|給)?\s*(?<!\d){t}\s*號[^。]{{0,8}}(?:可疑|奇怪|矛盾)", text):
                    return (f"{head}{t} 號是唯一預言家報的查殺，投給他是正確的操作，不能拿來質疑別人。"
                            "真正該追問的是：沒有投他、或投了預言家的人。")

        # 25. 遺言與 PK：沒有投票權，不要說自己要投誰
        if mode in ("遺言", "PK發言") and re.search(
                r"我(?:的)?(?:今天|今日|會|打算|傾向|準備|想|也)(?:先|暫)?(?:投|棄票|不投)|我的傾向|打算棄票", text):
            who = "已經出局" if mode == "遺言" else "被平票進入 PK，PK 時沒有投票權"
            return (f"{head}你{who}，不可以說自己要投誰或棄票。"
                    + ("請說服其他人：為什麼不該投你，或另一位平票者哪裡可疑，並明確呼籲大家投另一位。" if mode == "PK發言"
                       else "請改成說出你的資訊與最懷疑的人，並建議活著的人今天投誰。"))

        # 26. 被別人點名要放逐時，必須正面辯解
        if mode == "白天發言":
            pressers = [x["seat"] for x in self.alive_players() if x["seat"] != seat and x.get("vote_lean") == seat]
            if pressers and not claims_in(text) and not any(a in nums for a in pressers for nums, _, _ in groups) and not re.search(
                    r"我不是|我是好人|我沒有|冤枉|不是狼|解釋|為什麼[^。，]{0,6}(?:投|懷疑|質疑)我|我的(?:投票|發言|理由|立場)|我(?:只是|並沒|並非)", text):
                return (f"{head}{pressers} 號已表示今天傾向放逐你，你必須正面辯解：說明你的立場與投票理由，"
                        "並指出他們理由的漏洞。不可以沉默或假裝沒看到。")

        # 27. 不可亂編「第一位／最後一位發言者」
        order = self.state.get("order_today") or []
        if order and mode in ("白天發言", "遺言", "PK發言"):
            for m in re.finditer(r"(\d+)\s*號[^。，；]{0,4}(?:作為|是|為)(?:今天|本輪)?(第一位|最後一位)發言", text):
                who = int(m.group(1))
                if who != (order[0] if m.group(2) == "第一位" else order[-1]):
                    return (f"{head}今天的發言順序是 {order}，{m.group(2)}發言的是 {order[0] if m.group(2) == '第一位' else order[-1]} 號，"
                            f"不是 {who} 號。請不要記錯或編造發言順序。")
            m = re.search(r"我(?:是|作為)(?:今天|本輪)?(第一位|最後一位)發言", text)
            if m and seat != (order[0] if m.group(1) == "第一位" else order[-1]):
                return f"{head}你不是{m.group(1)}發言的人（今天順序：{order}）。請不要編造發言順序。"

        # 28. 只有一位預言家時，好人不能投他、也不能投他報的金水
        if mode == "白天發言" and player["camp"] == "good" and player["role"] != "seer":
            prot, sseat = self.sole_seer_protected(player)
            if prot:
                hit = lean if lean in prot else None
                if hit is None:
                    for nums, s0, e0 in groups:
                        if set(nums) & prot and re.search(VOTE_VERB + r"\s*$", text[max(0, s0 - 8): s0]):
                            hit = sorted(set(nums) & prot)[0]
                            break
                if hit is not None:
                    return (f"{head}目前只有 {sseat} 號一位預言家跳出來，沒有人對跳。{hit} 號是他本人或他報的金水，"
                            "你不應該投他（除非你有強烈理由認為預言家是假的，但現在沒有對跳）。請改投查殺或其他可疑的人。")

        # 29. 狼人不可在發言中洩漏狼人才知道的事
        if player["camp"] == "wolf" and re.search(
                r"我不想暴露|避免暴露(?:自己|身份)|我們狼|狼隊|(?:我|我們)(?:是|作為)狼|身為(?:普通)?狼|作為(?:普通)?狼人|隊友"
                r"|(?:我|本人)(?:昨晚|昨夜)[^。，；]{0,6}(?:未|沒有|並未)?(?:參與|行動|出手|刀)", text):
            return (f"{head}你是狼人，發言中不可以說出狼人才知道的事"
                    "（例如「我不想暴露自己」「我們狼」「隊友」「我昨晚沒參與行動」）。請像一個普通好人那樣發言。")

        # 30. 不可斷定「只剩幾隻狼」（好人視角無法確定）
        for sent in re.split(r"[。！？；]", text):
            mm = re.search(r"(?:只|僅)?剩(?:下)?\s*([一二兩三123])\s*(?:名|隻|個|位)?\s*狼", sent)
            if mm and not re.search(r"可能|如果|若|最多|至少|推斷|或許|大概|假設", sent):
                n = {"一": 1, "二": 2, "兩": 2, "三": 3}.get(mm.group(1)) or int(mm.group(1))
                cap = self.max_wolves_remaining()
                if n != cap:
                    return (f"{head}你不能斷定場上只剩 {n} 隻狼。從公開資訊看，場上狼人最多還剩 {cap} 隻"
                            "（沒有公開翻牌的出局者身份都不確定）。請用「最多／可能」來表達推論。")

        # 31. 遺言格式
        if re.search(r"我是遺言者|作為(?:第一位)?遺言者", text):
            return f"{head}不要說「我是遺言者」。請直接說出你的資訊與最懷疑的人。"

        # 32. 預言家一晚只能驗一個人，沒有「驗人流程」可講
        if re.search(r"驗人流程|查驗流程|驗證流程|排除其他可能|如何排除|驗人細節", text):
            return (f"{head}預言家一晚只能驗一個人，沒有「驗人流程」或「排除其他可能」可以講，"
                    "拿這個當理由沒有意義。請改用他的報驗時機、後續行為、票型、有無對跳等具體依據。")

        # 33. 不可以「因為某人投了預言家的查殺」就懷疑他
        seers_r, _, kill_r = self.claimed_check_info()
        if len(seers_r) == 1:
            for t in kill_r:
                if re.search(rf"(?:因|因為|由於)[^。，；]{{0,10}}投(?:了|向|給)?\s*(?<!\d){t}\s*號"
                             rf"|投(?:了|向|給)?\s*(?<!\d){t}\s*號[^。，；]{{0,6}}(?:跟風|跟票|一致|多數)", text):
                    return (f"{head}{t} 號是唯一預言家報的查殺，投他是正確的操作，不能拿「他投了{t}號」當作懷疑的理由。"
                            "真正可疑的是沒有投查殺的人。")

        # 34. 唯一（可信）預言家的查殺還活著：好人的發言傾向必須是投他
        if mode == "白天發言" and player["camp"] == "good" and player["role"] != "seer" and lean is not None:
            seers_t, _, kill_t = self.claimed_check_info()
            alive_k = [t for t in kill_t if self.get_player(t)["alive"] and t != seat]
            if len(seers_t) == 1 and alive_k and lean not in alive_k:
                return (f"{head}目前唯一的預言家 {seers_t[0]['seat']} 號查殺了 {alive_k}，而他還活著。"
                        f"好人應該跟著投他；你想投 {lean} 號，除非有對跳、明顯矛盾等強理由，否則請改投查殺對象。")

        # 35. 女巫沒救過人，就沒有銀水
        if player["role"] == "witch" and "銀水" in text and not self.state.get("witch_saved"):
            return f"{head}你沒有救過任何人，沒有銀水。請不要提銀水，只說你真實發生過的事（例如第一夜被刀、不能自救、有沒有用毒）。"

        # 36. 已出局者的遺言：藥已經用不了，不要說「待需要時再用」
        if mode == "遺言" and re.search(
                r"(?:毒藥|解藥)[^。]{0,8}(?:尚未使用|還沒用|沒用)|(?:手中|手上)(?:還)?有[^。]{0,4}(?:毒藥|解藥)|待[^。，；]{0,8}(?:再)?(?:行動|使用)", text):
            return (f"{head}你已經出局，藥再也用不了了，不要說「尚未使用」「待需要時再行動」。"
                    "請直接交代：你昨晚發生了什麼、你救過誰、毒了誰、你最懷疑誰。")

        # 8. 預言家不可懷疑自己的金水
        if player["role"] == "seer" and lean in self.seer_results(player, "好人"):
            return f"{head}{lean} 號是你驗出的好人（金水），你不可能傾向放逐他。請改選其他人，或填 null。"

        # 9. 狼人不把票投向隊友
        if lean is not None and lean in self.teammates_of(player):
            return f"{head}你傾向放逐的 {lean} 號是你的隊友，狼人不應把票投向隊友。請改選好人，或填 null。"

        return ""

    def situation_hint(self, player: Dict[str, Any]) -> str:
        """依場上情勢給 AI 的額外提醒（預言家該報驗、狼人可悍跳）。"""
        hints: List[str] = []
        seat = player["seat"]
        day = self.state["day"]
        others_seer = self.claimed_seers(exclude=seat)

        if player["role"] == "seer":
            results = player.get("check_results", {})
            if player.get("claimed_role") == "預言家":
                if results:
                    hints.append("【情勢提醒】你已跳預言家，今天請延續報驗，如實說出所有查驗結果（含昨晚新的一筆）。")
            elif others_seer:
                hints.append(
                    f"【情勢提醒】{others_seer} 號已自稱預言家，但你才是真預言家。你必須立刻跳出來對跳，"
                    "說「我是預言家，昨晚驗了X號，結果是…」並如實報出你所有的查驗結果，同時指出對方可能是狼人悍跳。"
                )
            elif results and (day >= 2 or any(c == "狼人" for c in results.values())):
                hints.append(
                    "【情勢提醒】你手上已有查驗結果，現在是跳預言家報驗的好時機："
                    "說「我是預言家，昨晚驗了X號，結果是好人／狼人」，讓好人有資訊可用。"
                )

        if player["role"] == "witch" and player.get("claimed_role") != "女巫":
            pressed = [x for x in self.state.get("witch_saved", [])
                       if self.get_player(x)["alive"] and self.pressure_on(x) > 0]
            if pressed:
                hints.append(
                    f"【情勢提醒】你救過的 {pressed} 號（銀水，一定是好人）正被人點名要放逐。"
                    f"你可以認真考慮跳女巫報銀水保他：說「我是女巫，第N晚救了{pressed[0]}號」；也要權衡跳身份後會被狼人針對。")

        if player["camp"] == "wolf" and others_seer and player.get("claimed_role") != "預言家":
            mates_claimed = any(self.get_player(t).get("claimed_role") == "預言家" for t in self.teammates_of(player))
            if mates_claimed:
                hints.append("【情勢提醒】你的隊友已經跳預言家悍跳。你要配合他：發言支持他的查驗與立場、質疑對跳的預言家（他其實是真預言家），"
                             "今天投對跳者，不要棄票、也不要保持沉默；但絕對不要說出你們是隊友。")
            if not mates_claimed:
                hints.append(
                    f"【情勢提醒】{others_seer} 號已跳預言家。狼隊通常會安排一人悍跳預言家對抗；"
                    "若你選擇悍跳，必須說「我是預言家，昨晚驗了X號」，且不可把隊友報成查殺。你的隊友尚未跳預言家，所以不會有重複悍跳的問題。"
                )
        pressers = [x["seat"] for x in self.alive_players() if x["seat"] != seat and x.get("vote_lean") == seat]
        if pressers:
            hints.append(
                f"【情勢提醒】{pressers} 號表示今天傾向放逐你。請正面辯解：說明你自己的立場與投票理由，指出他們理由的漏洞，"
                "讓大家看到你像好人；不要沉默，也不要只是附和他們。提到自己時請用「我」。")
        if player["camp"] == "good" and player["role"] != "seer":
            seers_h, gold_h, kill_h = self.claimed_check_info()
            if len(seers_h) == 1 and seers_h[0]["seat"] != seat:
                hints.append(
                    f"【情勢提醒】目前只有 {seers_h[0]['seat']} 號一位預言家跳出來報驗：金水 {sorted(gold_h)}、查殺 {sorted(kill_h)}。"
                    "沒有人對跳，好人應該相信他：不投金水、也不投他本人，要投查殺或其他可疑的人。")
        accusers = [a for a in self.claimed_check_info()[2].get(seat, []) if a != seat]
        if accusers:
            alive_note = "（他已出局）" if not all(self.get_player(a)["alive"] for a in accusers) else ""
            tone = "你是狼人，要像被冤枉的好人那樣理直氣壯地反駁。" if player["camp"] == "wolf" else "你是好人，要清楚地辯解。"
            hints.append(
                f"【情勢提醒】{accusers} 號（自稱預言家）{alive_note}報你是狼人（查殺）。你必須在發言中正面回應並自證："
                "(1) 質疑他是假預言家（例如報驗時機、是否有人對跳、他報驗後的行為）；(2) 說明你自己的立場和你的投票理由；"
                f"(3) 請大家依邏輯判斷真偽。不可沉默或轉移話題。{tone}")
        return "\n".join(hints)

    def seer_fallback(self, player: Dict[str, Any]) -> Optional[Tuple[str, Optional[int]]]:
        """真預言家的發言多次被擋時，用罐頭報驗，確保查驗資訊一定送得出去。"""
        if player["is_human"] or player["role"] != "seer" or not player.get("check_log"):
            return None
        parts = ["我是預言家。"]
        kills: List[int] = []
        for n, t, r in player["check_log"]:
            parts.append(f"我第{n}晚驗了{t}號，結果是{r}。")
            if r == "狼人" and self.get_player(t)["alive"]:
                kills.append(t)
        if kills:
            parts.append(f"{kills[0]}號是狼人，今天請大家投{kills[0]}號。")
        return "".join(parts), (kills[0] if kills else None)

    def speak(self, player: Dict[str, Any], mode: str, recent_speeches: str,
              unspoken: Optional[List[int]] = None) -> str:
        if player["is_human"]:
            print(f"\n--- 輪到你（{player['seat']} 號・{player['role_cn']}）進行【{mode}】 ---")
            if player["known_info"]:
                print("你的已知資訊：", " / ".join(player["known_info"]))
            if self.state["public_digest"]:
                print("目前局勢摘要：", self.state["public_digest"])
            text = input("請輸入你的發言：").strip()
            if not text:
                text = f"{player['seat']} 號先過麥，觀察一下場上局勢。"
            self.log(f"[{mode}] {player['seat']} 號（你）：{text}")
            self.state["history"].append(f"第{self.state['day']}天 {mode} - {player['seat']}號：{text}")
            self.state["stage_speeches"].append(f"{player['seat']}號（{mode}）：{text}")
            self.record_claim(player, text)
            return text

        seat = player["seat"]
        alive = self.alive_seats()
        warn = ""
        out: Dict[str, Any] = {}
        speech = ""
        lean: Optional[int] = None
        for _ in range(3):   # 違規時最多重寫兩次
            out = generate_ai_speech(
                player=player,
                state=self.state,
                speech_mode=mode,
                recent_speeches=recent_speeches,
                model=self.model,
                temperature=self.temperature,
                angle=self.pick_angle(),
                max_chars=self.speech_max_chars,
                banned_phrases=self.banned_words,
                teammates=self.teammates_of(player),
                extra_warning=warn,
                unspoken_seats=unspoken or [],
                hint=self.situation_hint(player),
            )
            speech = out["speech"]
            claim = out.get("claim_role")
            if claim in self.VALID_CLAIMS and claim not in claims_in(speech):
                speech = f"我是{claim}，" + speech   # 跳身份必須明確說出「我是XXX」
            lean = self._parse_lean(out.get("vote_lean"), seat, alive)
            warn = self.validate_speech(player, speech, lean=lean, unspoken=unspoken, mode=mode, recent=recent_speeches)
            if warn:
                self.log_secret(f"{seat}號發言被擋（{mode}）：{warn.replace('【上次輸出違規】', '')}｜原文：{speech}")
            if not warn:
                break
        if warn:
            rep_text = self.try_repair(speech)
            if rep_text != speech and len(rep_text) >= 15:
                w2 = self.validate_speech(player, rep_text, lean=lean, unspoken=unspoken, mode=mode, recent=recent_speeches)
                if not w2:
                    self.log_secret(f"{seat}號發言已自動修正（刪除違規子句）：{rep_text}")
                    speech, warn = rep_text, ""
        if warn:
            fb = self.seer_fallback(player) if mode in ("白天發言", "遺言") else None
            if fb:
                speech, lean = fb
            else:
                lean = None
                pressers_fb = [x["seat"] for x in self.alive_players() if x["seat"] != seat and x.get("vote_lean") == seat]
                seers_fb, _, kill_fb = self.claimed_check_info()
                accusers_fb = [a for a in kill_fb.get(seat, []) if a != seat]
                alive_kill_fb = [t for t in kill_fb if self.get_player(t)["alive"] and t != seat]
                if accusers_fb and mode in ("白天發言", "遺言"):
                    speech = (f"{accusers_fb[0]}號說我是狼人，但這只是他的宣稱，沒有人能直接證實。"
                              "請看他報驗之後的行為、有沒有人對跳、以及票型，不要只因為一句查殺就投我。")
                elif (mode == "白天發言" and player["camp"] == "good" and player["role"] != "seer"
                      and len(seers_fb) == 1 and alive_kill_fb):
                    speech = (f"目前只有{seers_fb[0]['seat']}號一位預言家報驗，我相信他的查殺，今天投{alive_kill_fb[0]}號。")
                    lean = alive_kill_fb[0]
                elif mode == "白天發言" and pressers_fb:
                    speech = (f"{pressers_fb[0]}號說要投我，但我沒有看到具體證據。我是依公開資訊判斷的，"
                              "如果要投我，請指出我哪句話或哪次投票有矛盾。")
                elif mode == "遺言":
                    speech = "我的遺言沒有更多資訊，請大家根據已經公開的發言和票型自己判斷，小心被帶風向。"
                elif mode == "PK發言":
                    speech = "我沒有更多可補充的，請大家依今天的發言和票型決定。"
                elif mode == "白天發言" and not unspoken:
                    speech = "我沒有更多線索，今天會根據已經聽到的發言投票。"
                else:
                    speech = [
                        "目前資訊還不夠，我先聽完大家的發言再決定站邊。",
                        "我今天沒有特別強的懷疑對象，先聽完大家的說法，再用票型和矛盾來判斷。",
                        "還在整理線索，現在先不亂指人，等聽完後面的發言再表態。",
                        "目前沒看到足以投人的矛盾，我再觀察後面幾位的發言。",
                    ][seat % 4]
            out["inner_thought"] = "多次重寫仍違規，改用備用發言。"
        speech = self.strip_catchphrase(speech, player.get("persona", ""))
        speech = self.fix_self_refs(speech, seat)
        thought = out["inner_thought"]
        self.log(f"[{mode}] {seat} 號：{speech}", private_msg=f"{seat}號({player['role_cn']}) 決策筆記：{thought}")
        self.state["history"].append(f"第{self.state['day']}天 {mode} - {seat}號：{speech}")
        self.state["stage_speeches"].append(f"{seat}號（{mode}）：{speech}")
        self.record_claim(player, speech)

        if lean is not None:
            player["vote_lean"] = lean
        elif says_abstain(speech):
            player["abstain_intent"] = True   # 發言說今天不投，投票階段要保持一致
        return speech

    # ------------------------------------------------------------ elimination
    def decisive_winner(self) -> Optional[str]:
        w = self.check_winner()
        return w if w and "最大天數" not in w else None

    def eliminate_player(self, seat: int, cause: str, allow_last_words: bool = True, via_poison: bool = False) -> List[str]:
        p = self.get_player(seat)
        if not p["alive"]:
            return []
        p["alive"] = False
        if via_poison:
            p["poisoned"] = True

        events: List[str] = []
        # 夜間死亡只公佈「誰死了」，沒有人知道是被狼刀還是被毒；真實死因只寫進幕後紀錄
        shown_cause = "夜間死亡" if cause in NIGHT_CAUSES else cause
        msg = f"{seat} 號出局（死因：{shown_cause}）。"
        self.log(msg)
        if shown_cause != cause:
            self.log_secret(f"{seat} 號實際死因：{cause}")
        events.append(msg)
        self.state["history"].append(msg)
        self.add_fact(f"第{self.state['day']}天：{seat}號出局（{shown_cause}）。")
        if cause == "狼人襲擊":
            self.state.setdefault("night_killed", []).append(seat)

        # 勝負在每個人死亡的當下判定：若此刻某一方已達成勝利條件（例如屠邊：神職全滅），
        # 之後的遺言、獵人／狼王開槍都不再發動
        decided = self.decisive_winner()
        if decided:
            self.log(f"（勝負已定：{decided}）")
            return events

        # 遺言
        if allow_last_words:
            lw = self.speak(p, "遺言", f"{seat} 號因「{shown_cause}」出局，發表遺言。")
            events.append(f"{seat} 號遺言：{lw}")

        # 獵人／狼王技能（非女巫毒殺才可發動）
        if p["role"] in ("hunter", "wolf_king") and not via_poison:
            shoot_candidates = [x["seat"] for x in self.alive_players()]
            ai_shoot_cands = shoot_candidates
            if p["role"] == "hunter" and not p["is_human"]:
                seers_h, gold_h, _ = self.claimed_check_info()
                if len(seers_h) == 1:   # 不打唯一預言家驗為好人的人，也不打預言家本人
                    ai_shoot_cands = [x for x in shoot_candidates if x not in gold_h and x != seers_h[0]["seat"]] or shoot_candidates
            if shoot_candidates:
                if p["is_human"]:
                    shoot_ctx = f"你是{p['role_cn']}且未中毒出局，可選擇開槍帶走一名玩家（或選 0 不開槍）。"
                else:
                    shoot_ctx = (f"你是{p['role_cn']}，已確定出局，請開槍帶走你認為最有價值的一名玩家，不可放棄。"
                                 + self.check_claim_text(p)
                                 + ("獵人請優先考慮：被預言家查殺的人、對跳的假預言家、發言矛盾或票型異常（例如沒有跟投查殺）的人；"
                                    "不要打被唯一預言家驗為好人的人。" if p["role"] == "hunter" else
                                    "狼王請優先帶走已公開或自稱的神職（預言家、女巫、獵人、騎士）。"))
                target_k = self.choose_target(
                    actor=p,
                    action_type=f"{p['role']}_shoot",
                    candidates=ai_shoot_cands if not p["is_human"] else shoot_candidates,
                    context=shoot_ctx,
                    allow_zero=p["is_human"],
                )
                if not target_k:
                    self.log(f"{p['role_cn']} {seat} 號選擇不開槍。")
                if target_k and target_k in shoot_candidates:
                    s_msg = f"{p['role_cn']} {seat} 號開槍帶走了 {target_k} 號！"
                    self.log(s_msg)
                    events.append(s_msg)
                    self.add_fact(f"{p['role_cn']}{seat}號開槍帶走了{target_k}號。")
                    self.reveal(seat, p["role_cn"])
                    events.extend(self.eliminate_player(target_k, cause=f"{p['role_cn']}開槍", allow_last_words=False, via_poison=False))

        return events

    def choose_target(
        self,
        actor: Dict[str, Any],
        action_type: str,
        candidates: List[int],
        context: str = "",
        allow_zero: bool = False,
    ) -> Optional[int]:
        if not candidates:
            return None
        if actor["is_human"]:
            print(f"\n--- {actor['seat']} 號（{actor['role_cn']}）請進行決策：{action_type} ---")
            if context:
                print(context)
            print("可選座位：", candidates, ("（輸入 0 表示放棄）" if allow_zero else ""))
            while True:
                raw = input("請輸入目標座位數字：").strip()
                if raw.isdigit():
                    val = int(raw)
                    if allow_zero and val == 0:
                        return None
                    if val in candidates:
                        return val
                print("輸入無效，請重新輸入可選座位。")

        for _ in range(2):   # 回傳無效目標時重問一次
            dec = decide_ai_action(
                player=actor,
                state=self.state,
                action_type=action_type,
                candidates=candidates,
                extra_context=context,
                model=self.model,
                temperature=self.temperature,
                recent_speeches=self.stage_speech_text(),
            )
            raw_target = dec.get("target")
            try:
                t_int = int(raw_target) if raw_target is not None else None
            except (ValueError, TypeError):
                t_int = None
            if allow_zero and t_int == 0:
                self.last_reason = str(dec.get("_raw_reason") or "")
                self.log_secret(f"{actor['seat']}號({actor['role_cn']}) {action_type} → 棄票｜理由：{dec.get('_raw_reason')}")
                return None
            if t_int in candidates:
                self.last_reason = str(dec.get("_raw_reason") or "")
                self.log_secret(f"{actor['seat']}號({actor['role_cn']}) {action_type} → {t_int}號｜理由：{dec.get('_raw_reason')}")
                return t_int
        return None if allow_zero else random.choice(candidates)

    # ----------------------------------------------------------------- night
    def run_night(self) -> List[str]:
        self.state["phase"] = "night"
        self.state["stage_speeches"] = []   # 新的一輪開始，清空本輪發言
        self._used_angles = []
        for _p in self.state["players"]:
            _p["vote_lean"] = None
            _p["abstain_intent"] = False
        day = self.state["day"]
        self.log(f"\n🌙 第 {day} 夜降臨，請所有玩家閉眼...")
        events: List[str] = []

        # 1. 狼人行動（不會刀自己的隊友）
        wolves = [p for p in self.alive_players() if p["camp"] == "wolf"]
        wolf_target: Optional[int] = None
        if wolves:
            human_wolf = next((w for w in wolves if w["is_human"]), None)
            kill_cands = [p["seat"] for p in self.alive_players() if p["camp"] != "wolf"]
            actor = human_wolf or wolves[0]
            wolf_target = self.choose_target(
                actor=actor,
                action_type="wolf_kill",
                candidates=kill_cands,
                context="狼人陣營請選擇今晚要襲擊的目標座位（只能選好人）。",
            )
            if wolf_target is not None:
                self.log_secret(
                    f"狼人今晚選擇襲擊 {wolf_target} 號。",
                    show_to_human=bool(human_wolf),
                )

        # 2. 預言家查驗
        seer = next((p for p in self.alive_players() if p["role"] == "seer"), None)
        if seer:
            check_cands = [s for s in self.alive_seats() if s != seer["seat"]]
            fresh = [s for s in check_cands if s not in seer.get("checked", [])]
            check_cands = fresh or check_cands   # 盡量不重複查驗同一人
            if check_cands:
                target_c = self.choose_target(
                    actor=seer,
                    action_type="seer_check",
                    candidates=check_cands,
                    context="選擇一名玩家查驗其陣營（好人 / 狼人）。",
                )
                if target_c is not None:
                    tp = self.get_player(target_c)
                    seer.setdefault("checked", []).append(target_c)
                    seer.setdefault("check_results", {})[target_c] = tp["camp_cn"]
                    seer.setdefault("check_log", []).append([day, target_c, tp["camp_cn"]])
                    info_str = f"第{day}晚查驗 {target_c} 號為【{tp['camp_cn']}】"
                    seer["known_info"].append(info_str)
                    if seer["is_human"]:
                        print(f"【查驗結果】{info_str}")
                    self.log_secret(f"預言家 {seer['seat']} 號 -> {info_str}")

        # 3. 女巫行動
        witch = next((p for p in self.alive_players() if p["role"] == "witch"), None)
        save_applied = False
        poison_target: Optional[int] = None
        if witch:
            self_save_blocked = wolf_target == witch["seat"] and day in self.witch_no_self_save_nights
            if witch["is_human"]:
                print(f"\n--- 女巫（{witch['seat']} 號）夜晚行動 ---")
                print(f"今晚狼人襲擊目標：{wolf_target} 號；解藥剩餘：{self.state['witch_has_antidote']}；毒藥剩餘：{self.state['witch_has_poison']}")
                if self_save_blocked:
                    print("今晚被襲擊的是你自己，第一夜女巫不能自救。")
                if self.state["witch_has_antidote"] and wolf_target is not None and not self_save_blocked:
                    ans = input("是否使用解藥救人？(y/n)：").strip().lower()
                    if ans == "y":
                        save_applied = True
                        self.state["witch_has_antidote"] = False
                if not save_applied and self.state["witch_has_poison"]:
                    ans_p = input("是否使用毒藥？(y/n)：").strip().lower()
                    if ans_p == "y":
                        p_cands = [s for s in self.alive_seats() if s != witch["seat"]]
                        pt = self.choose_target(witch, "witch_poison", p_cands, context="選擇毒殺目標。", allow_zero=True)
                        if pt:
                            poison_target = pt
                            self.state["witch_has_poison"] = False
            else:
                dec = decide_ai_action(
                    player=witch,
                    state=self.state,
                    action_type="witch_action",
                    candidates=self.alive_seats(),
                    extra_context=(
                        f"今晚被狼刀目標：{wolf_target} 號；"
                        f"解藥可用：{self.state['witch_has_antidote']}；毒藥可用：{self.state['witch_has_poison']}。"
                        + ("今晚被刀的是你自己，第一夜女巫不能自救（系統會擋）。你今晚會死，毒藥留著也用不上，"
                           "可以考慮毒你最懷疑的人；但沒有明確懷疑對象就不要亂毒。"
                           if self_save_blocked else
                           "提醒：毒藥沒把握就 poison_target 填 null，不要亂毒。")
                    ),
                    model=self.model,
                    temperature=self.temperature,
                    recent_speeches=self.stage_speech_text(),
                )
                if dec.get("save") is True and self.state["witch_has_antidote"] and wolf_target is not None and not self_save_blocked:
                    save_applied = True
                    self.state["witch_has_antidote"] = False
                elif self.state["witch_has_poison"] and dec.get("poison_target") is not None:
                    try:
                        pt = int(dec["poison_target"])
                        silver = self.state.get("witch_saved", [])
                        # 毒藥限制（預設全部不限制，可用 poison_block_nights / poison_block_silver 開啟）
                        allowed = day not in self.poison_block_nights and not (self.poison_block_silver and pt in silver)
                        if pt in self.alive_seats() and pt != witch["seat"]:
                            if allowed:
                                poison_target = pt
                                self.state["witch_has_poison"] = False
                            else:
                                self.log_secret(f"女巫想毒 {pt} 號，但設定禁止（第{day}夜或銀水），本晚不用毒。")
                    except (ValueError, TypeError):
                        pass
            if (self_save_blocked and not witch["is_human"] and self.state["witch_has_poison"] and poison_target is None
                    and not self.poison_block_nights.count(day)):
                # 女巫今晚必死（第一夜被刀不能自救）：毒藥留著也用不上，必須選一個目標毒掉
                cands_p = [x for x in self.alive_seats() if x != witch["seat"]]
                if self.poison_block_silver:
                    cands_p = [x for x in cands_p if x not in self.state.get("witch_saved", [])] or cands_p
                pt_f = self.choose_target(
                    witch, "witch_poison", cands_p,
                    context=("你今晚必死（第一夜被刀不能自救），毒藥留著沒用，請選一位你最懷疑是狼人的人毒殺。"
                             "沒有明確線索時，選今天發言最可疑或最像狼的人。"))
                if pt_f is not None:
                    poison_target = pt_f
                    self.state["witch_has_poison"] = False
            if save_applied:
                self.state.setdefault("witch_saved", []).append(wolf_target)
                self.log_secret(f"女巫 {witch['seat']} 號使用解藥救了 {wolf_target} 號。")
            if poison_target is not None:
                self.log_secret(f"女巫 {witch['seat']} 號毒殺了 {poison_target} 號。")
            # 女巫的私密資訊：之後的發言與投票都要看得到（銀水、毒殺）
            if wolf_target is not None:
                if save_applied:
                    witch["known_info"].append(
                        f"第{day}晚狼人襲擊 {wolf_target} 號，你用解藥救了他（銀水）。本局狼人不會刀自己人，所以 {wolf_target} 號一定是好人。")
                else:
                    witch["known_info"].append(
                        f"第{day}晚狼人襲擊了 {wolf_target} 號"
                        + ("（就是你自己，第一夜不能自救）。" if self_save_blocked else "，你沒有救他。"))
            if poison_target is not None:
                witch["known_info"].append(f"第{day}晚你毒殺了 {poison_target} 號。")

        # 結算夜晚死亡
        night_deaths: List[Tuple[int, str, bool]] = []
        if wolf_target is not None and not save_applied:
            night_deaths.append((wolf_target, "狼人襲擊", False))
        if poison_target is not None and all(d[0] != poison_target for d in night_deaths):
            night_deaths.append((poison_target, "女巫毒殺", True))

        self.log(f"☀️ 第 {day} 天天亮了！")
        if not night_deaths:
            msg = f"第 {day} 夜是平安夜，無人死亡。"
            self.log(msg)
            events.append(msg)
            self.add_fact(f"第{day}夜是平安夜，無人死亡。")
        else:
            dead_seats_str = "、".join(f"{s} 號" for s, _, _ in night_deaths)
            msg = f"第 {day} 夜出局玩家：{dead_seats_str}。"
            self.log(msg)
            events.append(msg)
            for d_seat, cause, is_pois in night_deaths:
                events.extend(self.eliminate_player(d_seat, cause=cause, allow_last_words=(day == 1), via_poison=is_pois))

        return events

    # ---------------------------------------------------------- speaking order
    def build_speaking_order(self) -> List[int]:
        """沒有警長：每天白天依座位號由小到大發言。"""
        order = sorted(self.alive_seats())
        msg = f"發言順序：{' → '.join(str(x) for x in order)}。"
        self.log(msg)
        self.add_fact(f"第{self.state['day']}天{msg}")
        return order

    # --------------------------------------------------------------- day / vote
    def resolve_duel(self, knight: Dict[str, Any], target: int, events: List[str]) -> bool:
        """處理騎士決鬥。回傳 True 代表直接進入黑夜（決鬥成功）或遊戲已分勝負。"""
        self.state["knight_duel_used"] = True
        knight["claimed_role"] = "騎士"   # 決鬥會公開騎士身份
        tp = self.get_player(target)
        k = knight["seat"]
        if tp["camp"] == "wolf":
            d_msg = f"⚔️ 騎士 {k} 號決鬥 {target} 號成功！{target} 號是狼人出局，直接進入黑夜！"
            self.log(d_msg)
            events.append(d_msg)
            self.add_fact(f"騎士{k}號決鬥{target}號成功，{target}號是狼人。騎士身份公開。")
            self.reveal(k, "騎士")
            self.reveal(target, "狼人")
            events.extend(self.eliminate_player(target, cause="騎士決鬥", allow_last_words=True))
            return True
        d_msg = f"⚔️ 騎士 {k} 號決鬥 {target} 號失敗！{target} 號非狼人，騎士 {k} 號出局，照常進行發言與投票！"
        self.log(d_msg)
        events.append(d_msg)
        self.add_fact(f"騎士{k}號決鬥{target}號失敗，{target}號不是狼人。騎士{k}號身份公開。")
        self.reveal(k, "騎士")
        events.extend(self.eliminate_player(k, cause="騎士決鬥失敗", allow_last_words=True))
        return self.check_winner() is not None

    def confident_duel_target(self, knight: Dict[str, Any]) -> Optional[int]:
        """可信預言家（唯一者被揭穿對手為假、或夜裡被狼殺死者）報的查殺還活著 → 騎士應該決鬥他。"""
        seers, _, kill = self.claimed_check_info()
        night_killed = set(self.state.get("night_killed", []))
        exposed_fake = any(
            p.get("claimed_role") == "預言家" and self.state.get("revealed", {}).get(str(p["seat"])) in ("狼人", "狼王")
            for p in self.state["players"]
        )
        trusted = None
        if len(seers) == 1 and (exposed_fake or seers[0]["seat"] in night_killed):
            trusted = seers[0]
        elif len(seers) >= 2:
            nk = [x for x in seers if x["seat"] in night_killed]
            if len(nk) == 1:
                trusted = nk[0]
        if trusted is None:
            return None
        targets = [t for t, by in kill.items()
                   if trusted["seat"] in by and t != knight["seat"] and self.get_player(t)["alive"]]
        return targets[0] if targets else None

    def try_knight_duel(self, knight: Dict[str, Any], events: List[str]) -> bool:
        """騎士在『自己的發言回合』結束後可發動決鬥。回傳 True 代表白天直接結束。"""
        if knight["role"] != "knight" or not knight["alive"] or self.state["knight_duel_used"]:
            return False
        duel_cands = [s for s in self.alive_seats() if s != knight["seat"]]
        target_d: Optional[int] = None
        if knight["is_human"]:
            ans = input(f"你是騎士（{knight['seat']} 號），發言完畢，是否發動決鬥？(y/n)：").strip().lower()
            if ans == "y":
                target_d = self.choose_target(knight, "knight_duel", duel_cands, context="選擇決鬥目標。")
        else:
            conf = self.confident_duel_target(knight)
            if conf is not None:
                target_d = conf   # 可信預言家的查殺還活著：直接決鬥
                self.log_secret(f"騎士 {knight['seat']} 號依可信預言家的查殺，決鬥 {conf} 號。")
            else:
                # AI 騎士：第一天沒有任何資訊時不考慮決鬥，除非場上已有人跳預言家可供對照
                if self.state["day"] < 2 and not self.claimed_seers(exclude=knight["seat"]):
                    return False
                lean = knight.get("vote_lean")
                dec = decide_ai_action(
                    player=knight,
                    state=self.state,
                    action_type="knight_duel",
                    candidates=duel_cands,
                    extra_context=(
                        "現在是你的發言回合，你剛發言完畢。每局限一次：決鬥中狼人則狼人出局、白天結束直接入夜；決鬥錯人則你自己出局（等於送掉一個神職）。"
                        f"你今天傾向放逐的對象：{lean if lean else '尚無'}。沒有相當把握就不要決鬥。"
                    ),
                    model=self.model,
                    temperature=self.temperature,
                    recent_speeches=self.stage_speech_text(),
                )
                if dec.get("duel") is True and dec.get("target") is not None:
                    try:
                        td = int(dec["target"])
                    except (ValueError, TypeError):
                        td = None
                    if td in duel_cands:
                        target_d = td
        if target_d:
            return self.resolve_duel(knight, target_d, events)
        return False

    def try_wolf_king_explode(self, upcoming: int, is_last: bool, events: List[str]) -> bool:
        """狼王可在白天發言期間自爆：公開身份、開槍帶走一人，白天結束直接入夜。"""
        wk = next((p for p in self.alive_players() if p["role"] == "wolf_king"), None)
        if not wk:
            return False
        check_now = (
            wk["is_human"]
            or wk["seat"] == upcoming
            or is_last
            or bool(self.config.get("wolf_king_ai_check_each_turn", False))
        )
        if not check_now:
            return False
        if wk["is_human"]:
            ans = input(f"（你是狼王）即將由 {upcoming} 號發言，是否現在自爆翻牌並帶走一人？(y/N)：").strip().lower()
            explode = ans == "y"
        else:
            # AI 狼王：沒有被逼到牆角就不自爆（被多人點名／場上有預言家／殘局）
            heat = self.pressure_on(wk["seat"])
            seer_alive = bool(self.claimed_seers(exclude=wk["seat"]))
            late = len(self.alive_players()) <= 5
            if not (heat >= 2 or seer_alive or late):
                return False
            dec = decide_ai_action(
                player=wk,
                state=self.state,
                action_type="wolf_king_explode",
                candidates=[s for s in self.alive_seats() if s != wk["seat"]],
                extra_context=(
                    f"白天發言進行中，下一位發言者是 {upcoming} 號。目前有 {heat} 人表示要放逐你；"
                    f"場上{'已有' if seer_alive else '沒有'}人跳預言家；存活 {len(self.alive_players())} 人。"
                    "沒有被逼到絕境就不要自爆。"
                ),
                model=self.model,
                temperature=self.temperature,
                recent_speeches=self.stage_speech_text(),
            )
            explode = dec.get("explode") is True
        if not explode:
            return False
        msg = f"💥 狼王 {wk['seat']} 號自爆翻牌！白天結束，直接進入黑夜。"
        self.log(msg)
        events.append(msg)
        self.reveal(wk["seat"], "狼王")
        self.add_fact(f"狼王{wk['seat']}號自爆，身份公開為狼王，將開槍帶走一人，白天結束直接入夜（無放逐投票）。")
        events.extend(self.eliminate_player(wk["seat"], cause="狼王自爆", allow_last_words=False))
        return True

    # ------------------------------------------------------------------ voting
    def forced_kill_targets(self, voter: Dict[str, Any], pool: List[int]) -> List[int]:
        """只有一位預言家跳出時，AI 好人必須在他報的（存活）查殺之中投票。"""
        if voter["is_human"]:
            return []
        if voter["camp"] == "good":   # 有人公開承認自己是狼：直接投他
            conf = [x["seat"] for x in self.alive_players()
                    if x.get("confessed") and x["camp"] == "wolf" and x["seat"] in pool and x["seat"] != voter["seat"]]
            if conf:
                return conf
        alive_claim = [p["seat"] for p in self.alive_players() if p.get("claimed_role") == "預言家"]
        if voter["role"] == "seer" and voter.get("claimed_role") == "預言家":
            kills = [t for t in self.seer_results(voter, "狼人") if t in pool and self.get_player(t)["alive"]]
            others = [x for x in alive_claim if x != voter["seat"] and x in pool]
            return kills or others   # 真預言家：投自己驗到的狼，否則投對跳者
        if voter["camp"] == "wolf":
            mates = self.teammates_of(voter)
            if any(self.get_player(t)["alive"] and self.get_player(t).get("claimed_role") == "預言家" for t in mates):
                # 隊友悍跳預言家：另一位自稱預言家的人就是真預言家，狼隊要一起投他
                return [x for x in alive_claim if x not in mates and x != voter["seat"] and x in pool]
            return []
        if voter["camp"] != "good" or voter["role"] == "seer":
            return []
        others = [x for x in alive_claim if x != voter["seat"] and x in pool]
        if len(alive_claim) >= 2 and others:
            return others   # 預言家對跳：好人必須在對跳者之間選邊，不可棄票
        seers, _, kill = self.claimed_check_info()
        if len(seers) != 1 or seers[0]["seat"] == voter["seat"]:
            return []
        return [t for t in kill if t in pool and t != voter["seat"] and self.get_player(t)["alive"]]

    def vote_candidates(self, voter: Dict[str, Any], pool: List[int]) -> List[int]:
        """決定這位投票者可以投誰。AI 的『已知資訊』會反映在候選名單上。"""
        cands = [s for s in pool if s != voter["seat"]]
        if voter["is_human"]:
            return cands
        if voter["role"] == "seer":   # 預言家不會投自己的金水
            gold = set(self.seer_results(voter, "好人"))
            cands = [s for s in cands if s not in gold] or cands
        if voter["camp"] == "good" and voter["role"] != "seer":
            seers, gold, _ = self.claimed_check_info()
            if len(seers) == 1 and seers[0]["seat"] != voter["seat"]:
                # 只有一位預言家跳出：好人不投他本人、也不投他報的金水
                cands = [s for s in cands if s not in gold and s != seers[0]["seat"]]
        if voter["role"] == "witch":   # 女巫不投自己的銀水
            silver = set(self.state.get("witch_saved", []))
            cands = [s for s in cands if s not in silver] or cands
        if voter["camp"] == "wolf":
            # 唯一預言家查殺了狼隊的人：被查殺者可以反擊，其他狼人不要集體攻擊預言家（會讓狼隊一起現形）
            seers_w, _, kill_w = self.claimed_check_info()
            wolf_seats = {x["seat"] for x in self.state["players"] if x["camp"] == "wolf"}
            if (len(seers_w) == 1 and seers_w[0]["seat"] != voter["seat"]
                    and any(t in wolf_seats for t in kill_w) and voter["seat"] not in kill_w):
                cands = [s for s in cands if s != seers_w[0]["seat"]] or cands
            # 沒有足夠的好人也想投預言家時，狼人不要獨自（或只有狼）投他，這種「異型票」一看就是狼
            if len(seers_w) == 1 and seers_w[0]["seat"] != voter["seat"] and voter["seat"] not in kill_w:
                sseat = seers_w[0]["seat"]
                good_on_seer = sum(1 for x in self.alive_players()
                                   if x["camp"] == "good" and x.get("vote_lean") == sseat)
                if good_on_seer < 2:
                    cands = [s for s in cands if s != sseat] or cands
        if voter["camp"] == "wolf":   # 狼人不投隊友
            mates = set(self.teammates_of(voter))
            cands = [s for s in cands if s not in mates] or cands
        return cands

    def run_vote_round(
        self,
        voters: List[Dict[str, Any]],
        pool: List[int],
        label: str,
        ctx_base: str,
        use_lean: bool,
        allow_abstain: bool = True,
    ) -> Tuple[Dict[int, float], List[str]]:
        """所有人同時投票（先收集、後揭曉）。回傳 (得票表, 明細)。"""
        ballots: Dict[int, int] = {}
        for v in voters:
            forced = self.forced_kill_targets(v, pool)   # 唯一預言家的查殺：好人必須投
            cands = forced or self.vote_candidates(v, pool)
            if not cands:
                ballots[v["seat"]] = None   # 沒有合理的投票對象 → 棄票
                continue
            can_abstain = allow_abstain and not forced
            if not v["is_human"] and not forced and use_lean and allow_abstain:
                _, _, km0 = self.claimed_check_info()
                kill_alive0 = [t for t in km0 if t in pool and t != v["seat"] and self.get_player(t)["alive"]]
                n_abs = sum(1 for x in voters if x.get("abstain_intent"))
                if not kill_alive0:
                    if v.get("abstain_intent") and not v.get("vote_lean"):
                        # 發言說今天不投 → 投票就棄票（沒有新的查殺資訊時）
                        ballots[v["seat"]] = None
                        self.log_secret(f"{v['seat']}號依自己的發言意圖棄票。")
                        continue
                    if v["camp"] == "wolf" and n_abs >= max(3, (len(voters) + 1) // 2):
                        # 全場多數都說要棄票：狼人也棄票，否則「只有狼人投票」是一眼可見的異型票
                        ballots[v["seat"]] = None
                        self.log_secret(f"{v['seat']}號(狼人)跟著全場多數棄票，避免異型票。")
                        continue
            ctx = ctx_base + self.check_claim_text(v)
            if not v["is_human"] and v["camp"] == "wolf" and not forced and use_lean:
                # 狼人票型要像好人：多數人已鎖定某人時跟票（隊友要被票出去時偶爾倒鉤），避免獨自投非主流目標
                hooked = False
                seers_h, _, kill_h = self.claimed_check_info()
                if len(seers_h) == 1 and seers_h[0]["seat"] != v["seat"]:
                    tg = [t for t in kill_h if t in pool and t != v["seat"] and self.get_player(t)["alive"]]
                    # 唯一預言家查殺了某人，全場幾乎一定會投他：不投的人會被一眼認出是狼（沒投查殺的人名單）→ 多數時候跟票（倒鉤）
                    if tg and random.random() < 0.7:
                        cands, can_abstain, hooked = tg, False, True
                        ctx += (f"你是狼人。唯一預言家查殺了 {tg}，全場幾乎一定會投他，沒投的人會被當成狼。"
                                f"為了不被認出，今天請跟票投 {tg}（倒鉤）。")
                counts = {} if hooked else self.lean_counts()
                if counts:
                    top, cnt = max(counts.items(), key=lambda kv: kv[1])
                    need = max(3, (len(voters) + 1) // 2 - 1)
                    if cnt >= need and top != v["seat"] and top in pool:
                        mates = set(self.teammates_of(v))
                        if random.random() < (0.5 if top in mates else 0.8):
                            cands = [top]
                            can_abstain = False
                            ctx += (f"你是狼人，目前發言中已有 {cnt} 人傾向投 {top} 號。為了避免票型異常、讓人一眼看出狼，"
                                    f"今天請跟隨多數投 {top} 號。")
            if forced:
                if v["camp"] == "wolf":
                    ctx += (f"你的隊友已跳預言家悍跳，你必須配合他，投對跳的預言家 {forced}（他是真預言家），不可棄票。")
                else:
                    ctx += (f"系統限制：你只能在 {forced} 之中投票，不可棄票（原因：預言家查殺，或預言家對跳時好人必須選邊投其中一位）。"
                            "請依發言判斷哪一位最像假預言家。")
            elif use_lean and can_abstain and v.get("abstain_intent") and not v.get("vote_lean"):
                ctx += "你發言時表示今天不投／棄票，請保持一致：target 填 0，除非出現讓你改變主意的新資訊。"
            lean = v.get("vote_lean") if use_lean else None
            if lean in cands:
                ctx += f"你今天發言時表示傾向投 {lean} 號，除非出現新資訊，請與自己的發言保持一致。"
            tgt = self.choose_target(
                actor=v, action_type="vote", candidates=cands, context=ctx, allow_zero=can_abstain
            )
            # 理由把投票當成「表達好感／凝聚共識／避免平票」→ 再問一次
            if (not v["is_human"] and not forced and tgt is not None
                    and re.search(POSITIVE_REASON, self.last_reason or "")
                    and not re.search(NEGATIVE_REASON, self.last_reason or "")):
                tgt = self.choose_target(
                    actor=v, action_type="vote", candidates=cands, allow_zero=can_abstain,
                    context=ctx + "【再確認】投票是把人放逐出局，不能因為覺得他穩健、可信、看好，或為了凝聚共識、避免平票而投他。"
                                  "請投你最懷疑是狼人的人；若今天可以棄票而你真的沒有懷疑對象，就棄票。",
                )
            if (not v["is_human"] and not forced and tgt is not None
                    and re.search(TEST_REASON, self.last_reason or "")):
                tgt = self.choose_target(
                    actor=v, action_type="vote", candidates=cands, allow_zero=can_abstain,
                    context=ctx + "【再確認】放逐是把人票出局，不是試探工具。請只根據具體證據"
                                  "（他哪句話、哪次投票、哪個矛盾）投你真正懷疑的人。",
                )
            _, _, _km = self.claimed_check_info()
            new_kill_info = any(t in cands for t in _km)   # 有新的查殺資訊時，不用強迫維持原本的發言傾向
            if (not v["is_human"] and not forced and not new_kill_info
                    and lean in cands and tgt is not None and tgt != lean):
                # 發言說投A、票卻投B：再確認一次（「更多人指向某人」不算新證據）
                tgt = self.choose_target(
                    actor=v, action_type="vote", candidates=cands, allow_zero=can_abstain,
                    context=ctx + f"【再確認】你發言時說傾向投 {lean} 號，但剛剛選了 {tgt} 號。"
                                  f"「更多人指向某人」不算新證據；若沒有新的具體證據，請維持 {lean} 號。",
                )
            ballots[v["seat"]] = tgt

        # 票型紀錄（供檢查「別人投了誰」的說法是否正確）；0 代表棄票
        key = f"{self.state['day']}pk" if label.startswith("PK") else str(self.state["day"])
        self.state.setdefault("vote_log", {})[key] = {
            str(v["seat"]): (ballots.get(v["seat"]) or 0) for v in voters if v["seat"] in ballots
        }
        tally: Dict[int, float] = {s: 0.0 for s in pool}
        records: List[str] = []
        self.log(f"📣 {label}投票揭曉：")
        for v in voters:
            if v["seat"] not in ballots:
                continue
            target = ballots[v["seat"]]
            if target is None:
                records.append(f"{v['seat']}號→棄票")
                self.log(f"{v['seat']} 號棄票。")
                continue
            tally[target] += 1.0
            records.append(f"{v['seat']}號→{target}號")
            self.log(f"{v['seat']} 號投票給 {target} 號。")
        return tally, records

    def run_day_and_vote(self) -> List[str]:
        self.state["phase"] = "day"
        day = self.state["day"]
        events: List[str] = []

        # 白天發言：依座位號由小到大
        self.log(f"\n🗣️ 第 {day} 天白天發言開始")
        order = self.build_speaking_order()
        self.state["order_today"] = list(order)
        speech_buf: List[str] = []
        for idx, seat in enumerate(order):
            p = self.get_player(seat)
            if not p["alive"]:
                continue

            # 狼王自爆（每位玩家發言前都有機會），自爆後白天結束、直接入夜
            if self.try_wolf_king_explode(upcoming=seat, is_last=(idx == len(order) - 1), events=events):
                return events

            mode = "白天發言"
            unspoken = [s for s in order[idx + 1:] if self.get_player(s)["alive"]]
            line = self.speak(p, mode, "\n".join(speech_buf[-8:]), unspoken=unspoken)
            speech_buf.append(f"{seat} 號：{line}")
            events.append(f"{mode} {seat} 號：{line}")

            # 騎士只能在輪到自己發言的回合發動決鬥
            if self.try_knight_duel(p, events):
                return events

        # 第一輪投票
        self.log(f"\n🗳️ 第 {day} 天投票階段（所有人同時投票，不可投自己）")
        voters = self.alive_players()
        alive_all = self.alive_seats()
        can_abstain = day in self.abstain_days
        ctx = "請投票選出今天要放逐出局的玩家（所有人同時投票，你看不到別人的票；每人一票）。"
        if can_abstain:
            ctx += ("今天可以棄票（target 填 0）：只有在真的沒有任何懷疑對象時才棄票；"
                    "若預言家報了查殺、或你有明確的懷疑對象，就該投票，不要因為別人都棄票就跟著棄票。")
        else:
            ctx += "今天不能棄票，必須從可選座位中選一位最可疑的。"
        tally, records = self.run_vote_round(voters, alive_all, "", ctx, use_lean=True, allow_abstain=can_abstain)

        events.append("放逐投票明細：" + "、".join(records))
        shown = {s: c for s, c in tally.items() if c > 0}
        self.add_fact(
            f"第{day}天【白天放逐投票】（所有存活玩家各一票，可棄票）得票："
            f"{fmt_tally(shown) or '無人得票'}；明細：{'、'.join(records)}。"
        )
        # 預言家（宣稱）查殺的對象還活著時，記錄誰沒有投他（供後續推理）
        _, _, kill_map = self.claimed_check_info()
        for t, by in kill_map.items():
            if t in alive_all:
                for_t = {int(r.split("號")[0]) for r in records if r.endswith(f"→{t}號")}
                missed = [v["seat"] for v in voters if v["seat"] != t and v["seat"] not in for_t]
                self.add_fact(
                    f"第{day}天投票時，預言家（宣稱，報驗者 {by} 號）查殺的 {t} 號還活著。"
                    f"投給 {t} 號的人：{sorted(for_t)}；沒有投給 {t} 號的人：{missed}。")
        max_votes = max(tally.values()) if tally else 0.0
        if max_votes == 0:
            msg = "全員棄票，今日無人被放逐出局。"
            self.log(msg)
            events.append(msg)
            self.add_fact(f"第{day}天全員棄票，無人出局。")
            return events
        top_targets = [s for s, cnt in tally.items() if cnt == max_votes]

        if len(top_targets) == 1:
            banished = top_targets[0]
            b_msg = f"放逐投票結果 {fmt_tally(shown)}，【{banished} 號】最高票被放逐出局！"
            self.log(b_msg)
            events.append(b_msg)
            events.extend(self.eliminate_player(banished, cause="白天投票放逐", allow_last_words=True))
            return events

        # 平票：PK 發言 → 其餘玩家只在平票者之間重新投票
        tied = sorted(top_targets)
        tied_str = "、".join(f"{s}號" for s in tied)
        p_msg = f"⚖️ 放逐投票平票（{fmt_tally(shown)}），{tied_str} 進入 PK。"
        self.log(p_msg)
        events.append(p_msg)
        self.add_fact(f"第{day}天放逐投票平票，{tied_str}進入PK發言，再由其餘存活玩家只在平票者之間重新投票。")
        for s in tied:
            pk_line = self.speak(self.get_player(s), "PK發言", "\n".join(speech_buf[-8:]), unspoken=[])
            speech_buf.append(f"{s} 號（PK）：{pk_line}")
            events.append(f"PK發言 {s} 號：{pk_line}")

        pk_voters = [v for v in self.alive_players() if v["seat"] not in tied]
        if not pk_voters:
            msg = "所有存活玩家皆為平票者，無法重投，今日無人被放逐出局。"
            self.log(msg)
            events.append(msg)
            self.add_fact(f"第{day}天PK無人可投票，無人出局。")
            return events

        pk_ctx = f"平票 PK 重投：你只能在平票者 {tied} 之間選一位放逐，不能棄票。你看不到別人的票。"
        tally2, records2 = self.run_vote_round(pk_voters, tied, "PK ", pk_ctx, use_lean=True, allow_abstain=False)
        events.append("PK投票明細：" + "、".join(records2))
        shown2 = {s: c for s, c in tally2.items() if c > 0}
        self.add_fact(f"第{day}天【PK重投】得票：{fmt_tally(shown2) or '無人得票'}；明細：{'、'.join(records2)}。")
        max2 = max(tally2.values()) if tally2 else 0.0
        if max2 == 0:
            msg = "PK 投票全員棄票，今日無人被放逐出局。"
            self.log(msg)
            events.append(msg)
            self.add_fact(f"第{day}天PK重投全員棄票，無人出局。")
            return events
        top2 = [s for s, cnt in tally2.items() if cnt == max2]
        if len(top2) == 1:
            banished = top2[0]
            b_msg = f"PK 投票結果 {fmt_tally(shown2)}，【{banished} 號】被放逐出局！"
            self.log(b_msg)
            events.append(b_msg)
            events.extend(self.eliminate_player(banished, cause="PK後投票放逐", allow_last_words=True))
        else:
            msg = f"PK 投票再度平票 {fmt_tally(shown2)}，今日無人被放逐出局。"
            self.log(msg)
            events.append(msg)
            self.add_fact(f"第{day}天PK重投仍平票，無人出局。")
        return events

    # ------------------------------------------------------------------ digest
    def digest_stage(self, stage_events: List[str]) -> None:
        digest_res = digest_and_detect_contradictions(
            state=self.state,
            stage_events=stage_events,
            model=self.model,
            temperature=self.temperature,
        )
        self.state["public_digest"] = digest_res["public_digest"]
        self.state["contradictions"] = digest_res["contradictions"]
        self.log(
            f"\n📋 【局勢摘要更新】{self.state['public_digest']}",
            private_msg=f"目前矛盾偵測：{json.dumps(self.state['contradictions'], ensure_ascii=False)}",
        )
        self.save_state()

    # --------------------------------------------------------------------- run
    def run(self) -> None:
        self.setup_game()

        while True:
            self.state["day"] += 1

            night_events = self.run_night()
            self.digest_stage(night_events)
            winner = self.check_winner()
            if winner:
                self.state["winner"] = winner
                break

            day_events = self.run_day_and_vote()
            self.digest_stage(day_events)
            winner = self.check_winner()
            if winner:
                self.state["winner"] = winner
                break

        self.state["phase"] = "finished"
        self.game_over = True   # 此後 log 檔才會寫入幕後內容
        self.log("\n" + "=" * 60)
        self.log(f"🏁 遊戲結束！結果：{self.state['winner']}")
        self.log("【最終身份公開】")
        for p in self.state["players"]:
            status = "存活" if p["alive"] else "出局"
            mark = "（你）" if p["is_human"] else ""
            self.log(f"  - {p['seat']} 號{mark}：{p['role_cn']}（{p['camp_cn']}）｜{status}")
        self.log("=" * 60)
        self.save_state()

        self.log("\n📝 正在生成賽後趣味回顧...")
        review_text = generate_post_game_review(
            state=self.state,
            full_log_text=self.render_log(include_secret=True),
            model=self.model,
            temperature=self.temperature,
        )
        with open(self.review_path, "w", encoding="utf-8") as f:
            f.write(review_text + "\n")
        print("\n" + "=" * 60)
        print("🎉 賽後趣味回顧（已存檔至 " + self.review_path + "）")
        print("=" * 60)
        print(review_text)
