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
        angles = self.config.get("speech_angles") or DEFAULT_ANGLES
        unused = [a for a in angles if a not in self._used_angles]
        angle = random.choice(unused or angles)
        self._used_angles.append(angle)
        return angle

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

        wolf_seats = [i + 1 for i, r in enumerate(role_pool) if ROLE_META[r][1] == "狼人"]
        # 狼人彼此知道座位與身份（誰是狼王）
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
            "public_facts": [],      # 系統客觀事實（票數、死亡、身份宣稱…）
            "stage_speeches": [],    # 本輪（夜→白天）的實際發言，供投票決策使用
            "contradictions": [],
            "history": [],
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
        m = re.search(r"我是\s*(預言家|女巫|獵人|騎士|平民)", text)
        if m and player.get("claimed_role") != m.group(1):
            player["claimed_role"] = m.group(1)
            self.add_fact(f"第{self.state['day']}天{player['seat']}號公開自稱{m.group(1)}（僅為玩家宣稱，真偽未知）。")

    def teammates_of(self, player: Dict[str, Any]) -> List[int]:
        if player["camp"] != "wolf":
            return []
        return [x["seat"] for x in self.state["players"] if x["camp"] == "wolf" and x["seat"] != player["seat"]]

    def validate_speech(self, player: Dict[str, Any], text: str) -> str:
        """檢查發言是否違規；回傳警告文字（空字串代表通過）。"""
        seat = player["seat"]
        if re.search(rf"投(?:票)?(?:給|向)?\s*{seat}\s*號", text):
            return f"【上次輸出違規】你是 {seat} 號，卻說要投自己。請改成傾向投其他存活玩家，且不要用號碼稱呼自己。"
        for t in self.teammates_of(player):
            if re.search(rf"(狼王|狼人|同伴|隊友|狼隊).{{0,8}}{t}\s*號|{t}\s*號.{{0,8}}(狼王|狼人|同伴|隊友|狼隊)", text):
                return f"【上次輸出違規】你在發言中點名了狼隊友 {t} 號。狼人絕對不可暴露、確認或暗示隊友身份，請重寫且不要提及隊友與狼的關聯。"
        return ""

    def speak(self, player: Dict[str, Any], mode: str, recent_speeches: str) -> str:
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
        warn = ""
        out: Dict[str, Any] = {}
        speech = ""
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
                banned_phrases=self.config.get("banned_phrases", []),
                teammates=self.teammates_of(player),
                extra_warning=warn,
            )
            speech = out["speech"]
            claim = out.get("claim_role")
            if claim in self.VALID_CLAIMS and not re.search(rf"我是\s*{claim}", speech):
                speech = f"我是{claim}，" + speech   # 跳身份必須明確說出「我是XXX」
            warn = self.validate_speech(player, speech)
            if not warn:
                break
        if warn:
            speech = f"我是 {seat} 號，目前資訊還不夠，先聽完大家的發言再決定站邊。"
            out["inner_thought"] = "多次重寫仍違規，改用保守發言。"
            out["vote_lean"] = None
        thought = out["inner_thought"]
        self.log(f"[{mode}] {seat} 號：{speech}", private_msg=f"{seat}號({player['role_cn']}) 決策筆記：{thought}")
        self.state["history"].append(f"第{self.state['day']}天 {mode} - {seat}號：{speech}")
        self.state["stage_speeches"].append(f"{seat}號（{mode}）：{speech}")
        self.record_claim(player, speech)

        lean = None
        try:
            lean = int(out.get("vote_lean"))
        except (ValueError, TypeError):
            lean = None
        if lean in self.alive_seats() and lean != seat:
            player["vote_lean"] = lean
        return speech

    # ------------------------------------------------------------ elimination
    def eliminate_player(self, seat: int, cause: str, allow_last_words: bool = True, via_poison: bool = False) -> List[str]:
        p = self.get_player(seat)
        if not p["alive"]:
            return []
        p["alive"] = False
        if via_poison:
            p["poisoned"] = True

        events: List[str] = []
        msg = f"{seat} 號出局（死因：{cause}）。"
        self.log(msg)
        events.append(msg)
        self.state["history"].append(msg)
        self.add_fact(f"第{self.state['day']}天：{seat}號出局（{cause}）。")

        # 遺言
        if allow_last_words:
            lw = self.speak(p, "遺言", f"{seat} 號因「{cause}」出局，發表遺言。")
            events.append(f"{seat} 號遺言：{lw}")

        # 獵人／狼王技能（非女巫毒殺才可發動）
        if p["role"] in ("hunter", "wolf_king") and not via_poison:
            shoot_candidates = [x["seat"] for x in self.alive_players()]
            if shoot_candidates:
                if p["is_human"]:
                    shoot_ctx = f"你是{p['role_cn']}且未中毒出局，可選擇開槍帶走一名玩家（或選 0 不開槍）。"
                else:
                    shoot_ctx = f"你是{p['role_cn']}，已確定出局，請開槍帶走你認為最有價值的一名玩家，不可放棄。"
                target_k = self.choose_target(
                    actor=p,
                    action_type=f"{p['role']}_shoot",
                    candidates=shoot_candidates,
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
                return None
            if t_int in candidates:
                return t_int
        return None if allow_zero else random.choice(candidates)

    # ----------------------------------------------------------------- night
    def run_night(self) -> List[str]:
        self.state["phase"] = "night"
        self.state["stage_speeches"] = []   # 新的一輪開始，清空本輪發言
        self._used_angles = []
        for _p in self.state["players"]:
            _p["vote_lean"] = None
        day = self.state["day"]
        self.log(f"\n🌙 第 {day} 夜降臨，請所有玩家閉眼...")
        events: List[str] = []

        # 1. 狼人行動
        wolves = [p for p in self.alive_players() if p["camp"] == "wolf"]
        wolf_target: Optional[int] = None
        if wolves:
            human_wolf = next((w for w in wolves if w["is_human"]), None)
            alive_all = self.alive_seats()
            actor = human_wolf or wolves[0]
            wolf_target = self.choose_target(
                actor=actor,
                action_type="wolf_kill",
                candidates=alive_all,
                context="狼人陣營請選擇今晚要襲擊的目標座位。",
            )
            if wolf_target is not None:
                # 只有玩家本人是狼人時才看得到刀口；好人陣營玩家不會被洩漏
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
            if witch["is_human"]:
                print(f"\n--- 女巫（{witch['seat']} 號）夜晚行動 ---")
                print(f"今晚狼人襲擊目標：{wolf_target} 號；解藥剩餘：{self.state['witch_has_antidote']}；毒藥剩餘：{self.state['witch_has_poison']}")
                if self.state["witch_has_antidote"] and wolf_target is not None:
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
                        f"解藥可用：{self.state['witch_has_antidote']}；毒藥可用：{self.state['witch_has_poison']}"
                    ),
                    model=self.model,
                    temperature=self.temperature,
                    recent_speeches=self.stage_speech_text(),
                )
                if dec.get("save") is True and self.state["witch_has_antidote"] and wolf_target is not None:
                    save_applied = True
                    self.state["witch_has_antidote"] = False
                elif self.state["witch_has_poison"] and dec.get("poison_target") is not None:
                    try:
                        pt = int(dec["poison_target"])
                        if pt in self.alive_seats() and pt != witch["seat"]:
                            poison_target = pt
                            self.state["witch_has_poison"] = False
                    except (ValueError, TypeError):
                        pass
            if save_applied:
                self.log_secret(f"女巫 {witch['seat']} 號使用解藥救了 {wolf_target} 號。")
            if poison_target is not None:
                self.log_secret(f"女巫 {witch['seat']} 號毒殺了 {poison_target} 號。")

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
        tp = self.get_player(target)
        k = knight["seat"]
        if tp["camp"] == "wolf":
            d_msg = f"⚔️ 騎士 {k} 號決鬥 {target} 號成功！{target} 號是狼人出局，直接進入黑夜！"
            self.log(d_msg)
            events.append(d_msg)
            self.add_fact(f"騎士{k}號決鬥{target}號成功，{target}號是狼人。騎士身份公開。")
            events.extend(self.eliminate_player(target, cause="騎士決鬥", allow_last_words=True))
            return True
        d_msg = f"⚔️ 騎士 {k} 號決鬥 {target} 號失敗！{target} 號非狼人，騎士 {k} 號出局，照常進行發言與投票！"
        self.log(d_msg)
        events.append(d_msg)
        self.add_fact(f"騎士{k}號決鬥{target}號失敗，{target}號不是狼人。")
        events.extend(self.eliminate_player(k, cause="騎士決鬥失敗", allow_last_words=True))
        return self.check_winner() is not None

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
            dec = decide_ai_action(
                player=knight,
                state=self.state,
                action_type="knight_duel",
                candidates=duel_cands,
                extra_context="現在是你的發言回合，你剛發言完畢。每局限一次：決鬥中狼人則狼人出局、白天結束直接入夜；決鬥錯人則你自己出局。",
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
        """狼王可在白天發言期間隨時自爆：公開身份、開槍帶走一人，白天結束直接入夜。"""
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
            dec = decide_ai_action(
                player=wk,
                state=self.state,
                action_type="wolf_king_explode",
                candidates=[s for s in self.alive_seats() if s != wk["seat"]],
                extra_context=f"白天發言進行中，下一位發言者是 {upcoming} 號。你可以隨時自爆。",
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
        self.add_fact(f"狼王{wk['seat']}號自爆，身份公開為狼王，將開槍帶走一人，白天結束直接入夜（無放逐投票）。")
        events.extend(self.eliminate_player(wk["seat"], cause="狼王自爆", allow_last_words=False))
        return True

    def run_day_and_vote(self) -> List[str]:
        self.state["phase"] = "day"
        day = self.state["day"]
        events: List[str] = []

        # 白天發言：依座位號由小到大
        self.log(f"\n🗣️ 第 {day} 天白天發言開始")
        order = self.build_speaking_order()
        speech_buf: List[str] = []
        for idx, seat in enumerate(order):
            p = self.get_player(seat)
            if not p["alive"]:
                continue

            # 狼王可隨時自爆（每位玩家發言前都有機會），自爆後白天結束、直接入夜
            if self.try_wolf_king_explode(upcoming=seat, is_last=(idx == len(order) - 1), events=events):
                return events

            mode = "白天發言"
            line = self.speak(p, mode, "\n".join(speech_buf[-8:]))
            speech_buf.append(f"{seat} 號：{line}")
            events.append(f"{mode} {seat} 號：{line}")

            # 騎士只能在輪到自己發言的回合發動決鬥
            if self.try_knight_duel(p, events):
                return events

        # 投票放逐：所有人同時投票（先全部收集、不即時公開，最後一起揭曉）
        self.log(f"\n🗳️ 第 {day} 天投票階段（所有人同時投票，不可投自己）")
        voters = self.alive_players()
        alive_all = self.alive_seats()
        ballots: Dict[int, int] = {}
        for v in voters:
            cands = [s for s in alive_all if s != v["seat"]]   # 不可投自己
            ctx = "請投票選出今天要放逐出局的玩家（所有人同時投票，你看不到別人的票；每人一票）。"
            lean = v.get("vote_lean")
            if lean in cands:
                ctx += f"你今天發言時表示傾向投 {lean} 號，除非出現新資訊，請與自己的發言保持一致。"
            target = self.choose_target(actor=v, action_type="vote", candidates=cands, context=ctx)
            if target is not None:
                ballots[v["seat"]] = target

        tally: Dict[int, float] = {s: 0.0 for s in alive_all}
        vote_records: List[str] = []
        self.log("📣 投票揭曉：")
        for v in voters:
            target = ballots.get(v["seat"])
            if target is None:
                continue
            tally[target] += 1.0
            vote_records.append(f"{v['seat']}號→{target}號")
            self.log(f"{v['seat']} 號投票給 {target} 號。")

        events.append("放逐投票明細：" + "、".join(vote_records))
        max_votes = max(tally.values()) if tally else 0.0
        top_targets = [s for s, cnt in tally.items() if cnt == max_votes]
        self.add_fact(
            f"第{day}天【白天放逐投票】（所有存活玩家各一票）得票："
            f"{fmt_tally({s: c for s, c in tally.items() if c > 0})}；明細：{'、'.join(vote_records)}。"
        )

        if len(top_targets) == 1:
            banished = top_targets[0]
            b_msg = f"放逐投票結果 {fmt_tally({s: c for s, c in tally.items() if c > 0})}，【{banished} 號】最高票被放逐出局！"
            self.log(b_msg)
            events.append(b_msg)
            events.extend(self.eliminate_player(banished, cause="白天投票放逐", allow_last_words=True))
        else:
            p_msg = f"放逐投票平票 {fmt_tally({s: c for s, c in tally.items() if c > 0})}，今日無人被放逐出局。"
            self.log(p_msg)
            events.append(p_msg)
            self.add_fact(f"第{day}天放逐投票平票，無人出局。")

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
            day = self.state["day"]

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
