import json
import os
import re
from typing import Any, Dict, List, Optional
import openai

# ---------------------------------------------------------------------------
# Prompt 載入：所有提示詞都放在 prompts/ 資料夾，改 prompt 不必動程式碼
# ---------------------------------------------------------------------------
PROMPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
_prompt_cache: Dict[str, str] = {}
_role_guides: Optional[Dict[str, str]] = None


def load_prompt(name: str) -> str:
    if name not in _prompt_cache:
        with open(os.path.join(PROMPT_DIR, f"{name}.txt"), "r", encoding="utf-8") as f:
            _prompt_cache[name] = f.read().strip()
    return _prompt_cache[name]


def render_prompt(name: str, **kwargs: Any) -> str:
    """範本內的 {key} 會被替換；JSON 範例請在 prompt 檔裡寫成 {{ }}。rules_primer 自動帶入。"""
    kwargs.setdefault("rules_primer", load_prompt("rules_primer"))
    return load_prompt(name).format(**kwargs)


def role_guide(role: str) -> str:
    global _role_guides
    if _role_guides is None:
        try:
            with open(os.path.join(PROMPT_DIR, "role_guides.json"), "r", encoding="utf-8") as f:
                _role_guides = json.load(f)
        except (OSError, json.JSONDecodeError):
            _role_guides = {}
    return _role_guides.get(role, "")


def setup_openai(api_key: Optional[str] = None) -> None:
    key = api_key or os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        key = input("請輸入 OpenAI API Key (sk-...): ").strip()
    openai.api_key = key


def extract_json(raw_text: str) -> Optional[Dict[str, Any]]:
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def call_chat_completion(
    prompt: str,
    model: str = "gpt-5-nano",
    temperature: float = 1.0,
    system_prompt: str = "你是一個嚴謹、有條理且具戲劇感的繁體中文 AI 助手。",
    retries: int = 2,
) -> str:
    # gpt-5 系列只支援預設 temperature=1
    temp = 1 if model.startswith("gpt-5") else temperature
    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            resp = openai.ChatCompletion.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=temp,
            )
            content = resp["choices"][0]["message"]["content"]
            return (content or "").strip()
        except Exception as exc:
            last_err = exc
            if attempt == retries:
                raise RuntimeError(f"OpenAI API 呼叫失敗: {exc}") from exc
    raise RuntimeError(f"OpenAI API 呼叫失敗: {last_err}")


# ---------------------------------------------------------------------------
# 輔助函式
# ---------------------------------------------------------------------------
def facts_text(state: Dict[str, Any], limit: int = 60) -> str:
    facts = state.get("public_facts", [])[-limit:]
    return "\n".join(f"- {f}" for f in facts) or "（目前沒有紀錄）"


def role_analysis_text(state: Dict[str, Any]) -> str:
    """只用公開資訊整理「幾神幾民幾狼」與可推演的結論，給 AI 做陣營分析用。"""
    players = state["players"]
    alive = [p["seat"] for p in players if p["alive"]]
    dead = [p["seat"] for p in players if not p["alive"]]
    facts = state.get("public_facts", [])

    def seats_of(pattern: str) -> List[int]:
        out: List[int] = []
        for f in facts:
            m = re.search(pattern, f)
            if m:
                out.append(int(m.group(1)))
        return out

    night_dead = seats_of(r"：(\d+)號出局（夜間死亡）")
    vote_dead = seats_of(r"：(\d+)號出局（(?:白天投票放逐|PK後投票放逐)）")
    revealed: Dict[str, str] = state.get("revealed", {})
    wolves_known = [s for s, r in revealed.items() if r in ("狼人", "狼王")]

    lines = [
        "本局配置：共 10 人＝好人 7（神職 4：預言家、女巫、獵人、騎士＋平民 3）＋狼人 3（普通狼人 2＋狼王 1）。"
        "屠邊規則：好人的神職全部出局，或平民全部出局，狼人就獲勝。",
        f"目前存活 {len(alive)} 人：{alive}；已出局 {len(dead)} 人：{dead}。",
    ]
    if revealed:
        lines.append("已公開確認的身份：" + "、".join(f"{s}號={r}" for s, r in revealed.items()) + "。")
    lines.append(
        f"已確認出局的狼人：{len(wolves_known)} 隻 → 場上狼人最多還剩 {3 - len(wolves_known)} 隻"
        "（沒有公開翻牌的出局者，身份都還不確定）。")
    if night_dead:
        lines.append(f"夜間死亡的人：{night_dead}。本局狼人不會刀自己人，所以他們多半是好人（除非被女巫毒殺）。")
    if vote_dead:
        lines.append(f"被放逐的人：{vote_dead}，身份未公開，不能直接斷定是好人或狼人。")
    claims: Dict[str, List[int]] = {}
    for p in players:
        if p.get("claimed_role"):
            claims.setdefault(p["claimed_role"], []).append(p["seat"])
    if claims:
        lines.append("玩家自稱身份：" + "；".join(f"{r}={v}" for r, v in claims.items()) + "（都只是宣稱）。")
    by_day: Dict[int, List[int]] = {}
    for f in facts:
        m = re.search(r"第(\d+)天：(\d+)號出局（夜間死亡）", f)
        if m:
            by_day.setdefault(int(m.group(1)), []).append(int(m.group(2)))
    for d, ss in by_day.items():
        if len(ss) >= 2:
            lines.append(f"第{d}天夜裡死了 {len(ss)} 人 {ss}：狼人一晚只能刀 1 人，所以其中至少 1 人是被女巫毒殺"
                         "（當晚女巫還活著且用了毒藥；被毒的人多半是壞人）。")
    wolf_seats = {int(k) for k, v in revealed.items() if v in ("狼人", "狼王")}
    for p in players:
        if p.get("claimed_role") == "預言家" and p["seat"] in wolf_seats:
            ks = [t for t, r in p.get("claimed_checks", []) if r == "狼人"]
            gs = [t for t, r in p.get("claimed_checks", []) if r == "好人"]
            lines.append(
                f"{p['seat']}號自稱預言家，但已公開確認是狼 → 他是假預言家。他報的查殺 {ks} 很可能是被冤枉的好人，他報的金水 {gs} 不可信；"
                "與他對跳的預言家宣稱者較可能是真預言家，真預言家報的查殺就是真狼，應該投他（騎士也可以決鬥他）。")
    for p in players:
        if p.get("confessed"):
            lines.append(f"{p['seat']}號公開承認自己是狼人 → 他就是狼，直接投他，不要當成「帶風向」。")
    seers_claimed = claims.get("預言家", [])
    for sc in seers_claimed:
        if sc in night_dead and len(seers_claimed) >= 2:
            others = [x for x in seers_claimed if x != sc]
            lines.append(f"{sc}號自稱預言家，卻在夜裡被殺（狼人不會刀自己人）→ 他很可能是真預言家，"
                         f"與他對跳的 {others} 很可能是悍跳的狼人，他們報的金水也要打折扣。")
    for p in players:
        if p.get("claimed_role") == "預言家" and p.get("claimed_checks"):
            det = "、".join(f"{t}號是{r}" for t, r in p["claimed_checks"])
            lines.append(f"{p['seat']}號自稱預言家（{'存活' if p['alive'] else '已出局'}），他報驗：{det}。")
    if len(claims.get("預言家", [])) == 1:
        lines.append("目前只有 1 位預言家跳出來、沒有人對跳：好人應該相信他，不投他報的金水、也不投他本人。")
    lines.append(f"公開資訊上，場上狼人最多還剩 {3 - len(wolves_known)} 隻；不能斷定「只剩幾隻狼」，要用「最多／可能」表達。")
    if len(claims.get("預言家", [])) >= 2:
        lines.append(f"預言家只有 1 位，自稱預言家的 {claims['預言家']} 之中至多 1 人是真的，其餘必定是悍跳的狼人。")
    for role in ("女巫", "獵人", "騎士"):
        if len(claims.get(role, [])) >= 2:
            lines.append(f"{role}只有 1 位，自稱{role}的 {claims[role]} 之中至多 1 人是真的。")
    lines.append("請在發言或決策時做一句陣營推演（例如：還有幾隻狼、可能藏在哪些人裡、誰的行為最像狼），不要只重述票數。")
    return "\n".join(lines)


def trim_speech(text: str, max_chars: int) -> str:
    """發言過長時，在句子結尾處截斷。"""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    idx = max(cut.rfind("。"), cut.rfind("！"), cut.rfind("？"))
    if idx >= max_chars * 0.5:
        return cut[: idx + 1]
    return cut.rstrip("，、；,; ") + "。"


# ---------------------------------------------------------------------------
# 任務 1：人格分配
# ---------------------------------------------------------------------------
def assign_ai_personas(
    ai_seats: List[int],
    persona_pool: List[str],
    model: str,
    temperature: float,
) -> Dict[int, str]:
    prompt = render_prompt(
        "persona_assign",
        ai_seats=ai_seats,
        persona_pool=json.dumps(persona_pool, ensure_ascii=False),
    )
    raw = call_chat_completion(prompt, model=model, temperature=temperature)
    data = extract_json(raw) or {}
    result: Dict[int, str] = {}
    for idx, seat in enumerate(ai_seats):
        val = data.get(str(seat))
        if isinstance(val, str) and val.strip():
            result[seat] = val.strip()
        else:
            result[seat] = persona_pool[idx % len(persona_pool)]
    return result


# ---------------------------------------------------------------------------
# 任務 2A：發言
# ---------------------------------------------------------------------------
_MODE_GUIDE = {
    "白天發言": "40～90 字。針對『已經發言的某個人的發言、已發生的票型或死訊』提出一個新觀點，並說出今天傾向投誰；資訊不足時可以坦白說先聽後面、暫不投。",
    "遺言": "40～100 字。要有資訊量：神職可公開身份並交代你掌握的所有資訊（驗人結果、用藥、開槍理由）；好人說出你最懷疑的人與理由，不要只複述票數。你已出局、沒有投票權，不要說自己要投誰或棄票，可以建議活著的人今天投誰。",
    "PK發言": "30～70 字。你被平票進入 PK，PK 時你沒有投票權，不要說自己要投誰。請說服其他人：為什麼不該投你（你的立場與理由），並指出另一位平票者哪裡可疑、呼籲大家投他。",
}


def generate_ai_speech(
    player: Dict[str, Any],
    state: Dict[str, Any],
    speech_mode: str,
    recent_speeches: str,
    model: str,
    temperature: float,
    angle: str = "",
    max_chars: int = 110,
    banned_phrases: Optional[List[str]] = None,
    teammates: Optional[List[int]] = None,
    extra_warning: str = "",
    unspoken_seats: Optional[List[int]] = None,
    hint: str = "",
) -> Dict[str, Any]:
    """AI 角色視角發言。輸出 strategy_notes（賽後復盤用）與 speech（公開發言）。"""
    seat = player["seat"]
    alive_seats = [p["seat"] for p in state["players"] if p["alive"]]
    known_info_text = "\n".join(f"- {item}" for item in player.get("known_info", [])) or "無特殊私密資訊"
    contradictions_text = (
        "\n".join(
            f"- {c['player_seat']} 號（第{c.get('day_a', '?')}天）：「{str(c.get('statement_a', ''))[:40]}」vs「{str(c.get('statement_b', ''))[:40]}」"
            "｜自動偵測，可能有誤，請自行核對原文；不同天的改變不算矛盾"
            for c in state.get("contradictions", [])
        )
        or "目前尚無經確認的矛盾"
    )
    past_votes = [f for f in state.get("public_facts", []) if "投票" in f]
    votes_text = "\n".join(f"- {f}" for f in past_votes[-4:]) or "- 到目前為止，場上尚未進行過任何投票（沒有任何人的票型可供分析）"

    claims = [
        f"{p['seat']}號自稱{p['claimed_role']}（{'存活' if p['alive'] else '已出局'}）"
        for p in state["players"] if p.get("claimed_role")
    ]
    claim_status = "；".join(claims) or "目前沒有人公開宣稱身份"

    pressure = sum(1 for p in state["players"] if p["alive"] and p["seat"] != seat and p.get("vote_lean") == seat)
    pressure_text = (
        f"目前已有 {pressure} 位玩家表示傾向放逐你。" if pressure else "目前沒有任何人表示要放逐你。"
    )

    if speech_mode == "白天發言" and unspoken_seats:
        unspoken_text = f"本輪尚未發言的座位：{unspoken_seats}。他們還沒說話，你不可以評論他們今天的語氣、態度或說法。"
    else:
        unspoken_text = "無限制。"

    prompt = render_prompt(
        "day_speech",
        seat=seat,
        role=player["role_cn"],
        camp=player["camp_cn"],
        persona=player["persona"],
        day=state["day"],
        speech_mode=speech_mode,
        alive_seats=alive_seats,
        role_guide=role_guide(player["role"]),
        private_info=known_info_text,
        public_facts=facts_text(state),
        public_digest=state.get("public_digest") or "尚無摘要",
        contradictions_text=contradictions_text,
        votes_text=votes_text,
        claim_status=claim_status,
        role_analysis=role_analysis_text(state),
        pressure_text=pressure_text,
        unspoken_text=unspoken_text,
        recent_speeches=recent_speeches or "你是第一位發言（還沒有任何人發言）",
        mode_guide=_MODE_GUIDE.get(speech_mode, "40～90 字。"),
        angle=angle or "自由發揮",
        banned_phrases="、".join(f"「{b}」" for b in (banned_phrases or [])) or "無",
        teammates=teammates if teammates else "（你不是狼人）",
        extra_warning="\n".join(x for x in (hint, extra_warning) if x),
        max_chars=max_chars,
    )
    raw = call_chat_completion(prompt, model=model, temperature=temperature)
    parsed = extract_json(raw)
    if parsed and isinstance(parsed.get("speech"), str) and parsed["speech"].strip():
        notes = parsed.get("strategy_notes") or parsed.get("inner_thought") or "依目前局勢謹慎應對。"
        return {
            "inner_thought": str(notes).strip(),
            "speech": trim_speech(parsed["speech"].strip(), max_chars),
            "claim_role": parsed.get("claim_role"),
            "vote_lean": parsed.get("vote_lean"),
        }
    return {
        "inner_thought": "JSON 解析回退，使用保守發言。",
        "speech": "目前資訊還不夠，我先聽完大家的發言再決定站邊。",
        "claim_role": None,
        "vote_lean": None,
    }


# ---------------------------------------------------------------------------
# 任務 2B：結構化決策（夜晚行動、投票、技能）
# ---------------------------------------------------------------------------
def decide_ai_action(
    player: Dict[str, Any],
    state: Dict[str, Any],
    action_type: str,
    candidates: List[Any],
    extra_context: str,
    model: str,
    temperature: float,
    recent_speeches: str = "",
) -> Dict[str, Any]:
    prompt = render_prompt(
        "night_action",
        seat=player["seat"],
        role_cn=player["role_cn"],
        camp_cn=player["camp_cn"],
        persona=player["persona"],
        day=state["day"],
        action_type=action_type,
        candidates=candidates,
        role_guide=role_guide(player["role"]),
        known_info="\n".join(f"- {item}" for item in player.get("known_info", [])) or "無",
        public_facts=facts_text(state),
        public_digest=state.get("public_digest") or "尚無摘要",
        recent_speeches=recent_speeches or "無",
        extra_context=extra_context or "無",
        role_analysis=role_analysis_text(state),
    )
    raw = call_chat_completion(prompt, model=model, temperature=min(temperature, 0.5))
    parsed = extract_json(raw) or {}
    parsed["_raw_reason"] = str(parsed.get("reason") or "")
    return parsed


# ---------------------------------------------------------------------------
# 任務 3：滾動摘要 + 矛盾偵測
# ---------------------------------------------------------------------------
def digest_and_detect_contradictions(
    state: Dict[str, Any],
    stage_events: List[str],
    model: str,
    temperature: float,
) -> Dict[str, Any]:
    prev_digest = state.get("public_digest") or "尚無先前摘要。"
    prev_contradictions = state.get("contradictions") or []
    events_text = "\n".join(f"- {e}" for e in stage_events) or "無重大事件"

    prompt = render_prompt(
        "digest_contradiction",
        public_facts=facts_text(state),
        prev_digest=prev_digest,
        prev_contradictions=json.dumps(prev_contradictions, ensure_ascii=False),
        recent_events=events_text,
    )
    raw = call_chat_completion(prompt, model=model, temperature=0.3)
    parsed = extract_json(raw)
    if parsed and isinstance(parsed.get("public_digest"), str) and parsed["public_digest"].strip():
        conts = parsed.get("contradictions")
        if not isinstance(conts, list):
            conts = []
        clean_conts: List[Dict[str, Any]] = []
        for item in conts:
            if not isinstance(item, dict):
                continue
            desc = str(item.get("description") or "").strip()
            a = str(item.get("statement_a") or "").strip()
            b = str(item.get("statement_b") or "").strip()
            if not desc or not a or not b:
                continue
            if item.get("same_event") is not True:
                continue
            if item.get("kind") not in ("self_conflict", "fact_conflict"):
                continue
            try:
                seat_int = int(item.get("player_seat") or 0)
            except (ValueError, TypeError):
                seat_int = 0
            try:
                day_a = int(item.get("day_a"))
                day_b = int(item.get("day_b"))
            except (ValueError, TypeError):
                day_a = day_b = None
            # 自我矛盾必須是「同一天」的兩個說法；不同天的立場改變不算矛盾
            if item["kind"] == "self_conflict" and (day_a is None or day_a != day_b):
                continue
            clean_conts.append({
                "player_seat": seat_int,
                "day_a": day_a,
                "day_b": day_b,
                "kind": item["kind"],
                "statement_a": a,
                "statement_b": b,
                "description": desc,
            })
        return {
            "public_digest": parsed["public_digest"].strip(),
            "contradictions": clean_conts,
        }

    fallback_summary = f"{prev_digest} | 第{state['day']}天階段更新：{'；'.join(stage_events[:3])}"[:350]
    return {
        "public_digest": fallback_summary,
        "contradictions": prev_contradictions,
    }


# ---------------------------------------------------------------------------
# 任務 4：賽後回顧
# ---------------------------------------------------------------------------
def generate_post_game_review(
    state: Dict[str, Any],
    full_log_text: str,
    model: str,
    temperature: float,
) -> str:
    roles_reveal = [
        f"{p['seat']}號（{'玩家' if p['is_human'] else 'AI'}）-{p['role_cn']}（{p['camp_cn']}）-{'存活' if p['alive'] else '出局'}"
        for p in state["players"]
    ]
    prompt = render_prompt(
        "post_game_review",
        winner=state.get("winner"),
        roles_reveal="\n".join(roles_reveal),
        public_facts=facts_text(state, limit=80),
        contradictions_text=json.dumps(state.get("contradictions", []), ensure_ascii=False),
        public_digest=state.get("public_digest", ""),
        full_log=full_log_text[-12000:],
    )
    text = call_chat_completion(prompt, model=model, temperature=max(temperature, 0.8))
    paras = text.rstrip().split("\n")
    while paras and (not paras[-1].strip() or any(k in paras[-1] for k in ("若你想", "如果你想", "需要我", "告訴我風格", "我可以再"))):
        paras.pop()
    return "\n".join(paras)
