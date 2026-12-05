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
