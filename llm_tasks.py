import json
import os
import re
from typing import Any, Dict, List, Optional
import openai


# ---------------------------------------------------------------------------
# 共用規則說明：每個 LLM 任務都會帶上，避免 AI 誤解規則 / 票數
# ---------------------------------------------------------------------------
RULES_PRIMER = """
【遊戲規則備忘（務必遵守，違反視為錯誤推理）】
1. 本局沒有警長制度：沒有上警、警徽、歸票，每位存活玩家在放逐投票中都只有一票。
2. 得票多只代表被支持，不能單獨拿來證明對方身份有問題。
3. 「矛盾」的嚴格定義只有兩種：
   (a) 同一位玩家自己的兩個說法互相衝突（例如先說昨晚驗某人，後說沒驗）；
   (b) 某位玩家的說法與【系統客觀事實紀錄】明確不符，且兩者指的是同一件事。
   別人引述數字、推論、懷疑，不算該玩家的矛盾；不同事件的數字不同，也不算矛盾。
4. 判斷某人說法時，必須分清楚「誰說的」。A 引述 B 的資料，是 A 的主張，不是 B 的矛盾。
5. 【系統客觀事實紀錄】絕對正確，優先於任何玩家的說法與你的印象。
6. 資訊邊界：你只能引用 (a)【系統客觀事實紀錄】(b)【本輪已有的發言】(c) 你自己的私密資訊。
   尚未發生的事（還沒進行的投票、還沒輪到的人的發言、別人尚未公開的決定）你一無所知，
   絕對不可以捏造、推測成既成事實，或當作證據。排在你後面發言的人，你不可能知道他們會說什麼或投誰。
""".strip()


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
    """任務 1：為 AI 分配互不重複的視角與發言性格（含口頭禪與句型習慣）。"""
    prompt = f"""
請為以下 AI 座位分配「互不重複」的發言風格設定（繁體中文，每項 30～50 字）。
每一項都必須包含：(1) 思考重點 (2) 一個專屬口頭禪或慣用句型 (3) 發言長短習慣（有人話少、有人愛舉例）。
各座位的口頭禪與句型必須明顯不同，不可互相模仿。
可參考這些方向：{json.dumps(persona_pool, ensure_ascii=False)}

AI 座位清單：{ai_seats}

請只輸出合法 JSON，key 為座位號碼字串，value 為該座位的設定：
{{"2": "...", "3": "..."}}
"""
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
    "白天發言": "40～90 字。針對『具體某個人的發言、票型或死訊』提出一個新觀點，最後明確說出今天傾向投誰或不投誰。",
    "遺言": "40～100 字。交代你掌握的資訊與你認為最可疑的人。",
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
) -> Dict[str, Any]:
    """任務 2A：AI 角色視角發言。輸出 strategy_notes（賽後復盤用）與 speech（公開發言）。"""
    alive_seats = [p["seat"] for p in state["players"] if p["alive"]]
    known_info_text = "\n".join(f"- {item}" for item in player.get("known_info", [])) or "無特殊私密資訊"
    contradictions_text = (
        "\n".join(f"- {c['player_seat']} 號：{c['description']}" for c in state.get("contradictions", []))
        or "目前尚無經確認的矛盾"
    )
    guide = _MODE_GUIDE.get(speech_mode, "40～90 字。")
    past_votes = [f for f in state.get("public_facts", []) if "投票" in f]
    votes_text = "\n".join(f"- {f}" for f in past_votes[-4:]) or "- 到目前為止，場上尚未進行過任何投票（沒有任何人的票型可供分析）"
    if "白天發言" in speech_mode:
        timeline = "現在是白天發言階段，【本天的放逐投票還沒發生】；只有上方「已發生的投票」列出的票型才算數。"
    else:
        timeline = "只能談已經發生的事。"
    banned = "、".join(f"「{b}」" for b in (banned_phrases or []))
    seat_n = player["seat"]
    identity_rules = f"""
- 你就是 {seat_n} 號。提到自己請用「我」，絕對不要用自己的號碼稱呼自己；「傾向投給」的對象必須是其他存活玩家，不可能是自己。
- 公開身份規則：若要跳身份（含狼人悍跳），speech 必須明確說出「我是預言家／女巫／獵人／騎士／平民」，並在 claim_role 填同樣的身份；
  不跳身份時 claim_role 填 null，且不可使用只有該身份才會知道的資訊（例如查驗結果、解藥毒藥使用情況）。
  預言家報驗人請這樣說：「我是預言家，昨晚驗了X號，結果是好人／狼人」。
- 事實紀錄裡其他人的公開身份宣稱只是「宣稱」，不一定為真，請自行判斷可信度。"""
    wolf_rules = ""
    if player.get("camp") == "wolf" and teammates:
        wolf_rules = f"""
- 你是狼人，你的隊友是 {teammates} 號。發言中【絕對不可】說出、暗示或確認這些隊友是狼人／狼王／同伴，也不要用「狼王X號」之類的說法指稱他們；
  表現得像沒有任何夜間資訊的玩家，不可使用只有狼人才知道的資訊。可以用好人的口吻替隊友說話，但不要太明顯。"""
    prompt = f"""
你正在進行一場 10 人局狼人殺。
陣營配置：好人 7 人（預言家、女巫、獵人、騎士、平民×3）；狼人 3 人（普通狼人×2、狼王×1）。

{RULES_PRIMER}

你的座位：{player['seat']} 號
你的真實角色：{player['role_cn']}（{player['role']}），陣營：{player['camp_cn']}
你的性格視角（發言口吻必須貼合）：{player['persona']}

目前：第 {state['day']} 天，階段【{speech_mode}】，存活座位：{alive_seats}

【你的私密資訊】
{known_info_text}

【系統客觀事實紀錄（絕對正確）】
{facts_text(state)}

【目前公開局勢摘要】
{state.get('public_digest') or '尚無摘要'}

【已確認的矛盾線索】
{contradictions_text}

【已發生的投票（只有這些票型存在）】
{votes_text}

【時間點限制】
{timeline}

【本輪已有的發言】
{recent_speeches or '你是第一位發言（還沒有任何人發言）'}

【這次發言的要求】
- 長度與重點：{guide}
- 這次請從這個切入角度出發：{angle or '自由發揮'}
- 必須提出『至少一個前面發言者還沒提過的觀點』；不可複述或改寫別人已說過的句子。
- 不要叫別人「先發言／先跳身份」，不要發表口號式的空話。
- 禁止使用這些已被用濫的句子：{banned or '無'}
- 狼人可悍跳或潛伏保護狼伴；好人依邏輯與資訊站邊，不要無故公開自己的神職身份。
- 發言前請對照【系統客觀事實紀錄】與【遊戲規則備忘】，不要說出與事實不符的內容。
{identity_rules}{wolf_rules}
{extra_warning}

請只輸出合法 JSON：
{{
  "strategy_notes": "一到兩句話的決策理由（供賽後復盤，不公開）",
  "speech": "對全場說的話（繁體中文，口語，不超過 {max_chars} 字）",
  "claim_role": "本次發言公開宣稱的身份（預言家/女巫/獵人/騎士/平民），沒有跳身份就填 null",
  "vote_lean": "你今天傾向放逐的存活座位整數（不可是自己；不確定填 null）"
}}
"""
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
        "speech": f"我是 {player['seat']} 號，資訊還不夠，先聽完後面的發言再決定站邊。",
        "claim_role": None,
        "vote_lean": None,
    }


# ---------------------------------------------------------------------------
# 任務 2B：結構化決策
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
    """任務 2B：AI 結構化決策。投票等決策會看到本階段的實際發言與系統事實。"""
    known_info_text = "\n".join(f"- {item}" for item in player.get("known_info", [])) or "無"
    prompt = f"""
你是 10 人局狼人殺中的 {player['seat']} 號玩家，真實角色為「{player['role_cn']}」（陣營：{player['camp_cn']}），性格：{player['persona']}。
目前是第 {state['day']} 天，決策類型：{action_type}。
可選目標：{candidates}（若支援 0 或 null 代表放棄/不執行，請依下方說明判斷）。

{RULES_PRIMER}

【你的私密資訊】
{known_info_text}

【系統客觀事實紀錄（絕對正確）】
{facts_text(state)}

【公開局勢摘要】
{state.get('public_digest') or '尚無摘要'}

【本階段實際發言（投票請以此為主要依據）】
{recent_speeches or '無'}

【額外情境】
{extra_context or '無'}

開槍提醒（hunter_shoot / wolf_king_shoot）：你已經確定出局，開槍沒有任何代價，請務必從可選座位中挑一位，target 不可為 0 或 null。
獵人請挑最像狼人的玩家；狼王請挑對狼隊威脅最大的玩家（例如已公開的神職）。
狼王自爆提醒：自爆會公開狼王身份、立即帶走一人並結束白天直接入夜，只在被逼到絕境或能換取明顯優勢時才自爆，多數時候 explode 應為 false。
騎士決鬥提醒：你只能在自己的發言回合決鬥；僅在你有相當把握對方是狼人時才決鬥，否則 duel 填 false。

投票提醒：
- 白天放逐投票是所有人「同時」投下，你看不到別人投給誰。
- 絕對不可以投給自己（可選目標已排除你自己）。好人要極力證明自己清白，更不會投自己。
- 請投給「你自己認為最像壞人（狼人）」的玩家，依據發言內容、前後一致性與已公開的票型。
- 不要僅因為某人「得票多」而投他。

請根據 action_type 輸出合法 JSON：
- "vote"：{{"target": <可選座位整數>, "reason": "..."}}
- "seer_check" / "wolf_kill" / "hunter_shoot" / "wolf_king_shoot"：{{"target": <可選座位整數>, "reason": "..."}}
- "witch_action"：{{"save": true/false, "poison_target": <可選座位整數或null>, "reason": "..."}}（同一晚不可同時救人與用毒）
- "knight_duel"：{{"duel": true/false, "target": <可選座位整數或null>, "reason": "..."}}
- "wolf_king_explode"：{{"explode": true/false, "target": <自爆時要帶走的存活座位整數>, "reason": "..."}}

只輸出合法 JSON：
"""
    raw = call_chat_completion(prompt, model=model, temperature=min(temperature, 0.5))
    parsed = extract_json(raw) or {}
    parsed["_raw_reason"] = str(parsed.get("reason") or "")
    return parsed


# ---------------------------------------------------------------------------
# 任務 3：消化自己的輸出（滾動摘要 + 矛盾偵測）
# ---------------------------------------------------------------------------
def digest_and_detect_contradictions(
    state: Dict[str, Any],
    stage_events: List[str],
    model: str,
    temperature: float,
) -> Dict[str, Any]:
    """任務 3：消化本階段發言與事件，更新滾動摘要，並以嚴格定義偵測矛盾。"""
    prev_digest = state.get("public_digest") or "尚無先前摘要。"
    prev_contradictions = state.get("contradictions") or []
    events_text = "\n".join(f"- {e}" for e in stage_events) or "無重大事件"

    prompt = f"""
你是狼人殺復盤與邏輯分析引擎。請消化「先前摘要」、「既有矛盾」與「本階段最新事件」，更新摘要並整理矛盾。

{RULES_PRIMER}

【系統客觀事實紀錄（絕對正確）】
{facts_text(state)}

【先前公開摘要】
{prev_digest}

【既有矛盾紀錄】
{json.dumps(prev_contradictions, ensure_ascii=False)}

【本階段最新事件與發言】
{events_text}

整理矛盾時請逐條自我檢查，不合格就不要列出：
1. 必須符合規則備忘第 4 點的 (a) 或 (b)，並且兩個陳述指的是「同一件事」。
2. 必須能附上兩段原文：statement_a 與 statement_b（(b) 類則 statement_b 填系統事實原文）。
3. player_seat 填「說出矛盾說法的那位玩家」，不是引述者或被引述者。
4. 嚴禁把「得票多」當成矛盾或可疑的唯一依據。
5. 既有矛盾若已被新事實解釋或證偽，請從清單移除。
6. 沒有合格矛盾時，contradictions 輸出空陣列 []。這是完全正常的。

請只輸出合法 JSON：
{{
  "public_digest": "精簡滾動摘要（250 字內，涵蓋身份宣告、關鍵發言、技能與刀法、放逐投票結果與生死）",
  "contradictions": [
    {{
      "player_seat": 2,
      "kind": "self_conflict 或 fact_conflict",
      "same_event": true,
      "statement_a": "該玩家的第一個說法（原文）",
      "statement_b": "該玩家的另一個說法，或系統事實原文",
      "description": "簡述為何衝突"
    }}
  ]
}}
"""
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
            # 程式端驗證：必須同一事件、有雙方原文、不是規則誤解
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
            clean_conts.append({
                "player_seat": seat_int,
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
    """任務 4：賽後趣味回顧生成（只能引用紀錄中真實出現的事件與數字）。"""
    roles_reveal = [
        f"{p['seat']}號（{'玩家' if p['is_human'] else 'AI'}）-{p['role_cn']}（{p['camp_cn']}）-{'存活' if p['alive'] else '出局'}"
        for p in state["players"]
    ]
    prompt = f"""
你是一位幽默、犀利又懂狼人殺邏輯的賽後講評人。請根據以下完整對局資料，寫出生動有趣的「賽後趣味回顧」（繁體中文）。

{RULES_PRIMER}

寫作限制：
- 只能引用下方資料中真的出現過的事件、票數與發言，不得編造票數或情節。
- 「偵測到的矛盾」可能有誤，請你自己對照事實紀錄判斷真假；若 AI 曾誤判，可以當成笑料點出。
- 不要在結尾詢問是否需要潤飾或延伸。

請包含以下四個區塊：
1. 【戰局總覽與勝負關鍵】：一句話點出結局與勝負轉捩點。
2. 【本場趣味獎項】：頒發 3 個有梗獎項（例如「奧斯卡影帝／最佳臥底」、「最精準神操作」、「邏輯打結／矛盾現場」），點名座號與角色並說明理由。
3. 【關鍵轉折與矛盾復盤】：結合投票與夜晚行動，回顧 2～3 個關鍵時刻。
4. 【下一局吐槽與建議】：給好人陣營與狼人陣營各一句好笑又實用的建議。

【最終勝負】
獲勝陣營：{state.get('winner')}

【全員身份與結局】
{chr(10).join(roles_reveal)}

【系統客觀事實紀錄】
{facts_text(state, limit=80)}

【偵測到的矛盾紀錄】
{json.dumps(state.get('contradictions', []), ensure_ascii=False)}

【最終局勢摘要】
{state.get('public_digest', '')}

【完整對局紀錄（含幕後）】
{full_log_text[-12000:]}
"""
    text = call_chat_completion(prompt, model=model, temperature=max(temperature, 0.8))
    # 移除模型習慣加在結尾的「要不要再潤飾」之類的客套話
    paras = text.rstrip().split("\n")
    while paras and (not paras[-1].strip() or any(k in paras[-1] for k in ("若你想", "如果你想", "需要我", "告訴我風格", "我可以再"))):
        paras.pop()
    return "\n".join(paras)
