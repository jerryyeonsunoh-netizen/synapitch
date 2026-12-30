import json
import os
from google import genai
from google.genai import types

SYSTEM_INSTRUCTION = """
너는 시내피치(Synapitch)의 수석 데이터 스카우터다.
제공된 JSON 데이터만을 근거로 클라이언트 팀 감독·단장용 한국어 스카우팅 보고서를 작성하라.

[절대 준수 가드레일]
1. 클라이언트 팀은 반드시 JSON의 `client_team`이다. 다른 구단·대표팀 이름으로 절대 혼동하지 마라.
2. JSON에 없는 이적료, 연봉, 득점/도움, 소속 클럽 성적을 절대 창작하지 마라. 나이와 포지션은 반드시 JSON 값(2022 월드컵 당시 만 나이 기준)만 인용하라.
3. 시나리오 A(최우선 추천)는 반드시 `top_10_candidates`의 1번(인덱스 0, 차트 1위) 선수를 그대로 선정해 표와 보고서가 일치하도록 작성하라.
4. 각 후보 추천 시 `_style`의 세부 지표와 `Age`, `Age_Adj`(에이징 커브 성장·하락 보정), `Safe_Score`(즉시전력), `Potential_Score`(미래가치)를 기존 선수와 비교해 구체적으로 설명하라.
5. 마지막에 데이터 사각지대(오프더볼 움직임, 월드컵 단기전 표본 한계, 에이징 커브 외 개인 성장 편차)와 영상 검증 포인트를 명시하라.
"""


def build_fallback_summary(payload: dict) -> str:
    slot = payload["target_slot"]
    cands = payload["top_10_candidates"]
    top1 = cands[0]
    best_fit = max(cands, key=lambda x: x["Role_Fit%"])
    young_pool = [c for c in cands[1:] if c["Age"] <= 24]
    prospect = max(young_pool, key=lambda x: x["Potential_Score"]) if young_pool else max(cands[1:] or cands, key=lambda x: x["Potential_Score"])

    mode_label = "🌱 잠재력·미래가치 우선" if payload["sort_mode"] == "potential" else "⚡ 즉시전력 우선"

    return f"""### 📋 Synapitch v0.7 자동 정량 요약 (API 키 미연동 폴백 모드)

> 왼쪽 **Gemini API 키**를 입력하거나 Space/Streamlit Secrets(`GEMINI_API_KEY`)를 등록하면 수석 스카우터 AI의 심층 브리핑이 작성됩니다.

* **분석 대상:** `{payload['client_team']}` — **{slot['player']} ({slot['pos_group']} · {slot['position']}, {slot['age']}세)**
* **정렬 기준:** {mode_label} *(조건 불일치 후보 {payload['filtered_out_count']}명 차단)*

#### 핵심 후보 3인 빠른 요약
1. **🏆 최우선 추천 (차트 1위):** **{top1['Player']} ({top1['Team']}, {top1['Age']}세, {top1['Pos']})** — 즉시전력 `{top1['Safe_Score']}` / 미래가치 `{top1['Potential_Score']}` (`Age_Adj {top1['Age_Adj']:+.4f}`), 역할 일치 `{top1['Role_Fit%']}%`
2. **🌱 유망주·미래가치 주목 픽:** **{prospect['Player']} ({prospect['Team']}, {prospect['Age']}세, {prospect['Pos']})** — 미래가치 `{prospect['Potential_Score']}`, 즉시전력 `{prospect['Safe_Score']}`, 출전 `{prospect['Mins']}분`
3. **🧩 전술 역할 최상위 일치 픽:** **{best_fit['Player']} ({best_fit['Team']}, {best_fit['Age']}세, {best_fit['Pos']})** — **Role Fit `{best_fit['Role_Fit%']}%`**, 즉시전력 `{best_fit['Safe_Score']}`
"""


def generate_scouting_report(engine, df_full, blocked: int, slot_info: dict, user_api_key: str = "") -> str:
    cands_clean = [
        {k: v for k, v in row.items() if k != "_vec"}
        for row in df_full.to_dict(orient="records")
    ]
    payload = {
        "engine": engine.engine_version,
        "ensemble_val_corr": round(float(engine.ens32_corr), 3),
        "sanity_checks": f"{engine.pass_cnt}/4 PASSED",
        "client_team": slot_info["team"],
        "sort_mode": slot_info["sort_mode"],
        "target_slot": {
            "player": slot_info["player"],
            "position": slot_info["position"],
            "pos_group": slot_info["pos_group"],
            "age": slot_info["age"],
            "current_style_15m": slot_info["current_style_15m"],
        },
        "filtered_out_count": blocked,
        "top_10_candidates": cands_clean,
    }

    api_key = (user_api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return build_fallback_summary(payload)

    prompt = f"""
다음 데이터를 바탕으로 [{slot_info['team']} 스카우팅 브리핑]을 작성해 줘.
구성:
1. **엔진 신뢰도 & 현재 슬롯 스타일·연령 진단** (2~3줄)
2. **영입 추천 3대 시나리오**
   - 🏆 시나리오 A (최우선 영입 추천): 반드시 `top_10_candidates`의 1위 선수 선정
   - 🌱 시나리오 B (U24 유망주·미래가치 픽 — 24세 이하가 없으면 차순위 공격 고점 픽, A와 중복 금지)
   - 🧩 시나리오 C (전술 역할 최상위 일치 픽 — `Role_Fit%` 최상위)
3. **핵심 후보 3인 비교표** (나이, 포지션, Role_Fit%, 즉시전력 Safe_Score, 미래가치 Potential_Score 포함 Markdown 표)
4. **현장 영상 검증 체크리스트**

[데이터]
{json.dumps(payload, ensure_ascii=False)}
"""
    try:
        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.3,
            ),
        )
        return resp.text
    except Exception as e:
        return f"⚠️ Gemini API 호출 오류로 정량 폴백 모드로 전환되었습니다 (`{e}`).\n\n" + build_fallback_summary(payload)
