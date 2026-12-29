import json
import os
from google import genai
from google.genai import types

SYSTEM_INSTRUCTION = """
너는 시내피치(Synapitch)의 수석 데이터 스카우터다.
제공된 JSON 데이터만을 근거로 클라이언트 팀 감독·단장용 한국어 스카우팅 보고서를 작성하라.

[절대 준수 가드레일]
1. 클라이언트 팀은 반드시 JSON의 `client_team`이다. 다른 구단명(예: 브라이튼, 프리미어리그 등)을 클라이언트 팀으로 절대 혼동해 쓰지 마라.
2. JSON에 없는 이적료, 나이, 득점/도움, 최근 소속팀 성적을 절대 창작하지 마라.
3. 각 후보를 추천할 때 `_style` 안의 세부 지표(키패스, 드리블 전진, 1대1 돌파, 슈팅, 전방 압박, 박스 침투 비중)를 기존 선수(`current_style_15m`)와 비교해 구체적인 플레이 스타일 차이를 설명하라.
4. 마지막에 데이터 사각지대(오프더볼, 표본 한계)와 영상 검증 체크포인트를 반드시 명시하라.
"""


def build_fallback_summary(payload: dict) -> str:
    slot = payload["target_slot"]
    cands = payload["top_10_candidates"]
    top1 = cands[0]
    best_fit = max(cands, key=lambda x: x["Role_Fit%"])
    safest = min(cands[:5], key=lambda x: x["Std(±)"])

    return f"""### 📋 Synapitch 자동 정량 요약 (API 키 미연동 폴백 모드)

> 왼쪽 **Gemini API 키**를 입력하거나 Space Secrets(`GEMINI_API_KEY`)를 등록하면, 아래 정량 데이터를 기반으로 수석 스카우터 AI의 심층 한글 보고서가 생성됩니다.

* **엔진 검증 상태:** `{payload['engine']}` | 검증 상관계수 `{payload['ensemble_val_corr']}` | 상식 검증 `{payload['sanity_checks']}`
* **대상 슬롯:** `{payload['client_team']}` — **{slot['player']} ({slot['position']})** *(역할 불일치 후보 {payload['filtered_out_count']}명 차단)*

#### 핵심 후보 3인 빠른 요약
1. **💎 시너지 1위 (Safe Score 최상위):** **{top1['Player']} ({top1['Team']})** — Safe Score `{top1['Safe_Score']}`, 공격 이득 `{top1['Att_Gain']:+.4f}`, 수비 리스크 `{top1['Def_Risk']:+.4f}`, 역할 일치 `{top1['Role_Fit%']}%`
2. **⚖️ 최저 불확실성 픽 (TOP 5 중 최저 편차):** **{safest['Player']} ({safest['Team']})** — `Std(±) {safest['Std(±)']}`, Safe Score `{safest['Safe_Score']}`, 출전 `{safest['Mins']}분`
3. **🧩 전술 역할 최상위 일치 픽:** **{best_fit['Player']} ({best_fit['Team']})** — **Role Fit `{best_fit['Role_Fit%']}%`**, Safe Score `{best_fit['Safe_Score']}`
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
        "client_team": "Argentina",
        "target_slot": {
            "player": slot_info["player"],
            "position": slot_info["position"],
            "current_style_15m": slot_info["current_style_15m"],
        },
        "filtered_out_count": blocked,
        "top_10_candidates": cands_clean,
    }

    api_key = (user_api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return build_fallback_summary(payload)

    prompt = f"""
다음 데이터를 바탕으로 [시내피치 스카우팅 브리핑]을 작성해 줘.
구성:
1. **엔진 신뢰도 & 현재 슬롯 스타일 진단** (2~3줄)
2. **영입 추천 3대 시나리오** (머니볼 폭발력 픽 / 공수 밸런스 픽 / 전술 역할 최상위 일치 픽 — 각각 기존 선수 대비 어떤 스타일이 강화·변화되는지 세부 지표 인용)
3. **핵심 후보 3인 비교표** (Markdown 표)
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
