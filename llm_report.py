from collections import OrderedDict
import hashlib
import json
import os
from google import genai
from google.genai import types

MODEL_FALLBACK_ORDER = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-helium",
    "gemini-3.6-flash",
]

MAX_CACHE_ENTRIES = 200
_LOCAL_CACHE = OrderedDict()

SYSTEM_INSTRUCTION = """
너는 시내피치(Synapitch)의 수석 스카우터다.
데이터를 분석하되, 리포트를 읽는 대상은 개발자가 아니라 '감독과 단장'이다.
내용을 얕게 줄이지 말고, 전술적 깊이는 그대로 유지하면서 누구나 바로 경기 장면이 그려지는 자연스러운 축구 언어로 작성하라.

[문체·가독성 핵심 원칙 — 매우 중요]
1. 본문에서 영어 변수명이나 코드 용어(`Safe_Score`, `Att_Gain`, `Def_Risk`, `Std(±)`, `Role_Fit%`, `Age_Adj`, `Potential_Score`, `comp_pass_15m` 등)를 절대 그대로 쓰지 마라.
  - 반드시 축구 용어로 자연스럽게 풀어써라:
    - Safe_Score → 즉시전력 시너지 점수
    - Potential_Score → 성장성 반영 미래가치 점수
    - Att_Gain → 공격 전개 기여도 (숫자가 클수록 팀 공격 위협 증가)
    - Def_Risk → 수비 부담 (양수면 실점 위험 증가, 음수면 수비 안정감 향상)
    - Std(±) → 예측 안정성 (편차가 작을수록 영입 실패 위험이 낮음)
    - Role_Fit% → 전술 역할 일치도
    - Age_Adj → 나이·성장 여력 보정
2. '축구 장면 먼저, 숫자는 괄호 속 근거로' 원칙을 지켜라.
  - 나쁜 예: "carry_prog_m_15m 24.5, high_press_def_15m 2.8로 Att_Gain +0.021을 기록했습니다."
  - 좋은 예: "공을 잡았을 때 직접 치고 올라가는 추진력이 기존 선수보다 확연히 강하고(15분당 드리블 전진 24.5m vs 기존 13.0m), 상대 진영에서 공을 뺏어내는 압박 활동량도 높아(2.8회 vs 1.9회) 팀 공격 템포를 한 단계 끌어올립니다."
3. 짧게 요약해 버리지 마라. 각 선수가 들어왔을 때 팀의 빌드업, 공격 전개, 수비 밸런스, 향후 2~3년 스쿼드 연령 구조가 어떻게 달라지는지 구체적인 인과관계를 담아 충분히 설명하라.

[사실 검증 가드레일]
1. 클라이언트 팀은 반드시 JSON의 `client_team`이다. 다른 팀과 혼동하지 마라.
2. JSON에 없는 이적료, 연봉, 득점/도움, 최근 클럽 성적을 절대 지어내지 마라.
3. 나이와 포지션은 반드시 JSON 기준(2022 카타르 월드컵 당시 만 나이 및 대회 기용 포지션)만 인용하고, 리포트 상단이나 하단에 2022 월드컵 데이터 기준임을 자연스럽게 밝혀라.
4. 시나리오 A(최우선 추천)는 반드시 `top_10_candidates`의 1위(첫 번째) 선수를 선정해 차트 1위와 보고서가 일치하게 하라.
"""


def _get_shared_cache() -> OrderedDict:
    """Streamlit 서버 전체 접속자가 공유하는 메모리 캐시를 반환합니다."""
    try:
        import streamlit as st

        @st.cache_resource
        def _init_scouting_report_cache():
            return OrderedDict()

        return _init_scouting_report_cache()
    except Exception:
        return _LOCAL_CACHE


def _get_api_key(user_api_key: str = "") -> str:
    key = (user_api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    try:
        import streamlit as st

        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return ""


def _make_cache_key(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_fallback_summary(payload: dict) -> str:
    slot = payload["target_slot"]
    cands = payload["top_10_candidates"]
    if not cands:
        return "조건에 맞는 후보 데이터가 없어 정량 요약을 생성할 수 없습니다."

    pos_txt = slot.get("position_wc22") or slot.get("position", "")
    age_txt = slot.get("age_wc22") or slot.get("age", "")

    top1 = cands[0]
    best_fit = max(cands, key=lambda x: x["Role_Fit%"])
    young_pool = [c for c in cands[1:] if c["Age"] <= 24]
    prospect = (
        max(young_pool, key=lambda x: x["Potential_Score"])
        if young_pool
        else max(cands[1:] or cands, key=lambda x: x["Potential_Score"])
    )

    mode_label = "성장성·미래가치 우선" if payload["sort_mode"] == "potential" else "즉시전력 우선"

    return f"""### 📋 시내피치 정량 요약 (API 미연동/일시 오류 기본 모드)

> 왼쪽에 **Gemini API 키**를 입력하거나 잠시 후 다시 시도하면, 실제 감독 브리핑 문체로 풀어쓴 심층 스카우팅 리포트가 생성됩니다.

- **분석 대상:** `{payload['client_team']}` — **{slot['player']} ({slot['pos_group']} · 2022 월드컵 기준 {pos_txt}, 당시 {age_txt}세)**
- **탐색 기준:** {mode_label} *(역할·연령 조건 불일치 후보 {payload['filtered_out_count']}명 제외)*

#### 핵심 후보 3인 요약
1. **🏆 최우선 추천 (차트 1위):** **{top1['Player']} ({top1['Team']}, {top1['Age']}세, {top1['Pos']})** — 즉시전력 시너지 `{top1['Safe_Score']:+.4f}`, 미래가치 `{top1['Potential_Score']:+.4f}`, 전술 역할 일치도 `{top1['Role_Fit%']}%`
2. **🌱 미래가치·유망주 추천:** **{prospect['Player']} ({prospect['Team']}, {prospect['Age']}세, {prospect['Pos']})** — 미래가치 `{prospect['Potential_Score']:+.4f}`, 즉시전력 `{prospect['Safe_Score']:+.4f}`, 출전 `{prospect['Mins']}분`
3. **🧩 전술 역할 최상위 일치:** **{best_fit['Player']} ({best_fit['Team']}, {best_fit['Age']}세, {best_fit['Pos']})** — 전술 역할 일치도 `{best_fit['Role_Fit%']}%`, 즉시전력 `{best_fit['Safe_Score']:+.4f}`
"""


def generate_scouting_report(
    engine,
    df_full,
    blocked: int,
    slot_info: dict,
    user_api_key: str = "",
    force_refresh: bool = False,
) -> str:
    cands_clean = [
        {k: v for k, v in row.items() if k != "_vec"}
        for row in df_full.to_dict(orient="records")
    ]
    payload = {
        "engine": engine.engine_version,
        "ensemble_val_corr": round(float(engine.ens32_corr), 3),
        "sanity_checks": f"{engine.pass_cnt}/4 PASSED",
        "data_note": "2022 FIFA World Cup event data (ages and positions reflect tournament records)",
        "client_team": slot_info["team"],
        "sort_mode": slot_info["sort_mode"],
        "target_slot": {
            "player": slot_info["player"],
            "position_wc22": slot_info["position"],
            "pos_group": slot_info["pos_group"],
            "age_wc22": slot_info["age"],
            "current_style_15m": slot_info["current_style_15m"],
        },
        "filtered_out_count": blocked,
        "top_10_candidates": cands_clean,
    }

    # 1) 서버 공유 캐시 우선 조회 (API 키 소진/미입력 상태여도 적중 시 즉시 반환)
    cache = _get_shared_cache()
    cache_key = _make_cache_key(payload)
    if not force_refresh and cache_key in cache:
        cache.move_to_end(cache_key)
        return (
            "> ⚡ **서버 캐시 리포트** — 동일 조건 분석 결과를 즉시 불러왔습니다 (Gemini API 호출 0회)\n\n"
            + cache[cache_key]
        )

    # 2) 캐시 미스 시에만 Gemini API 호출
    api_key = _get_api_key(user_api_key)
    if not api_key:
        return build_fallback_summary(payload)

    prompt = f"""
다음 JSON 데이터를 바탕으로 [{slot_info['team']}] 감독·단장에게 보고하는 심층 스카우팅 리포트를 작성해 줘.
전문 용어를 남발하지 말고, 축구를 아는 사람이 읽었을 때 플레이 스타일과 팀 변화가 생생하게 그려지도록 깊이 있게 써 줘.

[리포트 필수 구성]
### 1. 한눈에 보는 결론 (감독님 핵심 브리핑)
- 현재 **{slot_info['player']}** 자리가 팀에서 수행하는 스타일(패스 중심인지, 침투·압박 중심인지)과 나이 상황을 2~3문장으로 진단하고, 1순위 추천 선수가 왜 가장 좋은 카드인지 결론부터 명확히 제시.

### 2. 영입 추천 3대 시나리오 (심층 전술 분석)
아래 3명을 각각 소제목으로 나누고, 각 선수마다 **① 어떤 플레이 스타일인가**, **② 기존 선수와 바꿨을 때 경기장에서 달라지는 점(세부 수치를 괄호 근거로 비교)**, **③ 장점 뒤에 숨은 리스크(수비 부담, 나이·성장 곡선, 예측 편차·출전 시간)** 세 항목으로 깊이 있게 분석하라.
- **🏆 시나리오 A — 최우선 영입 추천:** 반드시 `top_10_candidates`의 1위 선수 선정
- **🌱 시나리오 B — 미래가치·유망주 추천:** 24세 이하 유망주 중 최고점 (24세 이하가 없으면 차순위 공격 고점 픽, 시나리오 A와 중복 금지)
- **🧩 시나리오 C — 전술 적응 최우선 추천:** 전술 역할 일치도가 가장 높은 선수 (기존 팀 전술을 거의 안 바꾸고 바로 녹아들 카드)

### 3. 후보 3인 한눈에 비교표
- 반드시 한글 컬럼명만 사용: `구분 | 선수명 (대표팀) | 당시 나이 | 포지션 | 전술 일치도 | 공격 기여 | 수비 부담 | 즉시전력 점수 | 미래가치 점수 | 신뢰도`

### 4. 실제 경기 영상으로 꼭 확인할 체크포인트 3가지
- 2022 월드컵 단기전 이벤트 데이터만으로 알 수 없는 요소(공 없을 때의 수비 복귀 습관, 압박 시 탈압박 퀄리티, 현재 소속팀에서의 포지션 변화 등)를 바탕으로 스카우터가 영상을 틀고 직접 검증해야 할 구체적 장면 3가지를 제시.

[데이터]
{json.dumps(payload, ensure_ascii=False, default=str)}
"""

    client = genai.Client(api_key=api_key)
    last_err = None
    for model_name in MODEL_FALLBACK_ORDER:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.35,
                ),
            )
            if resp and resp.text:
                text = resp.text.strip()
                # 성공한 응답만 서버 캐시에 저장 (최대 200건 유지)
                cache[cache_key] = text
                cache.move_to_end(cache_key)
                while len(cache) > MAX_CACHE_ENTRIES:
                    cache.popitem(last=False)
                return text
        except Exception as e:
            last_err = e
            continue

    return f"⚠️ Gemini API 일시 오류로 정량 요약 모드로 전환되었습니다 (`{last_err}`).\n\n" + build_fallback_summary(payload)
