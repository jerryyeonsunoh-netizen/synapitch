# ⚽ Synapitch (v0.8) — Vision-GNN Soccer Tactical Scouting & Synergy AI

> **컴퓨터 비전(YOLO + BoT-SORT) · 그래프 신경망(Two-Head GAT 5-Ensemble) · 생성형 AI(Gemini)**를 결합해, 경기 영상과 팀 패스 네트워크에서 **전술적 시너지와 핵심 연결 축을 정량 진단**하는 엔드투엔드 축구 전술 분석 웹 애플리케이션입니다.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://synapitch.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch%20%26%20PyG-Two--Head%20GAT-EE4C2C?logo=pytorch&logoColor=white)
![YOLO](https://img.shields.io/badge/Vision-YOLO26l%20%2B%20BoT--SORT-00FFFF)
![Gemini](https://img.shields.io/badge/LLM-Gemini%20API-4285F4?logo=google&logoColor=white)

🔗 **Live Demo:** https://synapitch.streamlit.app/  
📦 **Repository:** https://github.com/jerryyeonsunoh-netizen/synapitch

---

## 1. 프로젝트 개요

기존 축구 스카우팅과 영상 분석은 **개인 스탯(골·어시스트·패스 성공률)** 중심이어서, 특정 선수가 합류하거나 이탈했을 때 **팀 전체의 공수 시너지와 공간 연결망이 어떻게 변하는지**를 수치로 판단하기 어렵습니다.

**Synapitch**는 두 가지 핵심 모듈을 하나의 웹 앱으로 통합해 이 문제를 해결합니다.

1. **AI 선수 스카우팅 (32-Team GNN Synergy Simulator):** 특정 팀 라인업에 후보 선수를 가상 영입·교체했을 때 팀의 공격 전개 위협도와 수비 리스크 변화를 5-앙상블 GAT 모델로 예측하고, 스카우팅 브리핑을 생성합니다.
2. **Vision → GNN 멀티 클립 전술 분석 (End-to-End Video Pipeline):** 브로드캐스트 경기 영상(`SoccerNet-Tracking`)에서 선수·공 좌표와 오픈플레이 패스를 자동 추출해 StatsBomb `120×80` 2D 피치로 투영한 뒤, 동일한 GNN 엔진으로 팀 시너지와 Leave-One-Out(LOO) 핵심 허브 선수를 찾아냅니다.

---

## 2. 엔드투엔드 파이프라인 아키텍처

```text
[Broadcast Video (SoccerNet-Tracking, 25fps)]
        │
        ▼  1. Vision Tracking & Team Clustering (Colab T4 GPU)
   YOLO26l (Player) + Specialized Ball Detector + BoT-SORT (sparseOptFlow GMC)
   → Pitch Masking · LAB K-Means (Team A / Team B / REF·GK) · Ball Interpolation
        │
        ▼  2. 2D Tactical Projection & Event Extraction
   Optical Flow / Pitch Homography → StatsBomb 120×80 Coordinate Mapping
   → Open-Play Pass Detection & Tactical Graph Construction (11 Node / 3 Edge Features)
        │
        ▼  3. Synergy & Key-Hub Inference (TwoHeadTeamGAT_v32)
   5-Model Ensemble (ens32_weights.pt) → Attack Gain / Defense Risk / Net Synergy (±Std)
   → Leave-One-Out (LOO) Node Ablation으로 선수별 팀 시너지 기여도 산출
        │
        ▼  4. Executive Tactical Briefing (Gemini API + Shared Cache)
   공학 지표를 감독·단장용 축구 전술 언어로 번역 (감독 / 상대 분석관 / 스카우터 3관점)
   → 멀티 모델 자동 폴백 + 서버 공유 캐시 + 사전 저장 리포트(API 0회)
```

---

## 3. 모델 검증 및 멀티 클립 분석 결과

### GNN 모델 검증 (TwoHeadTeamGAT_v32 5-Ensemble)
- **모델 구조:** 2-Layer `GATConv` + Dual Head (`Attack Gain` / `Defense Risk`), 5개 시드 앙상블로 예측 불확실성(`Std`) 함께 산출
- **검증 성능:** 앙상블 검증 상관계수 **`0.568`**, 도메인 상식 검증(Sanity Check) **`4 / 4` 통과**
- **신뢰도 가드레일:** 단기 클립 또는 앙상블 분산이 높거나 패스 표본이 0건인 팀에 대해 보수적 해석 경고를 자동 부여

### 멀티 클립 비교 검증 (`SNMOT-120` vs `SNMOT-122`)

`artifacts/` 하위 폴더를 자동 스캔해 웹 상단 드롭다운에서 클립을 전환하며, 서로 다른 전술 양상을 보이는 두 경기 구간에서 파이프라인의 범용성을 검증했습니다.

| 구분 | `SNMOT-120` (양 팀 공방전) | `SNMOT-122` (Team B 파이널 서드 집중 공세) |
|---|---|---|
| **구간 길이 / 패스** | 14.96초 · 총 4건 (Team A 2 · Team B 2) | 14.96초 · 총 4건 (Team A 0 · Team B 4) |
| **Team A 시너지** | `-0.1018 ± 0.0409` (연결망 45 · 수비 부담 `0.2478`) | `+0.0757 ± 0.0451` (연결망 64 · 수비 블록 유지) |
| **Team B 시너지** | `+0.0529 ± 0.0575` (연결망 20 · 공격 위협 `0.2353`) | `+0.0709 ± 0.0431` (연결망 92 · 공격 위협 `0.1874`) |
| **핵심 연결 축 (LOO 1위)** | **`Team B #8`** (`+0.0313`) | **`Team B #3`** (`+0.0318`) |
| **전술적 대비 포인트** | 과밀 점유 대비 뒷공간 노출(Team A) vs 간결한 전진(Team B) | 패스 0건 수비 블록 예외 처리 + 상대 진영 연속 전개 분석 |

---

## 4. 주요 웹 앱 기능 (`Streamlit Cloud`)

- **자동 클립 탐색 & 멀티 클립 전환:** `artifacts/<clip_slug>/` 폴더만 추가하면 영상, 2D 패스망, GNN 대시보드, 패스 로그, 핵심 허브 ID가 동적으로 전환됩니다.
- **인터랙티브 2D 피치 시각화:** 팀 필터(전체 / Team A만 / Team B만), 공 이동 궤적, 오픈플레이 패스 화살표, 핵심 허브 강조 표시.
- **비개발자 친화적 AI 전술 브리핑:** 원시 변수명(`Net Synergy`, `Edges` 등)을 배제하고 **감독(하프타임 수정 지시) / 상대 분석관(핵심 허브 봉쇄) / 스카우터(선수 정밀 평가)** 관점의 실전 보고서를 생성합니다.
- **운영 안정성 설계:** `st.cache_resource` 서버 공유 캐시, 사전 저장 마크다운 폴백(API 호출 0회), Gemini 멀티 모델 자동 폴백, 사용자 개인 API 키(BYOK) 지원.

---

## 5. 디렉토리 구조

```text
synapitch/
├── streamlit_app.py              # 메인 Streamlit 앱 (스카우팅 탭 + 비전 탭 통합)
├── vision_tab.py                 # 멀티 클립 자동 감지 Vision-GNN 분석 UI & AI 브리핑
├── scouting.py                   # 32개 팀 GNN 시너지 스카우팅 엔진
├── model.py                      # TwoHeadTeamGAT_v32 모델 정의
├── llm_report.py                 # 스카우팅 리포트 생성 및 Gemini 폴백 로직
├── requirements.txt              # 실행 의존성 목록
└── artifacts/
    ├── ens32_weights.pt          # 학습된 Two-Head GAT 5-앙상블 가중치
    ├── snmot120/                 # 클립 1 (H.264 영상, 2D 좌표/패스 CSV, GNN JSON, MD)
    └── snmot122/                 # 클립 2 (H.264 영상, 2D 좌표/패스 CSV, GNN JSON, MD)
```

---

## 6. 로컬 실행 방법

```bash
git clone [https://github.com/jerryyeonsunoh-netizen/synapitch.git](https://github.com/jerryyeonsunoh-netizen/synapitch.git)
cd synapitch
pip install -r requirements.txt

# (선택) 실시간 AI 브리핑 생성을 위한 Gemini API 키 설정
export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"

streamlit run streamlit_app.py
```

---

## 7. 한계점 및 향후 계획 (v0.9+)

- **단기 클립 표본 한계:** 현재 15초 단일 오픈플레이 구간 기반이므로, 풀매치(90분) 단위 분할 집계와 시계열 시너지 추이 분석으로 확장 예정입니다.
- **스카우팅 DB ↔ 영상 역추적 연결:** 영상에서 추출한 핵심 허브 선수의 활동 반경·패스 성향을 32개 팀 스카우팅 DB와 매칭해 플레이 스타일이 가장 유사한 실제 프로 선수 TOP 3를 추천하는 기능을 계획 중입니다.
