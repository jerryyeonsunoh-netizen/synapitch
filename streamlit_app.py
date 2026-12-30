import os
import matplotlib.pyplot as plt
import streamlit as st
from scouting import SynapitchEngine
from llm_report import generate_scouting_report

st.set_page_config(page_title="Synapitch v0.7", page_icon="⚽", layout="wide")
from vision_tab import render_vision_tab

app_mode = st.radio(
    "메뉴 선택",
    ["🔍 AI 선수 스카우팅", "🎥 Vision-GNN 영상 전술 분석"],
    horizontal=True,
    label_visibility="collapsed",
)
if app_mode == "🎥 Vision-GNN 영상 전술 분석":
    render_vision_tab()
    st.stop()

@st.cache_resource
def load_engine():
    return SynapitchEngine(
        weights_path="artifacts/ens32_weights.pt",
        cache_path="artifacts/synapitch_cache.pkl",
    )


engine = load_engine()

server_key = ""
try:
    server_key = st.secrets.get("GEMINI_API_KEY", "")
except Exception:
    server_key = os.environ.get("GEMINI_API_KEY", "")

st.title("⚽ Synapitch v0.7 — AI 축구 영입 시뮬레이터")
st.caption(
    f"엔진: {engine.engine_version} | 검증 상관계수: {engine.ens32_corr:.3f} | "
    f"자동 상식 검증: {engine.pass_cnt}/4 PASSED | 지원 팀: {len(engine.team_list)}개국 (나이 기준: 2022 월드컵 당시 만 나이)"
)

sanity_cols = st.columns(len(engine.checks32))
for col, (name, val, ok) in zip(sanity_cols, engine.checks32):
    col.metric(label=f"{'✅' if ok else '❌'} {name.split('(')[0].strip()}", value=f"{val:+.4f}")

st.divider()

with st.sidebar:
    st.header("⚙️ 스카우팅 조건 설정")

    default_team_idx = engine.team_list.index("Argentina") if "Argentina" in engine.team_list else 0
    team_name = st.selectbox("🌍 분석할 팀 선택 (32개국)", options=engine.team_list, index=default_team_idx)

    slot_options = engine.get_slot_options(team_name)
    slot_label = st.selectbox("🎯 교체·보강할 슬롯 선택", options=slot_options, index=0)

    sort_choice = st.radio(
        "📈 영입 평가 기준",
        options=["⚡ 즉시전력 우선 (Safe_Score)", "🌱 잠재력·미래가치 우선 (Potential_Score)"],
        index=0,
        help="미래가치 모드는 포지션별 전성기 연령 곡선(에이징 커브)을 반영해 어린 선수의 성장 여력과 베테랑의 노쇠화 리스크를 반영합니다.",
    )
    sort_mode = "potential" if "잠재력" in sort_choice else "now"

    age_range = st.slider("🎂 영입 후보 나이 범위 (세)", 18, 39, (18, 32))
    strict_pos = st.checkbox("🛡️ 엄격한 동일 포지션 그룹만 보기", value=True, help="체크 해제 시 인접 포지션(예: 윙어↔공격수, 공미↔중미)까지 탐색합니다.")
    min_mins = st.slider("⏱️ 최소 출전 시간 (분)", 90, 300, 120, step=15)
    min_role_fit = st.slider("🧩 최소 전술 역할 유사도 (Role Fit %)", 45, 85, 62, step=1)
    max_own_gap = st.slider("📍 자기 진영 활동 비중 허용 차이 (%p)", 10, 40, 24, step=2)

    st.divider()
    key_help = "서버 키가 연결되어 있습니다. 비워두면 자동 사용됩니다." if server_key else "비워두면 정량 폴백 요약이 출력됩니다."
    user_api_key = st.text_input("🔑 Gemini API 키", type="password", placeholder="AIza...", help=key_help)

# GNN 시뮬레이션은 0.15초 내외이므로 조건 변경 시 즉시 업데이트
df_full, df_view, blocked, slot_info = engine.run_scouting(
    team_name=team_name,
    slot_label=slot_label,
    min_mins=int(min_mins),
    age_range=age_range,
    strict_pos=strict_pos,
    min_role_fit=float(min_role_fit),
    max_own_gap_pct=float(max_own_gap),
    sort_mode=sort_mode,
)

fig = engine.plot_results(df_full, df_view, slot_info, blocked)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

if df_view.empty:
    st.warning("조건을 통과한 후보가 없습니다. 나이 범위를 넓히거나, '엄격한 동일 포지션' 체크를 해제하거나, 최소 역할 유사도를 낮춰보세요.")
else:
    st.subheader(f"📊 [{team_name}] {slot_info['player']} 대체·보강 후보 TOP 10")
    st.dataframe(df_view, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("📝 수석 스카우터 AI 브리핑")

    state_key = f"{team_name}|{slot_label}|{sort_mode}|{age_range}|{strict_pos}|{min_mins}|{min_role_fit}|{max_own_gap}"
    if st.button("🚀 현재 조건으로 AI 스카우팅 보고서 작성", type="primary"):
        effective_key = user_api_key.strip() or server_key.strip()
        with st.spinner("수석 스카우터 AI가 v0.7 데이터를 분석해 보고서를 작성 중입니다..."):
            report_md = generate_scouting_report(engine, df_full, blocked, slot_info, effective_key)
        st.session_state["last_report_key"] = state_key
        st.session_state["last_report_md"] = report_md

    if st.session_state.get("last_report_key") == state_key and st.session_state.get("last_report_md"):
        report_md = st.session_state["last_report_md"]
        st.markdown(report_md)
        safe_name = f"{team_name}_{slot_info['player']}".replace(" ", "_")
        st.download_button(
            label="📄 스카우팅 보고서 다운로드 (.md)",
            data=report_md,
            file_name=f"Synapitch_v07_{safe_name}.md",
            mime="text/markdown",
        )
    else:
        st.info("위 차트와 표에서 원하는 조건을 맞춘 뒤, **'🚀 현재 조건으로 AI 스카우팅 보고서 작성'** 버튼을 누르면 맞춤 한글 브리핑이 생성됩니다.")
