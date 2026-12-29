import os
import matplotlib.pyplot as plt
import streamlit as st
from scouting import SynapitchEngine
from llm_report import generate_scouting_report

st.set_page_config(page_title="Synapitch v0.5", page_icon="⚽", layout="wide")


@st.cache_resource
def load_engine():
    return SynapitchEngine(
        weights_path="artifacts/ens32_weights.pt",
        cache_path="artifacts/synapitch_cache.pkl",
    )


engine = load_engine()

# Streamlit Cloud Secrets 또는 환경변수에서 서버 API 키 자동 확인
server_key = ""
try:
    server_key = st.secrets.get("GEMINI_API_KEY", "")
except Exception:
    server_key = os.environ.get("GEMINI_API_KEY", "")

st.title("⚽ Synapitch v0.5 — AI 팀 시너지 시뮬레이터 & 스카우팅 코파일럿")
st.caption(
    f"엔진: {engine.engine_version} | 검증 상관계수: {engine.ens32_corr:.3f} | 자동 상식 검증: {engine.pass_cnt}/4 PASSED"
)

sanity_cols = st.columns(len(engine.checks32))
for col, (name, val, ok) in zip(sanity_cols, engine.checks32):
    col.metric(label=f"{'✅' if ok else '❌'} {name.split('(')[0].strip()}", value=f"{val:+.4f}")

st.divider()

with st.sidebar:
    st.header("⚙️ 시뮬레이션 설정")
    slot_label = st.selectbox(
        "🎯 교체·보강할 슬롯 선택 (Argentina)",
        options=engine.slot_options,
        index=engine.slot_options.index(engine.default_slot),
    )
    min_mins = st.slider("최소 출전 시간 (분)", 60, 300, 120, step=15)
    min_role_fit = st.slider("최소 전술 역할 유사도 (Role Fit %)", 50, 85, 68, step=1)
    max_own_gap = st.slider("자기 진영 활동 비중 허용 차이 (%p)", 10, 40, 20, step=5)
    use_llm = st.checkbox("📝 수석 스카우터 AI 한글 리포트 작성", value=True)

    key_help = "서버 키가 연결되어 있습니다. 비워두면 자동 사용됩니다." if server_key else "비워두면 정량 폴백 요약이 출력됩니다."
    user_api_key = st.text_input("🔑 Gemini API 키", type="password", placeholder="AIza...", help=key_help)
    run_clicked = st.button("🚀 시내피치 시뮬레이션 실행", type="primary", use_container_width=True)

if run_clicked or "initialized" not in st.session_state:
    st.session_state["initialized"] = True
    with st.spinner("Two-Head GNN 앙상블 시뮬레이션 실행 중..."):
        df_full, df_view, blocked, slot_info = engine.run_scouting(
            slot_label=slot_label,
            min_mins=int(min_mins),
            min_role_fit=float(min_role_fit),
            max_own_gap_pct=float(max_own_gap),
        )
        fig = engine.plot_results(df_full, df_view, slot_info, blocked)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    if df_view.empty:
        st.warning("조건을 통과한 후보가 없습니다. 왼쪽 사이드바에서 최소 역할 유사도를 낮춰보세요.")
    else:
        st.subheader("📊 상세 검증 지표 TOP 10")
        st.dataframe(df_view, use_container_width=True, hide_index=True)

        if use_llm:
            effective_key = user_api_key.strip() or server_key.strip()
            with st.spinner("수석 스카우터 AI가 보고서를 작성 중입니다..."):
                report_md = generate_scouting_report(engine, df_full, blocked, slot_info, effective_key)
        else:
            report_md = "ℹ️ AI 리포트 생성이 꺼져 있습니다. 왼쪽 체크박스를 켠 뒤 다시 실행해 주세요."

        st.subheader("📝 수석 스카우터 AI 브리핑")
        st.markdown(report_md)

        safe_slot = slot_info["player"].replace(" ", "_")
        st.download_button(
            label="📄 스카우팅 보고서 다운로드 (.md)",
            data=report_md,
            file_name=f"Synapitch_Report_{safe_slot}.md",
            mime="text/markdown",
        )
