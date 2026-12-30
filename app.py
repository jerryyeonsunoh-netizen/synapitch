import os
import tempfile
import gradio as gr
import pandas as pd
from scouting import SynapitchEngine
from llm_report import generate_scouting_report
from vision_tab import build_vision_tab

# 서버 시작 시 사전 학습 가중치 & 캐시 즉시 로드 (약 0.2초)
engine = SynapitchEngine(
    weights_path="artifacts/ens32_weights.pt",
    cache_path="artifacts/synapitch_cache.pkl",
)

HAS_SERVER_KEY = bool(os.environ.get("GEMINI_API_KEY", "").strip())


def run_app(slot_label, min_mins, min_role_fit, max_own_gap, use_llm, user_api_key):
    df_full, df_view, blocked, slot_info = engine.run_scouting(
        slot_label=slot_label,
        min_mins=int(min_mins),
        min_role_fit=float(min_role_fit),
        max_own_gap_pct=float(max_own_gap),
    )
    fig = engine.plot_results(df_full, df_view, slot_info, blocked)

    if df_view.empty:
        return fig, pd.DataFrame(), "⚠️ 조건을 통과한 후보가 없습니다. 최소 역할 유사도를 낮춰보세요.", None

    if use_llm:
        report_md = generate_scouting_report(engine, df_full, blocked, slot_info, user_api_key)
    else:
        report_md = "ℹ️ AI 리포트 생성이 꺼져 있습니다. 체크 후 다시 실행하면 한글 브리핑이 작성됩니다."

    # 다운로드용 .md 리포트 임시 파일 생성
    safe_slot = slot_info["player"].replace(" ", "_")
    tmp_path = os.path.join(tempfile.gettempdir(), f"Synapitch_Report_{safe_slot}.md")
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    return fig, df_view, report_md, tmp_path


sanity_md = " | ".join(
    f"{'✅' if ok else '❌'} {name.split('(')[0].strip()} (`{val:+.4f}`)"
    for name, val, ok in engine.checks32
)

with gr.Blocks(title="Synapitch v0.8 — AI Football Scouting & Vision-GNN") as demo:
    gr.Markdown(
        f"""
        # ⚽ Synapitch v0.8 — AI 팀 시너지 시뮬레이터 & Vision-GNN 전술 분석
        **엔진:** `{engine.engine_version}` | **검증 상관계수:** `{engine.ens32_corr:.3f}` | **자동 상식 검증:** `{engine.pass_cnt}/4 PASSED`  
        {sanity_md}
        """
    )

    with gr.Tabs():
        with gr.Tab("🔍 AI 선수 스카우팅"):
            with gr.Row():
                with gr.Column(scale=1):
                    slot_dd = gr.Dropdown(
                        choices=engine.slot_options,
                        value=engine.default_slot,
                        label="🎯 교체·보강할 슬롯 선택 (Argentina)",
                    )
                    mins_sl = gr.Slider(60, 300, value=120, step=15, label="최소 출전 시간 (분)")
                    fit_sl = gr.Slider(50, 85, value=68, step=1, label="최소 전술 역할 유사도 (Role Fit %)")
                    own_sl = gr.Slider(10, 40, value=20, step=5, label="자기 진영 활동 비중 허용 차이 (%p)")
                    llm_chk = gr.Checkbox(value=True, label="📝 수석 스카우터 AI 한글 리포트 작성")

                    key_label = (
                        "🔑 Gemini API 키 (서버 키 자동 연결됨 · 개인 키로 덮어쓰기 가능)"
                        if HAS_SERVER_KEY
                        else "🔑 Gemini API 키 (비워두면 정량 폴백 요약 출력)"
                    )
                    key_tb = gr.Textbox(value="", type="password", label=key_label, placeholder="AIza...")
                    run_btn = gr.Button("🚀 시내피치 시뮬레이션 실행", variant="primary")
                    dl_file = gr.File(label="📄 생성된 스카우팅 보고서 다운로드 (.md)")

                with gr.Column(scale=2):
                    plot_out = gr.Plot(label="GNN 앙상블 시너지 TOP 10 & 1위 후보 스타일 비교")
                    table_out = gr.Dataframe(label="상세 검증 지표 표", interactive=False)

            report_out = gr.Markdown(label="수석 스카우터 AI 브리핑")

            run_btn.click(
                fn=run_app,
                inputs=[slot_dd, mins_sl, fit_sl, own_sl, llm_chk, key_tb],
                outputs=[plot_out, table_out, report_out, dl_file],
            )

        with gr.Tab("🎥 Vision-GNN 영상 전술 분석"):
            build_vision_tab(HAS_SERVER_KEY)

if __name__ == "__main__":
    demo.launch()
