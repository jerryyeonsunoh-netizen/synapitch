import glob
import json
import os
import time
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ARTIFACT_DIR = "artifacts/snmot120"

PERSPECTIVE_OPTIONS = [
    "기본 저장본 (step4_tactical_report.md)",
    "감독 관점 — 하프타임 전술 수정 지시",
    "상대 분석관 관점 — Team B #8 봉쇄 전략",
    "스카우터 관점 — 핵심 허브 ID #8 정밀 평가",
]

# artifacts/snmot120/ 안에 아래 파일이 있으면 API 호출 없이 영구 로드
PRESET_REPORT_FILES = {
    "감독 관점 — 하프타임 전술 수정 지시": "report_manager.md",
    "상대 분석관 관점 — Team B #8 봉쇄 전략": "report_opponent.md",
    "스카우터 관점 — 핵심 허브 ID #8 정밀 평가": "report_scout.md",
}

DEFAULT_SUMMARY = {
    "clip_id": "SNMOT-120",
    "clip_duration_sec": 14.96,
    "team_a_label": "Team A (White/Green)",
    "team_b_label": "Team B (Red)",
    "team_a": {
        "nodes": 11,
        "edges": 45,
        "net_synergy_mean": -0.1018,
        "net_synergy_std": 0.0409,
        "attack_gain": 0.1460,
        "defense_risk": 0.2478,
        "guardrail_status": "PASS",
        "open_play_passes": 2,
        "top3_key_players": [],
    },
    "team_b": {
        "nodes": 11,
        "edges": 20,
        "net_synergy_mean": 0.0529,
        "net_synergy_std": 0.0575,
        "attack_gain": 0.2353,
        "defense_risk": 0.1823,
        "guardrail_status": "PASS",
        "open_play_passes": 2,
        "hub_id": 8,
        "hub_impact": 0.0313,
        "top3_key_players": [],
    },
}


@st.cache_resource
def _get_shared_report_cache() -> dict:
    """모든 접속자가 공유하는 서버 메모리 캐시 (성공한 리포트만 저장)."""
    return {}


def _find_file(filename: str):
    direct = os.path.join(ARTIFACT_DIR, filename)
    if os.path.exists(direct):
        return direct
    for pattern in [os.path.join("artifacts", "**", filename), os.path.join("**", filename)]:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            return matches[0]
    return None


def _get_server_api_key() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            val = str(st.secrets["GEMINI_API_KEY"]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


def _extract_hub(team_dict: dict, default_id: int = 8, default_impact: float = 0.0313):
    top3 = team_dict.get("top3_key_players") or []
    if isinstance(top3, list) and len(top3) > 0:
        first = top3[0]
        if isinstance(first, dict):
            pid = (
                first.get("track_id")
                or first.get("player_id")
                or first.get("id")
                or default_id
            )
            imp = (
                first.get("impact")
                or first.get("net_impact")
                or first.get("synergy_impact")
                or first.get("delta_net")
                or default_impact
            )
            try:
                return int(float(pid)), float(imp)
            except (ValueError, TypeError):
                pass
    return default_id, default_impact


@st.cache_data(show_spinner=False)
def load_summary() -> dict:
    summary = {
        "clip_id": DEFAULT_SUMMARY["clip_id"],
        "clip_duration_sec": DEFAULT_SUMMARY["clip_duration_sec"],
        "team_a_label": DEFAULT_SUMMARY["team_a_label"],
        "team_b_label": DEFAULT_SUMMARY["team_b_label"],
        "team_a": DEFAULT_SUMMARY["team_a"].copy(),
        "team_b": DEFAULT_SUMMARY["team_b"].copy(),
    }
    path = _find_file("synapitch_vision_gnn_summary.json")
    if not path:
        return summary

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        summary["clip_id"] = data.get("clip_id", summary["clip_id"])
        summary["clip_duration_sec"] = float(data.get("clip_duration_sec", summary["clip_duration_sec"]))

        teams = data.get("teams", {})
        for k, v in teams.items():
            if not isinstance(v, dict):
                continue
            kl = k.lower()
            if "team a" in kl or kl in ("a", "team_a"):
                summary["team_a_label"] = k
                summary["team_a"].update(v)
            elif "team b" in kl or kl in ("b", "team_b"):
                summary["team_b_label"] = k
                summary["team_b"].update(v)
                hid, himp = _extract_hub(v)
                summary["team_b"]["hub_id"] = hid
                summary["team_b"]["hub_impact"] = himp
    except Exception:
        pass
    return summary


@st.cache_data(show_spinner=False)
def load_saved_report() -> str:
    path = _find_file("synapitch_step4_tactical_report.md")
    if path:
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read().strip()
            if text:
                return text
        except Exception:
            pass
    return "저장된 전술 리포트(`artifacts/snmot120/synapitch_step4_tactical_report.md`)를 찾지 못했습니다."


def _load_preset_report(perspective: str):
    fname = PRESET_REPORT_FILES.get(perspective)
    if not fname:
        return None
    path = _find_file(fname)
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        return text if text else None
    except Exception:
        return None


def _draw_statsbomb_pitch(ax):
    ax.set_facecolor("#14532d")
    lc = "#e2e8f0"
    lw = 1.2

    ax.add_patch(patches.Rectangle((0, 0), 120, 80, fill=False, ec=lc, lw=1.6))
    ax.plot([60, 60], [0, 80], color=lc, lw=lw)
    ax.add_patch(patches.Circle((60, 40), 9.15, fill=False, ec=lc, lw=lw))
    ax.scatter([60], [40], color=lc, s=16, zorder=2)

    ax.add_patch(patches.Rectangle((0, 18), 18, 44, fill=False, ec=lc, lw=lw))
    ax.add_patch(patches.Rectangle((102, 18), 18, 44, fill=False, ec=lc, lw=lw))
    ax.add_patch(patches.Rectangle((0, 30), 6, 20, fill=False, ec=lc, lw=lw))
    ax.add_patch(patches.Rectangle((114, 30), 6, 20, fill=False, ec=lc, lw=lw))
    ax.scatter([12, 108], [40, 40], color=lc, s=14, zorder=2)

    ax.set_xlim(-3, 123)
    ax.set_ylim(83, -3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_pitch_network(team_filter: str, summary: dict):
    fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    _draw_statsbomb_pitch(ax)

    coords_path = _find_file("synapitch_step3_5_2d_coords.csv")
    passes_path = _find_file("synapitch_step3_5_passes.csv")
    hub_id = str(summary["team_b"].get("hub_id", 8))
    hub_impact = float(summary["team_b"].get("hub_impact", 0.0313))

    if coords_path:
        cdf = pd.read_csv(coords_path)
        t_series = cdf["type"].astype(str).str.strip()

        ball_df = cdf[t_series.str.upper() == "BALL"].dropna(subset=["x_sb", "y_sb"]).sort_values("frame")
        if not ball_df.empty:
            ax.plot(
                ball_df["x_sb"],
                ball_df["y_sb"],
                color="#facc15",
                ls="--",
                lw=1.8,
                alpha=0.9,
                label="Ball Path",
                zorder=3,
            )

        player_mask = t_series.isin(["Team A", "Team B"])
        pdf = cdf[player_mask].dropna(subset=["x_sb", "y_sb"]).copy()
        if not pdf.empty:
            pdf["_pid"] = pdf["track_id"].apply(lambda v: str(int(float(v))))
            avg_df = pdf.groupby(["type", "_pid"], as_index=False)[["x_sb", "y_sb"]].mean()

            shown = set()
            for _, row in avg_df.iterrows():
                tm, pid = row["type"], row["_pid"]
                px, py = float(row["x_sb"]), float(row["y_sb"])

                if team_filter == "Team A만" and tm != "Team A":
                    continue
                if team_filter == "Team B만" and tm != "Team B":
                    continue

                is_hub = (tm == "Team B" and pid == hub_id)
                lbl = (summary["team_a_label"] if tm == "Team A" else summary["team_b_label"]) if tm not in shown else None
                if lbl:
                    shown.add(tm)

                face = "#f8fafc" if tm == "Team A" else "#ef4444"
                edge = "#facc15" if is_hub else ("#22c55e" if tm == "Team A" else "#ffffff")
                txt_c = "#0f172a" if tm == "Team A" else "#ffffff"

                ax.scatter(
                    px,
                    py,
                    s=370 if is_hub else 220,
                    color=face,
                    edgecolors=edge,
                    linewidths=3.0 if is_hub else 1.8,
                    zorder=6 if is_hub else 5,
                    label=lbl,
                )
                ax.text(px, py, pid, color=txt_c, fontsize=8, fontweight="bold", ha="center", va="center", zorder=7)
                if is_hub:
                    ax.text(
                        px,
                        py - 4.5,
                        f"Hub #{pid} (+{hub_impact:.4f})",
                        color="#fde047",
                        fontsize=8,
                        fontweight="bold",
                        ha="center",
                        zorder=8,
                        bbox=dict(boxstyle="round,pad=0.22", fc="#0f172a", ec="#facc15", alpha=0.9),
                    )
    else:
        ax.text(60, 40, "2D coords CSV not found", color="#fde047", ha="center", fontsize=11)

    if passes_path:
        psdf = pd.read_csv(passes_path)
        for _, row in psdf.iterrows():
            tm = str(row.get("team", "")).strip()
            if team_filter == "Team A만" and "A" not in tm:
                continue
            if team_filter == "Team B만" and "B" not in tm:
                continue
            try:
                x1, y1 = float(row["x"]), float(row["y"])
                x2, y2 = float(row["end_x"]), float(row["end_y"])
            except (KeyError, ValueError, TypeError):
                continue

            arrow_c = "#86efac" if "A" in tm else "#fca5a5"
            ax.annotate(
                "",
                xy=(x2, y2),
                xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=arrow_c, lw=2.4, mutation_scale=14, alpha=0.92),
                zorder=4,
            )

    ax.set_title(
        f"{summary['clip_id']} StatsBomb (120x80) 2D Pass Network & Ball Path",
        color="#f8fafc",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(
            loc="upper right",
            facecolor="#0f172a",
            edgecolor="#475569",
            labelcolor="#f8fafc",
            fontsize=8.2,
            framealpha=0.9,
        )
    fig.tight_layout()
    return fig


def plot_gnn_dashboard(summary: dict):
    ta, tb = summary["team_a"], summary["team_b"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=120, gridspec_kw={"width_ratios": [1.55, 1]})
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    metrics = ["Attack Gain", "Defense Risk", "Net Synergy"]
    a_vals = [float(ta["attack_gain"]), float(ta["defense_risk"]), float(ta["net_synergy_mean"])]
    b_vals = [float(tb["attack_gain"]), float(tb["defense_risk"]), float(tb["net_synergy_mean"])]
    a_err = [0, 0, float(ta["net_synergy_std"])]
    b_err = [0, 0, float(tb["net_synergy_std"])]

    x = np.arange(len(metrics))
    w = 0.34
    bars_a = ax1.bar(
        x - w / 2, a_vals, w, yerr=a_err, capsize=4,
        color="#22c55e", edgecolor="#dcfce7", ecolor="#f8fafc", label="Team A"
    )
    bars_b = ax1.bar(
        x + w / 2, b_vals, w, yerr=b_err, capsize=4,
        color="#ef4444", edgecolor="#fecaca", ecolor="#f8fafc", label="Team B"
    )
    ax1.axhline(0, color="#94a3b8", lw=1.0, ls="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontweight="bold")
    ax1.set_title("Two-Head GAT 5-Ensemble Scores", color="#f8fafc", fontsize=11, fontweight="bold", pad=8)
    ax1.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

    for bars in (bars_a, bars_b):
        for bar in bars:
            h = bar.get_height()
            offset = 0.015 if h >= 0 else -0.025
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + offset,
                f"{h:+.4f}",
                ha="center",
                va="bottom" if h >= 0 else "top",
                color="#f8fafc",
                fontsize=8,
                fontweight="bold",
            )
    ax1.set_ylim(min(a_vals + b_vals) - 0.11, max(a_vals + b_vals) + 0.08)

    teams = [f"Team A\n({ta['nodes']} Nodes)", f"Team B\n({tb['nodes']} Nodes)"]
    edges = [int(ta["edges"]), int(tb["edges"])]
    ebars = ax2.barh(teams, edges, color=["#22c55e", "#ef4444"], height=0.45)
    ax2.set_title("Tactical Graph Edges", color="#f8fafc", fontsize=11, fontweight="bold", pad=8)
    ax2.set_xlim(0, max(edges) * 1.32)
    for bar, val in zip(ebars, edges):
        ax2.text(
            val + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{val} edges",
            va="center",
            color="#f8fafc",
            fontsize=9,
            fontweight="bold",
        )

    hub_text = (
        f"KEY HUB: Team B ID #{tb.get('hub_id', 8)}\n"
        f"Synergy Impact: +{float(tb.get('hub_impact', 0.0313)):.4f}\n"
        f"Net Gap: Team B +{(b_vals[2] - a_vals[2]):.4f}"
    )
    ax2.text(
        0.5,
        -0.28,
        hub_text,
        transform=ax2.transAxes,
        ha="center",
        va="top",
        color="#fde047",
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.45", fc="#0f172a", ec="#facc15", lw=1.2),
    )

    fig.tight_layout()
    return fig


def _get_or_generate_report(
    perspective: str,
    user_api_key: str,
    summary: dict,
    saved_md: str,
    force_refresh: bool = False,
):
    """저장 파일 -> 서버 공유 캐시 -> Gemini API 순으로 조회 (오류는 캐시하지 않음)."""
    if perspective.startswith("기본 저장본"):
        return saved_md, "📁 기본 저장본 (API 호출 0회)"

    # 1) 사전 저장된 .md 파일이 있으면 영구 캐시로 즉시 반환
    if not force_refresh:
        preset_md = _load_preset_report(perspective)
        if preset_md:
            return preset_md, "📁 사전 저장 파일 (API 호출 0회)"

    # 2) 서버 공유 메모리 캐시 확인
    cache = _get_shared_report_cache()
    cache_key = f"{summary['clip_id']}::{perspective}"
    if not force_refresh and cache_key in cache:
        return cache[cache_key], "⚡ 서버 캐시 적중 (API 호출 0회)"

    # 3) 캐시 미스 시에만 Gemini API 호출
    api_key = (user_api_key or "").strip() or _get_server_api_key()
    if not api_key:
        return (
            "⚠️ Gemini API 키가 없어 저장된 기본 리포트를 표시합니다.\n\n---\n\n" + saved_md,
            "⚠️ API 키 없음 (폴백)",
        )

    ta, tb = summary["team_a"], summary["team_b"]
    prompt = f"""
당신은 프로 축구 구단의 수석 데이터 전술 분석관입니다.
아래 {summary['clip_id']} ({summary['clip_duration_sec']}초 오픈플레이) Vision-GNN 분석 결과를 바탕으로,
요청된 관점(**{perspective}**)에 맞춰 한국어 마크다운 전술 브리핑을 간결하고 실전적으로 작성하세요.

[Two-Head GAT 5-앙상블 수치]
- {summary['team_a_label']} (Nodes {ta['nodes']} / Edges {ta['edges']}): Net {ta['net_synergy_mean']:+.4f} (±{ta['net_synergy_std']:.4f}) | Att {ta['attack_gain']:+.4f} | Def {ta['defense_risk']:+.4f}
- {summary['team_b_label']} (Nodes {tb['nodes']} / Edges {tb['edges']}): Net {tb['net_synergy_mean']:+.4f} (±{tb['net_synergy_std']:.4f}) | Att {tb['attack_gain']:+.4f} | Def {tb['defense_risk']:+.4f}
- 핵심 허브: Team B ID #{tb.get('hub_id', 8)} (Impact +{float(tb.get('hub_impact', 0.0313)):.4f})

[기존 분석 참고]
{saved_md[:1500]}
"""

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        last_err = None
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt,
                )
                if getattr(resp, "text", None):
                    generated = resp.text.strip()
                    cache[cache_key] = generated  # 성공 시에만 캐시 저장
                    return generated, "✨ Gemini 신규 생성 완료 (이후 요청부터 캐시 적용)"
            except Exception as e:
                last_err = e
                if "503" in str(e) and attempt == 0:
                    time.sleep(1.5)
                    continue
                break
        return (
            f"⚠️ Gemini 호출 오류로 저장된 리포트를 표시합니다. (`{last_err}`)\n\n---\n\n" + saved_md,
            "⚠️ API 오류 (폴백 · 미캐시)",
        )
    except Exception as e:
        return (
            f"⚠️ Gemini 클라이언트 오류로 기본 리포트를 표시합니다. (`{e}`)\n\n---\n\n" + saved_md,
            "⚠️ 클라이언트 오류 (폴백)",
        )


def render_vision_tab():
    summary = load_summary()
    ta, tb = summary["team_a"], summary["team_b"]
    saved_md = load_saved_report()
    video_path = _find_file("synapitch_snmot120_web.mp4")
    passes_path = _find_file("synapitch_step3_5_passes.csv")

    st.subheader(f"🎥 {summary['clip_id']} Vision → GNN 엔드투엔드 전술 분석")
    st.caption(f"YOLO26l + BoT-SORT · StatsBomb(120×80) · Two-Head GAT 5-앙상블 · {summary['clip_duration_sec']}초 오픈플레이")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Team A Net Synergy",
        f"{float(ta['net_synergy_mean']):+.4f}",
        f"±{float(ta['net_synergy_std']):.4f} | Edges {ta['edges']}",
    )
    m2.metric(
        "Team B Net Synergy",
        f"{float(tb['net_synergy_mean']):+.4f}",
        f"±{float(tb['net_synergy_std']):.4f} | Edges {tb['edges']}",
    )
    m3.metric(
        f"핵심 허브 (Team B #{tb.get('hub_id', 8)})",
        f"+{float(tb.get('hub_impact', 0.0313)):.4f}",
        "Synergy Impact 1위",
    )
    pass_cnt = len(pd.read_csv(passes_path)) if passes_path else (int(ta.get("open_play_passes", 2)) + int(tb.get("open_play_passes", 2)))
    m4.metric("오픈플레이 패스", f"{pass_cnt}건", f"Att 우위: Team B (+{float(tb['attack_gain']) - float(ta['attack_gain']):.4f})")

    st.divider()

    col_vid, col_pitch = st.columns(2, gap="medium")
    with col_vid:
        st.markdown("#### 🎬 전술 트래킹 영상 (H.264)")
        if video_path:
            st.video(video_path)
        else:
            st.warning("`artifacts/snmot120/synapitch_snmot120_web.mp4` 파일을 찾지 못했습니다.")

    with col_pitch:
        st.markdown("#### 🗺️ StatsBomb (120×80) 2D 패스망 & 볼 궤적")
        team_filter = st.radio(
            "팀 필터",
            ["전체", "Team A만", "Team B만"],
            horizontal=True,
            label_visibility="collapsed",
        )
        fig_pitch = plot_pitch_network(team_filter, summary)
        st.pyplot(fig_pitch, use_container_width=True)
        plt.close(fig_pitch)

    st.divider()

    col_gnn, col_rep = st.columns(2, gap="medium")
    with col_gnn:
        st.markdown("#### 📊 Two-Head GAT 5-앙상블 시너지 대시보드")
        fig_gnn = plot_gnn_dashboard(summary)
        st.pyplot(fig_gnn, use_container_width=True)
        plt.close(fig_gnn)

        st.markdown("#### 📋 추출된 오픈플레이 패스 로그")
        if passes_path:
            st.dataframe(pd.read_csv(passes_path), use_container_width=True, hide_index=True)
        else:
            st.info("패스 CSV 파일이 없습니다.")

    with col_rep:
        st.markdown("#### 🤖 Gemini AI 전술 브리핑")
        perspective = st.selectbox("리포트 관점", PERSPECTIVE_OPTIONS)

        has_key = bool(_get_server_api_key())
        key_ph = "서버 API 키 자동 연결됨 (비워두면 서버 키 사용)" if has_key else "AIza... (최초 1회 생성 시 입력)"
        user_key = st.text_input("🔑 Gemini API 키", type="password", placeholder=key_ph, key="vision_gemini_key")

        col_btn, col_chk = st.columns([3, 1])
        with col_chk:
            force_refresh = st.checkbox("강제 재생성", value=False, help="캐시를 무시하고 새로 생성합니다.")
        with col_btn:
            run_clicked = st.button("✨ 선택한 관점으로 리포트 보기", type="primary", use_container_width=True)

        if "vision_report_md" not in st.session_state:
            st.session_state["vision_report_md"] = saved_md
            st.session_state["vision_report_badge"] = "📁 기본 저장본 (API 호출 0회)"
            st.session_state["vision_report_fname"] = "synapitch_step4_tactical_report.md"

        if run_clicked:
            with st.spinner("전술 브리핑을 불러오는 중입니다..."):
                md_text, badge = _get_or_generate_report(
                    perspective, user_key, summary, saved_md, force_refresh=force_refresh
                )
            st.session_state["vision_report_md"] = md_text
            st.session_state["vision_report_badge"] = badge
            st.session_state["vision_report_fname"] = PRESET_REPORT_FILES.get(
                perspective, "synapitch_step4_tactical_report.md"
            )

        st.caption(st.session_state["vision_report_badge"])
        st.markdown(st.session_state["vision_report_md"])

        st.download_button(
            label=f"💾 현재 리포트 저장 ({st.session_state['vision_report_fname']})",
            data=st.session_state["vision_report_md"],
            file_name=st.session_state["vision_report_fname"],
            mime="text/markdown",
            help="이 파일을 artifacts/snmot120/에 올려두면 서버 재시작 후에도 API를 전혀 쓰지 않습니다.",
        )
