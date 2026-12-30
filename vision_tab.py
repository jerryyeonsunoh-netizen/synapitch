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

MODEL_FALLBACK_ORDER = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-helium",
    "gemini-3.6-flash",
]

PERSPECTIVE_OPTIONS = [
    "기본 저장본 (step4_tactical_report.md)",
    "감독 관점 — 하프타임 전술 수정 지시",
    "상대 분석관 관점 — Team B #8 봉쇄 전략",
    "스카우터 관점 — 핵심 허브 ID #8 정밀 평가",
]

PRESET_REPORT_FILES = {
    "감독 관점 — 하프타임 전술 수정 지시": "report_manager.md",
    "상대 분석관 관점 — Team B #8 봉쇄 전략": "report_opponent.md",
    "스카우터 관점 — 핵심 허브 ID #8 정밀 평가": "report_scout.md",
}

VISION_SYSTEM_INSTRUCTION = """
너는 시내피치(Synapitch)의 수석 전술 분석관이자 수석 스카우터다.
경기 영상에서 추출한 공간·시너지 데이터를 해석하되, 리포트를 읽는 대상은 개발자가 아니라 '프로 축구 구단의 감독과 단장'이다.
내용을 얕게 요약하지 말고, 전술적 깊이와 인과관계를 살려 누구나 바로 경기 장면이 눈앞에 그려지는 자연스러운 한국어 축구 언어로 작성하라.

[문체·가독성 핵심 원칙 — 매우 중요]
1. 본문에서 영어 변수명이나 공학·그래프 용어(`Net Synergy`, `Attack Gain`, `Defense Risk`, `Nodes`, `Edges`, `Std`, `Impact`, `Two-Head GAT`, `GNN`, `x_sb`, `y_sb`, `depth_std_x`, `width_std_y`, `guardrail_status` 등)를 절대 그대로 쓰지 마라.
   - 반드시 살아있는 축구 언어로 자연스럽게 풀어써라:
     - Net Synergy → 종합 전술 효율 (양수일수록 팀 전체 공수 밸런스와 시너지 우위)
     - Attack Gain → 공격 전개 위협도 (클수록 상대 수비를 흔드는 전진·찬스 창출 힘)
     - Defense Risk → 수비 부담 / 실점 위험 (클수록 전환 시 뒷공간 노출 및 실점 리스크 증가)
     - Edges → 패스·압박 연결망 밀도 (숫자가 높을수록 좁게 뭉쳐 연결이 많음, 낮을수록 간결·직선적)
     - Std(±) → 예측 안정성 (편차가 작을수록 일관된 흐름, 클수록 변수에 따른 기복 가능성)
     - Hub Impact → 개인 전술 영향력 (해당 선수가 빠졌을 때 팀 전술 효율이 흔들리는 크기)
     - avg_pitch_x_sb → 팀 평균 라인 높이 (0에 가까울수록 자기 진영, 120에 가까울수록 상대 진영)
     - depth_std_x / width_std_y → 전후 종적 간격 / 좌우 횡적 폭
2. '축구 장면 먼저, 숫자는 괄호 속 근거로' 원칙을 철저히 지켜라.
   - 나쁜 예: "Team A는 Edges 45, Defense Risk +0.2478로 Net Synergy -0.1018을 기록했습니다."
   - 좋은 예: "Team A는 선수들이 좁게 뭉쳐 패스 선택지는 많았지만(연결망 45개), 공을 잃었을 때 배후 공간이 크게 열리며 수비 부담이 눈덩이처럼 불어났습니다(수비 부담 +0.2478, 종합 전술 효율 -0.1018)."
3. 겉핥기식으로 짧게 줄이지 마라. 각 수치가 실제 그라운드 위에서 어떤 간격, 압박, 빌드업, 역습 장면으로 나타나는지 구체적인 전술적 인과관계로 깊이 있게 풀어내라.

[사실 검증 가드레일]
1. 제공된 JSON과 패스 로그에 없는 선수 실명, 클럽명, 득점·실점, 경기 스코어, 이적료를 절대 지어내지 마라.
2. 선수는 반드시 `Team B #8`처럼 팀과 트래킹 ID로만 지칭하라.
3. 14.96초 단일 오픈플레이 구간 데이터 기준임을 자연스럽게 전제하고, 과장 없이 근거에 기반해 조언하라.
"""

PERSPECTIVE_TEMPLATES = {
    "감독 관점 — 하프타임 전술 수정 지시": """
[리포트 필수 구성 — 감독님 라커룸 하프타임 브리핑]
### 1. 한눈에 보는 전반전 진단 (핵심 결론)
- 14.96초 오픈플레이 장면이 보여주는 양 팀의 근본적인 전술 격차(Team A의 과밀 점유와 수비 불안 vs Team B의 간결하고 날카로운 전진)를 2~3문장으로 명쾌하게 정리하라.

### 2. 왜 이런 차이가 벌어졌는가 (그라운드 장면 해부)
- **Team A의 문제점:** 패스 연결망은 2배 이상 많은데 왜 공격 위협이 떨어지고 수비 부담만 커졌는지(선수 간격, 뒷공간 노출, 전환 속도 관점) 깊이 있게 설명하라.
- **Team B의 강점과 숨은 약점:** 적은 연결망으로도 어떻게 공격 효율을 극대화했는지, 그리고 예측 편차와 #8 의존도 뒤에 숨은 리스크가 무엇인지 분석하라.

### 3. 하프타임 즉시 수정 지시 3가지 (Team A / Team B 각각)
- 라커룸에서 선수들에게 바로 칠판에 그려줄 수 있을 정도로 구체적인 포지셔닝·간격·압박 지시를 팀별로 정리하라.

### 4. 후반전 벤치 체크포인트
- 지시가 제대로 먹히고 있는지 감독이 터치라인에서 맨눈으로 확인할 경기 장면 2가지를 짚어라.
""",
    "상대 분석관 관점 — Team B #8 봉쇄 전략": """
[리포트 필수 구성 — 상대 전력 분석관 대응 보고서]
### 1. 상대 핵심 위협 요약 (왜 #8을 막아야 하는가)
- Team B의 공격 전개가 왜 #8 한 명에게 집중되어 있으며, 이 선수를 방치했을 때 우리 팀에 어떤 치명적 장면이 벌어지는지 결론부터 제시하라.

### 2. Team B 빌드업 구조와 #8의 전술적 역할 해부
- Team B의 간결한 연결망 속에서 #8이 어떤 타이밍에 공을 받아 전방으로 방향을 열어주는지, 수치를 괄호 근거로 삼아 생생하게 설명하라.

### 3. #8 무력화 3단계 봉쇄 플랜
- **1단계 (패스 길목 차단):** 공이 #8에게 들어가기 전 차단하는 위치 선정과 커버 쉐도우 전략
- **2단계 (수신 순간 압박 트랩):** #8이 등지고 공을 잡았을 때 어느 방향으로 몰아넣고 압박할지
- **3단계 (봉쇄 이후 역습 전환):** #8을 고립시킨 뒤 Team B의 얇은 연결망 틈새를 찌르는 역습 시나리오

### 4. 봉쇄 작전 실행 시 주의할 함정
- #8에게 과도하게 수비가 쏠렸을 때 발생할 수 있는 반대편 공간 노출 리스크와 대응 원칙을 짚어라.
""",
    "스카우터 관점 — 핵심 허브 ID #8 정밀 평가": """
[리포트 필수 구성 — 수석 스카우터 선수 정밀 평가서]
### 1. 한눈에 보는 스카우팅 총평
- 짧은 오픈플레이 구간에서 Team B #8이 보여준 팀 전술 영향력이 어떤 유형의 선수에게서 나오는 가치인지 단장·감독 관점에서 요약하라.

### 2. 그라운드에서 드러난 핵심 강점 3가지
- ① 팀 연결 효율을 끌어올리는 공간 인지력, ② 공격 전개 기여도와 전진성, ③ 팀 전체 밸런스 안정화 관점에서 숫자를 괄호 근거로 깊이 있게 분석하라.

### 3. 리스크 및 한계 점검 (냉정한 시선)
- 표본(14.96초 단일 구간)의 한계, 팀 예측 편차가 다소 큰 점, 강한 대인 압박을 받았을 때의 탈압박 검증 필요성 등 스카우터로서 반드시 짚어야 할 의문점을 정리하라.

### 4. 풀매치 영상에서 꼭 검증할 체크포인트 3가지
- 이 선수의 영입·기용 가치를 최종 판단하기 위해 90분 전체 영상을 틀고 직접 확인해야 할 구체적인 플레이 장면 3가지를 제시하라.
""",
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
        "raw_json": {},
    }
    path = _find_file("synapitch_vision_gnn_summary.json")
    if not path:
        return summary

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        summary["raw_json"] = data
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


def _build_vision_payload(summary: dict) -> dict:
    passes_path = _find_file("synapitch_step3_5_passes.csv")
    passes_records = []
    if passes_path:
        try:
            passes_records = pd.read_csv(passes_path).to_dict(orient="records")
        except Exception:
            pass

    return {
        "clip_id": summary["clip_id"],
        "clip_duration_sec": summary["clip_duration_sec"],
        "teams": {
            summary["team_a_label"]: summary["team_a"],
            summary["team_b_label"]: summary["team_b"],
        },
        "open_play_passes_log": passes_records,
    }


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

    if not force_refresh:
        preset_md = _load_preset_report(perspective)
        if preset_md:
            return preset_md, "📁 사전 저장 파일 (API 호출 0회)"

    cache = _get_shared_report_cache()
    cache_key = f"v2::{summary['clip_id']}::{perspective}"
    if not force_refresh and cache_key in cache:
        return cache[cache_key], "⚡ 서버 캐시 적중 (API 호출 0회)"

    api_key = (user_api_key or "").strip() or _get_server_api_key()
    if not api_key:
        return (
            "⚠️ Gemini API 키가 없어 저장된 기본 리포트를 표시합니다.\n\n---\n\n" + saved_md,
            "⚠️ API 키 없음 (폴백)",
        )

    payload = _build_vision_payload(summary)
    section_guide = PERSPECTIVE_TEMPLATES.get(perspective, "")
    prompt = f"""
다음 JSON 영상 전술 데이터를 바탕으로, 요청된 관점(**{perspective}**)에 맞춰 감독·단장에게 보고하는 심층 전술 브리핑을 작성해 줘.
전문 개발 용어를 남발하지 말고, 축구를 아는 사람이 읽었을 때 그라운드 위의 간격·움직임·위험 장면이 생생하게 그려지도록 깊이 있게 써 줘.

{section_guide}

[영상 전술 데이터]
{json.dumps(payload, ensure_ascii=False, default=str)}
"""

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        last_err = None
        for model_name in MODEL_FALLBACK_ORDER:
            for attempt in range(2):
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=VISION_SYSTEM_INSTRUCTION,
                            temperature=0.35,
                        ),
                    )
                    if resp and getattr(resp, "text", None):
                        generated = resp.text.strip()
                        cache[cache_key] = generated
                        return generated, f"✨ 수석 분석관 브리핑 생성 완료 (`{model_name}` · 캐시 저장)"
                except Exception as e:
                    last_err = e
                    if "503" in str(e) and attempt == 0:
                        time.sleep(1.2)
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
        "Team A 종합 전술 효율",
        f"{float(ta['net_synergy_mean']):+.4f}",
        f"안정성 ±{float(ta['net_synergy_std']):.4f} | 연결망 {ta['edges']}개",
    )
    m2.metric(
        "Team B 종합 전술 효율",
        f"{float(tb['net_synergy_mean']):+.4f}",
        f"안정성 ±{float(tb['net_synergy_std']):.4f} | 연결망 {tb['edges']}개",
    )
    m3.metric(
        f"핵심 연결 축 (Team B #{tb.get('hub_id', 8)})",
        f"+{float(tb.get('hub_impact', 0.0313)):.4f}",
        "팀 전술 영향력 1위",
    )
    pass_cnt = len(pd.read_csv(passes_path)) if passes_path else (int(ta.get("open_play_passes", 2)) + int(tb.get("open_play_passes", 2)))
    m4.metric("오픈플레이 패스", f"{pass_cnt}건", f"공격 위협 우위: Team B (+{float(tb['attack_gain']) - float(ta['attack_gain']):.4f})")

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
        st.markdown("#### 🤖 수석 전술 분석관 AI 브리핑")
        perspective = st.selectbox("리포트 관점", PERSPECTIVE_OPTIONS)

        has_key = bool(_get_server_api_key())
        key_ph = "서버 API 키 자동 연결됨 (비워두면 서버 키 사용)" if has_key else "AIza... (최초 1회 생성 시 입력)"
        user_key = st.text_input("🔑 Gemini API 키", type="password", placeholder=key_ph, key="vision_gemini_key")

        col_btn, col_chk = st.columns([3, 1])
        with col_chk:
            force_refresh = st.checkbox("강제 재생성", value=False, help="캐시를 무시하고 새로 생성합니다.")
        with col_btn:
            run_clicked = st.button("✨ 선택한 관점으로 브리핑 보기", type="primary", use_container_width=True)

        if "vision_report_md" not in st.session_state:
            st.session_state["vision_report_md"] = saved_md
            st.session_state["vision_report_badge"] = "📁 기본 저장본 (API 호출 0회)"
            st.session_state["vision_report_fname"] = "synapitch_step4_tactical_report.md"

        if run_clicked:
            with st.spinner("수석 전술 분석관 브리핑을 작성 중입니다..."):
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
            label=f"💾 현재 브리핑 저장 ({st.session_state['vision_report_fname']})",
            data=st.session_state["vision_report_md"],
            file_name=st.session_state["vision_report_fname"],
            mime="text/markdown",
            help="이 파일을 artifacts/snmot120/에 올려두면 서버 재시작 후에도 API를 전혀 쓰지 않습니다.",
        )
