import glob
import json
import os
import time
import gradio as gr
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ARTIFACT_DIR = "artifacts/snmot120"

DEFAULT_SUMMARY = {
    "sequence": "SNMOT-120",
    "duration_sec": 14.96,
    "pass_count": 4,
    "team_a": {
        "nodes": 11,
        "edges": 45,
        "net": -0.1018,
        "std": 0.0409,
        "att": 0.1460,
        "def": 0.2478,
    },
    "team_b": {
        "nodes": 11,
        "edges": 20,
        "net": 0.0529,
        "std": 0.0575,
        "att": 0.2353,
        "def": 0.1823,
        "hub_id": 8,
        "hub_impact": 0.0313,
    },
}


def _find_file(filename: str):
    """artifacts/snmot120 및 하위 폴더에서 파일을 자동 탐색합니다."""
    direct = os.path.join(ARTIFACT_DIR, filename)
    if os.path.exists(direct):
        return direct
    matches = glob.glob(os.path.join("artifacts", "**", filename), recursive=True)
    return matches[0] if matches else None


def _pick_col(df: pd.DataFrame, candidates):
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _format_id(val) -> str:
    try:
        return str(int(float(val)))
    except (ValueError, TypeError):
        return str(val)


def _normalize_team(series: pd.Series) -> pd.Series:
    """팀 표기(0/1, 1/2, Team A/B 등)를 'Team A', 'Team B'로 통일합니다."""
    vals = series.astype(str).str.strip()
    mapped = pd.Series(index=series.index, dtype="object")

    for idx, v in vals.items():
        vl = v.lower()
        if "ball" in vl or vl in ("-1", "nan", "none", ""):
            mapped.at[idx] = "Ball"
        elif vl in ("a", "team a", "team_a", "teama"):
            mapped.at[idx] = "Team A"
        elif vl in ("b", "team b", "team_b", "teamb"):
            mapped.at[idx] = "Team B"
        else:
            mapped.at[idx] = v

    remaining = sorted(
        {v for v in mapped.dropna().unique() if v not in ("Team A", "Team B", "Ball")}
    )
    if len(remaining) >= 1:
        mapped = mapped.replace(remaining[0], "Team A")
    if len(remaining) >= 2:
        mapped = mapped.replace(remaining[1], "Team B")
    return mapped


def _extract_team_metrics(raw: dict, fallback: dict) -> dict:
    if not isinstance(raw, dict):
        return fallback.copy()
    out = fallback.copy()
    key_map = {
        "nodes": ["nodes", "num_nodes", "n_nodes"],
        "edges": ["edges", "num_edges", "n_edges"],
        "net": ["net", "net_synergy", "net_mean", "mean_net", "synergy_net"],
        "std": ["std", "net_std", "std_net", "synergy_std"],
        "att": ["att", "att_synergy", "att_mean", "attack", "mean_att"],
        "def": ["def", "def_synergy", "def_mean", "defense", "mean_def"],
        "hub_id": ["hub_id", "key_hub_id", "mvp_id", "top_player_id"],
        "hub_impact": ["hub_impact", "key_hub_impact", "mvp_impact", "top_impact"],
    }
    lower_raw = {k.lower(): v for k, v in raw.items()}
    for target, candidates in key_map.items():
        for c in candidates:
            if c in lower_raw and lower_raw[c] is not None:
                try:
                    out[target] = int(lower_raw[c]) if target in ("nodes", "edges", "hub_id") else float(lower_raw[c])
                except (ValueError, TypeError):
                    pass
                break
    return out


def load_summary() -> dict:
    summary = {
        "sequence": DEFAULT_SUMMARY["sequence"],
        "duration_sec": DEFAULT_SUMMARY["duration_sec"],
        "pass_count": DEFAULT_SUMMARY["pass_count"],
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
        if isinstance(data, dict):
            teams = data.get("teams", data)
            for k, v in teams.items():
                kl = str(k).lower().replace(" ", "_")
                if kl in ("team_a", "a", "team0", "0"):
                    summary["team_a"] = _extract_team_metrics(v, summary["team_a"])
                elif kl in ("team_b", "b", "team1", "1"):
                    summary["team_b"] = _extract_team_metrics(v, summary["team_b"])
    except Exception:
        pass
    return summary


def load_saved_report() -> str:
    path = _find_file("synapitch_step4_tactical_report.md")
    if path:
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read().strip()
            if content:
                return content
        except Exception:
            pass
    return (
        "### ⚠️ 저장된 전술 리포트 파일을 찾지 못했습니다.\n"
        "`artifacts/snmot120/synapitch_step4_tactical_report.md` 경로를 확인해 주세요."
    )


def load_pass_table() -> pd.DataFrame:
    path = _find_file("synapitch_step3_5_passes.csv")
    if not path:
        return pd.DataFrame({"안내": ["synapitch_step3_5_passes.csv 파일을 찾을 수 없습니다."]})
    try:
        return pd.read_csv(path)
    except Exception as e:
        return pd.DataFrame({"오류": [str(e)]})


def _draw_statsbomb_pitch(ax):
    """StatsBomb 규격(120x80) 2D 축구장 라인을 그립니다."""
    ax.set_facecolor("#14532d")
    lc = "#e2e8f0"
    lw = 1.2

    ax.add_patch(patches.Rectangle((0, 0), 120, 80, fill=False, ec=lc, lw=1.6))
    ax.plot([60, 60], [0, 80], color=lc, lw=lw)
    ax.add_patch(patches.Circle((60, 40), 9.15, fill=False, ec=lc, lw=lw))
    ax.scatter([60], [40], color=lc, s=16, zorder=2)

    # 좌우 페널티 박스 & 골 에어리어
    ax.add_patch(patches.Rectangle((0, 18), 18, 44, fill=False, ec=lc, lw=lw))
    ax.add_patch(patches.Rectangle((102, 18), 18, 44, fill=False, ec=lc, lw=lw))
    ax.add_patch(patches.Rectangle((0, 30), 6, 20, fill=False, ec=lc, lw=lw))
    ax.add_patch(patches.Rectangle((114, 30), 6, 20, fill=False, ec=lc, lw=lw))

    # 페널티 스팟
    ax.scatter([12, 108], [40, 40], color=lc, s=14, zorder=2)

    ax.set_xlim(-3, 123)
    ax.set_ylim(83, -3)  # StatsBomb 표준: y=0 상단, y=80 하단
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_pitch_network(team_filter: str = "전체 (Team A + Team B)"):
    fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    _draw_statsbomb_pitch(ax)

    coords_path = _find_file("synapitch_step3_5_2d_coords.csv")
    passes_path = _find_file("synapitch_step3_5_passes.csv")
    summary = load_summary()
    hub_id = str(summary["team_b"].get("hub_id", 8))

    player_pos = {}

    if coords_path:
        try:
            cdf = pd.read_csv(coords_path)
            x_col = _pick_col(cdf, ["x_sb", "sb_x", "x_2d", "pitch_x", "x"])
            y_col = _pick_col(cdf, ["y_sb", "sb_y", "y_2d", "pitch_y", "y"])
            t_col = _pick_col(cdf, ["team", "team_id", "team_name", "group"])
            id_col = _pick_col(cdf, ["track_id", "tracker_id", "player_id", "id", "obj_id"])
            cls_col = _pick_col(cdf, ["class", "cls", "object_type", "type", "role", "label"])
            fr_col = _pick_col(cdf, ["frame", "frame_id", "frame_idx"])

            if x_col and y_col:
                # 1) 공(Ball) 궤적 분리 및 표시
                ball_mask = pd.Series(False, index=cdf.index)
                if cls_col:
                    ball_mask |= cdf[cls_col].astype(str).str.lower().str.contains("ball")
                if t_col:
                    ball_mask |= cdf[t_col].astype(str).str.lower().str.contains("ball")
                    ball_mask |= cdf[t_col].astype(str).str.strip().isin(["-1", "2"])

                ball_df = cdf[ball_mask].dropna(subset=[x_col, y_col])
                if not ball_df.empty:
                    if fr_col:
                        ball_df = ball_df.sort_values(fr_col)
                    ax.plot(
                        ball_df[x_col],
                        ball_df[y_col],
                        color="#facc15",
                        ls="--",
                        lw=1.8,
                        alpha=0.85,
                        label="Ball Trajectory",
                        zorder=3,
                    )
                else:
                    bx_col = _pick_col(cdf, ["ball_x_sb", "ball_x"])
                    by_col = _pick_col(cdf, ["ball_y_sb", "ball_y"])
                    if bx_col and by_col:
                        bdf = cdf.dropna(subset=[bx_col, by_col])
                        if fr_col:
                            bdf = bdf.sort_values(fr_col)
                        ax.plot(
                            bdf[bx_col],
                            bdf[by_col],
                            color="#facc15",
                            ls="--",
                            lw=1.8,
                            alpha=0.85,
                            label="Ball Trajectory",
                            zorder=3,
                        )

                # 2) 선수 평균 위치 노드 표시
                pdf = cdf[~ball_mask].dropna(subset=[x_col, y_col]).copy()
                if t_col and id_col and not pdf.empty:
                    pdf["_team"] = _normalize_team(pdf[t_col])
                    pdf["_pid"] = pdf[id_col].apply(_format_id)
                    avg_df = (
                        pdf[pdf["_team"].isin(["Team A", "Team B"])]
                        .groupby(["_team", "_pid"], as_index=False)[[x_col, y_col]]
                        .mean()
                    )

                    colors = {"Team A": "#ef4444", "Team B": "#3b82f6"}
                    shown_labels = set()

                    for _, row in avg_df.iterrows():
                        tm, pid = row["_team"], row["_pid"]
                        px, py = float(row[x_col]), float(row[y_col])
                        player_pos[(tm, pid)] = (px, py)
                        player_pos[pid] = (px, py)

                        if team_filter == "Team A만 보기" and tm != "Team A":
                            continue
                        if team_filter == "Team B만 보기" and tm != "Team B":
                            continue

                        is_hub = (tm == "Team B" and pid == hub_id)
                        lbl = tm if tm not in shown_labels else None
                        if lbl:
                            shown_labels.add(tm)

                        ax.scatter(
                            px,
                            py,
                            s=360 if is_hub else 220,
                            color=colors[tm],
                            edgecolors="#facc15" if is_hub else "#ffffff",
                            linewidths=3.0 if is_hub else 1.5,
                            zorder=6 if is_hub else 5,
                            label=lbl,
                        )
                        ax.text(
                            px,
                            py,
                            pid,
                            color="#ffffff",
                            fontsize=8,
                            fontweight="bold",
                            ha="center",
                            va="center",
                            zorder=7,
                        )
                        if is_hub:
                            ax.text(
                                px,
                                py - 4.2,
                                f"Hub #{pid} (+{summary['team_b']['hub_impact']:.4f})",
                                color="#fde047",
                                fontsize=8,
                                fontweight="bold",
                                ha="center",
                                zorder=8,
                                bbox=dict(boxstyle="round,pad=0.2", fc="#0f172a", ec="#facc15", alpha=0.85),
                            )
        except Exception as e:
            ax.text(60, 40, f"Coords load error: {e}", color="white", ha="center")
    else:
        ax.text(60, 40, "2D coords CSV not found", color="#fde047", ha="center", fontsize=11)

    # 3) 패스 화살표 오버레이
    if passes_path:
        try:
            psdf = pd.read_csv(passes_path)
            sx = _pick_col(psdf, ["start_x_sb", "x_start_sb", "from_x_sb", "start_x", "x_start", "from_x", "x1", "passer_x", "x_sb"])
            sy = _pick_col(psdf, ["start_y_sb", "y_start_sb", "from_y_sb", "start_y", "y_start", "from_y", "y1", "passer_y", "y_sb"])
            ex = _pick_col(psdf, ["end_x_sb", "x_end_sb", "to_x_sb", "end_x", "x_end", "to_x", "x2", "receiver_x"])
            ey = _pick_col(psdf, ["end_y_sb", "y_end_sb", "to_y_sb", "end_y", "y_end", "to_y", "y2", "receiver_y"])
            pt_col = _pick_col(psdf, ["team", "team_id", "team_name"])
            from_col = _pick_col(psdf, ["passer_id", "from_id", "sender_id", "src_id", "from_track_id", "from"])
            to_col = _pick_col(psdf, ["receiver_id", "to_id", "target_id", "dst_id", "to_track_id", "to"])

            norm_teams = _normalize_team(psdf[pt_col]) if pt_col else pd.Series(["Team A"] * len(psdf))

            for idx, row in psdf.iterrows():
                tm = norm_teams.iloc[idx]
                if team_filter == "Team A만 보기" and tm != "Team A":
                    continue
                if team_filter == "Team B만 보기" and tm != "Team B":
                    continue

                if sx and sy and ex and ey:
                    x1, y1, x2, y2 = float(row[sx]), float(row[sy]), float(row[ex]), float(row[ey])
                elif from_col and to_col:
                    fid, tid = _format_id(row[from_col]), _format_id(row[to_col])
                    p1 = player_pos.get((tm, fid)) or player_pos.get(fid)
                    p2 = player_pos.get((tm, tid)) or player_pos.get(tid)
                    if not (p1 and p2):
                        continue
                    x1, y1, x2, y2 = p1[0], p1[1], p2[0], p2[1]
                else:
                    continue

                arrow_color = "#fca5a5" if tm == "Team A" else "#93c5fd"
                ax.annotate(
                    "",
                    xy=(x2, y2),
                    xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=arrow_color, lw=2.3, mutation_scale=14, alpha=0.92),
                    zorder=4,
                )
        except Exception:
            pass

    ax.set_title(
        f"SNMOT-120 StatsBomb (120x80) 2D Pass Network & Ball Path",
        color="#f8fafc",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(
            loc="upper right",
            facecolor="#0f172a",
            edgecolor="#475569",
            labelcolor="#f8fafc",
            fontsize=8.5,
            framealpha=0.9,
        )
    fig.tight_layout()
    return fig


def plot_gnn_dashboard():
    s = load_summary()
    ta, tb = s["team_a"], s["team_b"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=120, gridspec_kw={"width_ratios": [1.55, 1]})
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # 좌측: Att / Def / Net 5-앙상블 비교
    metrics = ["Attack", "Defense", "Net Synergy"]
    a_vals = [ta["att"], ta["def"], ta["net"]]
    b_vals = [tb["att"], tb["def"], tb["net"]]
    a_err = [0, 0, ta["std"]]
    b_err = [0, 0, tb["std"]]

    x = np.arange(len(metrics))
    w = 0.34
    bars_a = ax1.bar(
        x - w / 2, a_vals, w, yerr=a_err, capsize=4,
        color="#ef4444", edgecolor="#fecaca", ecolor="#f8fafc", label="Team A"
    )
    bars_b = ax1.bar(
        x + w / 2, b_vals, w, yerr=b_err, capsize=4,
        color="#3b82f6", edgecolor="#bfdbfe", ecolor="#f8fafc", label="Team B"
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

    # 우측: 그래프 연결 밀도(Edges) + 핵심 허브 하이라이트
    teams = ["Team A\n(11 Nodes)", "Team B\n(11 Nodes)"]
    edges = [ta["edges"], tb["edges"]]
    ebars = ax2.barh(teams, edges, color=["#ef4444", "#3b82f6"], height=0.45)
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
        f"KEY HUB: Team B ID #{tb['hub_id']}\n"
        f"Synergy Impact: +{tb['hub_impact']:.4f}\n"
        f"Net Gap: Team B +{(tb['net'] - ta['net']):.4f}"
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


def regenerate_tactical_report(perspective: str, user_api_key: str) -> str:
    saved_md = load_saved_report()
    if perspective.startswith("기본 저장본"):
        return saved_md

    api_key = (user_api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return "⚠️ **Gemini API 키가 없어 저장된 기본 리포트를 표시합니다.**\n\n---\n\n" + saved_md

    s = load_summary()
    ta, tb = s["team_a"], s["team_b"]
    prompt = f"""
당신은 프로 축구 구단의 수석 데이터 전술 분석관입니다.
아래 SNMOT-120(14.96초 오픈플레이, 패스 4건) Vision-GNN 분석 결과를 바탕으로,
요청된 관점(**{perspective}**)에 맞춰 한국어 마크다운 전술 브리핑을 간결하고 실전적으로 작성하세요.

[GNN 5-앙상블 수치]
- Team A (Nodes {ta['nodes']} / Edges {ta['edges']}): Net {ta['net']:+.4f} (±{ta['std']:.4f}) | Att {ta['att']:+.4f} | Def {ta['def']:+.4f}
- Team B (Nodes {tb['nodes']} / Edges {tb['edges']}): Net {tb['net']:+.4f} (±{tb['std']:.4f}) | Att {tb['att']:+.4f} | Def {tb['def']:+.4f}
- 핵심 허브: Team B ID #{tb['hub_id']} (Impact {tb['hub_impact']:+.4f})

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
                    return f"> 🔄 **{perspective}** (`gemini-3.5-flash-lite` 실시간 생성)\n\n" + resp.text.strip()
            except Exception as e:
                last_err = e
                if "503" in str(e) and attempt == 0:
                    time.sleep(1.5)
                    continue
                break
        return f"⚠️ **Gemini 호출 오류로 저장된 리포트를 표시합니다.** (`{last_err}`)\n\n---\n\n" + saved_md
    except Exception as e:
        return f"⚠️ **Gemini 클라이언트 로드 실패로 기본 리포트를 표시합니다.** (`{e}`)\n\n---\n\n" + saved_md


def build_vision_tab(has_server_key: bool):
    s = load_summary()
    ta, tb = s["team_a"], s["team_b"]
    video_path = _find_file("synapitch_snmot120_web.mp4")

    gr.Markdown(
        f"""
        ### 🎥 SNMOT-120 Vision → GNN 엔드투엔드 전술 분석 (`14.96s` 오픈플레이 · 패스 `{s['pass_count']}건`)
        * **Team A** (`Nodes {ta['nodes']} / Edges {ta['edges']}`): Net **`{ta['net']:+.4f}`** `(±{ta['std']:.4f})` | Att `{ta['att']:+.4f}` | Def `{ta['def']:+.4f}`
        * **Team B** (`Nodes {tb['nodes']} / Edges {tb['edges']}`): Net **`{tb['net']:+.4f}`** `(±{tb['std']:.4f})` | Att `{tb['att']:+.4f}` | Def `{tb['def']:+.4f}` · ⭐ **핵심 허브 ID #{tb['hub_id']}** (`Impact {tb['hub_impact']:+.4f}`)
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Video(
                value=video_path,
                label="🎬 전술 트래킹 영상 (YOLO26l + BoT-SORT · H.264)",
                interactive=False,
            )
        with gr.Column(scale=1):
            team_radio = gr.Radio(
                choices=["전체 (Team A + Team B)", "Team A만 보기", "Team B만 보기"],
                value="전체 (Team A + Team B)",
                label="필터 (2D 패스망 표시 팀)",
            )
            pitch_plot = gr.Plot(
                value=plot_pitch_network("전체 (Team A + Team B)"),
                label="StatsBomb (120×80) 2D 패스망 & 볼 궤적",
            )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Plot(
                value=plot_gnn_dashboard(),
                label="Two-Head GAT 5-앙상블 시너지 대시보드",
            )
            gr.Dataframe(
                value=load_pass_table(),
                label="추출된 오픈플레이 패스 로그 (step3_5_passes.csv)",
                interactive=False,
            )

        with gr.Column(scale=1):
            perspective_dd = gr.Dropdown(
                choices=[
                    "기본 저장본 (step4_tactical_report.md)",
                    "감독 관점 — 하프타임 전술 수정 지시",
                    "상대 분석관 관점 — Team B #8 봉쇄 전략",
                    "스카우터 관점 — 핵심 허브 ID #8 정밀 평가",
                ],
                value="기본 저장본 (step4_tactical_report.md)",
                label="📋 AI 전술 리포트 관점 선택",
            )
            v_key_label = (
                "🔑 Gemini API 키 (서버 키 자동 연결됨 · 개인 키 덮어쓰기 가능)"
                if has_server_key
                else "🔑 Gemini API 키 (관점 재생성 시 입력)"
            )
            v_key_tb = gr.Textbox(value="", type="password", label=v_key_label, placeholder="AIza...")
            regen_btn = gr.Button("✨ 선택한 관점으로 리포트 업데이트", variant="primary")
            report_md = gr.Markdown(value=load_saved_report())

    team_radio.change(fn=plot_pitch_network, inputs=[team_radio], outputs=[pitch_plot])
    regen_btn.click(fn=regenerate_tactical_report, inputs=[perspective_dd, v_key_tb], outputs=[report_md])
