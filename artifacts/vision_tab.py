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

    player_pos
