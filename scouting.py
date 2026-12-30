import pickle
import unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from model import load_ensemble

ROLE_COLS = [0, 1, 2, 5, 7, 8, 9]

PEAK_AGE = {
    "FW": 25.5,
    "AM/W": 25.0,
    "CM/DM": 27.0,
    "FB/WB": 26.0,
    "CB": 28.0,
    "GK": 29.0,
}

FLEX_POS_MAP = {
    "FW": {"FW", "AM/W"},
    "AM/W": {"AM/W", "FW", "CM/DM"},
    "CM/DM": {"CM/DM", "AM/W"},
    "FB/WB": {"FB/WB", "CB"},
    "CB": {"CB", "FB/WB"},
}


def norm_text(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", str(s)) if unicodedata.category(c) != "Mn").lower()


def vec_to_style_dict(vec: np.ndarray) -> dict:
    return {
        "comp_pass_15m": round(float(vec[2] * 12.0), 1),
        "key_box_pass_15m": round(float(vec[4] * 2.0), 2),
        "carry_prog_m_15m": round(float(vec[5] * 30.0), 1),
        "dribble_succ_15m": round(float(vec[6] * 1.5), 2),
        "open_shots_15m": round(float(vec[7] * 1.5), 2),
        "high_press_def_15m": round(float(vec[8] * 3.5), 2),
        "box_touch_pct": round(float(vec[9] / 8.0 * 100.0), 1),
    }


def calc_age_adjustment(age: int, pos_group: str) -> float:
    peak = PEAK_AGE.get(pos_group, 26.5)
    if age < peak:
        # 전성기 전 성장 여력 보너스 (최대 +0.0120)
        return round(min(peak - age, 6.0) * 0.0020, 4)
    if age <= peak + 2.5:
        # 전성기 구간 (보정 없음)
        return 0.0
    # 전성기 이후 노쇠화·재판매가치 리스크 패널티 (최대 -0.0175)
    return round(-min(age - (peak + 2.5), 7.0) * 0.0025, 4)


class SynapitchEngine:
    def __init__(self, weights_path="artifacts/ens32_weights.pt", cache_path="artifacts/synapitch_cache.pkl"):
        self.device = torch.device("cpu")
        self.ensemble = load_ensemble(weights_path, device="cpu")

        with open(cache_path, "rb") as f:
            c = pickle.load(f)

        self.engine_version = c["engine_version"]
        self.ens32_corr = c["ens32_corr"]
        self.team_poss = c["team_poss"]
        self.avg_node_vec = np.asarray(c["avg_node_vec"], dtype=np.float32)
        self.team_graphs = c["team_graphs"]
        self.pool = c["pool"]
        self.team_list = sorted(self.team_graphs.keys())

        pmat = np.array([item["raw_vec"][ROLE_COLS] for item in self.pool])
        self.r_mean = pmat.mean(axis=0)
        self.r_std = pmat.std(axis=0) + 1e-6

        # 로드된 실제 가중치로 4/4 상식 검증 즉시 수행
        self.checks32, self.pass_cnt = self._run_sanity_checks(c["arg_final"])

    def _predict_graph(self, x_t, ei, ea):
        b0 = torch.zeros(x_t.size(0), dtype=torch.long, device=self.device)
        with torch.no_grad():
            outs = [m(x_t, ei, ea, b0) for m in self.ensemble]
            att = np.array([o[0].item() for o in outs])
            dfd = np.array([o[1].item() for o in outs])
            return att - dfd, att, dfd

    def _sim_swap_raw(self, x_t, ei, ea, metas, base_net, base_att, base_def, idx, cand_vec, cand_meta):
        old_vec = x_t[idx].numpy()
        old_meta = metas[idx]

        x_sim = x_t.clone()
        ea_sim = ea.clone()
        ct = torch.tensor(cand_vec, dtype=torch.float32, device=self.device)
        x_sim[idx, 0:2] = 0.5 * x_t[idx, 0:2] + 0.5 * ct[0:2]
        x_sim[idx, 2:] = ct[2:]

        vr = float(np.clip((cand_vec[2] + 0.15) / (old_vec[2] + 0.15), 0.55, 1.75))
        dr = float(np.clip((cand_meta["avg_dist"] + 5.0) / (old_meta["avg_dist"] + 5.0), 0.70, 1.40))
        fr = float(np.clip((cand_meta["fwd_ratio"] + 0.10) / (old_meta["fwd_ratio"] + 0.10), 0.70, 1.40))

        out_m, in_m = (ei[0] == idx), (ei[1] == idx)
        if out_m.any():
            ea_sim[out_m, 0] = torch.clamp(ea_sim[out_m, 0] * vr, 0.0, 3.0)
            ea_sim[out_m, 1] = torch.clamp(ea_sim[out_m, 1] * dr, 0.0, 2.5)
            ea_sim[out_m, 2] = torch.clamp(ea_sim[out_m, 2] * fr, 0.0, 1.0)
        if in_m.any():
            ea_sim[in_m, 0] = torch.clamp(ea_sim[in_m, 0] * (0.5 + 0.5 * vr), 0.0, 3.0)

        s_net, s_att, s_def = self._predict_graph(x_sim, ei, ea_sim)
        deltas = s_net - base_net
        return (
            float(np.mean(deltas)),
            float(np.std(deltas)),
            deltas,
            float(np.mean(s_att - base_att)),
            float(np.mean(s_def - base_def)),
        )

    def _run_sanity_checks(self, af: dict):
        x_t = torch.tensor(af["x"], dtype=torch.float32)
        ei = torch.tensor(af["edge_index"], dtype=torch.long)
        ea = torch.tensor(af["edge_attr"], dtype=torch.float32)
        names, metas, positions = af["names"], af["metas"], af["positions"]
        b_net, b_att, b_def = self._predict_graph(x_t, ei, ea)

        messi_i = next((i for i, n in enumerate(names) if "messi" in norm_text(n)), 0)
        alv_i = next((i for i, n in enumerate(names) if "alvarez" in norm_text(n)), 0)
        avg_m = {"avg_dist": 16.5, "fwd_ratio": 0.35, "own_half_pct": 0.5}

        t1 = self._sim_swap_raw(x_t, ei, ea, metas, b_net, b_att, b_def, messi_i, x_t[messi_i].numpy(), metas[messi_i])[0]
        t2 = self._sim_swap_raw(x_t, ei, ea, metas, b_net, b_att, b_def, messi_i, self.avg_node_vec, avg_m)[0]

        boost = x_t[alv_i].numpy().copy()
        for ci in [4, 5, 6, 7]:
            boost[ci] = np.clip(boost[ci] * 1.5 + 0.15, 0.0, 2.5)
        t3 = self._sim_swap_raw(x_t, ei, ea, metas, b_net, b_att, b_def, alv_i, boost, metas[alv_i])[0]

        x_col, ea_col = x_t.clone(), ea.clone()
        for i, pos in enumerate(positions):
            if any(k in pos for k in ["Back", "Midfield"]):
                lost_p = x_col[i, 2] * 0.5
                x_col[i, 2] = x_col[i, 2] * 0.5
                x_col[i, 3] = torch.clamp(x_col[i, 3] + lost_p * 1.5, 0.0, 2.5)
                x_col[i, 8] = 0.0
                ea_col[ei[0] == i, 0] *= 0.5
        t4 = float(np.mean(self._predict_graph(x_col, ei, ea_col)[0] - b_net))

        checks = [
            ("1. Identity (Messi->Self = 0)", t1, abs(t1) < 1e-6),
            ("2. Superstar Floor (Messi->Avg < 0)", t2, t2 < -0.005),
            ("3. Attack Boost (Stats+ > 0)", t3, t3 > 0.005),
            ("4. Buildup Collapse (Pass-/Err+ < 0)", t4, t4 < -0.005),
        ]
        return checks, sum(c[2] for c in checks)

    def get_slot_options(self, team_name: str):
        tg = self.team_graphs[team_name]
        opts = []
        for i, name in enumerate(tg["names"]):
            if tg["pos_groups"][i] == "GK":
                continue
            opts.append(f"{name} | {tg['pos_groups'][i]} · {tg['positions'][i]} ({tg['ages'][i]}세)")
        return opts

    def run_scouting(
        self,
        team_name: str,
        slot_label: str,
        min_mins: int = 120,
        age_range: tuple = (18, 36),
        strict_pos: bool = True,
        min_role_fit: float = 65.0,
        max_own_gap_pct: float = 22.0,
        sort_mode: str = "now",
    ):
        tg = self.team_graphs[team_name]
        slot_name = slot_label.split(" | ")[0]
        t_idx = tg["names"].index(slot_name)

        x_t = torch.tensor(tg["x"], dtype=torch.float32)
        ei = torch.tensor(tg["edge_index"], dtype=torch.long)
        ea = torch.tensor(tg["edge_attr"], dtype=torch.float32)
        b_net, b_att, b_def = self._predict_graph(x_t, ei, ea)

        slot_v = tg["x"][t_idx]
        slot_own = tg["metas"][t_idx]["own_half_pct"]
        slot_pos = tg["positions"][t_idx]
        slot_pg = tg["pos_groups"][t_idx]
        slot_age = tg["ages"][t_idx]
        target_poss = self.team_poss.get(team_name, 0.50)

        s_role = (slot_v[ROLE_COLS] - self.r_mean) / self.r_std
        allowed_groups = {slot_pg} if strict_pos else FLEX_POS_MAP.get(slot_pg, {slot_pg})

        rows, blocked = [], 0
        for c in self.pool:
            if c["Team"] == team_name or c["Pos_Group"] == "GK":
                continue
            if c["Mins"] < min_mins:
                continue
            if not (age_range[0] <= c["Age"] <= age_range[1]):
                blocked += 1
                continue
            if c["Pos_Group"] not in allowed_groups:
                blocked += 1
                continue

            # 선택한 클라이언트 팀의 점유율에 맞춰 후보 선수 스탯 동적 보정
            am = float(np.clip((target_poss / max(c["team_poss"], 0.25)) ** 0.55, 0.85, 1.32))
            pv = c["raw_vec"].copy()
            for ic in [2, 4, 5, 6, 7]:
                pv[ic] = np.clip(pv[ic] * am, 0.0, 2.5)

            c_role = (pv[ROLE_COLS] - self.r_mean) / self.r_std
            r_fit = (float(np.dot(s_role, c_role) / (np.linalg.norm(s_role) * np.linalg.norm(c_role) + 1e-6)) + 1.0) * 50.0
            if (
                r_fit < min_role_fit
                or abs(float(pv[0]) - float(slot_v[0])) > 0.14
                or abs(c["meta"]["own_half_pct"] - slot_own) > (max_own_gap_pct / 100.0)
            ):
                blocked += 1
                continue

            w = c["Mins"] / (c["Mins"] + 60.0)
            sv = w * pv + (1.0 - w) * self.avg_node_vec
            md, sd, alld, att_d, def_d = self._sim_swap_raw(x_t, ei, ea, tg["metas"], b_net, b_att, b_def, t_idx, sv, c["meta"])

            if sd > 0.045 or (md > 0 and np.min(alld) < -0.015):
                status = "⚠️ 보류"
            elif abs(md) >= sd * 1.5:
                status = "✅ 신뢰 높음"
            else:
                status = "🟡 보통"

            safe_score = md - 0.5 * sd
            age_adj = calc_age_adjustment(c["Age"], c["Pos_Group"])
            pot_score = safe_score + age_adj

            rows.append({
                "Player": c["Player"],
                "Team": c["Team"],
                "Age": int(c["Age"]),
                "Pos": c["Pos_Group"],
                "Detail_Pos": c["Primary_Pos"],
                "Mins": int(round(c["Mins"])),
                "Role_Fit%": round(r_fit, 1),
                "Att_Gain": round(att_d, 4),
                "Def_Risk": round(def_d, 4),
                "Delta_Mean": round(md, 4),
                "Std(±)": round(sd, 4),
                "Safe_Score": round(safe_score, 4),
                "Age_Adj": round(age_adj, 4),
                "Potential_Score": round(pot_score, 4),
                "Guardrail": status,
                "_vec": pv,
                "_style": vec_to_style_dict(pv),
            })

        slot_info = {
            "team": team_name,
            "player": slot_name,
            "position": slot_pos,
            "pos_group": slot_pg,
            "age": int(slot_age),
            "sort_mode": sort_mode,
            "vec": slot_v,
            "current_style_15m": vec_to_style_dict(slot_v),
        }

        if not rows:
            return pd.DataFrame(), pd.DataFrame(), blocked, slot_info

        sort_col = "Potential_Score" if sort_mode == "potential" else "Safe_Score"
        df_full = pd.DataFrame(rows).sort_values(sort_col, ascending=False).head(10).reset_index(drop=True)
        view_cols = [
            "Player", "Team", "Age", "Pos", "Mins", "Role_Fit%",
            "Att_Gain", "Def_Risk", "Std(±)", "Safe_Score", "Age_Adj", "Potential_Score", "Guardrail"
        ]
        return df_full, df_full[view_cols], blocked, slot_info

    def plot_results(self, df_full: pd.DataFrame, df_view: pd.DataFrame, slot_info: dict, blocked: int):
        if df_view.empty:
            fig, ax = plt.subplots(figsize=(9, 3.5))
            fig.set_facecolor("#0f172a")
            ax.set_facecolor("#1e293b")
            ax.text(0.5, 0.5, "No matching candidates. Try widening Age Range or lowering Min Role Fit.",
                    color="white", ha="center", va="center", fontsize=11)
            ax.axis("off")
            return fig

        is_pot = slot_info.get("sort_mode") == "potential"
        fig = plt.figure(figsize=(13.8, 5.4))
        fig.set_facecolor("#0f172a")

        ax1 = fig.add_subplot(1, 2, 1)
        ax1.set_facecolor("#1e293b")
        y_lbl = [
            f"{r['Player']} ({r['Team']}, {r['Age']}y, {r['Pos']})"
            for _, r in df_view.iterrows()
        ][::-1]
        colors = ["#4ade80" if "신뢰" in s else ("#facc15" if "보통" in s else "#fb7185") for s in df_view["Guardrail"]][::-1]

        vals = df_view["Potential_Score"].values[::-1] if is_pot else df_full["Delta_Mean"].values[::-1]
        errs = None if is_pot else df_view["Std(±)"].values[::-1]
        ax1.barh(y_lbl, vals, xerr=errs, color=colors, ecolor="#e2e8f0", capsize=4, alpha=0.92)
        ax1.axvline(0, color="white", linestyle="--", lw=1)

        mode_txt = "Potential Score (Age-Adjusted)" if is_pot else "Immediate Synergy Gain (±Std)"
        ax1.set_title(
            f"[{slot_info['team']}] {slot_info['player']} ({slot_info['pos_group']}, {slot_info['age']}y) TOP 10",
            color="white", fontsize=10.5, fontweight="bold"
        )
        ax1.set_xlabel(f"{mode_txt} | Filtered out {blocked}", color="white", fontsize=9)
        ax1.tick_params(colors="white", labelsize=8.3)

        ax2 = fig.add_subplot(1, 2, 2, polar=True)
        ax2.set_facecolor("#1e293b")
        radar_idx = [2, 4, 5, 6, 7, 8]
        labels = ["Pass Vol", "Key/Box Pass", "Carry Prog", "1v1 Dribble", "Open Shots", "High Press"]
        angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
        angles += angles[:1]

        base_vals = [float(slot_info["vec"][i]) for i in radar_idx]
        top1_row = df_full.iloc[0]
        top1_vals = [float(top1_row["_vec"][i]) for i in radar_idx]
        base_vals += base_vals[:1]
        top1_vals += top1_vals[:1]

        ax2.plot(angles, base_vals, color="#38bdf8", lw=2, label=f"Current: {slot_info['player']} ({slot_info['age']}y)")
        ax2.fill(angles, base_vals, color="#38bdf8", alpha=0.18)
        ax2.plot(angles, top1_vals, color="#4ade80", lw=2, label=f"#1 Target: {top1_row['Player']} ({top1_row['Age']}y)")
        ax2.fill(angles, top1_vals, color="#4ade80", alpha=0.22)

        ax2.set_xticks(angles[:-1])
        ax2.set_xticklabels(labels, color="white", fontsize=9)
        ax2.tick_params(colors="#94a3b8", labelsize=7.5)
        ax2.set_ylim(0, max(1.8, max(base_vals + top1_vals) * 1.12))
        ax2.grid(color="#334155")
        ax2.spines["polar"].set_color("#475569")
        ax2.set_title("Style Comparison (15m Normalized)", color="white", fontsize=10.5, fontweight="bold", pad=16)
        ax2.legend(loc="upper right", bbox_to_anchor=(1.30, 1.12), facecolor="#0f172a", edgecolor="#334155", labelcolor="white", fontsize=8.3)

        plt.tight_layout()
        return fig
