import pickle
import unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from model import load_ensemble

ROLE_COLS = [0, 1, 2, 5, 7, 8, 9]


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


class SynapitchEngine:
    def __init__(self, weights_path="artifacts/ens32_weights.pt", cache_path="artifacts/synapitch_cache.pkl"):
        self.device = torch.device("cpu")
        self.ensemble = load_ensemble(weights_path, device="cpu")

        with open(cache_path, "rb") as f:
            c = pickle.load(f)

        self.engine_version = c["engine_version"]
        self.ens32_corr = c["ens32_corr"]
        self.pass_cnt = c["pass_cnt"]
        self.checks32 = c["checks32"]

        self.arg_x = torch.tensor(c["arg_x"], dtype=torch.float32, device=self.device)
        self.arg_ei = torch.tensor(c["arg_edge_index"], dtype=torch.long, device=self.device)
        self.arg_ea = torch.tensor(c["arg_edge_attr"], dtype=torch.float32, device=self.device)
        self.batch_zero = torch.zeros(self.arg_x.size(0), dtype=torch.long, device=self.device)

        self.arg_names = c["arg_names"]
        self.arg_metas = c["arg_metas"]
        self.short_pos = c["short_pos"]
        self.pool = c["pool"]

        pmat = np.array([item["vec"][ROLE_COLS] for item in self.pool])
        self.r_mean = pmat.mean(axis=0)
        self.r_std = pmat.std(axis=0) + 1e-6
        self.avg_pool_vec = np.mean([item["vec"] for item in self.pool], axis=0)

        self.base_net, self.base_att, self.base_def = self._predict(self.arg_x, self.arg_ei, self.arg_ea)

        self.slot_options = [
            f"{n} ({self.short_pos.get(n, 'Unknown')})"
            for n in self.arg_names
            if "Goalkeeper" not in self.short_pos.get(n, "")
        ]
        self.default_slot = next(
            (s for s in self.slot_options if "alvarez" in norm_text(s)),
            self.slot_options[0],
        )

    def _predict(self, x_t, ei, ea):
        with torch.no_grad():
            outs = [m(x_t, ei, ea, self.batch_zero) for m in self.ensemble]
            att = np.array([o[0].item() for o in outs])
            dfd = np.array([o[1].item() for o in outs])
            return att - dfd, att, dfd

    def simulate_swap(self, idx: int, cand_vec: np.ndarray, cand_meta: dict):
        old_vec = self.arg_x[idx].numpy()
        old_meta = self.arg_metas[idx]

        x_sim = self.arg_x.clone()
        ea_sim = self.arg_ea.clone()
        ei = self.arg_ei

        ct = torch.tensor(cand_vec, dtype=torch.float32, device=self.device)
        x_sim[idx, 0:2] = 0.5 * self.arg_x[idx, 0:2] + 0.5 * ct[0:2]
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

        s_net, s_att, s_def = self._predict(x_sim, ei, ea_sim)
        deltas = s_net - self.base_net
        return (
            float(np.mean(deltas)),
            float(np.std(deltas)),
            deltas,
            float(np.mean(s_att - self.base_att)),
            float(np.mean(s_def - self.base_def)),
        )

    def run_scouting(self, slot_label: str, min_mins: int, min_role_fit: float, max_own_gap_pct: float):
        slot_name = slot_label.split(" (")[0]
        t_idx = self.arg_names.index(slot_name)
        slot_pos = self.short_pos.get(slot_name, "Unknown")
        slot_v = self.arg_x[t_idx].numpy()
        slot_own = self.arg_metas[t_idx]["own_half_pct"]
        s_role = (slot_v[ROLE_COLS] - self.r_mean) / self.r_std

        is_mf = ("Midfield" in slot_pos) and ("Attacking Midfield" not in slot_pos)
        is_df = "Back" in slot_pos
        is_fw = ("Forward" in slot_pos) or ("Wing" in slot_pos)

        rows, blocked = [], 0
        for c in self.pool:
            if c["Mins"] < min_mins:
                continue
            c_role = (c["vec"][ROLE_COLS] - self.r_mean) / self.r_std
            r_fit = (float(np.dot(s_role, c_role) / (np.linalg.norm(s_role) * np.linalg.norm(c_role) + 1e-6)) + 1.0) * 50.0

            pos_mismatch = (
                (is_mf and (c["vec"][2] < max(slot_v[2] * 0.55, 0.32) or c["vec"][9] > min(slot_v[9] + 0.25, 0.60) or c["vec"][0] > 0.62))
                or (is_df and (c["vec"][0] > 0.56 or c["meta"]["own_half_pct"] < 0.45))
                or (is_fw and (c["vec"][0] < 0.52 or c["vec"][9] < 0.20))
            )

            if (
                r_fit < min_role_fit
                or abs(float(c["vec"][0]) - float(slot_v[0])) > 0.11
                or abs(c["meta"]["own_half_pct"] - slot_own) > (max_own_gap_pct / 100.0)
                or pos_mismatch
            ):
                blocked += 1
                continue

            w = c["Mins"] / (c["Mins"] + 60.0)
            sv = w * c["vec"] + (1.0 - w) * self.avg_pool_vec
            md, sd, alld, att_d, def_d = self.simulate_swap(t_idx, sv, c["meta"])
            if sd > 0.045 or (md > 0 and np.min(alld) < -0.015):
                status = "⚠️ 보류"
            elif abs(md) >= sd * 1.5:
                status = "✅ 신뢰 높음"
            else:
                status = "🟡 보통"

            rows.append({
                "Player": c["Player"],
                "Team": c["Team"],
                "Mins": int(round(c["Mins"])),
                "Role_Fit%": round(r_fit, 1),
                "Att_Gain": round(att_d, 4),
                "Def_Risk": round(def_d, 4),
                "Delta_Mean": round(md, 4),
                "Std(±)": round(sd, 4),
                "Safe_Score": round(md - 0.5 * sd, 4),
                "Guardrail": status,
                "_vec": c["vec"],
                "_style": vec_to_style_dict(c["vec"]),
            })

        slot_info = {
            "player": slot_name,
            "position": slot_pos,
            "vec": slot_v,
            "current_style_15m": vec_to_style_dict(slot_v),
        }

        if not rows:
            return pd.DataFrame(), pd.DataFrame(), blocked, slot_info

        df_full = pd.DataFrame(rows).sort_values("Safe_Score", ascending=False).head(10).reset_index(drop=True)
        view_cols = ["Player", "Team", "Mins", "Role_Fit%", "Att_Gain", "Def_Risk", "Delta_Mean", "Std(±)", "Safe_Score", "Guardrail"]
        return df_full, df_full[view_cols], blocked, slot_info

    def plot_results(self, df_full: pd.DataFrame, df_view: pd.DataFrame, slot_info: dict, blocked: int):
        if df_view.empty:
            fig, ax = plt.subplots(figsize=(9, 3.5))
            fig.set_facecolor("#0f172a")
            ax.set_facecolor("#1e293b")
            ax.text(0.5, 0.5, "No matching candidates. Lower 'Min Role Fit' or increase 'Own-Half Gap'.",
                    color="white", ha="center", va="center", fontsize=11)
            ax.axis("off")
            return fig

        fig = plt.figure(figsize=(13.5, 5.2))
        fig.set_facecolor("#0f172a")

        # 왼쪽: TOP 10 GNN 시너지 막대 그래프 (±Std 오차막대)
        ax1 = fig.add_subplot(1, 2, 1)
        ax1.set_facecolor("#1e293b")
        y_lbl = [f"{r['Player']} ({r['Team']}, Fit {r['Role_Fit%']:.0f}%)" for _, r in df_view.iterrows()][::-1]
        colors = ["#4ade80" if "신뢰" in s else ("#facc15" if "보통" in s else "#fb7185") for s in df_view["Guardrail"]][::-1]
        ax1.barh(y_lbl, df_view["Delta_Mean"].values[::-1], xerr=df_view["Std(±)"].values[::-1],
                 color=colors, ecolor="#e2e8f0", capsize=4, alpha=0.92)
        ax1.axvline(0, color="white", linestyle="--", lw=1)
        ax1.set_title(f"TOP 10 Synergy Gain for {slot_info['player']} (Filtered {blocked})",
                      color="white", fontsize=10.5, fontweight="bold")
        ax1.set_xlabel("15-min Open-Play Net(xT+xG) Gain (±Std)", color="white", fontsize=9)
        ax1.tick_params(colors="white", labelsize=8.5)

        # 오른쪽: 기존 선수 vs 1위 추천 선수 스타일 레이더 차트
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

        ax2.plot(angles, base_vals, color="#38bdf8", lw=2, label=f"Current: {slot_info['player']}")
        ax2.fill(angles, base_vals, color="#38bdf8", alpha=0.18)
        ax2.plot(angles, top1_vals, color="#4ade80", lw=2, label=f"#1 Target: {top1_row['Player']}")
        ax2.fill(angles, top1_vals, color="#4ade80", alpha=0.22)

        ax2.set_xticks(angles[:-1])
        ax2.set_xticklabels(labels, color="white", fontsize=9)
        ax2.tick_params(colors="#94a3b8", labelsize=7.5)
        ax2.set_ylim(0, max(1.8, max(base_vals + top1_vals) * 1.12))
        ax2.grid(color="#334155")
        ax2.spines["polar"].set_color("#475569")
        ax2.set_title("Style Comparison (Normalized 15m)", color="white", fontsize=10.5, fontweight="bold", pad=16)
        ax2.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12), facecolor="#0f172a", edgecolor="#334155", labelcolor="white", fontsize=8.5)

        plt.tight_layout()
        return fig
