"""
Generate enhanced summary figures and export clean CSV tables from saved JSON results.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 300


def build_time_profile_plot(out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    for ax, case_id, t_max, title in [
        (axes[0], 1, 185.0, "算例 1 (15 组件): 目标函数值随时间演变对比"),
        (axes[1], 2, 690.0, "算例 2 (20 组件): 目标函数值随时间演变对比"),
    ]:
        full = json.loads(Path(f"results/case{case_id}_full_results.json").read_text(encoding="utf-8"))
        dem = json.loads(Path(f"results/case{case_id}_demilp.json").read_text(encoding="utf-8"))
        pref = full["paper_reference"]

        # 1. DEMILP Scenario A & B time trajectories (best across 50 runs + mean)
        for sc, col, lbl in [
            ("A", "#1f77b4", "DEMILP 场景A (NP=30, Gmax=30)"),
            ("B", "#d62728", "DEMILP 场景B (NP=40, Gmax=40)"),
        ]:
            runs = dem["runs"][sc]
            s = full["demilp_summary"][sc]
            t_avg = s["avg_runtime_s"]
            grid = np.linspace(0.5, t_avg, 80)
            vals = np.full((len(runs), len(grid)), np.nan)
            for ri, r in enumerate(runs):
                gt = r["gen_times"]
                gf = r["gen_best_F"]
                for gi, tg in enumerate(grid):
                    best_so_far = None
                    for tt, ff in zip(gt, gf):
                        if tt <= tg and ff is not None:
                            best_so_far = ff
                    if best_so_far is not None:
                        vals[ri, gi] = best_so_far
            mean_v = np.nanmean(vals, axis=0)
            best_v = np.nanmin(vals, axis=0)
            ax.plot(grid, mean_v, color=col, linestyle="--", linewidth=1.6, label=f"{lbl} 均值")
            ax.plot(grid, best_v, color=col, linestyle="-", linewidth=2.3, label=f"{lbl} 最优")
            ax.scatter([t_avg], [s["F_min"]], color=col, s=55, zorder=6)

        # 2. MINLP (SCIP 10 runs) step-curve over time
        m_runs = full["minlp_runs"]
        grid_m = np.linspace(1.0, t_max - 5.0, 200)
        m_vals = np.full((len(m_runs), len(grid_m)), np.nan)
        for ri, r in enumerate(m_runs):
            hist = r["history"]
            for gi, tg in enumerate(grid_m):
                cur = None
                for h in hist:
                    if h["time_s"] <= tg:
                        if cur is None or h["F"] < cur:
                            cur = h["F"]
                if cur is not None:
                    m_vals[ri, gi] = cur
        valid_mask = np.sum(~np.isnan(m_vals), axis=0) >= 1
        mean_m = np.full_like(grid_m, np.nan)
        best_m = np.full_like(grid_m, np.nan)
        mean_m[valid_mask] = np.nanmean(m_vals[:, valid_mask], axis=0)
        best_m[valid_mask] = np.nanmin(m_vals[:, valid_mask], axis=0)
        ax.plot(grid_m[valid_mask], mean_m[valid_mask], color="#2ca02c", linestyle="--", linewidth=1.6,
                label="MINLP (SCIP 10次可行均值)")
        ax.plot(grid_m[valid_mask], best_m[valid_mask], color="#2ca02c", linestyle="-", linewidth=2.0,
                label="MINLP (SCIP 10次最优)")

        # 3. Paper benchmark points (Tables 5 & 7)
        paper_pts = [
            ("DEMILP_A", "#1f77b4", "*", 150, "论文 DEMILP-A"),
            ("DEMILP_B", "#d62728", "*", 150, "论文 DEMILP-B"),
            ("MINLP_A",  "#555555", "D", 70,  "论文 MINLP (CPLEX)"),
            ("MINLP_B",  "#555555", "D", 70,  None),
            ("MINLP_680","#555555", "D", 70,  "论文 MINLP (CPLEX 680s)"),
        ]
        for key, col, mk, sz, plbl in paper_pts:
            item = pref.get(key)
            if item and item.get("F_min") is not None:
                ax.scatter([item["time_s"]], [item["F_min"]], color=col, marker=mk, s=sz,
                           edgecolors="#111111", linewidths=0.7, zorder=7, label=plbl)

        # Dual lower bound line
        lb = full["linearized_global_check"]["dual_bound"]
        ax.axhline(lb, color="#7f7f7f", linestyle=":", linewidth=1.2, label=f"对偶下界 ({lb:.1f} W)")

        ax.set_xlim(0, t_max)
        ax.set_xlabel("运行时间 / s", fontsize=10.5)
        ax.set_ylabel("目标函数值 F / W", fontsize=10.5)
        ax.set_title(title, fontsize=11.2)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=7.8, loc="upper right", ncol=1)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def export_summary_csv(out_path: Path) -> None:
    rows = []
    for case_id in (1, 2):
        full = json.loads(Path(f"results/case{case_id}_full_results.json").read_text(encoding="utf-8"))
        for sc in ("A", "B"):
            s = full["demilp_summary"][sc]
            rows.append({
                "case": f"Case {case_id}",
                "method": f"DEMILP (Scenario {sc})",
                "runs": s["n_runs"],
                "success_rate_pct": round(s["success_rate_pct"], 1),
                "F_min_W": s["F_min"],
                "F_mean_W": round(s["F_mean"], 2),
                "F_std_W": round(s["F_std"], 2),
                "time_s": round(s["avg_runtime_s"], 2),
                "best_com_mm": f"({s['best_com'][0]:.1f}, {s['best_com'][1]:.1f}, {s['best_com'][2]:.1f})",
                "best_assign": " ".join(map(str, s["best_assign"])),
            })
        for lbl, chk in full["minlp_checkpoints"].items():
            com_str = (
                f"({chk['best_com'][0]:.1f}, {chk['best_com'][1]:.1f}, {chk['best_com'][2]:.1f})"
                if chk["best_com"] else "-"
            )
            rows.append({
                "case": f"Case {case_id}",
                "method": f"MINLP-SCIP ({lbl})",
                "runs": chk["n_runs"],
                "success_rate_pct": round(chk["success_rate_pct"], 1),
                "F_min_W": chk["F_min"] if chk["F_min"] is not None else "-",
                "F_mean_W": round(chk["F_mean"], 2) if chk["F_mean"] is not None else "-",
                "F_std_W": round(chk.get("F_std", 0.0), 2) if chk.get("F_std") is not None else "-",
                "time_s": round(chk["time_limit_s"], 2),
                "best_com_mm": com_str,
                "best_assign": " ".join(map(str, chk["best_assign"])) if chk["best_assign"] else "-",
            })

    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    build_time_profile_plot(Path("figures/time_profile_comparison.png"))
    export_summary_csv(Path("results/reproduction_summary.csv"))
    print("Generated figures/time_profile_comparison.png and results/reproduction_summary.csv")
