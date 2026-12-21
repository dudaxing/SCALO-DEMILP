"""
Visualization module reproducing paper figures (Figs. 4, 5, 6, 7) plus
convergence and statistical comparison plots across 50 independent runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import cm, colors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from .problem import (
    D_SAFE,
    SAT_H,
    SAT_L,
    SAT_W,
    Component,
    get_dims_for_face,
)

# Configure clean typography with Chinese + English support on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 300


def _cuboid_faces(cx: float, cy: float, cz: float, a: float, b: float, c: float):
    """Return the 6 quad faces of an axis-aligned cuboid centered at (cx,cy,cz)."""
    x0, x1 = cx - a / 2.0, cx + a / 2.0
    y0, y1 = cy - b / 2.0, cy + b / 2.0
    z0, z1 = cz - c / 2.0, cz + c / 2.0
    return [
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],  # bottom
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],  # top
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],  # front
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],  # back
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],  # left
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],  # right
    ]


def plot_3d_layout(
    comps: Sequence[Component],
    assign: Sequence[int],
    coords: np.ndarray,
    save_path: str | Path,
    title: str = "",
    elev: float = 22.0,
    azim: float = -132.0,
) -> None:
    """Reproduce Figs. 4 and 6: 3D view of optimized satellite component layout."""
    n = len(comps)
    fig = plt.figure(figsize=(7.6, 6.2))
    ax = fig.add_subplot(111, projection="3d")

    # Draw outer satellite wireframe [0, 600]^3
    edges = [
        ((0, 0, 0), (SAT_L, 0, 0)), ((SAT_L, 0, 0), (SAT_L, SAT_W, 0)),
        ((SAT_L, SAT_W, 0), (0, SAT_W, 0)), ((0, SAT_W, 0), (0, 0, 0)),
        ((0, 0, SAT_H), (SAT_L, 0, SAT_H)), ((SAT_L, 0, SAT_H), (SAT_L, SAT_W, SAT_H)),
        ((SAT_L, SAT_W, SAT_H), (0, SAT_W, SAT_H)), ((0, SAT_W, SAT_H), (0, 0, SAT_H)),
        ((0, 0, 0), (0, 0, SAT_H)), ((SAT_L, 0, 0), (SAT_L, 0, SAT_H)),
        ((SAT_L, SAT_W, 0), (SAT_L, SAT_W, SAT_H)), ((0, SAT_W, 0), (0, SAT_W, SAT_H)),
    ]
    for p0, p1 in edges:
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]],
                color="#444444", linewidth=0.9, linestyle="-", alpha=0.65)

    # Discrete color map matching component IDs 1..N (paper palette: coolwarm/rainbow-like)
    cmap = plt.get_cmap("turbo" if n > 15 else "coolwarm", n)
    # Use a balanced pastel-to-vivid discrete palette similar to Figs. 4 & 6
    if n == 15:
        base_cmap = plt.get_cmap("coolwarm")
        palette = [base_cmap(i / max(n - 1, 1)) for i in range(n)]
    else:
        base_cmap = plt.get_cmap("Spectral")
        palette = [base_cmap(1.0 - i / max(n - 1, 1)) for i in range(n)]

    for i, (comp, face) in enumerate(zip(comps, assign)):
        a, b, c = get_dims_for_face(comp, int(face))
        cx, cy, cz = float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])
        faces = _cuboid_faces(cx, cy, cz, a, b, c)
        poly = Poly3DCollection(
            faces,
            facecolors=[palette[i]],
            edgecolors="#222222",
            linewidths=0.65,
            alpha=0.88,
        )
        ax.add_collection3d(poly)

    ax.set_xlim(0, SAT_L)
    ax.set_ylim(0, SAT_W)
    ax.set_zlim(0, SAT_H)
    ax.set_xticks([0, 300, 600])
    ax.set_yticks([0, 300, 600])
    ax.set_zticks([0, 300, 600])
    ax.set_xlabel("X / mm", labelpad=8)
    ax.set_ylabel("Y / mm", labelpad=8)
    ax.set_zlabel("Z / mm", labelpad=10)
    ax.set_box_aspect((1, 1, 1), zoom=0.88)
    ax.view_init(elev=elev, azim=azim)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(True, linestyle=":", alpha=0.35)

    # Discrete colorbar for component IDs 1..N
    listed = colors.ListedColormap(palette)
    bounds = np.arange(0.5, n + 1.5, 1.0)
    norm = colors.BoundaryNorm(bounds, listed.N)
    sm = cm.ScalarMappable(cmap=listed, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, ticks=np.arange(1, n + 1), shrink=0.78, pad=0.08, aspect=24)
    cbar.set_label("组件编号 (Component ID)", fontsize=10)
    cbar.ax.tick_params(labelsize=8.5)

    if title:
        ax.set_title(title, fontsize=11.5, pad=12)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def plot_2d_unfolded_layout(
    comps: Sequence[Component],
    assign: Sequence[int],
    coords: np.ndarray,
    save_path: str | Path,
    title: str = "",
) -> None:
    """
    Reproduce Figs. 5 and 7: 2D cross-shaped unfolded view of all 6 mounting surfaces.

    Panel grid layout (matching Figs. 5 & 7):
                 [ P4 (X, Z) ]
      [ P5 (Y,Z) ][ P1 (X,Y) ][ P6 (Y,Z) ][ P2 (X,Y) ]
                 [ P3 (X, Z) ]
    """
    panel_spec = {
        4: (0, 1, "X", "Z", 0, 2),
        5: (1, 0, "Y", "Z", 1, 2),
        1: (1, 1, "X", "Y", 0, 1),
        6: (1, 2, "Y", "Z", 1, 2),
        2: (1, 3, "X", "Y", 0, 1),
        3: (2, 1, "X", "Z", 0, 2),
    }

    fig, axes = plt.subplots(3, 4, figsize=(11.0, 8.2))
    for r in range(3):
        for c in range(4):
            axes[r, c].axis("off")

    for face_id, (row, col, xlabel, ylabel, ax_u, ax_v) in panel_spec.items():
        ax = axes[row, col]
        ax.axis("on")
        ax.set_xlim(0, SAT_L)
        ax.set_ylim(0, SAT_W)
        ax.set_xticks([0, 300, 600])
        ax.set_yticks([0, 300, 600])
        ax.set_xlabel(xlabel, fontsize=9.5, labelpad=2)
        ax.set_ylabel(ylabel, fontsize=9.5, labelpad=2)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=8.5)

        # Subtle boundary safety margin box [20, 580]^2
        safe_rect = patches.Rectangle(
            (D_SAFE, D_SAFE),
            SAT_L - 2 * D_SAFE,
            SAT_W - 2 * D_SAFE,
            linewidth=0.7,
            edgecolor="#bbbbbb",
            facecolor="none",
            linestyle="--",
        )
        ax.add_patch(safe_rect)

        # Draw components assigned to this face
        for i, (comp, f_assigned) in enumerate(zip(comps, assign)):
            if int(f_assigned) != face_id:
                continue
            dims = get_dims_for_face(comp, face_id)
            u_c = float(coords[i, ax_u])
            v_c = float(coords[i, ax_v])
            du = dims[ax_u]
            dv = dims[ax_v]
            rect = patches.Rectangle(
                (u_c - du / 2.0, v_c - dv / 2.0),
                du,
                dv,
                linewidth=1.0,
                edgecolor="#2b4c7e",
                facecolor="#8da9d4",
                alpha=0.88,
            )
            ax.add_patch(rect)
            ax.text(
                u_c,
                v_c,
                str(comp.cid),
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color="#111111",
            )

        # Panel identifier P1..P6 placed cleanly as left-aligned panel header (zero overlap)
        ax.set_title(f"P{face_id}", loc="left", fontsize=10.0, fontweight="bold", color="#222222", pad=4)

    if title:
        fig.suptitle(title, fontsize=12.5, y=0.98)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_convergence_and_comparison(
    case_name: str,
    demilp_A_runs: List[Dict],
    demilp_B_runs: List[Dict],
    minlp_runs: List[Dict],
    paper_ref: Dict[str, Dict],
    save_path: str | Path,
) -> None:
    """
    Plot (left) generation-wise DEMILP convergence across 50 independent runs (best + mean ± std)
    and (right) time-aligned objective comparison vs baseline MINLP and paper Table 5 / Table 7.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # --- Panel 1: Generation convergence (Scenario A & B) ---
    for label, runs, color in [
        ("DEMILP 场景A (NP=30, Gmax=30)", demilp_A_runs, "#1f77b4"),
        ("DEMILP 场景B (NP=40, Gmax=40)", demilp_B_runs, "#d62728"),
    ]:
        max_len = max(len(r["gen_best_F"]) for r in runs)
        mat = np.full((len(runs), max_len), np.nan)
        for i, r in enumerate(runs):
            for g, val in enumerate(r["gen_best_F"]):
                if val is not None:
                    mat[i, g] = val
        gens = np.arange(max_len)
        mean_curve = np.nanmean(mat, axis=0)
        std_curve = np.nanstd(mat, axis=0)
        best_curve = np.nanmin(mat, axis=0)
        ax1.plot(gens, mean_curve, color=color, linestyle="--", linewidth=1.6, label=f"{label} 均值")
        ax1.fill_between(gens, mean_curve - std_curve, mean_curve + std_curve, color=color, alpha=0.14)
        ax1.plot(gens, best_curve, color=color, linestyle="-", linewidth=2.2, label=f"{label} 最优")

    if paper_ref.get("DEMILP_A", {}).get("F_min") is not None:
        ax1.axhline(paper_ref["DEMILP_A"]["F_min"], color="#1f77b4", linestyle=":", alpha=0.75,
                    label=f"论文 场景A ({paper_ref['DEMILP_A']['F_min']})")
    if paper_ref.get("DEMILP_B", {}).get("F_min") is not None:
        ax1.axhline(paper_ref["DEMILP_B"]["F_min"], color="#d62728", linestyle=":", alpha=0.75,
                    label=f"论文 场景B ({paper_ref['DEMILP_B']['F_min']})")

    ax1.set_xlabel("进化代数 G (Generation)", fontsize=10.5)
    ax1.set_ylabel("目标函数值 F / W", fontsize=10.5)
    ax1.set_title(f"{case_name}: DEMILP 50次独立实验收敛曲线", fontsize=11)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.2, loc="upper right")

    # --- Panel 2: Distribution of 50 DEMILP runs vs MINLP & Paper ---
    fA = [r["F_best"] for r in demilp_A_runs if r["feasible"]]
    fB = [r["F_best"] for r in demilp_B_runs if r["feasible"]]
    fM = [r["F_best"] for r in minlp_runs if r["feasible"]]

    data_groups = []
    labels = []
    colors_box = []
    if fA:
        data_groups.append(fA)
        labels.append("DEMILP\n场景A\n(50次)")
        colors_box.append("#7fb3d5")
    if fB:
        data_groups.append(fB)
        labels.append("DEMILP\n场景B\n(50次)")
        colors_box.append("#f1948a")
    if fM:
        data_groups.append(fM)
        labels.append(f"MINLP\nSCIP\n({len(fM)}/{len(minlp_runs)}可行)")
        colors_box.append("#b2babb")

    bp = ax2.boxplot(data_groups, labels=labels, patch_artist=True, widths=0.45,
                     medianprops=dict(color="#111111", linewidth=1.6))
    for patch, col in zip(bp["boxes"], colors_box):
        patch.set_facecolor(col)
        patch.set_alpha(0.85)

    # Overlay paper reference markers
    ref_pts = [
        (1, paper_ref.get("DEMILP_A", {}).get("F_min"), "论文 DEMILP 场景A"),
        (2, paper_ref.get("DEMILP_B", {}).get("F_min"), "论文 DEMILP 场景B"),
    ]
    for xpos, yval, rlbl in ref_pts:
        if yval is not None and xpos <= len(data_groups):
            ax2.scatter([xpos], [yval], marker="*", s=130, color="#000000", zorder=5, label=rlbl)

    # Overlay paper MINLP benchmarks as horizontal dashed lines
    for key, rlbl, col in [
        ("MINLP_A", "论文 MINLP (100s)", "#555555"),
        ("MINLP_B", "论文 MINLP (180s)", "#888888"),
        ("MINLP_680", "论文 MINLP (680s)", "#555555"),
    ]:
        val = paper_ref.get(key, {}).get("F_min")
        if val is not None:
            ax2.axhline(val, color=col, linestyle="--", linewidth=1.2, alpha=0.8,
                        label=f"{rlbl}: {val}")

    ax2.set_ylabel("目标函数值 F / W", fontsize=10.5)
    ax2.set_title(f"{case_name}: 优化结果统计对比", fontsize=11)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.0, loc="best")

    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
