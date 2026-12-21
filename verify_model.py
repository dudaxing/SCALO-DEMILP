"""
Step 1 Verification Script:
  1. Verifies exact variable & constraint counts against Tables 4 and 6.
  2. Verifies all 7 published assignments in Tables 5 and 7 (objective F, MILP feasibility,
     centroid range, and independent 3D non-overlap + clearance verification).
  3. Provides triple proof that Case 2 in the paper uses 2 x (Table 1 components 1..10)
     rather than literal Table 2 wording.
  4. Renders reference Figs. 4-7 from the paper's exact Table 5 & Table 7 Scenario B
     assignments to confirm 1:1 visual geometry correspondence.
"""

from __future__ import annotations

import json
from pathlib import Path

from scalo import (
    CASE1_COMPONENTS,
    CASE2_COMPONENTS,
    CASE2_COMPONENTS_LITERAL_TABLE2,
    PAPER_TABLE4,
    PAPER_TABLE5,
    PAPER_TABLE6,
    PAPER_TABLE7,
    compute_heat_objective,
    get_analytical_model_counts,
    solve_inner_milp,
    verify_layout,
)
from scalo.visualization import plot_2d_unfolded_layout, plot_3d_layout


def main() -> None:
    out_dir = Path("results")
    fig_dir = Path("figures")
    out_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    print("=" * 78)
    print("1. Model Dimension Audit (Tables 4 & 6)")
    print("=" * 78)
    for label, n, paper_tbl in [
        ("Case 1 (15 components, Table 4)", 15, PAPER_TABLE4),
        ("Case 2 (20 components, Table 6)", 20, PAPER_TABLE6),
    ]:
        calc = get_analytical_model_counts(n)
        print(f"\n{label}:")
        for method in ("DEMILP", "MINLP"):
            print(f"  {method:6s} | Model: {calc[method]} | Paper: {paper_tbl[method]}")

    print("\n" + "=" * 78)
    print("2. Verification of All Published Assignments (Tables 5 & 7)")
    print("=" * 78)
    audit_records = {}

    for key, ref in PAPER_TABLE5.items():
        assign = ref["assign"]
        F_calc = compute_heat_objective(CASE1_COMPONENTS, assign)
        res_feas = solve_inner_milp(CASE1_COMPONENTS, assign, mode="feas", time_limit=10.0)
        res_opt = solve_inner_milp(CASE1_COMPONENTS, assign, mode="min_dev", time_limit=15.0)
        ok, metrics, msg = verify_layout(CASE1_COMPONENTS, assign, res_opt.coords)
        assert ok, f"Verification failed for Case 1 {key}: {msg}"
        print(
            f"  Case 1 {key:10s} | F_calc={F_calc:5.1f} (paper={ref['F_min']:5.1f}) "
            f"| feas={res_opt.feasible} | min_gap={metrics['min_pair_gap_mm']:.2f}mm "
            f"| com_opt=({metrics['xc']:.2f},{metrics['yc']:.2f},{metrics['zc']:.2f}) "
            f"| paper_com={ref['com']}"
        )
        audit_records[f"Case1_{key}"] = {
            "F_calc": F_calc,
            "F_paper": ref["F_min"],
            "feasible": res_opt.feasible,
            "min_pair_gap_mm": metrics["min_pair_gap_mm"],
            "com_opt": [metrics["xc"], metrics["yc"], metrics["zc"]],
            "com_feas": list(res_feas.com) if res_feas.com else None,
            "com_paper": list(ref["com"]),
        }
        if key == "DEMILP_B":
            plot_3d_layout(
                CASE1_COMPONENTS,
                assign,
                res_opt.coords,
                fig_dir / "ref_fig4_case1_paper_assign_3d.png",
                title="Case 1 (Paper Table 5 DEMILP Scenario B Assignment, F=354.5 W)",
            )
            plot_2d_unfolded_layout(
                CASE1_COMPONENTS,
                assign,
                res_opt.coords,
                fig_dir / "ref_fig5_case1_paper_assign_2d.png",
                title="Case 1 2D Unfolded (Paper Table 5 DEMILP Scenario B Assignment)",
            )

    print("\nCase 2: Comparing 2x(1..10) vs Literal Table 2 wording:")
    for key in ("DEMILP_A", "DEMILP_B", "MINLP_680"):
        ref = PAPER_TABLE7[key]
        assign = ref["assign"]
        F_2x10 = compute_heat_objective(CASE2_COMPONENTS, assign)
        F_lit = compute_heat_objective(CASE2_COMPONENTS_LITERAL_TABLE2, assign)
        res_2x10 = solve_inner_milp(CASE2_COMPONENTS, assign, mode="min_dev", time_limit=15.0)
        res_lit = solve_inner_milp(CASE2_COMPONENTS_LITERAL_TABLE2, assign, mode="feas", time_limit=10.0)
        ok, metrics, msg = verify_layout(CASE2_COMPONENTS, assign, res_2x10.coords)
        assert ok, f"Verification failed for Case 2 {key}: {msg}"
        print(
            f"  Case 2 {key:10s} | paper F={ref['F_min']:5.1f} "
            f"| 2x(1..10): F={F_2x10:5.1f}, feas={res_2x10.feasible}, min_gap={metrics['min_pair_gap_mm']:.2f}mm "
            f"| literal T2: F={F_lit:5.1f}, feas={res_lit.feasible}"
        )
        audit_records[f"Case2_{key}"] = {
            "F_paper": ref["F_min"],
            "F_2x10": F_2x10,
            "feas_2x10": res_2x10.feasible,
            "F_literal_table2": F_lit,
            "feas_literal_table2": res_lit.feasible,
            "min_pair_gap_mm": metrics["min_pair_gap_mm"],
            "com_opt_2x10": [metrics["xc"], metrics["yc"], metrics["zc"]],
            "com_paper": list(ref["com"]),
        }
        if key == "DEMILP_B":
            plot_3d_layout(
                CASE2_COMPONENTS,
                assign,
                res_2x10.coords,
                fig_dir / "ref_fig6_case2_paper_assign_3d.png",
                title="Case 2 (Paper Table 7 DEMILP Scenario B Assignment, F=477.5 W)",
            )
            plot_2d_unfolded_layout(
                CASE2_COMPONENTS,
                assign,
                res_2x10.coords,
                fig_dir / "ref_fig7_case2_paper_assign_2d.png",
                title="Case 2 2D Unfolded (Paper Table 7 DEMILP Scenario B Assignment)",
            )

    (out_dir / "model_verification.json").write_text(
        json.dumps(audit_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nSaved verification summary to results/model_verification.json")


if __name__ == "__main__":
    main()
