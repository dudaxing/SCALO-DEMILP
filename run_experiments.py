"""
Full Numerical Reproduction Suite for:
  夏宇峰, 陈献琪, 姚雯, 张中能, 周炜恩.
  "结合离散差分进化的卫星三维组件分配与布局优化方法" (宇航学报, 2025, 46(7): 1274-1284)

Reproduces ALL numerical cases, tables, and figures:
  - Case 1 (15 components, Table 1): Table 4, Table 5, Fig. 4, Fig. 5
      * DEMILP Scenario A (NP=30, G_max=30, MR=0.8, CR=0.75): 50 independent runs
      * DEMILP Scenario B (NP=40, G_max=40, MR=0.8, CR=0.75): 50 independent runs
      * Baseline MINLP (SCIP, exact Eq. 13 with 90 quadratic constraints):
        multi-seed runs up to 180 s with time-stamped snapshots at DEMILP-A time,
        100 s, DEMILP-B time, and 180 s.
  - Case 2 (20 components, verified 2x(1..10)): Table 6, Table 7, Fig. 6, Fig. 7
      * DEMILP Scenario A (NP=30, G_max=30, MR=0.8, CR=0.75): 50 independent runs
      * DEMILP Scenario B (NP=40, G_max=40, MR=0.8, CR=0.75): 50 independent runs
      * Baseline MINLP (SCIP, exact Eq. 13 with 120 quadratic constraints):
        multi-seed runs up to 680 s with time-stamped snapshots at DEMILP-A time,
        221 s, DEMILP-B time, 398 s, and 680 s.
  - Analytical check: linearized MILP dual lower bound on Case 1 & Case 2.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scalo import (
    CASE1_COMPONENTS,
    CASE2_COMPONENTS,
    PAPER_TABLE4,
    PAPER_TABLE5,
    PAPER_TABLE6,
    PAPER_TABLE7,
    SCENARIO_PARAMS,
    Component,
    get_analytical_model_counts,
    run_demilp,
    solve_baseline_minlp,
    verify_layout,
)
from scalo.visualization import (
    plot_2d_unfolded_layout,
    plot_3d_layout,
    plot_convergence_and_comparison,
)


def _comps_by_case(case_id: int) -> Tuple[Component, ...]:
    if case_id == 1:
        return CASE1_COMPONENTS
    if case_id == 2:
        return CASE2_COMPONENTS
    raise ValueError(f"Unknown case_id: {case_id}")


def _worker_demilp(args: Tuple[int, str, int, str, float]) -> Dict[str, Any]:
    case_id, scenario, seed, boundary_mode, inner_tl = args
    comps = _comps_by_case(case_id)
    p = SCENARIO_PARAMS[scenario]
    res = run_demilp(
        comps=comps,
        NP=int(p["NP"]),
        G_max=int(p["G_max"]),
        MR=float(p["MR"]),
        CR=float(p["CR"]),
        seed=seed,
        boundary_mode=boundary_mode,
        inner_mode="feas",
        inner_backend="highs",
        inner_time_limit=inner_tl,
        polish_time_limit=20.0,
        use_dominance_pruning=True,
    )
    metrics = {}
    if res.feasible and res.coords_best is not None and res.assign_best is not None:
        ok, metrics, msg = verify_layout(comps, res.assign_best, res.coords_best)
        assert ok, f"Post-run verification failed: {msg}"

    return {
        "case_id": case_id,
        "scenario": scenario,
        "seed": seed,
        "feasible": res.feasible,
        "F_best": res.F_best,
        "assign_best": res.assign_best,
        "coords_best": res.coords_best.tolist() if res.coords_best is not None else None,
        "com_best": list(res.com_best) if res.com_best is not None else None,
        "devs_best": list(res.devs_best) if res.devs_best is not None else None,
        "min_pair_gap_mm": metrics.get("min_pair_gap_mm"),
        "runtime_s": res.runtime_s,
        "milp_calls": res.milp_calls,
        "cache_hits": res.cache_hits,
        "pruned_calls": res.pruned_calls,
        "milp_timeouts": res.milp_timeouts,
        "gen_best_F": res.gen_best_F,
        "gen_times": res.gen_times,
        "gen_feas_ratio": res.gen_feas_ratio,
    }


def _worker_minlp(args: Tuple[int, float, int, bool]) -> Dict[str, Any]:
    case_id, time_limit, seed, linearized = args
    comps = _comps_by_case(case_id)
    res = solve_baseline_minlp(
        comps=comps,
        time_limit=time_limit,
        seed=seed,
        linearized_bounds=linearized,
        verbose=False,
    )
    return {
        "case_id": case_id,
        "seed": seed,
        "time_limit": time_limit,
        "linearized": linearized,
        "feasible": res.feasible,
        "F_best": res.F_best,
        "dual_bound": res.dual_bound,
        "assign": res.assign,
        "coords": res.coords.tolist() if res.coords is not None else None,
        "com": list(res.com) if res.com is not None else None,
        "solve_time": res.solve_time,
        "status": res.status,
        "n_vars": res.n_vars,
        "n_cont_vars": res.n_cont_vars,
        "n_bin_vars": res.n_bin_vars,
        "n_conss": res.n_conss,
        "n_lin_conss": res.n_lin_conss,
        "n_nonlin_conss": res.n_nonlin_conss,
        "history": [
            {
                "time_s": h.time_s,
                "F": h.F,
                "assign": h.assign,
                "coords": h.coords.tolist(),
                "com": list(h.com),
            }
            for h in res.history
        ],
    }


def summarize_demilp_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    feas_runs = [r for r in runs if r["feasible"]]
    sr = 100.0 * len(feas_runs) / max(len(runs), 1)
    runtimes = [r["runtime_s"] for r in runs]
    if not feas_runs:
        return {
            "n_runs": len(runs),
            "success_rate_pct": sr,
            "F_min": None,
            "avg_runtime_s": float(np.mean(runtimes)),
        }
    f_vals = [r["F_best"] for r in feas_runs]
    best_run = min(feas_runs, key=lambda r: (r["F_best"], sum(r["devs_best"])))
    return {
        "n_runs": len(runs),
        "success_rate_pct": sr,
        "F_min": float(best_run["F_best"]),
        "F_mean": float(np.mean(f_vals)),
        "F_std": float(np.std(f_vals)),
        "F_median": float(np.median(f_vals)),
        "F_max": float(np.max(f_vals)),
        "avg_runtime_s": float(np.mean(runtimes)),
        "std_runtime_s": float(np.std(runtimes)),
        "best_run_runtime_s": float(best_run["runtime_s"]),
        "best_seed": best_run["seed"],
        "best_assign": best_run["assign_best"],
        "best_com": best_run["com_best"],
        "best_devs": best_run["devs_best"],
        "best_min_pair_gap_mm": best_run["min_pair_gap_mm"],
        "avg_milp_calls": float(np.mean([r["milp_calls"] for r in runs])),
        "avg_pruned_calls": float(np.mean([r["pruned_calls"] for r in runs])),
        "total_milp_timeouts": int(sum(r["milp_timeouts"] for r in runs)),
    }


def summarize_minlp_at_checkpoint(runs: List[Dict[str, Any]], t_limit: float) -> Dict[str, Any]:
    snaps = []
    for r in runs:
        best_at_t = None
        for h in r["history"]:
            if h["time_s"] <= t_limit + 1e-6:
                if best_at_t is None or h["F"] < best_at_t["F"]:
                    best_at_t = h
        if best_at_t is not None:
            snaps.append((r["seed"], best_at_t))

    sr = 100.0 * len(snaps) / max(len(runs), 1)
    if not snaps:
        return {
            "time_limit_s": t_limit,
            "n_runs": len(runs),
            "success_rate_pct": sr,
            "F_min": None,
            "F_mean": None,
            "best_assign": None,
            "best_com": None,
        }
    f_vals = [s[1]["F"] for s in snaps]
    best_seed, best_snap = min(snaps, key=lambda x: x[1]["F"])
    return {
        "time_limit_s": t_limit,
        "n_runs": len(runs),
        "success_rate_pct": sr,
        "F_min": float(best_snap["F"]),
        "F_mean": float(np.mean(f_vals)),
        "F_std": float(np.std(f_vals)),
        "F_max": float(np.max(f_vals)),
        "best_seed": best_seed,
        "best_found_time_s": float(best_snap["time_s"]),
        "best_assign": best_snap["assign"],
        "best_com": best_snap["com"],
    }


def run_case(
    case_id: int,
    n_demilp_runs: int,
    n_minlp_runs: int,
    boundary_mode: str,
    workers: int,
    out_dir: Path,
    fig_dir: Path,
) -> Dict[str, Any]:
    comps = _comps_by_case(case_id)
    case_label = f"算例{case_id} ({len(comps)}组件)"
    inner_tl = 2.5 if case_id == 1 else 2.5
    minlp_max_t = 180.0 if case_id == 1 else 680.0
    paper_ref = PAPER_TABLE5 if case_id == 1 else PAPER_TABLE7

    print("\n" + "=" * 80, flush=True)
    print(f"Running Case {case_id} ({len(comps)} components): "
          f"DEMILP x{n_demilp_runs} (A & B), MINLP x{n_minlp_runs} (up to {minlp_max_t:.0f}s)", flush=True)
    print("=" * 80, flush=True)

    # 1. DEMILP Scenario A & Scenario B (50 independent runs each)
    demilp_results: Dict[str, List[Dict[str, Any]]] = {}
    demilp_summary: Dict[str, Dict[str, Any]] = {}

    for scenario in ("A", "B"):
        t_start = time.perf_counter()
        tasks = [
            (case_id, scenario, 1000 * case_id + (0 if scenario == "A" else 500) + i, boundary_mode, inner_tl)
            for i in range(n_demilp_runs)
        ]
        runs: List[Dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker_demilp, t) for t in tasks]
            for idx, fut in enumerate(as_completed(futs), 1):
                runs.append(fut.result())
                if idx % 10 == 0 or idx == len(tasks):
                    feas_fs = [r["F_best"] for r in runs if r["feasible"]]
                    cur_min = min(feas_fs) if feas_fs else None
                    print(
                        f"  [Case {case_id} DEMILP-{scenario}] {idx}/{len(tasks)} done "
                        f"({time.perf_counter()-t_start:.1f}s wall) | cur F_min={cur_min}",
                        flush=True,
                    )
        runs.sort(key=lambda r: r["seed"])
        demilp_results[scenario] = runs
        demilp_summary[scenario] = summarize_demilp_runs(runs)
        s = demilp_summary[scenario]
        print(
            f"  >>> Case {case_id} DEMILP-{scenario} Summary: SR={s['success_rate_pct']:.1f}%, "
            f"F_min={s['F_min']}, F_mean={s.get('F_mean', 0):.2f}±{s.get('F_std', 0):.2f}, "
            f"avg_time={s['avg_runtime_s']:.2f}s (best_run={s.get('best_run_runtime_s', 0):.2f}s)",
            flush=True,
        )

    # Save DEMILP intermediate results immediately
    (out_dir / f"case{case_id}_demilp.json").write_text(
        json.dumps({"summary": demilp_summary, "runs": demilp_results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 2. Baseline MINLP (SCIP, exact Eq. 13 quadratic formulation)
    t_start = time.perf_counter()
    minlp_tasks = [(case_id, minlp_max_t, 100 * case_id + i, False) for i in range(n_minlp_runs)]
    minlp_runs: List[Dict[str, Any]] = []
    minlp_workers = min(workers, n_minlp_runs)
    print(f"\n  Launching {n_minlp_runs} parallel SCIP MINLP runs (time_limit={minlp_max_t:.0f}s each)...", flush=True)
    with ProcessPoolExecutor(max_workers=minlp_workers) as ex:
        futs = [ex.submit(_worker_minlp, t) for t in minlp_tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            minlp_runs.append(r)
            print(
                f"  [Case {case_id} MINLP] seed={r['seed']} ({idx}/{n_minlp_runs}) done in {r['solve_time']:.1f}s "
                f"| feas={r['feasible']} | F_best={r['F_best']} | dual={r['dual_bound']:.2f} | sols={len(r['history'])}",
                flush=True,
            )
    minlp_runs.sort(key=lambda r: r["seed"])

    # Compute checkpoints matching BOTH our DEMILP runtimes AND the paper's exact Table 5/7 times
    t_demilp_A = demilp_summary["A"]["avg_runtime_s"]
    t_demilp_B = demilp_summary["B"]["avg_runtime_s"]
    checkpoints = (
        [("at_DEMILP_A_time", t_demilp_A), ("at_100s_paper", 100.0),
         ("at_DEMILP_B_time", t_demilp_B), ("at_180s_paper", 180.0)]
        if case_id == 1
        else [("at_DEMILP_A_time", t_demilp_A), ("at_221s_paper", 221.0),
              ("at_DEMILP_B_time", t_demilp_B), ("at_398s_paper", 398.0),
              ("at_680s_paper", 680.0)]
    )
    minlp_checkpoints = {
        lbl: summarize_minlp_at_checkpoint(minlp_runs, t_chk) for lbl, t_chk in checkpoints
    }
    for lbl, chk in minlp_checkpoints.items():
        print(
            f"  >>> Case {case_id} MINLP {lbl} ({chk['time_limit_s']:.1f}s): "
            f"SR={chk['success_rate_pct']:.1f}%, F_min={chk['F_min']}, F_mean={chk['F_mean']}"
        )

    # 3. Analytical linearized MILP check (global dual bound verification, 180s)
    print(f"\n  Running analytical linearized MILP global bound check for Case {case_id} (180s)...")
    lin_res = _worker_minlp((case_id, 180.0, 999, True))
    print(
        f"  >>> Case {case_id} Linearized-Bounds MILP (180s): feas={lin_res['feasible']}, "
        f"F_best={lin_res['F_best']}, dual_bound={lin_res['dual_bound']:.2f}, status={lin_res['status']}"
    )

    # Save complete case JSON
    case_payload = {
        "case_id": case_id,
        "n_components": len(comps),
        "model_counts_analytical": get_analytical_model_counts(len(comps)),
        "model_counts_paper": PAPER_TABLE4 if case_id == 1 else PAPER_TABLE6,
        "demilp_summary": demilp_summary,
        "minlp_checkpoints": minlp_checkpoints,
        "linearized_global_check": {
            "feasible": lin_res["feasible"],
            "F_best": lin_res["F_best"],
            "dual_bound": lin_res["dual_bound"],
            "assign": lin_res["assign"],
            "com": lin_res["com"],
            "solve_time": lin_res["solve_time"],
            "status": lin_res["status"],
        },
        "paper_reference": paper_ref,
        "minlp_runs": minlp_runs,
    }
    (out_dir / f"case{case_id}_full_results.json").write_text(
        json.dumps(case_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 4. Generate Figures (Figs. 4-5 for Case 1, Figs. 6-7 for Case 2, plus convergence plots)
    best_B_run = min(
        [r for r in demilp_results["B"] if r["feasible"]],
        key=lambda r: (r["F_best"], sum(r["devs_best"])),
    )
    best_B_assign = best_B_run["assign_best"]
    best_B_coords = np.asarray(best_B_run["coords_best"], dtype=float)
    best_B_F = best_B_run["F_best"]
    best_B_com = best_B_run["com_best"]

    fig_3d_name = "fig4_case1_demilp_B_3d.png" if case_id == 1 else "fig6_case2_demilp_B_3d.png"
    fig_2d_name = "fig5_case1_demilp_B_2d.png" if case_id == 1 else "fig7_case2_demilp_B_2d.png"

    plot_3d_layout(
        comps,
        best_B_assign,
        best_B_coords,
        fig_dir / fig_3d_name,
        title=(
            f"算例{case_id} DEMILP (场景B) 优化布局三维视图\n"
            f"F_min = {best_B_F:.1f} W, 质心 = ({best_B_com[0]:.1f}, {best_B_com[1]:.1f}, {best_B_com[2]:.1f}) mm"
        ),
    )
    plot_2d_unfolded_layout(
        comps,
        best_B_assign,
        best_B_coords,
        fig_dir / fig_2d_name,
        title=f"算例{case_id} DEMILP (场景B) 优化布局二维展开视图 (F_min = {best_B_F:.1f} W)",
    )
    plot_convergence_and_comparison(
        case_label,
        demilp_results["A"],
        demilp_results["B"],
        minlp_runs,
        paper_ref,
        fig_dir / f"case{case_id}_convergence_comparison.png",
    )
    print(f"  Saved figures for Case {case_id} into {fig_dir}/")
    return case_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all SCALO DEMILP vs MINLP numerical cases.")
    parser.add_argument("--cases", type=int, nargs="+", default=[1, 2], choices=[1, 2])
    parser.add_argument("--demilp-runs", type=int, default=50)
    parser.add_argument("--minlp-runs", type=int, default=10)
    parser.add_argument("--boundary-mode", type=str, default="clip", choices=["random", "clip", "reflect", "wrap"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    out_dir = Path("results")
    fig_dir = Path("figures")
    out_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    t_all = time.perf_counter()
    summary_all = {}
    for cid in args.cases:
        summary_all[f"case{cid}"] = run_case(
            case_id=cid,
            n_demilp_runs=args.demilp_runs,
            n_minlp_runs=args.minlp_runs,
            boundary_mode=args.boundary_mode,
            workers=args.workers,
            out_dir=out_dir,
            fig_dir=fig_dir,
        )

    print(f"\nAll requested cases finished in {(time.perf_counter() - t_all)/60.0:.2f} minutes.")


if __name__ == "__main__":
    main()
