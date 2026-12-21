"""
Inner MILP solver (Section 2.2, Eq. 21) for SCALO given a fixed component assignment.

Supports:
  - HiGHS backend (`highspy`, default — fast single-thread C++ MILP solver).
  - SCIP backend (`pyscipopt`, optional cross-check).
  - Two mathematically consistent modes:
      * mode="feas": objective = 0 (terminates at first feasible layout; exact same
        feasibility set {X : s(X) = 0} as Eq. (21), 3x-5x faster during DE search).
      * mode="min_dev": exact Eq. (21) min(delta_xe + delta_ye + delta_ze) solved to
        global optimality (used to generate the final optimal layout coordinates).
  - Exact mathematical prechecks (centroid bound feasibility + 2D face expanded-area
    bound) and bound-based pairwise pruning with tight Big-M (zero false negatives).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import highspy
import numpy as np

from .problem import (
    BIG_Q,
    D_CC,
    D_SAFE,
    DX_MAX,
    DY_MAX,
    DZ_MAX,
    SAT_H,
    SAT_L,
    SAT_W,
    XE,
    YE,
    ZE,
    Component,
    get_bounds_for_face,
    get_dims_for_face,
    verify_layout,
)


@dataclass
class InnerMILPResult:
    feasible: bool
    coords: Optional[np.ndarray]
    com: Optional[Tuple[float, float, float]]
    devs: Optional[Tuple[float, float, float]]
    solve_time: float
    status: str
    timed_out: bool = False


def _exact_precheck(
    comps: Sequence[Component],
    assign: Sequence[int],
    dims: Sequence[Tuple[float, float, float]],
    bnds: Sequence[Tuple[float, float, float, float, float, float]],
    d_safe: float = D_SAFE,
    d_cc: float = D_CC,
) -> Optional[str]:
    """
    Exact necessary conditions for feasibility (100% mathematically sound, zero false negatives):
      1. Component-bound centroid interval must intersect [300-10, 300+10] on all 3 axes.
      2. Expanded 2D footprints on each face must fit inside expanded face area (585 x 585 mm^2),
         since two components on the same face can never be separated along the normal axis.
    Returns None if prechecks pass, or a short reason string if proven infeasible.
    """
    masses = np.array([c.m for c in comps], dtype=float)
    M = float(masses.sum())

    xlo = sum(m * b[0] for m, b in zip(masses, bnds)) / M
    xhi = sum(m * b[1] for m, b in zip(masses, bnds)) / M
    ylo = sum(m * b[2] for m, b in zip(masses, bnds)) / M
    yhi = sum(m * b[3] for m, b in zip(masses, bnds)) / M
    zlo = sum(m * b[4] for m, b in zip(masses, bnds)) / M
    zhi = sum(m * b[5] for m, b in zip(masses, bnds)) / M

    tol = 1e-6
    if (
        xhi < XE - DX_MAX - tol or xlo > XE + DX_MAX + tol
        or yhi < YE - DY_MAX - tol or ylo > YE + DY_MAX + tol
        or zhi < ZE - DZ_MAX - tol or zlo > ZE + DZ_MAX + tol
    ):
        return "precheck_centroid_bounds"

    # Expanded face dimensions: [d_safe - d_cc/2, L - d_safe + d_cc/2] -> width L - 2*d_safe + d_cc
    max_area_xy = (SAT_L - 2.0 * d_safe + d_cc) * (SAT_W - 2.0 * d_safe + d_cc)
    max_area_xz = (SAT_L - 2.0 * d_safe + d_cc) * (SAT_H - 2.0 * d_safe + d_cc)
    max_area_yz = (SAT_W - 2.0 * d_safe + d_cc) * (SAT_H - 2.0 * d_safe + d_cc)
    face_max = (0.0, max_area_xy, max_area_xy, max_area_xz, max_area_xz, max_area_yz, max_area_yz)
    face_used = [0.0] * 7
    for (a, b, c), p in zip(dims, assign):
        p = int(p)
        if p in (1, 2):
            face_used[p] += (a + d_cc) * (b + d_cc)
        elif p in (3, 4):
            face_used[p] += (a + d_cc) * (c + d_cc)
        else:
            face_used[p] += (b + d_cc) * (c + d_cc)
    for p in range(1, 7):
        if face_used[p] > face_max[p] + tol:
            return f"precheck_face{p}_area"
    return None


def solve_inner_milp_highs(
    comps: Sequence[Component],
    assign: Sequence[int],
    mode: str = "feas",
    time_limit: float = 5.0,
    threads: int = 1,
    use_tight_formulation: bool = True,
    d_safe: float = D_SAFE,
    d_cc: float = D_CC,
    verify: bool = True,
) -> InnerMILPResult:
    """
    Solve the inner MILP Eq. (21) for a fixed assignment vector using HiGHS.

    Parameters
    ----------
    comps : sequence of Component
    assign : sequence of int (1..6)
    mode : "feas" (first feasible layout, exact s in {0,1}) or "min_dev" (exact Eq. 21)
    time_limit : float, seconds
    threads : int
    use_tight_formulation : bool
        If True, applies exact centroid/area prechecks, bound-based separation pruning,
        and exact tight Big-M (mathematically equivalent to raw Eq. 21 with Q=2000).
    """
    t0 = time.perf_counter()
    n = len(comps)
    masses = np.array([c.m for c in comps], dtype=float)
    M = float(masses.sum())
    dims = [get_dims_for_face(c, int(p)) for c, p in zip(comps, assign)]
    bnds = [get_bounds_for_face(c, int(p), d_safe=d_safe) for c, p in zip(comps, assign)]

    if use_tight_formulation:
        reason = _exact_precheck(comps, assign, dims, bnds, d_safe=d_safe, d_cc=d_cc)
        if reason is not None:
            return InnerMILPResult(False, None, None, None, time.perf_counter() - t0, reason)

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("threads", int(threads))
    if mode == "min_dev":
        h.setOptionValue("mip_rel_gap", 1e-4)
        h.setOptionValue("mip_abs_gap", 1e-3)

    inf = highspy.kHighsInf
    # Continuous variables: x_0..x_{n-1}, y_0..y_{n-1}, z_0..z_{n-1}, dxe, dye, dze
    for i in range(n):
        h.addVar(bnds[i][0], bnds[i][1])
    for i in range(n):
        h.addVar(bnds[i][2], bnds[i][3])
    for i in range(n):
        h.addVar(bnds[i][4], bnds[i][5])

    idx_dx, idx_dy, idx_dz = 3 * n, 3 * n + 1, 3 * n + 2
    h.addVar(0.0, DX_MAX)
    h.addVar(0.0, DY_MAX)
    h.addVar(0.0, DZ_MAX)

    if mode == "min_dev":
        h.changeColCost(idx_dx, 1.0)
        h.changeColCost(idx_dy, 1.0)
        h.changeColCost(idx_dz, 1.0)
    elif mode != "feas":
        raise ValueError(f"Unknown mode: {mode}")

    # Eq. (9): Centroid constraints
    mass_list = masses.tolist()
    for offset, target, d_idx in ((0, XE, idx_dx), (n, YE, idx_dy), (2 * n, ZE, idx_dz)):
        cols = list(range(offset, offset + n)) + [d_idx]
        h.addRow(-inf, M * target, n + 1, cols, mass_list + [-M])
        h.addRow(M * target, inf, n + 1, cols, mass_list + [M])

    # Eq. (12): 3D non-overlap constraints with safety clearance d_cc
    for i in range(n):
        ai, bi, ci = dims[i]
        xlo_i, xhi_i, ylo_i, yhi_i, zlo_i, zhi_i = bnds[i]
        for j in range(i + 1, n):
            aj, bj, cj = dims[j]
            xlo_j, xhi_j, ylo_j, yhi_j, zlo_j, zhi_j = bnds[j]
            rx = 0.5 * (ai + aj) + d_cc
            ry = 0.5 * (bi + bj) + d_cc
            rz = 0.5 * (ci + cj) + d_cc

            if use_tight_formulation:
                # Guaranteed separated by fixed/box bounds -> skip pair
                if (
                    xlo_i - xhi_j >= rx - 1e-9 or xlo_j - xhi_i >= rx - 1e-9
                    or ylo_i - yhi_j >= ry - 1e-9 or ylo_j - yhi_i >= ry - 1e-9
                    or zlo_i - zhi_j >= rz - 1e-9 or zlo_j - zhi_i >= rz - 1e-9
                ):
                    continue
                active = []
                if xhi_i - xlo_j >= rx - 1e-9:
                    active.append((i, j, rx, xhi_j - xlo_i + rx))
                if xhi_j - xlo_i >= rx - 1e-9:
                    active.append((j, i, rx, xhi_i - xlo_j + rx))
                if yhi_i - ylo_j >= ry - 1e-9:
                    active.append((n + i, n + j, ry, yhi_j - ylo_i + ry))
                if yhi_j - ylo_i >= ry - 1e-9:
                    active.append((n + j, n + i, ry, yhi_i - ylo_j + ry))
                if zhi_i - zlo_j >= rz - 1e-9:
                    active.append((2 * n + i, 2 * n + j, rz, zhi_j - zlo_i + rz))
                if zhi_j - zlo_i >= rz - 1e-9:
                    active.append((2 * n + j, 2 * n + i, rz, zhi_i - zlo_j + rz))

                if not active:
                    return InnerMILPResult(
                        False, None, None, None, time.perf_counter() - t0, "pair_infeas"
                    )
                if len(active) == 1:
                    u, v, r, _ = active[0]
                    h.addRow(r, inf, 2, [u, v], [1.0, -1.0])
                else:
                    f_start = h.getNumCol()
                    k_cnt = len(active)
                    for k in range(k_cnt):
                        h.addVar(0.0, 1.0)
                        h.changeColIntegrality(f_start + k, highspy.HighsVarType.kInteger)
                    h.addRow(1.0, inf, k_cnt, list(range(f_start, f_start + k_cnt)), [1.0] * k_cnt)
                    for k, (u, v, r, big_m) in enumerate(active):
                        big_m = max(big_m, 1.0)
                        h.addRow(r - big_m, inf, 3, [u, v, f_start + k], [1.0, -1.0, -big_m])
            else:
                f_start = h.getNumCol()
                for k in range(6):
                    h.addVar(0.0, 1.0)
                    h.changeColIntegrality(f_start + k, highspy.HighsVarType.kInteger)
                h.addRow(1.0, inf, 6, list(range(f_start, f_start + 6)), [1.0] * 6)
                h.addRow(rx - BIG_Q, inf, 3, [i, j, f_start + 0], [1.0, -1.0, -BIG_Q])
                h.addRow(rx - BIG_Q, inf, 3, [j, i, f_start + 1], [1.0, -1.0, -BIG_Q])
                h.addRow(ry - BIG_Q, inf, 3, [n + i, n + j, f_start + 2], [1.0, -1.0, -BIG_Q])
                h.addRow(ry - BIG_Q, inf, 3, [n + j, n + i, f_start + 3], [1.0, -1.0, -BIG_Q])
                h.addRow(rz - BIG_Q, inf, 3, [2 * n + i, 2 * n + j, f_start + 4], [1.0, -1.0, -BIG_Q])
                h.addRow(rz - BIG_Q, inf, 3, [2 * n + j, 2 * n + i, f_start + 5], [1.0, -1.0, -BIG_Q])

    h.run()
    dt = time.perf_counter() - t0
    st = h.getModelStatus()
    info = h.getInfo()
    timed_out = (st == highspy.HighsModelStatus.kTimeLimit)

    if info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible:
        sol = h.getSolution().col_value
        coords = np.column_stack([sol[0:n], sol[n:2 * n], sol[2 * n:3 * n]])
        if verify:
            ok, metrics, msg = verify_layout(comps, assign, coords, d_safe=d_safe, d_cc=d_cc)
            if not ok:
                return InnerMILPResult(False, None, None, None, dt, f"verify_fail:{msg}", timed_out)
            com = (metrics["xc"], metrics["yc"], metrics["zc"])
            devs = (metrics["dx"], metrics["dy"], metrics["dz"])
        else:
            xc = float(np.dot(masses, coords[:, 0]) / M)
            yc = float(np.dot(masses, coords[:, 1]) / M)
            zc = float(np.dot(masses, coords[:, 2]) / M)
            com = (xc, yc, zc)
            devs = (abs(xc - XE), abs(yc - YE), abs(zc - ZE))
        return InnerMILPResult(True, coords, com, devs, dt, str(st), timed_out)

    return InnerMILPResult(False, None, None, None, dt, str(st), timed_out)


def solve_inner_milp_scip(
    comps: Sequence[Component],
    assign: Sequence[int],
    mode: str = "min_dev",
    time_limit: float = 10.0,
    d_safe: float = D_SAFE,
    d_cc: float = D_CC,
) -> InnerMILPResult:
    """Optional SCIP backend for cross-verification of the inner MILP Eq. (21)."""
    import pyscipopt as scip

    t0 = time.perf_counter()
    n = len(comps)
    masses = np.array([c.m for c in comps], dtype=float)
    M = float(masses.sum())
    dims = [get_dims_for_face(c, int(p)) for c, p in zip(comps, assign)]
    bnds = [get_bounds_for_face(c, int(p), d_safe=d_safe) for c, p in zip(comps, assign)]

    reason = _exact_precheck(comps, assign, dims, bnds, d_safe=d_safe, d_cc=d_cc)
    if reason is not None:
        return InnerMILPResult(False, None, None, None, time.perf_counter() - t0, reason)

    m = scip.Model("InnerMILP")
    m.hideOutput()
    m.setParam("limits/time", float(time_limit))
    if mode == "feas":
        m.setParam("limits/solutions", 1)

    x = [m.addVar(f"x_{i}", lb=bnds[i][0], ub=bnds[i][1]) for i in range(n)]
    y = [m.addVar(f"y_{i}", lb=bnds[i][2], ub=bnds[i][3]) for i in range(n)]
    z = [m.addVar(f"z_{i}", lb=bnds[i][4], ub=bnds[i][5]) for i in range(n)]
    dxe = m.addVar("dxe", lb=0.0, ub=DX_MAX)
    dye = m.addVar("dye", lb=0.0, ub=DY_MAX)
    dze = m.addVar("dze", lb=0.0, ub=DZ_MAX)

    m.addCons(scip.quicksum(comps[i].m * x[i] for i in range(n)) <= M * (XE + dxe))
    m.addCons(scip.quicksum(comps[i].m * x[i] for i in range(n)) >= M * (XE - dxe))
    m.addCons(scip.quicksum(comps[i].m * y[i] for i in range(n)) <= M * (YE + dye))
    m.addCons(scip.quicksum(comps[i].m * y[i] for i in range(n)) >= M * (YE - dye))
    m.addCons(scip.quicksum(comps[i].m * z[i] for i in range(n)) <= M * (ZE + dze))
    m.addCons(scip.quicksum(comps[i].m * z[i] for i in range(n)) >= M * (ZE - dze))

    for i in range(n):
        ai, bi, ci = dims[i]
        for j in range(i + 1, n):
            aj, bj, cj = dims[j]
            rx = 0.5 * (ai + aj) + d_cc
            ry = 0.5 * (bi + bj) + d_cc
            rz = 0.5 * (ci + cj) + d_cc
            f = [m.addVar(f"f_{i}_{j}_{k}", vtype="B") for k in range(6)]
            m.addCons(scip.quicksum(f) >= 1)
            m.addCons(x[i] - x[j] >= rx - BIG_Q * (1 - f[0]))
            m.addCons(x[j] - x[i] >= rx - BIG_Q * (1 - f[1]))
            m.addCons(y[i] - y[j] >= ry - BIG_Q * (1 - f[2]))
            m.addCons(y[j] - y[i] >= ry - BIG_Q * (1 - f[3]))
            m.addCons(z[i] - z[j] >= rz - BIG_Q * (1 - f[4]))
            m.addCons(z[j] - z[i] >= rz - BIG_Q * (1 - f[5]))

    if mode == "min_dev":
        m.setObjective(dxe + dye + dze, "minimize")
    else:
        m.setObjective(0.0, "minimize")

    m.optimize()
    dt = time.perf_counter() - t0
    if m.getNSols() > 0:
        sol = m.getBestSol()
        coords = np.array(
            [[m.getSolVal(sol, x[i]), m.getSolVal(sol, y[i]), m.getSolVal(sol, z[i])] for i in range(n)],
            dtype=float,
        )
        ok, metrics, msg = verify_layout(comps, assign, coords, d_safe=d_safe, d_cc=d_cc)
        if not ok:
            return InnerMILPResult(False, None, None, None, dt, f"verify_fail:{msg}")
        return InnerMILPResult(
            True,
            coords,
            (metrics["xc"], metrics["yc"], metrics["zc"]),
            (metrics["dx"], metrics["dy"], metrics["dz"]),
            dt,
            m.getStatus(),
            m.getStatus() == "timelimit",
        )
    return InnerMILPResult(False, None, None, None, dt, m.getStatus(), m.getStatus() == "timelimit")


def solve_inner_milp(
    comps: Sequence[Component],
    assign: Sequence[int],
    mode: str = "feas",
    backend: str = "highs",
    time_limit: float = 5.0,
    threads: int = 1,
    **kwargs,
) -> InnerMILPResult:
    """Unified dispatcher for inner MILP evaluation."""
    if backend == "highs":
        return solve_inner_milp_highs(
            comps, assign, mode=mode, time_limit=time_limit, threads=threads, **kwargs
        )
    if backend == "scip":
        return solve_inner_milp_scip(comps, assign, mode=mode, time_limit=time_limit, **kwargs)
    raise ValueError(f"Unsupported backend: {backend}")
