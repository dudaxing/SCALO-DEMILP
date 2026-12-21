"""
Baseline MINLP solver (Section 1.5, Eq. 13) implemented with PySCIPOpt (SCIP 10.0).

Faithfully reproduces the paper's coupled MINLP formulation:
  - 3*Nc continuous variables: (x_i, y_i, z_i)
  - 6*Nc + 6*C(Nc,2) binary variables: alpha_{i,p} and f^k_{i,j}
  - 6*Nc quadratic (nonlinear) constraints from Eq. (3)-(5) (90 for Case 1, 120 for Case 2)
  - Linear assignment uniqueness Eq. (6), centroid Eq. (9), and non-overlap Eq. (12)
  - Linear thermal dissipation objective Eq. (7)

Records a complete time-stamped incumbent trajectory via SCIP's BESTSOLFOUND event handler
so that exact solution quality can be read at every paper time checkpoint (e.g., 100s & 180s
for Case 1; 221s, 398s, & 680s for Case 2).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyscipopt as scip

from .problem import (
    BIG_Q,
    D_CC,
    D_SAFE,
    DX_MAX,
    DY_MAX,
    DZ_MAX,
    HEAT_GRADES,
    SAT_H,
    SAT_L,
    SAT_W,
    XE,
    YE,
    ZE,
    Component,
    get_bounds_for_face,
    verify_layout,
)


@dataclass
class IncumbentRecord:
    time_s: float
    F: float
    assign: List[int]
    coords: np.ndarray
    com: Tuple[float, float, float]


@dataclass
class MINLPResult:
    feasible: bool
    F_best: Optional[float]
    dual_bound: float
    assign: Optional[List[int]]
    coords: Optional[np.ndarray]
    com: Optional[Tuple[float, float, float]]
    solve_time: float
    status: str
    n_vars: int
    n_cont_vars: int
    n_bin_vars: int
    n_conss: int
    n_lin_conss: int
    n_nonlin_conss: int
    history: List[IncumbentRecord] = field(default_factory=list)

    def snapshot_at(self, t_limit: float) -> Optional[IncumbentRecord]:
        """Return best incumbent found at or before t_limit seconds."""
        best = None
        for rec in self.history:
            if rec.time_s <= t_limit + 1e-6:
                if best is None or rec.F < best.F:
                    best = rec
        return best


class _IncumbentLogger(scip.Eventhdlr):
    def __init__(self, comps, x_vars, y_vars, z_vars, alpha_vars, t_start):
        super().__init__()
        self.comps = comps
        self.x_vars = x_vars
        self.y_vars = y_vars
        self.z_vars = z_vars
        self.alpha_vars = alpha_vars
        self.t_start = t_start
        self.records: List[IncumbentRecord] = []

    def eventinit(self):
        self.model.catchEvent(scip.SCIP_EVENTTYPE.BESTSOLFOUND, self)

    def eventexit(self):
        self.model.dropEvent(scip.SCIP_EVENTTYPE.BESTSOLFOUND, self)

    def eventexec(self, event):
        t_now = time.perf_counter() - self.t_start
        sol = self.model.getBestSol()
        if sol is None:
            return
        n = len(self.comps)
        assign = [
            max(range(6), key=lambda p: self.model.getSolVal(sol, self.alpha_vars[i][p])) + 1
            for i in range(n)
        ]
        coords = np.array(
            [
                [
                    self.model.getSolVal(sol, self.x_vars[i]),
                    self.model.getSolVal(sol, self.y_vars[i]),
                    self.model.getSolVal(sol, self.z_vars[i]),
                ]
                for i in range(n)
            ],
            dtype=float,
        )
        ok, metrics, _ = verify_layout(self.comps, assign, coords)
        if ok:
            self.records.append(
                IncumbentRecord(
                    time_s=t_now,
                    F=metrics["F"],
                    assign=assign,
                    coords=coords,
                    com=(metrics["xc"], metrics["yc"], metrics["zc"]),
                )
            )


def solve_baseline_minlp(
    comps: Sequence[Component],
    time_limit: float = 180.0,
    seed: int = 0,
    linearized_bounds: bool = False,
    verbose: bool = False,
) -> MINLPResult:
    """
    Build and solve the coupled SCALO model Eq. (13) with SCIP.

    Parameters
    ----------
    comps : sequence of Component
    time_limit : float, seconds
    seed : int, SCIP randomization seed shift (for independent runs)
    linearized_bounds : bool
        False (default): exact paper MINLP with 6*Nc quadratic constraints Eq. (3)-(5).
        True: analytical exact-linearization check (precomputed constant bounds x^{min}_{ip}).
    """
    t0 = time.perf_counter()
    n = len(comps)
    m = scip.Model("SCALO_MINLP" if not linearized_bounds else "SCALO_MILP_Linearized")
    if not verbose:
        m.hideOutput()
    m.setParam("limits/time", float(time_limit))
    if seed != 0:
        m.setParam("randomization/randomseedshift", int(seed))
        m.setParam("randomization/permutationseed", int(seed))
        m.setParam("randomization/lpseed", int(seed))

    x = [m.addVar(f"x_{i}", lb=0.0, ub=SAT_L) for i in range(n)]
    y = [m.addVar(f"y_{i}", lb=0.0, ub=SAT_W) for i in range(n)]
    z = [m.addVar(f"z_{i}", lb=0.0, ub=SAT_H) for i in range(n)]
    alpha = [[m.addVar(f"alpha_{i}_{p+1}", vtype="B") for p in range(6)] for i in range(n)]

    n_lin = 0
    n_nonlin = 0

    # Eq. (6): assignment uniqueness
    for i in range(n):
        m.addCons(scip.quicksum(alpha[i][p] for p in range(6)) == 1, name=f"uniq_{i}")
        n_lin += 1

    # Eq. (4): dimensions as linear expressions of alpha
    a_expr, b_expr, c_expr = [], [], []
    for i, comp in enumerate(comps):
        al = alpha[i]
        a_expr.append((al[0] + al[1]) * comp.l + (al[2] + al[3]) * comp.w + (al[4] + al[5]) * comp.h)
        b_expr.append((al[0] + al[1]) * comp.w + (al[2] + al[3]) * comp.h + (al[4] + al[5]) * comp.l)
        c_expr.append((al[0] + al[1]) * comp.h + (al[2] + al[3]) * comp.l + (al[4] + al[5]) * comp.w)

    # Eq. (3) & (5): position bounds (quadratic in baseline MINLP, linear if linearized_bounds=True)
    for i, comp in enumerate(comps):
        al = alpha[i]
        if not linearized_bounds:
            ai, bi, ci = a_expr[i], b_expr[i], c_expr[i]
            xmin_i = (al[0] + al[1] + al[2] + al[3]) * (D_SAFE + 0.5 * ai) + al[4] * (0.5 * ai) + al[5] * (SAT_L - 0.5 * ai)
            xmax_i = (al[0] + al[1] + al[2] + al[3]) * (SAT_L - D_SAFE - 0.5 * ai) + al[4] * (0.5 * ai) + al[5] * (SAT_L - 0.5 * ai)
            ymin_i = (al[0] + al[1] + al[4] + al[5]) * (D_SAFE + 0.5 * bi) + al[2] * (0.5 * bi) + al[3] * (SAT_W - 0.5 * bi)
            ymax_i = (al[0] + al[1] + al[4] + al[5]) * (SAT_W - D_SAFE - 0.5 * bi) + al[2] * (0.5 * bi) + al[3] * (SAT_W - 0.5 * bi)
            zmin_i = (al[2] + al[3] + al[4] + al[5]) * (D_SAFE + 0.5 * ci) + al[0] * (0.5 * ci) + al[1] * (SAT_H - 0.5 * ci)
            zmax_i = (al[2] + al[3] + al[4] + al[5]) * (SAT_H - D_SAFE - 0.5 * ci) + al[0] * (0.5 * ci) + al[1] * (SAT_H - 0.5 * ci)
            m.addCons(xmin_i <= x[i], name=f"xmin_{i}")
            m.addCons(x[i] <= xmax_i, name=f"xmax_{i}")
            m.addCons(ymin_i <= y[i], name=f"ymin_{i}")
            m.addCons(y[i] <= ymax_i, name=f"ymax_{i}")
            m.addCons(zmin_i <= z[i], name=f"zmin_{i}")
            m.addCons(z[i] <= zmax_i, name=f"zmax_{i}")
            n_nonlin += 6
        else:
            face_bnds = [get_bounds_for_face(comp, p + 1) for p in range(6)]
            m.addCons(scip.quicksum(al[p] * face_bnds[p][0] for p in range(6)) <= x[i], name=f"xmin_{i}")
            m.addCons(x[i] <= scip.quicksum(al[p] * face_bnds[p][1] for p in range(6)), name=f"xmax_{i}")
            m.addCons(scip.quicksum(al[p] * face_bnds[p][2] for p in range(6)) <= y[i], name=f"ymin_{i}")
            m.addCons(y[i] <= scip.quicksum(al[p] * face_bnds[p][3] for p in range(6)), name=f"ymax_{i}")
            m.addCons(scip.quicksum(al[p] * face_bnds[p][4] for p in range(6)) <= z[i], name=f"zmin_{i}")
            m.addCons(z[i] <= scip.quicksum(al[p] * face_bnds[p][5] for p in range(6)), name=f"zmax_{i}")
            n_lin += 6

    # Eq. (9): centroid static stability
    M = sum(c.m for c in comps)
    m.addCons(scip.quicksum(comps[i].m * x[i] for i in range(n)) <= M * (XE + DX_MAX), name="com_x_hi")
    m.addCons(scip.quicksum(comps[i].m * x[i] for i in range(n)) >= M * (XE - DX_MAX), name="com_x_lo")
    m.addCons(scip.quicksum(comps[i].m * y[i] for i in range(n)) <= M * (YE + DY_MAX), name="com_y_hi")
    m.addCons(scip.quicksum(comps[i].m * y[i] for i in range(n)) >= M * (YE - DY_MAX), name="com_y_lo")
    m.addCons(scip.quicksum(comps[i].m * z[i] for i in range(n)) <= M * (ZE + DZ_MAX), name="com_z_hi")
    m.addCons(scip.quicksum(comps[i].m * z[i] for i in range(n)) >= M * (ZE - DZ_MAX), name="com_z_lo")
    n_lin += 6

    # Eq. (12): 3D non-overlap with safety distance D_CC
    n_pair_bin = 0
    for i in range(n):
        for j in range(i + 1, n):
            f = [m.addVar(f"f_{i}_{j}_{k}", vtype="B") for k in range(6)]
            n_pair_bin += 6
            m.addCons(scip.quicksum(f) >= 1, name=f"sep_{i}_{j}")
            m.addCons(x[i] - x[j] >= 0.5 * (a_expr[i] + a_expr[j]) + D_CC - BIG_Q * (1 - f[0]))
            m.addCons(x[j] - x[i] >= 0.5 * (a_expr[i] + a_expr[j]) + D_CC - BIG_Q * (1 - f[1]))
            m.addCons(y[i] - y[j] >= 0.5 * (b_expr[i] + b_expr[j]) + D_CC - BIG_Q * (1 - f[2]))
            m.addCons(y[j] - y[i] >= 0.5 * (b_expr[i] + b_expr[j]) + D_CC - BIG_Q * (1 - f[3]))
            m.addCons(z[i] - z[j] >= 0.5 * (c_expr[i] + c_expr[j]) + D_CC - BIG_Q * (1 - f[4]))
            m.addCons(z[j] - z[i] >= 0.5 * (c_expr[i] + c_expr[j]) + D_CC - BIG_Q * (1 - f[5]))
            n_lin += 7

    # Eq. (7): objective
    m.setObjective(
        scip.quicksum(alpha[i][p] * HEAT_GRADES[p] * comps[i].P for i in range(n) for p in range(6)),
        "minimize",
    )

    n_cont = 3 * n
    n_bin = 6 * n + n_pair_bin
    n_vars = m.getNVars()
    n_conss = m.getNConss()

    logger = _IncumbentLogger(comps, x, y, z, alpha, t0)
    m.includeEventhdlr(logger, "IncumbentLogger", "Log time-stamped best feasible solutions")

    m.optimize()
    dt = time.perf_counter() - t0
    dual_bound = float(m.getDualbound())

    if m.getNSols() > 0:
        sol = m.getBestSol()
        assign = [
            max(range(6), key=lambda p: m.getSolVal(sol, alpha[i][p])) + 1
            for i in range(n)
        ]
        coords = np.array(
            [[m.getSolVal(sol, x[i]), m.getSolVal(sol, y[i]), m.getSolVal(sol, z[i])] for i in range(n)],
            dtype=float,
        )
        ok, metrics, msg = verify_layout(comps, assign, coords)
        if not ok:
            raise RuntimeError(f"SCIP solution failed independent verification: {msg}")
        return MINLPResult(
            feasible=True,
            F_best=metrics["F"],
            dual_bound=dual_bound,
            assign=assign,
            coords=coords,
            com=(metrics["xc"], metrics["yc"], metrics["zc"]),
            solve_time=dt,
            status=m.getStatus(),
            n_vars=n_vars,
            n_cont_vars=n_cont,
            n_bin_vars=n_bin,
            n_conss=n_conss,
            n_lin_conss=n_lin,
            n_nonlin_conss=n_nonlin,
            history=logger.records,
        )

    return MINLPResult(
        feasible=False,
        F_best=None,
        dual_bound=dual_bound,
        assign=None,
        coords=None,
        com=None,
        solve_time=dt,
        status=m.getStatus(),
        n_vars=n_vars,
        n_cont_vars=n_cont,
        n_bin_vars=n_bin,
        n_conss=n_conss,
        n_lin_conss=n_lin,
        n_nonlin_conss=n_nonlin,
        history=logger.records,
    )
