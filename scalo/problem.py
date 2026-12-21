"""
SCALO (Satellite Component Assignment and Layout Optimization) problem definitions,
benchmark datasets, exact geometry / constraint verification, and paper reference data.

Paper:
  夏宇峰, 陈献琪, 姚雯, 张中能, 周炜恩.
  "结合离散差分进化的卫星三维组件分配与布局优化方法" (DEMILP),
  宇航学报 (Journal of Astronautics), Vol. 46, No. 7, July 2025, pp. 1274-1284.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np

# ---------------------------------------------------------------------------
# Satellite & Problem Constants (Section 3.1)
# ---------------------------------------------------------------------------
SAT_L: float = 600.0
SAT_W: float = 600.0
SAT_H: float = 600.0
D_SAFE: float = 20.0   # Safety clearance to mounting surface boundary (mm)
D_CC: float = 25.0     # Safety clearance between any two components (mm)

XE: float = 300.0      # Expected system centroid X (mm)
YE: float = 300.0      # Expected system centroid Y (mm)
ZE: float = 300.0      # Expected system centroid Z (mm)
DX_MAX: float = 10.0   # Max allowable centroid deviation X (mm)
DY_MAX: float = 10.0   # Max allowable centroid deviation Y (mm)
DZ_MAX: float = 10.0   # Max allowable centroid deviation Z (mm)

# Heat dissipation grades H_p for mounting surfaces 1..6 (Fig. 1 & Section 3.1):
# 1: Bottom (O'x'y', z'-), 2: Top (O'x'y', z'+),
# 3: Front  (O'x'z', y'-), 4: Back (O'x'z', y'+),
# 5: Left   (O'y'z', x'-), 6: Right (O'y'z', x'+).
HEAT_GRADES: Tuple[int, ...] = (1, 2, 3, 1, 2, 2)
NUM_SURFACES: int = 6
BIG_Q: float = 2000.0


@dataclass(frozen=True)
class Component:
    cid: int     # 1-based component ID
    l: float     # mm
    w: float     # mm
    h: float     # mm
    m: float     # mass (kg)
    P: float     # thermal power (W)


# Base 10 unique components from Table 1 (IDs 1..10)
_BASE_10: Tuple[Tuple[float, float, float, float, float], ...] = (
    (250.0, 200.0, 150.0,  8.0, 10.5),  # 1
    (187.6, 123.9,   1.5,  3.0, 25.0),  # 2
    (250.0, 150.0,  50.0,  4.5, 25.0),  # 3
    (200.0, 100.0, 150.0,  3.5, 10.5),  # 4
    (200.0, 150.0,  30.0, 14.0, 28.0),  # 5
    (175.0, 125.0,  30.0,  3.0, 25.0),  # 6
    (300.0, 200.0, 150.0,  7.0, 10.0),  # 7
    (240.0, 180.0, 180.0,  9.0, 30.0),  # 8
    (150.0, 120.0,  40.0,  1.5,  5.0),  # 9
    (120.0, 120.0,  75.0,  2.0, 30.0),  # 10
)

# Table 1: Case 1 (15 components) = base 1..10 + copies of {1, 3, 5, 7, 8}
CASE1_COMPONENTS: Tuple[Component, ...] = tuple(
    Component(cid=idx + 1, l=r[0], w=r[1], h=r[2], m=r[3], P=r[4])
    for idx, r in enumerate(
        list(_BASE_10) + [_BASE_10[0], _BASE_10[2], _BASE_10[4], _BASE_10[6], _BASE_10[7]]
    )
)

# Case 2 (20 components):
# Verified by triple independent proof against Table 7, Fig. 6, and Fig. 7:
#   (1) All three reported objective values in Table 7 (502, 477.5, 610) match
#       2 x (1..10) identically (whereas literal Table 2 gives 506, 483.5, 619.5).
#   (2) Component dimensions of IDs 12, 13, 14, 15 in Fig. 6 & Fig. 7 match
#       copies of IDs 2, 3, 4, 5 respectively (not IDs 3, 5, 7, 8).
#   (3) Table 7 DEMILP Scenario A and B assignments are MILP-feasible under
#       2 x (1..10) and strictly MILP-infeasible under literal Table 2.
CASE2_COMPONENTS: Tuple[Component, ...] = tuple(
    Component(cid=idx + 1, l=r[0], w=r[1], h=r[2], m=r[3], P=r[4])
    for idx, r in enumerate(list(_BASE_10) + list(_BASE_10))
)

# Literal wording of Table 2 (1..15 from Table 1 + 16..20 = copies of 6..10),
# retained solely for discrepancy verification.
CASE2_COMPONENTS_LITERAL_TABLE2: Tuple[Component, ...] = tuple(
    Component(cid=idx + 1, l=c.l, w=c.w, h=c.h, m=c.m, P=c.P)
    for idx, c in enumerate(list(CASE1_COMPONENTS) + [
        Component(cid=16 + k, l=r[0], w=r[1], h=r[2], m=r[3], P=r[4])
        for k, r in enumerate(_BASE_10[5:10])
    ])
)


# ---------------------------------------------------------------------------
# Paper Reference Benchmark Tables (Tables 3, 4, 5, 6, 7)
# ---------------------------------------------------------------------------
SCENARIO_PARAMS: Dict[str, Dict[str, float]] = {
    "A": {"NP": 30, "G_max": 30, "MR": 0.8, "CR": 0.75},
    "B": {"NP": 40, "G_max": 40, "MR": 0.8, "CR": 0.75},
}

PAPER_TABLE4 = {
    "DEMILP": {"cont": 48, "disc": 645, "lin": 831, "nonlin": 0},
    "MINLP":  {"cont": 45, "disc": 720, "lin": 762, "nonlin": 90},
}

PAPER_TABLE6 = {
    "DEMILP": {"cont": 63, "disc": 1160, "lin": 1456, "nonlin": 0},
    "MINLP":  {"cont": 60, "disc": 1260, "lin": 1362, "nonlin": 120},
}

PAPER_TABLE5 = {
    "DEMILP_A": {
        "success_rate": 100.0, "F_min": 361.0, "time_s": 100.0,
        "assign": [4, 1, 1, 4, 5, 4, 1, 4, 3, 4, 2, 4, 1, 2, 4],
        "com": (290.0, 310.0, 290.0),
    },
    "MINLP_A": {
        "success_rate": 100.0, "F_min": 381.0, "time_s": 100.0,
        "assign": [2, 4, 4, 4, 4, 4, 3, 1, 1, 1, 1, 4, 2, 3, 1],
        "com": (304.4, 310.0, 293.2),
    },
    "DEMILP_B": {
        "success_rate": 100.0, "F_min": 354.5, "time_s": 180.0,
        "assign": [3, 4, 1, 2, 1, 4, 4, 1, 1, 1, 6, 1, 4, 5, 4],
        "com": (299.0, 310.0, 290.0),
    },
    "MINLP_B": {
        "success_rate": 100.0, "F_min": 376.0, "time_s": 180.0,
        "assign": [6, 4, 1, 1, 2, 4, 3, 1, 5, 4, 1, 4, 4, 2, 1],
        "com": (309.9, 309.4, 290.1),
    },
}

PAPER_TABLE7 = {
    "DEMILP_A": {
        "success_rate": 100.0, "F_min": 502.0, "time_s": 221.0,
        "assign": [4, 1, 1, 4, 2, 1, 2, 1, 3, 4, 5, 2, 1, 2, 1, 4, 5, 4, 4, 4],
        "com": (290.0, 304.0, 290.0),
    },
    "MINLP_A": {
        "success_rate": 0.0, "F_min": None, "time_s": 221.0,
        "assign": None, "com": None,
    },
    "DEMILP_B": {
        "success_rate": 100.0, "F_min": 477.5, "time_s": 398.0,
        "assign": [5, 4, 4, 1, 1, 1, 2, 1, 6, 1, 5, 4, 1, 5, 2, 4, 4, 4, 5, 4],
        "com": (290.0, 310.0, 290.0),
    },
    "MINLP_B": {
        "success_rate": 0.0, "F_min": None, "time_s": 398.0,
        "assign": None, "com": None,
    },
    "MINLP_680": {
        "success_rate": 100.0, "F_min": 610.0, "time_s": 680.0,
        "assign": [3, 4, 6, 1, 5, 6, 4, 6, 6, 1, 1, 1, 5, 4, 6, 1, 3, 1, 6, 1],
        "com": (309.8, 309.6, 290.2),
    },
}


# ---------------------------------------------------------------------------
# Core Geometry & Verification Utilities
# ---------------------------------------------------------------------------
def get_dims_for_face(comp: Component, face: int) -> Tuple[float, float, float]:
    """Return axis-aligned dimensions (a_i, b_i, c_i) per Eq. (1)."""
    if face in (1, 2):
        return (comp.l, comp.w, comp.h)
    if face in (3, 4):
        return (comp.w, comp.h, comp.l)
    if face in (5, 6):
        return (comp.h, comp.l, comp.w)
    raise ValueError(f"Invalid mounting surface index: {face} (must be in 1..6)")


def get_bounds_for_face(
    comp: Component,
    face: int,
    d_safe: float = D_SAFE,
) -> Tuple[float, float, float, float, float, float]:
    """Return (xmin, xmax, ymin, ymax, zmin, zmax) per Eq. (3) & Fig. 1."""
    a, b, c = get_dims_for_face(comp, face)
    if face == 1:
        return (d_safe + a / 2.0, SAT_L - d_safe - a / 2.0,
                d_safe + b / 2.0, SAT_W - d_safe - b / 2.0,
                c / 2.0, c / 2.0)
    if face == 2:
        return (d_safe + a / 2.0, SAT_L - d_safe - a / 2.0,
                d_safe + b / 2.0, SAT_W - d_safe - b / 2.0,
                SAT_H - c / 2.0, SAT_H - c / 2.0)
    if face == 3:
        return (d_safe + a / 2.0, SAT_L - d_safe - a / 2.0,
                b / 2.0, b / 2.0,
                d_safe + c / 2.0, SAT_H - d_safe - c / 2.0)
    if face == 4:
        return (d_safe + a / 2.0, SAT_L - d_safe - a / 2.0,
                SAT_W - b / 2.0, SAT_W - b / 2.0,
                d_safe + c / 2.0, SAT_H - d_safe - c / 2.0)
    if face == 5:
        return (a / 2.0, a / 2.0,
                d_safe + b / 2.0, SAT_W - d_safe - b / 2.0,
                d_safe + c / 2.0, SAT_H - d_safe - c / 2.0)
    if face == 6:
        return (SAT_L - a / 2.0, SAT_L - a / 2.0,
                d_safe + b / 2.0, SAT_W - d_safe - b / 2.0,
                d_safe + c / 2.0, SAT_H - d_safe - c / 2.0)
    raise ValueError(f"Invalid mounting surface index: {face}")


def compute_heat_objective(comps: Sequence[Component], assign: Sequence[int]) -> float:
    """Compute heat dissipation objective F = sum_i H_{eta_i} * P_i (Eq. 7)."""
    return float(sum(HEAT_GRADES[int(p) - 1] * c.P for c, p in zip(comps, assign)))


def compute_centroid(comps: Sequence[Component], coords: np.ndarray) -> Tuple[float, float, float]:
    """Compute system center of mass (xc, yc, zc)."""
    masses = np.array([c.m for c in comps], dtype=float)
    M = float(masses.sum())
    com = (masses[:, None] * coords).sum(axis=0) / M
    return (float(com[0]), float(com[1]), float(com[2]))


def verify_layout(
    comps: Sequence[Component],
    assign: Sequence[int],
    coords: np.ndarray,
    d_safe: float = D_SAFE,
    d_cc: float = D_CC,
    tol: float = 1e-4,
) -> Tuple[bool, Dict[str, float], str]:
    """
    Independently verify EVERY constraint of the SCALO model:
      1. Valid surface indices in {1..6}.
      2. Position bounds Eq. (3)/(5)/(20) with boundary clearance d_safe = 20 mm.
      3. Static stability / centroid deviation Eq. (8)-(9) within ±10 mm of (300,300,300).
      4. 3D geometric non-overlap Eq. (11)-(12) with inter-component clearance d_cc = 25 mm.
    Returns (is_feasible, metrics_dict, message).
    """
    n = len(comps)
    coords = np.asarray(coords, dtype=float)
    if coords.shape != (n, 3):
        return False, {}, f"Invalid coords shape: {coords.shape}"

    dims = []
    max_bound_viol = 0.0
    for i, (comp, face) in enumerate(zip(comps, assign)):
        if int(face) not in (1, 2, 3, 4, 5, 6):
            return False, {}, f"Invalid face {face} for comp {comp.cid}"
        d = get_dims_for_face(comp, int(face))
        dims.append(d)
        xlo, xhi, ylo, yhi, zlo, zhi = get_bounds_for_face(comp, int(face), d_safe=d_safe)
        x, y, z = coords[i]
        viol = max(
            xlo - x, x - xhi,
            ylo - y, y - yhi,
            zlo - z, z - zhi,
            0.0,
        )
        max_bound_viol = max(max_bound_viol, viol)

    xc, yc, zc = compute_centroid(comps, coords)
    dx, dy, dz = abs(xc - XE), abs(yc - YE), abs(zc - ZE)
    max_com_viol = max(dx - DX_MAX, dy - DY_MAX, dz - DZ_MAX, 0.0)

    min_pair_gap = float("inf")
    worst_pair = (-1, -1)
    for i in range(n):
        ai, bi, ci = dims[i]
        for j in range(i + 1, n):
            aj, bj, cj = dims[j]
            phi = max(
                abs(coords[i, 0] - coords[j, 0]) - 0.5 * (ai + aj),
                abs(coords[i, 1] - coords[j, 1]) - 0.5 * (bi + bj),
                abs(coords[i, 2] - coords[j, 2]) - 0.5 * (ci + cj),
            )
            if phi < min_pair_gap:
                min_pair_gap = phi
                worst_pair = (comps[i].cid, comps[j].cid)

    max_overlap_viol = max(d_cc - min_pair_gap, 0.0)
    metrics = {
        "F": compute_heat_objective(comps, assign),
        "xc": xc, "yc": yc, "zc": zc,
        "dx": dx, "dy": dy, "dz": dz,
        "sum_dev": dx + dy + dz,
        "min_pair_gap_mm": min_pair_gap,
        "max_bound_viol_mm": max_bound_viol,
        "max_com_viol_mm": max_com_viol,
        "max_overlap_viol_mm": max_overlap_viol,
    }

    if max_bound_viol > tol:
        return False, metrics, f"Bound violation: {max_bound_viol:.6f} mm"
    if max_com_viol > tol:
        return False, metrics, f"Centroid violation: {max_com_viol:.6f} mm"
    if max_overlap_viol > tol:
        return False, metrics, (
            f"Non-overlap violation on pair {worst_pair}: "
            f"gap={min_pair_gap:.6f} mm < {d_cc} mm"
        )
    return True, metrics, "OK"


def get_analytical_model_counts(n: int) -> Dict[str, Dict[str, int]]:
    """
    Analytical variable & constraint counts for raw DEMILP inner MILP (Eq. 21)
    and baseline MINLP (Eq. 13), matching Tables 4 and 6.
    """
    pairs = n * (n - 1) // 2
    return {
        "DEMILP": {
            "cont": 3 * n + 3,                 # x_i, y_i, z_i + dxe, dye, dze
            "disc": 6 * pairs + n,             # f^k_ij + fixed alpha_{i, p_hat}
            "lin": 7 * pairs + 6 * n + 6,      # Eq.(12) + Eq.(20) + Eq.(9)
            "nonlin": 0,
        },
        "MINLP": {
            "cont": 3 * n,                     # x_i, y_i, z_i
            "disc": 6 * pairs + 6 * n,         # f^k_ij + alpha_{i,p}
            "lin": 7 * pairs + n + 6,          # Eq.(12) + Eq.(6) + Eq.(9)
            "nonlin": 6 * n,                   # Eq.(5) quadratic bounds
        },
    }
