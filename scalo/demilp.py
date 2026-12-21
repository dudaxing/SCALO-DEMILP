"""
DEMILP (Discrete Differential Evolution + Mixed Integer Linear Programming) solver
implementing Section 2 (Eqs. 14-21 and Fig. 3).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .milp_solver import solve_inner_milp
from .problem import (
    Component,
    NUM_SURFACES,
    compute_heat_objective,
    verify_layout,
)


@dataclass
class DEMILPRunResult:
    seed: int
    feasible: bool
    F_best: Optional[float]
    assign_best: Optional[List[int]]
    coords_best: Optional[np.ndarray]
    com_best: Optional[Tuple[float, float, float]]
    devs_best: Optional[Tuple[float, float, float]]
    runtime_s: float
    milp_calls: int
    cache_hits: int
    pruned_calls: int
    milp_timeouts: int
    gen_best_F: List[Optional[float]] = field(default_factory=list)
    gen_times: List[float] = field(default_factory=list)
    gen_feas_ratio: List[float] = field(default_factory=list)


def _repair_bounds(v: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Ensure mutated integer assignment vector stays in {1, ..., 6}."""
    if mode == "random":
        oob = (v < 1) | (v > NUM_SURFACES)
        if np.any(oob):
            v = v.copy()
            v[oob] = rng.integers(1, NUM_SURFACES + 1, size=int(np.sum(oob)))
        return v
    if mode == "clip":
        return np.clip(v, 1, NUM_SURFACES)
    if mode == "wrap":
        return ((v - 1) % NUM_SURFACES) + 1
    if mode == "reflect":
        v = v.copy()
        for idx in range(len(v)):
            val = int(v[idx])
            while val < 1 or val > NUM_SURFACES:
                if val < 1:
                    val = 2 - val
                elif val > NUM_SURFACES:
                    val = 2 * NUM_SURFACES - val
            v[idx] = val
        return v
    raise ValueError(f"Unknown boundary_mode: {mode}")


def run_demilp(
    comps: Sequence[Component],
    NP: int = 30,
    G_max: int = 30,
    MR: float = 0.8,
    CR: float = 0.75,
    penalty: float = 1e4,
    seed: int = 0,
    boundary_mode: str = "clip",
    inner_mode: str = "feas",
    inner_backend: str = "highs",
    inner_time_limit: float = 5.0,
    polish_time_limit: float = 15.0,
    use_dominance_pruning: bool = True,
) -> DEMILPRunResult:
    """
    Execute one independent run of the DEMILP algorithm (Fig. 3).

    Mathematically exact optimizations enabled by default:
      - Per-run memoization cache for identical assignment vectors.
      - Exact dominance pruning: if F(U) > H(X), then H(U) >= F(U) > H(X) regardless
        of MILP feasibility s in {0,1}, so U is guaranteed rejected by Eq. (18) without
        altering a single bit of the DE search trajectory.
      - Final polish: solves Eq. (21) min(dxe + dye + dze) to optimality on the best
        feasible assignment found so the returned 3D layout has minimum centroid error.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = len(comps)

    # Memoization cache: tuple(assign) -> (feasible: bool, coords_or_None)
    cache: Dict[Tuple[int, ...], Tuple[bool, Optional[np.ndarray]]] = {}
    milp_calls = 0
    cache_hits = 0
    pruned_calls = 0
    milp_timeouts = 0

    def eval_individual(vec: np.ndarray) -> Tuple[float, bool, float]:
        nonlocal milp_calls, cache_hits, milp_timeouts
        key = tuple(int(x) for x in vec)
        F_val = compute_heat_objective(comps, key)
        if key in cache:
            cache_hits += 1
            feas, _ = cache[key]
        else:
            milp_calls += 1
            res = solve_inner_milp(
                comps,
                key,
                mode=inner_mode,
                backend=inner_backend,
                time_limit=inner_time_limit,
                threads=1,
                verify=False,
            )
            if res.timed_out:
                milp_timeouts += 1
            feas = res.feasible
            cache[key] = (feas, res.coords if feas else None)
        H_val = F_val if feas else (F_val + penalty)
        return H_val, feas, F_val

    # Step 2: Initialize population X in [1, 6]^{NP x Nc}
    pop = rng.integers(1, NUM_SURFACES + 1, size=(NP, n), dtype=np.int64)
    H_vals = np.empty(NP, dtype=float)
    feas_flags = np.zeros(NP, dtype=bool)
    F_vals = np.empty(NP, dtype=float)

    for r in range(NP):
        H_vals[r], feas_flags[r], F_vals[r] = eval_individual(pop[r])

    gen_best_F: List[Optional[float]] = []
    gen_times: List[float] = []
    gen_feas_ratio: List[float] = []

    def record_gen():
        if np.any(feas_flags):
            gen_best_F.append(float(np.min(F_vals[feas_flags])))
        else:
            gen_best_F.append(None)
        gen_times.append(time.perf_counter() - t0)
        gen_feas_ratio.append(float(np.mean(feas_flags)))

    record_gen()  # Generation 0 (initial population)

    # Steps 3-6: Evolutionary loop G = 1 .. G_max
    all_indices = np.arange(NP)
    for _gen in range(1, G_max + 1):
        new_pop = pop.copy()
        new_H = H_vals.copy()
        new_feas = feas_flags.copy()
        new_F = F_vals.copy()

        for r in range(NP):
            # Mutation Eq. (16): select r1 != r2 != r3 != r
            candidates = all_indices[all_indices != r]
            r1, r2, r3 = rng.choice(candidates, size=3, replace=False)
            v = np.floor(pop[r1] + MR * (pop[r2] - pop[r3])).astype(np.int64)
            v = _repair_bounds(v, boundary_mode, rng)

            # Crossover Eq. (17)
            d_randint = int(rng.integers(0, n))
            d_rand = rng.random(n)
            cross_mask = (d_rand <= CR)
            cross_mask[d_randint] = True
            u = np.where(cross_mask, v, pop[r])

            # Dominance pruning (mathematically exact: if F(u) > H(x_r), u must lose Eq. 18)
            F_u = compute_heat_objective(comps, u)
            if use_dominance_pruning and F_u > H_vals[r] + 1e-12:
                pruned_calls += 1
                continue

            # Evaluate trial vector u via inner MILP
            H_u, feas_u, F_u = eval_individual(u)

            # Selection Eq. (18)
            if H_u <= H_vals[r] + 1e-12:
                new_pop[r] = u
                new_H[r] = H_u
                new_feas[r] = feas_u
                new_F[r] = F_u

        pop, H_vals, feas_flags, F_vals = new_pop, new_H, new_feas, new_F
        record_gen()

    # Extract best feasible individual and polish layout via exact Eq. (21) min_dev
    if not np.any(feas_flags):
        return DEMILPRunResult(
            seed=seed,
            feasible=False,
            F_best=None,
            assign_best=None,
            coords_best=None,
            com_best=None,
            devs_best=None,
            runtime_s=time.perf_counter() - t0,
            milp_calls=milp_calls,
            cache_hits=cache_hits,
            pruned_calls=pruned_calls,
            milp_timeouts=milp_timeouts,
            gen_best_F=gen_best_F,
            gen_times=gen_times,
            gen_feas_ratio=gen_feas_ratio,
        )

    feas_idxs = np.where(feas_flags)[0]
    best_idx = int(feas_idxs[np.argmin(F_vals[feas_idxs])])
    best_assign = [int(x) for x in pop[best_idx]]
    best_F = float(F_vals[best_idx])

    # Polish best solution with exact Eq. (21) min(dxe + dye + dze)
    polish_res = solve_inner_milp(
        comps,
        best_assign,
        mode="min_dev",
        backend=inner_backend,
        time_limit=polish_time_limit,
        threads=1,
        verify=True,
    )
    if polish_res.feasible and polish_res.coords is not None:
        coords_best = polish_res.coords
        com_best = polish_res.com
        devs_best = polish_res.devs
    else:
        # Fallback to cached feasible coordinates from search and re-verify
        cached_coords = cache[tuple(best_assign)][1]
        if cached_coords is None:
            fallback = solve_inner_milp(
                comps, best_assign, mode="feas", backend=inner_backend, time_limit=polish_time_limit, verify=True
            )
            cached_coords = fallback.coords
        ok, metrics, msg = verify_layout(comps, best_assign, cached_coords)
        if not ok:
            raise RuntimeError(f"Best DEMILP solution failed verification: {msg}")
        coords_best = cached_coords
        com_best = (metrics["xc"], metrics["yc"], metrics["zc"])
        devs_best = (metrics["dx"], metrics["dy"], metrics["dz"])

    runtime_s = time.perf_counter() - t0
    return DEMILPRunResult(
        seed=seed,
        feasible=True,
        F_best=best_F,
        assign_best=best_assign,
        coords_best=coords_best,
        com_best=com_best,
        devs_best=devs_best,
        runtime_s=runtime_s,
        milp_calls=milp_calls,
        cache_hits=cache_hits,
        pruned_calls=pruned_calls,
        milp_timeouts=milp_timeouts,
        gen_best_F=gen_best_F,
        gen_times=gen_times,
        gen_feas_ratio=gen_feas_ratio,
    )
