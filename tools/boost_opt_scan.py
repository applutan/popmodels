#!/usr/bin/env python3
"""
Exact continuum (and stochastic verification) scan testing whether ANY
zero-sum cohort resource boost on PopulaModelNice (typical_comp) can
achieve a steady-state population P* strictly GREATER than the unboosted
baseline (lambda = 0).

Tests:
  1. Single-age deterministic cohort boost for every starting age a0 in [0..74]
     and small-to-moderate lambda in {0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0}
     (with gamma=5, kappa=1, and also gamma=1, kappa=1).
  2. Uniform random boost across [5, 74] (exact expected-hazard mean field)
     for small lambda.
  3. Exact Fisher-value diagnostic explaining why (or where) dP*/d(lambda) > 0.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pop_sim import ModelParams, phi_func, prod_weights, r_func, s_func  # noqa: E402
from pop_video import preset_params  # noqa: E402


def run_continuum_boost(
    p: ModelParams,
    boost_weights: np.ndarray,
    ticks: int = 1200,
) -> Tuple[float, float, float, float]:
    """
    Run exact continuum map with fixed per-age allocation weights u(a) = boost_weights[a]
    (u(a) = 1 for unboosted, 1 + lambda * m(a) for boosted) until steady state.
    Returns (P_final, R_final, T_final, theta_final).
    """
    M = p.M
    w_vec = np.array(prod_weights(p), dtype=float)
    a_idx = np.arange(M, dtype=float)
    dH = ((a_idx + 1.0) / p.weibull_eta) ** p.weibull_kappa - (a_idx / p.weibull_eta) ** p.weibull_kappa
    q_age = np.exp(-np.maximum(0.0, dH))
    sk = p.rho_surv ** p.h_R_hill

    # Start near baseline equilibrium for fast convergence
    ages = np.full(M + 1, 7700.0 / (M + 1), dtype=float)
    R = 1680.0
    T = 0.0

    for _ in range(ticks):
        P_size = float(np.sum(ages))
        denom_pre = float(np.dot(boost_weights, ages)) + p.n0
        rho_pre = (boost_weights[:M] * R) / denom_pre
        rk = np.power(np.maximum(0.0, rho_pre), p.h_R_hill)
        q_res = 1.0 - p.h_R_max * (sk / (sk + rk))
        h_tox = 0.0 if T <= 0.0 else (1.0 if T >= p.T1 else (T / p.T1) ** p.h_gamma)
        q_vec = (1.0 - h_tox) * q_res * q_age

        surv = q_vec * ages[:M]
        n_t = float(np.sum(surv))
        Y_t = float(np.dot(w_vec, surv))
        F_size = float(np.sum(surv[p.mu1 : p.mu2 + 1]))
        rho_t = R / (n_t + p.n0)
        births = phi_func(rho_t, p) * (F_size / p.sigma)

        ages[0] = births
        ages[1:] = surv
        R = max(p.R0, R - p.delta_R * (R - p.R0) + r_func(Y_t, p) - p.consume_c * n_t)
        T = max(0.0, T + p.delta_T * (p.T1 - T) - s_func(n_t, p))

    P_fin = float(np.sum(ages))
    theta_fin = float(np.dot(w_vec, ages[:M])) / max(1e-12, float(np.sum(ages[:M])))
    return P_fin, R, T, theta_fin


def run_continuum_uniform_random_meanfield(
    p: ModelParams,
    lam: float,
    amin: int = 5,
    amax: int = 74,
    dur: int = 5,
    cadence: int = 1,
    ticks: int = 1200,
) -> Tuple[float, float]:
    """
    Mean-field continuum limit of uniform random boosting on [amin, amax]:
    each eligible age a in [amin, amax + dur - 1] is boosted with probability p_a
    (average number of active tokens on age a = sum over k=0..dur-1 of 1/(span*cadence)).
    Evaluates the exact expected survival E[q(a)] over boosted vs unboosted states!
    """
    M = p.M
    w_vec = np.array(prod_weights(p), dtype=float)
    a_idx = np.arange(M, dtype=float)
    dH = ((a_idx + 1.0) / p.weibull_eta) ** p.weibull_kappa - (a_idx / p.weibull_eta) ** p.weibull_kappa
    q_age = np.exp(-np.maximum(0.0, dH))
    sk = p.rho_surv ** p.h_R_hill

    span = amax - amin + 1
    p_boost = np.zeros(M + 1, dtype=float)
    for a in range(M):
        hits = sum(1 for k in range(dur) if amin <= a - k <= amax)
        p_boost[a] = min(1.0, hits / float(span * cadence))

    ages = np.full(M + 1, 7700.0 / (M + 1), dtype=float)
    R = 1680.0
    T = 0.0

    for _ in range(ticks):
        P_size = float(np.sum(ages))
        exp_b = float(np.dot(p_boost, ages))
        denom_pre = P_size + lam * exp_b + p.n0
        rho_un = R / denom_pre
        rho_bo = ((1.0 + lam) * R) / denom_pre
        q_un = 1.0 - p.h_R_max * (sk / (sk + rho_un ** p.h_R_hill))
        q_bo = 1.0 - p.h_R_max * (sk / (sk + rho_bo ** p.h_R_hill))
        q_res = (1.0 - p_boost[:M]) * q_un + p_boost[:M] * q_bo
        h_tox = 0.0 if T <= 0.0 else (1.0 if T >= p.T1 else (T / p.T1) ** p.h_gamma)
        q_vec = (1.0 - h_tox) * q_res * q_age

        surv = q_vec * ages[:M]
        n_t = float(np.sum(surv))
        Y_t = float(np.dot(w_vec, surv))
        F_size = float(np.sum(surv[p.mu1 : p.mu2 + 1]))
        rho_t = R / (n_t + p.n0)
        births = phi_func(rho_t, p) * (F_size / p.sigma)

        ages[0] = births
        ages[1:] = surv
        R = max(p.R0, R - p.delta_R * (R - p.R0) + r_func(Y_t, p) - p.consume_c * n_t)
        T = max(0.0, T + p.delta_T * (p.T1 - T) - s_func(n_t, p))

    return float(np.sum(ages)), R


def main() -> int:
    ap = argparse.ArgumentParser(description="Search for any zero-sum cohort boost on typical_comp or a threshold-concave baseline that beats baseline P*.")
    ap.add_argument("--dur", type=int, default=5, help="Boost duration gamma (default: 5)")
    ap.add_argument("--baseline", choices=["nice", "threshold"], default="nice", help="Baseline regime: nice (convex) or threshold (concave subsistence)")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    p = preset_params("typical_comp")
    if args.baseline == "threshold":
        # Stable, thriving population (T*=0) whose equilibrium rho* sits just below
        # a sharp subsistence threshold rho_surv (concave flank of h_R(rho)):
        p.h_R_max = 0.045
        p.rho_surv = 0.30
        p.h_R_hill = 6.0
        p.phi_max = 0.45
    M = p.M
    P_base, R_base, T_base, th_base = run_continuum_boost(p, np.ones(M + 1, dtype=float))
    rho_pre_base = R_base / (P_base + p.n0)
    u_infl = ((p.h_R_hill - 1.0) / (p.h_R_hill + 1.0)) ** (1.0 / p.h_R_hill) if p.h_R_hill > 1.0 else 0.0
    print(
        f"Unboosted continuum baseline ({args.baseline}): P* = {P_base:.3f}, R* = {R_base:.3f}, T* = {T_base:.4f}, "
        f"theta* = {th_base:.5f}, rho*/rho_surv = {rho_pre_base/p.rho_surv:.3f} (inflection u_infl = {u_infl:.3f})\n"
    )

    # 1. Check uniform random across [5, 74] for tiny-to-moderate lambda
    print("## 1. Uniform random boost on [5, 74] (dur=5, cadence=1) mean-field continuum")
    rand_rows = []
    for lam in [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
        P_r, R_r = run_continuum_uniform_random_meanfield(p, lam, 5, 74, args.dur, 1)
        diff = P_r - P_base
        rand_rows.append({"lambda": lam, "P_star": P_r, "delta_P": diff, "delta_pct": 100.0 * diff / P_base, "R_star": R_r})
        print(f"  lambda={lam:5.2f}: P*={P_r:8.2f} ({diff:+7.2f}, {100*diff/P_base:+6.3f}%), R*={R_r:7.2f}")

    # 2. Scan EVERY fixed starting age a0 in [0..M-dur] across small-to-moderate lambda
    print(f"\n## 2. Targeted fixed-age cohort boost [a0 .. a0+{args.dur-1}] (exact continuum)")
    best_overall = (-1e9, -1, 0.0, 0.0, 0.0)
    age_scan: Dict[str, List[Dict[str, float]]] = {}
    for lam in [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]:
        winners = []
        best_for_lam = (-1e9, -1, 0.0)
        worst_for_lam = (1e9, -1, 0.0)
        rows = []
        for a0 in range(0, M - args.dur + 1):
            u = np.ones(M + 1, dtype=float)
            u[a0 : a0 + args.dur] = 1.0 + lam
            P_a, R_a, _, th_a = run_continuum_boost(p, u)
            diff = P_a - P_base
            rows.append({"a0": a0, "P_star": P_a, "delta_P": diff, "R_star": R_a, "theta_star": th_a})
            if diff > 0.0:
                winners.append((a0, diff))
            if diff > best_for_lam[0]:
                best_for_lam = (diff, a0, P_a)
            if diff < worst_for_lam[0]:
                worst_for_lam = (diff, a0, P_a)
            if diff > best_overall[0]:
                best_overall = (diff, a0, lam, P_a, R_a)
        age_scan[str(lam)] = rows
        w_range = f"[{winners[0][0]}..{winners[-1][0]}] ({len(winners)} ages)" if winners else "NONE"
        print(
            f"  lambda={lam:4.2f}: best a0={best_for_lam[1]:2d} ({best_for_lam[0]:+7.2f}, {100*best_for_lam[0]/P_base:+6.3f}%) | "
            f"worst a0={worst_for_lam[1]:2d} ({worst_for_lam[0]:+7.2f}) | beating base: {w_range}"
        )

    print(
        f"\nBest overall across entire (a0, lambda) scan: a0={best_overall[1]} (cohort [{best_overall[1]}..{best_overall[1]+args.dur-1}]), "
        f"lambda={best_overall[2]}, P*={best_overall[3]:.2f} ({best_overall[0]:+.2f}, {100*best_overall[0]/P_base:+.3f}%), R*={best_overall[4]:.2f}"
    )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("w", encoding="utf-8") as fh:
            json.dump({"baseline": {"P_star": P_base, "R_star": R_base, "theta_star": th_base}, "uniform_random": rand_rows, "best_overall": best_overall}, fh, indent=2)
        # Export PGFPlots .dat curves for uniform random vs lambda and optimal-age curve at best lambda
        tag = args.baseline
        with (args.out_json.parent / f"opt_{tag}_rand.dat").open("w", encoding="utf-8") as dfh:
            dfh.write("lam delta_pct P_star R_star\n")
            dfh.write(f"0 0 {P_base:.4f} {R_base:.4f}\n")
            for r in rand_rows:
                dfh.write(f"{r['lambda']:.4g} {r['delta_pct']:.4f} {r['P_star']:.4f} {r['R_star']:.4f}\n")
        best_lam_key = str(best_overall[2])
        with (args.out_json.parent / f"opt_{tag}_by_age.dat").open("w", encoding="utf-8") as afh:
            afh.write("a0 delta_pct P_star\n")
            for r in age_scan[best_lam_key]:
                afh.write(f"{r['a0']} {100.0 * r['delta_P'] / P_base:.4f} {r['P_star']:.4f}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
