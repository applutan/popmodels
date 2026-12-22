#!/usr/bin/env python3
"""
Phase-space geometry, exact continuum Jacobian stability analysis,
local log-elasticity across regimes, global Sobol sensitivity analysis,
and 2-D bifurcation slice generator for the PopulaModel system.

Imports core model definitions from tools/pop_sim.py.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

# Ensure sibling pop_sim module is importable regardless of cwd
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pop_sim import (  # noqa: E402
    ModelParams,
    age_survival_prob,
    cumulative_survival,
    find_equilibria,
    h_func,
    phi_func,
    prod_weights,
    r_func,
    s_func,
    steady_theta,
)


def equilibrium_state_vector(eq: Dict[str, float], p: ModelParams) -> np.ndarray:
    """Construct exact continuum fixed-point vector z* = (x_0..x_M, R*, T*)."""
    M = p.M
    ell = cumulative_survival(eq["T_star"], p)
    denom = sum(ell[a + 1] for a in range(M))
    b_star = eq["n_star"] / denom if denom > 0.0 else 0.0
    x_vec = [b_star * ell[a] for a in range(M + 1)]
    return np.array(x_vec + [eq["R_star"], eq["T_star"]], dtype=float)


def fast_find_equilibria(p: ModelParams, n_max: Optional[float] = None, steps: int = 240) -> List[Dict[str, float]]:
    """Fast NumPy-accelerated root finder for R_0(n) = 1 (exact to <1e-10)."""
    if n_max is None:
        n_max = max(20000.0, 12.0 * p.K_R)
    M = p.M
    a_idx = np.arange(M, dtype=float)
    a_pow = np.arange(1, M + 1, dtype=float)
    a_all = np.arange(M + 1, dtype=float)
    w_vec = np.array(prod_weights(p), dtype=float)

    if p.weibull_kappa > 0.0 and p.weibull_eta > 0.0:
        ell_age = np.exp(-((a_all / p.weibull_eta) ** p.weibull_kappa))
    else:
        ell_age = np.ones(M + 1, dtype=float)

    # Precompute clean (T=0) constants once
    ell_clean_1M = ell_age[1:]
    denom_clean = float(np.sum(ell_clean_1M))
    theta_clean = float(np.dot(w_vec, ell_clean_1M)) / denom_clean if denom_clean > 0.0 else 0.0
    fertile_clean = float(np.sum(ell_clean_1M[p.mu1 : p.mu2 + 1]))

    def eval_r0(n: float) -> float:
        if n <= 0.0:
            T_s = p.T1
        else:
            s_val = (p.beta * n) / (1.0 + n / p.K_T)
            T_s = max(0.0, p.T1 - s_val / p.delta_T)
        if T_s <= 0.0:
            theta_s = theta_clean
            fertile_s = fertile_clean
        else:
            h_val = 1.0 if T_s >= p.T1 else (T_s / p.T1) ** p.h_gamma
            q_tox = 1.0 - h_val
            if q_tox <= 0.0:
                return 0.0
            ell_1M = ell_age[1:] * (q_tox ** a_pow)
            denom = float(np.sum(ell_1M))
            if denom <= 0.0:
                return 0.0
            theta_s = float(np.dot(w_vec, ell_1M)) / denom
            fertile_s = float(np.sum(ell_1M[p.mu1 : p.mu2 + 1]))

        Y_s = theta_s * n
        r_val = (p.alpha * Y_s) / (1.0 + Y_s / p.K_R) if Y_s > 0.0 else 0.0
        R_s = max(p.R0, p.R0 + (r_val - p.consume_c * n) / p.delta_R)
        rho_s = R_s / (n + p.n0)
        phi_s = phi_func(rho_s, p)
        return (phi_s / p.sigma) * fertile_s

    # Use denser grid at small n (log-hybrid) plus linear grid to catch tight Allee thresholds cleanly
    grid_lo = np.linspace(0.0, min(n_max, max(800.0, 2.0 * p.K_T)), steps // 2)
    grid_hi = np.linspace(grid_lo[-1], n_max, steps - steps // 2 + 1)[1:]
    grid = np.concatenate([grid_lo, grid_hi])

    roots: List[Dict[str, float]] = []
    prev_n = float(grid[0])
    prev_val = eval_r0(prev_n) - 1.0
    for curr_n_f in grid[1:]:
        curr_n = float(curr_n_f)
        curr_val = eval_r0(curr_n) - 1.0
        if prev_val * curr_val < 0.0 or (curr_val == 0.0 and curr_n > 0.0):
            lo, hi = prev_n, curr_n
            v_lo = prev_val
            for _ in range(48):
                mid = 0.5 * (lo + hi)
                v_mid = eval_r0(mid) - 1.0
                if v_lo * v_mid <= 0.0:
                    hi = mid
                else:
                    lo, v_lo = mid, v_mid
            n_root = 0.5 * (lo + hi)
            slope = eval_r0(n_root + 0.5) - eval_r0(max(0.0, n_root - 0.5))

            s_val = (p.beta * n_root) / (1.0 + n_root / p.K_T) if n_root > 0.0 else 0.0
            T_s = max(0.0, p.T1 - s_val / p.delta_T)
            h_val = 0.0 if T_s <= 0.0 else (1.0 if T_s >= p.T1 else (T_s / p.T1) ** p.h_gamma)
            q_tox = 1.0 - h_val
            ell_full = ell_age * (q_tox ** a_all)
            denom = float(np.sum(ell_full[1:]))
            numer = float(np.sum(ell_full))
            theta_s = float(np.dot(w_vec, ell_full[1:])) / denom if denom > 0.0 else 0.0
            Y_s = theta_s * n_root
            r_val = (p.alpha * Y_s) / (1.0 + Y_s / p.K_R) if Y_s > 0.0 else 0.0
            R_s = max(p.R0, p.R0 + (r_val - p.consume_c * n_root) / p.delta_R)
            rho_s = R_s / (n_root + p.n0)
            P_star = n_root * (numer / denom) if denom > 0.0 else 0.0
            roots.append(
                {
                    "n_star": n_root,
                    "P_star": P_star,
                    "R_star": R_s,
                    "T_star": T_s,
                    "rho_star": rho_s,
                    "theta_star": theta_s,
                    "phi_star": phi_func(rho_s, p),
                    "h_star": h_val,
                    "stability": "attracting" if slope < 0.0 else "repelling (Allee)",
                }
            )
        prev_n, prev_val = curr_n, curr_val

    return roots


def continuum_step(z: np.ndarray, p: ModelParams, w_vec: np.ndarray, q_age: np.ndarray) -> np.ndarray:
    """Single tick of the exact continuum map Phi(x_0..x_M, R, T)."""
    M = p.M
    x = z[: M + 1]
    R = float(z[M + 1])
    T = float(z[M + 2])

    q_tox = 1.0 - h_func(T, p)
    surv = (q_tox * q_age) * x[:M]
    n_t = float(np.sum(surv))
    Y_t = float(np.dot(w_vec, surv))
    F_t = float(np.sum(surv[p.mu1 : p.mu2 + 1]))

    rho_t = R / (n_t + p.n0)
    phi_t = phi_func(rho_t, p)
    births = phi_t * (F_t / p.sigma)

    x_next = np.empty(M + 1, dtype=float)
    x_next[0] = births
    x_next[1:] = surv

    R_next = max(p.R0, R - p.delta_R * (R - p.R0) + r_func(Y_t, p) - p.consume_c * n_t)
    T_next = max(0.0, T + p.delta_T * (p.T1 - T) - s_func(n_t, p))

    out = np.empty(M + 3, dtype=float)
    out[: M + 1] = x_next
    out[M + 1] = R_next
    out[M + 2] = T_next
    return out


def equilibrium_jacobian_eigs(eq: Dict[str, float], p: ModelParams, eps: float = 1e-6) -> Tuple[float, complex]:
    """
    Compute the dominant eigenvalue of the exact continuum Jacobian J at eq.
    Returns (spectral_radius, dominant_eigenvalue).
    """
    z_star = equilibrium_state_vector(eq, p)
    w_vec = np.array(prod_weights(p), dtype=float)
    M = p.M
    if p.weibull_kappa > 0.0 and p.weibull_eta > 0.0:
        a_idx = np.arange(M, dtype=float)
        dH = ((a_idx + 1.0) / p.weibull_eta) ** p.weibull_kappa - (a_idx / p.weibull_eta) ** p.weibull_kappa
        q_age = np.exp(-np.maximum(0.0, dH))
    else:
        q_age = np.ones(M, dtype=float)

    dim = len(z_star)
    f0 = continuum_step(z_star, p, w_vec, q_age)
    J = np.zeros((dim, dim), dtype=float)

    for j in range(dim):
        step = eps * max(1.0, abs(z_star[j]))
        if j == dim - 1 and z_star[j] <= 1e-12:
            zp = z_star.copy()
            zp[j] += step
            J[:, j] = (continuum_step(zp, p, w_vec, q_age) - f0) / step
        elif j == dim - 2 and z_star[j] <= p.R0 + 1e-12:
            zp = z_star.copy()
            zp[j] += step
            J[:, j] = (continuum_step(zp, p, w_vec, q_age) - f0) / step
        else:
            zp = z_star.copy()
            zm = z_star.copy()
            zp[j] += step
            zm[j] -= step
            J[:, j] = (continuum_step(zp, p, w_vec, q_age) - continuum_step(zm, p, w_vec, q_age)) / (2.0 * step)

    eigs = np.linalg.eigvals(J)
    idx = int(np.argmax(np.abs(eigs)))
    dom = complex(eigs[idx])
    return float(abs(dom)), dom


def analyze_point(p: ModelParams, compute_eigs: bool = True) -> Dict[str, object]:
    """Classify a single parameter point by equilibria and Jacobian spectral radius."""
    eqs = fast_find_equilibria(p)
    attracting = [e for e in eqs if e["stability"] == "attracting"]
    repelling = [e for e in eqs if e["stability"] != "attracting"]

    if not attracting:
        return {
            "regime": 0,  # extinct / no attracting non-zero equilibrium
            "regime_name": "extinct",
            "P_star": 0.0,
            "P_min": repelling[0]["P_star"] if repelling else 0.0,
            "R_star": 0.0,
            "T_star": p.T1,
            "theta_star": 0.0,
            "rho_J": 0.0,
            "dom_imag": 0.0,
        }

    eq = attracting[-1]
    P_min = repelling[0]["P_star"] if repelling else 0.0
    rho_J = 0.0
    dom_imag = 0.0
    if compute_eigs:
        rho_J, dom = equilibrium_jacobian_eigs(eq, p)
        dom_imag = abs(dom.imag)

    if compute_eigs and rho_J >= 1.0:
        regime = 3
        name = "oscillatory"
    elif eq["T_star"] > 1e-9:
        regime = 1
        name = "persistent_toxin"
    else:
        regime = 2
        name = "clean_stable"

    return {
        "regime": regime,
        "regime_name": name,
        "P_star": eq["P_star"],
        "P_min": P_min,
        "R_star": eq["R_star"],
        "T_star": eq["T_star"],
        "theta_star": eq["theta_star"],
        "rho_J": rho_J,
        "dom_imag": dom_imag,
    }


def compute_local_elasticities(
    base_p: ModelParams,
    param_names: List[str],
    rel_step: float = 0.01,
) -> Dict[str, object]:
    """Compute dimensionless log-elasticities d(ln Q)/d(ln p) at base_p."""
    base_res = analyze_point(base_p, compute_eigs=True)
    if base_res["regime"] == 0:
        raise ValueError("Base point has no attracting equilibrium for elasticity calculation.")

    P0 = float(base_res["P_star"])
    Pmin0 = float(base_res["P_min"])
    lam0 = float(base_res["rho_J"])

    rows = []
    for name in param_names:
        val = float(getattr(base_p, name))
        if abs(val) < 1e-15:
            rows.append(
                {
                    "param": name,
                    "value": val,
                    "E_Pstar": 0.0,
                    "E_Pmin": 0.0,
                    "E_lambda": 0.0,
                }
            )
            continue

        p_plus = copy.copy(base_p)
        p_minus = copy.copy(base_p)
        setattr(p_plus, name, val * (1.0 + rel_step))
        setattr(p_minus, name, val * (1.0 - rel_step))

        r_plus = analyze_point(p_plus, compute_eigs=True)
        r_minus = analyze_point(p_minus, compute_eigs=True)

        if r_plus["regime"] == 0 or r_minus["regime"] == 0:
            # One-sided fallback near saddle-node boundary
            if r_plus["regime"] != 0:
                e_P = (float(r_plus["P_star"]) - P0) / (P0 * rel_step)
                e_Pm = ((float(r_plus["P_min"]) - Pmin0) / (Pmin0 * rel_step)) if Pmin0 > 0 else 0.0
                e_lam = (float(r_plus["rho_J"]) - lam0) / (lam0 * rel_step)
            elif r_minus["regime"] != 0:
                e_P = (P0 - float(r_minus["P_star"])) / (P0 * rel_step)
                e_Pm = ((Pmin0 - float(r_minus["P_min"])) / (Pmin0 * rel_step)) if Pmin0 > 0 else 0.0
                e_lam = (lam0 - float(r_minus["rho_J"])) / (lam0 * rel_step)
            else:
                e_P, e_Pm, e_lam = float("nan"), float("nan"), float("nan")
        else:
            e_P = (float(r_plus["P_star"]) - float(r_minus["P_star"])) / (2.0 * rel_step * P0)
            e_Pm = (
                (float(r_plus["P_min"]) - float(r_minus["P_min"])) / (2.0 * rel_step * Pmin0)
                if (Pmin0 > 0 and float(r_plus["P_min"]) > 0 and float(r_minus["P_min"]) > 0)
                else 0.0
            )
            e_lam = (float(r_plus["rho_J"]) - float(r_minus["rho_J"])) / (2.0 * rel_step * lam0)

        rows.append(
            {
                "param": name,
                "value": val,
                "E_Pstar": e_P,
                "E_Pmin": e_Pm,
                "E_lambda": e_lam,
            }
        )

    return {"base": base_res, "elasticities": rows}


def sobol_saltelli_analysis(
    base_p: ModelParams,
    bounds: List[Tuple[str, float, float]],
    n_base: int = 512,
    seed: int = 123,
) -> Dict[str, object]:
    """
    Global variance-based Sobol sensitivity analysis (Saltelli/Jansen estimator)
    across a multi-dimensional parameter hypercube.
    Evaluates:
      - viability indicator I(viable) in {0, 1}
      - log1p(P*)
    """
    rng = np.random.default_rng(seed)
    k = len(bounds)
    # Stratified Latin-Hypercube style base matrices A and B in [0, 1]^k
    A = np.empty((n_base, k), dtype=float)
    B = np.empty((n_base, k), dtype=float)
    for j in range(k):
        perm_a = rng.permutation(n_base)
        perm_b = rng.permutation(n_base)
        A[:, j] = (perm_a + rng.random(n_base)) / n_base
        B[:, j] = (perm_b + rng.random(n_base)) / n_base

    def eval_row(u: np.ndarray) -> Tuple[float, float]:
        p = copy.copy(base_p)
        for j, (name, lo, hi) in enumerate(bounds):
            val = lo + float(u[j]) * (hi - lo)
            setattr(p, name, val)
        res = analyze_point(p, compute_eigs=False)
        viable = 1.0 if res["regime"] != 0 else 0.0
        logP = math.log1p(float(res["P_star"]))
        return viable, logP

    yA_v = np.empty(n_base, dtype=float)
    yB_v = np.empty(n_base, dtype=float)
    yA_p = np.empty(n_base, dtype=float)
    yB_p = np.empty(n_base, dtype=float)
    for i in range(n_base):
        yA_v[i], yA_p[i] = eval_row(A[i])
        yB_v[i], yB_p[i] = eval_row(B[i])

    var_v = float(np.var(np.concatenate([yA_v, yB_v])))
    var_p = float(np.var(np.concatenate([yA_p, yB_p])))

    indices = []
    for j, (name, lo, hi) in enumerate(bounds):
        AB_j = A.copy()
        AB_j[:, j] = B[:, j]
        yAB_v = np.empty(n_base, dtype=float)
        yAB_p = np.empty(n_base, dtype=float)
        for i in range(n_base):
            yAB_v[i], yAB_p[i] = eval_row(AB_j[i])

        # Saltelli first-order & Jansen total-order estimators
        S1_v = float(np.mean(yB_v * (yAB_v - yA_v)) / var_v) if var_v > 1e-12 else 0.0
        ST_v = float(0.5 * np.mean((yA_v - yAB_v) ** 2) / var_v) if var_v > 1e-12 else 0.0
        S1_p = float(np.mean(yB_p * (yAB_p - yA_p)) / var_p) if var_p > 1e-12 else 0.0
        ST_p = float(0.5 * np.mean((yA_p - yAB_p) ** 2) / var_p) if var_p > 1e-12 else 0.0

        indices.append(
            {
                "param": name,
                "lo": lo,
                "hi": hi,
                "S1_viable": S1_v,
                "ST_viable": ST_v,
                "S1_logP": S1_p,
                "ST_logP": ST_p,
            }
        )

    return {
        "n_base": n_base,
        "total_evals": n_base * (k + 2),
        "viable_fraction": float(np.mean(np.concatenate([yA_v, yB_v]))),
        "sum_S1_viable": sum(r["S1_viable"] for r in indices),
        "sum_ST_viable": sum(r["ST_viable"] for r in indices),
        "sum_S1_logP": sum(r["S1_logP"] for r in indices),
        "sum_ST_logP": sum(r["ST_logP"] for r in indices),
        "indices": indices,
    }


def scan_2d_slice(
    base_p: ModelParams,
    x_name: str,
    x_vals: np.ndarray,
    y_name: str,
    y_vals: np.ndarray,
    out_dat: Path,
    compute_eigs: bool = True,
    x_transform: Optional[Callable[[float, ModelParams], float]] = None,
    y_transform: Optional[Callable[[float, ModelParams], float]] = None,
    couple_alpha_deltaR: bool = False,
) -> Dict[str, int]:
    """Evaluate a 2-D parameter grid and emit a PGFPlots matrix-compatible .dat file."""
    out_dat.parent.mkdir(parents=True, exist_ok=True)
    counts = {"extinct": 0, "persistent_toxin": 0, "clean_stable": 0, "oscillatory": 0}
    base_alpha_over_delta = base_p.alpha / base_p.delta_R

    with out_dat.open("w", encoding="utf-8") as fh:
        fh.write("x y regime Pstar Pmin Tstar rhoJ\n")
        for yv in y_vals:
            for xv in x_vals:
                p = copy.copy(base_p)
                setattr(p, x_name, float(xv))
                setattr(p, y_name, float(yv))
                if couple_alpha_deltaR and x_name == "delta_R":
                    p.alpha = base_alpha_over_delta * float(xv)
                res = analyze_point(p, compute_eigs=compute_eigs)
                counts[str(res["regime_name"])] += 1
                x_out = x_transform(float(xv), p) if x_transform else float(xv)
                y_out = y_transform(float(yv), p) if y_transform else float(yv)
                fh.write(
                    f"{x_out:.6g} {y_out:.6g} {res['regime']} "
                    f"{float(res['P_star']):.6g} {float(res['P_min']):.6g} "
                    f"{float(res['T_star']):.6g} {float(res['rho_J']):.6g}\n"
                )
            fh.write("\n")  # blank line separates rows for pgfplots mesh/surf
    return counts


def run_all(out_dir: Path, sobol_n: int, grid_n: int, fmt: str) -> None:
    """Run local elasticities across 4 regimes, 14-D global Sobol analysis, and 3 2-D phase slices."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Local elasticities at 4 distinct operating points
    regimes: List[Tuple[str, ModelParams, List[str]]] = [
        (
            "A_baseline_clean",
            ModelParams(),
            ["phi_max", "rho_half", "n0", "delta_R", "alpha", "K_R", "delta_T", "beta", "K_T", "h_gamma"],
        ),
        (
            "B_persistent_toxin",
            ModelParams(
                phi_max=0.35,
                n0=500.0,
                alpha=0.30,
                K_R=3000.0,
                beta=1.78e-4,
                K_T=500.0,
            ),
            ["phi_max", "rho_half", "n0", "delta_R", "alpha", "K_R", "delta_T", "beta", "K_T", "h_gamma"],
        ),
        (
            "C_ageprod_weibull",
            ModelParams(
                phi_max=0.30,
                rho_half=0.50,
                delta_R=0.08,
                alpha=0.40,
                K_R=1000.0,
                consume_c=0.11,
                prod_profile="beta",
                prod_peak=38.0,
                prod_sharpness=6.0,
                weibull_kappa=3.5,
                weibull_eta=62.0,
            ),
            [
                "phi_max",
                "rho_half",
                "delta_R",
                "alpha",
                "K_R",
                "consume_c",
                "prod_peak",
                "prod_sharpness",
                "weibull_kappa",
                "weibull_eta",
                "beta",
                "delta_T",
            ],
        ),
        (
            "D_near_hopf",
            ModelParams(
                delta_R=0.04,
                alpha=0.06,
                phi_max=0.95,
                phi_hill=10.0,
                rho_half=0.36,
            ),
            ["phi_max", "rho_half", "phi_hill", "n0", "delta_R", "alpha", "K_R", "beta", "delta_T"],
        ),
    ]

    elasticity_results: Dict[str, object] = {}
    for label, mp, plist in regimes:
        elasticity_results[label] = compute_local_elasticities(mp, plist)

    # 2. Global 14-D Sobol sensitivity analysis around the full extended model (Regime C)
    sobol_base = ModelParams(
        phi_max=0.30,
        rho_half=0.50,
        delta_R=0.08,
        alpha=0.40,
        K_R=1000.0,
        consume_c=0.11,
        prod_profile="beta",
        prod_peak=38.0,
        prod_sharpness=6.0,
        weibull_kappa=3.5,
        weibull_eta=62.0,
    )
    sobol_bounds = [
        ("phi_max", 0.12, 0.55),
        ("rho_half", 0.25, 1.00),
        ("phi_hill", 1.0, 4.0),
        ("n0", 20.0, 150.0),
        ("delta_R", 0.04, 0.16),
        ("alpha", 0.20, 0.65),
        ("K_R", 400.0, 2000.0),
        ("consume_c", 0.05, 0.20),
        ("prod_peak", 24.0, 52.0),
        ("prod_sharpness", 3.0, 10.0),
        ("weibull_kappa", 1.8, 5.5),
        ("weibull_eta", 42.0, 82.0),
        ("beta", 0.0002, 0.0016),
        ("delta_T", 0.05, 0.20),
    ]
    sobol_res = sobol_saltelli_analysis(sobol_base, sobol_bounds, n_base=sobol_n, seed=2026)

    # Write Sobol bar chart .dat sorted by ST_viable
    sobol_sorted = sorted(sobol_res["indices"], key=lambda r: r["ST_viable"], reverse=True)
    with (out_dir / "sobol_indices.dat").open("w", encoding="utf-8") as fh:
        fh.write("idx param S1_viable ST_viable S1_logP ST_logP\n")
        for idx, r in enumerate(sobol_sorted, start=1):
            fh.write(
                f"{idx} {r['param']} {r['S1_viable']:.6g} {r['ST_viable']:.6g} "
                f"{r['S1_logP']:.6g} {r['ST_logP']:.6g}\n"
            )

    # 3. Three 2-D cross-sections of the phase-space geometry
    # Slice 1: (M = alpha*theta*(0)/c, Sigma = beta*K_T/(delta_T*T1)) around Regime C
    slice1_base = copy.copy(sobol_base)
    theta0_slice1 = steady_theta(0.0, slice1_base)
    alpha_grid = np.linspace(0.18, 0.65, grid_n)  # M from ~0.84 to ~3.02
    beta_grid = np.linspace(0.00008, 0.00060, grid_n)  # Sigma from 0.40 to 3.00
    s1_counts = scan_2d_slice(
        slice1_base,
        "alpha",
        alpha_grid,
        "beta",
        beta_grid,
        out_dir / "slice1_M_Sigma.dat",
        compute_eigs=True,
        x_transform=lambda a, p: a * theta0_slice1 / p.consume_c,
        y_transform=lambda b, p: b * p.K_T / (p.delta_T * p.T1),
    )

    # Slice 2: (delta_R, phi_hill) Hopf tongue around Regime D (holding alpha/delta_R fixed so R_max stays constant!)
    slice2_base = ModelParams(
        delta_R=0.04,
        alpha=0.06,
        phi_max=0.95,
        phi_hill=10.0,
        rho_half=0.36,
    )
    deltaR_grid = np.linspace(0.01, 0.20, grid_n)
    hill_grid = np.linspace(1.0, 14.0, grid_n)
    s2_counts = scan_2d_slice(
        slice2_base,
        "delta_R",
        deltaR_grid,
        "phi_hill",
        hill_grid,
        out_dir / "slice2_deltaR_hill.dat",
        compute_eigs=True,
        couple_alpha_deltaR=True,
    )

    # Slice 3: (prod_peak, weibull_eta) mortality-productivity ridge around Regime C
    slice3_base = copy.copy(sobol_base)
    peak_grid = np.linspace(18.0, 58.0, grid_n)
    eta_grid = np.linspace(30.0, 90.0, grid_n)
    s3_counts = scan_2d_slice(
        slice3_base,
        "prod_peak",
        peak_grid,
        "weibull_eta",
        eta_grid,
        out_dir / "slice3_peak_eta.dat",
        compute_eigs=True,
    )

    summary = {
        "local_elasticities": elasticity_results,
        "global_sobol": sobol_res,
        "slices": {
            "slice1_M_Sigma": s1_counts,
            "slice2_deltaR_hill": s2_counts,
            "slice3_peak_eta": s3_counts,
        },
    }
    with (out_dir / "phase_scan_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    if fmt == "json":
        print(json.dumps(summary, indent=2))
        return

    print("# Phase-Space & Sensitivity Analysis Summary\n")
    for label, data in elasticity_results.items():
        b = data["base"]
        print(f"## Regime {label}: P*={b['P_star']:.1f}, P_min={b['P_min']:.1f}, T*={b['T_star']:.4f}, |lambda_max|={b['rho_J']:.4f} ({b['regime_name']})")
        rows = sorted(data["elasticities"], key=lambda r: abs(r["E_Pstar"]), reverse=True)
        print("| Param | Value | E(P*) | E(P_min) | E(|lambda|) |")
        print("|---|---:|---:|---:|---:|")
        for r in rows[:8]:
            print(f"| {r['param']} | {r['value']:.4g} | {r['E_Pstar']:+.3f} | {r['E_Pmin']:+.3f} | {r['E_lambda']:+.4f} |")
        print()

    print(f"## Global 14-D Sobol Sensitivity (N_base={sobol_res['n_base']}, total_evals={sobol_res['total_evals']}, viable={100*sobol_res['viable_fraction']:.1f}%)")
    print(f"Sum S1(viable) = {sobol_res['sum_S1_viable']:.3f}, Sum ST(viable) = {sobol_res['sum_ST_viable']:.3f}")
    print(f"Sum S1(logP*)  = {sobol_res['sum_S1_logP']:.3f}, Sum ST(logP*)  = {sobol_res['sum_ST_logP']:.3f}\n")
    print("| Param | Range | S1(viable) | ST(viable) | S1(logP*) | ST(logP*) |")
    print("|---|---|---:|---:|---:|---:|")
    for r in sobol_sorted:
        print(f"| {r['param']} | [{r['lo']}, {r['hi']}] | {r['S1_viable']:.3f} | {r['ST_viable']:.3f} | {r['S1_logP']:.3f} | {r['ST_logP']:.3f} |")
    print()
    print("## 2-D Slice Regime Counts")
    for sname, sc in summary["slices"].items():
        print(f"- {sname}: {sc}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Compute local elasticities, global 14-D Sobol sensitivity indices, and 2-D phase-space bifurcation slices."
    )
    ap.add_argument("--out-dir", type=Path, default=Path("data/phase"), help="Output directory for .dat and summary JSON")
    ap.add_argument("--sobol-n", type=int, default=512, help="Base sample size N for Saltelli Sobol analysis (default: 512)")
    ap.add_argument("--grid-n", type=int, default=35, help="Grid resolution per axis for 2-D slices (default: 35)")
    ap.add_argument("--format", choices=["markdown", "json"], default="markdown", help="Stdout format")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    run_all(args.out_dir, args.sobol_n, args.grid_n, args.format)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
