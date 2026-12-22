#!/usr/bin/env python3
"""
Parameterised discrete-time simulator for the abstract age-structured
population model with per-capita Resource (R_t) and Toxin (T_t) fields,
as specified in props.md.

Supports:
  - Modes: stochastic (finite individuals), deterministic (integer counts),
    and continuum (mean-field densities).
  - Optional Z_2 group-orbit mating compatibility (G = Z_2 acting freely on X).
  - Analytical steady-state finder (Allee floor N_min and carrying capacity N*).
  - Multi-format output: summary text, Markdown, JSON, CSV, and PGFPlots .dat.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class ModelParams:
    M: int = 80
    mu1: int = 15
    mu2: int = 45
    sigma: int = 2
    phi_max: float = 0.25
    rho_half: float = 1.0
    phi_hill: float = 1.0
    n0: float = 50.0
    R0: float = 0.0
    delta_R: float = 0.10
    alpha: float = 0.15
    K_R: float = 300.0
    T1: float = 1.0
    delta_T: float = 0.10
    beta: float = 0.0008
    K_T: float = 500.0
    h_gamma: float = 2.0
    h_R_max: float = 0.0
    rho_surv: float = 0.05
    h_R_hill: float = 2.0
    boost_start: int = 200
    boost_amin: int = 5
    boost_amax: int = 74
    boost_dur: int = 5
    boost_cadence: int = 1
    boost_lambda: float = 0.0
    boost_R_hi: float = 0.0
    boost_R_lo: float = 0.0
    weibull_kappa: float = 0.0
    weibull_eta: float = 62.0
    prod_profile: str = "flat"  # flat | beta | gauss
    prod_peak: float = 38.0
    prod_sharpness: float = 6.0
    consume_c: float = 0.0
    init_age_shape: str = "natural"  # natural | prime | young | old
    z2_compat: bool = False
    mode: str = "stochastic"  # stochastic | deterministic | continuum
    ticks: int = 400
    N_init: int = 500
    R_init: float = 200.0
    T_init: float = 0.05
    seed: int = 42


def r_func(n: float, p: ModelParams) -> float:
    """Saturating resource re-creation r(n)."""
    if n <= 0.0:
        return 0.0
    return (p.alpha * n) / (1.0 + n / p.K_R)


def s_func(n: float, p: ModelParams) -> float:
    """Saturating toxin scrubbing s(n)."""
    if n <= 0.0:
        return 0.0
    return (p.beta * n) / (1.0 + n / p.K_T)


def phi_func(rho: float, p: ModelParams) -> float:
    """Generative response phi(rho) in [0, phi_max]."""
    if rho <= 0.0:
        return 0.0
    rk = rho ** p.phi_hill
    hk = p.rho_half ** p.phi_hill
    return p.phi_max * (rk / (hk + rk))


def h_func(T: float, p: ModelParams) -> float:
    """Toxin deletion hazard h(T) in [0, 1] with h(0)=0, h(T1)=1."""
    if T <= 0.0:
        return 0.0
    if T >= p.T1:
        return 1.0
    return (T / p.T1) ** p.h_gamma


def h_R_func(rho: float, p: ModelParams) -> float:
    """Resource-scarcity deletion hazard h_R(rho) in [0, h_R_max], strictly decreasing in rho."""
    if p.h_R_max <= 0.0:
        return 0.0
    if rho <= 0.0:
        return p.h_R_max
    rk = rho ** p.h_R_hill
    sk = p.rho_surv ** p.h_R_hill
    return p.h_R_max * (sk / (sk + rk))


def age_survival_prob(a: int, T: float, p: ModelParams, rho_pre: float = 1.0) -> float:
    """Per-tick survival probability from age a to a+1 combining toxin, resource scarcity, and Weibull wear-out."""
    q_tox = 1.0 - h_func(T, p)
    if q_tox <= 0.0:
        return 0.0
    q_res = 1.0 - h_R_func(rho_pre, p)
    if q_res <= 0.0:
        return 0.0
    q_base = q_tox * q_res
    if p.weibull_kappa > 0.0 and p.weibull_eta > 0.0:
        delta_H = ((a + 1) / p.weibull_eta) ** p.weibull_kappa - (a / p.weibull_eta) ** p.weibull_kappa
        q_age = math.exp(-max(0.0, delta_H))
        return q_base * q_age
    return q_base


def cumulative_survival(T: float, p: ModelParams, rho_pre: float = 1.0) -> List[float]:
    """Return ell[a] = P(alive at start of age a) for a = 0..M."""
    ell = [1.0] * (p.M + 1)
    for a in range(p.M):
        ell[a + 1] = ell[a] * age_survival_prob(a, T, p, rho_pre=rho_pre)
    return ell


def prod_weights(p: ModelParams) -> List[float]:
    """Return age-productivity weights w(a) for a = 0..M-1 (log-concave when beta or gauss)."""
    if p.prod_profile == "flat":
        return [1.0] * p.M
    if p.prod_profile == "beta":
        peak = max(1.0, min(float(p.M - 1), p.prod_peak))
        frac = peak / float(p.M)
        alpha_p = p.prod_sharpness * frac
        beta_q = p.prod_sharpness * (1.0 - frac)
        raw = [
            0.0 if (a <= 0 or a >= p.M) else ((a / peak) ** alpha_p) * (((p.M - a) / (p.M - peak)) ** beta_q)
            for a in range(p.M)
        ]
        m = max(raw) if raw else 1.0
        return [x / m if m > 0.0 else 0.0 for x in raw]
    if p.prod_profile == "gauss":
        # prod_sharpness acts as width sigma_w when gauss is selected
        sigma_w = max(1.0, p.prod_sharpness)
        return [math.exp(-0.5 * ((a - p.prod_peak) / sigma_w) ** 2) for a in range(p.M)]
    raise ValueError(f"Unknown prod_profile: {p.prod_profile}")


def steady_theta(T: float, p: ModelParams, rho_pre: float = 1.0) -> float:
    """Steady-state mean per-capita productivity theta* = Y* / n* at (T, rho_pre)."""
    w = prod_weights(p)
    ell = cumulative_survival(T, p, rho_pre=rho_pre)
    denom = sum(ell[a + 1] for a in range(p.M))
    if denom <= 0.0:
        return 0.0
    numer = sum(w[a] * ell[a + 1] for a in range(p.M))
    return numer / denom


def steady_state_for_n(n: float, p: ModelParams) -> Tuple[float, float, float, float, float, List[float]]:
    """
    Solve the self-consistent steady state (R*, T*, rho*, rho_pre*, theta*, ell) for a fixed survivor count n.
    When h_R_max == 0 this is closed-form; when h_R_max > 0 a short fixed-point iteration resolves rho_pre*.
    """
    T_star = max(0.0, p.T1 - s_func(n, p) / p.delta_T)
    if p.h_R_max <= 0.0:
        ell = cumulative_survival(T_star, p, rho_pre=1.0)
        denom = sum(ell[a + 1] for a in range(p.M))
        w = prod_weights(p)
        theta_star = (sum(w[a] * ell[a + 1] for a in range(p.M)) / denom) if denom > 0.0 else 0.0
        Y_star = theta_star * n
        R_star = max(p.R0, p.R0 + (r_func(Y_star, p) - p.consume_c * n) / p.delta_R)
        rho_star = R_star / (n + p.n0)
        numer = sum(ell[a] for a in range(p.M + 1))
        P_est = n * (numer / denom) if denom > 0.0 else n
        rho_pre = R_star / (P_est + p.n0)
        return R_star, T_star, rho_star, rho_pre, theta_star, ell

    w = prod_weights(p)
    # Initialise with clean-survival estimate, then damped fixed-point iteration
    rho_pre = max(1e-9, (p.R0 + r_func(n, p) / p.delta_R) / (n + p.n0))
    ell = cumulative_survival(T_star, p, rho_pre=rho_pre)
    theta_star = 0.0
    R_star = p.R0
    for _ in range(25):
        ell = cumulative_survival(T_star, p, rho_pre=rho_pre)
        denom = sum(ell[a + 1] for a in range(p.M))
        if denom <= 0.0:
            theta_star = 0.0
            R_star = p.R0
            rho_pre = p.R0 / (n + p.n0)
            break
        numer = sum(ell[a] for a in range(p.M + 1))
        theta_star = sum(w[a] * ell[a + 1] for a in range(p.M)) / denom
        Y_star = theta_star * n
        R_star = max(p.R0, p.R0 + (r_func(Y_star, p) - p.consume_c * n) / p.delta_R)
        P_est = n * (numer / denom)
        rho_new = R_star / (P_est + p.n0)
        if abs(rho_new - rho_pre) < 1e-11:
            rho_pre = rho_new
            ell = cumulative_survival(T_star, p, rho_pre=rho_pre)
            break
        rho_pre = 0.5 * rho_pre + 0.5 * rho_new
    rho_star = R_star / (n + p.n0)
    return R_star, T_star, rho_star, rho_pre, theta_star, ell


def steady_fields(n: float, p: ModelParams) -> Tuple[float, float, float]:
    """Steady-state (R*(n), T*(n), rho*(n)) for a fixed survivor count n."""
    R_star, T_star, rho_star, _, _, _ = steady_state_for_n(n, p)
    return R_star, T_star, rho_star


def R0_effective(n: float, p: ModelParams) -> float:
    """Net lifetime reproduction R_0 at steady fields for survivor count n."""
    _, _, rho_star, _, _, ell = steady_state_for_n(n, p)
    surv_sum = sum(ell[a + 1] for a in range(p.mu1, p.mu2 + 1))
    if surv_sum <= 0.0:
        return 0.0
    return (phi_func(rho_star, p) / p.sigma) * surv_sum


def find_equilibria(p: ModelParams, n_max: Optional[float] = None, steps: int = 4000) -> List[Dict[str, float]]:
    """Locate positive roots of R_0(n) = 1 via sign-change scan + bisection."""
    if n_max is None:
        n_max = max(20000.0, 12.0 * p.K_R)
    roots: List[Dict[str, float]] = []
    grid = [n_max * (i / steps) for i in range(steps + 1)]
    prev_n = grid[0]
    prev_val = R0_effective(prev_n, p) - 1.0

    for curr_n in grid[1:]:
        curr_val = R0_effective(curr_n, p) - 1.0
        if prev_val == 0.0 and prev_n > 0.0:
            n_root = prev_n
            slope = R0_effective(n_root + 1.0, p) - R0_effective(max(0.0, n_root - 1.0), p)
        elif prev_val * curr_val < 0.0:
            lo, hi = prev_n, curr_n
            v_lo = prev_val
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                v_mid = R0_effective(mid, p) - 1.0
                if v_lo * v_mid <= 0.0:
                    hi = mid
                else:
                    lo, v_lo = mid, v_mid
            n_root = 0.5 * (lo + hi)
            slope = R0_effective(n_root + 0.5, p) - R0_effective(max(0.0, n_root - 0.5), p)
        else:
            prev_n, prev_val = curr_n, curr_val
            continue

        R_s, T_s, rho_s, rho_pre_s, theta_s, ell = steady_state_for_n(n_root, p)
        denom = sum(ell[a + 1] for a in range(p.M))
        numer = sum(ell[a] for a in range(p.M + 1))
        P_star = n_root * (numer / denom) if denom > 0.0 else 0.0
        roots.append(
            {
                "n_star": n_root,
                "P_star": P_star,
                "R_star": R_s,
                "T_star": T_s,
                "rho_star": rho_s,
                "rho_pre_star": rho_pre_s,
                "theta_star": theta_s,
                "phi_star": phi_func(rho_s, p),
                "h_star": h_func(T_s, p),
                "h_R_star": h_R_func(rho_pre_s, p),
                "stability": "attracting" if slope < 0.0 else "repelling (Allee)",
            }
        )
        prev_n, prev_val = curr_n, curr_val

    return roots


def binomial_draw(n: int, prob: float, rng: random.Random) -> int:
    """Exact Binomial(n, prob) sampler using stdlib only."""
    if n <= 0 or prob <= 0.0:
        return 0
    if prob >= 1.0:
        return n
    if n <= 200:
        return sum(1 for _ in range(n) if rng.random() < prob)
    # For larger n, use exact sum of Bernoulli if moderate, or Poisson/normal-refined exact?
    # Keep exact via Python's fast loop up to 5000 (very fast in CPython 3.12) or chunked:
    if n <= 5000:
        rand = rng.random
        return sum(1 for _ in range(n) if rand() < prob)
    # Normal approximation fallback only for huge n > 5000
    mean = n * prob
    std = math.sqrt(n * prob * (1.0 - prob))
    return max(0, min(n, int(round(rng.gauss(mean, std)))))


def largest_remainder_remove(counts: List[int], hazard: float) -> List[int]:
    """Deterministically remove floor(hazard * total) items across age cohorts."""
    total = sum(counts)
    if total == 0 or hazard <= 0.0:
        return list(counts)
    if hazard >= 1.0:
        return [0] * len(counts)
    target_del = int(math.floor(hazard * total))
    raw = [hazard * c for c in counts]
    dels = [int(math.floor(x)) for x in raw]
    rem = target_del - sum(dels)
    if rem > 0:
        order = sorted(
            range(len(counts)),
            key=lambda i: (raw[i] - dels[i], counts[i]),
            reverse=True,
        )
        for i in order[:rem]:
            if dels[i] < counts[i]:
                dels[i] += 1
    return [c - d for c, d in zip(counts, dels)]


def init_age_profile(N_init: int, M: int, mode: str, shape: str = "natural") -> List[float]:
    """Initialise an age distribution summing to N_init with the requested pyramid shape."""
    if shape == "natural":
        weights = [max(0.05, 1.0 - 0.55 * (a / M) ** 1.5) for a in range(M + 1)]
    elif shape == "prime":
        weights = [math.exp(-0.5 * ((a - 0.45 * M) / (0.12 * M)) ** 2) for a in range(M + 1)]
    elif shape == "young":
        weights = [math.exp(-a / (0.12 * M)) for a in range(M + 1)]
    elif shape == "old":
        weights = [math.exp(-(M - a) / (0.12 * M)) for a in range(M + 1)]
    else:
        raise ValueError(f"Unknown init_age_shape: {shape}")
    w_sum = sum(weights)
    if mode == "continuum":
        return [N_init * w / w_sum for w in weights]
    raw = [N_init * w / w_sum for w in weights]
    counts = [int(math.floor(x)) for x in raw]
    rem = N_init - sum(counts)
    order = sorted(range(M + 1), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in order[:rem]:
        counts[i] += 1
    return [float(c) for c in counts]


def simulate(p: ModelParams, record_ages: bool = False) -> Dict[str, object]:
    """Run one simulation trajectory and return time series + final age profile."""
    rng = random.Random(p.seed)
    M = p.M
    R = float(p.R_init)
    T = float(p.T_init)

    w_vec = prod_weights(p)

    if p.z2_compat:
        if p.sigma != 2:
            raise ValueError("Z_2 orbit compatibility requires sigma == 2.")
        base = init_age_profile(p.N_init, M, p.mode, p.init_age_shape)
        if p.mode == "continuum":
            ages_pos = [0.5 * x for x in base]
            ages_neg = [0.5 * x for x in base]
        else:
            ages_pos = [float(int(x) // 2) for x in base]
            ages_neg = [float(int(x) - int(x) // 2) for x in base]
        ages_all: Optional[List[float]] = None
    else:
        ages_all = init_age_profile(p.N_init, M, p.mode, p.init_age_shape)
        ages_pos, ages_neg = [], []

    history: List[Dict[str, float]] = []
    ages_history: Optional[List[List[float]]] = [] if record_ages else None
    boost_history: Optional[List[List[int]]] = [] if record_ages else None
    active_boosts: List[List[int]] = []  # each entry: [current_cohort_age, ticks_remaining]
    schmitt_on: bool = False
    schmitt_ticks: int = 0
    extinct_tick: Optional[int] = None
    death_accum = [0.0] * (M + 1)
    death_samples = 0
    tail_start = max(0, p.ticks - 99)

    for t in range(p.ticks + 1):
        # Advance/trigger cohort-tracking resource boosts (survival only)
        if p.boost_lambda > 0.0 and p.boost_dur > 0:
            if p.boost_R_hi > 0.0:
                # Autonomous 1-bit Schmitt trigger on R_t (hysteresis R_lo < R_hi)
                if not schmitt_on and R >= p.boost_R_hi:
                    schmitt_on = True
                    schmitt_ticks = 0
                elif schmitt_on and R <= p.boost_R_lo:
                    schmitt_on = False
                if schmitt_on:
                    if schmitt_ticks % max(1, p.boost_cadence) == 0:
                        hi_a = min(p.boost_amax, M - p.boost_dur - 1)
                        lo_a = max(1, min(p.boost_amin, hi_a))
                        chosen_age = rng.randint(lo_a, hi_a)
                        active_boosts.append([chosen_age, p.boost_dur])
                    schmitt_ticks += 1
            elif t >= p.boost_start:
                if (t - p.boost_start) % max(1, p.boost_cadence) == 0:
                    hi_a = min(p.boost_amax, M - p.boost_dur - 1)
                    lo_a = max(1, min(p.boost_amin, hi_a))
                    chosen_age = rng.randint(lo_a, hi_a)
                    active_boosts.append([chosen_age, p.boost_dur])

        boost_mult = [0] * (M + 1)
        for tok in active_boosts:
            ca = tok[0]
            if 0 <= ca < M:
                boost_mult[ca] += 1

        if p.z2_compat:
            P_size = sum(ages_pos) + sum(ages_neg)
            curr_ages = [a + b for a, b in zip(ages_pos, ages_neg)]
        else:
            assert ages_all is not None
            P_size = sum(ages_all)
            curr_ages = ages_all

        if ages_history is not None:
            ages_history.append(list(curr_ages))
        if boost_history is not None:
            boost_history.append(list(boost_mult))

        h_val = h_func(T, p)
        if p.boost_lambda > 0.0 and active_boosts:
            weighted_P = sum((1.0 + p.boost_lambda * boost_mult[a]) * curr_ages[a] for a in range(M + 1))
            denom_pre = weighted_P + p.n0
            rho_pre_vec = [((1.0 + p.boost_lambda * boost_mult[a]) * R) / denom_pre for a in range(M)]
            rho_pre_mean = R / denom_pre
            q_vec = [age_survival_prob(a, T, p, rho_pre=rho_pre_vec[a]) for a in range(M)]
        else:
            rho_pre_mean = R / (P_size + p.n0)
            q_vec = [age_survival_prob(a, T, p, rho_pre=rho_pre_mean) for a in range(M)]
        h_R_val = h_R_func(rho_pre_mean, p)
        h_comb = 1.0 - (1.0 - h_val) * (1.0 - h_R_val)

        # 1. p-deletion: age M expired + toxin/resource/age hazard on 0..M-1
        if p.z2_compat:
            if p.mode == "continuum":
                s_pos = [q_vec[a] * ages_pos[a] for a in range(M)]
                s_neg = [q_vec[a] * ages_neg[a] for a in range(M)]
            elif p.mode == "deterministic":
                if p.weibull_kappa > 0.0:
                    s_pos = [float(int(round(q_vec[a] * ages_pos[a]))) for a in range(M)]
                    s_neg = [float(int(round(q_vec[a] * ages_neg[a]))) for a in range(M)]
                else:
                    s_pos = [float(x) for x in largest_remainder_remove([int(v) for v in ages_pos[:M]], h_comb)]
                    s_neg = [float(x) for x in largest_remainder_remove([int(v) for v in ages_neg[:M]], h_comb)]
            else:
                s_pos = [float(binomial_draw(int(ages_pos[a]), q_vec[a], rng)) for a in range(M)]
                s_neg = [float(binomial_draw(int(ages_neg[a]), q_vec[a], rng)) for a in range(M)]
            if t >= tail_start:
                for a in range(M):
                    death_accum[a] += (ages_pos[a] - s_pos[a]) + (ages_neg[a] - s_neg[a])
                death_accum[M] += ages_pos[M] + ages_neg[M]
                death_samples += 1
            n_t = sum(s_pos) + sum(s_neg)
            Y_t = sum(w_vec[a] * (s_pos[a] + s_neg[a]) for a in range(M))
            f_pos = sum(s_pos[p.mu1 : p.mu2 + 1])
            f_neg = sum(s_neg[p.mu1 : p.mu2 + 1])
            F_size = f_pos + f_neg
            M_size = min(f_pos, f_neg) if p.mode == "continuum" else float(min(int(f_pos), int(f_neg)))
            surv_all: List[float] = []
        else:
            assert ages_all is not None
            if p.mode == "continuum":
                surv_all = [q_vec[a] * ages_all[a] for a in range(M)]
            elif p.mode == "deterministic":
                if p.weibull_kappa > 0.0:
                    surv_all = [float(int(round(q_vec[a] * ages_all[a]))) for a in range(M)]
                else:
                    surv_all = [float(x) for x in largest_remainder_remove([int(v) for v in ages_all[:M]], h_comb)]
            else:
                surv_all = [float(binomial_draw(int(ages_all[a]), q_vec[a], rng)) for a in range(M)]
            if t >= tail_start:
                for a in range(M):
                    death_accum[a] += ages_all[a] - surv_all[a]
                death_accum[M] += ages_all[M]
                death_samples += 1
            n_t = sum(surv_all)
            Y_t = sum(w_vec[a] * surv_all[a] for a in range(M))
            F_size = sum(surv_all[p.mu1 : p.mu2 + 1])
            M_size = (F_size / p.sigma) if p.mode == "continuum" else float(int(F_size) // p.sigma)
            s_pos, s_neg = [], []

        # 2. Per-capita resource and p-addition
        rho_t = R / (n_t + p.n0)
        phi_t = phi_func(rho_t, p)

        if p.mode == "continuum":
            births = phi_t * M_size
        elif p.mode == "deterministic":
            births = float(int(math.floor(phi_t * M_size)))
        else:
            births = float(binomial_draw(int(M_size), phi_t, rng))

        theta_t = (Y_t / n_t) if n_t > 0.0 else 0.0

        history.append(
            {
                "t": float(t),
                "P": P_size,
                "S": n_t,
                "F": F_size,
                "Pi": births,
                "R": R,
                "T": T,
                "rho": rho_t,
                "phi": phi_t,
                "h": h_val,
                "Y": Y_t,
                "theta": theta_t,
                "I": 1.0 if schmitt_on else 0.0,
            }
        )

        if P_size <= 0.0 and extinct_tick is None:
            extinct_tick = t

        if t == p.ticks:
            break

        # 3. Population & age update
        if p.z2_compat:
            if p.mode == "continuum":
                b_pos = 0.5 * births
                b_neg = 0.5 * births
            elif p.mode == "deterministic":
                b_pos = float(int(births) // 2)
                b_neg = float(int(births) - int(births) // 2)
            else:
                b_pos = float(binomial_draw(int(births), 0.5, rng))
                b_neg = births - b_pos
            ages_pos = [b_pos] + s_pos
            ages_neg = [b_neg] + s_neg
        else:
            ages_all = [births] + surv_all

        # 4. Field updates & advance cohort boost tokens by +1 age
        R = max(p.R0, R - p.delta_R * (R - p.R0) + r_func(Y_t, p) - p.consume_c * n_t)
        T = max(0.0, T + p.delta_T * (p.T1 - T) - s_func(n_t, p))
        if active_boosts:
            next_boosts: List[List[int]] = []
            for ca, rem in active_boosts:
                if rem > 1 and ca + 1 < M:
                    next_boosts.append([ca + 1, rem - 1])
            active_boosts = next_boosts

    final_ages = [a + b for a, b in zip(ages_pos, ages_neg)] if p.z2_compat else (ages_all or [])
    mean_deaths = [d / max(1, death_samples) for d in death_accum]
    tail = history[max(0, len(history) - 100) :]
    tail_P = [row["P"] for row in tail]
    mean_tail_P = sum(tail_P) / len(tail_P)
    std_tail_P = math.sqrt(sum((x - mean_tail_P) ** 2 for x in tail_P) / len(tail_P))

    res_dict: Dict[str, object] = {
        "params": asdict(p),
        "equilibria": find_equilibria(p),
        "summary": {
            "P_init": history[0]["P"],
            "P_final": history[-1]["P"],
            "P_min": min(row["P"] for row in history),
            "P_max": max(row["P"] for row in history),
            "tail100_P_mean": mean_tail_P,
            "tail100_P_std": std_tail_P,
            "R_final": history[-1]["R"],
            "T_final": history[-1]["T"],
            "extinct_tick": extinct_tick,
        },
        "history": history,
        "final_ages": final_ages,
        "mean_deaths": mean_deaths,
    }
    if ages_history is not None:
        res_dict["ages_history"] = ages_history
    if boost_history is not None:
        res_dict["boost_history"] = boost_history
    return res_dict


def write_dat(path: Path, history: List[Dict[str, float]], stride: int = 1) -> None:
    """Write whitespace-separated .dat file suitable for PGFPlots."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["t", "P", "S", "F", "Pi", "R", "T", "rho", "phi", "h", "Y", "theta", "I"]
    with path.open("w", encoding="utf-8") as fh:
        fh.write(" ".join(cols) + "\n")
        for i, row in enumerate(history):
            if i % stride == 0 or i == len(history) - 1:
                fh.write(" ".join(f"{row[c]:.6g}" for c in cols) + "\n")


def write_age_dat(path: Path, final_ages: List[float], mean_deaths: Optional[List[float]] = None) -> None:
    """Write final age distribution and tail-averaged age-at-death .dat file for PGFPlots."""
    path.parent.mkdir(parents=True, exist_ok=True)
    total = sum(final_ages)
    deaths = mean_deaths if mean_deaths is not None else [0.0] * len(final_ages)
    d_total = sum(deaths)
    with path.open("w", encoding="utf-8") as fh:
        fh.write("age count freq deaths death_freq\n")
        for a, (c, d) in enumerate(zip(final_ages, deaths)):
            freq = (c / total) if total > 0.0 else 0.0
            dfreq = (d / d_total) if d_total > 0.0 else 0.0
            fh.write(f"{a} {c:.6g} {freq:.6g} {d:.6g} {dfreq:.6g}\n")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Simulate the abstract age-structured population model with per-capita Resource (R_t) and Toxin (T_t) fields."
    )
    ap.add_argument("--M", type=int, default=80, help="Max age M (default: 80)")
    ap.add_argument("--mu1", type=int, default=15, help="Lower fertile bound mu1 (default: 15)")
    ap.add_argument("--mu2", type=int, default=45, help="Upper fertile bound mu2 (default: 45)")
    ap.add_argument("--sigma", type=int, default=2, help="Tuple arity sigma (default: 2)")
    ap.add_argument("--phi-max", type=float, default=0.25, help="Max generative proportion phi_max (default: 0.25)")
    ap.add_argument("--rho-half", type=float, default=1.0, help="Half-saturation resource share rho_1/2 (default: 1.0)")
    ap.add_argument("--phi-hill", type=float, default=1.0, help="Hill exponent for phi(rho) (default: 1.0)")
    ap.add_argument("--n0", type=float, default=50.0, help="Background dilution scale n0 (default: 50.0)")
    ap.add_argument("--R0", type=float, default=0.0, help="Resource floor R0 (default: 0.0)")
    ap.add_argument("--delta-R", type=float, default=0.10, help="Resource relaxation rate delta_R (default: 0.10)")
    ap.add_argument("--alpha", type=float, default=0.15, help="Resource re-creation slope alpha (default: 0.15)")
    ap.add_argument("--K-R", type=float, default=300.0, help="Resource saturation scale K_R (default: 300.0)")
    ap.add_argument("--T1", type=float, default=1.0, help="Lethal toxin ceiling T1 (default: 1.0)")
    ap.add_argument("--delta-T", type=float, default=0.10, help="Toxin drift rate delta_T (default: 0.10)")
    ap.add_argument("--beta", type=float, default=0.0008, help="Toxin scrubbing slope beta (default: 0.0008)")
    ap.add_argument("--K-T", type=float, default=500.0, help="Toxin scrubbing saturation scale K_T (default: 500.0)")
    ap.add_argument("--h-gamma", type=float, default=2.0, help="Toxin hazard exponent gamma (default: 2.0)")
    ap.add_argument("--h-R-max", type=float, default=0.0, help="Max resource-scarcity hazard h_R(0) (default: 0.0 = off)")
    ap.add_argument("--rho-surv", type=float, default=0.05, help="Half-saturation resource share rho_surv for survival (default: 0.05)")
    ap.add_argument("--h-R-hill", type=float, default=2.0, help="Hill exponent m for resource-scarcity hazard (default: 2.0)")
    ap.add_argument("--boost-start", type=int, default=200, help="Tick when cohort resource-boost experiment begins (default: 200)")
    ap.add_argument("--boost-amin", type=int, default=5, help="Min selectable age alpha for cohort boost (default: 5)")
    ap.add_argument("--boost-amax", type=int, default=74, help="Max selectable age beta < M - gamma for cohort boost (default: 74)")
    ap.add_argument("--boost-dur", type=int, default=5, help="Duration gamma (ticks) each selected cohort receives extra R (default: 5)")
    ap.add_argument("--boost-cadence", type=int, default=1, help="Trigger cadence kappa (ticks between new random cohort picks, default: 1)")
    ap.add_argument("--boost-lambda", type=float, default=0.0, help="Extra share weight lambda for boosted cohorts (0 = off; 1+lambda = multiplier)")
    ap.add_argument("--boost-R-hi", type=float, default=0.0, help="Schmitt-trigger upper threshold R_hi to activate boosts (0 = use --boost-start clock)")
    ap.add_argument("--boost-R-lo", type=float, default=0.0, help="Schmitt-trigger lower threshold R_lo to deactivate boosts")
    ap.add_argument("--weibull-kappa", type=float, default=0.0, help="Optional Weibull wear-out shape kappa > 0 (default: 0 = off)")
    ap.add_argument("--weibull-eta", type=float, default=62.0, help="Weibull wear-out scale eta (default: 62.0)")
    ap.add_argument("--prod-profile", choices=["flat", "beta", "gauss"], default="flat", help="Age-productivity profile w(a)")
    ap.add_argument("--prod-peak", type=float, default=38.0, help="Peak age for w(a) (default: 38.0)")
    ap.add_argument("--prod-sharpness", type=float, default=6.0, help="Sharpness p+q (beta) or sigma_w (gauss) for w(a)")
    ap.add_argument("--consume-c", type=float, default=0.0, help="Per-capita resource consumption rate c (default: 0.0)")
    ap.add_argument("--init-age-shape", choices=["natural", "prime", "young", "old"], default="natural", help="Initial age pyramid shape")
    ap.add_argument("--z2-compat", action="store_true", help="Enable Z_2 free-orbit mating compatibility (sigma=2)")
    ap.add_argument("--mode", choices=["stochastic", "deterministic", "continuum"], default="stochastic", help="Simulation mode")
    ap.add_argument("--ticks", type=int, default=400, help="Number of clock ticks (default: 400)")
    ap.add_argument("--N-init", type=int, default=500, help="Initial population size N_0 (default: 500)")
    ap.add_argument("--R-init", type=float, default=200.0, help="Initial resource R_0 (default: 200.0)")
    ap.add_argument("--T-init", type=float, default=0.05, help="Initial toxin T_0 (default: 0.05)")
    ap.add_argument("--seed", type=int, default=42, help="PRNG seed for stochastic mode (default: 42)")
    ap.add_argument("--format", choices=["markdown", "json", "csv"], default="markdown", help="Stdout format")
    ap.add_argument("--out-dat", type=Path, default=None, help="Optional PGFPlots .dat output path")
    ap.add_argument("--out-ages-dat", type=Path, default=None, help="Optional final age profile .dat output path")
    ap.add_argument("--dat-stride", type=int, default=1, help="Row stride for .dat output (default: 1)")
    ap.add_argument("--suite", action="store_true", help="Run the 9-trial benchmark suite and emit data + summary")
    ap.add_argument("--suite-dir", type=Path, default=Path("data"), help="Directory for --suite .dat/JSON outputs")
    return ap


def run_suite(suite_dir: Path, fmt: str) -> None:
    """Run five canonical trials illustrating stability, Allee collapse, overshoot, oscillation, and Z_2 compatibility."""
    suite_dir.mkdir(parents=True, exist_ok=True)
    trials: List[Tuple[str, str, ModelParams]] = [
        (
            "trial1_stable_stoch",
            "Baseline stochastic (N0=500)",
            ModelParams(mode="stochastic", N_init=500, R_init=200.0, T_init=0.05, ticks=400, seed=42),
        ),
        (
            "trial1_stable_cont",
            "Baseline continuum (N0=500)",
            ModelParams(mode="continuum", N_init=500, R_init=200.0, T_init=0.05, ticks=400, seed=42),
        ),
        (
            "trial2_allee_collapse",
            "Sub-critical Allee collapse (N0=110, T0=0.25)",
            ModelParams(mode="stochastic", N_init=110, R_init=80.0, T_init=0.25, ticks=400, seed=42),
        ),
        (
            "trial3_overshoot_recovery",
            "High-load recovery from above (N0=3000)",
            ModelParams(mode="stochastic", N_init=3000, R_init=300.0, T_init=0.0, ticks=400, seed=43),
        ),
        (
            "trial4_oscillatory_stoch",
            "Steep lagged-field limit cycle (stochastic)",
            ModelParams(
                mode="stochastic",
                N_init=500,
                R_init=200.0,
                T_init=0.02,
                delta_R=0.04,
                alpha=0.06,
                phi_max=0.95,
                phi_hill=10.0,
                rho_half=0.36,
                ticks=600,
                seed=44,
            ),
        ),
        (
            "trial4_oscillatory_cont",
            "Steep lagged-field limit cycle (continuum)",
            ModelParams(
                mode="continuum",
                N_init=500,
                R_init=200.0,
                T_init=0.02,
                delta_R=0.04,
                alpha=0.06,
                phi_max=0.95,
                phi_hill=10.0,
                rho_half=0.36,
                ticks=600,
                seed=44,
            ),
        ),
        (
            "trial5_z2_compat",
            "Z2-orbit compatibility (N0=500, G=Z2)",
            ModelParams(mode="stochastic", N_init=500, R_init=200.0, T_init=0.05, ticks=400, seed=45, z2_compat=True),
        ),
        (
            "trial6_exp_stoch",
            "Large-N persistent-toxin exponential (stochastic)",
            ModelParams(
                mode="stochastic",
                N_init=12000,
                R_init=7000.0,
                T_init=0.14,
                phi_max=0.35,
                n0=500.0,
                alpha=0.30,
                K_R=3000.0,
                beta=1.78e-4,
                K_T=500.0,
                ticks=500,
                seed=46,
            ),
        ),
        (
            "trial6_exp_cont",
            "Large-N persistent-toxin exponential (continuum)",
            ModelParams(
                mode="continuum",
                N_init=12000,
                R_init=7000.0,
                T_init=0.14,
                phi_max=0.35,
                n0=500.0,
                alpha=0.30,
                K_R=3000.0,
                beta=1.78e-4,
                K_T=500.0,
                ticks=500,
                seed=46,
            ),
        ),
        (
            "trial7_weibull_stoch",
            "Large-N Weibull senescence kappa=3.5 (stochastic)",
            ModelParams(
                mode="stochastic",
                N_init=8000,
                R_init=4000.0,
                T_init=0.02,
                phi_max=0.25,
                n0=500.0,
                alpha=0.18,
                K_R=3000.0,
                beta=8.0e-5,
                K_T=5000.0,
                weibull_kappa=3.5,
                weibull_eta=62.0,
                ticks=400,
                seed=47,
            ),
        ),
        (
            "trial7_weibull_cont",
            "Large-N Weibull senescence kappa=3.5 (continuum)",
            ModelParams(
                mode="continuum",
                N_init=8000,
                R_init=4000.0,
                T_init=0.02,
                phi_max=0.25,
                n0=500.0,
                alpha=0.18,
                K_R=3000.0,
                beta=8.0e-5,
                K_T=5000.0,
                weibull_kappa=3.5,
                weibull_eta=62.0,
                ticks=400,
                seed=47,
            ),
        ),
        (
            "trial8a_prod_prime",
            "Age-prod Beta w(a): prime pyramid (N0=600)",
            ModelParams(
                mode="stochastic",
                N_init=600,
                R_init=250.0,
                T_init=0.02,
                phi_max=0.30,
                rho_half=0.50,
                delta_R=0.08,
                alpha=0.40,
                K_R=1000.0,
                consume_c=0.11,
                prod_profile="beta",
                prod_peak=38.0,
                prod_sharpness=6.0,
                init_age_shape="prime",
                ticks=500,
                seed=50,
            ),
        ),
        (
            "trial8b_prod_old",
            "Age-prod Beta w(a): old pyramid collapse (N0=600)",
            ModelParams(
                mode="stochastic",
                N_init=600,
                R_init=250.0,
                T_init=0.02,
                phi_max=0.30,
                rho_half=0.50,
                delta_R=0.08,
                alpha=0.40,
                K_R=1000.0,
                consume_c=0.11,
                prod_profile="beta",
                prod_peak=38.0,
                prod_sharpness=6.0,
                init_age_shape="old",
                ticks=500,
                seed=50,
            ),
        ),
        (
            "trial8c_prod_young",
            "Age-prod Beta w(a): young cohort waves (N0=600)",
            ModelParams(
                mode="stochastic",
                N_init=600,
                R_init=250.0,
                T_init=0.02,
                phi_max=0.30,
                rho_half=0.50,
                delta_R=0.08,
                alpha=0.40,
                K_R=1000.0,
                consume_c=0.11,
                prod_profile="beta",
                prod_peak=38.0,
                prod_sharpness=6.0,
                init_age_shape="young",
                ticks=500,
                seed=50,
            ),
        ),
        (
            "trial9_prod_weibull",
            "Age-prod Beta w(a) + Weibull kappa=3.5 (N0=600)",
            ModelParams(
                mode="stochastic",
                N_init=600,
                R_init=250.0,
                T_init=0.02,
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
                init_age_shape="natural",
                ticks=500,
                seed=51,
            ),
        ),
    ]

    results = []
    age_export_keys = {
        "trial1_stable_stoch",
        "trial1_stable_cont",
        "trial6_exp_stoch",
        "trial6_exp_cont",
        "trial7_weibull_stoch",
        "trial7_weibull_cont",
    }
    for key, label, params in trials:
        res = simulate(params)
        stride = 2 if params.ticks >= 400 else 1
        write_dat(suite_dir / f"{key}.dat", res["history"], stride=stride)
        if key in age_export_keys:
            write_age_dat(suite_dir / f"{key}_ages.dat", res["final_ages"], res["mean_deaths"])
        results.append({"key": key, "label": label, "equilibria": res["equilibria"], "summary": res["summary"], "params": res["params"]})

    # Write the Beta log-concave productivity weight profile w(a) for plotting
    prod_p = ModelParams(prod_profile="beta", prod_peak=38.0, prod_sharpness=6.0)
    w_vec = prod_weights(prod_p)
    with (suite_dir / "prod_weights_beta.dat").open("w", encoding="utf-8") as fh:
        fh.write("age w\n")
        for a, val in enumerate(w_vec):
            fh.write(f"{a} {val:.6g}\n")

    # Also write the baseline R_0(n) curve for plotting
    base_p = ModelParams()
    r0_path = suite_dir / "baseline_R0_curve.dat"
    with r0_path.open("w", encoding="utf-8") as fh:
        fh.write("n R0 Rstar Tstar rhostar\n")
        for n in range(0, 1601, 10):
            R_s, T_s, rho_s = steady_fields(float(n), base_p)
            r0_val = R0_effective(float(n), base_p)
            fh.write(f"{n} {r0_val:.6g} {R_s:.6g} {T_s:.6g} {rho_s:.6g}\n")

    with (suite_dir / "suite_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    if fmt == "json":
        print(json.dumps(results, indent=2))
        return

    print("# Population Simulation Suite Summary\n")
    print(f"Baseline parameters: M={base_p.M}, fertile=[{base_p.mu1},{base_p.mu2}] (W={base_p.mu2-base_p.mu1+1}), sigma={base_p.sigma}, phi_max={base_p.phi_max}, rho_1/2={base_p.rho_half}, n0={base_p.n0}\n")
    print("| Trial | Mode | N_0 | Final P | Tail-100 Mean +- SD | R_final | T_final | Extinct Tick | Equilibria (P*) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for item in results:
        s = item["summary"]
        eqs = ", ".join(f"{e['P_star']:.1f} ({e['stability'][0]})" for e in item["equilibria"]) or "none"
        ext = "-" if s["extinct_tick"] is None else str(s["extinct_tick"])
        print(
            f"| {item['label']} | {item['params']['mode']} | {s['P_init']:.0f} | {s['P_final']:.1f} | "
            f"{s['tail100_P_mean']:.1f} +- {s['tail100_P_std']:.1f} | {s['R_final']:.1f} | {s['T_final']:.4f} | {ext} | {eqs} |"
        )


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    if args.suite:
        run_suite(args.suite_dir, args.format)
        return 0

    params = ModelParams(
        M=args.M,
        mu1=args.mu1,
        mu2=args.mu2,
        sigma=args.sigma,
        phi_max=args.phi_max,
        rho_half=args.rho_half,
        phi_hill=args.phi_hill,
        n0=args.n0,
        R0=args.R0,
        delta_R=args.delta_R,
        alpha=args.alpha,
        K_R=args.K_R,
        T1=args.T1,
        delta_T=args.delta_T,
        beta=args.beta,
        K_T=args.K_T,
        h_gamma=args.h_gamma,
        h_R_max=args.h_R_max,
        rho_surv=args.rho_surv,
        h_R_hill=args.h_R_hill,
        boost_start=args.boost_start,
        boost_amin=args.boost_amin,
        boost_amax=args.boost_amax,
        boost_dur=args.boost_dur,
        boost_cadence=args.boost_cadence,
        boost_lambda=args.boost_lambda,
        boost_R_hi=args.boost_R_hi,
        boost_R_lo=args.boost_R_lo,
        weibull_kappa=args.weibull_kappa,
        weibull_eta=args.weibull_eta,
        prod_profile=args.prod_profile,
        prod_peak=args.prod_peak,
        prod_sharpness=args.prod_sharpness,
        consume_c=args.consume_c,
        init_age_shape=args.init_age_shape,
        z2_compat=args.z2_compat,
        mode=args.mode,
        ticks=args.ticks,
        N_init=args.N_init,
        R_init=args.R_init,
        T_init=args.T_init,
        seed=args.seed,
    )
    res = simulate(params)
    if args.out_dat:
        write_dat(args.out_dat, res["history"], stride=args.dat_stride)
    if args.out_ages_dat:
        write_age_dat(args.out_ages_dat, res["final_ages"], res["mean_deaths"])

    if args.format == "json":
        print(json.dumps(res, indent=2))
    elif args.format == "csv":
        cols = ["t", "P", "S", "F", "Pi", "R", "T", "rho", "phi", "h", "Y", "theta"]
        writer = csv.DictWriter(sys.stdout, fieldnames=cols)
        writer.writeheader()
        for row in res["history"]:
            writer.writerow(row)
    else:
        s = res["summary"]
        print(f"Input: mode={params.mode}, M={params.M}, [{params.mu1},{params.mu2}], sigma={params.sigma}, N0={params.N_init}, R0_init={params.R_init}, T0_init={params.T_init}, z2={params.z2_compat}")
        print("Equilibria (R_0 = 1):")
        for eq in res["equilibria"]:
            print(f"  n*={eq['n_star']:.2f}, P*={eq['P_star']:.2f}, R*={eq['R_star']:.2f}, T*={eq['T_star']:.4f} [{eq['stability']}]")
        print(f"Outcome: P_final={s['P_final']:.1f}, tail100={s['tail100_P_mean']:.1f} +- {s['tail100_P_std']:.1f}, R_final={s['R_final']:.2f}, T_final={s['T_final']:.4f}, extinct_tick={s['extinct_tick']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
