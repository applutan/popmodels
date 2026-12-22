#!/usr/bin/env python3
"""
Controlled ablation study for the cohort zero-sum resource-boost experiment
in PopulaModel.

Disentangles four factors on the 600-tick typical_comp baseline:
  1. Cadence / frequency (kappa) at fixed lambda AND at fixed total diverted
     budget lambda * (gamma / kappa).
  2. Random vs. deterministic cohort selection (testing whether stochasticity
     or Jensen's inequality drives the contraction/collapse).
  3. Eligibility age window [alpha, beta] (young vs. prime vs. elderly vs. full)
     both at fixed lambda and at matched diverted resource share.
  4. Fine-grained targeted boost test (can small lambda targeted at prime
     producers ever beat the unboosted baseline?).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pop_sim import (  # noqa: E402
    ModelParams,
    age_survival_prob,
    init_age_profile,
    phi_func,
    prod_weights,
    r_func,
    s_func,
)
from pop_video import preset_params  # noqa: E402


def simulate_fast(p: ModelParams, schedule: str = "random") -> Dict[str, object]:
    """
    NumPy-accelerated exact Binomial simulator supporting:
      - schedule='random': uniform random cohort selection in [boost_amin, boost_amax]
      - schedule='cycle': deterministic rotating cohort selection across [boost_amin, boost_amax]
      - schedule='fixed': deterministic fixed midpoint age cohort selection
    """
    rng = np.random.default_rng(p.seed)
    M = p.M
    R = float(p.R_init)
    T = float(p.T_init)
    w_vec = np.array(prod_weights(p), dtype=float)
    ages = np.array(init_age_profile(p.N_init, M, "stochastic", p.init_age_shape), dtype=np.int64)

    a_idx = np.arange(M, dtype=float)
    if p.weibull_kappa > 0.0 and p.weibull_eta > 0.0:
        dH = ((a_idx + 1.0) / p.weibull_eta) ** p.weibull_kappa - (a_idx / p.weibull_eta) ** p.weibull_kappa
        q_age = np.exp(-np.maximum(0.0, dH))
    else:
        q_age = np.ones(M, dtype=float)

    hi_a = min(p.boost_amax, M - p.boost_dur - 1)
    lo_a = max(1, min(p.boost_amin, hi_a))
    span = max(1, hi_a - lo_a + 1)
    sk = p.rho_surv ** p.h_R_hill

    active_boosts: List[List[int]] = []
    history_P = np.empty(p.ticks + 1, dtype=float)
    diverted_fracs: List[float] = []
    extinct_tick = None
    pick_idx = 0

    for t in range(p.ticks + 1):
        if p.boost_lambda > 0.0 and p.boost_dur > 0 and t >= p.boost_start:
            if (t - p.boost_start) % max(1, p.boost_cadence) == 0:
                if schedule == "random":
                    chosen_age = int(rng.integers(lo_a, hi_a + 1))
                elif schedule == "fixed":
                    chosen_age = (lo_a + hi_a) // 2
                else:
                    chosen_age = lo_a + ((pick_idx * 17) % span)
                pick_idx += 1
                active_boosts.append([chosen_age, p.boost_dur])

        P_size = int(np.sum(ages))
        history_P[t] = float(P_size)
        if P_size <= 0 and extinct_tick is None:
            extinct_tick = t

        h_tox = 0.0 if T <= 0.0 else (1.0 if T >= p.T1 else (T / p.T1) ** p.h_gamma)
        q_tox = 1.0 - h_tox

        if p.boost_lambda > 0.0 and active_boosts and P_size > 0:
            b_mult = np.zeros(M + 1, dtype=float)
            for ca, _ in active_boosts:
                if 0 <= ca < M:
                    b_mult[ca] += 1.0
            weights = 1.0 + p.boost_lambda * b_mult
            extra_w = float(np.dot(p.boost_lambda * b_mult, ages))
            denom_pre = float(P_size) + extra_w + p.n0
            diverted_fracs.append(extra_w / denom_pre)
            rho_pre = (weights[:M] * R) / denom_pre
        else:
            rho_pre = np.full(M, R / (float(P_size) + p.n0), dtype=float)

        if p.h_R_max > 0.0:
            rk = np.power(np.maximum(0.0, rho_pre), p.h_R_hill)
            q_res = 1.0 - p.h_R_max * (sk / (sk + rk))
        else:
            q_res = np.ones(M, dtype=float)

        q_vec = np.clip(q_tox * q_res * q_age, 0.0, 1.0)
        surv = rng.binomial(ages[:M], q_vec)
        n_t = int(np.sum(surv))
        Y_t = float(np.dot(w_vec, surv))
        F_size = int(np.sum(surv[p.mu1 : p.mu2 + 1]))
        M_size = F_size // p.sigma
        rho_t = R / (float(n_t) + p.n0)
        phi_t = phi_func(rho_t, p)
        births = int(rng.binomial(M_size, max(0.0, min(1.0, phi_t)))) if M_size > 0 else 0

        if t == p.ticks:
            break

        ages[0] = births
        ages[1:] = surv
        R = max(p.R0, R - p.delta_R * (R - p.R0) + r_func(Y_t, p) - p.consume_c * float(n_t))
        T = max(0.0, T + p.delta_T * (p.T1 - T) - s_func(float(n_t), p))
        if active_boosts:
            active_boosts = [[ca + 1, rem - 1] for ca, rem in active_boosts if rem > 1 and ca + 1 < M]

    tail = history_P[-100:]
    mean_p = float(np.mean(tail))
    std_p = float(np.std(tail))
    return {
        "tail100_mean": mean_p,
        "tail100_std": std_p,
        "R_final": R,
        "T_final": T,
        "extinct_tick": extinct_tick,
        "mean_diverted_frac": (sum(diverted_fracs) / len(diverted_fracs)) if diverted_fracs else 0.0,
    }


def run_case(p: ModelParams, seeds: List[int], schedule: str = "random") -> Dict[str, object]:
    """Run stochastic simulation across multiple seeds and average metrics."""
    runs = []
    extinct_count = 0
    ext_ticks: List[int] = []
    for sd in seeds:
        pp = copy.copy(p)
        pp.seed = sd
        rr = simulate_fast(pp, schedule=schedule)
        runs.append(rr)
        if rr["extinct_tick"] is not None:
            extinct_count += 1
            ext_ticks.append(int(rr["extinct_tick"]))
    return {
        "tail100_mean": sum(float(x["tail100_mean"]) for x in runs) / len(runs),
        "tail100_std": sum(float(x["tail100_std"]) for x in runs) / len(runs),
        "R_final": sum(float(x["R_final"]) for x in runs) / len(runs),
        "T_final": sum(float(x["T_final"]) for x in runs) / len(runs),
        "mean_diverted_frac": sum(float(x["mean_diverted_frac"]) for x in runs) / len(runs),
        "extinct_runs": f"{extinct_count}/{len(seeds)}",
        "mean_ext_tick": (sum(ext_ticks) / len(ext_ticks)) if ext_ticks else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Ablation study disentangling randomness, cadence kappa, and age window in cohort resource boosts.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[77, 78, 79, 80, 81], help="Random seeds to average over (default: 5 seeds)")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    base = preset_params("typical_comp")
    seeds = args.seeds

    ctrl = run_case(base, seeds, schedule="random")
    P_ctrl = float(ctrl["tail100_mean"])

    sections: Dict[str, List[Dict[str, object]]] = {}

    # 1. Frequency / cadence kappa: fixed lambda=80 vs matched total budget lambda*(gamma/kappa)=100
    sec_cadence = []
    for label, kap, lam in [
        ("Control (lambda=0)", 1, 0.0),
        ("Fixed lambda=80, kappa=1 (5 cohorts)", 1, 80.0),
        ("Fixed lambda=80, kappa=2 (2.5 cohorts)", 2, 80.0),
        ("Fixed lambda=80, kappa=5 (1 cohort)", 5, 80.0),
        ("Fixed lambda=80, kappa=10 (0.5 cohort)", 10, 80.0),
        ("Matched budget: kappa=1, lambda=20", 1, 20.0),
        ("Matched budget: kappa=2, lambda=40", 2, 40.0),
        ("Matched budget: kappa=5, lambda=100", 5, 100.0),
    ]:
        p = copy.copy(base)
        p.boost_start, p.boost_amin, p.boost_amax, p.boost_dur = 200, 5, 74, 5
        p.boost_cadence, p.boost_lambda = kap, lam
        r = run_case(p, seeds, schedule="random")
        r["label"] = label
        r["delta_pct"] = 100.0 * (float(r["tail100_mean"]) - P_ctrl) / P_ctrl
        sec_cadence.append(r)
    sections["cadence"] = sec_cadence

    # 2. Randomness vs deterministic cohort selection (at lambda=20 and lambda=80)
    sec_random = []
    for lam in [20.0, 80.0]:
        p = copy.copy(base)
        p.boost_start, p.boost_amin, p.boost_amax, p.boost_dur, p.boost_cadence, p.boost_lambda = 200, 5, 74, 5, 1, lam
        for sched, sname in [
            ("random", "Random Unif[5,74]"),
            ("cycle", "Deterministic rotating"),
            ("fixed", "Deterministic fixed age 39"),
        ]:
            r = run_case(p, seeds, schedule=sched)
            r["label"] = f"{sname} (lambda={lam:g})"
            r["delta_pct"] = 100.0 * (float(r["tail100_mean"]) - P_ctrl) / P_ctrl
            sec_random.append(r)
    sections["randomness"] = sec_random

    # 3. Eligibility age window [alpha, beta] at fixed lambda=20 AND at matched diverted fraction
    sec_age = []
    for label, amin, amax, lam in [
        ("Full window [5, 74] (lambda=20)", 5, 74, 20.0),
        ("Young only [5, 20] (lambda=20)", 5, 20, 20.0),
        ("Prime only [25, 45] (lambda=20)", 25, 45, 20.0),
        ("Elders only [55, 74] (lambda=20)", 55, 74, 20.0),
        ("Young [5, 20] matched share (lambda=12.5)", 5, 20, 12.5),
        ("Prime [25, 45] matched share (lambda=17.5)", 25, 45, 17.5),
        ("Elders [55, 74] matched share (lambda=58.0)", 55, 74, 58.0),
        ("Prime [25, 45] mild boost (lambda=2)", 25, 45, 2.0),
    ]:
        p = copy.copy(base)
        p.boost_start, p.boost_amin, p.boost_amax, p.boost_dur, p.boost_cadence, p.boost_lambda = 200, amin, amax, 5, 1, lam
        r = run_case(p, seeds, schedule="random")
        r["label"] = label
        r["delta_pct"] = 100.0 * (float(r["tail100_mean"]) - P_ctrl) / P_ctrl
        sec_age.append(r)
    sections["age_window"] = sec_age

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("w", encoding="utf-8") as fh:
            json.dump(sections, fh, indent=2)
        # Also write PGFPlots master-curve .dat files grouped by ablation section
        for sec_name, rows in sections.items():
            dat_path = args.out_json.parent / f"ablation_{sec_name}.dat"
            with dat_path.open("w", encoding="utf-8") as dfh:
                dfh.write("div_pct delta_pct std_P R_final T_final\n")
                for r in rows:
                    dfh.write(
                        f"{100.0 * float(r['mean_diverted_frac']):.4f} "
                        f"{float(r['delta_pct']):.4f} {float(r['tail100_std']):.4f} "
                        f"{float(r['R_final']):.4f} {float(r['T_final']):.4f}\n"
                    )

    print(f"# Cohort Boost Ablation Study (averaged over {len(seeds)} seeds {seeds}, control P*={P_ctrl:.1f})\n")
    for sec_name, rows in sections.items():
        print(f"## {sec_name}")
        print("| Case | Tail-100 |P| +- SD | Delta vs ctrl | Diverted R% | R_final | T_final | Extinct |")
        print("|---|---:|---:|---:|---:|---:|---|")
        for r in rows:
            print(
                f"| {r['label']} | {r['tail100_mean']:.1f} +- {r['tail100_std']:.1f} | "
                f"{r['delta_pct']:+.1f}% | {100.0 * float(r['mean_diverted_frac']):.1f}% | "
                f"{r['R_final']:.1f} | {r['T_final']:.3f} | {r['extinct_runs']} |"
            )
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
