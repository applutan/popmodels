#!/usr/bin/env python3
"""
Parameterised video renderer for PopulaModel trajectories.

Produces an H.264 MP4 animation showing:
  - Top panel: live standing age-cohort density |A_t^{-1}(a)| overlaid with the
    fertile band [mu1, mu2], optional productivity profile w(a), and theoretical
    steady-state age curve x_a*.
  - Bottom panels: live time series of |P_t|, Resource R_t, and (whenever
    non-zero, or forced via --show-toxin) Toxin T_t with moving time cursors.
"""

from __future__ import annotations

import argparse
import copy
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pop_sim import (  # noqa: E402
    ModelParams,
    cumulative_survival,
    phi_func,
    prod_weights,
    r_func,
    s_func,
    simulate,
)


def preset_params(name: str) -> ModelParams:
    """Return a named parameter preset in the interior of the stable phase region."""
    if name == "typical":
        return ModelParams(
            M=80,
            mu1=15,
            mu2=45,
            sigma=2,
            phi_max=0.30,
            rho_half=0.50,
            phi_hill=1.0,
            n0=350.0,
            R0=0.0,
            delta_R=0.08,
            alpha=0.40,
            K_R=7000.0,
            T1=1.0,
            delta_T=0.10,
            beta=1.15e-4,
            K_T=3500.0,
            h_gamma=2.0,
            weibull_kappa=3.5,
            weibull_eta=62.0,
            prod_profile="beta",
            prod_peak=38.0,
            prod_sharpness=6.0,
            consume_c=0.11,
            init_age_shape="natural",
            z2_compat=False,
            mode="stochastic",
            ticks=300,
            N_init=4200,
            R_init=1200.0,
            T_init=0.08,
            seed=77,
        )
    if name == "typical_comp":
        p = preset_params("typical")
        p.h_R_max = 0.20
        p.rho_surv = 0.04
        p.h_R_hill = 2.0
        p.ticks = 600
        return p
    if name == "threshold":
        p = preset_params("typical_comp")
        p.h_R_max = 0.045
        p.rho_surv = 0.30
        p.h_R_hill = 6.0
        p.phi_max = 0.45
        p.N_init = 2400
        p.R_init = 850.0
        p.T_init = 0.06
        return p
    if name == "typical_clean":
        p = preset_params("typical")
        p.T_init = 0.0
        return p
    if name == "young_waves":
        p = preset_params("typical")
        p.init_age_shape = "young"
        p.ticks = 360
        return p
    raise ValueError(f"Unknown preset: {name}")


def theoretical_age_curve(eq: Optional[Dict[str, float]], p: ModelParams) -> Optional[np.ndarray]:
    """Compute exact unboosted continuum steady-state standing age counts x_a* for a = 0..M."""
    M = p.M
    w_vec = np.array(prod_weights(p), dtype=float)
    a_idx = np.arange(M, dtype=float)
    if p.weibull_kappa > 0.0 and p.weibull_eta > 0.0:
        dH = ((a_idx + 1.0) / p.weibull_eta) ** p.weibull_kappa - (a_idx / p.weibull_eta) ** p.weibull_kappa
        q_age = np.exp(-np.maximum(0.0, dH))
    else:
        q_age = np.ones(M, dtype=float)
    sk = p.rho_surv ** p.h_R_hill

    ages = np.full(M + 1, max(100.0, float(p.N_init)) / (M + 1), dtype=float)
    R = max(1.0, float(p.R_init))
    T = float(p.T_init)

    for _ in range(1200):
        P_size = float(np.sum(ages))
        if P_size <= 1e-6:
            return None
        rho_pre = R / (P_size + p.n0)
        q_res = (1.0 - p.h_R_max * (sk / (sk + rho_pre ** p.h_R_hill))) if p.h_R_max > 0.0 else 1.0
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

    return ages if float(np.sum(ages)) > 1.0 else None


def render_video(
    p: ModelParams,
    out_mp4: Path,
    fps: int = 20,
    frame_stride: int = 1,
    show_toxin: str = "auto",
    title: Optional[str] = None,
    save_stills_dir: Optional[Path] = None,
    compare_baseline: bool = False,
) -> Dict[str, object]:
    """Run simulation (plus optional unboosted baseline overlay) and render H.264 MP4 via ffmpeg pipe."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg not found in PATH.")

    res = simulate(p, record_ages=True)
    history: List[Dict[str, float]] = res["history"]  # type: ignore[assignment]
    ages_history: List[List[float]] = res["ages_history"]  # type: ignore[assignment]
    boost_history: List[List[int]] = res.get("boost_history", [])  # type: ignore[assignment]
    equilibria: List[Dict[str, float]] = res["equilibria"]  # type: ignore[assignment]

    ctrl_P: Optional[np.ndarray] = None
    ctrl_R: Optional[np.ndarray] = None
    ctrl_T: Optional[np.ndarray] = None
    ctrl_ages: Optional[List[List[float]]] = None
    if compare_baseline:
        p_ctrl = copy.copy(p)
        p_ctrl.boost_lambda = 0.0
        res_ctrl = simulate(p_ctrl, record_ages=True)
        h_ctrl: List[Dict[str, float]] = res_ctrl["history"]  # type: ignore[assignment]
        ctrl_ages = res_ctrl["ages_history"]  # type: ignore[assignment]
        ctrl_P = np.array([row["P"] for row in h_ctrl], dtype=float)
        ctrl_R = np.array([row["R"] for row in h_ctrl], dtype=float)
        ctrl_T = np.array([row["T"] for row in h_ctrl], dtype=float)

    attracting = [e for e in equilibria if e["stability"] == "attracting"]
    eq_star = attracting[-1] if attracting else None
    x_star_curve = theoretical_age_curve(eq_star, p)

    t_arr = np.array([row["t"] for row in history], dtype=float)
    P_arr = np.array([row["P"] for row in history], dtype=float)
    R_arr = np.array([row["R"] for row in history], dtype=float)
    T_arr = np.array([row["T"] for row in history], dtype=float)
    theta_arr = np.array([row["theta"] for row in history], dtype=float)

    max_T = float(np.max(T_arr))
    if ctrl_T is not None:
        max_T = max(max_T, float(np.max(ctrl_T)))
    if show_toxin == "always":
        include_toxin = True
    elif show_toxin == "never":
        include_toxin = False
    else:
        include_toxin = max_T > 1e-6

    ages_x = np.arange(p.M + 1, dtype=float)
    max_age_count = max(
        float(np.max(ages_history)),
        float(np.max(ctrl_ages)) if ctrl_ages is not None else 0.0,
        float(np.max(x_star_curve)) if x_star_curve is not None else 0.0,
        10.0,
    )
    age_ylim = 1.15 * max_age_count

    # Figure setup: 1280 x 720 (16:9 HD) at 100 dpi
    dpi = 100
    fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi, facecolor="white")
    ncols = 3 if include_toxin else 2
    gs = gridspec.GridSpec(
        2,
        ncols,
        figure=fig,
        height_ratios=[1.28, 1.0],
        hspace=0.34,
        wspace=0.26,
        left=0.065,
        right=0.955,
        top=0.91,
        bottom=0.08,
    )

    ax_age = fig.add_subplot(gs[0, :])
    ax_P = fig.add_subplot(gs[1, 0])
    ax_R = fig.add_subplot(gs[1, 1])
    ax_T = fig.add_subplot(gs[1, 2]) if include_toxin else None

    main_title = title or (
        f"PopulaModel ({p.mode}, $M={p.M}$, $\\sigma={p.sigma}$, "
        f"$\\kappa={p.weibull_kappa:g}$, $\\eta={p.weibull_eta:g}$)"
    )
    fig.suptitle(main_title, fontsize=13.5, fontweight="bold", color="#1a2634", y=0.968)

    # --- Top panel: standing age distribution ---
    ax_age.axvspan(p.mu1, p.mu2, color="#457b9d", alpha=0.10, label=f"Fertile $[{p.mu1}, {p.mu2}]$")
    ctrl_bars = None
    if ctrl_ages is not None:
        ctrl_bars = ax_age.bar(
            ages_x,
            ctrl_ages[0],
            width=0.92,
            color="#94a3b8",
            edgecolor="#475569",
            linewidth=0.45,
            alpha=0.32,
            zorder=2,
            label=r"Control ($\lambda=0$)",
        )
    bars = ax_age.bar(
        ages_x,
        ages_history[0],
        width=0.84,
        color="#2a9d8f",
        edgecolor="#1f7a70",
        linewidth=0.35,
        alpha=0.84 if ctrl_ages is not None else 0.88,
        zorder=3,
        label=r"Experiment $|A_t^{-1}(a)|$" if ctrl_ages is not None else r"$|A_t^{-1}(a)|$",
    )
    if x_star_curve is not None:
        ax_age.plot(
            ages_x,
            x_star_curve,
            color="#1d3557",
            linestyle="--",
            linewidth=1.8,
            label=r"Equilibrium $x_a^*$",
        )
    ax_age.set_xlim(-0.8, p.M + 0.8)
    ax_age.set_ylim(0.0, age_ylim)
    ax_age.set_xlabel("Age $a$", fontsize=10.5)
    ax_age.set_ylabel("Cohort count $|A_t^{-1}(a)|$", fontsize=10.5)
    ax_age.grid(True, linestyle=":", alpha=0.45)

    handles, labels = ax_age.get_legend_handles_labels()
    if p.boost_lambda > 0.0:
        boost_patch = mpatches.Patch(facecolor="#f59e0b", edgecolor="#b45309", label=f"Boosted ($\\lambda={p.boost_lambda:g}$, $\\gamma={p.boost_dur}$)")
        handles.append(boost_patch)
        labels.append(f"Boosted ($\\lambda={p.boost_lambda:g}$, $\\gamma={p.boost_dur}$)")
    if p.prod_profile != "flat":
        w_vec = np.array(prod_weights(p), dtype=float)
        ax_w = ax_age.twinx()
        (w_line,) = ax_w.plot(
            np.arange(p.M, dtype=float),
            w_vec,
            color="#e76f51",
            linestyle=":",
            linewidth=1.7,
            alpha=0.85,
            label=r"Productivity $w(a)$",
        )
        ax_w.set_ylim(0.0, 1.15)
        ax_w.set_ylabel(r"$w(a)$", fontsize=10.0, color="#c8553d")
        ax_w.tick_params(axis="y", labelcolor="#c8553d", labelsize=9)
        handles.append(w_line)
        labels.append(r"Productivity $w(a)$")

    ax_age.legend(handles, labels, loc="upper right", fontsize=9.0, frameon=True, framealpha=0.90)
    hud = ax_age.text(
        0.012,
        0.92,
        "",
        transform=ax_age.transAxes,
        fontsize=10.0,
        family="monospace",
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cbd5e1", alpha=0.92),
    )

    # --- Bottom panel 1: Total population |P_t| ---
    ax_P.plot(t_arr, P_arr, color="#cbd5e1", linewidth=1.1)
    line_P_ctrl = None
    if ctrl_P is not None:
        ax_P.plot(t_arr, ctrl_P, color="#94a3b8", linestyle="--", linewidth=1.0, alpha=0.6)
        ax_P.fill_between(t_arr, P_arr, ctrl_P, color="#64748b", alpha=0.10)
        (line_P_ctrl,) = ax_P.plot([], [], color="#475569", linestyle="--", linewidth=1.6, label="Control")
    (line_P,) = ax_P.plot([], [], color="#1d3557", linewidth=2.1, label="Experiment")
    (dot_P,) = ax_P.plot([], [], marker="o", markersize=5.5, color="#1d3557")
    cur_P = ax_P.axvline(0.0, color="#1d3557", linestyle=":", linewidth=1.0, alpha=0.7)
    if eq_star is not None and ctrl_P is None:
        ax_P.axhline(eq_star["P_star"], color="#1d3557", linestyle="--", linewidth=1.1, alpha=0.65)
    if p.boost_lambda > 0.0 and 0 < p.boost_start < p.ticks:
        ax_P.axvline(float(p.boost_start), color="#b45309", linestyle="-.", linewidth=1.1, alpha=0.75)
    p_ymax = max(10.0, 1.12 * max(float(np.max(P_arr)), float(np.max(ctrl_P)) if ctrl_P is not None else 0.0))
    ax_P.set_xlim(0.0, float(p.ticks))
    ax_P.set_ylim(0.0, p_ymax)
    if ctrl_P is not None:
        ax_P.legend(loc="lower left", fontsize=7.8, frameon=True, framealpha=0.88)
    ax_P.set_title(r"Total Population $|P_t|$", fontsize=10.5, pad=5)
    ax_P.set_xlabel("Tick $t$", fontsize=9.5)
    ax_P.set_ylabel(r"$|P_t|$", fontsize=9.5)
    ax_P.grid(True, linestyle=":", alpha=0.45)

    # --- Bottom panel 2: Resource R_t ---
    ax_R.plot(t_arr, R_arr, color="#cbd5e1", linewidth=1.1)
    line_R_ctrl = None
    if ctrl_R is not None:
        ax_R.plot(t_arr, ctrl_R, color="#94a3b8", linestyle="--", linewidth=1.0, alpha=0.6)
        ax_R.fill_between(t_arr, R_arr, ctrl_R, color="#d97706", alpha=0.10)
        (line_R_ctrl,) = ax_R.plot([], [], color="#475569", linestyle="--", linewidth=1.6)
    (line_R,) = ax_R.plot([], [], color="#d97706", linewidth=2.1)
    (dot_R,) = ax_R.plot([], [], marker="o", markersize=5.5, color="#d97706")
    cur_R = ax_R.axvline(0.0, color="#d97706", linestyle=":", linewidth=1.0, alpha=0.7)
    if eq_star is not None and ctrl_R is None:
        ax_R.axhline(eq_star["R_star"], color="#d97706", linestyle="--", linewidth=1.1, alpha=0.65)
    if p.boost_lambda > 0.0 and 0 < p.boost_start < p.ticks:
        ax_R.axvline(float(p.boost_start), color="#b45309", linestyle="-.", linewidth=1.1, alpha=0.75)
    r_ymax = max(1.0, 1.15 * max(float(np.max(R_arr)), float(np.max(ctrl_R)) if ctrl_R is not None else 0.0))
    ax_R.set_xlim(0.0, float(p.ticks))
    ax_R.set_ylim(0.0, r_ymax)
    ax_R.set_title(r"Resource Field $\mathcal{R}_t$", fontsize=10.5, pad=5)
    ax_R.set_xlabel("Tick $t$", fontsize=9.5)
    ax_R.set_ylabel(r"$\mathcal{R}_t$", fontsize=9.5)
    ax_R.grid(True, linestyle=":", alpha=0.45)

    # --- Bottom panel 3 (optional): Toxin T_t ---
    line_T_ctrl = None
    if ax_T is not None:
        ax_T.plot(t_arr, T_arr, color="#cbd5e1", linewidth=1.1)
        if ctrl_T is not None:
            ax_T.plot(t_arr, ctrl_T, color="#94a3b8", linestyle="--", linewidth=1.0, alpha=0.6)
            (line_T_ctrl,) = ax_T.plot([], [], color="#475569", linestyle="--", linewidth=1.6)
        (line_T,) = ax_T.plot([], [], color="#b91c1c", linewidth=2.1)
        (dot_T,) = ax_T.plot([], [], marker="o", markersize=5.5, color="#b91c1c")
        cur_T = ax_T.axvline(0.0, color="#b91c1c", linestyle=":", linewidth=1.0, alpha=0.7)
        if p.boost_lambda > 0.0 and 0 < p.boost_start < p.ticks:
            ax_T.axvline(float(p.boost_start), color="#b45309", linestyle="-.", linewidth=1.1, alpha=0.75)
        t_ymax = max(0.05, min(p.T1 * 1.05, 1.20 * max_T))
        ax_T.set_xlim(0.0, float(p.ticks))
        ax_T.set_ylim(0.0, t_ymax)
        ax_T.set_title(r"Toxin Field $\mathcal{T}_t$", fontsize=10.5, pad=5)
        ax_T.set_xlabel("Tick $t$", fontsize=9.5)
        ax_T.set_ylabel(r"$\mathcal{T}_t$", fontsize=9.5)
        ax_T.grid(True, linestyle=":", alpha=0.45)
    else:
        line_T = dot_T = cur_T = None

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if save_stills_dir is not None:
        save_stills_dir.mkdir(parents=True, exist_ok=True)

    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    frame_indices = list(range(0, len(history), max(1, frame_stride)))
    if frame_indices[-1] != len(history) - 1:
        frame_indices.append(len(history) - 1)

    still_targets = {frame_indices[0], frame_indices[len(frame_indices) // 2], frame_indices[-1]}

    for idx in frame_indices:
        if ctrl_bars is not None and ctrl_ages is not None:
            for crect, ch in zip(ctrl_bars, ctrl_ages[idx]):
                crect.set_height(ch)
        counts = ages_history[idx]
        b_mult = boost_history[idx] if idx < len(boost_history) else None
        for a_i, (rect, h_val) in enumerate(zip(bars, counts)):
            rect.set_height(h_val)
            if p.boost_lambda > 0.0 and b_mult is not None:
                m_val = b_mult[a_i]
                if m_val >= 2:
                    rect.set_facecolor("#dc2626")
                    rect.set_edgecolor("#991b1b")
                elif m_val == 1:
                    rect.set_facecolor("#f59e0b")
                    rect.set_edgecolor("#b45309")
                else:
                    rect.set_facecolor("#2a9d8f")
                    rect.set_edgecolor("#1f7a70")

        tt = t_arr[idx]
        if line_P_ctrl is not None and ctrl_P is not None:
            line_P_ctrl.set_data(t_arr[: idx + 1], ctrl_P[: idx + 1])
        line_P.set_data(t_arr[: idx + 1], P_arr[: idx + 1])
        dot_P.set_data([tt], [P_arr[idx]])
        cur_P.set_xdata([tt, tt])

        if line_R_ctrl is not None and ctrl_R is not None:
            line_R_ctrl.set_data(t_arr[: idx + 1], ctrl_R[: idx + 1])
        line_R.set_data(t_arr[: idx + 1], R_arr[: idx + 1])
        dot_R.set_data([tt], [R_arr[idx]])
        cur_R.set_xdata([tt, tt])

        if ax_T is not None and line_T is not None and dot_T is not None and cur_T is not None:
            if line_T_ctrl is not None and ctrl_T is not None:
                line_T_ctrl.set_data(t_arr[: idx + 1], ctrl_T[: idx + 1])
            line_T.set_data(t_arr[: idx + 1], T_arr[: idx + 1])
            dot_T.set_data([tt], [T_arr[idx]])
            cur_T.set_xdata([tt, tt])

        if ctrl_P is not None and ctrl_P[idx] > 0.0:
            dpct = 100.0 * (P_arr[idx] - ctrl_P[idx]) / ctrl_P[idx]
            hud.set_text(
                f"t = {int(tt):3d}   |P| = {P_arr[idx]:6,.0f} (ctrl {ctrl_P[idx]:6,.0f}, {dpct:+5.1f}%)   "
                f"R = {R_arr[idx]:6,.1f}   T = {T_arr[idx]:.3f}"
            )
        else:
            hud.set_text(
                f"t = {int(tt):3d}   |P| = {P_arr[idx]:7,.0f}   "
                f"R = {R_arr[idx]:6,.1f}   T = {T_arr[idx]:.4f}   theta = {theta_arr[idx]:.3f}"
            )

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        proc.stdin.write(buf.tobytes())

        if save_stills_dir is not None and idx in still_targets:
            fig.savefig(save_stills_dir / f"frame_t{int(tt):03d}.png", dpi=dpi)

    # Hold final frame briefly (1 second) so the viewer can inspect steady state
    for _ in range(fps):
        proc.stdin.write(buf.tobytes())

    proc.stdin.close()
    stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
    ret = proc.wait()
    plt.close(fig)

    if ret != 0:
        raise RuntimeError(f"ffmpeg failed (code {ret}): {stderr_bytes.decode('utf-8', errors='replace')}")

    return {
        "out_mp4": str(out_mp4),
        "frames": len(frame_indices) + fps,
        "duration_sec": (len(frame_indices) + fps) / float(fps),
        "resolution": f"{width}x{height}",
        "toxin_panel_shown": include_toxin,
        "max_T": max_T,
        "summary": res["summary"],
        "equilibria": equilibria,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Render an MP4 video of PopulaModel age density and R/T fields.")
    ap.add_argument("--preset", choices=["typical", "typical_comp", "threshold", "typical_clean", "young_waves"], default="typical", help="Base parameter preset")
    ap.add_argument("--out", type=Path, default=Path("PopulaModel.mp4"), help="Output MP4 file path")
    ap.add_argument("--fps", type=int, default=20, help="Video frames per second (default: 20)")
    ap.add_argument("--frame-stride", type=int, default=1, help="Render every k-th tick (default: 1)")
    ap.add_argument("--show-toxin", choices=["auto", "always", "never"], default="auto", help="Toxin panel display policy")
    ap.add_argument("--title", type=str, default=None, help="Custom video title")
    ap.add_argument("--save-stills", type=Path, default=None, help="Optional directory to save start/mid/end verification PNGs")
    ap.add_argument("--compare-baseline", action="store_true", help="Overlay live unboosted control (lambda=0) behind experimental run")
    # Parameter overrides (default None -> inherit preset)
    ap.add_argument("--mode", choices=["stochastic", "deterministic", "continuum"], default=None)
    ap.add_argument("--sigma", type=int, default=None)
    ap.add_argument("--ticks", type=int, default=None)
    ap.add_argument("--N-init", type=int, default=None)
    ap.add_argument("--R-init", type=float, default=None)
    ap.add_argument("--T-init", type=float, default=None)
    ap.add_argument("--init-age-shape", choices=["natural", "prime", "young", "old"], default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--consume-c", type=float, default=None)
    ap.add_argument("--weibull-kappa", type=float, default=None)
    ap.add_argument("--weibull-eta", type=float, default=None)
    ap.add_argument("--prod-peak", type=float, default=None)
    ap.add_argument("--h-R-max", type=float, default=None)
    ap.add_argument("--rho-surv", type=float, default=None)
    ap.add_argument("--h-R-hill", type=float, default=None)
    ap.add_argument("--boost-start", type=int, default=None)
    ap.add_argument("--boost-amin", type=int, default=None)
    ap.add_argument("--boost-amax", type=int, default=None)
    ap.add_argument("--boost-dur", type=int, default=None)
    ap.add_argument("--boost-cadence", type=int, default=None)
    ap.add_argument("--boost-lambda", type=float, default=None)
    ap.add_argument("--boost-R-hi", type=float, default=None)
    ap.add_argument("--boost-R-lo", type=float, default=None)
    ap.add_argument("--z2-compat", action="store_true")
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    p = preset_params(args.preset)

    for attr in [
        "mode",
        "sigma",
        "ticks",
        "N_init",
        "R_init",
        "T_init",
        "init_age_shape",
        "seed",
        "alpha",
        "consume_c",
        "weibull_kappa",
        "weibull_eta",
        "prod_peak",
        "h_R_max",
        "rho_surv",
        "h_R_hill",
        "boost_start",
        "boost_amin",
        "boost_amax",
        "boost_dur",
        "boost_cadence",
        "boost_lambda",
        "boost_R_hi",
        "boost_R_lo",
    ]:
        val = getattr(args, attr)
        if val is not None:
            setattr(p, attr, val)
    if args.z2_compat:
        p.z2_compat = True

    info = render_video(
        p,
        out_mp4=args.out,
        fps=args.fps,
        frame_stride=args.frame_stride,
        show_toxin=args.show_toxin,
        title=args.title,
        save_stills_dir=args.save_stills,
        compare_baseline=args.compare_baseline,
    )
    s = info["summary"]
    print(f"Rendered: {info['out_mp4']} ({info['resolution']}, {info['frames']} frames, {info['duration_sec']:.1f}s)")
    print(f"Preset: {args.preset} | Toxin panel: {info['toxin_panel_shown']} (max T = {info['max_T']:.4f})")
    print(f"Outcome: N0={s['P_init']:.0f} -> P_final={s['P_final']:.0f} (tail-100: {s['tail100_P_mean']:.1f} +- {s['tail100_P_std']:.1f}), R_final={s['R_final']:.1f}, T_final={s['T_final']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
