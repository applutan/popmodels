# PopulaModel

Abstract, non-biological discrete-time modelling of a finite age-structured set $`P_t \subseteq X`$ coupled to two $`G`$-invariant scalar fields—an ambient resource $`\mathcal{R}_t \in [\mathcal{R}_0, \infty)`$ and an ambient toxin $`\mathcal{T}_t \in [0, \mathcal{T}_1]`$—preserving optional finite group actions $`G \curvearrowright X`$ and requiring no volitional or biological assumptions.

## Contents

- **[PopulaModel.pdf](PopulaModel.pdf)** ([PopulaModel.tex](PopulaModel.tex)) — Full write-up (model specification, exact equilibrium analysis, nine numerical trials, phase-space geometry and 14-D Sobol sensitivity, zero-sum cohort resource-boost experiment and ablation, convex-vs.-concave threshold comparison, and autonomous Schmitt-trigger hysteresis).
- **[props.md](props.md)** — Compact formal specification of the discrete-time state space and tick rules.
- **[TOOLS.md](TOOLS.md)** — Complete CLI argument reference and reproducible usage examples for all five scripts under `tools/`.
- **`tools/`** — Parameterised Python 3 scripts (`pop_sim.py`, `phase_scan.py`, `boost_ablation.py`, `boost_opt_scan.py`, `pop_video.py`).
- **`data/`** — Generated PGFPlots `.dat` trajectories, Sobol indices, 2-D phase slices, and JSON summaries.

## Accompanying Animations (600-tick HD MP4s)

All six animations share $`\sigma = 2`$, $`M = 80`$, Weibull wear-out ($`\kappa = 3.5`$, $`\eta = 62`$), Beta log-concave age-productivity $`w(a)`$ peaking at $`a = 38`$, linear consumption $`c = 0.11`$, and PRNG seed $`77`$.

### Convex Abundance Trio (`typical_comp`, $`u^* = \rho^*/\rho_{\mathrm{surv}} = 5.21`$)

| Animation | Description |
|---|---|
| [PopulaModelNice.mp4](PopulaModelNice.mp4) | Standalone 600-tick nice-region baseline ($`\lambda = 0`$, $`P^* = 7706.6`$, $`\mathcal{R}^* = 1679.6`$, $`\mathcal{T}^* = 0`$) |
| [PopulaModel_compare_boost20.mp4](PopulaModel_compare_boost20.mp4) | Live opacity-overlaid control vs. $`\lambda = 20`$ random cohort boost ($`t \ge 200`$, $`-28.7\%`$ contraction) |
| [PopulaModel_compare_boost80.mp4](PopulaModel_compare_boost80.mp4) | Live opacity-overlaid control vs. $`\lambda = 80`$ random cohort boost (Allee crossing and toxin extinction at $`t = 377`$) |

### Concave Threshold Trio (`threshold`, $`u^* = \rho^*/\rho_{\mathrm{surv}} = 0.924 < u_{\mathrm{infl}} = 0.945`$)

| Animation | Description |
|---|---|
| [PopulaModelThreshold.mp4](PopulaModelThreshold.mp4) | Standalone 600-tick concave-threshold baseline ($`\lambda = 0`$, $`P^* = 3355.7`$, $`\mathcal{R}^* = 1027.7`$, $`\mathcal{T}^* = 0`$) |
| [PopulaModelThreshold_compare_gain.mp4](PopulaModelThreshold_compare_gain.mp4) | Live opacity-overlaid control vs. targeted $`\lambda = 0.50`$ boost on $`[22..26]`$ ($`t \ge 200`$, $`+9\%`$ continuum / $`+10\%`$ stochastic expansion) |
| [PopulaModelThreshold_compare_collapse.mp4](PopulaModelThreshold_compare_collapse.mp4) | Live opacity-overlaid control vs. excessive $`\lambda = 10`$ random cohort boost (overshoot and collapse to $`\emptyset`$) |

## Quick Start

Requirements: Python 3.10+ (`pop_sim.py` uses stdlib only; `phase_scan.py`, `boost_ablation.py`, and `boost_opt_scan.py` require `numpy`; `pop_video.py` requires `matplotlib` and `ffmpeg`).

```bash
# Run the 9-trial benchmark suite
python3 tools/pop_sim.py --suite --suite-dir data

# Compute local elasticities, 14-D Sobol sensitivity, and 2-D Jacobian phase slices
python3 tools/phase_scan.py --out-dir data/phase

# Run the 5-seed cohort-boost ablation study (110 runs)
python3 tools/boost_ablation.py --out-json data/boost_ablation.json

# Scan all target ages and boost weights on both convex and concave baselines
python3 tools/boost_opt_scan.py --baseline nice
python3 tools/boost_opt_scan.py --baseline threshold

# Render a live control-overlaid MP4 animation
python3 tools/pop_video.py --preset typical_comp --compare-baseline \
  --boost-start 200 --boost-lambda 20 --frame-stride 2 --fps 15 \
  --out PopulaModel_compare_boost20.mp4
```

See [TOOLS.md](TOOLS.md) for every CLI flag, default value, and reproduction recipe.
