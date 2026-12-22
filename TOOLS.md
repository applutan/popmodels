# Tool Reference (`tools/`)

Complete command-line reference and example invocations for all five scripts in `tools/`. Every script supports `-h` / `--help`.

---

## 1. `tools/pop_sim.py` — Core Population Simulator

Pure-stdlib Python 3 simulator implementing the discrete-time $`(P_t, A_t, \mathcal{R}_t, \mathcal{T}_t)`$ dynamics, analytical $`R_0(n) = 1`$ equilibrium root finder, optional $`\mathbb{Z}_2`$-orbit compatibility, Weibull wear-out, resource-scarcity survival, log-concave age-weighted productivity, cohort resource boosts, and autonomous Schmitt-trigger hysteresis.

### CLI Arguments

#### Kinematics & Matching

| Flag | Type | Default | Description |
|---|---|---|---|
| `--M` | `int` | `80` | Maximum integer age $`M`$; age domain is $`\{0, 1, \dots, M\}`$ |
| `--mu1` | `int` | `15` | Lower fertile band bound $`\mu_1`$ |
| `--mu2` | `int` | `45` | Upper fertile band bound $`\mu_2`$ (band width $`W = \mu_2 - \mu_1 + 1`$) |
| `--sigma` | `int` | `2` | Mating tuple arity $`\sigma`$ for pairwise-disjoint $`\sigma`$-matchings |
| `--z2-compat` | `flag` | `False` | Enable free $`\mathbb{Z}_2`$-orbit cross-type mating compatibility (requires `--sigma 2`) |

#### Generative Response & Dilution

| Flag | Type | Default | Description |
|---|---|---|---|
| `--phi-max` | `float` | `0.25` | Maximum generative proportion $`\phi_{\max} \in [0, 1]`$ |
| `--rho-half` | `float` | `1.0` | Half-saturation per-capita resource share $`\rho_{1/2}`$ |
| `--phi-hill` | `float` | `1.0` | Hill exponent $`k`$ in $`\phi(\rho) = \phi_{\max}\,\rho^k / (\rho_{1/2}^k + \rho^k)`$ |
| `--n0` | `float` | `50.0` | Ambient background dilution constant $`n_0 > 0`$ in $`\rho_t = \mathcal{R}_t / (n_t + n_0)`$ |

#### Resource Field ($`\mathcal{R}_t`$) & Age-Weighted Productivity

| Flag | Type | Default | Description |
|---|---|---|---|
| `--R0` | `float` | `0.0` | Resource floor $`\mathcal{R}_0 \ge 0`$ |
| `--delta-R` | `float` | `0.10` | Resource relaxation rate $`\delta_{\mathcal{R}} \in (0, 1]`$ |
| `--alpha` | `float` | `0.15` | Resource re-creation slope $`\alpha`$ in $`r(Y) = \alpha Y / (1 + Y / K_{\mathcal{R}})`$ |
| `--K-R` | `float` | `300.0` | Resource re-creation saturation scale $`K_{\mathcal{R}}`$ |
| `--prod-profile` | `choice` | `flat` | Cohort productivity profile $`w(a)`$: `flat`, `beta` (log-concave), or `gauss` |
| `--prod-peak` | `float` | `38.0` | Peak productivity age $`a_{\mathrm{peak}}`$ for `beta` / `gauss` |
| `--prod-sharpness` | `float` | `6.0` | Sharpness $`p + q`$ (`beta`) or width $`\sigma_w`$ (`gauss`) |
| `--consume-c` | `float` | `0.0` | Per-capita linear resource consumption rate $`c \ge 0`$ in $`-c\,n_t`$ |

#### Toxin Field ($`\mathcal{T}_t`$), Weibull Wear-Out & Scarcity Survival

| Flag | Type | Default | Description |
|---|---|---|---|
| `--T1` | `float` | `1.0` | Lethal toxin ceiling $`\mathcal{T}_1 > 0`$ (where $`h(\mathcal{T}_1) = 1`$) |
| `--delta-T` | `float` | `0.10` | Toxin ambient drift rate $`\delta_{\mathcal{T}} \in (0, 1]`$ |
| `--beta` | `float` | `0.0008` | Toxin scrubbing slope $`\beta`$ in $`s(n) = \beta n / (1 + n / K_{\mathcal{T}})`$ |
| `--K-T` | `float` | `500.0` | Toxin scrubbing saturation scale $`K_{\mathcal{T}}`$ |
| `--h-gamma` | `float` | `2.0` | Toxin hazard exponent $`\gamma`$ in $`h(\mathcal{T}) = (\mathcal{T}/\mathcal{T}_1)^\gamma`$ |
| `--h-R-max` | `float` | `0.0` | Maximum resource-scarcity hazard $`h_{\mathcal{R}}(0)`$ (`0.0` disables scarcity mortality) |
| `--rho-surv` | `float` | `0.05` | Half-saturation resource share $`\rho_{\mathrm{surv}}`$ for survival |
| `--h-R-hill` | `float` | `2.0` | Hill exponent $`m`$ in $`h_{\mathcal{R}}(\rho) = h_{\mathcal{R},\max}\,\rho_{\mathrm{surv}}^m / (\rho_{\mathrm{surv}}^m + \rho^m)`$ |
| `--weibull-kappa` | `float` | `0.0` | Optional discrete Weibull wear-out shape $`\kappa > 0`$ (`0.0` disables wear-out) |
| `--weibull-eta` | `float` | `62.0` | Weibull wear-out scale $`\eta > 0`$ |

#### Cohort Zero-Sum Resource Boost & Schmitt Trigger

| Flag | Type | Default | Description |
|---|---|---|---|
| `--boost-lambda` | `float` | `0.0` | Extra share weight $`\lambda`$ per active boost token (`0.0` = off; multiplier is $`1 + \lambda m_t(a)`$) |
| `--boost-start` | `int` | `200` | Clock tick $`t_{\mathrm{start}}`$ when boosts activate (ignored if `--boost-R-hi > 0`) |
| `--boost-amin` | `int` | `5` | Minimum selectable starting age $`a_{\min}`$ |
| `--boost-amax` | `int` | `74` | Maximum selectable starting age $`a_{\max} < M - \gamma_{\mathrm{dur}}`$ |
| `--boost-dur` | `int` | `5` | Cohort boost tracking duration $`\gamma_{\mathrm{dur}}`$ (ticks) |
| `--boost-cadence` | `int` | `1` | Trigger cadence $`\kappa_{\mathrm{cad}}`$ (ticks between random cohort picks) |
| `--boost-R-hi` | `float` | `0.0` | Schmitt-trigger upper threshold $`\mathcal{R}_{\mathrm{hi}}`$ (`> 0` replaces `--boost-start` clock) |
| `--boost-R-lo` | `float` | `0.0` | Schmitt-trigger lower threshold $`\mathcal{R}_{\mathrm{lo}} < \mathcal{R}_{\mathrm{hi}}`$ |

#### Simulation, Initialisation & Output

| Flag | Type | Default | Description |
|---|---|---|---|
| `--mode` | `choice` | `stochastic` | Dynamics mode: `stochastic`, `deterministic`, or `continuum` |
| `--ticks` | `int` | `400` | Number of clock ticks $`t \in \{0, \dots, T\}`$ |
| `--N-init` | `int` | `500` | Initial population size $`N_0`$ |
| `--R-init` | `float` | `200.0` | Initial resource $`\mathcal{R}_0^{\mathrm{init}}`$ |
| `--T-init` | `float` | `0.05` | Initial toxin $`\mathcal{T}_0^{\mathrm{init}}`$ |
| `--init-age-shape` | `choice` | `natural` | Initial age pyramid: `natural`, `prime`, `young`, or `old` |
| `--seed` | `int` | `42` | PRNG seed for stochastic mode |
| `--format` | `choice` | `markdown` | Stdout format: `markdown`, `json`, or `csv` |
| `--out-dat` | `Path` | `None` | Write time-series PGFPlots `.dat` (`t P S F Pi R T rho phi h Y theta I`) |
| `--out-ages-dat` | `Path` | `None` | Write final standing age profile and tail-100 mean deaths `.dat` |
| `--dat-stride` | `int` | `1` | Row stride for `--out-dat` output |
| `--suite` | `flag` | `False` | Run the full 9-trial benchmark suite and emit all `.dat` files + `suite_summary.json` |
| `--suite-dir` | `Path` | `data` | Output directory for `--suite` |

### Examples

```bash
# 1. Run the 9-trial benchmark suite used in PopulaModel.tex
python3 tools/pop_sim.py --suite --suite-dir data

# 2. Single stochastic run with Z_2 compatibility and JSON output
python3 tools/pop_sim.py --z2-compat --N-init 500 --ticks 400 --format json

# 3. Schmitt-trigger hysteresis rescue of the fatal lambda=80 boost
python3 tools/pop_sim.py \
  --prod-profile beta --prod-peak 38 --prod-sharpness 6 --consume-c 0.11 \
  --alpha 0.40 --K-R 7000 --n0 350 --delta-R 0.08 --phi-max 0.30 --rho-half 0.50 \
  --beta 0.000115 --K-T 3500 --weibull-kappa 3.5 --weibull-eta 62 \
  --h-R-max 0.20 --rho-surv 0.04 --h-R-hill 2.0 \
  --boost-lambda 80 --boost-R-hi 1600 --boost-R-lo 1200 \
  --N-init 4200 --R-init 1200 --T-init 0.08 --ticks 600 --seed 77 \
  --out-dat data/schmitt_cycle.dat --dat-stride 2
```

---

## 2. `tools/phase_scan.py` — Phase-Space Geometry & Sensitivity Scanner

Requires `numpy`. Computes:
1. Local dimensionless log-elasticities $`E_p(Q) = \partial \ln Q / \partial \ln p`$ for $`Q \in \{P^*, P_{\min}, \lvert\lambda_{\max}(J)\rvert\}`$ across four distinct operating regimes (clean baseline, persistent toxin, age-productive Weibull, near-Hopf).
2. Global 14-D Saltelli variance-based Sobol indices ($`S_1`$ and $`S_T`$) for population viability and $`\ln(1 + P^*)`$.
3. Three 2-D Jacobian phase-diagram grids: $`(\mathcal{M}, \Sigma)`$, $`(\delta_{\mathcal{R}}, k)`$, and $`(a_{\mathrm{peak}}, \eta)`$.

### CLI Arguments

| Flag | Type | Default | Description |
|---|---|---|---|
| `--out-dir` | `Path` | `data/phase` | Output directory for `.dat` grids, `sobol_indices.dat`, and `phase_scan_summary.json` |
| `--sobol-n` | `int` | `512` | Base Saltelli sample size $`N`$ (total evaluations $`= N \times (14 + 2)`$) |
| `--grid-n` | `int` | `35` | Resolution per axis for each 2-D phase slice ($`N_{\mathrm{grid}}^2`$ Jacobian checks each) |
| `--format` | `choice` | `markdown` | Stdout summary format: `markdown` or `json` |

### Examples

```bash
# Default scan (8,192 Sobol evals + three 35x35 Jacobian grids; ~22s)
python3 tools/phase_scan.py --out-dir data/phase

# High-resolution scan with JSON stdout
python3 tools/phase_scan.py --out-dir data/phase_hr --sobol-n 1024 --grid-n 50 --format json
```

---

## 3. `tools/boost_ablation.py` — Cohort-Boost Ablation Suite

Requires `numpy`. Runs a fast vectorised multi-seed stochastic ablation (22 cases across cadence $`\kappa_{\mathrm{cad}}`$, random vs. deterministic rotation / fixed age, and age windows $`[a_{\min}, a_{\max}]`$ at fixed $`\lambda`$ and matched diverted share $`f_{\mathrm{div}}`$) on the 600-tick `typical_comp` baseline.

### CLI Arguments

| Flag | Type | Default | Description |
|---|---|---|---|
| `--seeds` | `int ...` | `77 78 79 80 81` | One or more PRNG seeds to average across |
| `--out-json` | `Path` | `None` | Optional JSON summary path; also writes `ablation_{cadence,randomness,age_window}.dat` in the same directory |

### Examples

```bash
# Reproduce Table 3 and Figure 11 (5 seeds = 110 runs; ~2s)
python3 tools/boost_ablation.py --out-json data/boost_ablation.json

# Quick 10-seed robustness check
python3 tools/boost_ablation.py --seeds 1 2 3 4 5 6 7 8 9 10
```

---

## 4. `tools/boost_opt_scan.py` — Exact Continuum Boost Optimality Scanner

Requires `numpy`. Scans both uniform random boosting on $`[5, 74]`$ across $`\lambda \in [0.01, 20]`$ and targeted fixed-age cohort boosting $`[a_0..a_0+\gamma-1]`$ across every starting age $`a_0 \in [0, M-\gamma]`$ to identify where zero-sum redistribution beats the unboosted baseline.

### CLI Arguments

| Flag | Type | Default | Description |
|---|---|---|---|
| `--dur` | `int` | `5` | Cohort boost duration $`\gamma_{\mathrm{dur}}`$ |
| `--baseline` | `choice` | `nice` | Baseline regime: `nice` (convex abundance, $`u^* = 5.21`$) or `threshold` (concave subsistence, $`u^* = 0.924`$) |
| `--out-json` | `Path` | `None` | Optional JSON output path; also exports `opt_{baseline}_rand.dat` and `opt_{baseline}_by_age.dat` |

### Examples

```bash
# Scan convex abundance baseline (PopulaModelNice)
python3 tools/boost_opt_scan.py --baseline nice --out-json data/boost_opt_scan.json

# Scan concave threshold baseline (PopulaModelThreshold)
python3 tools/boost_opt_scan.py --baseline threshold --out-json data/boost_opt_threshold.json
```

---

## 5. `tools/pop_video.py` — HD MP4 Animation Renderer

Requires `matplotlib`, `numpy`, and `ffmpeg`. Renders a 1280×720 H.264 MP4 showing live standing age-cohort density $`\lvert A_t^{-1}(a) \rvert`$ (with fertile band shading, $`w(a)`$, exact continuum equilibrium curve $`x_a^*`$, and gold/red boosted-cohort highlighting) above live time-series panels for $`\lvert P_t \rvert`$, $`\mathcal{R}_t`$, and (when non-zero) $`\mathcal{T}_t`$.

### Presets (`--preset`)

| Preset | Ticks | Description |
|---|---|---|
| `typical` | `300` | Nice-region Weibull + Beta productivity baseline without scarcity mortality ($`P^* = 9186`$) |
| `typical_comp` | `600` | Convex abundance resource-competing baseline (`PopulaModelNice.mp4`, $`P^* = 7707`$) |
| `threshold` | `600` | Concave subsistence-threshold baseline (`PopulaModelThreshold.mp4`, $`P^* = 3356`$) |
| `typical_clean` | `300` | Same as `typical` with $`\mathcal{T}_0^{\mathrm{init}} = 0`$ (auto-hides toxin panel) |
| `young_waves` | `360` | `typical` initialised with `young` pyramid to highlight demographic waves |

### CLI Arguments

| Flag | Type | Default | Description |
|---|---|---|---|
| `--preset` | `choice` | `typical` | Base parameter preset (see table above) |
| `--out` | `Path` | `PopulaModel.mp4` | Output MP4 file path |
| `--fps` | `int` | `20` | Frames per second |
| `--frame-stride` | `int` | `1` | Render every $`k`$-th tick (`2` halves render time for 600-tick runs) |
| `--show-toxin` | `choice` | `auto` | Toxin panel policy: `auto` (show iff $`\max \mathcal{T}_t > 10^{-6}`$), `always`, or `never` |
| `--title` | `str` | `None` | Custom figure title |
| `--save-stills` | `Path` | `None` | Optional directory to save start / mid / end verification PNG stills |
| `--compare-baseline` | `flag` | `False` | Overlay live unboosted control ($`\lambda = 0`$) in translucent grey behind the experimental run |
| Parameter overrides | various | inherit preset | `--mode`, `--sigma`, `--ticks`, `--N-init`, `--R-init`, `--T-init`, `--init-age-shape`, `--seed`, `--alpha`, `--consume-c`, `--weibull-kappa`, `--weibull-eta`, `--prod-peak`, `--h-R-max`, `--rho-surv`, `--h-R-hill`, `--boost-start`, `--boost-amin`, `--boost-amax`, `--boost-dur`, `--boost-cadence`, `--boost-lambda`, `--boost-R-hi`, `--boost-R-lo`, `--z2-compat` |

### Examples

```bash
# Reproduce the Convex Abundance Trio
python3 tools/pop_video.py --preset typical_comp --fps 30 --out PopulaModelNice.mp4

python3 tools/pop_video.py --preset typical_comp --compare-baseline \
  --boost-start 200 --boost-lambda 20 --frame-stride 2 --fps 15 \
  --out PopulaModel_compare_boost20.mp4

python3 tools/pop_video.py --preset typical_comp --compare-baseline \
  --boost-start 200 --boost-lambda 80 --frame-stride 2 --fps 15 \
  --out PopulaModel_compare_boost80.mp4

# Reproduce the Concave Threshold Trio
python3 tools/pop_video.py --preset threshold --frame-stride 2 --fps 15 \
  --out PopulaModelThreshold.mp4

python3 tools/pop_video.py --preset threshold --compare-baseline \
  --boost-start 200 --boost-amin 22 --boost-amax 22 --boost-lambda 0.50 \
  --frame-stride 2 --fps 15 --out PopulaModelThreshold_compare_gain.mp4

python3 tools/pop_video.py --preset threshold --compare-baseline \
  --boost-start 200 --boost-lambda 10.0 --frame-stride 2 --fps 15 \
  --out PopulaModelThreshold_compare_collapse.mp4

# Render an autonomous Schmitt-trigger relaxation cycle (no arbitrary t=200 switch)
python3 tools/pop_video.py --preset typical_comp --compare-baseline \
  --boost-lambda 80 --boost-R-hi 1600 --boost-R-lo 1200 \
  --frame-stride 2 --fps 15 --out PopulaModel_schmitt_cycle.mp4
```
