We want to examine/model the statistical dynamics of a population
of creatures (we need not assume biologicals) over time with minimal
assumptions about their inhabited environment.

### State space

Fix a (large or infinite) ambient set $`X`$—which may optionally carry a
finite group action $`G \curvearrowright X`$—from which individuals are
drawn, and let $`\mathbb{N}_M := \{0, 1, \dots, M\}`$ be the integer age
range. On an integer clock $`t \in \mathbb{N}_0`$, the state consists of:

* a finite active population $`P_t \subseteq X`$ (initialised at size $`\lvert P_0 \rvert = N`$ with a typical 'natural' age distribution)
* an age map $`A_t : P_t \to \mathbb{N}_M`$
* an ambient scalar resource field $`\mathcal{R}_t \in [\mathcal{R}_0, \infty)`$ (with floor $`\mathcal{R}_0 \ge 0`$)
* an ambient scalar toxin field $`\mathcal{T}_t \in [0, \mathcal{T}_1]`$ (with lethal ceiling $`\mathcal{T}_1 > 0`$)

Because $`\mathcal{R}_t`$ and $`\mathcal{T}_t`$ are $`G`$-invariant scalars
(depending only on counts, not individual identities), any underlying
group action $`G \curvearrowright X`$ remains preserved by the dynamics.

### Tick dynamics ($`t \to t+1`$)

#### 1. p-deletion and survivors ($`\Omega_t, S_t`$)

Fix a non-decreasing toxin hazard $`h : [0, \mathcal{T}_1] \to [0, 1]`$
with $`h(0) = 0`$ and $`h(\mathcal{T}_1) = 1`$. Delete all individuals of
maximal age $`M`$ together with a toxin-induced subset
$`\Omega_t^{\mathrm{tox}}`$ comprising a proportion (or independent
per-individual probability) $`h(\mathcal{T}_t)`$ of the remaining
population:

```math
\Omega_t = \{ p \in P_t \mid A_t(p) \ge M \} \cup \Omega_t^{\mathrm{tox}}
```

Let $`S_t := P_t \setminus \Omega_t`$ denote the survivors, of size
$`n_t := \lvert S_t \rvert`$. Notice that $`\mathcal{T}_t = \mathcal{T}_1`$ forces
$`h(\mathcal{T}_t) = 1`$ and hence $`S_t = \emptyset`$. Optionally, a
resource-competition scarcity hazard
$`h_{\mathcal{R}}(\rho_t^{\mathrm{pre}}) = h_{\mathcal{R},\max}\,\frac{\rho_{\mathrm{surv}}^m}{\rho_{\mathrm{surv}}^m + (\rho_t^{\mathrm{pre}})^m}`$
with $`\rho_t^{\mathrm{pre}} := \mathcal{R}_t / (\lvert P_t \rvert + n_0)`$ and an
age-dependent discrete Weibull wear-out hazard may be combined with
$`h(\mathcal{T}_t)`$ via competing risks, giving per-tick survival
$`q(a, \mathcal{T}_t, \rho_t^{\mathrm{pre}}) = (1 - h(\mathcal{T}_t))(1 - h_{\mathcal{R}}(\rho_t^{\mathrm{pre}}))\exp(-[((a+1)/\eta)^\kappa - (a/\eta)^\kappa])`$.

#### 2. Fertile band and matching ($`F_t, \mathcal{M}_t`$)

Fix integer bounds $`0 < \mu_1 \le \mu_2 < M`$ (width
$`W := \mu_2 - \mu_1 + 1`$) and arity $`\sigma \in \mathbb{N}_{\ge 1}`$
(taken to be $`2`$ to get things going). Define the surviving fertile
band by

```math
F_t = \{ p \in S_t \mid \mu_1 \le A_t(p) \le \mu_2 \}
```

Let $`\binom{F_t}{\sigma} := \{ e \subseteq F_t \mid \lvert e \rvert = \sigma \}`$
be the set of unordered $`\sigma`$-element subsets of $`F_t`$ (optionally
restricted to a $`G`$-invariant compatibility relation
$`\mathcal{C} \subseteq \binom{X}{\sigma}`$). To prevent any individual
from mating more than once per tick, form a maximal pairwise-disjoint
$`\sigma`$-matching $`\mathcal{M}_t \subseteq \binom{F_t}{\sigma}`$:

```math
e \cap e' = \emptyset \quad \text{for all distinct } e, e' \in \mathcal{M}_t
```

so $`\lvert \mathcal{M}_t \rvert \le \lfloor \lvert F_t \rvert / \sigma \rfloor`$ (with
equality in the unconstrained case $`\mathcal{C} = \binom{X}{\sigma}`$).

#### 3. Per-capita resource availability and p-addition ($`\Pi_t`$)

Define the automatic (passive-dilution) per-capita resource share

```math
\rho_t := \frac{\mathcal{R}_t}{n_t + n_0}
```

for a fixed positive ambient dilution scale $`n_0 > 0`$. Fix a
non-decreasing generative response $`\phi : [0, \infty) \to [0, \phi_{\max}]`$
with $`\phi(0) < \sigma / W < \phi_{\max} \le 1`$ (for example,
$`\phi(\rho) = \phi_{\max}\frac{\rho}{\rho_{1/2} + \rho}`$ or
$`\phi_{\max}(1 - e^{-\kappa \rho})`$). Select a generating subset
$`\mathcal{G}_t \subseteq \mathcal{M}_t`$ of proportion $`\phi(\rho_t)`$ (either
deterministically with
$`\lvert \mathcal{G}_t \rvert = \lfloor \phi(\rho_t) \lvert \mathcal{M}_t \rvert \rfloor`$, or
stochastically by including each $`e \in \mathcal{M}_t`$ independently
with probability $`\phi(\rho_t)`$), and set

```math
\Pi_t = \mu(\mathcal{G}_t)
```

where $`\mu`$ is an injective 'mating' map assigning each generating
$`\sigma`$-subset $`e \in \mathcal{G}_t`$ a fresh individual
$`\mu(e) \in X \setminus P_t`$ (optionally $`G`$-equivariant).

#### 4. Population and age update ($`P_{t+1}, A_{t+1}`$)

Set

```math
P_{t+1} = S_t \sqcup \Pi_t
```

with $`A_{t+1}(p) = 1 + A_t(p)`$ for $`p \in S_t`$ and $`A_{t+1}(\pi) = 0`$
for $`\pi \in \Pi_t`$. Every survivor $`p \in S_t`$ satisfies
$`A_t(p) \le M - 1`$, so $`A_{t+1}`$ maps $`P_{t+1}`$ back into
$`\mathbb{N}_M`$. Moreover, $`\mathcal{T}_t = \mathcal{T}_1`$ gives
$`S_t = F_t = \Pi_t = \emptyset`$ and hence $`P_{t+1} = \emptyset`$.

#### 5. Field updates ($`\mathcal{R}_{t+1}, \mathcal{T}_{t+1}`$)

Fix relaxation rates $`\delta_{\mathcal{R}}, \delta_{\mathcal{T}} \in (0, 1]`$,
a bounded non-decreasing re-creation function
$`r : \mathbb{R}_{\ge 0} \to \mathbb{R}_{\ge 0}`$ with $`r(0) = 0`$ and
$`r_{\max} := \sup r < \infty`$ (e.g.
$`r(Y) = \frac{\alpha Y}{1 + Y/K_{\mathcal{R}}}`$), a non-decreasing
scrubbing function $`s : \mathbb{N}_0 \to \mathbb{R}_{\ge 0}`$ with
$`s(0) = 0`$ (e.g. $`s(n) = \frac{\beta n}{1 + n/K_{\mathcal{T}}}`$), an
optional log-concave cohort productivity profile
$`w : \mathbb{N}_{M-1} \to [0, 1]`$ (default $`w \equiv 1`$), and an
optional per-capita consumption rate $`c \ge 0`$ (default $`c = 0`$).
Writing $`x_{t,a} := \lvert \{ p \in S_t \mid A_t(p) = a \} \rvert`$ and total
productive output $`Y_t := \sum_{a=0}^{M-1} w(a)\, x_{t,a}`$ (still
strictly $`G`$-invariant since $`G`$ preserves ages):

```math
\mathcal{R}_{t+1} = \max\Big(\mathcal{R}_0,\; \mathcal{R}_t - \delta_{\mathcal{R}}(\mathcal{R}_t - \mathcal{R}_0) + r(Y_t) - c\, n_t\Big)
```

```math
\mathcal{T}_{t+1} = \max\Big(0,\; \mathcal{T}_t + \delta_{\mathcal{T}}(\mathcal{T}_1 - \mathcal{T}_t) - s(n_t)\Big)
```

Both state intervals $`[\mathcal{R}_0, \infty)`$ and $`[0, \mathcal{T}_1]`$
are preserved automatically. When $`P_t = \emptyset`$ ($`n_t = 0`$),
$`\mathcal{R}_t`$ decreases monotonically toward $`\mathcal{R}_0`$ and
$`\mathcal{T}_t`$ increases monotonically toward $`\mathcal{T}_1`$.

### Equilibrium criterion

At a constant steady state $`(n^*, \mathcal{R}^*, \mathcal{T}^*)`$ with
$`\rho^* = \mathcal{R}^* / (n^* + n_0)`$, net lifetime reproduction per
individual is

```math
R_0(\rho^*, \mathcal{T}^*) = \frac{\phi(\rho^*)}{\sigma} \sum_{a = \mu_1}^{\mu_2} \big(1 - h(\mathcal{T}^*)\big)^{a+1}
```

Non-zero equilibria satisfy $`R_0(\rho^*, \mathcal{T}^*) = 1`$. Since
$`\mathcal{R}_t`$ is bounded above by $`\mathcal{R}_0 + r_{\max}/\delta_{\mathcal{R}}`$,
passive dilution forces $`\rho_t \to 0`$ and $`R_0 < 1`$ at large $`n_t`$
(yielding an upper carrying capacity $`N^*`$), while unmaintained toxin
drift toward $`\mathcal{T}_1`$ forces $`R_0 < 1`$ at very small $`n_t`$
(yielding a lower Allee collapse threshold $`N_{\min} < N^*`$).
