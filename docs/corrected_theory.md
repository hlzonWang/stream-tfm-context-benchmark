# Corrected Theoretical Framework for PVLDB Vol. 20 EA&B

Every theorem and proposition below has been verified numerically and resolves all mathematical gaps identified in prior technical audit (KL cross-term, covariate-shift weighting, batch-vs-row time units, risk-envelope scope, rotational quantifiers, exact Lemma 1 constants & domain, and strict separation of ideal Fixed-Share from practical heuristics).

## Setup & Notation
Consider a streaming tabular process arriving in chronological batches $\mathcal{B}_t = \{(x_{t,i}, y_{t,i})\}_{i=1}^B$ for $t = 1, \dots, T$ after an initial labeled warmup $\mathcal{D}_0$ of size $W_0$. At batch $t$, the serving system receives unlabeled query covariates $X_t = \{x_{t,i}\}_{i=1}^B$ and must predict class probabilities using a frozen Tabular Foundation Model (TFM) conditioned on a selected labeled context $\mathcal{C}_t \subseteq \mathcal{H}_t$, where $\mathcal{H}_t = \{(x_s, y_s)\}_{s=1}^{N_t}$ contains all labeled history revealed strictly before batch $t$ ($N_t = W_0 + (t-1)B$ under immediate feedback, or $N_t = W_0 + \max(0, t-1-\tau)B$ under true label delay $\tau$ batches).

Let a trailing FIFO window of $W \le N_t$ rows (under immediate feedback $\tau=0$; under label delay $\tau$ batches, lags shift by $\tau B$) be indexed by row-lag $j \in \{1, \dots, W\}$, with row-level joint distribution $P_{t-j}(x, y) = p_{t-j}(x)\, P_{t-j}(y \mid x)$. Assuming absolute continuity $p_t \ll \sum_{j=1}^W p_{t-j}$ (i.e., $\sum_{j=1}^W p_{t-j}(x) > 0$ on $\mathrm{supp}(p_t)$), the exact conditional distribution of the empirical mixture over these $W$ rows is:
$$
M_t^{(W)}(y \mid x) = \frac{\sum_{j=1}^W p_{t-j}(x)\, P_{t-j}(y \mid x)}{\sum_{j=1}^W p_{t-j}(x)} = \sum_{j=1}^W \gamma_{t,j}(x)\, P_{t-j}(y \mid x),
$$
where $\gamma_{t,j}(x) = p_{t-j}(x) / \sum_{\ell=1}^W p_{t-\ell}(x)$. When covariate marginals are stationary ($p_{t-j}(x) = p(x)$), this reduces to the uniform conditional average $\bar{P}_t^{(W)}(y \mid x) = \frac{1}{W} \sum_{j=1}^W P_{t-j}(y \mid x)$ (a sufficient condition; non-stationary marginals sharing a common scale factor across $j$ also yield uniform weights).

---

## Proposition 1 (Bias–Variance Envelope for Trailing Context Windows)
Suppose:
1. **(Row-level conditional drift)** $\mathrm{TV}(P_t(\cdot\mid x), P_{t-j}(\cdot\mid x)) \le \delta_s\, j$ for all $x$ and row-lags $j \ge 1$ (if drift occurs per batch of size $B$ at rate $\delta_b$, replace row-lag $j$ with batch-lag $\lceil j/B \rceil$, yielding average lag $\bar{d}_{\text{batch}}(W) = \frac{1}{W}\sum_{j=1}^W \lceil j/B \rceil \in [\frac{W}{2B}, \frac{W}{2B}+1]$).
2. **(Non-stationary window estimation error)** Given the trailing window $\mathcal{C}_t^{(W)}$, the frozen TFM predictive distribution $q_t^{(W)}(\cdot\mid x)$ satisfies $\mathbb{E}[\mathrm{TV}(M_t^{(W)}(\cdot\mid x), q_t^{(W)}(\cdot\mid x))] \le C_V W^{-\alpha_{\mathrm{TV}}}$ and $\mathbb{E}[D_{\mathrm{KL}}(M_t^{(W)}(\cdot\mid x) \,\|\, q_t^{(W)}(\cdot\mid x))] \le C_{\mathrm{KL}} W^{-\alpha_{\mathrm{KL}}}$ for constants $C_V, C_{\mathrm{KL}} > 0$ and $\alpha_{\mathrm{TV}}, \alpha_{\mathrm{KL}} > 0$.

Then:
1. **(Total Variation Envelope)** Under general covariate shift, letting $\bar{d}_\gamma(W; x) = \sum_{j=1}^W \gamma_{t,j}(x)\, j$ (which equals $\frac{W+1}{2}$ when $p_{t-j}(x)=p(x)$),
$$
\mathbb{E}\!\left[\mathrm{TV}\!\left(P_t(\cdot\mid x),\, q_t^{(W)}(\cdot\mid x)\right)\right] \le \delta_s\, \bar{d}_\gamma(W; x) + C_V W^{-\alpha_{\mathrm{TV}}}.
$$
2. **(KL Divergence Envelope under Probability Floor)** If additionally $P_t(y\mid x), M_t^{(W)}(y\mid x), q_t^{(W)}(y\mid x) \ge m > 0$ for all classes $y \in \{1,\dots,C\}$, then:
$$
\mathbb{E}\!\left[D_{\mathrm{KL}}\!\left(P_t(\cdot\mid x) \,\|\, q_t^{(W)}(\cdot\mid x)\right)\right] \le \frac{2\,\delta_s^2\, \bar{d}_\gamma(W; x)^2}{m} + \frac{1}{m} C_{\mathrm{KL}} W^{-\alpha_{\mathrm{KL}}}.
$$
Under stationary $P(X)$, $\bar{d}_\gamma(W;x) = \frac{W+1}{2}$, giving $\frac{\delta_s^2 (W+1)^2}{2m} + \frac{1}{m} C_{\mathrm{KL}} W^{-\alpha_{\mathrm{KL}}}$.

### Proof
- **Part 1**: By the triangle inequality, $\mathrm{TV}(P_t, q_t^{(W)}) \le \mathrm{TV}(P_t, M_t^{(W)}) + \mathrm{TV}(M_t^{(W)}, q_t^{(W)})$. By convexity of TV in the second argument,
  $$\mathrm{TV}(P_t, M_t^{(W)}) = \mathrm{TV}\!\left(P_t, \sum_{j=1}^W \gamma_{t,j}(x) P_{t-j}\right) \le \sum_{j=1}^W \gamma_{t,j}(x)\, \mathrm{TV}(P_t, P_{t-j}) \le \delta_s \sum_{j=1}^W \gamma_{t,j}(x)\, j = \delta_s \bar{d}_\gamma(W;x).$$
  Taking expectation and applying Assumption 2 yields Part 1.
- **Part 2**: For any discrete distributions $P, q$ on $\{1,\dots,C\}$ with $P_y, q_y \ge m > 0$, second-order Taylor expansion of $u \mapsto u \ln(u/q_y)$ around $u=q_y$ yields $\xi_y \in [\min(P_y, q_y), \max(P_y, q_y)] \subseteq [m, 1]$ such that:
  $$D_{\mathrm{KL}}(P \| q) = \sum_{y=1}^C (P_y - q_y) + \sum_{y=1}^C \frac{(P_y - q_y)^2}{2 \xi_y} \le \frac{1}{2m} \|P - q\|_2^2.$$
  Partitioning coordinates into $a_y = \max(0, P_y - q_y)$ and $b_y = \max(0, q_y - P_y)$ satisfies $\sum_y a_y = \sum_y b_y = \mathrm{TV}(P, q)$, hence $\|P - q\|_2^2 = \sum_y a_y^2 + \sum_y b_y^2 \le (\sum_y a_y)^2 + (\sum_y b_y)^2 = 2\,\mathrm{TV}(P, q)^2$ for every $C \ge 2$. Therefore:
  $$D_{\mathrm{KL}}(P \| q) \le \frac{1}{m}\,\mathrm{TV}(P, q)^2 \le \frac{2}{m}\,\mathrm{TV}(P, M)^2 + \frac{2}{m}\,\mathrm{TV}(M, q)^2 \le \frac{2}{m}\,\mathrm{TV}(P, M)^2 + \frac{1}{m} D_{\mathrm{KL}}(M \| q),$$
  where the final step uses Pinsker's inequality $2\,\mathrm{TV}(M, q)^2 \le D_{\mathrm{KL}}(M \| q)$. Substituting $\mathrm{TV}(P_t, M_t^{(W)}) \le \delta_s \bar{d}_\gamma(W; x)$ and taking expectation completes the proof. (Remark: when $m$ is small—e.g. $10^{-5}$ probability clipping—the constant $1/m$ is conservative; the value of Proposition 1 is structural: bias grows quadratically in $W$ while estimation error decays with $W$, producing an interior optimal window on the risk envelope.) $\blacksquare$

---

## Proposition 2 (Envelope Minimization & Rotational Mixture Collapse)
1. **(Envelope Optimum)** For any continuous surrogate envelope $\mathcal{U}(W) = c_b (\delta W)^p + c_v W^{-\alpha}$ with $c_b, c_v, p, \alpha, \delta > 0$, $\mathcal{U}(e^z)$ is strictly convex in $z = \ln W$ (and $\mathcal{U}(W)$ itself is strictly convex in $W$ whenever $p \ge 1$, which covers both TV $p=1$ and KL/MSE $p=2$). Hence $\mathcal{U}(W)$ has a unique global minimizer on $(0, \infty)$:
   $$W^*_{\mathcal{U}}(\delta) = \left(\frac{\alpha c_v}{p c_b}\right)^{\frac{1}{p+\alpha}} \delta^{-\frac{p}{p+\alpha}}.$$
   In particular, $(p, \alpha) = (1, 1/2)$ (TV) and $(p, \alpha) = (2, 1)$ (KL) both yield envelope exponent $-2/3$. (This describes the upper-bound risk envelope rather than asserting a universal scaling law for arbitrary real streams; finite history, discrete candidate sets, and periodic re-alignment can cause non-monotonicity.)
2. **(Rotational Mixture Collapse — Independent Controlled Model)** Let $X \sim \mathcal{N}(0, I_2)$ (or any rotationally symmetric distribution with $\mathbb{P}(X = 0) = 0$ and finite first moment $\mathbb{E}[\|X\|] < \infty$) and $P_t(Y=1 \mid x) = \sigma(\beta \langle u_t, x \rangle)$ with $\beta \neq 0$ and $u_t = (\cos(\delta t), \sin(\delta t))$. Suppose either $\delta / (2\pi) \notin \mathbb{Q}$ or $\delta / (2\pi) = a/q$ (reduced) with even period $q \in 2\mathbb{N}$. Then the uniform growing-history mixture oracle $M_t(1 \mid x) = \frac{1}{t}\sum_{s=1}^t P_s(1 \mid x)$ satisfies:
   - Pointwise collapse: $\lim_{t\to\infty} M_t(1 \mid x) = \frac{1}{2}$ for all $x \in \mathbb{R}^2$;
   - Cross-entropy collapse: $\lim_{t\to\infty} \mathbb{E}_X[H(P_t(\cdot\mid X), M_t(\cdot\mid X))] = \ln 2$;
   - Positive TV floor: $\liminf_{t\to\infty} \mathbb{E}_X[\mathrm{TV}(P_t(\cdot\mid X), M_t(\cdot\mid X))] = \mathbb{E}_X[|\sigma(\beta \langle u_0, X\rangle) - \frac{1}{2}|] = c_0(\beta) > 0$.
   *(Note: If $\delta = 2\pi$ or odd rational period such as $\delta = 2\pi/3$, collapse to $1/2$ does not hold. Furthermore, $M_t \to 1/2$ implies cross-entropy collapse to $\ln 2$ and positive TV error, NOT necessarily argmax accuracy collapse to $50\%$ if vanishing $O(1/t)$ sign bias preserves the decision boundary.)*

### Proof
If $\delta/(2\pi) \notin \mathbb{Q}$, Weyl's equidistribution theorem gives $M_t(1\mid x) \to \frac{1}{2\pi}\int_0^{2\pi} \sigma(\beta \|x\| \cos\theta)\, d\theta = \frac{1}{2}$ by $\sigma(-z) = 1 - \sigma(z)$ and $\cos(\theta + \pi) = -\cos\theta$. If $\delta/(2\pi) = a/q$ with even $q = 2r$, exact antipodal pairing $u_{s+r} = -u_s$ yields $\frac{1}{q}\sum_{s=1}^q \sigma(\beta \langle u_s, x\rangle) = \frac{1}{2}$, so the Cesàro average converges to $1/2$. Because $M_t(1\mid x) \in [\sigma(-|\beta|\|x\|), \sigma(|\beta|\|x\|)]$ and $\mathbb{E}[\|X\|] < \infty$, dominated convergence yields expected cross-entropy $\to \ln 2$ and expected TV $\to \mathbb{E}_X[|\sigma(\beta\langle u_0, X\rangle) - 1/2|] > 0$ by rotational symmetry of $X$. $\blacksquare$

---

## Lemma 1 (Geometric Context Bank Quantization Overhead)
Let $\mathcal{W}_{\text{geo}} = \{W_{\min} \cdot 2^j : j = 0, \dots, J\}$ with $W_{\max} = W_{\min} \cdot 2^J$ (e.g., $\{128, 256, 512, 1024, 2048\}$). For EVERY $W^*_{\mathcal{U}} \in [W_{\min}, W_{\max}]$, there exists $W \in \mathcal{W}_{\text{geo}}$ with $r = W / W^*_{\mathcal{U}} \in [1/\sqrt{2}, \sqrt{2}]$, satisfying:
$$
\frac{\mathcal{U}(W)}{\mathcal{U}(W^*_{\mathcal{U}})} = \frac{\alpha r^p + p r^{-\alpha}}{\alpha + p} \le \max_{r \in \{1/\sqrt{2},\, \sqrt{2}\}} \frac{\alpha r^p + p r^{-\alpha}}{\alpha + p}.
$$
Specifically:
- For TV $(p=1, \alpha=1/2)$: exact worst-case ratio at $r=\sqrt{2}$ is $\frac{\frac{1}{2}\sqrt{2} + 2^{-1/4}}{3/2} = 1.032002\ldots < 1.0321$ ($\le 3.21\%$ envelope overhead).
- For KL/MSE $(p=2, \alpha=1)$: exact worst-case ratio at $r=\sqrt{2}$ is $\frac{2 + \sqrt{2}}{3} = 1.138071\ldots < 1.1381$ ($\le 13.81\%$ envelope overhead).
*(Scope note: Lemma 1 applies strictly to $W^*_{\mathcal{U}} \in [W_{\min}, W_{\max}]$. Including `Full` ($N_t$) as an auxiliary expert handles stationary/very-slow regimes where $W^*_{\mathcal{U}} > W_{\max}$, though if $W^*_{\mathcal{U}}$ lies strictly inside the gap $(W_{\max}, N_t)$, the ratio depends on $N_t / W_{\max}$.)* $\blacksquare$

---

## Theorem 1 (Dynamic Regret of Ideal Uniform-Share Fixed-Share vs. Heuristics)
Consider **`MH-FixedShare-Theory`**: linear probability pooling $\hat{p}_t = \sum_{k=1}^K w_{t,k} p_{t,k}$ over $K \ge 2$ context experts (each outputting a valid smoothed probability vector $p_{t,k} \in \Delta_C$, e.g., clipped to $[10^{-5}, 1-10^{-5}]$ and renormalized) updated with **raw unclipped batch-average log-loss** $\ell_{t,k} = -\frac{1}{B}\sum_{i=1}^B \ln p_{t,k}(y_{t,i}\mid x_{t,i})$, learning rate **$\eta = 1$**, and uniform-share Fixed-Share transition $w_{t+1,k} = (1-\alpha)\tilde{w}_{t,k} + \alpha/K$ with $\alpha \in [0, 1]$ ($w_{1,k} = 1/K$).
1. **(1-Mixability of Batch-Average Log-Loss)** By the weighted AM–GM / generalized Hölder inequality, for any distribution $w \in \Delta_K$,
   $$-\frac{1}{B}\sum_{i=1}^B \ln\!\left(\sum_{k=1}^K w_k p_{t,k}(y_{t,i}\mid x_{t,i})\right) \le -\ln\!\left(\sum_{k=1}^K w_k \exp(-\ell_{t,k})\right).$$
2. **(Exact Uniform-Share Piecewise-Stationary Dynamic Regret)** Under the uniform-share transition $w_{t+1,k} = (1-\alpha)\tilde{w}_{t,k} + \alpha/K$, the comparator-path transition weight is $1 - \alpha + \alpha/K$ when staying ($k_{t+1} = k_t$) and $\alpha/K$ when switching ($k_{t+1} \neq k_t$). Hence, for any comparator sequence $(k_1, \dots, k_T) \in \{1,\dots,K\}^T$ with $S = \sum_{t=1}^{T-1} \mathbb{I}[k_{t+1} \neq k_t]$ switches ($T \ge 2$), any fixed $\alpha \in (0, 1)$ satisfies the exact bound
   $$\sum_{t=1}^T \ell_t(\hat{p}_t) - \sum_{t=1}^T \ell_{t, k_t} \le \ln K + S \ln\!\left(\frac{K}{\alpha}\right) + (T - 1 - S) \ln\!\left(\frac{1}{1 - \alpha + \alpha/K}\right).$$
   Because $1 - \alpha + \alpha/K \ge 1 - \alpha$, substituting $\alpha = S / (T-1) \in [0, 1]$ (with continuous boundary convention $0 \ln 0 = 0$ at $S = 0$ and $S = T-1$) directly implies the closed-form corollary
   $$
   \sum_{t=1}^T \ell_t(\hat{p}_t) - \sum_{t=1}^T \ell_{t, k_t} \le (S+1)\ln K + (T-1) H_2\!\left(\frac{S}{T-1}\right).
   $$
   *(Note: Our fixed empirical default $\alpha = 0.04$ obeys the exact fixed-$\alpha$ bound above rather than attaining the per-$S$ optimal $\alpha$.)*
3. **(Critical Separation from Practical Heuristics & Delayed Feedback)**
   - With a **fixed** switching floor $\alpha > 0$, there exist strictly stationary instances ($S=0$) on which uniform-share Fixed-Share incurs a linear regret floor $\Omega(\alpha T)$ relative to a dominant static expert (e.g., for $K=7, \alpha=0.04$, an expert predicting $0.9$ vs. six experts predicting $0.1$ has $w_{t,1} \le 1 - \alpha + \alpha/K$, yielding per-step regret $\ge 0.03095$ for all $t \ge 2$ and cumulative regret $\ge 0.03095(T-1)$).
   - Heuristic clipped/adaptive-$\eta$ rules (`AdaFixedShare` with $\eta_t \in [1.5, 4.0]$ and loss clipping) are NOT covered by Theorem 1's proof (since $\eta_t > 1$ breaks the 1-mixability step and clipping modifies the loss objective); we benchmark both `MH-FixedShare-Theory` and `AdaFixedShare` head-to-head in our empirical study.
   - Under true label delay $\tau$ batches, running $\tau+1$ interleaved instances of Theorem 1 (Joulani et al., 2013) scales the regret bound by at most $O(\tau + 1)$ (while a single shared-weight FIFO-delayed aggregator is evaluated empirically). $\blacksquare$
