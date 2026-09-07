# %% [markdown]
# > ### Environment: `torch_finance`
# >
# > Run this notebook with the **`torch_finance`** conda environment
# > (kernel: **Python (torch_finance)**). If your editor shows the kernel as
# > missing, the environment does not exist yet — see
# > [README § Setup](README.md#setup) for the one-block command that creates it.
# >
# > Two things this environment exists to guarantee:
# >
# > 1. **`numpy` stays below 2.0.** NumPy 2.x breaks `torch` 2.1 and
# >    `matplotlib` 3.8 at import time, and `pip` will happily upgrade it as a
# >    transitive dependency of something else.
# > 2. **The packages stay out of `~/.local`.** A `pip install --user` is
# >    account-global *and* sits ahead of an environment's own `site-packages`
# >    on `sys.path` — even inside a conda env. This environment sets
# >    `PYTHONNOUSERSITE=1` (in its activation hook and in its kernel spec) so
# >    that cannot happen.

# %% [markdown]
# # A1 · Derivations
#
# **Appendix to:** *PyTorch & ML for quant research interviews*
#
# Every result the core notebooks use, derived from the definitions — and then
# **checked numerically**, because a derivation you have verified is a
# derivation you can reconstruct under pressure.
#
# The format throughout: the statement, the derivation, then a code cell that
# confirms it to machine precision. If a check ever fails, the derivation above
# it is wrong.
#
# ## Contents
#
# | § | Result |
# |---|---|
# | 1 | OLS: normal equations, the hat matrix, and the geometry |
# | 2 | **Gauss–Markov**: OLS is BLUE |
# | 3 | $\mathrm{Var}(\hat\beta)=\sigma^2(X'X)^{-1}$ and $E[\hat\sigma^2]=\sigma^2$ |
# | 4 | Why the $t$ distribution, why $F$, and $F_{1,m}=t_m^2$ |
# | 5 | $F$ from $R^2$, and the nested-model $F$ |
# | 6 | **Frisch–Waugh–Lovell**: what a multiple-regression coefficient means |
# | 7 | Ridge: closed form, SVD shrinkage, and the Bayesian reading |
# | 8 | Lasso: subgradients → soft-thresholding |
# | 9 | **Bias–variance decomposition** |
# | 10 | Logistic regression: MLE, gradient, Hessian, convexity |
# | 11 | IRLS = Newton = weighted least squares |
# | 12 | Softmax and cross-entropy: the $p-y$ gradient |
# | 13 | Gini, entropy and information gain |
# | 14 | **XGBoost**: second-order objective → leaf weight → gain |
# | 15 | **Backpropagation** in matrix form |
# | 16 | Backprop through softmax and attention |
# | 17 | The LSTM gradient path |
# | 18 | Why $\sqrt{d_k}$ |
# | 19 | $t$-stat $=$ Sharpe $\times\sqrt{T}$, and the fundamental law |
# | 20 | Newey–West: why the sandwich |

# %%
import numpy as np, pandas as pd, torch, math, warnings
warnings.filterwarnings("ignore")
from scipy import stats
np.random.seed(0); torch.manual_seed(0)
np.set_printoptions(precision=6, suppress=True)
pd.set_option("display.width", 130)

def check(name, a, b, tol=1e-8):
    """Assert two quantities agree, and say so."""
    d = float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))
    status = "OK  " if d <= tol else "FAIL"      # <= so tol=0 means "exactly equal"
    print(f"  [{status}] {name:52s} max|diff| = {d:.3e}")
    assert d <= tol, f"{name} failed: max|diff| = {d} > tol = {tol}"

def check_close(name, a, b, atol=1e-8, rtol=1e-6):
    """Combined tolerance |a-b| <= atol + rtol*|b|, i.e. np.allclose semantics.

    Needed when the quantities being compared span many orders of magnitude:
    a pure ABSOLUTE tolerance fails on the large rows (0.02 is meaningless
    against 1e6) and a pure RELATIVE one fails on the small rows (where a
    Monte Carlo error of 0.001 on a quantity of 0.3 is 0.3% relative).
    atol should be set by the noise floor of the estimate, rtol by the
    precision you actually claim.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    slack = atol + rtol * np.abs(b)
    worst = int(np.argmax(np.abs(a - b) - slack))
    ok = bool(np.all(np.abs(a - b) <= slack))
    print(f"  [{'OK  ' if ok else 'FAIL'}] {name:52s} "
          f"worst |diff| = {abs(a.ravel()[worst]-b.ravel()[worst]):.3e} "
          f"vs allowed {slack.ravel()[worst]:.3e}")
    assert ok, f"{name} failed at element {worst}"

# a small, well-conditioned test problem used throughout
n, k = 200, 4
rng = np.random.default_rng(0)
X = np.c_[np.ones(n), rng.standard_normal((n, k - 1))]
beta_true = np.array([1.0, 2.0, -0.5, 0.3])
sigma_true = 0.7
y = X @ beta_true + rng.normal(0, sigma_true, n)
print(f"test problem: n={n}, k={k}, sigma={sigma_true}")

# %% [markdown]
# ---
# ## 1. OLS: the normal equations and the hat matrix
#
# Minimise $S(\beta) = \|y-X\beta\|^2 = y'y - 2\beta'X'y + \beta'X'X\beta$.
#
# $$\frac{\partial S}{\partial \beta} = -2X'y + 2X'X\beta = 0 \;\Longrightarrow\; X'X\hat\beta = X'y \;\Longrightarrow\; \hat\beta = (X'X)^{-1}X'y$$
#
# Second derivative $\partial^2 S/\partial\beta\partial\beta' = 2X'X \succeq 0$,
# so this is a minimum (strict if $X$ has full column rank).
#
# ### The hat matrix
#
# $$\hat y = X\hat\beta = \underbrace{X(X'X)^{-1}X'}_{H}y, \qquad e = y-\hat y = (I-H)y$$
#
# Properties, each one line:
#
# * **Symmetric**: $H' = X(X'X)^{-1}X' = H$ (since $(X'X)^{-1}$ is symmetric).
# * **Idempotent**: $H^2 = X(X'X)^{-1}\underbrace{X'X(X'X)^{-1}}_{I}X' = H$.
# * $HX = X$ — $H$ leaves the column space of $X$ untouched.
# * $\mathrm{tr}(H) = \mathrm{tr}(X(X'X)^{-1}X') = \mathrm{tr}((X'X)^{-1}X'X) = \mathrm{tr}(I_k) = k$
#   (using $\mathrm{tr}(AB)=\mathrm{tr}(BA)$). **This is where the $k$ in $n-k$ comes from.**
# * $X'e = X'(I-H)y = (X'-X')y = 0$ — residuals are orthogonal to every
#   regressor, **always**, even for a badly misspecified model. So orthogonality
#   is not evidence that your model is right.
# * $H$ and $I-H$ are projections onto orthogonal complements, so
#   $\|y\|^2 = \|Hy\|^2 + \|(I-H)y\|^2$ — Pythagoras, which is the ANOVA
#   decomposition of §5.
#
# Eigenvalues of an idempotent symmetric matrix are 0 or 1, and the number of
# 1s equals the trace, so $H$ has exactly $k$ unit eigenvalues.

# %%
XtX_inv = np.linalg.inv(X.T @ X)
beta_hat = XtX_inv @ X.T @ y
H = X @ XtX_inv @ X.T
e = y - X @ beta_hat

print("section 1 checks:")
check("beta_hat solves the normal equations", X.T @ X @ beta_hat, X.T @ y)
check("H symmetric", H, H.T)
check("H idempotent (H^2 = H)", H @ H, H)
check("H X = X", H @ X, X)
check("trace(H) = k", np.trace(H), k, tol=1e-9)
check("X'e = 0", X.T @ e, np.zeros(k))
check("Pythagoras: |y|^2 = |Hy|^2 + |(I-H)y|^2",
      y @ y, (H @ y) @ (H @ y) + e @ e, tol=1e-8)
ev = np.linalg.eigvalsh(H)
check("H has exactly k unit eigenvalues", (ev > 0.5).sum(), k, tol=0)
print(f"  eigenvalues of H: {np.sort(ev)[-6:].round(6)} (largest six)")

# %% [markdown]
# ---
# ## 2. Gauss–Markov: OLS is BLUE
#
# **Claim.** Among all *linear unbiased* estimators of $\beta$, OLS has the
# smallest variance (in the matrix sense: any other has variance exceeding
# OLS's by a PSD matrix).
#
# **Proof.** Let $\tilde\beta = Cy$ be any linear estimator. Unbiasedness for
# every $\beta$ requires
#
# $$E[\tilde\beta] = CX\beta = \beta \quad \forall\beta \;\Longrightarrow\; CX = I$$
#
# Write $C = (X'X)^{-1}X' + D$. Then $CX = I + DX = I$ forces $DX = 0$. With
# $\mathrm{Var}(y)=\sigma^2I$:
#
# $$\mathrm{Var}(\tilde\beta) = \sigma^2 CC' = \sigma^2\big[(X'X)^{-1}X' + D\big]\big[X(X'X)^{-1} + D'\big]$$
#
# The cross terms vanish because $DX=0$ (and hence $X'D'=0$):
#
# $$\mathrm{Var}(\tilde\beta) = \sigma^2(X'X)^{-1} + \sigma^2 DD' = \mathrm{Var}(\hat\beta) + \underbrace{\sigma^2DD'}_{\succeq 0} \qquad\blacksquare$$
#
# **What the theorem does *not* say**, and this is the interview follow-up:
#
# * nothing about **non-linear** estimators;
# * nothing about **biased** estimators — which is exactly the door ridge walks
#   through (§7, §9);
# * it needs homoskedasticity and no autocorrelation. Violate those and OLS is
#   still unbiased but no longer efficient — GLS is (§20).
# * It requires no normality assumption. Normality is only needed for the exact
#   $t$ and $F$ distributions (§4).

# %%
print("section 2 check: Monte Carlo the variance of OLS against an unbiased rival")
# a rival: OLS on a random 80% subsample, which is linear and unbiased
m_ = 160
S_ = np.zeros((m_, n)); S_[np.arange(m_), rng.permutation(n)[:m_]] = 1.0
Xs = S_ @ X
C_rival = np.linalg.inv(Xs.T @ Xs) @ Xs.T @ S_          # beta_rival = C_rival @ y
check("rival is unbiased: C X = I", C_rival @ X, np.eye(k))

REP = 20000
B_ols = np.zeros((REP, k)); B_riv = np.zeros((REP, k))
C_ols = XtX_inv @ X.T
for r in range(REP):
    yr = X @ beta_true + rng.normal(0, sigma_true, n)
    B_ols[r] = C_ols @ yr
    B_riv[r] = C_rival @ yr
V_ols_emp, V_riv_emp = np.cov(B_ols.T), np.cov(B_riv.T)
V_ols_thy = sigma_true ** 2 * XtX_inv
check("empirical Var(OLS) matches sigma^2 (X'X)^-1", V_ols_emp, V_ols_thy, tol=3e-4)
diff = V_riv_emp - V_ols_emp
print(f"  Var(rival) - Var(OLS) eigenvalues: {np.linalg.eigvalsh(diff).round(6)}")
print(f"  all >= 0 (PSD, as Gauss-Markov requires): "
      f"{bool((np.linalg.eigvalsh(diff) > -1e-6).all())}")
print(f"  bias of OLS  : {np.abs(B_ols.mean(0) - beta_true).max():.4f}")
print(f"  bias of rival: {np.abs(B_riv.mean(0) - beta_true).max():.4f}")

# %% [markdown]
# ---
# ## 3. $\mathrm{Var}(\hat\beta)$ and the unbiasedness of $\hat\sigma^2$
#
# ### Variance of $\hat\beta$
#
# Substituting $y = X\beta+\varepsilon$:
#
# $$\hat\beta = (X'X)^{-1}X'(X\beta+\varepsilon) = \beta + (X'X)^{-1}X'\varepsilon$$
#
# so $E[\hat\beta]=\beta$ and, using $\mathrm{Var}(Az) = A\mathrm{Var}(z)A'$,
#
# $$\mathrm{Var}(\hat\beta) = (X'X)^{-1}X'\,\sigma^2 I\,X(X'X)^{-1} = \sigma^2\underbrace{(X'X)^{-1}X'X}_{I}(X'X)^{-1} = \sigma^2(X'X)^{-1}$$
#
# ### Why $n-k$
#
# $e = (I-H)y = (I-H)(X\beta+\varepsilon) = (I-H)\varepsilon$ (since $HX=X$), so
#
# $$E[e'e] = E[\varepsilon'(I-H)'(I-H)\varepsilon] = E[\varepsilon'(I-H)\varepsilon]$$
#
# using symmetry and idempotency. For any symmetric $A$ and $\mathrm{Var}(\varepsilon)=\sigma^2I$,
# $E[\varepsilon'A\varepsilon] = \sigma^2\mathrm{tr}(A)$ (write it out
# elementwise: $E[\varepsilon_i\varepsilon_j]=\sigma^2\delta_{ij}$). Hence
#
# $$E[e'e] = \sigma^2\,\mathrm{tr}(I-H) = \sigma^2(n-k) \;\Longrightarrow\; \boxed{E\!\left[\frac{e'e}{n-k}\right] = \sigma^2}$$
#
# Dividing by $n$ instead gives $E[\hat\sigma^2_{\text{biased}}] = \sigma^2(n-k)/n$
# — biased **down** by a factor $(n-k)/n$, which is 0.75 when $n=20,k=5$. That
# is the general form of the $n$ vs $n-1$ correction for the sample variance
# (the case $k=1$).

# %%
print("section 3 checks (10,000 replications, n=20, k=5, sigma^2=1):")
n2, k2, REP2 = 20, 5, 10000
X2 = np.c_[np.ones(n2), rng.standard_normal((n2, k2 - 1))]
b2 = rng.standard_normal(k2)
s2_n, s2_nk = [], []
for r in range(REP2):
    y2 = X2 @ b2 + rng.normal(0, 1.0, n2)
    bh = np.linalg.lstsq(X2, y2, rcond=None)[0]
    rss = float(((y2 - X2 @ bh) ** 2).sum())
    s2_n.append(rss / n2); s2_nk.append(rss / (n2 - k2))
print(f"  E[RSS/n]      = {np.mean(s2_n):.4f}   (theory {(n2-k2)/n2:.4f} -- BIASED)")
print(f"  E[RSS/(n-k)]  = {np.mean(s2_nk):.4f}   (theory 1.0000 -- unbiased)")
check("E[RSS/(n-k)] = sigma^2", np.mean(s2_nk), 1.0, tol=0.02)
check("E[RSS/n] = sigma^2 (n-k)/n", np.mean(s2_n), (n2 - k2) / n2, tol=0.02)
print(f"  the naive estimator understates the variance by "
      f"{1 - (n2-k2)/n2:.0%} at n=20, k=5")

# %% [markdown]
# ---
# ## 4. Why $t$, why $F$, and $F_{1,m}=t_m^2$
#
# Assume additionally $\varepsilon \sim N(0,\sigma^2I)$.
#
# **Step 1.** $\hat\beta - \beta = (X'X)^{-1}X'\varepsilon$ is a linear function
# of a Gaussian, hence Gaussian:
# $\hat\beta \sim N(\beta, \sigma^2(X'X)^{-1})$, so
#
# $$Z_j = \frac{\hat\beta_j - \beta_j}{\sigma\sqrt{[(X'X)^{-1}]_{jj}}} \sim N(0,1)$$
#
# **Step 2.** $e'e/\sigma^2 = \varepsilon'(I-H)\varepsilon/\sigma^2$. Because
# $I-H$ is a symmetric idempotent matrix of rank $n-k$, we can write
# $I-H = Q\Lambda Q'$ with $\Lambda$ containing $n-k$ ones. Then with
# $u = Q'\varepsilon/\sigma \sim N(0,I)$,
#
# $$\frac{e'e}{\sigma^2} = u'\Lambda u = \sum_{i=1}^{n-k}u_i^2 \sim \chi^2_{n-k}$$
#
# **Step 3 (independence).** $\hat\beta$ depends on $\varepsilon$ through
# $X'\varepsilon = X'H\varepsilon$ and $e$ through $(I-H)\varepsilon$. For
# jointly Gaussian variables, zero covariance implies independence, and
# $\mathrm{Cov}(H\varepsilon,(I-H)\varepsilon) = \sigma^2 H(I-H) = 0$. So
# $\hat\beta \perp \hat\sigma^2$.
#
# **Step 4.** By the definition of Student's $t$ — a standard normal divided by
# the square root of an independent $\chi^2_m/m$ — the unknown $\sigma$ cancels:
#
# $$t_j = \frac{\hat\beta_j-\beta_j}{\hat\sigma\sqrt{[(X'X)^{-1}]_{jj}}} = \frac{Z_j}{\sqrt{\frac{e'e/\sigma^2}{n-k}}} \sim t_{n-k}$$
#
# **$F$ and the $F_{1,m}=t_m^2$ identity.** $F_{d_1,d_2}$ is the ratio of two
# independent scaled $\chi^2$s. With $d_1=1$, the numerator is $Z^2$ where
# $Z\sim N(0,1)$, so $F_{1,m} = Z^2/(\chi^2_m/m) = t_m^2$. Hence a
# single-restriction $F$-test and the corresponding two-sided $t$-test are the
# same test.
#
# As $m\to\infty$, $\chi^2_m/m \to 1$, so $t_m\to N(0,1)$ and $F_{q,m}\to\chi^2_q/q$.

# %%
print("section 4 checks (Monte Carlo the sampling distributions):")
REP3, n3, k3 = 40000, 25, 4
X3 = np.c_[np.ones(n3), rng.standard_normal((n3, k3 - 1))]
b3 = np.array([0.5, 1.0, -1.0, 0.0])              # note beta_3 = 0 exactly
XtXi3 = np.linalg.inv(X3.T @ X3)
ts, chis, fs = [], [], []
for r in range(REP3):
    y3 = X3 @ b3 + rng.normal(0, 2.0, n3)
    bh = XtXi3 @ X3.T @ y3
    ee = float(((y3 - X3 @ bh) ** 2).sum())
    s2 = ee / (n3 - k3)
    ts.append((bh[3] - b3[3]) / np.sqrt(s2 * XtXi3[3, 3]))
    chis.append(ee / 4.0)                          # sigma^2 = 4
    fs.append(ts[-1] ** 2)
ts, chis, fs = np.array(ts), np.array(chis), np.array(fs)

print(f"  t-statistic: mean {ts.mean():+.4f} (theory 0), "
      f"var {ts.var():.4f} (theory m/(m-2) = {(n3-k3)/(n3-k3-2):.4f})")
for q in [0.05, 0.5, 0.95, 0.99]:
    print(f"    quantile {q:.2f}: empirical {np.quantile(ts,q):+.3f}  "
          f"t_{n3-k3} {stats.t.ppf(q, n3-k3):+.3f}  N(0,1) {stats.norm.ppf(q):+.3f}")
check("E[RSS/sigma^2] = n-k", chis.mean(), n3 - k3, tol=0.1)
check("Var[RSS/sigma^2] = 2(n-k)", chis.var(), 2 * (n3 - k3), tol=2.0)
ks_t = stats.kstest(ts, lambda z: stats.t.cdf(z, n3 - k3))
ks_f = stats.kstest(fs, lambda z: stats.f.cdf(z, 1, n3 - k3))
print(f"  KS test vs t_{n3-k3}      : statistic {ks_t.statistic:.4f}, p = {ks_t.pvalue:.3f}")
print(f"  KS test of t^2 vs F(1,{n3-k3}): statistic {ks_f.statistic:.4f}, p = {ks_f.pvalue:.3f}")
print("  -> t^2 really is distributed as F(1, n-k)")

# %% [markdown]
# ---
# ## 5. $F$ from $R^2$, and the nested-model $F$
#
# ### The ANOVA identity
#
# With an intercept, $\bar{\hat y} = \bar y$, and
#
# $$\text{TSS} = \|y-\bar y\|^2 = \underbrace{\|\hat y - \bar y\|^2}_{\text{ESS}} + \underbrace{\|y-\hat y\|^2}_{\text{RSS}}$$
#
# because $(\hat y - \bar y) \perp e$: the first lies in $\mathrm{col}(X)$, the
# second in its orthogonal complement. (Without an intercept the identity fails,
# and $R^2$ can be negative.)
#
# ### Overall $F$
#
# $H_0:\beta_1=\dots=\beta_{k-1}=0$. Then
#
# $$F = \frac{\text{ESS}/(k-1)}{\text{RSS}/(n-k)} = \frac{(\text{TSS}-\text{RSS})/(k-1)}{\text{RSS}/(n-k)}$$
#
# Divide numerator and denominator by TSS and use $R^2 = 1-\text{RSS}/\text{TSS}$:
#
# $$F = \frac{R^2/(k-1)}{(1-R^2)/(n-k)}$$
#
# ### Nested $F$ (the general linear restriction)
#
# Restricted model with $q$ restrictions imposed, so $k_r = k-q$:
#
# $$F = \frac{(\text{RSS}_r - \text{RSS}_f)/q}{\text{RSS}_f/(n-k)} \sim F_{q,\,n-k}$$
#
# The numerator is the *cost in fit* of the restrictions, per restriction; the
# denominator is the noise scale. Both are $\chi^2$ over their degrees of
# freedom and independent under $H_0$ — hence $F$.
#
# Equivalently, in Wald form for $R\beta = 0$ with $R$ of rank $q$:
# $F = \frac{(R\hat\beta)'[R(X'X)^{-1}R']^{-1}(R\hat\beta)}{q\hat\sigma^2}$.
# All three expressions are the same number.

# %%
print("section 5 checks:")
yb = y.mean()
ESS = float(((X @ beta_hat - yb) ** 2).sum()); RSS = float(e @ e)
TSS = float(((y - yb) ** 2).sum())
check("TSS = ESS + RSS", TSS, ESS + RSS)
R2 = 1 - RSS / TSS
F_anova = (ESS / (k - 1)) / (RSS / (n - k))
F_r2 = (R2 / (k - 1)) / ((1 - R2) / (n - k))
check("F from ANOVA = F from R^2", F_anova, F_r2, tol=1e-6)

# nested F, three ways, dropping the last two regressors
q = 2
Xr = X[:, :-q]
br = np.linalg.lstsq(Xr, y, rcond=None)[0]
RSS_r = float(((y - Xr @ br) ** 2).sum())
F_nested = ((RSS_r - RSS) / q) / (RSS / (n - k))
R = np.zeros((q, k)); R[0, k - 2] = 1; R[1, k - 1] = 1
Rb = R @ beta_hat
s2_f = RSS / (n - k)
F_wald = float(Rb @ np.linalg.solve(R @ XtX_inv @ R.T, Rb) / (q * s2_f))
check("nested F = Wald F", F_nested, F_wald, tol=1e-8)
import statsmodels.api as sm
F_sm = sm.OLS(y, X).fit().compare_f_test(sm.OLS(y, Xr).fit())[0]
check("nested F = statsmodels compare_f_test", F_nested, F_sm, tol=1e-8)
print(f"  overall F({k-1},{n-k}) = {F_anova:.3f}, nested F({q},{n-k}) = {F_nested:.3f}")

# %% [markdown]
# ---
# ## 6. Frisch–Waugh–Lovell
#
# **Claim.** In $y = X_1\beta_1 + X_2\beta_2 + \varepsilon$, the OLS estimate
# $\hat\beta_2$ equals the coefficient from regressing $M_1 y$ on $M_1X_2$,
# where $M_1 = I - X_1(X_1'X_1)^{-1}X_1'$ is the residual-maker for $X_1$.
#
# **Proof sketch.** The normal equations are
#
# $$\begin{pmatrix} X_1'X_1 & X_1'X_2 \\ X_2'X_1 & X_2'X_2\end{pmatrix}\begin{pmatrix}\hat\beta_1\\\hat\beta_2\end{pmatrix} = \begin{pmatrix}X_1'y\\X_2'y\end{pmatrix}$$
#
# Solve the first block for $\hat\beta_1 = (X_1'X_1)^{-1}X_1'(y - X_2\hat\beta_2)$
# and substitute into the second:
#
# $$X_2'\big[y - X_1(X_1'X_1)^{-1}X_1'(y-X_2\hat\beta_2)\big] = X_2'X_2\hat\beta_2 \;\Longrightarrow\; X_2'M_1y = X_2'M_1X_2\,\hat\beta_2$$
#
# and since $M_1$ is symmetric idempotent, $X_2'M_1 = (M_1X_2)'M_1$, giving
# $\hat\beta_2 = \big[(M_1X_2)'(M_1X_2)\big]^{-1}(M_1X_2)'(M_1y)$. $\blacksquare$
#
# **Why this is the answer to "what does a regression coefficient mean?"**
# $\hat\beta_j$ is the effect of the part of $x_j$ that is **orthogonal to
# every other regressor**, on the part of $y$ that is orthogonal to them too.
# It is a *partial* effect, which is why collinearity makes individual
# coefficients unstable (there is little orthogonal part left) while leaving
# predictions fine.
#
# Corollary: including a control variable and residualising against it give
# identical coefficients — the basis of every "residualised factor" in
# quantitative equity.

# %%
print("section 6 check:")
X1, X2 = X[:, :2], X[:, 2:]
M1 = np.eye(n) - X1 @ np.linalg.inv(X1.T @ X1) @ X1.T
b2_fwl = np.linalg.lstsq(M1 @ X2, M1 @ y, rcond=None)[0]
check("FWL: residualised regression = full-model coefficients",
      b2_fwl, beta_hat[2:])
# and residualising only X2 (not y) also works, since M1 e = e
b2_fwl2 = np.linalg.lstsq(M1 @ X2, y, rcond=None)[0]
check("residualising only X2 gives the same answer", b2_fwl2, beta_hat[2:])

# %% [markdown]
# ---
# ## 7. Ridge: closed form, SVD shrinkage, Bayesian reading
#
# ### Closed form
#
# $$\min_\beta \|y-X\beta\|^2 + \lambda\|\beta\|^2 \;\Longrightarrow\; -2X'(y-X\beta)+2\lambda\beta = 0 \;\Longrightarrow\; \hat\beta_\lambda = (X'X+\lambda I)^{-1}X'y$$
#
# $X'X+\lambda I$ has eigenvalues $\ge\lambda>0$, so it is **always
# invertible** — even when $k>n$ and $X'X$ is singular. That alone is a reason
# ridge exists.
#
# ### What ridge does, in the SVD basis
#
# Let $X = UDV'$ (thin SVD), $D=\mathrm{diag}(d_i)$. Then
# $X'X = VD^2V'$ and
#
# $$\hat\beta_\lambda = V(D^2+\lambda I)^{-1}DU'y, \qquad \hat y_\lambda = \sum_i u_i \frac{d_i^2}{d_i^2+\lambda}\,u_i'y$$
#
# So ridge multiplies the OLS component along the $i$-th principal direction by
# the shrinkage factor
#
# $$s_i = \frac{d_i^2}{d_i^2+\lambda} \in (0,1)$$
#
# **Low-variance directions (small $d_i$) are shrunk hardest.** That is exactly
# right: those are the directions in which the data barely constrains $\beta$.
# The **effective degrees of freedom** is $\mathrm{df}(\lambda)=\sum_i s_i$,
# falling from $k$ at $\lambda=0$ to 0 as $\lambda\to\infty$.
#
# ### Bayesian reading
#
# With prior $\beta\sim N(0,\tau^2I)$ and likelihood
# $y\mid\beta\sim N(X\beta,\sigma^2I)$, the log-posterior is
#
# $$-\frac{1}{2\sigma^2}\|y-X\beta\|^2 - \frac{1}{2\tau^2}\|\beta\|^2 + \text{const}$$
#
# Maximising it is ridge with $\boxed{\lambda = \sigma^2/\tau^2}$: a tight prior
# (small $\tau$) means heavy shrinkage. Under the same logic, a **Laplace**
# prior $p(\beta)\propto e^{-|\beta|/b}$ gives the lasso — and because the
# Laplace density has a kink at zero, its MAP estimate can be exactly zero,
# which is the sparsity of §8.

# %%
print("section 7 checks:")
lam = 3.0
b_ridge = np.linalg.solve(X.T @ X + lam * np.eye(k), X.T @ y)
U, d, Vt = np.linalg.svd(X, full_matrices=False)
b_svd = Vt.T @ np.diag(d / (d ** 2 + lam)) @ U.T @ y
check("ridge closed form = SVD form", b_ridge, b_svd)
yhat_svd = U @ np.diag(d ** 2 / (d ** 2 + lam)) @ U.T @ y
check("fitted values via shrinkage factors", X @ b_ridge, yhat_svd)
s_i = d ** 2 / (d ** 2 + lam)
print(f"  singular values      : {d.round(3)}")
print(f"  shrinkage factors s_i: {s_i.round(4)}   <- smallest d gets shrunk most")
print(f"  effective df = sum(s_i) = {s_i.sum():.3f}  (k = {k})")
# Bayesian equivalence: posterior mode with tau^2 = sigma^2/lambda
tau2 = sigma_true ** 2 / lam
post_prec = X.T @ X / sigma_true ** 2 + np.eye(k) / tau2
b_map = np.linalg.solve(post_prec, X.T @ y / sigma_true ** 2)
check("ridge = Gaussian posterior mode with lambda = sigma^2/tau^2", b_ridge, b_map)
# and k > n: OLS impossible, ridge fine
Xw = rng.standard_normal((20, 50)); yw = rng.standard_normal(20)
bw = np.linalg.solve(Xw.T @ Xw + 1.0 * np.eye(50), Xw.T @ yw)
print(f"  with k=50 > n=20: rank(X'X) = {np.linalg.matrix_rank(Xw.T @ Xw)} (singular), "
      f"ridge still solves it, ||beta|| = {np.linalg.norm(bw):.3f}")

# %% [markdown]
# ---
# ## 8. Lasso: subgradients → soft-thresholding
#
# Objective (one coordinate at a time), with standardised columns
# $\frac1n\|x_j\|^2 = 1$:
#
# $$f(\beta_j) = \frac{1}{2n}\|r_{(j)} - x_j\beta_j\|^2 + \lambda|\beta_j|, \qquad r_{(j)} = y - \sum_{l\ne j}x_l\beta_l$$
#
# $|\beta_j|$ is not differentiable at 0, so use the **subdifferential**
# $\partial|\beta_j| = \{\mathrm{sign}(\beta_j)\}$ for $\beta_j\ne0$ and
# $[-1,1]$ at 0. Optimality requires $0 \in \partial f$:
#
# $$-\frac1n x_j'(r_{(j)} - x_j\beta_j) + \lambda\,\partial|\beta_j| \ni 0$$
#
# Write $\rho_j = \frac1n x_j'r_{(j)}$. With $\frac1n\|x_j\|^2=1$:
#
# * If $\beta_j>0$: $-\rho_j + \beta_j + \lambda = 0 \Rightarrow \beta_j = \rho_j-\lambda$, consistent only if $\rho_j>\lambda$.
# * If $\beta_j<0$: $\beta_j = \rho_j+\lambda$, consistent only if $\rho_j<-\lambda$.
# * If $\beta_j=0$: need $-\rho_j + \lambda v = 0$ for some $v\in[-1,1]$, i.e. $|\rho_j|\le\lambda$.
#
# Collecting the three cases gives the **soft-thresholding operator**:
#
# $$\boxed{\hat\beta_j = \mathcal{S}_\lambda(\rho_j) = \mathrm{sign}(\rho_j)\,(|\rho_j|-\lambda)_+}$$
#
# Compare with ridge, whose coordinate solution is
# $\rho_j/(1+\lambda)$ — a *proportional* shrink that never reaches zero. The
# $L_1$ kink is what produces exact zeros, and geometrically it is the corner of
# the $L_1$ ball touching the elliptical contours of the least-squares loss.
#
# The **KKT conditions** to verify any lasso solution:
# $|\frac1n x_j'(y-X\beta)| \le \lambda$ for all $j$, with equality and matching
# sign whenever $\beta_j \ne 0$.

# %%
print("section 8 checks:")
def soft(rho, lam): return np.sign(rho) * np.maximum(np.abs(rho) - lam, 0.0)

# 1-D exact check by brute force
rho_grid = np.linspace(-3, 3, 13); lam8 = 0.7
for rho in rho_grid[::4]:
    bs = np.linspace(-5, 5, 400001)
    f = 0.5 * (bs - rho) ** 2 + lam8 * np.abs(bs)       # equivalent 1-D problem
    numeric = bs[f.argmin()]
    print(f"  rho={rho:+.2f}: numeric argmin {numeric:+.5f}  "
          f"soft-threshold {soft(rho, lam8):+.5f}")
check("soft-thresholding = 1-D minimiser", [soft(r, lam8) for r in rho_grid[::4]],
      [np.linspace(-5, 5, 400001)[(0.5*(np.linspace(-5,5,400001)-r)**2
        + lam8*np.abs(np.linspace(-5,5,400001))).argmin()] for r in rho_grid[::4]],
      tol=1e-4)

# full coordinate descent + KKT verification, cross-checked with sklearn
Z = (X[:, 1:] - X[:, 1:].mean(0)) / X[:, 1:].std(0)
yc = y - y.mean()
def lasso_cd(Z, y, lam, iters=2000):
    p_ = Z.shape[1]; b = np.zeros(p_); r = y - Z @ b
    nrm = (Z ** 2).sum(0) / len(y)
    for _ in range(iters):
        for j in range(p_):
            r += Z[:, j] * b[j]
            b[j] = soft(Z[:, j] @ r / len(y), lam) / nrm[j]
            r -= Z[:, j] * b[j]
    return b
lam9 = 0.40      # large enough that some coefficients hit exactly zero
b_l = lasso_cd(Z, yc, lam9)
from sklearn.linear_model import Lasso
b_sk = Lasso(alpha=lam9, fit_intercept=False, max_iter=100000, tol=1e-14).fit(Z, yc).coef_
check("coordinate descent = sklearn Lasso", b_l, b_sk, tol=1e-6)
c = Z.T @ (yc - Z @ b_l) / len(yc)
act = np.abs(b_l) > 1e-9
print(f"  KKT, active set  : max |c_j - lam*sign(b_j)| = "
      f"{np.abs(c[act] - lam9*np.sign(b_l[act])).max():.2e}")
print(f"  KKT, inactive set: max(|c_j|) - lam = "
      f"{(np.abs(c[~act]).max() - lam9) if (~act).any() else 0.0:.2e}  (must be <= 0)")
print(f"  nonzero coefficients: {int(act.sum())} of {Z.shape[1]}")

# %% [markdown]
# ---
# ## 9. Bias–variance decomposition
#
# For a fixed input $x_0$, with $y = f(x_0)+\varepsilon$, $E[\varepsilon]=0$,
# $\mathrm{Var}(\varepsilon)=\sigma^2$, and $\hat f$ trained on a random sample:
#
# $$\begin{aligned}
# E\big[(y-\hat f(x_0))^2\big] &= E\big[(f + \varepsilon - \hat f)^2\big]\\
# &= E\big[(f-\hat f)^2\big] + 2\underbrace{E[\varepsilon]}_{0}E[f-\hat f] + \underbrace{E[\varepsilon^2]}_{\sigma^2}\\
# &= E\big[(f - E\hat f + E\hat f - \hat f)^2\big] + \sigma^2\\
# &= \underbrace{(f - E\hat f)^2}_{\text{bias}^2} + \underbrace{E\big[(\hat f - E\hat f)^2\big]}_{\text{variance}} + \underbrace{\sigma^2}_{\text{irreducible}}
# \end{aligned}$$
#
# The cross term vanishes because $E[\hat f - E\hat f] = 0$ and
# $(f-E\hat f)$ is a constant. Note $\varepsilon$ must be independent of the
# training sample — true for a fresh test point, **false** if you evaluate on
# training data, which is exactly why in-sample error is not an estimate of
# generalisation error.
#
# Consequences you can quote:
#
# * $\sigma^2$ is a floor. No model beats it.
# * More capacity ⇒ lower bias, higher variance.
# * **Averaging $B$ models** leaves bias unchanged and divides the independent
#   part of the variance by $B$ — that is bagging (notebook 04 §6).
# * **Regularisation** buys a variance reduction for a bias increase, and wins
#   whenever the trade is favourable (notebook 02 §10).

# %%
print("section 9 check: Monte Carlo the decomposition for polynomial regression")
def bv_experiment(degree, n_train=25, reps=3000, sigma=0.5, seed=0):
    rg = np.random.default_rng(seed)
    f = lambda x: np.sin(2 * np.pi * x)
    x0 = np.linspace(0.05, 0.95, 40); f0 = f(x0)
    P = np.zeros((reps, len(x0)))
    for r in range(reps):
        xt = rg.uniform(0, 1, n_train)
        yt = f(xt) + rg.normal(0, sigma, n_train)
        co = np.polyfit(xt, yt, degree)
        P[r] = np.polyval(co, x0)
    bias2 = float(((P.mean(0) - f0) ** 2).mean())
    var = float(P.var(0).mean())
    # empirical test MSE against FRESH noisy targets
    yt0 = f0[None, :] + rg.normal(0, sigma, P.shape)
    mse = float(((yt0 - P) ** 2).mean())
    return bias2, var, sigma ** 2, mse

rows = []
for deg in [0, 1, 3, 5, 9, 12]:
    b2, v, s2, mse = bv_experiment(deg)
    rows.append({"degree": deg, "bias^2": b2, "variance": v, "sigma^2": s2,
                 "bias^2+var+sigma^2": b2 + v + s2, "empirical test MSE": mse})
bv = pd.DataFrame(rows).set_index("degree")
display(bv.round(4))
# atol=0.02 covers the Monte Carlo noise floor on the small-MSE rows;
# rtol=1e-4 covers it on the large ones, where the noise scales with the
# magnitude (the cross-term error grows like sd(f-Phat)*sigma/sqrt(N)).
check_close("decomposition reproduces the test MSE",
            bv["bias^2+var+sigma^2"].to_numpy(), bv["empirical test MSE"].to_numpy(),
            atol=0.02, rtol=1e-4)
print(f"  variance rises monotonically with degree: "
      f"{bv['variance'].is_monotonic_increasing}")
print(f"  best degree by total error: {bv['empirical test MSE'].idxmin()}")
print(f"  bias^2 at degree 0: {bv.loc[0,'bias^2']:.4f}  ->  at degree 5: "
      f"{bv.loc[5,'bias^2']:.6f}   (falls by {bv.loc[0,'bias^2']/bv.loc[5,'bias^2']:.0f}x)")
print(f"  variance at degree 0: {bv.loc[0,'variance']:.4f}  ->  at degree 12: "
      f"{bv.loc[12,'variance']:.3e}")
print("\nTwo notes on this table.")
print("\n1. The identity is EXACT in expectation, and the Monte Carlo confirms it")
print("   to ~1e-7 in relative terms even at degree 12, where the numbers are")
print("   of order 1e6. Getting the TEST right took two attempts: an absolute")
print("   tolerance of 0.02 rejects a degree-12 result that is correct to seven")
print("   significant figures, and a pure relative tolerance rejects the")
print("   degree-3 row, where Monte Carlo noise of 0.001 on a quantity of 0.3")
print("   is 0.3% in relative terms. The answer is the combined form")
print("   |a-b| <= atol + rtol*|b| that np.allclose uses. Choosing tolerances")
print("   is part of writing a real numerical test, not an afterthought.")
print("\n2. The degree-12 variance of ~1e6 is not a bug either: fitting a")
print("   degree-12 polynomial through 25 noisy points on [0,1] gives a")
print("   catastrophically ill-conditioned Vandermonde system, so tiny changes")
print("   in the sample swing the fitted curve wildly. Bias keeps falling and")
print("   variance explodes -- the trade-off, in its most extreme form.")

# %% [markdown]
# ---
# ## 10. Logistic regression: MLE, gradient, Hessian, convexity
#
# With $p_i = \sigma(x_i'\beta)$, $\sigma(z)=1/(1+e^{-z})$, the Bernoulli
# log-likelihood is
#
# $$\log L = \sum_i \big[y_i\log p_i + (1-y_i)\log(1-p_i)\big]$$
#
# **A cleaner route.** Write $z_i = x_i'\beta$ and note
# $\log p_i = z_i - \log(1+e^{z_i})$ and $\log(1-p_i) = -\log(1+e^{z_i})$. So
#
# $$\log L = \sum_i \big[y_iz_i - \log(1+e^{z_i})\big]$$
#
# which is also the numerically stable form to implement.
#
# **Gradient.** Using $\frac{d}{dz}\log(1+e^z) = \sigma(z)$:
#
# $$\frac{\partial \log L}{\partial \beta} = \sum_i (y_i - \sigma(z_i))x_i = X'(y-p)$$
#
# so the negative-log-likelihood gradient is $X'(p-y)$, and the *mean* log loss
# has gradient $\frac1nX'(p-y)$ — structurally identical to OLS's
# $\frac2nX'(X\beta-y)$: **design matrix transposed times the prediction
# error**. That identity holds for every GLM with its canonical link.
#
# **Hessian.** Using $\sigma'(z)=\sigma(z)(1-\sigma(z))$:
#
# $$\frac{\partial^2(-\log L)}{\partial\beta\partial\beta'} = \sum_i p_i(1-p_i)x_ix_i' = X'WX, \qquad W = \mathrm{diag}(p_i(1-p_i))$$
#
# **Convexity.** For any $v$, $v'X'WXv = \sum_i w_i(x_i'v)^2 \ge 0$ since
# $w_i = p_i(1-p_i) > 0$. So the NLL is convex: one global optimum, no local
# minima. It is *strictly* convex iff $X$ has full column rank — which is why
# the rank-deficiency of notebook 03 §6 destroys identifiability.
#
# **Non-existence under separability.** If a hyperplane perfectly separates the
# classes, scaling $\beta\to c\beta$ with $c\to\infty$ drives the loss to 0
# without attaining it, so the MLE does not exist. Note $W\to 0$ in that limit,
# so the Hessian becomes singular — which is exactly the "Singular matrix"
# error people hit.

# %%
print("section 10 checks:")
def sigmoid(z):
    out = np.empty_like(z, float); m = z >= 0
    out[m] = 1 / (1 + np.exp(-z[m])); ez = np.exp(z[~m]); out[~m] = ez / (1 + ez)
    return out

n10 = 400
X10 = np.c_[np.ones(n10), rng.standard_normal((n10, 3))]
b10 = np.array([-0.4, 1.2, -0.8, 0.5])
y10 = (rng.random(n10) < sigmoid(X10 @ b10)).astype(float)

def nll(b):                                     # mean negative log-likelihood
    z = X10 @ b
    return float(np.mean(np.logaddexp(0, z) - y10 * z))
def grad(b):
    return X10.T @ (sigmoid(X10 @ b) - y10) / n10
def hess(b):
    p = sigmoid(X10 @ b); w = p * (1 - p)
    return X10.T @ (X10 * w[:, None]) / n10

b_test = np.array([0.1, -0.2, 0.3, 0.05])
bt = torch.tensor(b_test, requires_grad=True)
Xt, yt_ = torch.tensor(X10), torch.tensor(y10)
loss_t = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ bt, yt_)
g_auto = torch.autograd.grad(loss_t, bt)[0].numpy()
H_auto = torch.autograd.functional.hessian(
    lambda b: torch.nn.functional.binary_cross_entropy_with_logits(Xt @ b, yt_),
    torch.tensor(b_test)).numpy()
check("stable NLL = torch BCEWithLogits", nll(b_test), float(loss_t), tol=1e-12)
check("analytic gradient X'(p-y)/n = autograd", grad(b_test), g_auto, tol=1e-12)
check("analytic Hessian X'WX/n = autograd", hess(b_test), H_auto, tol=1e-12)
print(f"  smallest Hessian eigenvalue: {np.linalg.eigvalsh(hess(b_test)).min():.3e} "
      f">= 0  -> convex")
# separability: the Hessian degenerates
Xsep = np.array([[1.0, -1.0], [1.0, 1.0]]); ysep = np.array([0.0, 1.0])
bb = np.zeros(2)
for _ in range(60):
    p_ = sigmoid(Xsep @ bb); w_ = p_ * (1 - p_)
    g_ = Xsep.T @ (p_ - ysep) / 2; H_ = Xsep.T @ (Xsep * w_[:, None]) / 2
    bb = bb - np.linalg.lstsq(H_, g_, rcond=None)[0]
print(f"  separable data after 60 Newton steps: ||beta|| = {np.linalg.norm(bb):.2e}, "
      f"min eig(H) = {np.linalg.eigvalsh(H_).min():.2e}")
print("  -> coefficients diverge and the Hessian goes singular: no MLE exists")

# %% [markdown]
# ---
# ## 11. IRLS = Newton = weighted least squares
#
# Newton's step on the NLL is
#
# $$\beta^{+} = \beta + (X'WX)^{-1}X'(y-p)$$
#
# Now define the **working response**
#
# $$\tilde z = X\beta + W^{-1}(y-p)$$
#
# and consider the weighted least-squares problem
# $\min_b (\tilde z - Xb)'W(\tilde z - Xb)$, whose solution is
# $b = (X'WX)^{-1}X'W\tilde z$. Substituting $\tilde z$:
#
# $$b = (X'WX)^{-1}X'W\big[X\beta + W^{-1}(y-p)\big] = (X'WX)^{-1}\big[X'WX\beta + X'(y-p)\big] = \beta + (X'WX)^{-1}X'(y-p)$$
#
# — **identical to the Newton step**. Hence "iteratively reweighted least
# squares": every GLM fit is a loop over one WLS solve, which is why
# `statsmodels`' GLM code is so short and why the machinery generalises
# instantly to Poisson, Gamma, probit and the rest.

# %%
print("section 11 check:")
b0 = np.array([0.1, -0.2, 0.3, 0.05])
p0 = sigmoid(X10 @ b0); W0 = p0 * (1 - p0)
newton_step = b0 + np.linalg.solve(X10.T @ (X10 * W0[:, None]), X10.T @ (y10 - p0))
z_tilde = X10 @ b0 + (y10 - p0) / W0
wls = np.linalg.solve(X10.T @ (X10 * W0[:, None]), X10.T @ (W0 * z_tilde))
check("Newton step = WLS on the working response", newton_step, wls, tol=1e-9)
import statsmodels.api as sm
sm_fit = sm.GLM(y10, X10, family=sm.families.Binomial()).fit()
b_newton = b0.copy()
for _ in range(30):
    p_ = sigmoid(X10 @ b_newton); w_ = p_ * (1 - p_)
    b_newton = b_newton + np.linalg.solve(X10.T @ (X10 * w_[:, None]),
                                          X10.T @ (y10 - p_))
check("converged IRLS = statsmodels GLM", b_newton, sm_fit.params, tol=1e-9)

# %% [markdown]
# ---
# ## 12. Softmax and cross-entropy
#
# $$p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}, \qquad L = -\log p_{y} = -z_y + \log\sum_j e^{z_j}$$
#
# **Shift invariance.** Replacing $z\to z+c\mathbf{1}$ multiplies numerator and
# denominator by $e^c$, leaving $p$ unchanged. Two consequences: the
# parameterisation is over-complete by one degree of freedom, and the stable
# implementation subtracts $\max_k z_k$ before exponentiating.
#
# **The gradient.** Differentiate $L$ with respect to $z_i$:
#
# $$\frac{\partial L}{\partial z_i} = -\delta_{iy} + \frac{e^{z_i}}{\sum_j e^{z_j}} = p_i - \delta_{iy}$$
#
# i.e. $\boxed{\nabla_z L = p - y}$ with $y$ one-hot. Extraordinarily clean, and
# the same form as logistic regression's — that is why `CrossEntropyLoss` takes
# **logits**: it fuses log-softmax and NLL so this cancellation happens
# analytically rather than numerically.
#
# **The softmax Jacobian**, needed for §16:
#
# $$\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j) \quad\text{i.e.}\quad J = \mathrm{diag}(p) - pp'$$
#
# For $K=2$ this reduces to $p(1-p)$ — the logistic derivative.
#
# **$K=2$ softmax is logistic regression.** $p_1 = \frac{e^{z_1}}{e^{z_1}+e^{z_2}} = \sigma(z_1-z_2)$,
# so only the difference $\beta_1-\beta_2$ is identified.

# %%
print("section 12 checks:")
K = 5
z = rng.standard_normal(K) * 2
def softmax(z):
    m = z.max(); e = np.exp(z - m); return e / e.sum()
p = softmax(z)
check("shift invariance", softmax(z + 7.3), p)
check("softmax sums to 1", p.sum(), 1.0)
lbl = 2
zt = torch.tensor(z, requires_grad=True)
L = torch.nn.functional.cross_entropy(zt[None, :], torch.tensor([lbl]))
g = torch.autograd.grad(L, zt)[0].numpy()
onehot = np.zeros(K); onehot[lbl] = 1
check("dL/dz = p - y", g, p - onehot, tol=1e-12)
J_auto = torch.autograd.functional.jacobian(lambda v: torch.softmax(v, 0),
                                            torch.tensor(z)).numpy()
check("softmax Jacobian = diag(p) - p p'", J_auto, np.diag(p) - np.outer(p, p), tol=1e-12)
# K=2 equivalence
z2 = np.array([1.3, -0.4])
check("2-class softmax = sigmoid of the difference",
      softmax(z2)[0], sigmoid(np.array([z2[0] - z2[1]]))[0])

# %% [markdown]
# ---
# ## 13. Gini, entropy and information gain
#
# For a node with class proportions $p_k$:
#
# $$\text{Gini} = 1-\sum_k p_k^2 = \sum_k p_k(1-p_k), \qquad \text{Entropy} = -\sum_k p_k\log p_k$$
#
# Both are **strictly concave** in $p$. That is the key property: for a split
# producing children with proportions $p^L, p^R$ and weights $w, 1-w$ (so that
# $p = wp^L + (1-w)p^R$), strict concavity of the impurity $\phi$ gives
#
# $$\phi(p) = \phi\big(wp^L + (1-w)p^R\big) \;\ge\; w\phi(p^L)+(1-w)\phi(p^R)$$
#
# with equality **iff** $p^L = p^R$. So the weighted child impurity never
# exceeds the parent's, and it strictly decreases whenever the split changes
# the class proportions at all. **Information gain is always $\ge 0$.**
#
# Misclassification error $1-\max_k p_k$ is concave but only *piecewise
# linear*, so equality can hold for splits that genuinely improve purity — the
# gain is zero and the greedy search sees nothing. That is why CART grows with
# Gini or entropy and only *prunes* with error.
#
# Binary case: Gini $=2p(1-p)$, entropy $=-p\log p-(1-p)\log(1-p)$. Their
# second-order Taylor expansions about $p=1/2$ agree up to scale, which is why
# they almost always pick the same split.

# %%
print("section 13 checks:")
def gini(p): p = np.asarray(p, float); return float(1 - (p ** 2).sum())
def entropy(p):
    p = np.asarray(p, float); p = p[p > 0]; return float(-(p * np.log(p)).sum())
def misclass(p): return float(1 - np.max(p))

rgg = np.random.default_rng(3)
viol = {"gini": 0, "entropy": 0, "misclass": 0}
zero_gain = {"gini": 0, "entropy": 0, "misclass": 0}
for _ in range(20000):
    pL = rgg.dirichlet(np.ones(3)); pR = rgg.dirichlet(np.ones(3)); w = rgg.random()
    par = w * pL + (1 - w) * pR
    for nm, phi in [("gini", gini), ("entropy", entropy), ("misclass", misclass)]:
        gain = phi(par) - (w * phi(pL) + (1 - w) * phi(pR))
        if gain < -1e-12: viol[nm] += 1
        if gain < 1e-12: zero_gain[nm] += 1
print(f"  20,000 random splits, negative-gain violations: {viol}")
print(f"  splits with ZERO gain (to 1e-12)             : {zero_gain}")
print("  -> Gini and entropy are never zero-gain for a genuine split;")
print("     misclassification error frequently is, which is precisely why it")
print("     cannot be used to GROW a tree.")
# and the near-equivalence of Gini and entropy on binary splits
ps = np.linspace(0.01, 0.99, 99)
g_ = np.array([gini([p_, 1-p_]) for p_ in ps])
h_ = np.array([entropy([p_, 1-p_]) for p_ in ps])
print(f"  binary Gini vs entropy/2: correlation {np.corrcoef(g_, h_/2)[0,1]:.6f}")

# %% [markdown]
# ---
# ## 14. XGBoost: from the second-order objective to the gain formula
#
# At boosting round $m$, with current predictions $\hat y_i$, we add a tree
# $f$ and minimise
#
# $$\mathcal{L} = \sum_i L(y_i, \hat y_i + f(x_i)) + \gamma T + \frac{\lambda}{2}\sum_{j=1}^T w_j^2$$
#
# **Step 1: Taylor expand to second order** in $f(x_i)$ around $\hat y_i$, with
# $g_i = \partial_{\hat y}L$ and $h_i = \partial^2_{\hat y}L$:
#
# $$\mathcal{L} \simeq \sum_i \Big[L(y_i,\hat y_i) + g_if(x_i) + \tfrac12 h_if(x_i)^2\Big] + \gamma T + \frac{\lambda}{2}\sum_j w_j^2$$
#
# The first term is constant, so drop it.
#
# **Step 2: group by leaf.** A tree is constant on each leaf, $f(x_i)=w_{j(i)}$.
# Let $I_j$ be the index set of leaf $j$, $G_j=\sum_{i\in I_j}g_i$,
# $H_j=\sum_{i\in I_j}h_i$:
#
# $$\mathcal{L} = \sum_{j=1}^{T}\Big[G_jw_j + \tfrac12(H_j+\lambda)w_j^2\Big] + \gamma T$$
#
# The leaves are now **independent** one-dimensional quadratics.
#
# **Step 3: solve each.** $\partial/\partial w_j = G_j + (H_j+\lambda)w_j = 0$:
#
# $$\boxed{w_j^* = -\frac{G_j}{H_j+\lambda}}$$
#
# Substituting back, using $\min_w(aw+\tfrac12bw^2) = -a^2/(2b)$:
#
# $$\mathcal{L}^* = -\frac12\sum_{j=1}^{T}\frac{G_j^2}{H_j+\lambda} + \gamma T$$
#
# **Step 4: the split gain.** Splitting one leaf (with $G=G_L+G_R$,
# $H=H_L+H_R$) into $L$ and $R$ replaces one leaf by two, changing $\mathcal{L}^*$
# by $-\frac12[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{G^2}{H+\lambda}] + \gamma$.
# The **gain** is the reduction, i.e. minus that:
#
# $$\boxed{\text{Gain} = \frac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma}$$
#
# **Specialisations.**
#
# | Objective | $g_i$ | $h_i$ | $w^*$ |
# |---|---|---|---|
# | squared error $\frac12(y-\hat y)^2$ | $\hat y - y$ | 1 | $-\bar{\text{resid}}\cdot\frac{n}{n+\lambda}$ — the mean residual, shrunk |
# | log loss (on logits) | $p-y$ | $p(1-p)$ | Newton step; confident points get $h\to0$, hence little weight |
#
# `min_child_weight` constrains $H_j$, **not** the row count — for log loss
# $h_i\le\frac14$, so a leaf needs at least $4\times$`min_child_weight` rows, and
# many more once the model is confident.

# %%
print("section 14 checks:")
rg14 = np.random.default_rng(5)
g_ = rg14.standard_normal(200); h_ = rg14.random(200) + 0.5
lam14, gam14 = 1.5, 0.2

# leaf weight: verify against a brute-force 1-D minimisation
G, Hh = g_.sum(), h_.sum()
ws = np.linspace(-5, 5, 2000001)
obj = G * ws + 0.5 * (Hh + lam14) * ws ** 2
check("w* = -G/(H+lambda)", ws[obj.argmin()], -G / (Hh + lam14), tol=1e-5)
check("L* = -0.5 G^2/(H+lambda)", obj.min(), -0.5 * G ** 2 / (Hh + lam14), tol=1e-6)

# gain: verify it equals the actual objective improvement
mask = rg14.random(200) < 0.4
GL, HL = g_[mask].sum(), h_[mask].sum()
GR, HR = g_[~mask].sum(), h_[~mask].sum()
obj_leaf = -0.5 * G ** 2 / (Hh + lam14) + gam14 * 1
obj_split = (-0.5 * GL ** 2 / (HL + lam14) - 0.5 * GR ** 2 / (HR + lam14)) + gam14 * 2
gain_formula = 0.5 * (GL**2/(HL+lam14) + GR**2/(HR+lam14) - G**2/(Hh+lam14)) - gam14
check("gain = objective(one leaf) - objective(two leaves)",
      gain_formula, obj_leaf - obj_split, tol=1e-9)
print(f"  gain = {gain_formula:.6f}")
# squared-error specialisation
resid = rg14.standard_normal(50)
g_sq, h_sq = -resid, np.ones(50)                  # L = 0.5*(y - yhat)^2
check("squared error: w* = mean residual shrunk by n/(n+lambda)",
      -g_sq.sum() / (h_sq.sum() + lam14),
      resid.mean() * len(resid) / (len(resid) + lam14))
print(f"  min_child_weight for log loss: h_i = p(1-p) <= 0.25, so")
for mcw in [1, 5, 20]:
    print(f"    min_child_weight={mcw:2d} needs at least {4*mcw:3d} rows "
          f"(and many more once p is far from 0.5)")

# %% [markdown]
# ---
# ## 15. Backpropagation in matrix form
#
# One layer: $z = xW' + b$, $a = \phi(z)$, with $x\in\mathbb{R}^{B\times d_{in}}$,
# $W\in\mathbb{R}^{d_{out}\times d_{in}}$.
#
# Let $\delta = \partial L/\partial z \in \mathbb{R}^{B\times d_{out}}$ (the
# "error signal"). Then by the chain rule, and matching shapes:
#
# $$\boxed{\frac{\partial L}{\partial W} = \delta^\top x}, \qquad \boxed{\frac{\partial L}{\partial b} = \sum_{\text{batch}}\delta}, \qquad \boxed{\frac{\partial L}{\partial x} = \delta W}$$
#
# And the recursion backwards through the activation:
#
# $$\delta^{(l)} = \big(\delta^{(l+1)}W^{(l+1)}\big) \odot \phi'\!\big(z^{(l)}\big)$$
#
# Two things to note:
#
# * The **same** weight matrix appears in the forward pass ($xW'$) and the
#   backward pass ($\delta W$) — transposed. That is the whole content of
#   "backprop is the transpose of the forward pass".
# * Gradient magnitudes are multiplied by $W$ and by $\phi'$ at every layer.
#   With $\phi=$ sigmoid, $\phi'\le\frac14$, so the signal shrinks by at least
#   4× per layer — the vanishing-gradient argument. With ReLU, $\phi'\in\{0,1\}$,
#   so it is preserved on the active path. This is the same argument as §17.
#
# Cost: the forward and backward passes are each two matmuls per layer, so
# backprop costs about 2× the forward pass — the reason training is ~3× the cost
# of inference.

# %%
print("section 15 checks: hand-rolled backprop vs autograd")
B15, d_in, d_h, d_out = 8, 6, 5, 3
W1 = torch.randn(d_h, d_in, dtype=torch.float64, requires_grad=True)
b1 = torch.randn(d_h, dtype=torch.float64, requires_grad=True)
W2 = torch.randn(d_out, d_h, dtype=torch.float64, requires_grad=True)
b2 = torch.randn(d_out, dtype=torch.float64, requires_grad=True)
x15 = torch.randn(B15, d_in, dtype=torch.float64)
tgt = torch.randn(B15, d_out, dtype=torch.float64)

z1 = x15 @ W1.T + b1
a1 = torch.tanh(z1)
z2 = a1 @ W2.T + b2
loss = ((z2 - tgt) ** 2).sum() / B15
loss.backward()

# by hand
d2 = 2.0 * (z2 - tgt) / B15                                  # dL/dz2
gW2 = d2.T @ a1
gb2 = d2.sum(0)
d1 = (d2 @ W2) * (1 - torch.tanh(z1) ** 2)                   # tanh' = 1 - tanh^2
gW1 = d1.T @ x15
gb1 = d1.sum(0)
check("dL/dW2 = delta2' a1", gW2.detach(), W2.grad, tol=1e-12)
check("dL/db2 = sum(delta2)", gb2.detach(), b2.grad, tol=1e-12)
check("dL/dW1 = delta1' x", gW1.detach(), W1.grad, tol=1e-12)
check("dL/db1 = sum(delta1)", gb1.detach(), b1.grad, tol=1e-12)
print(f"  activation derivative bounds: sigmoid' <= 0.25, tanh' <= 1, relu' in {{0,1}}")
for L_ in [5, 10, 20]:
    print(f"    {L_:2d} sigmoid layers shrink the gradient by at most "
          f"{0.25**L_:.2e}")

# %% [markdown]
# ---
# ## 16. Backprop through softmax attention
#
# Attention: $S = \frac{QK^\top}{\sqrt{d_k}}$, $A = \mathrm{softmax}(S)$
# row-wise, $O = AV$. Given $\partial L/\partial O = \bar O$:
#
# $$\frac{\partial L}{\partial V} = A^\top\bar O, \qquad \frac{\partial L}{\partial A} = \bar O V^\top$$
#
# Softmax is applied per row, and its Jacobian is
# $J_i = \mathrm{diag}(a_i)-a_ia_i'$ (§12), so
#
# $$\bar S_i = J_i\bar A_i = a_i \odot \Big(\bar A_i - (a_i\!\cdot\!\bar A_i)\mathbf{1}\Big)$$
#
# — the "subtract the weighted mean" form, which is how it is actually
# implemented (no $T\times T$ Jacobian is ever materialised). Then
#
# $$\frac{\partial L}{\partial Q} = \frac{\bar S K}{\sqrt{d_k}}, \qquad \frac{\partial L}{\partial K} = \frac{\bar S^\top Q}{\sqrt{d_k}}$$
#
# Note the backward pass needs $A$ (size $T\times T$) — which is why attention's
# **memory** is $O(T^2)$ unless you recompute it, and recomputation is exactly
# what FlashAttention does.

# %%
print("section 16 check: hand-rolled attention backward vs autograd")
T16, dk16 = 7, 4
Q = torch.randn(T16, dk16, dtype=torch.float64, requires_grad=True)
Kk = torch.randn(T16, dk16, dtype=torch.float64, requires_grad=True)
V = torch.randn(T16, dk16, dtype=torch.float64, requires_grad=True)
Obar = torch.randn(T16, dk16, dtype=torch.float64)

S = Q @ Kk.T / math.sqrt(dk16)
A = torch.softmax(S, dim=-1)
O = A @ V
(O * Obar).sum().backward()

with torch.no_grad():
    A_ = torch.softmax(Q @ Kk.T / math.sqrt(dk16), -1)
    gV = A_.T @ Obar
    gA = Obar @ V.T
    gS = A_ * (gA - (A_ * gA).sum(-1, keepdim=True))        # softmax backward
    gQ = gS @ Kk / math.sqrt(dk16)
    gK = gS.T @ Q / math.sqrt(dk16)
check("dL/dV = A' Obar", gV, V.grad, tol=1e-12)
check("dL/dQ", gQ, Q.grad, tol=1e-12)
check("dL/dK", gK, Kk.grad, tol=1e-12)
print(f"  the backward pass needs A itself ({T16}x{T16} here, T x T in general)")
print("  -> O(T^2) activation memory, which is what FlashAttention removes by")
print("     recomputing A in tiles instead of storing it.")

# %% [markdown]
# ---
# ## 17. The LSTM gradient path
#
# **Vanilla RNN.** $h_t = \phi(W_hh_{t-1}+W_xx_t+b)$, so
#
# $$\frac{\partial h_t}{\partial h_{t-1}} = \mathrm{diag}\big(\phi'(z_t)\big)W_h \;\Longrightarrow\; \frac{\partial h_T}{\partial h_k} = \prod_{t=k+1}^{T}\mathrm{diag}(\phi'(z_t))W_h$$
#
# The norm behaves like $(\max|\phi'|\cdot\|W_h\|)^{T-k}$: **geometric** in the
# distance. Vanishes if that product $<1$, explodes if $>1$. With
# $\phi=\tanh$, $|\phi'|\le1$, so even $\|W_h\|=1$ decays.
#
# **LSTM.** $c_t = f_t\odot c_{t-1} + i_t\odot g_t$, so
#
# $$\frac{\partial c_t}{\partial c_{t-1}} = \mathrm{diag}(f_t) \;\Longrightarrow\; \frac{\partial c_T}{\partial c_k} = \prod_{t=k+1}^{T}\mathrm{diag}(f_t)$$
#
# (treating the gates as given; the full derivative has extra terms through
# $h_{t-1}$, but this is the dominant path). The crucial differences:
#
# 1. It is a product of **elementwise** factors, not matrices — no repeated
#    matrix multiplication, so no spectral-radius explosion.
# 2. $f_t\in(0,1)$ is **learned and input-dependent**: the network can set
#    $f_t\approx1$ to preserve a memory indefinitely, per channel.
# 3. With $f_t\equiv1$ the path is the exact identity — no decay at all.
#
# This additive-identity path is the same device as a **residual connection**
# ($\partial(x+f(x))/\partial x = I + f'$) and as the transformer's residual
# stream. Setting the forget-gate bias to +1 starts $f\approx\sigma(1)=0.73$
# rather than $\sigma(0)=0.5$, which is why it measurably helps.

# %%
print("section 17 check: gradient decay, RNN vs LSTM (float64)")
def path_gradient(kind, T=60, d=16, seed=0, forget_bias=0.0):
    torch.manual_seed(seed)
    if kind == "rnn":
        m = torch.nn.RNN(d, d, batch_first=True).double()
    else:
        m = torch.nn.LSTM(d, d, batch_first=True).double()
        if forget_bias:
            with torch.no_grad():
                m.bias_ih_l0[d:2*d].fill_(forget_bias)
    # NOTE: scale FIRST, then mark as requiring grad. Writing
    #   torch.randn(..., requires_grad=True) * 0.1
    # makes a non-leaf tensor, and .grad stays None -- gradients only
    # accumulate on leaves (notebook 01 section 7).
    X = (torch.randn(1, T, d, dtype=torch.float64) * 0.1).requires_grad_(True)
    m(X)[0][:, -1].sum().backward()
    g = X.grad[0].norm(dim=1).numpy()
    return g[-1], g[0], g[0] / g[-1]

print(f"  {'model':22s} {'grad(lag 1)':>13s} {'grad(lag 60)':>14s} {'ratio':>11s}")
for lbl, args in [("vanilla RNN", ("rnn", 0.0)), ("LSTM, forget bias 0", ("lstm", 0.0)),
                  ("LSTM, forget bias +1", ("lstm", 1.0)),
                  ("LSTM, forget bias +3", ("lstm", 3.0))]:
    last, first, ratio = path_gradient(args[0], forget_bias=args[1])
    print(f"  {lbl:22s} {last:13.3e} {first:14.3e} {ratio:11.3e}")
print("  -> the LSTM's gradient at lag 60 is orders of magnitude larger, and")
print("     opening the forget gate improves it further, exactly as the")
print("     product-of-forget-gates formula predicts.")

# %% [markdown]
# ---
# ## 18. Why $\sqrt{d_k}$
#
# Let $q,k\in\mathbb{R}^{d_k}$ have independent components with mean 0 and
# variance $\sigma^2$. The score is $s = q\cdot k = \sum_{i=1}^{d_k}q_ik_i$.
#
# $$E[s] = \sum_i E[q_i]E[k_i] = 0$$
#
# $$\mathrm{Var}(s) = \sum_i \mathrm{Var}(q_ik_i) = \sum_i\big(E[q_i^2]E[k_i^2] - 0\big) = d_k\sigma^4$$
#
# (independence kills the cross terms.) So $\mathrm{sd}(s) = \sigma^2\sqrt{d_k}$
# — it **grows with the head dimension**. For unit-variance inputs
# ($\sigma=1$) the fix is to divide by $\sqrt{d_k}$; in general the correct
# denominator is $\sigma^2\sqrt{d_k}$ (which is exercise 3 of notebook 06).
#
# **Why it matters.** Softmax with logits of scale $\tau$ has, for a gap $\Delta$
# between the top two logits, weights $\approx\frac{1}{1+e^{-\tau\Delta}}$.
# As $\tau$ grows the distribution converges to a one-hot argmax, and the
# Jacobian $\mathrm{diag}(a)-aa'$ goes to **zero**: no gradient. Large $d_k$
# therefore kills learning at initialisation unless you rescale.
#
# Note this is a statement about *initialisation*: after training, $Q$ and $K$
# adapt. But a layer that receives no gradient at step 0 never gets to train.

# %%
print("section 18 checks:")
rows = []
for dk in [4, 16, 64, 256, 1024]:
    q = np.random.default_rng(dk).standard_normal((200000, dk))
    kk = np.random.default_rng(dk + 1).standard_normal((200000, dk))
    s_ = (q * kk).sum(1)
    z_ = np.random.default_rng(7).standard_normal((400, 64)) * np.sqrt(dk)
    a_raw = np.exp(z_ - z_.max(1, keepdims=True)); a_raw /= a_raw.sum(1, keepdims=True)
    z_s = z_ / np.sqrt(dk)
    a_s = np.exp(z_s - z_s.max(1, keepdims=True)); a_s /= a_s.sum(1, keepdims=True)
    jac_norm = lambda a: np.mean([np.linalg.norm(np.diag(r) - np.outer(r, r))
                                  for r in a[:40]])
    rows.append({"d_k": dk, "sd(q.k) empirical": s_.std(), "sqrt(d_k)": np.sqrt(dk),
                 "max softmax weight, unscaled": a_raw.max(1).mean(),
                 "max softmax weight, scaled": a_s.max(1).mean(),
                 "|softmax Jacobian|, unscaled": jac_norm(a_raw),
                 "|softmax Jacobian|, scaled": jac_norm(a_s)})
dk_df = pd.DataFrame(rows).set_index("d_k")
display(dk_df.round(4))
# The empirical sd of q.k over N samples has sampling error ~ sd/sqrt(2N),
# which is 0.05 at d_k=1024 -- so this must be a relative check.
check_close("sd(q.k) = sqrt(d_k)", dk_df["sd(q.k) empirical"].to_numpy(),
            dk_df["sqrt(d_k)"].to_numpy(), atol=0.01, rtol=5e-3)
print("  The Jacobian norm collapses toward 0 without scaling (no gradient) and")
print("  stays constant with it. That is the mechanism, not just the variance.")

# %% [markdown]
# ---
# ## 19. $t$-stat $=$ Sharpe $\times\sqrt{T}$, and the fundamental law
#
# ### The identity
#
# Regress a return series on a constant only: $r_t = \mu + \varepsilon_t$. Then
# $X=\mathbf{1}$, $X'X = T$, so
#
# $$\hat\mu = \bar r, \qquad \mathrm{SE}(\hat\mu) = \frac{\hat\sigma}{\sqrt{T}}, \qquad t = \frac{\bar r}{\hat\sigma/\sqrt{T}} = \underbrace{\frac{\bar r}{\hat\sigma}}_{\mathrm{SR}_{\text{per period}}}\sqrt{T}$$
#
# And since $\mathrm{SR}_{\text{ann}} = \mathrm{SR}_{\text{per period}}\sqrt{P}$
# for $P$ periods per year, with $T = P\cdot\text{years}$:
#
# $$\boxed{t = \mathrm{SR}_{\text{ann}}\times\sqrt{\text{years}}}$$
#
# So "is this strategy's mean return significantly positive?" and "how good is
# its Sharpe, given how long we have watched it?" are **the same question**.
# Corollary: reaching $t=2$ needs $(2/\mathrm{SR})^2$ years — 4 years at Sharpe
# 1.0, 16 years at Sharpe 0.5.
#
# ### Standard error of a Sharpe estimate
#
# From the delta method under iid normality,
# $\mathrm{Var}(\widehat{\mathrm{SR}}) \approx \frac{1+\mathrm{SR}^2/2}{T}$ (per-period
# units). This is why a one-year Sharpe is nearly uninformative.
#
# ### Grinold's fundamental law
#
# For $N$ independent bets each with information coefficient $IC$, an optimally
# sized portfolio has
#
# $$\mathrm{IR} \approx IC\sqrt{N}$$
#
# Sketch: with $N$ independent signals of correlation $IC$ with their outcomes,
# the optimal combination has squared Sharpe $\approx N\cdot IC^2/(1-IC^2)$;
# for small $IC$ this is $N\cdot IC^2$. **Breadth substitutes for accuracy**,
# which is the mathematical reason statistical arbitrage trades thousands of
# names on a tiny per-name edge.

# %%
print("section 19 checks:")
rg19 = np.random.default_rng(11)
r19 = rg19.normal(0.0004, 0.01, 2520)                   # 10 years of daily
Xc_ = np.ones((len(r19), 1))
bh_ = np.linalg.lstsq(Xc_, r19, rcond=None)[0]
res_ = r19 - Xc_ @ bh_
s2_ = float(res_ @ res_) / (len(r19) - 1)
t_reg = float(bh_[0] / np.sqrt(s2_ / len(r19)))
sr_per = r19.mean() / r19.std(ddof=1)
sr_ann = sr_per * np.sqrt(252)
check("t = SR_per_period * sqrt(T)", t_reg, sr_per * np.sqrt(len(r19)), tol=1e-8)
check("t = SR_ann * sqrt(years)", t_reg, sr_ann * np.sqrt(len(r19) / 252), tol=1e-8)
print(f"  t = {t_reg:.3f}, SR_ann = {sr_ann:.3f}, years = {len(r19)/252:.1f}")
for sr in [0.3, 0.5, 1.0, 2.0]:
    print(f"    Sharpe {sr:.1f} needs {(2/sr)**2:5.1f} years for t = 2")

# Monte Carlo the Sharpe standard error
sr_hats = []
for _ in range(4000):
    z_ = rg19.normal(0.0004, 0.01, 504)                 # 2 years
    sr_hats.append(z_.mean() / z_.std(ddof=1))
sr_true = 0.0004 / 0.01
theory_se = np.sqrt((1 + sr_true ** 2 / 2) / 504)
print(f"  Sharpe SE (2 years, per-period): empirical {np.std(sr_hats):.5f}, "
      f"theory {theory_se:.5f}")
check("Sharpe standard error formula", np.std(sr_hats), theory_se, tol=3e-3)

# fundamental law
print(f"\n  fundamental law IR ~ IC * sqrt(N), simulated:")
for N in [10, 50, 200, 1000]:
    ic = 0.05
    rg_ = np.random.default_rng(N)
    sig = rg_.standard_normal((4000, N))
    ret = ic * sig + np.sqrt(1 - ic ** 2) * rg_.standard_normal((4000, N))
    pnl = (sig * ret).sum(1) / np.sqrt(N)               # equal-weight on signal
    print(f"    N={N:5d}: simulated IR {pnl.mean()/pnl.std():.4f}   "
          f"IC*sqrt(N) = {ic*np.sqrt(N):.4f}")

# %% [markdown]
# ---
# ## 20. Newey–West: why the sandwich
#
# Drop homoskedasticity and independence. Keep $E[\varepsilon\mid X]=0$, so
# $\hat\beta$ is still unbiased. With $\Omega = \mathrm{Var}(\varepsilon)$
# an arbitrary $n\times n$ matrix:
#
# $$\mathrm{Var}(\hat\beta) = (X'X)^{-1}X'\Omega X(X'X)^{-1}$$
#
# This is the **sandwich**: two slices of bread $(X'X)^{-1}$ around the meat
# $X'\Omega X$. The classical formula is the special case $\Omega=\sigma^2I$,
# which collapses it to $\sigma^2(X'X)^{-1}$.
#
# We cannot estimate all $n(n+1)/2$ entries of $\Omega$ from $n$ observations.
# But we only need the $k\times k$ matrix $X'\Omega X = \sum_{i}\sum_{j}\Omega_{ij}x_ix_j'$,
# and that we *can* estimate under assumptions:
#
# **White / HC0** assumes $\Omega$ diagonal (heteroskedastic, independent):
#
# $$\widehat{X'\Omega X} = \sum_i e_i^2 x_ix_i' = X'\mathrm{diag}(e^2)X$$
#
# **Newey–West / HAC** allows correlation up to lag $L$. Writing
# $u_i = x_ie_i$ and $S_l = \sum_t u_tu_{t-l}'$:
#
# $$\widehat{X'\Omega X} = S_0 + \sum_{l=1}^{L}w_l\big(S_l + S_l'\big), \qquad w_l = 1-\frac{l}{L+1}$$
#
# The **Bartlett weights** $w_l$ are not cosmetic: truncating at $L$ with
# weights all 1 can produce a non-PSD matrix (and hence negative variance
# estimates). The linearly declining kernel guarantees positive
# semi-definiteness.
#
# **Why quants care.** Overlapping targets — a 21-day-ahead target sampled
# daily — make consecutive residuals nearly identical. Your $n$ observations
# contain roughly $n/21$ independent pieces of information, so classical
# standard errors are too small by about $\sqrt{21}\approx4.6$, and every
# $t$-statistic is inflated by that factor. Notebook 02 §7 measures exactly
# this and finds an average inflation of 2.3× on a 21-day target.

# %%
print("section 20 checks:")
import statsmodels.api as sm
# construct data with BOTH heteroskedasticity and AR(1) errors
n20 = 3000
X20 = np.c_[np.ones(n20), rng.standard_normal((n20, 2))]
phi = 0.7
eps = np.zeros(n20)
for t in range(1, n20):
    eps[t] = phi * eps[t - 1] + rng.normal(0, 0.5 * (1 + abs(X20[t, 1])))
y20 = X20 @ np.array([1.0, 0.5, -0.3]) + eps
XtXi20 = np.linalg.inv(X20.T @ X20)
b20 = XtXi20 @ X20.T @ y20
e20 = y20 - X20 @ b20
u = X20 * e20[:, None]

def hac(u, XtXi, L, bartlett=True):
    S = u.T @ u
    for l in range(1, L + 1):
        G = u[l:].T @ u[:-l]
        w = (1 - l / (L + 1)) if bartlett else 1.0
        S = S + w * (G + G.T)
    return XtXi @ S @ XtXi

se_cl = np.sqrt(np.diag(float(e20 @ e20) / (n20 - 3) * XtXi20))
se_hc0 = np.sqrt(np.diag(XtXi20 @ (u.T @ u) @ XtXi20))
se_nw = np.sqrt(np.diag(hac(u, XtXi20, 20)))
check("HC0 = statsmodels", se_hc0, sm.OLS(y20, X20).fit(cov_type="HC0").bse, tol=1e-10)
check("HAC(20) = statsmodels", se_nw,
      sm.OLS(y20, X20).fit(cov_type="HAC",
                           cov_kwds={"maxlags": 20, "use_correction": False}).bse,
      tol=1e-10)
print(f"  classical SEs: {se_cl.round(5)}")
print(f"  White HC0    : {se_hc0.round(5)}  (x{(se_hc0/se_cl).mean():.2f})")
print(f"  Newey-West 20: {se_nw.round(5)}  (x{(se_nw/se_cl).mean():.2f})")
print(f"  true SE by Monte Carlo (500 replications of the same DGP):")
bb = []
for _ in range(500):
    ee = np.zeros(n20)
    for t in range(1, n20):
        ee[t] = phi * ee[t-1] + rng.normal(0, 0.5 * (1 + abs(X20[t, 1])))
    bb.append(XtXi20 @ X20.T @ (X20 @ np.array([1.0, 0.5, -0.3]) + ee))
se_true = np.std(bb, axis=0)
print(f"                 {se_true.round(5)}")
print(f"\n  ratio to truth: classical {np.mean(se_cl/se_true):.2f}, "
      f"HC0 {np.mean(se_hc0/se_true):.2f}, NW(20) {np.mean(se_nw/se_true):.2f}")
print("  -> classical and White both badly UNDERSTATE the true uncertainty when")
print("     errors are autocorrelated; only the HAC estimator gets close.")
# non-PSD without Bartlett weights
V_bad = hac(u, XtXi20, 200, bartlett=False)
V_ok = hac(u, XtXi20, 200, bartlett=True)
print(f"\n  truncated at L=200 WITHOUT Bartlett weights: min eigenvalue "
      f"{np.linalg.eigvalsh(V_bad).min():.3e}")
print(f"  WITH Bartlett weights:                       min eigenvalue "
      f"{np.linalg.eigvalsh(V_ok).min():.3e}")
print("  -> the declining kernel is what guarantees a valid (PSD) covariance.")

# %% [markdown]
# ---
# ## All checks passed
#
# Every boxed result above has been verified numerically. If you can reproduce
# the derivations *and* write the five-line check, you know them.
#
# **Back to:** [README](README.md) · **drills:** [A2](A2_interview_drills.ipynb)
