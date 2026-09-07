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
# # 02 · Linear regression, and the statistics an interviewer will ask about
#
# **Series:** *PyTorch & ML for quant research interviews* — prerequisites: 00, 01.
#
# Linear regression is the single most-tested topic in quant research
# interviews, and almost none of the questions are about fitting it. They are
# about **inference**: what does this $t$-statistic mean, why is it wrong here,
# what happens to it when the residuals are autocorrelated, and how do you know
# your $R^2$ isn't luck?
#
# We build everything from scratch, verify against `statsmodels` to 13 decimal
# places, and then break the assumptions on purpose using real market data.
#
# ## Contents
#
# | § | Topic |
# |---|---|
# | 1 | The model, the assumptions, and the OLS derivation |
# | 2 | Three ways to solve it: normal equations, QR, gradient descent |
# | 3 | **Inference from scratch**: $\hat\sigma^2$, standard errors, $t$, $p$, CIs |
# | 4 | **$R^2$, adjusted $R^2$, and the $F$-statistic** (overall and nested) |
# | 5 | Reading a regression table line by line, cross-checked with `statsmodels` |
# | 6 | Residual diagnostics: heteroskedasticity and autocorrelation |
# | 7 | **Robust standard errors**: White and Newey–West — and why they matter *enormously* with overlapping targets |
# | 8 | Multicollinearity, VIF, conditioning |
# | 9 | Confidence intervals vs prediction intervals |
# | 10 | **Ridge, lasso, elastic net**, and the bias–variance decomposition |
# | 11 | The weak-signal regression: returns, and the $t$-stat ↔ Sharpe identity |
# | 12 | Out-of-sample evaluation: MSE / RMSE / MAE / $R^2$ / walk-forward |
# | 13 | Multiple testing, and how $R^2$ lies |
# | 14 | Exercises |

# %%
import sys, time, warnings, math
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, "src")
import qdata

np.random.seed(0); torch.manual_seed(0)
plt.rcParams.update({"figure.figsize": (10, 3.2), "figure.dpi": 110,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
pd.set_option("display.width", 140, "display.max_columns", 30)

mk = qdata.load_market()
train, valid, test = qdata.time_split(mk)
FEATS = qdata.MARKET_FEATURES
print(f"train {len(train):,}  valid {len(valid):,}  test {len(test):,}")

# %% [markdown]
# ---
# ## 1. The model and its assumptions
#
# $$y = X\beta + \varepsilon, \qquad y\in\mathbb{R}^n,\; X\in\mathbb{R}^{n\times k},\; \beta\in\mathbb{R}^k$$
#
# OLS chooses $\hat\beta$ to minimise the residual sum of squares
# $S(\beta) = \|y - X\beta\|^2$. Setting the gradient to zero:
#
# $$\nabla S = -2X'(y - X\beta) = 0 \;\Longrightarrow\; \boxed{X'X\hat\beta = X'y} \;\Longrightarrow\; \hat\beta = (X'X)^{-1}X'y$$
#
# **Geometry** (the answer that impresses): $\hat y = X(X'X)^{-1}X'y = Hy$ where
# $H$ is the *hat matrix*, the orthogonal projection onto the column space of
# $X$. OLS is the projection of $y$ onto $\mathrm{col}(X)$; the residual
# $e = (I-H)y$ is orthogonal to every column of $X$ **by construction** —
# which is why $X'e = 0$ always, even when the model is completely wrong.
# $H$ is symmetric, idempotent ($H^2=H$), and $\mathrm{tr}(H)=k$.
#
# ### The Gauss–Markov assumptions, and what breaks without each
#
# | # | Assumption | If violated | Fix |
# |---|---|---|---|
# | 1 | **Linearity** $E[y\mid X]=X\beta$ | biased $\hat\beta$ | add non-linear terms, use a tree/NN |
# | 2 | **Exogeneity** $E[\varepsilon\mid X]=0$ | biased & inconsistent | instrumental variables; in finance: *don't use future info* |
# | 3 | **No perfect collinearity**, $\mathrm{rank}(X)=k$ | $X'X$ singular | drop/combine features, ridge |
# | 4 | **Homoskedasticity** $\mathrm{Var}(\varepsilon_i)=\sigma^2$ | $\hat\beta$ still unbiased, **SEs wrong** | White (HC) SEs, WLS |
# | 5 | **No autocorrelation** $\mathrm{Cov}(\varepsilon_i,\varepsilon_j)=0$ | $\hat\beta$ still unbiased, **SEs badly wrong** | Newey–West SEs |
# | 6 | *(for exact $t$/$F$)* normal errors | $t$/$F$ only asymptotic | large $n$ + CLT, or bootstrap |
#
# **Gauss–Markov theorem:** under 1–5, OLS is BLUE — the Best (minimum-variance)
# Linear Unbiased Estimator. Note what that does *not* say: nothing about
# non-linear estimators, and nothing about biased ones — which is the opening
# for ridge (§10).
#
# Financial data violates 4 and 5 routinely, and 5 catastrophically when your
# target overlaps in time. §7 shows what that does to your $t$-stats.

# %% [markdown]
# ---
# ## 2. Three ways to solve it
#
# | Method | Cost | Numerical stability | Use when |
# |---|---|---|---|
# | Normal equations `solve(X'X, X'y)` | $O(nk^2 + k^3)$ | $\kappa(X)^2$ — **squares** the conditioning | $k$ small, $X$ well-conditioned; you need $(X'X)^{-1}$ for SEs anyway |
# | QR / `lstsq` | $O(nk^2)$, ~2× normal eqs | $\kappa(X)$ | the default; what `statsmodels` and R use |
# | Gradient descent | $O(nk)$ per step | fine | $n$ huge, streaming, or the loss isn't least squares |
#
# The stability point is the interview answer: forming $X'X$ squares the
# condition number, so a matrix with $\kappa(X)=10^8$ (perfectly workable in QR)
# becomes numerically singular. Below, we make that happen.

# %%
def design_matrix(df, feats, add_const=True):
    X = df[feats].to_numpy(np.float64)
    if add_const:
        X = np.c_[np.ones(len(X)), X]
    return X

VOLF = ["vol_21", "vol_63", "range_5", "ret_21", "volu_z"]      # a small, readable model
Xtr = design_matrix(train, VOLF)
ytr = train["y_vol_fwd21"].to_numpy(np.float64)
n, k = Xtr.shape
print(f"n = {n:,}  k = {k} (including the intercept)")

b_normal = np.linalg.solve(Xtr.T @ Xtr, Xtr.T @ ytr)
b_qr = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
b_torch = torch.linalg.lstsq(torch.tensor(Xtr), torch.tensor(ytr)).solution.numpy()

print("\nnormal equations:", np.round(b_normal, 5))
print("QR / lstsq      :", np.round(b_qr, 5))
print("torch lstsq     :", np.round(b_torch, 5))
print(f"\nmax disagreement: {np.abs(b_normal - b_qr).max():.2e}")
print(f"cond(X)   = {np.linalg.cond(Xtr):.3e}")
print(f"cond(X'X) = {np.linalg.cond(Xtr.T @ Xtr):.3e}   <- squared")

# %%
# Make the conditioning pathological on purpose: a near-duplicate column.
Xbad = np.c_[Xtr, Xtr[:, 1] * (1 + 1e-9)]        # vol_21 copied with a tiny perturbation
print(f"cond(X_bad)   = {np.linalg.cond(Xbad):.2e}")
print(f"cond(X'X_bad) = {np.linalg.cond(Xbad.T @ Xbad):.2e}")
try:
    bn = np.linalg.solve(Xbad.T @ Xbad, Xbad.T @ ytr)
    print("\nnormal equations 'succeeded', coefficients:", np.round(bn[[1, -1]], 1),
          "  <- nonsense: two near-identical columns get +/- huge weights")
except np.linalg.LinAlgError as e:
    print("normal equations failed:", e)
bq = np.linalg.lstsq(Xbad, ytr, rcond=None)[0]
print("lstsq (QR+SVD, rank-deficiency aware):", np.round(bq[[1, -1]], 3))
print(f"\nfitted values still agree: max diff "
      f"{np.abs(Xbad @ bn - Xbad @ bq).max():.2e}  -- PREDICTIONS are fine,")
print("but the individual COEFFICIENTS are meaningless. If your job is")
print("interpretation, that distinction is the whole ballgame.")

# %% [markdown]
# ### And by gradient descent, in PyTorch
#
# Overkill for this problem, but it is the bridge to everything in notebooks
# 05–06, and interviewers do ask you to write the update rule.
#
# $$\beta \leftarrow \beta - \eta\,\nabla_\beta \frac{1}{n}\|X\beta-y\|^2 = \beta - \eta\,\frac{2}{n}X'(X\beta - y)$$
#
# Standardise first: gradient descent on raw features with wildly different
# scales converges at the rate set by the *worst-conditioned* direction, i.e.
# $O(\kappa)$ iterations.

# %%
mu, sd = Xtr[:, 1:].mean(0), Xtr[:, 1:].std(0)
Xs = torch.tensor(np.c_[np.ones(n), (Xtr[:, 1:] - mu) / sd])
yt = torch.tensor(ytr)

# The loss L(b) = (1/n)||Xb - y||^2 has constant Hessian H = (2/n) X'X.
# Gradient descent converges iff  lr < 2 / lambda_max(H).  Know this bound --
# "my loss went to NaN" is almost always a violated version of it.
H = 2.0 / n * (Xs.numpy().T @ Xs.numpy())
L_max = np.linalg.eigvalsh(H).max()
print(f"lambda_max(Hessian) = {L_max:.3f}  ->  stability requires lr < "
      f"{2/L_max:.3f}")

def run_gd(lr, steps=400):
    b = torch.zeros(k, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.SGD([b], lr=lr)
    hist = []
    for _ in range(steps):
        opt.zero_grad()
        loss = ((Xs @ b - yt) ** 2).mean()
        loss.backward()
        opt.step()
        hist.append(loss.item())
    return b.detach().numpy(), hist

lr_good = 0.9 * 2 / L_max
beta_np, hist = run_gd(lr_good)
_, hist_bad = run_gd(1.05 * 2 / L_max, steps=60)      # just past the bound

b_closed = np.linalg.solve(Xs.numpy().T @ Xs.numpy(), Xs.numpy().T @ ytr)
print(f"\ngradient descent (lr={lr_good:.3f}):", np.round(beta_np, 5))
print("closed form                  :", np.round(b_closed, 5))
print(f"max diff after 400 steps: {np.abs(beta_np - b_closed).max():.2e}")
print(f"with lr just 5% above the bound, the loss reaches {hist_bad[-1]:.3e} "
      "in 60 steps -- divergence, not slow convergence.")

fig, ax = plt.subplots(1, 2, figsize=(11, 3))
ax[0].plot(hist, label=f"lr={lr_good:.3f} (stable)")
ax[0].plot(hist_bad, label=f"lr={1.05*2/L_max:.3f} (diverges)")
ax[0].set(yscale="log", xlabel="step", ylabel="MSE",
          title="GD: stable vs just past the stability bound")
ax[0].axhline(((Xs.numpy() @ b_closed - ytr) ** 2).mean(), c="r", ls="--",
              label="closed-form MSE"); ax[0].legend(fontsize=7)
ev = np.linalg.eigvalsh(Xs.numpy().T @ Xs.numpy() / n)
ax[1].bar(range(len(ev)), ev); ax[1].set(yscale="log", title=f"eigenvalues of X'X/n  "
          f"(condition number {ev.max()/ev.min():.0f})", xlabel="index")
plt.tight_layout(); plt.show()
print("The convergence rate of GD is governed by that condition number --")
print("which is exactly why we standardise, and why Adam (notebook 05) helps.")

# %% [markdown]
# ---
# ## 3. Inference from scratch
#
# Fitting is the easy half. Here is the machinery, derived.
#
# ### Sampling distribution of $\hat\beta$
#
# Substituting $y = X\beta + \varepsilon$:
#
# $$\hat\beta = (X'X)^{-1}X'(X\beta+\varepsilon) = \beta + (X'X)^{-1}X'\varepsilon$$
#
# so $E[\hat\beta]=\beta$ (unbiased), and with $\mathrm{Var}(\varepsilon)=\sigma^2 I$:
#
# $$\mathrm{Var}(\hat\beta) = (X'X)^{-1}X' \,\sigma^2 I\, X(X'X)^{-1} = \sigma^2 (X'X)^{-1}$$
#
# ### Estimating $\sigma^2$ — where the $n-k$ comes from
#
# $$\hat\sigma^2 = \frac{e'e}{n-k}, \qquad E[e'e] = \sigma^2(n-k)$$
#
# because $e=(I-H)\varepsilon$ and $E[\varepsilon'(I-H)\varepsilon]=\sigma^2\,\mathrm{tr}(I-H)=\sigma^2(n-k)$.
# Dividing by $n$ instead of $n-k$ gives a *downward-biased* variance estimate —
# you have used $k$ degrees of freedom fitting the mean surface. This is the
# same $n$ vs $n-1$ issue as the sample variance, generalised.
#
# ### The $t$-statistic
#
# $$\mathrm{SE}(\hat\beta_j) = \sqrt{\hat\sigma^2\left[(X'X)^{-1}\right]_{jj}}, \qquad t_j = \frac{\hat\beta_j - 0}{\mathrm{SE}(\hat\beta_j)} \sim t_{n-k} \text{ under } H_0: \beta_j = 0$$
#
# Why $t$ and not normal? Because we plugged in $\hat\sigma$ instead of $\sigma$.
# The ratio of a standard normal to $\sqrt{\chi^2_{n-k}/(n-k)}$ is Student's $t$
# with $n-k$ degrees of freedom. For $n-k > 100$ it is indistinguishable from
# $N(0,1)$ — hence the "$|t|>2$" rule of thumb, which is really the 1.96 of a
# normal.
#
# **What $t_j$ *means*:** the number of standard errors $\hat\beta_j$ sits away
# from zero. It answers "could this coefficient plausibly be zero?" and
# **nothing else**. In particular it does not tell you the effect is large,
# economically meaningful, or tradable — with $n=18{,}000$, a completely
# useless feature can have $|t|=4$. §11 hammers this point.

# %%
class OLS:
    """Ordinary least squares with the full inference toolkit, from scratch."""

    def __init__(self, X, y, names=None):
        self.X, self.y = np.asarray(X, float), np.asarray(y, float)
        self.n, self.k = self.X.shape
        self.names = list(names) if names is not None else [f"x{i}" for i in range(self.k)]

        self.XtX = self.X.T @ self.X
        self.XtX_inv = np.linalg.inv(self.XtX)          # needed for SEs anyway
        self.beta = np.linalg.solve(self.XtX, self.X.T @ self.y)

        self.fitted = self.X @ self.beta
        self.resid = self.y - self.fitted
        self.df_resid = self.n - self.k                  # degrees of freedom
        self.rss = float(self.resid @ self.resid)
        self.tss = float(((self.y - self.y.mean()) ** 2).sum())
        self.sigma2 = self.rss / self.df_resid           # unbiased estimate of sigma^2

        # --- classical (homoskedastic) covariance of beta-hat ---------------
        self.vcov = self.sigma2 * self.XtX_inv
        self.se = np.sqrt(np.diag(self.vcov))
        self.tstat = self.beta / self.se
        self.pvalue = 2 * stats.t.sf(np.abs(self.tstat), df=self.df_resid)

        # --- goodness of fit -----------------------------------------------
        self.r2 = 1 - self.rss / self.tss
        self.r2_adj = 1 - (1 - self.r2) * (self.n - 1) / self.df_resid

        # --- overall F test: H0 = all slopes (not the intercept) are zero ---
        q = self.k - 1                                   # number of restrictions
        if q > 0:
            self.fstat = ((self.tss - self.rss) / q) / (self.rss / self.df_resid)
            self.f_pvalue = stats.f.sf(self.fstat, q, self.df_resid)
        else:                                            # intercept-only model
            self.fstat = self.f_pvalue = float("nan")

    # ---------------------------------------------------------------- robust
    def robust_vcov(self, kind="HC1", lags=None):
        """White (HC0/HC1) or Newey-West (HAC) sandwich covariance."""
        u = self.X * self.resid[:, None]                 # (n, k) score contributions
        if kind in ("HC0", "HC1"):
            S = u.T @ u
            if kind == "HC1":
                S = S * self.n / self.df_resid           # small-sample correction
        elif kind == "HAC":
            L = lags if lags is not None else int(4 * (self.n / 100) ** (2 / 9))
            S = u.T @ u
            for l in range(1, L + 1):
                G = u[l:].T @ u[:-l]                     # lag-l autocovariance
                w = 1 - l / (L + 1)                      # Bartlett kernel weight
                S = S + w * (G + G.T)
            self.hac_lags = L
        else:
            raise ValueError(kind)
        return self.XtX_inv @ S @ self.XtX_inv           # the "sandwich"

    def se_robust(self, kind="HC1", lags=None):
        return np.sqrt(np.diag(self.robust_vcov(kind, lags)))

    def conf_int(self, alpha=0.05, se=None):
        se = self.se if se is None else se
        crit = stats.t.ppf(1 - alpha / 2, self.df_resid)
        return np.c_[self.beta - crit * se, self.beta + crit * se]

    # ------------------------------------------------------------ F for a set
    def f_test_subset(self, drop_names):
        """Nested F test for H0: the listed coefficients are jointly zero."""
        keep = [i for i, nm in enumerate(self.names) if nm not in drop_names]
        q = self.k - len(keep)
        Xr = self.X[:, keep]
        br = np.linalg.solve(Xr.T @ Xr, Xr.T @ self.y)
        rss_r = float(((self.y - Xr @ br) ** 2).sum())
        F = ((rss_r - self.rss) / q) / (self.rss / self.df_resid)
        return F, stats.f.sf(F, q, self.df_resid), q

    # ------------------------------------------------------------- reporting
    def summary(self, se_kind=None, lags=None):
        se = self.se if se_kind is None else self.se_robust(se_kind, lags)
        t = self.beta / se
        p = 2 * stats.t.sf(np.abs(t), df=self.df_resid)
        ci = self.conf_int(se=se)
        tbl = pd.DataFrame({"coef": self.beta, "std err": se, "t": t, "P>|t|": p,
                            "[0.025": ci[:, 0], "0.975]": ci[:, 1]}, index=self.names)
        label = se_kind or "classical"
        head = (f"OLS   n={self.n:,}  k={self.k}  df_resid={self.df_resid:,}\n"
                f"R^2={self.r2:.4f}   adj R^2={self.r2_adj:.4f}   "
                f"sigma_hat={math.sqrt(self.sigma2):.5f}\n"
                f"F({self.k-1}, {self.df_resid})={self.fstat:.1f}  p={self.f_pvalue:.3g}"
                f"   [SEs: {label}]")
        print(head)
        return tbl.round(6)


m = OLS(Xtr, ytr, names=["const"] + VOLF)
m.summary()

# %% [markdown]
# ### Verify every single number against `statsmodels`
#
# Never trust a from-scratch implementation you have not cross-checked.

# %%
import statsmodels.api as sm
sm_fit = sm.OLS(ytr, Xtr).fit()

checks = {
    "beta":        (m.beta, sm_fit.params),
    "std err":     (m.se, sm_fit.bse),
    "t":           (m.tstat, sm_fit.tvalues),
    "p":           (m.pvalue, sm_fit.pvalues),
    "R^2":         (m.r2, sm_fit.rsquared),
    "adj R^2":     (m.r2_adj, sm_fit.rsquared_adj),
    "F":           (m.fstat, sm_fit.fvalue),
    "F p-value":   (m.f_pvalue, sm_fit.f_pvalue),
    "sigma^2":     (m.sigma2, sm_fit.mse_resid),
    "HC0 se":      (m.se_robust("HC0"), sm.OLS(ytr, Xtr).fit(cov_type="HC0").bse),
    "HC1 se":      (m.se_robust("HC1"), sm.OLS(ytr, Xtr).fit(cov_type="HC1").bse),
    "HAC(21) se":  (m.se_robust("HAC", 21),
                    sm.OLS(ytr, Xtr).fit(cov_type="HAC",
                        cov_kwds={"maxlags": 21, "use_correction": False}).bse),
}
print(f"{'quantity':12s} {'max abs difference':>20s}")
print("-" * 33)
for name, (mine, theirs) in checks.items():
    d = float(np.max(np.abs(np.asarray(mine) - np.asarray(theirs))))
    print(f"{name:12s} {d:20.3e}")
    assert d < 1e-8, name
print("\nall from-scratch formulas verified against statsmodels")

# %% [markdown]
# ---
# ## 4. $R^2$, adjusted $R^2$, and the $F$-statistic
#
# ### The variance decomposition
#
# $$\underbrace{\sum(y_i-\bar y)^2}_{\text{TSS}} = \underbrace{\sum(\hat y_i-\bar y)^2}_{\text{ESS}} + \underbrace{\sum e_i^2}_{\text{RSS}}, \qquad R^2 = \frac{\text{ESS}}{\text{TSS}} = 1-\frac{\text{RSS}}{\text{TSS}}$$
#
# (The cross-term vanishes because $X'e=0$ — but **only if the model contains an
# intercept**. Without one, this identity fails and $R^2$ can be negative.)
#
# ### Adjusted $R^2$
#
# $$R^2_{adj} = 1 - \frac{\text{RSS}/(n-k)}{\text{TSS}/(n-1)} = 1-(1-R^2)\frac{n-1}{n-k}$$
#
# $R^2$ **never decreases** when you add a regressor — add pure noise columns
# and it creeps up. Adjusted $R^2$ penalises $k$, and can decrease. Neither is a
# substitute for out-of-sample $R^2$ (§12).
#
# ### The overall $F$-test
#
# $H_0: \beta_1=\dots=\beta_{k-1}=0$ (intercept exempt):
#
# $$F = \frac{\text{ESS}/(k-1)}{\text{RSS}/(n-k)} = \frac{R^2/(k-1)}{(1-R^2)/(n-k)} \sim F_{k-1,\,n-k}$$
#
# ### The general (nested / restriction) $F$-test — the one people forget
#
# Restricted model (with $q$ restrictions) vs full model:
#
# $$F = \frac{(\text{RSS}_r - \text{RSS}_f)/q}{\text{RSS}_f/(n-k)} \sim F_{q,\,n-k}$$
#
# **Why you need it:** individual $t$-tests can *all* be insignificant while the
# group is jointly highly significant (collinear features share credit), and
# vice versa. "Are these five momentum features worth their degrees of freedom?"
# is an $F$-test question, not five $t$-test questions.
#
# Useful identities to have ready: $F_{1,m} = t_m^2$, and $qF \to \chi^2_q$ as
# $n\to\infty$.

# %%
print(f"R^2 from the decomposition: {1 - m.rss/m.tss:.6f}")
print(f"ESS + RSS = TSS?  {m.tss - m.rss - ((m.fitted - ytr.mean())**2).sum():.3e}")
print(f"X'e = 0 (orthogonality)?  max |X'e| = {np.abs(Xtr.T @ m.resid).max():.3e}")
print(f"\nF from ESS/RSS  : {m.fstat:.3f}")
r2 = m.r2
print(f"F from R^2      : {(r2/(m.k-1))/((1-r2)/m.df_resid):.3f}   (identical)")
print(f"t^2 = F for a single restriction: t(vol_21)^2 = {m.tstat[1]**2:.3f}"
      f"  vs F = {m.f_test_subset(['vol_21'])[0]:.3f}")

print("\n--- nested F test: are ret_21 and volu_z jointly worth keeping? ---")
F, p, q = m.f_test_subset(["ret_21", "volu_z"])
print(f"F({q}, {m.df_resid}) = {F:.2f},  p = {p:.3e}")
F_sm, p_sm, q_sm = sm_fit.compare_f_test(sm.OLS(ytr, Xtr[:, [0, 1, 2, 3]]).fit())
print(f"statsmodels compare_f_test: F = {F_sm:.2f}, p = {p_sm:.3e}, q = {q_sm:.0f}")

# %%
# R^2 always rises when you add noise; adjusted R^2 does not
rows = []
Xaug = Xtr.copy()
rng = np.random.default_rng(1)
for j in range(0, 41, 5):
    Xj = np.c_[Xtr, rng.standard_normal((n, j))] if j else Xtr
    mj = OLS(Xj, ytr)
    rows.append((j, mj.r2, mj.r2_adj))
df_noise = pd.DataFrame(rows, columns=["pure noise columns added", "R^2", "adj R^2"])

fig, ax = plt.subplots(1, 2, figsize=(11, 3))
ax[0].plot(df_noise.iloc[:, 0], df_noise["R^2"], "o-", label="$R^2$")
ax[0].plot(df_noise.iloc[:, 0], df_noise["adj R^2"], "s-", label="adjusted $R^2$")
ax[0].set(xlabel="number of pure-noise regressors added", title="in-sample fit vs noise")
ax[0].legend()

# the t and F reference distributions
xs = np.linspace(-4, 4, 400)
ax[1].plot(xs, stats.norm.pdf(xs), "k", label="N(0,1)")
for df_ in [2, 5, 30]:
    ax[1].plot(xs, stats.t.pdf(xs, df_), lw=1, label=f"$t_{{{df_}}}$")
ax[1].axvline(1.96, ls=":", c="r"); ax[1].axvline(-1.96, ls=":", c="r")
ax[1].set(title="$t$ has fatter tails than normal; they coincide as df grows")
ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
display(df_noise.round(5).T)
gain = df_noise['R^2'].iloc[-1] - df_noise['R^2'].iloc[0]
predicted = 40 * (1 - df_noise['R^2'].iloc[0]) / n
print(f"40 pure-noise columns bought us {gain:+.5f} of R^2 out of thin air.")
print(f"theory says E[gain] ~ p(1-R^2)/n = {predicted:.5f}   (observed {gain:.5f})")
print("With n=18k that is negligible; with n=200 and p=40 it would be +0.11 --")
print("enough to fabricate an entire research finding.")

# %% [markdown]
# ---
# ## 6. Residual diagnostics: is any of this valid?
#
# Four plots, four questions. Run these before you believe a single $p$-value.

# %%
e = m.resid
fig, ax = plt.subplots(1, 4, figsize=(14, 3))

# 1. residuals vs fitted -> heteroskedasticity / non-linearity
ax[0].scatter(m.fitted, e, s=1, alpha=0.15)
ax[0].axhline(0, c="r"); ax[0].set(xlabel="fitted", ylabel="residual",
                                   title="1. fan shape = heteroskedastic")

# 2. QQ plot -> normality of errors
q_theory = stats.norm.ppf(np.linspace(0.001, 0.999, len(e)))
ax[1].plot(q_theory, np.sort((e - e.mean()) / e.std()), lw=0.8)
lim = [-4, 4]; ax[1].plot(lim, lim, "r--"); ax[1].set(xlim=lim,
        xlabel="normal quantile", ylabel="empirical", title="2. QQ: tails deviate")

# 3. ACF of residuals -> autocorrelation
def acf(x, nlags=40):
    x = x - x.mean(); d = (x * x).sum()
    return np.array([(x[:-l] * x[l:]).sum() / d for l in range(1, nlags + 1)])
al = acf(e, 40)
ax[2].bar(range(1, 41), al)
ci = 1.96 / np.sqrt(len(e))
ax[2].axhline(ci, ls="--", c="k"); ax[2].axhline(-ci, ls="--", c="k")
ax[2].set(xlabel="lag", title="3. ACF of residuals: hugely autocorrelated")

# 4. squared residuals vs a feature -> which variable drives the heteroskedasticity
ax[3].scatter(Xtr[:, 1], e ** 2, s=1, alpha=0.15)
ax[3].set(xlabel="vol_21", ylabel="$e^2$", title="4. variance grows with vol_21")
plt.tight_layout(); plt.show()

# Breusch-Pagan test for heteroskedasticity: regress e^2 on X
aux = OLS(Xtr, e ** 2)
LM = m.n * aux.r2
print(f"Breusch-Pagan LM = n*R^2_aux = {LM:.1f},  "
      f"chi2({m.k-1}) p = {stats.chi2.sf(LM, m.k-1):.3e}  -> heteroskedastic")

# Durbin-Watson for first-order autocorrelation: 2 means none, 0 means perfect +
dw = float(((np.diff(e)) ** 2).sum() / (e @ e))
print(f"Durbin-Watson    = {dw:.4f}   (2 = no autocorrelation, we have ~{1-dw/2:+.2f} rho_1)")
print(f"lag-1 residual autocorrelation = {al[0]:.4f}, lag-21 = {al[20]:.4f}")
print("\nAssumptions 4 and 5 are both dead. The coefficients are still unbiased;")
print("the standard errors -- and therefore every t-stat and p-value above --")
print("are garbage. Fix them next.")

# %% [markdown]
# ---
# ## 7. Robust standard errors: White and Newey–West
#
# All three estimators share one **sandwich** form:
#
# $$\widehat{\mathrm{Var}}(\hat\beta) = (X'X)^{-1}\, S \,(X'X)^{-1}$$
#
# and differ only in the "meat" $S$:
#
# | Estimator | $S$ | Robust to |
# |---|---|---|
# | Classical | $\hat\sigma^2 X'X$ | nothing |
# | **White / HC0** | $\sum_i e_i^2 x_i x_i' = X'\mathrm{diag}(e^2)X$ | heteroskedasticity |
# | HC1 | HC0 $\times \frac{n}{n-k}$ | as above, small-sample corrected |
# | **Newey–West / HAC** | $S_0 + \sum_{l=1}^{L} w_l (S_l + S_l')$, $\;S_l=\sum_t e_te_{t-l}x_tx_{t-l}'$, $\;w_l = 1-\frac{l}{L+1}$ | heteroskedasticity **and** autocorrelation up to lag $L$ |
#
# The Bartlett weights $w_l$ decay linearly and guarantee $S$ is positive
# semi-definite. Standard lag choices: $L \approx 4(n/100)^{2/9}$ (Newey–West's
# own rule), or — the one that matters here — **$L$ = the overlap length of your
# target**. Our `y_vol_fwd21` overlaps for 21 days, so $L=21$.
#
# ### Why this is *the* quant-relevant correction
#
# Overlapping targets make consecutive residuals almost the same number. Your
# 18,000 observations contain nowhere near 18,000 independent pieces of
# information — roughly $18000/21 \approx 860$. Classical SEs assume 18,000, so
# they are too small by a factor of about $\sqrt{21}\approx4.6$, and your
# $t$-stats are inflated by the same factor. Watch:

# %%
ses = pd.DataFrame({
    "classical": m.se,
    "White HC0": m.se_robust("HC0"),
    "HC1": m.se_robust("HC1"),
    "NW(5)": m.se_robust("HAC", 5),
    "NW(21)": m.se_robust("HAC", 21),
    "NW(63)": m.se_robust("HAC", 63),
}, index=m.names)
tstats = ses.rdiv(m.beta, axis=0)          # beta / se, column-wise

print("STANDARD ERRORS")
display(ses.round(5))
print("\nt-STATISTICS  (|t| > 1.96 is the 5% threshold)")
display(tstats.round(2).style.background_gradient(cmap="RdYlGn",
        vmin=-4, vmax=4, axis=None).format("{:+.2f}"))

infl = (ses["NW(21)"] / ses["classical"]).mean()
print(f"\naverage SE inflation from NW(21): x{infl:.2f}   "
      f"(sqrt(21) = {math.sqrt(21):.2f} -- exactly the overlap intuition)")
sig_cl = int((tstats['classical'].abs() > 1.96).sum())
sig_nw = int((tstats['NW(21)'].abs() > 1.96).sum())
print(f"'significant' coefficients: {sig_cl}/{m.k} classical -> {sig_nw}/{m.k} with NW(21)")
print("\nret_21 goes from a confident t = "
      f"{tstats['classical']['ret_21']:+.1f} to {tstats['NW(21)']['ret_21']:+.1f}"
      " -- from 'certainly real' to 'could easily be noise'.")
print("If you report the classical number in an interview, expect to be asked")
print("about serial correlation. If you volunteer Newey-West first, you win.")

# %% [markdown]
# ---
# ## 8. Multicollinearity, VIF and conditioning
#
# Collinearity does **not** bias $\hat\beta$ and does **not** hurt prediction.
# It inflates $\mathrm{Var}(\hat\beta_j)$, making individual coefficients
# unstable and uninterpretable:
#
# $$\mathrm{Var}(\hat\beta_j) = \frac{\sigma^2}{(n-1)s_j^2}\cdot\underbrace{\frac{1}{1-R_j^2}}_{\text{VIF}_j}$$
#
# where $R_j^2$ is from regressing feature $j$ on all the *other* features.
# $\mathrm{VIF}_j = 1/(1-R_j^2)$: VIF 5 means the SE is $\sqrt5=2.2\times$ larger
# than it would be with orthogonal features. Rules of thumb: VIF > 5 suspicious,
# > 10 serious.
#
# Fixes: drop one of the pair, orthogonalise (PCA / residualise), or **ridge**
# (§10) — which is exactly designed for this.

# %%
def vif_table(X, names):
    out = []
    for j in range(1, X.shape[1]):            # skip the intercept
        others = [i for i in range(X.shape[1]) if i != j]
        r2j = OLS(X[:, others], X[:, j]).r2
        out.append((names[j], 1 / (1 - r2j), r2j))
    return pd.DataFrame(out, columns=["feature", "VIF", "R^2 on others"]).set_index("feature")

print("small model:"); display(vif_table(Xtr, m.names).round(2))

Xall = design_matrix(train, FEATS)
mall = OLS(Xall, ytr, names=["const"] + FEATS)
v = vif_table(Xall, mall.names)
print("full 15-feature model -- collinearity is now severe:")
display(v.sort_values("VIF", ascending=False).round(2))
print(f"cond(X'X) = {np.linalg.cond(Xall.T @ Xall):.2e}")
print("\nvol_21/vol_63/range_5 all measure volatility, and ret_* are nested sums")
print("of the same daily returns -- of course they are collinear. The joint")
print("F-test is still perfectly valid; the individual t-stats are not")
print("interpretable as 'the effect of this feature'.")

# %% [markdown]
# ---
# ## 9. Confidence interval vs prediction interval
#
# A distinction interviewers like, because most candidates conflate them.
#
# | | Estimates | Standard error | Width as $n\to\infty$ |
# |---|---|---|---|
# | **Confidence** interval for $E[y\mid x_0]$ | the regression *line* | $\hat\sigma\sqrt{x_0'(X'X)^{-1}x_0}$ | $\to 0$ |
# | **Prediction** interval for a new $y_0$ | an *individual outcome* | $\hat\sigma\sqrt{1 + x_0'(X'X)^{-1}x_0}$ | $\to \hat\sigma$ |
#
# The extra $1$ is the irreducible noise $\varepsilon_0$ of the new observation.
# No amount of data shrinks it. When someone asks "how accurate is your vol
# forecast for tomorrow?", they want the *prediction* interval.

# %%
grid = np.linspace(np.quantile(Xtr[:, 1], 0.01), np.quantile(Xtr[:, 1], 0.99), 60)
x0 = np.tile(Xtr.mean(0), (len(grid), 1)); x0[:, 1] = grid           # vary vol_21 only
lev = np.einsum("ij,jk,ik->i", x0, m.XtX_inv, x0)                    # x0'(X'X)^-1 x0
pred = x0 @ m.beta
crit = stats.t.ppf(0.975, m.df_resid)
ci_w = crit * np.sqrt(m.sigma2 * lev)
pi_w = crit * np.sqrt(m.sigma2 * (1 + lev))

plt.figure(figsize=(7, 3.4))
plt.scatter(Xtr[::7, 1], ytr[::7], s=2, alpha=0.12, label="training data")
plt.plot(grid, pred, "r", lw=2, label="fitted line")
plt.fill_between(grid, pred - pi_w, pred + pi_w, alpha=0.2, color="orange",
                 label="95% prediction interval")
plt.fill_between(grid, pred - ci_w, pred + ci_w, alpha=0.6, color="red",
                 label="95% confidence interval")
plt.xlabel("vol_21"); plt.ylabel("y_vol_fwd21"); plt.legend(fontsize=7)
plt.title("confidence interval (mean) vs prediction interval (new observation)")
plt.tight_layout(); plt.show()

print(f"at the mean of X:  CI half-width = {ci_w[len(ci_w)//2]:.4f},  "
      f"PI half-width = {pi_w[len(pi_w)//2]:.4f}   ratio {pi_w[len(pi_w)//2]/ci_w[len(ci_w)//2]:.0f}x")
print(f"leverage x0'(X'X)^-1 x0 ranges {lev.min():.2e} - {lev.max():.2e}")
print("Note both intervals widen away from the centre of the data -- that is")
print("leverage, and it is why extrapolation is dangerous.")

# %% [markdown]
# ---
# ## 10. Ridge, lasso, elastic net, and bias–variance
#
# Gauss–Markov says OLS is best among **unbiased** linear estimators. Accept a
# little bias and you can win on total error. That is regularisation.
#
# ### Ridge ($L_2$)
#
# $$\hat\beta_{ridge} = \arg\min \|y-X\beta\|^2 + \lambda\|\beta\|^2 = (X'X+\lambda I)^{-1}X'y$$
#
# Always invertible (even when $k>n$). In the SVD basis $X=UDV'$ with singular
# values $d_i$, ridge multiplies each direction's OLS component by
# $\frac{d_i^2}{d_i^2+\lambda}$: **directions with little variance get shrunk
# most**. That is precisely the fix for collinearity. Ridge has a closed form
# and keeps every feature.
#
# ### Lasso ($L_1$)
#
# $$\hat\beta_{lasso} = \arg\min \tfrac{1}{2n}\|y-X\beta\|^2 + \lambda\|\beta\|_1$$
#
# No closed form, but for one coordinate at a time the solution is
# **soft-thresholding**:
# $\hat\beta_j = \mathcal{S}_{\lambda}(\rho_j) = \mathrm{sign}(\rho_j)(|\rho_j|-\lambda)_+$.
# Coordinate descent cycles over $j$. The $L_1$ ball has corners on the axes, so
# the optimum often lands exactly on one → **sparsity / feature selection**.
#
# ### Elastic net
#
# $\lambda(\alpha\|\beta\|_1 + \frac{1-\alpha}{2}\|\beta\|^2)$ — selects
# sparsely *and* handles correlated groups (lasso alone arbitrarily picks one of
# two identical features; elastic net splits the weight).
#
# ### Bias–variance decomposition
#
# $$\underbrace{E[(y-\hat f(x))^2]}_{\text{expected test MSE}} = \underbrace{(E[\hat f(x)] - f(x))^2}_{\text{bias}^2} + \underbrace{\mathrm{Var}(\hat f(x))}_{\text{variance}} + \underbrace{\sigma^2}_{\text{irreducible}}$$
#
# Below we compute all three terms by Monte Carlo, which is the clearest way to
# see what $\lambda$ actually buys.

# %%
def ridge_fit(X, y, lam, penalise_intercept=False):
    k = X.shape[1]
    P = np.eye(k) * lam
    if not penalise_intercept:
        P[0, 0] = 0.0                      # never shrink the intercept
    return np.linalg.solve(X.T @ X + P, X.T @ y)

def soft_threshold(rho, lam):
    """The proximal operator of the L1 norm -- the whole reason lasso is sparse."""
    return np.sign(rho) * np.maximum(np.abs(rho) - lam, 0.0)

def lasso_cd(Xc, y, lam, iters=500, tol=1e-12):
    """Minimise (1/2n)||y - a - Xc b||^2 + lam ||b||_1 by coordinate descent.

    Xc must have CENTRED columns and no intercept column; the intercept is then
    exactly mean(y) and is never penalised. Returns (a, b).
    """
    n, p = Xc.shape
    b = np.zeros(p)
    a = y.mean()
    r = y - a - Xc @ b                       # keep the residual, update it in place
    norms = (Xc ** 2).sum(0) / n             # == 1 when columns are standardised
    for _ in range(iters):
        b_old = b.copy()
        for j in range(p):
            r += Xc[:, j] * b[j]             # remove feature j from the residual
            rho = Xc[:, j] @ r / n           # its univariate correlation with r
            b[j] = soft_threshold(rho, lam) / norms[j]
            r -= Xc[:, j] * b[j]             # put it back with the new coefficient
        if np.abs(b - b_old).max() < tol:
            break
    return a, b

def lasso_fit(Z, y, lam, iters=500):
    """Convenience wrapper: Z = [1, centred features] -> full coefficient vector."""
    a, b = lasso_cd(Z[:, 1:], y, lam, iters)
    return np.r_[a, b]

# standardise (essential: penalties are not scale-invariant)
Zt = np.c_[np.ones(n), (Xall[:, 1:] - Xall[:, 1:].mean(0)) / Xall[:, 1:].std(0)]
names_all = ["const"] + FEATS

from sklearn.linear_model import Lasso, Ridge as SkRidge

# --- Check 1: the KKT / subgradient optimality conditions -------------------
# The lasso objective is not differentiable at 0, so "gradient = 0" becomes a
# subgradient condition. With c_j = (1/n) X_j'(y - a - Xb):
#     b_j != 0  =>  c_j = lambda * sign(b_j)      (active set: exact equality)
#     b_j == 0  =>  |c_j| <= lambda               (inactive: strictly inside)
# Verifying these is stronger than "sklearn agrees" -- it proves optimality
# from the definition, and it is what you would sketch on a whiteboard.
def lasso_kkt_violation(Xc, y, a, b, lam):
    c = Xc.T @ (y - a - Xc @ b) / len(y)
    active = np.abs(b) > 1e-9
    viol_active = np.abs(c[active] - lam * np.sign(b[active])).max() if active.any() else 0.0
    viol_inactive = max(0.0, (np.abs(c[~active]) - lam).max()) if (~active).any() else 0.0
    return float(viol_active), float(viol_inactive)

print("my coordinate descent, checked against the KKT conditions:")
for lam in [1e-4, 1e-3, 1e-2, 1e-1]:
    a_l, b_l = lasso_cd(Zt[:, 1:], ytr, lam)
    va, vi = lasso_kkt_violation(Zt[:, 1:], ytr, a_l, b_l, lam)
    print(f"  lambda={lam:<7g} nonzero {int((np.abs(b_l)>1e-9).sum()):2d}/{len(FEATS)}"
          f"   max KKT violation: active {va:.2e}, inactive {vi:.2e}")
    assert va < 1e-6 and vi < 1e-9

# --- Check 2: one head-to-head against sklearn ------------------------------
# (sklearn's Cython coordinate descent is oddly slow on this machine -- ~30 s
#  for 18k x 15 -- so we do this once rather than for every lambda.)
lam = 1e-3
t0 = time.time()
sk = Lasso(alpha=lam, fit_intercept=True, max_iter=20000, tol=1e-8).fit(Zt[:, 1:], ytr)
t_sk = time.time() - t0
t0 = time.time(); a_l, b_l = lasso_cd(Zt[:, 1:], ytr, lam); t_mine = time.time() - t0
print(f"\nsklearn Lasso  : {t_sk:6.2f}s ({sk.n_iter_} iterations)")
print(f"my lasso_cd    : {t_mine:6.2f}s")
print(f"max |coef difference| = {np.abs(b_l - sk.coef_).max():.2e}"
      f"   intercept difference = {abs(a_l - sk.intercept_):.2e}")

# --- Ridge against sklearn (closed form, so instant) ------------------------
sk_r = SkRidge(alpha=10.0, fit_intercept=True).fit(Zt[:, 1:], ytr)
mine_r = ridge_fit(Zt, ytr, 10.0)
print(f"\nridge alpha=10 max|coef difference| = {np.abs(mine_r[1:] - sk_r.coef_).max():.2e}")
print("(sklearn's Ridge also leaves the intercept unpenalised, so these agree.")
print(" Always check whether a package's objective carries a 1/n or 1/2n in")
print(" front of the squared term -- it changes what a given lambda means.)")

# %%
# Regularisation paths
lams_r = np.logspace(-3, 4, 40)
lams_l = np.logspace(-5, -1, 40)
path_r = np.array([ridge_fit(Zt, ytr, l)[1:] for l in lams_r])
path_l = np.array([lasso_fit(Zt, ytr, l, iters=150)[1:] for l in lams_l])

fig, ax = plt.subplots(1, 3, figsize=(14, 3.3))
for j, nm in enumerate(FEATS):
    ax[0].plot(lams_r, path_r[:, j], lw=1)
    ax[1].plot(lams_l, path_l[:, j], lw=1, label=nm)
ax[0].set(xscale="log", xlabel="$\\lambda$", title="ridge path: smooth shrinkage, nothing hits 0")
ax[1].set(xscale="log", xlabel="$\\lambda$", title="lasso path: coefficients hit exactly 0")
ax[1].legend(fontsize=5, ncol=2)

# shrinkage factors in the SVD basis
U, d, Vt = np.linalg.svd(Zt[:, 1:], full_matrices=False)
for l in [1, 100, 10000]:
    ax[2].plot(d ** 2 / (d ** 2 + l), "o-", ms=3, label=f"$\\lambda$={l}")
ax[2].set(xlabel="SVD direction (high variance -> low)", ylabel="$d^2/(d^2+\\lambda)$",
          title="ridge shrinks LOW-variance directions most")
ax[2].legend(fontsize=7)
plt.tight_layout(); plt.show()
print("nonzero coefficients along the lasso path:",
      [(f"{l:.0e}", int((np.abs(p) > 1e-9).sum())) for l, p in
       zip(lams_l[::10], path_l[::10])])

# %%
# Bias-variance decomposition by Monte Carlo, on a known DGP
def bias_variance_experiment(lams, n_train=60, n_rep=400, p=12, sigma=1.0, seed=0):
    rng = np.random.default_rng(seed)
    beta_true = rng.standard_normal(p) / np.sqrt(p)
    x0 = rng.standard_normal((200, p))                       # fixed test points
    f0 = x0 @ beta_true                                      # true E[y|x0]
    preds = {l: np.zeros((n_rep, len(x0))) for l in lams}
    for r in range(n_rep):
        Xr = rng.standard_normal((n_train, p))
        yr = Xr @ beta_true + sigma * rng.standard_normal(n_train)
        for l in lams:
            b = np.linalg.solve(Xr.T @ Xr + l * np.eye(p), Xr.T @ yr)
            preds[l][r] = x0 @ b
    rows = []
    for l in lams:
        mean_pred = preds[l].mean(0)
        bias2 = float(((mean_pred - f0) ** 2).mean())
        var = float(preds[l].var(0).mean())
        rows.append((l, bias2, var, bias2 + var, bias2 + var + sigma ** 2))
    return pd.DataFrame(rows, columns=["lambda", "bias^2", "variance",
                                       "bias^2+var", "expected test MSE"])

lams_bv = np.logspace(-2, 2.5, 25)
bv = bias_variance_experiment(lams_bv)
best = bv.loc[bv["expected test MSE"].idxmin()]

plt.figure(figsize=(7, 3.4))
plt.plot(bv["lambda"], bv["bias^2"], "o-", ms=3, label="bias$^2$")
plt.plot(bv["lambda"], bv["variance"], "s-", ms=3, label="variance")
plt.plot(bv["lambda"], bv["expected test MSE"], "k-", lw=2, label="expected test MSE")
plt.axhline(1.0, ls=":", c="grey", label="irreducible $\\sigma^2$")
plt.axvline(best["lambda"], ls="--", c="r", label=f"optimal $\\lambda$={best['lambda']:.2f}")
plt.xscale("log"); plt.xlabel("ridge $\\lambda$"); plt.legend(fontsize=7)
plt.title("bias-variance trade-off, n=60, p=12, measured by Monte Carlo")
plt.tight_layout(); plt.show()

print(bv.iloc[[0, len(bv)//2, -1]].round(4).to_string(index=False))
print(f"\nOLS (lambda->0): bias^2={bv['bias^2'].iloc[0]:.4f} (~0, unbiased as promised)"
      f" but variance={bv['variance'].iloc[0]:.4f}")
print(f"optimal ridge  : bias^2={best['bias^2']:.4f}, variance={best['variance']:.4f},"
      f" total {best['expected test MSE']:.4f}")
print(f"-> accepting {best['bias^2']:.3f} of bias bought us "
      f"{bv['variance'].iloc[0]-best['variance']:.3f} of variance. That trade is")
print("   the entire justification for regularisation, and for why a biased")
print("   estimator can beat the BLUE on out-of-sample error.")

# %% [markdown]
# ---
# ## 11. The weak-signal regression: predicting returns
#
# Everything so far used `y_vol_fwd21`, where $R^2\approx0.43$. Now the real
# job. Same machinery, target `y_ret_fwd1`, and a lesson about what statistical
# significance is worth.

# %%
yret = train["y_ret_fwd1"].to_numpy(np.float64)
mret = OLS(Xall, yret, names=names_all)
tbl = mret.summary()
display(tbl.assign(**{"t (NW 5)": mret.beta / mret.se_robust("HAC", 5)}).round(4))

print(f"\nR^2 = {mret.r2:.5f}   <- 0.3% of the variance of daily returns")
print(f"F({mret.k-1}, {mret.df_resid}) = {mret.fstat:.2f}, p = {mret.f_pvalue:.2e}"
      "  <- and yet overwhelmingly 'significant'")
big_t = tbl.index[np.abs(tbl["t"]) > 2].tolist()
print(f"\ncoefficients with |t| > 2: {big_t}")
print("\nBoth statements are true simultaneously:")
print("  * the model explains 0.3% of the variance")
print("  * the evidence that its coefficients are non-zero is overwhelming")
print("With n = 18,000, tiny effects are detectable. Statistical significance")
print("is about EXISTENCE; economic significance is about SIZE. Interviewers")
print("probe this gap deliberately.")

# %% [markdown]
# ### The identity every quant should know: $t$-stat = Sharpe $\times\sqrt{T}$
#
# Regress a return series on a constant only. Then $\hat\beta=\bar r$,
# $\mathrm{SE}=s/\sqrt{T}$, so
#
# $$t = \frac{\bar r}{s/\sqrt{T}} = \frac{\bar r}{s}\sqrt{T} = \mathrm{SR}_{\text{per period}}\times\sqrt{T} = \mathrm{SR}_{\text{annual}}\times\sqrt{\text{years}}$$
#
# Consequences you can quote:
#
# * A strategy with annual Sharpe 1.0 needs **4 years** of data to reach $t=2$.
# * A Sharpe of 0.5 needs 16 years.
# * Conversely, "$t=2$ on 2 years of daily data" means Sharpe $\approx 1.4$ —
#   and you should immediately ask about transaction costs and overfitting.

# %%
spy_ret = mk.loc[mk["ticker"] == "SPY", "ret1"].to_numpy(np.float64)
T = len(spy_ret)
m_const = OLS(np.ones((T, 1)), spy_ret, names=["const"])

sr_daily = spy_ret.mean() / spy_ret.std(ddof=1)
sr_ann = sr_daily * np.sqrt(252)
years = T / 252
print(f"SPY {years:.1f} years of daily returns")
print(f"  mean {spy_ret.mean():.6f}  sd {spy_ret.std(ddof=1):.6f}")
print(f"  t-stat from OLS on a constant : {m_const.tstat[0]:.3f}")
print(f"  Sharpe_daily * sqrt(T)        : {sr_daily*np.sqrt(T):.3f}   <- identical")
print(f"  annualised Sharpe             : {sr_ann:.3f}")
print(f"  SR_ann * sqrt(years)          : {sr_ann*np.sqrt(years):.3f}")
print(f"\nyears of data needed for t=2 at this Sharpe: {(2/sr_ann)**2:.1f}")
for sr in [0.3, 0.5, 1.0, 2.0, 3.0]:
    print(f"  Sharpe {sr:>3.1f}  ->  {(2/sr)**2:6.1f} years for t = 2")

# %% [markdown]
# ---
# ## 12. Out-of-sample evaluation
#
# ### The regression metrics, and when to use which
#
# | Metric | Formula | Notes |
# |---|---|---|
# | MSE | $\frac1n\sum(y-\hat y)^2$ | the thing OLS minimises; units are $y^2$ |
# | RMSE | $\sqrt{\text{MSE}}$ | same units as $y$ — report this to humans |
# | MAE | $\frac1n\sum|y-\hat y|$ | robust to outliers; minimised by the **median**, not the mean |
# | $R^2$ | $1-\text{RSS}/\text{TSS}$ | in-sample only; $\le 1$, and **negative out-of-sample means worse than the mean** |
# | OOS $R^2$ | $1-\frac{\sum(y-\hat y)^2}{\sum(y-\bar y_{\text{train}})^2}$ | use the **training** mean as the benchmark — using the test mean is a subtle leak |
# | IC | $\mathrm{corr}(\hat y, y)$ | what quants actually report for return forecasts (notebook 07) |
#
# Huber loss sits between MSE and MAE and is a genuinely good default for
# financial targets with fat tails.

# %%
def reg_metrics(y, p, y_train_mean=None):
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = y - p
    base = y.mean() if y_train_mean is None else y_train_mean
    return {
        "MSE": float((err ** 2).mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "MAE": float(np.abs(err).mean()),
        "R2": float(1 - (err ** 2).sum() / ((y - base) ** 2).sum()),
        "IC": float(np.corrcoef(p, y)[0, 1]),
    }

Xva, Xte = design_matrix(valid, FEATS), design_matrix(test, FEATS)
yva = valid["y_vol_fwd21"].to_numpy(np.float64)
yte = test["y_vol_fwd21"].to_numpy(np.float64)
Zva = np.c_[np.ones(len(Xva)), (Xva[:, 1:] - Xall[:, 1:].mean(0)) / Xall[:, 1:].std(0)]
Zte = np.c_[np.ones(len(Xte)), (Xte[:, 1:] - Xall[:, 1:].mean(0)) / Xall[:, 1:].std(0)]

rows = {}
b_ols = np.linalg.lstsq(Zt, ytr, rcond=None)[0]
rows["OLS"] = b_ols
for l in [1, 10, 100, 1000]:
    rows[f"ridge λ={l}"] = ridge_fit(Zt, ytr, l)
for l in [1e-4, 1e-3, 1e-2]:
    rows[f"lasso λ={l:g}"] = lasso_fit(Zt, ytr, l)

res = []
for nm, b in rows.items():
    tr_m = reg_metrics(ytr, Zt @ b)
    va_m = reg_metrics(yva, Zva @ b, y_train_mean=ytr.mean())
    res.append({"model": nm, "nonzero": int((np.abs(b[1:]) > 1e-9).sum()),
                "train R2": tr_m["R2"], "valid R2": va_m["R2"],
                "valid RMSE": va_m["RMSE"], "valid MAE": va_m["MAE"],
                "valid IC": va_m["IC"]})
res = pd.DataFrame(res).set_index("model")
display(res.round(4))

best_name = res["valid R2"].idxmax()
b_best = rows[best_name]
te_m = reg_metrics(yte, Zte @ b_best, y_train_mean=ytr.mean())
print(f"selected on VALIDATION: {best_name}")
print(f"TEST metrics (touched once): " +
      "  ".join(f"{k}={v:.4f}" for k, v in te_m.items()))
print(f"\nTwo things to notice:")
print(f" 1. Regularisation barely matters here: n/k = {n/len(FEATS):.0f}, so there is")
print("    nothing to shrink. Ridge earns its keep when k approaches n -- which")
print("    is why the bias-variance experiment above used n=60, p=12.")
print(" 2. TEST R^2 (0.62) is HIGHER than validation R^2 (0.45). That is not a")
print("    bug and not overfitting: 2020-21 (validation) was a violent, hard-to-")
print("    forecast vol regime and 2022-24 (test) was calmer. Performance is")
print("    regime-dependent, so a single split is a coin flip -- use walk-forward.")

# %%
# Walk-forward: an error bar instead of a single number
folds = []
for i, (tr_idx, te_idx) in enumerate(qdata.walk_forward_splits(mk, n_folds=6, embargo=21), 1):
    Xf = design_matrix(mk.iloc[tr_idx], FEATS)
    Xo = design_matrix(mk.iloc[te_idx], FEATS)
    mu_f, sd_f = Xf[:, 1:].mean(0), Xf[:, 1:].std(0)
    Zf = np.c_[np.ones(len(Xf)), (Xf[:, 1:] - mu_f) / sd_f]
    Zo = np.c_[np.ones(len(Xo)), (Xo[:, 1:] - mu_f) / sd_f]
    yf = mk.iloc[tr_idx]["y_vol_fwd21"].to_numpy(np.float64)
    yo = mk.iloc[te_idx]["y_vol_fwd21"].to_numpy(np.float64)
    for nm, lam in [("OLS", 0.0), ("ridge 100", 100.0)]:
        b = ridge_fit(Zf, yf, lam)
        folds.append({"fold": i, "model": nm,
                      "test end": pd.to_datetime(mk.iloc[te_idx]['date']).max().date(),
                      **reg_metrics(yo, Zo @ b, y_train_mean=yf.mean())})
fold_df = pd.DataFrame(folds)
display(fold_df.pivot_table(index=["fold", "test end"], columns="model",
                            values="R2").round(3))
g = fold_df.groupby("model")["R2"]
print("walk-forward R^2:", {k: f"{v:.3f} +/- {g.std()[k]:.3f}" for k, v in g.mean().items()})
print("\nReport a mean AND a spread. A single-split number is not evidence.")

# %% [markdown]
# ---
# ## 13. How $R^2$ and $t$-stats lie: multiple testing
#
# If you test $p$ independent noise features at the 5% level, you expect
# $0.05p$ "significant" results. Test 100 signal ideas and 5 will look great by
# construction. This is **the** failure mode of quantitative research, and every
# serious shop has process around it.
#
# * **Bonferroni**: use $\alpha/p$. Conservative but honest.
# * **Benjamini–Hochberg**: control the false *discovery* rate — more power.
# * **Deflated Sharpe ratio** (Bailey & López de Prado): adjusts an observed
#   Sharpe for the number of trials, the length of the backtest, and the
#   non-normality of returns. Notebook 07.
#
# The demonstration below is the one to remember: pure noise, honest code, and
# a great-looking $t$-stat.

# %%
rng = np.random.default_rng(7)
n_try, best_t, best_r2 = 200, [], []
y_real = train["y_ret_fwd1"].to_numpy(np.float64)
for _ in range(n_try):
    xn = rng.standard_normal(len(y_real))                    # PURE NOISE feature
    mm = OLS(np.c_[np.ones(len(y_real)), xn], y_real)
    best_t.append(mm.tstat[1]); best_r2.append(mm.r2)
best_t = np.array(best_t)

fig, ax = plt.subplots(1, 2, figsize=(11, 3))
ax[0].hist(best_t, bins=40, density=True, alpha=0.7)
xs = np.linspace(-4, 4, 300); ax[0].plot(xs, stats.norm.pdf(xs), "r")
for c in (-1.96, 1.96): ax[0].axvline(c, ls="--", c="k")
ax[0].set(title=f"t-stats of {n_try} pure-noise features", xlabel="t")
ax[1].hist(best_r2, bins=40); ax[1].set(title="their in-sample $R^2$", xlabel="$R^2$")
plt.tight_layout(); plt.show()

n_sig = int((np.abs(best_t) > 1.96).sum())
print(f"'significant' at 5%: {n_sig}/{n_try} = {n_sig/n_try:.1%}  (expected 5%)")
print(f"largest |t| found by luck alone: {np.abs(best_t).max():.2f}")
print(f"Bonferroni threshold for {n_try} tests: "
      f"|t| > {stats.norm.ppf(1 - 0.05/(2*n_try)):.2f}")
print(f"max noise R^2: {max(best_r2):.5f}  vs the real 15-feature model's "
      f"{mret.r2:.5f}")
print("\nIf you searched 200 features and report the best one's t-stat as if it")
print("were a single test, you are reporting max(200 draws), not a t-stat.")

# %% [markdown]
# ---
# ## 14. Exercises
#
# 1. **Derive and verify.** Show $\mathrm{Var}(\hat\beta)=\sigma^2(X'X)^{-1}$
#    from $\hat\beta = \beta + (X'X)^{-1}X'\varepsilon$. Then verify by Monte
#    Carlo: simulate 5,000 datasets from a known $\beta$, fit OLS to each, and
#    compare the empirical covariance of $\hat\beta$ to the formula.
# 2. **Why $n-k$.** Simulate with known $\sigma^2=1$ and $k=5$, $n=20$. Compute
#    `RSS/n` and `RSS/(n-k)` over 10,000 replications. Which is unbiased, and by
#    what factor is the other wrong? (Predict the factor before running it.)
# 3. **Frisch–Waugh–Lovell.** Regress `y_vol_fwd21` on all 15 features. Then:
#    (a) residualise `vol_21` against the other 14, (b) residualise `y` against
#    the other 14, (c) regress residual-$y$ on residual-`vol_21`. Show the slope
#    equals $\hat\beta_{vol\_21}$ from the full regression. This is *the* way to
#    explain what a multiple-regression coefficient means: the effect of $x_j$
#    **after partialling out** the others.
# 4. **Choosing the HAC lag.** Compute $t$-statistics for `y_vol_fwd21` with
#    $L = 0, 5, 10, 21, 42, 63, 126$. Plot $t$ vs $L$. Where does it stabilise,
#    and how does that relate to the 21-day target overlap?
# 5. **$F$ vs $t$.** Construct two features that are individually insignificant
#    ($|t|<1$) but jointly highly significant ($p<0.001$). *Hint: make them
#    almost perfectly correlated with opposite-signed true coefficients.* Then
#    explain the geometry.
# 6. **Ridge as a Bayesian posterior.** Show that with prior
#    $\beta\sim N(0,\tau^2 I)$ and likelihood $y\mid\beta \sim N(X\beta,\sigma^2 I)$,
#    the posterior mode is the ridge estimate with $\lambda=\sigma^2/\tau^2$.
#    What is the corresponding prior for lasso?
# 7. **Weighted least squares.** The residual variance grows with `vol_21`.
#    Implement WLS with weights $1/\widehat{\mathrm{Var}}(\varepsilon_i)$ and
#    compare its efficiency (SEs) to OLS with White SEs. When is each preferable?
# 8. **The honest backtest.** Take the best walk-forward ridge model for
#    `y_ret_fwd1`, form a daily long-short portfolio from the cross-sectional
#    rank of its predictions, and compute the Sharpe. Then subtract 1 basis
#    point per unit of turnover. Does anything survive? (Full treatment in
#    notebook 07.)
#
# ---
# **Next:** [03 · Logistic regression and classification metrics](03_logistic_regression.ipynb)
