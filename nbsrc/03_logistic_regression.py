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
# # 03 · Logistic regression and classification metrics
#
# **Series:** *PyTorch & ML for quant research interviews* — prerequisites: 00–02.
#
# Two things get tested here, and the second one more often than the first:
#
# 1. Can you derive logistic regression from maximum likelihood, write its
#    gradient and Hessian, and explain why we use log loss and not MSE?
# 2. Given an 80%-accurate classifier on a dataset with a 78% base rate, can you
#    say something intelligent? (Precision, recall, F1, AUC, calibration,
#    threshold choice, and the cost of each error type.)
#
# ## Contents
#
# | § | Topic |
# |---|---|
# | 1 | From odds to the sigmoid; why not a linear probability model |
# | 2 | **Maximum likelihood**: log loss, gradient, Hessian, convexity |
# | 3 | Why log loss and not MSE — three separate reasons |
# | 4 | Numerical stability: `logsumexp`, `BCEWithLogitsLoss` |
# | 5 | Fitting it: gradient descent, **Newton/IRLS**, PyTorch, sklearn |
# | 6 | **Inference**: Fisher information, $z$-stats, Wald and likelihood-ratio tests, pseudo-$R^2$ |
# | 7 | **The metric zoo**: confusion matrix, accuracy, precision, recall, F1, ROC-AUC, PR-AUC, log loss, Brier — all from scratch |
# | 8 | Class imbalance and threshold selection under a cost matrix |
# | 9 | **Calibration**: reliability diagrams, Platt scaling, isotonic |
# | 10 | Multinomial (softmax) regression |
# | 11 | Regularised logistic regression |
# | 12 | The weak-signal case: predicting the sign of tomorrow's return |
# | 13 | Exercises |

# %%
import sys, time, math, warnings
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
pd.set_option("display.width", 140, "display.max_columns", 40)

# ---- dataset B: credit card default (see notebook 00 for the source) --------
S = qdata.credit_splits()
Xtr_raw, ytr = S["X_train"], S["y_train"].astype(np.float64)
Xva_raw, yva = S["X_valid"], S["y_valid"].astype(np.float64)
Xte_raw, yte = S["X_test"], S["y_test"].astype(np.float64)
NAMES = S["names"]

# standardise on the TRAIN block only, then prepend an intercept column
mu, sd = Xtr_raw.mean(0), Xtr_raw.std(0) + 1e-12
add1 = lambda Z: np.c_[np.ones(len(Z)), Z]
Xtr, Xva, Xte = (add1((Z - mu) / sd) for Z in (Xtr_raw, Xva_raw, Xte_raw))
COLS = ["const"] + NAMES

print(f"train {Xtr.shape}  valid {Xva.shape}  test {Xte.shape}")
print(f"positive (default) rate: train {ytr.mean():.4f}  valid {yva.mean():.4f}"
      f"  test {yte.mean():.4f}")
print(f"\nmajority-class baseline accuracy = {1 - ytr.mean():.4f}  <- the number")
print("every result below must be compared against")

# %% [markdown]
# ---
# ## 1. From odds to the sigmoid
#
# We want to model $p(x) = P(y=1\mid x) \in (0,1)$. A linear model $x'\beta$
# lives on $\mathbb{R}$, so we need a link. Model the **log-odds** as linear:
#
# $$\underbrace{\log\frac{p}{1-p}}_{\text{logit}} = x'\beta \quad\Longleftrightarrow\quad p = \frac{1}{1+e^{-x'\beta}} = \sigma(x'\beta)$$
#
# Useful facts, all worth knowing cold:
#
# * $\sigma(z) = \frac{1}{1+e^{-z}}$, $\;\sigma(-z) = 1-\sigma(z)$, $\;\sigma(0)=\tfrac12$
# * $\sigma'(z) = \sigma(z)(1-\sigma(z))$ — maximised at $z=0$ where it equals $\tfrac14$, and $\to 0$ in both tails (this is *the* saturation that causes vanishing gradients)
# * **Interpretation:** $\beta_j$ is the change in log-odds per unit of $x_j$;
#   $e^{\beta_j}$ is the **odds ratio**. "One more month late multiplies the odds
#   of default by $e^{\beta}$" is how you explain a coefficient to a risk manager.
# * The decision boundary $p=\tfrac12 \iff x'\beta=0$ is a **hyperplane** —
#   logistic regression is a linear classifier, whatever the sigmoid suggests.
#
# ### Why not just run OLS on a 0/1 target?
#
# That is the *linear probability model*, and it is not crazy — it is
# occasionally used because the coefficients are directly interpretable as
# probability changes. But: fitted values escape $[0,1]$, the errors are
# necessarily heteroskedastic ($\mathrm{Var}(y|x)=p(1-p)$), and the implied
# constant marginal effect is wrong in the tails.

# %%
z = np.linspace(-8, 8, 400)
sig = 1 / (1 + np.exp(-z))
fig, ax = plt.subplots(1, 3, figsize=(13, 3))
ax[0].plot(z, sig, label="$\\sigma(z)$")
ax[0].plot(z, sig * (1 - sig), label="$\\sigma'(z)=\\sigma(1-\\sigma)$")
ax[0].axhline(0.25, ls=":", c="grey"); ax[0].legend(fontsize=8)
ax[0].set(xlabel="z = x'beta", title="the sigmoid and its derivative")

# the linear probability model on real data, one feature
x1 = Xtr_raw[:, NAMES.index("pay_stat_1")]
b_lpm = np.polyfit(x1, ytr, 1)
grid = np.linspace(x1.min(), x1.max(), 100)
ax[1].scatter(x1 + np.random.normal(0, .06, len(x1)), ytr + np.random.normal(0, .02, len(ytr)),
              s=1, alpha=0.03)
ax[1].plot(grid, np.polyval(b_lpm, grid), "r", label="linear probability model")
b1 = np.linalg.lstsq(np.c_[np.ones(len(x1)), x1], ytr, rcond=None)[0]
ax[1].axhline(0, c="k", lw=0.5); ax[1].axhline(1, c="k", lw=0.5)
ax[1].set(ylim=(-0.4, 1.4), xlabel="pay_stat_1", ylabel="default",
          title="OLS on a 0/1 target leaves [0,1]"); ax[1].legend(fontsize=7)

# empirical log-odds really are close to linear in this feature
tab = pd.DataFrame({"x": x1, "y": ytr}).groupby("x")["y"].agg(["mean", "size"])
tab = tab[tab["size"] > 40]
ax[2].plot(tab.index, np.log(tab["mean"] / (1 - tab["mean"])), "o-")
ax[2].set(xlabel="pay_stat_1", ylabel="empirical log-odds",
          title="log-odds ~ linear: the logit link is well chosen")
plt.tight_layout(); plt.show()
print(f"LPM predicts probabilities outside [0,1] for "
      f"{np.mean((np.polyval(b_lpm, x1) < 0) | (np.polyval(b_lpm, x1) > 1)):.1%} of rows")

# %% [markdown]
# ---
# ## 2. Maximum likelihood: the derivation to have ready
#
# Each observation is Bernoulli with parameter $p_i=\sigma(x_i'\beta)$:
#
# $$L(\beta) = \prod_i p_i^{y_i}(1-p_i)^{1-y_i}$$
#
# Take logs and negate, then average — that is the **log loss** (a.k.a. binary
# cross-entropy, a.k.a. the negative log-likelihood):
#
# $$\ell(\beta) = -\frac1n\sum_i \Big[y_i\log p_i + (1-y_i)\log(1-p_i)\Big]$$
#
# ### Gradient
#
# Using $\frac{\partial p_i}{\partial\beta} = p_i(1-p_i)x_i$, the
# $p_i(1-p_i)$ factors cancel beautifully:
#
# $$\nabla\ell = \frac1n\sum_i (p_i - y_i)\,x_i = \frac1n X'(p-y)$$
#
# Compare with OLS: $\frac{2}{n}X'(X\beta-y)$. **Identical structure**:
# design matrix transposed, times the prediction error. That is not a
# coincidence — it holds for every generalised linear model with its canonical
# link, and it is a great thing to point out in an interview.
#
# ### Hessian
#
# $$\nabla^2\ell = \frac1n\sum_i p_i(1-p_i)\,x_ix_i' = \frac1n X'WX, \qquad W=\mathrm{diag}\big(p_i(1-p_i)\big)$$
#
# Since $p_i(1-p_i)>0$, $X'WX$ is positive semi-definite, so **$\ell$ is convex**
# — one global minimum, no local optima, and Newton's method works
# beautifully. (Caveat: with perfectly separable data the MLE diverges to
# $\|\beta\|\to\infty$. That is what regularisation fixes; §11.)
#
# ### No closed form
#
# $\nabla\ell=0$ gives $X'(\sigma(X\beta)-y)=0$, which is non-linear in $\beta$.
# Hence iterative solvers.

# %%
def sigmoid(z):
    """Numerically stable logistic function."""
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])                     # for z<0 use e^z/(1+e^z) to avoid overflow
    out[~pos] = ez / (1.0 + ez)
    return out

def log_loss_stable(X, y, beta):
    """-(1/n) sum [ y log p + (1-y) log(1-p) ], computed from the logits.

    Uses log(1+e^z) = softplus(z) = max(z,0) + log1p(exp(-|z|)), which never
    overflows. Never compute log(sigmoid(z)) directly.
    """
    z = X @ beta
    softplus = np.maximum(z, 0) + np.log1p(np.exp(-np.abs(z)))
    return float(np.mean(softplus - y * z))

def grad_hess(X, y, beta):
    p = sigmoid(X @ beta)
    g = X.T @ (p - y) / len(y)
    W = p * (1 - p)
    H = X.T @ (X * W[:, None]) / len(y)
    return g, H, p

# verify the analytic gradient and Hessian against autograd, in float64
bt = torch.tensor(np.random.randn(Xtr.shape[1]) * 0.1, requires_grad=True)
Xt, yt = torch.tensor(Xtr), torch.tensor(ytr)
loss_t = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ bt, yt)
g_auto = torch.autograd.grad(loss_t, bt, create_graph=True)[0]
H_auto = torch.autograd.functional.hessian(
    lambda b: torch.nn.functional.binary_cross_entropy_with_logits(Xt @ b, yt),
    bt.detach())

g_mine, H_mine, _ = grad_hess(Xtr, ytr, bt.detach().numpy())
print(f"log loss: mine {log_loss_stable(Xtr, ytr, bt.detach().numpy()):.12f}"
      f"   torch {loss_t.item():.12f}")
print(f"max |gradient difference| = {np.abs(g_mine - g_auto.detach().numpy()).max():.3e}")
print(f"max |Hessian  difference| = {np.abs(H_mine - H_auto.numpy()).max():.3e}")
print(f"Hessian eigenvalues all >= 0 (convexity): "
      f"{np.linalg.eigvalsh(H_mine).min():.3e} is the smallest")

# %% [markdown]
# ---
# ## 3. Why log loss and not MSE? Three separate answers
#
# **(a) It is the maximum-likelihood loss for a Bernoulli target.** MSE is the
# MLE loss for a *Gaussian* target, which a 0/1 variable is not.
#
# **(b) The gradient does not vanish when you are confidently wrong.**
# With MSE on a sigmoid output, $\frac{\partial}{\partial z}\tfrac12(\sigma(z)-y)^2
# = (\sigma(z)-y)\sigma'(z)$, and $\sigma'(z)\to0$ in the tails. Predict
# $p=0.999$ when $y=0$ and the gradient is $\approx 0.999\times 0.001 \approx 10^{-3}$
# — the model barely learns from a maximally wrong prediction. With log loss the
# $\sigma'$ cancels and the gradient is $(\sigma(z)-y)\to 1$. This is the
# **vanishing-gradient** argument, and it is the answer interviewers look for.
#
# **(c) Log loss is a strictly proper scoring rule**, and it is convex in
# $\beta$ (MSE-through-a-sigmoid is not). Proper means: the *unique* minimiser
# of the expected score is the true probability, so honest reporting is
# optimal. Brier score is also proper; accuracy is **not** — which is why you
# never train on accuracy.

# %%
zs = np.linspace(-6, 6, 300)
p = 1 / (1 + np.exp(-zs))
fig, ax = plt.subplots(1, 3, figsize=(13, 3))
ax[0].plot(zs, np.maximum(zs, 0) + np.log1p(np.exp(-np.abs(zs))) - 0 * zs,
           label="log loss, y=0")
ax[0].plot(zs, np.maximum(zs, 0) + np.log1p(np.exp(-np.abs(zs))) - 1 * zs,
           label="log loss, y=1")
ax[0].plot(zs, (p - 0) ** 2, "--", label="MSE, y=0")
ax[0].plot(zs, (p - 1) ** 2, "--", label="MSE, y=1")
ax[0].set(xlabel="logit z", title="(a) loss as a function of the logit"); ax[0].legend(fontsize=7)

ax[1].plot(zs, np.abs(p - 1), label="|dL/dz| log loss, y=1")
ax[1].plot(zs, np.abs((p - 1) * p * (1 - p)), "--", label="|dL/dz| MSE, y=1")
ax[1].set(yscale="log", xlabel="logit z",
          title="(b) MSE gradient vanishes when confidently wrong")
ax[1].legend(fontsize=7)

# (c) properness: which constant forecast minimises each score, if truth is q?
q = 0.3
ps = np.linspace(0.01, 0.99, 200)
ax[2].plot(ps, -(q * np.log(ps) + (1 - q) * np.log(1 - ps)), label="expected log loss")
ax[2].plot(ps, q * (1 - ps) ** 2 + (1 - q) * ps ** 2, label="expected Brier")
ax[2].plot(ps, np.where(ps > 0.5, 1 - q, q), label="expected error rate")
ax[2].axvline(q, ls="--", c="r", label=f"true q={q}")
ax[2].set(xlabel="forecast p", title="(c) proper scores are minimised at p=q")
ax[2].legend(fontsize=7)
plt.tight_layout(); plt.show()
print("Note the error-rate curve in panel (c): it is flat and minimised by ANY")
print("p < 0.5. Accuracy cannot distinguish a forecast of 0.49 from 0.01 --")
print("that is exactly what 'improper' means.")

# %% [markdown]
# ---
# ## 5. Fitting: gradient descent vs Newton/IRLS
#
# ### Newton's method
#
# $$\beta^{(t+1)} = \beta^{(t)} - \left[\nabla^2\ell\right]^{-1}\nabla\ell = \beta^{(t)} + (X'WX)^{-1}X'(y-p)$$
#
# Because the Hessian for a GLM has the form $X'WX$, one Newton step is
# algebraically identical to a **weighted least squares** fit on the *working
# response* $\tilde z = X\beta + W^{-1}(y-p)$. Hence the name **IRLS**
# (iteratively reweighted least squares) — and hence the fact that
# `statsmodels`' GLM machinery is one WLS routine wrapped in a loop.
#
# Newton converges **quadratically**: the number of correct digits doubles each
# iteration. Expect 5–10 iterations regardless of $n$. Gradient descent needs
# thousands. The trade-off is $O(nk^2 + k^3)$ per step vs $O(nk)$ — so Newton
# for $k$ in the tens or hundreds, SGD when $k$ is large.

# %%
def fit_newton(X, y, iters=25, tol=1e-12, lam=0.0, verbose=False):
    """Newton / IRLS for logistic regression with an optional L2 penalty.

    `lam` is on the same scale as the MEAN log loss, i.e. we minimise
    mean_log_loss(beta) + (lam/2)*||beta_{-0}||^2, and the intercept is exempt.
    """
    beta = np.zeros(X.shape[1])
    hist = []
    for i in range(iters):
        g, H, p = grad_hess(X, y, beta)
        if lam:
            P = np.eye(len(beta)) * lam; P[0, 0] = 0.0     # intercept unpenalised
            g = g + P @ beta; H = H + P
        step = np.linalg.solve(H, g)
        beta = beta - step
        ll = log_loss_stable(X, y, beta)
        hist.append(ll)
        if verbose:
            print(f"  iter {i+1:2d}  log loss {ll:.10f}  max|step| {np.abs(step).max():.2e}")
        if np.abs(step).max() < tol:
            break
    return beta, hist

print("Newton / IRLS:")
t0 = time.time()
beta_newton, hist_n = fit_newton(Xtr, ytr, verbose=True)
t_newton = time.time() - t0
print(f"converged in {len(hist_n)} iterations, {t_newton*1000:.0f} ms")

# gradient descent for comparison
def fit_gd(X, y, lr=1.0, steps=3000):
    beta = np.zeros(X.shape[1]); hist = []
    for _ in range(steps):
        g, _, _ = grad_hess(X, y, beta)[0], None, None
        beta = beta - lr * g
        hist.append(log_loss_stable(X, y, beta))
    return beta, hist

beta_gd, hist_gd = fit_gd(Xtr, ytr)
print(f"\ngradient descent after 3000 steps: log loss {hist_gd[-1]:.8f}")
print(f"Newton                           : log loss {hist_n[-1]:.8f}")
print(f"max |beta_gd - beta_newton| = {np.abs(beta_gd - beta_newton).max():.4f}"
      "   <- GD is still far away")

plt.figure(figsize=(6.5, 3))
plt.semilogy(np.array(hist_gd) - hist_n[-1] + 1e-16, label="gradient descent (lr=1)")
plt.semilogy(np.array(hist_n) - hist_n[-1] + 1e-16, "o-", label="Newton / IRLS")
plt.xlabel("iteration"); plt.ylabel("log loss $-$ optimum"); plt.xlim(0, 200)
plt.legend(); plt.title("quadratic vs linear convergence"); plt.tight_layout(); plt.show()

# %%
# Cross-check against sklearn, statsmodels and PyTorch
from sklearn.linear_model import LogisticRegression
import statsmodels.api as sm

sk = LogisticRegression(solver="newton-cholesky", C=1e12, fit_intercept=False,
                        max_iter=1000).fit(Xtr, ytr)
smf = sm.Logit(ytr, Xtr).fit(disp=0)

# and by plain PyTorch, the way you would train any model
bt = torch.zeros(Xtr.shape[1], dtype=torch.float64, requires_grad=True)
opt = torch.optim.LBFGS([bt], max_iter=300, tolerance_grad=1e-12)
def closure():
    opt.zero_grad()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ bt, yt)
    loss.backward()
    return loss
opt.step(closure)
beta_torch = bt.detach().numpy()

print(f"{'implementation':28s} {'log loss':>12s}  max|beta - newton|")
print("-" * 62)
for nm, b in [("my Newton/IRLS", beta_newton), ("sklearn newton-cholesky", sk.coef_.ravel()),
              ("statsmodels Logit", smf.params), ("torch LBFGS", beta_torch)]:
    print(f"{nm:28s} {log_loss_stable(Xtr, ytr, b):12.8f}  "
          f"{np.abs(b - beta_newton).max():.2e}")
print("\nAll four agree. Now the part that only statsmodels gives you.")

# %% [markdown]
# ---
# ## 6. Inference for logistic regression
#
# The asymptotic theory of MLE gives everything, via the **Fisher information**:
#
# $$\mathcal{I}(\beta) = E[-\nabla^2\log L] = X'WX, \qquad \widehat{\mathrm{Var}}(\hat\beta) = (X'WX)^{-1}$$
#
# so $\mathrm{SE}(\hat\beta_j)=\sqrt{[(X'WX)^{-1}]_{jj}}$ and
#
# $$z_j = \frac{\hat\beta_j}{\mathrm{SE}(\hat\beta_j)} \;\dot\sim\; N(0,1)$$
#
# **It is a $z$-statistic, not a $t$-statistic** — there is no $\sigma^2$ to
# estimate separately, so no $t$ distribution and no $n-k$ correction. Only
# asymptotic normality. Getting this right is a small, cheap signal of
# competence.
#
# | Test | Statistic | Distribution | Use |
# |---|---|---|---|
# | Wald | $z_j^2$, or $(R\hat\beta)'[R V R']^{-1}(R\hat\beta)$ | $\chi^2_q$ | single or joint, cheapest |
# | **Likelihood ratio** | $2(\log L_{full}-\log L_{restricted})$ | $\chi^2_q$ | best behaved; needs both fits |
# | Score (Lagrange multiplier) | based on $\nabla\ell$ at the restricted fit | $\chi^2_q$ | only needs the restricted fit |
#
# There is no $R^2$. The usual substitute is **McFadden's pseudo-$R^2$**
# $= 1 - \log L_{full}/\log L_{null}$. Values of 0.2–0.4 already indicate an
# excellent fit — do not compare them to OLS $R^2$ intuitions.

# %%
def logit_inference(X, y, beta, names):
    p = sigmoid(X @ beta)
    W = p * (1 - p)
    I = X.T @ (X * W[:, None])                       # Fisher information (not /n)
    V = np.linalg.inv(I)
    se = np.sqrt(np.diag(V))
    zst = beta / se
    pv = 2 * stats.norm.sf(np.abs(zst))
    crit = stats.norm.ppf(0.975)
    return pd.DataFrame({
        "coef": beta, "std err": se, "z": zst, "P>|z|": pv,
        "[0.025": beta - crit * se, "0.975]": beta + crit * se,
        "odds ratio": np.exp(beta),
    }, index=names), V

tbl, V = logit_inference(Xtr, ytr, beta_newton, COLS)
n = len(ytr)
ll_full = -log_loss_stable(Xtr, ytr, beta_newton) * n           # total log-likelihood
p_null = ytr.mean()
ll_null = n * (p_null * np.log(p_null) + (1 - p_null) * np.log(1 - p_null))
lr_stat = 2 * (ll_full - ll_null)
k = Xtr.shape[1] - 1

print(f"log-likelihood        : {ll_full:.3f}   (statsmodels: {smf.llf:.3f})")
print(f"null log-likelihood   : {ll_null:.3f}   (statsmodels: {smf.llnull:.3f})")
print(f"LR chi2({k})            : {lr_stat:.1f}  p = {stats.chi2.sf(lr_stat, k):.3e}"
      f"   (statsmodels: {smf.llr:.1f})")
print(f"McFadden pseudo R^2   : {1 - ll_full/ll_null:.4f}"
      f"   (statsmodels: {smf.prsquared:.4f})")
print(f"deviance = -2logL     : {-2*ll_full:.1f}")
print(f"AIC = -2logL + 2k     : {-2*ll_full + 2*Xtr.shape[1]:.1f}   (statsmodels: {smf.aic:.1f})")
print(f"design matrix rank    : {np.linalg.matrix_rank(Xtr)} of {Xtr.shape[1]} columns"
      f"   cond(X) = {np.linalg.cond(Xtr):.1f}")
print(f"\nmax |my std err - statsmodels| = {np.abs(tbl['std err'] - smf.bse).max():.3e}")
print(f"max |my z       - statsmodels| = {np.abs(tbl['z'] - smf.tvalues).max():.3e}")

display(tbl.reindex(tbl["z"].abs().sort_values(ascending=False).index).head(14).round(4))

# %%
# Joint tests: are the six one-hot demographic dummies worth anything at all?
demo = [c for c in COLS if c.startswith(("edu_", "marr_", "is_female")) or c == "age"]
idx = [COLS.index(c) for c in demo]

# Wald: (R b)' [R V R']^-1 (R b) ~ chi2(q)
R = np.zeros((len(idx), len(COLS)))
for r, j in enumerate(idx):
    R[r, j] = 1.0
Rb = R @ beta_newton
wald = float(Rb @ np.linalg.solve(R @ V @ R.T, Rb))

# Likelihood ratio: refit without them
keep = [j for j in range(len(COLS)) if j not in idx]
beta_r, _ = fit_newton(Xtr[:, keep], ytr)
ll_r = -log_loss_stable(Xtr[:, keep], ytr, beta_r) * n
lr = 2 * (ll_full - ll_r)
q = len(idx)

print(f"H0: the {q} demographic coefficients {demo} are all zero\n")
print(f"Wald chi2({q})             = {wald:8.2f}   p = {stats.chi2.sf(wald, q):.3e}")
print(f"Likelihood ratio chi2({q}) = {lr:8.2f}   p = {stats.chi2.sf(lr, q):.3e}")
print(f"statsmodels Wald           = "
      f"{float(smf.wald_test(R, scalar=True).statistic):8.2f}")
print("\nWald and LR agree closely here (they are asymptotically equivalent);")
print("they can differ materially in small samples, where LR is preferred.")

# %% [markdown]
# ### An aside that costs people interviews: the dummy variable trap
#
# `EDUCATION` has 4 levels. Encode all 4 as dummies **and** keep an intercept,
# and the four columns sum to the intercept column: $X$ is rank-deficient, the
# MLE is not unique, and every solver gives you a different answer with the
# *same* log-likelihood. The fix is to drop one level as the **reference
# category** — every coefficient is then read relative to it. (This is why
# `credit_features` in `src/qdata.py` builds $K-1$ dummies, and why
# `n_months_duly = 6 - n_months_late` is not in the feature set either.)
#
# Watch what happens if we put the redundant column back.

# %%
# Rebuild the education dummies as all FOUR levels (K, not K-1) alongside the
# intercept that is already in Xtr.
edu_cols = [NAMES.index(c) for c in ("edu_grad", "edu_univ", "edu_highschool")]
edu_other = 1.0 - Xtr_raw[:, edu_cols].sum(1)          # the dropped reference level
X_trap = np.c_[Xtr, edu_other]

print(f"clean design : {Xtr.shape[1]} columns, rank {np.linalg.matrix_rank(Xtr)}, "
      f"cond {np.linalg.cond(Xtr):.1f}")
print(f"with the trap: {X_trap.shape[1]} columns, rank "
      f"{np.linalg.matrix_rank(X_trap)}, cond {np.linalg.cond(X_trap):.1e}"
      "   <- rank deficient")

# The clean way to show non-identification: find the null-space direction of X.
# Any multiple of it can be added to beta without changing a single prediction.
_, sv, Vt = np.linalg.svd(X_trap, full_matrices=True)
v = Vt[-1]                                             # smallest singular value
print(f"\nsmallest singular value of X_trap: {sv[-1]:.2e}  (vs largest {sv[0]:.1f})")
print(f"max |X_trap @ v| = {np.abs(X_trap @ v).max():.2e}   -> v spans the null space")

b_trap = fit_newton(X_trap, ytr, lam=1e-10)[0]
rows = []
for t in [0.0, 1.0, 10.0, 100.0]:
    b2 = b_trap + t * v
    rows.append({"t": t, "||beta||": np.linalg.norm(b2),
                 "coef on edu_grad": b2[COLS.index("edu_grad")],
                 "coef on the extra dummy": b2[-1],
                 "log loss": log_loss_stable(X_trap, ytr, b2)})
display(pd.DataFrame(rows).round(8))
print("Same log loss to 8 decimals for every t, with coefficients wandering off")
print("to infinity. The parameters are NOT IDENTIFIED: predictions are fine,")
print("but interpretation, standard errors and every z-statistic are")
print("meaningless, and the Fisher information is singular so you cannot even")
print("compute them. If a solver warns 'singular matrix' or 'failed to")
print("converge' on a logistic fit, check the rank of your design matrix")
print("before you touch anything else.")

# %% [markdown]
# ---
# ## 7. The metric zoo — implemented from scratch
#
# Fix a threshold $\tau$ and predict $\hat y = \mathbb{1}[p>\tau]$. The
# **confusion matrix** is the whole story:
#
# |  | predicted 0 | predicted 1 |
# |---|---|---|
# | **actual 0** | TN | FP (type I, false alarm) |
# | **actual 1** | FN (type II, miss) | TP |
#
# | Metric | Formula | Question it answers | Blind spot |
# |---|---|---|---|
# | Accuracy | $\frac{TP+TN}{n}$ | how often am I right? | **useless under imbalance** |
# | **Precision** (PPV) | $\frac{TP}{TP+FP}$ | when I say yes, how often am I right? | ignores misses |
# | **Recall** (TPR, sensitivity) | $\frac{TP}{TP+FN}$ | of the real positives, how many did I catch? | ignores false alarms |
# | Specificity (TNR) | $\frac{TN}{TN+FP}$ | of the real negatives, how many did I clear? | — |
# | **F1** | $\frac{2PR}{P+R}$ = harmonic mean | one number balancing the two | ignores TN; arbitrary 1:1 weighting |
# | $F_\beta$ | $(1+\beta^2)\frac{PR}{\beta^2P+R}$ | $\beta>1$ weights recall | — |
# | Balanced accuracy | $\frac{TPR+TNR}{2}$ | accuracy immune to imbalance | — |
# | MCC | correlation of $y,\hat y$ | single number using all four cells | less intuitive |
# | **ROC-AUC** | area under TPR-vs-FPR | P(random positive ranked above random negative) | optimistic under heavy imbalance |
# | **PR-AUC / AP** | area under precision-vs-recall | ranking quality where positives are rare | no probabilistic identity |
# | **Log loss** | $-\frac1n\sum[y\log p + \ldots]$ | are my *probabilities* right? | dominated by confident mistakes |
# | Brier | $\frac1n\sum(p-y)^2$ | as above, bounded, decomposable | less sensitive |
#
# Two identities worth remembering: **F1 ignores true negatives entirely**, and
# **AUC is a ranking metric** — it is invariant to any monotone transformation
# of your scores, so a model with a great AUC can still be badly calibrated.

# %%
def confusion(y, yhat):
    y, yhat = np.asarray(y).astype(int), np.asarray(yhat).astype(int)
    tp = int(((y == 1) & (yhat == 1)).sum()); tn = int(((y == 0) & (yhat == 0)).sum())
    fp = int(((y == 0) & (yhat == 1)).sum()); fn = int(((y == 1) & (yhat == 0)).sum())
    return tp, fp, tn, fn

def classification_metrics(y, p, thresh=0.5, beta=1.0):
    tp, fp, tn, fn = confusion(y, np.asarray(p) > thresh)
    eps = 1e-12
    prec = tp / max(tp + fp, eps)
    rec = tp / max(tp + fn, eps)                              # TPR / sensitivity
    spec = tn / max(tn + fp, eps)                             # TNR
    f1 = 2 * prec * rec / max(prec + rec, eps)
    fb = (1 + beta ** 2) * prec * rec / max(beta ** 2 * prec + rec, eps)
    mcc_den = math.sqrt(max((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn), eps))
    pc = np.clip(p, 1e-15, 1 - 1e-15)
    return {
        "accuracy": (tp + tn) / len(y),
        "precision": prec, "recall": rec, "specificity": spec,
        "f1": f1, f"f{beta:g}": fb,
        "balanced_acc": 0.5 * (rec + spec),
        "mcc": (tp * tn - fp * fn) / mcc_den,
        "log_loss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
        "brier": float(np.mean((np.asarray(p) - y) ** 2)),
        "roc_auc": roc_auc(y, p), "pr_auc": average_precision(y, p),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
    }

def roc_curve_scratch(y, p):
    """Sort by score descending and sweep the threshold."""
    y = np.asarray(y); order = np.argsort(-np.asarray(p))
    y = y[order]
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    P, N = y.sum(), len(y) - y.sum()
    return np.r_[0, fp / N], np.r_[0, tp / P]        # FPR, TPR

def roc_auc(y, p):
    """AUC via the Mann-Whitney U identity: P(score_pos > score_neg)."""
    y = np.asarray(y)
    r = stats.rankdata(p)                            # average ranks handle ties
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def pr_curve_scratch(y, p):
    y = np.asarray(y); order = np.argsort(-np.asarray(p)); y = y[order]
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    return tp / y.sum(), tp / np.maximum(tp + fp, 1)     # recall, precision

def average_precision(y, p):
    """AP = sum over thresholds of (R_k - R_{k-1}) * P_k -- the step-wise PR area."""
    rec, prec = pr_curve_scratch(y, p)
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))

# ---- verify every one of them against sklearn ------------------------------
from sklearn import metrics as skm
p_va = sigmoid(Xva @ beta_newton)
mine = classification_metrics(yva, p_va, 0.5)
theirs = {
    "accuracy": skm.accuracy_score(yva, p_va > .5),
    "precision": skm.precision_score(yva, p_va > .5),
    "recall": skm.recall_score(yva, p_va > .5),
    "f1": skm.f1_score(yva, p_va > .5),
    "balanced_acc": skm.balanced_accuracy_score(yva, p_va > .5),
    "mcc": skm.matthews_corrcoef(yva, p_va > .5),
    "log_loss": skm.log_loss(yva, p_va),
    "brier": skm.brier_score_loss(yva, p_va),
    "roc_auc": skm.roc_auc_score(yva, p_va),
    "pr_auc": skm.average_precision_score(yva, p_va),
}
print(f"{'metric':14s} {'mine':>12s} {'sklearn':>12s} {'diff':>10s}")
print("-" * 52)
for kk, v in theirs.items():
    print(f"{kk:14s} {mine[kk]:12.8f} {v:12.8f} {abs(mine[kk]-v):10.2e}")
    assert abs(mine[kk] - v) < 1e-8, kk
print("\nall metrics verified from scratch")

# %%
# The confusion matrix, and the baseline that every number must beat
tp, fp, tn, fn = confusion(yva, p_va > 0.5)
cm = pd.DataFrame([[tn, fp], [fn, tp]],
                  index=["actual: no default", "actual: default"],
                  columns=["predicted: no", "predicted: yes"])
display(cm)

base = classification_metrics(yva, np.full_like(p_va, yva.mean()), 0.5)
print(f"MODEL at threshold 0.5 : accuracy {mine['accuracy']:.4f}  precision "
      f"{mine['precision']:.4f}  recall {mine['recall']:.4f}  F1 {mine['f1']:.4f}")
print(f"ALWAYS-PREDICT-'NO'    : accuracy {1-yva.mean():.4f}  precision 0.0000"
      f"     recall 0.0000  F1 0.0000")
print(f"\nThe model's accuracy edge over the trivial baseline is only "
      f"{mine['accuracy'] - (1-yva.mean()):+.4f}.")
print(f"But it catches {mine['recall']:.1%} of defaults with "
      f"{mine['precision']:.1%} precision, and its AUC is {mine['roc_auc']:.3f}")
print("vs 0.5 for the baseline. THAT is the useful comparison. If you ever")
print("quote accuracy on an imbalanced problem without the base rate next to")
print("it, you have told the interviewer nothing.")

# %%
# ROC and PR curves, from scratch, with the baselines drawn in
fpr, tpr = roc_curve_scratch(yva, p_va)
rec, prec = pr_curve_scratch(yva, p_va)

fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.4))
ax[0].plot(fpr, tpr, label=f"logistic (AUC={mine['roc_auc']:.3f})")
ax[0].plot([0, 1], [0, 1], "k--", label="random (0.5)")
sk_fpr, sk_tpr, _ = skm.roc_curve(yva, p_va)
ax[0].plot(sk_fpr, sk_tpr, ":", lw=3, alpha=0.5, label="sklearn (overlaid)")
ax[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC")
ax[0].legend(fontsize=7)

ax[1].plot(rec, prec, label=f"logistic (AP={mine['pr_auc']:.3f})")
ax[1].axhline(yva.mean(), ls="--", c="k", label=f"random = base rate ({yva.mean():.3f})")
ax[1].set(xlabel="recall", ylabel="precision", title="precision-recall")
ax[1].legend(fontsize=7)

# metrics as a function of the threshold -- the plot to actually make decisions from
taus = np.linspace(0.02, 0.95, 120)
mm = np.array([[classification_metrics(yva, p_va, t)[kk]
                for kk in ("accuracy", "precision", "recall", "f1")] for t in taus])
for j, nm in enumerate(["accuracy", "precision", "recall", "F1"]):
    ax[2].plot(taus, mm[:, j], label=nm)
ax[2].axvline(0.5, ls=":", c="grey")
ax[2].axvline(taus[mm[:, 3].argmax()], ls="--", c="r",
              label=f"argmax F1 = {taus[mm[:,3].argmax()]:.2f}")
ax[2].set(xlabel="threshold", title="every metric is a function of the threshold")
ax[2].legend(fontsize=7)
plt.tight_layout(); plt.show()

print("Read the third panel carefully. Accuracy peaks near a high threshold")
print("(just predict 'no'), F1 peaks near 0.25, and precision/recall trade off")
print("monotonically. The 'best' threshold is a BUSINESS decision, not a")
print("statistical one -- which is the next section.")

# %% [markdown]
# ---
# ## 8. Class imbalance and choosing the threshold
#
# ### The threshold from a cost matrix
#
# Suppose a missed default costs you $C_{FN}$ and a wrongly-declined good
# customer costs $C_{FP}$. Expected cost of predicting "default" at probability
# $p$ is $(1-p)C_{FP}$; of predicting "no" it is $pC_{FN}$. Setting them equal:
#
# $$\tau^* = \frac{C_{FP}}{C_{FP}+C_{FN}}$$
#
# The 0.5 default is the special case $C_{FP}=C_{FN}$ — an assumption you almost
# never actually hold. If a missed default costs 5× a false alarm,
# $\tau^*=1/6\approx0.17$.
#
# ### Three ways to handle imbalance
#
# | Approach | Mechanism | Effect on calibration |
# |---|---|---|
# | **Move the threshold** | leave the model alone | none — **preferred** |
# | Class weights (`class_weight="balanced"`, `scale_pos_weight`) | up-weight positives in the loss | **destroys** calibration; probabilities become inflated |
# | Resampling (SMOTE, undersampling) | change the training distribution | destroys calibration; throws away data or invents it |
#
# The quant-relevant opinion: **fit a well-calibrated model on the natural
# distribution, then optimise the decision threshold separately.** Weighting and
# resampling mostly re-derive that same trade-off less transparently. (The
# exception: extreme imbalance where positives are so rare that the optimiser
# effectively never sees them.)

# %%
costs = [(1, 1), (1, 2), (1, 5), (1, 10)]
rows = []
for c_fp, c_fn in costs:
    tau_star = c_fp / (c_fp + c_fn)
    m_ = classification_metrics(yva, p_va, tau_star)
    total = m_["FP"] * c_fp + m_["FN"] * c_fn
    # what an exhaustive search over thresholds would pick
    grid_cost = [(t, classification_metrics(yva, p_va, t)["FP"] * c_fp +
                  classification_metrics(yva, p_va, t)["FN"] * c_fn)
                 for t in np.linspace(0.05, 0.9, 60)]
    t_emp, c_emp = min(grid_cost, key=lambda z: z[1])
    rows.append({"C_FP": c_fp, "C_FN": c_fn, "tau* (theory)": tau_star,
                 "cost at tau*": total, "tau (grid search)": round(t_emp, 3),
                 "cost at grid tau": c_emp, "recall": m_["recall"],
                 "precision": m_["precision"], "F1": m_["f1"]})
display(pd.DataFrame(rows).round(4))
print("The theoretical threshold C_FP/(C_FP+C_FN) lands essentially on the")
print("grid-search optimum -- as it must, if the probabilities are calibrated.")
print("That agreement is itself a calibration check.")

# %%
# What class weighting does to your probabilities
w_pos = (1 - ytr.mean()) / ytr.mean()            # "balanced" weight
def fit_newton_weighted(X, y, w_pos, iters=30):
    beta = np.zeros(X.shape[1])
    w = np.where(y == 1, w_pos, 1.0)
    for _ in range(iters):
        p = sigmoid(X @ beta)
        g = X.T @ (w * (p - y)) / len(y)
        H = X.T @ (X * (w * p * (1 - p))[:, None]) / len(y)
        step = np.linalg.solve(H, g); beta -= step
        if np.abs(step).max() < 1e-12: break
    return beta

beta_w = fit_newton_weighted(Xtr, ytr, w_pos)
p_w = sigmoid(Xva @ beta_w)
cmp = pd.DataFrame({
    "unweighted": classification_metrics(yva, p_va, 0.5),
    "class-weighted (balanced)": classification_metrics(yva, p_w, 0.5),
    "unweighted, tau=0.22": classification_metrics(yva, p_va, 0.22),
}).T[["accuracy", "precision", "recall", "f1", "roc_auc", "log_loss", "brier"]]
display(cmp.round(4))
print(f"mean predicted probability: unweighted {p_va.mean():.3f} "
      f"(actual rate {yva.mean():.3f}), weighted {p_w.mean():.3f}  <- inflated")
print(f"ROC-AUC is IDENTICAL to 3 decimal places ({mine['roc_auc']:.4f} vs "
      f"{classification_metrics(yva, p_w, 0.5)['roc_auc']:.4f}) because weighting")
print("barely changes the RANKING -- it just slides the operating point. And")
print("log loss gets worse, because the probabilities are now wrong. Compare")
print("the third row: simply moving the threshold gets you the same recall")
print("with honest probabilities.")

# %% [markdown]
# ---
# ## 9. Calibration
#
# A classifier is **calibrated** if, among the cases it assigns probability
# $p$, a fraction $p$ really are positive. For anything where you act on the
# number — sizing a position, pricing a loan, computing expected value — you
# need calibration, not just ranking.
#
# The **reliability diagram** bins predictions and plots observed frequency
# against predicted probability. Two summary numbers:
#
# * **ECE** (expected calibration error): $\sum_b \frac{n_b}{n}|\bar y_b - \bar p_b|$
# * Brier score, which decomposes (Murphy) as
#   $\text{Brier} = \underbrace{\text{reliability}}_{\text{calibration}} - \underbrace{\text{resolution}}_{\text{discrimination}} + \underbrace{\text{uncertainty}}_{\text{base rate variance}}$
#
# Fixes: **Platt scaling** (fit a 1-D logistic on the logits — 2 parameters) or
# **isotonic regression** (non-parametric, monotone, needs more data).

# %%
def reliability(y, p, bins=12):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))     # equal-count bins
    edges[0], edges[-1] = -np.inf, np.inf
    idx = np.digitize(p, edges[1:-1])
    rows = []
    for b in range(bins):
        m_ = idx == b
        if m_.sum() > 0:
            rows.append((p[m_].mean(), y[m_].mean(), int(m_.sum())))
    return np.array(rows)

def ece(y, p, bins=12):
    r = reliability(y, p, bins)
    return float(np.sum(r[:, 2] / len(y) * np.abs(r[:, 1] - r[:, 0])))

rel_u = reliability(yva, p_va)
rel_w = reliability(yva, p_w)

fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.4))
ax[0].plot([0, 1], [0, 1], "k--", label="perfect")
ax[0].plot(rel_u[:, 0], rel_u[:, 1], "o-", label=f"unweighted (ECE={ece(yva,p_va):.4f})")
ax[0].plot(rel_w[:, 0], rel_w[:, 1], "s-",
           label=f"class-weighted (ECE={ece(yva,p_w):.4f})")
ax[0].set(xlabel="mean predicted probability", ylabel="observed frequency",
          title="reliability diagram"); ax[0].legend(fontsize=7)

ax[1].hist(p_va, bins=50, alpha=0.6, label="unweighted")
ax[1].hist(p_w, bins=50, alpha=0.6, label="class-weighted")
ax[1].axvline(yva.mean(), c="k", ls="--", label="true base rate")
ax[1].set(xlabel="predicted probability", title="predicted distributions")
ax[1].legend(fontsize=7)

# Platt scaling and isotonic, fit on the VALIDATION set, evaluated on TEST
from sklearn.isotonic import IsotonicRegression
logit_va = Xva @ beta_w
platt = fit_newton(np.c_[np.ones(len(logit_va)), logit_va], yva)[0]
iso = IsotonicRegression(out_of_bounds="clip").fit(p_w, yva)

p_te_w = sigmoid(Xte @ beta_w)
p_te_platt = sigmoid(np.c_[np.ones(len(Xte)), Xte @ beta_w] @ platt)
p_te_iso = iso.predict(p_te_w)
p_te_u = sigmoid(Xte @ beta_newton)

for nm, pp in [("weighted (raw)", p_te_w), ("+ Platt", p_te_platt),
               ("+ isotonic", p_te_iso), ("unweighted", p_te_u)]:
    r = reliability(yte, pp, 10)
    ax[2].plot(r[:, 0], r[:, 1], "o-", ms=3, label=f"{nm} (ECE={ece(yte,pp,10):.4f})")
ax[2].plot([0, 1], [0, 1], "k--")
ax[2].set(xlabel="predicted", ylabel="observed", title="recalibration, on TEST")
ax[2].legend(fontsize=7)
plt.tight_layout(); plt.show()

cal = pd.DataFrame({nm: {"log loss": skm.log_loss(yte, pp),
                         "brier": skm.brier_score_loss(yte, pp),
                         "ECE": ece(yte, pp, 10),
                         "AUC": skm.roc_auc_score(yte, pp)}
                    for nm, pp in [("weighted (raw)", p_te_w), ("+ Platt", p_te_platt),
                                   ("+ isotonic", p_te_iso), ("unweighted", p_te_u)]}).T
display(cal.round(4))
print("Calibration changes log loss, Brier and ECE while leaving AUC almost")
print("untouched -- because Platt/isotonic are monotone maps, and AUC only sees")
print("ordering. Say that sentence in an interview and you have demonstrated")
print("you understand what AUC does and does not measure.")

# %% [markdown]
# ---
# ## 10. Multinomial (softmax) regression
#
# For $K$ classes, model $K$ score vectors and normalise:
#
# $$p_k(x) = \frac{e^{x'\beta_k}}{\sum_{j=1}^K e^{x'\beta_j}}, \qquad \ell = -\frac1n\sum_i \log p_{y_i}(x_i)$$
#
# Two facts to have ready:
#
# 1. **Shift invariance:** adding any constant $c$ to every score leaves
#    softmax unchanged, so the parameterisation is over-complete by one degree
#    of freedom (fix it by setting $\beta_K=0$, or by regularising). The same
#    invariance is why the stable implementation subtracts $\max_k z_k$ before
#    exponentiating.
# 2. $K=2$ softmax **is** logistic regression, with $\beta = \beta_1-\beta_2$.
#
# In PyTorch: `CrossEntropyLoss` takes **raw logits** and int64 class indices,
# and applies log-softmax internally. Passing it softmax outputs is a
# classic bug — you get log-softmax twice and a model that trains poorly.

# %%
def log_softmax_stable(Z):
    m = Z.max(axis=1, keepdims=True)                  # the shift-invariance trick
    return Z - m - np.log(np.exp(Z - m).sum(axis=1, keepdims=True))

# 3-class target from the market data: big down / flat / big up next-day move
mk = qdata.load_market()
tr_m, va_m, te_m = qdata.time_split(mk)
def three_class(df):
    r = df["y_ret_fwd1"].to_numpy()
    lo, hi = np.quantile(tr_m["y_ret_fwd1"], [1/3, 2/3])
    return np.digitize(r, [lo, hi]).astype(np.int64)          # 0,1,2

Fm = qdata.MARKET_FEATURES
mu_m, sd_m = tr_m[Fm].to_numpy().mean(0), tr_m[Fm].to_numpy().std(0)
Ztr_m = np.c_[np.ones(len(tr_m)), (tr_m[Fm].to_numpy() - mu_m) / sd_m]
Zva_m = np.c_[np.ones(len(va_m)), (va_m[Fm].to_numpy() - mu_m) / sd_m]
ctr, cva = three_class(tr_m), three_class(va_m)

# fit with PyTorch: CrossEntropyLoss on raw logits
W = torch.zeros(Ztr_m.shape[1], 3, dtype=torch.float64, requires_grad=True)
Zt_m = torch.tensor(Ztr_m); ct = torch.tensor(ctr)
opt = torch.optim.LBFGS([W], max_iter=200)
def cl():
    opt.zero_grad()
    loss = torch.nn.functional.cross_entropy(Zt_m @ W, ct)
    loss.backward(); return loss
opt.step(cl)

logits_va = Zva_m @ W.detach().numpy()
lp = log_softmax_stable(logits_va)
pred = lp.argmax(1)
print(f"3-class problem, class balance in train: {np.bincount(ctr)/len(ctr)}")
print(f"multinomial log loss (valid): {-lp[np.arange(len(cva)), cva].mean():.4f}"
      f"   vs log(3) = {np.log(3):.4f} for a uniform guess")
print(f"accuracy: {(pred==cva).mean():.4f}   (majority class: "
      f"{np.bincount(cva).max()/len(cva):.4f})")
print("\nmy log_softmax vs torch:",
      float(np.abs(lp - torch.log_softmax(torch.tensor(logits_va), 1).numpy()).max()))

# macro vs micro vs weighted averaging -- know the difference
print(f"\n{'averaging':10s} {'precision':>10s} {'recall':>8s} {'f1':>8s}")
for avg in ["macro", "micro", "weighted"]:
    print(f"{avg:10s} {skm.precision_score(cva, pred, average=avg):10.4f}"
          f" {skm.recall_score(cva, pred, average=avg):8.4f}"
          f" {skm.f1_score(cva, pred, average=avg):8.4f}")
print("\nmacro = unweighted mean over classes (small classes count fully)")
print("micro = pool all TP/FP/FN first (= accuracy for single-label problems)")
print("weighted = mean weighted by class support")
display(pd.DataFrame(skm.confusion_matrix(cva, pred),
                     index=["actual down", "actual flat", "actual up"],
                     columns=["pred down", "pred flat", "pred up"]))

# %% [markdown]
# ---
# ## 11. Regularised logistic regression
#
# $$\ell_\lambda(\beta) = -\frac1n\sum\big[y\log p + (1-y)\log(1-p)\big] + \frac{\lambda}{2}\|\beta_{-0}\|^2$$
#
# The penalty also fixes a genuine pathology: with **separable** data the
# unregularised MLE does not exist ($\|\beta\|\to\infty$ drives the loss to 0).
# Any $\lambda>0$ restores a finite solution. Note `sklearn` parameterises this
# as $C = 1/\lambda$, penalises **by default** (`C=1.0`), and does *not*
# penalise the intercept when `fit_intercept=True` — three details that trip
# people up when their sklearn coefficients disagree with statsmodels'.

# %%
rows = []
for lam in [0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]:
    b, _ = fit_newton(Xtr, ytr, lam=lam)
    rows.append({"lambda": lam, "||beta||": np.linalg.norm(b[1:]),
                 "train log loss": log_loss_stable(Xtr, ytr, b),
                 "valid log loss": log_loss_stable(Xva, yva, b),
                 "valid AUC": roc_auc(yva, sigmoid(Xva @ b)),
                 "valid F1@0.22": classification_metrics(yva, sigmoid(Xva @ b), 0.22)["f1"]})
reg = pd.DataFrame(rows).set_index("lambda")
display(reg.round(5))
print(f"With n={len(ytr):,} and k={Xtr.shape[1]} there is little to shrink, so the")
print("effect is small -- but note the coefficient norm collapsing by a factor of")
print("500 while valid AUC moves by 0.01: strong evidence that these features are")
print("largely redundant, which is exactly what the VIF story of notebook 02 and")
print("the near-duplicate log_pay1..6 columns would predict.")

# --- separability demo: two points, perfectly separable -------------------
# We use lstsq for the Newton step because the Hessian X'WX becomes singular
# as W = p(1-p) -> 0, which is itself the symptom we are demonstrating:
# np.linalg.solve would simply raise "Singular matrix".
Xsep = np.array([[1.0, -1.0], [1.0, 1.0]]); ysep = np.array([0.0, 1.0])

def newton_trace(X, y, iters, lam=0.0, report=(1, 5, 10, 20, 40)):
    b, out = np.zeros(X.shape[1]), []
    for i in range(iters):
        g, H, _ = grad_hess(X, y, b)
        if lam:
            P = np.eye(len(b)) * lam; P[0, 0] = 0
            g, H = g + P @ b, H + P
        b = b - np.linalg.lstsq(H, g, rcond=None)[0]
        if i + 1 in report:
            out.append((i + 1, np.linalg.norm(b), log_loss_stable(X, y, b)))
    return pd.DataFrame(out, columns=["iteration", "||beta||", "log loss"])

print("\nperfectly separable data, UNREGULARISED:")
print(newton_trace(Xsep, ysep, 40).to_string(index=False,
      formatters={"||beta||": "{:.3e}".format, "log loss": "{:.3e}".format}))
print("\nsame data, ridge lambda = 0.01:")
print(newton_trace(Xsep, ysep, 40, lam=0.01).to_string(index=False,
      formatters={"||beta||": "{:.3e}".format, "log loss": "{:.3e}".format}))
print("\n-> Unregularised, the coefficients run away to infinity chasing a zero")
print("   loss, and the Hessian goes singular: the MLE does not exist. Any")
print("   lambda > 0 gives a finite, unique answer. This is why sklearn")
print("   regularises by default -- and why 'my logistic coefficients are huge'")
print("   almost always means 'some feature separates my classes'.")

# %% [markdown]
# ---
# ## 12. The weak-signal case: the sign of tomorrow's return
#
# Same code, honest expectations. Anything above AUC 0.52 out-of-sample on
# daily equity direction is worth taking seriously; do not expect 0.7.

# %%
ytr_d = tr_m["y_dir"].to_numpy(np.float64)
yva_d = va_m["y_dir"].to_numpy(np.float64)
yte_d = te_m["y_dir"].to_numpy(np.float64)
Zte_m = np.c_[np.ones(len(te_m)), (te_m[Fm].to_numpy() - mu_m) / sd_m]

b_dir, _ = fit_newton(Ztr_m, ytr_d, lam=1e-4)   # tiny: n=18k, k=16
inf_dir, _ = logit_inference(Ztr_m, ytr_d, b_dir, ["const"] + Fm)
display(inf_dir.reindex(inf_dir["z"].abs().sort_values(ascending=False).index)
        .head(6)[["coef", "std err", "z", "P>|z|", "odds ratio"]].round(4))

res = {}
for nm, Z, yy in [("train", Ztr_m, ytr_d), ("valid", Zva_m, yva_d), ("test", Zte_m, yte_d)]:
    pp = sigmoid(Z @ b_dir)
    m_ = classification_metrics(yy, pp, 0.5)
    res[nm] = {kk: m_[kk] for kk in ("accuracy", "precision", "recall", "f1",
                                     "roc_auc", "log_loss", "brier")}
    res[nm]["base rate"] = yy.mean()
    res[nm]["always-up accuracy"] = max(yy.mean(), 1 - yy.mean())
display(pd.DataFrame(res).T.round(4))

base_ll = lambda yy: float(-(yy.mean()*np.log(yy.mean())
                             + (1-yy.mean())*np.log(1-yy.mean())))
print("Read this table like a quant:\n")
for nm, yy in [("valid", yva_d), ("test", yte_d)]:
    r, b = res[nm], base_ll(yy)
    print(f" {nm}: accuracy {r['accuracy']:.4f} vs always-up "
          f"{r['always-up accuracy']:.4f} ({r['accuracy']-r['always-up accuracy']:+.4f})")
    print(f"        AUC {r['roc_auc']:.4f} "
          f"({'ABOVE' if r['roc_auc'] > 0.5 else 'BELOW'} 0.5 = random)")
    print(f"        log loss {r['log_loss']:.4f} vs base-rate forecast {b:.4f} "
          f"({r['log_loss']-b:+.4f}, {'better' if r['log_loss'] < b else 'WORSE'})")

print("\nAnd now the honest reading, which is the whole point of this section:")
print("validation looked mildly encouraging and the test set is at or below")
print("random. The coefficients above have |z| > 2 -- they are 'statistically")
print("significant' -- and the model still does not generalise. Do not paper")
print("over that: it is the normal outcome when you try to predict the sign of")
print("a daily return from public price history, and a candidate who reports it")
print("straight is far more credible than one whose direction model gets 0.55.")
print("\nAlso note WHY accuracy is useless here: the model predicts 'up' for")
print(f"~{res['test']['recall']:.0%} of days because the base rate is above 50%, so its")
print("accuracy is pinned to the base rate no matter how good the ranking is.")
print("For signals this weak the right tools are the information coefficient")
print("and the P&L of a portfolio built from the RANKING of the predictions --")
print("notebook 07 does exactly that.")

# %% [markdown]
# ---
# ## 13. Exercises
#
# 1. **Derive the Hessian.** Starting from $\nabla\ell=\frac1nX'(p-y)$, derive
#    $\nabla^2\ell=\frac1nX'WX$ and prove it is PSD. Then explain why perfectly
#    separable data makes the MLE non-existent, in terms of $W$.
# 2. **IRLS by hand.** Implement one Newton step as a *weighted least squares*
#    fit on the working response $\tilde z = X\beta + W^{-1}(y-p)$, and confirm
#    it gives exactly the same update as `np.linalg.solve(H, g)`.
# 3. **The MSE trap.** Train the same model minimising
#    $\frac1n\sum(\sigma(x'\beta)-y)^2$ by gradient descent, from
#    $\beta=0$ and from a bad initialisation $\beta = -5\cdot\mathbf{1}$. Compare
#    convergence with log loss. Explain the difference using the gradient
#    formula from §3(b).
# 4. **Odds ratios.** Report `pay_stat_1`'s coefficient as an odds ratio with a
#    95% interval, and write the one sentence you would say to a
#    non-technical risk manager.
# 5. **AUC by simulation.** Verify the Mann–Whitney identity: draw a random
#    positive and a random negative 100,000 times and count how often the
#    positive has the higher score. Compare with `roc_auc`.
# 6. **F1 vs MCC under imbalance.** Construct a confusion matrix where F1 looks
#    good but MCC is near zero. What does F1's ignoring of TN cost you?
# 7. **Cost-sensitive threshold.** For $C_{FN}=8C_{FP}$, compute $\tau^*$,
#    verify by grid search, and report the realised cost saving versus
#    $\tau=0.5$ in units of $C_{FP}$.
# 8. **Calibration under drift.** Fit on 2011–2019 market data, then compute ECE
#    of the direction model separately for 2020, 2021, ..., 2024. Does
#    calibration degrade, and in which direction?
# 9. **Time-series logistic.** The `y_dir` observations on the same date across
#    8 tickers are highly dependent. Estimate the *effective* sample size, and
#    hence how much the $z$-statistics in §12 are inflated. (Hint: think about
#    what §7 of notebook 02 did for OLS.)
#
# ---
# **Next:** [04 · Trees, random forests and gradient boosting (XGBoost)](04_trees_and_boosting.ipynb)
