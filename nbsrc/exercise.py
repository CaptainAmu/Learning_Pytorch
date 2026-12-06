# %% [markdown]
# > ### Environment: `torch_finance`
# >
# > Run this notebook with the **`torch_finance`** conda environment
# > (kernel: **Python (torch_finance)**). If your editor shows the kernel as
# > missing, the environment does not exist yet — see
# > [README § Setup](README.md#setup) for the one-block command that creates it.

# %% [markdown]
# # Exercise · tensors, Python, and actually fitting things
#
# **After:** [01 · tensors and einsum](01_tensors_and_einsum.ipynb) and
# [02 · linear regression](02_linear_regression_and_statistics.ipynb).
# Run [00](00_data_and_splits.ipynb) first so `data/` is populated.
#
# This is a **practice workbook**, not another lecture. Twelve short problems:
# array fluency from notebook 01, ordinary Python, then *using* linear models,
# logistic regression and trees to fit data. It deliberately skips the heavy
# inference from notebook 02 (Newey–West, VIF, $F$-tests, lasso KKT, …). You
# already have those as exercises at the end of 02 if you want them.
#
# ### How to use it
#
# 1. Each problem has a function stub returning `TODO`. Replace `TODO` with
#    your implementation.
# 2. Run the **check** cell under it. It will say `not attempted`, `fail`, or
#    `ok`.
# 3. Stuck? Open the collapsed **hint**, then the **solution**. Type the
#    solution yourself rather than pasting it — that is the whole point.
# 4. Re-run the last cell of the notebook for a scoreboard.
#
# You do **not** need notebooks 03–04. Part C uses `sklearn` the way you would
# on a desk: `.fit`, `.predict`, compare to a baseline, move on.

# %%
import sys, math, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.metrics import r2_score, roc_auc_score, accuracy_score, log_loss

sys.path.insert(0, "src")
import qdata

np.random.seed(0)
torch.manual_seed(0)
plt.rcParams.update({"figure.figsize": (10, 3.2), "figure.dpi": 110,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
pd.set_option("display.width", 140, "display.max_columns", 30)

mk = qdata.load_market()
train, valid, test = qdata.time_split(mk)
FEATS = qdata.MARKET_FEATURES
credit = qdata.credit_splits()

# panel cube: dates x tickers x features, plus a clean return matrix
tickers = sorted(mk["ticker"].unique())
piv = mk.pivot_table(index="date", columns="ticker", values=FEATS)
cube_np = np.stack([piv[f][tickers].to_numpy() for f in FEATS], axis=-1)
cube = torch.tensor(np.nan_to_num(cube_np, nan=0.0), dtype=torch.float32)
rets = torch.tensor(
    mk.pivot_table(index="date", columns="ticker", values="ret1")[tickers]
      .to_numpy(), dtype=torch.float32)
rets = torch.nan_to_num(rets, nan=0.0)

print("market panel:", mk.shape, "| cube", tuple(cube.shape), "| rets", tuple(rets.shape))
print("credit train:", credit["X_train"].shape, "pos rate", f"{credit['y_train'].mean():.3f}")

# --- tiny test harness -------------------------------------------------------
TODO = "TODO"          # sentinel: checks skip until you implement
_RESULTS = {}          # name -> "ok" | "fail" | "skip"

def check(name, got, *, want=None, pred=None, atol=1e-5, msg=""):
    """Record a pass/fail. `got is TODO` is a skip, not a fail."""
    if isinstance(got, str) and got == TODO:
        _RESULTS[name] = "skip"
        print(f"  [{name}] not attempted")
        return False
    if got is None:
        _RESULTS[name] = "skip"
        print(f"  [{name}] not attempted (got None)")
        return False
    try:
        if pred is not None:
            ok = bool(pred(got))
        elif want is not None:
            if isinstance(got, torch.Tensor) or isinstance(want, torch.Tensor):
                g = got if isinstance(got, torch.Tensor) else torch.as_tensor(got)
                w = want if isinstance(want, torch.Tensor) else torch.as_tensor(want)
                ok = g.shape == w.shape and torch.allclose(g.float(), w.float(), atol=atol, rtol=1e-5)
            else:
                g, w = np.asarray(got, float), np.asarray(want, float)
                ok = g.shape == w.shape and np.allclose(g, w, atol=atol, rtol=1e-5)
        else:
            ok = bool(got)
    except Exception as e:
        _RESULTS[name] = "fail"
        print(f"  [{name}] fail — {type(e).__name__}: {e}")
        return False
    _RESULTS[name] = "ok" if ok else "fail"
    extra = f"  ({msg})" if msg and ok else ""
    print(f"  [{name}] {'ok' if ok else 'fail'}" + extra)
    if not ok and msg:
        print(f"           {msg}")
    return ok

print("\nReplace every `return TODO` with your code, then run the check cell under it.")

# %% [markdown]
# ---
# ## Part A · Tensor gym
#
# Warm-ups from notebook 01. No loops over rows. If you reach for `for t in
# range(T)`, you are doing the exercise wrong.

# %% [markdown]
# ### A1 · Cross-sectional z-score
#
# `cube` has shape `(T, N, F)` — dates × tickers × features. Standardise
# **across tickers**, separately on every date and every feature:
#
# $$z_{t,n,f} = \frac{x_{t,n,f} - \mu_{t,f}}{\sigma_{t,f} + 10^{-6}}$$
#
# `mu` and `sigma` should have shape `(T, 1, F)` so they broadcast over the
# ticker axis. Return `z` with the **same shape** as `x`.
#
# Use `keepdim=True`. If you drop the ticker axis, broadcasting will either
# raise or (worse) silently line the date axis up against the ticker axis.

# %%
def cross_section_zscore(x, eps=1e-6):
    """x: (T, N, F) tensor -> z of the same shape, mean 0 / std 1 over dim=1."""
    return TODO

# %%
z = cross_section_zscore(cube)
if not (isinstance(z, str) and z == TODO):
    mu = z.mean(dim=1)
    # either population std (correction=0) or sample std is acceptable
    err_pop = float((z.std(dim=1, unbiased=False) - 1).abs().mean())
    err_samp = float((z.std(dim=1, unbiased=True) - 1).abs().mean())
    check("A1 shape", tuple(z.shape), want=tuple(cube.shape))
    check("A1 mean~0", float(mu.abs().mean()), pred=lambda v: v < 1e-5,
          msg=f"mean |cross-sectional mean| = {float(mu.abs().mean()):.2e}")
    check("A1 std~1", min(err_pop, err_samp), pred=lambda v: v < 1e-4,
          msg=f"|std-1| pop={err_pop:.2e} sample={err_samp:.2e}")
else:
    check("A1", z)

# %% [markdown]
# <details><summary>hint</summary>
#
# `x.mean(dim=1, keepdim=True)` is `(T, 1, F)`. Subtract, divide. `std` has the
# same `dim` / `keepdim` arguments. Add `eps` to the denominator.
#
# </details>
#
# <details><summary>solution</summary>
#
# ```python
# def cross_section_zscore(x, eps=1e-6):
#     mu = x.mean(dim=1, keepdim=True)
#     sd = x.std(dim=1, keepdim=True, unbiased=False)
#     return (x - mu) / (sd + eps)
# ```
#
# </details>

# %% [markdown]
# ### A2 · The silent MSE bug
#
# Notebook 01's favourite trap: `pred` is `(n, 1)` (what `nn.Linear` emits) and
# `target` is `(n,)`. Subtraction broadcasts to `(n, n)` and the loss is garbage
# with **no error**.
#
# Write `safe_mse(pred, target)` that
#
# 1. squeezes a trailing size-1 dimension on either side,
# 2. **asserts** the shapes then match,
# 3. returns the mean squared error as a Python `float`.
#
# Then, without calling your function, fill in `BROADCAST_SHAPE` — the shape of
# `pred - target` *before* you squeeze — as a tuple.

# %%
BROADCAST_SHAPE = TODO          # tuple, e.g. (something, something)

def safe_mse(pred, target):
    """pred, target: array-like. Return float MSE. Raise on a real mismatch."""
    return TODO

# %%
pred = torch.randn(256, 1)
target = torch.randn(256)
check("A2 broadcast shape", BROADCAST_SHAPE, want=(256, 256))

got = safe_mse(pred, target)
if not (isinstance(got, str) and got == TODO):
    want = float(((pred.squeeze(-1) - target) ** 2).mean())
    check("A2 mse value", float(got), want=want, atol=1e-5)
    # a genuine mismatch must raise
    raised = False
    try:
        safe_mse(torch.randn(10, 2), torch.randn(10))
    except (AssertionError, ValueError, RuntimeError):
        raised = True
    check("A2 raises on (10,2) vs (10,)", raised)
else:
    check("A2 mse", got)

# %% [markdown]
# <details><summary>hint</summary>
#
# Align from the right: `(256, 1)` vs `(256,)` → `(256, 256)`. For the function,
# `np.asarray(...).squeeze()` then `assert pred.shape == target.shape`.
#
# </details>
#
# <details><summary>solution</summary>
#
# ```python
# BROADCAST_SHAPE = (256, 256)
#
# def safe_mse(pred, target):
#     pred = np.asarray(pred, dtype=float).squeeze()
#     target = np.asarray(target, dtype=float).squeeze()
#     if pred.shape != target.shape:
#         raise ValueError(f"{pred.shape} vs {target.shape}")
#     return float(((pred - target) ** 2).mean())
# ```
#
# </details>

# %% [markdown]
# ### A3 · `gather` the daily winner
#
# `R` is `(T, N)` daily returns. For each date, pick the ticker with the
# **largest** return, and return those `T` values — **no Python loop**.
#
# `torch.gather(input, dim, index)` wants `index` to have the same number of
# dimensions as `input`. You will need to `unsqueeze` the argmax, gather, then
# `squeeze`.

# %%
def daily_best_return(R):
    """R: (T, N) tensor -> (T,) tensor of per-row maxima, via gather (not .max)."""
    return TODO

# %%
got = daily_best_return(rets)
if not (isinstance(got, str) and got == TODO):
    want, _ = rets.max(dim=1)
    check("A3 values", got, want=want)
    check("A3 used a tensor", isinstance(got, torch.Tensor))
else:
    check("A3", got)

# %% [markdown]
# <details><summary>hint</summary>
#
# ```python
# idx = R.argmax(dim=1)                 # (T,)
# return R.gather(1, idx[:, None]).squeeze(1)
# ```
#
# `.max(dim=1)` would also work; the point is to practise `gather`, which you
# need when the index comes from somewhere else (a policy, a predicted class).
#
# </details>
#
# <details><summary>solution</summary>
#
# ```python
# def daily_best_return(R):
#     idx = R.argmax(dim=1)
#     return R.gather(1, idx.unsqueeze(1)).squeeze(1)
# ```
#
# </details>

# %% [markdown]
# ### A4 · Covariance and portfolio variance in one `einsum` each
#
# Demeaned returns `Rc` have shape `(T, N)`. Write two one-liners:
#
# * `covariance(Rc)` → `(N, N)` sample covariance
#   $\Sigma_{ij} = \frac{1}{T-1}\sum_t R_{ti} R_{tj}$
# * `port_var(w, Sigma)` → scalar $w^\top \Sigma w$ for `w` of shape `(N,)`
#
# Index letters: `t` time, `i`/`j` assets.

# %%
def covariance(Rc):
    """Rc: (T, N) demeaned -> (N, N) sample covariance."""
    return TODO

def port_var(w, Sigma):
    """w: (N,), Sigma: (N, N) -> Python float, w' Sigma w."""
    return TODO

# %%
Rc = rets - rets.mean(0, keepdim=True)
Sig_got = covariance(Rc)
Sig_want = torch.cov(rets.T)
w = torch.full((rets.shape[1],), 1.0 / rets.shape[1])
check("A4 Sigma", Sig_got, want=Sig_want, atol=1e-4)
pv = port_var(w, Sig_want)
if not (isinstance(pv, str) and pv == TODO):
    check("A4 port_var", float(pv), want=float(w @ Sig_want @ w), atol=1e-6)
else:
    check("A4 port_var", pv)

# %% [markdown]
# <details><summary>hint</summary>
#
# `"ti,tj->ij"` contracts time. Divide by `T-1` (`Rc.shape[0] - 1`).
# Quadratic form: `"i,ij,j->"`. `.item()` if you want a Python float.
#
# </details>
#
# <details><summary>solution</summary>
#
# ```python
# def covariance(Rc):
#     T = Rc.shape[0]
#     return torch.einsum("ti,tj->ij", Rc, Rc) / (T - 1)
#
# def port_var(w, Sigma):
#     return float(torch.einsum("i,ij,j->", w, Sigma, w))
# ```
#
# </details>

# %% [markdown]
# ### A5 · Rolling mean with `unfold`, no loop
#
# Given `x` of shape `(T, N)` and a window `W`, return the trailing mean of
# every window: shape `(T-W+1, N)`.
#
# `x.unfold(dimension, size, step)` is the tool. For `dimension=0, size=W,
# step=1` you get `(T-W+1, N, W)` — then mean out the last axis.

# %%
def rolling_mean(x, window):
    """x: (T, N) tensor -> (T-window+1, N) trailing means."""
    return TODO

# %%
got = rolling_mean(rets, 21)
if not (isinstance(got, str) and got == TODO):
    # pandas reference on one column
    ref = pd.Series(rets[:, 0].numpy()).rolling(21).mean().dropna().to_numpy()
    check("A5 shape", tuple(got.shape), want=(rets.shape[0] - 20, rets.shape[1]))
    check("A5 vs pandas", got[:, 0], want=torch.tensor(ref), atol=1e-5)
else:
    check("A5", got)

# %% [markdown]
# <details><summary>hint</summary>
#
# `x.unfold(0, window, 1).mean(dim=-1)`
#
# </details>
#
# <details><summary>solution</summary>
#
# ```python
# def rolling_mean(x, window):
#     return x.unfold(0, window, 1).mean(dim=-1)
# ```
#
# </details>

# %% [markdown]
# ---
# ## Part B · Python gym
#
# The stuff that is not ML but is how you actually lose an hour. Dicts, leakage,
# mutating inputs, and metrics you should be able to write on a whiteboard.

# %% [markdown]
# ### B1 · `groupby` without pandas
#
# `keys` is a 1-d array of group labels (strings or ints), `values` is 1-d
# numeric, same length. Return a **dict** `{key: mean(values in that group)}`.
#
# Then write `groupby_transform(keys, values)` that returns an array the same
# length as `values`, where each position is replaced by **its group's mean**
# (the pandas `.transform('mean')` trick — useful for demeaning within a date).

# %%
def groupby_mean(keys, values):
    """keys: (n,) hashable, values: (n,) numeric -> dict[key, float]."""
    return TODO

def groupby_transform(keys, values):
    """Same inputs -> (n,) array of per-row group means."""
    return TODO

# %%
k = np.array(["a", "b", "a", "b", "c", "a"])
v = np.array([1.0, 10.0, 3.0, 20.0, 100.0, 5.0])
means = groupby_mean(k, v)
trans = groupby_transform(k, v)
if not (isinstance(means, str) and means == TODO):
    check("B1 mean a", means.get("a") if isinstance(means, dict) else None, want=3.0)
    check("B1 mean b", means.get("b") if isinstance(means, dict) else None, want=15.0)
    check("B1 mean c", means.get("c") if isinstance(means, dict) else None, want=100.0)
else:
    check("B1 mean", means)

if not (isinstance(trans, str) and trans == TODO):
    check("B1 transform", trans, want=np.array([3.0, 15.0, 3.0, 15.0, 100.0, 3.0]))
else:
    check("B1 transform", trans)

# %% [markdown]
# <details><summary>hint</summary>
#
# First pass: `sums` and `counts` as dicts, or `defaultdict(list)` then mean.
# Transform: compute the dict first, then `[means[k] for k in keys]`.
#
# </details>
#
# <details><summary>solution</summary>
#
# ```python
# from collections import defaultdict
#
# def groupby_mean(keys, values):
#     acc = defaultdict(lambda: [0.0, 0])          # [sum, count]
#     for k, x in zip(keys, values):
#         acc[k][0] += float(x)
#         acc[k][1] += 1
#     return {k: s / n for k, (s, n) in acc.items()}
#
# def groupby_transform(keys, values):
#     m = groupby_mean(keys, values)
#     return np.array([m[k] for k in keys], dtype=float)
# ```
#
# </details>

# %% [markdown]
# ### B2 · Standardise without leaking
#
# Fit mean and std on **train only**, apply to train and test. Return
# `(Z_train, Z_test, mu, sd)` all as numpy arrays. `sd` should have the same
# shape as `mu` (so you can broadcast), and you should **not** mutate the
# inputs.
#
# A common bug: computing `mu` on `np.concatenate([train, test])`. Another:
# `X_train -= mu` which writes back into the caller's array.

# %%
def standardize_fit_apply(X_train, X_test, eps=1e-8):
    """Return (Z_train, Z_test, mu, sd). mu/sd shaped (1, n_features)."""
    return TODO

# %%
rng = np.random.default_rng(1)
A = rng.normal(loc=10, scale=3, size=(200, 4))
B = rng.normal(loc=10, scale=3, size=(50, 4))
A_copy, B_copy = A.copy(), B.copy()
out = standardize_fit_apply(A, B)
if not (isinstance(out, str) and out == TODO):
    Ztr, Zte, mu, sd = out
    check("B2 train mean 0", float(np.abs(Ztr.mean(0)).max()), pred=lambda v: v < 1e-10)
    check("B2 train std 1", float(np.abs(Ztr.std(0) - 1).max()), pred=lambda v: v < 1e-6)
    check("B2 mu is train mu", mu.reshape(-1), want=A_copy.mean(0))
    check("B2 no mutate train", np.allclose(A, A_copy))
    check("B2 no mutate test", np.allclose(B, B_copy))
    # test set is *not* mean-zero in general (different sample) — just finite
    check("B2 test finite", np.isfinite(Zte).all())
else:
    check("B2", out)

# %% [markdown]
# <details><summary>hint</summary>
#
# `mu = X_train.mean(0, keepdims=True)` — the `keepdims` keeps it `(1, F)`.
# Work on copies: `X_train = np.asarray(X_train, float)` already copies if you
# pass `dtype=` and the input isn't that dtype; safest is `.copy()`.
#
# </details>
#
# <details><summary>solution</summary>
#
# ```python
# def standardize_fit_apply(X_train, X_test, eps=1e-8):
#     X_train = np.asarray(X_train, float)
#     X_test = np.asarray(X_test, float)
#     mu = X_train.mean(0, keepdims=True)
#     sd = X_train.std(0, keepdims=True) + eps
#     return (X_train - mu) / sd, (X_test - mu) / sd, mu, sd
# ```
#
# </details>

# %% [markdown]
# ### B3 · Two bugs in a drawer
#
# Do **not** edit `buggy_add_intercept` or `buggy_drawdown`. Write clean
# replacements `add_intercept` and `max_drawdown` that pass the checks.
# Read the buggy versions first and name the bugs (in a comment, or just in
# your head).
#
# `add_intercept(X)` should return a new array with a leading column of ones,
# shape `(n, p+1)`, and leave `X` untouched.
#
# `max_drawdown(returns)` takes simple returns, builds an equity curve starting
# at 1, and returns the most negative peak-to-trough **fraction**
# (e.g. `-0.2` for a 20% drawdown).

# %%
def buggy_add_intercept(X):
    X[:, 0] = 1.0                  # bug 1
    return X

def buggy_drawdown(returns):
    equity = np.cumsum(returns)    # bug 2
    peak = np.maximum.accumulate(equity)
    return float((equity - peak).min())


def add_intercept(X):
    return TODO

def max_drawdown(returns):
    return TODO

# %%
X = np.arange(12, dtype=float).reshape(4, 3)
X_orig = X.copy()
out = add_intercept(X)
if not (isinstance(out, str) and out == TODO):
    check("B3 intercept col", out[:, 0] if hasattr(out, "__getitem__") else None,
          want=np.ones(4))
    check("B3 rest unchanged", out[:, 1:] if hasattr(out, "shape") else None, want=X_orig)
    check("B3 input intact", X, want=X_orig)
    check("B3 shape", tuple(out.shape), want=(4, 4))
else:
    check("B3 intercept", out)

# known path: +10%, +10%, -50%  -> equity 1, 1.1, 1.21, 0.605 -> dd = 0.605/1.21 - 1
r = np.array([0.10, 0.10, -0.50])
dd = max_drawdown(r)
if not (isinstance(dd, str) and dd == TODO):
    check("B3 drawdown", float(dd), want=0.605 / 1.21 - 1, atol=1e-12)
else:
    check("B3 drawdown", dd)

# %% [markdown]
# <details><summary>hint</summary>
#
# Bug 1: in-place write, *and* it overwrites an existing feature instead of
# inserting a column. Use `np.c_[np.ones(len(X)), X]` or `np.concatenate`.
#
# Bug 2: `cumsum` is log-wealth only if `returns` are log returns. For simple
# returns, `np.cumprod(1 + r)` starting from 1. Drawdown is
# `equity / running_peak - 1`, not a level difference.
#
# </details>
#
# <details><summary>solution</summary>
#
# ```python
# def add_intercept(X):
#     X = np.asarray(X, float)
#     return np.c_[np.ones(len(X)), X]
#
# def max_drawdown(returns):
#     equity = np.cumprod(1.0 + np.asarray(returns, float))
#     peak = np.maximum.accumulate(equity)
#     return float((equity / peak - 1.0).min())
# ```
#
# </details>

# %% [markdown]
# ### B4 · Confusion matrix by hand
#
# Binary labels `y` in `{0,1}` and hard predictions `yhat` in `{0,1}`.
# Return a dict with keys `tp, fp, fn, tn, precision, recall, f1`.
#
# Precision = $\mathrm{TP}/(\mathrm{TP}+\mathrm{FP})$, recall =
# $\mathrm{TP}/(\mathrm{TP}+\mathrm{FN})$, F1 = harmonic mean of the two.
# If a denominator is 0, that metric is `0.0` (don't raise, don't return
# `nan`).
#
# No sklearn inside the function — this is the whiteboard version.

# %%
def confusion(y, yhat):
    """y, yhat: (n,) 0/1 arrays -> dict with tp, fp, fn, tn, precision, recall, f1."""
    return TODO

# %%
y = np.array([1, 1, 1, 0, 0, 0, 0, 1, 0, 1])
p = np.array([1, 1, 0, 0, 0, 1, 0, 1, 0, 0])
got = confusion(y, p)
if not (isinstance(got, str) and got == TODO):
    # TP=3 (idx 0,1,7), FP=1 (idx 5), FN=2 (idx 2,9), TN=4
    check("B4 tp", got.get("tp") if isinstance(got, dict) else None, want=3)
    check("B4 fp", got.get("fp") if isinstance(got, dict) else None, want=1)
    check("B4 fn", got.get("fn") if isinstance(got, dict) else None, want=2)
    check("B4 tn", got.get("tn") if isinstance(got, dict) else None, want=4)
    check("B4 precision", got.get("precision") if isinstance(got, dict) else None, want=0.75)
    check("B4 recall", got.get("recall") if isinstance(got, dict) else None, want=0.6)
    check("B4 f1", got.get("f1") if isinstance(got, dict) else None, want=2*0.75*0.6/(0.75+0.6))
    z = confusion(np.zeros(5), np.zeros(5))
    if isinstance(z, dict):
        check("B4 all-negative f1", z["f1"], want=0.0)
    else:
        check("B4 all-negative f1", z)
else:
    check("B4", got)

# %% [markdown]
# <details><summary>hint</summary>
#
# `tp = int(((y == 1) & (yhat == 1)).sum())` and friends. Guard:
# `prec = tp / (tp + fp) if (tp + fp) else 0.0`.
#
# </details>
#
# <details><summary>solution</summary>
#
# ```python
# def confusion(y, yhat):
#     y, yhat = np.asarray(y).astype(int), np.asarray(yhat).astype(int)
#     tp = int(((y == 1) & (yhat == 1)).sum())
#     fp = int(((y == 0) & (yhat == 1)).sum())
#     fn = int(((y == 1) & (yhat == 0)).sum())
#     tn = int(((y == 0) & (yhat == 0)).sum())
#     prec = tp / (tp + fp) if (tp + fp) else 0.0
#     rec  = tp / (tp + fn) if (tp + fn) else 0.0
#     f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
#     return dict(tp=tp, fp=fp, fn=fn, tn=tn,
#                 precision=prec, recall=rec, f1=f1)
# ```
#
# </details>

# %% [markdown]
# ---
# ## Part C · Fit things
#
# Three model families, used as tools. The skill is the **loop**: pick a
# target, split without cheating, fit, compare to a baseline, glance at
# residuals / calibration, don't overclaim.
#
# Cheat-sheet (already imported):
#
# ```python
# LinearRegression().fit(X, y).predict(X_te)
# Ridge(alpha=10).fit(X, y)
# LogisticRegression(max_iter=500).fit(X, y)     # .predict_proba(X)[:, 1]
# DecisionTreeClassifier(max_depth=4).fit(X, y)
# RandomForestClassifier(n_estimators=80, max_depth=6, random_state=0)
# ```
#
# Linear models want standardised features. Trees do not care.

# %% [markdown]
# ### C1 · OLS on 21-day forward vol
#
# Predict `y_vol_fwd21` from `FEATS` with ordinary least squares (numpy
# `lstsq` or `sklearn.linear_model.LinearRegression` — either is fine).
#
# Fit on `train`, evaluate on `test`. Report **out-of-sample $R^2$ against
# the training-mean baseline** (using the test mean as the baseline is a
# subtle leak — notebook 02 §12).
#
# Fill in `c1_oos_r2` with that number. It should land somewhere around 0.3–0.7
# depending on the split; the check only asks that you beat 0.2 and beat the
# mean baseline (which has $R^2=0$ by construction).

# %%
def oos_r2(y_true, y_pred, y_train_mean):
    """1 - SSE / SST, with SST measured against the TRAIN mean."""
    return TODO

def fit_vol_ols(train_df, test_df, feats):
    """Return (oos_r2, y_test, y_pred) for y_vol_fwd21."""
    return TODO

# %%
c1 = fit_vol_ols(train, test, FEATS)
if not (isinstance(c1, str) and c1 == TODO):
    r2_oos, y_te, y_pr = c1
    check("C1 oos R2 beats 0.2", float(r2_oos), pred=lambda v: v > 0.2,
          msg=f"R2 = {float(r2_oos):.3f}")
    # sanity: predictions should correlate with realised vol
    ic = float(np.corrcoef(y_te, y_pr)[0, 1])
    check("C1 IC > 0.5", ic, pred=lambda v: v > 0.5, msg=f"IC = {ic:.3f}")
    print(f"    train-mean RMSE = {np.sqrt(((y_te - train['y_vol_fwd21'].mean())**2).mean()):.4f}")
    print(f"    model RMSE      = {np.sqrt(((y_te - y_pr)**2).mean()):.4f}")
else:
    check("C1", c1)

# %% [markdown]
# <details><summary>hint</summary>
#
# ```python
# Xtr = train[feats].to_numpy(float)
# ytr = train["y_vol_fwd21"].to_numpy(float)
# Xte = test[feats].to_numpy(float)
# yte = test["y_vol_fwd21"].to_numpy(float)
# # optional: standardise with B2
# model = LinearRegression().fit(Xtr, ytr)
# pred = model.predict(Xte)
# ```
#
# $$R^2_{\text{oos}} = 1 - \frac{\sum(y-\hat y)^2}{\sum(y-\bar y_{\text{train}})^2}$$
#
# </details>
#
# <details><summary>solution</summary>
#
# ```python
# def oos_r2(y_true, y_pred, y_train_mean):
#     y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
#     sse = ((y_true - y_pred) ** 2).sum()
#     sst = ((y_true - y_train_mean) ** 2).sum()
#     return float(1 - sse / sst)
#
# def fit_vol_ols(train_df, test_df, feats):
#     Xtr = train_df[feats].to_numpy(float)
#     ytr = train_df["y_vol_fwd21"].to_numpy(float)
#     Xte = test_df[feats].to_numpy(float)
#     yte = test_df["y_vol_fwd21"].to_numpy(float)
#     mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
#     model = LinearRegression().fit((Xtr - mu) / sd, ytr)
#     pred = model.predict((Xte - mu) / sd)
#     return oos_r2(yte, pred, ytr.mean()), yte, pred
# ```
#
# </details>

# %% [markdown]
# ### C2 · Logistic regression on credit default
#
# Binary target, ~22% positives. Fit `LogisticRegression` on the standardised
# training features. On the **validation** set, report:
#
# * accuracy at threshold 0.5
# * ROC-AUC
# * majority-class baseline accuracy (`1 - y.mean()` on that split)
#
# Fill `fit_default_logreg` so it returns
# `(acc, auc, baseline_acc, proba_valid)`.
#
# The interesting check is **AUC > 0.7**. Accuracy will look great even for a
# dummy that always says "no default" — that is the lesson.

# %%
def fit_default_logreg(Xtr, ytr, Xva, yva):
    """Return (accuracy, auc, baseline_acc, proba_valid). Standardise inside."""
    return TODO

# %%
c2 = fit_default_logreg(credit["X_train"], credit["y_train"],
                        credit["X_valid"], credit["y_valid"])
if not (isinstance(c2, str) and c2 == TODO):
    acc, auc, base, proba = c2
    check("C2 auc > 0.70", float(auc), pred=lambda v: v > 0.70, msg=f"AUC = {float(auc):.3f}")
    check("C2 acc vs baseline", True,
          pred=lambda _: True,
          msg=f"acc={float(acc):.3f}  baseline={float(base):.3f}  "
              f"(baseline is the number to beat, and it is already high)")
    check("C2 proba in (0,1)", proba, pred=lambda p: np.all((p > 0) & (p < 1)))
    print(f"    dummy-always-0 accuracy would be {float(base):.3f}")
    print(f"    your accuracy at 0.5            {float(acc):.3f}")
    print(f"    your AUC                        {float(auc):.3f}  <- this is the real score")
else:
    check("C2", c2)

# %% [markdown]
# <details><summary>hint</summary>
#
# Reuse `standardize_fit_apply`. `LogisticRegression(max_iter=500)` then
# `predict_proba(Zva)[:, 1]`. `roc_auc_score(yva, proba)`,
# `accuracy_score(yva, proba >= 0.5)`. Baseline: `max(yva.mean(), 1 - yva.mean())`.
#
# </details>
#
# <details><summary>solution</summary>
#
# ```python
# def fit_default_logreg(Xtr, ytr, Xva, yva):
#     mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
#     Ztr, Zva = (Xtr - mu) / sd, (Xva - mu) / sd
#     clf = LogisticRegression(max_iter=500).fit(Ztr, ytr)
#     proba = clf.predict_proba(Zva)[:, 1]
#     acc = float(accuracy_score(yva, proba >= 0.5))
#     auc = float(roc_auc_score(yva, proba))
#     base = float(max(yva.mean(), 1 - yva.mean()))
#     return acc, auc, base, proba
# ```
#
# </details>

# %% [markdown]
# ### C3 · Same task, trees
#
# Fit a **decision stump-ish tree** (`max_depth=3`) and a **random forest**
# (`n_estimators=80`, `max_depth=6`, `random_state=0`) on the **raw**
# (unscaled) credit features. Return `(auc_tree, auc_forest)` on validation.
#
# Two things to notice, which you do not need to prove:
#
# 1. Trees did not need the standardisation you just wrote.
# 2. A single shallow tree is usually worse than logistic; a forest usually
#    catches up or wins a little. The gap is not supposed to be dramatic on
#    this dataset.

# %%
def fit_default_trees(Xtr, ytr, Xva, yva):
    """Return (auc_tree_depth3, auc_forest). No scaling."""
    return TODO

# %%
c3 = fit_default_trees(credit["X_train"], credit["y_train"],
                       credit["X_valid"], credit["y_valid"])
if not (isinstance(c3, str) and c3 == TODO):
    auc_t, auc_f = c3
    check("C3 tree auc > 0.65", float(auc_t), pred=lambda v: v > 0.65,
          msg=f"tree AUC = {float(auc_t):.3f}")
    check("C3 forest auc > 0.72", float(auc_f), pred=lambda v: v > 0.72,
          msg=f"forest AUC = {float(auc_f):.3f}")
    logreg_auc = None
    if _RESULTS.get("C2 auc > 0.70") == "ok" and not isinstance(c2, str):
        logreg_auc = float(c2[1])
        print(f"    logistic AUC {logreg_auc:.3f} | tree {float(auc_t):.3f} | forest {float(auc_f):.3f}")
else:
    check("C3", c3)

# %% [markdown]
# <details><summary>hint</summary>
#
# ```python
# t = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xtr, ytr)
# f = RandomForestClassifier(n_estimators=80, max_depth=6,
#                            random_state=0, n_jobs=-1).fit(Xtr, ytr)
# auc = lambda m: roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
# ```
#
# </details>
#
# <details><summary>solution</summary>
#
# ```python
# def fit_default_trees(Xtr, ytr, Xva, yva):
#     tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xtr, ytr)
#     forest = RandomForestClassifier(
#         n_estimators=80, max_depth=6, random_state=0, n_jobs=-1).fit(Xtr, ytr)
#     auc_t = float(roc_auc_score(yva, tree.predict_proba(Xva)[:, 1]))
#     auc_f = float(roc_auc_score(yva, forest.predict_proba(Xva)[:, 1]))
#     return auc_t, auc_f
# ```
#
# </details>

# %% [markdown]
# ### C4 · When does the tree actually win?
#
# Synthetic data, so the ground truth is known. Build two regression problems
# with the same `X ~ N(0, I_2)`, $n=1500$, and a 70/30 split:
#
# | world | $y$ |
# |---|---|
# | linear | $y = 3x_1 - 2x_2 + \varepsilon$ |
# | interaction | $y = x_1 x_2 + \varepsilon$ |
#
# $\varepsilon \sim N(0, 0.3^2)$. Fit `LinearRegression` and
# `DecisionTreeRegressor(max_depth=6)` in each world. Return a dict
#
# ```python
# {"linear_ols": r2, "linear_tree": r2, "interact_ols": r2, "interact_tree": r2}
# ```
#
# with **test** $R^2$ (ordinary `sklearn.metrics.r2_score` is fine here).
#
# Expected shape of the answer: OLS wins the linear world (the tree is
# approximating a plane with axis-aligned boxes, and can still get a high
# $R^2$ — just not as high); the tree wins the product, even if its $R^2$
# looks modest, because OLS cannot see $x_1 x_2$ unless you engineer it.
# That — not any $t$-statistic — is the reason both families exist.

# %%
def two_worlds(seed=0):
    """Return dict of four test R^2 numbers, keys as above."""
    return TODO

# %%
c4 = two_worlds()
if not (isinstance(c4, str) and c4 == TODO):
    check("C4 has keys", set(c4) if isinstance(c4, dict) else set(),
          pred=lambda s: s >= {"linear_ols", "linear_tree", "interact_ols", "interact_tree"})
    if isinstance(c4, dict) and {"linear_ols", "linear_tree", "interact_ols", "interact_tree"} <= set(c4):
        check("C4 OLS wins the plane",
              c4["linear_ols"] > c4["linear_tree"],
              msg=f"ols {c4['linear_ols']:.3f} vs tree {c4['linear_tree']:.3f}")
        check("C4 tree wins the product",
              c4["interact_tree"] > c4["interact_ols"] + 0.15,
              msg=f"tree {c4['interact_tree']:.3f} vs ols {c4['interact_ols']:.3f}")
        print("    ", {k: round(v, 3) for k, v in c4.items()})
else:
    check("C4", c4)

# %% [markdown]
# <details><summary>hint</summary>
#
# ```python
# rng = np.random.default_rng(seed)
# X = rng.normal(size=(1500, 2))
# e = 0.3 * rng.normal(size=1500)
# y_lin = 3 * X[:, 0] - 2 * X[:, 1] + e
# y_int = X[:, 0] * X[:, 1] + e
# n = 1050   # 70%
# ```
#
# Fit four models, score with `r2_score(y_te, pred)`.
#
# </details>
#
# <details><summary>solution</summary>
#
# ```python
# def two_worlds(seed=0):
#     rng = np.random.default_rng(seed)
#     n, n_tr = 1500, 1050
#     X = rng.normal(size=(n, 2))
#     e = 0.3 * rng.normal(size=n)
#     ys = {
#         "linear":   3 * X[:, 0] - 2 * X[:, 1] + e,
#         "interact": X[:, 0] * X[:, 1] + e,
#     }
#     out = {}
#     for name, y in ys.items():
#         Xtr, Xte = X[:n_tr], X[n_tr:]
#         ytr, yte = y[:n_tr], y[n_tr:]
#         ols = LinearRegression().fit(Xtr, ytr)
#         tree = DecisionTreeRegressor(max_depth=6, random_state=0).fit(Xtr, ytr)
#         out[f"{name}_ols"] = float(r2_score(yte, ols.predict(Xte)))
#         out[f"{name}_tree"] = float(r2_score(yte, tree.predict(Xte)))
#     return out
# ```
#
# </details>

# %% [markdown]
# ---
# ## Scoreboard
#
# Re-run this cell after you have worked through the problems. `skip` just
# means you have not replaced `TODO` yet — not a fail.

# %%
def scoreboard():
    order = ["ok", "fail", "skip"]
    counts = {k: sum(v == k for v in _RESULTS.values()) for k in order}
    print(f"{'check':32s}  result")
    print("-" * 42)
    for name, status in _RESULTS.items():
        print(f"{name:32s}  {status}")
    print("-" * 42)
    print(f"ok {counts['ok']}   fail {counts['fail']}   skipped {counts['skip']}   "
          f"(of {len(_RESULTS)} checks)")
    if counts["fail"] == 0 and counts["ok"] and counts["skip"] == 0:
        print("\nall green. go touch grass, then do notebook 02's inference exercises")
        print("if you want the t-stats / HAC / FWL round.")

scoreboard()

# %% [markdown]
# ---
# ## If you want one more
#
# Not checked; do them only if you still have appetite.
#
# 1. **Ridge vs OLS on vol.** Copy C1, add `Ridge(alpha=10)` (standardise
#    first). On this dataset $n/k$ is huge, so they should almost tie — which
#    is the finding from notebook 02. Try `alpha=1e6` and watch it collapse
#    toward the mean.
# 2. **Threshold from a cost matrix.** Using your C2 probabilities: suppose a
#    false negative (missed default) costs 5× a false positive. Sweep the
#    threshold and pick the one that minimises expected cost on validation.
#    Accuracy at 0.5 is no longer the objective.
# 3. **Feature importances, two ways.** From the C3 forest, print
#    `feature_importances_` against `credit["names"]`. Then permute one
#    useful column (try `pay_stat_1` / `utilisation`) in the validation set,
#    re-score AUC, and compare the drop. Permutation importance is the one
#    that is actually about predictive value.
# 4. **Einsum attention scores.** `q, k` of shape `(B, H, L, d)`. One einsum
#    for $qk^\top$, divide by $\sqrt{d}$, softmax over the last axis. Compare
#    to `(q @ k.mT) / math.sqrt(d)`.
#
# ---
# **Back:** [01](01_tensors_and_einsum.ipynb) · [02](02_linear_regression_and_statistics.ipynb)
# · [README](README.md)
