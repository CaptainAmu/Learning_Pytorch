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
# # 07 · Evaluation, and the metrics quants actually use
#
# **Series:** *PyTorch & ML for quant research interviews* — prerequisites: 00–06.
#
# Six notebooks of models. This one is about the harder half of the job:
# deciding whether a model is any good. It has two parts.
#
# **Part 1 (§1–4): the standard ML metrics**, consolidated into one reference,
# implemented from scratch and verified against sklearn — so you have a single
# place to revise from.
#
# **Part 2 (§5–11): the metrics a trading desk actually uses** — information
# coefficient, Sharpe, turnover, transaction costs, drawdown — plus the two
# things that separate a researcher from someone who has read a book about
# backtesting: **purged walk-forward validation** and **correcting for the
# number of things you tried**.
#
# The punchline, which we will demonstrate on real data: a signal with a
# statistically significant information coefficient ($t=2.8$) and a gross Sharpe
# of 0.49 is **worthless** once you charge it 2 basis points of transaction
# cost, while a much weaker signal survives because it trades 15× less. If you
# take one thing from this notebook, take that.
#
# ## Contents
#
# | § | Topic |
# |---|---|
# | 1 | Regression metrics: MSE, RMSE, MAE, Huber, $R^2$, **out-of-sample $R^2$** |
# | 2 | Which loss for which question: mean, median, quantile |
# | 3 | Classification metrics, consolidated |
# | 4 | Probability quality: log loss, Brier, calibration, and the Murphy decomposition |
# | 5 | **Information coefficient** — and the pooled-vs-cross-sectional trap |
# | 6 | **Sharpe ratio**: annualisation, its $t$-statistic, and where it lies to you |
# | 7 | Drawdown, Sortino, Calmar, and tail risk |
# | 8 | **Turnover and transaction costs** — where alpha goes to die |
# | 9 | A cross-sectional backtest, end to end |
# | 10 | **Purged walk-forward CV** and combinatorial purged CV |
# | 11 | **Multiple testing**: Bonferroni, Benjamini–Hochberg, PSR, **deflated Sharpe** |
# | 12 | The checklist, and exercises |

# %%
import sys, math, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, "src")
import qdata

np.random.seed(0)
plt.rcParams.update({"figure.figsize": (10, 3.2), "figure.dpi": 110,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
pd.set_option("display.width", 150, "display.max_columns", 40)

mk = qdata.load_market()
m_tr, m_va, m_te = qdata.time_split(mk)
MF = qdata.MARKET_FEATURES
print(f"market panel {mk.shape}, {mk['date'].nunique()} dates, "
      f"{mk['ticker'].nunique()} tickers")

# %% [markdown]
# ---
# ## 1. Regression metrics
#
# | Metric | Formula | Minimised by | Units | Notes |
# |---|---|---|---|---|
# | MSE | $\frac1n\sum(y-\hat y)^2$ | the **mean** | $y^2$ | what OLS minimises; heavily penalises outliers |
# | RMSE | $\sqrt{\text{MSE}}$ | the mean | $y$ | report this to humans |
# | MAE | $\frac1n\sum|y-\hat y|$ | the **median** | $y$ | robust; a different question, not a robust version of the same one |
# | Huber$_\delta$ | quadratic near 0, linear beyond $\delta$ | between | $y$ | the sensible default for fat-tailed financial targets |
# | $R^2$ | $1-\text{RSS}/\text{TSS}$ | — | none | in-sample only |
# | **OOS $R^2$** | $1-\frac{\sum(y-\hat y)^2}{\sum(y-\bar y_{\text{train}})^2}$ | — | none | **use the training mean as the benchmark** |
# | MAPE | $\frac1n\sum|\frac{y-\hat y}{y}|$ | — | % | never use it on returns: they cross zero |
#
# ### The OOS $R^2$ subtlety, which almost everyone gets wrong
#
# $R^2$ compares your model to a benchmark. Out of sample there are two
# candidate benchmarks, and only one is legitimate:
#
# * $\bar y_{\text{train}}$ — the mean you could actually have known. **Correct.**
# * $\bar y_{\text{test}}$ — the mean of the data you are being evaluated on.
#   Using it is a mild look-ahead: you are crediting yourself with knowing the
#   test period's average level.
#
# On financial data the two differ materially, because the mean of returns and
# the level of volatility both shift between periods. We measure the gap below.

# %%
def huber(y, p, delta=1.0):
    e = np.abs(np.asarray(y) - np.asarray(p))
    return float(np.mean(np.where(e <= delta, 0.5 * e ** 2, delta * (e - 0.5 * delta))))

def regression_metrics(y, p, y_train=None):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = y - p
    tss_train = ((y - y_train.mean()) ** 2).sum() if y_train is not None else None
    out = {
        "MSE": float((e ** 2).mean()),
        "RMSE": float(np.sqrt((e ** 2).mean())),
        "MAE": float(np.abs(e).mean()),
        "median AE": float(np.median(np.abs(e))),
        "Huber(0.1)": huber(y, p, 0.1),
        "R2 (test mean)": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        "corr": float(np.corrcoef(p, y)[0, 1]),
    }
    if tss_train is not None:
        out["OOS R2 (train mean)"] = float(1 - (e ** 2).sum() / tss_train)
    return out

from sklearn.linear_model import Ridge
from sklearn import metrics as skm

Xtr, ytr = m_tr[MF].to_numpy(), m_tr["y_vol_fwd21"].to_numpy()
Xte, yte = m_te[MF].to_numpy(), m_te["y_vol_fwd21"].to_numpy()
mu, sd = Xtr.mean(0), Xtr.std(0)
model = Ridge(10.0).fit((Xtr - mu) / sd, ytr)
pte = model.predict((Xte - mu) / sd)

mine = regression_metrics(yte, pte, y_train=ytr)
print("verified against sklearn:")
for k, v in [("MSE", skm.mean_squared_error(yte, pte)),
             ("MAE", skm.mean_absolute_error(yte, pte)),
             ("R2 (test mean)", skm.r2_score(yte, pte))]:
    print(f"  {k:16s} mine {mine[k]:.8f}  sklearn {v:.8f}  diff {abs(mine[k]-v):.2e}")
    assert abs(mine[k] - v) < 1e-9

print(f"\n{'metric':22s} {'value':>12s}")
print("-" * 36)
for k, v in mine.items():
    print(f"{k:22s} {v:12.6f}")
print(f"\ntrain mean of target {ytr.mean():.4f} vs test mean {yte.mean():.4f}")
print(f"R2 against the TEST mean  : {mine['R2 (test mean)']:.4f}")
print(f"R2 against the TRAIN mean : {mine['OOS R2 (train mean)']:.4f}  <- the honest one")
print(f"difference: {mine['R2 (test mean)'] - mine['OOS R2 (train mean)']:+.4f}")
print("\nHere the honest version is HIGHER, because the test period's mean")
print("volatility happened to sit further from the train mean -- so the")
print("benchmark it beats is a worse one. The sign of the gap is not the point;")
print("the point is that it is not zero, so you must say which one you used.")

# %% [markdown]
# ---
# ## 2. Which loss answers which question
#
# This is a modelling decision, not a taste. Minimising a loss makes your
# prediction converge to a specific functional of the conditional distribution:
#
# | Loss | Optimal prediction | Ask for it when |
# |---|---|---|
# | squared error | $E[y\mid x]$ — the **mean** | you will average many predictions (P&L is additive) |
# | absolute error | $\mathrm{median}(y\mid x)$ | you want a typical outcome, robust to tails |
# | pinball at $\tau$ | the $\tau$-**quantile** | risk limits, VaR, "how bad is a bad day?" |
# | Huber | between mean and median | fat tails but you still want a mean-like number |
# | log loss | the **probability** | you will act on the probability |
#
# On a fat-tailed target the mean and median differ substantially, and the
# choice of loss visibly moves your forecasts. Demonstration:

# %%
def pinball(y, p, tau):
    e = np.asarray(y) - np.asarray(p)
    return float(np.mean(np.maximum(tau * e, (tau - 1) * e)))

# fit constant predictors under each loss, on the fat-tailed daily returns
r = mk["ret1"].to_numpy()
grid = np.linspace(np.quantile(r, 0.001), np.quantile(r, 0.999), 4001)
best = {
    "squared error": grid[np.argmin([((r - g) ** 2).mean() for g in grid])],
    "absolute error": grid[np.argmin([np.abs(r - g).mean() for g in grid])],
    "pinball tau=0.05": grid[np.argmin([pinball(r, g, 0.05) for g in grid])],
    "pinball tau=0.95": grid[np.argmin([pinball(r, g, 0.95) for g in grid])],
}
print(f"daily returns: mean {r.mean():+.6f}, median {np.median(r):+.6f}, "
      f"skew {stats.skew(r):+.3f}, excess kurtosis {stats.kurtosis(r):.1f}\n")
for k, v in best.items():
    print(f"  minimiser of {k:18s} = {v:+.6f}")
print(f"\n  empirical 5th percentile  = {np.quantile(r, 0.05):+.6f}")
print(f"  empirical 95th percentile = {np.quantile(r, 0.95):+.6f}")
print("\nThe squared-error minimiser recovers the mean, absolute error the")
print("median, and the pinball losses the corresponding quantiles -- exactly as")
print("the theory says. A risk desk asking 'what is a bad day' wants the")
print("tau=0.05 number, and no amount of MSE minimisation will give it to them.")

# %% [markdown]
# ---
# ## 3. Classification metrics, consolidated
#
# The full reference from notebook 03 §7, in one place. With $P$ = precision,
# $R$ = recall:
#
# | Metric | Formula | Baseline for a constant predictor |
# |---|---|---|
# | accuracy | $(TP+TN)/n$ | $\max(p, 1-p)$ — the **majority rate** |
# | precision | $TP/(TP+FP)$ | $p$ (if always predicting positive) |
# | recall / TPR | $TP/(TP+FN)$ | 1 (if always predicting positive) |
# | specificity / TNR | $TN/(TN+FP)$ | 1 (if always predicting negative) |
# | F1 | $2PR/(P+R)$ | $2p/(1+p)$ — **not zero** |
# | $F_\beta$ | $(1+\beta^2)PR/(\beta^2P+R)$ | — |
# | balanced accuracy | $(TPR+TNR)/2$ | 0.5 |
# | MCC | $\frac{TP\cdot TN-FP\cdot FN}{\sqrt{(TP{+}FP)(TP{+}FN)(TN{+}FP)(TN{+}FN)}}$ | 0 |
# | ROC-AUC | $P(\text{score}_+ > \text{score}_-)$ | 0.5 |
# | PR-AUC / AP | area under $P$ vs $R$ | $p$ — **the base rate** |
#
# Two things to have on the tip of your tongue:
#
# 1. **Every one of these has a non-trivial baseline**, and quoting a metric
#    without its baseline conveys no information. The F1 of the trivial
#    all-positive classifier is $2p/(1+p)$, which for $p=0.22$ is 0.36 — so an
#    F1 of 0.40 is barely better than nothing.
# 2. **ROC-AUC vs PR-AUC under imbalance.** ROC-AUC uses FPR $=FP/(FP+TN)$; with
#    a huge negative class, thousands of false positives barely move it.
#    Precision uses $FP/(FP+TP)$ and does move. When positives are rare and you
#    care about them, PR-AUC is the informative one.

# %%
S = qdata.credit_splits()
from sklearn.linear_model import LogisticRegression
cmu, csd = S["X_train"].mean(0), S["X_train"].std(0) + 1e-12
clf = LogisticRegression(max_iter=3000).fit((S["X_train"] - cmu) / csd, S["y_train"])
p_cr = clf.predict_proba((S["X_test"] - cmu) / csd)[:, 1]
y_cr = S["y_test"]

def classification_report_full(y, p, thresh=0.5):
    y = np.asarray(y).astype(int); yh = (np.asarray(p) > thresh).astype(int)
    tp = int(((y == 1) & (yh == 1)).sum()); tn = int(((y == 0) & (yh == 0)).sum())
    fp = int(((y == 0) & (yh == 1)).sum()); fn = int(((y == 1) & (yh == 0)).sum())
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1); TNR = tn / max(tn + fp, 1)
    return {"accuracy": (tp + tn) / len(y), "precision": P, "recall": R,
            "specificity": TNR, "f1": 2 * P * R / max(P + R, 1e-12),
            "f2": 5 * P * R / max(4 * P + R, 1e-12),
            "balanced_acc": (R + TNR) / 2,
            "mcc": (tp * tn - fp * fn) / math.sqrt(max((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn), 1)),
            "roc_auc": skm.roc_auc_score(y, p), "pr_auc": skm.average_precision_score(y, p),
            "log_loss": skm.log_loss(y, p), "brier": skm.brier_score_loss(y, p)}

base_p = float(y_cr.mean())
rep = pd.DataFrame({
    "model @ 0.5": classification_report_full(y_cr, p_cr, 0.5),
    "model @ 0.25": classification_report_full(y_cr, p_cr, 0.25),
    "always predict 0": classification_report_full(y_cr, np.full_like(p_cr, 0.01), 0.5),
    "always predict 1": classification_report_full(y_cr, np.full_like(p_cr, 0.99), 0.5),
    "random uniform": classification_report_full(y_cr, np.random.rand(len(y_cr)), 0.5),
}).T
display(rep.round(4))
print(f"base rate p = {base_p:.4f}")
print(f"  theory: majority accuracy {max(base_p, 1-base_p):.4f}, "
      f"all-positive F1 {2*base_p/(1+base_p):.4f}, random PR-AUC {base_p:.4f}")
print("\nCompare the 'always predict 1' row with the model rows. Its F1 of "
      f"{rep.loc['always predict 1','f1']:.3f}")
print("comes from perfect recall and base-rate precision, and it knows nothing.")
print("Its MCC and AUC are 0 and 0.5, which is why those two are the honest")
print("single numbers under imbalance.")

# %%
# ROC vs PR under increasing imbalance -- the demonstration
fig, ax = plt.subplots(1, 3, figsize=(14, 3.2))
rows = []
for keep in [1.0, 0.3, 0.1, 0.03]:
    pos = np.where(y_cr == 1)[0]
    neg = np.where(y_cr == 0)[0]
    sel = np.r_[np.random.default_rng(0).choice(pos, int(len(pos) * keep), replace=False), neg]
    yy, pp = y_cr[sel], p_cr[sel]
    fpr, tpr, _ = skm.roc_curve(yy, pp)
    pr, rc, _ = skm.precision_recall_curve(yy, pp)
    ax[0].plot(fpr, tpr, label=f"p={yy.mean():.3f} (AUC={skm.roc_auc_score(yy,pp):.3f})")
    ax[1].plot(rc, pr, label=f"p={yy.mean():.3f} (AP={skm.average_precision_score(yy,pp):.3f})")
    rows.append({"positive rate": yy.mean(), "n": len(yy),
                 "ROC-AUC": skm.roc_auc_score(yy, pp),
                 "PR-AUC": skm.average_precision_score(yy, pp),
                 "PR-AUC / base rate": skm.average_precision_score(yy, pp) / yy.mean()})
ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set(title="ROC is nearly INVARIANT to imbalance",
        xlabel="FPR", ylabel="TPR"); ax[0].legend(fontsize=7)
ax[1].set(title="PR collapses as positives get rarer", xlabel="recall", ylabel="precision")
ax[1].legend(fontsize=7)
imb = pd.DataFrame(rows)
ax[2].plot(imb["positive rate"], imb["ROC-AUC"], "o-", label="ROC-AUC")
ax[2].plot(imb["positive rate"], imb["PR-AUC"], "s-", label="PR-AUC")
ax[2].plot(imb["positive rate"], imb["PR-AUC / base rate"], "^-", label="PR-AUC / base rate")
ax[2].set(xscale="log", xlabel="positive rate", title="the same model, four imbalances")
ax[2].legend(fontsize=7)
plt.tight_layout(); plt.show()
display(imb.round(4))
print("Same model, same scores, four different positive rates. ROC-AUC barely")
print("moves; PR-AUC falls with the base rate. Neither is wrong -- they answer")
print("different questions. The LIFT (PR-AUC / base rate) is stable, which is")
print("why 'lift' is the metric a marketing or credit team will ask for.")

# %% [markdown]
# ---
# ## 4. Probability quality and the Murphy decomposition
#
# Brier score decomposes exactly into three interpretable pieces:
#
# $$\underbrace{\frac1n\sum(p_i-y_i)^2}_{\text{Brier}} = \underbrace{\sum_k \frac{n_k}{n}(\bar p_k - \bar y_k)^2}_{\text{reliability (calibration), lower is better}} - \underbrace{\sum_k \frac{n_k}{n}(\bar y_k - \bar y)^2}_{\text{resolution (discrimination), HIGHER is better}} + \underbrace{\bar y(1-\bar y)}_{\text{uncertainty (base rate, fixed)}}$$
#
# where $k$ indexes bins of predicted probability. This is the cleanest way to
# separate *"are my probabilities right"* (reliability) from *"do they
# discriminate"* (resolution) — and it explains why a badly calibrated model can
# still have a great AUC: AUC sees only resolution.

# %%
def brier_decomposition(y, p, bins=15):
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1)); edges[0], edges[-1] = -1, 2
    idx = np.digitize(p, edges[1:-1])
    n = len(y); ybar = y.mean()
    rel = res = 0.0
    for k in range(bins):
        m = idx == k
        if m.sum() == 0:
            continue
        rel += m.sum() / n * (p[m].mean() - y[m].mean()) ** 2
        res += m.sum() / n * (y[m].mean() - ybar) ** 2
    unc = ybar * (1 - ybar)
    return {"brier": float(((p - y) ** 2).mean()), "reliability": rel,
            "resolution": res, "uncertainty": unc,
            "rel - res + unc": rel - res + unc}

rows = {}
rows["logistic (calibrated)"] = brier_decomposition(y_cr, p_cr)
rows["over-confident (p^0.5 scaled)"] = brier_decomposition(y_cr, np.clip(p_cr ** 0.5, 1e-6, 1-1e-6))
rows["shifted +0.15"] = brier_decomposition(y_cr, np.clip(p_cr + 0.15, 1e-6, 1-1e-6))
rows["constant = base rate"] = brier_decomposition(y_cr, np.full_like(p_cr, base_p))
bd = pd.DataFrame(rows).T
bd["AUC"] = [skm.roc_auc_score(y_cr, q) for q in
             [p_cr, np.clip(p_cr**0.5, 1e-6, 1-1e-6), np.clip(p_cr+0.15, 1e-6, 1-1e-6),
              np.full_like(p_cr, base_p)]]
display(bd.round(5))
print("The decomposition is exact (compare 'brier' with 'rel - res + unc').\n")
print("Now read the rows: the three non-constant models have IDENTICAL AUC")
print(f"({bd['AUC'].iloc[0]:.4f}) and identical resolution, because monotone")
print("transformations do not change the ranking. What differs is RELIABILITY:")
print(f"{bd.loc['logistic (calibrated)','reliability']:.5f} for the calibrated model versus "
      f"{bd.loc['shifted +0.15','reliability']:.5f} for the shifted one.")
print("\nThat is the whole argument for reporting calibration alongside AUC. If")
print("you are going to SIZE a position on the probability, reliability is the")
print("number that decides whether you make money.")

# %% [markdown]
# ---
# # Part 2 — the metrics a desk actually uses
#
# ## 5. Information coefficient, and the trap
#
# The **information coefficient** is the correlation between your forecast and
# the realised outcome. It is the standard currency for signal quality, and
# there are **three different things people call IC**:
#
# | Version | How | What it measures |
# |---|---|---|
# | **Pooled** | one correlation over all (date, asset) rows | mixes cross-sectional and time-series variation — usually **not what you want** |
# | **Cross-sectional** (the usual meaning) | correlate across assets *within each date*, then average over dates | can you rank assets today? This is what a market-neutral book monetises |
# | Time-series | correlate across time *within each asset*, then average | can you time this asset? |
#
# **Rank IC** (Spearman) is the robust version and the one most desks quote,
# because a single outlier return can dominate a Pearson IC.
#
# Companion statistics:
#
# * **ICIR** $= \mathrm{mean}(IC_t)/\mathrm{sd}(IC_t)$ — the Sharpe of the IC series.
# * $t$-statistic of the IC $= \mathrm{ICIR}\times\sqrt{N_{\text{periods}}}$ — the same identity as notebook 02 §11.
# * The **Grinold fundamental law**: $\mathrm{IR} \approx IC\sqrt{\text{breadth}}$.
#   Doubling your IC doubles your information ratio; quadrupling the number of
#   independent bets does the same. It is why desks trade thousands of names on
#   a tiny edge.
#
# The trap below is worth the price of the whole notebook.

# %%
def information_coefficients(df, pred_col, target_col, date_col="date",
                             asset_col="ticker", method="pearson"):
    d = df.dropna(subset=[pred_col, target_col])
    corr = (lambda a, b: np.corrcoef(a, b)[0, 1]) if method == "pearson" else \
           (lambda a, b: stats.spearmanr(a, b).statistic)
    pooled = corr(d[pred_col].to_numpy(), d[target_col].to_numpy())
    xs = d.groupby(date_col).apply(
        lambda g: corr(g[pred_col].to_numpy(), g[target_col].to_numpy())
        if len(g) > 2 else np.nan).dropna()
    ts = d.groupby(asset_col).apply(
        lambda g: corr(g[pred_col].to_numpy(), g[target_col].to_numpy())
        if len(g) > 2 else np.nan).dropna()
    return {"pooled IC": pooled,
            "cross-sectional IC (mean)": xs.mean(),
            "cross-sectional IC (sd)": xs.std(),
            "ICIR": xs.mean() / xs.std(),
            "IC t-stat": xs.mean() / xs.std() * np.sqrt(len(xs)),
            "n dates": len(xs),
            "time-series IC (mean)": ts.mean()}, xs, ts

# a real out-of-sample forecast of next-day return, by walk-forward ridge
pred = np.full(len(mk), np.nan)
for tr, te in qdata.walk_forward_splits(mk, n_folds=8, embargo=1, min_train_frac=0.3):
    Xt, Xe = mk.iloc[tr][MF].to_numpy(), mk.iloc[te][MF].to_numpy()
    m_, s_ = Xt.mean(0), Xt.std(0)
    r_ = Ridge(50.0).fit((Xt - m_) / s_, mk.iloc[tr]["y_ret_fwd1"].to_numpy())
    pred[te] = r_.predict((Xe - m_) / s_)
oos = mk.assign(pred=pred).dropna(subset=["pred"]).reset_index(drop=True)
print(f"out-of-sample rows {len(oos):,}  "
      f"{oos['date'].min().date()} -> {oos['date'].max().date()}")

ic_p, xs_p, ts_p = information_coefficients(oos, "pred", "y_ret_fwd1", method="pearson")
ic_s, xs_s, _ = information_coefficients(oos, "pred", "y_ret_fwd1", method="spearman")
display(pd.DataFrame({"Pearson": ic_p, "Spearman (rank)": ic_s}).round(5))

print("READ THIS CAREFULLY. The pooled IC is "
      f"{ic_p['pooled IC']:+.4f} -- positive, and on")
print(f"{len(oos):,} rows that looks like a real edge. The cross-sectional IC,")
print(f"which is what a market-neutral book actually harvests, is "
      f"{ic_p['cross-sectional IC (mean)']:+.4f}")
print(f"with a t-statistic of {ic_p['IC t-stat']:+.2f}. Those are different signs.")
print("\nWhy: the pooled correlation is dominated by the fact that all 8 assets")
print("move together. On days when the market is up, most predictions and most")
print("realised returns are up, so the pooled correlation picks up a common")
print("market factor that a dollar-neutral portfolio cannot trade. The")
print("cross-sectional IC removes it by construction.")
print("\nIf you report a pooled IC in an interview, expect to be asked whether")
print("you demeaned cross-sectionally. Report the cross-sectional one.")

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 3.2))
ax[0].plot(xs_p.index, xs_p.values, lw=0.4, alpha=0.6)
ax[0].plot(xs_p.index, xs_p.rolling(63).mean(), lw=1.6, label="63-day mean")
ax[0].axhline(0, c="k", lw=0.8); ax[0].axhline(xs_p.mean(), c="r", ls="--",
              label=f"full-sample mean {xs_p.mean():+.4f}")
ax[0].set(title="daily cross-sectional IC", ylabel="IC"); ax[0].legend(fontsize=7)
ax[1].hist(xs_p, bins=50, alpha=0.75)
ax[1].axvline(0, c="k"); ax[1].axvline(xs_p.mean(), c="r", ls="--")
ax[1].set(title=f"distribution of daily IC (sd {xs_p.std():.3f})", xlabel="IC")
ax[2].bar(range(len(ts_p)), ts_p.values)
ax[2].set_xticks(range(len(ts_p))); ax[2].set_xticklabels(ts_p.index, rotation=45)
ax[2].axhline(0, c="k", lw=0.8)
ax[2].set(title="per-asset time-series IC")
plt.tight_layout(); plt.show()

print(f"The daily IC has mean {xs_p.mean():+.4f} and standard deviation "
      f"{xs_p.std():.3f} -- the")
print("noise is 70x the signal on any single day. With 8 assets a daily")
print("cross-sectional correlation is estimated from 8 points, so of course it")
print("is noisy: sd ~ 1/sqrt(8-3) ~ 0.45, which is what we see.")
print(f"\nBreadth matters enormously here. Grinold: IR ~ IC * sqrt(breadth).")
for n_assets in [8, 100, 500, 3000]:
    print(f"  IC 0.03 with {n_assets:5d} names -> IR ~ {0.03*np.sqrt(n_assets):.2f}")
print("Our 8-asset universe is far too narrow to monetise an IC of 0.03. This")
print("is the single biggest structural difference between a tutorial dataset")
print("and a real equity book.")

# %% [markdown]
# ---
# ## 6. Sharpe ratio
#
# $$\mathrm{SR} = \frac{E[r] - r_f}{\mathrm{sd}(r)}, \qquad \mathrm{SR}_{\text{annual}} = \mathrm{SR}_{\text{daily}}\times\sqrt{252}$$
#
# The $\sqrt{252}$ assumes **iid** returns. If returns are autocorrelated with
# lag-1 coefficient $\rho$, the correct scaling for $h$ periods is
#
# $$\mathrm{SR}_h = \mathrm{SR}\cdot\frac{h}{\sqrt{h + 2\sum_{k=1}^{h-1}(h-k)\rho_k}}$$
#
# so positive autocorrelation (trend-following, or illiquid marks) **inflates**
# a naively annualised Sharpe. That is one of the standard ways a track record
# is dressed up, and knowing the correction is a genuine differentiator.
#
# ### Where the Sharpe ratio lies to you
#
# | Problem | Effect |
# |---|---|
# | Negative skew (selling options, carry) | high Sharpe, occasional catastrophic loss. Sharpe cannot see it |
# | Fat tails | the estimator's own standard error is larger than the normal formula says |
# | Autocorrelated / stale marks | inflates it, as above |
# | Short samples | $\mathrm{sd}(\widehat{SR}) \approx \sqrt{(1+SR^2/2)/T}$ — a 2-year Sharpe of 1.5 has a standard error near 0.7 |
# | Selection over many trials | §11 |
#
# And the identity from notebook 02: $t\text{-stat} = \mathrm{SR}_{\text{annual}}\sqrt{\text{years}}$.

# %%
def sharpe(r, periods=252, rf=0.0):
    r = np.asarray(r, float) - rf / periods
    return float(r.mean() / r.std(ddof=1) * np.sqrt(periods))

def sharpe_se(sr_ann, n_periods, periods=252, skew=0.0, ex_kurt=0.0):
    """Standard error of the Sharpe estimator (Lo 2002; Mertens for higher moments)."""
    sr = sr_ann / np.sqrt(periods)                        # per-period
    var = (1 + 0.5 * sr ** 2 - skew * sr + 0.25 * ex_kurt * sr ** 2) / n_periods
    return float(np.sqrt(var) * np.sqrt(periods))

def autocorr_adjusted_sharpe(r, h=252, n_lags=None):
    """Annualise a Sharpe ratio correctly when returns are autocorrelated (Lo 2002).

    The usual sqrt(h) factor assumes iid returns. In general the h-period
    Sharpe is SR_1 * h / sqrt(h + 2*sum_{k=1}^{h-1} (h-k) rho_k).
    Positive autocorrelation makes the naive sqrt(h) OVERSTATE the Sharpe.

    n_lags caps how many autocorrelations are estimated; the higher lags are
    pure noise on a finite sample, and including hundreds of them makes the
    correction itself unstable.
    """
    r = np.asarray(r, float)
    sr1 = r.mean() / r.std(ddof=1)                    # per-period Sharpe
    x = r - r.mean()
    denom = float((x * x).sum())
    K = h - 1 if n_lags is None else min(n_lags, h - 1)
    ks = np.arange(1, K + 1)
    rho = np.array([float((x[:-k] * x[k:]).sum() / denom) for k in ks])
    factor = h / np.sqrt(h + 2.0 * np.sum((h - ks) * rho))
    return float(sr1 * factor)

# --- validate on a synthetic AR(1), where the right answer is known ---------
def ar1(n, phi, sigma=1.0, mu=0.0005, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.normal(0, sigma, n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return mu + x * 0.01

print("validation on synthetic AR(1) series (3,500 observations):\n")
print(f"{'phi':>6s} {'naive sqrt(252)':>16s} {'corrected':>12s} "
      f"{'theory':>10s} {'naive/true':>11s}")
print("-" * 60)
for phi in [-0.2, 0.0, 0.1, 0.3]:
    z = ar1(3500, phi)
    naive = sharpe(z)
    corrected = autocorr_adjusted_sharpe(z, 252, n_lags=60)
    # theoretical factor for a true AR(1): rho_k = phi^k
    ks = np.arange(1, 252)
    rho_true = phi ** ks
    f_true = 252 / np.sqrt(252 + 2 * np.sum((252 - ks) * rho_true))
    theory = z.mean() / z.std(ddof=1) * f_true
    print(f"{phi:6.1f} {naive:16.3f} {corrected:12.3f} {theory:10.3f} "
          f"{naive/theory:11.2f}")
print("\nWith phi = +0.3 the naive annualisation overstates the Sharpe by ~30%.")
print("That is the mechanism behind flattered track records in illiquid or")
print("stale-marked books: smoothed marks induce positive autocorrelation,")
print("which inflates sqrt(252)-annualised Sharpe.")

spy = mk.loc[mk["ticker"] == "SPY", "ret1"].to_numpy()
T = len(spy)
sr = sharpe(spy)
se = sharpe_se(sr, T, skew=float(stats.skew(spy)), ex_kurt=float(stats.kurtosis(spy)))
se_normal = sharpe_se(sr, T)
print(f"SPY, {T} days ({T/252:.1f} years)")
print(f"  annualised Sharpe            : {sr:.3f}")
print(f"  standard error (normal)      : {se_normal:.3f}")
print(f"  standard error (skew+kurt)   : {se:.3f}   "
      f"(skew {stats.skew(spy):+.2f}, excess kurtosis {stats.kurtosis(spy):.1f})")
print(f"  95% CI                       : [{sr-1.96*se:.3f}, {sr+1.96*se:.3f}]")
print(f"  t-stat = SR * sqrt(years)    : {sr*np.sqrt(T/252):.2f}")
print(f"  naive sqrt(252) annualisation: {sr:.3f}")
print(f"  lag-1 autocorrelation        : {np.corrcoef(spy[:-1], spy[1:])[0,1]:+.3f}")
print(f"  autocorrelation-adjusted, by number of lags included:")
for nl in [1, 5, 10, 20, 60, 120, 251]:
    print(f"      n_lags={nl:4d}: {autocorr_adjusted_sharpe(spy, 252, n_lags=nl):.3f}")
print("\n  ^ and there is the honest caveat. SPY's returns are MILDLY NEGATIVELY")
print("  autocorrelated (-0.105 at lag 1), so the correction raises the Sharpe --")
print("  but the answer depends materially on how many lags you include, because")
print("  each additional rho_k is estimated with error ~1/sqrt(T) and they all")
print("  get summed. The correction is trustworthy when there is a clear,")
print("  economically motivated autocorrelation structure (monthly marks, an")
print("  AR(1) smoothing) and unreliable when you are just summing noise.")
print("  Use a small, justified n_lags -- and say what you used.")

print(f"\nSharpe standard error vs sample length (at a true SR of 1.0):")
for yrs in [0.5, 1, 2, 5, 10, 20]:
    s_ = sharpe_se(1.0, int(yrs * 252))
    print(f"  {yrs:5.1f} years: SE {s_:.3f}   95% CI [{1-1.96*s_:+.2f}, {1+1.96*s_:+.2f}]")
print("\nA one-year Sharpe of 1.0 has a 95% interval that comfortably includes")
print("0. Anyone showing you a one-year track record is showing you noise --")
print("and this table is how you say so politely.")

# %% [markdown]
# ---
# ## 7. Drawdown, Sortino, Calmar
#
# | Metric | Definition | Why |
# |---|---|---|
# | **Max drawdown** | $\min_t \left(\frac{V_t}{\max_{s\le t}V_s}-1\right)$ | what an investor actually experiences; what triggers a redemption or a risk-limit breach |
# | Time under water | longest span below a prior peak | psychologically the binding constraint |
# | **Sortino** | $\frac{E[r]}{\text{sd of NEGATIVE returns}}$ | only penalises downside, so it does not punish upside volatility |
# | **Calmar** | annual return / |max drawdown| | return per unit of pain |
# | VaR$_\alpha$ / CVaR$_\alpha$ | the $\alpha$-quantile / its conditional mean | regulatory and risk-limit language; CVaR is coherent, VaR is not |
#
# Note that max drawdown grows with the length of the sample even for a pure
# random walk — roughly like $\sigma\sqrt{T}$ — so comparing drawdowns across
# track records of different lengths is meaningless.

# %%
def drawdown_stats(r):
    r = np.asarray(r, float)
    eq = np.cumprod(1 + r)
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1
    under = (eq < peak).astype(int)
    # longest run of consecutive under-water days
    longest = best = 0
    for u in under:
        best = best + 1 if u else 0
        longest = max(longest, best)
    return {"total return": eq[-1] - 1, "max drawdown": dd.min(),
            "drawdown date (index)": int(dd.argmin()),
            "longest underwater (days)": longest,
            "current drawdown": dd[-1]}, eq, dd

def risk_report(r, periods=252):
    r = np.asarray(r, float)
    dstats, eq, dd = drawdown_stats(r)
    downside = r[r < 0].std(ddof=1)
    ann_ret = r.mean() * periods
    return {"ann return": ann_ret, "ann vol": r.std(ddof=1) * np.sqrt(periods),
            "Sharpe": sharpe(r, periods),
            "Sortino": r.mean() / downside * np.sqrt(periods),
            "max drawdown": dstats["max drawdown"],
            "Calmar": ann_ret / abs(dstats["max drawdown"]),
            "skew": float(stats.skew(r)), "excess kurtosis": float(stats.kurtosis(r)),
            "VaR 5%": float(np.quantile(r, 0.05)),
            "CVaR 5%": float(r[r <= np.quantile(r, 0.05)].mean()),
            "longest underwater (d)": dstats["longest underwater (days)"]}

piv_r = mk.pivot_table(index="date", columns="ticker", values="ret1")
rr = {tk: risk_report(piv_r[tk].dropna().to_numpy()) for tk in ["SPY", "QQQ", "TLT", "GLD"]}
display(pd.DataFrame(rr).T.round(4))

_, eq, dd = drawdown_stats(piv_r["SPY"].dropna().to_numpy())
fig, ax = plt.subplots(2, 1, figsize=(10, 4.2), sharex=True,
                       gridspec_kw={"height_ratios": [2, 1]})
ax[0].plot(piv_r.index, eq); ax[0].set(yscale="log", ylabel="equity (log)",
        title="SPY: equity curve and underwater plot")
ax[1].fill_between(piv_r.index, dd * 100, 0, color="tab:red", alpha=0.5)
ax[1].set(ylabel="drawdown %")
plt.tight_layout(); plt.show()
print("The underwater plot is the one to show a risk committee. Note that a")
print("Sharpe of ~0.8 still came with a 34% drawdown and years underwater --")
print("Sharpe alone tells you nothing about the path.")

# %% [markdown]
# ---
# ## 8. Turnover and transaction costs — where alpha dies
#
# $$\text{turnover}_t = \sum_i |w_{i,t} - w_{i,t-1}|, \qquad \text{net P\&L}_t = \sum_i w_{i,t}r_{i,t+1} - c\cdot\text{turnover}_t$$
#
# The cost $c$ (in basis points of notional traded) has three parts: **spread**
# (half-spread crossed), **fees/commission**, and **market impact**, which grows
# roughly like $\sqrt{\text{size}/\text{ADV}}$. For liquid US equities, 1–5 bps
# all-in is a realistic band; a fast strategy in size pays more.
#
# The key structural fact: **cost scales with turnover, gross alpha does not.**
# A signal that decays in one day must be retraded every day and pays cost every
# day. A signal that decays over a year is nearly free to hold. This means the
# right question is never "what is the Sharpe?" but **"what is the Sharpe per
# unit of turnover?"** — and it is why the same raw alpha can be a business at
# one horizon and a rounding error at another.
#
# We now measure exactly that.

# %%
def cross_sectional_backtest(df, signal_col, target_col="y_ret_fwd1",
                             date_col="date", asset_col="ticker",
                             cost_bps=0.0, neutral=True, rank=True):
    """Dollar-neutral, unit-gross cross-sectional long-short portfolio.

    Each date: rank the signal across assets, demean (so sum(w) = 0), and
    scale so sum(|w|) = 1. Then P&L_t = sum_i w_it * target_it.
    """
    d = df.dropna(subset=[signal_col, target_col]).copy()
    s = d.groupby(date_col)[signal_col].rank(pct=True) if rank else d[signal_col]
    d["_s"] = s
    def to_w(g):
        v = g.to_numpy(float)
        if neutral:
            v = v - v.mean()
        denom = np.abs(v).sum()
        return pd.Series(v / denom if denom > 0 else v * 0, index=g.index)
    d["_w"] = d.groupby(date_col)["_s"].transform(lambda g: to_w(g))
    W = d.pivot_table(index=date_col, columns=asset_col, values="_w").fillna(0.0)
    R = d.pivot_table(index=date_col, columns=asset_col, values=target_col).fillna(0.0)
    gross = (W * R).sum(1)
    turn = W.diff().abs().sum(1)
    turn.iloc[0] = W.iloc[0].abs().sum()
    net = gross - turn * cost_bps / 1e4
    return net, gross, turn, W

SIGNALS = [("ret1_lag1", "1-day reversal", -1), ("ret_5", "5-day reversal", -1),
           ("ret_21", "21-day momentum", 1), ("mom_252", "12-month momentum", 1),
           ("vol_21", "low volatility", -1), ("volu_z", "low volume", -1)]

rows = []
curves = {}
for col, name, sign in SIGNALS:
    d = mk.copy(); d["_sig"] = sign * d[col]
    net, gross, turn, W = cross_sectional_backtest(d, "_sig")
    ic, xs, _ = information_coefficients(d, "_sig", "y_ret_fwd1")
    row = {"signal": name, "gross SR": sharpe(gross), "turnover/day": turn.mean(),
           "mean IC": ic["cross-sectional IC (mean)"], "IC t": ic["IC t-stat"]}
    for bps in [1, 2, 5, 10]:
        row[f"SR @ {bps}bp"] = sharpe(gross - turn * bps / 1e4)
    row["SR per turnover"] = sharpe(gross) / turn.mean()
    rows.append(row)
    curves[name] = (gross, turn)
bt = pd.DataFrame(rows).set_index("signal")
display(bt.round(3).style.background_gradient(
    cmap="RdYlGn", subset=[c for c in bt.columns if c.startswith("SR @")],
    vmin=-1, vmax=1).format("{:.3f}"))

r1 = bt.loc["1-day reversal"]; r12 = bt.loc["12-month momentum"]
print("This table is the whole point of the notebook.\n")
print(f"1-DAY REVERSAL   gross SR {r1['gross SR']:.2f}, IC {r1['mean IC']:+.4f} "
      f"with t = {r1['IC t']:+.2f}")
print(f"                 -> STATISTICALLY SIGNIFICANT signal")
print(f"                 turnover {r1['turnover/day']:.2f} per day")
print(f"                 SR at 1bp {r1['SR @ 1bp']:+.2f}, at 2bp {r1['SR @ 2bp']:+.2f},"
      f" at 5bp {r1['SR @ 5bp']:+.2f}")
print(f"                 -> DEAD at 2 basis points.\n")
print(f"12-MONTH MOMENTUM gross SR {r12['gross SR']:.2f} (a quarter of the reversal's),")
print(f"                 turnover {r12['turnover/day']:.3f} per day "
      f"({r1['turnover/day']/r12['turnover/day']:.0f}x lower)")
print(f"                 SR at 5bp {r12['SR @ 5bp']:+.2f}, at 10bp {r12['SR @ 10bp']:+.2f}")
print(f"                 -> STILL ALIVE at 10 basis points.\n")
print("A weaker signal beats a stronger one because it trades 15x less. This is")
print("why 'what is your turnover?' is often the second question you will be")
print("asked about a strategy, and why the last column -- Sharpe per unit of")
print("turnover -- is a better first-pass ranking than Sharpe itself.")

# %%
fig, ax = plt.subplots(1, 3, figsize=(14.5, 3.4))
for name, (gross, turn) in curves.items():
    ax[0].plot(gross.index, gross.cumsum(), lw=1, label=name)
ax[0].set(title="cumulative GROSS P&L (no costs)", ylabel="cumulative return")
ax[0].legend(fontsize=6); ax[0].axhline(0, c="k", lw=0.8)
for name, (gross, turn) in curves.items():
    ax[1].plot(gross.index, (gross - turn * 2 / 1e4).cumsum(), lw=1, label=name)
ax[1].set(title="cumulative NET P&L at 2 bps"); ax[1].axhline(0, c="k", lw=0.8)
ax[1].legend(fontsize=6)
bps_grid = np.linspace(0, 12, 40)
for name, (gross, turn) in curves.items():
    ax[2].plot(bps_grid, [sharpe(gross - turn * b / 1e4) for b in bps_grid],
               lw=1.2, label=name)
ax[2].axhline(0, c="k", lw=0.8)
ax[2].set(xlabel="transaction cost (bps of traded notional)", ylabel="net Sharpe",
          title="cost sensitivity: the slope IS the turnover")
ax[2].legend(fontsize=6)
plt.tight_layout(); plt.show()
print("The third panel is the most useful diagnostic on the page. The slope of")
print("each line equals that signal's turnover, so a steep line means a")
print("cost-fragile strategy. The break-even cost -- where a line crosses zero")
print("-- is the number to quote, and it has a closed form:")
print("      net mean = mean(gross) - c * mean(turnover) = 0")
print("  =>  c* = mean(gross) / mean(turnover),  in units of notional traded")
print()
for name, (gross, turn) in curves.items():
    be = float(gross.mean() / turn.mean() * 1e4)          # exact, not grid-scanned
    tag = "never positive" if be <= 0 else f"break-even at {be:5.2f} bps"
    print(f"  {name:20s} {tag}")
print("\n(Computing it in closed form rather than scanning a grid also avoids")
print(" quoting a number that depends on your grid resolution.)")

# %% [markdown]
# ---
# ## 9. The full model, evaluated honestly
#
# Now the end-to-end version: the walk-forward ridge forecast from §5, turned
# into a portfolio and evaluated with every metric above.

# %%
net, gross, turn, W = cross_sectional_backtest(oos, "pred", cost_bps=2.0)
report = risk_report(gross.to_numpy())
report_net = risk_report(net.to_numpy())
summary = pd.DataFrame({"gross": report, "net of 2bps": report_net}).T
display(summary.round(4))
print(f"mean daily turnover {turn.mean():.3f}   |   "
      f"cross-sectional IC {ic_p['cross-sectional IC (mean)']:+.4f} "
      f"(t = {ic_p['IC t-stat']:+.2f})")
print(f"hit rate (sign of prediction == sign of outcome): "
      f"{float(((oos['pred'] > 0) == (oos['y_ret_fwd1'] > 0)).mean()):.4f}")

fig, ax = plt.subplots(1, 3, figsize=(14.5, 3.3))
ax[0].plot(gross.index, gross.cumsum(), label="gross")
ax[0].plot(net.index, net.cumsum(), label="net of 2bps")
ax[0].axhline(0, c="k", lw=0.8); ax[0].legend(fontsize=7)
ax[0].set(title="walk-forward ridge signal: cumulative P&L")
ax[1].plot(gross.index, gross.rolling(252).mean() / gross.rolling(252).std() * np.sqrt(252))
ax[1].axhline(0, c="k"); ax[1].set(title="rolling 1-year Sharpe (gross)", ylabel="Sharpe")
ax[2].plot(turn.index, turn.rolling(21).mean())
ax[2].set(title="21-day mean turnover", ylabel="turnover/day")
plt.tight_layout(); plt.show()
print("The rolling Sharpe swings from strongly positive to strongly negative.")
print("A single full-sample number would hide all of it, and whichever")
print("sub-period you happened to test on would have told you a different")
print("story. That instability is the normal state of affairs for a weak")
print("signal, and it is why the next two sections exist.")

# %% [markdown]
# ---
# ## 10. Cross-validation that does not lie
#
# Recall notebook 00 §7. Three levels of rigour:
#
# | Scheme | What it does | Weakness |
# |---|---|---|
# | K-fold, shuffled | **wrong** — trains on the future | temporal + overlap leakage |
# | **Walk-forward** (expanding or rolling) | train on the past, test on the next block, repeat | uses the early data less; one path only |
# | **Purged K-fold with embargo** | K-fold, but drop training rows whose target window overlaps a test block, plus a gap | still a single path per fold |
# | **Combinatorial purged CV** (López de Prado) | choose $k$ of $N$ blocks as test, purge and embargo, repeat over all $\binom{N}{k}$ combinations | gives a **distribution** of backtest paths, not one number; expensive |
#
# CPCV is the state of the art precisely because it produces many paths, which
# is what you need for §11's overfitting correction. Implementation below.

# %%
from itertools import combinations

def purged_cpcv_splits(dates, n_blocks=6, k_test=2, embargo=21):
    """Combinatorial purged cross-validation. Yields (train_idx, test_idx)."""
    dates = pd.to_datetime(pd.Series(dates)).to_numpy()
    uniq = np.sort(np.unique(dates))
    bounds = np.array_split(uniq, n_blocks)
    for test_blocks in combinations(range(n_blocks), k_test):
        test_dates = np.concatenate([bounds[b] for b in test_blocks])
        test_mask = np.isin(dates, test_dates)
        # purge: drop training dates within `embargo` days of ANY test block
        purge = np.zeros(len(uniq), bool)
        for b in test_blocks:
            lo = np.searchsorted(uniq, bounds[b][0])
            hi = np.searchsorted(uniq, bounds[b][-1])
            purge[max(0, lo - embargo): min(len(uniq), hi + embargo + 1)] = True
        train_mask = ~test_mask & ~np.isin(dates, uniq[purge])
        yield np.where(train_mask)[0], np.where(test_mask)[0]

paths = []
for i, (tr, te) in enumerate(purged_cpcv_splits(mk["date"], n_blocks=6, k_test=2,
                                                embargo=21)):
    Xt, Xe = mk.iloc[tr][MF].to_numpy(), mk.iloc[te][MF].to_numpy()
    m_, s_ = Xt.mean(0), Xt.std(0)
    r_ = Ridge(50.0).fit((Xt - m_) / s_, mk.iloc[tr]["y_ret_fwd1"].to_numpy())
    d = mk.iloc[te].assign(pred=r_.predict((Xe - m_) / s_))
    n_, g_, t_, _ = cross_sectional_backtest(d, "pred")
    paths.append({"path": i, "n train": len(tr), "n test": len(te),
                  "gross SR": sharpe(g_), "SR @2bp": sharpe(g_ - t_ * 2 / 1e4),
                  "turnover": t_.mean()})
cp = pd.DataFrame(paths)
print(f"combinatorial purged CV: {len(cp)} paths from C(6,2) block combinations\n")
display(cp.round(3).head(8))
print(f"gross Sharpe across {len(cp)} paths: mean {cp['gross SR'].mean():+.3f}, "
      f"sd {cp['gross SR'].std():.3f}")
print(f"  range [{cp['gross SR'].min():+.3f}, {cp['gross SR'].max():+.3f}]")
print(f"  fraction of paths with SR > 0: {(cp['gross SR'] > 0).mean():.1%}")
print(f"net of 2bps: mean {cp['SR @2bp'].mean():+.3f}, "
      f"fraction positive {(cp['SR @2bp'] > 0).mean():.1%}")

plt.figure(figsize=(6.5, 3))
plt.hist(cp["gross SR"], bins=12, alpha=0.7, label="gross")
plt.hist(cp["SR @2bp"], bins=12, alpha=0.7, label="net of 2bps")
plt.axvline(0, c="k"); plt.axvline(sharpe(gross), c="r", ls="--",
            label=f"the single walk-forward number ({sharpe(gross):+.2f})")
plt.xlabel("Sharpe ratio"); plt.legend(fontsize=7)
plt.title("CPCV gives a DISTRIBUTION of backtest outcomes")
plt.tight_layout(); plt.show()
print("Compare the red line -- the one number a single walk-forward backtest")
print("would have given you -- with the spread of the histogram. Reporting the")
print("distribution, and the fraction of paths that are positive, is a")
print("qualitatively better answer than reporting a point estimate.")

# %% [markdown]
# ---
# ## 11. Multiple testing, and the deflated Sharpe ratio
#
# You tried 6 signals in §8. A real research process tries thousands. The
# maximum of many noisy estimates is biased upward, and the bias is large.
#
# ### Corrections for $p$-values
#
# | Method | Controls | Threshold |
# |---|---|---|
# | Bonferroni | family-wise error rate | $\alpha/N$ — very conservative |
# | Holm–Bonferroni | FWER | stepwise, uniformly more powerful |
# | **Benjamini–Hochberg** | false *discovery* rate | reject the largest $k$ with $p_{(k)}\le k\alpha/N$ |
#
# ### For Sharpe ratios: PSR and DSR (Bailey & López de Prado)
#
# **Probabilistic Sharpe Ratio** — the probability the true Sharpe exceeds a
# benchmark $SR^*$, accounting for skew and kurtosis:
#
# $$\mathrm{PSR}(SR^*) = \Phi\!\left(\frac{(\widehat{SR}-SR^*)\sqrt{T-1}}{\sqrt{1-\gamma_3\widehat{SR}+\frac{\gamma_4-1}{4}\widehat{SR}^2}}\right)$$
#
# **Deflated Sharpe Ratio** = PSR evaluated at the $SR^*$ you would *expect to
# see by luck alone* after $N$ trials:
#
# $$SR^* = \sqrt{V}\left[(1-\gamma)\,\Phi^{-1}\!\left(1-\tfrac1N\right) + \gamma\,\Phi^{-1}\!\left(1-\tfrac{1}{Ne}\right)\right]$$
#
# with $V$ the variance of the Sharpes across trials and $\gamma\approx0.5772$
# the Euler–Mascheroni constant. In words: **before believing your best
# backtest, ask what the best of $N$ pure-noise backtests would have looked
# like.**

# %%
EULER = 0.5772156649015329

def psr(returns, sr_benchmark=0.0, periods=252):
    """Probabilistic Sharpe Ratio: P(true SR > benchmark). Inputs annualised."""
    r = np.asarray(returns, float)
    T = len(r)
    sr = r.mean() / r.std(ddof=1)                       # per period
    srb = sr_benchmark / np.sqrt(periods)
    g3, g4 = float(stats.skew(r)), float(stats.kurtosis(r)) + 3.0   # non-excess
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf((sr - srb) * np.sqrt(T - 1) / denom))

def expected_max_sharpe(sr_variance, n_trials, periods=252):
    """E[max Sharpe] under the null of zero true skill, across n_trials."""
    if n_trials < 2:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * math.e))
    return float(np.sqrt(sr_variance) * ((1 - EULER) * z1 + EULER * z2))

def deflated_sharpe(returns, all_trial_sharpes, periods=252):
    """DSR = PSR evaluated at the expected maximum Sharpe from N trials."""
    v = float(np.var(all_trial_sharpes, ddof=1))
    sr_star = expected_max_sharpe(v, len(all_trial_sharpes), periods)
    return psr(returns, sr_star, periods), sr_star

# --- the six signals from section 8, treated as six trials ------------------
trial_sharpes, trial_returns = [], {}
for col, name, sign in SIGNALS:
    d = mk.copy(); d["_sig"] = sign * d[col]
    _, g_, t_, _ = cross_sectional_backtest(d, "_sig")
    trial_sharpes.append(sharpe(g_)); trial_returns[name] = g_
best_name = max(trial_returns, key=lambda k: sharpe(trial_returns[k]))
best_r = trial_returns[best_name]

print(f"6 signals tried. Sharpes: {np.round(trial_sharpes, 3)}")
print(f"variance of trial Sharpes: {np.var(trial_sharpes, ddof=1):.4f}\n")
print(f"best signal: {best_name}, Sharpe {sharpe(best_r):.3f}")
print(f"  PSR(SR* = 0)  = {psr(best_r, 0.0):.4f}   "
      "<- P(true Sharpe > 0), ignoring selection")
dsr, sr_star = deflated_sharpe(best_r, trial_sharpes)
print(f"  E[max SR] from 6 trials of pure noise = {sr_star:.3f}")
print(f"  DSR = PSR(SR* = {sr_star:.3f}) = {dsr:.4f}   <- after the selection haircut")

print(f"\n{'N trials':>10s} {'E[max SR] | noise':>19s} {'DSR of our best':>17s}")
print("-" * 50)
for n in [1, 6, 20, 100, 1000, 10000]:
    s_ = expected_max_sharpe(np.var(trial_sharpes, ddof=1), n)
    print(f"{n:10d} {s_:19.3f} {psr(best_r, s_):17.4f}")
print("\nRead the middle column: with 1,000 trials, the best of a thousand")
print("ZERO-SKILL strategies would show a Sharpe of "
      f"{expected_max_sharpe(np.var(trial_sharpes, ddof=1), 1000):.2f} on this data.")
print(f"Our best real signal has {sharpe(best_r):.2f}. If you searched a thousand ideas")
print("to find it, you have found nothing, and DSR says so explicitly.")

# %%
# and the p-value corrections, on the six IC tests
pvals, names = [], []
for col, name, sign in SIGNALS:
    d = mk.copy(); d["_sig"] = sign * d[col]
    ic, xs, _ = information_coefficients(d, "_sig", "y_ret_fwd1")
    t = ic["IC t-stat"]
    pvals.append(2 * stats.norm.sf(abs(t))); names.append(name)

def benjamini_hochberg(p, alpha=0.05):
    p = np.asarray(p); n = len(p)
    order = np.argsort(p)
    thresh = alpha * (np.arange(1, n + 1)) / n
    passed = p[order] <= thresh
    k = np.where(passed)[0].max() + 1 if passed.any() else 0
    rej = np.zeros(n, bool)
    if k:
        rej[order[:k]] = True
    return rej, thresh

def holm(p, alpha=0.05):
    p = np.asarray(p); n = len(p); order = np.argsort(p)
    rej = np.zeros(n, bool)
    for i, j in enumerate(order):
        if p[j] <= alpha / (n - i):
            rej[j] = True
        else:
            break
    return rej

bh, bh_thresh = benjamini_hochberg(pvals)
mt = pd.DataFrame({"signal": names, "p-value": pvals,
                   "significant @5% (naive)": np.array(pvals) < 0.05,
                   "Bonferroni (p<0.05/6)": np.array(pvals) < 0.05 / 6,
                   "Holm": holm(pvals), "Benjamini-Hochberg": bh}).set_index("signal")
display(mt.round(5))
print(f"Bonferroni threshold for 6 tests: p < {0.05/6:.5f}  "
      f"(|t| > {stats.norm.ppf(1-0.05/12):.2f})")
print(f"naive: {mt['significant @5% (naive)'].sum()} discoveries; "
      f"Bonferroni: {mt['Bonferroni (p<0.05/6)'].sum()}; "
      f"Holm: {mt['Holm'].sum()}; BH: {mt['Benjamini-Hochberg'].sum()}")
print("\nWith only 6 tests the corrections barely bite. With 600 they would")
print("eliminate almost everything -- which is the point. Decide how many")
print("things you are going to try BEFORE you try them, and state the number.")

# %% [markdown]
# ---
# ## 12. The checklist
#
# Before you believe any result — yours or someone else's:
#
# **Data**
# 1. Is every feature point-in-time? (notebook 00 §5 — run the truncation test)
# 2. Is the universe point-in-time, or does it have survivorship bias?
# 3. Are the returns adjusted consistently, and do the target and features use
#    the same timestamps?
#
# **Validation**
# 4. Is the split chronological?
# 5. Are overlapping targets purged, with an embargo at least as long as the
#    target horizon?
# 6. Were the scaler, feature selection and hyperparameters fitted on the
#    training block **only**?
# 7. Do you have a *distribution* of out-of-sample results, not one number?
#
# **Metrics**
# 8. Is every metric quoted next to its baseline (base rate, majority class,
#    training-mean $R^2$)?
# 9. For a forecast: cross-sectional IC, its $t$-statistic, and ICIR — not a
#    pooled correlation.
# 10. For a strategy: turnover, break-even cost, net Sharpe, max drawdown, and
#     the skew of the return distribution.
#
# **Honesty**
# 11. How many configurations did you try? Apply Bonferroni/BH, or DSR for
#     Sharpe ratios.
# 12. Does the result survive in each sub-period, or is it one regime?
# 13. Is the effect economically explicable? (Reversal = paid for providing
#     liquidity. Momentum = slow information diffusion. "The model found it" is
#     not a mechanism.)
# 14. What would make you abandon this? Decide in advance.
#
# ---
# ## Exercises
#
# 1. **Break-even cost as the headline number.** For each of the six signals,
#    compute the break-even cost in bps and rank them by it. How does that
#    ranking compare with ranking by gross Sharpe?
# 2. **Signal decay.** For the 1-day reversal, compute the cross-sectional IC
#    against returns at horizons $h = 1, 2, 3, 5, 10, 21$ days. Plot IC vs $h$.
#    The decay rate tells you the natural holding period — and therefore the
#    turnover you can get away with.
# 3. **Optimal holding period.** Hold the reversal signal for $h$ days (rebalance
#    1/h of the book daily). Plot net Sharpe at 2bps against $h$. Where is the
#    optimum, and does it match the decay in exercise 2?
# 4. **Deflate honestly.** Run 200 *random* signals (permuted features) through
#    the backtest, record their Sharpes, and use that empirical distribution
#    instead of the analytic $E[\max SR]$. How does the DSR change?
# 5. **The Sharpe standard error.** For each signal, bootstrap the daily returns
#    (1,000 resamples) and report a 95% interval on the annual Sharpe. Which
#    signals have intervals excluding 0?
# 6. **Volatility targeting.** Scale each day's positions by
#    $\sigma_{\text{target}}/\hat\sigma_t$ using a 21-day realised vol estimate
#    (the model from notebooks 02–06!). Does risk-managing the signal improve
#    its Sharpe, and what does it do to turnover?
# 7. **Which model wins the actual objective?** Take the vol forecasts from
#    ridge (02), XGBoost (04), the MLP (05) and the LSTM (06), use each to
#    volatility-target the 21-day momentum signal, and rank the models by the
#    resulting **net Sharpe** rather than by MSE. Does the MSE ranking survive?
#    (This is the most realistic exercise in the series: models are means, not
#    ends.)
# 8. **CPCV properly.** Run the §10 CPCV with `n_blocks=8, k_test=2` (28 paths)
#    and compute the *probability of backtest overfitting*: the fraction of
#    paths where the configuration that looked best in-sample underperforms the
#    median out-of-sample.
#
# ---
# **You have reached the end of the core series.** See
# [README.md](README.md) for the appendices: full derivations
# ([A1](A1_derivations.ipynb)) and timed interview drills
# ([A2](A2_interview_drills.ipynb)).
