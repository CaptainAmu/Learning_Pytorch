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
# # 00 · The two datasets, and how to split them without cheating
#
# **Series:** *PyTorch & ML for quant research interviews*
#
# Everything in notebooks 01–07 trains on one of the two datasets built here.
# Run this notebook **first** — it downloads the raw data once, caches it in
# `data/`, engineers features, and writes the two CSVs the rest of the series
# loads.
#
# ## What you will learn
#
# 1. The two datasets and why they were chosen.
# 2. **Look-ahead bias** — the single most common way a quant candidate fails a
#    take-home, and a *point-in-time test* that proves your features are clean.
# 3. Feature engineering on a panel of assets (time-series **and**
#    cross-sectional features).
# 4. What the signal actually looks like: fat tails, volatility clustering,
#    return autocorrelation.
# 5. Why `KFold(shuffle=True)` is wrong for financial data, and what to use
#    instead: **chronological splits, purging and embargo, walk-forward CV**.
# 6. A numerical demonstration of how much a random split inflates your score.
#
# ## Interview framing
#
# If you take one thing from this notebook: at IMC / Jane Street / Optiver, a
# beautiful model on a leaky backtest is worth *less than nothing*, because it
# actively misleads. Candidates who volunteer "here's how I checked for
# look-ahead bias" stand out immediately.

# %%
import os, sys, math, pathlib, warnings, time
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, "src")
import qdata

plt.rcParams.update({"figure.figsize": (10, 3.2), "figure.dpi": 110,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
pd.set_option("display.width", 130, "display.max_columns", 40)

RNG = np.random.default_rng(0)
DATA = pathlib.Path("data"); DATA.mkdir(exist_ok=True)
RAW_CSV = DATA / "market_raw.csv"

print("pandas", pd.__version__, "| numpy", np.__version__)
print("cache dir:", DATA.resolve())

# %% [markdown]
# ---
# ## 1. The two datasets
#
# ### Dataset A — "market panel" (real daily equity/ETF data)
#
# 8 liquid instruments, 2010–2025, daily bars from Yahoo Finance:
#
# | | |
# |---|---|
# | Equity index | `SPY`, `QQQ` |
# | Bonds / gold | `TLT`, `GLD` |
# | Single names | `AAPL`, `MSFT`, `JPM`, `XOM` |
#
# It is a **panel**: many assets × many dates. That gives us both *time-series*
# features (trailing returns, realised vol) and *cross-sectional* features
# (where does this asset rank against its peers today?) — exactly the structure
# of a real equity signal research problem.
#
# Three targets, deliberately chosen to teach different lessons:
#
# | Target | Task | Honest expectation |
# |---|---|---|
# | `y_ret_fwd1` — next-day log return | regression | $R^2 \approx 0.005$. **This is not a bug.** Predicting returns is hard; a real desk is delighted with an information coefficient of 0.03. |
# | `y_vol_fwd21` — realised vol over next 21 days | regression | $R^2 \approx 0.5$. Volatility is *persistent*, so this target actually has structure — useful when we need a regression where the diagnostics have something to bite on. |
# | `y_dir` — sign of next-day return | binary classification | ~53% base rate, and beating it out-of-sample is genuinely hard. |
#
# ### Dataset B — "credit card default" (UCI, 30 000 customers)
#
# 23 features about credit-card clients (limit, demographics, 6 months of
# repayment status / bill amount / payment amount), target = did the client
# default next month. **22.1% positive** → the right place to learn
# precision/recall/F1, ROC-AUC vs PR-AUC, threshold selection and
# `scale_pos_weight`. It is also the dataset where gradient boosting shines.
#
# Bonus: those 6 months of history are *also* a length-6 sequence per customer,
# so notebook 06 can run an RNN and an attention model on non-price data too.

# %% [markdown]
# ---
# ## 2. Look-ahead bias, before we write a single feature
#
# A feature has **look-ahead bias** (a.k.a. leakage) if computing its value for
# time $t$ requires information that was not available at time $t$.
#
# Three ways it sneaks in, all of which I have seen in submitted take-homes:
#
# | Leak | Example | Fix |
# |---|---|---|
# | **Centred windows** | `rolling(21, center=True).mean()` uses 10 future days | only trailing windows |
# | **Global normalisation** | `(x - x.mean()) / x.std()` over the *whole* sample; the mean contains the test set | fit scaler on train only |
# | **Survivorship / adjustment** | using today's index membership or today's split-adjusted prices for a decision made years ago | point-in-time data |
#
# There is a subtler one specific to *targets*: if your target at time $t$ spans
# $[t{+}1, t{+}21]$ (like `y_vol_fwd21`), then a training row at $t$ and a test
# row at $t{+}5$ **overlap**. Their targets share 16 days of data. The test set
# is no longer independent. That is what *purging* and *embargo* fix, in §6.
#
# The reliable defence is a **point-in-time test**: recompute your features
# using only data up to some date $T$, and check they equal the values you got
# from the full history. We do this in §5 and it must match to the last bit.

# %% [markdown]
# ---
# ## 3. Download the raw bars
#
# `auto_adjust=True` gives split- and dividend-adjusted prices. (Note this is
# itself a mild backward-adjustment convention — fine for a tutorial, but on a
# real desk you would use point-in-time unadjusted data plus a corporate-actions
# table.)

# %%
def download_market(tickers=qdata.TICKERS, start="2010-01-01", end="2025-01-01",
                    cache=RAW_CSV, force=False):
    """Download daily bars once and cache them as a long-format CSV."""
    if cache.exists() and not force:
        df = pd.read_csv(cache, parse_dates=["date"])
        print(f"loaded cache {cache}  ->  {df.shape}")
        return df
    import yfinance as yf
    print("downloading from Yahoo Finance ...")
    wide = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    # wide has a MultiIndex column (field, ticker); stack the ticker level to get
    # one row per (date, ticker) -- "long" or "tidy" format.
    df = (wide.stack(level="Ticker", future_stack=True)
              .reset_index()
              .rename(columns=str.lower)
              .sort_values(["ticker", "date"])
              .reset_index(drop=True))
    df.to_csv(cache, index=False)
    print(f"downloaded and cached -> {df.shape}")
    return df

raw = download_market()
raw.head()

# %%
print("rows:", len(raw), "| dates:", raw['date'].nunique(),
      "| tickers:", raw['ticker'].nunique())
print("range:", raw['date'].min().date(), "->", raw['date'].max().date())
print("missing values:", int(raw.isna().sum().sum()))
raw.groupby("ticker")["close"].agg(["count", "first", "last"]).round(2)

# %% [markdown]
# ---
# ## 4. Feature engineering
#
# We work in **log returns** $r_t = \log(P_t) - \log(P_{t-1})$ because they are
# additive across time ($r_{t-4:t} = \sum r_i$), roughly symmetric, and closer
# to normal than simple returns (though still fat-tailed — see §5).
#
# Every feature below is a function of information available **at the close of
# day $t$**. Two rules enforce that:
#
# 1. All `rolling(...)` calls are trailing (pandas' default). Never `center=True`.
# 2. All targets use `.shift(-k)` with $k \ge 1$; **no feature ever uses a
#    negative shift.**
#
# The feature set is a compressed version of what a real cross-sectional equity
# signal library contains:
#
# | Family | Features | Economic story |
# |---|---|---|
# | Reversal | `ret1_lag1`, `ret_2`, `ret_5` | market-makers get paid to absorb flow; short-horizon returns mean-revert |
# | Momentum | `ret_21`, `ret_63`, `mom_252`, `ma_gap_200` | 12-month momentum is one of the oldest documented anomalies |
# | Volatility | `vol_21`, `vol_63`, `vol_ratio`, `range_5` | vol is persistent and clusters (Engle's ARCH) |
# | Liquidity | `volu_z` | abnormal volume marks information arrival |
# | Cross-section | `xs_rank_ret1`, `xs_rank_vol21` | relative, not absolute, is what a market-neutral book trades |

# %%
def add_timeseries_features(df):
    """Per-ticker, trailing-only features. Input must be sorted by date."""
    df = df.sort_values("date").copy()
    df["logp"] = np.log(df["close"])
    r = df["logp"].diff()
    df["ret1"] = r

    # --- trailing cumulative log returns over k days ------------------------
    for k in [2, 5, 10, 21, 63]:
        df[f"ret_{k}"] = r.rolling(k).sum()

    # --- realised volatility and its trend ---------------------------------
    df["vol_21"] = r.rolling(21).std()
    df["vol_63"] = r.rolling(63).std()
    df["vol_ratio"] = df["vol_21"] / df["vol_63"]          # short vs long vol

    # --- momentum / trend ---------------------------------------------------
    df["mom_252"] = r.rolling(252).sum()                    # ~12 months
    df["ma_gap_200"] = df["logp"] - df["logp"].rolling(200).mean()

    # --- intraday range and volume -----------------------------------------
    df["range_5"] = ((df["high"] - df["low"]) / df["close"]).rolling(5).mean()
    lv = np.log(df["volume"].replace(0, np.nan))
    df["volu_z"] = (lv - lv.rolling(21).mean()) / lv.rolling(21).std()

    df["ret1_lag1"] = r          # alias: "yesterday's return", a feature at t

    # --- TARGETS: the only place a negative shift is allowed ---------------
    df["y_ret_fwd1"] = r.shift(-1)                          # return of day t+1
    # realised vol of days t+1 .. t+21, annualised
    df["y_vol_fwd21"] = r.shift(-1).rolling(21).std().shift(-20) * np.sqrt(252)
    return df


panel = raw.groupby("ticker", group_keys=False).apply(add_timeseries_features)
print(panel.shape)
panel[["date", "ticker", "close", "ret1", "vol_21", "y_ret_fwd1", "y_vol_fwd21"]].tail(3)

# %% [markdown]
# ### Cross-sectional features
#
# `groupby("date").rank(pct=True)` gives, for each date, the percentile rank of
# each asset among the 8. This uses **only same-day information across assets**
# — no time leakage. Cross-sectional ranks are the bread and butter of
# market-neutral equity strategies: you go long the top decile and short the
# bottom, so only relative ordering matters.

# %%
panel["xs_rank_ret1"] = panel.groupby("date")["ret1"].rank(pct=True)
panel["xs_rank_vol21"] = panel.groupby("date")["vol_21"].rank(pct=True)
panel["y_dir"] = (panel["y_ret_fwd1"] > 0).astype(float)

FEATS = qdata.MARKET_FEATURES
TARGETS = ["y_ret_fwd1", "y_vol_fwd21", "y_dir"]

before = len(panel)
mk = panel.dropna(subset=FEATS + ["y_ret_fwd1", "y_vol_fwd21"]).reset_index(drop=True)
print(f"dropped {before - len(mk)} rows with NaNs (warm-up of the 252d window "
      f"at the start, and the forward-looking target at the end)")
print(f"market panel: {mk.shape}   {mk['date'].min().date()} -> {mk['date'].max().date()}")
print("base rate P(next-day return > 0) =", round(mk['y_dir'].mean(), 4))

# %% [markdown]
# ---
# ## 5. The point-in-time test
#
# Now the important part. We rebuild the features **as if today were
# 2016-06-30** — i.e. feed the pipeline only the bars up to that date — and
# check that every feature value on the overlapping dates is *identical* to
# what the full-history pipeline produced.
#
# Two things must match, and people usually only check the first:
#
# 1. the **values** on rows where both versions are defined, and
# 2. the **NaN pattern** — if the full-history run can compute a number where
#    the real-time run cannot, that number required the future. A naive
#    `(a - b).abs().max()` silently skips `NaN - NaN` and reports a clean bill
#    of health, which is exactly how leaks survive code review.

# %%
def point_in_time_report(full, trunc, cols, key=("date", "ticker"), name=""):
    """Compare a full-history feature build against a truncated (real-time) one.

    Returns (max_abs_diff, n_value_mismatch, n_nan_pattern_mismatch).
    """
    key = list(key)
    a = full.set_index(key)[cols].sort_index()
    b = trunc.set_index(key)[cols].sort_index()
    a, b = a.align(b, join="inner", axis=0)

    nan_mismatch = int((a.isna() ^ b.isna()).to_numpy().sum())   # XOR: one NaN, one not
    d = (a - b).abs().to_numpy()
    d = np.where(np.isnan(d), 0.0, d)          # NaN-vs-NaN counts as agreement
    max_diff, n_diff = float(d.max()) if d.size else 0.0, int((d > 0).sum())

    print(f"{name}: compared {len(a):,} rows x {len(cols)} column(s)")
    print(f"  max |full - point_in_time| = {max_diff:.3e}   "
          f"({n_diff} values differ)")
    print(f"  NaN-pattern mismatches     = {nan_mismatch}   "
          f"(full-history knows a value the real-time build cannot)")
    return max_diff, n_diff, nan_mismatch


CUT = pd.Timestamp("2016-06-30")

def build_features(bars):
    out = bars.groupby("ticker", group_keys=False).apply(add_timeseries_features)
    out["xs_rank_ret1"] = out.groupby("date")["ret1"].rank(pct=True)
    out["xs_rank_vol21"] = out.groupby("date")["vol_21"].rank(pct=True)
    return out

truncated = build_features(raw[raw["date"] <= CUT])

md, nd, nn = point_in_time_report(panel[panel["date"] <= CUT], truncated, FEATS,
                                  name="our feature set")
assert md == 0.0 and nn == 0, "LOOK-AHEAD BIAS DETECTED in the feature pipeline"
print("\nPASS: features are point-in-time clean")

# %% [markdown]
# ### Two deliberately broken features, so you can watch the test fire
#
# **Leak A — global normalisation.** `(x - x.mean()) / x.std()` over the whole
# sample. The mean and std contain the test set, so *every single row* is
# contaminated. This is the most common leak in submitted take-homes, and note
# that it produces no NaNs and no obvious symptom — only the value check finds
# it.
#
# **Leak B — a centred window.** `rolling(21, center=True)` reaches 10 days
# into the future. Its signature is different and instructive: on rows far from
# the boundary the values agree exactly, and the leak shows up *only* as a NaN
# mismatch — the real-time build physically cannot produce a number that the
# full-history build happily prints.

# %%
def leaky_features(bars):
    out = []
    for tk, df in bars.groupby("ticker"):
        df = df.sort_values("date").copy()
        r = np.log(df["close"]).diff()
        # Leak A: normalise using statistics of the entire available sample
        df["leak_global_z"] = (r - r.mean()) / r.std()
        # Leak B: a centred rolling window peeks 10 days ahead
        df["leak_centred_vol"] = r.rolling(21, center=True).std()
        out.append(df)
    return pd.concat(out)

bad_full = leaky_features(raw)
bad_trunc = leaky_features(raw[raw["date"] <= CUT])
LEAKS = ["leak_global_z", "leak_centred_vol"]

for col in LEAKS:
    point_in_time_report(bad_full[bad_full["date"] <= CUT], bad_trunc, [col],
                         name=f"\n{col}")

md, nd, nn = point_in_time_report(bad_full[bad_full["date"] <= CUT], bad_trunc,
                                  LEAKS, name="\nboth leaks together")
assert md > 0 or nn > 0
print("\n-> the test correctly flags both. Put this assertion in your CI and")
print("   in the first cell of every take-home you submit.")

# %% [markdown]
# ## 6. What the data actually looks like
#
# Four stylised facts of asset returns you should be able to state in an
# interview, each with the plot that shows it.

# %%
spy = mk[mk["ticker"] == "SPY"].set_index("date")
fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))

# (1) fat tails: returns are NOT normal
r = spy["ret1"].dropna()
z = (r - r.mean()) / r.std()
ax[0].hist(z, bins=120, density=True, alpha=0.7, label="SPY daily (standardised)")
xs = np.linspace(-8, 8, 400)
ax[0].plot(xs, np.exp(-xs**2 / 2) / np.sqrt(2 * np.pi), "r", lw=1.5, label="N(0,1)")
ax[0].set_yscale("log"); ax[0].set_ylim(1e-4, 1)
ax[0].set_title(f"(1) fat tails: kurtosis={r.kurt():.1f} vs 0 for normal")
ax[0].legend(fontsize=7)

# (2) volatility clustering
ax[1].plot(spy.index, spy["ret1"], lw=0.4)
ax[1].set_title("(2) volatility clustering: big moves cluster")

# (3) autocorrelation of r vs |r|
def acf(x, nlags=40):
    x = np.asarray(x, float); x = x - x.mean()
    denom = (x * x).sum()
    return np.array([1.0] + [(x[:-k] * x[k:]).sum() / denom for k in range(1, nlags + 1)])

lags = np.arange(41)
ci = 1.96 / np.sqrt(len(r))
ax[2].bar(lags - 0.2, acf(r), width=0.4, label="returns")
ax[2].bar(lags + 0.2, acf(r.abs()), width=0.4, label="|returns|")
ax[2].axhline(ci, ls="--", c="k", lw=0.8); ax[2].axhline(-ci, ls="--", c="k", lw=0.8)
ax[2].set_xlim(0.5, 40); ax[2].set_ylim(-0.15, 0.45)
ax[2].set_title("(3) returns ~unpredictable, |returns| persistent")
ax[2].legend(fontsize=7)
plt.tight_layout(); plt.show()

print("Interview answer: returns have ~zero autocorrelation (markets are close")
print("to efficient at the daily horizon) but |returns| has autocorrelation")
print("decaying slowly over months -- volatility is forecastable, direction is")
print("barely. That asymmetry is why vol trading is a business.")

# %% [markdown]
# ### (4) How much signal is in each target?
#
# The single most useful table in the whole notebook. Correlations of every
# feature with every target, computed on the training era only.

# %%
train_era = mk[mk["date"] <= "2019-12-31"]
corr = pd.DataFrame({t: train_era[FEATS].corrwith(train_era[t]) for t in TARGETS})
display(corr.style.background_gradient(cmap="RdBu_r", vmin=-0.7, vmax=0.7)
            .format("{:+.3f}").set_caption("feature-target correlation (train era only)"))

print(f"\nmax |corr| with next-day return : {corr['y_ret_fwd1'].abs().max():.4f}"
      f"   -> implies R^2 ~ {corr['y_ret_fwd1'].abs().max()**2:.5f}")
print(f"max |corr| with next-21d vol    : {corr['y_vol_fwd21'].abs().max():.4f}"
      f"   -> implies R^2 ~ {corr['y_vol_fwd21'].abs().max()**2:.4f}")

# %% [markdown]
# Read that table carefully — it is the honest picture of the job:
#
# * The strongest return predictor is short-term reversal — `ret1_lag1` /
#   `ret_2` / `ret_5`, correlation around **−0.05** on the training era (about
#   −0.07 over the full sample): yesterday's *up* move slightly predicts
#   today's *down* move.
#   That effect is real — it is the compensation earned by liquidity
#   providers. A correlation of 0.05 gives $R^2 \approx 0.0025$.
#   Traded on thousands of names with proper risk management, that is a
#   business. Presented as "my model explains 0.5% of variance", it sounds like
#   failure. **Both statements are true; know which one to say.**
# * `range_5` and `vol_21` correlate about **+0.6** with future vol. Volatility
#   is the forecastable part of the market.
#
# A candidate who reports $R^2 = 0.4$ on next-day returns has a bug, not a
# strategy. Internalise the order of magnitude.

# %% [markdown]
# ---
# ## 7. Splitting: why `KFold(shuffle=True)` is malpractice here
#
# ### The three problems with a random split on time-series data
#
# 1. **Temporal leakage.** A random split trains on 2023 and tests on 2015. Your
#    model has seen the future. Any real deployment has not.
# 2. **Overlapping targets.** `y_vol_fwd21` at date $t$ and at date $t{+}3$
#    share 18 of their 21 days. Train on one, test on the other, and you are
#    testing on data you trained on.
# 3. **Cross-sectional contamination.** On a single date, all 8 tickers move
#    together (market beta). Put SPY's 2020-03-16 row in train and QQQ's
#    2020-03-16 row in test and the test row is nearly a copy.
#
# ### The fixes
#
# * **Chronological split**: train on the past, test on the future. Always.
# * **Purge**: drop training rows whose *target window* overlaps the test
#   period.
# * **Embargo**: additionally drop a gap of $h$ observations after the training
#   cut, where $h$ is the target horizon (21 days for us). Purging + embargo is
#   from Marcos López de Prado's *Advances in Financial Machine Learning* — worth
#   name-dropping in an interview.
# * **Walk-forward CV**: repeat the chronological split at several cut points to
#   get an error bar instead of a single number.
#
# ```
#  |---------- train ----------|  embargo  |--- test ---|         fold 1
#  |------------- train -------------------|  embargo   |--- test ---|   fold 2
# ```
#
# ### Let us measure the damage

# %%
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()

X = mk[FEATS].to_numpy(np.float64)
y = mk["y_vol_fwd21"].to_numpy(np.float64)     # the 21-day overlapping target
dates = mk["date"].to_numpy()

# (a) random 5-fold -- the WRONG way
rand_scores = []
for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
    mu, sd = X[tr].mean(0), X[tr].std(0)
    m = Ridge(alpha=1.0).fit((X[tr] - mu) / sd, y[tr])
    rand_scores.append(r2(y[te], m.predict((X[te] - mu) / sd)))

# (b) walk-forward with embargo -- the RIGHT way
wf_scores = []
for tr, te in qdata.walk_forward_splits(mk, n_folds=5, embargo=21):
    mu, sd = X[tr].mean(0), X[tr].std(0)
    m = Ridge(alpha=1.0).fit((X[tr] - mu) / sd, y[tr])
    wf_scores.append(r2(y[te], m.predict((X[te] - mu) / sd)))

print(f"random 5-fold      R^2 = {np.mean(rand_scores):.4f}  (folds: "
      f"{np.round(rand_scores,3)})")
print(f"walk-forward       R^2 = {np.mean(wf_scores):.4f}  (folds: "
      f"{np.round(wf_scores,3)})")
print(f"\noptimism from the wrong split: "
      f"{np.mean(rand_scores) - np.mean(wf_scores):+.4f} R^2")
print("Note also the spread across walk-forward folds -- that variation is real")
print("information about regime dependence that a random split averages away.")

# %%
print("chronological train/valid/test split with a 21-day embargo:\n")
tr, va, te = qdata.time_split(mk)
for name, part in [("train", tr), ("valid", va), ("test", te)]:
    print(f"{name:6s} {len(part):6,d} rows   "
          f"{pd.to_datetime(part['date']).min().date()} -> "
          f"{pd.to_datetime(part['date']).max().date()}")

print("\nwalk-forward folds:\n")
for i, (a, b) in enumerate(qdata.walk_forward_splits(mk, n_folds=5, embargo=21), 1):
    print(f"fold {i}: train {len(a):6,d} rows (to {pd.to_datetime(dates[a]).max().date()})"
          f"   test {len(b):5,d} rows "
          f"({pd.to_datetime(dates[b]).min().date()} -> {pd.to_datetime(dates[b]).max().date()})")

# %% [markdown]
# ---
# ## 8. Dataset B: credit card default
#
# Source: *default of credit card clients* (Yeh & Lien 2009), 30 000 Taiwanese
# credit-card customers, fetched from OpenML. Columns:
#
# | Column | Meaning |
# |---|---|
# | `LIMIT_BAL` | credit limit (NT$) |
# | `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` | demographics |
# | `PAY_STAT_1..6` | repayment status months 1..6 (−1 = paid duly, 1..8 = months of delay) |
# | `BILL_AMT1..6` | bill statement amount, months 1..6 |
# | `PAY_AMT1..6` | amount actually paid, months 1..6 |
# | `default` | **target**: 1 if the client defaulted the following month |
#
# Here the split *can* be random (customers are exchangeable, not a time
# series), but it must be **stratified** so both halves keep the 22% positive
# rate.

# %%
def build_credit(cache=qdata.CREDIT_CSV, force=False):
    if cache.exists() and not force:
        df = pd.read_csv(cache)
        print(f"loaded cache {cache} -> {df.shape}")
        return df
    from sklearn.datasets import fetch_openml
    print("fetching from OpenML ...")
    d = fetch_openml(data_id=42477, as_frame=True)
    X = d.data.copy()
    X.columns = (["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
                 + [f"PAY_STAT_{i}" for i in range(1, 7)]
                 + [f"BILL_AMT{i}" for i in range(1, 7)]
                 + [f"PAY_AMT{i}" for i in range(1, 7)])
    X = X.astype(np.float64)
    X["default"] = d.target.astype(int)
    X.to_csv(cache, index=False)
    print(f"fetched and cached -> {X.shape}")
    return X

cr = build_credit()
print("\nclass balance:")
print(cr["default"].value_counts().rename({0: "no default", 1: "default"}))
print(f"positive rate = {cr['default'].mean():.4f}")
cr.head(3)

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))

# default rate by most recent repayment status -- the dominant feature
g = cr.groupby("PAY_STAT_1")["default"].agg(["mean", "size"])
g = g[g["size"] >= 50]
ax[0].bar(g.index.astype(str), g["mean"], color="tab:red", alpha=0.8)
ax[0].axhline(cr["default"].mean(), ls="--", c="k", lw=1)
ax[0].set_title("default rate by PAY_STAT_1\n(-1=paid duly, k=k months late)")
ax[0].set_xlabel("repayment status")

# credit limit distribution by class
for k, lbl in [(0, "no default"), (1, "default")]:
    ax[1].hist(np.log10(cr.loc[cr["default"] == k, "LIMIT_BAL"]), bins=40,
               density=True, alpha=0.55, label=lbl)
ax[1].set_title("log10 credit limit by class"); ax[1].legend(fontsize=7)

# utilisation: bill / limit
util = (cr["BILL_AMT1"] / cr["LIMIT_BAL"]).clip(-0.5, 2)
for k, lbl in [(0, "no default"), (1, "default")]:
    ax[2].hist(util[cr["default"] == k], bins=50, density=True, alpha=0.55, label=lbl)
ax[2].set_title("utilisation = BILL_AMT1 / LIMIT_BAL"); ax[2].legend(fontsize=7)
plt.tight_layout(); plt.show()

print("Note how strong PAY_STAT_1 is: default rate goes from ~7% for clients")
print("who paid duly to >50% for those 2+ months late. Compare with the market")
print("panel, where the best feature had |corr| = 0.07. Different worlds --")
print("and a good reminder that 'my model got 82% accuracy' means nothing")
print("until you know the base rate (here: 78%).")

# %% [markdown]
# ---
# ## 9. Write the caches
#
# From here on, every notebook starts with
#
# ```python
# import sys; sys.path.insert(0, "src")
# import qdata
# mk = qdata.load_market()      # or qdata.load_credit()
# ```

# %%
cols = (["date", "ticker", "close", "volume", "ret1"] + FEATS + TARGETS)
mk[cols].to_csv(qdata.MARKET_CSV, index=False)
print(f"wrote {qdata.MARKET_CSV}  ({os.path.getsize(qdata.MARKET_CSV)/1e6:.1f} MB, {len(mk)} rows)")
print(f"wrote {qdata.CREDIT_CSV}  ({os.path.getsize(qdata.CREDIT_CSV)/1e6:.1f} MB, {len(cr)} rows)")

# verify the loaders round-trip
m2, c2 = qdata.load_market(), qdata.load_credit()
assert len(m2) == len(mk) and len(c2) == len(cr)
Xw, yw, dw, tw = qdata.make_windows(m2[m2["ticker"].isin(["SPY", "AAPL"])],
                                    FEATS, "y_ret_fwd1", window=60)
print(f"\nsequence view for RNN/attention: X {Xw.shape} (N, T, F), y {yw.shape}")
print("loaders OK -- notebooks 01-07 are ready to run")

# %% [markdown]
# ---
# ## 10. Exercises
#
# 1. **Add a feature, keep it clean.** Add a 14-day RSI or a Bollinger-band
#    z-score $(P_t - \mathrm{MA}_{20})/\sigma_{20}$ to
#    `add_timeseries_features`, then re-run the §5 point-in-time test. It must
#    still print `max |diff| = 0`.
# 2. **Break it on purpose.** Add `df["cheat"] = r.shift(-1).rolling(5).mean()`
#    and confirm the assertion fires. Then fit a Ridge with `cheat` included and
#    look at the $R^2$ — this is what a leaked backtest looks like from the
#    inside, and why "too good" is a red flag, not a cause for celebration.
# 3. **How big must the embargo be?** Re-run the §7 comparison with
#    `embargo=0`, `5`, `21`, `63` on `y_vol_fwd21`. Plot $R^2$ vs embargo. Where
#    does it plateau, and does that match the 21-day target horizon?
# 4. **Cross-sectional contamination.** Split by *date* vs split by *row*
#    (random over the 28k rows) on `y_ret_fwd1`. Both are "random", but only one
#    puts SPY and QQQ from the same day on opposite sides. Quantify the gap.
# 5. **Base rates.** For the credit data, what accuracy does the constant
#    predictor "never defaults" achieve? What are its precision, recall and F1
#    on the positive class? (This is the number every classification result in
#    notebook 03 must be compared against.)
#
# ---
# **Next:** [01 · Tensors, autograd and Einstein summation](01_tensors_and_einsum.ipynb)
