"""Shared data helpers for the Learning_Pytorch tutorial series.

Notebook 00 builds the cached CSVs in data/; every other notebook loads them
through this module.  Deliberately thin: model code, metric code and training
loops stay explicit inside the notebooks, because that is the part you are
supposed to be learning.

Typical use inside a notebook:

    import sys; sys.path.insert(0, "src")
    import qdata
    mk = qdata.load_market()
    tr, va, te = qdata.time_split(mk)
    Xtr, ytr = qdata.make_xy(tr, qdata.MARKET_FEATURES, "y_ret_fwd1")
"""
from __future__ import annotations

import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

MARKET_CSV = DATA / "market_panel.csv"
CREDIT_CSV = DATA / "credit_default.csv"

# ---------------------------------------------------------------- market panel
TICKERS = ["SPY", "QQQ", "TLT", "GLD", "AAPL", "MSFT", "JPM", "XOM"]

#: Every feature is computed from information available at the close of day t.
MARKET_FEATURES = [
    "ret1_lag1",       # yesterday's return  (short-term reversal)
    "ret_2", "ret_5", "ret_10", "ret_21", "ret_63",   # trailing cum. returns
    "vol_21", "vol_63", "vol_ratio",                  # realised vol, vol trend
    "mom_252",         # 12-month momentum
    "ma_gap_200",      # log price minus 200d moving average
    "range_5",         # mean (high-low)/close over 5d
    "volu_z",          # log-volume z-score
    "xs_rank_ret1",    # cross-sectional rank of ret1 on that date
    "xs_rank_vol21",   # cross-sectional rank of vol_21 on that date
]

MARKET_TARGETS = {
    "y_ret_fwd1": "regression: next-day log return (near-zero R^2 by nature)",
    "y_vol_fwd21": "regression: realised vol of the next 21 days, annualised",
    "y_dir": "binary classification: 1 if next-day return > 0",
}

# ------------------------------------------------------------- credit defaults
CREDIT_NUMERIC = (
    ["LIMIT_BAL", "AGE"]
    + [f"PAY_STAT_{i}" for i in range(1, 7)]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
)
CREDIT_CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE"]
CREDIT_FEATURES = CREDIT_NUMERIC + CREDIT_CATEGORICAL
CREDIT_TARGET = "default"

#: The credit file also hides a length-6 sequence per customer: months 1..6 of
#: (repayment status, bill amount, payment amount).  Used in notebook 06.
CREDIT_SEQ_TRIPLETS = [
    [f"PAY_STAT_{i}" for i in range(6, 0, -1)],   # oldest month first
    [f"BILL_AMT{i}" for i in range(6, 0, -1)],
    [f"PAY_AMT{i}" for i in range(6, 0, -1)],
]


def load_market() -> pd.DataFrame:
    if not MARKET_CSV.exists():
        raise FileNotFoundError(f"{MARKET_CSV} missing -- run notebook 00 first.")
    df = pd.read_csv(MARKET_CSV, parse_dates=["date"])
    return df.sort_values(["date", "ticker"]).reset_index(drop=True)


def load_credit() -> pd.DataFrame:
    if not CREDIT_CSV.exists():
        raise FileNotFoundError(f"{CREDIT_CSV} missing -- run notebook 00 first.")
    return pd.read_csv(CREDIT_CSV)


# ------------------------------------------------------------------- splitting
def time_split(df, train_end="2019-12-31", valid_end="2021-12-31", embargo=21):
    """Chronological train/validation/test split with an embargo gap.

    The embargo drops `embargo` trading days immediately after each cut so that
    a training row whose target window extends past the cut cannot leak into
    validation.  Returns three DataFrames.
    """
    d = pd.to_datetime(df["date"])
    train_end, valid_end = pd.Timestamp(train_end), pd.Timestamp(valid_end)
    dates = np.sort(np.unique(d.to_numpy()))          # datetime64[ns], sorted

    def shift_by(cut, k):
        idx = int(np.searchsorted(dates, np.datetime64(cut)))
        return dates[min(idx + k, len(dates) - 1)]

    tr = df[d <= train_end]
    va = df[(d >= shift_by(train_end, embargo)) & (d <= valid_end)]
    te = df[d >= shift_by(valid_end, embargo)]
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


def walk_forward_splits(df, n_folds=5, embargo=21, min_train_frac=0.4):
    """Expanding-window walk-forward CV. Yields (train_idx, test_idx) arrays."""
    d = pd.to_datetime(df["date"]).values
    dates = np.sort(np.unique(d))
    start = int(len(dates) * min_train_frac)
    edges = np.linspace(start, len(dates), n_folds + 1).astype(int)
    for i in range(n_folds):
        tr_end = dates[edges[i] - 1]
        te_lo = dates[min(edges[i] - 1 + embargo, len(dates) - 1)]
        te_hi = dates[edges[i + 1] - 1]
        tr_idx = np.where(d <= tr_end)[0]
        te_idx = np.where((d >= te_lo) & (d <= te_hi))[0]
        if len(te_idx):
            yield tr_idx, te_idx


# ------------------------------------------------------------------- tensorise
def make_xy(df, features, target, dtype=np.float32):
    X = df[features].to_numpy(dtype=dtype)
    y = df[target].to_numpy(dtype=dtype)
    return X, y


def standardize(X_train, *others, eps=1e-8):
    """Fit mean/std on the training block only, then apply to every block."""
    mu = X_train.mean(0, keepdims=True)
    sd = X_train.std(0, keepdims=True) + eps
    out = [(X_train - mu) / sd] + [(X - mu) / sd for X in others]
    return (*out, mu, sd)


def make_windows(df, features, target, window=60, ticker_col="ticker"):
    """Per-ticker rolling windows -> (N, window, F) sequences aligned to target.

    Windows never straddle two tickers, and the target at position i is the
    target of the *last* row in that window, so no future information enters X.
    """
    Xs, ys, dates, tks = [], [], [], []
    for tk, g in df.groupby(ticker_col, sort=True):
        g = g.sort_values("date")
        F = g[features].to_numpy(np.float32)
        y = g[target].to_numpy(np.float32)
        dt = pd.to_datetime(g["date"]).to_numpy()
        n = len(g) - window + 1
        if n <= 0:
            continue
        idx = np.arange(window)[None, :] + np.arange(n)[:, None]
        Xs.append(F[idx])
        ys.append(y[window - 1:])
        dates.append(dt[window - 1:])
        tks.append(np.full(n, tk))
    return (np.concatenate(Xs), np.concatenate(ys),
            np.concatenate(dates), np.concatenate(tks))


# ------------------------------------------------- credit feature engineering
# Built and explained in notebook 03; reused by notebooks 04-06 so that every
# model is compared on exactly the same design matrix.
def credit_features(df):
    """Raw credit columns -> a model-ready design DataFrame.

    Adds domain features (utilisation, payment ratios, delinquency counts),
    signed-log transforms of the money columns, and one-hot dummies with rare
    categories grouped. Returns (DataFrame, list_of_column_names).
    """
    d = df.copy()
    out = pd.DataFrame(index=d.index)

    slog = lambda x: np.sign(x) * np.log1p(np.abs(x))     # handles negatives and 0

    out["log_limit"] = np.log(d["LIMIT_BAL"])
    out["age"] = d["AGE"]

    # repayment status: -1/-2 = paid duly or no use, k>0 = k months late
    pay = d[[f"PAY_STAT_{i}" for i in range(1, 7)]]
    out["pay_stat_1"] = pay["PAY_STAT_1"]
    out["pay_stat_mean"] = pay.mean(axis=1)
    out["pay_stat_max"] = pay.max(axis=1)
    out["n_months_late"] = (pay > 0).sum(axis=1)
    # NOTE: no n_months_duly -- it equals 6 - n_months_late, an exact linear
    # dependency that would make the design matrix rank-deficient.
    out["pay_stat_trend"] = pay["PAY_STAT_1"] - pay["PAY_STAT_6"]   # getting worse?

    bill = d[[f"BILL_AMT{i}" for i in range(1, 7)]]
    amt = d[[f"PAY_AMT{i}" for i in range(1, 7)]]
    for i in range(1, 7):
        out[f"log_bill{i}"] = slog(d[f"BILL_AMT{i}"])
        out[f"log_pay{i}"] = slog(d[f"PAY_AMT{i}"])

    out["utilisation"] = d["BILL_AMT1"] / d["LIMIT_BAL"]
    out["utilisation_mean"] = bill.mean(axis=1) / d["LIMIT_BAL"]
    out["bill_trend"] = (d["BILL_AMT1"] - d["BILL_AMT6"]) / d["LIMIT_BAL"]
    # what fraction of last month's bill did they actually pay?
    out["pay_ratio"] = d["PAY_AMT1"] / d["BILL_AMT2"].clip(lower=1)
    out["pay_ratio_mean"] = (amt.to_numpy().sum(1) /
                             bill.to_numpy()[:, 1:].sum(1).clip(1))
    out["n_zero_pay"] = (amt == 0).sum(axis=1)

    # categoricals: group the rare / undocumented levels, then one-hot
    edu = d["EDUCATION"].where(d["EDUCATION"].isin([1, 2, 3]), 4)   # 4 = other
    mar = d["MARRIAGE"].where(d["MARRIAGE"].isin([1, 2]), 3)        # 3 = other
    out["is_female"] = (d["SEX"] == 2).astype(float)
    # One-hot with a REFERENCE LEVEL dropped (K-1 dummies, not K): keeping all
    # K makes them sum to the intercept column -- the "dummy variable trap".
    # Reference levels: education = "other", marital status = "other".
    for lv, nm in [(1, "grad"), (2, "univ"), (3, "highschool")]:
        out[f"edu_{nm}"] = (edu == lv).astype(float)
    for lv, nm in [(1, "married"), (2, "single")]:
        out[f"marr_{nm}"] = (mar == lv).astype(float)

    out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out.astype(np.float64), list(out.columns)


def credit_splits(test_size=0.2, valid_size=0.2, seed=0, engineered=True):
    """Stratified train/valid/test split of the credit data.

    Customers are exchangeable (this is not a time series), so a random split
    is legitimate here -- but it must be STRATIFIED to preserve the 22%
    positive rate in every block.
    """
    from sklearn.model_selection import train_test_split
    df = load_credit()
    y = df[CREDIT_TARGET].to_numpy(np.int64)
    X, names = credit_features(df) if engineered else (df[CREDIT_FEATURES], CREDIT_FEATURES)
    X = X.to_numpy(np.float64)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tr, y_tr, test_size=valid_size, random_state=seed, stratify=y_tr)
    return dict(X_train=X_tr, y_train=y_tr, X_valid=X_va, y_valid=y_va,
                X_test=X_te, y_test=y_te, names=names)
