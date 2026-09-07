# PyTorch & ML for quant research interviews

A ten-notebook course built around two real datasets. Every model is
implemented **from scratch first**, then verified against the reference
library — usually to 7–15 decimal places — and then trained and evaluated with
the metrics a trading desk actually uses.

Written for someone preparing for quant researcher interviews (IMC, Jane
Street, Optiver, and similar). It assumes you can write Python and NumPy and
have seen calculus and linear algebra; it does **not** assume prior PyTorch.

All notebooks are saved **with their outputs**, so you can read them straight
through without running anything.

---

## The two datasets

Both are built and cached by notebook 00. Nothing else downloads anything.

| | Dataset A — "market panel" | Dataset B — "credit default" |
|---|---|---|
| Source | Yahoo Finance via `yfinance` | UCI *default of credit card clients* via OpenML (id 42477) |
| Shape | 28,008 rows = 8 instruments × ~3,500 days | 30,000 customers × 23 raw features |
| Instruments | SPY, QQQ, TLT, GLD, AAPL, MSFT, JPM, XOM (2011–2024) | — |
| Features | 15 engineered: trailing returns, realised vol, momentum, volume z-score, cross-sectional ranks | 31 engineered: utilisation, payment ratios, delinquency counts, signed-log amounts, one-hot demographics |
| Targets | `y_ret_fwd1` (next-day return), `y_vol_fwd21` (21-day realised vol), `y_dir` (sign) | `default` — 22.1% positive |
| Teaches | look-ahead bias, purged splits, weak signals, overlapping targets, sequences | class imbalance, precision/recall/F1, calibration, tree models |

The credit data's 6 months of bill/payment history is *also* a length-6
sequence per customer, so notebook 06 has a non-price sequence example too.

---

## Reading order

| # | Notebook | Runtime | Covers |
|---|---|---|---|
| 00 | [Data and splits](00_data_and_splits.ipynb) | ~40 s first run, 5 s after | Both datasets, feature engineering, **look-ahead bias and the point-in-time test**, purging, embargo, walk-forward CV |
| 01 | [Tensors, autograd and einsum](01_tensors_and_einsum.ipynb) | 5 s | dtype/device, **broadcasting**, `view` vs `reshape` and strides, reductions, autograd mechanics, **`einsum`**, `torch.linalg`, performance |
| 02 | [Linear regression and statistics](02_linear_regression_and_statistics.ipynb) | 55 s | OLS three ways, **standard errors, $t$, $p$, CIs, $R^2$, $F$-tests**, residual diagnostics, **White and Newey–West**, VIF, prediction intervals, ridge/lasso/elastic net, bias–variance, multiple testing |
| 03 | [Logistic regression](03_logistic_regression.ipynb) | 80 s | MLE derivation, gradient/Hessian, **why log loss not MSE**, Newton/IRLS, $z$-stats and LR tests, **the full metric zoo**, imbalance, thresholds from a cost matrix, **calibration**, softmax |
| 04 | [Trees and boosting](04_trees_and_boosting.ipynb) | 3 min | **CART from scratch**, impurity and the greedy split search, pruning, **trees cannot extrapolate**, random forests and the decorrelation formula, permutation importance, **gradient boosting from scratch**, **XGBoost's exact algorithm reproduced to 1e-7**, monotone constraints, missing values |
| 05 | [Multilayer perceptrons](05_mlp.ipynb) | 4 min | `nn.Module`, activations, **initialisation derived**, DataLoader, **the training loop**, optimisers (SGD→AdamW), LR schedules and the LR finder, dropout/BatchNorm/LayerNorm, diagnostics, embeddings, AMP, **seed variance** |
| 06 | [RNNs and attention](06_rnn_and_attention.ipynb) | 3 min | RNN/LSTM/GRU cells **from scratch, matched to `nn.*` to 1e-7**, BPTT and vanishing gradients measured, clipping, **attention from scratch**, multi-head, positional encoding, the transformer block, complexity, **LSTM vs transformer head to head**, KV cache |
| 07 | [Evaluation and quant metrics](07_evaluation_and_quant_metrics.ipynb) | 25 s | Every regression and classification metric with its baseline, Brier decomposition, **information coefficient**, Sharpe and its standard error, drawdown, **turnover and transaction costs**, a full cross-sectional backtest, **combinatorial purged CV**, **deflated Sharpe ratio**, the checklist |
| A1 | [Derivations](A1_derivations.ipynb) | 25 s | 20 derivations — OLS, Gauss–Markov, $t$/$F$ distribution theory, FWL, ridge/lasso, bias–variance, logistic, IRLS, softmax, impurity, **the XGBoost gain formula**, backprop, attention backward, the LSTM path, $\sqrt{d_k}$, Sharpe↔$t$, Newey–West. **53 numerical checks, all passing.** |
| A2 | [Interview drills](A2_interview_drills.ipynb) | 7 s | **48 timed verbal questions** with collapsed answers, plus 6 self-verifying live-coding tasks |

Suggested pace: 00–01 in one sitting, then one notebook per session, then A2 as
a cold self-test 48 hours after finishing. A1 is a reference to dip into, not to
read linearly.

---

## What the data actually said

The course reports what it measured, including where the measurement
contradicted the expected answer. These are the findings worth internalising:

| Finding | Where |
|---|---|
| The strongest single predictor of next-day return has \|corr\| ≈ **0.05**; the 15-feature model gets **$R^2 = 0.0044$** — with an $F$-test $p$-value of $5\times10^{-11}$. Both statements are true at once. | 00 §6, 02 §11 |
| A random 5-fold split reports $R^2 = 0.469$ where purged walk-forward gives **0.337**. That 0.13 is pure optimism. | 00 §7 |
| Newey–West standard errors on a 21-day overlapping target inflate SEs by **2.3×**; one coefficient goes from $t=-4.9$ to $t=-1.8$. | 02 §7 |
| **A plain ridge regression beats tuned XGBoost, a tuned MLP and an LSTM** at forecasting realised volatility. Knowing when *not* to reach for the flexible model is the skill. | 04 §11, 05 §10, 06 §10 |
| On credit default, XGBoost beats the MLP by **0.0008 AUC** — smaller than the MLP's own **0.0022** seed-to-seed range. The real argument for GBDTs on tabular data is engineering cost, not accuracy. | 05 §10, §12 |
| Four model classes (logistic, MLP, LSTM, transformer) all fail to beat the base rate out-of-sample on next-day **direction**. That consistency is the evidence. | 03 §12, 05 §10, 06 §10 |
| Given **only raw returns**, an LSTM reaches 99% of the $R^2$ that hand-engineered volatility features achieve — while ridge on the same raw lags gets $R^2 = -0.085$. This is the argument for sequence models, and it is about representation learning. | 06 §10 |
| A signal with a **significant IC ($t=2.8$)** and gross Sharpe 0.49 breaks even at **1.57 bps** and is dead at 2. A signal with a quarter of the Sharpe survives past 10 bps because it trades 15× less. | 07 §8 |
| **Pooled IC $= +0.027$, cross-sectional IC $= -0.007$** — opposite signs, same forecast. Always report the cross-sectional one. | 07 §5 |
| The best of **1,000 zero-skill** backtests on this data would show a Sharpe of **1.10**. | 07 §11 |
| Informative missingness is worth **+0.021 AUC** — deleting data made the model better. Mean imputation ties native NaN handling (the constant leaves a learnable fingerprint); *random* imputation destroys the signal. | 04 §10 |
| A trained transformer's attention converged on a **near-uniform average** (entropy 3.681 vs $\log 40 = 3.689$) — i.e. it rediscovered the realised-volatility estimator. | 06 §11 |

---

## Setup

These notebooks declare the kernel **`torch_finance`** and expect to run inside
a conda environment of that name. Create it once:

```bash
# 1. the environment (lands in ~/.conda/envs/torch_finance)
conda create -y -n torch_finance python=3.11
conda activate torch_finance

# 2. numpy FIRST, pinned below 2.0, so that nothing installed later can drag
#    in NumPy 2.x as a transitive dependency. NumPy 2.x breaks torch 2.1 and
#    matplotlib 3.8 at import time.
pip install --no-cache-dir "numpy<2"

# 3. torch, from the CUDA 12.1 index so the build matches (2.1.0+cu121).
#    ~4.2 GB: the wheel is 1.4 GB and the bundled NVIDIA CUDA libraries
#    another 2.8 GB. Use --no-cache-dir unless you have space to spare twice.
pip install --no-cache-dir torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121

# 4. everything else
pip install --no-cache-dir pandas scipy scikit-learn matplotlib seaborn \
                           xgboost statsmodels yfinance \
                           ipykernel nbformat nbclient

# 5. register the Jupyter kernel the notebooks ask for
python -m ipykernel install --user --name torch_finance \
                            --display-name "Python (torch_finance)"

# 6. sanity check
python -c "import numpy, torch, xgboost, statsmodels, sklearn; \
print('numpy', numpy.__version__, '| torch', torch.__version__, \
      '| cuda', torch.cuda.is_available())"
```

Then open any notebook and pick **Python (torch_finance)** as the kernel. A GPU
is optional — notebooks 05 and 06 use one if present and run on CPU otherwise.

### Why a separate environment at all

Not dogma — two specific failure modes it prevents:

1. **`numpy` drifting above 2.0.** `pip` will upgrade NumPy as a transitive
   dependency of almost anything, and NumPy 2.x makes `torch` 2.1 and
   `matplotlib` 3.8 fail *at import*. Installing `"numpy<2"` first, in an
   environment nothing else writes to, is what keeps that stable.
2. **`pip install --user` leaking.** A `--user` install goes to
   `~/.local/lib/pythonX.Y/site-packages`, which is **account-global** and sits
   *ahead of* the interpreter's own `site-packages` on `sys.path`. Every other
   project sharing that interpreter then silently picks up your packages — and
   your version pins.

Measured caveats if you are tempted by a lighter-weight variant:

* `python -m venv --system-site-packages` **still sees `~/.local`**
  (`ENABLE_USER_SITE` stays `True`), so it does not isolate you from `--user`
  installs. Export `PYTHONNOUSERSITE=1` if you need that.
* A plain `python -m venv` *is* fully isolated (`ENABLE_USER_SITE` is `False`
  and `include-system-site-packages = false`), but then `torch` has to be
  downloaded again — there is no sharing with an existing install.

### Disk space

The environment is about **5.5 GB**, dominated by torch and its CUDA
libraries. Before starting:

```bash
df -h ~                      # need ~6 GB free
conda clean --all --dry-run  # caches are usually where the space is hiding
pip cache purge              # and here
```

Note that `conda clean` over-reports what it will free: packages hardlinked
into an existing environment show their full size in the cache but removing
the cache entry only drops a link, not the blocks. Count only files with
`st_nlink == 1` if you need the true figure.

### Rebuilding with a different kernel

`src/build_nb.py` reads the kernel name from `QNB_KERNEL`, so you can retarget
the whole series without editing anything:

```bash
QNB_KERNEL=python3 python src/build_nb.py --run nbsrc/00_data_and_splits.py
```

## Layout

```
Learning_Pytorch/
├── README.md
├── 00_data_and_splits.ipynb          ← run this first
├── 01_tensors_and_einsum.ipynb
├── 02_linear_regression_and_statistics.ipynb
├── 03_logistic_regression.ipynb
├── 04_trees_and_boosting.ipynb
├── 05_mlp.ipynb
├── 06_rnn_and_attention.ipynb
├── 07_evaluation_and_quant_metrics.ipynb
├── A1_derivations.ipynb              ← reference
├── A2_interview_drills.ipynb         ← self-test
├── data/                             ← created by notebook 00
│   ├── market_raw.csv                  raw OHLCV cache (avoids re-downloading)
│   ├── market_panel.csv                engineered panel, 28,008 rows
│   └── credit_default.csv              30,000 customers
├── src/
│   ├── qdata.py                      shared data loading, splitting, windowing
│   ├── qtrain.py                     the reusable training loop (built in 05)
│   └── build_nb.py                   percent-format .py → executed .ipynb
└── nbsrc/                            plain-.py sources for every notebook
```

### Rebuilding the notebooks

The notebooks are generated from the `nbsrc/*.py` sources (jupytext "percent"
format), which are far easier to diff and edit than `.ipynb` JSON:

```bash
python src/build_nb.py --run nbsrc/04_trees_and_boosting.py   # build + execute
python src/build_nb.py nbsrc/*.py                             # build only
```

`build_nb.py` syntax-checks every code cell before executing, and execution
fails loudly on the first error, so a committed notebook is always one that
ran end to end.

---

## Exercises

Every notebook ends with 5–9 exercises, ordered roughly by difficulty. The ones
worth doing even if you skip the rest:

* **00 ex. 2** — break the point-in-time test on purpose and see what a leaked
  backtest looks like from the inside.
* **02 ex. 3** — verify Frisch–Waugh–Lovell numerically. It is the best way to
  understand what a regression coefficient means.
* **04 ex. 7** — fix the tree's extrapolation failure by changing the *target*
  rather than the model.
* **07 ex. 7** — rank the vol models from notebooks 02–06 by the **net Sharpe**
  of a strategy that uses them, rather than by MSE. The ranking changes. Models
  are means, not ends.

---

## References

* Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* — trees, ridge/lasso, bias–variance.
* Chen & Guestrin (2016), *XGBoost: A Scalable Tree Boosting System* — the objective and gain formula of notebook 04 §9.
* López de Prado, *Advances in Financial Machine Learning* — purging, embargo, combinatorial purged CV, the deflated Sharpe ratio.
* Bailey & López de Prado (2014), *The Deflated Sharpe Ratio*.
* Lo (2002), *The Statistics of Sharpe Ratios* — the standard error and the autocorrelation correction.
* Newey & West (1987) — the HAC covariance estimator.
* Vaswani et al. (2017), *Attention Is All You Need*; Hochreiter & Schmidhuber (1997) for the LSTM.
* Grinold & Kahn, *Active Portfolio Management* — the fundamental law, $\mathrm{IR}\approx IC\sqrt{N}$.
* Corsi (2009), *A Simple Approximate Long-Memory Model of Realized Volatility* — the HAR-RV benchmark that beats our tree models.
