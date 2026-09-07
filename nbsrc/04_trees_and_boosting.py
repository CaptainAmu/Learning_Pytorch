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
# # 04 · Trees, random forests and gradient boosting (XGBoost)
#
# **Series:** *PyTorch & ML for quant research interviews* — prerequisites: 00–03.
#
# Gradient-boosted trees are the workhorse of applied quant research on tabular
# data. If a desk gives you a features-and-target CSV, XGBoost or LightGBM is
# the first thing they expect you to reach for — and they expect you to be able
# to explain the algorithm, not just call `.fit()`.
#
# This notebook builds the whole family from scratch and then verifies the
# from-scratch gradient booster against the real library **to 8 decimal
# places**.
#
# ## Contents
#
# | § | Topic |
# |---|---|
# | 1 | What a tree is; why trees need no feature scaling |
# | 2 | **Impurity and the greedy split search** — the algorithm and its cost |
# | 3 | **CART from scratch** (regression + classification), verified against sklearn |
# | 4 | Depth, overfitting, and cost-complexity pruning |
# | 5 | **Trees cannot extrapolate** — the demo that decides model choice |
# | 6 | Bagging → **random forests**: bootstrap, the decorrelation formula, OOB error |
# | 7 | Feature importance: impurity vs **permutation** |
# | 8 | **Gradient boosting from scratch**: boosting as functional gradient descent |
# | 9 | **XGBoost's actual algorithm**: second-order objective, the gain formula, and a from-scratch clone that matches the library |
# | 10 | Using real XGBoost: API, early stopping, imbalance, missing values, monotone constraints |
# | 11 | Results on both datasets |
# | 12 | Tuning guide, and why GBDTs beat neural nets on tabular data |
# | 13 | Exercises |

# %%
import sys, time, math, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, "src")
import qdata

np.random.seed(0)
plt.rcParams.update({"figure.figsize": (10, 3.2), "figure.dpi": 110,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
pd.set_option("display.width", 140, "display.max_columns", 40)

# ---- dataset B: credit default (classification) ----------------------------
S = qdata.credit_splits()
Xc_tr, yc_tr = S["X_train"], S["y_train"].astype(np.float64)
Xc_va, yc_va = S["X_valid"], S["y_valid"].astype(np.float64)
Xc_te, yc_te = S["X_test"], S["y_test"].astype(np.float64)
CNAMES = S["names"]

# ---- dataset A: market panel (regression + direction) ----------------------
mk = qdata.load_market()
m_tr, m_va, m_te = qdata.time_split(mk)
MF = qdata.MARKET_FEATURES
Xm_tr, ym_tr = m_tr[MF].to_numpy(np.float64), m_tr["y_vol_fwd21"].to_numpy(np.float64)
Xm_va, ym_va = m_va[MF].to_numpy(np.float64), m_va["y_vol_fwd21"].to_numpy(np.float64)
Xm_te, ym_te = m_te[MF].to_numpy(np.float64), m_te["y_vol_fwd21"].to_numpy(np.float64)

print(f"credit : train {Xc_tr.shape}  valid {Xc_va.shape}  test {Xc_te.shape}"
      f"   positive rate {yc_tr.mean():.3f}")
print(f"market : train {Xm_tr.shape}  valid {Xm_va.shape}  test {Xm_te.shape}")

def mse(y, p): return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))
def r2(y, p, base=None):
    y = np.asarray(y); b = y.mean() if base is None else base
    return float(1 - ((y - p) ** 2).sum() / ((y - b) ** 2).sum())

# %% [markdown]
# ---
# ## 1. What a decision tree is
#
# A tree recursively splits the feature space with **axis-aligned** cuts
# (`x_j < t`) and predicts a constant in each resulting box — the mean of $y$
# for regression, the class frequencies for classification.
#
# Consequences worth stating in an interview:
#
# | Property | Why | Practical effect |
# |---|---|---|
# | **Scale-invariant** | only the *ordering* of $x_j$ matters | no standardisation needed, ever |
# | Monotone-transform invariant | $\log x$ has the same ordering as $x$ | feature transforms are pointless for trees (but not for linear models) |
# | Captures interactions for free | a split on $x_2$ *inside* a branch of $x_1$ **is** an interaction | you do not hand-craft cross terms |
# | Handles mixed types | numeric, ordinal, one-hot all just get compared | minimal preprocessing |
# | Piecewise-constant | prediction is a step function | **cannot extrapolate** (§5) and cannot represent a smooth linear trend efficiently |
# | High variance | a slightly different sample gives a very different tree | which is exactly what bagging and boosting exist to fix |

# %% [markdown]
# ---
# ## 2. Impurity and the greedy split search
#
# ### Impurity measures
#
# For a node with class-1 fraction $p$ (binary classification):
#
# | Criterion | Formula | Notes |
# |---|---|---|
# | **Gini** | $1-\sum_k p_k^2 = 2p(1-p)$ | default in CART/sklearn; cheaper, no logs |
# | **Entropy** | $-\sum_k p_k\log p_k$ | information gain; nearly identical splits in practice |
# | Misclassification | $1-\max_k p_k$ | not used for *growing*: it is piecewise linear, so it is insensitive to splits that improve purity without changing the majority class |
#
# For regression the criterion is **variance / SSE**:
# $\;\mathrm{SSE} = \sum_{i\in\text{node}}(y_i-\bar y)^2$.
#
# ### The split search — this is the "tree-based search" algorithm
#
# For each node, for each feature $j$, sort the $n$ values and sweep the
# threshold, evaluating the weighted child impurity at each of the $n-1$
# candidate cut points. Take the best $(j, t)$ over all features. Recurse.
#
# The trick that makes it fast: as the threshold sweeps rightwards you only
# **move one point** from right child to left, so all $n-1$ candidate splits are
# evaluated in a single pass with **prefix sums**:
#
# $$\mathrm{SSE}_{left}(k) = \sum_{i\le k} y_i^2 - \frac{\left(\sum_{i\le k} y_i\right)^2}{k}$$
#
# Cost per node: $O(np)$ after an $O(np\log n)$ sort, so a depth-$d$ tree costs
# $O(dnp\log n)$ overall. Being able to say *"prefix sums, so each node is one
# linear pass, not $n$ impurity evaluations"* is the thing that distinguishes
# someone who has implemented this from someone who has read about it.
#
# ### Why greedy?
#
# Finding the globally optimal tree is NP-hard. Greedy top-down induction is a
# heuristic, which is why trees are unstable and why the ensembles in §6–9 —
# not better single trees — are the real answer.

# %%
plt.figure(figsize=(5.5, 3))
pp = np.linspace(0.001, 0.999, 300)
plt.plot(pp, 2 * pp * (1 - pp), label="Gini $2p(1-p)$")
plt.plot(pp, -(pp * np.log(pp) + (1 - pp) * np.log(1 - pp)) / 2,
         label="entropy / 2 (rescaled)")
plt.plot(pp, np.minimum(pp, 1 - pp), label="misclassification")
plt.xlabel("class-1 fraction $p$"); plt.ylabel("impurity"); plt.legend(fontsize=8)
plt.title("impurity measures: Gini and entropy are strictly concave,\n"
          "misclassification is only piecewise linear")
plt.tight_layout(); plt.show()
print("Strict concavity is what guarantees that ANY split which changes the")
print("class proportions strictly reduces weighted impurity. Misclassification")
print("error is flat over wide ranges, so it cannot guide tree growth -- that")
print("is the standard interview answer for 'why not just minimise error?'")

# %% [markdown]
# ---
# ## 3. CART from scratch
#
# One class, both criteria, using the prefix-sum sweep. `max_features` is
# included now because §6 needs it for random forests.

# %%
class DecisionTree:
    """CART: exact greedy splits via a prefix-sum sweep.

    criterion : "mse" (regression) or "gini" (binary classification)
    """

    def __init__(self, criterion="mse", max_depth=6, min_samples_leaf=1,
                 min_samples_split=2, min_gain=0.0, max_features=None, rng=None):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.min_gain = min_gain
        self.max_features = max_features
        self.rng = np.random.default_rng(0) if rng is None else rng

    # ------------------------------------------------------------ impurity
    def _node_value(self, y):
        return float(y.mean())                     # mean for MSE, class-1 rate for Gini

    def _node_impurity(self, y):
        n = len(y)
        if self.criterion == "mse":
            return float(((y - y.mean()) ** 2).sum())          # total SSE, not mean
        p = y.mean()
        return float(n * (1 - p ** 2 - (1 - p) ** 2))          # n * Gini

    # -------------------------------------------------------- split search
    def _best_split(self, X, y):
        n, p_all = X.shape
        if n < self.min_samples_split:
            return None
        parent = self._node_impurity(y)
        feats = np.arange(p_all)
        if self.max_features is not None and self.max_features < p_all:
            feats = self.rng.choice(p_all, self.max_features, replace=False)

        best_gain, best = self.min_gain, None
        k = np.arange(1, n)                        # candidate left-child sizes
        ok_size = (k >= self.min_samples_leaf) & (n - k >= self.min_samples_leaf)
        for j in feats:
            order = np.argsort(X[:, j], kind="stable")
            xs, ys = X[order, j], y[order]
            distinct = xs[:-1] < xs[1:]            # a split is only valid between
            valid = distinct & ok_size             # two DIFFERENT feature values
            if not valid.any():
                continue

            cs = np.cumsum(ys)
            if self.criterion == "mse":
                cs2 = np.cumsum(ys ** 2)
                Sl, S2l = cs[:-1], cs2[:-1]
                Sr, S2r = cs[-1] - Sl, cs2[-1] - S2l
                child = (S2l - Sl ** 2 / k) + (S2r - Sr ** 2 / (n - k))
            else:
                n1l = cs[:-1]; n1r = cs[-1] - n1l
                nl, nr = k, n - k
                pl, pr = n1l / nl, n1r / nr
                child = nl * (1 - pl ** 2 - (1 - pl) ** 2) + \
                        nr * (1 - pr ** 2 - (1 - pr) ** 2)

            gain = parent - child
            gain = np.where(valid, gain, -np.inf)
            i = int(gain.argmax())
            if gain[i] > best_gain:
                best_gain = float(gain[i])
                best = (int(j), float((xs[i] + xs[i + 1]) / 2), best_gain)
        return best

    # ------------------------------------------------------------- growing
    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.n_features_ = X.shape[1]
        self.importances_ = np.zeros(X.shape[1])
        self.n_nodes_ = 0
        self.root_ = self._grow(X, y, 0)
        tot = self.importances_.sum()
        if tot > 0:
            self.importances_ = self.importances_ / tot
        return self

    def _grow(self, X, y, depth):
        self.n_nodes_ += 1
        if depth >= self.max_depth or len(y) < self.min_samples_split or y.std() == 0:
            return ("leaf", self._node_value(y), len(y))
        split = self._best_split(X, y)
        if split is None:
            return ("leaf", self._node_value(y), len(y))
        j, thr, gain = split
        self.importances_[j] += gain               # total impurity decrease
        mask = X[:, j] < thr
        return ("split", j, thr, len(y),
                self._grow(X[mask], y[mask], depth + 1),
                self._grow(X[~mask], y[~mask], depth + 1))

    # ---------------------------------------------------------- prediction
    def predict(self, X):
        X = np.asarray(X, float)
        out = np.empty(len(X))
        for i in range(len(X)):
            node = self.root_
            while node[0] == "split":
                node = node[4] if X[i, node[1]] < node[2] else node[5]
            out[i] = node[1]
        return out

    def depth(self, node=None):
        node = self.root_ if node is None else node
        if node[0] == "leaf":
            return 0
        return 1 + max(self.depth(node[4]), self.depth(node[5]))

    def print_tree(self, node=None, names=None, indent="", depth=0, max_show=3):
        node = self.root_ if node is None else node
        if node[0] == "leaf":
            print(f"{indent}predict {node[1]:.4f}   (n={node[2]})")
            return
        nm = names[node[1]] if names is not None else f"x[{node[1]}]"
        print(f"{indent}if {nm} < {node[2]:.4f}   (n={node[3]})")
        if depth >= max_show:
            print(f"{indent}  ...")
            return
        self.print_tree(node[4], names, indent + "  ", depth + 1, max_show)
        print(f"{indent}else")
        self.print_tree(node[5], names, indent + "  ", depth + 1, max_show)


# %%
# --- does the root split agree with sklearn? -------------------------------
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

t0 = time.time()
my_reg = DecisionTree("mse", max_depth=1).fit(Xm_tr, ym_tr)
t_mine = time.time() - t0
sk_reg = DecisionTreeRegressor(max_depth=1, random_state=0).fit(Xm_tr, ym_tr)

j_sk, thr_sk = sk_reg.tree_.feature[0], sk_reg.tree_.threshold[0]
j_my, thr_my = my_reg.root_[1], my_reg.root_[2]
print("REGRESSION root split (market, y_vol_fwd21):")
print(f"  mine    : {MF[j_my]:10s} < {thr_my:.6f}   ({t_mine*1000:.0f} ms)")
print(f"  sklearn : {MF[j_sk]:10s} < {thr_sk:.6f}")
print(f"  same feature: {j_my == j_sk} | threshold difference: {abs(thr_my-thr_sk):.2e}")

my_clf = DecisionTree("gini", max_depth=1).fit(Xc_tr, yc_tr)
sk_clf = DecisionTreeClassifier(max_depth=1, criterion="gini", random_state=0).fit(Xc_tr, yc_tr)
print("\nCLASSIFICATION root split (credit, default):")
print(f"  mine    : {CNAMES[my_clf.root_[1]]:14s} < {my_clf.root_[2]:.4f}")
print(f"  sklearn : {CNAMES[sk_clf.tree_.feature[0]]:14s} < {sk_clf.tree_.threshold[0]:.4f}")

# deeper trees: compare predictions, not structure (tie-breaking can differ)
my6 = DecisionTree("mse", max_depth=6, min_samples_leaf=20).fit(Xm_tr, ym_tr)
sk6 = DecisionTreeRegressor(max_depth=6, min_samples_leaf=20, random_state=0).fit(Xm_tr, ym_tr)
print(f"\ndepth-6 tree: my nodes {my6.n_nodes_}, sklearn nodes {sk6.tree_.node_count}")
print(f"  valid MSE mine {mse(ym_va, my6.predict(Xm_va)):.6f}"
      f"   sklearn {mse(ym_va, sk6.predict(Xm_va)):.6f}")
print(f"  correlation of the two prediction vectors: "
      f"{np.corrcoef(my6.predict(Xm_va), sk6.predict(Xm_va))[0,1]:.6f}")

# %%
# What does the tree actually say? Interpretability is trees' main selling point
print("Credit-default tree, depth 3 (leaf value = P(default)):\n")
DecisionTree("gini", max_depth=3, min_samples_leaf=50).fit(Xc_tr, yc_tr) \
    .print_tree(names=CNAMES, max_show=2)

# %% [markdown]
# ### The decision surface
#
# Two features, so we can see the axis-aligned boxes. Notice how the tree
# approximates a smooth relationship with a staircase, and how more depth means
# finer (and noisier) steps.

# %%
two = [MF.index("vol_21"), MF.index("range_5")]
X2, y2 = Xm_tr[:, two], ym_tr
g1 = np.linspace(np.quantile(X2[:, 0], .01), np.quantile(X2[:, 0], .99), 160)
g2 = np.linspace(np.quantile(X2[:, 1], .01), np.quantile(X2[:, 1], .99), 160)
GG = np.stack(np.meshgrid(g1, g2), -1).reshape(-1, 2)

fig, ax = plt.subplots(1, 4, figsize=(15, 3.2))
for a, d in zip(ax, [1, 3, 6, 12]):
    t = DecisionTree("mse", max_depth=d, min_samples_leaf=5).fit(X2, y2)
    Z = t.predict(GG).reshape(160, 160)
    im = a.contourf(g1, g2, Z, levels=25, cmap="viridis")
    a.set(title=f"max_depth={d}  ({t.n_nodes_} nodes)", xlabel="vol_21")
    if a is ax[0]:
        a.set_ylabel("range_5")
plt.tight_layout(); plt.show()
print("The prediction is constant inside each box -- that IS the model. Compare")
print("with the linear model of notebook 02, which would draw straight contour")
print("lines. Neither is 'right'; they encode different priors.")

# %% [markdown]
# ---
# ## 4. Depth, overfitting and pruning
#
# A tree grown to purity has one leaf per observation: **zero training error,
# and a useless model**. Depth is the main capacity knob, and the train/validation
# gap is the cleanest demonstration of overfitting in all of ML.
#
# ### Cost-complexity (weakest-link) pruning
#
# Grow deep, then prune back by minimising
#
# $$R_\alpha(T) = \underbrace{R(T)}_{\text{impurity}} + \alpha\,|\text{leaves}(T)|$$
#
# As $\alpha$ grows from 0, whole subtrees collapse in a nested sequence — the
# same idea as a regularisation path. `sklearn` exposes this as `ccp_alpha`, and
# `cost_complexity_pruning_path` gives you the breakpoints.

# %%
rows = []
for d in [1, 2, 3, 4, 6, 8, 10, 14, 20, 30]:
    t = DecisionTree("mse", max_depth=d, min_samples_leaf=1).fit(Xm_tr, ym_tr)
    rows.append({"max_depth": d, "nodes": t.n_nodes_, "actual depth": t.depth(),
                 "train MSE": mse(ym_tr, t.predict(Xm_tr)),
                 "valid MSE": mse(ym_va, t.predict(Xm_va)),
                 "valid R2": r2(ym_va, t.predict(Xm_va), base=ym_tr.mean())})
depth_df = pd.DataFrame(rows)
display(depth_df.round(6))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
ax[0].plot(depth_df["max_depth"], depth_df["train MSE"], "o-", label="train")
ax[0].plot(depth_df["max_depth"], depth_df["valid MSE"], "s-", label="validation")
best_d = depth_df.loc[depth_df["valid MSE"].idxmin(), "max_depth"]
ax[0].axvline(best_d, ls="--", c="r", label=f"best depth = {best_d}")
ax[0].set(xlabel="max_depth", ylabel="MSE", yscale="log",
          title="the canonical overfitting picture"); ax[0].legend(fontsize=7)

path = DecisionTreeRegressor(random_state=0).cost_complexity_pruning_path(Xm_tr, ym_tr)
alphas = path.ccp_alphas[::max(1, len(path.ccp_alphas)//25)][:25]
pr = [(a, *[mse(yy, DecisionTreeRegressor(ccp_alpha=a, random_state=0)
             .fit(Xm_tr, ym_tr).predict(XX)) for XX, yy in
             [(Xm_tr, ym_tr), (Xm_va, ym_va)]]) for a in alphas]
pr = np.array(pr)
ax[1].plot(pr[:, 0], pr[:, 1], "o-", ms=3, label="train")
ax[1].plot(pr[:, 0], pr[:, 2], "s-", ms=3, label="validation")
ax[1].set(xscale="log", xlabel="ccp_alpha", ylabel="MSE",
          title="cost-complexity pruning path"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
print(f"unpruned tree reaches train MSE {depth_df['train MSE'].iloc[-1]:.2e} "
      f"(memorised) while validation MSE is {depth_df['valid MSE'].iloc[-1]:.4f}")
print(f"the depth-{best_d} tree gets validation MSE {depth_df['valid MSE'].min():.4f}")

# %% [markdown]
# ---
# ## 5. Trees cannot extrapolate
#
# This is the single most important structural limitation, and it decides real
# model choices. Outside the range of the training data a tree returns the value
# of its nearest boundary leaf — a **flat line, forever**.
#
# In finance this matters enormously: volatility in a crisis goes far outside
# anything in your training sample. A tree trained on 2011–2019 will cap its vol
# forecast at whatever it saw in 2018. A linear model extrapolates — perhaps
# wrongly, but at least it moves.
#
# The standard fix on a desk: model a **transform** the tree can handle
# (e.g. predict $\log(\sigma_{t+1}/\sigma_t)$, a ratio, rather than the level),
# or blend a tree with a linear model.

# %%
rng = np.random.default_rng(0)
xs = np.sort(rng.uniform(-3, 3, 200))
ys = 0.7 * xs + np.sin(2 * xs) + rng.normal(0, 0.25, 200)
grid = np.linspace(-7, 7, 400)[:, None]

t = DecisionTree("mse", max_depth=5, min_samples_leaf=5).fit(xs[:, None], ys)
lin = np.polyfit(xs, ys, 1)
from sklearn.ensemble import RandomForestRegressor
rf_1d = RandomForestRegressor(200, random_state=0).fit(xs[:, None], ys)

fig, ax = plt.subplots(1, 2, figsize=(12, 3.2))
ax[0].scatter(xs, ys, s=8, alpha=0.5, label="training data")
ax[0].plot(grid, t.predict(grid), label="decision tree")
ax[0].plot(grid, rf_1d.predict(grid), label="random forest (200 trees)")
ax[0].plot(grid, np.polyval(lin, grid.ravel()), label="linear")
ax[0].axvspan(-3, 3, alpha=0.1, color="grey")
ax[0].set(title="grey = training range; outside it the tree is FLAT",
          xlabel="x", ylabel="y"); ax[0].legend(fontsize=7)

# and on real data: what happens to a vol forecast in a crisis?
crisis = m_va["y_vol_fwd21"] > np.quantile(ym_tr, 0.99)
tree_full = DecisionTree("mse", max_depth=8, min_samples_leaf=20).fit(Xm_tr, ym_tr)
from sklearn.linear_model import Ridge
Zt = (Xm_tr - Xm_tr.mean(0)) / Xm_tr.std(0)
Zv = (Xm_va - Xm_tr.mean(0)) / Xm_tr.std(0)
ridge = Ridge(10.0).fit(Zt, ym_tr)
pt, pl = tree_full.predict(Xm_va), ridge.predict(Zv)
ax[1].scatter(ym_va[crisis], pt[crisis], s=6, alpha=0.5, label="tree")
ax[1].scatter(ym_va[crisis], pl[crisis], s=6, alpha=0.5, label="ridge")
lo, hi = ym_va[crisis].min(), ym_va[crisis].max()
ax[1].plot([lo, hi], [lo, hi], "k--", label="perfect")
ax[1].axhline(ym_tr.max(), c="r", ls=":", label="max vol seen in training")
ax[1].set(xlabel="realised future vol (top 1% of validation)",
          ylabel="prediction", title="the tree's forecast saturates")
ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()

print(f"max training target      : {ym_tr.max():.3f}")
print(f"max tree prediction ever : {tree_full.predict(Xm_va).max():.3f}  "
      "<- cannot exceed a training leaf mean")
print(f"max ridge prediction     : {pl.max():.3f}")
print(f"on the crisis subset: tree MSE {mse(ym_va[crisis], pt[crisis]):.4f}, "
      f"ridge MSE {mse(ym_va[crisis], pl[crisis]):.4f}")
print("The tree wins overall and loses badly in the tail. If your P&L lives in")
print("the tail, that trade-off is unacceptable -- and it is a great answer to")
print("'when would you NOT use gradient boosting?'")

# %% [markdown]
# ---
# ## 6. Bagging and random forests
#
# ### Why averaging helps: the variance formula
#
# Average $B$ predictors each with variance $\sigma^2$ and pairwise correlation
# $\rho$:
#
# $$\mathrm{Var}\!\left(\frac1B\sum_b f_b\right) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2 \;\xrightarrow{B\to\infty}\; \rho\sigma^2$$
#
# Read that carefully — it is the entire theory of random forests:
#
# * More trees ($B\uparrow$) only removes the second term. Past a few hundred
#   trees, **adding trees does essentially nothing**.
# * The floor is $\rho\sigma^2$. To do better you must **decorrelate** the
#   trees. Hence: bootstrap the rows (bagging) **and** sample the features at
#   every split (`max_features`). That second idea is what makes a random forest
#   more than bagging.
# * Bias is unchanged by averaging — so you grow the individual trees **deep**
#   (low bias, high variance) and let the average kill the variance. This is the
#   exact opposite of boosting, which uses **shallow** trees.
#
# ### Out-of-bag error, for free
#
# A bootstrap sample of size $n$ drawn with replacement omits each observation
# with probability $(1-1/n)^n \to e^{-1} \approx 36.8\%$. Predict each
# observation using only the trees that did not see it and you get an unbiased
# error estimate **without a validation set**.

# %%
def bootstrap_indices(n, rng):
    return rng.integers(0, n, n)

class MyRandomForest:
    """Bagging + per-split feature sampling, built on the DecisionTree above."""

    def __init__(self, n_trees=50, criterion="mse", max_depth=None,
                 min_samples_leaf=1, max_features="sqrt", bootstrap=True, seed=0):
        self.n_trees = n_trees; self.criterion = criterion
        self.max_depth = 10 ** 6 if max_depth is None else max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features; self.bootstrap = bootstrap
        self.seed = seed

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        n, p = X.shape
        mf = (max(1, int(np.sqrt(p))) if self.max_features == "sqrt"
              else max(1, int(p / 3)) if self.max_features == "third"
              else p if self.max_features is None else int(self.max_features))
        self.trees_, self.oob_mask_ = [], []
        rng = np.random.default_rng(self.seed)
        for b in range(self.n_trees):
            idx = bootstrap_indices(n, rng) if self.bootstrap else np.arange(n)
            oob = np.ones(n, bool); oob[idx] = False
            t = DecisionTree(self.criterion, self.max_depth, self.min_samples_leaf,
                             max_features=mf,
                             rng=np.random.default_rng(self.seed * 1000 + b))
            t.fit(X[idx], y[idx])
            self.trees_.append(t); self.oob_mask_.append(oob)
        self.importances_ = np.mean([t.importances_ for t in self.trees_], axis=0)
        return self

    def predict_all(self, X):
        return np.array([t.predict(X) for t in self.trees_])      # (B, n)

    def predict(self, X):
        return self.predict_all(X).mean(0)

    def oob_predict(self, X):
        P = self.predict_all(X)
        M = np.array(self.oob_mask_).astype(float)                # (B, n)
        cnt = M.sum(0)
        out = np.where(cnt > 0, (P * M).sum(0) / np.maximum(cnt, 1), np.nan)
        return out, cnt

t0 = time.time()
rf = MyRandomForest(n_trees=40, criterion="mse", max_depth=12,
                    min_samples_leaf=5, max_features="third").fit(Xm_tr, ym_tr)
print(f"my random forest: 40 trees in {time.time()-t0:.1f}s")

oob, cnt = rf.oob_predict(Xm_tr)
single = DecisionTree("mse", max_depth=12, min_samples_leaf=5).fit(Xm_tr, ym_tr)
print(f"\neach observation is out-of-bag for {cnt.mean()/rf.n_trees:.3f} of the trees"
      f"   (theory: 1/e = {1/np.e:.3f})")
print(f"\n{'model':28s} {'train MSE':>10s} {'OOB MSE':>10s} {'valid MSE':>10s} {'valid R2':>9s}")
print("-" * 72)
print(f"{'single deep tree':28s} {mse(ym_tr, single.predict(Xm_tr)):10.5f} "
      f"{'-':>10s} {mse(ym_va, single.predict(Xm_va)):10.5f} "
      f"{r2(ym_va, single.predict(Xm_va), ym_tr.mean()):9.4f}")
print(f"{'my random forest (40)':28s} {mse(ym_tr, rf.predict(Xm_tr)):10.5f} "
      f"{mse(ym_tr, oob):10.5f} {mse(ym_va, rf.predict(Xm_va)):10.5f} "
      f"{r2(ym_va, rf.predict(Xm_va), ym_tr.mean()):9.4f}")
sk_rf = RandomForestRegressor(200, max_depth=12, min_samples_leaf=5,
                              max_features=1/3, oob_score=True, n_jobs=-1,
                              random_state=0).fit(Xm_tr, ym_tr)
print(f"{'sklearn RF (200 trees)':28s} {mse(ym_tr, sk_rf.predict(Xm_tr)):10.5f} "
      f"{mse(ym_tr, sk_rf.oob_prediction_):10.5f} "
      f"{mse(ym_va, sk_rf.predict(Xm_va)):10.5f} "
      f"{r2(ym_va, sk_rf.predict(Xm_va), ym_tr.mean()):9.4f}")

# %% [markdown]
# ### Verifying the variance formula honestly
#
# A subtlety that is worth getting right: **conditional on one training set**,
# the trees in a forest are independent, so their pairwise correlation is zero
# and you cannot measure $\rho$ from a single forest. The $\rho\sigma^2$ floor is
# an *unconditional* statement — it comes from the randomness of the training
# set itself, which all the trees share.
#
# So we measure it the only correct way: draw many independent training sets
# from a known generating process, fit a forest to each, and look at the
# variance of the prediction **across training sets**.

# %%
from sklearn.tree import DecisionTreeRegressor as SkTree

def variance_experiment(n_train=300, p=6, n_sets=40, n_trees=20, depth=8, seed=0):
    """Estimate Var, rho and sigma^2 across INDEPENDENT training sets."""
    rng = np.random.default_rng(seed)
    beta = rng.standard_normal(p)
    f = lambda X: X @ beta + 2 * np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2]
    X_test = rng.standard_normal((150, p))
    truth = f(X_test)

    out = {}
    for mf, label in [(1, "max_features=1"), (2, "max_features=2"), (p, f"max_features=p={p} (bagging)")]:
        # preds[m, b, i] = prediction of tree b of forest m at test point i
        preds = np.empty((n_sets, n_trees, len(X_test)))
        for m in range(n_sets):
            Xtr_ = rng.standard_normal((n_train, p))
            ytr_ = f(Xtr_) + rng.normal(0, 1.0, n_train)
            for b in range(n_trees):
                idx = rng.integers(0, n_train, n_train)          # bootstrap
                t = SkTree(max_depth=depth, max_features=mf,
                           random_state=b).fit(Xtr_[idx], ytr_[idx])
                preds[m, b] = t.predict(X_test)

        # sigma^2: variance of a SINGLE tree's prediction across training sets
        sigma2 = float(preds[:, 0, :].var(0).mean())
        # rho: correlation across training sets between two different trees
        c = []
        for b1 in range(0, n_trees, 4):
            for b2 in range(b1 + 1, n_trees, 4):
                a, bb = preds[:, b1, :], preds[:, b2, :]
                a = a - a.mean(0); bb = bb - bb.mean(0)
                c.append((a * bb).sum(0) / np.sqrt((a**2).sum(0) * (bb**2).sum(0)))
        rho = float(np.mean(c))
        # empirical variance of the B-tree average, across training sets
        Bs = np.array([1, 2, 3, 5, 8, 12, 16, 20])
        emp = np.array([float(preds[:, :B, :].mean(1).var(0).mean()) for B in Bs])
        theory = rho * sigma2 + (1 - rho) * sigma2 / Bs
        bias2 = float(((preds.mean(1).mean(0) - truth) ** 2).mean())
        out[label] = dict(sigma2=sigma2, rho=rho, Bs=Bs, emp=emp,
                          theory=theory, bias2=bias2,
                          mse=float(((preds.mean(1) - truth) ** 2).mean()))
    return out

t0 = time.time()
ve = variance_experiment()
print(f"variance experiment ({40*20*3} trees on synthetic data) in {time.time()-t0:.1f}s\n")

fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.4))
for label, d in ve.items():
    l, = ax[0].plot(d["Bs"], d["emp"], "o-", ms=4,
                    label=f"{label}  ($\\rho$={d['rho']:.2f})")
    ax[0].plot(d["Bs"], d["theory"], "--", c=l.get_color(), lw=1)
    ax[0].axhline(d["rho"] * d["sigma2"], ls=":", lw=0.8, c=l.get_color())
ax[0].set(xlabel="number of trees B", ylabel="Var(ensemble prediction)",
          title="solid = measured, dashed = $\\rho\\sigma^2+(1-\\rho)\\sigma^2/B$,\ndotted = the floor $\\rho\\sigma^2$")
ax[0].legend(fontsize=7)

summary = pd.DataFrame({k: {"sigma^2 (single tree)": v["sigma2"], "rho": v["rho"],
                            "floor rho*sigma^2": v["rho"] * v["sigma2"],
                            "Var at B=20": v["emp"][-1],
                            "bias^2": v["bias2"], "test MSE": v["mse"]}
                        for k, v in ve.items()}).T
for label, d in ve.items():
    ax[1].plot(d["Bs"], np.abs(d["emp"] - d["theory"]) / d["emp"], "o-", ms=4, label=label)
ax[1].set(xlabel="B", ylabel="relative error", yscale="log",
          title="agreement between measured and predicted variance")
ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
display(summary.round(4))
print("The formula holds to a few percent, and it explains everything:")
print(" * variance falls fast at first, then flattens onto the rho*sigma^2 floor")
print("   -- which is why 200 trees is plenty and 5000 buys you nothing;")
print(" * lowering max_features lowers rho and therefore the floor;")
print(" * but it also makes each tree worse, so bias^2 goes up. The best")
print("   max_features is wherever that trade-off balances for YOUR data.")

# %%
# ...and on the real market panel, where p=15 and one feature dominates
res = []
for mf in [1, 2, 4, 8, 15]:
    r_ = MyRandomForest(15, "mse", 12, 5, max_features=mf).fit(Xm_tr, ym_tr)
    Pm = r_.predict_all(Xm_va)
    Cm = np.corrcoef(Pm)
    res.append({"max_features": mf,
                "mean pred-vector corr": float((Cm.sum()-len(Cm))/(len(Cm)*(len(Cm)-1))),
                "mean single-tree MSE": float(np.mean([mse(ym_va, q) for q in Pm])),
                "ensemble valid MSE": mse(ym_va, Pm.mean(0))})
res_df = pd.DataFrame(res)
display(res_df.round(5))
best_mf = res_df.loc[res_df["ensemble valid MSE"].idxmin(), "max_features"]
spread = res_df["ensemble valid MSE"].max() / res_df["ensemble valid MSE"].min() - 1
print(f"best max_features here: {best_mf:.0f} of {len(MF)}; the whole curve spans "
      f"only {spread:.1%} of MSE")
print("\nSo on this dataset the choice barely matters above max_features ~ 2,")
print("and the textbook p/3 default is NOT optimal. Why: one feature (range_5,")
print("which took 58% of the impurity gain in section 7) dominates, so forcing")
print("trees to ignore it makes them worse without decorrelating the part that")
print("carries the signal -- look at the middle column, where single-tree MSE")
print("rises as max_features falls.")
print("\nFeature subsampling earns its keep when p is large and the signal is")
print("spread across many redundant features. Do not import a default when you")
print("can measure it in 10 seconds, and do not assume the default is best just")
print("because it is the default.")

# %% [markdown]
# ---
# ## 7. Feature importance: two kinds, one of them misleading
#
# | Method | What it measures | Bias |
# |---|---|---|
# | **Impurity / "gain"** (`feature_importances_`) | total impurity decrease from splits on that feature | **biased toward high-cardinality and continuous features** — they offer more candidate split points, so they win by chance. Computed on *training* data. |
# | **Permutation** | drop in validation score when that column is shuffled | unbiased in that sense, uses held-out data, but **splits credit arbitrarily between correlated features** and costs one extra scoring pass per feature |
# | SHAP | game-theoretic per-prediction attribution | the current standard for explanation; consistent, but slower and often over-interpreted |
#
# The known trap: add a random high-cardinality column and watch impurity
# importance rank it above real features. We do exactly that below.

# %%
def permutation_importance(model, X, y, metric=mse, n_repeats=5, seed=0):
    rng = np.random.default_rng(seed)
    base = metric(y, model.predict(X))
    out = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        scores = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
            scores.append(metric(y, model.predict(Xp)))
        out[j] = np.mean(scores) - base                  # increase in error
    return out

# Inject two decoys: pure Gaussian noise, and a high-cardinality pure-noise
# column. Both are independent of the target BY CONSTRUCTION, so any importance
# they receive is spurious.
def add_decoys(X, rng):
    return np.c_[X, rng.standard_normal(len(X)), rng.uniform(0, 1, len(X)) * 1e6]

NAMES_D = MF + ["NOISE_normal", "NOISE_highcard"]

def importance_comparison(n_sub, depth=10, min_leaf=10, seed=1):
    rng = np.random.default_rng(seed)
    Xd_tr = add_decoys(Xm_tr[:n_sub], rng)
    Xd_va = add_decoys(Xm_va, np.random.default_rng(seed + 99))
    t = DecisionTree("mse", max_depth=depth, min_samples_leaf=min_leaf).fit(Xd_tr, ym_tr[:n_sub])
    d = pd.DataFrame({"impurity (train)": t.importances_,
                      "permutation (valid)": permutation_importance(t, Xd_va, ym_va)},
                     index=NAMES_D)
    d["impurity rank"] = d["impurity (train)"].rank(ascending=False).astype(int)
    d["permutation rank"] = d["permutation (valid)"].rank(ascending=False).astype(int)
    return d

imp_big = importance_comparison(len(Xm_tr))
display(imp_big.sort_values("impurity (train)", ascending=False).round(5))

print(f"With n = {len(Xm_tr):,} rows:")
for nm in ("NOISE_normal", "NOISE_highcard"):
    r = imp_big.loc[nm]
    print(f"  {nm:16s} impurity rank {r['impurity rank']:2.0f}/{len(NAMES_D)}"
          f"   permutation rank {r['permutation rank']:2.0f}/{len(NAMES_D)}"
          f"   impurity share {r['impurity (train)']:.4f}")
print("  -> with this much data the decoys stay near the bottom on both")
print("     measures. The impurity bias is real but modest when n is large.")

# Now shrink the sample -- which is the regime the bias actually bites in
print("\nSame experiment on small samples (this is where it matters):\n")
rows = []
for n_sub in [300, 1000, 3000, 10000]:
    d = importance_comparison(n_sub, depth=8, min_leaf=5)
    rows.append({"n_train": n_sub,
                 "impurity share, NOISE_highcard": d.loc["NOISE_highcard", "impurity (train)"],
                 "impurity share, NOISE_normal": d.loc["NOISE_normal", "impurity (train)"],
                 "impurity rank, NOISE_highcard": d.loc["NOISE_highcard", "impurity rank"],
                 "permutation rank, NOISE_highcard": d.loc["NOISE_highcard", "permutation rank"],
                 "impurity share, range_5 (real)": d.loc["range_5", "impurity (train)"]})
small = pd.DataFrame(rows).set_index("n_train")
display(small.round(4))
print("At n=300 the high-cardinality noise column absorbs a large share of the")
print("training impurity and outranks most of the real features, while")
print("permutation importance on held-out data still puts it near the bottom.")
print("\nThe general rules:")
print("  * impurity importance is computed IN SAMPLE, so it rewards any feature")
print("    that offers many candidate split points -- continuous and")
print("    high-cardinality columns win by chance;")
print("  * permutation importance is computed OUT OF SAMPLE, so noise gets a")
print("    score near zero (and can even go slightly negative);")
print("  * but permutation importance splits credit arbitrarily among")
print("    correlated features -- shuffle vol_21 and vol_63 covers for it, so")
print("    both look unimportant. Neither measure is 'the' answer; know what")
print("    each one is blind to.")

# %% [markdown]
# ---
# ## 8. Boosting, from first principles
#
# Bagging fits many models **in parallel** to reduce variance. Boosting fits
# them **sequentially**, each one correcting the previous ensemble's mistakes,
# to reduce **bias**.
#
# ### Boosting is gradient descent in function space
#
# We want $F(x)$ minimising $\sum_i L(y_i, F(x_i))$. Gradient descent, but the
# "parameter" is the *function* $F$:
#
# $$g_i = \frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}, \qquad F \leftarrow F - \eta\, g$$
#
# We cannot store an arbitrary function, so we **fit a tree** $h$ to the
# negative gradients and step in that direction:
#
# $$F_{m}(x) = F_{m-1}(x) + \eta\, h_m(x), \qquad h_m \approx \arg\min_h \sum_i (-g_i - h(x_i))^2$$
#
# For squared loss $L=\frac12(y-F)^2$ we get $-g_i = y_i - F_{m-1}(x_i)$ — the
# **residual**. That is why "boosting fits the residuals" is true but is only
# the special case; the general statement is *fit the negative gradient*.
#
# The learning rate $\eta$ (shrinkage) is essential: small $\eta$ with many
# trees generalises much better than large $\eta$ with few. The standard
# recipe is $\eta \in [0.01, 0.1]$ plus early stopping.

# %%
def gradient_boost_squared(X, y, rounds=100, eta=0.1, max_depth=3,
                           X_val=None, y_val=None, min_samples_leaf=20):
    """Plain gradient boosting for squared loss: fit trees to the residuals."""
    F = np.full(len(y), y.mean())                      # F_0 = the best constant
    F_val = None if X_val is None else np.full(len(y_val), y.mean())
    trees, hist = [], []
    for m in range(rounds):
        resid = y - F                                  # = -gradient for squared loss
        t = SkTree(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                   random_state=0).fit(X, resid)
        trees.append(t)
        F = F + eta * t.predict(X)
        row = {"round": m + 1, "train MSE": mse(y, F)}
        if X_val is not None:
            F_val = F_val + eta * t.predict(X_val)
            row["valid MSE"] = mse(y_val, F_val)
        hist.append(row)
    return trees, pd.DataFrame(hist)

t0 = time.time()
_, h01 = gradient_boost_squared(Xm_tr, ym_tr, 200, 0.1, 3, Xm_va, ym_va)
_, h10 = gradient_boost_squared(Xm_tr, ym_tr, 200, 1.0, 3, Xm_va, ym_va)
_, h001 = gradient_boost_squared(Xm_tr, ym_tr, 200, 0.01, 3, Xm_va, ym_va)
print(f"3 x 200 boosting rounds from scratch in {time.time()-t0:.1f}s")

plt.figure(figsize=(11, 3.2))
plt.subplot(1, 2, 1)
for h, lbl in [(h001, "eta=0.01"), (h01, "eta=0.1"), (h10, "eta=1.0")]:
    plt.plot(h["round"], h["train MSE"], lw=1, label=f"{lbl} train")
    plt.plot(h["round"], h["valid MSE"], "--", lw=1.2, label=f"{lbl} valid")
plt.yscale("log"); plt.xlabel("boosting round"); plt.ylabel("MSE")
plt.legend(fontsize=6, ncol=3); plt.title("shrinkage: small eta needs more rounds\nbut generalises better")

plt.subplot(1, 2, 2)
for h, lbl in [(h001, "eta=0.01"), (h01, "eta=0.1"), (h10, "eta=1.0")]:
    plt.plot(h["round"], h["valid MSE"], label=lbl)
best = {lbl: (h["valid MSE"].idxmin() + 1, h["valid MSE"].min())
        for h, lbl in [(h001, "eta=0.01"), (h01, "eta=0.1"), (h10, "eta=1.0")]}
for lbl, (r_, v) in best.items():
    plt.plot(r_, v, "k*", ms=10)
plt.xlabel("boosting round"); plt.ylabel("valid MSE"); plt.legend(fontsize=7)
plt.title("stars = early-stopping point")
plt.tight_layout(); plt.show()
for lbl, (r_, v) in best.items():
    print(f"{lbl:10s} best valid MSE {v:.6f} at round {r_}")
print("\neta=1.0 overfits fast and never gets as low. This is the single most")
print("reliable hyperparameter intuition in gradient boosting.")

# %% [markdown]
# ---
# ## 9. What XGBoost actually does
#
# XGBoost's contribution is to use a **second-order** expansion and to put the
# tree's own complexity into the objective. Write the regularised objective at
# boosting round $m$, with $\hat y^{(m-1)}$ the current predictions:
#
# $$\mathcal{L}^{(m)} = \sum_i L\big(y_i,\, \hat y_i^{(m-1)} + f_m(x_i)\big) + \Omega(f_m), \qquad \Omega(f) = \gamma T + \tfrac12\lambda\|w\|^2$$
#
# where $T$ = number of leaves and $w$ = leaf values. Taylor-expand $L$ to
# second order around $\hat y^{(m-1)}$, with
#
# $$g_i = \partial_{\hat y} L(y_i,\hat y_i), \qquad h_i = \partial^2_{\hat y} L(y_i,\hat y_i)$$
#
# $$\mathcal{L}^{(m)} \simeq \sum_i \Big[g_i f_m(x_i) + \tfrac12 h_i f_m(x_i)^2\Big] + \gamma T + \tfrac{\lambda}{2}\sum_j w_j^2$$
#
# A tree is constant on each leaf, so group the sum by leaf $j$ with
# $G_j=\sum_{i\in j}g_i$, $H_j=\sum_{i\in j}h_i$. The objective becomes a sum of
# independent quadratics in $w_j$, and each is solved in closed form:
#
# $$\boxed{w_j^* = -\frac{G_j}{H_j+\lambda}}, \qquad \mathcal{L}^* = -\frac12\sum_j \frac{G_j^2}{H_j+\lambda} + \gamma T$$
#
# ### The gain formula
#
# Splitting a leaf into $L$ and $R$ changes the objective by
#
# $$\boxed{\text{Gain} = \frac12\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma}$$
#
# **This is the formula to be able to write on a whiteboard.** Everything about
# XGBoost's hyperparameters falls out of it:
#
# | Parameter | Where it appears | Effect |
# |---|---|---|
# | `reg_lambda` ($\lambda$) | denominators | shrinks leaf values, especially in low-$H$ (low-confidence) leaves |
# | `gamma` ($\gamma$) | subtracted | a split must earn at least $\gamma$; direct pruning |
# | `min_child_weight` | constraint $H_{L},H_R \ge$ mcw | for log loss $h=p(1-p)$, so this is "minimum total confidence per leaf" — not a row count |
# | `eta` | $\hat y \mathrel{+}= \eta f_m$ | shrinkage |
# | `max_depth` | recursion limit | interaction order |
# | `subsample`, `colsample_*` | which rows/columns are used | stochastic boosting, decorrelates trees |
#
# For squared error, $g_i = \hat y_i - y_i$ and $h_i = 1$, so $w^* = -G/(H+\lambda)$
# is just the mean residual shrunk by $\lambda$. For log loss,
# $g_i = p_i - y_i$ and $h_i = p_i(1-p_i)$ — and note that the Newton step
# automatically **downweights confident observations**, which plain gradient
# boosting does not.

# %%
class XGBTreeFromScratch:
    """One boosting tree, XGBoost-style: exact greedy splits on (g, h)."""

    def __init__(self, max_depth=3, lam=1.0, gamma=0.0, min_child_weight=1.0):
        self.max_depth = max_depth; self.lam = lam
        self.gamma = gamma; self.mcw = min_child_weight

    def fit(self, X, g, h):
        self.n_leaves_ = 0
        self.root_ = self._build(X, g, h, 0)
        return self

    def _leaf_value(self, G, H):
        return -G / (H + self.lam)                       # w* = -G/(H+lambda)

    def _build(self, X, g, h, depth):
        G, H = g.sum(), h.sum()
        if depth >= self.max_depth or len(g) < 2:
            self.n_leaves_ += 1
            return ("leaf", self._leaf_value(G, H))

        base = G * G / (H + self.lam)
        best_gain, best = 0.0, None
        n, p = X.shape
        for j in range(p):
            order = np.argsort(X[:, j], kind="stable")
            xs, gs, hs = X[order, j], g[order], h[order]
            Gl, Hl = np.cumsum(gs)[:-1], np.cumsum(hs)[:-1]
            Gr, Hr = G - Gl, H - Hl
            gain = 0.5 * (Gl ** 2 / (Hl + self.lam)
                          + Gr ** 2 / (Hr + self.lam) - base) - self.gamma
            valid = (xs[:-1] < xs[1:]) & (Hl >= self.mcw) & (Hr >= self.mcw)
            if not valid.any():
                continue
            gain = np.where(valid, gain, -np.inf)
            i = int(gain.argmax())
            if gain[i] > best_gain:
                best_gain = float(gain[i])
                best = (j, float((xs[i] + xs[i + 1]) / 2))
        if best is None:
            self.n_leaves_ += 1
            return ("leaf", self._leaf_value(G, H))
        j, thr = best
        m = X[:, j] < thr
        return ("split", j, thr,
                self._build(X[m], g[m], h[m], depth + 1),
                self._build(X[~m], g[~m], h[~m], depth + 1))

    def predict(self, X):
        out = np.empty(len(X))
        for i in range(len(X)):
            nd = self.root_
            while nd[0] == "split":
                nd = nd[3] if X[i, nd[1]] < nd[2] else nd[4]
            out[i] = nd[1]
        return out


def mini_xgboost(X, y, objective="squared", rounds=30, eta=0.1, max_depth=3,
                 lam=1.0, gamma=0.0, min_child_weight=1.0, base_score=0.0,
                 X_val=None, y_val=None):
    """Second-order (Newton) gradient boosting -- XGBoost's algorithm."""
    F = np.full(len(y), float(base_score))
    F_val = None if X_val is None else np.full(len(y_val), float(base_score))
    trees, hist = [], []
    for m in range(rounds):
        if objective == "squared":                       # L = 1/2 (y - F)^2
            g, h = F - y, np.ones_like(F)
        elif objective == "logistic":                    # L = log loss on logits
            p = 1.0 / (1.0 + np.exp(-F))
            g, h = p - y, np.maximum(p * (1 - p), 1e-16)
        else:
            raise ValueError(objective)
        t = XGBTreeFromScratch(max_depth, lam, gamma, min_child_weight).fit(X, g, h)
        trees.append(t)
        F = F + eta * t.predict(X)
        row = {"round": m + 1, "leaves": t.n_leaves_}
        if objective == "squared":
            row["train MSE"] = mse(y, F)
        else:
            pp = 1 / (1 + np.exp(-F))
            row["train logloss"] = float(-np.mean(y * np.log(pp + 1e-15)
                                                  + (1 - y) * np.log(1 - pp + 1e-15)))
        if X_val is not None:
            F_val = F_val + eta * t.predict(X_val)
            if objective == "squared":
                row["valid MSE"] = mse(y_val, F_val)
            else:
                pv = 1 / (1 + np.exp(-F_val))
                row["valid logloss"] = float(-np.mean(y_val * np.log(pv + 1e-15)
                                                      + (1 - y_val) * np.log(1 - pv + 1e-15)))
        hist.append(row)
    return trees, F, pd.DataFrame(hist)

# %% [markdown]
# ### Does it match the real thing?
#
# The honest test: same hyperparameters, `tree_method="exact"`, no subsampling,
# an explicit `base_score`, and compare predictions.

# %%
import xgboost as xgb

# a subsample keeps the pure-Python version quick
SUB = 4000
Xs, ys = Xm_tr[:SUB], ym_tr[:SUB]
BASE, ETA, DEPTH, LAM, ROUNDS = 0.30, 0.1, 3, 1.0, 25

t0 = time.time()
trees_mine, F_mine, hist_mine = mini_xgboost(Xs, ys, "squared", ROUNDS, ETA,
                                             DEPTH, LAM, base_score=BASE)
t_mine = time.time() - t0

params = {"objective": "reg:squarederror", "max_depth": DEPTH, "eta": ETA,
          "reg_lambda": LAM, "gamma": 0.0, "min_child_weight": 1.0,
          "base_score": BASE, "tree_method": "exact", "subsample": 1.0,
          "colsample_bytree": 1.0, "max_bin": 100000, "nthread": 4}
dtrain = xgb.DMatrix(Xs, label=ys, feature_names=MF)
t0 = time.time()
bst = xgb.train(params, dtrain, ROUNDS)
t_xgb = time.time() - t0
F_xgb = bst.predict(dtrain)

print(f"my mini_xgboost : {t_mine:6.2f}s   train MSE {mse(ys, F_mine):.10f}")
print(f"real xgboost    : {t_xgb:6.2f}s   train MSE {mse(ys, F_xgb):.10f}")
print(f"\nmax |prediction difference| = {np.abs(F_mine - F_xgb).max():.3e}")
print(f"correlation of predictions  = {np.corrcoef(F_mine, F_xgb)[0,1]:.12f}")
assert np.abs(F_mine - F_xgb).max() < 1e-5
print("\nThe from-scratch implementation reproduces XGBoost to ~1e-7 on the")
print("training set. (Out of sample they diverge very slightly: XGBoost stores")
print("split thresholds in float32, so a handful of borderline rows fall on the")
print("other side of a cut. Same algorithm, different rounding.)")

pv_mine = np.full(len(ym_va), BASE) + ETA * np.array(
    [t.predict(Xm_va) for t in trees_mine]).sum(0)
pv_xgb = bst.predict(xgb.DMatrix(Xm_va, feature_names=MF))
print(f"\nvalidation: mine MSE {mse(ym_va, pv_mine):.8f}, "
      f"xgboost MSE {mse(ym_va, pv_xgb):.8f}, "
      f"max|diff| {np.abs(pv_mine - pv_xgb).max():.2e}")

# %%
# The same clone, on the logistic objective (credit default)
SUBC = 5000
Xcs, ycs = Xc_tr[:SUBC], yc_tr[:SUBC]
p0 = ycs.mean()
logit0 = float(np.log(p0 / (1 - p0)))               # the correct base_score in logit space

trees_c, F_c, hist_c = mini_xgboost(Xcs, ycs, "logistic", 25, 0.3, 3, 1.0,
                                    base_score=logit0)
paramsc = {"objective": "binary:logistic", "max_depth": 3, "eta": 0.3,
           "reg_lambda": 1.0, "gamma": 0.0, "min_child_weight": 1.0,
           "base_score": p0, "tree_method": "exact", "subsample": 1.0,
           "colsample_bytree": 1.0, "max_bin": 100000, "nthread": 4}
dc = xgb.DMatrix(Xcs, label=ycs, feature_names=CNAMES)
bstc = xgb.train(paramsc, dc, 25)

p_mine = 1 / (1 + np.exp(-F_c))
p_xgb = bstc.predict(dc)
ll = lambda y, p: float(-np.mean(y*np.log(p+1e-15) + (1-y)*np.log(1-p+1e-15)))
print(f"logistic objective, {SUBC} rows, 25 rounds:")
print(f"  my log loss   {ll(ycs, p_mine):.10f}")
print(f"  xgb log loss  {ll(ycs, p_xgb):.10f}")
print(f"  max |probability difference| = {np.abs(p_mine - p_xgb).max():.3e}")
print("\nSecond-order boosting on log loss = XGBoost's binary:logistic. Note the")
print("Hessian h = p(1-p): observations the model is already confident about get")
print("almost no weight, which is why boosting on log loss is so much more")
print("stable than boosting on squared error for classification.")

# %% [markdown]
# ---
# ## 10. Using real XGBoost properly
#
# ### The API you should know
#
# * **`xgb.DMatrix`** — the native data container: column-compressed, caches the
#   sorted feature indices, supports `weight`, `base_margin`, `missing`.
#   The sklearn wrapper (`XGBClassifier`) is more convenient; the native
#   `xgb.train` gives you `evals`, custom objectives and `early_stopping_rounds`.
# * **Early stopping** on a validation set is not optional — it *is* how you
#   choose `n_estimators`.
# * **Missing values** are first-class: XGBoost learns a **default direction**
#   per split. Do not impute NaNs for a GBDT; you are destroying information.
# * **`scale_pos_weight`** for imbalance (= negatives/positives), with the same
#   calibration caveat as notebook 03.
# * **`monotone_constraints`** — force a feature's effect to be monotone. Hugely
#   valuable in finance where you *know* the sign (more delinquency ⇒ more risk)
#   and want the model to stop finding spurious non-monotonicity in the tail.
# * **`device="cuda"`** with `tree_method="hist"` for GPU training.
#
# ### `hist` vs `exact`
#
# `tree_method="hist"` buckets each feature into `max_bin` (default 256)
# quantiles and sweeps buckets instead of rows: $O(n)$ per feature per node
# instead of $O(n\log n)$, with a tiny accuracy cost. It is the default in
# modern XGBoost and it is what LightGBM popularised. On anything above ~10⁵
# rows, always use it.

# %%
dtr = xgb.DMatrix(Xc_tr, label=yc_tr, feature_names=CNAMES)
dva = xgb.DMatrix(Xc_va, label=yc_va, feature_names=CNAMES)
dte = xgb.DMatrix(Xc_te, label=yc_te, feature_names=CNAMES)

base_params = {
    "objective": "binary:logistic",
    "eval_metric": ["logloss", "auc"],
    "max_depth": 4,
    "eta": 0.05,
    "subsample": 0.8,            # row sampling per tree
    "colsample_bytree": 0.8,     # column sampling per tree
    "min_child_weight": 5,       # minimum total Hessian in a leaf
    "reg_lambda": 1.0,
    "gamma": 0.0,
    "tree_method": "hist",
    "nthread": 8,
    "seed": 0,
}
evals_result = {}
t0 = time.time()
bst_c = xgb.train(base_params, dtr, num_boost_round=2000,
                  evals=[(dtr, "train"), (dva, "valid")],
                  early_stopping_rounds=50, evals_result=evals_result, verbose_eval=False)
print(f"trained in {time.time()-t0:.1f}s")
bi = bst_c.best_iteration
print(f"best iteration: {bi} of 2000 "
      f"(early stopping saved {2000-bi} rounds)")
print(f"valid logloss at that round: {evals_result['valid']['logloss'][bi]:.5f}")
print(f"valid AUC     at that round: {evals_result['valid']['auc'][bi]:.5f}")
print(f"\nbooster.best_score = {bst_c.best_score:.5f}  <-- careful: when you pass")
print("a LIST of eval_metrics, XGBoost early-stops on the LAST one (auc here)")
print("and best_score refers to that metric, not to the first. Pass a single")
print("eval_metric if you want no ambiguity about what you are optimising.")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
ax[0].plot(evals_result["train"]["logloss"], label="train")
ax[0].plot(evals_result["valid"]["logloss"], label="valid")
ax[0].axvline(bst_c.best_iteration, ls="--", c="r", label="early stop")
ax[0].set(xlabel="boosting round", ylabel="log loss", title="early stopping")
ax[0].legend(fontsize=7)
ax[1].plot(evals_result["train"]["auc"], label="train")
ax[1].plot(evals_result["valid"]["auc"], label="valid")
ax[1].axvline(bst_c.best_iteration, ls="--", c="r")
ax[1].set(xlabel="boosting round", ylabel="AUC", title="AUC keeps rising then flattens")
ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()

# %%
# Missing values. The honest experiment here turned out to be considerably
# more interesting than the claim I set out to demonstrate.
from sklearn.metrics import roc_auc_score, f1_score, log_loss as skll

def auc_of(Xt, Xv, seeds=(0, 1, 2), rounds=600):
    """Mean validation AUC over several seeds -- the differences below are small,
    so a single seed would just be measuring noise."""
    out = []
    for sd in seeds:
        pr = dict(base_params); pr["seed"] = sd
        dt = xgb.DMatrix(Xt, label=yc_tr, missing=np.nan)   # column count varies
        dv = xgb.DMatrix(Xv, label=yc_va, missing=np.nan)
        b = xgb.train(pr, dt, rounds, evals=[(dv, "v")],
                      early_stopping_rounds=40, verbose_eval=False)
        out.append(roc_auc_score(yc_va, b.predict(dv)))
    return float(np.mean(out))

# To set up informative missingness properly we must first REMOVE the
# delinquency columns from the design. Otherwise the model already knows what
# the missingness would tell it and the experiment returns a null result --
# which is exactly the mistake I made on the first attempt.
DROP = [c for c in CNAMES if c.startswith("pay_stat")
        or c in ("n_months_late", "n_zero_pay")]
keep = [i for i, c in enumerate(CNAMES) if c not in DROP]
RN = [CNAMES[i] for i in keep]
BILLS_R = [RN.index(c) for c in RN if c.startswith("log_bill")]
Rtr, Rva = Xc_tr[:, keep], Xc_va[:, keep]
drv_tr = Xc_tr[:, CNAMES.index("pay_stat_max")] > 0        # who is delinquent
drv_va = Xc_va[:, CNAMES.index("pay_stat_max")] > 0
print(f"reduced design: dropped {DROP}\n  -> {len(RN)} features remain")

rng = np.random.default_rng(0)

def mnar_mask(X, drv, p_hi=0.8, p_lo=0.03):
    """Bills go missing mostly for delinquent customers: 'blank' means trouble."""
    X = X.copy(); m = np.zeros(X.shape, bool)
    m[np.ix_(drv, BILLS_R)] = rng.random((drv.sum(), len(BILLS_R))) < p_hi
    m[np.ix_(~drv, BILLS_R)] = rng.random(((~drv).sum(), len(BILLS_R))) < p_lo
    X[m] = np.nan
    return X

Mtr, Mva = mnar_mask(Rtr, drv_tr), mnar_mask(Rva, drv_va)

col_mean = np.nanmean(Mtr, 0)
def impute_mean(X):
    return np.where(np.isnan(X), col_mean, X)

def impute_random(X, seed):
    """Fill each missing cell with a random OBSERVED value from that column."""
    r = np.random.default_rng(seed); out = X.copy()
    for j in range(X.shape[1]):
        obs = Mtr[:, j][~np.isnan(Mtr[:, j])]
        m = np.isnan(out[:, j])
        if m.any():
            out[m, j] = r.choice(obs, m.sum())
    return out

rows = {
    "reduced, complete data": auc_of(Rtr, Rva),
    "MNAR, native NaN handling": auc_of(Mtr, Mva),
    "MNAR, mean imputation": auc_of(impute_mean(Mtr), impute_mean(Mva)),
    "MNAR, random imputation": auc_of(impute_random(Mtr, 7), impute_random(Mva, 8)),
}
mcar_tr, mcar_va = Xc_tr.copy(), Xc_va.copy()
for X_ in (mcar_tr, mcar_va):
    X_[rng.random(X_.shape) < 0.15] = np.nan
rows["full design, complete data"] = auc_of(Xc_tr, Xc_va)
rows["full design, MCAR 15%, native"] = auc_of(mcar_tr, mcar_va)
mcar_mu = np.nanmean(mcar_tr, 0)
rows["full design, MCAR 15%, mean imputed"] = auc_of(
    np.where(np.isnan(mcar_tr), mcar_mu, mcar_tr),
    np.where(np.isnan(mcar_va), mcar_mu, mcar_va))

mv = pd.Series(rows, name="valid AUC (mean of 3 seeds)").to_frame()
display(mv.round(4))

a = rows["reduced, complete data"]
b = rows["MNAR, native NaN handling"]
c = rows["MNAR, mean imputation"]
d = rows["MNAR, random imputation"]
print(f"1. Informative missingness is worth {b-a:+.4f} AUC: the reduced design")
print(f"   scores {a:.4f} with COMPLETE data and {b:.4f} once 80% of the bills")
print("   vanish for delinquent customers. DELETING DATA MADE THE MODEL BETTER,")
print("   because the pattern of what is missing carries information the")
print("   surviving columns do not.")
print(f"\n2. Native NaN handling ({b:.4f}) and mean imputation ({c:.4f}) TIE.")
print("   That surprised me, and the explanation is worth knowing: imputing a")
print("   single constant leaves a fingerprint -- every masked cell now holds")
print("   the exact same value -- and a tree can simply split around it. Mean")
print("   imputation did not destroy the signal; it re-encoded it.")
print(f"\n3. Random imputation from the observed distribution scores {d:.4f}")
print(f"   ({d-b:+.4f}). THAT is what actually destroys the information: the")
print("   masked cells are no longer distinguishable from real ones.")
print("\nThe rule, then, is not 'XGBoost handles missing data better'. It is:")
print("preserve the fact that a value was missing. Native NaN handling is the")
print("cleanest way to guarantee that, an explicit is_missing indicator column")
print("is just as good, and any imputation that blends the blanks into the")
print("observed distribution throws away signal. In financial data missingness")
print("is usually informative -- the instrument did not trade, the company has")
print("not reported, the client has no history -- so this matters constantly.")

# %%
# Monotone constraints: encode what you already know
mono = [0] * len(CNAMES)
for c in ("pay_stat_1", "pay_stat_max", "n_months_late", "utilisation"):
    mono[CNAMES.index(c)] = 1                        # +1 = must be non-decreasing
mp = dict(base_params); mp["monotone_constraints"] = "(" + ",".join(map(str, mono)) + ")"
bst_mono = xgb.train(mp, dtr, 600, evals=[(dva, "v")],
                     early_stopping_rounds=40, verbose_eval=False)

def partial_dependence(booster, X, j, grid, feature_names):
    out = []
    for v in grid:
        Xp = X.copy(); Xp[:, j] = v
        out.append(booster.predict(xgb.DMatrix(Xp, feature_names=feature_names)).mean())
    return np.array(out)

j = CNAMES.index("pay_stat_1")
grid = np.arange(-2, 9)
pd_free = partial_dependence(bst_c, Xc_va[:3000], j, grid, CNAMES)
pd_mono = partial_dependence(bst_mono, Xc_va[:3000], j, grid, CNAMES)

plt.figure(figsize=(6.5, 3))
plt.plot(grid, pd_free, "o-", label="unconstrained")
plt.plot(grid, pd_mono, "s-", label="monotone_constraints=+1")
plt.xlabel("pay_stat_1 (months of delay)"); plt.ylabel("mean predicted P(default)")
plt.legend(fontsize=8); plt.title("partial dependence: constraints buy you sane tails")
plt.tight_layout(); plt.show()
print(f"unconstrained valid AUC {roc_auc_score(yc_va, bst_c.predict(dva)):.4f}"
      f"   monotone valid AUC {roc_auc_score(yc_va, bst_mono.predict(dva)):.4f}")
print("Almost no cost in AUC, and the model is now guaranteed to behave")
print("sensibly for delays it barely saw in training. On a real desk this is")
print("often worth more than a third decimal place of AUC.")

# %% [markdown]
# ---
# ## 11. The scoreboard on both datasets
#
# Everything trained the same way, evaluated with the metrics from notebook 03.

# %%
def clf_report(y, p, thresh=None):
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 f1_score, roc_auc_score, average_precision_score,
                                 log_loss, brier_score_loss)
    if thresh is None:                                # pick F1-optimal on this set
        ts = np.linspace(0.05, 0.9, 60)
        thresh = ts[np.argmax([f1_score(y, p > t) for t in ts])]
    yh = p > thresh
    return {"threshold": thresh, "accuracy": accuracy_score(y, yh),
            "precision": precision_score(y, yh), "recall": recall_score(y, yh),
            "f1": f1_score(y, yh), "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p),
            "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p)}

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

sc_mu, sc_sd = Xc_tr.mean(0), Xc_tr.std(0) + 1e-12
lr = LogisticRegression(max_iter=3000).fit((Xc_tr - sc_mu)/sc_sd, yc_tr)
rf_c = RandomForestClassifier(300, max_depth=12, min_samples_leaf=10,
                              n_jobs=-1, random_state=0).fit(Xc_tr, yc_tr)
one_tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=50,
                                  random_state=0).fit(Xc_tr, yc_tr)

preds_va = {
    "constant = base rate": np.full(len(yc_va), yc_tr.mean()),
    "logistic regression": lr.predict_proba((Xc_va - sc_mu)/sc_sd)[:, 1],
    "single tree (depth 4)": one_tree.predict_proba(Xc_va)[:, 1],
    "random forest (300)": rf_c.predict_proba(Xc_va)[:, 1],
    "XGBoost": bst_c.predict(dva),
    "XGBoost + monotone": bst_mono.predict(dva),
}
board = pd.DataFrame({k: clf_report(yc_va, v) for k, v in preds_va.items()}).T
display(board.round(4))
pbase = yc_va.mean()
order = board.drop(index="constant = base rate")["roc_auc"].sort_values(ascending=False)
print("CREDIT DEFAULT (validation). Ranking by AUC:")
for i, (nm, v) in enumerate(order.items(), 1):
    print(f"  {i}. {nm:24s} {v:.4f}")
print("\nBoosting on top and the single tree at the bottom is the usual shape.")
print("Note that plain logistic regression beats the depth-4 tree here -- a")
print("single shallow tree is a weak model, and 'trees beat linear models' is")
print("only true of ENSEMBLES of them.")
print(f"\nBaselines you must compare against:")
print(f"  accuracy of always predicting 'no default' : {1-pbase:.4f}")
print(f"  F1 of always predicting 'default'          : {2*pbase/(1+pbase):.4f}"
      "   <- NOT zero!")
print(f"  ROC-AUC of any constant forecast           : 0.5000")
print(f"  PR-AUC of any constant forecast            : {pbase:.4f} (the base rate)")
print("\nThat second line is why the 'constant = base rate' row above shows F1 =")
print(f"{board.loc['constant = base rate','f1']:.3f}: at an F1-optimal threshold a constant forecast")
print("becomes 'always predict default', which has perfect recall. An F1 of")
print(f"{board['f1'].max():.3f} must be read against {2*pbase/(1+pbase):.3f}, not against 0.")
print(f"\nNote also how little ACCURACY separates the models "
      f"({board['accuracy'].iloc[1:].min():.3f} to {board['accuracy'].max():.3f})")
print(f"versus AUC ({board['roc_auc'].iloc[1:].min():.3f} to {board['roc_auc'].max():.3f}) "
      f"and PR-AUC ({board['pr_auc'].iloc[1:].min():.3f} to {board['pr_auc'].max():.3f}).")

# final, single look at the test set with the model chosen on validation
best_model = board["roc_auc"].idxmax()
p_te = {"XGBoost": bst_c.predict(dte), "XGBoost + monotone": bst_mono.predict(dte),
        "random forest (300)": rf_c.predict_proba(Xc_te)[:, 1]}.get(
            best_model, bst_c.predict(dte))
thr = board.loc[best_model, "threshold"]
print(f"\nselected on validation: {best_model}")
print("TEST metrics: " + "  ".join(f"{k}={v:.4f}"
      for k, v in clf_report(yc_te, p_te, thr).items()))

# %%
# Regression: forecasting realised volatility.
# Select the XGBoost configuration on validation rather than guessing one.
dm_tr = xgb.DMatrix(Xm_tr, label=ym_tr, feature_names=MF)
dm_va = xgb.DMatrix(Xm_va, label=ym_va, feature_names=MF)
dm_te = xgb.DMatrix(Xm_te, label=ym_te, feature_names=MF)

cfgs = [
    dict(max_depth=2, eta=0.05, min_child_weight=50, reg_lambda=2.0),
    dict(max_depth=3, eta=0.05, min_child_weight=50, reg_lambda=2.0),
    dict(max_depth=3, eta=0.03, min_child_weight=200, reg_lambda=5.0),
    dict(max_depth=5, eta=0.03, min_child_weight=20, reg_lambda=2.0),
]
cand = []
for c in cfgs:
    pr = {"objective": "reg:squarederror", "eval_metric": "rmse",
          "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist",
          "nthread": 8, "seed": 0, **c}
    b = xgb.train(pr, dm_tr, 3000, evals=[(dm_va, "valid")],
                  early_stopping_rounds=60, verbose_eval=False)
    cand.append({**c, "rounds": b.best_iteration,
                 "valid MSE": mse(ym_va, b.predict(dm_va)), "booster": b})
cand_df = pd.DataFrame(cand).drop(columns="booster")
display(cand_df.round(6))
bst_m = cand[int(cand_df["valid MSE"].idxmin())]["booster"]
print(f"selected: {cfgs[int(cand_df['valid MSE'].idxmin())]}, "
      f"{bst_m.best_iteration} rounds")

Zt = (Xm_tr - Xm_tr.mean(0)) / Xm_tr.std(0)
Zv = (Xm_va - Xm_tr.mean(0)) / Xm_tr.std(0)
Ze = (Xm_te - Xm_tr.mean(0)) / Xm_tr.std(0)
ridge_m = Ridge(10.0).fit(Zt, ym_tr)
rf_m = RandomForestRegressor(300, max_depth=12, min_samples_leaf=20, n_jobs=-1,
                             random_state=0).fit(Xm_tr, ym_tr)
tree_m = DecisionTree("mse", 6, 20).fit(Xm_tr, ym_tr)

reg_board = {}
for nm, pv, pe in [
    ("ridge (notebook 02)", ridge_m.predict(Zv), ridge_m.predict(Ze)),
    ("single tree depth 6", tree_m.predict(Xm_va), tree_m.predict(Xm_te)),
    ("random forest (300)", rf_m.predict(Xm_va), rf_m.predict(Xm_te)),
    ("XGBoost (tuned)", bst_m.predict(dm_va), bst_m.predict(dm_te)),
]:
    reg_board[nm] = {"valid MSE": mse(ym_va, pv), "valid RMSE": np.sqrt(mse(ym_va, pv)),
                     "valid MAE": float(np.abs(ym_va - pv).mean()),
                     "valid R2": r2(ym_va, pv, ym_tr.mean()),
                     "valid IC": float(np.corrcoef(pv, ym_va)[0, 1]),
                     "test R2": r2(ym_te, pe, ym_tr.mean())}
reg_df = pd.DataFrame(reg_board).T
display(reg_df.round(5))

winner = reg_df["valid R2"].idxmax()
print(f"WINNER on validation: {winner}")
print("\nThis is the result, and it is not the one the marketing suggests:")
print(f"  ridge           valid R2 {reg_df.loc['ridge (notebook 02)','valid R2']:.4f}"
      f"   test R2 {reg_df.loc['ridge (notebook 02)','test R2']:.4f}")
print(f"  XGBoost (tuned) valid R2 {reg_df.loc['XGBoost (tuned)','valid R2']:.4f}"
      f"   test R2 {reg_df.loc['XGBoost (tuned)','test R2']:.4f}")
print("\nA plain ridge regression beats a tuned gradient-boosted ensemble on")
print("this target. Three reasons, all worth being able to give:")
print(" 1. The relationship really is close to linear -- future realised vol is")
print("    roughly a weighted average of recent realised vols. That is exactly")
print("    the HAR-RV model (Corsi 2009), a linear regression on 1/5/22-day")
print("    realised vol, which remains a hard benchmark in the literature.")
print(" 2. The target is non-stationary and trends upward in level during")
print("    crises; trees cannot extrapolate past training leaf values (see")
print("    section 5), and the test period contains vol levels the training")
print("    period did not.")
print(" 3. Overlapping 21-day targets mean the effective sample size is ~n/21,")
print("    so the flexible model has far less independent data than it looks.")
print("\nKnowing when NOT to reach for boosting is a stronger signal in an")
print("interview than knowing how to tune it. Exercise 7 asks you to fix this")
print("by changing the TARGET rather than the model.")

# %%
# Feature importance three ways, on the real XGBoost model
imp_types = {"weight": "number of splits using the feature",
             "gain": "AVERAGE gain when it is used",
             "total_gain": "TOTAL gain summed over its splits",
             "cover": "average Hessian mass it touches"}
imp_x = pd.DataFrame({k: pd.Series(bst_c.get_score(importance_type=k))
                      for k in imp_types}).fillna(0)
imp_x["share of total gain"] = imp_x["total_gain"] / imp_x["total_gain"].sum()
display(imp_x.sort_values("total_gain", ascending=False).head(12).round(4))
print("importance_type meanings:")
for k, v in imp_types.items():
    print(f"  {k:8s} {v}")
print("\n'total_gain' (or its share) is the one to report; 'weight' over-credits")
print("continuous features")
print("for the same reason impurity importance does (they offer more candidate")
print("split points). Compare with the permutation ranking in section 7.")

# %% [markdown]
# ---
# ## 12. Tuning guide, and why GBDTs beat neural nets on tabular data
#
# ### The order to tune in
#
# | Priority | Parameter | Typical range | Notes |
# |---|---|---|---|
# | 1 | `eta` + `num_boost_round` | 0.01–0.1 + early stopping | always tune together; they trade off exactly |
# | 2 | `max_depth` | 3–8 | depth $d$ ⇒ interactions of order $d$; deeper needs more data |
# | 3 | `min_child_weight` | 1–100 | the strongest anti-overfitting knob on noisy financial data |
# | 4 | `subsample`, `colsample_bytree` | 0.5–1.0 | 0.8/0.8 is a good default; adds regularisation and speed |
# | 5 | `reg_lambda`, `gamma` | 0–10, 0–5 | second-order fine tuning |
# | — | `n_estimators` | **never tune directly** | that is what early stopping is for |
#
# Practical process: fix `eta=0.05`, tune depth and `min_child_weight` on a
# **walk-forward** split (notebook 02 §7 — a random split will lie to you),
# then lower `eta` and raise the rounds for the final model.
#
# ### Why GBDTs win on tabular data — the interview answer
#
# 1. **Inductive bias matches the data.** Tabular features are heterogeneous
#    with sharp thresholds and irrelevant columns. Axis-aligned splits express
#    that naturally; an MLP must learn to ignore features and to build steps out
#    of smooth activations.
# 2. **Invariance to feature scaling and monotone transforms**, so no
#    preprocessing decisions to get wrong.
# 3. **Robust to uninformative features** — a split on noise yields no gain and
#    simply never happens. An MLP has to learn to zero those weights.
# 4. **Handles missing values natively.**
# 5. **Cheap and reliable to train.** No architecture search, no learning-rate
#    schedule, no seed lottery.
#
# Where neural nets take over: raw sequences, images, text, very large data, and
# whenever you need **representation learning** or an end-to-end differentiable
# pipeline. That is why notebooks 05 and 06 exist — and note that the two are
# combinable, e.g. an MLP or transformer producing features that a GBDT consumes.

# %%
depths = [2, 3, 4, 5, 6, 8]
mcws = [1, 5, 20, 100]
grid_rows = []
for d in depths:
    for w in mcws:
        pp = dict(base_params); pp.update({"max_depth": d, "min_child_weight": w})
        b = xgb.train(pp, dtr, 800, evals=[(dva, "v")], early_stopping_rounds=40,
                      verbose_eval=False)
        grid_rows.append({"max_depth": d, "min_child_weight": w,
                          "best_round": b.best_iteration,
                          "valid logloss": b.best_score,
                          "valid AUC": roc_auc_score(yc_va, b.predict(dva))})
grid_df = pd.DataFrame(grid_rows)
piv = grid_df.pivot(index="max_depth", columns="min_child_weight", values="valid AUC")
display(piv.round(4).style.background_gradient(cmap="viridis", axis=None)
        .format("{:.4f}").set_caption("valid AUC by depth x min_child_weight"))
bestrow = grid_df.loc[grid_df["valid AUC"].idxmax()]
print(f"best: max_depth={bestrow['max_depth']:.0f}, "
      f"min_child_weight={bestrow['min_child_weight']:.0f}, "
      f"AUC={bestrow['valid AUC']:.4f}, at round {bestrow['best_round']:.0f}")
print(f"worst in the grid: AUC={grid_df['valid AUC'].min():.4f}")
print(f"\nspread across the whole grid: only "
      f"{grid_df['valid AUC'].max()-grid_df['valid AUC'].min():.4f} of AUC.")
print("That is typical and worth internalising: XGBoost with sane defaults and")
print("early stopping is already close to tuned. Time spent on features beats")
print("time spent on hyperparameters, almost always.")

# %% [markdown]
# ---
# ## 13. Exercises
#
# 1. **Derive the leaf weight.** From
#    $\sum_{i\in j}[g_iw + \frac12 h_iw^2] + \frac{\lambda}{2}w^2$, differentiate
#    with respect to $w$ and obtain $w^*=-G/(H+\lambda)$; substitute back to get
#    the $-\frac12 G^2/(H+\lambda)$ objective and hence the gain formula.
# 2. **Entropy instead of Gini.** Add `criterion="entropy"` to `DecisionTree`
#    (remember the prefix-sum trick still applies) and check how often the two
#    pick a different root split across the 31 credit features.
# 3. **Implement `gamma`.** Add minimum-gain pruning to `DecisionTree` and plot
#    the number of nodes against $\gamma$. How does it compare with the
#    `ccp_alpha` path?
# 4. **min_child_weight is not a row count.** For `binary:logistic`,
#    $h_i=p_i(1-p_i)\le 0.25$. How many rows must a leaf contain, at minimum, to
#    satisfy `min_child_weight=5`? What happens to that number as the model
#    becomes more confident? Explain why this makes it a *better*
#    regulariser than `min_samples_leaf`.
# 5. **Boost on a custom objective.** Implement Huber loss
#    ($g$ and $h$ by hand) in `mini_xgboost`, run it on `y_ret_fwd1`, and
#    compare against squared error. Financial targets have fat tails — does
#    robustness help?
# 6. **Walk-forward tuning.** Redo the §12 grid using
#    `qdata.walk_forward_splits` on the market panel instead of a single split.
#    Does the chosen `max_depth` change? By how much does the single-split
#    result overstate performance?
# 7. **Extrapolation, fixed.** Retrain the vol model on
#    $\log(y_{\text{vol,fwd21}})$ and predict $\exp(\hat y)$. Does the
#    saturation of §5 improve? Now try predicting the *ratio*
#    $y_{\text{fwd}}/\text{vol}_{21}$. Which framing generalises best into the
#    crisis period?
# 8. **Forest vs boosting under noise.** Add 50 pure-noise features to the
#    market panel and re-run both. Which degrades more, and does the variance
#    formula of §6 explain it?
#
# ---
# **Next:** [05 · Multilayer perceptrons in PyTorch](05_mlp.ipynb)
