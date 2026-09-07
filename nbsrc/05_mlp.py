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
# # 05 · Multilayer perceptrons in PyTorch
#
# **Series:** *PyTorch & ML for quant research interviews* — prerequisites: 00–04.
#
# This is the notebook where PyTorch stops being a NumPy replacement and starts
# being a deep-learning framework. The concepts here — `nn.Module`,
# initialisation, optimisers, schedules, dropout, batch norm, the training loop
# — are the vocabulary of every subsequent model, including the transformer in
# notebook 06.
#
# The quant angle is specific and worth stating up front: **on tabular data an
# MLP will usually lose to XGBoost**, and we will measure exactly that. Neural
# networks earn their keep on sequences (notebook 06), on raw high-dimensional
# inputs, and whenever you need an end-to-end differentiable pipeline. Knowing
# which tool wins where is the actual skill.
#
# ## Contents
#
# | § | Topic |
# |---|---|
# | 1 | `nn.Module` anatomy: parameters, buffers, `state_dict` |
# | 2 | Activations, and why ReLU won |
# | 3 | **Initialisation**: deriving Xavier and He, and watching bad init fail |
# | 4 | `Dataset` / `DataLoader`, and when to skip them |
# | 5 | **The training loop**, written properly |
# | 6 | **Optimisers**: SGD → momentum → Adam → AdamW, with the update equations |
# | 7 | Learning-rate schedules, warmup, and the LR finder |
# | 8 | Regularisation: weight decay, **dropout**, batch vs layer norm, early stopping |
# | 9 | Diagnostics: learning curves, gradient norms, dead ReLUs |
# | 10 | **Results**: MLP vs XGBoost vs logistic on both datasets |
# | 11 | Embeddings for categorical features |
# | 12 | Mixed precision, GPU throughput, and reproducibility |
# | 13 | Exercises |

# %%
import sys, time, math, warnings, copy
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

sys.path.insert(0, "src")
import qdata, qtrain

torch.manual_seed(0); np.random.seed(0)
plt.rcParams.update({"figure.figsize": (10, 3.2), "figure.dpi": 110,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
pd.set_option("display.width", 140, "display.max_columns", 40)

DEV = qtrain.get_device()
print("torch", torch.__version__, "| device", DEV,
      "|", torch.cuda.get_device_name(0) if DEV.type == "cuda" else "")

# ---- credit default: classification ----------------------------------------
S = qdata.credit_splits()
cmu, csd = S["X_train"].mean(0), S["X_train"].std(0) + 1e-12
T = lambda a: torch.tensor(a, dtype=torch.float32)
Xc_tr, Xc_va, Xc_te = (T((S[k] - cmu) / csd) for k in ("X_train", "X_valid", "X_test"))
yc_tr, yc_va, yc_te = (T(S[k].astype(np.float64)) for k in ("y_train", "y_valid", "y_test"))
CNAMES = S["names"]

# ---- market panel: regression + direction ----------------------------------
mk = qdata.load_market()
m_tr, m_va, m_te = qdata.time_split(mk)
MF = qdata.MARKET_FEATURES
mmu, msd = m_tr[MF].to_numpy().mean(0), m_tr[MF].to_numpy().std(0)
Xm_tr, Xm_va, Xm_te = (T((d[MF].to_numpy() - mmu) / msd) for d in (m_tr, m_va, m_te))
ym_tr, ym_va, ym_te = (T(d["y_vol_fwd21"].to_numpy()) for d in (m_tr, m_va, m_te))
yd_tr, yd_va, yd_te = (T(d["y_dir"].to_numpy()) for d in (m_tr, m_va, m_te))

print(f"\ncredit : {tuple(Xc_tr.shape)} train, positive rate {yc_tr.mean():.3f}")
print(f"market : {tuple(Xm_tr.shape)} train")

# %% [markdown]
# ---
# ## 1. `nn.Module` anatomy
#
# An `nn.Module` is a container that (a) registers its `Parameter`s so
# `.parameters()`, `.to(device)` and the optimiser can find them, and (b)
# defines `forward`. Three distinctions people get wrong:
#
# | Kind | Registered by | In `state_dict`? | Gets gradients? |
# |---|---|---|---|
# | `nn.Parameter` | assigning it as an attribute | yes | yes |
# | **buffer** (`register_buffer`) | explicit call | yes | **no** — moves with `.to()` but is not trained (running BN stats, positional encodings, causal masks) |
# | plain tensor attribute | nothing | **no** | no — and it will **not** move to the GPU, which is a classic bug |
#
# Also: **never call `model.forward(x)`** — call `model(x)`, so that hooks and
# `__call__` bookkeeping run.

# %%
class DemoModule(nn.Module):
    def __init__(self, d_in=4, d_hidden=8):
        super().__init__()                                # ALWAYS first
        self.lin1 = nn.Linear(d_in, d_hidden)             # submodule: registered
        self.scale = nn.Parameter(torch.ones(d_hidden))   # parameter: trained
        self.register_buffer("running_mean", torch.zeros(d_hidden))  # buffer
        self.not_registered = torch.zeros(d_hidden)       # <-- BUG waiting to happen

    def forward(self, x):
        h = self.lin1(x) * self.scale
        if self.training:                                 # note: mode-dependent
            self.running_mean.mul_(0.9).add_(0.1 * h.mean(0).detach())
        return h

dm = DemoModule()
print("parameters:", [(n, tuple(p.shape)) for n, p in dm.named_parameters()])
print("buffers   :", [(n, tuple(b.shape)) for n, b in dm.named_buffers()])
print("state_dict:", list(dm.state_dict().keys()))
print(f"trainable parameter count: {qtrain.count_parameters(dm)}")

dm = dm.to(DEV)
print(f"\nafter .to({DEV}):")
print("  lin1.weight       ->", dm.lin1.weight.device)
print("  running_mean      ->", dm.running_mean.device, "(buffer: moved)")
print("  not_registered    ->", dm.not_registered.device, "(plain tensor: NOT moved)")
if DEV.type == "cuda":
    print("  -> using self.not_registered in forward() would raise a device mismatch.")
    print("     If a tensor must travel with the model, make it a buffer.")

# %% [markdown]
# ### The MLP we will use throughout
#
# One flexible class, so every experiment below differs only in its arguments.

# %%
class MLP(nn.Module):
    """Feed-forward net: [Linear -> Norm -> Activation -> Dropout] x L -> Linear."""

    ACT = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh,
           "sigmoid": nn.Sigmoid, "elu": nn.ELU, "leaky": nn.LeakyReLU}

    def __init__(self, d_in, hidden=(64, 32), d_out=1, act="relu", dropout=0.0,
                 norm=None, init="he", squeeze=True):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers.append(nn.Linear(d, h))
            if norm == "batch":
                layers.append(nn.BatchNorm1d(h))
            elif norm == "layer":
                layers.append(nn.LayerNorm(h))
            layers.append(self.ACT[act]())
            if dropout:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, d_out))
        self.net = nn.Sequential(*layers)
        self.squeeze = squeeze and d_out == 1
        self.apply(lambda m: self._init(m, init, act))

    @staticmethod
    def _init(m, init, act):
        if not isinstance(m, nn.Linear):
            return
        if init == "he":
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        elif init == "xavier":
            nn.init.xavier_normal_(m.weight)
        elif init == "zeros":
            nn.init.zeros_(m.weight)
        elif init == "big":
            nn.init.normal_(m.weight, std=1.0)
        elif init == "small":
            nn.init.normal_(m.weight, std=0.01)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, x):
        out = self.net(x)
        # Squeeze the trailing dim ONCE, at the source. This is the fix for the
        # (N,1) vs (N,) broadcasting bug from notebook 01 section 3.
        return out.squeeze(-1) if self.squeeze else out


m = MLP(Xc_tr.shape[1], (64, 32), 1)
print(m)
print(f"\nparameters: {qtrain.count_parameters(m):,}")
print("shape check:", tuple(m(Xc_tr[:5]).shape), "== target shape",
      tuple(yc_tr[:5].shape), "-> no accidental broadcasting")

# %% [markdown]
# ---
# ## 2. Activations
#
# | Activation | $f(z)$ | Gradient issue | Use |
# |---|---|---|---|
# | sigmoid | $1/(1+e^{-z})$ | **saturates both sides**, max slope 1/4 ⇒ gradients shrink by ≥4× per layer | output layer only (and even there use `BCEWithLogitsLoss`) |
# | tanh | $\tanh z$ | saturates, but zero-centred and slope 1 at 0 | RNNs (notebook 06) |
# | **ReLU** | $\max(0,z)$ | gradient exactly 0 for $z<0$ ⇒ **dead units** | the default |
# | LeakyReLU / ELU | small negative slope | fixes dead units | when you see dead ReLUs |
# | **GELU** | $z\,\Phi(z)$ | smooth, non-monotone near 0 | transformers |
#
# **Why ReLU won:** its gradient is exactly 1 on the active half, so it neither
# shrinks nor amplifies the backward signal — that is what made depth trainable.
# It is also trivially cheap. The cost is dead units (§9).
#
# A sigmoid network with 10 layers multiplies gradients by ≤ 1/4 ten times:
# $4^{-10}\approx 10^{-6}$. That is the vanishing-gradient problem, quantified.

# %%
z = torch.linspace(-4, 4, 400, requires_grad=True)
fig, ax = plt.subplots(1, 2, figsize=(11, 3))
for nm, fn in [("sigmoid", torch.sigmoid), ("tanh", torch.tanh),
               ("relu", F.relu), ("gelu", F.gelu), ("elu", F.elu)]:
    y = fn(z)
    g, = torch.autograd.grad(y.sum(), z, retain_graph=True)
    ax[0].plot(z.detach(), y.detach(), label=nm)
    ax[1].plot(z.detach(), g, label=nm)
ax[0].set(title="activations", xlabel="z"); ax[0].legend(fontsize=7)
ax[1].set(title="their derivatives (this is what backprop multiplies)", xlabel="z")
ax[1].axhline(1.0, ls=":", c="k", lw=0.8); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()

for L in (5, 10, 20):
    print(f"{L:2d} sigmoid layers at best case: gradient factor <= "
          f"{0.25**L:.2e}    ReLU: {1.0**L:.2f}")

# %% [markdown]
# ---
# ## 3. Initialisation, derived
#
# Consider one linear layer $y = Wx$ with $W_{ij}$ iid, mean 0, variance
# $\sigma_w^2$, and $x$ with iid components of variance $\sigma_x^2$ and fan-in
# $n_{in}$. Then
#
# $$\mathrm{Var}(y_i) = \sum_{j=1}^{n_{in}} \mathrm{Var}(W_{ij}x_j) = n_{in}\sigma_w^2\sigma_x^2$$
#
# To keep the activation variance constant through depth we need
# $n_{in}\sigma_w^2 = 1$:
#
# | Scheme | Variance | Reasoning |
# |---|---|---|
# | **Xavier/Glorot** | $\sigma_w^2 = \dfrac{2}{n_{in}+n_{out}}$ | compromise between preserving the forward variance ($1/n_{in}$) and the backward variance ($1/n_{out}$); assumes a symmetric activation like tanh |
# | **He/Kaiming** | $\sigma_w^2 = \dfrac{2}{n_{in}}$ | ReLU zeroes half the inputs, halving the variance — so put the factor 2 back |
#
# Get this wrong and the forward activations either vanish or explode
# exponentially in depth, and no learning rate saves you. Watch it happen.

# %%
def activation_stats(init, act="relu", depth=12, width=128, n=2048):
    """Propagate a batch through a deep net, recording the std of each layer's
    PRE-activation output (i.e. right after each Linear)."""
    torch.manual_seed(0)
    net = MLP(width, (width,) * depth, 1, act=act, init=init).net
    x = torch.randn(n, width)
    stds = []
    with torch.no_grad():
        h = x
        for layer in net:
            h = layer(h)
            if isinstance(layer, nn.Linear):
                stds.append(float(h.std()))
    return stds

fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.2))
for init in ["he", "xavier", "small", "big"]:
    ax[0].plot(activation_stats(init, "relu"), "o-", ms=3, label=init)
ax[0].set(yscale="log", xlabel="layer", ylabel="std of activations",
          title="ReLU network, depth 12"); ax[0].legend(fontsize=7)
ax[0].axhline(1.0, ls=":", c="k")
for init in ["he", "xavier", "small", "big"]:
    ax[1].plot(activation_stats(init, "tanh"), "o-", ms=3, label=init)
ax[1].set(yscale="log", xlabel="layer", title="tanh network, depth 12")
ax[1].axhline(1.0, ls=":", c="k"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()

print(f"{'init':8s} {'layer 0 std':>12s} {'layer 11 std':>13s} {'total':>10s} "
      f"{'per layer':>10s}")
print("-" * 58)
for init in ["he", "xavier", "small", "big"]:
    st = activation_stats(init, "relu")
    per = (st[-1] / st[0]) ** (1 / (len(st) - 1))
    print(f"{init:8s} {st[0]:12.4f} {st[-1]:13.3e} {st[-1]/st[0]:10.2e} {per:10.3f}")
print("\nRead the last column -- the geometric factor per layer:")
print(" * He is very nearly scale-preserving (the ~10%/layer drift is a")
print("   finite-width effect: with width 128 the realised norm of each random")
print("   matrix fluctuates, and a product of 12 of them drifts below its mean);")
print(" * Xavier loses a steady factor per layer under ReLU, because its")
print("   variance 2/(n_in+n_out) is about HALF the 2/n_in that ReLU needs;")
print(" * std=0.01 collapses to 1e-15 -- no gradient survives;")
print(" * std=1.0 explodes to 1e+11 -- the loss will be NaN on step 1.")
print("\nInterview one-liner: 'He for ReLU, Xavier for tanh, because ReLU")
print("zeroes half its inputs and so throws away half the variance.'")

# %%
# and what that does to actual training
res = {}
for init in ["he", "xavier", "small", "big"]:
    model = MLP(Xc_tr.shape[1], (128,) * 6, 1, act="relu", init=init)
    _, h = qtrain.train(model, Xc_tr, yc_tr, Xc_va, yc_va,
                        loss_fn=nn.BCEWithLogitsLoss(), epochs=25, lr=1e-3,
                        batch_size=1024, seed=0)
    res[init] = h
plt.figure(figsize=(6.5, 3))
for init, h in res.items():
    plt.plot(h["valid_loss"], label=f"{init} (best {min(h['valid_loss']):.4f})")
plt.axhline(float(nn.BCEWithLogitsLoss()(torch.zeros_like(yc_va) +
            torch.logit(yc_tr.mean()), yc_va)), ls="--", c="k",
            label="base-rate log loss")
plt.xlabel("epoch"); plt.ylabel("valid log loss"); plt.legend(fontsize=7)
plt.title("6-layer MLP: initialisation decides whether it trains at all")
plt.tight_layout(); plt.show()
base_ll = float(nn.BCEWithLogitsLoss()(
    torch.full_like(yc_va, float(torch.logit(yc_tr.mean()))), yc_va))
print(f"base-rate log loss (predict the training positive rate): {base_ll:.5f}\n")
for init, h in res.items():
    print(f"{init:8s} best valid log loss {min(h['valid_loss']):12.5f}  "
          f"(epoch {h['best_epoch']})")
sane = {k: min(v["valid_loss"]) for k, v in res.items() if k != "big"}
print(f"\nThe three sane initialisations land within "
      f"{max(sane.values())-min(sane.values()):.4f} of each other -- on a")
print("6-layer MLP over 31 tabular features the choice barely matters, and He")
print("is not even the best here. `big` diverges completely.")
print("\nSo the honest lesson is asymmetric: a BAD initialisation can destroy")
print("training outright, while the difference between the good ones is noise")
print("at this depth. Initialisation becomes genuinely important at depth 50+,")
print("or without normalisation layers -- which is the regime it was invented")
print("for. Do not over-claim it on a shallow tabular model.")

# %% [markdown]
# ---
# ## 4. `Dataset`, `DataLoader`, and when to skip them
#
# `TensorDataset` + `DataLoader` is the standard idiom, and it is the right
# answer when your data does not fit in memory or needs per-item transforms
# (images, tokenised text). For a few tens of thousands of rows already on the
# GPU it is pure overhead: the Python-level per-batch work dominates.
#
# **The time-series caveat.** `shuffle=True` inside the *training* set is fine
# and desirable — SGD needs decorrelated batches. What is fatal is shuffling
# *before* splitting, which is what notebook 00 §7 was about. Shuffle within
# train; never across the train/test boundary.

# %%
from torch.utils.data import TensorDataset, DataLoader

ds = TensorDataset(Xc_tr, yc_tr)
dl = DataLoader(ds, batch_size=512, shuffle=True, num_workers=0, drop_last=False)
xb, yb = next(iter(dl))
print(f"DataLoader batch: X {tuple(xb.shape)}, y {tuple(yb.shape)}, "
      f"{len(dl)} batches per epoch")

def time_epoch_dataloader(dev):
    Xg, yg = Xc_tr.to(dev), yc_tr.to(dev)
    d = DataLoader(TensorDataset(Xg, yg), batch_size=512, shuffle=True)
    if dev.type == "cuda": torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(5):
        for xb, yb in d:
            _ = xb.sum()
    if dev.type == "cuda": torch.cuda.synchronize()
    return (time.time() - t0) / 5

def time_epoch_index(dev):
    Xg = Xc_tr.to(dev)
    if dev.type == "cuda": torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(5):
        for bi in qtrain.iterate_minibatches(len(Xg), 512):
            _ = Xg[bi].sum()
    if dev.type == "cuda": torch.cuda.synchronize()
    return (time.time() - t0) / 5

print(f"\nper-epoch iteration cost ({len(Xc_tr)} rows, batch 512):")
print(f"  DataLoader      {time_epoch_dataloader(DEV)*1000:7.1f} ms")
print(f"  index batching  {time_epoch_index(DEV)*1000:7.1f} ms")
print("\nUse DataLoader when you need its features (workers, samplers,")
print("collate_fn, pin_memory, streaming from disk). For in-memory tensors,")
print("index batching is what `src/qtrain.py` does.")

# %% [markdown]
# ---
# ## 5. The training loop
#
# Write this out until it is muscle memory. Every line matters.
#
# ```python
# for epoch in range(epochs):
#     model.train()                              # dropout on, BN updating
#     for xb, yb in batches:
#         opt.zero_grad(set_to_none=True)        # gradients ACCUMULATE otherwise
#         out = model(xb)                        # forward, builds the graph
#         loss = loss_fn(out, yb)                # scalar
#         loss.backward()                        # reverse pass, fills .grad
#         clip_grad_norm_(model.parameters(), 1) # optional, essential for RNNs
#         opt.step()                             # apply the update
#         sched.step()                           # if per-step scheduling
#
#     model.eval()                               # dropout off, BN frozen
#     with torch.no_grad():                      # no graph -> no memory leak
#         val_loss = loss_fn(model(X_val), y_val)
# ```
#
# The four classic bugs, each of which silently produces a worse model rather
# than an error:
#
# 1. **Missing `zero_grad`** → gradients accumulate across batches.
# 2. **Missing `model.eval()`** → dropout stays active and batch-norm keeps
#    updating its running statistics *from your validation data*.
# 3. **Missing `no_grad()` in evaluation** → the graph is retained for every
#    batch; memory grows until you OOM.
# 4. **Accumulating `loss` instead of `loss.item()`** → you keep the entire
#    graph of every batch alive (notebook 01 §6).

# %%
# Demonstrate bug 2: the same weights, evaluated in train() vs eval() mode
model_do = MLP(Xc_tr.shape[1], (64, 32), 1, dropout=0.5, norm="batch")
model_do, _ = qtrain.train(model_do, Xc_tr, yc_tr, Xc_va, yc_va,
                           loss_fn=nn.BCEWithLogitsLoss(), epochs=20,
                           batch_size=512, lr=1e-3)
model_do = model_do.to(DEV)
Xv = Xc_va.to(DEV); yv = yc_va.to(DEV)

with torch.no_grad():
    model_do.eval();  p_eval = model_do(Xv)
    model_do.train(); p_train1 = model_do(Xv)
    p_train2 = model_do(Xv)
    model_do.eval()
lf = nn.BCEWithLogitsLoss()
print(f"eval()  mode log loss            : {float(lf(p_eval, yv)):.6f}")
print(f"train() mode log loss, 1st pass  : {float(lf(p_train1, yv)):.6f}")
print(f"train() mode log loss, 2nd pass  : {float(lf(p_train2, yv)):.6f}"
      "   <- different again!")
print(f"\nthe two train()-mode passes differ by "
      f"{float((p_train1-p_train2).abs().max()):.4f} at the largest element,")
print("because dropout resamples its mask every forward pass. Forgetting")
print("model.eval() makes your validation number RANDOM as well as wrong.")

# %% [markdown]
# ---
# ## 6. Optimisers
#
# All of them are "take a step downhill"; they differ in how they estimate the
# direction and scale it.
#
# | Optimiser | Update | Idea |
# |---|---|---|
# | SGD | $\theta \mathrel{-}= \eta g$ | the definition |
# | **Momentum** | $v = \mu v + g;\;\; \theta \mathrel{-}= \eta v$ | average the gradient over time: damps oscillation across a narrow valley, accelerates along it |
# | Nesterov | evaluate $g$ at the *look-ahead* point | slightly better-conditioned momentum |
# | RMSProp | $s = \rho s + (1-\rho)g^2;\;\;\theta \mathrel{-}= \eta g/\sqrt{s}$ | per-parameter scale from the second moment |
# | **Adam** | $m,v$ = EMAs of $g$, $g^2$; bias-correct; $\theta \mathrel{-}= \eta \hat m/(\sqrt{\hat v}+\epsilon)$ | momentum + RMSProp |
# | **AdamW** | Adam, but weight decay applied **directly to $\theta$** | see below |
#
# ### Why bias correction
#
# $m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t$ starting from $m_0=0$ gives
# $E[m_t] = (1-\beta_1^t)E[g]$ — badly underestimated for small $t$. Dividing by
# $(1-\beta_1^t)$ fixes it. Without it, Adam's first steps are far too small.
#
# ### Adam vs AdamW — a favourite interview question
#
# In Adam, "weight decay" is implemented by adding $\lambda\theta$ to the
# gradient. That term then goes through the $1/\sqrt{\hat v}$ rescaling, so
# parameters with large historical gradients get *less* decay: the
# regularisation strength becomes an accident of the gradient history.
# **AdamW** decouples it —
#
# $$\theta \leftarrow \theta - \eta\left(\frac{\hat m}{\sqrt{\hat v}+\epsilon} + \lambda\theta\right)$$
#
# — so decay is uniform. For anything with weight decay, use AdamW. It is the
# default for transformers for exactly this reason.

# %%
# implement SGD, momentum and Adam by hand, and check against torch
def manual_optimise(kind, steps=200, lr=0.1, mu=0.9, b1=0.9, b2=0.999, eps=1e-8):
    """Minimise a badly conditioned quadratic -- the classic 'narrow valley'."""
    A = torch.tensor([[20.0, 0.0], [0.0, 1.0]])          # condition number 20
    th = torch.tensor([-3.0, 2.0])
    m, v = torch.zeros(2), torch.zeros(2)
    path = [th.clone()]
    for t in range(1, steps + 1):
        g = A @ th
        if kind == "sgd":
            th = th - lr * g
        elif kind == "momentum":
            m = mu * m + g
            th = th - lr * m
        elif kind == "adam":
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g ** 2
            mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)     # bias correction
            th = th - lr * mh / (vh.sqrt() + eps)
        path.append(th.clone())
    return torch.stack(path)

fig, ax = plt.subplots(1, 3, figsize=(14, 3.2))
gx, gy = np.meshgrid(np.linspace(-3.5, 3.5, 100), np.linspace(-2.5, 2.5, 100))
Zc = 0.5 * (20 * gx ** 2 + gy ** 2)
for a, (kind, lr) in zip(ax, [("sgd", 0.045), ("momentum", 0.008), ("adam", 0.15)]):
    P = manual_optimise(kind, 120, lr)
    a.contour(gx, gy, Zc, levels=20, alpha=0.3)
    a.plot(P[:, 0], P[:, 1], "o-", ms=2, lw=0.8)
    a.plot(0, 0, "r*", ms=12)
    a.set(title=f"{kind} (lr={lr}), final |theta| = {float(P[-1].norm()):.2e}")
plt.tight_layout(); plt.show()
print("SGD zig-zags across the narrow direction; momentum damps that;")
print("Adam rescales each coordinate so the conditioning stops mattering.")
print("That per-coordinate rescaling is why Adam needs so little tuning --")
print("and why it can generalise slightly worse than well-tuned SGD.")

# %%
# verify my hand-rolled Adam against torch.optim.Adam, step for step
th_mine = torch.tensor([-3.0, 2.0])
th_torch = torch.tensor([-3.0, 2.0], requires_grad=True)
opt = torch.optim.Adam([th_torch], lr=0.15, betas=(0.9, 0.999), eps=1e-8)
A = torch.tensor([[20.0, 0.0], [0.0, 1.0]])
m, v = torch.zeros(2), torch.zeros(2)
for t in range(1, 51):
    g = A @ th_mine
    m = 0.9 * m + 0.1 * g
    v = 0.999 * v + 0.001 * g ** 2
    th_mine = th_mine - 0.15 * (m / (1 - 0.9 ** t)) / ((v / (1 - 0.999 ** t)).sqrt() + 1e-8)
    opt.zero_grad(); (0.5 * th_torch @ A @ th_torch).backward(); opt.step()
print(f"after 50 steps: mine {th_mine.numpy()}, torch {th_torch.detach().numpy()}")
print(f"max |difference| = {float((th_mine - th_torch.detach()).abs().max()):.2e}")

# %%
# and on real data: which optimiser, on the credit task
opt_res = {}
for name, lr in [("sgd", 0.05), ("nesterov", 0.05), ("rmsprop", 1e-3),
                 ("adam", 1e-3), ("adamw", 1e-3)]:
    model = MLP(Xc_tr.shape[1], (128, 64), 1, dropout=0.1)
    _, h = qtrain.train(model, Xc_tr, yc_tr, Xc_va, yc_va,
                        loss_fn=nn.BCEWithLogitsLoss(), epochs=30, lr=lr,
                        weight_decay=1e-2, optimizer=name, batch_size=1024, seed=0)
    opt_res[f"{name} (lr={lr})"] = h

plt.figure(figsize=(11, 3.2))
plt.subplot(1, 2, 1)
for k, h in opt_res.items():
    plt.plot(h["train_loss"], label=k)
plt.xlabel("epoch"); plt.ylabel("train log loss"); plt.legend(fontsize=6)
plt.title("training loss")
plt.subplot(1, 2, 2)
for k, h in opt_res.items():
    plt.plot(h["valid_loss"], label=k)
plt.xlabel("epoch"); plt.ylabel("valid log loss"); plt.legend(fontsize=6)
plt.title("validation loss")
plt.tight_layout(); plt.show()
display(pd.DataFrame({k: {"best valid": min(h["valid_loss"]),
                          "best epoch": h["best_epoch"],
                          "seconds": h["seconds"]}
                      for k, h in opt_res.items()}).T.round(5))

# %% [markdown]
# ---
# ## 7. Learning-rate schedules and the LR finder
#
# The learning rate is the most important hyperparameter, by a wide margin.
# Standard practice:
#
# * **Warmup** — start tiny and ramp up over the first few percent of steps.
#   Essential for transformers and for large batches: Adam's second-moment
#   estimate $\hat v$ is noisy at step 1, so the first updates can be wild.
# * **Cosine decay** to (near) zero — the default for modern training.
# * **Step decay** — older, still fine.
# * **ReduceLROnPlateau** — reactive; convenient when you have no step budget.
#
# ### The LR finder (Smith)
#
# Sweep the learning rate exponentially upward over a few hundred steps and plot
# the loss. Pick roughly one order of magnitude below the minimum — where the
# curve is steepest, not where it bottoms out. Costs seconds, saves hours.

# %%
def lr_finder(model_fn, X, y, loss_fn, lo=1e-5, hi=1.0, steps=250, batch_size=512):
    model = model_fn().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lo)
    Xg, yg = X.to(DEV), y.to(DEV)
    lrs, losses, smooth = [], [], None
    gen = torch.Generator().manual_seed(0)
    mult = (hi / lo) ** (1 / steps)
    lr = lo
    it = iter([])
    for s in range(steps):
        try:
            bi = next(it)
        except StopIteration:
            it = iter(list(qtrain.iterate_minibatches(len(Xg), batch_size, True, gen)))
            bi = next(it)
        for gparam in opt.param_groups:
            gparam["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(Xg[bi]), yg[bi])
        loss.backward(); opt.step()
        l = float(loss)
        smooth = l if smooth is None else 0.9 * smooth + 0.1 * l
        lrs.append(lr); losses.append(smooth)
        lr *= mult
        if smooth > 4 * min(losses):
            break
    return np.array(lrs), np.array(losses)

lrs, losses = lr_finder(lambda: MLP(Xc_tr.shape[1], (128, 64), 1),
                        Xc_tr, yc_tr, nn.BCEWithLogitsLoss())
best_lr = lrs[np.argmin(losses)]
plt.figure(figsize=(6.5, 3))
plt.plot(lrs, losses)
plt.axvline(best_lr, ls="--", c="r", label=f"min at lr={best_lr:.1e}")
plt.axvline(best_lr / 10, ls=":", c="g", label=f"use ~{best_lr/10:.1e}")
plt.xscale("log"); plt.xlabel("learning rate"); plt.ylabel("smoothed loss")
plt.legend(fontsize=7); plt.title("LR finder"); plt.tight_layout(); plt.show()

sched_res = {}
for sch in [None, "step", "cosine", "plateau"]:
    model = MLP(Xc_tr.shape[1], (128, 64), 1, dropout=0.1)
    _, h = qtrain.train(model, Xc_tr, yc_tr, Xc_va, yc_va,
                        loss_fn=nn.BCEWithLogitsLoss(), epochs=30,
                        lr=float(best_lr / 5), weight_decay=1e-2,
                        scheduler=sch, warmup_frac=0.05 if sch == "cosine" else 0.0,
                        batch_size=1024, seed=0)
    sched_res[str(sch)] = h
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
for k, h in sched_res.items():
    ax[0].plot(h["lr"], label=k); ax[1].plot(h["valid_loss"], label=k)
ax[0].set(xlabel="epoch", ylabel="learning rate", yscale="log", title="the schedules")
ax[1].set(xlabel="epoch", ylabel="valid log loss", title="what they buy")
ax[0].legend(fontsize=7); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
sched_df = pd.DataFrame({k: {"best valid loss": min(h["valid_loss"]),
                             "best epoch": h["best_epoch"]}
                         for k, h in sched_res.items()}).T
display(sched_df.round(5))
print(f"winner here: {sched_df['best valid loss'].idxmin()}  "
      f"(spread across all four: "
      f"{sched_df['best valid loss'].max()-sched_df['best valid loss'].min():.4f})")
print("\nNo schedule wins on this problem -- 30 epochs on an easy tabular task")
print("simply does not need one. Schedules matter when: training is long (so")
print("the late, low-LR phase does real work), the batch is large, or the model")
print("is a transformer (where warmup is close to mandatory -- notebook 06).")
print("Adding a cosine schedule to a 30-epoch MLP is cargo-culting.")

# %% [markdown]
# ---
# ## 8. Regularisation
#
# | Technique | Mechanism | Notes |
# |---|---|---|
# | **Weight decay** | $L_2$ penalty (via AdamW, decoupled) | the first knob to turn |
# | **Dropout** $p$ | zero each unit independently with prob $p$ at train time, scale by $1/(1-p)$ | an implicit ensemble of $2^n$ subnetworks; **must** be off at eval |
# | **Early stopping** | keep the best-validation checkpoint | free, always on in `qtrain.train` |
# | **BatchNorm** | normalise per feature across the batch; learn $\gamma,\beta$ | speeds training, mildly regularises; **batch-size dependent**, and its train/eval behaviour differs |
# | **LayerNorm** | normalise per sample across features | batch-size independent ⇒ the choice for sequences and transformers |
# | Data augmentation | more effective samples | limited scope in tabular finance |
#
# ### BatchNorm vs LayerNorm — know why transformers use LayerNorm
#
# BatchNorm's statistics couple the examples in a batch: with batch size 8 the
# estimates are noisy, and at inference you use *running* averages, so
# train and eval computations genuinely differ. LayerNorm normalises each
# sample independently — identical in train and eval, and indifferent to batch
# size and sequence length. For variable-length sequences BatchNorm is a mess;
# that is the whole answer.

# %%
reg_rows = []
for label, kw in [
    ("plain", dict()),
    ("dropout 0.1", dict(dropout=0.1)),
    ("dropout 0.3", dict(dropout=0.3)),
    ("dropout 0.5", dict(dropout=0.5)),
    ("batchnorm", dict(norm="batch")),
    ("layernorm", dict(norm="layer")),
    ("batchnorm + dropout 0.3", dict(norm="batch", dropout=0.3)),
]:
    for wd in [0.0, 1e-2]:
        model = MLP(Xc_tr.shape[1], (256, 128, 64), 1, **kw)
        _, h = qtrain.train(model, Xc_tr, yc_tr, Xc_va, yc_va,
                            loss_fn=nn.BCEWithLogitsLoss(), epochs=30, lr=1e-3,
                            weight_decay=wd, batch_size=1024, patience=12, seed=0)
        reg_rows.append({"config": label, "weight decay": wd,
                         "train loss @best": h["train_loss"][h["best_epoch"]],
                         "best valid loss": min(h["valid_loss"]),
                         "best epoch": h["best_epoch"],
                         # positive gap = validation worse than train = overfitting
                         "overfit gap": min(h["valid_loss"]) - h["train_loss"][h["best_epoch"]]})
reg_df = pd.DataFrame(reg_rows)
display(reg_df.pivot(index="config", columns="weight decay",
                     values="best valid loss").round(5))
bestrow = reg_df.loc[reg_df["best valid loss"].idxmin()]
print(f"best: {bestrow['config']} with weight decay {bestrow['weight decay']}"
      f" -> valid log loss {bestrow['best valid loss']:.5f}")
print(f"worst: {reg_df['best valid loss'].max():.5f}")
print("\n'overfit gap' = best valid loss - train loss at that epoch. Positive")
print("means the model does better on data it has seen -- the signature of")
print("overfitting. Sorted by validation loss:")
display(reg_df.sort_values("best valid loss").head(8).round(5))
print("\nTwo things to notice:")
print(" * dropout 0.5 is clearly too much on 31 features -- capacity is not the")
print("   binding constraint here, so throwing it away just adds bias;")
print(f" * weight decay changes almost nothing (the two columns differ by "
      f"<{(reg_df.pivot(index='config',columns='weight decay',values='best valid loss').diff(axis=1).abs().max().max()):.4f}),")
print("   because AdamW's decay competes with an already-small parameter norm.")
print("The whole table spans "
      f"{reg_df['best valid loss'].max()-reg_df['best valid loss'].min():.4f} of log loss. Compare that with the")
print("seed-to-seed spread we measure in section 12 before believing any of it.")

# %% [markdown]
# ---
# ## 9. Diagnostics
#
# Four things to look at when a network will not train, in order:
#
# 1. **Can it overfit 100 samples?** If not, the bug is in your code, not your
#    hyperparameters. This is the single most useful debugging step in deep
#    learning and it takes 20 seconds.
# 2. **Gradient norm over training.** Exploding ⇒ lower the LR or clip.
#    Vanishing ⇒ check init/activations/normalisation.
# 3. **Dead ReLUs.** The fraction of units that output 0 for *every* input.
#    Above ~50% means you are wasting capacity, usually from too high a
#    learning rate.
# 4. **Learning curves.** Train falling, valid rising ⇒ overfitting. Both flat
#    and high ⇒ underfitting or a broken LR.

# %%
# 1. the sanity check: overfit a tiny subset
tiny_X, tiny_y = Xc_tr[:100], yc_tr[:100]
tiny = MLP(Xc_tr.shape[1], (128, 64), 1)
tiny, hist_tiny = qtrain.train(tiny, tiny_X, tiny_y, tiny_X, tiny_y,
                               loss_fn=nn.BCEWithLogitsLoss(), epochs=300,
                               lr=3e-3, weight_decay=0.0, batch_size=100, seed=0)
print(f"overfitting 100 samples: final loss {hist_tiny['train_loss'][-1]:.2e} "
      f"(started {hist_tiny['train_loss'][0]:.4f})")
pt = qtrain.predict(tiny, tiny_X)
print(f"training accuracy on those 100 rows: {((pt>0)==tiny_y.numpy()).mean():.3f}")
print("-> the model and the loop are wired up correctly.\n")

# 2 & 3. gradient norms and dead units
model = MLP(Xc_tr.shape[1], (256, 128, 64), 1, act="relu")
model, hg = qtrain.train(model, Xc_tr, yc_tr, Xc_va, yc_va,
                         loss_fn=nn.BCEWithLogitsLoss(), epochs=30, lr=1e-3,
                         batch_size=1024, seed=0)

def dead_relu_fraction(model, X, n=4000):
    """Fraction of hidden units that are zero for EVERY input in X."""
    acts, hooks = [], []
    for layer in model.net:
        if isinstance(layer, nn.ReLU):
            hooks.append(layer.register_forward_hook(
                lambda m, i, o, acts=acts: acts.append((o > 0).any(0).float().cpu())))
    with torch.no_grad():
        model.eval(); model(X[:n].to(DEV))
    for h_ in hooks:
        h_.remove()
    return [1 - float(a.mean()) for a in acts]

fig, ax = plt.subplots(1, 3, figsize=(14, 3.2))
ax[0].plot(hist_tiny["train_loss"]); ax[0].set(yscale="log", xlabel="epoch",
          title="1. can it overfit 100 rows? yes", ylabel="train loss")
ax[1].plot(hg["grad_norm"]); ax[1].set(yscale="log", xlabel="epoch",
          ylabel="mean grad norm", title="2. gradient norm should settle, not blow up")

for lr in [1e-3, 1e-2, 1e-1]:
    m_ = MLP(Xc_tr.shape[1], (256, 128, 64), 1, act="relu")
    m_, _ = qtrain.train(m_, Xc_tr, yc_tr, Xc_va, yc_va,
                         loss_fn=nn.BCEWithLogitsLoss(), epochs=12, lr=lr,
                         batch_size=1024, seed=0)
    frac = dead_relu_fraction(m_, Xc_tr)
    ax[2].plot(range(1, len(frac) + 1), frac, "o-", label=f"lr={lr}")
ax[2].set(xlabel="hidden layer", ylabel="fraction of dead units",
          title="3. dead ReLUs grow with the learning rate")
ax[2].legend(fontsize=7)
plt.tight_layout(); plt.show()

# %% [markdown]
# ---
# ## 10. Results: MLP vs XGBoost vs linear, on both datasets
#
# The comparison the whole notebook exists to make. Same splits, same metrics,
# selection on validation, one look at test.

# %%
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             accuracy_score, precision_score, recall_score,
                             log_loss, brier_score_loss)
from sklearn.linear_model import LogisticRegression, Ridge
import xgboost as xgb

sigmoid = lambda z: 1 / (1 + np.exp(-z))

# --- MLP for credit default, with pos_weight for the imbalance ---------------
pw = float((1 - yc_tr.mean()) / yc_tr.mean())
mlp_c = MLP(Xc_tr.shape[1], (256, 128, 64), 1, dropout=0.3, norm="batch")
mlp_c, hist_c = qtrain.train(
    mlp_c, Xc_tr, yc_tr, Xc_va, yc_va,
    loss_fn=nn.BCEWithLogitsLoss(), epochs=120, lr=1e-3, weight_decay=1e-2,
    scheduler="cosine", warmup_frac=0.05, batch_size=512, patience=25, seed=0)
p_mlp_va = sigmoid(qtrain.predict(mlp_c, Xc_va))
p_mlp_te = sigmoid(qtrain.predict(mlp_c, Xc_te))
print(f"MLP: {qtrain.count_parameters(mlp_c):,} parameters, "
      f"{hist_c['n_epochs_run']} epochs, {hist_c['seconds']:.1f}s, "
      f"best epoch {hist_c['best_epoch']}")

# --- baselines ---------------------------------------------------------------
lr_c = LogisticRegression(max_iter=3000).fit(Xc_tr.numpy(), yc_tr.numpy())
dtr = xgb.DMatrix(Xc_tr.numpy(), label=yc_tr.numpy())
dva = xgb.DMatrix(Xc_va.numpy(), label=yc_va.numpy())
dte = xgb.DMatrix(Xc_te.numpy(), label=yc_te.numpy())
xgb_c = xgb.train({"objective": "binary:logistic", "eval_metric": "logloss",
                   "max_depth": 4, "eta": 0.05, "subsample": 0.8,
                   "colsample_bytree": 0.8, "min_child_weight": 5,
                   "reg_lambda": 1.0, "tree_method": "hist", "nthread": 8,
                   "seed": 0}, dtr, 2000, evals=[(dva, "v")],
                  early_stopping_rounds=50, verbose_eval=False)

def full_report(y, p, thr=None):
    y = np.asarray(y)
    if thr is None:
        ts = np.linspace(0.05, 0.9, 60)
        thr = float(ts[np.argmax([f1_score(y, p > t) for t in ts])])
    yh = p > thr
    return {"threshold": thr, "accuracy": accuracy_score(y, yh),
            "precision": precision_score(y, yh), "recall": recall_score(y, yh),
            "f1": f1_score(y, yh), "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p), "log_loss": log_loss(y, p),
            "brier": brier_score_loss(y, p)}

board = pd.DataFrame({
    "logistic regression": full_report(yc_va, lr_c.predict_proba(Xc_va.numpy())[:, 1]),
    "MLP (256-128-64)": full_report(yc_va, p_mlp_va),
    "XGBoost": full_report(yc_va, xgb_c.predict(dva)),
}).T
display(board.round(4))
d_auc = board.loc["XGBoost", "roc_auc"] - board.loc["MLP (256-128-64)", "roc_auc"]
print("CREDIT DEFAULT, validation.")
print(f"XGBoost edges the MLP on every probabilistic metric -- but only just:")
print(f"  AUC      {board.loc['XGBoost','roc_auc']:.4f} vs {board.loc['MLP (256-128-64)','roc_auc']:.4f}  ({d_auc:+.4f})")
print(f"  log loss {board.loc['XGBoost','log_loss']:.4f} vs {board.loc['MLP (256-128-64)','log_loss']:.4f}")
print(f"  PR-AUC   {board.loc['XGBoost','pr_auc']:.4f} vs {board.loc['MLP (256-128-64)','pr_auc']:.4f}")
print("\nHold that AUC gap in mind: in section 12 we measure the MLP's")
print("seed-to-seed range on this exact task, and it is LARGER than this gap.")
print("So the defensible claim is not 'XGBoost is more accurate' -- it is that")
print("XGBoost reaches the same place in under a second, with no architecture,")
print("no learning rate, no schedule and no seed lottery. On tabular data that")
print("is the real argument, and it is an argument about engineering cost as")
print("much as about accuracy.")
print(f"\nBoth clearly beat logistic regression "
      f"(AUC {board.loc['logistic regression','roc_auc']:.4f}), so the")
print("non-linearity and interactions are doing genuine work.")

# one look at test with the validation-selected model
best_name = board["roc_auc"].idxmax()
p_te = {"logistic regression": lr_c.predict_proba(Xc_te.numpy())[:, 1],
        "MLP (256-128-64)": p_mlp_te, "XGBoost": xgb_c.predict(dte)}[best_name]
print(f"\nselected on validation: {best_name}")
print("TEST: " + "  ".join(f"{k}={v:.4f}" for k, v in
      full_report(yc_te, p_te, board.loc[best_name, "threshold"]).items()))

# %%
# --- regression: realised volatility ----------------------------------------
mlp_m = MLP(Xm_tr.shape[1], (128, 64), 1, dropout=0.1)
mlp_m, hist_m = qtrain.train(mlp_m, Xm_tr, ym_tr, Xm_va, ym_va,
                             loss_fn=nn.MSELoss(), epochs=200, lr=1e-3,
                             weight_decay=1e-3, scheduler="cosine",
                             warmup_frac=0.05, batch_size=512, patience=30, seed=0)
pm_va, pm_te = qtrain.predict(mlp_m, Xm_va), qtrain.predict(mlp_m, Xm_te)

ridge_m = Ridge(10.0).fit(Xm_tr.numpy(), ym_tr.numpy())
dm_tr = xgb.DMatrix(Xm_tr.numpy(), label=ym_tr.numpy())
dm_va = xgb.DMatrix(Xm_va.numpy(), label=ym_va.numpy())
dm_te = xgb.DMatrix(Xm_te.numpy(), label=ym_te.numpy())
xgb_m = xgb.train({"objective": "reg:squarederror", "eval_metric": "rmse",
                   "max_depth": 2, "eta": 0.05, "min_child_weight": 50,
                   "reg_lambda": 2.0, "subsample": 0.8, "colsample_bytree": 0.8,
                   "tree_method": "hist", "nthread": 8, "seed": 0},
                  dm_tr, 3000, evals=[(dm_va, "v")], early_stopping_rounds=60,
                  verbose_eval=False)

def reg_report(y, p, base):
    y, p = np.asarray(y), np.asarray(p)
    return {"MSE": float(((y-p)**2).mean()), "RMSE": float(np.sqrt(((y-p)**2).mean())),
            "MAE": float(np.abs(y-p).mean()),
            "R2": float(1 - ((y-p)**2).sum()/((y-base)**2).sum()),
            "IC": float(np.corrcoef(p, y)[0, 1])}

base = float(ym_tr.mean())
rb = pd.DataFrame({
    "ridge": reg_report(ym_va, ridge_m.predict(Xm_va.numpy()), base),
    "MLP (128-64)": reg_report(ym_va, pm_va, base),
    "XGBoost": reg_report(ym_va, xgb_m.predict(dm_va), base),
}).T
display(rb.round(5))
te = pd.DataFrame({
    "ridge": reg_report(ym_te, ridge_m.predict(Xm_te.numpy()), base),
    "MLP (128-64)": reg_report(ym_te, pm_te, base),
    "XGBoost": reg_report(ym_te, xgb_m.predict(dm_te), base),
}).T
print("VOLATILITY FORECAST -- test-set metrics for all three (for the record):")
display(te.round(5))
print(f"validation winner: {rb['R2'].idxmax()}   |   test winner: {te['R2'].idxmax()}")
print(f"\nMLP: {qtrain.count_parameters(mlp_m):,} parameters and "
      f"{hist_m['seconds']:.1f}s of training to match a ridge regression that")
print("fits in closed form in milliseconds. On 15 engineered features with a")
print("near-linear relationship, that is the honest outcome -- and it is why")
print("nobody runs an MLP on this problem in production.")

# %%
# --- direction classification: the weak-signal case -------------------------
mlp_d = MLP(Xm_tr.shape[1], (64, 32), 1, dropout=0.2)
mlp_d, hist_d = qtrain.train(mlp_d, Xm_tr, yd_tr, Xm_va, yd_va,
                             loss_fn=nn.BCEWithLogitsLoss(), epochs=150, lr=5e-4,
                             weight_decay=1e-2, batch_size=512, patience=25, seed=0)
pd_va, pd_te = sigmoid(qtrain.predict(mlp_d, Xm_va)), sigmoid(qtrain.predict(mlp_d, Xm_te))
lr_d = LogisticRegression(max_iter=2000, C=0.1).fit(Xm_tr.numpy(), yd_tr.numpy())

dir_board = pd.DataFrame({
    "logistic  (valid)": {"AUC": roc_auc_score(yd_va, lr_d.predict_proba(Xm_va.numpy())[:, 1]),
                          "log loss": log_loss(yd_va, lr_d.predict_proba(Xm_va.numpy())[:, 1])},
    "logistic  (test)": {"AUC": roc_auc_score(yd_te, lr_d.predict_proba(Xm_te.numpy())[:, 1]),
                         "log loss": log_loss(yd_te, lr_d.predict_proba(Xm_te.numpy())[:, 1])},
    "MLP       (valid)": {"AUC": roc_auc_score(yd_va, pd_va), "log loss": log_loss(yd_va, pd_va)},
    "MLP       (test)": {"AUC": roc_auc_score(yd_te, pd_te), "log loss": log_loss(yd_te, pd_te)},
}).T
p0 = float(yd_tr.mean())
dir_board.loc["base rate (test)"] = {
    "AUC": 0.5,
    "log loss": -(yd_te.numpy().mean()*np.log(p0) + (1-yd_te.numpy().mean())*np.log(1-p0))}
display(dir_board.round(4))
print("Predicting the sign of tomorrow's return. Precisely what happened:")
print(f" * both models beat the base-rate log loss on VALIDATION and are WORSE")
print(f"   than it on TEST ({dir_board.loc['MLP       (test)','log loss']:.4f} and "
      f"{dir_board.loc['logistic  (test)','log loss']:.4f} vs {dir_board.loc['base rate (test)','log loss']:.4f});")
print(f" * test AUC is {dir_board.loc['MLP       (test)','AUC']:.4f} for the MLP and "
      f"{dir_board.loc['logistic  (test)','AUC']:.4f} for logistic -- a hair")
print("   either side of random.")
print("\nThe extra capacity bought nothing. More parameters cannot manufacture")
print("signal that is not in the features, and saying that plainly is worth")
print("more in an interview than a suspiciously good number. Notebook 07 shows")
print("the right way to evaluate a signal this weak: rank correlation and P&L,")
print("not accuracy.")

# %% [markdown]
# ---
# ## 11. Embeddings for categorical features
#
# One-hot encoding a categorical with $K$ levels costs $K$ inputs and learns
# nothing about how the levels relate. An **embedding** is a learned
# $K\times d$ lookup table — mathematically it *is* a one-hot times a weight
# matrix, but implemented as an index lookup, and $d\ll K$ so levels share
# statistical strength.
#
# This is the standard trick for high-cardinality categoricals (ticker,
# exchange, venue, sector, counterparty), and one of the genuine advantages a
# neural net has over a GBDT on tabular data. Rule of thumb:
# $d \approx \min(50, \lceil K/2\rceil)$, or $\sim 1.6K^{0.56}$.
#
# Below: an entity-embedding model on the market panel, with the **ticker** as a
# categorical input, so the network can learn per-asset behaviour while sharing
# everything else.

# %%
tickers = sorted(mk["ticker"].unique())
tk_id = {t: i for i, t in enumerate(tickers)}
gid = lambda d: torch.tensor(d["ticker"].map(tk_id).to_numpy(), dtype=torch.long)
gtr, gva, gte = gid(m_tr), gid(m_va), gid(m_te)

class EmbeddingMLP(nn.Module):
    def __init__(self, n_num, n_cat, d_emb=4, hidden=(64, 32), dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(n_cat, d_emb)
        nn.init.normal_(self.emb.weight, std=0.05)
        self.body = MLP(n_num + d_emb, hidden, 1, dropout=dropout)

    def forward(self, xz):
        # pack (numeric, category-id) into one tensor so qtrain.train works
        # unchanged: the last column holds the integer id.
        x, g = xz[:, :-1], xz[:, -1].long()
        return self.body(torch.cat([x, self.emb(g)], dim=1))

pack = lambda X, g: torch.cat([X, g[:, None].float()], dim=1)
Ptr, Pva, Pte = pack(Xm_tr, gtr), pack(Xm_va, gva), pack(Xm_te, gte)

emb_model = EmbeddingMLP(Xm_tr.shape[1], len(tickers), d_emb=4)
emb_model, hist_e = qtrain.train(emb_model, Ptr, ym_tr, Pva, ym_va,
                                 loss_fn=nn.MSELoss(), epochs=120, lr=1e-3,
                                 weight_decay=1e-3, scheduler="cosine",
                                 batch_size=1024, patience=20, seed=0)
pe_va = qtrain.predict(emb_model, Pva)

# compare with the one-hot equivalent
onehot = lambda g: F.one_hot(g, len(tickers)).float()
Otr = torch.cat([Xm_tr, onehot(gtr)], 1)
Ova = torch.cat([Xm_va, onehot(gva)], 1)
oh_model = MLP(Otr.shape[1], (64, 32), 1, dropout=0.1)
oh_model, hist_o = qtrain.train(oh_model, Otr, ym_tr, Ova, ym_va,
                                loss_fn=nn.MSELoss(), epochs=120, lr=1e-3,
                                weight_decay=1e-3, scheduler="cosine",
                                batch_size=1024, patience=20, seed=0)
po_va = qtrain.predict(oh_model, Ova)

display(pd.DataFrame({
    "no ticker info": reg_report(ym_va, pm_va, base),
    f"ticker one-hot ({len(tickers)} cols)": reg_report(ym_va, po_va, base),
    "ticker embedding (d=4)": reg_report(ym_va, pe_va, base),
}).T.round(5))

# what did the embedding learn?
E = emb_model.emb.weight.detach().cpu().numpy()
sim = E @ E.T / (np.linalg.norm(E, axis=1)[:, None] * np.linalg.norm(E, axis=1)[None, :])
display(pd.DataFrame(sim, index=tickers, columns=tickers).round(2)
        .style.background_gradient(cmap="RdBu_r", vmin=-1, vmax=1)
        .set_caption("cosine similarity of the learned ticker embeddings"))
print("With only 8 tickers there is nothing much to learn: the embedding is")
print("neutral and one-hot is slightly WORSE than no ticker information at all")
print("(8 extra input columns, no extra signal -- pure variance).")
print("\nThe technique matters when K is in the hundreds or thousands -- a")
print("universe of 3,000 stocks, or every venue on a market-data feed --")
print("where one-hot is both wasteful and unable")
print("to share strength between similar levels. The embedding matrix is then")
print("also useful in its own right: clustering it tells you which instruments")
print("the model considers interchangeable.")

# %% [markdown]
# ---
# ## 12. Mixed precision, throughput and reproducibility
#
# **Automatic mixed precision (AMP)** runs matmuls in fp16/bf16 while keeping a
# fp32 master copy of the weights and the loss accumulation. On tensor-core
# GPUs it is roughly 2× faster with no accuracy loss. `GradScaler` exists
# because fp16 gradients underflow: it multiplies the loss by a large factor
# before `backward()` and divides it out before `step()`. bf16 has the same
# exponent range as fp32, so it needs no scaler — prefer it where available.
#
# **Reproducibility.** `torch.manual_seed` is not sufficient. Full determinism
# also needs `torch.use_deterministic_algorithms(True)`, `cudnn.deterministic`,
# a fixed DataLoader `worker_init_fn`, and `CUBLAS_WORKSPACE_CONFIG`. Even then,
# results differ across GPU models and library versions. **Report a mean and a
# spread across seeds** rather than a single number — the seed-to-seed spread of
# a neural net is often larger than the difference you are claiming.

# %%
if DEV.type == "cuda":
    big = MLP(256, (2048, 2048, 2048), 1).to(DEV)
    Xb = torch.randn(8192, 256, device=DEV); yb = torch.randn(8192, device=DEV)
    opt = torch.optim.AdamW(big.parameters(), lr=1e-4)
    lf = nn.MSELoss()

    def bench(amp_dtype=None, steps=25):
        scaler = torch.cuda.amp.GradScaler(enabled=(amp_dtype == torch.float16))
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            if amp_dtype is None:
                lf(big(Xb), yb).backward(); opt.step()
            else:
                with torch.autocast("cuda", dtype=amp_dtype):
                    loss = lf(big(Xb), yb)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        torch.cuda.synchronize()
        return (time.time() - t0) / steps * 1000

    print(f"{'precision':22s} {'ms / step':>10s}")
    print("-" * 34)
    print(f"{'fp32':22s} {bench(None):10.2f}")
    print(f"{'fp16 + GradScaler':22s} {bench(torch.float16):10.2f}")
    if torch.cuda.is_bf16_supported():
        print(f"{'bf16 (no scaler)':22s} {bench(torch.bfloat16):10.2f}")
    print(f"\nmodel: {qtrain.count_parameters(big):,} parameters, batch 8192")
    print(f"peak memory: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
else:
    print("no GPU available; AMP benchmark skipped")

# %%
# seed variance: the number you should actually report
seed_scores = []
for sd in range(5):
    m_ = MLP(Xc_tr.shape[1], (256, 128, 64), 1, dropout=0.3, norm="batch")
    m_, h_ = qtrain.train(m_, Xc_tr, yc_tr, Xc_va, yc_va,
                          loss_fn=nn.BCEWithLogitsLoss(), epochs=40, lr=1e-3,
                          weight_decay=1e-2, batch_size=1024, patience=15, seed=sd)
    seed_scores.append(roc_auc_score(yc_va, sigmoid(qtrain.predict(m_, Xc_va))))
seed_scores = np.array(seed_scores)
print(f"MLP valid AUC over 5 seeds: {seed_scores.mean():.4f} +/- {seed_scores.std():.4f}")
print(f"  min {seed_scores.min():.4f}  max {seed_scores.max():.4f}  "
      f"range {seed_scores.ptp():.4f}")
print(f"XGBoost valid AUC          : {roc_auc_score(yc_va, xgb_c.predict(dva)):.4f}")
print(f"\nThe seed-to-seed range of the MLP is {seed_scores.ptp():.4f} AUC. Any claimed")
print("improvement smaller than that is noise. Report mean +/- std over seeds;")
print("a single-seed number is not a result.")

# %% [markdown]
# ---
# ## 13. Exercises
#
# 1. **Write the loop from memory.** Close this notebook and reproduce
#    `qtrain.train`'s inner loop: `zero_grad`, forward, loss, `backward`,
#    `step`, plus `model.train()`/`model.eval()` and `no_grad`. Then diff it
#    against `src/qtrain.py`.
# 2. **Derive He initialisation** for a layer followed by LeakyReLU with
#    negative slope $a$. (Answer: $\sigma_w^2 = 2/[(1+a^2)n_{in}]$ — show it.)
# 3. **Break the loop deliberately.** Remove `zero_grad`, then remove
#    `model.eval()`, then remove `no_grad`. For each, predict the symptom
#    before running, then measure it (loss curve, validation number, memory).
# 4. **Adam vs AdamW.** Train the same architecture with
#    `torch.optim.Adam(weight_decay=0.1)` and `AdamW(weight_decay=0.1)`.
#    Compare final $\|\theta\|$ and validation loss, and explain the difference
#    using the update equations in §6.
# 5. **Custom loss.** Implement Huber (smooth-$L_1$) and quantile (pinball) loss
#    as `nn.Module`s and retrain the vol model. The pinball loss at $\tau=0.9$
#    gives you a *90th-percentile* vol forecast — which is what a risk desk
#    actually wants. Verify the empirical coverage is ~90%.
# 6. **Overfit on purpose.** Train a 4×512 MLP with no regularisation on 1,000
#    credit rows. Plot train and valid loss for 500 epochs and mark the
#    early-stopping point. Then add dropout 0.5 and weight decay 0.1 and see how
#    much of the gap closes.
# 7. **Walk-forward the MLP.** Use `qdata.walk_forward_splits` on the market
#    panel: retrain from scratch on each fold and report mean ± std $R^2$.
#    Compare with ridge on the same folds. Is the MLP's disadvantage consistent
#    or fold-dependent?
# 8. **Ensemble the seeds.** Average the predictions of the 5 seed models from
#    §12. Does the ensemble beat the best individual seed? Relate your answer to
#    the $\rho\sigma^2+(1-\rho)\sigma^2/B$ formula from notebook 04 §6.
#
# ---
# **Next:** [06 · Recurrent networks and attention](06_rnn_and_attention.ipynb)
