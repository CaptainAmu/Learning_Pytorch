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
# # 01 · Tensors, autograd and Einstein summation
#
# **Series:** *PyTorch & ML for quant research interviews* — prerequisite: notebook 00.
#
# This is the notebook that decides whether you look fluent or not. In a
# quant interview you will be asked to manipulate arrays under time pressure,
# and the difference between a fluent and a hesitant candidate is almost
# entirely: **broadcasting, axis semantics, and `einsum`**.
#
# ## Contents
#
# | § | Topic | Why an interviewer cares |
# |---|---|---|
# | 1 | Creation, dtype, device | float32 vs float64 is a real numerical decision in finance |
# | 2 | Indexing, masks, `gather` | selecting per-row items without a loop |
# | 3 | **Broadcasting** | the source of ~70% of silent shape bugs |
# | 4 | `view` / `reshape` / `permute` / strides | "why did `.view()` throw?" is a standard question |
# | 5 | Reductions and axis semantics | `dim=` is where people guess instead of knowing |
# | 6 | In-place ops, aliasing, NumPy interop | shared-memory surprises |
# | 7 | **Autograd** | you must be able to explain `backward()` mechanically |
# | 8 | **`einsum`** | the single highest-leverage notation to master |
# | 9 | `torch.linalg` | covariance, Cholesky, PCA, and never inverting a matrix |
# | 10 | Performance | vectorisation, GPU, float32, memory layout |
#
# Everything is demonstrated on the market panel from notebook 00, so the
# shapes mean something: $T$ dates × $N$ assets × $F$ features.

# %%
import sys, time, warnings, math
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, "src")
import qdata

torch.manual_seed(0)
np.random.seed(0)
plt.rcParams.update({"figure.figsize": (10, 3.2), "figure.dpi": 110,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("torch", torch.__version__, "| device:", DEV)
if DEV.type == "cuda":
    print("gpu:", torch.cuda.get_device_name(0))

mk = qdata.load_market()
FEATS = qdata.MARKET_FEATURES
print("market panel:", mk.shape)

# %% [markdown]
# ---
# ## 1. Creating tensors: shape, dtype, device
#
# A `torch.Tensor` is a **strided view onto a flat block of memory**, described
# by four things: the storage, the shape, the strides, and the dtype. Almost
# every confusing PyTorch behaviour follows from that sentence, so keep it in
# mind for §4.

# %%
# --- from data -------------------------------------------------------------
a = torch.tensor([[1., 2., 3.], [4., 5., 6.]])          # infers float32
b = torch.tensor([1, 2, 3])                             # infers int64
print("a", a.shape, a.dtype, "| b", b.shape, b.dtype)

# --- from a factory --------------------------------------------------------
print(torch.zeros(2, 3).shape, torch.ones(2, 3).dtype, torch.eye(3).shape)
print(torch.arange(0, 10, 2), torch.linspace(0, 1, 5))
print(torch.full((2, 2), 3.14))
print(torch.randn(2, 3).shape,      # standard normal
      torch.rand(2, 3).shape,       # uniform [0,1)
      torch.randint(0, 10, (2, 3)).shape)

# --- "like" factories keep dtype+device: use these inside model code -------
print(torch.zeros_like(a).shape, torch.randn_like(a).dtype)

# %% [markdown]
# ### dtype: the float32 vs float64 decision
#
# | dtype | bits | ~decimal digits | when |
# |---|---|---|---|
# | `float64` | 64 | ~15.9 | **statistics**: normal equations, covariance matrices, anything you will invert or factorise, accumulating P&L |
# | `float32` | 32 | ~7.2 | **neural net training** — the default, 2× the memory bandwidth |
# | `bfloat16` / `float16` | 16 | ~2–3 | large-model training with loss scaling / AMP (notebook 05) |
# | `int64` | — | — | **indices and class labels** (PyTorch requires int64 for `CrossEntropyLoss` targets) |
# | `bool` | — | — | masks |
#
# Financial relevance: daily returns are $O(10^{-2})$ and their squares are
# $O(10^{-4})$. Summing $10^6$ such numbers in float32 loses precision fast.
# The demo below is the reason `X.T @ X` for OLS should be done in float64.

# %%
r = mk["ret1"].to_numpy()
x32, x64 = torch.tensor(r, dtype=torch.float32), torch.tensor(r, dtype=torch.float64)

# Naive sum of squares in float32 vs float64 vs a compensated (pairwise) sum
naive32 = torch.zeros((), dtype=torch.float32)
for v in x32[:20000]:
    naive32 += v * v                                     # sequential accumulation
pair32 = (x32[:20000] ** 2).sum()                        # torch uses pairwise summation
exact = (x64[:20000] ** 2).sum()

print(f"sequential float32 : {naive32.item():.10f}")
print(f"torch    float32   : {pair32.item():.10f}   (pairwise summation)")
print(f"         float64   : {exact.item():.10f}   <- reference")
print(f"relative error, sequential fp32: {abs(naive32.item()-exact.item())/exact.item():.2e}")
print("\nLesson: torch's reductions are already smarter than a Python loop, but")
print("for covariance / Gram matrices in a regression, just use float64.")

# %% [markdown]
# ### Device
#
# Tensors live on a device. Operations require **all** operands on the same
# device — mixing raises `RuntimeError`. In model code never hard-code `cuda`;
# derive the device from a tensor or parameter.

# %%
x = torch.randn(4, 4)
xg = x.to(DEV)                                # copy to GPU (no-op if CPU)
print("cpu:", x.device, "| moved:", xg.device)
print("same device again is a no-op:", xg.to(DEV) is xg)

if DEV.type == "cuda":
    try:
        _ = x + xg
    except RuntimeError as e:
        print("\nmixing devices ->", str(e).split("\n")[0])

# the idiom you will use in every model:
def device_of(module_or_tensor):
    if isinstance(module_or_tensor, torch.nn.Module):
        return next(module_or_tensor.parameters()).device
    return module_or_tensor.device
print("\ndevice_of(xg) =", device_of(xg))

# %% [markdown]
# ---
# ## 2. Indexing, masks and `gather`
#
# Basic slicing returns a **view** (shares memory, no copy). Fancy/advanced
# indexing (integer arrays, boolean masks) returns a **copy**. Knowing which is
# which prevents both memory blow-ups and "why didn't my write stick?".

# %%
# Reshape the panel into a (T, N, F) cube: dates x tickers x features.
piv = mk.pivot_table(index="date", columns="ticker", values=FEATS)   # MultiIndex cols
tickers = sorted(mk["ticker"].unique())
cube = np.stack([piv[f][tickers].to_numpy() for f in FEATS], axis=-1)  # (T, N, F)
cube = torch.tensor(cube, dtype=torch.float32)
rets = torch.tensor(mk.pivot_table(index="date", columns="ticker", values="ret1")[tickers]
                    .to_numpy(), dtype=torch.float32)                  # (T, N)
dates = pd.to_datetime(piv.index)
T, N, F = cube.shape
print(f"cube {tuple(cube.shape)} = (dates, tickers, features)")
print("tickers:", tickers)
print("nan count:", int(torch.isnan(cube).sum()))   # pivot can introduce NaNs

# %%
print("basic slicing -> VIEW (shares storage)")
first_ticker = cube[:, 0, :]                 # (T, F) all dates, ticker 0
print("  cube[:, 0, :]", tuple(first_ticker.shape),
      "| shares storage:", first_ticker.data_ptr() == cube.data_ptr())

print("\nadvanced indexing -> COPY")
subset = cube[:, [0, 3, 5], :]               # pick 3 tickers by index
print("  cube[:, [0,3,5], :]", tuple(subset.shape),
      "| shares storage:", subset.data_ptr() == cube.data_ptr())

print("\nboolean mask flattens the masked dimensions")
big = rets.abs() > 0.05                      # (T, N) moves bigger than 5%
print("  rets[big]", tuple(rets[big].shape), f"= {int(big.sum())} extreme moves")
print("  count per ticker:", dict(zip(tickers, big.sum(0).tolist())))

# %% [markdown]
# ### `gather`, `scatter`, `take_along_dim`
#
# `gather` is "pick a different element from each row" — the operation you need
# for *per-date best asset*, *per-sample predicted-class logit*, or indexing a
# value function by chosen action. Learn it; a loop here is an instant red flag.

# %%
# Which ticker had the largest return on each date, and what was it?
best_idx = rets.argmax(dim=1)                                  # (T,)
best_ret_loop = torch.tensor([rets[t, best_idx[t]] for t in range(200)])   # slow way
best_ret = rets.gather(1, best_idx[:, None]).squeeze(1)         # fast way, (T,)
print("gather matches the loop:", torch.allclose(best_ret[:200], best_ret_loop))
print("mean daily best-asset return:", f"{best_ret.mean():.4%}",
      "| mean across all assets:", f"{rets.mean():.4%}")
print("(that gap is pure survivorship/selection bias -- picking the winner")
print(" after the fact is not a strategy.)")

# top-k in one call
vals, idx = rets.topk(3, dim=1)
print("\ntop-3 returns on the last date:",
      [(tickers[int(i)], round(v.item(), 4)) for v, i in zip(vals[-1], idx[-1])])

# scatter: write per-row values back into a zero matrix (one-hot construction)
onehot = torch.zeros_like(rets).scatter_(1, best_idx[:, None], 1.0)
print("one-hot 'winner' matrix:", tuple(onehot.shape), "| row sums all 1:",
      bool((onehot.sum(1) == 1).all()))

# %% [markdown]
# ---
# ## 3. Broadcasting — the rules, and the bug you will write
#
# Align shapes **from the right**. Two dimensions are compatible if they are
# equal, or one of them is 1 (which is then stretched, without copying memory).
# Missing leading dimensions are treated as 1.
#
# ```
#   (T, N, F)          (T, N, F)          (T, N)      (N,)          (N, 1)
#   (      F)   OK     (   N, 1)   OK     (T,  )  X   (N, 1)  ->  (N, N)  DANGER
#   ---------          ---------          ------      ------
#   (T, N, F)          (T, N, F)          error       (N, N)  silent broadcast
# ```
#
# The last column is the classic. `y_pred` of shape `(N, 1)` minus `y_true` of
# shape `(N,)` gives you an `(N, N)` matrix, your loss becomes the mean of
# $N^2$ pairwise differences, and **nothing raises an error** — the model just
# trains to garbage. This is the single most common silent bug in PyTorch code.

# %%
# Standardise features cross-sectionally per date: (T,N,F) with (T,1,F) stats
mu = cube.nanmean(dim=1, keepdim=True)                       # (T, 1, F)
sd = torch.sqrt(((cube - mu) ** 2).nanmean(dim=1, keepdim=True) + 1e-12)
z = (cube - mu) / sd                                         # broadcast over N
print("cube", tuple(cube.shape), "- mu", tuple(mu.shape), "->", tuple(z.shape))
print("per-date cross-sectional mean of z (should be ~0):",
      float(z.nanmean(dim=1).abs().nanmean()))

# keepdim=False would have broken it:
mu_nokeep = cube.nanmean(dim=1)                              # (T, F)
print("\nwithout keepdim:", tuple(mu_nokeep.shape),
      "-> (T,N,F) vs (T,F) aligns F with F but N with T ->",
      end=" ")
try:
    _ = cube - mu_nokeep
    print("silently 'worked'!" )
except RuntimeError as e:
    print("RuntimeError (good, it caught it)")

# %%
# THE bug, and how to catch it
y_true = torch.randn(1000)                # (1000,)
y_pred = torch.randn(1000, 1)             # (1000,1)  <- came out of nn.Linear(.,1)

bad = ((y_pred - y_true) ** 2).mean()                        # broadcasts to (1000,1000)
good = ((y_pred.squeeze(-1) - y_true) ** 2).mean()
print(f"(y_pred - y_true) shape: {tuple((y_pred - y_true).shape)}  <-- 10^6 elements!")
print(f"buggy MSE = {bad:.4f}   correct MSE = {good:.4f}")
print("\nDefences, in order of preference:")
print("  1. model output: use .squeeze(-1) or nn.Flatten(0) once, at the source")
print("  2. targets: keep them (N,1) too -- be consistent, not lucky")
print("  3. assert y_pred.shape == y_true.shape before every loss")

def mse(p, t):
    assert p.shape == t.shape, f"shape mismatch {tuple(p.shape)} vs {tuple(t.shape)}"
    return ((p - t) ** 2).mean()
try:
    mse(y_pred, y_true)
except AssertionError as e:
    print("  ->", e)

# %% [markdown]
# ---
# ## 4. `view` vs `reshape` vs `permute`, and strides
#
# **Strides** say how many elements to step in memory to advance one index.
# A tensor is *contiguous* if its strides are the "row-major" ones.
#
# | Op | Copies? | Requires contiguous? | Use for |
# |---|---|---|---|
# | `view(shape)` | never | **yes** | when you know the layout; fails loudly otherwise |
# | `reshape(shape)` | only if needed | no | general-purpose |
# | `permute(dims)` / `transpose(a,b)` | no (view) | no | reordering axes |
# | `contiguous()` | if needed | no | after a permute, before a `view` |
# | `flatten(s,e)` / `unflatten` | like reshape | no | merging/splitting axes (multi-head attention!) |
#
# Interview answer: *`view` returns a view and requires the requested shape to
# be expressible with the existing strides; `reshape` returns a view when it can
# and silently copies when it cannot. Prefer `reshape` unless you specifically
# want the error.*

# %%
t = torch.arange(24).reshape(2, 3, 4)
print("shape", tuple(t.shape), "strides", t.stride(), "contiguous", t.is_contiguous())

tp = t.permute(2, 0, 1)                       # (4, 2, 3) -- a view, no copy
print("after permute: shape", tuple(tp.shape), "strides", tp.stride(),
      "contiguous", tp.is_contiguous(), "| same storage:",
      tp.data_ptr() == t.data_ptr())

try:
    tp.view(-1)
except RuntimeError as e:
    print("\ntp.view(-1) ->", str(e).split(".")[0])
print("tp.reshape(-1) works (it copies):",
      tuple(tp.reshape(-1).shape), "| new storage:",
      tp.reshape(-1).data_ptr() != t.data_ptr())
print("tp.contiguous().view(-1) also works:", tuple(tp.contiguous().view(-1).shape))

# %%
# transpose vs permute vs .T, and the mT you want for batched matrices
A = torch.randn(5, 3, 4)
print("A                ", tuple(A.shape))
print("A.transpose(1,2) ", tuple(A.transpose(1, 2).shape), " swap two dims")
print("A.permute(1,0,2) ", tuple(A.permute(1, 0, 2).shape), " arbitrary reorder")
print("A.mT             ", tuple(A.mT.shape), " transpose the LAST TWO dims (batched)")
print("A.movedim(0,-1)  ", tuple(A.movedim(0, -1).shape))

# squeeze / unsqueeze / None-indexing all do the same thing
v = torch.randn(7)
print("\nv", tuple(v.shape), "| v[None]", tuple(v[None].shape),
      "| v[:,None]", tuple(v[:, None].shape),
      "| v.unsqueeze(0)", tuple(v.unsqueeze(0).shape))
print("careful: .squeeze() with no argument removes ALL size-1 dims --")
print("  a batch of size 1 then silently loses its batch dimension. Always")
print("  pass an explicit dim: .squeeze(-1)")

# %% [markdown]
# ### The reshape that matters: splitting a feature axis into heads
#
# This exact pattern appears in every transformer implementation (notebook 06),
# and getting the order wrong produces a model that trains but underperforms —
# with no error message.

# %%
B, L, D, H = 2, 5, 12, 3                      # batch, length, model dim, heads
x = torch.randn(B, L, D)

# CORRECT: split D into (H, D//H), then bring H forward
q = x.reshape(B, L, H, D // H).permute(0, 2, 1, 3)      # (B, H, L, D/H)
print("correct :", tuple(q.shape))

# WRONG: reshape straight to (B,H,L,d) -- mixes the length and head axes
q_wrong = x.reshape(B, H, L, D // H)
print("wrong   :", tuple(q_wrong.shape), "same shape, different contents!")
print("identical?", torch.allclose(q, q_wrong))
print("\nBoth have the shape the next layer expects. Only one is right.")
print("Rule: reshape only ever splits or merges ADJACENT axes. If you need a")
print("non-adjacent regrouping, reshape then permute -- never reshape alone.")

# %% [markdown]
# ---
# ## 5. Reductions and axis semantics
#
# `dim=k` means **"collapse dimension k"**. The result has that dimension
# removed (or set to 1 with `keepdim=True`). Say it out loud when you write it:
# `cube.mean(dim=1)` = "average over tickers", giving (dates, features).

# %%
print("cube", tuple(cube.shape), "(T, N, F)")
print("  .mean(dim=0) ->", tuple(cube.mean(0).shape),    "  average over TIME")
print("  .mean(dim=1) ->", tuple(cube.mean(1).shape),    "  average over ASSETS")
print("  .mean(dim=2) ->", tuple(cube.mean(2).shape),    "  average over FEATURES")
print("  .mean(dim=(0,1)) ->", tuple(cube.mean((0, 1)).shape))
print("  .mean() ->", tuple(cube.mean().shape), " scalar")

print("\nNaN-aware variants matter with market data:")
col = cube[:, :, FEATS.index('vol_21')].clone(); col[0, 0] = float('nan')
print("  mean :", float(col.mean()), " <- one NaN poisons everything")
print("  nanmean:", float(col.nanmean()))

# %%
# argmax/argmin/sort/cumsum/quantile -- the reductions quants actually use
print("dates of the 3 worst SPY days:")
spy = rets[:, tickers.index("SPY")]
worst = spy.argsort()[:3]
for i in worst:
    print(f"   {dates[int(i)].date()}  {spy[int(i)]:+.2%}")

equity = spy.cumsum(0).exp()                       # cumulative log return -> equity curve
print(f"\nSPY total log return {spy.sum():.3f} -> {equity[-1]:.2f}x")
print("running max drawdown:",
      f"{float((equity / torch.cummax(equity, 0).values - 1).min()):.1%}")
print("return quantiles:", torch.quantile(spy, torch.tensor([0.01, 0.5, 0.99])).tolist())

# %% [markdown]
# ---
# ## 6. In-place operations, aliasing and NumPy interop
#
# * A trailing underscore means in-place: `x.add_(1)`, `x.clamp_(0)`, `x.zero_()`.
# * In-place saves memory but **breaks autograd** if the overwritten value was
#   needed for the backward pass — you get *"a leaf Variable that requires grad
#   is being used in an in-place operation"* or a version-counter error.
# * `torch.from_numpy` / `.numpy()` **share memory**. This bites when you
#   "snapshot" a metric.

# %%
a = np.arange(5.0)
t = torch.from_numpy(a)          # shares memory with a
a[0] = 99
print("numpy -> torch shares memory:", t.tolist())
t[1] = -1
print("and back again          :", a.tolist())
t_copy = torch.from_numpy(a).clone()      # or torch.tensor(a) / np.array(t, copy=True)
a[0] = 0.0
print("after .clone(), the copy is unaffected by a[0]=0:",
      t_copy.tolist(), "vs a =", a.tolist())

# the metric-logging trap
losses_bad, losses_good = [], []
loss = torch.zeros(1)
for step in range(3):
    loss += step                 # in-place: every stored reference sees the update
    losses_bad.append(loss)      # WRONG: stores an alias
    losses_good.append(loss.item())   # RIGHT: stores a Python float
print("\nlogged (aliased):", [float(x) for x in losses_bad], "<- all identical!")
print("logged (.item()):", losses_good)

# %%
# in-place vs autograd
x = torch.tensor([2.0], requires_grad=True)
y = x * 3
try:
    y.sigmoid_()                 # overwrite y, whose value backward() needs
    y.backward()
except RuntimeError as e:
    print("in-place on a needed value ->", str(e).split(",")[0])

x = torch.tensor([2.0], requires_grad=True)
y = (x * 3).sigmoid()            # out-of-place: fine
y.backward()
print("out-of-place gradient:", x.grad.item())

# %% [markdown]
# ---
# ## 7. Autograd, mechanically
#
# Every operation on a tensor with `requires_grad=True` records a node in a
# **dynamic computation graph** (a DAG built on the fly, at every forward pass).
# `loss.backward()` walks it in reverse-topological order, multiplying local
# Jacobians by the incoming gradient — the chain rule, batched. Gradients
# **accumulate** into `.grad`, which is why you must call `zero_grad()`.
#
# Reverse-mode (backprop) costs one graph traversal to get the gradient of
# **one scalar** with respect to **all** inputs. That asymmetry — cheap for
# many-inputs-one-output — is exactly the shape of ML loss functions, and why
# reverse mode won.

# %%
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
w = torch.tensor([0.5, -1.0, 2.0], requires_grad=True)
y = (x * w).sum()                      # y = w . x
print("y =", y.item(), "| grad_fn:", y.grad_fn)
print("graph one level back:", [type(f[0]).__name__ for f in y.grad_fn.next_functions])

y.backward()
print("\ndy/dx =", x.grad.tolist(), " (should equal w)")
print("dy/dw =", w.grad.tolist(), " (should equal x)")

# accumulation: run it again WITHOUT zeroing
y2 = (x * w).sum()
y2.backward()
print("\nafter a second backward, dy/dx =", x.grad.tolist(), "<- doubled!")
x.grad = None; w.grad = None       # or optimizer.zero_grad() / x.grad.zero_()
print("this is why every training loop calls zero_grad() before backward()")

# %%
# no_grad vs detach vs requires_grad_(False)
w = torch.randn(3, requires_grad=True)

with torch.no_grad():                       # nothing inside is recorded
    out = (w * 2).sum()
print("no_grad     : requires_grad =", out.requires_grad,
      "  -> use for evaluation / inference / manual parameter updates")

out = (w.detach() * 2).sum()                # cut this tensor out of the graph
print("detach      : requires_grad =", out.requires_grad,
      "  -> use to stop gradient flowing through one branch")

# requires_grad_(False): freeze a PARAMETER permanently (e.g. a pretrained backbone)
p_frozen = torch.nn.Parameter(torch.randn(3))
p_frozen.requires_grad_(False)
print("frozen param: requires_grad =", p_frozen.requires_grad,
      "  -> the optimizer will skip it")

# ...but it only works on LEAF tensors. This is a question people get wrong:
try:
    (w.clone()).requires_grad_(False)
except RuntimeError as e:
    print("\non a non-leaf tensor ->", str(e).split(".")[0])
    print("   (w.clone() is a graph node, not a leaf; use .detach() instead)")

print("\nMemory note: forgetting no_grad() in your eval loop keeps the whole")
print("graph alive for every batch -- the classic 'my validation OOMs' bug.")

# %%
# Gradient of a real loss, by hand and by autograd -- always verify like this.
Xn = torch.tensor(mk[FEATS].to_numpy()[:2000], dtype=torch.float64)
yn = torch.tensor(mk["y_vol_fwd21"].to_numpy()[:2000], dtype=torch.float64)
Xn = (Xn - Xn.mean(0)) / Xn.std(0)
beta = torch.zeros(Xn.shape[1], dtype=torch.float64, requires_grad=True)

resid = Xn @ beta - yn
loss = (resid ** 2).mean()
loss.backward()

analytic = 2.0 / len(yn) * Xn.T @ (Xn @ beta.detach() - yn)   # d/dbeta of mean sq err
print("max |autograd - analytic| =", float((beta.grad - analytic).abs().max()))
print("(this five-line check has saved me more time than any debugger)")

# %%
# Second derivatives and full Jacobians -- occasionally asked about
def f(v):
    return (v ** 3).sum() + (v[0] * v[1])

v = torch.tensor([1.0, 2.0], requires_grad=True)
g = torch.autograd.grad(f(v), v, create_graph=True)[0]     # keep the graph alive
H = torch.stack([torch.autograd.grad(g[i], v, retain_graph=True)[0] for i in range(2)])
print("gradient:", g.detach().tolist())
print("Hessian :\n", H.detach().numpy())
print("\nmodern API:", torch.autograd.functional.hessian(f, torch.tensor([1., 2.])).numpy().tolist())
print("Newton's method needs H; XGBoost uses exactly this idea (notebook 04):")
print("it does a second-order Taylor expansion of the loss at each boosting step.")

# %% [markdown]
# ---
# ## 8. `einsum` — Einstein summation
#
# ### The three rules
#
# Write the indices of each input, then the indices you want out:
#
# ```
# torch.einsum("ij,jk->ik", A, B)
#               ^^ ^^   ^^
#               A  B    output
# ```
#
# 1. An index repeated **across inputs** is a multiply-and-sum (contraction).
# 2. An index that appears in the inputs but **not in the output** is summed over.
# 3. An index that appears in the output keeps its axis; the order of the output
#    indices is the axis order you get — **transposes are free**.
#
# That is the whole language. Now the payoff: one notation replaces `matmul`,
# `bmm`, `dot`, `outer`, `transpose`, `sum`, `trace`, `diagonal` and
# `tensordot`, and — crucially — it **documents itself**. Six months later
# `"btf,fh->bth"` still tells you what the shapes are; `x @ W` does not.

# %%
A = torch.randn(3, 4); B = torch.randn(4, 5); v = torch.randn(4); u = torch.randn(3)
M = torch.randn(4, 4)

table = [
    ("sum all elements",        "ij->",        torch.einsum("ij->", A),        A.sum()),
    ("sum over rows",           "ij->j",       torch.einsum("ij->j", A),       A.sum(0)),
    ("transpose",               "ij->ji",      torch.einsum("ij->ji", A),      A.T),
    ("trace",                   "ii->",        torch.einsum("ii->", M),        M.trace()),
    ("diagonal",                "ii->i",       torch.einsum("ii->i", M),       M.diagonal()),
    ("matrix-vector",           "ij,j->i",     torch.einsum("ij,j->i", A, v),  A @ v),
    ("matrix-matrix",           "ij,jk->ik",   torch.einsum("ij,jk->ik", A, B), A @ B),
    ("inner product",           "i,i->",       torch.einsum("i,i->", v, v),    v @ v),
    ("outer product",           "i,j->ij",     torch.einsum("i,j->ij", u, v),  torch.outer(u, v)),
    ("elementwise then sum",    "ij,ij->",     torch.einsum("ij,ij->", A, A),  (A*A).sum()),
    ("row-wise dot (no sum)",   "ij,ij->i",    torch.einsum("ij,ij->i", A, A), (A*A).sum(1)),
    ("quadratic form u'Mv",     "i,ij,j->",    torch.einsum("i,ij,j->", v, M, v), v @ M @ v),
]
print(f"{'operation':24s} {'einsum':14s} {'out shape':12s} matches?")
print("-" * 62)
for name, spec, got, want in table:
    ok = torch.allclose(got, want, atol=1e-5)
    print(f"{name:24s} {spec:14s} {str(tuple(got.shape)):12s} {ok}")

# %% [markdown]
# ### Batched contractions, ellipsis, and the shapes you will actually meet

# %%
Bt, L, D, H = 8, 16, 32, 4
q = torch.randn(Bt, H, L, D // H)
k = torch.randn(Bt, H, L, D // H)

# batch matmul: contract the last axis of q with the last axis of k
scores = torch.einsum("bhqd,bhkd->bhqk", q, k)
print("attention scores:", tuple(scores.shape), "== q @ k.mT :",
      torch.allclose(scores, q @ k.mT, atol=1e-5))

# ellipsis: "whatever leading batch dims there are"
print("\nellipsis transposes the last two dims of ANY rank:")
for shp in [(3, 4), (2, 3, 4), (5, 2, 3, 4)]:
    z = torch.randn(*shp)
    print("  ", shp, "->", tuple(torch.einsum("...ij->...ji", z).shape))

# per-sample linear layer (a different weight matrix per batch element)
xb = torch.randn(Bt, D); Wb = torch.randn(Bt, D, 5)
print("\nper-sample weights 'bd,bdo->bo':", tuple(torch.einsum("bd,bdo->bo", xb, Wb).shape))
# shared weights, sequence input -- the workhorse of every NN layer
xs = torch.randn(Bt, L, D); W = torch.randn(D, 5)
print("shared weights  'btd,do->bto':", tuple(torch.einsum("btd,do->bto", xs, W).shape))

# %% [markdown]
# ### `einsum` on the market panel: covariance, betas, portfolio risk
#
# This is where the notation earns its keep. All of the following are one line.

# %%
R = rets[~torch.isnan(rets).any(1)]                 # (T, N) clean returns
Tn = R.shape[0]
Rc = R - R.mean(0, keepdim=True)                    # demean

# 1. Covariance matrix  Sigma_ij = (1/(T-1)) sum_t Rc[t,i] Rc[t,j]
Sigma = torch.einsum("ti,tj->ij", Rc, Rc) / (Tn - 1)
print("Sigma", tuple(Sigma.shape), "| matches torch.cov:",
      torch.allclose(Sigma, torch.cov(R.T), atol=1e-9))

# 2. Correlation: scale rows and columns by 1/sigma_i
s = Sigma.diagonal().sqrt()
Corr = torch.einsum("ij,i,j->ij", Sigma, 1 / s, 1 / s)
print("\ncorrelation matrix of daily returns:")
print(pd.DataFrame(Corr.numpy(), index=tickers, columns=tickers).round(2))
print("\nannualised vol %:", {tk: round(float(v) * np.sqrt(252) * 100, 1)
                                for tk, v in zip(tickers, s)})

# 3. Portfolio variance  w' Sigma w  -- and 1000 portfolios at once
w = torch.full((len(tickers),), 1 / len(tickers))
var_1 = torch.einsum("i,ij,j->", w, Sigma, w)
W = torch.softmax(torch.randn(1000, len(tickers)), dim=1)      # 1000 long-only weightings
var_many = torch.einsum("pi,ij,pj->p", W, Sigma, W)            # (1000,)
print(f"\nequal-weight portfolio ann. vol: {float(var_1.sqrt()*np.sqrt(252)):.2%}")
print(f"1000 random portfolios at once  : {tuple(var_many.shape)}, "
      f"vol range {float(var_many.min().sqrt()*np.sqrt(252)):.2%} - "
      f"{float(var_many.max().sqrt()*np.sqrt(252)):.2%}")

# 4. Univariate betas of every asset against SPY, in one contraction
mkt = Rc[:, tickers.index("SPY")]
betas = torch.einsum("t,ti->i", mkt, Rc) / torch.einsum("t,t->", mkt, mkt)
print("\nbeta vs SPY:", {tk: round(float(b), 2) for tk, b in zip(tickers, betas)})
print("(TLT negative, GLD ~0, JPM/QQQ > 1 -- the numbers pass the smell test,")
print(" which is the first thing you should check on any quant output.)")

# %% [markdown]
# ### Contraction order matters — a lot
#
# `einsum` with three or more operands must choose an association order.
# $(AB)C$ and $A(BC)$ give the same answer with wildly different cost.
# For $A\in\mathbb{R}^{n\times n}, B\in\mathbb{R}^{n\times n}, C\in\mathbb{R}^{n\times 1}$:
# $(AB)C$ costs $O(n^3)$, $A(BC)$ costs $O(n^2)$.
#
# `torch.einsum` uses `opt_einsum` to pick a good path when it is available, but
# **you should still know which order you want** — this is a favourite
# whiteboard question because it is really a question about complexity.

# %%
n = 800
An, Bn, Cn = torch.randn(n, n), torch.randn(n, n), torch.randn(n, 1)

def timeit(fn, reps=5):
    fn()
    if DEV.type == "cuda": torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps): fn()
    if DEV.type == "cuda": torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1e3

print(f"(A @ B) @ C   : {timeit(lambda: (An @ Bn) @ Cn):7.2f} ms   O(n^3)")
print(f"A @ (B @ C)   : {timeit(lambda: An @ (Bn @ Cn)):7.2f} ms   O(n^2)")
print(f"einsum 3-term : {timeit(lambda: torch.einsum('ij,jk,kl->il', An, Bn, Cn)):7.2f} ms")
print("\nSame numbers:", torch.allclose((An @ Bn) @ Cn,
      torch.einsum('ij,jk,kl->il', An, Bn, Cn), atol=1e-2))

# %% [markdown]
# ### When *not* to use `einsum`
#
# * For a plain 2-D matrix product, `A @ B` is clearer and dispatches straight
#   to GEMM. Use `einsum` when there are batch dimensions or ≥3 operands.
# * `einsum` cannot express non-linear ops (no softmax, no ReLU) or repeated
#   *output* indices.
# * It materialises intermediates. `torch.einsum("bhqd,bhkd->bhqk", ...)` on a
#   long sequence builds the full $L\times L$ score matrix — which is precisely
#   the memory wall that FlashAttention exists to avoid.

# %% [markdown]
# ---
# ## 9. `torch.linalg`: the numerical-linear-algebra rules
#
# **Never call `inv()`.** If you want $A^{-1}b$, solve $Ax=b$. Inversion is
# less accurate, slower, and throws away structure. Interview-ready reasons:
# `solve` is $O(n^3)/3$ via LU vs a full inverse plus a matmul; and the error of
# `inv` scales with $\kappa(A)^2$ where `solve` scales with $\kappa(A)$.
#
# | Want | Use | Not |
# |---|---|---|
# | $A^{-1}b$ | `linalg.solve(A, b)` | `inv(A) @ b` |
# | least squares $\min\|Xb-y\|$ | `linalg.lstsq(X, y)` (QR) | `inv(X'X) X'y` |
# | symmetric positive-definite system | `cholesky` + `cholesky_solve` | anything else |
# | eigenvalues of a covariance matrix | `linalg.eigh` (symmetric) | `linalg.eig` |
# | rank / conditioning | `linalg.svdvals`, `linalg.cond` | determinant |

# %%
Sig64 = Sigma.double()
b = torch.randn(len(tickers), dtype=torch.float64)

x_solve = torch.linalg.solve(Sig64, b)
x_inv = torch.linalg.inv(Sig64) @ b
print("solve vs inv, max abs difference:", float((x_solve - x_inv).abs().max()))
print("condition number of Sigma:", float(torch.linalg.cond(Sig64)))

# Cholesky: Sigma = L L'  -- the tool for sampling correlated returns
L = torch.linalg.cholesky(Sig64)
sim = (L @ torch.randn(len(tickers), 20000, dtype=torch.float64)).T   # (20000, N)
print("\nsimulated 20k days of correlated returns:", tuple(sim.shape))
print("target corr[SPY,QQQ] =", round(float(Corr[tickers.index('SPY'), tickers.index('QQQ')]), 3),
      "| simulated =", round(float(torch.corrcoef(sim.T)[tickers.index('SPY'), tickers.index('QQQ')]), 3))
print("(Cholesky sampling is how every Monte Carlo risk engine works.)")

# %%
# PCA of the return covariance = statistical risk factors
evals, evecs = torch.linalg.eigh(Sig64)             # ascending order, symmetric solver
evals, evecs = evals.flip(0), evecs.flip(1)         # descending
explained = (evals / evals.sum()).numpy()

fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
ax[0].bar(range(1, len(evals) + 1), explained * 100)
ax[0].set(title="variance explained by each principal component (%)",
          xlabel="component")
ax[1].bar(np.arange(len(tickers)) - 0.2, evecs[:, 0].numpy(), width=0.4, label="PC1")
ax[1].bar(np.arange(len(tickers)) + 0.2, evecs[:, 1].numpy(), width=0.4, label="PC2")
ax[1].set_xticks(range(len(tickers))); ax[1].set_xticklabels(tickers)
ax[1].axhline(0, c="k", lw=0.8); ax[1].legend(); ax[1].set_title("loadings")
plt.tight_layout(); plt.show()

print(f"PC1 explains {explained[0]:.1%} of variance, and its loadings all have")
print("the same sign on the equities -> PC1 IS the market factor. PC2 separates")
print("equities from TLT/GLD -> a risk-on/risk-off factor. This is the whole")
print("idea behind statistical risk models (Barra, and every stat-arb book).")

# %% [markdown]
# ---
# ## 10. Performance: vectorise, then think about the device
#
# Rules of thumb, in order of impact:
#
# 1. **Never loop over rows in Python.** 100–1000× on the table below.
# 2. Small tensors ⇒ the GPU loses (kernel launch ≈ 5–10 µs dominates). GPUs
#    win on big matmuls and on batched work.
# 3. float32 has ~2× the memory bandwidth of float64, and on tensor cores much
#    more arithmetic throughput. Train in float32, do statistics in float64.
# 4. Layout matters: reductions along the contiguous (last) axis are faster.
# 5. Always `torch.cuda.synchronize()` before timing — CUDA calls are async, so
#    naive timings measure the *queueing*, not the work.

# %%
Xbig = torch.randn(4096, 512)

def loop_gram():
    out = torch.zeros(Xbig.shape[1], Xbig.shape[1])
    for i in range(0, 256):                       # only 256 rows, else too slow
        out += torch.outer(Xbig[i], Xbig[i])
    return out

print(f"{'method':38s} {'ms':>9s}")
print("-" * 49)
print(f"{'python loop over 256 rows (of 4096!)':38s} {timeit(loop_gram, 2):9.2f}")
print(f"{'X.T @ X, float32, cpu':38s} {timeit(lambda: Xbig.T @ Xbig):9.2f}")
print(f"{'X.T @ X, float64, cpu':38s} {timeit(lambda: Xbig.double().T @ Xbig.double()):9.2f}")
if DEV.type == "cuda":
    Xg = Xbig.to(DEV)
    print(f"{'X.T @ X, float32, gpu':38s} {timeit(lambda: Xg.T @ Xg):9.2f}")
    small = torch.randn(32, 32); smallg = small.to(DEV)
    print(f"{'32x32 matmul, cpu':38s} {timeit(lambda: small @ small, 50):9.4f}")
    print(f"{'32x32 matmul, gpu (launch-bound)':38s} {timeit(lambda: smallg @ smallg, 50):9.4f}")

print("\nreduction along the contiguous axis vs across it:")
Z = torch.randn(2048, 2048)
print(f"  Z.sum(dim=1) (contiguous) {timeit(lambda: Z.sum(1), 20):6.2f} ms")
print(f"  Z.sum(dim=0) (strided)    {timeit(lambda: Z.sum(0), 20):6.2f} ms")

# %% [markdown]
# ---
# ## 11. Exercises
#
# Do these without looking anything up — that is the interview condition.
#
# 1. **Rolling z-score, no loops.** Given `rets` of shape `(T, N)`, compute a
#    21-day trailing z-score for every asset using only `unfold`, arithmetic and
#    reductions. Verify against a pandas `rolling` on one column.
#    *Hint: `rets.unfold(0, 21, 1)` gives shape `(T-20, N, 21)`.*
# 2. **Batched OLS with `einsum`.** For each ticker separately, regress
#    `y_vol_fwd21` on `[1, vol_21, range_5]`. Build $X$ of shape `(N, T, 3)` and
#    $y$ of `(N, T)`, then get all 8 coefficient vectors at once via
#    `X'X` and `X'y` as einsums plus one `linalg.solve`. Compare with a loop.
# 3. **Spot the broadcast bug.** `((pred - target)**2).mean()` where
#    `pred.shape == (256, 1)` and `target.shape == (256,)`. How many elements
#    does the subtraction produce, and is the resulting loss larger or smaller
#    than the correct one in expectation? (Work it out algebraically, then check.)
# 4. **`view` post-mortem.** Construct a tensor where `.view(-1)` fails but
#    `.reshape(-1)` succeeds, and one where both succeed and share storage.
#    State the stride condition `view` requires.
# 5. **Attention in one einsum each.** Given `q, k, v` of shape `(B, H, L, d)`,
#    write the score computation, the causal mask, and the value aggregation.
#    Then check your output against `torch.nn.functional.scaled_dot_product_attention`.
#    (This is notebook 06 — try it cold first.)
# 6. **Gradient check.** Implement logistic log-loss
#    $\ell = -\frac{1}{n}\sum [y\log\sigma(x\!\cdot\!\beta) + (1-y)\log(1-\sigma(x\!\cdot\!\beta))]$
#    and verify autograd's gradient equals the analytic
#    $\frac{1}{n}X'(\sigma(X\beta) - y)$ to 1e-10 in float64. You will need this
#    in notebook 03.
# 7. **Contraction order.** For $A_{(n\times n)}, B_{(n\times n)}, C_{(n\times k)}$,
#    derive the FLOP count of both orders as a function of $n$ and $k$. At what
#    $k$ do they cross over? Verify by timing.
#
# ---
# **Next:** [02 · Linear regression and the statistics an interviewer will ask about](02_linear_regression_and_statistics.ipynb)
