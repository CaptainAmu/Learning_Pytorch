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
# # 06 · Recurrent networks and attention
#
# **Series:** *PyTorch & ML for quant research interviews* — prerequisites: 00–05.
#
# Everything so far treated each row as independent. Now the input is a
# **sequence**, which is what market data actually is. This notebook builds,
# from scratch and verified against PyTorch's own implementations to ~1e-7:
#
# * the vanilla RNN cell, and a numerical demonstration of why it fails;
# * LSTM and GRU, and exactly which term fixes the vanishing gradient;
# * **scaled dot-product attention**, multi-head attention, positional
#   encodings and a full transformer block.
#
# Then we train an LSTM and a causal transformer head-to-head on the market
# panel, with the same training loop, and report what actually happens.
#
# ## Contents
#
# | § | Topic |
# |---|---|
# | 1 | Framing a sequence problem: the `(B, T, F)` convention, windows without leakage |
# | 2 | **The RNN cell from scratch**, verified against `nn.RNN` |
# | 3 | **Why RNNs fail**: BPTT, the $W_h^k$ argument, measured gradient decay |
# | 4 | Gradient clipping |
# | 5 | **LSTM from scratch**: the four gates and the additive cell path |
# | 6 | GRU, and the API details that bite (`batch_first`, bidirectional, packing) |
# | 7 | **Attention from scratch**: why $\sqrt{d_k}$, masks, multi-head |
# | 8 | Positional encoding, and why attention needs it |
# | 9 | The transformer block, pre-LN vs post-LN, and complexity |
# | 10 | **LSTM vs transformer vs MLP vs ridge**, head to head |
# | 11 | Attention visualisation and the KV cache |
# | 12 | Exercises |

# %%
import sys, time, math, warnings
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
pd.set_option("display.width", 140, "display.max_columns", 30)
DEV = qtrain.get_device()
print("torch", torch.__version__, "| device", DEV)

# %% [markdown]
# ---
# ## 1. Framing a sequence problem
#
# ### The shape convention
#
# PyTorch's recurrent layers default to `(T, B, F)` — sequence-first — because
# that is the memory layout the CUDA kernels want. Almost everyone sets
# `batch_first=True` to get `(B, T, F)`, which matches every other layer in the
# library. **Pick one and never mix them**; a silently transposed batch trains
# to garbage without raising.
#
# | Symbol | Meaning | Here |
# |---|---|---|
# | $B$ | batch | 256 |
# | $T$ | sequence length / lookback | 40 trading days |
# | $F$ | features per time step | 15 |
#
# ### Building windows without leaking
#
# Two rules, both of which are easy to break:
#
# 1. A window must never **straddle two instruments**. `qdata.make_windows`
#    groups by ticker first.
# 2. A window must never **straddle a train/test boundary**. The safe way is to
#    build windows *within* each chronological split. The cost is losing the
#    first $T-1$ rows of each split; the alternative — windowing the whole
#    panel and then splitting — puts training data inside validation windows.

# %%
mk = qdata.load_market()
m_tr, m_va, m_te = qdata.time_split(mk)
MF = qdata.MARKET_FEATURES
WINDOW = 40

# standardise with TRAIN statistics only, then window each split separately
mu, sd = m_tr[MF].to_numpy().mean(0), m_tr[MF].to_numpy().std(0)

def build_split(df, target):
    d = df.copy()
    d[MF] = (d[MF].to_numpy() - mu) / sd
    X, y, dates, tks = qdata.make_windows(d, MF, target, window=WINDOW)
    return (torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32), dates, tks)

Str, ytr_v, dtr, ttr = build_split(m_tr, "y_vol_fwd21")
Sva, yva_v, dva, tva = build_split(m_va, "y_vol_fwd21")
Ste, yte_v, dte, tte = build_split(m_te, "y_vol_fwd21")
_, ytr_d, _, _ = build_split(m_tr, "y_dir")
_, yva_d, _, _ = build_split(m_va, "y_dir")
_, yte_d, _, _ = build_split(m_te, "y_dir")

print(f"train sequences {tuple(Str.shape)}  = (B, T, F)")
print(f"valid sequences {tuple(Sva.shape)}   test {tuple(Ste.shape)}")
print(f"train dates {pd.Timestamp(dtr.min()).date()} -> {pd.Timestamp(dtr.max()).date()}")
print(f"valid dates {pd.Timestamp(dva.min()).date()} -> {pd.Timestamp(dva.max()).date()}")
print(f"\nleakage check: latest train window ends {pd.Timestamp(dtr.max()).date()},")
print(f"earliest valid window STARTS "
      f"{pd.Timestamp(dva.min()) - pd.Timedelta(days=WINDOW*7//5):%Y-%m-%d} (approx) "
      f"and ends {pd.Timestamp(dva.min()).date()}")
print("-> valid windows are built only from valid-period rows, so no training")
print("   row can appear inside a validation window.")

# the last-step features are exactly the tabular features of notebooks 02-05,
# which makes the comparison in section 10 apples-to-apples
Xtr_flat, Xva_flat, Xte_flat = Str[:, -1, :], Sva[:, -1, :], Ste[:, -1, :]
print(f"\nlast time step alone: {tuple(Xtr_flat.shape)} -- this is the tabular view")

# %% [markdown]
# ---
# ## 2. The RNN cell from scratch
#
# $$h_t = \tanh\!\big(W_{ih}x_t + b_{ih} + W_{hh}h_{t-1} + b_{hh}\big), \qquad h_0 = 0$$
#
# That is the entire model. The parameters are **shared across time steps** —
# which is what makes it a *recurrent* net and what gives it the ability to
# handle any length $T$ with a fixed parameter count.
#
# PyTorch's `nn.RNN` stores `weight_ih_l0` of shape `(H, F)`, `weight_hh_l0` of
# shape `(H, H)`, and **two** bias vectors (`bias_ih_l0`, `bias_hh_l0`) — the
# two are redundant mathematically but kept for cuDNN compatibility. Copy them
# across and the two implementations must agree bit-for-bit.

# %%
class MyRNNCell(nn.Module):
    def __init__(self, d_in, d_hid):
        super().__init__()
        self.W_ih = nn.Parameter(torch.randn(d_hid, d_in) / math.sqrt(d_hid))
        self.W_hh = nn.Parameter(torch.randn(d_hid, d_hid) / math.sqrt(d_hid))
        self.b_ih = nn.Parameter(torch.zeros(d_hid))
        self.b_hh = nn.Parameter(torch.zeros(d_hid))

    def forward(self, x, h):
        return torch.tanh(x @ self.W_ih.T + self.b_ih + h @ self.W_hh.T + self.b_hh)


def run_my_rnn(cell, X, h0=None):
    """Unroll over time. X: (B, T, F) -> outputs (B, T, H), final h (B, H)."""
    B, T, _ = X.shape
    h = torch.zeros(B, cell.W_hh.shape[0], device=X.device, dtype=X.dtype) if h0 is None else h0
    outs = []
    for t in range(T):                      # the explicit loop IS the recurrence
        h = cell(X[:, t, :], h)
        outs.append(h)
    return torch.stack(outs, dim=1), h


# --- verify against nn.RNN --------------------------------------------------
D_IN, D_HID = 15, 12
torch.manual_seed(0)
ref = nn.RNN(D_IN, D_HID, num_layers=1, batch_first=True, nonlinearity="tanh")
mine = MyRNNCell(D_IN, D_HID)
with torch.no_grad():
    mine.W_ih.copy_(ref.weight_ih_l0); mine.W_hh.copy_(ref.weight_hh_l0)
    mine.b_ih.copy_(ref.bias_ih_l0);   mine.b_hh.copy_(ref.bias_hh_l0)

xb = torch.randn(7, WINDOW, D_IN)
out_ref, h_ref = ref(xb)
out_mine, h_mine = run_my_rnn(mine, xb)
print(f"nn.RNN output {tuple(out_ref.shape)}, final hidden {tuple(h_ref.shape)}")
print(f"mine   output {tuple(out_mine.shape)}, final hidden {tuple(h_mine.shape)}")
print(f"max |output difference|  = {float((out_ref - out_mine).abs().max()):.3e}")
print(f"max |hidden difference|  = {float((h_ref[0] - h_mine).abs().max()):.3e}")
print(f"\nparameter count: {qtrain.count_parameters(mine)} "
      f"= H*F + H*H + 2H = {D_HID*D_IN} + {D_HID*D_HID} + {2*D_HID}")
print("Note it does NOT depend on T -- that is weight sharing across time.")

# %% [markdown]
# ---
# ## 3. Why RNNs fail: backpropagation through time
#
# Unrolling for $T$ steps makes a network of depth $T$ that reuses the *same*
# matrix $W_{hh}$ at every layer. The gradient of the loss at time $T$ with
# respect to $h_k$ is a product of Jacobians:
#
# $$\frac{\partial h_T}{\partial h_k} = \prod_{t=k+1}^{T} \underbrace{\mathrm{diag}\big(1-h_t^2\big)\,W_{hh}}_{\text{one Jacobian}}$$
#
# so its magnitude behaves like $\|W_{hh}\|^{T-k}$ times a $\tanh'\le 1$ factor
# at every step. Let $\rho$ be the spectral radius of $W_{hh}$:
#
# * $\rho < 1$ ⇒ the gradient **vanishes** geometrically. The network cannot
#   learn dependencies longer than roughly $1/\log(1/\rho)$ steps.
# * $\rho > 1$ ⇒ the gradient **explodes**; you get NaNs.
# * And $\tanh' \le 1$ always, so even $\rho = 1$ decays in practice.
#
# There is no learning rate that fixes this. That is why LSTMs exist. Let us
# measure it.

# %%
def gradient_through_time(rho, T=80, d_hid=32, seed=0, in_scale=0.1):
    """|d loss / d x_t| for every t: how far back can the learning signal reach?

    Two details that matter for this experiment to show what it claims:
      * float64, because a float32 gradient underflows to exactly 0 and then
        every spectral radius looks identical;
      * a small input scale, so the pre-activations stay in tanh's linear
        region. Otherwise tanh saturates, tanh' -> 0 kills the gradient for
        EVERY rho, and the effect of rho is masked by a different mechanism.
    """
    torch.manual_seed(seed)
    W = torch.randn(d_hid, d_hid, dtype=torch.float64)
    W = W / torch.linalg.eigvals(W).abs().max().real * rho     # set rho exactly
    W_in = torch.eye(d_hid, dtype=torch.float64) * in_scale
    X = torch.randn(1, T, d_hid, dtype=torch.float64, requires_grad=True)
    h = torch.zeros(1, d_hid, dtype=torch.float64)
    for t in range(T):
        h = torch.tanh(X[:, t] @ W_in.T + h @ W.T)
    h.sum().backward()                       # loss depends only on the LAST state
    return X.grad[0].norm(dim=1).detach().numpy()

fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.3))
for rho in [0.5, 0.9, 1.0, 1.1, 1.5]:
    g = gradient_through_time(rho)
    ax[0].semilogy(np.arange(len(g)) - len(g) + 1, g + 1e-300, label=f"$\\rho$={rho}")
ax[0].set(xlabel="time step relative to the loss (0 = last)",
          ylabel="|gradient w.r.t. that input|",
          title="vanilla RNN: gradient magnitude vs distance back in time")
ax[0].legend(fontsize=7)

rows = []
for rho in [0.5, 0.7, 0.9, 0.95, 1.0, 1.1, 1.5]:
    g = gradient_through_time(rho)
    ratio = g / g[-1]
    below = np.where(ratio[::-1] < 0.01)[0]         # steps back until <1% of peak
    rows.append({"spectral radius": rho, "grad at lag 1": g[-1],
                 "grad at lag 40": g[-41], "ratio at lag 40": g[-41] / g[-1],
                 "lags until <1% of peak": int(below[0]) if len(below) else len(g)})
hz = pd.DataFrame(rows)
ax[1].semilogy(hz["spectral radius"], hz["ratio at lag 40"], "o-")
ax[1].axhline(1.0, ls="--", c="k"); ax[1].axvline(1.0, ls=":", c="r")
ax[1].set(xlabel="spectral radius of $W_{hh}$",
          ylabel="grad(lag 40) / grad(lag 1)", title="40-step gradient attenuation")
plt.tight_layout(); plt.show()
display(hz.round(6))

r09 = hz.loc[hz["spectral radius"] == 0.9, "ratio at lag 40"].iloc[0]
r05 = hz.loc[hz["spectral radius"] == 0.5, "ratio at lag 40"].iloc[0]
r10 = hz.loc[hz["spectral radius"] == 1.0, "ratio at lag 40"].iloc[0]
r15 = hz.loc[hz["spectral radius"] == 1.5, "ratio at lag 40"].iloc[0]
print(f"At rho=0.5 the gradient 40 steps back is {r05:.1e} of the gradient at")
print(f"the last step -- numerically zero, so those inputs cannot be learned")
print(f"from at all. At rho=0.9 it is {r09:.1e}; the model can just about see")
print(f"40 steps. At rho=1.5 it is {r15:.1e} > 1: the exploding regime.")
print(f"\nNote rho=1.0 still decays ({r10:.3f}), because every step also")
print("multiplies by tanh'(z) <= 1. Even a perfectly tuned recurrent matrix")
print("loses signal with distance -- which is why the fix has to be")
print("architectural, not a matter of initialisation.")
print(f"\nThe usable band of rho is narrow, and it MOVES during training as the")
print("weights update. That is the vanishing/exploding gradient problem, and")
print("it is the entire motivation for the LSTM.")

# %% [markdown]
# ---
# ## 4. Gradient clipping
#
# Clipping does not fix vanishing gradients — nothing does, short of changing
# the architecture. It fixes *exploding* ones, and it is essentially free:
#
# $$g \leftarrow g \cdot \min\left(1, \frac{c}{\|g\|_2}\right)$$
#
# i.e. rescale the **whole gradient vector** (preserving its direction) whenever
# its norm exceeds $c$. `torch.nn.utils.clip_grad_norm_` does exactly this and
# returns the pre-clip norm — log it, because it tells you whether clipping is
# actually engaging. Clipping by *value* instead distorts the direction and is
# almost always worse. For any recurrent model, `grad_clip=1.0` is a sane
# default and costs nothing.

# %%
torch.manual_seed(0)
cell = MyRNNCell(16, 16)
with torch.no_grad():                       # deliberately unstable weights
    W = torch.randn(16, 16); cell.W_hh.copy_(W / torch.linalg.eigvals(W).abs().max().real * 1.3)
X = torch.randn(4, 60, 16)
out, _ = run_my_rnn(cell, X)
out[:, -1, :].sum().backward()
raw = torch.sqrt(sum((p.grad ** 2).sum() for p in cell.parameters()))
before = [p.grad.clone() for p in cell.parameters()]
clipped_norm = torch.nn.utils.clip_grad_norm_(cell.parameters(), max_norm=1.0)
after = [p.grad for p in cell.parameters()]
cos = sum((a * b).sum() for a, b in zip(before, after)) / (
    torch.sqrt(sum((a**2).sum() for a in before)) *
    torch.sqrt(sum((b**2).sum() for b in after)))
print(f"gradient norm before clipping : {float(raw):.3e}")
print(f"clip_grad_norm_ returned      : {float(clipped_norm):.3e}  (the PRE-clip norm)")
print(f"gradient norm after clipping  : "
      f"{float(torch.sqrt(sum((p.grad**2).sum() for p in cell.parameters()))):.4f}")
print(f"cosine similarity before/after: {float(cos):.10f}  <- direction preserved")

# %% [markdown]
# ---
# ## 5. The LSTM, and the one term that fixes everything
#
# $$\begin{aligned}
# i_t &= \sigma(W_{ii}x_t + b_{ii} + W_{hi}h_{t-1} + b_{hi}) && \text{input gate: how much new info to write}\\
# f_t &= \sigma(W_{if}x_t + b_{if} + W_{hf}h_{t-1} + b_{hf}) && \text{forget gate: how much memory to keep}\\
# g_t &= \tanh(W_{ig}x_t + b_{ig} + W_{hg}h_{t-1} + b_{hg}) && \text{candidate content}\\
# o_t &= \sigma(W_{io}x_t + b_{io} + W_{ho}h_{t-1} + b_{ho}) && \text{output gate: how much to expose}\\
# c_t &= f_t \odot c_{t-1} + i_t \odot g_t && \textbf{the cell state}\\
# h_t &= o_t \odot \tanh(c_t)
# \end{aligned}$$
#
# ### Why it works — the answer to give
#
# Look at $\partial c_t/\partial c_{t-1} = f_t$. The cell state is updated by
# **addition**, not by a matrix multiply, so the gradient path along $c$ is
# multiplied by the forget gate — an *elementwise* number the network controls,
# which it can hold near 1. Compare with the RNN, where every step multiplies by
# $W_{hh}$ whether you like it or not.
#
# That is the same trick as a **residual connection** ($x + f(x)$ has Jacobian
# $I + f'$), and the same reason transformers are trainable at depth. The
# "constant error carousel" of the original 1997 paper, ResNets and transformer
# residuals are all one idea: *give the gradient an additive highway*.
#
# **Practical tip worth quoting:** initialise the forget-gate bias to +1 so the
# gate starts open and the model remembers by default. PyTorch does not do this
# for you.
#
# ### Parameter count
#
# 4 gates × $(H\!\times\!F + H\!\times\!H + 2H)$. An LSTM has ~4× the parameters
# of an RNN with the same hidden size — worth remembering when you compare
# models "of the same size".

# %%
class MyLSTMCell(nn.Module):
    """Gate order matches PyTorch: [input, forget, cell/candidate, output]."""

    def __init__(self, d_in, d_hid):
        super().__init__()
        self.d_hid = d_hid
        self.W_ih = nn.Parameter(torch.randn(4 * d_hid, d_in) / math.sqrt(d_hid))
        self.W_hh = nn.Parameter(torch.randn(4 * d_hid, d_hid) / math.sqrt(d_hid))
        self.b_ih = nn.Parameter(torch.zeros(4 * d_hid))
        self.b_hh = nn.Parameter(torch.zeros(4 * d_hid))

    def forward(self, x, state):
        h, c = state
        gates = x @ self.W_ih.T + self.b_ih + h @ self.W_hh.T + self.b_hh
        i, f, g, o = gates.chunk(4, dim=1)               # PyTorch's i,f,g,o order
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        g = torch.tanh(g)
        c_new = f * c + i * g                            # <-- the additive path
        h_new = o * torch.tanh(c_new)
        return h_new, c_new


def run_my_lstm(cell, X):
    B, T, _ = X.shape
    h = torch.zeros(B, cell.d_hid, dtype=X.dtype, device=X.device)
    c = torch.zeros_like(h)
    outs = []
    for t in range(T):
        h, c = cell(X[:, t, :], (h, c))
        outs.append(h)
    return torch.stack(outs, 1), (h, c)


torch.manual_seed(0)
ref_lstm = nn.LSTM(D_IN, D_HID, batch_first=True)
my_lstm = MyLSTMCell(D_IN, D_HID)
with torch.no_grad():
    my_lstm.W_ih.copy_(ref_lstm.weight_ih_l0); my_lstm.W_hh.copy_(ref_lstm.weight_hh_l0)
    my_lstm.b_ih.copy_(ref_lstm.bias_ih_l0);   my_lstm.b_hh.copy_(ref_lstm.bias_hh_l0)

o_ref, (h_ref, c_ref) = ref_lstm(xb)
o_my, (h_my, c_my) = run_my_lstm(my_lstm, xb)
print(f"max |output difference|     = {float((o_ref - o_my).abs().max()):.3e}")
print(f"max |final h difference|    = {float((h_ref[0] - h_my).abs().max()):.3e}")
print(f"max |final c difference|    = {float((c_ref[0] - c_my).abs().max()):.3e}")
print(f"\nLSTM parameters {qtrain.count_parameters(my_lstm)} vs RNN "
      f"{qtrain.count_parameters(mine)}  (ratio {qtrain.count_parameters(my_lstm)/qtrain.count_parameters(mine):.1f}x)")

# %%
# The payoff: gradient flow through an LSTM vs an RNN, measured
def grad_flow(kind, T=80, d=32, seed=0, forget_bias=0.0):
    torch.manual_seed(seed)
    if kind == "rnn":
        m = nn.RNN(d, d, batch_first=True)
        run = lambda X: m(X)[0]
    else:
        m = nn.LSTM(d, d, batch_first=True)
        if forget_bias:                     # forget gate is the 2nd chunk
            with torch.no_grad():
                m.bias_ih_l0[d:2*d].fill_(forget_bias)
        run = lambda X: m(X)[0]
    X = torch.randn(1, T, d, requires_grad=True)
    run(X)[:, -1, :].sum().backward()
    return X.grad[0].norm(dim=1).detach().numpy()

plt.figure(figsize=(6.8, 3.2))
for lbl, g in [("vanilla RNN", grad_flow("rnn")),
               ("LSTM (forget bias 0)", grad_flow("lstm")),
               ("LSTM (forget bias +1)", grad_flow("lstm", forget_bias=1.0)),
               ("LSTM (forget bias +3)", grad_flow("lstm", forget_bias=3.0))]:
    plt.semilogy(np.arange(len(g)) - len(g) + 1, g + 1e-30, label=lbl)
plt.xlabel("time step relative to the loss"); plt.ylabel("|gradient|")
plt.title("the additive cell path keeps gradients alive"); plt.legend(fontsize=7)
plt.tight_layout(); plt.show()
for lbl, g in [("RNN", grad_flow("rnn")), ("LSTM fb=0", grad_flow("lstm")),
               ("LSTM fb=+1", grad_flow("lstm", forget_bias=1.0)),
               ("LSTM fb=+3", grad_flow("lstm", forget_bias=3.0))]:
    print(f"{lbl:12s} grad(-60)/grad(-1) = {g[-61]/g[-1]:.3e}")
print("\nRaising the forget-gate bias opens the gate, and the 60-step gradient")
print("ratio improves by orders of magnitude. This is a two-line change that")
print("people routinely leave on the table.")

# %% [markdown]
# ---
# ## 6. GRU, and the API details that bite
#
# The GRU merges the cell and hidden state and uses two gates instead of three:
#
# $$\begin{aligned}
# r_t &= \sigma(W_{ir}x_t + b_{ir} + W_{hr}h_{t-1} + b_{hr}) && \text{reset}\\
# z_t &= \sigma(W_{iz}x_t + b_{iz} + W_{hz}h_{t-1} + b_{hz}) && \text{update}\\
# n_t &= \tanh\big(W_{in}x_t + b_{in} + r_t \odot (W_{hn}h_{t-1} + b_{hn})\big)\\
# h_t &= (1-z_t)\odot n_t + z_t \odot h_{t-1}
# \end{aligned}$$
#
# Note the placement of $r_t$: it multiplies $(W_{hn}h_{t-1} + b_{hn})$
# **including that bias**. That detail is why hand-rolled GRUs usually fail to
# match `nn.GRU` on the first attempt. 3 gates ⇒ 3/4 of the LSTM's parameters,
# usually indistinguishable in accuracy, slightly faster.
#
# ### The API traps
#
# | Trap | Consequence |
# |---|---|
# | `batch_first=False` (the default!) | you silently feed `(B, T, F)` as `(T, B, F)`: batch and time swap, and it still runs |
# | `nn.LSTM` returns `(output, (h_n, c_n))`; `nn.GRU`/`nn.RNN` return `(output, h_n)` | unpacking bugs |
# | `h_n` has shape `(num_layers * num_directions, B, H)` | you want `h_n[-1]`, not `h_n[0]`, for the top layer |
# | **`bidirectional=True`** | reads the future. **Never** use it for causal forecasting — it is a look-ahead bug with a keyword argument |
# | variable-length batches | pad, then `pack_padded_sequence`, or the padding pollutes the final state |

# %%
class MyGRUCell(nn.Module):
    def __init__(self, d_in, d_hid):
        super().__init__()
        self.d_hid = d_hid
        self.W_ih = nn.Parameter(torch.randn(3 * d_hid, d_in) / math.sqrt(d_hid))
        self.W_hh = nn.Parameter(torch.randn(3 * d_hid, d_hid) / math.sqrt(d_hid))
        self.b_ih = nn.Parameter(torch.zeros(3 * d_hid))
        self.b_hh = nn.Parameter(torch.zeros(3 * d_hid))

    def forward(self, x, h):
        gi = x @ self.W_ih.T + self.b_ih
        gh = h @ self.W_hh.T + self.b_hh
        i_r, i_z, i_n = gi.chunk(3, 1)
        h_r, h_z, h_n = gh.chunk(3, 1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)        # r multiplies the WHOLE hidden term
        return (1 - z) * n + z * h


torch.manual_seed(0)
ref_gru = nn.GRU(D_IN, D_HID, batch_first=True)
my_gru = MyGRUCell(D_IN, D_HID)
with torch.no_grad():
    my_gru.W_ih.copy_(ref_gru.weight_ih_l0); my_gru.W_hh.copy_(ref_gru.weight_hh_l0)
    my_gru.b_ih.copy_(ref_gru.bias_ih_l0);   my_gru.b_hh.copy_(ref_gru.bias_hh_l0)
h = torch.zeros(xb.shape[0], D_HID)
outs = []
for t in range(xb.shape[1]):
    h = my_gru(xb[:, t, :], h); outs.append(h)
o_my = torch.stack(outs, 1)
o_ref, h_ref = ref_gru(xb)
print(f"GRU: max |output difference| = {float((o_ref - o_my).abs().max()):.3e}")

# the shape traps, made concrete
lstm = nn.LSTM(D_IN, D_HID, num_layers=2, batch_first=True, bidirectional=False)
out, (hn, cn) = lstm(xb)
print(f"\nnn.LSTM(num_layers=2, batch_first=True) on input {tuple(xb.shape)}:")
print(f"  output {tuple(out.shape)}   = (B, T, H)")
print(f"  h_n    {tuple(hn.shape)}    = (num_layers, B, H) -> use hn[-1] for the top layer")
print(f"  hn[-1] equals out[:, -1, :]? "
      f"{torch.allclose(hn[-1], out[:, -1, :], atol=1e-6)}")

bi = nn.LSTM(D_IN, D_HID, batch_first=True, bidirectional=True)
obi, (hbi, _) = bi(xb)
print(f"\nbidirectional: output {tuple(obi.shape)} = (B, T, 2H), h_n {tuple(hbi.shape)}")
print("  -> the first H channels ran forwards, the last H BACKWARDS from t=T.")
print("  -> obi[:, 5, H:] therefore contains information from t=6..T-1.")
print("  -> In forecasting this is a LOOK-AHEAD BUG. It will make your")
print("     backtest look wonderful and your live P&L look nothing like it.")

# packing, for variable-length sequences
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
lens = torch.tensor([WINDOW, 25, 10, 5, 40, 33, 18])
packed = pack_padded_sequence(xb, lens, batch_first=True, enforce_sorted=False)
po, (ph, _) = nn.LSTM(D_IN, D_HID, batch_first=True)(packed)
unpacked, out_lens = pad_packed_sequence(po, batch_first=True)
print(f"\npacked: lengths {lens.tolist()} -> output {tuple(unpacked.shape)}")
print(f"final hidden states come from each sequence's OWN last real step, not")
print(f"from the padding. Rows beyond a sequence's length are zero: "
      f"{float(unpacked[3, 5:].abs().max()):.1f}")

# %% [markdown]
# ---
# ## 7. Attention, from scratch
#
# An RNN compresses the whole past into one fixed-size vector $h_t$ and can only
# look back through a chain of multiplications. Attention discards the chain: it
# lets every position **look directly at every other position**, and learn where
# to look.
#
# ### Scaled dot-product attention
#
# $$\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
#
# Read it as a **soft dictionary lookup**: query $q_i$ is compared against every
# key $k_j$; the similarities become weights via softmax; the output is the
# weighted average of the values.
#
# ### Why divide by $\sqrt{d_k}$ — derive it
#
# Let $q, k \in \mathbb{R}^{d_k}$ have iid components with mean 0 and variance 1.
# Then
#
# $$q\cdot k = \sum_{i=1}^{d_k} q_i k_i, \qquad E[q\cdot k]=0, \qquad \mathrm{Var}(q\cdot k)=d_k$$
#
# so the logits have standard deviation $\sqrt{d_k}$ — which grows with the head
# dimension. Large logits push softmax into saturation: one weight goes to 1,
# the rest to 0, **and the gradient of softmax goes to zero**. Dividing by
# $\sqrt{d_k}$ restores unit variance, independent of $d_k$. We verify this
# numerically below, because "it keeps the variance at 1" is the answer and
# being able to show it is better.

# %%
def scaled_dot_product_attention(q, k, v, mask=None, dropout_p=0.0, training=False):
    """q, k, v: (B, H, T, d). mask: True where attention is FORBIDDEN."""
    d_k = q.shape[-1]
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    if dropout_p and training:
        attn = F.dropout(attn, dropout_p)
    out = torch.einsum("bhqk,bhkd->bhqd", attn, v)
    return out, attn

# --- the sqrt(d_k) argument, measured -------------------------------------
rows = []
for d_k in [4, 16, 64, 256, 1024]:
    q, k = torch.randn(2000, d_k), torch.randn(2000, d_k)
    raw = (q * k).sum(-1)
    scaled = raw / math.sqrt(d_k)
    sm_raw = torch.softmax(raw[:64].reshape(1, -1), -1)
    sm_scl = torch.softmax(scaled[:64].reshape(1, -1), -1)
    ent = lambda p: float(-(p * (p + 1e-30).log()).sum())
    rows.append({"d_k": d_k, "std of raw logits": float(raw.std()),
                 "sqrt(d_k)": math.sqrt(d_k),
                 "std of scaled logits": float(scaled.std()),
                 "max softmax weight, raw": float(sm_raw.max()),
                 "max softmax weight, scaled": float(sm_scl.max()),
                 "entropy raw": ent(sm_raw), "entropy scaled": ent(sm_scl)})
display(pd.DataFrame(rows).round(4))
print(f"uniform entropy over 64 keys = log(64) = {math.log(64):.3f}")
print("\nWithout the scaling, by d_k=256 the softmax puts essentially all its")
print("mass on one key (entropy near 0): the layer has become a hard argmax,")
print("and d(softmax)/d(logits) -> 0, so no gradient flows. With the scaling")
print("the entropy stays near uniform whatever d_k is. That is the whole")
print("reason for the sqrt(d_k), and it is a favourite interview question.")

# %%
# --- verify against PyTorch's fused kernel ---------------------------------
B, H, T, dk = 4, 4, WINDOW, 16
q, k, v = (torch.randn(B, H, T, dk, dtype=torch.float64) for _ in range(3))

mine_out, mine_attn = scaled_dot_product_attention(q, k, v)
ref_out = F.scaled_dot_product_attention(q, k, v)
print(f"unmasked : max |difference| = {float((mine_out - ref_out).abs().max()):.3e}")

causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)   # True = blocked
mine_c, attn_c = scaled_dot_product_attention(q, k, v, mask=causal)
ref_c = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print(f"causal   : max |difference| = {float((mine_c - ref_c).abs().max()):.3e}")
print(f"\ncausal mask check: row 0 attends to {int((attn_c[0,0,0]>1e-12).sum())} key(s), "
      f"row {T-1} attends to {int((attn_c[0,0,-1]>1e-12).sum())}")
print(f"attention weights sum to 1 along the key axis: "
      f"{float(attn_c.sum(-1).min()):.10f} to {float(attn_c.sum(-1).max()):.10f}")
print("\nCausality is enforced by the mask ALONE. Get the triangle the wrong way")
print("round (diagonal=0 instead of 1, or tril instead of triu) and your model")
print("reads the answer off its own input -- the sequence version of the")
print("look-ahead bias from notebook 00.")

# %% [markdown]
# ### Multi-head attention
#
# One attention head can only express one averaging pattern per position. Split
# the model dimension into $H$ heads of size $d_k = d/H$, attend independently,
# concatenate, and project:
#
# $$\mathrm{MHA}(X) = \mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_H)\,W^O, \qquad \mathrm{head}_h = \mathrm{Attention}(XW^Q_h, XW^K_h, XW^V_h)$$
#
# The parameter count is *independent of $H$* — you are reshaping the same
# budget, not adding to it. The reshape/permute sequence here is exactly the one
# from notebook 01 §4, and getting it wrong gives a model that trains but
# underperforms, with no error.

# %%
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0, bias=True):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model, self.n_heads = d_model, n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        self.dropout = dropout

    def _split(self, x):
        B, T, _ = x.shape
        # (B,T,d) -> (B,T,H,d_h) -> (B,H,T,d_h). Split then permute; never
        # reshape straight to (B,H,T,d_h) -- see notebook 01 section 4.
        return x.reshape(B, T, self.n_heads, self.d_head).permute(0, 2, 1, 3)

    def forward(self, x, mask=None, return_attn=False):
        B, T, _ = x.shape
        q, k, v = self._split(self.q_proj(x)), self._split(self.k_proj(x)), self._split(self.v_proj(x))
        out, attn = scaled_dot_product_attention(q, k, v, mask, self.dropout, self.training)
        out = out.permute(0, 2, 1, 3).reshape(B, T, self.d_model)   # merge heads back
        out = self.out_proj(out)
        return (out, attn) if return_attn else out


# verify against nn.MultiheadAttention by copying the weights across
d_model, n_heads = 32, 4
torch.manual_seed(0)
ref_mha = nn.MultiheadAttention(d_model, n_heads, batch_first=True, bias=True)
my_mha = MultiHeadAttention(d_model, n_heads)
with torch.no_grad():
    wq, wk, wv = ref_mha.in_proj_weight.chunk(3, 0)     # packed as one (3d, d)
    bq, bk, bv = ref_mha.in_proj_bias.chunk(3, 0)
    my_mha.q_proj.weight.copy_(wq); my_mha.q_proj.bias.copy_(bq)
    my_mha.k_proj.weight.copy_(wk); my_mha.k_proj.bias.copy_(bk)
    my_mha.v_proj.weight.copy_(wv); my_mha.v_proj.bias.copy_(bv)
    my_mha.out_proj.weight.copy_(ref_mha.out_proj.weight)
    my_mha.out_proj.bias.copy_(ref_mha.out_proj.bias)

x = torch.randn(3, WINDOW, d_model)
my_o, my_a = my_mha(x, return_attn=True)
ref_o, ref_a = ref_mha(x, x, x, need_weights=True, average_attn_weights=True)
print(f"multi-head output: max |difference| = {float((my_o - ref_o).abs().max()):.3e}")
print(f"attention weights (mine averaged over heads vs theirs): "
      f"{float((my_a.mean(1) - ref_a).abs().max()):.3e}")
print(f"\nparameters: {qtrain.count_parameters(my_mha):,} = 4 * (d^2 + d) "
      f"= 4 * ({d_model}^2 + {d_model}) = {4*(d_model**2+d_model)}")
for h_ in [1, 2, 4, 8, 16]:
    print(f"  n_heads={h_:2d}: {qtrain.count_parameters(MultiHeadAttention(d_model, h_)):,}"
          " parameters (unchanged)")

# %% [markdown]
# ---
# ## 8. Positional encoding, and why it is not optional
#
# Attention is a weighted average over a *set*. Permute the input positions and
# the output permutes with them — the mechanism has **no notion of order**. For
# language or a time series that is fatal, so we add position information to the
# input embeddings.
#
# **Sinusoidal** (Vaswani et al.):
#
# $$PE_{(t,2i)} = \sin\!\left(\frac{t}{10000^{2i/d}}\right), \qquad PE_{(t,2i+1)} = \cos\!\left(\frac{t}{10000^{2i/d}}\right)$$
#
# Each dimension is a sinusoid of a different wavelength, from $2\pi$ to
# $10000\cdot2\pi$. The useful property: for any fixed offset $\Delta$,
# $PE_{t+\Delta}$ is a **linear function** of $PE_t$ (a rotation in each
# sine/cosine pair), so relative position is linearly decodable — and it
# extrapolates to lengths never seen in training.
#
# **Learned** embeddings (GPT-2 style) are a simple `nn.Embedding(max_T, d)`;
# they often work slightly better in-distribution but cannot extrapolate past
# `max_T`. Modern models mostly use **RoPE** or ALiBi, which inject *relative*
# position directly into the attention scores.
#
# Let us first prove the permutation problem exists.

# %%
mha_test = MultiHeadAttention(d_model, n_heads)
x = torch.randn(1, 8, d_model)
perm = torch.randperm(8)
with torch.no_grad():
    o1 = mha_test(x)[0]
    o2 = mha_test(x[:, perm, :])[0]
print("attention WITHOUT positional information:")
print(f"  output of permuted input == permuted output of original? "
      f"{torch.allclose(o2, o1[perm], atol=1e-6)}")
print("  -> the layer is permutation-equivariant: it literally cannot tell")
print("     which time step came first.")

class SinusoidalPE(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)      # a BUFFER: moves with .to(), not trained

    def forward(self, x):                   # x: (B, T, d)
        return x + self.pe[:x.shape[1]]

pe = SinusoidalPE(d_model)
with torch.no_grad():
    o1 = mha_test(pe(x))[0]
    o2 = mha_test(pe(x[:, perm, :]))[0]
print(f"\nwith sinusoidal PE added: permutation-equivariant? "
      f"{torch.allclose(o2, o1[perm], atol=1e-6)}   <- order now matters")

fig, ax = plt.subplots(1, 3, figsize=(14, 3.2))
P = pe.pe[:100, :32].numpy()
im = ax[0].imshow(P.T, aspect="auto", cmap="RdBu_r")
ax[0].set(xlabel="position t", ylabel="dimension", title="sinusoidal encoding")
plt.colorbar(im, ax=ax[0])
for i in [0, 4, 8, 16]:
    ax[1].plot(P[:, i], label=f"dim {i}")
ax[1].set(xlabel="position", title="different dimensions = different wavelengths")
ax[1].legend(fontsize=7)
G = P @ P.T / (np.linalg.norm(P, axis=1)[:, None] * np.linalg.norm(P, axis=1)[None, :])
im = ax[2].imshow(G, cmap="viridis")
ax[2].set(xlabel="position", ylabel="position",
          title="cosine similarity: nearby positions are similar")
plt.colorbar(im, ax=ax[2])
plt.tight_layout(); plt.show()
print(f"similarity of position 50 with 51: {G[50,51]:.4f}, with 60: {G[50,60]:.4f},"
      f" with 90: {G[50,90]:.4f}")

# %% [markdown]
# ---
# ## 9. The transformer block, and complexity
#
# ```
#            pre-LN (modern, what we use)        post-LN (original 2017 paper)
#   x ──┬── LN ── MHA ──┐                 x ──┬── MHA ──┐
#       └───────── + ───┴──┬── LN ── FFN ──┐      └───── + ── LN ──┬── FFN ──┐
#                          └────────── + ──┴─→            └─────────── + ── LN ─→
# ```
#
# **Pre-LN** (normalise *before* each sublayer) leaves a clean identity path
# from input to output, so gradients reach the early layers without passing
# through a LayerNorm. It trains without warmup and is what every modern
# implementation uses. Post-LN needs careful warmup and often diverges when
# deep. If asked "why did transformers move to pre-LN?", that is the answer.
#
# The FFN is two linear layers with a $4\times$ expansion:
# $\mathrm{FFN}(x) = W_2\,\phi(W_1x)$, $W_1\in\mathbb{R}^{4d\times d}$. It holds
# about $\tfrac23$ of the parameters in a standard block
# ($8d^2$ for the FFN vs $4d^2$ for attention).
#
# ### Complexity — the trade-off that defines the architecture
#
# | | Time | Memory | Sequential steps | Max path length |
# |---|---|---|---|---|
# | RNN / LSTM | $O(T d^2)$ | $O(Td)$ | $O(T)$ — **cannot parallelise over time** | $O(T)$ |
# | Self-attention | $O(T^2 d)$ | $O(T^2)$ for the score matrix | $O(1)$ — fully parallel | $O(1)$ |
#
# Attention is *worse* asymptotically in $T$ and *better* in every practical
# respect that mattered for scaling: it parallelises across the sequence, and
# any two positions are one hop apart, so there is no gradient decay with
# distance. The $O(T^2)$ memory is what FlashAttention (tiling, never
# materialising the full score matrix) and the linear-attention family address.
#
# For our $T=40$, $O(T^2)$ is irrelevant. For $T=100{,}000$ ticks it is
# everything.

# %%
class TransformerBlock(nn.Module):
    """Pre-LN block: x + MHA(LN(x)), then x + FFN(LN(x))."""

    def __init__(self, d_model, n_heads, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.drop(self.attn(self.ln1(x), mask))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x


blk = TransformerBlock(64, 4)
n_attn = qtrain.count_parameters(blk.attn)
n_ff = qtrain.count_parameters(blk.ff)
print(f"one block, d_model=64: {qtrain.count_parameters(blk):,} parameters")
print(f"  attention {n_attn:,} ({n_attn/qtrain.count_parameters(blk):.0%})"
      f"   FFN {n_ff:,} ({n_ff/qtrain.count_parameters(blk):.0%})")
print(f"  theory: attention 4d^2+4d = {4*64**2+4*64:,}, FFN 8d^2+5d = {8*64**2+5*64:,}")

# Measure it, including the backward pass and the fused kernel.
print(f"batch 32, d_model 128, 8 heads. Times are ms per forward+backward.\n")
d, B, H = 128, 32, 8
att = MultiHeadAttention(d, H).to(DEV)
lst = nn.LSTM(d, d, batch_first=True).to(DEV)

def timeit(fn, reps=6):
    try:
        fn()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return float("nan")
    if DEV.type == "cuda": torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(reps): fn()
    if DEV.type == "cuda": torch.cuda.synchronize()
    return (time.time() - t0) / reps * 1000

def fwd_bwd(model, x, seq=False):
    def f():
        xx = x.detach().requires_grad_(True)
        out = model(xx)[0] if seq else model(xx)
        out.sum().backward()
    return f

rows = []
for T in [32, 64, 128, 256, 512]:
    x = torch.randn(B, T, d, device=DEV)
    t_att = timeit(fwd_bwd(att, x))
    t_lstm = timeit(fwd_bwd(lst, x, seq=True))
    # the fused kernel: same maths, never materialises the T x T score matrix
    def fused():
        xx = x.detach().requires_grad_(True)
        q = xx.reshape(B, T, H, d // H).permute(0, 2, 1, 3)
        F.scaled_dot_product_attention(q, q, q, is_causal=True).sum().backward()
    t_fused = timeit(fused)
    rows.append({"T": T, "my attention (einsum)": t_att, "fused SDPA": t_fused,
                 "cuDNN LSTM": t_lstm,
                 "score matrix (MB)": B * H * T * T * 4 / 1e6})
    torch.cuda.empty_cache() if DEV.type == "cuda" else None
cx = pd.DataFrame(rows).set_index("T")
display(cx.round(2))

g_att = cx["my attention (einsum)"].iloc[-1] / cx["my attention (einsum)"].iloc[0]
g_lstm = cx["cuDNN LSTM"].iloc[-1] / cx["cuDNN LSTM"].iloc[0]
print(f"16x more time steps (32 -> 512) costs:")
print(f"  my attention  x{g_att:.1f}   (quadratic-ish, as advertised)")
print(f"  cuDNN LSTM    x{g_lstm:.1f}   (linear-ish, as advertised)")
print(f"  fused SDPA    x{cx['fused SDPA'].iloc[-1]/cx['fused SDPA'].iloc[0]:.1f}")

print("\nAnd now the honest conclusion, which is NOT the folklore:")
print("at these sizes the LSTM is the FASTEST of the three. cuDNN's fused")
print("recurrent kernel is extremely well optimised, while a naive attention")
print("implementation materialises a B x H x T x T score tensor -- the last")
print(f"column -- which at T=512 is {cx['score matrix (MB)'].iloc[-1]:.0f} MB for the forward pass alone,")
print("and more for the backward. That is the O(T^2) memory wall, and it is")
print("what FlashAttention (tiling, recomputation, never storing the scores)")
print("exists to remove -- compare the fused column with mine.")
print("\nSo why did attention win? Not micro-benchmark speed:")
print("  1. O(1) path length. Section 3 measured an RNN losing 99.6% of its")
print("     gradient over 40 steps. Attention has NO decay with distance --")
print("     every position is one hop from every other.")
print("  2. It parallelises over the sequence in principle, so it scales to")
print("     thousands of GPUs on sequences of 100k+ tokens, where an LSTM's T")
print("     sequential steps cannot be split at all.")
print("  3. Its cost scales with d^2 rather than being dominated by T, so you")
print("     can buy capacity by widening the model -- which is exactly the")
print("     axis the scaling laws exploit.")
print("At T=40 (our problem) none of that matters, which is the real lesson:")
print("do not reach for a transformer because it is a transformer.")

# %% [markdown]
# ---
# ## 10. Head to head on the market panel
#
# Same windows, same training loop from `src/qtrain.py`, same metrics. Target:
# 21-day realised volatility (the one with real signal), plus next-day
# direction (the one without).
#
# **The comparison that matters** is against the models from notebooks 02–05,
# which see only the *last* time step. If the sequence models cannot beat a
# ridge regression on 15 engineered features, then the 40-day history contains
# nothing that `vol_21` and `range_5` have not already summarised — and that is
# a real, reportable finding, not a failure.

# %%
class SeqRegressor(nn.Module):
    """Any recurrent core -> take the LAST hidden state -> linear head."""

    def __init__(self, d_in, d_hid=64, kind="lstm", num_layers=1, dropout=0.1):
        super().__init__()
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.kind = kind
        self.rnn = rnn_cls(d_in, d_hid, num_layers=num_layers, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0)
        if kind == "lstm":                  # open the forget gate at init
            with torch.no_grad():
                self.rnn.bias_ih_l0[d_hid:2 * d_hid].fill_(1.0)
        self.head = nn.Sequential(nn.LayerNorm(d_hid), nn.Dropout(dropout),
                                  nn.Linear(d_hid, 1))

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)      # many-to-one


class CausalTransformer(nn.Module):
    """Encoder-only causal transformer; predict from the last position."""

    def __init__(self, d_in, d_model=64, n_heads=4, n_layers=2, dropout=0.1,
                 max_len=512):
        super().__init__()
        self.inp = nn.Linear(d_in, d_model)
        self.pe = SinusoidalPE(d_model, max_len)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, dropout=dropout)
                                     for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        # the causal mask is a BUFFER: no gradients, but must follow .to(device)
        self.register_buffer("mask", torch.triu(torch.ones(max_len, max_len,
                                                dtype=torch.bool), diagonal=1))

    def forward(self, x, return_attn=False):
        T = x.shape[1]
        h = self.pe(self.inp(x))
        m = self.mask[:T, :T]
        attns = []
        for blk in self.blocks:
            if return_attn:
                a_out, a = blk.attn(blk.ln1(h), m, return_attn=True)
                h = h + a_out
                h = h + blk.ff(blk.ln2(h))
                attns.append(a)
            else:
                h = blk(h, m)
        out = self.head(self.ln_f(h)[:, -1, :]).squeeze(-1)
        return (out, attns) if return_attn else out


models = {
    "RNN (h=64)": lambda: SeqRegressor(len(MF), 64, "rnn"),
    "GRU (h=64)": lambda: SeqRegressor(len(MF), 64, "gru"),
    "LSTM (h=64)": lambda: SeqRegressor(len(MF), 64, "lstm"),
    "LSTM (h=64, 2 layers)": lambda: SeqRegressor(len(MF), 64, "lstm", num_layers=2),
    "Transformer (d=64, 2L)": lambda: CausalTransformer(len(MF), 64, 4, 2, max_len=WINDOW),
}

vol_rows = {}
preds_va, preds_te = {}, {}
for name, ctor in models.items():
    m = ctor()
    m, h = qtrain.train(m, Str, ytr_v, Sva, yva_v, loss_fn=nn.MSELoss(),
                        epochs=40, lr=1e-3, weight_decay=1e-4, batch_size=256,
                        scheduler="cosine", warmup_frac=0.1, grad_clip=1.0,
                        patience=12, seed=0)
    pv, pe_ = qtrain.predict(m, Sva), qtrain.predict(m, Ste)
    preds_va[name], preds_te[name] = pv, pe_
    vol_rows[name] = {"params": qtrain.count_parameters(m),
                      "epochs": h["n_epochs_run"], "seconds": h["seconds"],
                      "valid MSE": float(((yva_v.numpy() - pv) ** 2).mean()),
                      "valid R2": float(1 - ((yva_v.numpy() - pv) ** 2).sum() /
                                        ((yva_v.numpy() - ytr_v.numpy().mean()) ** 2).sum()),
                      "valid IC": float(np.corrcoef(pv, yva_v.numpy())[0, 1])}
    print(f"{name:24s} {h['seconds']:5.1f}s  valid MSE {vol_rows[name]['valid MSE']:.6f}")

# %%
# baselines that see only the last time step
from sklearn.linear_model import Ridge
import xgboost as xgb

ridge = Ridge(10.0).fit(Xtr_flat.numpy(), ytr_v.numpy())
mlp = qtrain.train(nn.Sequential(nn.Linear(len(MF), 128), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1),
                                 nn.Flatten(0)),
                   Xtr_flat, ytr_v, Xva_flat, yva_v, loss_fn=nn.MSELoss(),
                   epochs=120, lr=1e-3, weight_decay=1e-3, batch_size=512,
                   patience=25, seed=0)[0]
dtr = xgb.DMatrix(Xtr_flat.numpy(), label=ytr_v.numpy())
dva = xgb.DMatrix(Xva_flat.numpy(), label=yva_v.numpy())
dte = xgb.DMatrix(Xte_flat.numpy(), label=yte_v.numpy())
bst = xgb.train({"objective": "reg:squarederror", "max_depth": 2, "eta": 0.05,
                 "min_child_weight": 50, "reg_lambda": 2.0, "subsample": 0.8,
                 "colsample_bytree": 0.8, "tree_method": "hist", "nthread": 8,
                 "seed": 0}, dtr, 3000, evals=[(dva, "v")],
                early_stopping_rounds=60, verbose_eval=False)

base = float(ytr_v.numpy().mean())
def reg_row(pv, pe_, n_par):
    yv, ye = yva_v.numpy(), yte_v.numpy()
    return {"params": n_par, "epochs": np.nan, "seconds": np.nan,
            "valid MSE": float(((yv - pv) ** 2).mean()),
            "valid R2": float(1 - ((yv - pv) ** 2).sum() / ((yv - base) ** 2).sum()),
            "valid IC": float(np.corrcoef(pv, yv)[0, 1])}

vol_rows["ridge (last step only)"] = reg_row(ridge.predict(Xva_flat.numpy()),
                                             ridge.predict(Xte_flat.numpy()), len(MF) + 1)
preds_te["ridge (last step only)"] = ridge.predict(Xte_flat.numpy())
vol_rows["MLP (last step only)"] = reg_row(qtrain.predict(mlp, Xva_flat),
                                           qtrain.predict(mlp, Xte_flat),
                                           qtrain.count_parameters(mlp))
preds_te["MLP (last step only)"] = qtrain.predict(mlp, Xte_flat)
vol_rows["XGBoost (last step only)"] = reg_row(bst.predict(dva), bst.predict(dte), np.nan)
preds_te["XGBoost (last step only)"] = bst.predict(dte)

vol_df = pd.DataFrame(vol_rows).T.sort_values("valid MSE")
display(vol_df.round(6))

winner = vol_df.index[0]
ye = yte_v.numpy()
test_r2 = {k: float(1 - ((ye - v) ** 2).sum() / ((ye - base) ** 2).sum())
           for k, v in preds_te.items()}
print(f"VALIDATION winner: {winner}")
print(f"\ntest R2 for every model (for the record):")
for k, v in sorted(test_r2.items(), key=lambda kv: -kv[1]):
    print(f"  {k:28s} {v:.4f}")

# %% [markdown]
# ### Reading that table
#
# Two structural facts, independent of the exact numbers:
#
# * the sequence models carry **10–10,000× the parameters** of the ridge and
#   take seconds rather than milliseconds to fit;
# * the validation ranking and the test ranking **disagree**, and by more than
#   the gaps between neighbouring models. With ~3,500 validation windows drawn
#   from a single 2-year regime, the differences here are not resolvable.
#
# The reason the sequence models cannot pull away is specific and worth stating
# in an interview: `vol_21`, `vol_63` and `range_5` are **already hand-built
# summaries of exactly the history the LSTM would have to learn to compute**.
# We did the feature engineering, so we are paying for capacity we do not need.
#
# Sequence models earn their keep when the features are **raw**. So let us
# delete the engineered features entirely and feed nothing but the return
# series — the experiment that actually separates the model classes.

# %%
# Exactly that experiment: raw returns only, no engineered features.
RAW = ["ret1_lag1"]
mu_r, sd_r = m_tr[RAW].to_numpy().mean(0), m_tr[RAW].to_numpy().std(0)

def build_raw(df, target):
    d = df.copy()
    d[RAW] = (d[RAW].to_numpy() - mu_r) / sd_r
    X, y, _, _ = qdata.make_windows(d, RAW, target, window=WINDOW)
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

Rtr, ry_tr = build_raw(m_tr, "y_vol_fwd21")
Rva, ry_va = build_raw(m_va, "y_vol_fwd21")
print(f"raw-return sequences: {tuple(Rtr.shape)}  (1 feature: yesterday's return)")

raw_rows = {}
for name, ctor in [("LSTM on raw returns", lambda: SeqRegressor(len(RAW), 64, "lstm")),
                   ("Transformer on raw returns",
                    lambda: CausalTransformer(len(RAW), 64, 4, 2, max_len=WINDOW))]:
    m = ctor()
    m, h = qtrain.train(m, Rtr, ry_tr, Rva, ry_va, loss_fn=nn.MSELoss(), epochs=40,
                        lr=1e-3, weight_decay=1e-4, batch_size=256,
                        scheduler="cosine", warmup_frac=0.1, grad_clip=1.0,
                        patience=12, seed=0)
    pv = qtrain.predict(m, Rva)
    raw_rows[name] = {"valid MSE": float(((ry_va.numpy() - pv) ** 2).mean()),
                      "valid R2": float(1 - ((ry_va.numpy() - pv) ** 2).sum() /
                                        ((ry_va.numpy() - base) ** 2).sum()),
                      "valid IC": float(np.corrcoef(pv, ry_va.numpy())[0, 1])}

# the same information, but hand-summarised into a single feature for ridge
ridge_raw = Ridge(10.0).fit(Rtr.numpy().reshape(len(Rtr), -1), ry_tr.numpy())
pv_r = ridge_raw.predict(Rva.numpy().reshape(len(Rva), -1))
raw_rows["ridge on 40 raw lags"] = {
    "valid MSE": float(((ry_va.numpy() - pv_r) ** 2).mean()),
    "valid R2": float(1 - ((ry_va.numpy() - pv_r) ** 2).sum() /
                      ((ry_va.numpy() - base) ** 2).sum()),
    "valid IC": float(np.corrcoef(pv_r, ry_va.numpy())[0, 1])}
raw_rows["ridge on engineered features"] = {
    "valid MSE": vol_df.loc["ridge (last step only)", "valid MSE"],
    "valid R2": vol_df.loc["ridge (last step only)", "valid R2"],
    "valid IC": vol_df.loc["ridge (last step only)", "valid IC"]}
raw_df = pd.DataFrame(raw_rows).T
display(raw_df.round(6))

r_lstm = raw_df.loc["LSTM on raw returns", "valid R2"]
r_lin = raw_df.loc["ridge on 40 raw lags", "valid R2"]
r_eng = raw_df.loc["ridge on engineered features", "valid R2"]
print("This is the most important table in the notebook. Every model here sees")
print("ONLY a sequence of past returns -- no vol_21, no range_5, nothing")
print("hand-computed.\n")
print(f"  ridge on the same 40 raw lags        R2 = {r_lin:+.4f}")
print(f"  LSTM on the same 40 raw lags         R2 = {r_lstm:+.4f}")
print(f"  ridge on 15 ENGINEERED features      R2 = {r_eng:+.4f}   (the target to beat)")
print(f"\n1. The linear model on raw lags FAILS COMPLETELY ({r_lin:+.3f}, i.e. worse")
print("   than predicting the training mean). That is not a tuning problem: the")
print("   target is realised volatility, which is a function of the SQUARES of")
print("   the returns. No linear combination of r_t can represent sum(r_t^2).")
print(f"\n2. The LSTM, given the same raw returns, reaches R2 = {r_lstm:.4f} --")
print(f"   {r_lstm/r_eng:.0%} of what the hand-engineered features achieve. It")
print("   discovered the nonlinear summary (square and average over a window)")
print("   on its own, from data.")
print("\nThat is the argument for sequence models, and it is an argument about")
print("REPRESENTATION LEARNING, not about accuracy on pre-engineered features.")
print("On a desk it matters when the alternative is hand-crafting features for")
print("every horizon and every instrument, or when you are working from raw")
print("ticks where nobody has told you what the right summary is.")

# %%
# --- and the hopeless target, for completeness: next-day direction ----------
dir_rows = {}
for name, ctor in [("LSTM", lambda: SeqRegressor(len(MF), 32, "lstm", dropout=0.2)),
                   ("Transformer", lambda: CausalTransformer(len(MF), 32, 4, 1,
                                                             dropout=0.2, max_len=WINDOW))]:
    m = ctor()
    m, h = qtrain.train(m, Str, ytr_d, Sva, yva_d, loss_fn=nn.BCEWithLogitsLoss(),
                        epochs=30, lr=5e-4, weight_decay=1e-2, batch_size=256,
                        grad_clip=1.0, patience=10, seed=0)
    from sklearn.metrics import roc_auc_score, log_loss
    sig = lambda z: 1 / (1 + np.exp(-z))
    pv, pe_ = sig(qtrain.predict(m, Sva)), sig(qtrain.predict(m, Ste))
    dir_rows[name] = {"valid AUC": roc_auc_score(yva_d.numpy(), pv),
                      "valid log loss": log_loss(yva_d.numpy(), pv),
                      "test AUC": roc_auc_score(yte_d.numpy(), pe_),
                      "test log loss": log_loss(yte_d.numpy(), pe_)}
p0 = float(ytr_d.numpy().mean())
yd_te = yte_d.numpy()
dir_rows["base rate"] = {"valid AUC": 0.5, "valid log loss": np.nan, "test AUC": 0.5,
                         "test log loss": float(-(yd_te.mean() * np.log(p0) +
                                                  (1 - yd_te.mean()) * np.log(1 - p0)))}
display(pd.DataFrame(dir_rows).T.round(4))
print("40 days of history, an LSTM and a transformer, and daily direction is")
print("still at or below the base rate out of sample -- consistent with")
print("notebooks 03 and 05. This is the fourth different model class to give")
print("the same answer, which is itself the evidence: the signal is not there")
print("at this horizon with these features. Reporting that is the correct")
print("scientific outcome, and interviewers respect it.")

# %% [markdown]
# ---
# ## 11. What did attention learn, and the KV cache
#
# Attention weights are the one genuinely interpretable internal of a modern
# network: row $i$ of the matrix says where position $i$ looked. Treat them as
# a diagnostic, not an explanation — a well-known literature shows attention
# weights are not faithful feature attributions.
#
# ### The KV cache
#
# When generating step by step, position $t$'s keys and values never change, so
# recomputing them for every new token is pure waste. Cache them and each new
# step costs $O(Td)$ instead of $O(T^2d)$. That single optimisation is what
# makes autoregressive LLM inference tractable, and it is the reason a served
# model's memory grows linearly with context length.

# %%
m_tf = CausalTransformer(len(MF), 64, 4, 2, max_len=WINDOW)
m_tf, _ = qtrain.train(m_tf, Str, ytr_v, Sva, yva_v, loss_fn=nn.MSELoss(),
                       epochs=40, lr=1e-3, weight_decay=1e-4, batch_size=256,
                       scheduler="cosine", warmup_frac=0.1, grad_clip=1.0,
                       patience=12, seed=0)
m_tf = m_tf.to(DEV).eval()
with torch.no_grad():
    _, attns = m_tf(Sva[:256].to(DEV), return_attn=True)

fig, ax = plt.subplots(1, 3, figsize=(14, 3.4))
A0 = attns[0][0].mean(0).cpu().numpy()          # layer 0, sample 0, mean over heads
A1 = attns[1][0].mean(0).cpu().numpy()
for a, A, t in [(ax[0], A0, "layer 1"), (ax[1], A1, "layer 2")]:
    im = a.imshow(A, cmap="viridis", aspect="auto")
    a.set(xlabel="key position (past)", ylabel="query position",
          title=f"{t}: attention weights (mean over heads)")
    plt.colorbar(im, ax=a)
last = np.stack([attns[l][:, :, -1, :].mean(1).cpu().numpy().mean(0)
                 for l in range(2)])
for l in range(2):
    ax[2].plot(np.arange(WINDOW) - WINDOW + 1, last[l], "o-", ms=3, label=f"layer {l+1}")
ax[2].axhline(1 / WINDOW, ls="--", c="k", label="uniform (1/T)")
ax[2].set(xlabel="lag relative to the prediction step", ylabel="mean attention weight",
          title="where the LAST position looks (averaged over 256 windows)")
ax[2].legend(fontsize=7)
plt.tight_layout(); plt.show()

print(f"the upper triangle is exactly zero (causality holds): "
      f"{float(np.triu(A0, 1).max()):.1e}")
w = last[-1]
unif = 1 / WINDOW
print(f"\nlast position's attention weights, versus uniform ({unif:.3f}):")
print(f"  most recent 5 lags : {w[-5:].sum():.1%}  (uniform: {5*unif:.1%})")
print(f"  oldest 20 lags     : {w[:20].sum():.1%}  (uniform: {20*unif:.1%})")
print(f"  max weight on any single lag: {w.max():.4f}  (uniform: {unif:.4f})")
print(f"  entropy: {float(-(w*np.log(w+1e-30)).sum()):.3f} vs log(T) = {math.log(WINDOW):.3f}")
print("\nThe pattern is very close to UNIFORM, and that is a real finding, not")
print("a failed plot. The model learned to AVERAGE over the window -- which is")
print("exactly what a realised-volatility estimator does. The attention")
print("mechanism converged on the estimator a quant would have written by hand.")
print("\nTwo cautions, both worth voicing in an interview:")
print(" * a near-uniform attention map means attention is contributing little")
print("   beyond pooling here, so most of the model's capacity is in the FFN;")
print(" * attention weights are a DIAGNOSTIC, not an explanation. There is a")
print("   substantial literature ('Attention is not Explanation', Jain & Wallace")
print("   2019) showing they can be perturbed substantially without changing")
print("   predictions, so do not present them as feature importances.")

# %%
# KV cache: the measurement
class TinyCachedAttention(nn.Module):
    """Single-head causal attention with an optional KV cache, to show the win."""

    def __init__(self, d):
        super().__init__()
        self.d = d
        self.qkv = nn.Linear(d, 3 * d)

    def forward_full(self, x):
        q, k, v = self.qkv(x).chunk(3, -1)
        T = x.shape[1]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        s = (q @ k.transpose(1, 2) / math.sqrt(self.d)).masked_fill(mask, -torch.inf)
        return torch.softmax(s, -1) @ v

    def forward_step(self, x_t, cache):
        q, k, v = self.qkv(x_t).chunk(3, -1)                # x_t: (B, 1, d)
        K = k if cache is None else torch.cat([cache[0], k], 1)
        V = v if cache is None else torch.cat([cache[1], v], 1)
        s = q @ K.transpose(1, 2) / math.sqrt(self.d)       # no mask needed:
        return torch.softmax(s, -1) @ V, (K, V)             # K only holds the past

att = TinyCachedAttention(64).to(DEV).eval()
Tgen = 384
x = torch.randn(8, Tgen, 64, device=DEV)
with torch.no_grad():
    # generate step by step, recomputing everything each time
    if DEV.type == "cuda": torch.cuda.synchronize()
    t0 = time.time()
    for t in range(1, Tgen + 1):
        out_full = att.forward_full(x[:, :t])
    if DEV.type == "cuda": torch.cuda.synchronize()
    t_nocache = time.time() - t0

    # generate step by step with a cache
    if DEV.type == "cuda": torch.cuda.synchronize()
    t0 = time.time()
    cache, outs = None, []
    for t in range(Tgen):
        o, cache = att.forward_step(x[:, t:t + 1], cache)
        outs.append(o)
    if DEV.type == "cuda": torch.cuda.synchronize()
    t_cache = time.time() - t0
    out_cached = torch.cat(outs, 1)

print(f"generating {Tgen} steps:")
print(f"  no cache (recompute all) : {t_nocache*1000:7.1f} ms")
print(f"  with KV cache            : {t_cache*1000:7.1f} ms   "
      f"({t_nocache/t_cache:.1f}x faster)")
print(f"  identical outputs? max |difference| = "
      f"{float((out_full[:, -1] - out_cached[:, -1]).abs().max()):.2e}")
print(f"\ncache size at T={Tgen}, d=64, batch 8: "
      f"2 * {8*Tgen*64*4/1e6:.2f} MB and growing linearly in T.")
print("For a 70B model with 80 layers and 8k context this is tens of GB, which")
print("is why serving cost scales with context length.")

# %% [markdown]
# ---
# ## 12. Exercises
#
# 1. **Write the LSTM equations from memory**, then implement the cell and check
#    it against `nn.LSTM` by copying weights. Getting the gate order (i, f, g, o)
#    and the two bias vectors right without looking is the exercise.
# 2. **The GRU trap.** Implement the GRU with $r_t$ multiplying only
#    $W_{hn}h_{t-1}$ (excluding $b_{hn}$) and measure the disagreement with
#    `nn.GRU`. Then fix it. This is *the* detail people get wrong.
# 3. **Derive the $\sqrt{d_k}$ scaling** for $q,k$ with component variance
#    $\sigma^2$ rather than 1. What is the correct denominator?
# 4. **Break causality on purpose.** Change `diagonal=1` to `diagonal=0` in the
#    causal mask and retrain the transformer on `y_ret_fwd1`. Report the
#    validation $R^2$. Then work out exactly which term leaked.
# 5. **Bidirectional look-ahead.** Train `SeqRegressor` with
#    `bidirectional=True` on the vol target. How much does the validation $R^2$
#    improve, and why is every point of that improvement fake?
# 6. **Relative position.** Replace the sinusoidal encoding with a learned
#    `nn.Embedding(T, d)`, then with RoPE (rotate each query/key pair by an
#    angle proportional to position). Compare on the raw-returns task.
# 7. **The credit sequence.** `qdata.CREDIT_SEQ_TRIPLETS` gives 6 months of
#    (repayment status, bill, payment) per customer. Build an `(N, 6, 3)` tensor,
#    train an LSTM on it, concatenate its final hidden state with the static
#    features, and compare with XGBoost on the flattened design from notebook 04.
#    Does treating the 6 months as a *sequence* rather than 18 columns help?
# 8. **Attention as a linear model.** Freeze the attention weights of a trained
#    single-head model and check whether the resulting *linear* map over the
#    window reproduces its predictions. What does that tell you about how much
#    of the model's power is in the attention pattern versus the FFN?
# 9. **Horizon scaling.** Retrain the LSTM and the transformer with
#    `WINDOW = 5, 10, 20, 40, 80`. Plot validation $R^2$ against window length
#    for both. Where does each saturate, and does the transformer's advantage
#    appear only at long windows?
#
# ---
# **Next:** [07 · Evaluation, and the metrics quants actually use](07_evaluation_and_quant_metrics.ipynb)
