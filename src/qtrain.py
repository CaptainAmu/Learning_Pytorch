"""Reusable PyTorch training loop, developed step by step in notebook 05.

Kept deliberately small and readable -- you should be able to write this from
memory in an interview. Notebooks 05 and 06 both import it so the MLP, the
LSTM and the transformer are trained by *identical* code and the comparison
between them is fair.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def iterate_minibatches(n, batch_size, shuffle=True, generator=None):
    """Index batches. For tensors already resident on the GPU this is several
    times faster than a DataLoader, which pays Python overhead per batch."""
    idx = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for i in range(0, n, batch_size):
        yield idx[i:i + batch_size]


def make_optimizer(model, name="adamw", lr=1e-3, weight_decay=0.0, momentum=0.9):
    name = name.lower()
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                               weight_decay=weight_decay)
    if name == "nesterov":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                               nesterov=True, weight_decay=weight_decay)
    if name == "rmsprop":
        return torch.optim.RMSprop(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(name)


def train(model, Xtr, ytr, Xva=None, yva=None, *, loss_fn=None, epochs=60,
          batch_size=256, lr=1e-3, weight_decay=1e-4, optimizer="adamw",
          scheduler=None, warmup_frac=0.0, patience=None, grad_clip=None,
          metric_fn=None, metric_mode="min", device=None, seed=0, verbose=0):
    """Train `model`, returning (best_model, history_dict).

    Restores the parameters from the epoch with the best validation loss (or
    the best `metric_fn` if one is given) -- i.e. early stopping is always on.
    """
    device = device or get_device()
    torch.manual_seed(seed)
    model = model.to(device)
    Xtr, ytr = Xtr.to(device), ytr.to(device)
    if Xva is not None:
        Xva, yva = Xva.to(device), yva.to(device)
    loss_fn = loss_fn or torch.nn.MSELoss()

    opt = make_optimizer(model, optimizer, lr, weight_decay)
    n = len(Xtr)
    steps_per_epoch = max(1, math.ceil(n / batch_size))
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(warmup_frac * total_steps)

    sched = None
    if scheduler == "cosine":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (
            (s + 1) / max(1, warmup_steps) if s < warmup_steps
            else 0.5 * (1 + math.cos(math.pi * (s - warmup_steps)
                                     / max(1, total_steps - warmup_steps)))))
    elif scheduler == "step":
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, epochs // 3),
                                                gamma=0.1)
    elif scheduler == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)

    gen = torch.Generator().manual_seed(seed)
    hist = {"epoch": [], "train_loss": [], "valid_loss": [], "lr": [],
            "grad_norm": [], "metric": []}
    best = {"score": float("inf"), "epoch": -1, "state": copy.deepcopy(model.state_dict())}
    t0 = time.time()

    for ep in range(epochs):
        model.train()                       # dropout ON, batchnorm updating
        tot, gn_sum, nb = 0.0, 0.0, 0
        for bi in iterate_minibatches(n, batch_size, True, gen):
            opt.zero_grad(set_to_none=True)          # set_to_none is the fast path
            out = model(Xtr[bi])
            loss = loss_fn(out, ytr[bi])
            loss.backward()
            if grad_clip:
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            else:
                gn = torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters()
                                    if p.grad is not None))
            opt.step()
            if sched is not None and scheduler in ("cosine",):
                sched.step()
            tot += float(loss) * len(bi); gn_sum += float(gn); nb += 1
        train_loss = tot / n

        val_loss, metric = float("nan"), float("nan")
        if Xva is not None:
            model.eval()                    # dropout OFF, batchnorm frozen
            with torch.no_grad():           # no graph -> no memory leak
                pv = model(Xva)
                val_loss = float(loss_fn(pv, yva))
                if metric_fn is not None:
                    metric = float(metric_fn(yva.detach().cpu().numpy(),
                                             pv.detach().cpu().numpy()))
        if sched is not None and scheduler == "step":
            sched.step()
        if sched is not None and scheduler == "plateau":
            sched.step(val_loss)

        hist["epoch"].append(ep); hist["train_loss"].append(train_loss)
        hist["valid_loss"].append(val_loss); hist["metric"].append(metric)
        hist["lr"].append(opt.param_groups[0]["lr"]); hist["grad_norm"].append(gn_sum / nb)

        score = val_loss if metric_fn is None or np.isnan(metric) else (
            metric if metric_mode == "min" else -metric)
        if Xva is None:
            score = train_loss
        if score < best["score"]:
            best = {"score": score, "epoch": ep,
                    "state": copy.deepcopy(model.state_dict())}
        if patience is not None and ep - best["epoch"] >= patience:
            break
        if verbose and (ep % verbose == 0 or ep == epochs - 1):
            print(f"  epoch {ep:3d}  train {train_loss:.6f}  valid {val_loss:.6f}"
                  + (f"  metric {metric:.6f}" if not np.isnan(metric) else ""))

    model.load_state_dict(best["state"])
    hist["best_epoch"] = best["epoch"]
    hist["best_score"] = best["score"]
    hist["seconds"] = time.time() - t0
    hist["n_epochs_run"] = len(hist["epoch"])
    return model, hist


@torch.no_grad()
def predict(model, X, batch_size=8192, device=None):
    device = device or get_device()
    model = model.to(device).eval()
    out = []
    for i in range(0, len(X), batch_size):
        out.append(model(X[i:i + batch_size].to(device)).detach().cpu())
    return torch.cat(out).numpy()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
