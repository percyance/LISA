"""Sequence decoders: a one-layer LSTM and a causal transformer with a 1 s context (Fig. 3b, Fig. 4, Supplementary Table 2;
Methods, "Neural decoding and performance evaluation").

LSTM. One LSTM layer of 512 units runs over the windows of a sequence (one feature vector per 20 ms step, in time order);
its output passes an exponential linear unit (ELU) and a linear read-out at every step, so each prediction can use every
earlier step of the same sequence.

Transformer. Each feature vector is projected linearly to 128 dimensions and sinusoidal position codes are added (position =
index of the step in the stretch the network is given); two pre-layer-normalization encoder blocks follow, each with
four-head self-attention restricted to the current and earlier steps and a 512-unit feed-forward layer with a Gaussian error
linear unit (GELU); then a layer normalization and a linear read-out at every step. Dropout (0.1) acts on the embedding, the
attention output and the two feed-forward outputs. Each prediction uses at most the last 1 s (:data:`CONTEXT_S`, 50 steps):
the first 50 steps of a sequence come from one causal pass over them, every later step from the 50 steps ending at it.

Training (both networks). Adam with learning rate 1e-3, halved by ``ReduceLROnPlateau(factor=0.5, patience=5)`` on the
validation loss (PyTorch defaults otherwise: the rate halves once six epochs in a row bring no loss below 0.9999 times the
best); loss = mean squared error over the real steps of a batch of 16 sequences padded at the end (the networks are causal,
so the padding never reaches a real step). LSTM batches are fitting trials, shuffled every epoch. Transformer batches are
1 s crops: every epoch, each fitting trial of ``L`` steps gives ``ceil(L / 50)`` crops at random starts (the whole trial
when ``L <= 50``) and the crops of all trials are shuffled. The validation loss is the squared error averaged over all
validation windows, each trial predicted on its own. Training stops after the first epoch that lies more than 20 epochs
after the lowest validation loss (or after 2000 epochs), and the weights of the lowest validation loss are kept.

Seeds. The initial weights are PyTorch's default initialization drawn on the CPU right after ``torch.manual_seed(init_seed)``,
the same for every fold and feature of a session. In fold ``k`` a NumPy generator seeded with ``100 * init_seed + k`` orders
the batches and places the crops, and for the transformer ``torch.manual_seed(100 * init_seed + k)`` seeds the dropout
masks. Results on a GPU are reproducible only up to the nondeterminism of its kernels.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lisa.decoding import cv

HIDDEN = 512
LEARNING_RATE = 1e-3
BATCH = 16
PLATEAU_PATIENCE = 5
PLATEAU_FACTOR = 0.5
PATIENCE = 20
MAX_EPOCHS = 2000
SMOKE_EPOCHS = 5
STEP_S = 0.02                                                           # step of the feature files (s)
D_MODEL, N_LAYERS, N_HEADS, D_FF, DROPOUT = 128, 2, 4, 512, 0.1
CONTEXT_S = 1.0
CONTEXT = int(round(CONTEXT_S / STEP_S))                                # 50 steps
PREDICT_ROWS = 1024                                                     # context windows predicted at a time
ARCHS = ("lstm", "transformer")


class LSTMDecoder(nn.Module):
    """One LSTM layer read out at every step through an ELU and a linear layer."""

    def __init__(self, n_in: int, n_out: int, hidden: int = HIDDEN):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=1, batch_first=True)
        self.readout = nn.Linear(hidden, n_out)

    def forward(self, x):                                               # (batch, steps, n_in) -> (batch, steps, n_out)
        h, _ = self.lstm(x)
        return self.readout(F.elu(h))


def positions(n_steps: int, d_model: int, device) -> torch.Tensor:
    """Sinusoidal position codes (n_steps, d_model): sine on even, cosine on odd dimensions."""
    pos = torch.arange(n_steps, device=device, dtype=torch.float32)[:, None]
    freq = torch.exp(torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(n_steps, d_model, device=device)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe


class CausalBlock(nn.Module):
    """Pre-layer-normalization encoder block with causal multi-head self-attention."""

    def __init__(self, d_model: int = D_MODEL, n_heads: int = N_HEADS, d_ff: int = D_FF, dropout: float = DROPOUT):
        super().__init__()
        self.n_heads = n_heads
        self.norm_attn, self.norm_ff = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        # construction order fixes the order of the initial weights: query-key-value, attention output, feed-forward in, out
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_out = nn.Linear(d_model, d_model)
        self.ff_in = nn.Linear(d_model, d_ff)
        self.ff_out = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, h):                                               # (batch, steps, d_model)
        b, n, d = h.shape
        q, k, v = self.qkv(self.norm_attn(h)).view(b, n, 3, self.n_heads, d // self.n_heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + self.drop(self.attn_out(a.transpose(1, 2).reshape(b, n, d)))
        return h + self.drop(self.ff_out(self.drop(F.gelu(self.ff_in(self.norm_ff(h))))))


class TransformerDecoder(nn.Module):
    """Linear embedding with sinusoidal positions, causal encoder blocks, layer normalization, linear read-out per step."""

    def __init__(self, n_in: int, n_out: int, d_model: int = D_MODEL, n_layers: int = N_LAYERS, n_heads: int = N_HEADS,
                 d_ff: int = D_FF, dropout: float = DROPOUT):
        super().__init__()
        assert d_model % n_heads == 0 and d_model % 2 == 0
        self.d_model = d_model
        self.embed = nn.Linear(n_in, d_model)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.readout = nn.Linear(d_model, n_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                                               # (batch, steps, n_in) -> (batch, steps, n_out)
        h = self.drop(self.embed(x) + positions(x.shape[1], self.d_model, x.device))
        for block in self.blocks:
            h = block(h)
        return self.readout(self.norm(h))


def build(arch: str, n_in: int, n_out: int) -> nn.Module:
    if arch == "lstm":
        return LSTMDecoder(n_in, n_out)
    if arch == "transformer":
        return TransformerDecoder(n_in, n_out)
    raise ValueError(f"unknown network {arch!r}; expected one of {ARCHS}")


def predict_sequence(net: nn.Module, x: torch.Tensor, arch: str) -> torch.Tensor:
    """Predictions (steps, n_out) for one sequence (steps, n_in); the transformer sees at most :data:`CONTEXT` steps."""
    if arch == "lstm" or len(x) <= CONTEXT:
        return net(x[None])[0]
    out = [net(x[None, :CONTEXT])[0]]                                   # the first CONTEXT steps: one causal pass
    windows = x.unfold(0, CONTEXT, 1)[1:].permute(0, 2, 1)              # the CONTEXT steps ending at CONTEXT .. L - 1
    for i in range(0, len(windows), PREDICT_ROWS):
        out.append(net(windows[i:i + PREDICT_ROWS])[:, -1])
    return torch.cat(out)


def _crops(fit: list, rng: np.random.Generator) -> list:
    """One epoch of 1 s training crops: ceil(L / CONTEXT) random crops per sequence, then all crops shuffled."""
    crops = []
    for j in rng.permutation(len(fit)):
        x, y = fit[j]
        for _ in range(-(-len(x) // CONTEXT)):
            a = int(rng.integers(0, len(x) - CONTEXT + 1)) if len(x) > CONTEXT else 0
            crops.append((x[a:a + CONTEXT], y[a:a + CONTEXT]))
    return [crops[j] for j in rng.permutation(len(crops))]


def fit_fold(task: dict) -> dict:
    """Train one network on the fitting sequences of one fold, stop on the validation sequences, predict the test ones.

    ``task`` holds ``arch``, ``fold``, ``init_seed``, ``device``, ``max_epochs``, ``patience``, ``label`` and the float32
    sequences ``fit_x``, ``fit_y``, ``val_x``, ``val_y``, ``test_x`` (lists of (steps, n) arrays). Runs in worker processes too.
    """
    torch.backends.cudnn.benchmark = False
    dev = torch.device(task["device"])
    arch, k, seed = task["arch"], task["fold"], task["init_seed"]
    t0 = time.time()
    torch.manual_seed(seed)                                             # default initialization, drawn on the CPU
    net = build(arch, task["fit_x"][0].shape[1], task["fit_y"][0].shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    if arch == "transformer":
        torch.manual_seed(100 * seed + k)                               # dropout masks
    rng = np.random.default_rng(100 * seed + k)                         # batch order and crop placement
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=PLATEAU_FACTOR, patience=PLATEAU_PATIENCE)
    tensor = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    fit = [(tensor(x), tensor(y)) for x, y in zip(task["fit_x"], task["fit_y"])]
    val = [(tensor(x), tensor(y)) for x, y in zip(task["val_x"], task["val_y"])]
    test = [tensor(x) for x in task["test_x"]]
    mse = nn.MSELoss()
    pad = nn.utils.rnn.pad_sequence

    def val_loss():
        net.eval()
        with torch.no_grad():
            total = sum(float(mse(predict_sequence(net, x, arch), y)) * len(x) for x, y in val)
            return total / sum(len(x) for x, _ in val)

    def step(batch):
        xb, yb = pad([x for x, _ in batch], batch_first=True), pad([y for _, y in batch], batch_first=True)
        mask = pad([torch.ones(len(x), 1, device=dev) for x, _ in batch], batch_first=True)
        pred = net(xb)
        opt.zero_grad()
        loss = (((pred - yb) ** 2) * mask).sum() / (mask.sum() * yb.shape[-1])
        loss.backward()
        opt.step()
        return loss.item()

    best, best_ep, best_state, ep = np.inf, -1, None, 0
    while ep < task["max_epochs"]:
        net.train()
        train_loss = 0.0
        if arch == "transformer":
            crops = _crops(fit, rng)
            for i in range(0, len(crops), BATCH):
                batch = crops[i:i + BATCH]
                train_loss += step(batch) * len(batch) / len(crops)
        else:
            order = rng.permutation(len(fit))
            for i in range(0, len(fit), BATCH):
                batch = [fit[j] for j in order[i:i + BATCH]]
                train_loss += step(batch) * len(batch) / len(fit)
        v = val_loss()
        lr_now = opt.param_groups[0]["lr"]
        sched.step(v)
        print(f"    [{task['label']} fold {k}] epoch {ep} train {train_loss:.5f} val {v:.5f} lr {lr_now:g} "
              f"best@{best_ep if v >= best else ep} {time.time() - t0:.0f} s", flush=True)
        if v < best:
            best, best_ep = v, ep
            best_state = {name: t.detach().clone() for name, t in net.state_dict().items()}
        if ep - best_ep > task["patience"]:
            break
        ep += 1
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = [predict_sequence(net, x, arch).cpu().numpy() for x in test]
    # epochs_run counts as the paper's runs did: the epochs trained, plus one when the epoch cap was reached
    return {"fold": k, "pred": pred, "best_epoch": int(best_ep), "epochs_run": int(ep + 1), "best_val_loss": float(best),
            "seconds": round(time.time() - t0, 1)}


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def decode(x: np.ndarray, y: np.ndarray, split: cv.Split, arch: str, tukey_k: float = 0.0, target_zscore: bool = False,
           init_seed: int = cv.SEED, workers: int = 1, device=None, max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE,
           smoke: bool = False, label: str = "", log=print) -> tuple:
    """Test predictions of every fold (NaN outside the test windows, in the target's units) and the per-fold record.

    ``workers`` > 1 trains that many folds at the same time in separate processes (on the same device).
    """
    if arch not in ARCHS:
        raise ValueError(f"unknown network {arch!r}; expected one of {ARCHS}")
    dev = str(device or default_device())
    max_epochs = SMOKE_EPOCHS if smoke else max_epochs
    folds = [0] if smoke else list(range(split.n_folds))
    x = x - x[split.usable].mean(0)                                     # every channel's mean over the session
    used = split.used
    tasks, target_scale, held = [], {}, {}
    for k in folds:
        fit_rows = split.rows(split.fit[k])
        xk = cv.tukey_clip(x, fit_rows, tukey_k)
        xk, held[k] = cv.standardize_network(xk, fit_rows, used)
        if target_zscore:
            mu, sd = y[fit_rows].mean(0), np.maximum(y[fit_rows].std(0), cv.SD_FLOOR)
        else:
            mu, sd = None, None
        target_scale[k] = (mu, sd)
        seqs = lambda idx: [xk[split.windows[i]].astype(np.float32) for i in idx]
        tgts = lambda idx: [(y[split.windows[i]] if mu is None else (y[split.windows[i]] - mu) / sd).astype(np.float32)
                            for i in idx]
        tasks.append({"arch": arch, "fold": k, "init_seed": int(init_seed), "device": dev, "max_epochs": int(max_epochs),
                      "patience": int(patience), "label": label or arch, "fit_x": seqs(split.fit[k]), "fit_y": tgts(split.fit[k]),
                      "val_x": seqs(split.val[k]), "val_y": tgts(split.val[k]), "test_x": seqs(split.test(k))})
    if workers > 1 and len(tasks) > 1:
        import torch.multiprocessing as mp
        with mp.get_context("spawn").Pool(min(workers, len(tasks))) as pool:
            out = pool.map(fit_fold, tasks, chunksize=1)
    else:
        out = [fit_fold(t) for t in tasks]
    p = np.full_like(y, np.nan)
    record = []
    for o in out:
        k = o["fold"]
        mu, sd = target_scale[k]
        for i, pi in zip(split.test(k), o["pred"]):
            p[split.windows[i]] = pi if mu is None else pi * sd + mu
        record.append({"fold": k, "n_fit_sequences": int(len(split.fit[k])), "n_val_sequences": int(len(split.val[k])),
                       "n_test_sequences": int(len(split.test(k))), "best_epoch": o["best_epoch"],
                       "epochs_run": o["epochs_run"], "best_val_loss": o["best_val_loss"], "seconds": o["seconds"],
                       "channels_held_constant": [int(c) for c in held[k]]})
        if mu is not None:
            record[-1].update({"target_mean": [float(v) for v in mu], "target_sd": [float(v) for v in sd]})
        log(f"  [{arch} fold {k}] best epoch {o['best_epoch']} of {o['epochs_run']}, val loss {o['best_val_loss']:.5f}, "
            f"{o['seconds']:.0f} s")
    return p, record


def hyperparameters(arch: str, init_seed: int, smoke: bool = False, device=None) -> dict:
    h = {"optimizer": "Adam", "learning_rate": LEARNING_RATE, "weight_decay": 0.0,
         "lr_schedule": f"ReduceLROnPlateau(factor={PLATEAU_FACTOR}, patience={PLATEAU_PATIENCE}) on the validation loss",
         "batch_sequences": BATCH, "loss": "mean squared error over the real steps", "patience": PATIENCE,
         "max_epochs": SMOKE_EPOCHS if smoke else MAX_EPOCHS, "init_seed": int(init_seed),
         "device": str(device or default_device())}
    if arch == "lstm":
        h.update({"architecture": "LSTM(1 layer, 512) -> ELU -> Linear at every step", "hidden": HIDDEN, "dropout": 0.0})
    else:
        h.update({"architecture": "Linear embedding + sinusoidal positions -> pre-LN causal encoder blocks -> LayerNorm -> "
                                  "Linear at every step", "d_model": D_MODEL, "layers": N_LAYERS, "heads": N_HEADS,
                  "feed_forward": D_FF, "activation": "GELU", "dropout": DROPOUT, "context_s": CONTEXT_S,
                  "context_steps": CONTEXT, "training_crops": "ceil(L / context) random crops of every fitting sequence "
                                                              "per epoch"})
    return h
