"""Digital signal processing on CUDA: the GPU backend.

The same functions as :mod:`lisa.dsp`, on float32 torch tensors ``(T, C)`` held on the GPU, returning the same numbers:
the IIR recursion runs as Triton kernels with the arithmetic of the CPU backend (:mod:`lisa._iir_triton`), the
across-channel median is an exact order statistic, and the float32 reductions (:func:`mean_rows`, :func:`sum_cols`,
:func:`mean_cols`) are PyTorch's own, whose summation order the CPU backend reproduces for the reference GPU. Filter
states are float64, inputs and outputs float32.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import signal

from lisa import _iir_triton
from lisa.dsp import BLOCK, normalize_sos, sos_from_ba, state_map

__all__ = [
    "BLOCK", "available", "to_gpu", "to_array", "to_numpy", "constant", "abs", "neg_part", "sqrt_nonneg", "concat",
    "take_rows", "normalize_sos", "sos_from_ba", "state_map", "steady_state", "zero_state",
    "sosfilt", "sosfiltfilt", "filtfilt_ba", "median_rows", "sum_rows", "mean_rows", "sum_cols", "mean_cols",
]

DEVICE = "cuda"


def available() -> bool:
    """True if a CUDA device is usable."""
    return torch.cuda.is_available()


def to_gpu(x, device: str | torch.device | None = None) -> torch.Tensor:
    """A numpy array ``(T, C)`` (or 1-D) as a C-contiguous float32 tensor on the GPU (``device``, default
    :data:`DEVICE`)."""
    device = DEVICE if device is None else device
    if isinstance(x, torch.Tensor):
        t = x.to(device=device, dtype=torch.float32)
    else:
        t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)
    t = t.contiguous()
    return t[:, None] if t.dim() == 1 else t


to_array = to_gpu


def to_numpy(x) -> np.ndarray:
    """A tensor as a numpy array on the host."""
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def constant(values, dtype=np.float32, device: str | torch.device | None = None) -> torch.Tensor:
    """A small tensor of constants (thresholds, channel means) on the GPU."""
    return torch.as_tensor(np.asarray(values, dtype=dtype), device=DEVICE if device is None else device)


def abs(x):  # noqa: A001 - mirrors numpy / torch
    """Full-wave rectifier ``|x|``."""
    return x.abs()


def neg_part(x):
    """Negative half-wave rectifier ``max(-x, 0)``."""
    return (-x).clamp(min=0)


def sqrt_nonneg(x):
    """``sqrt(max(x, 0))``."""
    return x.clamp(min=0).sqrt()


def concat(xs):
    """Concatenation along the first axis."""
    return torch.cat(list(xs), 0)


def take_rows(x, rows) -> np.ndarray:
    """Rows ``rows`` (numpy indices) of ``x``, copied to the host."""
    idx = torch.as_tensor(np.asarray(rows, dtype=np.int64), device=x.device)
    return x.index_select(0, idx).cpu().numpy()


def steady_state(sos, level) -> torch.Tensor:
    """Filter state ``(n_sections, 2, C)`` of a constant input equal to ``level`` (a tensor of ``C`` values)."""
    zi = torch.as_tensor(signal.sosfilt_zi(normalize_sos(sos)), dtype=torch.float64, device=level.device)
    return zi[:, :, None] * level.reshape(-1).to(torch.float64)[None, None, :]


def zero_state(n_sections: int, n_channels: int, device: str | torch.device | None = None) -> torch.Tensor:
    """A filter at rest, ``(n_sections, 2, C)``."""
    return torch.zeros((n_sections, 2, n_channels), dtype=torch.float64, device=DEVICE if device is None else device)


def sosfilt(x, sos, zi=None, block: int = BLOCK):
    """Causal IIR filter along axis 0 (:func:`lisa.dsp.sosfilt` on the GPU)."""
    x = to_gpu(x, x.device if isinstance(x, torch.Tensor) else None)
    sos = normalize_sos(sos)
    s, C = len(sos), x.shape[1]
    if zi is None:
        z0 = torch.zeros((2 * s, C), dtype=torch.float64, device=x.device)
    else:
        z0 = torch.as_tensor(zi, dtype=torch.float64, device=x.device).reshape(s, 2, -1)
        z0 = z0.expand(s, 2, C).reshape(2 * s, C)
    y, zf = _iir_triton.scan(x, sos, z0, block)
    return y if zi is None else (y, zf.reshape(s, 2, C))


def _odd_ext(x: torch.Tensor, n: int) -> torch.Tensor:
    left = 2 * x[:1] - torch.flip(x[1:n + 1], dims=[0])
    right = 2 * x[-1:] - torch.flip(x[-n - 1:-1], dims=[0])
    return torch.cat([left, x, right], 0).contiguous()


def _filtfilt(x: torch.Tensor, sos: np.ndarray, padlen: int, block: int) -> torch.Tensor:
    sos = normalize_sos(sos)
    T = x.shape[0]
    if T <= padlen:
        raise ValueError(f"the input ({T} rows) must be longer than padlen ({padlen}), as in scipy")
    ext = _odd_ext(x, padlen) if padlen > 0 else x.contiguous()
    zi = torch.as_tensor(signal.sosfilt_zi(sos).reshape(-1, 1), dtype=torch.float64, device=x.device)
    y, _ = _iir_triton.scan(ext, sos, zi * ext[:1].double(), block)
    yr = torch.flip(y, dims=[0]).contiguous()
    y2, _ = _iir_triton.scan(yr, sos, zi * yr[:1].double(), block)
    return torch.flip(y2, dims=[0])[padlen:padlen + T].contiguous()


def sosfiltfilt(x, sos, block: int = BLOCK) -> torch.Tensor:
    """Zero-phase filter (:func:`lisa.dsp.sosfiltfilt` on the GPU)."""
    sos = np.asarray(sos, dtype=np.float64).reshape(-1, 6)
    ntaps = 2 * len(sos) + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    return _filtfilt(to_gpu(x, x.device if isinstance(x, torch.Tensor) else None), sos, 3 * ntaps, block)


def filtfilt_ba(x, b, a, block: int = BLOCK) -> torch.Tensor:
    """Zero-phase filter of a transfer function (:func:`lisa.dsp.filtfilt_ba` on the GPU)."""
    b, a = np.atleast_1d(b), np.atleast_1d(a)
    x = to_gpu(x, x.device if isinstance(x, torch.Tensor) else None)
    return _filtfilt(x, sos_from_ba(b, a), 3 * max(len(a), len(b)), block)


def median_rows(x: torch.Tensor) -> torch.Tensor:
    """Median across channels at every sample (float32; the mean of the two middle values for an even count)."""
    T, C = x.shape
    if C <= 128 and x.is_cuda:
        return _iir_triton.median_rows(x)
    lo, hi = (C - 1) // 2, C // 2
    a = x.kthvalue(lo + 1, dim=1).values
    return a if lo == hi else (a + x.kthvalue(hi + 1, dim=1).values) * 0.5


def sum_rows(x: torch.Tensor) -> torch.Tensor:
    """Sum across channels at every sample (PyTorch's float32 reduction)."""
    return x.sum(dim=1)


def mean_rows(x: torch.Tensor) -> torch.Tensor:
    """Mean across channels at every sample (PyTorch's float32 reduction): the common average reference."""
    return x.mean(dim=1)


def sum_cols(x: torch.Tensor) -> torch.Tensor:
    """Sum over samples of every channel (PyTorch's reduction, in the tensor's precision)."""
    return x.sum(dim=0)


def mean_cols(x: torch.Tensor) -> torch.Tensor:
    """Mean over samples of every channel (PyTorch's reduction, in the tensor's precision)."""
    return x.mean(dim=0)
