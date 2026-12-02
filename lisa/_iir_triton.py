"""Triton kernels of the GPU backend: the block-parallel IIR recursion and the across-channel median.

The recursion is the one of :func:`lisa.dsp.scan` (see :mod:`lisa.dsp`), parallel over blocks of rows and groups of
channels:

``pass1``  every block from rest; its final state is stored (rows past the end leave the state unchanged).
``carry``  sequential over blocks: the starting state of block ``k`` is the state map over one block applied to the
           starting state of block ``k - 1`` (summed left to right), plus the final state of block ``k - 1``; block 0
           starts from the given state.
``pass3``  every block again from its starting state; the outputs are stored in float32.

All arithmetic is float64 with fused multiply-adds disabled, in scipy's operation order, so that the kernels and the
numpy implementation of the CPU backend give identical results. The kernels are generated for the number of sections
of the cascade (one transposed direct form II step per section and sample, unrolled).
"""
from __future__ import annotations

import linecache

import numpy as np
import torch
import triton
import triton.language as tl

from lisa import dsp

BLOCK_COLS = 32           # channels per program
NUM_WARPS = 1
MAX_SECTIONS = 8
MEDIAN_ROWS = 64          # rows per program of the median kernel
MEDIAN_WARPS = 8
_LAUNCH = {"num_warps": NUM_WARPS, "enable_fp_fusion": False}


def _source(n: int) -> str:
    """Source of the three kernels for a cascade of ``n`` sections."""
    m = 2 * n
    i4, i8 = " " * 4, " " * 8
    coef = "\n".join(f"{i4}{nm}_{i} = tl.load(coef_ptr + {5 * i + j})"
                     for i in range(n) for j, nm in enumerate(("b0", "b1", "b2", "a1", "a2")))
    zeros = "\n".join(f"{i4}z{j} = tl.zeros([BLOCK_C], tl.float64)" for j in range(m))
    step_masked = "\n".join(
        f"{i8}xn = b0_{i} * v + z{2 * i}\n"
        f"{i8}na = (b1_{i} * v - a1_{i} * xn) + z{2 * i + 1}\n"
        f"{i8}nb = b2_{i} * v - a2_{i} * xn\n"
        f"{i8}z{2 * i} = tl.where(valid, na, z{2 * i})\n"
        f"{i8}z{2 * i + 1} = tl.where(valid, nb, z{2 * i + 1})\n"
        f"{i8}v = xn" for i in range(n))
    step = "\n".join(
        f"{i8}xn = b0_{i} * v + z{2 * i}\n"
        f"{i8}z{2 * i} = (b1_{i} * v - a1_{i} * xn) + z{2 * i + 1}\n"
        f"{i8}z{2 * i + 1} = b2_{i} * v - a2_{i} * xn\n"
        f"{i8}v = xn" for i in range(n))
    store_local = "\n".join(f"{i4}tl.store(base + {j} * C + cols, z{j}, mask=cm)" for j in range(m))
    load_start = "\n".join(f"{i4}z{j} = tl.load(base + {j} * C + cols, mask=cm, other=0.0)" for j in range(m))
    load_init = "\n".join(f"{i4}s{j} = tl.load(init_ptr + {j} * C + cols, mask=cm, other=0.0)" for j in range(m))
    store_init = "\n".join(f"{i4}tl.store(start_ptr + {j} * C + cols, s{j}, mask=cm)" for j in range(m))
    combine = "\n".join(
        f"{i8}u{i} = " + " + ".join(f"tl.load(map_ptr + {i * m + j}) * s{j}" for j in range(m))
        + f" + tl.load(src + {i} * C + cols, mask=cm, other=0.0)" for i in range(m))
    assign = "\n".join(f"{i8}s{j} = u{j}" for j in range(m))
    store_start = "\n".join(f"{i8}tl.store(dst + {j} * C + cols, s{j}, mask=cm)" for j in range(m))
    return f'''import triton
import triton.language as tl


@triton.jit
def pass1(x_ptr, local_ptr, coef_ptr, T, C, L, BLOCK_C: tl.constexpr):
    k = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    cm = cols < C
{coef}
{zeros}
    r0 = k * L
    for t in range(0, L):
        row = r0 + t
        valid = cm & (row < T)
        v = tl.load(x_ptr + row * C + cols, mask=valid, other=0.0).to(tl.float64)
{step_masked}
    base = local_ptr + k * {m} * C
{store_local}


@triton.jit
def carry(local_ptr, start_ptr, map_ptr, init_ptr, K, C, BLOCK_C: tl.constexpr):
    cols = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    cm = cols < C
{load_init}
{store_init}
    src = local_ptr
    dst = start_ptr
    for k in range(1, K):
        dst += {m} * C
{combine}
{assign}
{store_start}
        src += {m} * C


@triton.jit
def pass3(x_ptr, y_ptr, start_ptr, coef_ptr, T, C, L, BLOCK_C: tl.constexpr):
    k = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    cm = cols < C
{coef}
    base = start_ptr + k * {m} * C
{load_start}
    r0 = k * L
    for t in range(0, L):
        row = r0 + t
        valid = cm & (row < T)
        v = tl.load(x_ptr + row * C + cols, mask=valid, other=0.0).to(tl.float64)
{step}
        tl.store(y_ptr + row * C + cols, v.to(tl.float32), mask=valid)
'''


_KERNELS: dict = {}


def _kernels(n: int) -> dict:
    """The compiled-on-demand kernels for ``n`` sections (their source is registered with ``linecache`` so that
    Triton can read it)."""
    if n not in _KERNELS:
        if not 1 <= n <= MAX_SECTIONS:
            raise ValueError(f"{n} sections: the scan supports 1 to {MAX_SECTIONS}")
        src = _source(n)
        name = f"<lisa iir scan, {n} section(s)>"
        linecache.cache[name] = (len(src), None, src.splitlines(True), name)
        ns = {"__name__": f"lisa._iir_scan_{n}"}
        exec(compile(src, name, "exec"), ns)
        _KERNELS[n] = {k: ns[k] for k in ("pass1", "carry", "pass3")}
    return _KERNELS[n]


def scan(x: torch.Tensor, sos: np.ndarray, z0: torch.Tensor, block: int = dsp.BLOCK):
    """The recursion of :func:`lisa.dsp.scan` on a float32 tensor ``x`` ``(T, C)``, normalized ``sos`` and the float64
    starting state ``z0`` ``(2 n_sections, C)``. Returns ``(y, zf)``: float32 output and float64 final state."""
    assert x.dtype == torch.float32 and x.dim() == 2
    x = x.contiguous()
    T, C = x.shape
    n = len(sos)
    m = 2 * n
    dev = x.device
    z0 = z0.to(device=dev, dtype=torch.float64).contiguous()
    if T == 0:
        return torch.empty((0, C), dtype=torch.float32, device=dev), z0.clone()
    k = _kernels(n)
    K = -(-T // block)
    groups = -(-C // BLOCK_COLS)
    coef = torch.as_tensor(np.ascontiguousarray(sos[:, [0, 1, 2, 4, 5]]).ravel(), dtype=torch.float64, device=dev)
    phi = torch.as_tensor(dsp.state_map(sos, block).ravel(), dtype=torch.float64, device=dev)
    local = torch.empty((K, m, C), dtype=torch.float64, device=dev)
    starts = torch.empty_like(local)
    y = torch.empty((T, C), dtype=torch.float32, device=dev)
    k["pass1"][(K, groups)](x, local, coef, T, C, block, BLOCK_C=BLOCK_COLS, **_LAUNCH)
    k["carry"][(groups,)](local, starts, phi, z0, K, C, BLOCK_C=BLOCK_COLS, **_LAUNCH)
    k["pass3"][(K, groups)](x, y, starts, coef, T, C, block, BLOCK_C=BLOCK_COLS, **_LAUNCH)
    r = T - (K - 1) * block
    phi_r = dsp.state_map(sos, r)
    last = starts[K - 1]
    zf = torch.empty((m, C), dtype=torch.float64, device=dev)
    for i in range(m):                                   # map over the last rows, summed left to right
        acc = last[0] * float(phi_r[i, 0])
        for j in range(1, m):
            acc = acc + last[j] * float(phi_r[i, j])
        zf[i] = acc + local[K - 1, i]
    return y, zf


@triton.jit
def _median_tile(x_ptr, out_ptr, T, C: tl.constexpr, CP: tl.constexpr, LO: tl.constexpr, HI: tl.constexpr,
                 BT: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT).to(tl.int64)
    cols = tl.arange(0, CP)
    mask = (rows[:, None] < T) & (cols[None, :] < C)
    v = tl.load(x_ptr + rows[:, None] * C + cols[None, :], mask=mask, other=float("inf"))
    s = tl.sort(v, dim=1)
    a = tl.max(tl.where(cols[None, :] == LO, s, float("-inf")), axis=1)
    b = tl.max(tl.where(cols[None, :] == HI, s, float("-inf")), axis=1)
    tl.store(out_ptr + rows, (a + b) * 0.5, mask=rows < T)


def median_rows(x: torch.Tensor) -> torch.Tensor:
    """Median across the channels of a float32 tensor ``(T, C)`` with at most 128 channels: a sort of every row
    (padded with +inf), the mean of the two middle values."""
    x = x.contiguous()
    T, C = x.shape
    assert C <= 128 and x.dtype == torch.float32
    out = torch.empty(T, dtype=torch.float32, device=x.device)
    if T:
        _median_tile[(-(-T // MEDIAN_ROWS),)](x, out, T, C=C, CP=128, LO=(C - 1) // 2, HI=C // 2, BT=MEDIAN_ROWS,
                                               num_warps=MEDIAN_WARPS, enable_fp_fusion=False)
    return out
