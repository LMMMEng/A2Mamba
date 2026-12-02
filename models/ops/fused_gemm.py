"""1x1 convolution (= one batched GEMM) in Triton, with bias.

The backbone's 1x1 convs (`qkv`, `gate`, `proj`, `fc1`, `fc2`, `state_fusion`)
cost ~60 us of *host* time each through cuDNN's dispatch (measured: 177 calls =
10.8 ms per forward on a2mamba_l), which dominates the eager path at small batch.
This kernel does the same arithmetic as one launch:

    Y[b] = W @ X[b] + bias        X (B, K, HW),  W (N, K),  Y (B, N, HW)

`fp16` inputs (AMP) accumulate in fp32, like cuDNN.
"""
import os
import weakref

import torch
import triton
import triton.language as tl

from .fused_launcher import aligned, plan_for

_CAST = {}


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


@triton.jit
def _gemm_1x1(X, W, B, Y, K: tl.constexpr, N: tl.constexpr, HW: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, HAS_B: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mm = rm < HW
    nm = rn < N
    xptr = X + b * K * HW
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        km = rk < K
        x = tl.load(xptr + rk[None, :] * HW + rm[:, None], mask=km[None, :] & mm[:, None], other=0.0)
        w = tl.load(W + rn[:, None] * K + rk[None, :], mask=nm[:, None] & km[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w), allow_tf32=_GEMM_TF32)
    if HAS_B:
        acc += tl.load(B + rn, mask=nm, other=0.0)[None, :]
    tl.store(Y + b * N * HW + rn[None, :] * HW + rm[:, None], acc,
             mask=nm[None, :] & mm[:, None])


_GEMM_BM = int(os.environ.get('A2M_GEMM_BM', '0'))    # 0 = choose per shape
_GEMM_BN = int(os.environ.get('A2M_GEMM_BN', '0'))
_GEMM_BK = int(os.environ.get('A2M_GEMM_BK', '0'))
_GEMM_WARPS = int(os.environ.get('A2M_GEMM_WARPS', '4'))
# fp32 inputs go through tf32 tensor cores by default (the precision class cuDNN
# uses for the reference's own convolutions).  A2M_GEMM_TF32=0 gives strict fp32
# (ieee) at roughly a third of the throughput.
_GEMM_TF32 = os.environ.get('A2M_GEMM_TF32', '1') == '1'


def _cfg(N, HW, K):
    # tl.dot needs every tile dimension >= 16; the masks take care of the padding.
    # bn up to 256 measured best on the large-batch/large-channel shapes (a2mamba_l
    # at batch 32: 21 ms -> 17 ms of GEMM device time); smaller N keeps its own tile.
    # bm stays at 64 even for tiny maps: a [32, 256] dot (e.g. a 5x5 stage) makes
    # triton 2.3.1 abort in ConvertLayoutOpToLLVM with "unsupported layout conversion".
    bm = _GEMM_BM or 64
    bn = _GEMM_BN or max(16, min(256, _next_pow2(N)))
    bk = _GEMM_BK or max(16, 32 if K >= 32 else _next_pow2(K))
    return bm, bn, bk


def _weight(conv_w, dt):
    """(N, K) view of the weight in the compute dtype.

    Cached per (storage identity, version, dtype) and held through a weak reference
    to the source tensor: a plain `data_ptr` key would leak every model ever run
    (the entry keeps the weight alive) and could hand a new model the previous
    model's cast when the allocator reuses the address.
    """
    key = (conv_w.data_ptr(), -1 if conv_w.is_inference() else conv_w._version, dt)
    ent = _CAST.get(key)
    if ent is not None:
        src, c = ent
        if src() is conv_w:
            return c
        _CAST.pop(key, None)
    c = conv_w.reshape(conv_w.shape[0], -1)
    if c.dtype != dt:
        c = c.to(dt).contiguous()
    if len(_CAST) > 512:                   # ad-hoc eviction bound
        _CAST.clear()
    _CAST[key] = (weakref.ref(conv_w), c)
    return c


def fused_conv1x1(x, weight, bias=None):
    """1x1 conv (stride 1) over NCHW `x` as one batched GEMM.

    No autograd: call it from an inference path.  (`_weight` caches a cast copy per
    weight version, so an in-place `param.data` edit that does not bump the version
    counter would go unnoticed.)
    """
    assert not torch.is_grad_enabled(), 'fused_conv1x1 is inference-only'
    B, K, H, Wd = x.shape
    N = weight.shape[0]
    HW = H * Wd
    if not x.is_contiguous():
        x = x.contiguous()
    x = aligned(x)
    xv = x.view(B, K, HW)
    dt = xv.dtype
    w = _weight(weight, dt)
    b = bias if bias is not None else xv
    y = torch.empty((B, N, HW), dtype=dt, device=x.device)
    bm, bn, bk = _cfg(N, HW, K)
    args = (xv, w, b, y)
    plan_for(_gemm_1x1, (triton.cdiv(HW, bm), triton.cdiv(N, bn), B), args,
           num_warps=_GEMM_WARPS, K=K, N=N, HW=HW, BM=bm, BN=bn, BK=bk,
           HAS_B=bias is not None)(args)
    return y.view(B, N, H, Wd)


# ---------------------------------------------------------------------------
# one GEMM, several channel-split outputs (merged weights):
#   y = W_cat @ x  with  W_cat = [W1; W2; W3],  each Wi written to its own
#   contiguous buffer.  Used for  gate+qkv  (2 splits) and for
#   dt+Bs+Cs  of the A2SSM input projection (3 splits).
# ---------------------------------------------------------------------------
@triton.jit
def _gemm_1x1_split3(X, W, B, Y1, Y2, Y3, K: tl.constexpr, N: tl.constexpr,
                     N1: tl.constexpr, N2: tl.constexpr, HW: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     HAS_B: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mm = rm < HW
    nm = rn < N
    xptr = X + b * K * HW
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        km = rk < K
        x = tl.load(xptr + rk[None, :] * HW + rm[:, None], mask=km[None, :] & mm[:, None], other=0.0)
        w = tl.load(W + rn[:, None] * K + rk[None, :], mask=nm[:, None] & km[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w), allow_tf32=_GEMM_TF32)
    if HAS_B:
        acc += tl.load(B + rn, mask=nm, other=0.0)[None, :]
    m1 = (nm & (rn < N1))[None, :] & mm[:, None]
    m2 = (nm & (rn >= N1) & (rn < N2))[None, :] & mm[:, None]
    m3 = (nm & (rn >= N2))[None, :] & mm[:, None]
    tl.store(Y1 + b * N1 * HW + rn[None, :] * HW + rm[:, None], acc, mask=m1)
    tl.store(Y2 + b * (N2 - N1) * HW + (rn - N1)[None, :] * HW + rm[:, None], acc, mask=m2)
    tl.store(Y3 + b * (N - N2) * HW + (rn - N2)[None, :] * HW + rm[:, None], acc, mask=m3)


def fused_gemm_split(x, wcat, bcat, splits):
    """(B, K, HW) x (N, K)^T + b -> tuple of (B, n_i, HW) with n_i in `splits` (inference-only)."""
    assert not torch.is_grad_enabled(), 'fused_gemm_split is inference-only'
    B, K, HW = x.shape
    N = wcat.shape[0]
    assert sum(splits) == N
    if not x.is_contiguous():
        x = x.contiguous()
    dt = x.dtype
    w = _weight(wcat, dt)
    bb = bcat if bcat is not None else x
    outs = [torch.empty((B, n, HW), dtype=dt, device=x.device) for n in splits]
    while len(outs) < 3:
        outs.append(outs[-1])
    n1 = splits[0]
    n2 = splits[0] + (splits[1] if len(splits) > 1 else 0)
    bm, bn, bk = _cfg(N, HW, K)
    args = (x, w, bb, outs[0], outs[1], outs[2])
    plan_for(_gemm_1x1_split3, (triton.cdiv(HW, bm), triton.cdiv(N, bn), B), args,
           num_warps=_GEMM_WARPS, K=K, N=N, N1=n1, N2=n2, HW=HW, BM=bm, BN=bn, BK=bk,
           HAS_B=bcat is not None)(args)
    return tuple(outs[:len(splits)])
