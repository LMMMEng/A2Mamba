"""Triton rewrite of A2Mamba's `selective_scan_cuda_oflex_rh` SSM scan (fwd + bwd).

Semantics (derived from the CUDA sources in `selective_scan/csrc/...`, verified
numerically -- see README.md) for the only configuration the A2Mamba backbone
ever uses, d_state = N = 1, D = None, z = None:

    dt_t = softplus(delta_t + delta_bias)          # x <= 20 ? log1p(exp(x)) : x
    a_t  = exp(dt_t * A)                           # ext: exp2f(dt * A * log2e)
    b_t  = dt_t * u_t * B_t                        # B: (batch, 1, L), broadcast over C
    h_t  = a_t * h_{t-1} + b_t                     # h_{-1} = 0, inclusive scan
    out[b, c, 0, t] = h_t                          # out IS the hidden state

The output is fp32 even for fp16 inputs (`out_float=True` in the ext wrapper).
`A` and `delta_bias` are fp32 (the ext TORCH_CHECKs this); `u`, `delta`, `B`
are fp16/fp32. `B` may be a non-contiguous view (`torch.split` of x_dbl in
`A2SSM.forward_ssm`), hence the explicit `strideB` kernel argument.

Backward (adjoint of the recursion above, derived from
`selective_scan_bwd_kernel_oflex.cuh`, not guessed):

    dx_t     = dout_t + a_{t+1} * dx_{t+1}                 (reverse scan, dx_L = 0)
    du_t     = dx_t * dt_t * B_t
    ddelta_t = (dx_t * B_t * u_t + dx_t * A * (a_t * h_{t-1})) * softplus'(delta_t + bias)
    dA      += dx_t * dt_t * (a_t * h_{t-1})               (summed over batch, t)
    dB_t    += dx_t * dt_t * u_t                           (summed over channels)
    ddbias  += ddelta_t                                    (summed over batch, t)

with `a_t * h_{t-1} = h_t - b_t`, exactly the identity the CUDA kernel uses
(`a = thread_data[i].y - delta*u*B_vals[i]`). `dA`/`ddelta_bias` are fp32,
`du`/`ddelta` follow `u`'s dtype and `dB` follows `B`'s dtype, matching the
ext (`du = empty_like(u)`, `dB.to(B.dtype())`).

Design
------
One program handles BLOCK_C channels of one batch element and walks L in
SCAN_LEN tiles, carrying the running state in registers. Inside a tile the
recurrence is a `tl.associative_scan` over the pair `(a, b)` with
combine(l, r) = (a_l*a_r, b_l*a_r + b_r) -- the same associative operator as
`SSMScanOp` in selective_scan_common.h.

L = q*SCAN_LEN + r is split into q full tiles plus ONE tail tile of constexpr
width next_pow2(r). `_fwd_tile`/`_bwd_tile` take `TAIL` and `CMASK` as
tl.constexpr arguments, so the full-tile instantiation contains no L masks at
all and no channel masks when C % BLOCK_C == 0; `audit_tile_specialization.py`
checks that in the compiled TTIR. The tail is neutral-padded (a=1, b=0) before
the scan so the carry it produces is right.

The backward is a single reverse pass over the same tiles: the forward output
`out` doubles as the saved h_t (so h_{t-1} = h_t - b_t needs no second forward
pass), and the two gradients that reduce across the grid use `tl.atomic_add`
(`dA` over batch, `dB` over channels) exactly like the CUDA kernel.

Both kernels are launched through a cached `CompiledKernel[grid]` runner (one
`torch.empty` plus one launcher call per invocation, no Triton Python
re-binding of arguments). The (BLOCK_C, SCAN_LEN, num_warps, num_stages)
config is tuned once per (device, shape, dtype) by pure GPU kernel time and
cached; the backward reuses the forward's tile geometry.
"""
from __future__ import annotations

import json
import os

import torch
import triton

if hasattr(triton.language.math, "log1p"):
    @triton.jit
    def _log1p(x):
        return tl.math.log1p(x)
else:                                   # triton >= 3.2 moved it to libdevice
    from triton.language.extra import libdevice as _libdevice

    @triton.jit
    def _log1p(x):
        return _libdevice.log1p(x)
import triton.language as tl

# Triton < 3.0 exposes exp2 only as tl.math.exp2 (the release env is triton
# 2.3.1, where `hasattr(tl, "exp2")` is False).
if not hasattr(tl, "exp2"):
    tl.exp2 = tl.math.exp2

_LOG2E = tl.constexpr(1.4426950408889634)
_I32_MAX = 2 ** 31 - 1


@triton.jit
def _linrec_combine(a_l, b_l, a_r, b_r):
    """Associative op of h <- a*h + b; `l` is applied before `r`.

    Matches SSMScanOp<float> in selective_scan_common.h:
        (a_l, b_l) then (a_r, b_r)  ==  (a_l*a_r, b_l*a_r + b_r)
    """
    return a_l * a_r, b_l * a_r + b_r


# triton 2.3.1 (the release env) only accepts a SINGLE tensor in
# tl.associative_scan ("Current implementation only support single tensor
# input"), so the (decay, increment) pair is bit-packed into one int64 and the
# combine repacks. The arithmetic is exactly _linrec_combine in fp32; the
# packing is a lossless bitcast, so no precision is lost.
@triton.jit
def _pack_pair(a, b):
    lo = a.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    hi = b.to(tl.int32, bitcast=True).to(tl.int64) << 32
    return hi | lo


@triton.jit
def _unpack_a(p):
    return p.to(tl.int32).to(tl.float32, bitcast=True)          # low 32 bits


@triton.jit
def _unpack_b(p):
    return (p >> 32).to(tl.int32).to(tl.float32, bitcast=True)  # high 32 bits


@triton.jit
def _pair_combine(p, q):
    a_l, b_l = _unpack_a(p), _unpack_b(p)
    a_r, b_r = _unpack_a(q), _unpack_b(q)
    a, b = _linrec_combine(a_l, b_l, a_r, b_r)
    return _pack_pair(a, b)


@triton.jit
def _scan_pair(a, b):
    """Inclusive scan of the linear recurrence over axis 1 (pair-packed)."""
    s = tl.associative_scan(_pack_pair(a, b), 1, combine_fn=_pair_combine)
    return _unpack_a(s), _unpack_b(s)


# ---------------------------------------------------------------------------
# forward
# ---------------------------------------------------------------------------

@triton.jit
def _fwd_tile(u_base, d_base, b_base, o_base, a_row, bias, h, offs_c, offs_l,
              C, L,
              HAS_BIAS: tl.constexpr, SOFTPLUS: tl.constexpr,
              CMASK: tl.constexpr, TAIL: tl.constexpr, LEN: tl.constexpr):
    """Scan one tile of LEN steps starting at offs_l[0] and store the outputs.

    `u_base`/`d_base`/`o_base` are the (BLOCK_C, L)-shaped bases of this
    program, so `base[:, None] + offs_l[None, :]` is the (BLOCK_C, LEN) tile.
    TAIL=False compiles to unmasked loads/stores (channel masks only when
    CMASK); TAIL=True masks the L dimension with `offs_l < L`.
    """
    if TAIL and CMASK:
        m = (offs_c[:, None] < C) & (offs_l[None, :] < L)
        u_t = tl.load(u_base[:, None] + offs_l[None, :], mask=m, other=0.0).to(tl.float32)
        d_t = tl.load(d_base[:, None] + offs_l[None, :], mask=m, other=0.0).to(tl.float32)
        b_v = tl.load(b_base + offs_l, mask=offs_l < L, other=0.0).to(tl.float32)
    elif TAIL:
        m = offs_l[None, :] < L
        u_t = tl.load(u_base[:, None] + offs_l[None, :], mask=m, other=0.0).to(tl.float32)
        d_t = tl.load(d_base[:, None] + offs_l[None, :], mask=m, other=0.0).to(tl.float32)
        b_v = tl.load(b_base + offs_l, mask=offs_l < L, other=0.0).to(tl.float32)
    elif CMASK:
        m = offs_c[:, None] < C
        u_t = tl.load(u_base[:, None] + offs_l[None, :], mask=m, other=0.0).to(tl.float32)
        d_t = tl.load(d_base[:, None] + offs_l[None, :], mask=m, other=0.0).to(tl.float32)
        b_v = tl.load(b_base + offs_l).to(tl.float32)
    else:
        u_t = tl.load(u_base[:, None] + offs_l[None, :]).to(tl.float32)
        d_t = tl.load(d_base[:, None] + offs_l[None, :]).to(tl.float32)
        b_v = tl.load(b_base + offs_l).to(tl.float32)

    if HAS_BIAS:
        d_t = d_t + bias[:, None]
    if SOFTPLUS:
        d_t = tl.where(d_t <= 20.0, _log1p(tl.exp(d_t)), d_t)

    decay = tl.exp2(d_t * a_row[:, None] * _LOG2E)
    inc = d_t * u_t * b_v[None, :]
    if TAIL:
        # neutral element on the padding lanes so the tile carry stays right
        lm = offs_l[None, :] < L
        decay = tl.where(lm, decay, 1.0)
        inc = tl.where(lm, inc, 0.0)

    sa, sb = _scan_pair(decay, inc)

    out_tile = (sa * h[:, None] + sb).to(o_base.dtype.element_ty)
    if TAIL and CMASK:
        tl.store(o_base[:, None] + offs_l[None, :], out_tile,
                 mask=(offs_c[:, None] < C) & (offs_l[None, :] < L))
    elif TAIL:
        tl.store(o_base[:, None] + offs_l[None, :], out_tile, mask=offs_l[None, :] < L)
    elif CMASK:
        tl.store(o_base[:, None] + offs_l[None, :], out_tile, mask=offs_c[:, None] < C)
    else:
        tl.store(o_base[:, None] + offs_l[None, :], out_tile)

    # tile carry = composition of the whole tile applied to h
    if TAIL:
        at_last = offs_l[None, :] == L - 1   # last VALID step (tail is padded)
    else:
        at_last = tl.arange(0, LEN)[None, :] == LEN - 1
    a_chunk = tl.sum(tl.where(at_last, sa, 0.0), axis=1)
    b_chunk = tl.sum(tl.where(at_last, sb, 0.0), axis=1)
    return a_chunk * h + b_chunk


@triton.jit
def _ssm_fwd_kernel(u_ptr, delta_ptr, A_ptr, B_ptr, bias_ptr, out_ptr,
                    C, L, strideB,
                    HAS_BIAS: tl.constexpr, SOFTPLUS: tl.constexpr,
                    BLOCK_C: tl.constexpr, SCAN_LEN: tl.constexpr,
                    TAIL_LEN: tl.constexpr, EVEN_C: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    # A is fp32 and negative; exp2(dt*A*log2e) is the ext's fast-math form of
    # exp(dt*A). The raw A is kept because the backward needs d(exp)/d(dt) = a*A.
    if EVEN_C:
        a_row = tl.load(A_ptr + offs_c)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_c)
        else:
            bias = tl.zeros([BLOCK_C], tl.float32)
    else:
        a_row = tl.load(A_ptr + offs_c, mask=offs_c < C, other=0.0)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_c, mask=offs_c < C, other=0.0)
        else:
            bias = tl.zeros([BLOCK_C], tl.float32)

    u_base = u_ptr + pid_b * C * L + offs_c * L
    d_base = delta_ptr + pid_b * C * L + offs_c * L
    o_base = out_ptr + pid_b * C * L + offs_c * L
    b_base = B_ptr + pid_b * strideB

    h = tl.zeros([BLOCK_C], tl.float32)
    n_full = (L // SCAN_LEN) * SCAN_LEN
    for start in range(0, n_full, SCAN_LEN):
        h = _fwd_tile(u_base, d_base, b_base, o_base, a_row, bias, h, offs_c,
                      start + tl.arange(0, SCAN_LEN), C, L,
                      HAS_BIAS, SOFTPLUS, not EVEN_C, False, SCAN_LEN)
    if TAIL_LEN > 0:
        _fwd_tile(u_base, d_base, b_base, o_base, a_row, bias, h, offs_c,
                  n_full + tl.arange(0, TAIL_LEN), C, L,
                  HAS_BIAS, SOFTPLUS, not EVEN_C, True, TAIL_LEN)


# ---------------------------------------------------------------------------
# backward
# ---------------------------------------------------------------------------

@triton.jit
def _bwd_tile(u_base, d_base, du_base, dd_base, h_base, do_base, b_base, dB_base,
              offs_c, offs_l, a_row, bias, carry, C, L, LBASE,
              HAS_BIAS: tl.constexpr, SOFTPLUS: tl.constexpr,
              CMASK: tl.constexpr, TAIL: tl.constexpr):
    """Process one tile in reversed time order and emit its gradients.

    `offs_l` descends over the tile (offs_l[j] = newest - j); `LBASE` is the
    tile's earliest valid position (only used when TAIL, where the padding
    lanes must not touch memory: they may alias other tiles' positions).
    Returns (carry_out, dA_tile, dbias_tile): carry_out is dx at the tile's
    earliest valid position, i.e. the input of the next (earlier) tile.
    """
    if TAIL and CMASK:
        cm = offs_c[:, None] < C
        lm = offs_l[None, :] >= LBASE
        m = cm & lm
        u_t = tl.load(u_base[:, None] + offs_l[None, :], mask=m, other=0.0).to(tl.float32)
        d_t = tl.load(d_base[:, None] + offs_l[None, :], mask=m, other=0.0).to(tl.float32)
        h_t = tl.load(h_base[:, None] + offs_l[None, :], mask=m, other=0.0)
        do_t = tl.load(do_base[:, None] + offs_l[None, :], mask=m, other=0.0)
        b_v = tl.load(b_base + offs_l, mask=offs_l >= LBASE, other=0.0).to(tl.float32)
    elif TAIL:
        lm = offs_l[None, :] >= LBASE
        u_t = tl.load(u_base[:, None] + offs_l[None, :], mask=lm, other=0.0).to(tl.float32)
        d_t = tl.load(d_base[:, None] + offs_l[None, :], mask=lm, other=0.0).to(tl.float32)
        h_t = tl.load(h_base[:, None] + offs_l[None, :], mask=lm, other=0.0)
        do_t = tl.load(do_base[:, None] + offs_l[None, :], mask=lm, other=0.0)
        b_v = tl.load(b_base + offs_l, mask=offs_l >= LBASE, other=0.0).to(tl.float32)
    elif CMASK:
        cm = offs_c[:, None] < C
        u_t = tl.load(u_base[:, None] + offs_l[None, :], mask=cm, other=0.0).to(tl.float32)
        d_t = tl.load(d_base[:, None] + offs_l[None, :], mask=cm, other=0.0).to(tl.float32)
        h_t = tl.load(h_base[:, None] + offs_l[None, :], mask=cm, other=0.0)
        do_t = tl.load(do_base[:, None] + offs_l[None, :], mask=cm, other=0.0)
        b_v = tl.load(b_base + offs_l).to(tl.float32)
    else:
        u_t = tl.load(u_base[:, None] + offs_l[None, :]).to(tl.float32)
        d_t = tl.load(d_base[:, None] + offs_l[None, :]).to(tl.float32)
        h_t = tl.load(h_base[:, None] + offs_l[None, :])
        do_t = tl.load(do_base[:, None] + offs_l[None, :])
        b_v = tl.load(b_base + offs_l).to(tl.float32)

    # decay of the NEXT step (t+1); a_L := 1 so the last position is exact
    idx_n = tl.minimum(offs_l + 1, L - 1)
    if TAIL and CMASK:
        d_n = tl.load(d_base[:, None] + idx_n[None, :], mask=m, other=0.0).to(tl.float32)
    elif TAIL:
        d_n = tl.load(d_base[:, None] + idx_n[None, :], mask=lm, other=0.0).to(tl.float32)
    elif CMASK:
        d_n = tl.load(d_base[:, None] + idx_n[None, :], mask=cm, other=0.0).to(tl.float32)
    else:
        d_n = tl.load(d_base[:, None] + idx_n[None, :]).to(tl.float32)

    if HAS_BIAS:
        d_t = d_t + bias[:, None]
        d_n = d_n + bias[:, None]
    d_pre = d_t                                    # delta + bias, pre-softplus
    if SOFTPLUS:
        d_t = tl.where(d_t <= 20.0, _log1p(tl.exp(d_t)), d_t)
        d_n = tl.where(d_n <= 20.0, _log1p(tl.exp(d_n)), d_n)

    a_next = tl.exp2(d_n * a_row[:, None] * _LOG2E)
    if TAIL:
        a_next = tl.where(lm & (offs_l[None, :] + 1 < L), a_next, 1.0)
        do_s = tl.where(lm, do_t, 0.0)
    else:
        a_next = tl.where(offs_l[None, :] + 1 < L, a_next, 1.0)
        do_s = do_t

    # reverse scan in descending-time order: X_j = a_next_j * X_{j-1} + dout_j
    sa, sb = _scan_pair(a_next, do_s)
    dx = sa * carry[:, None] + sb

    bt = d_t * u_t * b_v[None, :]
    h_prev = h_t - bt                              # == a_t * h_{t-1}
    ddelta_u = dx * b_v[None, :]
    du_t = ddelta_u * d_t
    ddelta_t = ddelta_u * u_t + dx * a_row[:, None] * h_prev
    dA_t = dx * d_t * h_prev
    if SOFTPLUS:
        ddelta_t = tl.where(d_pre <= 20.0, ddelta_t / (1.0 + tl.exp(-d_pre)), ddelta_t)
    if TAIL:
        du_t = tl.where(lm, du_t, 0.0)
        ddelta_t = tl.where(lm, ddelta_t, 0.0)
        dA_t = tl.where(lm, dA_t, 0.0)

    if TAIL and CMASK:
        st = m
        tl.store(du_base[:, None] + offs_l[None, :], du_t.to(du_base.dtype.element_ty), mask=st)
        tl.store(dd_base[:, None] + offs_l[None, :], ddelta_t.to(dd_base.dtype.element_ty), mask=st)
    elif TAIL:
        tl.store(du_base[:, None] + offs_l[None, :], du_t.to(du_base.dtype.element_ty), mask=lm)
        tl.store(dd_base[:, None] + offs_l[None, :], ddelta_t.to(dd_base.dtype.element_ty), mask=lm)
    elif CMASK:
        tl.store(du_base[:, None] + offs_l[None, :], du_t.to(du_base.dtype.element_ty), mask=cm)
        tl.store(dd_base[:, None] + offs_l[None, :], ddelta_t.to(dd_base.dtype.element_ty), mask=cm)
    else:
        tl.store(du_base[:, None] + offs_l[None, :], du_t.to(du_base.dtype.element_ty))
        tl.store(dd_base[:, None] + offs_l[None, :], ddelta_t.to(dd_base.dtype.element_ty))

    # dB sums over channels, dA / ddbias over time
    dB_t = tl.sum(dx * d_t * u_t, axis=0)
    if TAIL:
        tl.atomic_add(dB_base + offs_l, dB_t, mask=offs_l >= LBASE)
    else:
        tl.atomic_add(dB_base + offs_l, dB_t)

    at_first = offs_l[None, :] == LBASE          # earliest valid step of the tile
    carry_out = tl.sum(tl.where(at_first, dx, 0.0), axis=1)
    return carry_out, tl.sum(dA_t, axis=1), tl.sum(ddelta_t, axis=1)


@triton.jit
def _ssm_bwd_kernel(u_ptr, delta_ptr, A_ptr, B_ptr, bias_ptr, dout_ptr, h_ptr,
                    du_ptr, ddelta_ptr, dA_ptr, dB_ptr, dbias_ptr,
                    C, L, strideB, strideDoutB, strideDoutC,
                    HAS_BIAS: tl.constexpr, SOFTPLUS: tl.constexpr,
                    BLOCK_C: tl.constexpr, SCAN_LEN: tl.constexpr,
                    TAIL_LEN: tl.constexpr, EVEN_C: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    if EVEN_C:
        a_row = tl.load(A_ptr + offs_c)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_c)
        else:
            bias = tl.zeros([BLOCK_C], tl.float32)
    else:
        a_row = tl.load(A_ptr + offs_c, mask=offs_c < C, other=0.0)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_c, mask=offs_c < C, other=0.0)
        else:
            bias = tl.zeros([BLOCK_C], tl.float32)

    u_base = u_ptr + pid_b * C * L + offs_c * L
    d_base = delta_ptr + pid_b * C * L + offs_c * L
    du_base = du_ptr + pid_b * C * L + offs_c * L
    dd_base = ddelta_ptr + pid_b * C * L + offs_c * L
    h_base = h_ptr + pid_b * C * L + offs_c * L      # forward out is contiguous
    do_base = dout_ptr + pid_b * strideDoutB + offs_c * strideDoutC
    b_base = B_ptr + pid_b * strideB
    dB_base = dB_ptr + pid_b * L

    carry = tl.zeros([BLOCK_C], tl.float32)
    dA_acc = tl.zeros([BLOCK_C], tl.float32)
    dbias_acc = tl.zeros([BLOCK_C], tl.float32)

    n_full = (L // SCAN_LEN) * SCAN_LEN
    if TAIL_LEN > 0:
        # the tail is the LAST region in time, so it is the FIRST one processed
        carry, dA_acc, dbias_acc = _bwd_tile(
            u_base, d_base, du_base, dd_base, h_base, do_base, b_base, dB_base,
            offs_c, L - 1 - tl.arange(0, TAIL_LEN), a_row, bias, carry, C, L, n_full,
            HAS_BIAS, SOFTPLUS, not EVEN_C, True)

    n_tiles = n_full // SCAN_LEN
    for i in range(0, n_tiles):
        start = n_full - (i + 1) * SCAN_LEN
        c_new, dA_new, db_new = _bwd_tile(
            u_base, d_base, du_base, dd_base, h_base, do_base, b_base, dB_base,
            offs_c, start + SCAN_LEN - 1 - tl.arange(0, SCAN_LEN), a_row, bias,
            carry, C, L, start, HAS_BIAS, SOFTPLUS, not EVEN_C, False)
        carry = c_new
        dA_acc += dA_new
        dbias_acc += db_new

    if EVEN_C:
        tl.atomic_add(dA_ptr + offs_c, dA_acc)
    else:
        tl.atomic_add(dA_ptr + offs_c, dA_acc, mask=offs_c < C)
    if HAS_BIAS:
        if EVEN_C:
            tl.atomic_add(dbias_ptr + offs_c, dbias_acc)
        else:
            tl.atomic_add(dbias_ptr + offs_c, dbias_acc, mask=offs_c < C)


# ---------------------------------------------------------------------------
# host side
# ---------------------------------------------------------------------------

# (BLOCK_C, SCAN_LEN, num_warps, num_stages); BLOCK_C*SCAN_LEN capped at 8192.
_SWEEP = [
    (1, 32, 1, 1), (2, 32, 2, 1), (4, 32, 2, 1),
    (1, 64, 2, 1), (2, 64, 2, 1), (4, 64, 2, 2), (8, 64, 4, 2),
    (1, 128, 2, 2), (2, 128, 2, 2), (4, 128, 4, 2), (8, 128, 4, 2),
    (1, 256, 2, 2), (2, 256, 4, 2), (4, 256, 4, 2), (8, 256, 4, 3),
    (1, 512, 4, 2), (2, 512, 4, 2), (4, 512, 8, 2), (16, 128, 4, 2),
    (1, 1024, 4, 2), (2, 1024, 8, 2),
    (1, 2048, 8, 2), (2, 2048, 8, 3),
]

_WARNED_NO_TUNE = False
_CFG_CACHE: dict = {}      # (dev, batch, C, L, dtype, out_fp32, has_bias, softplus) -> cfg
_RUNNER_CACHE: dict = {}   # (kind, ...) -> CompiledKernel runner (or False if unavailable)


# The tuning result is persisted per (GPU name, compute capability, triton
# version, shape, dtype, options) so a GPU is tuned once and every later
# process on that GPU starts with the winning config (a different arch always
# re-tunes).  The cache lives in the user's home; a read-only home simply
# disables persistence (the sweep result is still correct).
_CACHE_PATH = os.path.join(os.path.expanduser("~/.cache/a2mamba"),
                           "triton_scan_cfg.json")
_DISK_CACHE: dict | None = None


def _disk_key(key) -> str:
    dev, batch, C, L, dtype, out_fp32, has_bias, softplus = key
    name = torch.cuda.get_device_name(dev).replace(" ", "_")
    cap = torch.cuda.get_device_capability(dev)
    return (f"{name}|sm{cap[0]}{cap[1]}|triton{triton.__version__}|b{batch}"
            f"|c{C}|l{L}|{str(dtype)}|{int(bool(out_fp32))}|{int(bool(has_bias))}"
            f"|{int(bool(softplus))}")


def _disk_cache() -> dict:
    global _DISK_CACHE
    if _DISK_CACHE is None:
        try:
            with open(_CACHE_PATH) as f:
                _DISK_CACHE = json.load(f)
        except Exception:
            _DISK_CACHE = {}
    return _DISK_CACHE


def _disk_put(k: str, cfg: tuple) -> None:
    d = _disk_cache()
    d[k] = list(cfg)
    try:
        os.makedirs(os.path.dirname(_CACHE_PATH), exist_ok=True)
        tmp = f"{_CACHE_PATH}.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(d, f, indent=0)
        os.replace(tmp, _CACHE_PATH)
    except Exception:
        pass


def _heuristic_config(batch: int, C: int, L: int) -> tuple:
    n = batch * C
    if L <= 64:
        return (1, 32, 1, 1)
    if n <= 160:
        return (1, 64, 2, 1)
    if n <= 640:
        return (2, 128, 2, 2)
    if n <= 2560:
        return (8, 256, 4, 3)
    return (1, 1024, 4, 2)


def _tile_params(C: int, L: int, cfg: tuple):
    block_c, scan_len = cfg[0], cfg[1]
    r = L % scan_len
    # r in [0, scan_len) and scan_len is a power of two -> next_pow2(r) <= scan_len
    tail_len = triton.next_power_of_2(r) if r else 0
    assert tail_len <= scan_len
    return tail_len, (C % block_c) == 0


def _fwd_compile(u, delta, A, B, bias, out, C, L, strideB, has_bias, softplus, cfg, batch):
    """Compile the forward kernel for this config WITHOUT launching it."""
    block_c, scan_len, warps, stages = cfg
    tail_len, even_c = _tile_params(C, L, cfg)
    return _ssm_fwd_kernel.run(
        u, delta, A, B, bias, out, C, L, strideB,
        HAS_BIAS=has_bias, SOFTPLUS=softplus,
        BLOCK_C=block_c, SCAN_LEN=scan_len, TAIL_LEN=tail_len, EVEN_C=even_c,
        num_warps=warps, num_stages=stages,
        grid=(triton.cdiv(C, block_c), batch, 1), warmup=True)


def _bwd_compile(u, delta, A, B, bias, dout, h, du, ddelta, dA, dB, dbias,
                 C, L, strideB, strideDoutB, strideDoutC, has_bias, softplus, cfg, batch):
    """Compile the backward kernel for this config WITHOUT launching it."""
    block_c, scan_len, warps, stages = cfg
    tail_len, even_c = _tile_params(C, L, cfg)
    return _ssm_bwd_kernel.run(
        u, delta, A, B, bias, dout, h, du, ddelta, dA, dB, dbias,
        C, L, strideB, strideDoutB, strideDoutC,
        HAS_BIAS=has_bias, SOFTPLUS=softplus,
        BLOCK_C=block_c, SCAN_LEN=scan_len, TAIL_LEN=tail_len, EVEN_C=even_c,
        num_warps=warps, num_stages=stages,
        grid=(triton.cdiv(C, block_c), batch, 1), warmup=True)


def _dev() -> int:
    return torch.cuda.current_device()


def _fast_runner(compiled, grid):
    """`CompiledKernel[grid]`: a launcher that skips Triton's arg re-binding.

    Returns None if this Triton version does not provide it (the caller then
    uses the regular `kernel[grid](...)` path).
    """
    try:
        return compiled[grid]
    except Exception:                                        # pragma: no cover - API drift
        return None


def _ev_device_time(ev):
    """Device time of one profiler event (attribute name differs across torch).

    torch >= 2.5: FunctionEvent.device_time / self_device_time_total;
    torch 2.3.1 (the release env): self_cuda_time_total only.
    """
    for attr in ("device_time", "self_cuda_time_total", "self_device_time_total"):
        t = getattr(ev, attr, None)
        if t is not None:
            return t
    return 0.0


def _time_kernel(launch_fn, repeats=10):
    """Minimum pure GPU device time of `launch_fn()`, from torch.profiler."""
    from torch.profiler import profile, ProfilerActivity
    launch_fn()
    launch_fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(repeats):
            launch_fn()
        torch.cuda.synchronize()
    durs = [t for t in (_ev_device_time(ev) for ev in prof.events()
                        if getattr(ev, "device_type", None)
                        == torch.autograd.DeviceType.CUDA) if t and t > 0]
    return min(durs) if durs else None


def _pick_config(batch, C, L, dtype, out_fp32, has_bias, softplus,
                 u, delta, A, B, bias, out):
    """Time the config sweep once per (device, shape, dtype) and cache the winner."""
    key = (_dev(), batch, C, L, dtype, out_fp32, has_bias, softplus)
    cfg = _CFG_CACHE.get(key)
    if cfg is not None:
        return cfg
    dkey = _disk_key(key)
    cached = _disk_cache().get(dkey)
    if cached:
        _CFG_CACHE[key] = tuple(cached)
        return tuple(cached)
    strideB = B.stride(0)
    lim = 2 * max(64, triton.next_power_of_2(L))

    def timeit(c):
        if c[0] * c[1] > 8192 or c[1] > lim:
            return None
        comp = _fwd_compile(u, delta, A, B, bias, out, C, L, strideB,
                            has_bias, softplus, c, batch)
        grid = (triton.cdiv(C, c[0]), batch, 1)
        run = _fast_runner(comp, grid)
        if run is None:
            tail_len, even_c = _tile_params(C, L, c)
            run = lambda: _ssm_fwd_kernel[grid](
                u, delta, A, B, bias, out, C, L, strideB,
                HAS_BIAS=has_bias, SOFTPLUS=softplus, BLOCK_C=c[0], SCAN_LEN=c[1],
                TAIL_LEN=tail_len, EVEN_C=even_c, num_warps=c[2], num_stages=c[3])
        else:
            stream = torch.cuda.current_stream().cuda_stream
            fast = run
            run = lambda: fast(u, delta, A, B, bias, out, C, L, strideB, stream=stream)
        return _time_kernel(run)

    best, best_t = None, float("inf")
    errors = []
    for c in _SWEEP:
        try:
            t = timeit(c)
        except Exception as exc:                      # a config that cannot compile
            errors.append((c, repr(exc)[:120]))
            continue
        if t is not None and t < best_t:
            best, best_t = c, t
    if best is None:
        # never degrade silently: keep the heuristic but say so once
        global _WARNED_NO_TUNE
        if not _WARNED_NO_TUNE:
            _WARNED_NO_TUNE = True
            import warnings
            warnings.warn(
                f"triton_scan: config sweep failed for batch={batch} C={C} L={L} "
                f"({len(errors)}/{len(_SWEEP)} configs errored, first: {errors[:1]}); "
                "falling back to the heuristic config", RuntimeWarning)
    cfg = best if best is not None else _heuristic_config(batch, C, L)
    _CFG_CACHE[key] = cfg
    if best is not None:
        _disk_put(dkey, cfg)
    return cfg


def _prep(u, delta, A, B, delta_bias):
    if u.dim() != 3:
        raise ValueError(f"u must be (batch, C, L), got {tuple(u.shape)}")
    if not u.is_contiguous():          # kernels assume stride(1) == L
        u = u.contiguous()
    if not delta.is_contiguous():
        delta = delta.contiguous()
    if B.stride(-1) != 1:
        B = B.contiguous()
    if A.stride(-1) != 1:
        A = A.contiguous()
    has_bias = delta_bias is not None
    if has_bias and delta_bias.stride(-1) != 1:
        delta_bias = delta_bias.contiguous()
    return u, delta, A, B, delta_bias, has_bias


def _fwd_impl(u, delta, A, B, delta_bias, delta_softplus, out_fp32, config, autotune):
    """Forward; returns (out, cfg)."""
    batch, C, L = u.shape
    if batch * C * L > _I32_MAX:
        raise RuntimeError(
            f'triton_scan: {batch * C * L} elements exceed the int32 element-offset '
            f'range of the kernels (2**31-1); split the batch')
    if autotune is None:
        autotune = True
    u, delta, A, B, delta_bias, has_bias = _prep(u, delta, A, B, delta_bias)
    bias = delta_bias if has_bias else u
    out = torch.empty((batch, C, 1, L), device=u.device,
                      dtype=torch.float32 if out_fp32 else u.dtype)
    strideB = B.stride(0)
    if config is not None:
        cfg = config
    elif autotune:
        cfg = _pick_config(batch, C, L, u.dtype, out_fp32, has_bias, delta_softplus,
                           u, delta, A, B, bias, out)
    else:
        cfg = _heuristic_config(batch, C, L)

    grid = (triton.cdiv(C, cfg[0]), batch, 1)
    key = ("fwd", _dev(), batch, C, L, u.dtype, delta.dtype, A.dtype, B.dtype, bias.dtype,
           out_fp32, has_bias, delta_softplus, strideB, cfg,
           u.data_ptr() & 15 == 0, delta.data_ptr() & 15 == 0, A.data_ptr() & 15 == 0,
           B.data_ptr() & 15 == 0, bias.data_ptr() & 15 == 0)
    runner = _RUNNER_CACHE.get(key)
    if runner is None:
        compiled = _fwd_compile(u, delta, A, B, bias, out, C, L, strideB,
                                has_bias, delta_softplus, cfg, batch)
        runner = _fast_runner(compiled, grid)
        _RUNNER_CACHE[key] = runner if runner is not None else False
    if runner is not False:
        runner(u, delta, A, B, bias, out, C, L, strideB,
               stream=torch.cuda.current_stream().cuda_stream)
    else:                                                    # pragma: no cover
        tail_len, even_c = _tile_params(C, L, cfg)
        _ssm_fwd_kernel[grid](u, delta, A, B, bias, out, C, L, strideB,
                              HAS_BIAS=has_bias, SOFTPLUS=delta_softplus,
                              BLOCK_C=cfg[0], SCAN_LEN=cfg[1],
                              TAIL_LEN=tail_len, EVEN_C=even_c,
                              num_warps=cfg[2], num_stages=cfg[3])
    return out, cfg


def triton_selective_scan(u, delta, A, B, delta_bias=None, delta_softplus=True,
                          out_fp32=True, config=None, autotune=None):
    """Forward only (inference). Drop-in for the ext's
    `fwd(u, delta, A, B, None, delta_bias, delta_softplus, 1, out_float)`.

    u, delta: (batch, C, L) fp16/fp32, stride(-1) == 1
    A:        (C, 1) fp32, stride(-1) == 1
    B:        (batch, 1, L) or (batch, 1, 1, L); only stride(-1) == 1 and the
              batch stride matter (torch.split views are fine)
    Returns (batch, C, 1, L), fp32 when out_fp32 else u.dtype.
    """
    assert A.shape[1] == 1, "triton_selective_scan implements d_state == 1 only"
    out, _ = _fwd_impl(u, delta, A, B, delta_bias, delta_softplus, out_fp32,
                       config, autotune)
    return out


class SelectiveScanTritonFn(torch.autograd.Function):
    """Triton drop-in for the release `SelectiveScanStateFn`.

    Only the configuration the A2Mamba backbone uses is supported
    (d_state == 1, D is None, z is None); everything else raises, so a silent
    fallback can never mask a mismatch.
    """

    @staticmethod
    def forward(ctx, u, delta, A, B, D=None, z=None, delta_bias=None,
                delta_softplus=False, return_last_state=False, lag=0):
        if D is not None:
            raise NotImplementedError("Triton scan supports D=None only")
        if z is not None:
            raise NotImplementedError("Triton scan supports z=None only")
        if return_last_state:
            raise NotImplementedError("Triton scan does not return last_state")
        if A.shape[1] != 1:
            raise NotImplementedError(f"Triton scan supports d_state=1, got {A.shape[1]}")
        squeeze_B = B.dim() == 3
        out, cfg = _fwd_impl(u, delta, A, B, delta_bias, delta_softplus, True, None, None)
        u, delta, A, B, delta_bias, has_bias = _prep(u, delta, A, B, delta_bias)
        ctx.delta_softplus = bool(delta_softplus)
        ctx.squeeze_B = squeeze_B
        ctx.scan_cfg = cfg
        ctx.has_bias = has_bias
        ctx.save_for_backward(u, delta, A, B, out, delta_bias)
        return out

    @staticmethod
    def backward(ctx, dout, *args):
        u, delta, A, B, out, delta_bias = ctx.saved_tensors
        has_bias = ctx.has_bias
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        if dout.dim() != 4:
            dout = dout.reshape(dout.shape[0], dout.shape[1], 1, dout.shape[-1])
        batch, C, L = u.shape
        if batch * C * L > _I32_MAX:
            raise RuntimeError(
                f'triton_scan: {batch * C * L} elements exceed the int32 element-offset '
                f'range of the kernels (2**31-1); split the batch')
        bias = delta_bias if has_bias else u
        strideB = B.stride(0)
        du = torch.empty_like(u)
        ddelta = torch.empty_like(delta)
        dA = torch.zeros_like(A)
        dB = torch.zeros((batch, 1, 1, L), device=u.device, dtype=torch.float32)
        dbias = torch.zeros_like(delta_bias) if has_bias else u
        cfg = ctx.scan_cfg
        sdo_b, sdo_c = dout.stride(0), dout.stride(1)
        grid = (triton.cdiv(C, cfg[0]), batch, 1)
        key = ("bwd", _dev(), batch, C, L, u.dtype, delta.dtype, A.dtype, B.dtype,
               bias.dtype, has_bias, ctx.delta_softplus, strideB, sdo_b, sdo_c, cfg,
               u.data_ptr() & 15 == 0, delta.data_ptr() & 15 == 0, A.data_ptr() & 15 == 0,
               B.data_ptr() & 15 == 0, bias.data_ptr() & 15 == 0, dout.data_ptr() & 15 == 0,
               du.data_ptr() & 15 == 0, ddelta.data_ptr() & 15 == 0, dA.data_ptr() & 15 == 0,
               dB.data_ptr() & 15 == 0)
        runner = _RUNNER_CACHE.get(key)
        if runner is None:
            compiled = _bwd_compile(u, delta, A, B, bias, dout, out, du, ddelta,
                                    dA, dB, dbias, C, L, strideB, sdo_b, sdo_c,
                                    has_bias, ctx.delta_softplus, cfg, batch)
            runner = _fast_runner(compiled, grid)
            _RUNNER_CACHE[key] = runner if runner is not None else False
        if runner is not False:
            runner(u, delta, A, B, bias, dout, out, du, ddelta, dA, dB, dbias,
                   C, L, strideB, sdo_b, sdo_c,
                   stream=torch.cuda.current_stream().cuda_stream)
        else:                                                # pragma: no cover
            tail_len, even_c = _tile_params(C, L, cfg)
            _ssm_bwd_kernel[grid](
                u, delta, A, B, bias, dout, out, du, ddelta, dA, dB, dbias,
                C, L, strideB, sdo_b, sdo_c,
                HAS_BIAS=has_bias, SOFTPLUS=ctx.delta_softplus,
                BLOCK_C=cfg[0], SCAN_LEN=cfg[1], TAIL_LEN=tail_len, EVEN_C=even_c,
                num_warps=cfg[2], num_stages=cfg[3])

        dB = dB.to(B.dtype).squeeze(1) if ctx.squeeze_B else dB.to(B.dtype)
        return (du, ddelta, dA, dB,
                None, None,
                dbias if has_bias else None,
                None, None, None)


def triton_scan_fn(u, delta, A, B, D=None, z=None, delta_bias=None,
                   delta_softplus=False, return_last_state=False):
    """Signature-compatible replacement for `selective_scan_state_fn`.

    When autograd cannot possibly need a graph (inference, or no input requires
    grad) the raw forward is called directly, which skips the
    autograd.Function dispatch (~25-30us per call at these sizes).
    """
    if D is None and z is None and not return_last_state:
        needs_grad = torch.is_grad_enabled() and (
            u.requires_grad or delta.requires_grad or A.requires_grad
            or B.requires_grad or (delta_bias is not None and delta_bias.requires_grad))
        if not needs_grad:
            return triton_selective_scan(u, delta, A, B, delta_bias, delta_softplus)
    return SelectiveScanTritonFn.apply(u, delta, A, B, D, z, delta_bias,
                                       delta_softplus, return_last_state)
