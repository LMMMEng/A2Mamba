"""Neighbourhood attention (NA2D) in Triton: qk+softmax, and av.

Replaces `natten.functional.na2d_qk` + `torch.softmax` + `na2d_av`, which cost
50-77 us of *host* time per call (4 calls per block) because natten dispatches a
cutlass kernel per tile and wraps it in an autograd Function.  These kernels work
directly on A2Mamba's (B, heads, H, W, d) layouts, so the rearrange/chunk/cat
chains around natten disappear as well.

Semantics, reverse-engineered from natten 0.17 (tests/test_na.py checks all of it
against natten on the model's real window/dilation/shape combinations):

  * The window is *never* masked: it slides to stay inside the image, in whole
    steps of the dilation, on the query's own sublattice:
        hi = size - 1 - (K - 1) * d
        j  = clamp(K // 2, ceil((p - hi) / d), p // d)
        start = p - j * d ,  taps = start + k * d,  k = 0 .. K - 1
  * rpb is indexed by the neighbour's displacement in dilation steps,
        rel = (start + k * d - p) / d + K - 1 = k - j + K - 1
    (at d = 1 this is just the relative displacement).

Shape and batch are *runtime* arguments: one binary serves every resolution and
batch size (only the window, dilation and dtype are compiled in), which keeps the
first-call compile cost to four kernels per model.

Backward (training): `NAQK` / `NAV` / `NAQKAV` are autograd Functions whose
gradients come from two atomics-free kernels -- a query-centric gather (dq, the
softmax backward ds, dattn) and a key-centric scatter (dk, dv, drpb) in which every
key gathers the queries whose window contains it (p = n + o*d, tap k = j(p) - o).
"""
import torch
import triton
import triton.language as tl

from .fused_launcher import aligned, plan_fast

_UNROLL = 8          # taps in flight per rolled iteration
_BHW = 32            # pixels per program
_WARPS = 4


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


@triton.jit
def _start_steps(p, size, K: tl.constexpr, d: tl.constexpr):
    """Window slide (in dilation steps) that keeps the window full and in bounds."""
    hi = size - 1 - (K - 1) * d
    jmin = tl.where(p <= hi, 0, (p - hi + d - 1) // d)
    return tl.minimum(tl.maximum(K // 2, jmin), p // d)


@triton.jit
def _na_qk(Q, K, RPB, OUT, H, W, HW, NH: tl.constexpr,
           D: tl.constexpr, BD: tl.constexpr, BHW: tl.constexpr,
           KH: tl.constexpr, KW: tl.constexpr, DH: tl.constexpr, DW: tl.constexpr,
           K2: tl.constexpr, K2P: tl.constexpr, HAS_RPB: tl.constexpr,
           RPH: tl.constexpr, RPW: tl.constexpr, UNROLL: tl.constexpr):
    """softmax_t(q . k_shift + rpb) for one branch, natten's window semantics.

    A [BHW, K2P] fp32 tile holds the scores so the softmax closes in registers; the
    alternative (writing each tap straight out and normalising in the av pass) was
    measured 4% slower end to end because of the per-tap strided stores.
    """
    pid = tl.program_id(0)
    tiles = tl.cdiv(HW, BHW)
    b = pid // (NH * tiles)
    h = (pid // tiles) % NH
    hw1 = (pid % tiles) * BHW + tl.arange(0, BHW)
    ok = hw1 < HW
    hw = tl.where(ok, hw1, 0)
    y = hw // W
    x = hw % W
    c = tl.arange(0, BD)
    cm = c < D
    qbase = (b * NH + h) * HW
    q = tl.load(Q + (qbase + hw)[:, None] * D + c[None, :], mask=ok[:, None] & cm[None, :],
                other=0.0)
    jh = _start_steps(y, H, KH, DH)
    jw = _start_steps(x, W, KW, DW)
    sy = y - jh * DH
    sx = x - jw * DW
    taps = tl.arange(0, K2P)
    acc = tl.zeros([BHW, K2P], dtype=tl.float32)
    # taps in chunks: the loads of a chunk are independent, so a chunk of 8 keeps
    # enough memory-level parallelism without unrolling all K*K taps (~20 s of
    # compile time for an 11x11 window)
    for t0 in range(0, K2, UNROLL):
        for dt in tl.static_range(UNROLL):
            t = t0 + dt
            m = ok & (t < K2)
            tc = tl.where(t < K2, t, 0)
            kh = tc // KW
            kw = tc % KW
            koff = (qbase + (sy + kh * DH) * W + (sx + kw * DW))[:, None]
            k = tl.load(K + koff * D + c[None, :], mask=m[:, None] & cm[None, :], other=0.0)
            v = tl.sum(q.to(tl.float32) * k.to(tl.float32), 1)
            if HAS_RPB:
                rh = kh - jh + KH - 1
                rw = kw - jw + KW - 1
                v = v + tl.load(RPB + (h * RPH + rh) * RPW + rw, mask=m, other=0.0).to(tl.float32)
            acc = tl.where((taps == t)[None, :], v[:, None], acc)
    acc = tl.where((taps < K2)[None, :], acc, -float('inf'))   # padded taps stay out
    mx = tl.max(acc, 1)
    e = tl.exp(acc - mx[:, None])
    sp = tl.sum(e, 1)
    pr = e / tl.where(sp > 0, sp, 1.0)[:, None]
    tl.store(OUT + (qbase + hw)[:, None] * K2 + taps[None, :], pr,
             mask=ok[:, None] & (taps < K2)[None, :])


@triton.jit
def _na_av(ATT, V, V2, OUT, H, W, HW, NH: tl.constexpr,
           D: tl.constexpr, BD: tl.constexpr, BHW: tl.constexpr,
           KH: tl.constexpr, KW: tl.constexpr, DH: tl.constexpr, DW: tl.constexpr,
           K2: tl.constexpr, UNROLL: tl.constexpr, HAS_V2: tl.constexpr,
           OUT_MODE: tl.constexpr, BR: tl.constexpr, V2_PACKED: tl.constexpr):
    """sum_t attn[..., t] * (v + v_add)_shifted, written straight into the target layout."""
    pid = tl.program_id(0)
    tiles = tl.cdiv(HW, BHW)
    b = pid // (NH * tiles)
    h = (pid // tiles) % NH
    hw1 = (pid % tiles) * BHW + tl.arange(0, BHW)
    ok = hw1 < HW
    hw = tl.where(ok, hw1, 0)
    y = hw // W
    x = hw % W
    c = tl.arange(0, BD)
    cm = c < D
    base = (b * NH + h) * HW
    acc = tl.zeros([BHW, BD], dtype=tl.float32)
    jh = _start_steps(y, H, KH, DH)
    jw = _start_steps(x, W, KW, DW)
    sy = y - jh * DH
    sx = x - jw * DW
    for t0 in range(0, K2, UNROLL):
        for dt in tl.static_range(UNROLL):
            t = t0 + dt
            m = ok & (t < K2)
            tc = tl.where(t < K2, t, 0)
            kh = tc // KW
            kw = tc % KW
            # per-tap 1-D load: a K2-contiguous tile needs a [1, K2] bool mask, and
            # triton 2.3.1 miscompiles narrow bool broadcasts (duplicating column
            # pairs), which silently reads the neighbouring pixel's scores
            a = tl.load(ATT + (base + hw) * K2 + t, mask=m, other=0.0)
            voff = (base + (sy + kh * DH) * W + (sx + kw * DW))[:, None] * D + c[None, :]
            v = tl.load(V + voff, mask=m[:, None] & cm[None, :], other=0.0).to(tl.float32)
            if HAS_V2:
                if V2_PACKED:
                    # the addend is this buffer's branch-0 region, already written by
                    # the previous launch; it is read at the same *shifted* neighbour
                    hw2 = (sy + kh * DH) * W + (sx + kw * DW)
                    v2off = (((b.to(tl.int64) * 2 * NH + h) * D + c.to(tl.int64))[None, :]
                             * HW + hw2[:, None])
                    v += tl.load(V2 + v2off, mask=m[:, None] & cm[None, :], other=0.0).to(tl.float32)
                else:
                    v += tl.load(V2 + voff, mask=m[:, None] & cm[None, :], other=0.0).to(tl.float32)
            acc += a.to(tl.float32)[:, None] * v
    if OUT_MODE == 0:                       # (B, nh, H*W, d)
        dst = (base + hw)[:, None] * D + c[None, :]
        msk = ok[:, None] & cm[None, :]
    elif OUT_MODE == 1:                     # (B, 2*nh*d, H*W): branch-major channels
        ch = (b.to(tl.int64) * 2 * NH + BR * NH) * D + h * D + c.to(tl.int64)
        dst = ch[None, :] * HW + hw[:, None]
        msk = ok[:, None] & cm[None, :]
    else:                                   # (B, 2*nh, d, H*W): state_fusion's layout
        ch = (b.to(tl.int64) * 2 * NH + BR * NH + h) * D + c.to(tl.int64)
        dst = ch[None, :] * HW + hw[:, None]
        msk = ok[:, None] & cm[None, :]
    tl.store(OUT + dst, acc, mask=msk)


@triton.jit
def _na_bwd_gather(K, V, ATT, DATT, DOUT, DQ, DATOUT, DS, H, W, HW,
                   NH: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, BHW: tl.constexpr,
                   KH: tl.constexpr, KW: tl.constexpr, DH: tl.constexpr, DW: tl.constexpr,
                   K2: tl.constexpr, UNROLL: tl.constexpr, DO_QK: tl.constexpr,
                   DO_AV: tl.constexpr):
    """Query-centric part of the backward, no atomics.

    DO_AV: dattn from the value phase (stored to DATOUT).  DO_QK: the softmax
    backward ds (stored to DS for the scatter pass) and dq; when both are set the
    av phase belongs to the same Function, so its dattn is added to the incoming
    one before the softmax backward.
    """
    pid = tl.program_id(0)
    tiles = tl.cdiv(HW, BHW)
    b = pid // (NH * tiles)
    h = (pid // tiles) % NH
    hw1 = (pid % tiles) * BHW + tl.arange(0, BHW)
    ok = hw1 < HW
    hw = tl.where(ok, hw1, 0)
    y = hw // W
    x = hw % W
    c = tl.arange(0, BD)
    cm = c < D
    base = (b * NH + h) * HW
    row1 = base + hw
    row = row1[:, None]
    lmask = ok[:, None] & cm[None, :]
    if DO_AV:
        dout = tl.load(DOUT + row * D + c[None, :], mask=lmask, other=0.0).to(tl.float32)
    jh = _start_steps(y, H, KH, DH)
    jw = _start_steps(x, W, KW, DW)
    sy = y - jh * DH
    sx = x - jw * DW
    s = tl.zeros([BHW], dtype=tl.float32)
    # every attention load below is per tap: a [1, K2] bool mask on a wide tile is
    # miscompiled by triton 2.3.1 (narrow bool broadcasts duplicate column pairs)
    if DO_AV:                                   # pass 1: dattn, and sum(dattn_total * attn)
        for t0 in range(0, K2, UNROLL):
            for dt in tl.static_range(UNROLL):
                t = t0 + dt
                mm = ok & (t < K2)
                tc = tl.where(t < K2, t, 0)
                kh = tc // KW
                kw = tc % KW
                noff = (base + (sy + kh * DH) * W + (sx + kw * DW))[:, None]
                v = tl.load(V + noff * D + c[None, :], mask=mm[:, None] & cm[None, :], other=0.0).to(tl.float32)
                da = tl.sum(dout * v, 1)
                tl.store(DATOUT + row1 * K2 + t, da.to(DATOUT.dtype.element_ty), mask=mm)
                if DO_QK:
                    a_t = tl.load(ATT + row1 * K2 + t, mask=mm, other=0.0).to(tl.float32)
                    d_t = tl.load(DATT + row1 * K2 + t, mask=mm, other=0.0).to(tl.float32)
                    s += (d_t + da) * a_t
    elif DO_QK:                                 # pass 1: sum(datt * attn)
        for t0 in range(0, K2, UNROLL):
            for dt in tl.static_range(UNROLL):
                t = t0 + dt
                mm = ok & (t < K2)
                a_t = tl.load(ATT + row1 * K2 + t, mask=mm, other=0.0).to(tl.float32)
                d_t = tl.load(DATT + row1 * K2 + t, mask=mm, other=0.0).to(tl.float32)
                s += d_t * a_t
    if DO_QK:                                   # pass 2: ds and dq
        dq = tl.zeros([BHW, BD], dtype=tl.float32)
        for t0 in range(0, K2, UNROLL):
            for dt in tl.static_range(UNROLL):
                t = t0 + dt
                mm = ok & (t < K2)
                tc = tl.where(t < K2, t, 0)
                kh = tc // KW
                kw = tc % KW
                noff = (base + (sy + kh * DH) * W + (sx + kw * DW))[:, None]
                a_t = tl.load(ATT + row1 * K2 + t, mask=mm, other=0.0).to(tl.float32)
                d_t = tl.load(DATT + row1 * K2 + t, mask=mm, other=0.0).to(tl.float32)
                if DO_AV:
                    d_t += tl.load(DATOUT + row1 * K2 + t, mask=mm, other=0.0).to(tl.float32)
                ds_t = a_t * (d_t - s)
                tl.store(DS + row1 * K2 + t, ds_t, mask=mm)
                k = tl.load(K + noff * D + c[None, :], mask=mm[:, None] & cm[None, :], other=0.0).to(tl.float32)
                dq += ds_t[:, None] * k
        tl.store(DQ + row * D + c[None, :], dq.to(DQ.dtype.element_ty), mask=lmask)


@triton.jit
def _na_bwd_scatter(Q, DOUT, ATT, DS, DK, DV, DRPB, H, W, HW,
                    NH: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, BHW: tl.constexpr,
                    KH: tl.constexpr, KW: tl.constexpr, DH: tl.constexpr, DW: tl.constexpr,
                    K2: tl.constexpr, RHP: tl.constexpr,
                    DO_QK: tl.constexpr, DO_AV: tl.constexpr, HAS_RPB: tl.constexpr):
    """Key-centric part of the backward, no atomics: every key gathers the queries
    whose window contains it.  A key n is reached by p = n + o*d with o = j(p) - k
    (o in [-(K-1), K-1]^2), tap k = j(p) - o; the relative-position index of that
    pair is (K-1-o), so drpb reduces to one add per (rh, rw) per program."""
    pid = tl.program_id(0)
    tiles = tl.cdiv(HW, BHW)
    b = pid // (NH * tiles)
    h = (pid // tiles) % NH
    hw1 = (pid % tiles) * BHW + tl.arange(0, BHW)
    ok = hw1 < HW
    hw = tl.where(ok, hw1, 0)
    y = hw // W
    x = hw % W
    c = tl.arange(0, BD)
    cm = c < D
    base = (b * NH + h) * HW
    row = (base + hw)[:, None]
    RH: tl.constexpr = 2 * KH - 1
    RW: tl.constexpr = 2 * KW - 1
    dk = tl.zeros([BHW, BD], dtype=tl.float32)
    dv = tl.zeros([BHW, BD], dtype=tl.float32)
    ro = tl.arange(0, RHP)
    racc = tl.zeros([RHP], dtype=tl.float32)
    ylo = tl.min(tl.where(ok, y, H), 0)
    yhi = tl.max(tl.where(ok, y, 0), 0)
    xlo = tl.min(tl.where(ok, x, W), 0)
    xhi = tl.max(tl.where(ok, x, 0), 0)
    oj_lo = tl.maximum(-(KH - 1), -(yhi // DH))      # p = n + o*d must stay in the map
    oj_hi = tl.minimum(KH - 1, (H - 1 - ylo) // DH)
    ow_lo = tl.maximum(-(KW - 1), -(xhi // DW))
    ow_hi = tl.minimum(KW - 1, (W - 1 - xlo) // DW)
    for oj in range(oj_lo, oj_hi + 1):
        for ow in range(ow_lo, ow_hi + 1):
            o = (oj + KH - 1) * RW + (ow + KW - 1)
            py = y + oj * DH
            px = x + ow * DW
            inb = ok & (o < RH * RW) & (py >= 0) & (py < H) & (px >= 0) & (px < W)
            pyc = tl.where(inb, py, 0)
            pxc = tl.where(inb, px, 0)
            kh = _start_steps(pyc, H, KH, DH) - oj
            kw = _start_steps(pxc, W, KW, DW) - ow
            valid = inb & (kh >= 0) & (kh < KH) & (kw >= 0) & (kw < KW)
            pflat = base + pyc * W + pxc
            t = tl.where(valid, kh * KW + kw, 0)
            msk = valid[:, None] & cm[None, :]
            if DO_QK:
                ds_t = tl.load(DS + pflat * K2 + t, mask=valid, other=0.0).to(tl.float32)
                qv = tl.load(Q + pflat[:, None] * D + c[None, :], mask=msk, other=0.0).to(tl.float32)
                dk += ds_t[:, None] * qv
                if HAS_RPB:                  # rel index (K-1-oj, K-1-ow) = flattened RH*RW-1-o
                    racc += tl.where(ro == RH * RW - 1 - o, tl.sum(ds_t, 0), 0.0)
            if DO_AV:
                a_t = tl.load(ATT + pflat * K2 + t, mask=valid, other=0.0).to(tl.float32)
                dov = tl.load(DOUT + pflat[:, None] * D + c[None, :], mask=msk, other=0.0).to(tl.float32)
                dv += a_t[:, None] * dov
    lmask = ok[:, None] & cm[None, :]
    if DO_QK:
        tl.store(DK + row * D + c[None, :], dk.to(DK.dtype.element_ty), mask=lmask)
        if HAS_RPB:
            tl.atomic_add(DRPB + h * RH * RW + ro, racc, mask=ro < RH * RW)
    if DO_AV:
        tl.store(DV + row * D + c[None, :], dv.to(DV.dtype.element_ty), mask=lmask)


def _na_qk_run(q, k, rpb, window, dilation):
    """softmax_t(q . k_shift + rpb), out (B, nh, H, W, kh*kw); returns (out, q, k, rpb used)."""
    B, NH, H, W, D = q.shape
    q = aligned(q.contiguous())
    k = aligned(k.contiguous())
    rpb = aligned(rpb.contiguous()) if rpb is not None else None
    kh, kw = window
    dh, dw = dilation
    assert kh * dh <= H and kw * dw <= W, (
        f'window*dilation ({kh}x{dh}, {kw}x{dw}) exceeds the {H}x{W} map; natten '
        f'rejects this too, the sliding-window rule is undefined there')
    HW = H * W
    assert rpb is None or rpb.shape[0] == NH, (
        f'rpb has {rpb.shape[0]} heads, the query has {NH}; natten rejects a '
        f'mismatch too, the kernel indexes the table per head')
    out = torch.empty((B, NH, H, W, kh * kw), dtype=q.dtype, device=q.device)
    bhw = _BHW
    r = rpb if rpb is not None else q
    args = (q, k, r, out, H, W, HW)
    grid = (B * NH * triton.cdiv(HW, bhw),)
    plan_fast(_na_qk, ('qk', B, NH, H, W, D, kh, kw, dh, dw, q.device.index, q.dtype, r.dtype,
                       rpb is not None),
              grid, args, num_warps=_WARPS, NH=NH, D=D, BD=_next_pow2(D), BHW=bhw,
              KH=kh, KW=kw, DH=dh, DW=dw, K2=kh * kw, K2P=_next_pow2(kh * kw),
              HAS_RPB=rpb is not None, RPH=2 * kh - 1, RPW=2 * kw - 1,
              UNROLL=_UNROLL)(args)
    return out, q, k, rpb


def _na_grad(q, k, v, attn, datt, dout, window, dilation, has_rpb, need_q, need_k, need_v,
             need_rpb, fused_av, rpb_dtype=None):
    """Gradients of attn = softmax(q.k + rpb) and (if fused_av) out = attn @ v, in two
    atomics-free kernels: a query-centric gather (dq, ds, dattn) and a key-centric
    scatter (dk, dv, drpb).  Returns dq, dk, dv, drpb, dattn."""
    B, NH, H, W, D = q.shape
    kh, kw = window
    dh, dw = dilation
    HW = H * W
    do_qk = need_q or need_k or need_rpb
    datt = datt.contiguous() if datt is not None else (
        torch.zeros_like(attn) if do_qk else attn)
    dout = dout.contiguous() if dout is not None else q
    v = v if v is not None else q
    assert v.shape[-1] == D and v.shape[2:4] == (H, W), (
        f'value {tuple(v.shape)} must be (B, NH, H, W, {D}) for the gradient kernels')
    # the kernels store these unconditionally, so the buffers must exist even when
    # the corresponding gradient is not requested (returning `q` would be overwritten)
    dq = torch.empty_like(q) if do_qk else q
    ds = torch.empty(attn.shape, dtype=torch.float32, device=q.device) if do_qk else attn
    datout = torch.empty_like(attn) if fused_av else attn
    dk = torch.empty_like(k) if do_qk else q
    dv = torch.empty_like(v) if fused_av else q
    # the scatter kernel stores drpb unconditionally: the buffer must always have
    # its full shape (a 1-element placeholder would be written out of bounds)
    drpb = torch.zeros((NH, 2 * kh - 1, 2 * kw - 1), dtype=torch.float32,
                       device=q.device) if need_rpb else torch.empty(
                           (NH, 2 * kh - 1, 2 * kw - 1), dtype=torch.float32,
                           device=q.device)
    bhw = _BHW
    grid = (B * NH * triton.cdiv(HW, bhw),)
    if do_qk or fused_av:
        args = (k, v, attn, datt, dout, dq, datout, ds, H, W, HW)
        plan_fast(_na_bwd_gather, ('nabg', B, NH, H, W, D, kh, kw, dh, dw, q.device.index, q.dtype,
                                   attn.dtype, do_qk, fused_av),
                  grid, args, num_warps=_WARPS, NH=NH, D=D, BD=_next_pow2(D),
                  BHW=bhw, KH=kh, KW=kw, DH=dh, DW=dw, K2=kh * kw, UNROLL=_UNROLL,
                  DO_QK=do_qk, DO_AV=fused_av)(args)
        args = (q, dout, attn, ds, dk, dv, drpb, H, W, HW)
        plan_fast(_na_bwd_scatter, ('nabs', B, NH, H, W, D, kh, kw, dh, dw, q.device.index, q.dtype,
                                    attn.dtype, ds.dtype, do_qk, fused_av, has_rpb),
                  grid, args, num_warps=_WARPS, NH=NH, D=D, BD=_next_pow2(D),
                  BHW=bhw, KH=kh, KW=kw, DH=dh, DW=dw, K2=kh * kw,
                  RHP=_next_pow2((2 * kh - 1) * (2 * kw - 1)),
                  DO_QK=do_qk, DO_AV=fused_av, HAS_RPB=has_rpb)(args)
    return (dq if need_q else None, dk if need_k else None, dv if (fused_av and need_v) else None,
            drpb.to(rpb_dtype if rpb_dtype is not None else q.dtype)
            if need_rpb else None, datout if fused_av else None)


class NAQK(torch.autograd.Function):
    """softmax(q . k_shift + rpb) with its gradients (dq, dk, drpb) in Triton."""

    @staticmethod
    def forward(ctx, q, k, rpb, window, dilation):
        attn, q_, k_, _ = _na_qk_run(q, k, rpb, window, dilation)
        ctx.save_for_backward(q_, k_, attn)
        ctx.meta = (window, dilation, rpb is not None,
                    rpb.dtype if rpb is not None else None)
        return attn

    @staticmethod
    def backward(ctx, datt):
        q, k, attn = ctx.saved_tensors
        window, dilation, has_rpb, rpb_dtype = ctx.meta
        nq, nk, nr = ctx.needs_input_grad[:3]
        dq, dk, _, drpb, _ = _na_grad(q, k, None, attn, datt, None, window, dilation, has_rpb,
                                      nq, nk, False, nr, fused_av=False,
                                      rpb_dtype=rpb_dtype)
        return dq, dk, drpb, None, None


class NAQKAV(torch.autograd.Function):
    """attn = softmax(q . k_shift + rpb) and out = attn @ v in one autograd node."""

    @staticmethod
    def forward(ctx, q, k, v, rpb, window, dilation):
        attn, q_, k_, _ = _na_qk_run(q, k, rpb, window, dilation)
        v_ = v.contiguous()
        out = torch.empty_like(v_)
        _na_av_run(attn, v_, out, window, dilation)
        ctx.save_for_backward(q_, k_, v_, attn)
        ctx.meta = (window, dilation, rpb is not None,
                    rpb.dtype if rpb is not None else None)
        return attn, out

    @staticmethod
    def backward(ctx, datt, dout):
        q, k, v, attn = ctx.saved_tensors
        window, dilation, has_rpb, rpb_dtype = ctx.meta
        dq, dk, dv, drpb, _ = _na_grad(q, k, v, attn, datt, dout, window, dilation, has_rpb,
                                       *ctx.needs_input_grad[:4], fused_av=True,
                                       rpb_dtype=rpb_dtype)
        return dq, dk, dv, drpb, None, None


def na_qk_av(q, k, v, window, dilation, rpb=None):
    """(attn, attn @ v) for the (B, nh, H, W, d) layouts; one autograd node under grad."""
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad
                                    or (rpb is not None and rpb.requires_grad)):
        return NAQKAV.apply(q, k, v, rpb, window, dilation)
    attn = na_qk_scores(q, k, window, dilation, rpb)
    return attn, na_av(attn, v, window, dilation)


def na_qk_scores(q, k, window, dilation, rpb=None):
    """softmax_t(q . k_shift + rpb), out (B, nh, H, W, kh*kw): natten's semantics.

    (The name is historical: the kernel returns the normalised attention, not the
    raw scores.)  Under autograd the Triton backward (dq, dk, drpb) is used.
    """
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad
                                    or (rpb is not None and rpb.requires_grad)):
        return NAQK.apply(q, k, rpb, window, dilation)
    return _na_qk_run(q, k, rpb, window, dilation)[0]


def _na_av_run(attn, v, out, window, dilation, v_add=None, mode=0, branch=0,
               packed_add=False):
    B, NH, H, W, D = v.shape
    if not v.is_contiguous():
        v = v.contiguous()
    if v_add is not None and not packed_add and not v_add.is_contiguous():
        v_add = v_add.contiguous()
    if not attn.is_contiguous():
        attn = attn.contiguous()
    attn = aligned(attn)
    v = aligned(v)
    if out.data_ptr() & 15 or not out.is_contiguous():
        raise ValueError("NA output must be contiguous and 16-byte aligned")
    kh, kw = window
    dh, dw = dilation
    assert kh * dh <= H and kw * dw <= W, (
        f'window*dilation ({kh}x{dh}, {kw}x{dw}) exceeds the {H}x{W} map')
    HW = H * W
    bhw = _BHW
    v2 = v_add if v_add is not None else v
    args = (attn, v, v2, out, H, W, HW)
    grid = (B * NH * triton.cdiv(HW, bhw),)
    plan_fast(_na_av, ('av', B, NH, H, W, D, kh, kw, dh, dw, v.device.index, attn.dtype, v.dtype,
                       v2.dtype, mode, branch, v_add is not None, packed_add),
              grid, args, num_warps=_WARPS, NH=NH, D=D, BD=_next_pow2(D), BHW=bhw,
              KH=kh, KW=kw, DH=dh, DW=dw, K2=kh * kw, UNROLL=_UNROLL,
              HAS_V2=v_add is not None, OUT_MODE=mode, BR=branch,
              V2_PACKED=packed_add)(args)
    return out


class NAV(torch.autograd.Function):
    """sum_t attn[..., t] * v_shifted with its gradients (dattn, dv) in Triton."""

    @staticmethod
    def forward(ctx, attn, v, window, dilation):
        attn = attn.contiguous()
        v = v.contiguous()
        out = torch.empty(tuple(v.shape), dtype=v.dtype, device=v.device)
        _na_av_run(attn, v, out, window, dilation)
        ctx.save_for_backward(attn, v)
        ctx.meta = (window, dilation)
        return out

    @staticmethod
    def backward(ctx, dout):
        attn, v = ctx.saved_tensors
        window, dilation = ctx.meta
        need_attn, need_v = ctx.needs_input_grad[:2]
        _, _, dv, _, dattn = _na_grad(v, v, v, attn, None, dout, window, dilation, False,
                                      False, False, need_v, False, fused_av=True)
        return dattn if need_attn else None, dv, None, None


def na_av(attn, v, window, dilation, v_add=None):
    """sum_t attn[..., t] * (v+v_add)_shifted, out (B, nh, H, W, d), natten semantics.

    The output is allocated dense even when `v` is a strided view: `empty_like`
    would copy the input's strides and the kernel writes flat.  Under autograd the
    Triton backward (dattn, dv) is used; the fused `v_add` is inference only.
    """
    if torch.is_grad_enabled() and (attn.requires_grad or v.requires_grad):
        assert v_add is None, 'v_add is fused into the forward only; add it before the call'
        return NAV.apply(attn, v, window, dilation)
    out = torch.empty(tuple(v.shape), dtype=v.dtype, device=v.device)
    return _na_av_run(attn, v, out, window, dilation, v_add)


def na_av_packed_chw(attn, v, out, branch, window, dilation, v_add=None,
                     packed_add=False):
    """Write one branch of (B, 2*nh*d, H, W) = cat(branches, dim=1) + `b n h w d -> b (n d) h w`.

    With packed_add, `v_add` is the same buffer's branch-0 region (read in place).
    """
    return _na_av_run(attn, v, out, window, dilation, v_add, mode=1, branch=branch,
                      packed_add=packed_add)


def na_av_packed_ncd(attn, v, out, branch, window, dilation, v_add=None):
    """Write one branch of (B, 2*nh, d, hw) = cat(branches, dim=1) + `b n h w d -> b n d (h w)`."""
    return _na_av_run(attn, v, out, window, dilation, v_add, mode=2, branch=branch)
