"""Fused LayerNorm over the channel dim of an NCHW tensor.

    u = x + r_pre
    y = (LN(u) * w + b + r_post) * gate            # fused_layernorm  (fwd + bwd)

and the inference-only double normalisation of the mixer tail

    y = LN((LN(x) * w + b + r_post) * gate) * pw + pb   # fused_ln_gate_ln (fwd)

replaces  permute -> LayerNorm -> permute -> contiguous  (two full copies per
normalisation in the original LayerNorm2d) plus the separate residual / gate
kernels.  The gate is a full tensor; with gate_mode=2 it is the pre-activation
of SiLU (the SiLU is applied inside this kernel).

One program owns a (all channels) x (BLOCK_HW pixels) tile, which matches the
NCHW storage: every channel row of the tile is a contiguous run of pixels.
The backward program walks several tiles so that the dgamma / dbeta partial
sums are accumulated in registers and added once per program.
"""
import torch
import triton
import triton.language as tl

from .fused_launcher import plan_fast


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


@triton.jit
def _silu(x):
    return x / (1.0 + tl.exp(-x))


@triton.jit
def _silu_grad(x):
    s = 1.0 / (1.0 + tl.exp(-x))
    return s * (1.0 + x * (1.0 - s))


@triton.jit
def _ln_fwd(X, RP, RO, G, W, Bi, Y, MEAN, RSTD, eps,
            HW: tl.constexpr, NT: tl.constexpr, C: tl.constexpr,
            BC: tl.constexpr, BH: tl.constexpr, TPS: tl.constexpr,
            PRE_R: tl.constexpr, POST_R: tl.constexpr, GATE: tl.constexpr):
    pid = tl.program_id(0)
    ppg = (NT + TPS - 1) // TPS          # programs per batch element
    b = pid // ppg
    t0 = (pid % ppg) * TPS
    base = b * C * HW
    c = tl.arange(0, BC)
    cm = c < C
    w = tl.load(W + c, mask=cm, other=0.0)
    bi = tl.load(Bi + c, mask=cm, other=0.0)
    for k in range(0, TPS):
        ti = t0 + k
        if ti < NT:
            hw = ti * BH + tl.arange(0, BH)
            m = hw < HW
            msk = cm[:, None] & m[None, :]
            offs = base + c[:, None] * HW + hw[None, :]
            x = tl.load(X + offs, mask=msk, other=0.0).to(tl.float32)
            if PRE_R:
                x += tl.load(RP + offs, mask=msk, other=0.0).to(tl.float32)
            mean = tl.sum(tl.where(msk, x, 0.0), 0) / C
            xc = tl.where(msk, x - mean[None, :], 0.0)
            rstd = 1.0 / tl.sqrt(tl.sum(xc * xc, 0) / C + eps)
            y = xc * rstd[None, :] * w[:, None] + bi[:, None]
            if POST_R:
                y += tl.load(RO + offs, mask=msk, other=0.0).to(tl.float32)
            if GATE == 1:
                y *= tl.load(G + offs, mask=msk, other=0.0).to(tl.float32)
            if GATE == 2:
                y *= _silu(tl.load(G + offs, mask=msk, other=0.0).to(tl.float32))
            tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=msk)
            tl.store(MEAN + b * HW + hw, mean, mask=m)
            tl.store(RSTD + b * HW + hw, rstd, mask=m)


@triton.jit
def _ln_bwd(DY, X, RP, RO, G, W, Bi, DX, DRP, DRO, DG, DW, DB, MEAN, RSTD,
            HW: tl.constexpr, NT: tl.constexpr, C: tl.constexpr,
            BC: tl.constexpr, BH: tl.constexpr, TPS: tl.constexpr,
            PRE_R: tl.constexpr, POST_R: tl.constexpr, GATE: tl.constexpr):
    pid = tl.program_id(0)
    ppg = (NT + TPS - 1) // TPS
    b = pid // ppg
    t0 = (pid % ppg) * TPS
    base = b * C * HW
    c = tl.arange(0, BC)
    cm = c < C
    w = tl.load(W + c, mask=cm, other=0.0)
    bi = tl.load(Bi + c, mask=cm, other=0.0)
    dwa = tl.zeros([BC], dtype=tl.float32)
    dba = tl.zeros([BC], dtype=tl.float32)
    for k in range(0, TPS):
        ti = t0 + k
        if ti < NT:
            hw = ti * BH + tl.arange(0, BH)
            m = hw < HW
            msk = cm[:, None] & m[None, :]
            offs = base + c[:, None] * HW + hw[None, :]
            mean = tl.load(MEAN + b * HW + hw, mask=m, other=0.0)
            rstd = tl.load(RSTD + b * HW + hw, mask=m, other=0.0)
            dy0 = tl.load(DY + offs, mask=msk, other=0.0).to(tl.float32)
            dz = dy0
            if GATE == 1:
                dz = dy0 * tl.load(G + offs, mask=msk, other=0.0).to(tl.float32)
            if GATE == 2:
                dz = dy0 * _silu(tl.load(G + offs, mask=msk, other=0.0).to(tl.float32))
            if POST_R:
                tl.store(DRO + offs, dz.to(DRO.dtype.element_ty), mask=msk)
            x = tl.load(X + offs, mask=msk, other=0.0).to(tl.float32)
            if PRE_R:
                x += tl.load(RP + offs, mask=msk, other=0.0).to(tl.float32)
            xh = (x - mean[None, :]) * rstd[None, :]
            if GATE != 0:
                z = xh * w[:, None] + bi[:, None]
                if POST_R:
                    z += tl.load(RO + offs, mask=msk, other=0.0).to(tl.float32)
                dg = dy0 * z
                if GATE == 2:
                    dg *= _silu_grad(tl.load(G + offs, mask=msk, other=0.0).to(tl.float32))
                tl.store(DG + offs, dg.to(DG.dtype.element_ty), mask=msk)
            dxh = tl.where(msk, dz * w[:, None], 0.0)
            s1 = tl.sum(dxh, 0)
            s2 = tl.sum(dxh * xh, 0)
            du = (dxh - (s1[None, :] + xh * s2[None, :]) / C) * rstd[None, :]
            tl.store(DX + offs, du.to(DX.dtype.element_ty), mask=msk)
            if PRE_R:
                tl.store(DRP + offs, du.to(DRP.dtype.element_ty), mask=msk)
            dz0 = tl.where(msk, dz, 0.0)
            dwa += tl.sum(dz0 * xh, 1)
            dba += tl.sum(dz0, 1)
    tl.atomic_add(DW + c, dwa, mask=cm)
    tl.atomic_add(DB + c, dba, mask=cm)


_BUF = {}

def _buf(name, shape, dtype, device):
    key = (name, tuple(shape), dtype, str(device))
    b = _BUF.get(key)
    if b is None:
        b = torch.empty(shape, dtype=dtype, device=device)
        _BUF[key] = b
    return b


def _plan(_key, jit_fn, grid, args, num_warps, **constexprs):
    # The launcher keys on everything Triton specialises on - dtypes, pointer
    # 16-byte alignment, device, grid, constexprs - so it is the single cache.
    # (A second cache keyed on less silently reused binaries across dtypes and
    # misaligned views; `key` is kept only for readability at the call sites.)
    return plan_fast(jit_fn, _key, grid, args, num_warps=num_warps, **constexprs)


def _ln_cfg(C):
    bc = _next_pow2(C)
    bh = max(4, min(64, 4096 // bc))
    return bc, bh, 4


class FusedLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, r_pre, r_post, gate, weight, bias, eps, out_dtype, gate_mode):
        # the kernels index dense NCHW memory; autograd may hand us strided tensors
        x = x.contiguous()
        if r_pre is not None and not r_pre.is_contiguous():
            r_pre = r_pre.contiguous()
        if r_post is not None and not r_post.is_contiguous():
            r_post = r_post.contiguous()
        if gate is not None and not gate.is_contiguous():
            gate = gate.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        pre = r_pre is not None
        post = r_post is not None
        has_g = gate_mode != 0
        rp = r_pre if pre else x
        ro = r_post if post else x
        g = gate if has_g else x
        y = torch.empty((B, C, H, W), dtype=out_dtype, device=x.device)
        mean = torch.empty((B, HW), dtype=torch.float32, device=x.device)
        rstd = torch.empty((B, HW), dtype=torch.float32, device=x.device)
        bc, bh, nw = _ln_cfg(C)
        nt = triton.cdiv(HW, bh)
        args = (x, rp, ro, g, weight, bias, y, mean, rstd, eps)
        _plan(('ln', x.device.index, B, C, HW, x.dtype, out_dtype, pre, post, gate_mode, weight.dtype,
            bias.dtype, rp.dtype, ro.dtype, g.dtype),
              _ln_fwd, (B * nt,), args, nw,
              HW=HW, NT=nt, C=C, BC=bc, BH=bh, TPS=1, PRE_R=pre, POST_R=post, GATE=gate_mode)(args)
        ctx.save_for_backward(x, rp if pre else None, ro if post else None,
                              g if has_g else None, weight, bias, mean, rstd)
        ctx.meta = (HW, C, pre, post, gate_mode, (bc, bh, nw, nt))
        return y

    @staticmethod
    def backward(ctx, dy):
        x, r_pre, r_post, gate, weight, bias, mean, rstd = ctx.saved_tensors
        HW, C, pre, post, gate_mode, (bc, bh, nw, nt) = ctx.meta
        B = x.shape[0]
        dy = dy.contiguous()
        dx = torch.empty_like(x)
        drp = torch.empty_like(r_pre) if pre else x
        dro = torch.empty_like(r_post) if post else x
        dg = torch.empty_like(gate) if gate_mode else x
        buf = torch.zeros(2 * C, dtype=torch.float32, device=x.device)
        dw, db = buf[:C], buf[C:]
        tps = max(1, min(nt, 8))
        args = (dy, x, r_pre if pre else x, r_post if post else x, gate if gate_mode else x,
                weight, bias, dx, drp, dro, dg, dw, db, mean, rstd)
        plan_fast(_ln_bwd, ('lnbwd', B, C, HW, x.device.index, x.dtype, dy.dtype, weight.dtype,
                            pre, post, gate_mode, nw, tps),
                  (B * triton.cdiv(nt, tps),), args, num_warps=nw, HW=HW, NT=nt, C=C,
                  BC=bc, BH=bh, TPS=tps, PRE_R=pre, POST_R=post, GATE=gate_mode)(args)
        return (dx, drp if pre else None, dro if post else None, dg if gate_mode else None,
                dw.to(weight.dtype), db.to(bias.dtype), None, None, None)


def _ln_forward_nograd(x, r_pre, r_post, gate, weight, bias, eps, out_dtype, gate_mode):
    x = x.contiguous()
    if r_pre is not None and not r_pre.is_contiguous():
        r_pre = r_pre.contiguous()
    if r_post is not None and not r_post.is_contiguous():
        r_post = r_post.contiguous()
    if gate is not None and not gate.is_contiguous():
        gate = gate.contiguous()
    B, C, H, W = x.shape
    HW = H * W
    pre, post, has_g = r_pre is not None, r_post is not None, gate_mode != 0
    rp = r_pre if pre else x
    ro = r_post if post else x
    g = gate if has_g else x
    y = torch.empty((B, C, H, W), dtype=out_dtype, device=x.device)
    mean = _buf('mean', (B, HW), torch.float32, x.device)
    rstd = _buf('rstd', (B, HW), torch.float32, x.device)
    bc, bh, nw = _ln_cfg(C)
    nt = triton.cdiv(HW, bh)
    args = (x, rp, ro, g, weight, bias, y, mean, rstd, eps)
    _plan(('ln', x.device.index, B, C, HW, x.dtype, out_dtype, pre, post, gate_mode, weight.dtype,
            bias.dtype, rp.dtype, ro.dtype, g.dtype),
          _ln_fwd, (B * nt,), args, nw,
          HW=HW, NT=nt, C=C, BC=bc, BH=bh, TPS=1, PRE_R=pre, POST_R=post, GATE=gate_mode)(args)
    return y


def fused_layernorm(x, weight, bias, r_pre=None, r_post=None, gate=None, gate_mode=0,
                    eps=1e-6, out_dtype=None):
    """(LN(x + r_pre) * w + b + r_post) * gate over channels of NCHW x.

    gate_mode: 0 no gate, 1 multiply by `gate`, 2 multiply by SiLU(`gate`).
    Gradients w.r.t. x and r_pre are both returned (the sum is taken by autograd).
    """
    if not torch.is_grad_enabled():          # inference: skip the autograd machinery
        return _ln_forward_nograd(x, r_pre, r_post, gate, weight, bias, eps,
                                  out_dtype or x.dtype, gate_mode)
    return FusedLayerNorm.apply(x, r_pre, r_post, gate, weight, bias, eps,
                                out_dtype or x.dtype, gate_mode)


@triton.jit
def _ln_gate_ln_fwd(X, RP, G, NW, NB, PW, PB, Y, MEAN, RSTD, eps,
                    HW: tl.constexpr, C: tl.constexpr, BC: tl.constexpr, BH: tl.constexpr,
                    GATE: tl.constexpr):
    pid = tl.program_id(0)
    tiles = tl.cdiv(HW, BH)
    b = pid // tiles
    hw = (pid % tiles) * BH + tl.arange(0, BH)
    m = hw < HW
    c = tl.arange(0, BC)
    cm = c < C
    msk = cm[:, None] & m[None, :]
    off = b * C * HW + c[:, None] * HW + hw[None, :]

    x = tl.load(X + off, mask=msk, other=0.0).to(tl.float32)
    mean = tl.sum(tl.where(msk, x, 0.0), 0) / C
    xc = tl.where(msk, x - mean[None, :], 0.0)
    rstd = 1.0 / tl.sqrt(tl.sum(xc * xc, 0) / C + eps)
    nw = tl.load(NW + c, mask=cm, other=0.0)
    nb = tl.load(NB + c, mask=cm, other=0.0)
    z = xc * rstd[None, :] * nw[:, None] + nb[:, None]
    z += tl.load(RP + off, mask=msk, other=0.0).to(tl.float32)
    g = tl.load(G + off, mask=msk, other=0.0).to(tl.float32)
    if GATE == 1:
        z *= g
    elif GATE == 2:
        z *= _silu(g)

    mean2 = tl.sum(tl.where(msk, z, 0.0), 0) / C
    zc = tl.where(msk, z - mean2[None, :], 0.0)
    rstd2 = 1.0 / tl.sqrt(tl.sum(zc * zc, 0) / C + eps)
    pw = tl.load(PW + c, mask=cm, other=0.0)
    pb = tl.load(PB + c, mask=cm, other=0.0)
    out = zc * rstd2[None, :] * pw[:, None] + pb[:, None]
    tl.store(Y + off, out, mask=msk)
    # the second normalisation statistics are the ones a backward would need
    tl.store(MEAN + b * HW + hw, mean2, mask=m)
    tl.store(RSTD + b * HW + hw, rstd2, mask=m)


def fused_ln_gate_ln(x, r_post, gate, norm_w, norm_b, proj_w, proj_b,
                     gate_mode=1, eps=1e-6, _bh=None, _warps=4):
    """out = LN( (LN(x)*norm_w + norm_b + r_post) * gate ) * proj_w + proj_b, fp32.

    Inference only: both normalisations reduce over the same channel axis at the
    same pixel, so the intermediate stays in registers - one launch instead of
    two and one less round trip of the (B, C, H, W) tensor.  Training runs the
    two `fused_layernorm` calls instead (each has a tested backward).
    """
    B, C, H, W = x.shape
    HW = H * W
    x = x.contiguous()
    if not r_post.is_contiguous():
        r_post = r_post.contiguous()
    if not gate.is_contiguous():
        gate = gate.contiguous()
    y = torch.empty((B, C, H, W), dtype=torch.float32, device=x.device)
    bc = _next_pow2(C)
    # keep BC*BH <= 2048: with 4096 the two live [BC,BH] blocks spill for C >= 256
    bh = _bh or max(4, min(64, 2048 // bc))
    warps = _warps if _warps else (4 if bc <= 256 else 8)
    nt = triton.cdiv(HW, bh)
    mean = _buf('lng_mean', (B, HW), torch.float32, x.device)
    rstd = _buf('lng_rstd', (B, HW), torch.float32, x.device)
    args = (x, r_post, gate, norm_w, norm_b, proj_w, proj_b, y, mean, rstd, eps)
    plan_fast(_ln_gate_ln_fwd, ('lng', B, C, HW, x.device.index, x.dtype, r_post.dtype, gate.dtype,
                               bc, bh, gate_mode, warps),
              (B * nt,), args, num_warps=warps,
              HW=HW, C=C, BC=bc, BH=bh, GATE=gate_mode)(args)
    return y
