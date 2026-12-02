"""Two chained LayerNorms of the MASS mixer tail in one kernel.

The reference tail is

    z = LN(x) * norm_w + norm_b + lepe        # fused_layernorm(..., r_post=lepe)
    z = z * gate                              # or z * SiLU(gate)  (gate_mode 1/2)
    out = LN(z) * proj_w + proj_b             # fused_layernorm(..., proj)

Both normalisations reduce over the same channel axis at the same pixel, so one
program can keep the intermediate in registers: one launch instead of two, one
less round trip of a (B, C, H, W) tensor through memory.
"""
import torch
import triton
import triton.language as tl

from .fused_launcher import plan_fast

_BUF = {}


def _buf(name, shape, device):
    key = (name, tuple(shape), str(device))
    b = _BUF.get(key)
    if b is None:
        b = torch.empty(shape, dtype=torch.float32, device=device)
        _BUF[key] = b
    return b


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


@triton.jit
def _silu(x):
    return x / (1.0 + tl.exp(-x))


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
    """out = LN( (LN(x)*norm_w + norm_b + r_post) * gate ) * proj_w + proj_b, fp32."""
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
    mean = _buf('mean', (B, HW), x.device)
    rstd = _buf('rstd', (B, HW), x.device)
    args = (x, r_post, gate, norm_w, norm_b, proj_w, proj_b, y, mean, rstd, eps)
    plan_fast(_ln_gate_ln_fwd, ('lng', B, C, HW, x.device.index, x.dtype, r_post.dtype, gate.dtype,
                               bc, bh, gate_mode, warps),
              (B * nt,), args, num_warps=warps,
              HW=HW, C=C, BC=bc, BH=bh, GATE=gate_mode)(args)
    return y
