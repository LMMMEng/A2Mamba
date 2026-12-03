"""Fused RoPE + head split for the MASS token mixer (inference path).

The reference mixer does, per block:

    q, k, v = rearrange(qkv, 'b (m n c) h w -> m b n h w c', m=3, n=heads)  # copies 3C
    q = theta_shift(q, sin, cos) * scale                                    # ~5 kernels
    k = theta_shift(k, sin, cos)                                            # ~5 kernels
    q1, q2 = torch.chunk(q, 2, dim=1); ...                                  # views

`fused_rope_split` produces the six branch tensors (b, heads/2, H, W, d) the two
neighbourhood branches consume, in one kernel: it reads `qkv` once, applies the
rotation `x*cos + rotate(x)*sin` (with `rotate` the adjacent-channel swap
`(a, b) -> (-b, a)`) and the `scale` factor on q, and writes q1/q2/k1/k2/v1/v2.
The backward is the transposed rotation, `dx_c = dy_c*cos_c - s_c*dy_{c^1}*sin_{c^1}`,
in one kernel as well, so training uses the same op as inference.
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
def _rope_split(QKV, SIN, COS, Q1, Q2, K1, K2, V1, V2,
                HW: tl.constexpr, C: tl.constexpr, HALF: tl.constexpr,
                D: tl.constexpr, BD: tl.constexpr, BHW: tl.constexpr, SCALE: tl.constexpr):
    pid = tl.program_id(0)
    tiles = tl.cdiv(HW, BHW)
    b = pid // (2 * HALF * tiles)          # 2 * HALF == num_heads
    h = (pid // tiles) % (2 * HALF)
    hw1 = (pid % tiles) * BHW + tl.arange(0, BHW)
    c = tl.arange(0, BD)
    ok = hw1 < HW
    msk = ok[:, None] & (c[None, :] < D)
    hw = tl.where(ok, hw1, 0)[:, None]      # clamp masked lanes, then promote to 2-D

    cp = c ^ 1                              # rotation partner inside the head
    sgn = (2.0 * (c % 2) - 1.0)[None, :]    # rotate(x)_c = -x[c+1] (c even), +x[c-1] (c odd)
    so = hw * D + c[None, :]
    sin = tl.load(SIN + so, mask=msk, other=0.0).to(tl.float32)   # out_c uses sin_c
    cos = tl.load(COS + so, mask=msk, other=0.0).to(tl.float32)

    ch = h * D + c[None, :]
    qo = (b * 3 * C + ch) * HW + hw
    q = tl.load(QKV + qo, mask=msk, other=0.0).to(tl.float32)
    k = tl.load(QKV + qo + C * HW, mask=msk, other=0.0).to(tl.float32)
    v = tl.load(QKV + qo + 2 * C * HW, mask=msk, other=0.0).to(tl.float32)
    qp = tl.load(QKV + (b * 3 * C + h * D + cp[None, :]) * HW + hw, mask=msk, other=0.0).to(tl.float32)
    kp = tl.load(QKV + (b * 3 * C + h * D + cp[None, :]) * HW + hw + C * HW, mask=msk, other=0.0).to(tl.float32)

    q = (q * cos + sgn * qp * sin) * SCALE
    k = k * cos + sgn * kp * sin

    ho = h % HALF
    dst = (b * HALF + ho) * HW * D + hw * D + c[None, :]
    first = h < HALF
    tq = Q1.dtype.element_ty
    tv = V1.dtype.element_ty
    tl.store(Q1 + dst, q.to(tq), mask=msk & first)
    tl.store(Q2 + dst, q.to(tq), mask=msk & (h >= HALF))
    tl.store(K1 + dst, k.to(tq), mask=msk & first)
    tl.store(K2 + dst, k.to(tq), mask=msk & (h >= HALF))
    tl.store(V1 + dst, v.to(tv), mask=msk & first)
    tl.store(V2 + dst, v.to(tv), mask=msk & (h >= HALF))


@triton.jit
def _rope_split_bwd(SIN, COS, DQ1, DQ2, DK1, DK2, DV1, DV2, DQKV,
                    HW: tl.constexpr, C: tl.constexpr, HALF: tl.constexpr,
                    D: tl.constexpr, BD: tl.constexpr, BHW: tl.constexpr, SCALE: tl.constexpr):
    """dqkv (B, 3C, H*W) from the six branch gradients (transposed rotation)."""
    pid = tl.program_id(0)
    tiles = tl.cdiv(HW, BHW)
    b = pid // (2 * HALF * tiles)
    h = (pid // tiles) % (2 * HALF)
    hw1 = (pid % tiles) * BHW + tl.arange(0, BHW)
    c = tl.arange(0, BD)
    ok = hw1 < HW
    msk = ok[:, None] & (c[None, :] < D)
    hw = tl.where(ok, hw1, 0)[:, None]

    cp = c ^ 1
    sgn = (2.0 * (c % 2) - 1.0)[None, :]
    so = hw * D + c[None, :]
    sop = hw * D + cp[None, :]
    cos = tl.load(COS + so, mask=msk, other=0.0).to(tl.float32)
    sinp = tl.load(SIN + sop, mask=msk, other=0.0).to(tl.float32)

    src = (b * HALF + h % HALF) * HW * D + hw * D
    first = h < HALF
    m1 = msk & first
    m2 = msk & (h >= HALF)
    dq = (tl.load(DQ1 + src + c[None, :], mask=m1, other=0.0).to(tl.float32)
          + tl.load(DQ2 + src + c[None, :], mask=m2, other=0.0).to(tl.float32))
    dqp = (tl.load(DQ1 + src + cp[None, :], mask=m1, other=0.0).to(tl.float32)
           + tl.load(DQ2 + src + cp[None, :], mask=m2, other=0.0).to(tl.float32))
    dk = (tl.load(DK1 + src + c[None, :], mask=m1, other=0.0).to(tl.float32)
          + tl.load(DK2 + src + c[None, :], mask=m2, other=0.0).to(tl.float32))
    dkp = (tl.load(DK1 + src + cp[None, :], mask=m1, other=0.0).to(tl.float32)
           + tl.load(DK2 + src + cp[None, :], mask=m2, other=0.0).to(tl.float32))
    dv = (tl.load(DV1 + src + c[None, :], mask=m1, other=0.0).to(tl.float32)
          + tl.load(DV2 + src + c[None, :], mask=m2, other=0.0).to(tl.float32))

    dq = SCALE * (dq * cos - sgn * dqp * sinp)     # forward: y_c = x_c cos_c + s_c x_{c^1} sin_c
    dk = dk * cos - sgn * dkp * sinp
    ty = DQKV.dtype.element_ty
    off = (b * 3 * C + h * D + c[None, :]) * HW + hw
    tl.store(DQKV + off, dq.to(ty), mask=msk)
    tl.store(DQKV + off + C * HW, dk.to(ty), mask=msk)
    tl.store(DQKV + off + 2 * C * HW, dv.to(ty), mask=msk)


class RopeSplit(torch.autograd.Function):
    """fused_rope_split with the transposed-rotation backward for qkv."""

    @staticmethod
    def forward(ctx, qkv, sin, cos, num_heads, scale, out_dtype):
        q1, q2, k1, k2, v1, v2 = fused_rope_split(qkv, sin, cos, num_heads, scale, out_dtype)
        ctx.save_for_backward(sin, cos)
        ctx.meta = (num_heads, scale, qkv.shape, qkv.dtype, q1.dtype)
        return q1, q2, k1, k2, v1, v2

    @staticmethod
    def backward(ctx, dq1, dq2, dk1, dk2, dv1, dv2):
        sin, cos = ctx.saved_tensors
        num_heads, scale, qkv_shape, qkv_dtype, qk_dtype = ctx.meta
        B, C3, H, W = qkv_shape
        C = C3 // 3
        d = C // num_heads
        half = num_heads // 2
        HW = H * W
        shape = (B, half, H, W, d)
        grads = []
        for g, dt in ((dq1, qk_dtype), (dq2, qk_dtype), (dk1, qk_dtype), (dk2, qk_dtype),
                      (dv1, qkv_dtype), (dv2, qkv_dtype)):
            grads.append(g.contiguous() if g is not None else torch.zeros(shape, dtype=dt, device=sin.device))
        dqkv = torch.empty(qkv_shape, dtype=qkv_dtype, device=sin.device)
        bhw = 64
        bd = _next_pow2(d)
        grid = (B * num_heads * triton.cdiv(HW, bhw),)
        args = (sin, cos) + tuple(grads) + (dqkv,)
        plan_fast(_rope_split_bwd, ('ropeb', B, C, H, W, num_heads, sin.device.index, qkv_dtype,
                                    qk_dtype, scale),
                  grid, args, num_warps=4,
                  HW=HW, C=C, HALF=half, D=d, BD=bd, BHW=bhw, SCALE=float(scale))(args)
        return dqkv, None, None, None, None, None


def fused_rope_split(qkv, sin, cos, num_heads, scale, out_dtype=None):
    """qkv (B, 3C, H, W) -> q1, q2, k1, k2 (promoted dtype), v1, v2 (qkv dtype)."""
    if torch.is_grad_enabled() and qkv.requires_grad:
        return RopeSplit.apply(qkv, sin, cos, num_heads, scale, out_dtype)
    B, C3, H, W = qkv.shape
    C = C3 // 3
    d = C // num_heads
    if num_heads % 2 or d * num_heads != C:
        raise ValueError(
            f'num_heads={num_heads} does not evenly split C={C} into pairs '
            f'(the reference raises an einops error here too)')
    assert qkv.is_contiguous()
    if d % 2:
        raise ValueError(
            f'head dim {d} is odd; RoPE pairs adjacent channels, the reference '
            f'also refuses this shape')
    half = num_heads // 2
    HW = H * W
    qk_dtype = out_dtype or torch.promote_types(qkv.dtype, cos.dtype)
    shape = (B, half, H, W, d)
    # one allocation for all six outputs (each slice is contiguous); six separate
    # tensors would cost ~20 us of allocator time per call
    qk = torch.empty((4,) + shape, dtype=qk_dtype, device=qkv.device)
    vv = torch.empty((2,) + shape, dtype=qkv.dtype, device=qkv.device)
    q1, q2, k1, k2 = qk[0], qk[1], qk[2], qk[3]
    v1, v2 = vv[0], vv[1]
    bhw = 64
    bd = _next_pow2(d)
    grid = (B * num_heads * triton.cdiv(HW, bhw),)
    args = (qkv, sin, cos, q1, q2, k1, k2, v1, v2)
    plan_fast(_rope_split, ('rope', B, C, H, W, num_heads, qkv.device.index, qkv.dtype, qk.dtype,
                            scale),
              grid, args, num_warps=4,
              HW=HW, C=C, HALF=half, D=d, BD=bd, BHW=bhw, SCALE=float(scale))(args)
    return q1, q2, k1, k2, v1, v2
