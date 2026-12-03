"""Two small fused element-wise ops of the A2Mamba block, forward + backward.

  fused_residual    y = scale * s + shift + m        (LayerScale + residual add;
                    with scale=None this is the plain `s + m` of the small model)
  fused_a2ssm_epi   y = sf * cs + xs * ds            (fp32 island at the end of A2SSM)

For fused_a2ssm_epi: sf, xs are dense (B, C, L); cs is a (B, 1, L) channel
slice of the (B, dt_rank + 2*d_state, L) projection output, addressed through
its own batch stride and offset; ds is the (C,) parameter.
"""
import torch
import triton
import triton.language as tl

from .fused_launcher import aligned, plan_fast
from .fused_dw import _const_vec


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


# ---------------------------------------------------------------------------
# residual update:  y = a_c * s + b_c + m
# ---------------------------------------------------------------------------
@triton.jit
def _res_fwd(S, M, A, Bs, Y, HW: tl.constexpr, PPC: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr,
            FP16: tl.constexpr):
    pid = tl.program_id(0)
    bc = pid // PPC
    hw = (pid % PPC) * BLOCK + tl.arange(0, BLOCK)
    m = hw < HW
    offs = bc * HW + hw
    s = tl.load(S + offs, mask=m, other=0.0).to(tl.float32)
    y = tl.load(M + offs, mask=m, other=0.0).to(tl.float32)
    c = bc % C
    if FP16:   # LayerScale runs as an fp16 1x1 conv under AMP: round like cuDNN does
        s = (s.to(tl.float16).to(tl.float32) * tl.load(A + c).to(tl.float16).to(tl.float32)
             + tl.load(Bs + c).to(tl.float16).to(tl.float32)).to(tl.float16).to(tl.float32)
    else:
        s = s * tl.load(A + c) + tl.load(Bs + c)
    tl.store(Y + offs, (s + y).to(Y.dtype.element_ty), mask=m)


@triton.jit
def _res_bwd(DY, S, A, DS, DA, DB, HW: tl.constexpr, PPC: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    bc = pid // PPC
    hw = (pid % PPC) * BLOCK + tl.arange(0, BLOCK)
    m = hw < HW
    offs = bc * HW + hw
    dy = tl.where(m, tl.load(DY + offs, mask=m, other=0.0).to(tl.float32), 0.0)
    s = tl.where(m, tl.load(S + offs, mask=m, other=0.0).to(tl.float32), 0.0)
    c = bc % C
    a = tl.load(A + c)
    tl.store(DS + offs, (dy * a).to(DS.dtype.element_ty), mask=m)
    tl.atomic_add(DA + c, tl.sum(dy * s))
    tl.atomic_add(DB + c, tl.sum(dy))



def _plan(_key, jit_fn, grid, args, num_warps, **constexprs):
    # The launcher keys on everything Triton specialises on - dtypes, pointer
    # 16-byte alignment, device, grid, constexprs - so it is the single cache.
    # (A second cache keyed on less silently reused binaries across dtypes and
    # misaligned views; `key` is kept only for readability at the call sites.)
    return plan_fast(jit_fn, _key, grid, args, num_warps=num_warps, **constexprs)


def _res_forward_impl(s, m, scale, shift, fp16_affine, out_dtype):
    s = s.contiguous()
    m = m.contiguous()
    B, C, H, W = s.shape
    HW = H * W
    y = torch.empty((B, C, H, W), dtype=out_dtype, device=s.device)
    block = min(1024, _next_pow2(HW))
    ppc = triton.cdiv(HW, block)
    args = (s, m, scale, shift, y)
    _plan(('res', s.device.index, B, C, HW, s.dtype, m.dtype, scale.dtype, shift.dtype, out_dtype, fp16_affine),
          _res_fwd, (B * C * ppc,),
          args, 4, HW=HW, PPC=ppc, C=C, BLOCK=block, FP16=fp16_affine)(args)
    return y, (HW, C, block, ppc, m.dtype)


class FusedResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, m, scale, shift, fp16_affine, out_dtype):
        y, meta = _res_forward_impl(s, m, scale, shift, fp16_affine, out_dtype)
        ctx.save_for_backward(s.contiguous(), scale)
        ctx.meta = meta
        return y

    @staticmethod
    def backward(ctx, dy):
        s, scale = ctx.saved_tensors
        HW, C, block, ppc, mdtype = ctx.meta
        dy = dy.contiguous()
        ds = torch.empty_like(s)               # gradient w.r.t. s keeps s's dtype
        buf = torch.zeros(2 * C, dtype=torch.float32, device=dy.device)
        da, db = buf[:C], buf[C:]
        plan_fast(_res_bwd, ('resbwd', dy.shape[0], C, HW, dy.device.index, dy.dtype, s.dtype,
                             scale.dtype, ppc, block),
                  (dy.shape[0] * C * ppc,), (dy, s, scale, ds, da, db),
                  HW=HW, PPC=ppc, C=C, BLOCK=block)((dy, s, scale, ds, da, db))
        return ds, dy.to(mdtype), da.to(scale.dtype), db.to(scale.dtype), None, None


def fused_residual(s, m, scale=None, shift=None, fp16_affine=False, out_dtype=None):
    """y = scale * s + shift + m (per-channel scale/shift, or a plain add)."""
    if scale is None:
        return s + m
    if shift is None:                     # the kernel loads a per-channel vector
        shift = _const_vec(0.0, s.shape[1], s.device)
    if not torch.is_grad_enabled():          # inference: skip the autograd machinery
        return _res_forward_impl(s, m, scale, shift, fp16_affine, out_dtype or s.dtype)[0]
    return FusedResidual.apply(s, m, scale, shift, fp16_affine, out_dtype or s.dtype)


# ---------------------------------------------------------------------------
# A2SSM epilogue:  y = sf * cs + xs * ds
# ---------------------------------------------------------------------------
@triton.jit
def _epi_fwd(SF, CS, XS, DS, Y, L: tl.constexpr, SBCS: tl.constexpr, OFFCS: tl.constexpr,
             C: tl.constexpr, BLOCK: tl.constexpr):
    bc = tl.program_id(0)
    b = bc // C
    c = bc % C
    l = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = l < L
    offs = bc * L + l
    sf = tl.load(SF + offs, mask=m, other=0.0).to(tl.float32)
    cs = tl.load(CS + b * SBCS + OFFCS + l, mask=m, other=0.0).to(tl.float32)
    xs = tl.load(XS + offs, mask=m, other=0.0).to(tl.float32)
    y = sf * cs + xs * tl.load(DS + c)
    tl.store(Y + offs, y, mask=m)


@triton.jit
def _epi_bwd(DY, SF, CS, XS, DS, DSF, DCS, DXS, DDS,
             L: tl.constexpr, SBCS: tl.constexpr, OFFCS: tl.constexpr,
             C: tl.constexpr, BLOCK: tl.constexpr):
    bc = tl.program_id(0)
    b = bc // C
    c = bc % C
    l = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = l < L
    offs = bc * L + l
    dy = tl.load(DY + offs, mask=m, other=0.0).to(tl.float32)
    sf = tl.load(SF + offs, mask=m, other=0.0).to(tl.float32)
    cs = tl.load(CS + b * SBCS + OFFCS + l, mask=m, other=0.0).to(tl.float32)
    xs = tl.load(XS + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(DSF + offs, (dy * cs).to(DSF.dtype.element_ty), mask=m)
    tl.store(DXS + offs, (dy * tl.load(DS + c)).to(DXS.dtype.element_ty), mask=m)
    tl.atomic_add(DCS + b * L + l, dy * sf, mask=m)   # the C channel programs all add into (b, l)
    tl.atomic_add(DDS + c, tl.sum(dy * xs))


def _epi_forward_impl(sf, cs, xs, ds, cs_batch_stride, cs_offset):
    sf = sf.contiguous()
    xs = xs.contiguous()
    cs = aligned(cs)                       # torch.split's Cs can be misaligned
    B, C, L = sf.shape
    y = torch.empty((B, C, L), dtype=torch.float32, device=sf.device)
    block = min(1024, _next_pow2(L))
    grid = (B * C, triton.cdiv(L, block))
    args = (sf, cs, xs, ds, y)
    _plan(('epi', sf.device.index, B, C, L, cs_batch_stride, cs_offset, sf.dtype, cs.dtype, xs.dtype, ds.dtype),
          _epi_fwd, grid, args, 4,
          L=L, SBCS=cs_batch_stride, OFFCS=cs_offset, C=C, BLOCK=block)(args)
    return y


class FusedA2SSMEpilogue(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sf, cs, xs, ds, cs_batch_stride, cs_offset):
        y = _epi_forward_impl(sf, cs, xs, ds, cs_batch_stride, cs_offset)
        ctx.save_for_backward(sf.contiguous(), cs, xs.contiguous(), ds)
        L = sf.shape[-1]
        ctx.meta = (L, cs_batch_stride, cs_offset, min(1024, _next_pow2(L)))
        return y

    @staticmethod
    def backward(ctx, dy):
        sf, cs, xs, ds = ctx.saved_tensors
        L, sbcs, offcs, block = ctx.meta
        B, C, _ = sf.shape
        dy = dy.contiguous()
        dsf = torch.empty_like(sf)
        dxs = torch.empty_like(xs)
        buf = torch.zeros(B * L + C, dtype=torch.float32, device=sf.device)
        dcs, dds = buf[:B * L].view(B, 1, L), buf[B * L:]
        grid = (B * C, triton.cdiv(L, block))
        plan_fast(_epi_bwd, ('epibwd', B, C, L, sf.device.index, dy.dtype, sf.dtype, cs.dtype,
                             xs.dtype, ds.dtype, sbcs, offcs, block),
                  grid, (dy, sf, cs, xs, ds, dsf, dcs, dxs, dds),
                  L=L, SBCS=sbcs, OFFCS=offcs, C=C, BLOCK=block)((dy, sf, cs, xs, ds, dsf, dcs, dxs, dds))
        return dsf, dcs.to(cs.dtype), dxs, dds.to(ds.dtype), None, None


def fused_a2ssm_epi(sf, cs, xs, ds):
    """y = sf * cs + xs * ds in fp32.

    sf, xs: (B, C, L) dense.  cs: (B, 1, L), possibly a channel slice of a
    larger tensor (any batch stride / storage offset).  ds: (C,).
    """
    cs = aligned(cs)             # first: a misaligned slice is cloned, which changes its stride
    sbcs = cs.stride(0)          # 0 is legal: every batch element shares one row
    # the pointer handed to the kernel already includes cs.storage_offset()
    offcs = 0
    if not torch.is_grad_enabled():
        return _epi_forward_impl(sf, cs, xs, ds, sbcs, offcs)
    return FusedA2SSMEpilogue.apply(sf, cs, xs, ds, sbcs, offcs)
