"""Composite autograd nodes for the training path.

Training at small batch is host-bound, and every autograd node costs Python time
in the engine plus a `Function.forward` / `Function.backward` pair.  These nodes
chain primitives that always run back to back in a block into *one* node each,
calling the primitives' own forwards and backwards unchanged:

    DwResLN      x -> (y = x + dwconv(x), xn = LN(y))     (cpe1 + norm1)
    ResDwResLN   (y, m) -> y + m -> s + dwconv(s) -> LN    (residual + cpe2 + norm2)
    StateAttn    the two state-attention branches, written packed (B, 2*nh, d, L)

Inference keeps the plain no-grad kernels.
"""
import torch

from .fused_dw import FusedDWConv
from .fused_ln import FusedLayerNorm
from .fused_na import _na_av_run, _na_grad


class _Ctx:
    """Stands in for the autograd ctx when a primitive's forward is called directly."""

    def __init__(self):
        self.saved_tensors = []
        self.meta = None

    def save_for_backward(self, *tensors):
        self.saved_tensors = list(tensors)


def _dw(ctx, x, weight, bias, fp16_in):
    _, C, H, W = x.shape
    return FusedDWConv.forward(ctx, x, weight, bias, 0, 0, None, 0, fp16_in, C * H * W, 0)


def _ln(ctx, x, weight, bias, out_dtype):
    return FusedLayerNorm.forward(ctx, x, None, None, None, weight, bias, 1e-6, out_dtype, 0)


class DwResLN(torch.autograd.Function):
    """y = x + dwconv(x); xn = LN(y).  Returns (y, xn): y is the block's residual stream."""

    @staticmethod
    def forward(ctx, x, w_dw, b_dw, w_ln, b_ln, fp16_in, out_dtype):
        c_dw, c_ln = _Ctx(), _Ctx()
        y = _dw(c_dw, x, w_dw, b_dw, fp16_in)
        xn = _ln(c_ln, y, w_ln, b_ln, out_dtype)
        ctx.c_dw, ctx.c_ln = c_dw, c_ln
        return y, xn

    @staticmethod
    def backward(ctx, dy, dxn):
        g_ln = FusedLayerNorm.backward(ctx.c_ln, dxn)
        dy = g_ln[0] if dy is None else dy + g_ln[0]
        g_dw = FusedDWConv.backward(ctx.c_dw, dy)
        return g_dw[0], g_dw[1], g_dw[2], g_ln[4], g_ln[5], None, None


class ResDwResLN(torch.autograd.Function):
    """s = y + m; y2 = s + dwconv(s); x2 = LN(y2).  Returns (y2, x2)."""

    @staticmethod
    def forward(ctx, y, m, w_dw, b_dw, w_ln, b_ln, fp16_in, out_dtype):
        c_dw, c_ln = _Ctx(), _Ctx()
        s = y + m
        y2 = _dw(c_dw, s, w_dw, b_dw, fp16_in)
        x2 = _ln(c_ln, y2, w_ln, b_ln, out_dtype)
        ctx.c_dw, ctx.c_ln = c_dw, c_ln
        return y2, x2

    @staticmethod
    def backward(ctx, dy2, dx2):
        g_ln = FusedLayerNorm.backward(ctx.c_ln, dx2)
        dy2 = g_ln[0] if dy2 is None else dy2 + g_ln[0]
        g_dw = FusedDWConv.backward(ctx.c_dw, dy2)
        ds = g_dw[0]
        return ds, ds, g_dw[1], g_dw[2], g_ln[4], g_ln[5], None, None


class StateAttn(torch.autograd.Function):
    """out[:, :nh] = attn1 @ s1, out[:, nh:] = attn2 @ s2 in the (B, 2*nh, d, L) layout."""

    @staticmethod
    def forward(ctx, attn1, attn2, s1, s2, window, dilation):
        attn1, attn2 = attn1.contiguous(), attn2.contiguous()
        s1, s2 = s1.contiguous(), s2.contiguous()
        B, NH, H, W, D = s1.shape
        out = torch.empty((B, 2 * NH, D, H * W), dtype=s1.dtype, device=s1.device)
        _na_av_run(attn1, s1, out, window, (1, 1), None, mode=2, branch=0)
        _na_av_run(attn2, s2, out, window, dilation, None, mode=2, branch=1)
        ctx.save_for_backward(attn1, attn2, s1, s2)
        ctx.meta = (window, dilation, NH)
        return out

    @staticmethod
    def backward(ctx, dout):
        attn1, attn2, s1, s2 = ctx.saved_tensors
        window, dilation, NH = ctx.meta
        need_a1, need_a2, need_s1, need_s2 = ctx.needs_input_grad[:4]
        B, _, H, W, D = s1.shape
        # forward writes (B, 2*NH, D, H*W); _na_grad indexes dout as (B, NH, H*W, D)
        dout = dout.contiguous().reshape(B, 2 * NH, D, H, W).permute(0, 1, 3, 4, 2)
        _, _, dv1, _, da1 = _na_grad(s1, s1, s1, attn1, None, dout[:, :NH], window, (1, 1),
                                     False, False, False, need_s1, False, fused_av=True)
        _, _, dv2, _, da2 = _na_grad(s2, s2, s2, attn2, None, dout[:, NH:], window, dilation,
                                     False, False, False, need_s2, False, fused_av=True)
        return (da1 if need_a1 else None, da2 if need_a2 else None,
                dv1 if need_s1 else None, dv2 if need_s2 else None, None, None)
