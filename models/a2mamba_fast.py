import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from mmengine.runner import load_checkpoint
from einops import einsum, rearrange, repeat
from natten.functional import na2d_av, na2d_qk
from natten.flops import qk_2d_rpb_flop, av_2d_flop
from fvcore.nn import flop_count, parameter_count
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.models.pvt_v2 import DropPath, to_2tuple, register_model

from .ops.triton_scan import triton_scan_fn as _triton_scan_fn
from .ops.fused_dw import fused_dwconv
from .ops.fused_ln import fused_layernorm, fused_ln_gate_ln
from .ops.fused_elementwise import fused_a2ssm_epi, fused_residual
from .ops.fused_comp import DwResLN, ResDwResLN, StateAttn
from .ops.fused_rope import fused_rope_split
from .ops.fused_gemm import fused_conv1x1, fused_gemm_split
from .ops.fused_na import na_av_packed_chw, na_av_packed_ncd, na_qk_av, na_qk_scores


def _ref():
    from . import a2mamba
    return a2mamba


def _amp16():
    return torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.float16

def _other_amp():
    return torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() != torch.float16

def _fp16_math(x, w):
    return _amp16() or x.dtype == torch.float16 or w.dtype == torch.float16


def _fused_dtype_ok(x, w):
    """The fused kernels run fp32 parameters on fp32 or fp16-autocast activations;
    any other combination is delegated to the reference (which raises its own
    dtype error, e.g. on `.half()` models or raw fp16 input)."""
    return w.dtype == torch.float32 and (x.dtype == torch.float32 or _amp16())

def _fold_eval_bn(conv_w, conv_b, bn):
    t = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = conv_w * t.reshape(-1, *([1] * (conv_w.dim() - 1)))
    b = (conv_b - bn.running_mean) * t + bn.bias if conv_b is not None else bn.bias - bn.running_mean * t
    return w, b

def _version_sig(tensors):
    return tuple((t.data_ptr(), -1 if t.is_inference() else t._version) for t in tensors)

def _gate_eval_conv(self):
    conv, bn = self.gate[0], self.gate[1]
    sig = _version_sig([conv.weight, conv.bias, bn.weight, bn.bias, bn.running_mean,
                        bn.running_var]) + (torch.is_grad_enabled(),)
    c = self.__dict__.get("_gate_folded")
    if c is None or c[0] != sig:
        c = (sig,) + _fold_eval_bn(conv.weight, conv.bias, bn)
        self.__dict__["_gate_folded"] = c
    return c[1], c[2]

def _rpb_pair(self):
    p = getattr(self, 'rpb', None)
    pair = (p[0], p[1]) if p is not None else (None, None)
    self.__dict__['_rpb_pair'] = pair
    return pair

def _ks_odd(self):
    ks = self.__dict__.get('_ks_odd')
    if ks is None:
        ks = self.__dict__['_ks_odd'] = toodd(self.window_size)
    return ks

def _gate_qkv_cat(self, gw, gb):
    conv = self.qkv
    sig = _version_sig([conv.weight, conv.bias, gw, gb])
    c = self.__dict__.get("_gate_qkv_cat")
    if c is None or c[0] != sig:
        n, k = conv.weight.shape[0], conv.weight.shape[1]
        c = (sig,
             torch.cat([conv.weight.reshape(n, k), gw.reshape(gw.shape[0], k)], 0),
             torch.cat([conv.bias, gb], 0))
        self.__dict__["_gate_qkv_cat"] = c
    return c[1], c[2]

def _neg_exp(self):
    if torch.is_grad_enabled():          # fresh node every step: its gradient flows to A_logs
        return -torch.exp(self.A_logs)
    sig = _version_sig([self.A_logs])
    c = self.__dict__.get("_neg_exp")
    if c is None or c[0] != sig:
        c = (sig, -torch.exp(self.A_logs))
        self.__dict__["_neg_exp"] = c
    return c[1]

def _ssm_proj_cat(self):
    if torch.is_grad_enabled():          # never cache a node that carries a gradient
        w = self.x_proj_weight
        dtp = self.dt_projs_weight
        return torch.cat([dtp @ w[:self.dt_rank], w[self.dt_rank:]], 0)
    sig = _version_sig([self.x_proj_weight, self.dt_projs_weight])
    c = self.__dict__.get("_ssm_proj_cat")
    if c is None or c[0] != sig:
        w = self.x_proj_weight
        dtp = self.dt_projs_weight
        c = (sig, torch.cat([dtp @ w[:self.dt_rank], w[self.dt_rank:]], 0))
        self.__dict__["_ssm_proj_cat"] = c
    return c[1]

def rotate_every_two(x):
    x1 = x[:, :, :, :, ::2]
    x2 = x[:, :, :, :, 1::2]
    x = torch.stack([-x2, x1], dim=-1)
    return x.flatten(-2)

def theta_shift(x, sin, cos):
    return (x * cos) + (rotate_every_two(x) * sin)

def toodd(size):
    size = to_2tuple(size)
    if size[0] % 2 == 1:
        pass
    else:
        size[0] = size[0] + 1
    if size[1] % 2 == 1:
        pass
    else:
        size[1] = size[0] + 1
    return size

# fvcore flops =======================================

def flops_selective_scan_fn(B=1, L=256, D=768, N=16, with_C=True, with_D=True, with_Z=False, with_complex=False):
    """
    u: r(B D L)
    delta: r(B D L)
    A: r(D N)
    B: r(B N L)
    C: r(B N L)
    D: r(D)
    z: r(B D L)
    delta_bias: r(D), fp32

    ignores:
        [.float(), +, .softplus, .shape, new_zeros, repeat, stack, to(dtype), silu]
    """
    assert not with_complex
    # https://github.com/state-spaces/mamba/issues/110
    if with_C:
        flops = 9 * B * L * D * N
    else:
        flops = 7 * B * L * D * N
    if with_D:
        flops += B * D * L
    if with_Z:
        flops += B * D * L
    return flops

def print_jit_input_names(inputs):
    print("input params: ", end=" ", flush=True)
    try:
        for i in range(10):
            print(inputs[i].debugName(), end=" ", flush=True)
    except Exception as e:
        pass
    print("", flush=True)

def selective_scan_state_flop_jit(inputs, outputs):
    print_jit_input_names(inputs)
    B, D, L = inputs[0].type().sizes()
    N = inputs[2].type().sizes()[1]
    flops = flops_selective_scan_fn(B=B, L=L, D=D, N=N, with_C=False, with_D=False, with_Z=False)
    return flops

def selective_scan_state_fn(u, delta, A, B, D=None, z=None, delta_bias=None, delta_softplus=False,
                            return_last_state=False):
    """if return_last_state is True, returns (out, last_state)
    last_state has shape (batch, dim, dstate). Note that the gradient of the last state is
    not considered in the backward pass.
    """
    return _triton_scan_fn(u, delta, A, B, D, z, delta_bias, delta_softplus,
                            return_last_state)

class RoPE(nn.Module):

    def __init__(self, embed_dim, num_heads):
        '''
        recurrent_chunk_size: (clh clw)
        num_chunks: (nch ncw)
        clh * clw == cl
        nch * ncw == nc

        default: clh==clw, clh != clw is not implemented
        '''
        super().__init__()
        angle = 1.0 / (10000 ** torch.linspace(0, 1, embed_dim // num_heads // 4))
        angle = angle.unsqueeze(-1).repeat(1, 2).flatten()
        self.register_buffer('angle', angle)

    def forward(self, slen):
        key = (int(slen[0]), int(slen[1]), self.angle.device, self.angle.dtype,
               self.angle.data_ptr(), -1 if self.angle.is_inference() else self.angle._version)
        cache = self.__dict__.setdefault("_tables", {})
        tab = cache.get(key)
        if tab is None:
            index_h = torch.arange(slen[0]).to(self.angle)
            index_w = torch.arange(slen[1]).to(self.angle)
            sin_h = torch.sin(index_h[:, None] * self.angle[None, :]).unsqueeze(1).repeat(1, slen[1], 1)
            sin_w = torch.sin(index_w[:, None] * self.angle[None, :]).unsqueeze(0).repeat(slen[0], 1, 1)
            cos_h = torch.cos(index_h[:, None] * self.angle[None, :]).unsqueeze(1).repeat(1, slen[1], 1)
            cos_w = torch.cos(index_w[:, None] * self.angle[None, :]).unsqueeze(0).repeat(slen[0], 1, 1)
            tab = (torch.cat([sin_h, sin_w], -1), torch.cat([cos_h, cos_w], -1))
            cache[key] = tab
        return tab

class LayerScale(nn.Module):

    def __init__(self, dim, init_value=1e-5, enable_bias=True):
        super().__init__()

        self.dim = dim
        self.init_value = init_value
        self.enable_bias = enable_bias

        self.weight = nn.Parameter(torch.ones(dim, 1, 1, 1)*init_value, requires_grad=True)
        if enable_bias:
            self.bias = nn.Parameter(torch.zeros(dim), requires_grad=True)
        else:
            self.bias = None

    def forward(self, x):
        x = F.conv2d(x, weight=self.weight, bias=self.bias, groups=x.shape[1])
        return x

    def extra_repr(self) -> str:
        return '{dim}, init_value={init_value}, bias={enable_bias}'.format(**self.__dict__)

class GroupNorm(nn.GroupNorm):
    """
    Group Normalization with 1 group.
    Input: tensor in shape [B, C, H, W]
    """

    def __init__(self, num_channels):
        super().__init__(num_groups=1, num_channels=num_channels, eps=1e-6)

class LayerNorm2d(nn.LayerNorm):

    def __init__(self, dim):
        super().__init__(normalized_shape=dim, eps=1e-6)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = super().forward(x)
        x = x.permute(0, 3, 1, 2)
        return x.contiguous()

class A2SSM(nn.Module):
    '''
    Attention-augmented SSM layer
    '''

    def __init__(
        self,
        d_model,
        d_state=1,
        d_conv=5,
        expand=1,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        dropout=0,
        device=None,
        dtype=None,
        num_heads=1,
        **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.conv2d = nn.Conv2d(self.d_inner, self.d_inner, kernel_size=d_conv, padding=d_conv//2, groups=self.d_inner)
        self.act = nn.SiLU()

        self.x_proj = nn.Linear(self.d_inner, (self.dt_rank + self.d_state*2), bias=False, **factory_kwargs)
        self.x_proj_weight = nn.Parameter(self.x_proj.weight)
        del self.x_proj

        self.dt_projs = self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs)
        self.dt_projs_weight = nn.Parameter(self.dt_projs.weight)
        self.dt_projs_bias = nn.Parameter(self.dt_projs.bias)
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, dt_init)
        self.Ds = self.D_init(self.d_inner, dt_init)

        self.state_fusion = nn.Conv2d(num_heads, num_heads, kernel_size=1)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4, bias=True,**factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=bias, **factory_kwargs)

        if bias:
            # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
            dt = torch.exp(
                torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
                + math.log(dt_min)
            ).clamp(min=dt_init_floor)
            # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
            inv_dt = dt + torch.log(-torch.expm1(-dt))

            with torch.no_grad():
                dt_proj.bias.copy_(inv_dt)
            # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
            dt_proj.bias._no_reinit = True

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        elif dt_init == "simple":
            with torch.no_grad():
                dt_proj.weight.copy_(0.1 * torch.randn((d_inner, dt_rank)))
                dt_proj.bias.copy_(0.1 * torch.randn((d_inner)))
                dt_proj.bias._no_reinit = True
        elif dt_init == "zero":
            with torch.no_grad():
                dt_proj.weight.copy_(0.1 * torch.rand((d_inner, dt_rank)))
                dt_proj.bias.copy_(0.1 * torch.rand((d_inner)))
                dt_proj.bias._no_reinit = True
        else:
            raise NotImplementedError

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, init, device=None):
        if init=="random" or "constant":
            # S4D real initialization
            A = repeat(
                torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
                "n -> d n",
                d=d_inner,
            ).contiguous()
            A_log = torch.log(A)
            A_log = nn.Parameter(A_log)
            A_log._no_weight_decay = True
        elif init=="simple":
            A_log = nn.Parameter(torch.randn((d_inner, d_state)))
        elif init=="zero":
            A_log = nn.Parameter(torch.zeros((d_inner, d_state)))
        else:
            raise NotImplementedError
        return A_log

    @staticmethod
    def D_init(d_inner, init="random", device=None):
        if init=="random" or "constant":
            # D "skip" parameter
            D = torch.ones(d_inner, device=device)
            D = nn.Parameter(D)
            D._no_weight_decay = True
        elif init == "simple" or "zero":
            D = nn.Parameter(torch.ones(d_inner))
        else:
            raise NotImplementedError
        return D

    def train(self, mode=True):
        self.__dict__.pop("_neg_exp", None)
        self.__dict__.pop("_ssm_proj_cat", None)
        return super().train(mode)

    def forward_ssm(self, x, state_params=None):
        if _other_amp() or not x.is_cuda or not _fused_dtype_ok(x, self.conv2d.weight):
            return _ref().A2SSM.forward_ssm(self, x, state_params)
        B, C, H, W = x.shape
        xs = x.flatten(2)
        if not torch.is_grad_enabled():
            wcat = _ssm_proj_cat(self)
            dts, Bs, Cs = fused_gemm_split(xs, wcat, None,
                                           (C, self.d_state, self.d_state))
        else:
            x_dbl = torch.matmul(self.x_proj_weight.view(1, -1, C), xs)
            dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=1)
            dts = torch.matmul(self.dt_projs_weight.view(1, C, -1), dts)
        As = _neg_exp(self)
        state = selective_scan_state_fn(xs, dts.contiguous(), As, Bs, None, z=None,
                                              delta_bias=self.dt_projs_bias, delta_softplus=True,
                                              return_last_state=False)
        state = rearrange(state, "b d s (h w) -> b (d s) (h w)", h=H, w=W)
        if state_params is not None:
            attn1, attn2, ws, dil = state_params
            num_heads = attn1.shape[1]
            state = rearrange(state, "b (m n d) (h w) -> m b n h w d", m=2, n=num_heads, h=H, w=W)
            ws_odd = toodd(ws)
            if torch.is_grad_enabled():
                state = StateAttn.apply(attn1, attn2, state[0], state[1], ws_odd, dil)
                state = self.state_fusion(state).flatten(1, 2)
            elif (use_packed := (min(dil) > 0 and ws_odd[0] <= H and ws_odd[1] <= W
                                 and ws_odd[0] * dil[0] <= H and ws_odd[1] * dil[1] <= W)):
                nh_, d_ = state[0].shape[1], state[0].shape[4]
                sbuf = torch.empty((B, 2 * nh_, d_, H * W), dtype=state[0].dtype,
                                   device=state[0].device)
                na_av_packed_ncd(attn1, state[0], sbuf, 0, ws_odd, (1, 1))
                na_av_packed_ncd(attn2, state[1], sbuf, 1, ws_odd, dil)
            else:
                state1 = na2d_av(attn1, state[0], kernel_size=ws_odd)
                state2 = na2d_av(attn2, state[1], kernel_size=ws_odd, dilation=dil)
            if not torch.is_grad_enabled():
                if use_packed:
                    state = fused_conv1x1(sbuf, self.state_fusion.weight,
                                          self.state_fusion.bias).flatten(1, 2)
                else:
                    state = torch.cat([state1, state2], dim=1)
                    state = rearrange(state, "b n h w d -> b n d (h w)")
                    state = fused_conv1x1(state, self.state_fusion.weight,
                                          self.state_fusion.bias).flatten(1, 2)
        return fused_a2ssm_epi(state, Cs, xs, self.Ds)

    def forward(self, x, state_params=None):
        if _other_amp() or not x.is_cuda or not _fused_dtype_ok(x, self.conv2d.weight):
            return _ref().A2SSM.forward(self, x, state_params)
        _, _, H, W = x.shape
        x = fused_dwconv(x, self.conv2d.weight, self.conv2d.bias, residual_mode=2,
                         post_act=1, fp16_in=_fp16_math(x, self.conv2d.weight))
        x = self.forward_ssm(x, state_params=state_params)
        if self.dropout is not None:
            x = self.dropout(x)
        return rearrange(x, 'b d (h w) -> b d h w', h=H, w=W)

class Attention(nn.Module):

    def __init__(self,
                 embed_dim=64,
                 num_heads=2,
                 window_size=7,
                 window_dilation=1,
                 global_mode=False,
                 image_size=None,
                 use_rpb=False,
                 sr_ratio=1):

        super().__init__()
        window_size = to_2tuple(window_size)
        window_dilation = to_2tuple(window_dilation)

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = self.embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.window_size = window_size
        self.window_dilation = window_dilation
        self.global_mode = global_mode
        self.sr_ratio = sr_ratio
        self.image_size = image_size

        self.qkv = nn.Conv2d(embed_dim, embed_dim*3, kernel_size=1)
        self.gate = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
            nn.BatchNorm2d(embed_dim),
            nn.SiLU(),
        )

        self.lepe = nn.Conv2d(embed_dim, embed_dim, kernel_size=5, padding=2, groups=embed_dim)
        self.norm = LayerNorm2d(embed_dim)
        self.proj = nn.Sequential(
            LayerNorm2d(embed_dim),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
        )

        if not global_mode:
            self.ssm = A2SSM(d_model=embed_dim, num_heads=num_heads)

        if use_rpb:
            rpb_list = [nn.Parameter(torch.empty(num_heads//2, (2 * window_size[0] - 1), (2 * window_size[1] - 1)), requires_grad=True)] * 2
            if global_mode:
                rpb_list.append(nn.Parameter(torch.empty(1, num_heads, image_size[0]*image_size[1], image_size[0]*image_size[1]), requires_grad=True))
            self.rpb = nn.ParameterList(rpb_list)

        self.reset_parameters()

    def reset_parameters(self):
        if hasattr(self, 'rpb'):
            for item in self.rpb:
                nn.init.zeros_(item)

    def forward(self, x, pos_enc):
        if (not x.is_cuda or _other_amp() or not isinstance(self.norm, LayerNorm2d)
                or not _fused_dtype_ok(x, self.qkv.weight)):
            return _ref().Attention.forward(self, x, pos_enc)
        sd = self.__dict__
        B, C, H, W = x.shape
        hw = H * W
        if self.training or torch.is_grad_enabled():
            gate, gate_mode = self.gate(x), 1
            qkv = self.qkv(x)
        else:
            gw, gb = _gate_eval_conv(self)
            wcat, bcat = _gate_qkv_cat(self, gw, gb)
            qkv, gate = fused_gemm_split(x.reshape(B, C, hw), wcat, bcat, (3 * C, C))
            qkv = qkv.view(B, 3 * C, H, W)
            gate = gate.view(B, C, H, W)
            gate_mode = 2
        if not qkv.is_contiguous():
            qkv = qkv.contiguous()
        lepe = fused_dwconv(qkv, self.lepe.weight, self.lepe.bias, residual_mode=2,
                            fp16_in=_fp16_math(qkv, self.lepe.weight),
                            stride_b=3 * C * hw, chan_off=2 * C)
        sin, cos = pos_enc
        cfg = sd.get("_cfg")
        key = (H, W, C, sin.data_ptr(), sin.dtype, cos.data_ptr(), cos.dtype)
        if cfg is None or cfg[0] != key:
            rpb1_, rpb2_ = _rpb_pair(self)
            cfg = sd["_cfg"] = (key, C // self.num_heads, C // 2, self.num_heads // 2,
                                _ks_odd(self), min(self.window_dilation), rpb1_, rpb2_, sin, cos)
        _, d, _, _, ks, wd_min, rpb1, rpb2, sin, cos = cfg
        if self.num_heads % 2 == 0 and d % 4 == 0:
            q1, q2, k1, k2, v1, v2 = fused_rope_split(qkv, sin, cos, self.num_heads, self.scale)
        else:
            q, k, v = rearrange(qkv, 'b (m n c) h w -> m b n h w c', m=3, n=self.num_heads)
            q = theta_shift(q, sin, cos) * self.scale
            k = theta_shift(k, sin, cos)
            q1, q2 = torch.chunk(q, chunks=2, dim=1)
            k1, k2 = torch.chunk(k, chunks=2, dim=1)
            v1, v2 = torch.chunk(v, chunks=2, dim=1)
        ws0, ws1 = self.window_size
        dilation = (min(H // ws0, ws0), min(W // ws1, ws1))
        na_ok = (dilation[0] > 0 and dilation[1] > 0 and wd_min > 0
                 and ks[0] * self.window_dilation[0] <= H and ks[1] * self.window_dilation[1] <= W
                 and ks[0] * dilation[0] <= H and ks[1] * dilation[1] <= W)
        va = None
        if not na_ok:
            attn1 = na2d_qk(q1, k1, kernel_size=ks, dilation=self.window_dilation, rpb=rpb1)
            attn1 = torch.softmax(attn1, dim=-1)
            va1 = na2d_av(attn1, v1, kernel_size=ks, dilation=self.window_dilation)
            attn2 = na2d_qk(q2, k2, kernel_size=ks, dilation=dilation, rpb=rpb2)
            attn2 = torch.softmax(attn2, dim=-1)
            va = (va1, na2d_av(attn2, va1 + v2, kernel_size=ks, dilation=dilation))
        if va is not None:
            x = rearrange(torch.cat(list(va), dim=1), 'b n h w c -> b (n c) h w')
        elif torch.is_grad_enabled():
            attn1, v1 = na_qk_av(q1, k1, v1, ks, self.window_dilation, rpb1)
            attn2, v2 = na_qk_av(q2, k2, v1 + v2, ks, dilation, rpb2)
            x = rearrange(torch.cat([v1, v2], dim=1), 'b n h w c -> b (n c) h w')
        else:
            attn1 = na_qk_scores(q1, k1, ks, self.window_dilation, rpb1)
            attn2 = na_qk_scores(q2, k2, ks, dilation, rpb2)
            x = torch.empty((B, C, H, W), dtype=v1.dtype, device=v1.device)
            na_av_packed_chw(attn1, v1, x, 0, ks, self.window_dilation)
            na_av_packed_chw(attn2, v2, x, 1, ks, dilation, v_add=x, packed_add=True)
        if self.global_mode:
            q = rearrange(torch.cat([q1, q2], dim=1), 'b n h w c -> b n (h w) c')
            k = rearrange(torch.cat([k1, k2], dim=1), 'b n h w c -> b n (h w) c')
            v = rearrange(x, 'b (n c) h w -> b n (h w) c', n=self.num_heads, h=H, w=W)
            attn = einsum(q, k, 'b n l c, b n m c -> b n l m')
            if hasattr(self, 'rpb'):
                if self.rpb[-1].shape[2:] != attn.shape[2:]:
                    rpb = F.interpolate(self.rpb[-1], size=attn.shape[2:], mode='bicubic', align_corners=False)
                    attn = attn + rpb
                else:
                    attn = attn + self.rpb[-1]
            attn = torch.softmax(attn, dim=-1)
            x = einsum(attn, v, 'b n l m, b n m c -> b n c l').reshape(B, -1, H, W)
            x = self.norm(x) + lepe
            if gate_mode == 2:
                gate = F.silu(gate)
            with torch.cuda.amp.autocast(enabled=False):
                x = x.to(torch.float32)
                gate = gate.to(torch.float32)
                x = x * gate
                return self.proj(x)
        x = self.ssm(x, state_params=[attn1, attn2, self.window_size, dilation])
        if not torch.is_grad_enabled():
            z = fused_ln_gate_ln(x, lepe, gate, self.norm.weight, self.norm.bias,
                                 self.proj[0].weight, self.proj[0].bias, gate_mode=gate_mode)
        else:
            z = fused_layernorm(x, self.norm.weight, self.norm.bias, r_post=lepe, gate=gate,
                                gate_mode=gate_mode, out_dtype=torch.float32)
            z = fused_layernorm(z, self.proj[0].weight, self.proj[0].bias, out_dtype=torch.float32)
        with torch.cuda.amp.autocast(enabled=False):
            return (self.proj[1](z) if torch.is_grad_enabled()
                    else fused_conv1x1(z, self.proj[1].weight, self.proj[1].bias))

    def train(self, mode=True):
        self.__dict__.pop("_gate_folded", None)
        self.__dict__.pop("_gate_qkv_cat", None)
        return super().train(mode)

class FFN(nn.Module):

    def __init__(
        self,
        embed_dim,
        ffn_dim,
        act_layer=nn.GELU,
        dropout=0):
        super().__init__()

        self.fc1 = nn.Conv2d(embed_dim, ffn_dim, kernel_size=1)
        self.act_layer = act_layer()
        self.dwconv = nn.Conv2d(ffn_dim, ffn_dim, kernel_size=3, padding=1, groups=ffn_dim)
        self.fc2 = nn.Conv2d(ffn_dim, embed_dim, kernel_size=1)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        if (_other_amp() or not x.is_cuda or not _fused_dtype_ok(x, self.fc1.weight)
                or type(self.act_layer) is not torch.nn.GELU
                or getattr(self.act_layer, 'approximate', 'none') != 'none'):
            return _ref().FFN.forward(self, x)
        dw, fc2, drop = self.dwconv, self.fc2, self.drop
        if torch.is_grad_enabled():
            a = self.fc1(x)
        else:
            a = fused_conv1x1(x, self.fc1.weight, self.fc1.bias)
        a = fused_dwconv(a, dw.weight, dw.bias, residual_mode=1, pre_act=2,
                         fp16_in=_fp16_math(a, dw.weight))
        a = drop(a)
        a = self.fc2(a) if torch.is_grad_enabled() else fused_conv1x1(a, fc2.weight, fc2.bias)
        return drop(a)

class Block(nn.Module):

    def __init__(self,
                 image_size=None,
                 embed_dim=64,
                 num_heads=2,
                 window_size=7,
                 window_dilation=1,
                 global_mode=False,
                 use_rpb=False,
                 sr_ratio=1,
                 ffn_dim=256,
                 drop_path=0,
                 layerscale=False,
                 resscale=False,
                 layer_init_values=1e-6,
                 token_mixer=Attention,
                 channel_mixer=FFN,
                 norm_layer=LayerNorm2d):
        super().__init__()

        self.layerscale = layerscale
        self.resscale = resscale

        self.cpe1 = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim)
        self.norm1 = norm_layer(embed_dim)
        self.token_mixer = token_mixer(embed_dim, num_heads, window_size, window_dilation, global_mode, image_size, use_rpb, sr_ratio)
        self.cpe2 = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim)
        self.norm2 = norm_layer(embed_dim)
        self.mlp = channel_mixer(embed_dim, ffn_dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

        if layerscale or resscale:
            self.layer_scale1 = LayerScale(embed_dim, init_value=layer_init_values)
            self.layer_scale2 = LayerScale(embed_dim, init_value=layer_init_values)
        else:
            self.layer_scale1 = nn.Identity()
            self.layer_scale2 = nn.Identity()

    def forward(self, x, pos_enc):
        if not x.is_cuda:
            return _ref().Block.forward(self, x, pos_enc)
        if (_other_amp() or not isinstance(self.norm1, LayerNorm2d)
                or not isinstance(self.norm2, LayerNorm2d)
                or not _fused_dtype_ok(x, self.cpe1.weight)):
            return _ref().Block.forward(self, x, pos_enc)
        amp16 = _amp16()
        h16 = torch.float16
        _res16 = torch.promote_types(x.dtype, h16)
        drop_active = self.training and not isinstance(self.drop_path, torch.nn.Identity)
        cw1, cb1, cw2, cb2 = self.cpe1.weight, self.cpe1.bias, self.cpe2.weight, self.cpe2.bias
        fused = (torch.is_grad_enabled() and not self.resscale
                 and not isinstance(self.layer_scale1, LayerScale)
                 and not isinstance(self.layer_scale2, LayerScale))
        if fused:
            y, xn = DwResLN.apply(x, cw1, cb1, self.norm1.weight, self.norm1.bias,
                                  amp16 or x.dtype == h16 or cw1.dtype == h16,
                                  h16 if amp16 else x.dtype)
        else:
            y = fused_dwconv(x, cw1, cb1, residual_mode=0,
                             fp16_in=amp16 or x.dtype == h16 or cw1.dtype == h16)
            xn = (fused_layernorm(y, self.norm1.weight, self.norm1.bias,
                                       out_dtype=h16 if amp16 else y.dtype))
        mm = self.token_mixer(xn, pos_enc)
        if fused:
            m = self.drop_path(mm) if drop_active else mm
            s_dtype = torch.promote_types(y.dtype, m.dtype)
            y2, x2 = ResDwResLN.apply(y, m, cw2, cb2, self.norm2.weight, self.norm2.bias,
                                     amp16 or s_dtype == h16 or cw2.dtype == h16,
                                     h16 if amp16 else s_dtype)
            mm2 = self.mlp(x2)
            return y2 + (self.drop_path(mm2) if drop_active else mm2)
        if self.resscale:
            ls = self.layer_scale1
            mm_ = self.drop_path(mm)
            s = (fused_residual(y, mm_, ls.weight.reshape(-1), ls.bias, fp16_affine=amp16,
                                     out_dtype=_res16 if amp16 else y.dtype))
        elif isinstance(self.layer_scale1, LayerScale):
            ls = self.layer_scale1
            if drop_active:
                s = y + self.drop_path(ls(mm))
            else:
                s = (fused_residual(mm, y, ls.weight.reshape(-1), ls.bias, fp16_affine=amp16,
                                         out_dtype=_res16 if amp16 else y.dtype))
        else:
            s = y + self.drop_path(mm)
        y = fused_dwconv(s, cw2, cb2, residual_mode=0,
                         fp16_in=amp16 or s.dtype == h16 or cw2.dtype == h16)
        x2 = (fused_layernorm(y, self.norm2.weight, self.norm2.bias,
                                   out_dtype=h16 if amp16 else y.dtype))
        mm2 = self.mlp(x2)
        if self.resscale:
            ls = self.layer_scale2
            mm2_ = self.drop_path(mm2)
            out = (fused_residual(y, mm2_, ls.weight.reshape(-1), ls.bias, fp16_affine=amp16,
                                       out_dtype=_res16 if amp16 else y.dtype))
        elif isinstance(self.layer_scale2, LayerScale):
            ls = self.layer_scale2
            if drop_active:
                out = y + self.drop_path(ls(mm2))
            else:
                out = (fused_residual(mm2, y, ls.weight.reshape(-1), ls.bias, fp16_affine=amp16,
                                           out_dtype=_res16 if amp16 else y.dtype))
        else:
            out = y + self.drop_path(mm2)
        return out

class BasicLayer(nn.Module):
    """ A basic Swin Transformer layer for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
        fused_window_process (bool, optional): If True, use one kernel to fused window shift & window partition for acceleration, similar for the reversed part. Default: False
    """

    def __init__(self,
                 image_size=None,
                 embed_dim=64,
                 depth=4,
                 num_heads=4,
                 window_size=7,
                 window_dilation=1,
                 global_mode=False,
                 use_rpb=False,
                 sr_ratio=1,
                 ffn_dim=96,
                 drop_path=0,
                 layerscale=False,
                 resscale=False,
                 layer_init_values=1e-6,
                 norm_layer=LayerNorm2d,
                 use_checkpoint=0,
            ):

        super().__init__()

        self.embed_dim = embed_dim
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.rope = RoPE(embed_dim, num_heads)

        # build blocks
        self.blocks = nn.ModuleList()
        for i in range(depth):
            block = Block(embed_dim=embed_dim,
                          num_heads=num_heads,
                          window_size=window_size,
                          window_dilation=window_dilation,
                          global_mode=global_mode,
                          ffn_dim=ffn_dim,
                          drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                          layerscale=layerscale,
                          resscale=resscale,
                          layer_init_values=layer_init_values,
                          norm_layer=norm_layer,
                          image_size=image_size,
                          use_rpb=use_rpb,
                          sr_ratio=sr_ratio,
            )
            self.blocks.append(block)

    def forward(self, x):
        pos_enc = self.rope((x.shape[2:]))
        for i, blk in enumerate(self.blocks):
            if i < self.use_checkpoint and x.requires_grad:
                x = checkpoint.checkpoint(blk, x, pos_enc, use_reentrant=False)
            else:
                x = blk(x, pos_enc)
        return x

def stem(in_chans=3, embed_dim=96):
    return nn.Sequential(
            nn.Conv2d(in_chans, embed_dim//2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim//2),
            nn.GELU(),
            nn.Conv2d(embed_dim//2, embed_dim//2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim//2),
            nn.GELU(),
            nn.Conv2d(embed_dim//2, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim)
        )

class A2Mamba(nn.Module):

    def __init__(self,
                 image_size=224,
                 in_chans=3,
                 num_classes=1000,
                 embed_dims=[64, 128, 256, 512],
                 depths=[2, 2, 6, 2],
                 num_heads=[2, 4, 8, 16],
                 window_size=[7, 7, 7, 7],
                 window_dilation=[1, 1, 1, 1],
                 use_rpb=False,
                 sr_ratio=[8, 4, 2, 1],
                 mlp_ratios=[4, 4, 4, 4],
                 drop_rate=0,
                 drop_path_rate=0,
                 projection=1024,
                 layerscales=[False, False, False, False],
                 resscales=[False, False, False, False],
                 layer_init_values=[1, 1, 1, 1],
                 norm_layer=LayerNorm2d,
                 return_features=False,
                 use_checkpoint=[0, 0, 0, 0]):
        super().__init__()

        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dims[0]
        self.num_features = embed_dims[-1]
        self.mlp_ratios = mlp_ratios
        self.return_features = return_features

        # split image into non-overlapping patches
        self.patch_embed = stem(in_chans=in_chans, embed_dim=embed_dims[0])

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # input resolution
        image_size = to_2tuple(image_size)
        image_size = [(image_size[0]//2**(i+2), image_size[1]//2**(i+2)) for i in range(4)]

        # build layers
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                embed_dim=embed_dims[i_layer],
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size[i_layer],
                window_dilation=window_dilation[i_layer],
                global_mode=(i_layer==3),
                use_rpb=use_rpb,
                sr_ratio=sr_ratio[i_layer],
                ffn_dim=int(mlp_ratios[i_layer]*embed_dims[i_layer]),
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                layerscale=layerscales[i_layer],
                resscale=resscales[i_layer],
                layer_init_values=layer_init_values[i_layer],
                norm_layer=norm_layer,
                image_size=image_size[i_layer],
                use_checkpoint=use_checkpoint[i_layer],
            )

            downsample = nn.Sequential(
                nn.Conv2d(embed_dims[i_layer], embed_dims[i_layer+1], kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(embed_dims[i_layer+1])
            ) if (i_layer < self.num_layers - 1) else nn.Identity()

            self.layers.append(layer)
            self.layers.append(downsample)

        self.classifier = nn.Sequential(
            nn.Conv2d(self.num_features, projection, kernel_size=1),
            nn.BatchNorm2d(projection),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(projection, num_classes, kernel_size=1) if num_classes > 0 else nn.Identity(),
        )

        self.apply(self._init_weights)

        if torch.distributed.is_initialized():
            self = nn.SyncBatchNorm.convert_sync_batchnorm(self)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward_features(self, x):

        x = self.patch_embed(x)
        out = []
        idx = 0
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i%2 == 0:
                out.append(x)
                idx += 1

        return tuple(out)

    def forward(self, x):
        if self.return_features:
            return self.forward_features(x)
        else:
            x = self.patch_embed(x)
            for layer in self.layers:
                x = layer(x)
            x = self.classifier(x).flatten(1)
        return x

    def flops(self, shape=(3, 224, 224)):

        supported_ops={
            "prim::PythonOp.SelectiveScanStateFn": selective_scan_state_flop_jit,
            "prim::PythonOp.NeighborhoodAttention2DQKAutogradFunction": qk_2d_rpb_flop,
            "prim::PythonOp.NeighborhoodAttention2DAVAutogradFunction": av_2d_flop,
        }

        model = copy.deepcopy(self)

        if torch.cuda.is_available:
            model.cuda()
        model.eval()

        input = torch.randn((1, *shape), device=next(model.parameters()).device)
        params = parameter_count(model)[""]
        Gflops, unsupported = flop_count(model=model, inputs=(input,), supported_ops=supported_ops)

        del model, input
        return (sum(Gflops.values()) * 1e9, params)

def _cfg(url=None, **kwargs):
    return {
        'url': url,
        'num_classes': 1000,
        'input_size': (3, 224, 224),
        'crop_pct': 0.9,
        'interpolation': 'bicubic',  # 'bilinear' or 'bicubic'
        'mean': IMAGENET_DEFAULT_MEAN,
        'std': IMAGENET_DEFAULT_STD,
        'classifier': 'classifier',
        **kwargs,
    }

@register_model
def a2mamba_fast_n(pretrained=None, pretrained_cfg=None, **args):
    # Nano model
    model = A2Mamba(
        embed_dims=[32, 64, 128, 192],
        depths=[2, 2, 8, 2],
        num_heads=[2, 2, 4, 8],
        window_size=[11, 9, 7, 7],
        window_dilation=[1, 1, 1, 1],
        mlp_ratios=[4, 4, 3, 3],
        layerscales=[False, False, False, False],
        use_rpb=True,
        norm_layer=LayerNorm2d,
        **args,
    )
    model.default_cfg = _cfg()

    if pretrained:
        pretrained = 'https://huggingface.co/LMMM2025/A2Mamba/resolve/main/a2mamba_pretrained_weights/a2mamba_nano.pth'
        load_checkpoint(model, pretrained)

    return model

@register_model
def a2mamba_fast_t(pretrained=None, pretrained_cfg=None, **args):
    # Tiny model
    model = A2Mamba(
        embed_dims=[48, 96, 256, 448],
        depths=[2, 2, 10, 2],
        num_heads=[2, 4, 8, 16],
        window_size=[11, 9, 7, 7],
        window_dilation=[1, 1, 1, 1],
        mlp_ratios=[4, 4, 3, 3],
        layerscales=[False, False, False, False],
        use_rpb=True,
        norm_layer=LayerNorm2d,
        **args,
    )
    model.default_cfg = _cfg()

    if pretrained:
        pretrained = 'https://huggingface.co/LMMM2025/A2Mamba/resolve/main/a2mamba_pretrained_weights/a2mamba_tiny.pth'
        load_checkpoint(model, pretrained)

    return model

@register_model
def a2mamba_fast_s(pretrained=None, pretrained_cfg=None, **args):
    # Small model
    model = A2Mamba(
        embed_dims=[64, 128, 320, 512],
        depths=[2, 4, 12, 4],
        num_heads=[2, 4, 10, 16],
        window_size=[11, 9, 7, 7],
        window_dilation=[1, 1, 1, 1],
        mlp_ratios=[4, 4, 3, 3],
        resscales=[False, False, True, True],
        use_rpb=True,
        norm_layer=LayerNorm2d,
        **args,
    )
    model.default_cfg = _cfg()

    if pretrained:
        pretrained = 'https://huggingface.co/LMMM2025/A2Mamba/resolve/main/a2mamba_pretrained_weights/a2mamba_small.pth'
        load_checkpoint(model, pretrained)

    return model

@register_model
def a2mamba_fast_b(pretrained=None, pretrained_cfg=None, **args):
    # Base model
    model = A2Mamba(
        embed_dims=[96, 192, 384, 512],
        depths=[4, 6, 12, 6],
        num_heads=[4, 8, 12, 16],
        window_size=[11, 9, 7, 7],
        window_dilation=[1, 1, 1, 1],
        mlp_ratios=[4, 4, 3.75, 3.75],
        layerscales=[True, True, True, True],
        layer_init_values=[1, 1, 1e-6, 1e-6],
        use_rpb=True,
        norm_layer=LayerNorm2d,
        **args,
    )
    model.default_cfg = _cfg(crop_pct=0.95)

    if pretrained:
        pretrained = 'https://huggingface.co/LMMM2025/A2Mamba/resolve/main/a2mamba_pretrained_weights/a2mamba_base.pth'
        load_checkpoint(model, pretrained)

    return model

@register_model
def a2mamba_fast_l(pretrained=None, pretrained_cfg=None, **args):
    model = A2Mamba(
        embed_dims=[112, 224, 512, 720],
        depths=[4, 6, 12, 6],
        num_heads=[4, 8, 16, 30],
        window_size=[11, 9, 7, 7],
        window_dilation=[1, 1, 1, 1],
        mlp_ratios=[4, 4, 4, 4],
        layerscales=[True, True, True, True],
        layer_init_values=[1, 1, 1e-6, 1e-6],
        use_rpb=True,
        norm_layer=LayerNorm2d,
        **args,
    )
    model.default_cfg = _cfg(crop_pct=0.975)

    if pretrained:
        pretrained = 'https://huggingface.co/LMMM2025/A2Mamba/resolve/main/a2mamba_pretrained_weights/a2mamba_large.pth'
        load_checkpoint(model, pretrained)

    return model
