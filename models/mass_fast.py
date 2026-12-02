"""Accelerated drop-in replacement for the plug-and-play MASS block (`mass.py`).

Same constructor, same parameters and the same ``forward(x)`` contract (a
``(B, C, H, W)`` tensor in and out), with forward *and* backward running through
the Triton kernels in ``ops/``: the two neighbourhood-attention branches, the
RoPE split, the depthwise convolutions, the layer norms, the state-space scan
and the epilogue all use the fused implementations.

``mass.MASS`` is `a2mamba.Attention` with the global branch disabled and its own
RoPE tables, so the accelerated mixer is the fast attention with the same
attributes; only the tables are memoised per resolution, whereas ``mass.py``
rebuilds them (a dozen kernels) on every call.
"""
import os
import sys

import torch

if __package__ in (None, ''):          # `python mass_fast.py`: import the package by its folder name
    from importlib import import_module

    _here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(_here))
    _base = import_module(f'{os.path.basename(_here)}.a2mamba_fast')
    Attention, RoPE = _base.Attention, _base.RoPE
else:
    from .a2mamba_fast import Attention, RoPE


class MASS(Attention):
    """MASS token mixer, accelerated.  ``x``: (B, C, H, W) -> (B, C, H, W)."""

    def __init__(self,
                 embed_dim=64,
                 num_heads=2,
                 window_size=7,
                 window_dilation=1,
                 use_rpb=False):
        super().__init__(embed_dim=embed_dim,
                         num_heads=num_heads,
                         window_size=window_size,
                         window_dilation=window_dilation,
                         global_mode=False,
                         use_rpb=use_rpb)
        self.rope = RoPE(embed_dim, num_heads)

    def forward(self, x):
        B, C, H, W = x.shape
        sd = self.__dict__
        if sd.get('_pos_enc_hw') != (H, W):
            sd['_pos_enc'] = self.rope((H, W))
            sd['_pos_enc_hw'] = (H, W)
        return super().forward(x, sd['_pos_enc'])


if __name__ == '__main__':

    from timm.utils import random_seed
    random_seed(6)

    device = torch.device('cuda')
    x = torch.randn(1, 64, 32, 32).to(device)
    model = MASS(embed_dim=64,
                 num_heads=2,
                 window_size=[11, 9],
                 window_dilation=1,
                 use_rpb=True).to(device)
    print(model)
    model.eval()

    y = model(x)
    print(y.shape)
