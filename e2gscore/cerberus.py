"""Cerberus on any computer. Its makers' code leaves two steps to mamba-ssm's GPU kernels, which run only on Linux with an NVIDIA GPU and
need a C compiler: GatedNorm and scan() are the same steps in plain PyTorch."""
import torch
from torch.nn import Module, Parameter
from torch.nn.functional import silu

from .pieces import in_pieces


class GatedNorm(Module):
    """Each position divided by its root mean square, then weighted and gated by z."""

    def __init__(self, size, eps=1e-5, norm_before_gate=True, device=None, dtype=None):
        super().__init__()
        self.eps, self.weight = eps, Parameter(torch.ones(size, device=device, dtype=dtype))

    def forward(self, x, z):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight * silu(z)


def scan(x, dt, A, B, C, chunk_size=None, D=None, z=None, seq_idx=None, initial_states=None):
    """The state-space scan: h[t] = exp(A dt[t]) h[t-1] + dt[t] B[t] x[t], and y[t] = C[t] h[t].

    x (batch, length, heads, width), dt (batch, length, heads), A (heads), B and C (batch, length, 1, 1): a state of one number.
    The length is cut into chunks. They are scanned side by side, and then each one gets what the chunks before it left behind."""
    if any(v is not None for v in (D, z, seq_idx, initial_states)) or B.shape[2:] != (1, 1) or C.shape[2:] != (1, 1):
        raise NotImplementedError("this is not how Cerberus uses the scan")
    batch, length, heads, width = x.shape
    steps = next(n for n in range(int(length ** 0.5), 0, -1) if length % n == 0)                # in a chunk
    fade = (A * dt).view(batch, -1, steps, heads, 1)
    new = (x * (dt[..., None] * B)).view(batch, -1, steps, heads, width)
    h, inside = 0, []
    for decay, n in zip(fade.exp().unbind(2), new.unbind(2)):                                   # every chunk by itself
        h = decay * h + n
        inside.append(h)
    before, h = [torch.zeros_like(h[:, 0])], h.unbind(1)
    for decay, end in zip(fade.sum(2).exp().unbind(1), h[:-1]):                                 # what is left at the end of each one
        before.append(decay * before[-1] + end)
    states = torch.stack(inside, 2) + fade.cumsum(2).exp() * torch.stack(before, 1)[:, :, None]
    return states.view(batch, length, heads, width) * C


def encode(trunk, dna):
    """The convolutions: (batch, 4, length) -> (batch, channels, length / 32)."""
    trunk[0].grad_checkpoint = trunk[1].grad_checkpoint = False
    return in_pieces(lambda piece: trunk[1](trunk[0](piece, 0), 0)[0], dna)


def install():
    """Have Cerberus's own code, and the engine, use these."""
    import backend_cerberus
    import ism_fast_cerberus
    from baskerville import layers

    def embed(self, dna):
        trunk = self.model.trunk
        trunk[2].grad_checkpoint = dna.requires_grad
        return trunk[2](encode(trunk, dna))

    layers.RMSNormGated, layers.mamba_chunk_scan_combined, layers._import_mamba = GatedNorm, scan, lambda: None
    backend_cerberus.CerberusBackend._embs = embed
    ism_fast_cerberus.CerberusISMSession._encode = lambda self, dna: encode(self.m.trunk, dna)
