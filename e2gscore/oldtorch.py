"""PyTorch 2.2 is the last one for old computers (environments.py). These are the parts of newer ones that the models use."""
import torch
from torch.nn import Module, Parameter


class RMSNorm(Module):
    """Each position divided by its root mean square, then weighted."""

    def __init__(self, size, eps=None, elementwise_affine=True, device=None, dtype=None):
        super().__init__()
        self.eps, self.weight = eps, Parameter(torch.ones(size, device=device, dtype=dtype)) if elementwise_affine else None

    def forward(self, x):
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + (self.eps or torch.finfo(x.dtype).eps))
        return x if self.weight is None else x * self.weight


def install():
    if not hasattr(torch.nn, "RMSNorm"):
        torch.nn.RMSNorm = RMSNorm
