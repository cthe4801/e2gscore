"""The convolutions at the start of a model, run piece by piece. They only read the DNA near each position, so the numbers are the same, and a
gradient takes a fraction of the memory."""
import torch
from torch.utils.checkpoint import checkpoint

PIECE, MARGIN, BIN = 1 << 16, 1024, 32          # bp. The convolutions read less than MARGIN to either side of a 32 bp bin


def in_pieces(convolve, dna):
    """convolve(dna): (batch, 4, length) -> (batch, channels, length / 32)."""
    out = []
    for start in range(0, dna.shape[2], PIECE):
        left = max(0, start - MARGIN)
        piece = dna[:, :, left:start + PIECE + MARGIN]
        bins = checkpoint(convolve, piece, use_reentrant=False) if dna.requires_grad else convolve(piece)
        out.append(bins[:, :, (start - left) // BIN:][:, :, :PIECE // BIN])
    return torch.cat(out, 2)


def borzoi(model, dna):
    """Borzoi and Flashzoi up to their last layers, as the engine runs them for a gradient (backend_borzoi.py), with the convolutions in pieces."""
    def again(layer, x):                        # computed again for the gradient, instead of kept
        return checkpoint(layer, x, use_reentrant=False)

    fine = in_pieces(lambda piece: model.res_tower(model.conv_dna(piece)), dna)
    coarse = again(model.unet1, fine)
    x = model._max_pool(coarse).permute(0, 2, 1)
    for block in model.transformer:
        x = checkpoint(block, x, use_reentrant=True)
    x = again(model.upsampling_unet1, x.permute(0, 2, 1)) + again(model.horizontal_conv1, coarse)
    x = again(model.upsampling_unet0, again(model.separable1, x)) + again(model.horizontal_conv0, fine)
    return model.crop(again(model.separable0, x).permute(0, 2, 1)).permute(0, 2, 1)
