#!/usr/bin/env python3
"""Cerberus's cached ISM equals a full forward for every shuffle, in double precision, on the CPU.

    python3 tests/test_ism_fast_cerberus.py          # needs torch and baskerville; no weights, no GPU

CerberusISMSession runs on baskerville's own ConvDNA and ConvTower (small, random weights). Cerberus's Hydra blocks need a
GPU, so a stand-in that mixes the whole window, as they do, takes their place, and so does a small random head. Checked:
  1. FIELD   how far one changed base reaches through the convolutions, against ism_fast.RF_BP, which the cache relies on;
  2. EQUAL   every shuffle's readout, at edits in the middle, beside the window's edges and clipped by them, one shuffle
             at a time and three together;
  3. CATCHES with the splice cut back to the edit itself, which leaves stale positions, 2 fails.
"""
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(HERE, "addons"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from baskerville.blocks import ConvDNA, ConvTower  # noqa: E402

import cerberus_register  # noqa: E402,F401  (the model the session is registered for)
import ism_fast as F  # noqa: E402
import ism_fast_cerberus as C  # noqa: E402

L, TRACKS = 1 << 15, (3, 1, 6)                                        # 32 kb: 1,024 positions of 32 bp
FAILED = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILED.append(name)


def mix(x):
    """Every position reads the whole window, in both directions, as Hydra blocks do."""
    n = x.shape[2]
    return x + (torch.cumsum(x, 2) + torch.flip(torch.cumsum(torch.flip(x, (2,)), 2), (2,))) / n


class Backend:
    """What CerberusISMSession uses of backend_cerberus.CerberusBackend."""

    def __init__(self):
        torch.manual_seed(0)
        torch.set_default_dtype(torch.float64)
        conv = [ConvDNA(out_channels=16, kernel_size=13, pool_size=2),
                ConvTower(in_channels=16, out_channels=32, kernel_size=5, divisible_by=8, norm_type="batch", pool_size=2,
                          repeat=4)]
        for m in conv:
            m.eval()
            for b in m.modules():
                if isinstance(b, torch.nn.BatchNorm1d):               # trained statistics are not the defaults
                    b.running_mean.normal_(0, 0.3)
                    b.running_var.uniform_(0.5, 2.0)
        self.model = SimpleNamespace(trunk=conv + [mix])
        self._torch, self.device = torch, "cpu"
        self.meta = SimpleNamespace(seq_len=L, n_bins=L // C.BIN, bin_size=C.BIN, crop_bins=0)
        self._narrow = tuple(range(8))
        self.w = torch.randn(8, 32)

    def _select(self, r):
        pass

    def _tensor(self, x):
        return torch.from_numpy(np.ascontiguousarray(x.T))[None]

    def _head(self, e, tracks):
        return torch.einsum("tc,bcn->btn", self.w[tracks], e).exp()

    def forward(self, x):                                             # the whole network on one sequence
        with torch.no_grad():
            t = self._tensor(x)
            e = mix(self.model.trunk[1](self.model.trunk[0](t, 0), 0)[0])
            return self._head(e, torch.arange(8))[0].numpy().T        # (n_bins, tracks)


class Scalar:
    """Reads rows of some columns, as the engine's gene scalar does (y[lo:hi, tracks])."""
    bins, tracks = (7, 200, 201, 900), TRACKS

    def __call__(self, y):
        lo = min(self.bins)
        hi = max(max(self.bins) + 1, lo + 2)
        rows = [b - lo for b in self.bins]
        return np.log(y[lo:hi, list(self.tracks)][rows].sum())


def edits(rng):
    """(p, q) of 2,000 bp edits: interior, beside each window edge, and clipped at each edge (as ism_map clips)."""
    for m in (L // 3, L // 2 + 777, 900, L - 900, 1000, L - 1000, 100, L - 100):
        p, q = max(0, m - 1000), min(L, m + 1000)
        yield p, q


def largest_difference(backend, session, scalar, x, rng):
    """Over the edits: the largest |cached - full| readout, over the full readouts' spread."""
    worst, spread = 0.0, 0.0
    u = scalar(backend.forward(x))
    for p, q in edits(rng):
        xs = []
        for _ in range(3):
            y = x.copy()
            y[p:q] = np.eye(4)[rng.integers(0, 4, q - p)]
            xs.append(y)
        fast = session.variants(xs, p, q)
        full = [scalar(backend.forward(y)) for y in xs]
        fast = [scalar(y) for y in fast]
        worst = max(worst, max(abs(a - b) for a, b in zip(fast, full)))
        spread = max(spread, max(abs(b - u) for b in full))
    return worst, spread


def main():
    rng = np.random.default_rng(0)
    backend, scalar = Backend(), Scalar()
    x = np.eye(4)[rng.integers(0, 4, L)]

    # ---- 1. how far one changed base reaches
    conv = lambda y: backend.model.trunk[1](backend.model.trunk[0](backend._tensor(y), 0), 0)[0][0].numpy()
    with torch.no_grad():
        base, reach = conv(x), 0
        for m in range(L // 2, L // 2 + 64, 7):
            y = x.copy()
            y[m] = np.roll(y[m], 1)
            hit = np.flatnonzero(np.abs(conv(y) - base).max(axis=0) > 1e-12)
            reach = max(reach, int(m - hit.min() * C.BIN), int((hit.max() + 1) * C.BIN - m))
    check(f"one changed base reaches {reach} bp through the convolutions, within RF_BP = {F.RF_BP}",
          reach <= F.RF_BP)

    # ---- 2. every edit's shuffles equal full forwards
    session = C.CerberusISMSession(backend, x, 1, scalar)
    check("the wild type's readout equals the full forward's",
          abs(scalar(session.wt()) - scalar(backend.forward(x))) < 1e-11)
    for batch in ("1", "3"):
        os.environ["SCORE_EG_ISM_BATCH"] = batch                      # the CPU's default is one shuffle at a time
        worst, spread = largest_difference(backend, session, scalar, x, rng)
        check(f"{batch} at a time: every shuffle's readout equals the full forward's, at 8 edits, interior, beside and "
              "clipped by the edges", spread > 1e-3 and worst < 1e-9 * spread,
              f"largest difference {worst:.1e}, largest effect {spread:.1e}")

    # ---- 3. the check notices a splice that leaves stale positions
    real = C.patch_spans
    C.patch_spans = lambda p, q, length: ((real(p, q, length)[0]), (p // 128 * 128, -(-q // 128) * 128))
    worst, spread = largest_difference(backend, session, scalar, x, rng)
    C.patch_spans = real
    check("a splice cut back to the edit itself is noticed", worst > 1e-6 * spread, f"difference {worst:.1e}")

    print(f"\n{'ALL PASS' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
