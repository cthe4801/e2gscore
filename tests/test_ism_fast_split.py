#!/usr/bin/env python3
"""Cached ISM for a model that defines encode and decode, on a small torch model (the one tests/test_example_backend.py
registers) with a longer input.

    python3 tests/test_ism_fast_split.py          # needs torch; the CPU, seconds

A model whose split holds is cached: its draws equal a full forward pass for every shuffle, and it encodes a small part of
the window for each. A model whose split does not hold is caught by what encode returns, or by its readout, and runs the
full loop instead, so its draws are the full loop's to the last bit:
  an encoder that reads the whole sequence, one that depends on where a stretch lies, one that reads further than the
  default margin (which widens), one that refuses a shorter input or returns positions that do not cover it, a decode that
  disagrees with forward, and one that fails.
"""
import dataclasses
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(HERE, "tests"), os.path.join(HERE, "addons"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import numpy as np  # noqa: E402
import torch  # noqa: E402

import registry as R  # noqa: E402
import score_eg as S  # noqa: E402
import test_example_backend as T  # noqa: E402  (registers `model: example`)
import ism_fast as F  # noqa: E402

META = dataclasses.replace(T.EXAMPLE_META, name="example-long", seq_len=1 << 16, n_bins=496)
FAILED = []


def build(theta, device="cpu", fasta=None):
    return T.ExampleBackend(S.MODEL_META["example-long"], device=device)


R.register_model(META, "torch; the weights are seeded", build)
torch.set_num_threads(2)


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILED.append(name)


class Counted(T.ExampleBackend):
    """The example, counting the bases its encode reads."""
    SYNTHETIC_SEQUENCE = True                       # S.one_hot makes a sequence, so no FASTA
    bases = 0

    def encode(self, x, replicate):
        type(self).bases += len(x)
        return super().encode(x, replicate)


class Arrays(Counted):
    """Encodings as NumPy arrays in a dict, one of them at twice the stride, as a U-Net's skips are."""
    def encode(self, x, replicate):
        plus, minus = super().encode(x, replicate)
        coarse = torch.nn.functional.avg_pool1d(plus, 2)
        return {"a": plus.numpy(), "b": minus.numpy(), "c": coarse.numpy()}

    def decode(self, z, replicate):
        assert z["c"].shape[-1] * 2 == z["a"].shape[-1]
        return super().decode([torch.as_tensor(z["a"]), torch.as_tensor(z["b"])], replicate)


class ReadsFar(Counted):
    """An encoder that reads 3 kb around every position: beyond the default margin, which must widen."""
    def encode(self, x, replicate):
        return [torch.nn.functional.avg_pool1d(z, 49, 1, 24, count_include_pad=False) for z in super().encode(x, replicate)]


class ReadsAll(Counted):
    """A normalisation over the whole sequence, as LayerNorm or GroupNorm over positions is."""
    def encode(self, x, replicate):
        return [z - z.mean(dim=-1, keepdim=True) for z in super().encode(x, replicate)]


class Positioned(Counted):
    """An encoding that depends on where a stretch lies in the sequence it was cut from."""
    def encode(self, x, replicate):
        out = super().encode(x, replicate)
        ramp = torch.linspace(0, 1, out[0].shape[-1])
        return [z * (1 + ramp) for z in out]


class LongOnly(Counted):
    def encode(self, x, replicate):
        assert len(x) == META.seq_len, "a fixed-length model"
        return super().encode(x, replicate)


class Uneven(Counted):
    """Positions that do not divide the input: a crop inside encode."""
    def encode(self, x, replicate):
        return [z[..., 1:] for z in super().encode(x, replicate)]


class Disagrees(Counted):
    """decode gives a prediction of its own, 2% from forward's."""
    def forward(self, x, replicate):
        return 1.02 * super().forward(x, replicate)


class Broken(Counted):
    """A decode that fails, in a model whose forward does not use it."""
    def decode(self, z, replicate):
        raise ValueError("decode is not written yet")

    def forward(self, x, replicate):
        with torch.no_grad():
            return self._decode(self._encode(self._tensor(x))).double().cpu().numpy()


class ReplicateBlind(Counted):
    """forward swaps in each replicate's weights, encode and decode do not."""
    def forward(self, x, replicate):
        return (1 + 0.1 * (replicate - 1)) * super().forward(x, 1)


def draws(backend, theta, loop, r=1):
    rho = S.resolve(theta, backend.meta)
    w = S.Window(start=0, length=META.seq_len)
    gene = S.Gene(gid="GSYN", chrom="chrS", strand="+", provided_tss=META.seq_len // 2, gencode_tss=(META.seq_len // 2,),
                  exons=((META.seq_len // 2 - 300, META.seq_len // 2 + 700),))
    mids = (META.seq_len // 2 + 300, 5000, META.seq_len - 1200)                              # inside, and by each edge
    enhancers = [S.Enhancer(chrom="chrS", start=m - 150, end=m + 150, eid=f"E{i}") for i, m in enumerate(mids)]
    a = S.Aug(0, False)
    with S.augmented_frame(a):
        D, u = loop(gene, enhancers, w, r, a, theta, rho, backend)
    return u, {k: np.asarray(v) for k, v in D.items()}


def main():
    theta = S.fill_defaults(S.apply_overrides(S.load_config(
        os.path.join(HERE, "configs", "unified-t1-backbone-enformer-pertrack-ism.yaml")),
        ["model=example-long", "ism_shuffles=2"]))
    S.validate(theta)
    F.check_sizes()

    print("encode and decode that hold:")
    for cls in (Counted, Arrays, ReadsFar):
        F.REACH.clear()
        cls.bases = 0
        u0, full = draws(cls(META), theta, F._ORIG)
        cls.bases = 0
        before = dict(F.STATS)
        u1, fast = draws(cls(META), theta, F._ism_map_in_frame_fast)
        size = {k: abs(full[k]).max() for k in full}
        worst = max(abs(fast[k] - full[k]).max() for k in full)
        n = sum(map(len, full.values()))                                # shuffles; the first pass and one check encode all
        share = (cls.bases - 2 * META.seq_len) / (n * META.seq_len)     # of the bases full passes would encode
        check(f"{cls.__name__}: cached, draws equal a full pass's ({n} shuffles)",
              set(full) == set(fast) and np.allclose(u0, u1) and worst < 1e-5 * max(1e-9, max(size.values())) and
              F.STATS["fallback"] == before["fallback"],
              f"largest difference {worst:.1e}, largest effect {max(size.values()):.1e}; encoded {share:.0%} of the bases")
        check(f"{cls.__name__}: ... and the cache encodes a small part of them", share < 0.6)
        if cls is ReadsFar:
            check("ReadsFar: its margin widened", F.REACH[cls] > F.RF_BP, f"{F.REACH[cls]} bp, from {F.RF_BP}")

    print("encode and decode that do not hold, caught:")
    for cls in (ReadsAll, Positioned, LongOnly, Uneven, Disagrees, Broken):
        F.REACH.clear()
        u0, full = draws(cls(META), theta, F._ORIG)
        before = F.STATS["fallback"]
        backend = cls(META)
        u1, fast = draws(backend, theta, F._ism_map_in_frame_fast)
        again = draws(backend, theta, F._ism_map_in_frame_fast)        # a second window goes straight to the full loop
        why = getattr(backend, "_full_loop_because", "")
        check(f"{cls.__name__}: runs the full loop, with its draws to the last bit",
              bool(why) and F.STATS["fallback"] == before + 2 and np.array_equal(u0, u1) and np.array_equal(u0, again[0])
              and all(np.array_equal(full[k], fast[k]) for k in full), why[:110])

    print("a split that ignores the replicate:")
    F.REACH.clear()
    backend = ReplicateBlind(META)
    for r in (1, 2):
        u0, full = draws(backend, theta, F._ORIG, r)
        u1, fast = draws(backend, theta, F._ism_map_in_frame_fast, r)
        same = np.array_equal(u0, u1) and all(np.array_equal(full[k], fast[k]) for k in full)
        check(f"replicate {r}: " + ("cached, draws equal the full loop's" if r == 1 else "caught, draws are the full loop's"),
              same and bool(getattr(backend, "_full_loop_because", "")) == (r == 2),
              getattr(backend, "_full_loop_because", "")[:110])

    print(f"\n{'ALL PASS' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
