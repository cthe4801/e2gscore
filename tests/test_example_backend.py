#!/usr/bin/env python3
"""
test_example_backend.py -- adding a model, as a test to copy: a small torch network registered as `model: example`,
scored by input gradients and by in silico mutagenesis through the engine, and checked against its contract.

    python3 tests/test_example_backend.py          (any environment with torch; the CPU, seconds)

A model is two pieces, kept in one file here so that the example reads top to bottom:

  1. the backend (backend_<model>.py at the repository root): a score_eg.Backend subclass. `forward` maps a one-hot
     window (seq_len, 4; A C G T, N an all-zero row) to predictions (n_bins, n_tracks) on the output grid and alone
     serves `method: ism`; written as `encode` then `decode`, as here, it also makes ISM faster (E2GScore caches encode).
     `scalar_gradient` returns the input gradient of the gene readout and serves `method: gradient`. Torch is imported inside the class: score.py imports every registration, also where torch
     is not installed.
  2. the registration (addons/<model>_register.py): the model's ModelMeta (geometry and tracks) and the builder of
     its backend, through addons/registry.py. score.py loads it (score.py --addon <module>, or an import line in
     score.py), and any config then runs the model with `--set model=<name>`: no config file of its own is needed.

The engine then runs the model like any other: frame guard, toy cohort, gradient and ISM tables. Last,
scripts/check_backend.py's checks (shapes, frames, strands, determinism, gradient against central differences) run on
it, as they would on a real model with `--config ... --set model=<name> --gene ENSG... --fasta hg38.fa`, and on eight
broken copies of it, each of which they must fail.
"""
import importlib.util
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(HERE, "addons"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import score  # noqa: E402,F401  the engine as score.py runs it, every registration included
import registry as R  # noqa: E402
import score_eg as S  # noqa: E402


# ---- 1. the backend ------------------------------------------------------------------------------------------------
class ExampleBackend(S.Backend):
    """Two convolutions with seeded weights, standing in for a trained model: CAGE on the '+' strand (track 0) and
    the '-' strand (track 1) in 128 bp bins, each bin seeing about 1.6 kb either side. The '-' track is the same
    network read on the reverse complement, so the toy is strand-symmetric, as a model trained with reverse-complement
    augmentation nearly is. Like most models it predicts only the centre of its input: 64 bins in, the central 48 out
    (meta.crop_bins = 8 on each side)."""

    def __init__(self, meta, device="cpu"):
        import torch
        torch.backends.cudnn.allow_tf32 = False             # fp32 throughout: no TF32 on a GPU
        torch.backends.cuda.matmul.allow_tf32 = False
        self.meta, self.device, self.torch = meta, device, torch
        self.local = torch.nn.Sequential(torch.nn.Conv1d(4, 8, 15, padding=7), torch.nn.Softplus(),
                                         torch.nn.AvgPool1d(meta.bin_size))             # reads nearby DNA only
        self.rest = torch.nn.Sequential(torch.nn.Conv1d(8, 1, 25, padding=12), torch.nn.Softplus())
        self.net = torch.nn.Sequential(self.local, self.rest)
        g = torch.Generator().manual_seed(0)                # a real backend loads its checkpoint here
        with torch.no_grad():
            for p in self.net.parameters():
                p.copy_(0.3 * torch.randn(p.shape, generator=g))
        self.net.eval().requires_grad_(False).to(device)    # eval: no dropout; frozen weights save no activations

    def _encode(self, t):
        """(1, 4, n bp) -> the two strands' local encodings, each (1, 8, n / 128), in the input's own order."""
        return [self.local(t), self.local(t.flip((1, 2))).flip(2)]     # the reverse complement, turned back round

    def _decode(self, z):
        """The encodings -> (n_bins, n_tracks): the central n_bins of the two strands' tracks."""
        plus, minus = self.rest(z[0])[0, 0], self.rest(z[1].flip(2))[0, 0].flip(0)
        c = self.meta.crop_bins
        return self.torch.stack([plus, minus], dim=1)[c:c + self.meta.n_bins]

    def _tensor(self, x):
        return self.torch.as_tensor(x.T, dtype=self.torch.float32, device=self.device)[None]

    # forward in two halves, encode then decode. encode is the part that only reads nearby DNA, so ISM reuses it for
    # everything a shuffle does not touch; decode is the rest. `replicate` is 1 to theta["replicates"]; this model has
    # one set of weights, a model with several swaps that replicate's in first (backend_borzoi.py keeps state dicts).
    def encode(self, x, replicate):
        with self.torch.no_grad():
            return self._encode(self._tensor(x))

    def decode(self, z, replicate):
        with self.torch.no_grad():
            y = self._decode(z).double().cpu().numpy()
        # the engine reads rows by bin without checking, so a wrong crop would score silently
        assert y.shape == (self.meta.n_bins, 2), y.shape
        return y

    def forward(self, x, replicate):
        return self.decode(self.encode(x, replicate), replicate)

    def scalar_gradient(self, x, replicate, scalar_fn):
        """d scalar_fn(forward(x)) / dx, (seq_len, 4), all four channels: the engine reads the reference base's,
        less the row's mean under mean_subtract: true. scalar_fn is numpy: dU/dy is formed in float64 on the entries
        it reads, then one vector-Jacobian product carries it through the network. _dscalar_dy copies all of y twice
        per entry, nothing at this size; a large output wants a closed form (backend_enformer.py) or a torch copy of
        the gene scalar on the readout's sub-block (backend_borzoi.py)."""
        torch = self.torch
        t = self._tensor(x).requires_grad_(True)
        y = self._decode(self._encode(t))
        y64 = y.detach().double().cpu().numpy()
        self._last_u, self._last_T = float(scalar_fn(y64)), float(scalar_fn.linear(y64))  # the frame gate reads them
        dudy = S.SyntheticBackend._dscalar_dy(y64, scalar_fn)      # central differences on scalar_fn.bins x .tracks
        g, = torch.autograd.grad(y, t, grad_outputs=torch.as_tensor(dudy, dtype=y.dtype, device=y.device))
        return g[0].T.double().cpu().numpy()

    def provenance(self):
        """Merged into the run manifest's `runtime`."""
        return {"backend": "ExampleBackend (tests/test_example_backend.py)", "torch": self.torch.__version__}


# ---- 2. the registration -------------------------------------------------------------------------------------------
EXAMPLE_META = S.ModelMeta(
    name="example", seq_len=8192, bin_size=128, n_bins=48,
    has_attention=False, scalar_is_squashed=False, transform_generation="none", log_base="e",
    has_strand_column=True, tracks={("cage", "k562"): (0, 1)}, track_strand={0: "+", 1: "-"})


def build(theta, device="cuda", fasta=None):
    return ExampleBackend(S.MODEL_META["example"], device=device)


R.register_model(EXAMPLE_META, "torch; the weights are seeded", build)


# ---- 3. the test ---------------------------------------------------------------------------------------------------
FAILED = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILED.append(name)


def config(path):
    """A shipped config with the model swapped, as `score.py --config <path> --set model=example` resolves it."""
    return S.fill_defaults(S.apply_overrides(S.load_config(os.path.join(HERE, path)), ["model=example"]))


def score_cohort(theta):
    backend = S.make_backend(theta, "real", device="cpu")
    S.check_backend(theta, backend)
    rows, _ = S.run_experiment(S.toy_cohort(), theta, backend)
    return backend, rows


def main():
    grad = config("configs/unified-t1-backbone-enformer.yaml")
    ism = config("configs/unified-t1-backbone-enformer-pertrack-ism.yaml")
    rho = S.resolve(grad)
    check("registered: a model choice; tracks and strands resolve from its ModelMeta",
          "example" in S.PARAMS["model"].choices and rho.tracks == (0, 1) and rho.track_strands == ("+", "-"))

    import torch
    torch.set_num_threads(1)                                # a network this small runs fastest on one thread
    backend = S.make_backend(grad, "real", device="cpu")
    check("real runs build ExampleBackend; synthetic runs keep the engine's stand-in",
          type(backend) is ExampleBackend and type(S.make_backend(grad, "synthetic")) is S.SyntheticBackend)
    try:
        S.check_backend(dict(grad, method="attention"), backend)
        refused = ""
    except S.ConfigError as e:
        refused = str(e).splitlines()[0]
    check("a method the backend lacks is refused before any model call", "attention" in refused, refused)

    # the toy cohort's genes sit on chr1 near 4 kb, so a 16 kb chr1 holds every window
    with tempfile.TemporaryDirectory() as tmp:
        fasta = os.path.join(tmp, "toy.fa")
        seq = "".join(np.random.RandomState(1).choice(list("ACGT"), 16_384))
        with open(fasta, "w") as fh:
            fh.write(">chr1\n" + "\n".join(seq[i:i + 80] for i in range(0, len(seq), 80)) + "\n")
        S.set_reference(fasta)

        for name, theta in (("gradient", grad), ("ISM", ism)):
            backend, rows = score_cohort(theta)
            scores = np.array([float(r["score"]) for r in rows])
            check(f"{name}: every toy pair scored, finite and non-zero, frame guard passed",
                  len(rows) == 12 and all(r["in_window"] for r in rows) and np.isfinite(scores).all()
                  and (scores != 0).all() and S.FRAME_REPORT.get("status") == "passed",
                  f"{len(rows)} pairs, frame guard {S.FRAME_REPORT.get('status')}")
            check(f"{name}: a second run is identical", rows == score_cohort(theta)[1])
        score_cohort(dict(grad, tta="rc"))
        agree = S.FRAME_REPORT["agreement"]
        check("reverse-complement passes agree with forward passes (the frame agreement gate reads _last_T)",
              agree["status"] == "passed" and agree["max_abs_log_ratio"] < 1e-4, f"{agree}")

        spec = importlib.util.spec_from_file_location("check_backend", os.path.join(HERE, "scripts", "check_backend.py"))
        cb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cb)
        backend = S.make_backend(grad, "real", device="cpu")
        genes = {g.gid: g for _, g in S.toy_cohort()}
        for gene in (genes["G0"], genes["G1"]):             # one gene on each strand
            enhancers = [e for e, g in S.toy_cohort() if g.gid == gene.gid]
            w = S.anchor_windows(None, gene, grad, rho, backend)[0]
            lines = []
            failed = cb.check_adapter(grad, backend, gene, w, enhancers, S.one_hot(w, gene, backend),
                                      cb.Report(lines.append))
            print("\n".join("       " + ln for ln in lines))
            check(f"scripts/check_backend.py on {gene.gid} ({gene.strand}): every check ok", not failed, "; ".join(failed))

        # the usual mistakes, one at a time: the adapter check must fail each
        class WrongCrop(ExampleBackend):                    # a row too many each side, as with the training crop
            def forward(self, x, replicate):
                y = ExampleBackend.forward(self, x, replicate)
                return np.concatenate([y[:1], y, y[-1:]])

        class NoReadout(ExampleBackend):                    # leaves _last_u and _last_T unset
            def scalar_gradient(self, x, replicate, scalar_fn):
                g = ExampleBackend.scalar_gradient(self, x, replicate, scalar_fn)
                self._last_u = self._last_T = float("nan")
                return g

        class WrongGradient(ExampleBackend):                # a backward pass that disagrees with forward
            def scalar_gradient(self, x, replicate, scalar_fn):
                return 2 * ExampleBackend.scalar_gradient(self, x, replicate, scalar_fn)

        class ZeroGradient(ExampleBackend):                 # a gradient that never reaches the input (a detached x)
            def scalar_gradient(self, x, replicate, scalar_fn):
                return 0 * ExampleBackend.scalar_gradient(self, x, replicate, scalar_fn)

        class AbsGradient(ExampleBackend):                  # a saliency map, |gradient|, in place of the gradient
            def scalar_gradient(self, x, replicate, scalar_fn):
                return np.abs(ExampleBackend.scalar_gradient(self, x, replicate, scalar_fn))

        class NoReverse(ExampleBackend):                    # cannot read the reverse complement that tta: rc feeds it
            def forward(self, seq, replicate):
                if np.array_equal(seq, x[::-1, ::-1]):
                    raise RuntimeError("no reverse complement")
                return ExampleBackend.forward(self, seq, replicate)

        class ForwardOnlyReplicates(ExampleBackend):        # forward swaps in each replicate, scalar_gradient does not
            def forward(self, seq, replicate):
                return (1 + 0.1 * (replicate - 1)) * ExampleBackend.forward(self, seq, replicate)

        class Dropout(ExampleBackend):                      # left in training mode: each pass is another sample
            calls = 0

            def forward(self, x, replicate):
                Dropout.calls += 1
                y = ExampleBackend.forward(self, x, replicate)
                return y * (1 + 0.1 * np.random.default_rng(Dropout.calls).standard_normal(y.shape))

        class RoundOff(ExampleBackend):                     # every other pass moves the last bits, as a CPU BLAS can
            calls = 0

            def forward(self, x, replicate):
                RoundOff.calls += 1
                return ExampleBackend.forward(self, x, replicate) * (1 + 1e-7 * (RoundOff.calls % 2))

        class Plain:                                        # no score_eg.Backend base: credited with forward only
            def __init__(self, inner):
                self.meta, self.inner = inner.meta, inner

            def forward(self, x, replicate):
                return self.inner.forward(x, replicate)

        class WrongDecode(ExampleBackend):                  # encode and decode give another prediction than forward
            def forward(self, x, replicate):
                return 1.05 * ExampleBackend.forward(self, x, replicate)

        gene = genes["G0"]
        w = S.anchor_windows(None, gene, grad, rho, backend)[0]
        x = S.one_hot(w, gene, backend)
        enhancers = [e for e, g in S.toy_cohort() if g.gid == gene.gid]
        rc = dict(grad, tta="rc")
        for name, theta, bad, expect in (
                ("a wrong crop", grad, WrongCrop(EXAMPLE_META), "forward: (n_bins"),
                ("unset _last_u and _last_T", grad, NoReadout(EXAMPLE_META), "gradient: _last_u"),
                ("a wrong gradient", grad, WrongGradient(EXAMPLE_META), "gradient: <grad, v>"),
                ("a zero gradient", grad, ZeroGradient(EXAMPLE_META), "gradient: <grad, v>"),
                ("|gradient|", grad, AbsGradient(EXAMPLE_META), "gradient: <grad, v>"),
                ("a backend that refuses the reverse complements tta: rc feeds it", rc, NoReverse(EXAMPLE_META),
                 "frames: the backend reads the reverse complements"),
                ("a backend whose scalar_gradient ignores the replicate", dict(grad, replicates=4),
                 ForwardOnlyReplicates(EXAMPLE_META), "replicates:"),
                ("a backend without the Backend base and no gradient", grad, Plain(ExampleBackend(EXAMPLE_META)),
                 "capabilities: method=gradient is served"),
                ("a backend left in training mode", grad, Dropout(EXAMPLE_META), "forward: the same twice"),
                ("an encode and decode that give another prediction than forward", grad, WrongDecode(EXAMPLE_META),
                 "cached ISM:")):
            failed = cb.check_adapter(theta, bad, gene, w, enhancers, x, cb.Report(lambda line: None))
            check(f"scripts/check_backend.py fails {name}", any(f.startswith(expect) for f in failed), "; ".join(failed))
        failed = cb.check_adapter(grad, RoundOff(EXAMPLE_META), gene, w, enhancers, x, cb.Report(lambda line: None))
        check("scripts/check_backend.py takes round-off between two passes as the same",
              not any(f.startswith("forward: the same twice") for f in failed), "; ".join(failed))
        S.set_reference(None)

    print(f"\n{'ALL PASS' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
