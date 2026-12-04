"""A model of your own, in PyTorch, JAX or TensorFlow.

    mine = e2g.wrap(predict, window=524_288, bin_size=32, tracks={"K562": [0, 1]})
    e2g.score("MYC", cell_type="K562", enhancers="peaks.bed", model=mine)

`predict` is any function from one-hot DNA to predictions. The engine needs two things from a model, its predictions and
their gradient, and both come from that function and the framework's own differentiation.
"""
from __future__ import annotations

import itertools
import sys
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import celltypes, engine

FRAMEWORKS = {"pytorch": "torch", "jax": "jax", "tensorflow": "tensorflow"}
_count = itertools.count(1)
SIGNAL = ("the model's predictions add up to a negative number over the gene. wrap() needs the signal itself, not its logarithm: undo that in "
          "predict()")


class CustomModel:
    """What wrap() returns; pass it to score(model=...)."""

    def __init__(self, predict, window, bin_size, tracks, bins, strands, readout, framework, name):
        self.predict, self.window, self.bin_size, self.tracks = predict, window, bin_size, tracks
        self.bins, self.strands, self.readout, self.framework = bins, strands, readout, framework
        self.title, self.key = name, f"custom-{next(_count)}"
        self.cutoffs: Dict[str, float] = {}
        self.backend = None

    def choose(self, cell_type, readout, tracks) -> List[celltypes.Choice]:
        if tracks is not None or readout is not None and celltypes.readout_name(readout) != self.readout:
            raise ValueError(f"{self.title}: choose its tracks and readout in wrap()")
        names = {name.lower(): name for name in self.tracks}
        out = []
        for c in [cell_type] if isinstance(cell_type, str) else cell_type or list(self.tracks)[:1]:
            if c.lower() not in names:
                raise ValueError(f"{self.title} has no tracks for {c!r}; it has {celltypes.join(self.tracks, 'and')}")
            name = names[c.lower()]
            out.append(celltypes.Choice(name, self.readout, [{"track": t, "source": t} for t in self.tracks[name]]))
        return out

    def job(self, choice, method, copies=None) -> dict:
        from .catalog import READ_AT, config
        if copies is not None:
            raise ValueError("weights= chooses among the copies of the models that come with E2GScore; your own has its own")
        how = config("ag", self.readout, method)                        # AlphaGenome's settings: predictions in signal units
        if READ_AT[self.readout] != "exons":                            # 384 bp around the gene's start, in whole bins of the model
            how["changes"] = dict(how["changes"], tss_width=max(1, round(384 / self.bin_size)) * self.bin_size)
        return {"model": self.key, "tracks": {"assay": celltypes.assay(self.readout), "name": _key(choice.name)}, **how}

    def run(self, jobs) -> list:
        S, R = engine.load()
        if self.backend is None:
            tracks = {(celltypes.assay(self.readout), _key(name)): tuple(t) for name, t in self.tracks.items()}
            strand = {t: self.strands[t] for ts in tracks.values() for t in ts} if self.strands else {}
            meta = S.ModelMeta(
                name=self.key, seq_len=self.window, bin_size=self.bin_size, n_bins=self.bins, has_attention=False,
                scalar_is_squashed=False, transform_generation="none", log_base="e",
                has_strand_column=bool(self.strands), tracks=tracks, track_strand=strand)
            R.register_model(meta, "the model passed to e2g.wrap()", lambda *a, **k: self.backend)
            R.extend_choices("cell_type", *(key for _, key in tracks))
            self.backend = _adapter(S, self.framework)(meta, self.predict)
        answers = [engine.run(job, backend=self.backend) for job in jobs]
        if any(s != s for answer in answers for result in answer for s in result["score"]):
            raise ValueError(SIGNAL)
        return answers


def _key(cell_type):
    """A cell type's name as the engine's setting, apart from the engine's own."""
    return "own-" + cell_type.lower()


def wrap(predict: Callable, *, window: int, bin_size: int, tracks: Dict[str, Sequence[int]], bins: Optional[int] = None,
         strands: Optional[List[str]] = None, readout: str = "RNA-seq", framework: Optional[str] = None,
         name: str = "your model") -> CustomModel:
    """Make a model of your own ready for score(model=...).

    predict     a function from DNA, shape (window, 4) with columns A, C, G and T, to predictions, shape (bins, tracks), in
                signal units (not log or otherwise squashed). For a PyTorch network that takes (batch, 4, length) and
                returns (batch, tracks, bins): lambda x: net(x.T[None])[0].T
    window      the DNA it reads, in bp
    bin_size    bp in one prediction bin
    tracks      for each cell type, the columns of the predictions to read: {"K562": [0, 1], "liver": [2]}
    bins        how many bins it predicts, in the middle of the window. By default, all of it.
    strands     each column's strand, "+", "-" or "." (both). Leave it out when the tracks are unstranded.
    readout     "RNA-seq" is read over the gene's exons, "CAGE" at its main transcription start, and "CAGE at every TSS" at all of them
    framework   "pytorch", "jax" or "tensorflow", when more than one of them is imported"""
    if framework is None:
        loaded = [f for f, module in FRAMEWORKS.items() if module in sys.modules]
        if len(loaded) != 1:
            raise ValueError("say which framework the model uses: framework='pytorch', 'jax' or 'tensorflow'")
        framework = loaded[0]
    if framework not in FRAMEWORKS:
        raise ValueError(f"framework={framework!r} is not one of {', '.join(FRAMEWORKS)}")
    return CustomModel(predict, window, bin_size, tracks, bins or window // bin_size, strands,
                       celltypes.readout_name(readout), framework, name)


def _adapter(S, framework):
    """A class that gives the engine this framework's predictions and gradients."""

    class Adapter(S.Backend):
        def __init__(self, meta, predict):
            self.meta, self.net = meta, predict

        def forward(self, x, replicate):
            return self.checked(self.predict(np.asarray(x, np.float32)))

        def scalar_gradient(self, x, replicate, scalar_fn):
            g = np.asarray(self.gradient(np.asarray(x, np.float32), lambda y: self.slopes(y, scalar_fn)), np.float64)
            bad = int((~np.isfinite(g)).any(axis=1).sum())
            if bad:
                raise ValueError(f"the gradient of the model's predictions is not a number at {bad:,} of {len(g):,} bases. "
                                 "Look for a NaN or a division by zero in the model, also in tracks that are not read")
            return g

        def checked(self, y):
            """Its predictions, if they have the shape that wrap() was told."""
            y = np.asarray(y, dtype=np.float64)
            if y.ndim != 2 or y.shape[0] != self.meta.n_bins:
                raise ValueError(f"the model returned predictions of shape {y.shape}; expected ({self.meta.n_bins}, tracks): one row per bin. "
                                 "Check window, bin_size and bins in wrap(), and that predict() drops the batch dimension")
            return y

        def slopes(self, y, scalar_fn):
            """How much the gene's readout changes with each prediction it reads."""
            y = self.checked(y)
            self._last_u, self._last_T = float(scalar_fn(y)), float(scalar_fn.linear(y))
            return _slopes(S, y, scalar_fn)

    class PyTorch(Adapter):
        device = "cpu"

        def run(self, x, grad=False):
            import torch
            t = torch.as_tensor(x, device=self.device).requires_grad_(grad)
            try:
                return t, self.net(t)
            except RuntimeError as exc:
                if self.device != "cpu" or not ("device" in str(exc) or "cuda" in str(exc)):
                    raise
                self.device = "cuda"                # the network is on the GPU
                return self.run(x, grad)

        def predict(self, x):
            import torch
            with torch.no_grad():
                return self.run(x)[1].double().cpu().numpy()

        def gradient(self, x, slopes):
            import torch
            t, y = self.run(x, grad=True)
            s = slopes(y.detach().cpu().numpy())
            return torch.autograd.grad(y, t, torch.as_tensor(s, dtype=y.dtype, device=y.device))[0].cpu().numpy()

    class Jax(Adapter):
        def predict(self, x):
            return self.net(x)

        def gradient(self, x, slopes):
            import jax
            y, backward = jax.vjp(self.net, jax.numpy.asarray(x))
            return backward(jax.numpy.asarray(slopes(y), y.dtype))[0]

    class TensorFlow(Adapter):
        def predict(self, x):
            import tensorflow as tf
            return self.net(tf.constant(x))

        def gradient(self, x, slopes):
            import tensorflow as tf
            if not hasattr(self, "backward"):
                @tf.function                        # compiled, so that the gradients of the weights are never computed
                def backward(t, s):
                    with tf.GradientTape(watch_accessed_variables=False) as tape:
                        tape.watch(t)
                        y = self.net(t)
                    return tape.gradient(y, t, tf.cast(s, y.dtype))
                self.backward = backward
            return self.backward(tf.constant(x), tf.constant(slopes(self.predict(x))))

    return {"pytorch": PyTorch, "jax": Jax, "tensorflow": TensorFlow}[framework]


def _slopes(S, y, scalar_fn):
    """d(readout)/d(predictions): in closed form for the usual readout (the log of a sum over bins of the tracks' mean),
    checked against the engine's own value, and by small differences for any other."""
    ops, bins, tracks = scalar_fn.ops, list(scalar_fn.bins), list(scalar_fn.tracks)
    if ops["track_agg"] == "mean" and ops["log_scalar"] and not ops["multi"]:
        total = y[np.ix_(bins, tracks)].mean(axis=1).sum() + ops["pseudocount"] + ops["eps"]
        if total <= 0:
            raise ValueError(SIGNAL)
        unit = np.log(2) if ops["log_base"] == "2" else 1.0
        if total > 0 and abs(np.log(total) / unit - scalar_fn(y)) < 1e-9 * max(1.0, abs(scalar_fn(y))):
            s = np.zeros_like(y)
            np.add.at(s, np.ix_(bins, tracks), 1.0 / (total * len(tracks) * unit))
            return s
    return S.SyntheticBackend._dscalar_dy(y, scalar_fn)
