#!/usr/bin/env python3
"""
score.py -- the entry point: score enhancer-gene pairs with any registered model, CRISPRi screen and track set.

    python3 score.py --config configs/<experiment>.yaml [--set key=value ...] --fasta hg38.fa --out scores.tsv
    python3 score.py --config configs/<experiment>.yaml --print-config     # the resolved settings; runs nothing
    python3 score.py --self-test                                           # needs no data, weights or GPU

score_eg.py is the engine: the algorithm with its 42 settings, and the models and screens of the workshop paper.
The add-ons this file imports register the rest of both papers through addons/registry.py: the models flashzoi,
cerberus and ntv3; the astrocyte screen, green; both screens with the single TSS at another rule (gschwind-mane,
green-mane, gschwind-5p, green-refseq); every model's astrocyte tracks; and a 43rd setting, readout_tss_set (which
TSSs a region=all-tss readout sums over; default gencode-all). Registering only adds choices, so a config that uses
none of them scores as it does under score_eg.py; its resolved settings gain only readout_tss_set, at its default.

A screen, model, track set or setting of your own is a module that makes the same registry calls: load it with
--addon MODULE instead of editing this file. In silico mutagenesis encodes the wild type once and re-runs only what
each shuffle changes; --full-ism runs a whole forward pass for every shuffle instead, as score_eg.py does.
--lean-alphagenome computes AlphaGenome 1's input gradients in less GPU memory. The manifest records all of them
(runtime), and --help lists every option, model and screen.
"""
import argparse
import importlib.util
import os
import sys
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "addons"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import score_eg as S                    # noqa: E402

import astrocytes                       # noqa: E402,F401  screen `green`, astrocyte track sets
import tss_rules                        # noqa: E402,F401  the screens at other TSS rules (MANE, 5'-most, RefSeq)
import flashzoi_register                # noqa: E402,F401  model `flashzoi`
import cerberus_register                # noqa: E402,F401  model `cerberus`
import ntv3_register                    # noqa: E402,F401  model `ntv3`
import readout_tss_set                  # noqa: E402,F401  readout_tss_set: which TSSs region=all-tss reads


#: The add-ons --addon imported, in order: the engine's list, which the manifest records as runtime.addons.
ADDONS = S.ADDONS


def add_options(parser):
    """score.py's own options; the rest of the command line is score_eg.py's."""
    own = parser.add_argument_group("add-ons and fast paths (score.py)")
    own.add_argument("--addon", action="append", default=[], metavar="MODULE",
                     help="import an add-on of your own after the built-in ones (repeatable): a module on the "
                          "Python path (the repository root, addons/ or PYTHONPATH) that registers a screen, model, "
                          "track set or setting through addons/registry.py. The manifest lists it (runtime.addons)")
    ism = own.add_mutually_exclusive_group()
    ism.add_argument("--full-ism", action="store_true",
                     help="in silico mutagenesis with a whole forward pass for every shuffle. Without it the wild type "
                          "is encoded once and each shuffle re-runs only what it changes (addons/ism_fast.py): 1.6 to "
                          "5.2 times faster on the models measured, with scores within a few parts in 100,000 of the "
                          "score scale and no pair's rank changed on the samples measured")
    ism.add_argument("--cached-ism", action="store_true",
                     help=argparse.SUPPRESS)     # the default now; older commands and reproducing.tsv still name it
    own.add_argument("--lean-alphagenome", action="store_true",
                     help="AlphaGenome input gradients in tiles (addons/backend_alphagenome_lean.py), for GPUs with "
                          "less than 40 GiB; scores within 3.7e-6 of the score scale")
    return parser


class _OwnOptions(argparse.ArgumentParser):
    def error(self, message):           # one line, as for every refusal of the engine
        raise S.ConfigError(message)


def load_addons(names):
    """Import each named add-on once and list it in ADDONS.

    A file already imported, under any module name (a built-in add-on, one named twice, addons.astrocytes for
    astrocytes), is not run again: a model add-on run twice would register a second builder, which the registry
    refuses."""
    for name in names:
        if name in sys.modules:
            continue
        spec = _find(name)
        if spec is None:
            raise S.ConfigError(f"--addon {name}: no module of that name on the Python path (the repository root, "
                                "addons/ or PYTHONPATH); give a module name, my_screen for my_screen.py")
        loaded = {os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
        if spec.origin and os.path.realpath(spec.origin) in loaded:
            continue
        importlib.import_module(name)
        ADDONS.append(name)


def _find(name):
    """The import system's spec of module `name`, or None; the module itself does not run."""
    if not all(part.isidentifier() for part in name.split(".")):
        return None
    try:
        return importlib.util.find_spec(name)
    except ModuleNotFoundError as exc:
        # a package above it is missing or is a module (my_screen.py): a wrong name; any other is the add-on's error
        if exc.name == name or name.startswith(f"{exc.name}."):
            return None
        raise


def print_help():
    """score_eg.py's options and score.py's, with every model and screen registered (a user's add-ons included)."""
    ap = add_options(S._build_parser())
    ap.prog = "score.py"
    lists = [textwrap.fill(", ".join(map(str, S.PARAMS[k].choices)), 118, initial_indent=f"{k + 's':<9}",
                           subsequent_indent=" " * 9) for k in ("model", "screen")]
    ap.description = __doc__ + "\n" + "\n".join(lists) + "\n"
    ap.print_help()


def main(argv=None):
    """Load the fast paths and add-ons the command line names, then run score_eg.py on the rest of it."""
    # no abbreviations: `--c` stays score_eg.py's to resolve (--config)
    opts, rest = add_options(_OwnOptions(add_help=False, allow_abbrev=False)).parse_known_args(
        sys.argv[1:] if argv is None else argv)
    if opts.lean_alphagenome:
        import backend_alphagenome_lean
        backend_alphagenome_lean.install()
    if not opts.full_ism:
        import ism_fast
        import ism_fast_cerberus        # noqa: F401  Cerberus's cached session
        import ism_fast_ntv3            # noqa: F401  NTv3's
        ism_fast.install()
    load_addons(opts.addon)             # after the fast paths: a user's wrapper of an engine function wraps theirs
    if "-h" in rest or "--help" in rest:
        print_help()
        return 0
    return S.main(rest)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except S.ConfigError as exc:        # a wrong setting or a missing input is a message, not a traceback
        raise SystemExit(f"error: {exc}") from None
