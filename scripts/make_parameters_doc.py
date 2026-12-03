#!/usr/bin/env python3
"""
make_parameters_doc.py -- write docs/parameters.md from the parameter schema.

    python3 scripts/make_parameters_doc.py           # rewrite docs/parameters.md
    python3 scripts/make_parameters_doc.py --check   # exit 1 if docs/parameters.md is not what it would write

Every value, default and count in the tables comes from the code: score_eg.PARAMS and PROTOCOL_DEFAULTS, the add-ons
score.py imports, and the three matched-protocol configs. The grouping, the descriptions and the paragraphs are
written here; a setting without a description, or a description without a setting, stops it.
"""
import argparse
import ast
import importlib
import os
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "addons")]
import score_eg as S  # noqa: E402

DOC = os.path.join(ROOT, "docs", "parameters.md")
MATCHED = {"enformer": "Enformer", "borzoi": "Borzoi", "alphagenome": "AlphaGenome"}  # unified-t1-backbone-<model>

GROUPS = {
    "Model": {
        "model": "Which model scores the pairs",
        "replicates": "How many checkpoint folds are scored and averaged (Borzoi has 4)",
    },
    "Pairs and annotation": {
        "screen": "Which CRISPRi screen supplies the enhancer–gene pairs (a table in `inputs/`)",
        "gencode": "GENCODE release for TSS and exon annotation (`linder2025` is the annotation Linder et al. "
                   "supplied with their tables)",
        "exon_source": "Which transcripts contribute exons to the merged exon union",
        "pair_filters": "Which pairs are kept: a mapping with any of `max_tss_distance`, `min_tss_distance`, "
                        "`min_elements_per_gene`, `require_gene_in_annotation`",
        "out_of_window": "Pairs beyond the model's input window: score zero, or drop them",
    },
    "Input window": {
        "anchor": "Where the input window is centred",
        "tss_major": "Re-pick the gene's TSS as the one with the highest predicted signal",
        "tss_major_assay": "Which predicted assay picks it (required when `tss_major` is true)",
        "tss_major_cell_type": "Which cell type's prediction picks it (unset follows `cell_type`)",
        "anchor_agg": "How the per-TSS scores combine (required when `anchor` is `each-tss`)",
    },
    "Gene readout": {
        "assay": "Which predicted assay is read out",
        "cell_type": "Which track set is read out: `k562` the benchmark's own cell type, `all` every sample the "
                     "model predicts, `rand*` fixed random non-K562 draws",
        "region": "Read a window at one TSS, at every TSS, or the gene's exons",
        "tss_width": "Width of the TSS readout window in bp (required unless `region` is `exons`)",
        "readout_anchor": "Whether the TSS readout sits at the window's centre or at the gene's TSS (the same under "
                          "`anchor: single-tss` without `tss_major`)",
        "bin_overlap": "How a bp interval snaps onto the model's output bins",
        "track_agg": "How tracks are combined within a bin",
        "strand_mask": "Read only the tracks on the gene's strand (`auto`: yes where the model's tracks are stranded)",
        "inverse_transform": "Undo the model's squashed target scale before reading (needed for Borzoi)",
        "log_scalar": "Take the log of the gene readout, which makes the score a relative change per gene "
                      "(gene-readout normalisation)",
    },
    "Attribution method": {
        "method": "Input gradients read at each position's reference base (for a one-hot input, gradient × input), "
                  "in-silico mutagenesis (ISM), or attention (Enformer only in this release)",
        "mean_subtract": "Gradients: subtract the per-position mean over the four bases before reading the reference "
                         "base",
        "bin_abs_order": "Gradients: absolute value before or after the readout-bin sum",
        "track_abs_order": "ISM: absolute value before or after the mean over tracks",
        "ism_window": "ISM: width of the perturbed span in bp, centred on the enhancer",
        "ism_mode": "ISM: how the span's sequence is replaced",
        "ism_shuffles": "ISM: how many perturbation draws are averaged",
        "ism_statistic": "ISM: which difference between wild type and perturbed readout is the score (more "
                         "statistics from stored draws: `scripts/ism_statistic_tables.py`)",
        "ism_inner_mean": "ISM: which axes (`tss`, `strand`, `replicate`) are averaged with sign before the absolute "
                          "value",
        "seed": "Seeds the perturbation draws and augmentation shifts",
    },
    "From attribution map to pair score": {
        "abs_map": "Take the absolute value per nucleotide",
        "normalise": "Divide each gene's map by a per-gene statistic of it (gradient-map normalisation); `global` "
                     "is its mean absolute value",
        "enh_agg": "How the map is reduced over the enhancer",
        "enh_span": "Width of the enhancer window in bp (required for `sum`, `mean`, `max`)",
        "gaussian_sigma": "Sigma of the Gaussian enhancer kernel in bp (required for `gaussian`)",
        "gaussian_truncate": "Where that kernel is cut off, in sigma (required for `gaussian`)",
    },
    "Augmentation and replicates": {
        "tta": "Test-time augmentation: reverse complement, shifts, both, or Avsec et al. (2021)'s eight random "
               "augmentations",
        "tta_shift_bp": "Shift size in bp (required by any shifting `tta`)",
        "tta_abs_order": "Absolute value before or after the mean over augmentations",
        "replicate_abs_order": "Absolute value before or after the mean over replicates",
    },
}

#: What the values the add-ons of score.py add to a setting are, or what a setting they add does
ADDED = {
    "model": "Flashzoi (Borzoi with rotary attention, 4 replicates), Cerberus (Calico's state-space model, 8 folds), "
             "NTv3 (InstaDeep, one checkpoint)",
    "replicates": "Cerberus's eight folds",
    "screen": "the primary-astrocyte screen (Green et al.), and both screens with the single TSS moved to MANE "
              "Select, the 5' end of the GENCODE v32 gene, or the RefSeq collapsed TSS",
    "cell_type": "astrocyte track sets per model: all astrocyte samples, or one source; `astrocytes-plus-sc` adds "
                 "Cerberus's single-cell pseudobulk astrocyte CAGE",
    "tss_major_cell_type": "pick the major TSS by the astrocyte prediction",
    "readout_tss_set": "which annotated TSSs a `region: all-tss` readout sums over: the engine's own set, every "
                       "transcript start, or the starts of 5'-complete protein-coding transcripts",
}

WORDS = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}

#: The main-protocol configs the page names, in configs/preprint/
MAIN = ("gschwind-t1-brz-cage-mane-none-rafter.yaml", "gschwind-t1-enf-cage-mane.yaml",
        "unified-t1-S2n-flashzoi-single-tss-logscalar-none-rafter-mane.yaml",
        "unified-t1-S2n-cerberus-single-tss-logscalar-none-rafter-mane.yaml")


def para(text):
    """One wrapped paragraph and a blank line; a `code span` is never split across lines."""
    parts = text.split("`")
    text = "`".join(p.replace(" ", "\0") if i % 2 else p for i, p in enumerate(parts))
    return [ln.replace("\0", " ") for ln in textwrap.wrap(text, 116, break_long_words=False,
                                                           break_on_hyphens=False)] + [""]


def fmt(v):
    if v is None:
        return "unset"
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, dict):
        return ", ".join(f"{k}: {fmt(x)}" for k, x in v.items()) or "{}"
    if isinstance(v, (tuple, list)):
        return "[" + ", ".join(fmt(x) for x in v) + "]"
    return str(v)


def values(p, choices):
    """The legal values; three or more consecutively numbered names (rand2-s0, rand2-s1, ...) print as a range."""
    if p.kind == "dict":
        return "mapping"
    if p.kind == "set":
        return "any subset of " + ", ".join(p.members)
    if choices is None:
        return "any integer" if p.kind == "int" else f"any {p.kind}"
    runs = []                                         # [stem, last number, [names]]
    for c in map(fmt, choices):
        stem = c.rstrip("0123456789")
        n = int(c[len(stem):]) if stem and c != stem else None
        if n is not None and runs and runs[-1][0] == stem and runs[-1][1] == n - 1:
            runs[-1][1] = n
            runs[-1][2].append(c)
        else:
            runs.append([stem, n, [c]])
    return " · ".join(f"{r[2][0]}…{r[2][-1]}" if len(r[2]) > 2 else " · ".join(r[2]) for r in runs)


def matched(name, thetas):
    if name == "model":
        return "one per config"
    got = [fmt(t[name]) for t in thetas]
    return got[0] if len(set(got)) == 1 else " · ".join(f"{g} ({m})" for g, m in zip(got, MATCHED.values()))


def addon_modules():
    """The add-on modules score.py imports, in its order."""
    with open(os.path.join(ROOT, "score.py")) as fh:
        tree = ast.parse(fh.read())
    names = [a.name for n in tree.body if isinstance(n, ast.Import) for a in n.names]
    return [m for m in names if os.path.exists(os.path.join(ROOT, "addons", m + ".py"))]


def schema():
    """(engine PARAMS, PARAMS after score.py, {setting: ([added values], [modules])}, matched-protocol thetas)."""
    engine = dict(S.PARAMS)
    thetas = [S.fill_defaults(S.load_config(os.path.join(ROOT, "configs", f"unified-t1-backbone-{m}.yaml")))
              for m in MATCHED]
    added = {}
    for mod in addon_modules():                       # one at a time, so each value is credited to its add-on
        before = dict(S.PARAMS)
        importlib.import_module(mod)
        for name, p in S.PARAMS.items():
            old = before.get(name)
            new = [c for c in p.choices or () if old is None or c not in old.choices]
            if old is None or new:
                vals, mods = added.setdefault(name, ([], []))
                vals += new
                mods.append(mod)
    credited = dict(S.PARAMS)
    import score  # noqa: F401  whatever else score.py registers must already be credited
    if dict(S.PARAMS) != credited:
        sys.exit("score.py changes PARAMS beyond the add-ons it imports by name; update addon_modules()")
    described = {n for rows in GROUPS.values() for n in rows}
    missing = [n for n in engine if n not in described] + [n for n in added if n not in ADDED]
    stale = [n for n in described if n not in engine] + [n for n in ADDED if n not in added]
    absent = [f for f in MAIN if not os.path.exists(os.path.join(ROOT, "configs", "preprint", f))]
    if missing or stale or absent:
        sys.exit(f"no description: {missing}; described but not a setting: {stale}; configs gone: {absent}")
    return engine, dict(S.PARAMS), added, thetas


def build():
    engine, after, added, thetas = schema()
    # Whether validate's Calico warning reaches an Enformer readout. Filled only now: the add-ons wrap validate,
    # which then reads their settings.
    enf = S.fill_defaults(dict(S.load_config(os.path.join(ROOT, "configs", "unified-t1-backbone-enformer.yaml")),
                               log_scalar=True, inverse_transform=False))
    calico_on_enformer = any("calico" in w for w in S.validate(enf))
    n_new = sum(1 for n in after if n not in engine)
    frozen = sum(1 for k in vars(S) if k.startswith("FROZEN_"))
    L = ["<!-- Generated by scripts/make_parameters_doc.py from the code; edit that script, not this page. -->", "",
         f"# The {len(after)} parameters", ""]
    L += para("A protocol is one value for each of these. A config file in `configs/` sets them, `--set key=value` "
              "overrides one, and `python3 score.py --config <file> --print-config` prints the full resolved set. "
              "Combinations that make no sense are refused with a message that says why.")
    added_params = f"{WORDS.get(n_new, n_new)} parameter{'' if n_new == 1 else 's'}"
    L += para(f"The tables below are the engine's {len(engine)} parameters, `score_eg.py` on its own; `score.py` "
              f"loads the add-ons in `addons/`, which add {added_params} and further values "
              "([below](#added-by-scorepy-the-preprint)).")
    L += para("**Matched protocol** is the value in `configs/unified-t1-backbone-<model>.yaml`, the protocol the "
              "workshop paper holds fixed to compare the three models. **Default** is what an unset key takes, "
              "unless the config's `_protocol` sets it ([protocol defaults](#protocol-defaults)); a value in the "
              "config always wins, and `--print-config` shows the result.")
    for group, rows in GROUPS.items():
        L += [f"## {group}", "", "| parameter | values | default | matched protocol | what it does |",
              "|---|---|---|---|---|"]
        L += [f"| `{n}` | {values(engine[n], engine[n].choices)} | {fmt(engine[n].default)} | {matched(n, thetas)} "
              f"| {what} |" for n, what in rows.items()] + [""]
        if group == "Gene readout" and calico_on_enformer:
            L += para("Configs with `log_scalar: true` and `inverse_transform: false` print a warning that Calico's "
                      "Borzoi code never reaches that combination; it refuses nothing, changes no score, and does "
                      "not concern Enformer.")

    keys = sorted({k for d in S.PROTOCOL_DEFAULTS.values() for k in d}, key=list(after).index)
    schemes = {}
    for assay, region in S.READOUT_SCHEMES.items():
        schemes.setdefault(region, []).append(f"`{assay}`")
    L += ["## Protocol defaults", "", "A config's `_protocol` sets these defaults beneath its own values:", "",
          "| `_protocol` | " + " | ".join(f"`{k}`" for k in keys) + " |", "|---" * (len(keys) + 1) + "|"]
    L += [f"| `{proto}` | " + " | ".join(fmt(d.get(k, after[k].default)) for k in keys) + " |"
          for proto, d in S.PROTOCOL_DEFAULTS.items()] + [""]
    try:                                  # whether the engine accepts a `_protocol` it holds no defaults for
        S.fill_defaults({"_protocol": "no-such-protocol"})
        other = "Any other `_protocol` is a label and leaves the defaults of the tables above."
    except S.ConfigError:
        other = "Any other `_protocol` is refused."
    L += para(other + " Under `unified-t1` an assay is read only at its own region: "
              + "; ".join(", ".join(a) + f" at `{r}`" + (" or `all-tss`" if r == "tss" else "")
                          for r, a in schemes.items()) + " (`READOUT_SCHEMES` in `score_eg.py`).")

    L += ["## The matched ISM protocol", ""]
    L += para("The workshop paper's ISM runs change these settings of the matched protocol: `method: ism`, `ism_mode: "
              "eulerian-dinuc-shuffle`, `ism_shuffles: 5` (run at `seed` 0 and 1, ten draws in all), `enh_agg: "
              "point` and `normalise: none`. They record the draws per track (`strand_mask: off`, "
              "`track_abs_order: before`, `--ism-draws`), and `scripts/ism_statistic_tables.py --strand-mask auto` "
              "then computes the statistic the workshop paper reads, `log_abs_diff`, from the stored draws. That "
              "script also offers `log_mean_diff`, `signed_mean`, `abs_signed_mean`, `signed_rel_mean` and "
              "`signed_log_mean`, which are not settings.")
    L += ["## Fixed, not parameters", ""]
    L += para(f"{frozen} further quantities are fixed in `score_eg.py` (the `FROZEN_*` constants near its top) at "
              "the value every reported run used, for example summing over readout bins and averaging "
              "replicates as scores.")

    L += ["## Added by `score.py` (the preprint)", ""]
    L += para("`score.py` registers these without editing `score_eg.py`; a config that uses none of them resolves "
              "and scores exactly as under `score_eg.py`.")
    L += ["| parameter | added values | added by (`addons/`) | what they are |", "|---|---|---|---|"]
    for name in (n for n in after if n in added):
        (vals, mods), new = added[name], name not in engine
        shown = values(after[name], vals) + (f" (default {fmt(after[name].default)})" if new else "")
        L.append(f"| `{name}`{' (new)' if new else ''} | {shown} | {', '.join(f'`{m}.py`' for m in mods)} "
                 f"| {ADDED[name]} |")
    L += [""]
    L += para("The preprint's main protocol is `configs/preprint/<screen>-t1-<model>-cage-mane.yaml` (screen "
              "`gschwind` or `green`; model `enf`, `brz`, `flz`, `cbr`, `ntv3` or `ag`): the matched protocol read "
              "at the MANE Select TSS (`screen: gschwind-mane` or `green-mane`) with `log_scalar: true` and "
              f"`normalise: none`. On K562 Borzoi's is `{MAIN[0]}`, and Flashzoi's and Cerberus's are "
              "`unified-t1-S2n-<model>-single-tss-logscalar-none-rafter-mane.yaml`. The K562 Enformer config "
              f"(`{MAIN[1]}`) sets `normalise: global`; its table stores each gene's divisor, and the preprint "
              "reads it at `none` as `score × nu_global-ms1`. `scripts/evaluate.py` reads `score` as stored.")
    L += para("Three command-line options of `score.py` change how a protocol is computed or what is registered, "
              "not what a setting means: `--lean-alphagenome` (AlphaGenome 1 input gradients in less GPU memory), "
              "`--full-ism` (in-silico mutagenesis with a whole forward pass for every shuffle, instead of the cached "
              "default) and `--addon <module>` (an add-on of your own: [extending.md](extending.md)).")
    return "\n".join(L).rstrip("\n") + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with docs/parameters.md; write nothing")
    a = ap.parse_args(argv)
    text = build()
    if a.check:
        with open(DOC, encoding="utf-8") as fh:
            same = fh.read() == text
        print("make_parameters_doc: docs/parameters.md " + ("PASS" if same else "FAIL: it differs from the code; "
                                                                       "run scripts/make_parameters_doc.py"))
        return 0 if same else 1
    with open(DOC, "w", encoding="utf-8") as fh:
        fh.write(text)
    print("make_parameters_doc: wrote docs/parameters.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
