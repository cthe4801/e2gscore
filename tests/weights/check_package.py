"""The Python package against the shipped scores, with a model's real weights: the enhancers that a CRISPRi screen of astrocytes tested for
one gene.

    python3 tests/weights/check_package.py flashzoi [--device cpu] [--weights 0]

It sets the model up if it has to. --weights tests one of a model's trained copies, which is quicker. A difference of more than 0.5% of the top
score fails."""
import argparse
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    import e2gscore
except ImportError:
    sys.path.insert(0, ROOT)
    import e2gscore
from e2gscore.catalog import MODELS

GENE = "ENSG00000170027"                # YWHAG: 11 tested enhancers within every model's reach

a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
a.add_argument("model", choices=[m for m in MODELS if m != "alphagenome2"])
a.add_argument("--device")
a.add_argument("--weights", type=int)
a.add_argument("--accept-terms", action="store_true", help="accept the model's terms of use")
a = a.parse_args()
model = MODELS[a.model]
readout = next(iter(model.readouts))
table = pd.read_csv(os.path.join(ROOT, "scores", "preprint", "astrocytes",
                                 f"green-t1-{model.code}-{'rna' if readout == 'rnaseq' else 'cage-mane'}.scores.tsv.gz"), sep="\t", low_memory=False)
table = table[table.gene == GENE].reset_index(drop=True)
if a.accept_terms:
    e2gscore.install(a.model, accept_terms=True)
start = time.time()
got = e2gscore.score(cell_type="astrocyte", enhancers=table[["gene", "chrom", "start", "end"]], model=a.model, readout=readout, device=a.device,
                     weights=a.weights).score
want = table.score if a.weights is None else table[f"score__rep{a.weights + 1}"]
apart = float(np.abs(got - want).max() / want.max())
ok = got.notna().all() and apart < 0.005
print(f"{'PASS' if ok else 'FAIL'}  {model.title} on {platform.system()} {platform.machine()}, Python {platform.python_version()}: "
      f"{got.notna().sum()} of {len(table)} enhancers scored, at most {apart:.1e} of the top score from the shipped ones, {time.time() - start:.0f} s")
sys.exit(not ok)
