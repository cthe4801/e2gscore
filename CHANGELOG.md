# Changelog

The versions of the Python package. Each one is also a [release](https://github.com/cthe4801/e2gscore/releases). The last number goes up for fixes, the
middle one for new features, and the first one when something that worked before has to change.

## 0.1.0

The first version.

- `score()` scores enhancers for a gene, `predict_links()` finds a gene's enhancers, and `profile()` scores all the DNA around it, with any of seven models:
  AlphaGenome 1 and 2, Borzoi, Cerberus, Enformer, Flashzoi and NTv3.
- Each model sets itself up on first use, on Windows, Mac and Linux, with or without a GPU.
- 1,250 cell types and tissues by name, the same for every model.
- `wrap()` does the same with a model of your own.
- `pr_curve()` draws the precision-recall curve of your own labelled links, and `help()` lists every setting.
- Links are found among ENCODE's candidate regulatory elements, or with a sliding search.
