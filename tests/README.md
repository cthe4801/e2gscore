# Tests

```bash
python3 tests/run_all.py            # every CPU test this environment can run
python3 tests/run_all.py frame      # only the tests whose names contain "frame"
```

`run_all.py` runs `score.py --self-test` and each `tests/test_*.py` in its own process, prints one line per test
and ends with `N passed, M skipped, K failed` (exit status 1 if any failed). Run it in each environment you
installed: a test whose package or model weights are missing there is skipped, with the reason. In the base
environment it takes about 2 minutes; the map test (`test_map_mode.py`, the E2GMap environment) adds about 8. Run
a test alone (`python3 tests/test_frame_guard.py`) to see its whole output.

`tests/weights/` holds the checks against real model weights, on the CPU or a GPU. `run_all.py` never runs them;
each file's docstring gives its command.

| check | what it checks |
|---|---|
| `check_cerberus_backend.py` | Cerberus: `--stage cpu64` (no GPU) the fp64 input gradient against central differences; `--stage gpu` the Triton path against that reference and against Calico's full forward |
| `check_ntv3_backend.py` | NTv3 end to end on a real gene: the pinned weights, the authors' own modules and fixture, the forward pass and the input gradient |
| `check_ism_fast_ntv3.py` | NTv3's cached ISM against the full loop, draw for draw, on real genes |
| `check_fast_paths.py` | cached ISM (a split model's too) or `--lean-alphagenome` against the computation it replaces, on one gene of an arm; an ISM arm the cached loop would run as the full one (a multi-assay readout) stops before any model call |
| `check_package.py` | the Python package with a model's real weights, against the shipped scores of one gene; it runs on any computer |
| `check_map_mode.py` | E2GMap's per-gene run against the engine's single-readout path, on a real gene |

## Adding a test

Write `tests/test_<name>.py` as a script that exits non-zero when a check fails and writes only to a temporary
directory; `run_all.py` finds it. If it needs a package that only some environments install, import it and add the
package to `OPTIONAL` in `run_all.py`. If it needs model weights, read their folder from an environment variable
`NAME` and, when `NAME` is unset, stop with `raise SystemExit("set NAME: <what is needed>")`.
