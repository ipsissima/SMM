# Reproduction guide

Choose the level of reproduction needed. Do not equate archived-output verification with a fresh solver run.

## Level 1 — offline verification (recommended first)

Install Python 3.13 and the root requirements in a virtual environment. From repository root run:

```sh
python scripts/verify_smm_i.py
python scripts/test_theory.py
```

The audit checks archive byte hashes, ZIP integrity, exact sampling and units, the 56 initial fitted-response pairs, 96 fixed-total-weight sweep scores, 28 gradient-only continuation pairs and 28 final fitted-response pairs. It verifies all four final Hessian spectra, independent trajectory-gradient and directional-curvature records, interior-bound distances and acceptance gates. It retains the distinction between historical failed gradient gates and the final passed gates. The original fixed-control scores are retained; their raw response arrays were not saved in the initial fitting ZIPs. Conservation diagnostics are reported from the archive, not newly recalculated from full ionic inventories.

Run `python scripts/verify_smm_i.py --output work/verification --figures work/verification/figures` to regenerate the CSV tables, compact JSON and figures into a scratch directory. The script compares numeric quantities using explicit tolerances; figure raster bytes can differ by platform or font.

## Level 2 — replay the final SMM-I EDNM fits

The archived reference environment is Ubuntu/Linux x86_64, CPython 3.10, NumPy 1.26.4, SciPy 1.12.0, Numba 0.59.1 and llvmlite 0.42.0. The independent upstream ships CPython-3.10-specific compiled modules. Use a separate environment from the root offline verifier. The source commit and graph patch are fixed. Four cases differ only in mobility and training source set.

```sh
python3.10 -m venv .venv-ednm
. .venv-ednm/bin/activate
python smm-i/ednm/replay.py native_four --prepare-only
python smm-i/ednm/replay.py native_four
```

The replay uses a scratch working directory, fetches the exact upstream commit, executes the archived installation and patch commands, and uses the byte-identical final driver. The other cases are native_all, reduced_four, reduced_all. A full case is expensive and can be budget-limited. Never interpret a timed-out run as passing. For a fresh run, choose a new output directory; see --help. Compare the output summary to the retained case with the same scaling, bounds, inputs, sample times and numerical gates.

The initial coverage and gradient-only continuation protocols are in [smm-i/protocols](../smm-i/protocols). To reproduce those and earlier stages use an isolated checkout of the exact source commit named in [PROVENANCE.md](PROVENANCE.md), following the original YAML installation and run steps with its matrix environment. The original baseline passive and mixed EDNM scripts require their retained input archives; see [baseline documentation](../smm-i/baseline/README.md). The bulk download is described in [DATA.md](DATA.md).

## Level 3 — SMM-II developmental calculations

Use [smm-ii/README.md](../smm-ii/README.md). Its native and public-data workflows have their own environments; the 3D electrical assay uses Python 3.13, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8. The original retained v0.18 transfer set and seed-based replay recipe are separate from the SMM-I acceptance tests. Some original outputs and sibling figure/manuscript dependencies are missing; the guide identifies them.

## Historical implementation

Run from [legacy/snapshot](../legacy/snapshot) or check out the exact former main commit. Its unpinned legacy dependency file is not the environment for SMM-I or SMM-II. Historical EEG, resonome and bifurcation calculations are not automatically rerun by the lightweight CI. No prior research branch is deleted.
