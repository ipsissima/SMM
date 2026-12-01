# SMM-I: numerical data and reproducibility materials

**Andreu Ballús Santacana, Universitat Autònoma de Barcelona**

The deposited files accompany the foundational potassium-mediated Syncytial Mesh Model (SMM-I), *Identifying Independent Astroglial Transport Geometry in Neuronal–Ionic Dynamics*. They are computational outputs and attributed published aggregate inputs, not new biological recordings.

## Start here

SMM-I-reproducibility-83db1ffc.tar.gz contains the selected SMM-I directories, offline verification scripts, requirements, scientific documentation and license notice from [v2026.12.1-rc.1](https://github.com/ipsissima/SMM/releases/tag/v2026.12.1-rc.1), at exact commit 83db1ffc44e5be98ebfa66ac4b9bc19efc382f6b. The complete software repository remains available at that immutable commit. Developmental and historical trees are intentionally excluded from the selected export.

After extraction, enter SMM-I-83db1ffc, use Python 3.13 in a virtual environment, and run:

    python -m pip install -r requirements.txt
    python scripts/verify_smm_i.py
    python scripts/check_derived.py
    python scripts/test_theory.py

These checks read the 24 original ZIPs included in the export, reproduce archived response discrepancies, inspect numerical acceptance records and test selected algebraic identities. They are not a fresh simulation, raw mass-conservation replay, or proof of global optimality. Full electrodiffusive replay uses the separate pinned Linux CPython 3.10 environment and independent EDNM commit recorded in the source guide.

## Full archive

The 38 original assets are retained under their exact staged filenames. Each SMM_run_*.tar.gz preserves an original computational campaign and its provenance. Start with:

- SMM_run_45972588944.tar.gz — four-source coverage, in-family controls and constant-total-weight sweep.
- SMM_run_46037902298.tar.gz — gradient-only continuation, not accepted as stationary.
- SMM_run_46342826627.tar.gz — final implicit-tangent and positive-curvature results, all four local numerical gates passed.
- SMM_run_46337901995.tar.gz and SMM_run_46338369764.tar.gz — earlier derivative-development attempts retained for transparency.
- Other archives and driver snapshots cover passive and electrodiffusive validation, geometry, migration, load, robustness, aggregate screening and earlier rival fits.

SMM_manuscript_and_code.tar.gz is a historical source snapshot, **not** the final journal article. SMM-I's final author-facing manuscript is separate. Some earlier results were budget-limited or incomplete; archive preservation does not convert them into positive results.

## Integrity and rights

ZENODO_MANIFEST.json records the expected files, source commit, byte sizes, SHA-256 and MD5 digests. SHA256SUMS_ZENODO includes that manifest and all other payload files. Verify from the directory containing the downloaded files:

    sha256sum -c SHA256SUMS_ZENODO

The original SMM software retains its MIT license. The deposit's data license is selected by the depositor; it does not relicense third-party software or publisher materials. Published aggregate physiological inputs retain source attribution. Independent EDNM: Sætra and Mori (2024), DOI 10.1371/journal.pcbi.1012114, pinned source 826c211c70d9027a4acb02202ca91a60de79a15d.

This record supports conditional mathematical and computational conclusions, not a demonstration of independently identified glial transport anatomy in tissue. Its version DOI is the proper citation once published.
