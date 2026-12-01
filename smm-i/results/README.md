# Numerical results and checks

This directory separates the initial coverage and in-family controls, gradient-only continuation, and final accepted implicit-sensitivity/curvature calculations. Original ZIP bytes are retained under archives/ and enumerated by [artifacts.json](artifacts.json). Each contains response arrays, machine-readable summaries, and its original provenance fields. All reported held-out discrepancies use source sites 1,3,5; all-seven-source fits have no withheld data.

Run from repository root:

```sh
python scripts/verify_smm_i.py --output work/verification
```

Derived records in this directory:

- final_fit_scores.csv: 28 source-level results from the four final fits.
- coverage_fit_scores.csv: 56 initial fit-source results and retained reported control scores.
- strength_sweep_scores.csv: 96 fixed-total-weight comparisons.
- stationarity_fit_scores.csv: 28 gradient-only continuation results.
- final_gate_summary.csv: four normalized gradients, independent gradient checks, curvature estimates and explicit gate decisions.
- numerical_summary.json: consolidated original numerical summaries and verification records.

The original 16 coverage/sweep jobs passed execution; in-family controls have effectively exact recovery. The intermediate four gradient-only jobs completed execution but did not satisfy the prespecified stationarity gate. Only the four final tangent fits passed both numerical gates. The checks do not imply a proof of global optimality, raw mass-conservation re-evaluation, biological model validation, or a full solver replay.

Older data and summaries are available in [baseline](../baseline) and the [bulk archive manifest](bulk_archive_manifest.json).
