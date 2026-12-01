# Developmental results index

[paired_recording_summary.csv](paired_recording_summary.csv) is a derived, flat table of the retained v0.18 compact summary. It contains all 90 age × axial-distance rows across five designs (1,184 reported simulated graph-age combinations before aggregation). Relative response is dimensionless; voltage RMS columns are in mV. Input-resistance scaling and the fixed-shunt and mature-resistance sensitivity scenarios are separate columns.

The authoritative retained input is [compact_summary.json](../v0.18/compact_summary.json). The transformation and consistency audit can be reproduced without the full solver:

```sh
python scripts/verify_smm_ii_compact.py
```

This checks design completeness, internally consistent reported voltage scaling, the relative P11/P21 order for each of the 15 design/distance comparisons, and the CSV transcription. It does not recompute the raw graph-level results or validate an age-dependent effect in tissue. See the [v0.18 revision audit](../v0.18/REVISION_AUDIT_v018.md) and [archival limitations](../README.md).
