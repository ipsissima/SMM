# SMM-II — developmental research program

**Separate developmental companion; not an SMM-I validation dataset.**

SMM-II studies the development of astroglial reach, spatial architecture and occupancy/retention, using conditional two-conductor and native electrodiffusive predictions together with published aggregate observations and prospective assays. The SMM-I transport-support tests and its numerical acceptance gates are not substituted for developmental evidence.

## Available material

- [research/](research): exact public-data research tree at [ca9b0417af5a19bed6b010b8dda3d6b4c9779028](https://github.com/ipsissima/SMM/tree/ca9b0417af5a19bed6b010b8dda3d6b4c9779028), including phases III–VI, age calibration, native EDNM tangent/age/structural analyses, compact source, graph, calcium, EM and Visium audits. The [protocols/](protocols) copies preserve original workflow definitions and their input retrieval recipes.
- [v0.18/](v0.18): the 13-file resistance-calibrated paired-recording transfer set from [6e01a8c26c0b11ff17c07e9b3427c573861cbc69](https://github.com/ipsissima/SMM/tree/6e01a8c26c0b11ff17c07e9b3427c573861cbc69). Includes revision audit, pilot protocol, simulation and summary code, retained compact summaries and validation record, attributed source group tables and workbook provenance.

The original v0.18 revision audit reports 64 synthetic 31³-site primary graphs, 32 held out, and 1,184 graph-age combinations across five designs. The relative focal response is larger at P21 than P11 across all five ensembles and three axial distance classes. This adverse focal-projection result **does not reproduce the conditional early full-operator window**. Input-resistance scaling changes the absolute voltage ordering. The large assay is a frozen electrical projection, not a 29,791-site full multi-ionic EDNM simulation. See [revision audit](v0.18/REVISION_AUDIT_v018.md) and [prospective pilot](v0.18/PILOT_PROTOCOL_v018.md) for actual numerical values, assumptions and limitations.

The [flat compact result table](results/paired_recording_summary.csv) exposes all 90 axial summary rows for inspection. Run `python scripts/verify_smm_ii_compact.py` from repository root to verify the retained compact record and its transcription.

## Reproduce the retained v0.18 assay

Use a separate Python 3.13 environment with NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8 (the root offline-audit requirements also provide these). Work on a copy or scratch checkout of v0.18 so generated outputs do not overwrite archived records.

```sh
cd smm-ii/v0.18
python validate_large.py
python batch_direct.py 31 64 0 1 clamped
python collect_checkpoints.py 31 64 1 clamped
```

The other four declared designs:
```sh
python batch_direct.py 31 32 0 1 differential 11 21
python collect_checkpoints.py 31 32 1 differential 11 21
python batch_direct.py 31 32 0 0.5 clamped
python collect_checkpoints.py 31 32 0.5 clamped
python batch_direct.py 15 32 0 1 differential
python collect_checkpoints.py 15 32 1 differential
python batch_direct.py 15 32 0 0.5 clamped
python collect_checkpoints.py 15 32 0.5 clamped
python summarize_large.py
```

These are expensive fresh replays from the retained seeds, not claims that the original graph-level arrays have been recovered. For the 15³ clamped cases, the original run used an equivalent Fourier-preconditioned solver; minor floating-point differences are expected. The older v0.18 README references sibling v0.17 and v0.16 packages not all present here.

## Explicit archival limitations

The five original large graph-level JSON outputs, original large_summary.csv / large_power.csv, and some earlier sibling figure/manuscript/regeneration dependencies are not in the currently available GitHub transfer set. The compact summary and validation values are retained, but full historical archived-output verification is therefore not yet complete. Replaying a seeded calculation does not recover the byte-identical original archive. The exact missing archive must be recovered and verified or a new replay explicitly identified as such before claiming a complete permanent SMM-II deposit.

The publisher's original Zhong workbook is intentionally not redistributed. Use the DOI and checksum record; the source values in the repository are attributed aggregate extracts, not new biological data. The paper's journal submission status and permanent data DOI are separate from the SMM-I release. No developmental result is represented as a demonstrated biological effect.
