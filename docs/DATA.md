# Data availability, provenance and rights

## SMM-I

The lightweight companion includes the 24 original synthetic numerical archives for the final three-stage discrimination campaign (16 coverage/sweep, four gradient-only, four accepted tangent/curvature). The [artifact manifest](../smm-i/results/artifacts.json) records the original archive identifiers and SHA-256 values. The saved-result audit regenerates summary and score tables from the original response arrays. The preceding baseline summaries remain under smm-i/baseline.

The full core and extended computational archive (38 assets, 1,463,801,977 bytes) is staged in [GitHub draft release 459804133](https://github.com/ipsissima/SMM/releases/tag/untagged-499c601e145e7c249bbe). Its final staging workflow [46414660934](https://github.com/ipsissima/SMM/actions/runs/46414660934) completed successfully. The [bulk manifest](../smm-i/results/bulk_archive_manifest.json) records asset IDs, lengths and SHA-256 digests. The draft is **not** a public permanent dataset or a Zenodo DOI. The maintainer can retrieve its assets with the authenticated download recipe below; public readers can verify the lightweight numerical archives now.

```sh
gh auth login
python scripts/download_bulk_archive.py /path/to/empty/output
```

The script verifies downloaded bytes against the frozen manifest; it does not publish or authenticate on the user's behalf. Deposit the verified bulk assets together with the final author-approved manuscript/source package on Zenodo. Verify the public version DOI and actual contents before replacing the pending-data statement in the manuscript. A software tag or a reserved DOI alone is not a permanent published data deposit.

## SMM-II

The developmental source tree, compact results and v0.18 transfer set are distinct from SMM-I. See [the SMM-II inventory](../smm-ii/README.md). Original third-party workbooks and participant-level files are not newly distributed in this release. The v0.18 Zhong group-summary extraction retains the original DOI, worksheet coordinates and workbook checksum. The original Wiley workbook is not redistributed. The developmental graph-level output set is incomplete on GitHub; its exact historical package must be recovered or replayed before claiming full archival reproduction.

## Rights

The existing MIT notice applies to original SMM software and associated software documentation. It does not purport to grant rights to independently authored software, publisher workbooks, published figures, biological recordings, or third-party source data. Source citations and original notices remain attached. The full dataset's license must be confirmed by the author before permanent deposition; do not infer a blanket data license from the software license. The archived simulated trajectories and reported results are computational outputs, not new biological recordings. See [THIRD_PARTY.md](THIRD_PARTY.md).
