# Data availability, provenance and rights

## SMM-I

The lightweight companion includes the 24 original synthetic numerical archives for the final three-stage discrimination campaign (16 coverage/sweep, four gradient-only, four accepted tangent/curvature). The [artifact manifest](../smm-i/results/artifacts.json) records the original archive identifiers and SHA-256 values. The saved-result audit regenerates summary and score tables from the original response arrays. The preceding baseline summaries remain under smm-i/baseline.

The complete SMM-I dataset is published at [doi:10.5281/zenodo.24729584](https://doi.org/10.5281/zenodo.24729584) ([Zenodo record 24729584](https://zenodo.org/records/24729584), version 1.0, 1 December 2026). The public archive contains 42 files (1,490,142,088 bytes): 38 original staged assets, a pinned SMM-I source export, a dataset guide, and two integrity manifests. The author-review journal manuscript is separate; earlier snapshots are archival. The public record and every file's reported size and checksum were independently compared against the uploaded manifest, and DataCite returned the DOI state `findable`. See [public verification run 46736038168](https://github.com/ipsissima/SMM/actions/runs/46736038168). This verification did not re-download every large file; the original transfer checked all files against the local digests.

The original bulk archive remains preserved in GitHub draft release 459804133; its [bulk manifest](../smm-i/results/bulk_archive_manifest.json) records asset IDs, lengths and SHA-256 digests. Public readers should use Zenodo and its SHA256SUMS_ZENODO manifest rather than the private draft-release download procedure.

## SMM-II

The developmental source tree, compact results and v0.18 transfer set are distinct from SMM-I. See [the SMM-II inventory](../smm-ii/README.md). Original third-party workbooks and participant-level files are not newly distributed in this release. The v0.18 Zhong group-summary extraction retains the original DOI, worksheet coordinates and workbook checksum. The original Wiley workbook is not redistributed. The developmental graph-level output set is incomplete on GitHub; its exact historical package must be recovered or replayed before claiming full archival reproduction.

## Rights

The existing MIT notice applies to original SMM software and associated software documentation. It does not purport to grant rights to independently authored software, publisher workbooks, published figures, biological recordings, or third-party source data. Source citations and original notices remain attached. Original numerical data are licensed under CC BY 4.0 and original SMM software under MIT, as specified in the author-approved Zenodo licensing note. Third-party materials retain their original terms; the record-level data license does not supersede them. The archived simulated trajectories and reported results are computational outputs, not new biological recordings. See [THIRD_PARTY.md](THIRD_PARTY.md).
