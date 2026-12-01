# Versioning and provenance

The canonical source of each numerical result is its original run, input protocol, pinned Git commit and preserved data archive. This companion reorganizes copies of those source trees without altering the scientific drivers. The current software release is identified by its Git commit and release tag; tags are human-readable pointers, whereas the commit hashes fix the content. The original source commits remain addressable even when a branch advances.

| Snapshot | Exact source |
| --- | --- |
| Historical main (complete tree) | [04b31d58e68a273e97046faa26515a07b8c87a5e](https://github.com/ipsissima/SMM/tree/04b31d58e68a273e97046faa26515a07b8c87a5e) |
| SMM-I baseline manuscript and analysis | [74a6ebbc1cddce9774335d40cdf21cd644f91b18](https://github.com/ipsissima/SMM/tree/74a6ebbc1cddce9774335d40cdf21cd644f91b18) |
| Coverage / in-family control / constant-total-strength sweep | [9a125385cbcb02f8b0d340b3b3e936f3d131b1b9](https://github.com/ipsissima/SMM/tree/9a125385cbcb02f8b0d340b3b3e936f3d131b1b9) · [run 45972588944](https://github.com/ipsissima/SMM/actions/runs/45972588944) |
| Gradient-only continuation, not accepted as stationary | [df68b44c3f4c73f92058dd33203e587f37a7c251](https://github.com/ipsissima/SMM/tree/df68b44c3f4c73f92058dd33203e587f37a7c251) · [run 46037902298](https://github.com/ipsissima/SMM/actions/runs/46037902298) |
| Final tangent and curvature continuation | [0790a96bf5a876d500de0d47af669c1d06159a0a](https://github.com/ipsissima/SMM/tree/0790a96bf5a876d500de0d47af669c1d06159a0a) · [run 46342826627](https://github.com/ipsissima/SMM/actions/runs/46342826627) |
| SMM-II developmental public-data research | [ca9b0417af5a19bed6b010b8dda3d6b4c9779028](https://github.com/ipsissima/SMM/tree/ca9b0417af5a19bed6b010b8dda3d6b4c9779028) |
| SMM-II v0.18 transfer set | [6e01a8c26c0b11ff17c07e9b3427c573861cbc69](https://github.com/ipsissima/SMM/tree/6e01a8c26c0b11ff17c07e9b3427c573861cbc69/publication/smm-ii/smmii_v018) |
| Independent EDNM | [826c211c70d9027a4acb02202ca91a60de79a15d](https://github.com/martejulie/electrodiffusive-network-model/tree/826c211c70d9027a4acb02202ca91a60de79a15d) |

The machine-readable version record is [versions.json](versions.json). The original workflows are archived verbatim as YAML in the study directories, not active default-branch workflows. They retain their original paths and assumptions. For historical execution, check out their exact commits instead of editing historical inputs in place.

## Earlier SMM-I run ledger

The bulk archive contains the full raw files retained from these studies, with per-run manifests and pinned driver snapshots. The selected compact baseline numerical records are under [smm-i/baseline](../smm-i/baseline).

| Runs | Role |
| --- | --- |
| 45839123584, 45840811721, 45847600616 | Independent full-source / fine seven-site graph and glial-off comparisons |
| 45859252351 | Pump clamp and original high-load reproduction |
| 45863596046, 45867493269, 45869133888, 45869212368 | Earlier geometry and physiological computations |
| 45870243172, 45870291419, 45870371151, 45874526639, 45874607462 | Earlier dose, electrical and topology calculations |
| 45872886590, 45881475451 | CA1 aggregate screening and targeted electrical peak refinement |
| 45874768150, 45881427345, 45903481934, 45904183278, 45911020508 | Earlier rival fits, cancelled/failed dependencies, resumed native fitting and frozen-weight refinement |
| 45887612403, 45885207597 | Symmetric edge-volume audit and neutral KCl onset diagnostics |
| 46337901995, 46338369764 | Unsuccessful or partly successful derivative-development attempts; retained for transparency |
| 45972588944, 46037902298, 46342826627 | Complete final three-stage record; the last is decisive for local numerical certification |

For exact run metadata, archive checksums, and access status see [DATA.md](DATA.md). An Actions success flag is not an inference criterion. A budget-exhausted or failed optimization remains explicitly labelled; the final fits pass separately specified stationarity and positive-curvature gates. Archived raw data may contain only the outputs actually retained before an unsuccessful job ended.

## Why the branches were not merged wholesale

SMM-I's final manuscript branch and the tangent branch have different historical roots. SMM-II has its own research and v0.18 directories. Flattening or resolving their files by newest timestamp would risk replacing a scientific driver with a different realization. The publication companion copies selected exact trees, carries their provenance, and preserves all historical commits. The old root implementation is intact under legacy/snapshot; use its own working directory or original pinned checkout.
