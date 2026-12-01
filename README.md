# Syncytial Mesh Model (SMM)

**Research software and reproducibility companion** · Andreu Ballús Santacana, Universitat Autònoma de Barcelona

The Syncytial Mesh Model asks whether the spatial organization of astroglial transport constitutes a physiological control geometry distinguishable from neuronal connectivity and extracellular ionic transport. Its potassium-mediated realization turns this idea into a conditional inverse problem and a prospective model-discrimination experiment.

![Schematic neuronal, extracellular and astroglial transport geometries](smm-i/figures/architecture.png)

*The diagram is schematic. The additional glial links in the simulations are synthetic transport edges, not reconstructed anatomical connections.*

## Start here

| Study | Scientific question | Entry point |
| --- | --- | --- |
| **SMM-I: foundational transport geometry** | Can independent astroglial transport support be identified and distinguished from flexible shared-support rivals? | [Theory, experiments and final results](smm-i/README.md) |
| **SMM-II: developmental extension** | How do reach, architecture and electrical/ionic projections change across development? | [Developmental study and archival limits](smm-ii/README.md) |
| **Historical SMM** | Earlier resonome, neuronal–ionic and EEG realizations; retained for provenance, not direct empirical support for SMM-I. | [Historical implementations](legacy/README.md) |

## SMM-I in brief

The passive two-compartment model gives an exact conditional recovery formula without assuming commuting graphs. It also shows why exact recoverability need not imply practical identifiability. Quantitative chemical and electrical bounds give intermediate topology-sensitive mobility regimes. Conservative electrodiffusive simulations identify axial electrical migration as a determinant of observable intrinsic scale. A separate neutral KCl intervention compares independent glial geometry against rivals with twelve fitted nearest-neighbor ionic weights.

| Mobility | Withheld extracellular K RMS discrepancy | Withheld neuronal voltage RMS discrepancy |
| --- | ---: | ---: |
| Native | 0.044–0.059 mM | 0.032–0.035 mV |
| Reduced | 0.112–0.121 mM | 0.079–0.098 mV |

All four final independent-target fits passed the prespecified numerical stationarity and positive-curvature checks. The results are **conditional computational evidence**, not a proof of global optimality or a demonstration of independent glial anatomy in living tissue. In-family controls, adverse earlier fits, aggregate CA1 underprediction, and protocol limitations are retained.

![Final four-source predictive discrimination](smm-i/figures/final_discrimination.png)

## Reproduce the archived results

Clone this repository and check out the exact software release commit recorded on the [release page](https://github.com/ipsissima/SMM/releases). The [provenance manifest](docs/versions.json) fixes the original numerical source commits. For a lightweight offline check, Python 3.13 is the reference environment:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_smm_i.py
python scripts/test_theory.py
python scripts/verify_smm_ii_compact.py
```

The check reads the retained original ZIPs, recomputes response discrepancies and checks the final numerical acceptance records. It does **not** rerun the full electrodiffusive solver or independently recreate its raw conservation diagnostics. See [reproduction levels and instructions](docs/REPRODUCE.md) for a full replay and [mathematical definitions](smm-i/MATHEMATICS.md).

## Publication and citation status

- SMM-I: final scientific revision dated 30 November 2026; prepared for eLife, not represented here as accepted or published. The author-review manuscript remains separate from this source release; the registered version-specific data DOI is now available for the final submission.
- SMM-II: separate manuscript and numerical program, with an explicit inventory of the currently retained v0.18 materials and missing original graph-level outputs.
- The full SMM-I computational data and reproducibility archive is published as [Zenodo dataset v1.0, DOI 10.5281/zenodo.24729584](https://doi.org/10.5281/zenodo.24729584) (42 files; 1,490,142,088 bytes). The public inventory and DataCite registration were verified on 1 December 2026. See [data availability and rights](docs/DATA.md).

Cite the software release and its exact Git commit via [CITATION.cff](CITATION.cff). The conceptual lineage includes [Ballús Santacana (2026), *Glial syncytial control fields and the low-frequency resonome of the human brain*](https://doi.org/10.3389/fnhum.2026.1896291). This release does not confer journal publication status. The independent EDNM source is credited in [third-party notices](docs/THIRD_PARTY.md).

[Code license (MIT)](LICENSE) · [Data and source rights](docs/DATA.md) · [Provenance](docs/PROVENANCE.md) · [Changelog](CHANGELOG.md)
