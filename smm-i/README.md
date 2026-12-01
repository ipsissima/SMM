# SMM-I — identifying independent astroglial transport geometry

**Foundational potassium-mediated study · final scientific revision, 30 November 2026**

SMM-I distinguishes neuronal interactions, extracellular transport and effective astroglial intercellular transport. The distinctive hypothesis concerns the *support and weights* of the glial transport operator, not merely the existence of glial buffering or the magnitude of total coupling. The framework is conditional on a common spatial embedding and independently characterized local physiology.

[Mathematical formulation and proofs](MATHEMATICS.md) · [Final numerical results](results/README.md) · [Exact EDNM driver](ednm/validation/graph_extensions) · [Reproduction guide](../docs/REPRODUCE.md)

## Main results

1. **Conditional identifiability.** Complete calibrated extracellular potassium transfers determine the weighted glial operator without commutativity. Recovery can be severely ill-conditioned under perturbations; this is not a universal biological estimator.
2. **Mobility and scale.** Chemical and electrical graph-shape contrasts decay at low and high mobility, with conditional intermediate maxima. In a frozen two-conductor limit the inverse-sum electrical operator gives sharp endpoint rates. Axial migration shifts the sensitivity window in full EDNM. The independently informed short-pulse maximum near 30 µm is an intrinsic graph-scale prediction for the specified synthetic graph, not optimized electrode spacing on fixed tissue.
3. **Predictive discrimination.** Seven-site neutral KCl challenge, 37 µm spacing, 1 ms step, 30 mM tissue/s from 0.08 to 0.28 s. The independent target uses additional glial edges; the rival has six free nearest-neighbor glial and six free extracellular weights with the same support. Fit sites 0,2,4,6; predict sources 1,3,5 without refitting. All-seven-source fits separately test the trained family's mismatch. Both mobility cases retain material discrepancies even after strict local numerical checks.
4. **Specificity and robustness.** The same noiseless fitting pipeline recovers heterogeneous shared-support generating weights to about 10^-9. A constant-total-weight sweep tests redistribution independently of total conductance. Earlier time-step refinements, volume-convention checks and adverse comparisons are retained and labelled; these do not constitute a fresh time-step refinement of all final coverage calculations.

## Final numerical certification

| Fit | Training D² | Normalized gradient infinity norm | Estimated minimum Hessian eigenvalue |
| --- | ---: | ---: | ---: |
| Native, four sources | 317671.6503518 | 5.2884e-11 | 0.0459559 |
| Native, all seven | 826861.4957555 | 6.0617e-11 | 0.2368942 |
| Reduced, four sources | 2214752.0491636 | 5.0808e-11 | 0.0169196 |
| Reduced, all seven | 5069442.7253824 | 3.4173e-10 | 0.4074510 |

All four pass first- and second-order numerical gates. Independent forward differences confirm the gradient results under the 1e-7 acceptance threshold. Positive curvature estimates support strict local-minimum evidence in the stated normalized coordinates; they are not interval-certified exact Hessians or global lower bounds. The objective uses illustrative scales 0.001 mM and 0.01 mV and is not a calibrated likelihood-ratio statistic.

![Final predictive separation across training and withheld sources](figures/final_discrimination.png)

The aggregate CA1 screen underestimates uncoupling responses. The model family uses fixed local physiology, synthetic graph support and specified conductivity bounds. Actual biological identification requires independently measured engagement, delivered load, source/sensor coverage and noise. No new animal or human experiment is claimed.

## Manuscript and versions

The authoritative final article title is *The Syncytial Mesh Model: Identifying Independent Astroglial Transport Geometry in Neuronal–Ionic Dynamics*. The final author-review manuscript and supplement are separate from this public software release until declarations and permanent data DOI are approved. The [27 November predecessor](https://github.com/ipsissima/SMM/blob/74a6ebbc1cddce9774335d40cdf21cd644f91b18/paper/manuscript.md) is archived for provenance; its optimization text predates the final three-stage campaign and must not be cited as the final scientific revision. The source tree at [74a6ebbc](https://github.com/ipsissima/SMM/tree/74a6ebbc1cddce9774335d40cdf21cd644f91b18) provides the original passive and physiological analysis. See [provenance](../docs/PROVENANCE.md) and [data availability](../docs/DATA.md).
