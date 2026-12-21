# Coarse-only residual refinement test

This tests one practical marking rule without reading a finer concentration
or flux solution. Inputs are the accepted 35,951-cell transport state, its mesh,
the original full wind/closure checkpoint and a fixed 169,218-cell budget.

## Fixed rule

For each preceding tetrahedron T, the ranking score is

    score_T = h_T^2 integral_T |q - beta*c + D*grad(c)|^2 / D

Here h_T is the maximum edge length, c is CG1 concentration, q is the full
affine BDM1 total flux, beta is the accepted P2 velocity, and D includes the
frozen mixing-length closure. The flux residual and D^-1 weight match the
active solver's constitutive least-squares objective. The h_T² factor is
a deliberate concentration-oriented heuristic, fixed before reference
validation. Neither the continuous source-oscillation residual nor boundary
or active-bound dual residuals are included.

This is a ranking score, not a certified concentration-error estimator.
[Cai and Ku (2011)](https://doi.org/10.1137/110822682) motivate mesh-size-weighted
least-squares residuals and explain why the natural least-squares norm alone
need not estimate L2 or local errors. Their flux definition, boundary
conditions and unconstrained analysis differ from this solver.
The active constrained method is an adaptation of the weighted mixed
formulation described by
[Mudunuru and Nakshatrala (2015)](https://arxiv.org/abs/1506.06099v2).
No error theorem from either paper is claimed for this marking rule.

Degree-10 score integration is audited with degree 14. A relative L1 score
difference above 1% rejects preparation; the rule is not silently adjusted.
The cells are ranked once and the marked count is adjusted to meet the fixed
budget within 0.5%. The same wind, source normalization, geometry, numerical
parameters and all production acceptance gates apply to the resulting solve.

## Separation from validation data

The chosen mesh and its hash are written before any comparison-only geometry
is opened. Fine scalar states are never read during scoring or selection.
Older layout markings are subsequently used only to construct a common
integration overlay, after selection is frozen.

The overlay must be geometrically nested inside both the new candidate and
the solved 226,411-cell reference. It is not another PDE solve. The reference
need not be uniformly finer than the new candidate; that property is checked
and reported explicitly. Exact P1 concentration and affine BDM1 flux differences
are integrated on the certified overlay and independently audited by
degree-two cubature. The reference norm is checked against the preceding
comparison to ensure that overlay construction has not changed normalization.

Agreement with that numerical reference is the validation metric.
It does not establish either solution's true error or city mesh convergence.
Only one preselected rule is tested here; a poor result is retained.
This is the same development case used to study placement, not an independent
or blind validation of the choice of rule.

## Reproduction

In the serial real Float64 DOLFINx 0.11 environment, from the repository root,
with OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1:

    python -m tools.verification.dispersion_residual_refinement prepare
    python -m tools.verification.dispersion_residual_refinement solve
    python -m tools.verification.dispersion_residual_refinement compare

The earlier separation, frozen-refinement, plume-placement and solved-reference
evidence must be available under output/verification. Results are written under
output/verification/dispersion-residual-refinement.

Focused tests:

    python -m pytest tests/test_dispersion_residual_refinement.py \
        tests/test_dispersion_common_reference.py \
        tests/test_dispersion_plume_refinement.py \
        tests/test_dispersion_frozen_refinement.py \
        tests/test_dispersion_wind_state.py \
        tests/test_advection_diffusion_constrained_wind_local.py \
        tests/test_advection_diffusion_constrained_wake.py

## Results

| Marking rule | Cells | Concentration difference to stored reference |
| --- | ---: | ---: |
| Source-focused | 168,635 | 4.202% |
| Retrospective plume-focused | 169,218 | 0.072% |
| Coarse-only residual | 169,289 | 0.383% |

The coarse-only candidate has a 0.213% flux
difference, a 0.200% source-region
concentration difference and a 0.492%
outside-source concentration difference. The comparison overlay has
240,746 cells and is used for integration only.
The stored reference is uniformly finer than the candidate: False.

All numerical checks and 43 focused tests passed. The source total is
1e-06 kg/s, the global budget defect is 1.06e-21,
and the minimum concentration is 0 kg/m³.
Transport took 1320 s; peak process memory was
8.68 GiB. Selection used no fine scalar fields.
Detailed controls, hashes, quadrature audits and the reference-comparison
limitations are in the [validation record](validation/dispersion-residual-refinement.json).

The coarse-only rule agrees about 11 times more closely with the stored
reference than source-focused marking, at nearly the same cell budget.
It is about 5.3 times farther from that reference than the fine-informed
placement. The candidate transport time was 1,320 s, compared with 1,287 s
for source-focused and 1,188 s for fine-informed placement. The advantage is
removing the fine scalar solution from selection inputs, not a demonstrated
speedup of the candidate solve itself.

The degree-10/14 score audit differed by 0.0533% in relative L1.
The selected cells cover 99.92% of the coarse residual score. The final layout
places 41.9% of its cells within 40 m of the source. These selection statistics
are diagnostics, not error bounds.

This is promising agreement for one development case. The stored reference
is not uniformly finer everywhere, so differences cannot be identified with
true candidate error. The [separate exact-solution benchmark](dispersion-residual-exact.md) now tests
the same rule against actual concentration error.
No automatic accuracy tolerance or general refinement guarantee is established.
