# Solved common-mesh city reference

This follows the [matched-budget placement experiment](dispersion-plume-refinement.md).
The already prepared common refinement has 226,411 tetrahedra and contains
both the 168,635-cell source-focused and 169,218-cell plume-focused layouts.

## Controlled reference

Transport is solved on that common mesh using the original accepted full P2
wind, CG2 Poisson-potential mixing-length closure, source function and original
source normalization. Physical geometry, boundaries, numerical parameters and
acceptance gates stay fixed. Wind is not recomputed.

Inputs are hashed before the solve. Containment, volume tiling and boundary
areas are independently checked. Full coefficient restriction uses the same
audited policy as the earlier frozen-wind studies. The scalar solve retains
positivity, KKT, local/global conservation, source integration, wall flux and
independent open-boundary moment checks.

## Comparison

Each candidate layout is independently certified as a parent mesh of the
solved reference. Its CG1 concentration and affine BDM1 flux are evaluated
on the reference tetrahedra without averaging across former cell boundaries.
Both candidate differences use the same reference-field L2 normalization.

Analytic affine-square integrals are checked with independent four-point
degree-two cubature. Whole-domain, source-region and outside-source
concentration differences use common cells and the same reference field.
The 40 m source region is defined by reference-cell centroids.
The previous source/plume placement difference is also reintegrated to
check that the stored fields and geometry have not changed.

Agreement with this enriched numerical reference is not a known true error.
The reference itself can retain transport, quadrature, fixed-wind, geometry
and source-model errors. No convergence order or observed-data accuracy is
established by this single additional solve.

## Reproduction

Use the serial real Float64 DOLFINx 0.11 environment from the repository root,
with OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1:

    python -m tools.verification.dispersion_common_reference prepare
    python -m tools.verification.dispersion_common_reference solve
    python -m tools.verification.dispersion_common_reference compare

The preceding separation, frozen-refinement and plume-placement evidence
must exist under output/verification. Results are stored under
output/verification/dispersion-common-reference.

Focused verification:

    python -m pytest tests/test_dispersion_common_reference.py \
        tests/test_dispersion_plume_refinement.py \
        tests/test_dispersion_frozen_refinement.py \
        tests/test_dispersion_wind_state.py \
        tests/test_advection_diffusion_constrained_wind_local.py \
        tests/test_advection_diffusion_constrained_wake.py

## Results

| Layout | Concentration difference | Flux difference | Source-region concentration difference | Outside-source concentration difference |
| --- | ---: | ---: | ---: | ---: |
| Source-focused | 4.20% | 2.76% | 1.16% | 5.67% |
| Plume-focused | 0.07% | 0.09% | 0.10% | 0.03% |

Both layouts use the same solved-reference normalization. The plume/source
concentration-reference-difference ratio is
0.017.
The stored source/plume placement comparison agrees after reintegration to
0 relative difference.
All independent cubature and physical nesting checks passed.

The reference source total is 1e-06 kg/s, the global budget
defect is 1.69e-21, and the concentration minimum is
0 kg/m³. All numerical acceptance gates and 35 focused
tests passed. Transport took 1705 s; the controlled phase
took 1847 s including geometry and transfer checks. Peak process
memory was 11.67 GiB.

Detailed parameters, exact reference identities and hashes, geometry/transfer
checks and evidence paths are in the
[validation record](validation/dispersion-common-reference.json).

The plume-focused layout agrees more closely with this reference in every
reported metric. Its global concentration difference is about 58 times smaller
than the source-focused layout's difference, at essentially the same cell
budget and the previously measured 7.7% lower transport time.

The earlier larger update from the preceding mesh did not predict poorer
agreement with this reference: successive increments alone could not rank
these layouts.
The direct common-reference comparison supplies stronger evidence for this case.

The placement rule is still retrospective: it used a previous fine solution.
A practical follow-up is to test a refinement indicator using only the coarse
solution. This result does not validate such an indicator, establish the
reference's own error, or resolve wind, geometry, emissions or observational
uncertainty.

The [coarse-only residual test](dispersion-residual-refinement.md) evaluates
that practical follow-up without using a fine scalar solution for selection.
