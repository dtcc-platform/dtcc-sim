# Additional frozen-wind city transport refinement

This follows the [controlled separation study](dispersion-city-separation.md).
It refines transport again around the same labelled test source, with the
original full P2 wind and mixing-length closure fixed throughout.

## Controls and comparison

The accepted 35,951-cell frozen-wind solution supplies the concentration-gradient
marking indicator. Cells within 40 m of the source, plus cells contributing half
of volume*h²*|grad c|², are marked for edge refinement. Conforming subdivision
produces 168,635 tetrahedra. The indicator is a controlled selection rule, not
a certified error estimator; the varying local refinement does not define a
global convergence order. The source-region volume-weighted median cell
diameter falls from 21.19 m to 11.70 m to 5.88 m across the three levels.
The centroid-based region volume changes by about 0.57% between the last
two levels; both successive differences are recomputed on the final common
region, rather than comparing different masks.

Physical containment and per-parent volume tiling are checked against both
the preceding transport mesh and the original wind mesh. The two parent maps
must agree under composition. Exterior tags are recovered from certified
physical coarse faces, and all boundary-tag areas must remain unchanged.

Full velocity and Poisson-potential coefficients are restricted directly from
the original wind checkpoint. The original closure algebra, boundary policy,
source function, normalization and numerical parameters stay fixed. The same
transfer certificate policy and all production acceptance checks from the
separation study apply. No wind solve is performed.

Let c0, c1 and c2 denote the original, first-refined and newly refined
concentrations with that fixed wind. Both successive differences,
c1-c0 and c2-c1, are integrated exactly on the new mesh. The same fixed
coarse-field L2 norm normalizes them. Their absolute norm ratio reports
whether the increments contract. The source-region comparison uses one common
set of new cells with centroids within 40 m; its representation differs slightly
from the earlier study's region.

Affine BDM1 flux differences receive the same comparison. An independent
four-point degree-two tetrahedral cubature checks every reported norm. Saved
field traces use origin-subtracted physical coordinate solves. Tests include
translated fields and contracting, equal and increasing increments: a
noncontracting trend is recorded rather than discarded.

## Reproduction

Use the serial real Float64 DOLFINx 0.11 environment from the repository root,
with OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1:

    python -m tools.verification.dispersion_frozen_refinement --prepare-only
    python -m tools.verification.dispersion_frozen_refinement
    python -m tools.verification.dispersion_frozen_refinement --localize

The preceding study's full wind checkpoint, scalar states, original source
and native package must be available under output/verification.
Prepared inputs are hashed and checked before solving. Results are stored
under output/verification/dispersion-frozen-refinement.

Focused analysis checks:

    python -m pytest tests/test_dispersion_frozen_refinement.py

## Results

| Field | First refinement change | Next refinement change | Next / first |
| --- | ---: | ---: | ---: |
| Concentration | 20.88% | 18.45% | 0.883 |
| Flux | 13.21% | 10.28% | 0.778 |
| Source-region concentration | 28.33% | 20.04% | 0.707 |

The changes share the fixed original coarse-field L2 reference norm.
All numerical acceptance checks passed. The integrated test source was
1e-06 kg/s, the global budget defect was 2.12e-22,
and the minimum concentration was 0 kg/m³.
The transport solve took 1287 s; the controlled phase took
1401 s including geometry and transfer checks. Peak process
memory was 8.92 GiB. All 23 focused tests passed.

The first global concentration and flux increments also agree with the
preceding study after reintegration on the new mesh. Independent degree-two
cubature agrees with the exact norm formulas. Detailed checks and tolerances
are in the [validation record](validation/dispersion-frozen-refinement.json).

The global increment contracts by only 11.7%, and the source-region increment
by 29.3%. Both remain substantial. The new transport solve takes 6.02 times
as long as the preceding one, so this is weak evidence of convergence despite
the added resolution. No city convergence or fine-grid error bound is established.

An exact cellwise decomposition of the latest squared concentration increment
places 15.24% within 20 m, 31.71% at 20–40 m, 43.98% at 40–80 m and 9.07%
beyond 80 m. Thus 53.05% lies outside the 40 m source neighbourhood, although
77.5% of the new cells are inside it. Just 11,237 cells cover 80% of the squared
increment. These locate field changes, not true discretization error.
The follow-up [matched-budget placement experiment](dispersion-plume-refinement.md)
compares a retrospective plume-focused alternative with this source-focused layout.

## Limits

This is a fixed-wind transport sensitivity check for one assumed point release.
The observed contraction is weak and does not establish fine-grid accuracy
or city mesh convergence. The original tessellated geometry is held fixed;
its approximation to real terrain and buildings remains a separate uncertainty. The separate
wind/closure sensitivity, source-width and release-height uncertainty, and
absence of observed concentration validation remain relevant.
