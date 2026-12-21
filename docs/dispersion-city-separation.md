# Fixed-geometry city sensitivity study

This controlled study separates the effect of refining scalar transport from
the additional effect of recomputing wind and its mixing-length closure.
It uses the original Johanneberg geometry and labelled 1 mg/s point-source
scenario, with the original source normalization and physical settings.

## Controlled comparison

The original 18,537 tetrahedra are locally subdivided into 35,951 tetrahedra.
Selected cells include all centroids within 40 m of the source and cells
accounting for half of the volume*h²*|grad c|² indicator. This is a controlled
plume/source selection, not a certified error estimator or automatic policy.

Three fields define the comparison:

- c00: replayed coarse wind and coarse transport.
- c01: refined transport with the original full P2 wind and CG2 Poisson wall
  potential restricted to the refined mesh; the original closure algebra is retained.
- c11: transport on the same refined mesh with newly accepted wind and closure.

The geometry, boundary-tag areas, source function and its normalization stay
fixed. Physical parent containment and per-parent volume tiling are independently
certified. Boundary tags are recovered from physical coarse faces, without
using unverified reported refinement parent indices. All numerical coordinates
remain local; the checkpoint records the translation to EPSG:3006 input coordinates.

The comparison integrates affine concentration and BDM1 flux differences
exactly on the certified refined tetrahedra. Both component changes use the
same coarse-field L2 reference norm. Their squared norms include a cross term:
||c11-c00||² = ||c01-c00||² + ||c11-c01||² + 2<c01-c00,c11-c01>.
Component percentages must not be added or interpreted as independent shares
of a true error. The 40 m source region uses the same selected refined cells
for every field.

The coarse replay agrees with the earlier native concentration field to
3.8e-13 relative L2 and 4.2e-13 relative maximum difference. Sample hashes
of the newly computed wind and diffusivity differ from the old run, so this
study uses the replayed coarse solution as its baseline. Its newly saved full
checkpoint replays all certificate values and gradients with zero difference.

An independent audit uses four-point degree-two tetrahedral cubature and
origin-subtracted parent-coordinate solves to check all concentration and flux
change metrics against the analytic affine-square integrals.

## Full wind checkpoints

The research helper dispersion_wind_state stores local tetrahedral geometry,
physical boundary tags, full P2 velocity, CG2 Poisson wall potential, parameters,
origin and value/gradient/closure certificate samples. It saves data-only NPZ,
loads with allow_pickle=False, checks coefficient SHA-256 hashes and reconstructs
only the declared mixing-length formula. The scalar wall field is the Poisson
potential, not the wall distance.

Replay matches nodes bijectively and handles local vertex permutations before
comparing certificate samples. It requires serial real Float64 DOLFINx 0.11.
The checkpoint is a research format for this closure and element pair, not a
general executable solver restart or a replacement for native Core Packages.
Native wind vertex previews do not contain the original P2 field.

A small bounding-box padding adds search candidates for boundary points.
Barycentric physical containment remains required. Transfer checks retain
absolute errors and field scales: this city study uses 1e-10 + 1e-10*scale,
where scale=max(1,max|original|,max|restricted|) for each quantity.
The earlier research cases retain their original absolute-only default.
This certificate tolerance does not change wind or transport acceptance gates.
The largest absolute transfer difference was 4.9e-9 in the wall-potential
gradient, whose maximum magnitude was about 1,041. Its scaled difference
was 4.7e-12. Velocity differed by at most 1.3e-12 and diffusivity by 1.7e-10.
Both stricter failed probes remain in the remote evidence archive.

## Reproduction

Run from the repository root in the real DOLFINx 0.11 environment, with
OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1:

    python -m tools.verification.dispersion_city_preparation geometry
    python -m tools.verification.dispersion_city_preparation baseline
    python -m tools.verification.dispersion_city_separation
    python -m tools.verification.dispersion_city_separation_audit

The original package and point-scenario input under
output/verification/dispersion-city are required. The evidence archive retains
them, the prepared meshes, full checkpoints, scalar states, diagnostics and
logs. Preparation paths are fixed to this reference scenario.

Focused checks:

    python -m pytest tests/test_dispersion_wind_state.py \
        tests/test_advection_diffusion_constrained_wind_local.py \
        tests/test_advection_diffusion_constrained_wake.py

## Results

| Field | Transport refinement | Recomputed wind/closure | Combined change | Cross cosine |
| --- | ---: | ---: | ---: | ---: |
| Concentration | 20.88% | 12.28% | 25.11% | 0.0854 |
| Flux | 13.21% | 11.06% | 20.62% | 0.4399 |
| Source-region concentration | 28.40% | 14.50% | 31.17% | -0.0550 |

All wind and scalar acceptance checks passed. The two refined scalar solves
took 214 s and 204 s.
The full controlled phase took 738 s after baseline preparation;
peak process memory was 2.13 GiB.
Nineteen focused regression tests passed.

Detailed results and tolerances are recorded in
[the validation record](validation/dispersion-city-separation.json).

Transport refinement has the larger concentration effect in this experiment,
especially near the source, while wind/closure changes are also material.
The component changes combine to 25.11%, with a cross cosine of 0.0854;
they are not additive. Further source/plume transport-resolution checks are
more informative than assuming that a larger coupled solve alone settles
accuracy. Wind sensitivity still needs to be tracked alongside them.

## Scope

This tests one controlled local refinement. It does not directly attribute the
previous 14.43% change between separately remeshed global grids. The mesh,
selection and interactions differ. It does not establish an asymptotic order,
city mesh convergence, observational accuracy or a physically calibrated source.

The [additional frozen-wind refinement](dispersion-frozen-refinement.md)
checks a second transport level and locates the remaining field changes.

The [four-case wind and mixing attribution](dispersion-wind-mixing.md)
separates the two factors on the same refined transport mesh.
