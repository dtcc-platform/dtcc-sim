# Wind refinement on a common fine transport mesh

The [four-case attribution](dispersion-wind-mixing.md) found a larger
concentration response to changing velocity than to changing diffusivity.
This study adds another consistent wind/closure level while keeping the
transport mesh fixed across all comparisons.

## Fixed experiment

The three wind meshes contain 18,537, 35,951 and 169,218 tetrahedra. They
share the original Johanneberg geometry. The last mesh is the already
prepared retrospective plume mesh, not a newly tuned wind indicator.
Physical nesting, per-parent volume tiling, boundary areas and input
coordinates are certified. This adaptive sequence does not define a
uniform-h convergence order.

All three scalar transport solutions use the same 169,218-cell mesh:

- Original wind and closure: solve again, retaining the earlier accepted
  plume-mesh state as a numerical control.
- Intermediate wind and closure: restrict the saved full fields exactly to
  the common mesh, then solve transport.
- New wind and closure: compute a new consistent wind solution on the
  common mesh, save its full checkpoint and solve transport there.

The full P2 velocity and CG2 Poisson wall potential are retained. Coefficient
restriction uses the existing absolute-plus-relative certificate tolerance,
1e-10 + 1e-10*scale. Checkpoint replay audits values, gradients, closure
algebra and hashes. Vertex previews are not numerical inputs.

Wind settings, scalar settings, geometry, physical boundary laws, source
function and source normalization remain fixed. The source is the same
labelled 1 mg/s point scenario. Input and numerical-code hashes, accepted
diagnostics and coefficient snapshots are retained. No acceptance gate is
relaxed. A failed solve or noncontracting change remains a reported result.

The accepted new wind checkpoint is reused for the transport comparison.
All three transport levels are recomputed using the same linear-accuracy
implementation and can run in separate processes. Each process uses one
MPI rank and one OpenMP/BLAS thread.

## Measuring the trend

Saved concentration and full affine flux fields are mapped bijectively onto
the same physical cells. Exact affine-square tetrahedral formulas measure
the 0-to-1 and 1-to-2 increments. Independent four-point degree-two cubature
audits the norms. Both increments use the original-wind solution norm on
this common fine transport mesh. The same 40 m source-centroid region is
used at every wind level.

The second/first increment ratio indicates whether the measured changes
contract on this mesh. It is not a true-error bound, an asymptotic order or
an automatic tolerance. Concentration and flux are reported globally and
in the source region; contraction is a diagnostic screen, separate from
numerical acceptance.

The original-wind scalar solution previously agreed closely with a larger
stored scalar reference. That does not certify scalar resolution for the
new winds. A common scalar mesh controls one source of variation without
proving that its remaining error is small. These are combined consistent
wind/closure updates, not isolated velocity-only interventions.

## Linear accuracy and retained rejection

The uncorrected fine-wind transport solve was rejected after an active-set
cycle: relative KKT residual 2.05e-10 exceeded the required 1e-10, while
balance and bounds were within their limits. That rejected run, its
executed source and accepted wind/middle checkpoints are preserved.

MUMPS now reuses each unchanged LU factorization for three residual-correction
solves. Residuals use NumPy longdouble arithmetic; its extra precision depends
on the platform. The working PETSc solution, matrix data and finite-element
fields remain Float64. The equations, matrix, bounds and all acceptance
thresholds are unchanged. Independently recomputed QP residuals still decide
acceptance, and a failed correction cannot promote an unconverged candidate.

For a consistent wind comparison, all three transport fields are recomputed.
The original- and middle-wind controls must agree with their earlier accepted
fields within a predeclared 1e-8 relative L2 threshold. Concentration and flux
are both checked with independent cubature. Backend hashes explicitly record
the linear-accuracy change; earlier cached results are not relabelled.

## Reproduction

Use serial real Float64 DOLFINx 0.11 from the repository root with
OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1. With the retained original study
evidence available, set the output to
output/verification/dispersion-wind-refinement-corrected:

    python -m tools.verification.dispersion_wind_refinement recover --output output/verification/dispersion-wind-refinement-corrected
    python -m tools.verification.dispersion_wind_refinement original --output output/verification/dispersion-wind-refinement-corrected
    python -m tools.verification.dispersion_wind_refinement middle --output output/verification/dispersion-wind-refinement-corrected
    python -m tools.verification.dispersion_wind_refinement fine --output output/verification/dispersion-wind-refinement-corrected
    python -m tools.verification.dispersion_wind_refinement compare --output output/verification/dispersion-wind-refinement-corrected

The original, middle and fine transport phases are independent after recover.
Comparison requires all three accepted reports. Recovery verifies that only
the declared linear backend file changed against the original preparation.
The original preparation/wind phases and rejected scalar attempt are retained
with their executed-source identities in the evidence archive.

Input evidence comes from dispersion-separation, dispersion-plume-refinement
and the original dispersion-city package and point-source file.
Completed output is stored in output/verification/dispersion-wind-refinement-corrected;
the uncorrected attempt remains in output/verification/dispersion-wind-refinement.

Focused checks cover full wind checkpoint replay, coefficient restriction,
physical field traces, common-reference integration and retention of
noncontracting increment screens.

This experiment does not establish city mesh convergence, an accurate
turbulence closure, calibrated emissions or agreement with observed pollution.

## Results

| Quantity | First wind increment | Second wind increment | Second/first ratio | Contracting |
| --- | ---: | ---: | ---: | --- |
| concentration | 13.13% | 8.12% | 0.619 | yes |
| flux | 11.12% | 7.61% | 0.684 | yes |
| source region concentration | 13.84% | 6.27% | 0.453 | yes |
| source region flux | 13.69% | 7.04% | 0.514 | yes |

Both increments in each row use the same original-wind field norm on the
common fine transport mesh. They measure changes, not true errors.
All production wind/scalar acceptance checks and independent norm audits
passed; 70 focused tests passed. Contraction screens are retained separately.

The new wind phase took 1416 s. Middle-wind and new-wind
scalar solves took 1201 s and
1230 s. The largest individual-process
peak memory was 9.55 GiB;
this is not aggregate concurrent memory.
Original-wind transport was also recomputed in 1224 s.
The largest relative L2 change in an earlier accepted control was 1.52e-11; all control checks passed at 1e-8.
The [validation record](validation/dispersion-wind-refinement.json) contains
all diagnostics, input identities, transfer certificates and state hashes.

All four increment screens contract, with global concentration and flux
ratios 0.619 and 0.684. Near the source the ratios are 0.453 and 0.514.
This is an initial trend on one adaptive sequence, not an asymptotic order.
The remaining global concentration change is 8.12% of the fixed reference
norm, so mesh convergence is not established.

The corrected fine case has relative KKT residual 2.24e-13, balance residual
1.15e-14 and zero bound violation. The unchanged acceptance threshold is
1e-10. The rejected 2.05e-10 case remains in the evidence. Recomputed
accepted controls differ by at most 1.52e-11 relative L2, well below the
predeclared 1e-8 check.

These percentages use a finer transport mesh and a different fixed reference
than the four-case attribution; their numerical values are not interchangeable.
Before another wind level, check transport resolution for the new wind using
the already certified larger common scalar mesh. Close agreement of the
original-wind scalar field does not establish resolution for this new field.

The [frozen-new-wind transport check](dispersion-new-wind-transport.md)
measures the additional scalar-only change on the 226,411-cell common mesh.
