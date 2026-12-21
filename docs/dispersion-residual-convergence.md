# Initial successive-refinement error check

This extends the [one-level exact benchmark](dispersion-residual-exact.md)
with a second application of the unchanged coarse-only residual score.
The adaptive sequence contains three solved meshes: the base, first
refinement and second refinement. Matching uniform controls use n=4,6,8.

## Fixed protocol

The accepted base, first adaptive solution and n=6 uniform solution are
reused with source/state hashes. The saved first adaptive field is mapped
bijectively onto its reconstructed mesh. Nodal concentration and full affine
flux traces supply scoring data; raw face indices are not assumed unchanged.

The same h²/D-weighted constitutive score is evaluated at degrees 10 and 14.
Its numerical integration must pass the unchanged 1% relative L1 gate.
Only the preceding numerical concentration/flux, prescribed coefficients and
geometry determine the next cell ranking. Exact-error values do not determine
cell selection, budgets or the number of levels.

The second budget is fixed at 70,656 cells, matching a fresh n=8 uniform
control, with the same 0.5% tolerance. The chosen mesh and its hash are frozen
before the new solves or exact-error evaluation. All production parameters,
including bounds [0,1], objective degree 8 and source degree 18, are unchanged.
Containment, volume tiling, geometry and source-support alignment remain
independently checked.

After both new solves pass, exact concentration and flux errors are measured
at integration degrees 20/24 with an analytic zero-exterior integral.
The first adaptive level's stored error is recomputed as an input-integrity
check. All cases use the same analytic normalization. Candidate and uniform
error ratios are reported separately.

## Interpretation

Three solution levels give an initial two-step error trend for one analytic
fixture. Adaptive sizes and refinement ratios are nonuniform; no formal
mesh-order fit, asymptotic convergence proof, error bound, automatic tolerance
or observed city accuracy follows from this check. Nondecreasing errors or
failure to beat a uniform control are recorded as failed screens rather
than hidden or used to change the score.

## Reproduction

Use serial real Float64 DOLFINx 0.11 from the repository root with
OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1:

    python -m tools.verification.dispersion_residual_convergence

The first exact benchmark must already be available at
output/verification/dispersion-residual-exact. New states and reports are
stored under output/verification/dispersion-residual-convergence.
The remaining dependencies are source code and the real numerical runtime;
no city run artifacts are read by this driver.

Focused tests include tests/test_dispersion_residual_convergence.py and the
preceding exact, residual, reference, wind-state and constrained-refinement
selections.

## Results

| Level | Adaptive cells | Adaptive concentration error | Uniform cells | Uniform concentration error | Adaptive flux error | Uniform flux error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 8,832 | 40.83% | 8,832 | 40.83% | 37.44% | 37.44% |
| 1 | 29,938 | 13.77% | 29,808 | 23.21% | 12.68% | 21.06% |
| 2 | 70,768 | 3.49% | 70,656 | 13.97% | 3.23% | 12.77% |

Adaptive concentration error ratios between successive levels are
0.337 and
0.254.
The second-level adaptive/uniform concentration-error ratio is
0.250.
All numerical gates, exact-error audits and 50 focused tests passed.
Concentration and flux errors decrease at both steps, and both are lower
than the matched uniform controls at each refined level. At level 2, the
adaptive concentration error is 75.0% lower than the uniform error, with a
0.159% cell-count difference. This supports the efficiency of the unchanged
rule on this fixture; the remaining 3.49% error is not an accuracy guarantee
for other problems or the city case.

The reused first-level error agrees on replay to
0 relative difference.
The additional two solves and their audits took 1387 s;
peak process memory was 4.54 GiB.
The full per-case numerical controls, source hashes and error measurements are
in the [validation record](validation/dispersion-residual-convergence.json).

The [weak-diffusion two-plume check](dispersion-residual-two-plume.md)
tests the same rule in an additional prescribed-velocity regime.
