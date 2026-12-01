# Exact-solution benchmark for coarse-only residual marking

This applies the fixed [coarse-only residual rule](dispersion-residual-refinement.md)
to a manufactured problem separate from the city development case.
The analytic fixture was previously used to verify the backend; this is its
first application to this marking rule. No city fields or numerical reference
solutions enter the experiment.

## Problem and independent checks

The domain is a 6 × 2 × 2 tunnel with a 1 × 1 × 1 ground-attached building
removed. All meshes preserve fluid volume 23 and the same physical exterior.
Coordinates are local and the benchmark is nondimensional.

The exact concentration is the product

    c*(x,y,z) = sin^4(pi*(x-.5)) sin^4(pi*(y-.5)) sin^4(pi*z)

inside (.5,1.5) × (.5,1.5) × (0,1), and zero outside. This compact C3
profile lies upstream of the building. The known total flux is
q* = beta*c* - D*grad(c*), with

    beta = (1+.1*y^2, .05*z^2, .02*x^2)
    D = .03+.002*x+.001*y+.001*z

The forcing is div(q*), expanded independently with NumPy and checked against
symbolic UFL differentiation. It has sources and sinks and is not an observed
emission inventory. The inlet concentration is zero, the right end uses
advective outflow, and the other faces are closed to scalar flux.
The exact profile and gradient vanish at the physical boundary, satisfying
these conditions. The analytic velocity is prescribed, not a CFD wind solve.

Fresh solves use the maintained BoundedAdvectionDiffusionSolver with bounds
[0,1], objective degree 8 and source degree 18. The benchmark forcing needs
higher source integration than the city test; all three benchmark cases
use identical numerical settings and production acceptance gates.

## Frozen selection and controls

The base is the n=4 mesh with 8,832 cells. The unchanged h²/D-weighted
constitutive score is computed from that solved concentration/flux and
analytic beta/D, using degrees 10 and 14 and the same 1% score-audit gate.
The target is the predetermined n=6 uniform-control budget, 29,808 cells,
with the same 0.5% cell-budget tolerance as the city experiment.

The selected mesh is saved and hashed before the control solve or any
concentration/flux error evaluation. The selector uses no exact-error field,
support mask or fine solution. The known analytic function is used to define
the forcing; that does not supply solution-error data to the selector.
The benchmark case, score and comparison protocol are not changed after
error evaluation.

Exact errors are integrated at degrees 20 and 24. Their squared errors must
agree within 1e-4 relative. The exterior exact fields are zero, so their
CG1/BDM1 error contributions are integrated analytically by the affine mass
formula. Mesh/support alignment is certified. Concentration normalization is
the closed form (35/128)^3 for its squared L2 norm. Tensor Gauss rules with
32 and 48 points per axis independently check that normalization and the
exact flux norm.

The fixed accuracy hypotheses are that the selected mesh improves the
base concentration error and the matched-budget uniform concentration error.
A failed hypothesis is retained separately from numerical acceptance.

## Reproduction

Use serial real Float64 DOLFINx 0.11 from the repository root, with
OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1:

    python -m tools.verification.dispersion_residual_exact

Results are stored under output/verification/dispersion-residual-exact.
The driver does not require the earlier city run artifacts.
The score function's file hash is checked against the preceding city record
when the completed validation evidence is finalized.

Focused regression includes tests/test_dispersion_residual_exact.py and the
preceding residual, reference, wind-state and constrained-refinement selections.

## Results

| Case | Cells | True concentration L2 error | True flux L2 error | Solve and export time |
| --- | ---: | ---: | ---: | ---: |
| base | 8,832 | 40.83% | 37.44% | 50 s |
| uniform | 29,808 | 23.21% | 21.06% | 191 s |
| residual | 29,938 | 13.77% | 12.68% | 185 s |

At a 0.436% cell-count difference,
the residual-selected mesh reduces the true concentration error by
40.7% relative to the uniform control.
Both fixed accuracy hypotheses passed. All production numerical checks,
error/forcing audits and 45 focused tests passed.

The maximum source-formula discrepancy is
2.49e-14; the largest relative squared-error
change between integration degrees 20 and 24 is
4.89e-14.
The full study took 466 s; peak process memory was
1.87 GiB.

The score implementation matches the stored source hash from the city experiment.
The selected mesh was frozen before exact-error evaluation. This supports
refinement efficiency for this separate analytic fixture, without establishing
an error bound, general reliability or observed city accuracy. The remaining
13.8% concentration error is material; this one-level test is not an accuracy
tolerance guarantee or a convergence study.

Detailed source identities, hashes, numerical checks and all case results are
in the [validation record](validation/dispersion-residual-exact.json).

A [successive-refinement study](dispersion-residual-convergence.md) extends
this result to a second adaptive level and a fresh matched uniform control.
