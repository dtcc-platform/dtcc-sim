# Conservative bounded transport reference

This separate serial prototype uses CG1 concentration and BDM1 normal-continuous
fluxes. It passes the manufactured signed-source/distorted-mesh study through
64 x 64. It does not replace the public SUPG solver or the earlier experimental
schemes, and is not validated for city geometry, computed wind, open boundaries,
3D, turbulent mixing or MPI.

## Numerical identity

Reference: M. K. Mudunuru and K. B. Nakshatrala,
[On enforcing maximum principles and achieving element-wise species balance for
advection-diffusion-reaction equations under the finite element method](https://arxiv.org/abs/1506.06099v2),
arXiv:1506.06099v2, 7 November 2015, equations 4.1--4.5.

The experiment adapts the weighted primitive Type-2 mixed least-squares
functional. With constant velocity beta=(1,0.4), scalar diffusivity D and no
reaction, it minimizes

    1/2 integral |q - beta*c + D*grad(c)|^2 / D
      + 1/2 integral |div(q) - source|^2

subject to prescribed concentration boundary values, c >= 0, an upper bound
only when independently known, and the equality

    integral_cell div(q) = integral_cell source

for every triangle. The objective is discretized in physical coordinates;
this is not the squared residual of the original Galerkin matrix.
CG1 nodal bounds bound the concentration over the whole triangle.
The divergence term is constant on the equality-feasible set for these spaces;
retaining it does not change the exact constrained minimizer.

**Adaptations:** BDM1 replaces the paper's equal-order flux space. Each edge
has two degrees of freedom: the endpoint outward normal flux values times
half the edge length. Shared degrees of freedom give continuous normal flux;
their sum is the integrated edge flux. Flux orientation is outward from the
first incident cell and opposite in the second. This makes cancellation of
internal fluxes explicit. BDM1 represents every affine vector field. A primal-dual
active-set algorithm solves sparse equality-constrained KKT systems instead of
the paper's interior-point algorithm. The stabilized functional of section 4.3
is **not** implemented. The primitive formulation's behavior on these smooth
manufactured examples does not establish performance for general sharp layers.

RT0 is retained as an explicit lower-order comparison. Its flux space cannot
represent the affine-control flux and gives a concentration L2 error 0.01227
on the uniform n=8 control. Its sharp-case rates are only 0.960 and 1.190.
The RT0 study is rejected despite meeting bounds and conservation.

## Acceptance and source identity

The original case has exact concentration sin(pi*x)^4 sin(pi*y)^4, independently
expanded signed forcing, D=0.003+0.004*x+0.002*y, zero Dirichlet data and known
bounds [0,1]. Its n=32 geometry and original nodal source vector are checked
bit-for-bit against the captured capacity-failure inputs. Original Galerkin
A and b remain unchanged. Cell source integrals are assembled directly from the
same physical source using degree-6 quadrature, matching the baseline rule;
the reconstructed nodal loads agree to floating-point assembly roundoff.
An independent DOLFINx DG0 assembly tests the cell-source integrals.

No concentrations are clipped, source values altered, artificial background
added, or acceptance tolerance loosened. Active concentration bounds are part
of the solved optimization problem, not postprocessing. Positive Gaussian
emission has only a lower bound and no arbitrary concentration cap.

The new algebraic acceptance uses the **new QP's** relative KKT and equality
residuals <=1e-10, concentration bound violations <=1e-12, source-integration
error and conservation errors <1e-8. It does not claim to solve either previous
limited residual or the original Galerkin equality. The n=32 original Galerkin
relative residual is 0.01872 and is recorded as a diagnostic. The constitutive
flux defect is also reported, and falls with refinement. Conservation is
established for the independent mixed numerical flux q, not claimed for the
raw flux reconstructed from concentration gradients.

## Results

| Distorted sharp case | L2 concentration error | Min / max | Relative KKT | Relative cell balance |
| --- | ---: | --- | ---: | ---: |
| n=16 | 0.00619577 | 0 / 1 | 1.24e-14 | 5.28e-13 |
| n=32 | 0.00146402 | 0 / 1 | 4.34e-14 | 3.86e-12 |
| n=64 | 0.000362197 | 0 / 1 | 1.82e-13 | 3.33e-11 |

The h_max-based error rates are 2.176 and 2.040. The maximum absolute cell
balance defect is <=1.68e-13. The sum of absolute cell defects normalized by
integral |source| is <=1.61e-11. Normalized global budget errors are <=2.59e-13.
The original n=32 error improves on the source-balanced prototype's 0.00238077,
whose negative minimum was -0.00339062.

Uniform constant-D and distorted variable-D affine controls recover both
concentration and flux with L2 errors <3.3e-14. The n=32 emission control is
nonnegative, uncapped, and conserves its source. Different initial active sets
(no active bounds versus all free concentrations at the lower bound) require
4 versus 8 iterations and give identical stored n=32 concentrations.
This agreement is not a general nonlinear convergence proof.

Coarse sharp n=8 and emission n=16 controls are explicitly **rejected** because
local source-quadrature errors are 1.28e-7 and 7.88e-8, exceeding 1e-8, even
though their bounds and algebraic balances pass. These records remain under
`coarse_rejected_diagnostics`. They are not counted as accepted controls.
The accepted refinement starts at n=16; the accepted emission control uses
n=32. The source rule on the original n=32 benchmark remains unchanged.

## Reproduce and evidence

Run from the server checkout with its real DOLFINx 0.11 environment:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion_constrained
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest tests/test_advection_diffusion_constrained.py -q
```

The full study needs `failed-state.npz` and `state-coordinates.npy` in
`output/verification/advection-diffusion-capacity` for the original-input audit.
Individual reference functions and tests do not require those captured files.
`--flux-space RT0 --output output/verification/constrained-rt0-rerun` selects
the lower-order comparison explicitly; it does not silently change methods.

Output is under `output/verification/advection-diffusion-constrained`: JSON
reports, unmodified concentration XDMF/H5, original A and source, and NPZ states
with actual concentration and flux degrees of freedom, topology, source loads
and flux basis coefficients. Fluxes are endpoint normal moments, not vector
samples or concentrations. Numerical normal continuity is checked independently
using edge quadrature and the divergence theorem. The archive retains the
failed RT0/coarse diagnostics as well as the accepted refinement.
The [audit](validation/advection-diffusion-constrained.json) records hashes,
runtime identity, regression results and the evidence archive.

A subsequent [3D building/wind coupling check](advection-diffusion-constrained-building.md)
uses the same constrained principle with explicit wall and outlet treatment.
Further coupled accuracy/refinement and distributed performance checks remain.
No general positivity, accuracy or scalability claim beyond the recorded cases
is made.
