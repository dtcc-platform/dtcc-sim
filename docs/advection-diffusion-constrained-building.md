# Computed-wind constrained transport around a building

The serial tetrahedral reference extends the separate
[bounded mixed experiment](advection-diffusion-constrained.md) to the existing
6 x 2 x 2 m tunnel with a 1 x 1 x 1 m cube. The fluid volume is 23 m3.
This is a synthetic coupling check, not city or observed-concentration validation.
The public transport solver and previous numerical methods are unchanged.

## Formulation and boundary conditions

Concentration is continuous piecewise linear (CG1). The independent transport
flux is BDM1: every triangular face shares three endpoint normal-flux values,
scaled by one third of its area. Normal flux is continuous between tetrahedra.
The sum of the three values is the integrated outward flux on a face, with
opposite signs in adjacent cells. Each cell has an explicit source-balance
constraint. The weighted primitive Type-2 least-squares objective and sparse
active-set QP algorithm are the ones described in the 2D reference.
This remains a paper-inspired adaptation, not the stabilized formulation of
Mudunuru and Nakshatrala (arXiv:1506.06099v2, section 4.3).

The wind is computed by the existing mixing-length Navier--Stokes setup.
The controlled wind uses molecular viscosity 0.5 m2/s; this is not calibrated
urban flow. Its full quadratic velocity is evaluated at volume and face quadrature points.
The scalar diffusivity is 0.01 + accepted_eddy_viscosity/0.7, evaluated from the
accepted closure expression. Wind is not projected to a constant or CG1 field
for transport. Gaussian emission at (1.1,1,0.5), width 0.3 m, is normalized to
one mass unit per second using analytic error-function integrals over the box
minus the solid. No artificial upper concentration limit is imposed.

- Inlet x=0: concentration is zero; the resulting mixed inlet flux is free.
- Building, ground, lateral sides and top: total normal scalar flux is zero.
- Outlet x=6: zero diffusive flux is imposed in the three P1 face-test moments:
  integral_face (q.n - (velocity.n)*concentration)*lambda_i = 0.

The outlet condition is a weak moment condition. The quadratic velocity times
linear concentration generally cannot equal the linear BDM1 normal trace
pointwise. The independent audit reports the pointwise trace mismatch separately;
small moment residuals must not be described as exact pointwise equality.
The boundary audit rejects outlet backflow or unacceptable wind leakage.

The source integral is compared with both its analytic value and degree-18
cell integration. Concentrations are bounded during the solve, not clipped after
it. Acceptance requires relative KKT and constraint residuals <=1e-10, no
concentration below -1e-12, local/global scalar balance and source-integration
errors <1e-8, closed-face flux values below 1e-12 and outlet moment residuals
below 1e-10. Geometry-based divergence and export checks are independent of the
matrix residual. These are checks for the new mixed formulation, not the old
single-field Galerkin or limited equations.

## Reproduce

Use the real DOLFINx 0.11 server environment, one MPI rank and one BLAS thread:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion_constrained_building --resolutions 4
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion_constrained_building_audit \
  output/verification/advection-diffusion-constrained-building/n4
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest tests/test_advection_diffusion_constrained_building.py \
    tests/test_advection_diffusion_constrained.py \
    tests/test_advection_diffusion_well_balanced.py -q
```

The six building tests independently check tetrahedral normal continuity and the
divergence theorem, exact representation of an arbitrary affine vector flux,
full-quadratic-wind contributions against a separate UFL integral, analytic source normalization, and MUMPS acceptance of an independently known
bounded conservative QP, and preservation of the collapsed Taylor--Hood velocity
ordering when restoring a checkpoint. The selected regression run passed 23 tests, including the bounded conservative
QP solved through MUMPS and two explicit SuperLU orderings.

The n=2 wind candidate is rejected before transport: dimensionless divergence
0.1968603 exceeds the existing 0.1 limit. That tolerance is not changed.
The n=4 wind passes its existing quality gates. The default resolution list
includes both candidates; the study returns nonzero if either is rejected.
The n=2 failure is evidence of insufficient wind resolution, not an accepted
transport result or a scalar mesh-refinement study.

Full P2 wind coefficients, accepted mixing samples, unmodified concentration,
BDM1 moments and bases, source loads, boundary audits, wind diagnostics and
ParaView exports are retained. The visualization export of wind is only a
preview; the checkpoint retains the full quadratic field for the independent
audit. Mixed-flux conservation is not a claim that the raw concentration-gradient
flux has the same budget. No exact evolving concentration reference is available
for this coupled example, so bounds and balance alone do not establish accuracy.


The 3D script explicitly defaults to PETSc MUMPS, the direct solver already used
for wind. `--linear-solver superlu` selects the alternative explicitly. The shared
2D QP helper retains its existing SuperLU default; optional linear-solver and
progress hooks do not change its equations or tolerances. Long-running COLAMD
and symmetric minimum-degree SuperLU diagnostics were time-truncated after a
MUMPS replay converged, rather than called numerical failures. The live-coefficient solve converges in four active-set iterations. An initial
replay incorrectly copied collapsed Taylor--Hood coefficients into a standalone
P2 space and is rejected. The corrected replay restores the native collapsed
space and verifies the live candidate against the same KKT and balance equations.
Checkpoints retain wind DOF coordinates and cell maps; a regression test checks
the restored physical quadratic field, rather than just its coefficient array. This is not a
controlled linear-solver performance benchmark.


## Accepted n=4 coupled result

There are 8,832 tetrahedra, 1,989 concentration values and 55,872 flux unknowns
before imposing boundary conditions. MUMPS converges in four active-set steps.
The live solve and corrected replay have relative KKT residual 2.28e-13 and
relative constraint residual 1.09e-14. Concentration ranges from 0 to 1.78165,
with no upper cap. The diffusivity at volume quadrature ranges from 0.010635 to
0.818095 m2/s. Cell-source quadrature error is 9.65e-10, below the 1e-8 gate.

The maximum cell budget error is 6.29e-16; summed absolute cell errors are
1.53e-14. Integrated outward flux is 0.0113526 through the zero-concentration
inlet and 0.9886474 through the outlet; closed-face flux is exactly zero.
Their sum matches the unit emission to 6.67e-16. The inlet escape is diffusive
transport to the prescribed clean boundary, not outlet backflow. The largest
outlet moment residual is 3.69e-18. These statements concern the independent
mixed numerical flux, not the raw gradient reconstruction.

The single accepted coupled mesh does not establish concentration accuracy or
mesh independence. A subsequent [refinement study](advection-diffusion-constrained-refinement.md)
records three coupled meshes, quadrature sensitivity and a sharp exact reference.
It retains resolution-dependent accuracy limits. Distributed solves and
realistic city validation remain separate work.


The independent saved-field audit also passes. Its reconstructed inflow
3.786431729015387 m3/s agrees with the live wind diagnostic to roundoff;
outlet backflow is zero and absolute closed-boundary wind leakage is 1.23e-15.
The concentration export preserves every computed value exactly. The outlet
pointwise trace mismatch is 1.69e-4 in L2 (relative 3.42e-4), while its enforced
moments remain within the stated tolerance. The constitutive flux L2 defect
is 0.12114. These defects are recorded rather than interpreted as accuracy
validation; their refinement is part of the next study.
