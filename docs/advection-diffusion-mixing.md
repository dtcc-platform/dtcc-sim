# Spatially varying turbulent mixing

The experimental transport solver accepts a scalar UFL diffusivity coefficient
on its numerical mesh. After an accepted numerical wind solve,
`wind.eddy_viscosity` holds the actual closure expression on that same mesh.
It is a snapshot independent of the mixed nonlinear solver and later edits
to the returned velocity. It is not a cell-average or visualization field.

```python
velocity, pressure = wind.simulate()
coefficient = molecular_diffusivity + wind.eddy_viscosity / schmidt_number
transport = AdvectionDiffusionSolver(
    mesh=velocity.function_space.mesh,
    velocity=velocity, source=emissions,
    diffusivity=coefficient,
    dirichlet=[(inflow_boundary, background_concentration)],
)
concentration = transport.simulate()
```

Choose finite positive molecular diffusivity and Schmidt number explicitly.
The constant closure returns a scalar DOLFINx Constant. The ABL closure retains
its distance-based equilibrium viscosity. The mixing-length closure retains
the strain-based viscosity evaluated with a copy of the accepted P2 velocity,
including the wind solver's shear regularization. Stokes supports the constant
and ABL closures; the mixing-length closure requires Navier–Stokes.

`eddy_viscosity` is None before the first solve and is cleared at the start
of a rerun, including failed reruns. It becomes available only after the
wind's numerical acceptance checks pass. It is a backend coefficient, not
yet a native Core field or dataset. The wind return type is unchanged.

## Variable coefficient contract

The optional `diffusivity=` keyword overrides the scalar fallback in
`AdvectionDiffusionParameters.diffusivity`. It accepts a real scalar or a
same-mesh scalar UFL coefficient. It is used directly in both the weak
diffusion term and the full SUPG strong residual:

```
div(u c) - div(D(x) grad(c)) - s
```

The cellwise derivative of D is retained. For piecewise finite-element
coefficients, the strong residual is evaluated within each cell; there is
no additional interface-jump stabilization. Weak diffusion remains integrated
by parts. Neither diffusivity nor concentration is clipped.

Before each assembly, finite positive diffusivity is required at the
degree-six cell quadrature points used by assembly and at cell vertices.
This is a sampling check, not a proof of positivity between samples for
arbitrary UFL input. Molecular diffusivity gives the physical closure a
strict positive floor. Diagnostics report sampled extrema and the sampling
rule; the scalar `diffusivity` diagnostic is null for UFL fields.

All numerical inputs must share one local metric mesh and coordinate frame.
The native Core mesh/dataset adapter and projected-coordinate orchestration
remain separate work.

## Reproduce

Use the real Float64 DOLFINx 0.11 environment from the repository root:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion_mixing
python -m pytest tests/test_advection_diffusion_mixing.py -q
```

The checks include:

- An independent linear solution c=1+x with D=0.1+0.1x, u=1 and s=0.9,
  which detects omission of the diffusivity-gradient term.
- A smooth 2D manufactured solution with analytically expanded forcing,
  variable D and mesh refinement.
- Both ABL and mixing-length closures on a flat domain, matching the accepted
  wind's own eddy-viscosity diagnostics and testing snapshot independence.
- Mixing-length transport around the same cube used in the
  [building-obstacle check](advection-diffusion-obstacle.md).
- Rejection of invalid diffusivity, wrong meshes and stale coefficients.

The wind probes use nu=0.5 m²/s, reference speed 1 m/s, roughness 0.05 m,
log-law walls at 0.1 m, reference height 1 m and the existing unchanged
flow acceptance limits. Scalar mixing uses D_m=0.01 m²/s and Sc_t=0.7.
These are controlled low-Reynolds-number coupling settings, not calibrated
atmospheric parameters. Flat source tests use n=8 (0.125 m cells); coarser
n=2 and n=4 probes missed the unchanged 2% scalar flux criterion. Building
tests use n=4 (0.25 m cells).

Saved XDMF mixing fields are explicitly DG0 cell-centre samples for inspection.
The numerical scalar solve uses the original closure expression. Flux
diagnostics distinguish prescribed zero Neumann boundaries from approximate
raw P1 normal gradients, as in the preceding channel and obstacle checks.

## Limits

SUPG does not guarantee positivity. Negative concentrations remain in these
variable-mixing source cases and must not be treated as physical predictions.
Further mesh sensitivity and a suitable positivity-preserving formulation
are needed before relying on near-source or near-wall concentrations.
The budget check alone does not establish solution accuracy or physical
validity. There is no exact flux reconstruction, measured-dispersion
validation, chemistry, deposition or emission-inventory integration.

## Verification on 2026-11-26

All nine coefficient-coupling criteria passed on sahakyan. The independent
linear reference has L2 error 1.99e-16. Manufactured variable-D refinement
rates are 1.9958 and 1.9978. The selected transport tests passed 25 checks;
seven existing Stokes/Navier–Stokes/ABL baseline checks also passed.
The nine new tests passed on each of two MPI ranks. Eighteen tests passed
against an isolated wheel, with assertions that all loaded Sim modules came
from the wheel rather than the source tree.

| Case | BC flux estimate error | All-boundary raw-gradient error | Minimum | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Flat ABL, n=8 | 0.814% | 21.94% | -0.0648 | 4.1074 |
| Flat mixing length, n=8 | 0.527% | 19.20% | -0.1083 | 4.4333 |
| Building mixing length, n=4 | 0.336% | 21.09% | -0.1962 | 1.8666 |

The building undershoot is approximately 10.5% of its peak. These are retained
numerical artifacts and a material limit on using this setup for predictions.
A small imposed-boundary budget error does not resolve that issue. Raw P1
normal gradients remain a poor flux estimate on natural boundaries.

The retained eddy-viscosity volume means agree with the wind's own closure
diagnostics to relative differences below 3e-7. Differences in quadrature
account for the remaining integral discrepancy. The coefficient snapshots
remain unchanged when the returned velocity is perturbed.

The [numerical audit](validation/advection-diffusion-mixing.json) records the
source/runtime identity, sampled coefficient ranges, earlier coarse probes,
test evidence and server archive. The building plume was visually inspected.
The next numerical priority is mesh sensitivity and positivity control for
the variable-mixing plume before using it in a public prediction workflow.

The [positivity experiment](advection-diffusion-positivity.md) compares finer
building meshes and a conservative low-order graph method. It records the
accuracy/positivity tradeoff without changing the maintained SUPG default.
