# Fixed-mesh wind and mixing attribution

The [controlled city study](dispersion-city-separation.md) separated transport
refinement from the combined effect of recomputing wind and mixing. This
four-case extension separates the velocity and diffusivity factors on the
same 35,951-cell mesh, original city geometry and labelled 1 mg/s point source.

## Four cases

| Case | Advecting velocity | Scalar diffusivity | Execution |
| --- | --- | --- | --- |
| 00 | Original full P2 wind | Original closure field | Saved accepted endpoint |
| 10 | Refined full P2 wind | Original closure field | New transport solve |
| 01 | Original full P2 wind | Refined closure field | New transport solve |
| 11 | Refined full P2 wind | Refined closure field | Saved accepted endpoint |

No new wind, geometry or emission scenario is generated. The mixing factor
is the complete scalar diffusivity field; its molecular contribution stays
fixed. The cross cases are diagnostic interventions: their advecting velocity
and the velocity used to construct diffusivity differ. They are not two new
self-consistent atmospheric solutions or alternate calibrated models.

Saved checkpoints retain full P2 velocities, CG2 Poisson wall potentials,
closure parameters and value/gradient certificates. The original fields are
restricted to the refined mesh with physical parent-containment and volume
checks and the existing 1e-10 + 1e-10*scale transfer tolerance. Input origin,
boundary areas, source normalization and transport parameters stay fixed.
Saved affine concentration and full flux traces are mapped physically and
bijectively to the loaded mesh, without reusing face indices.

Both new solves must pass all existing numerical checks and preserve
integrated source strength, coordinates, input hashes and coefficient arrays.

## Measuring effects

For either concentration or total flux:

    V = c10 - c00
    M = c01 - c00
    I = c11 - c10 - c01 + c00
    T = c11 - c00 = V + M + I

V and M measure changing one factor while the other remains original.
I measures interaction. The other order gives velocity change c11-c01
and mixing change c11-c10. The symmetric field attribution averages the
two possible orders:

    symmetric velocity = ((c10-c00) + (c11-c01))/2
    symmetric mixing   = ((c01-c00) + (c11-c10))/2

These two fields sum to T. Their norms need not add, and none of these
percentages is an independent share of a true error.

Affine-square tetrahedral mass formulas integrate each norm exactly.
Independent four-point degree-two cubature audits every norm. Field and
squared-norm decomposition identities are also checked. Concentration percentages use
the same c00 L2 norm on this refined transport mesh; flux percentages use
the corresponding original-flux norm. This differs from the
original attribution study, which normalized by the coarse transport field.
The same 40 m cell-centroid source region is used in all four cases.

## Reproduction

Use serial real Float64 DOLFINx 0.11 from the repository root, with
OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1:

    python -m tools.verification.dispersion_wind_mixing

The completed dispersion-separation checkpoint/state evidence and original
dispersion-city package and point-scenario input are required. New output is
stored under output/verification/dispersion-wind-mixing.

Focused checks:

    python -m pytest tests/test_dispersion_factor_effects.py \
        tests/test_dispersion_wind_state.py \
        tests/test_advection_diffusion_constrained_wind_local.py \
        tests/test_advection_diffusion_constrained_wake.py

This is sensitivity attribution for one controlled refinement. It does not
prove that either saved wind is accurate, that the city is mesh-converged,
that a different turbulence model is better, or that test emissions match
observed pollution.

## Results

| Change | Concentration | Source-region concentration | Flux |
| --- | ---: | ---: | ---: |
| Velocity change, original mixing | 9.26% | 10.97% | 8.20% |
| Mixing change, original velocity | 3.74% | 3.07% | 4.29% |
| Interaction | 1.42% | 1.69% | 0.78% |
| Both factors changed | 10.68% | 11.65% | 10.48% |
| Velocity change, refined mixing | 9.14% | 10.72% | 8.27% |
| Mixing change, refined velocity | 3.19% | 2.39% | 4.09% |
| Velocity, averaged over both orders | 9.17% | 10.81% | 8.23% |
| Mixing, averaged over both orders | 3.40% | 2.62% | 4.17% |

Each column uses its own fixed c00 norm. Percentages across rows do not add.
Both new cases passed all numerical checks; 26 focused tests passed.
The velocity-only and mixing-only solves each took about 214 s. The full
completed run took 486 s with 2.11 GiB peak process memory.
Maximum independent norm-audit disagreement was 2.03e-16; field and squared-norm decomposition identities passed.
The [validation record](validation/dispersion-wind-mixing.json) retains
all four cases, numerical checks, coefficient/input hashes and state identities.

Velocity resolution has the larger concentration effect in both factor
orders here: 9.14–9.26%, compared with 3.19–3.74% for diffusivity. Near
the source the corresponding changes are 10.72–10.97% and 2.39–3.07%.
The symmetric field attribution gives 9.17% for velocity and 3.40% for
mixing globally, with a 10.68% combined change. These norms do not add.

This motivates another controlled wind-resolution level before changing
closure models. It does not identify which wind is closer to the true
solution or remove the previously observed transport-resolution sensitivity.
The same geometry, source and sufficiently resolved scalar comparison must
be retained when checking the next wind level.

The [common-transport-mesh wind refinement](dispersion-wind-refinement.md)
adds a third consistent wind level and retains the linear-accuracy recovery.
