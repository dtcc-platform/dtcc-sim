# Distorted meshes and sharper source profiles

This study tests the existing serial [source-aware graph correction](advection-diffusion-source-bounds.md)
without changing its equations, settings or acceptance tolerances.
The twelve positive-background runs pass the planned checks. An additional
zero-background signed-source challenge fails before nonlinear iteration:
the low-order initial solution has negative concentrations. The full study
therefore records failure and exits nonzero. This is not a general
positivity validation or a change to the maintained SUPG solver.

## Meshes and references

The domain is the unit square with alternating triangle diagonals.
Only interior vertices are displaced, independently in each direction by
at most 0.18/n, using NumPy seed 1729+n. Boundaries stay fixed.
Each cell is checked against its original signed area to reject inversions.
These are distorted triangular meshes, not city meshes or independently
generated unstructured meshes.

The grids n=16,32,64 contain 512, 2048 and 8192 triangles. Their smallest
quality measure, 4√3 area divided by the sum of squared edge lengths, is
0.545, 0.505 and 0.436 respectively; no cell is inverted.

The exact reference is c=b+f(x)f(y), where f(t)=sin(πt)^p.
The wind is (1,0.4) and D=k(0.03+0.04x+0.02y).
The source is expanded independently from the PDE:

```text
s = (1-0.04k) f'(x) f(y) + (0.4-0.02k) f(x) f'(y)
    - D [f''(x) f(y) + f(x) f''(y)]
f'(t) = pπ sin(πt)^(p-1) cos(πt)
f''(t) = pπ² [(p-1) sin(πt)^(p-2) cos(πt)² - sin(πt)^p]
```

For p=1, the second derivative is evaluated directly as −π²sin(πt).
All boundaries prescribe the exact value b.
Both sources are signed manufactured functions, not observed emission data.

- Smooth: p=1, k=1, b=1; exact source integral 0.48.
- Sharp: p=4, k=0.1, b=1; narrower peak and ten times less diffusion,
  with exact source integral zero.
- Additional challenge: the same sharp source with b=0; its exact solution
  lies in [0,1], so those bounds are justified.

For the first two references, only [0,2] is imposed on the prototype.
The exact solution lies in [1,2], but preservation of the stronger lower
bound one is not claimed. Both relaxation settings, 0.45 and 0.225, use
the unchanged 1e-10 relative residual target, 50,000-iteration limit,
guarded Anderson acceleration and source augmentation.

## Positive-background results on sahakyan, 2026-11-26

| Profile | n | L2 error, ω=0.45 | h-based rate | Iterations, ω=0.45 / 0.225 |
| --- | ---: | ---: | ---: | ---: |
| Smooth | 16 | 0.00315997 | — | 118 / 108 |
| Smooth | 32 | 0.000797428 | 2.077 | 492 / 831 |
| Smooth | 64 | 0.000196967 | 2.042 | 1402 / 2165 |
| Sharp | 16 | 0.00518199 | — | 163 / 243 |
| Sharp | 32 | 0.00107464 | 2.373 | 180 / 271 |
| Sharp | 64 | 0.000253633 | 2.108 | 301 / 690 |

Rates use measured maximum edge lengths, rather than assuming exactly
a factor of two in h after jitter. Errors decrease at roughly second order.
The largest field L2 difference between the relaxation settings is 1.76e-10.

All twelve fields meet the prescribed [0,2] bounds within 1e-12 and the
actual nonlinear residual criterion. The smoother case activates extra
source stabilization on eight edges on the two finer meshes.
The sharper positive-background case does not activate that extra
stabilization on its converged states.

The sharper case still has a dip below its exact minimum of one:
minima are approximately 0.994735, 0.999173 and 0.999859.
It remains positive, and this error shrinks with refinement, but the
method does not preserve the exact local range in these tests.

Numerical source/reaction budgets close within 2.41e-9 when normalized by
the integral of |s|. Pairwise correction flux sums are below 1e-12.
Source integration and raw boundary-gradient flux errors are saved
separately. Normalizing by the net source would be misleading for the
sharp reference, whose net source is zero. The finest-mesh source
quadrature discrepancies are below 2.0e-14 in this normalization.
Algebraic conservation does not establish pointwise physical accuracy.

## Zero-background failure and next step

Removing the background leaves the signed source unchanged because the
constant wind is divergence free. The exact nonnegative solution is known,
but the graph-diffusion initial solution is negative on each tested mesh.
The low-order minima are −0.078785, −0.042345 and −0.019848 on
the three grids. The limiter explicitly rejects that initial state. No field or source is
clipped, and the failure is not hidden by choosing a smaller iteration step.

The next numerical task is to investigate an admissible initialization
and source-compatible correction for this zero-background signed-source
case. It must retain the specified source and bounds, converge to the
same residual tolerance, and pass accuracy/refinement checks. Passing
positive-background cases alone is insufficient for promotion.

## Reproduce and evidence

In the real Float64 DOLFINx 0.11 environment:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion_irregular
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest tests/test_advection_diffusion_irregular.py \
  tests/test_advection_diffusion_source_bounds.py \
  tests/test_advection_diffusion_bounded.py -q
```

The study writes XDMF/HDF5 fields, plots, measurements and all failed
challenge records under `output/verification/advection-diffusion-irregular`.
The study exits nonzero for the zero-background challenge. The regression
suite passed all 15 selected tests. It checks both successful behavior and
explicit rejection of the known failure. A passing rejection regression does not make the challenge pass.

See the [audit](validation/advection-diffusion-irregular.json) for exact
identities, code/artifact hashes, runtime and server archive.
MPI, physical city geometry and observed concentration validation remain
outside this verification. There is no public solver or dataset API change.

The [initialization study](advection-diffusion-initialization.md) tests explicit
admissible starts without changing the source or correction equation.
It distinguishes initial-state rejection from subsequent nonlinear convergence.
