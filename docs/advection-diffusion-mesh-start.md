# Coarse-to-fine starting-state experiment

Direct transfer of the accepted 16×16 field does not resolve the original
32×32 zero-background case. The fine solver rejects its source-inclusive
predictor at iteration zero. No 64×64 run is performed.

This is one controlled starting-state experiment, with no change to the
physical mesh, source, diffusivity, boundary data, limiter equation,
relaxation 0.45, 1e-10 residual target or 50,000-iteration maximum.

## Transfer contract

The input is the accepted n=16, free-node start 0.75, relaxation 0.45
field from the [initialization study](advection-diffusion-initialization.md).
Its nodal field is read with its actual XY triangle connectivity.
The transfer locates each free target point in a stored coarse triangle
and evaluates the P1 function with barycentric weights.

There is no new Delaunay triangulation, nearest-node substitution,
extrapolation, clipping or blending. The original fine Dirichlet data
are imposed at its boundary nodes. The input file hashes identify the
accepted field used, rather than an approximate recreation of it.

The fine target coordinates and assembled source vector match the
[captured failing case](advection-diffusion-capacity.md) exactly.
The unchanged reference helper constructs the same n=32 mesh and
equation. Initial-state, low-order and source preservation are checked.

## Measured result on sahakyan, 2026-11-26

There are 961 free target nodes. The barycentric weights range from
2.73e-5 to 0.9903, with partition-of-unity error 2.22e-16.
All weights are nonnegative; the interpolation uses the stored triangles.

The transferred field ranges from −1.84e-18 to 0.9883634. The tiny negative
values are inherited from the accepted coarse field and lie within the
existing 1e-12 state tolerance. They are saved unchanged.

The fine solve fails at iteration zero, node 747, near
(0.93716, 0.03204). The source-inclusive numerator is −1.12e-8 and positive
neighbour capacity is zero. Three free neighbours are tiny negative
values of order 1e-23; the fourth neighbour is a zero boundary node.

The transfer is therefore valid within the existing numerical contract,
but it does not supply a predictor-compatible starting state.
The [previous local obstruction](advection-diffusion-capacity.md) still
applies: zeroing those tiny negative values would leave zero capacity
and would not repair the negative source-inclusive numerator.

No fine iterate is accepted. This provides no new error estimate,
conservation validation or refinement rate for the fine solution.
The conditional 64×64 run is stopped at the failed 32×32 gate.

## Verification and reproduce

Independent interpolation tests check an exact affine field including
negative vertex values, preservation of an explicitly chosen diagonal
for a non-affine P1 field, unchanged inputs, and rejection of outside
points. These establish transfer correctness; they do not establish
numerical convergence of the transport solver.

The experiment needs the accepted coarse field and its captured fine
reference inputs. The [audit](validation/advection-diffusion-mesh-start.json)
records all exact input paths and hashes; they are included in the
server evidence archive.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion_mesh_start
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest tests/test_advection_diffusion_mesh_start.py \
  tests/test_advection_diffusion_initialization.py \
  tests/test_advection_diffusion_irregular.py \
  tests/test_advection_diffusion_source_bounds.py \
  tests/test_advection_diffusion_bounded.py -q
```

The first command saves the transferred initial field and failure report
under `output/verification/advection-diffusion-mesh-start` and exits
nonzero. Files named `initial-n32` are starting fields, not accepted
solutions. The public SUPG solver and the research flux equation remain
unchanged. No GitHub writes are part of this experiment.

## Consequence for further work

This direct transfer of the tested coarse field does not remove the finer
source-treatment obstruction. It does not rule out every possible starting
state or global solution strategy. More small changes to starting guesses are not supported
as a demonstrated fix by these results.

The next work should derive a source treatment or a global steady
iteration that can recover from source-incompatible near-zero patches.
It must be tested on the same original problem, with immutable sources,
unchanged acceptance and independent accuracy/refinement checks.
A replacement should first have a clear model and discrete validity
argument; it should not inherit guarantees from a different formulation.

The [source-balanced reference](advection-diffusion-well-balanced.md) removes
the neighbour-concentration denominator and converges on the original n32
case, but the resulting negative concentrations still fail acceptance.
