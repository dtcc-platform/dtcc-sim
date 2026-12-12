# Positivity experiments for variable-mixing transport

This study checks the negative concentration artifacts in the
[variable-mixing building case](advection-diffusion-mixing.md).
It compares mesh refinement with SUPG, unstabilized Galerkin and a serial
low-order graph-diffusion experiment. The maintained transport solver and
its SUPG default are unchanged.

## Same-field comparison

Each comparison solves one accepted P2 mixing-length wind, then supplies
exactly that field, eddy-viscosity expression, source and mesh to all three
transport methods. The shared wind preparation retains the same viscosity,
wall treatment, turbulence and acceptance checks as the original case.
Neither wind coefficients nor mesh coordinates may change between methods.
No concentration is clipped, and no physical diffusivity is increased.

The graph experiment assembles the full conservative Galerkin operator
without SUPG, then adds symmetric edge diffusion:

```
d_ij = -max(a_ij, a_ji, 0), i != j
d_ii = -sum(j != i) d_ij
```

The construction follows the low-order AFC operator described in
[Knobloch (2023), Section 4.1](https://doi.org/10.1007/s11075-023-01511-2).
This is the low-order baseline, with no limited antidiffusive correction.
It can spread layers substantially. The script measures the actual reduced
matrix off-diagonal signs, column sums, right-hand-side sign, graph row and
column sums, linear residual and the resulting concentration minimum.
These checks matter for the computed conservative wind; the paper's
continuous divergence-free assumptions are not silently transferred to it.

The graph uses only existing fluid-mesh adjacency, with no edges through
the building void. Dirichlet values are eliminated after graph diffusion
is assembled. Symmetric zero-sum graph diffusion redistributes the scalar
rather than adding a volumetric source.

## Reproduce

Use the real Float64 DOLFINx 0.11 environment and SciPy on one MPI rank:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion_positivity --n 4
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion_positivity --n 6
python -m pytest tests/test_advection_diffusion_positivity.py -q
```

This experiment is explicitly serial and rejects distributed execution.
The existing wind/SUPG coupling retains its MPI support. Tests include a
positive source for which Galerkin oscillates, graph matrix/conservation
checks and an independent smooth variable-diffusion refinement reference.
The parallel rejection test skips in serial; serial numerical graph tests
skip under MPI.

Concentration fields and unclipped mid-height plots are saved for all methods.
The field comparisons distinguish a physical boundary-gradient estimate
from an algebraic reaction budget.

## Budget interpretation

The BC flux estimate uses advective boundary flux, the inlet P1-gradient
diffusive flux and the prescribed zero Neumann flux on other boundaries.
This remains an approximate continuum diagnostic. For the graph scheme,
Dirichlet reaction flux also accounts for artificial edge transfers into
the inlet boundary. The numerical reaction budget must close against the
assembled source; its comparison with the independently integrated Gaussian
also includes quadrature error.

An almost exact algebraic budget is not an exact reconstruction of the
physical diffusive flux and does not establish plume accuracy.

## Decision

Mesh refinement reduces the SUPG undershoot but does not establish positivity.
The graph baseline provides a nonnegative comparison in these tests, while
the smooth manufactured study has first-order convergence (rates 0.990 and
0.994). SUPG retains second-order convergence (1.996 and 1.998). At n=32 the
graph L2 error is 0.02592, compared with 0.0009903 for SUPG.

The graph experiment remains verification tooling rather than a public
solver option. The next candidate is a source-aware high-order limited
correction that recovers accuracy while retaining the low-order bounds.
Source treatment needs particular care:
[Knobloch, Kuzmin and Jha (2024)](https://arxiv.org/abs/2401.03964)
show that inappropriate source balancing can introduce spurious oscillations
even in schemes satisfying positivity and maximum-principle constraints.
The source sign, boundary budgets, independent accuracy reference and MPI
behavior must all be checked before promoting such a method.

## Verification on 2026-11-26

The same-field comparison used 8,832 and 29,808 fluid tetrahedra at n=4 and
n=6, with unchanged wind/transport physics and acceptance limits.

| Resolution | Method | Minimum concentration | Maximum | BC flux estimate error |
| --- | --- | ---: | ---: | ---: |
| 4 | Galerkin | -0.3451 | 1.9092 | 0.233% |
| 4 | SUPG | -0.1962 | 1.8666 | 0.336% |
| 4 | Low-order graph | 0 | 1.6481 | 0.236% |
| 6 | Galerkin | -0.1292 | 1.9211 | 0.133% |
| 6 | SUPG | -0.08626 | 1.9112 | 0.142% |
| 6 | Low-order graph | 0 | 1.7207 | 0.109% |

The SUPG pointwise undershoot falls from 10.5% to 4.5% of its peak.
Its integrated negative part falls from 0.00595 to 0.00142 mass units.
An independent n=6 wind/transport run reproduced the comparison's SUPG extrema.

Graph minima are zero with no clipping. Its peak is 11.7% and 10.0% below
SUPG on the corresponding meshes. The true building peak is unknown; these
differences alone do not establish which building solution is more accurate.
The independent manufactured reference establishes the graph method's
lower accuracy order.

All six graph-matrix, positivity and reaction-budget criteria pass on both
meshes. Artificial graph row/column sums vanish to round-off, and numerical
reaction budget discrepancies from the independently integrated unit source
are 8.17e-10 and 1.09e-11. Solid-wall advection is zero for all methods.
These numerical budgets include boundary reaction flux and must not be
substituted for a physical flux reconstruction.

The selected serial suite passed 20 tests and skipped the one distributed-only
scope test. On each of two MPI ranks, 10 tests passed and the two serial graph
numerical tests skipped. The graph experiment is not distributed. The
maintained solver files have no changes in this study.

The finer graph plume was visually inspected. The
[numerical audit](validation/advection-diffusion-positivity.json) records both
comparison meshes, refinement and accuracy results, source hashes, test
evidence and server archive.

The [higher-order correction experiment](advection-diffusion-limited.md)
tests a source-inclusive positivity limiter with independent accuracy and
stationary residual checks. It remains serial verification tooling.
