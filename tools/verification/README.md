# Solver verification

Run from the repository root. The flow checks below and the shallow-water study
use the real-number FEniCSx environment.

`abl_homogeneity.py` checks horizontal homogeneity of the atmospheric
boundary layer: an equilibrium log-law inflow should cross a flat, empty
domain unchanged. It compares closures and wall treatments on the same mesh.

```bash
OMP_NUM_THREADS=1 python tools/verification/abl_homogeneity.py \
    --size 10 --output .agent/work/abl/homogeneity-h10.json
```

`wall_leakage.py` measures flow through weakly enforced curved terrain for
several cell sizes and Nitsche penalties, and optionally a city mesh:

```bash
OMP_NUM_THREADS=1 python tools/verification/wall_leakage.py --sizes 20 10 5 \
    --penalties 100 1000 --output .agent/work/abl/leakage.json
```

`curved_wall_mms.py` solves a manufactured flow over a curved wall with
facet, vertex-averaged or exact normals in the Nitsche terms, refining either
the solution on fixed polyhedral geometry or the geometry with it:

```bash
OMP_NUM_THREADS=1 python tools/verification/curved_wall_mms.py --levels 4 8 16 \
    --amplitude .05 --normals facet vertex exact --output .agent/work/abl/curved.json
```

Results and interpretation are in the
[atmospheric boundary-layer guide](../../docs/atmospheric-boundary-layer.md).

[Shallow-water wave verification](shallow_water/README.md) checks an independent
reflecting-basin reference with mesh, time and amplitude refinement.

[Steady advection–diffusion verification](../../docs/advection-diffusion.md)
checks residual-based SUPG with analytical boundary layers, manufactured
mesh refinement, zero wind, source/flux budgets and a synthetic plume.

Computed-wind handoff, independent channel-flow/scalar refinement and
positive-source budgets are checked with:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m tools.verification.advection_diffusion_wind \
    --output output/verification/advection-diffusion-wind
```

This uses the full P2 Navier–Stokes velocity directly, with explicit constant
eddy diffusivity and a small turbulent-Schmidt-number sensitivity study.

[Building-obstacle transport verification](../../docs/advection-diffusion-obstacle.md)
checks a conforming cube obstruction, wind deflection, solid-wall leakage,
outlet backflow and mesh sensitivity of the emission budget:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m tools.verification.advection_diffusion_obstacle
```

[Variable turbulent mixing](../../docs/advection-diffusion-mixing.md) checks the
accepted ABL/mixing-length coefficient handoff, variable-diffusion references,
mesh refinement and the building case:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m tools.verification.advection_diffusion_mixing
```

[Positivity experiments](../../docs/advection-diffusion-positivity.md) compare
SUPG and Galerkin with an explicitly serial low-order graph-diffusion baseline:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m tools.verification.advection_diffusion_positivity --n 4
```

The graph method is a conservative research comparison, not a public solver
option or a claim of high-order positive transport.

[Higher-order positivity correction](../../docs/advection-diffusion-limited.md)
tests a serial, source-inclusive flux limiter against smooth/affine references
and the variable-mixing building case:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m tools.verification.advection_diffusion_limited --n 4
```

It enforces positivity only, not a full local maximum principle, and does
not change the maintained SUPG solver.

[Sharp-front and inlet-flux stress tests](../../docs/advection-diffusion-stress.md)
include an independent exact integrated flux reference, graded inlet meshes
and upper-bound counterexamples:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m tools.verification.advection_diffusion_stress
```

The uncapped positivity-only prototype fails physical acceptance; the command records the
results and exits nonzero. Its upper-bound regression is a strict expected
failure, not evidence of a validated bounded method.

[Prescribed-bound and convergence verification](../../docs/advection-diffusion-bounded.md)
checks explicit upper bounds, guarded Anderson acceleration, source-balance
references and retained capped-source failures:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m tools.verification.advection_diffusion_bounded
```

With the original predictor, scoped front tests pass; general source-cap validation fails and is
reported with a nonzero exit. The maintained solver is unchanged.

[Source-aware graph stabilization](../../docs/advection-diffusion-source-bounds.md)
checks the optional source-compatible predictor, capped-source refinement
through 64×64, relaxation independence, conservation and unchanged controls:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m tools.verification.advection_diffusion_source_bounds
```

The controlled capped-source cases pass with this option. The original
predictor retains its failure checks. This remains serial research tooling;
the maintained solver is unchanged.

[Distorted meshes and sharper sources](../../docs/advection-diffusion-irregular.md)
test alternating triangles with bounded interior jitter, a narrower peak
and reduced diffusion, plus a zero-background signed-source challenge:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m tools.verification.advection_diffusion_irregular
```

The twelve positive-background runs pass their scoped checks. The added
zero-background challenge rejects a negative low-order initial state;
the study records the failure and exits nonzero. The exact lower range
is also not fully preserved in the sharper positive-background cases.

[Explicit initialization verification](../../docs/advection-diffusion-initialization.md)
checks independent bounded starts for the zero-background signed-source
case without changing its source or stationary correction equation:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m tools.verification.advection_diffusion_initialization
```

Two n16 starts converge to matching fields at relaxation 0.45; both n32
runs still fail with unavailable lower-bound neighbour capacity. The
study records those failures and exits nonzero. A separate coarse
relaxation control also fails at 50,000 iterations.

[Signed-source capacity diagnosis](../../docs/advection-diffusion-capacity.md)
reproduces the finer failure with structured state details:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m tools.verification.advection_diffusion_capacity
```

The command saves the failure and exits nonzero. Diagnostic capture passing
is distinct from numerical acceptance; the finer case remains unresolved.

[Coarse-to-fine starting states](../../docs/advection-diffusion-mesh-start.md)
use the accepted n16 P1 field and stored triangle connectivity:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m tools.verification.advection_diffusion_mesh_start
```

The transferred initial field is admissible within the existing tolerance,
but the n32 source predictor fails at iteration zero. No n64 run is made.
Accepted-coarse and captured-fine input files are required; their hashes
and the server archive are recorded in the linked audit.

[Source-balanced steady reference](../../docs/advection-diffusion-well-balanced.md)
checks affine equilibria, finite zero-state residuals, signed-source
refinement, nonnegative emissions and the original case:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m tools.verification.advection_diffusion_well_balanced
```

The original new residual converges, but its concentration minimum is negative.
The command records the successful reference checks and failed original
physical acceptance, then exits nonzero. No existing solver is replaced.
