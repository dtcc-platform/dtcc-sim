# Experimental dispersion integration handoff

For current usage and representative regressions, start with the
[air-quality workflow](air-quality-simulation.md). The artifact counts below
refer to the captured historical handoff and overlap with other test selections.

The integration combines accepted stationary Navier–Stokes wind with
conservative bounded passive-scalar transport. The public dataset is
urban_air_quality_simulation; the opt-in equation API is
BoundedAdvectionDiffusionSolver. Native Core meshes, fields, CRS and package
provenance are preserved. The SUPG API retains its separate behavior.

## Review focus

The maintained implementation is in dtcc_sim/advection_diffusion. The
shared flow change exposes the accepted closure for same-mesh coupling.
Top-level exports, dataset registration and QA declare the experimental
product. SciPy remains an optional numerical dependency. The wheel contains
runtime packages; research drivers and historical experiments are source
and evidence material, not imported by the solver.

Start with these guides:

- [Public bounded solver](bounded-advection-diffusion.md)
- [Computed-wind dataset and units](urban-dispersion.md)
- [Point/road mass-rate inputs](dispersion-emissions.md)
- [Final fixed-mesh wind check](dispersion-final-wind.md)
- [Frozen-new-wind transport check](dispersion-new-wind-transport.md)

The Gaussian API takes peak volumetric rates. Point/road inventories take
declared SI emission rates normalized in fluid. Example inventories are
labelled assumptions and are included in the source distribution. They are
not observed traffic or industrial inventories.

## Numerical basis

The solver uses a weighted primitive Type-2 CG1/BDM1 adaptation of its
[reference formulation](https://arxiv.org/abs/1506.06099v2). It does not claim
the stabilized section-4.3 method. Cell balances and explicit concentration
bounds are constraints; solution values are not clipped. MUMPS LU residual
corrections improve algebraic accuracy without changing equations or
acceptance thresholds. Numerical code/input hashes accompany diagnostics.

Known-solution checks support scalar accuracy and refinement efficiency.
City studies separate transport, wind and mixing sensitivity. The latest
frozen-wind transport check changed concentration by 0.0669% on the matched
wind-study scale, against an earlier 8.123% wind increment. The final common-transport-mesh wind check reduces the next global
increment to 0.221%, with a 0.238% near-source increment. These are solution
changes, not true city errors.

## Supported workflow

Use serial real Float64 DOLFINx 0.11 and PETSc MUMPS, with the
advection-diffusion extra. Follow the repository's real environment recipe.
The integration is aligned with develop's Core pin
530fc78c3344b17f061f7441e63e9bec20b5e6cf and its dependency lock.

The full numerical city studies retain their original environment and
checkpoint identities; API and distribution checks separately verify the
current Core baseline. A changed package pin is not relabelled as a rerun
of an earlier city study.

The installed preliminary wheel passed 89 isolated API/numerical checks
against the current Core pin; import paths were verified to exclude the
source checkout. A fresh focused run passed 157 checks. The maintained real
runtime selection recorded 547 passed and 14 skipped, excluding Helmholtz
and the historical prototypes listed in the validation record. These counts
overlap and must not be added together.

The dependency lock and distribution-content checks passed. The source
package includes the documented emission examples. The
[handoff validation record](validation/dispersion-experimental-handoff.json)
records scope and runtime identities. Final artifact identities, runtime
equivalence to the tested wheel and installation checks are recorded in the
external handoff's validation-summary.json and SHA256SUMS.


Validation rejects invalid scenarios and input/output aliases before a run
can overwrite its inputs, including symbolic/hard-link aliases. Runtime
preflight happens before completion-output cleanup. Subsequent build failures
remove stale completion artifacts while preserving unrelated files.

## Remaining scientific scope

The release is experimental steady scenario output. It does not include
chemistry, deposition, buoyant plume rise, measured weather coupling,
observed-pollution calibration or a regulatory accuracy claim. Wind-model,
geometry and emission assumptions remain material. Conservation and bounds
alone do not establish physical validity. Small changes between two locally
refined meshes are not an error bound or proof of general mesh convergence.

MPI/scalable constrained solves and general high-order bound-preserving
transport remain separate work. The direct serial solver has no city-scale
speedup claim. Full P2 checkpoints are research evidence; native wind
vertex fields are previews.

## Handoff artifacts

Release artifacts are supplied separately from the source tree: source
distribution, installable wheel, standalone Git bundle, full change patch
against the recorded develop tip, runtime-focused review diff, test logs,
environment identities and SHA-256 manifests. The external handoff README
provides installation, source recovery and checksum verification commands.
Use the complete source/bundle for integration; the runtime-focused diff is
a review aid rather than a standalone patch.

The scientific evidence archive retains the final wind study, its exact
saved inputs, accepted/rejected run logs and source snapshots. Earlier
study archives remain separately identified by path and hash. Check the
external artifact manifest for archive completion and integrity rather
than inferring it from a planned path in an older validation record.

The original server-only handoff predates the public pull request. Use the
[current workflow](air-quality-simulation.md) and its validation records for
maintained usage and review status. The historical artifact identities above
remain evidence for their captured source versions.
