# Final wind check on a fixed transport mesh

This closes the planned numerical check for the experimental dispersion
handoff. It adds one consistent wind/closure solution on the existing
226,411-cell common mesh. The source, physical geometry, parameters and
acceptance limits remain fixed.

## Controlled comparison

Three wind levels drive transport on the identical 226,411-cell mesh:

- Wind on 35,951 cells: solve transport again on the common mesh.
- Wind on 169,218 cells: reuse the accepted frozen-wind transport check.
- Wind on 226,411 cells: solve new wind/closure and transport.

The intermediate transport solve and new wind solve can run independently.
The last transport solve waits for the accepted new checkpoint. Full P2
velocities and CG2 Poisson wall potentials are retained; vertex previews
are not numerical inputs. Geometry/tag reconstruction, field restriction,
coefficient snapshots, source normalization and input hashes are checked.
Every numerical acceptance threshold remains unchanged.

Concentration and full affine flux increments are integrated exactly and
audited with independent degree-two cubature. Both increments use the
original-wind 169,218-cell scalar/flux norm, represented exactly on the
larger mesh. Physical cell containment and bijective saved-field mapping
validate the reused parent links. A common 40 m source-centroid region
is used for every field in this comparison.

The previous increment is recomputed using the new intermediate-wind
transport solution. It is not assumed to equal the earlier 8.12% value,
which used a different transport mesh. Working contraction screens remain
separate from numerical acceptance and are reported even if false.

## Reproduction

Use serial real Float64 DOLFINx 0.11 with OMP_NUM_THREADS=1 and
OPENBLAS_NUM_THREADS=1, from the repository root:

    python -m tools.verification.dispersion_final_wind prepare
    python -m tools.verification.dispersion_final_wind wind
    python -m tools.verification.dispersion_final_wind middle
    python -m tools.verification.dispersion_final_wind fine
    python -m tools.verification.dispersion_final_wind compare

The wind and middle phases may run concurrently after prepare. Retained
evidence from dispersion-new-wind-transport, dispersion-wind-refinement-corrected,
dispersion-separation and the original city package/source is required.
Output goes to output/verification/dispersion-final-wind.

This final adaptive wind step is a diagnostic for one scenario. It does not
establish a uniform-h order, a true-error bound, measured pollution accuracy,
or scalar resolution for every new wind feature. Further scientific work
is documented separately from experimental integration readiness.

## Results

| Quantity | 35,951-to-169,218 wind increment | 169,218-to-226,411 wind increment | Second/first ratio | Contracting |
| --- | ---: | ---: | ---: | --- |
| concentration | 8.126% | 0.221% | 0.027 | yes |
| flux | 7.611% | 0.268% | 0.035 | yes |
| source region concentration | 6.268% | 0.238% | 0.038 | yes |
| source region flux | 7.042% | 0.316% | 0.045 | yes |

Both increments use the same fixed field norm on the common 226,411
transport mesh. They are changes, not true errors. Numerical acceptance,
independent norm audits and 35 focused tests passed. Working screens remain
separate from those checks.

Wind phase elapsed 1971 s; intermediate and new-wind
transport solves took 1732 s and
1727 s.
The [validation record](validation/dispersion-final-wind.json) contains
all controls, hashes, diagnostics and measurements.

The latest global concentration increment is 0.221%, compared with 8.126%
for the preceding step on the same transport mesh and reference norm.
The near-source increments are 0.238% and 6.268%. All four concentration/flux
working screens contract. This supports the experimental handoff without
establishing a general error bound or convergence order: the refinement
budgets differ, and both steps use a locally refined geometry sequence.
No further mesh run is required for this planned handoff.
