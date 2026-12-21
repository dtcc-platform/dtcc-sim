# Matched-budget plume placement experiment

This compares two layouts refined from the same accepted 35,951-cell
fixed-wind transport mesh. The
[source-focused layout](dispersion-frozen-refinement.md) has 168,635 cells;
the plume-focused layout has 169,218, a 0.35% budget difference.

## Selection and controls

The exact squared concentration increment between the preceding and
source-focused fine solutions is aggregated onto the preceding mesh.
Cells are ranked by that aggregate contribution. The number of marked cells
is adjusted until the conforming mesh is within 0.5% of the comparison cell
budget. No mandatory 40 m source sphere is marked.

The final selection marks 15,253 preceding cells and covers 99.87% of that
observed squared increment. This is a retrospective placement experiment:
it uses an already computed fine solution. It is not a certified error
estimator, a zero-cost indicator, or a claim of automatic adaptivity.

Original full P2 wind and Poisson-potential closure fields, source function
and original normalization, geometry, boundary policies and numerical
parameters stay fixed. The same production acceptance gates apply.
Cell budgets are similar; solve times and unknown counts are measured
rather than assumed equal. The source-neighbourhood cell share falls from
77.5% to 44.1% in the plume-focused mesh.

## Exact comparison

The union of both sets of refinement markings creates a 226,411-cell
comparison mesh. Independent containment and per-parent volume checks
certify that every comparison cell lies within one cell of each layout.
A union is used only after these checks; nesting is not assumed.

Both CG1 concentrations and full affine BDM1 fluxes are traced onto those
common cells. Squared differences are integrated analytically, and an
independent four-point degree-two cubature checks the norms. The
source-focused field supplies the normalization for the placement difference.
No PDE solve is required on the comparison mesh.

Each layout is also compared with the same preceding frozen-wind field
using its own certified nested mesh. A smaller increment alone does not
establish better accuracy: neither layout is a known exact reference.

## Reproduction

Run in the serial real Float64 DOLFINx 0.11 environment from the repository
root with OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1:

    python -m tools.verification.dispersion_plume_refinement prepare
    python -m tools.verification.dispersion_plume_refinement solve
    python -m tools.verification.dispersion_plume_refinement compare

The preceding separation and frozen-refinement evidence, source file and
native package are required under output/verification. Preparation hashes
the indicator reference and other inputs; the solve rejects changed inputs.
Both solves must be accepted before comparison. Results are stored in
output/verification/dispersion-plume-refinement.

Focused verification:

    python -m pytest tests/test_dispersion_plume_refinement.py \
        tests/test_dispersion_frozen_refinement.py \
        tests/test_dispersion_wind_state.py \
        tests/test_advection_diffusion_constrained_wind_local.py \
        tests/test_advection_diffusion_constrained_wake.py

## Results

| Layout | Cells | Concentration change from preceding mesh | Transport time |
| --- | ---: | ---: | ---: |
| Source-focused | 168,635 | 18.45% | 1287 s |
| Plume-focused | 169,218 | 21.36% | 1188 s |

Those increments use the same fixed coarse-field L2 reference norm.
The layouts differ by 4.29% in
concentration and 2.78% in flux,
normalized by the source-focused fields on the certified common mesh.
Inside the common 40 m source-centroid region the concentration difference is
1.17%; outside it,
5.85%.

All numerical acceptance checks and 30 focused tests passed. The accepted
plume-focused solve has source total 1e-06 kg/s, budget
defect 4.24e-22, and concentration minimum
0 kg/m³. Peak process memory is
8.46 GiB. The plume/source transport-time ratio is
0.923.

See the [validation record](validation/dispersion-plume-refinement.json)
for controls, exact comparison checks, parameters and evidence paths.

The plume-focused global increment is 21.36%, compared with the preceding
20.88% increment, so the decreasing-increment screen fails (ratio 1.023).
The source-focused layout's second increment was 18.45%. These are changes
from the preceding mesh, not true-error estimates; the larger update does
not establish that the plume-focused result is less accurate.

The layouts agree to 4.29% globally and 1.17% near the source; 96.44% of
their squared concentration difference lies outside the source region.
The plume-focused transport time is about 7.7% lower in this single run.
This establishes modest placement sensitivity at the matched budget, without
an accuracy winner. The retrospective indicator's reference-run cost is
not included in that transport-time ratio.

The [solved common-mesh reference](dispersion-common-reference.md) now provides
a stronger resolution comparison for both layouts. It remains a numerical
reference with its own unresolved error; the placement-stage results above
remain unchanged.

## Scope

This isolates placement sensitivity at a similar nominal cell budget with
fixed wind and source. It does not determine either layout's true error,
establish city mesh convergence, validate the original tessellated geometry,
calibrate the test emissions, or establish observed concentration accuracy.
