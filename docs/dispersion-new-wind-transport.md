# Transport refinement with the new city wind frozen

The [common-mesh wind study](dispersion-wind-refinement.md) found shrinking
wind-level concentration changes, with an 8.12% latest global increment.
This check refines transport alone for that latest accepted wind and closure.

## Fixed experiment

The accepted wind lives on 169,218 tetrahedra. The new scalar mesh is the
existing 226,411-cell common refinement. Physical containment, per-parent
volume tiling and boundary areas are certified directly from the vertices.
No new wind, geometry, cell-selection policy or emission scenario is created.

The saved full P2 velocity and CG2 Poisson wall potential are restricted to
the larger mesh. The closure expression is retained; a vertex preview is not
used as numerical input. Value, gradient and diffusivity transfer checks use
the existing 1e-10 + 1e-10*scale certificate tolerance. Both original and
restricted coefficient arrays and input hashes must remain unchanged.

Scalar parameters, boundaries, source function and source normalization
remain fixed. The same labelled 1 mg/s point source is normalized on the
original Core package. The same residual-corrected MUMPS implementation and
all original QP, balance, bound and boundary acceptance checks are retained.
One new scalar solve is planned; no extra mesh is selected from its outcome.

## Comparing fields

Concentration and full affine BDM1 flux from the 169,218-cell solution are
evaluated on physically certified parent cells of the larger mesh. No raw
face-index correspondence or averaging across element boundaries is assumed.
Affine-square mass formulas integrate differences exactly; independent
degree-two tetrahedral cubature audits the norms.

The report gives three normalizations:

- Change divided by the accepted new-wind 169,218-cell field norm.
- Change divided by the new 226,411-cell field norm.
- Change divided by the fixed original-wind field norm used in the wind study.

The last allows a direct global comparison with the previous wind increment.
The previous wind increment is recomputed on these same larger-mesh cells
and must reproduce its global 8.12% value to 1e-9 relative agreement.

The source region consists of 226,411-mesh cells whose centroids are within
40 m of the same source. Both wind and transport effects use that same mask
and normalizer. This region differs slightly from the earlier 169,218-cell
centroid mask, so regional percentages are recomputed rather than assumed
identical.

Working screens report whether the observed transport increment is smaller
than the latest wind increment for concentration and flux, globally and near
the source. Failed screens remain in the result. They are separate from
numerical acceptance and do not define an accuracy tolerance.

## Reproduction

Use serial real Float64 DOLFINx 0.11 from the repository root, with
OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1:

    python -m tools.verification.dispersion_new_wind_transport

Required evidence is the completed dispersion-wind-refinement-corrected
study, the saved common geometry in dispersion-plume-refinement and the
original city package/source. The old common-mesh scalar solution uses a
different wind and is not reused as the new numerical reference.
New output is stored in output/verification/dispersion-new-wind-transport.

Focused checks:

    python -m pytest tests/test_dispersion_new_wind_transport.py \
        tests/test_dispersion_common_reference.py \
        tests/test_dispersion_frozen_refinement.py \
        tests/test_dispersion_wind_state.py \
        tests/test_advection_diffusion_constrained_wind_local.py \
        tests/test_advection_diffusion_constrained_wake.py

This is one transport-refinement increment with fixed wind. It cannot
establish true error, asymptotic convergence, resolution of the other wind
levels, calibrated emissions or agreement with observed pollution.

## Results

| Quantity | Relative to 169,218-cell field | Relative to 226,411-cell field | Transport change on fixed wind-study scale | Last wind change on same scale | Transport/wind ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| concentration | 0.064% | 0.064% | 0.067% | 8.123% | 0.008 |
| flux | 0.074% | 0.074% | 0.078% | 7.608% | 0.010 |
| source region concentration | 0.093% | 0.093% | 0.094% | 6.265% | 0.015 |
| source region flux | 0.133% | 0.133% | 0.142% | 7.037% | 0.020 |

All numerical acceptance, transfer and independent norm checks passed,
as did 32 focused tests. All four working screens passed: transport changes
are smaller than the last wind increment for concentration and flux,
globally and in the same source region.

The global wind increment replays with 1.71e-16 relative disagreement on the larger mesh.
The transport solve took 1725 s; the full study took 1950 s with 13.27 GiB peak process memory.
The [validation record](validation/dispersion-new-wind-transport.json)
contains numerical controls, source/checkpoint identities, certificates and measurements.

On the fixed wind-study scale, the global concentration change is 0.0669%,
compared with 8.1231% for the last wind increment: about 0.82% of that
wind-induced change. Near the source the corresponding changes are 0.0937%
and 6.2651%. Flux changes are also smaller. This supports prioritizing wind
resolution over another scalar-only refinement for this scenario.

This is close agreement between two transport meshes, not a true-error
estimate or proof of spatial convergence. The larger mesh is a fixed local
common refinement; it does not resolve every possible feature or validate
emission assumptions, the closure model or observed pollution. The other
wind levels have not been re-solved on this larger scalar mesh.

If extending the numerical trend, use this accepted larger-mesh scalar field
as the frozen-wind control for a further consistent wind/closure solve on
the same geometry. Keep source, scalar parameters and the comparison mesh
fixed. No further wind or transport job was launched in this study.

The [final common-mesh wind check](dispersion-final-wind.md) completes the
planned experimental handoff sequence with a consistent 226,411-cell wind.
