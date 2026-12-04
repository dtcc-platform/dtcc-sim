# Johanneberg dispersion checks

The completed study uses the common 250 m × 250 m Johanneberg domain centred at
(319970, 6397910), EPSG:3006, with real terrain, LOD2 buildings and an 80 m domain
height. It uses explicitly labelled test emissions. No measured street emission
rates or observed concentration data were supplied.

## Executed cases

| Point-source case | Tetrahedra | Total wall time |
| --- | ---: | ---: |
| 25 m target size | 18,537 | 278 s |
| 12.5 m target size | 44,834 | 589 s |

These are individual serial runs on sahakyan, including source normalization,
wind, transport and exports. They are not general performance estimates.
Both used the identical 1 mg/s test point release and a 20 m kernel width.
Native coordinates/CRS, prescribed emitted mass, bounds, local/global balance,
solver residuals and independently reintegrated open moments passed.

The first strict-outflow city attempt correctly rejected incoming flow on the
nominal outlet. The accepted cases explicitly selected outlet_policy="open";
they did not suppress negative wind or relax the wind acceptance criteria.
The coarse case had incoming flow on 11 outlet facets. Its higher-rule open
moment audit relative error was about 4.4e-6.

The full accepted quadratic wind and its frozen mixing expression drive
transport. Exported vertex wind fields remain previews.

## Accuracy and source sensitivity

On a shared physical grid, 23,575 points were inside both fluid meshes.
The concentration sample-L2 change was **16.8%** between the meshes. Both the wind
and scalar were recomputed. This is a sensitivity result, not evidence of mesh
convergence or observed-data accuracy. Further refinement is needed before
trusting quantitative city concentrations. The subsequent
[third refinement check](dispersion-city-refinement.md) adds an 8.333 m,
120,166-cell case. Its latest field difference remains about 14.4%, so
quantitative mesh convergence remains unresolved.

A separate road case uses a real 59.6 m OpenStreetMap segment of Lindströmsgatan
with an assumed constant rate of 1e-6 kg/(m s) and an assumed release height of
2 m above the higher tested terrain surface. It represents a partial road
segment, not a complete traffic inventory.

With the same accepted wind and conserved emitted mass, reducing the road
kernel width from 15 m to 10 m changed concentration L2 by **26.7%** and cell-mean
flux L2 by **20.3%**. Source width is a material modelling assumption. Multiplying
the emission rate by 1000 reproduced the correspondingly scaled concentration
within relative L2 about **7e-10**, checking linear response without clipping.
The road run and two sensitivity solves took about 562 s in total.

The independent incoming open-boundary exponential solution approaches second
order on regular 4/8/12 refinements (rates 1.88 and 1.95, finest relative L2 error
about 0.25%). The stretched-mesh probe improved only at about first order.
Neither reference result establishes accuracy on irregular city meshes.

## Reproduction

The [test inputs](../examples/emissions/README.md) retain geometry attribution,
rates, widths and status. Run a selected source through the public dataset API:

    python -m tools.verification.dispersion_city_study \
        --emissions examples/emissions/johanneberg_point_scenario.json \
        --h 25 --output output/dispersion-point-h25

Use --h 12.5 for the finer case or select johanneberg_road_scenario.json.
Generation uses the shared city cache and requires Core's volume-meshing extra
(dtcc-tetgen-wrapper), alongside the real DOLFINx 0.11/MUMPS environment and
dtcc-sim's advection-diffusion extra. --mesh-path can reuse a saved native mesh.
Updated live geometry can invalidate release positions; failures remain explicit.

Compare two completed packages with:

    python -m tools.verification.dispersion_city_analysis \
        --coarse output/dispersion-point-h25/dispersion.dtccpkg \
        --fine output/dispersion-point-h12p5/dispersion.dtccpkg

The [validation record](validation/dispersion-city.json) identifies numerical
checks, exact input/source hashes, runtime, source assumptions and limitations.
The server evidence archive also retains rejected probes and executed source
snapshots. Package presentation text was clarified to describe the explicit
open policy and normalized inventory inputs; native arrays and numerical
processing records were verified unchanged.

This remains an experimental steady passive-scalar workflow with assumed
emissions, serial direct algebra and unresolved city mesh/source sensitivity.
It has no measured-pollution, chemistry or regulatory validation.
