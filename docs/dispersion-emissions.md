# Point and road emissions

urban_air_quality_simulation accepts an inline emissions object as an alternative to the
three Gaussian source settings. Supply a JSON FeatureCollection in the mesh's
projected metric CRS (or coordinate_crs: null for local metres), with explicit three-dimensional release coordinates.
This interface accepts supplied rates; it does not infer emissions from a road
name or geometry.

    from dtcc_sim.advection_diffusion import load_emissions

    result = datasets.urban_air_quality_simulation(
        bounds=bounds, mesh_path="city.dtcc", output_dir="output/dispersion",
        emissions=load_emissions("sources.json"), concentration_unit="kg/m^3",
        outlet_policy="open",
    )

For Engine jobs, put the FeatureCollection itself in emissions; no worker file
path is needed. load_emissions is a local Python convenience. emissions_path is
not a dataset parameter. File-based EmissionInventory inputs remain supported by
the direct solver API. Inline provenance hashes canonical finite JSON; direct
file inventories hash the original file bytes.

The inventory requires coordinate_crs, pollutant, metadata and features:

    {
      "type": "FeatureCollection",
      "coordinate_crs": "EPSG:3006",
      "pollutant": "passive_test_tracer",
      "metadata": {
        "reference": "Constructed test release; rate is an assumption",
        "license": "CC0 test input",
        "period": "Steady illustrative scenario",
        "status": "scenario"
      },
      "features": [
        {
          "type": "Feature",
          "id": "release-1",
          "geometry": {"type": "Point", "coordinates": [319890, 6397910, 50]},
          "properties": {"rate": 0.001, "unit": "kg/s", "sigma_m": 20}
        },
        {
          "type": "Feature",
          "id": "road-1",
          "geometry": {
            "type": "LineString",
            "coordinates": [[319890, 6397910, 50], [319910, 6397910, 50]]
          },
          "properties": {"rate": 0.000001, "unit": "kg/(m s)", "sigma_m": 10}
        }
      ]
    }

Replace the illustrative coordinates with actual release positions inside the
fluid mesh. The vertical coordinate is the input elevation, not height above
ground. Point centres, road vertices and segment midpoints must lie in fluid.
Standard longitude/latitude geometries must first be projected and given release
elevations. The importer rejects geographic or non-metric CRSs, missing heights,
mixed pollutants, invalid rates and units, duplicate IDs and missing attribution.

status is scenario for assumed rates, or inventory for attributable emission
data. Inventory status requires a source URL. Both modes require reference,
license and period metadata. Annual totals must be converted to a declared
steady kg/s rate by the input provider, retaining the period and averaging
assumptions. Road counts alone are insufficient without emission factors and
fleet/traffic assumptions.

## Mass-preserving regularization

A point starts from the three-dimensional Gaussian kernel

    rate / (pi^(3/2) sigma^3) * exp(-|x-centre|^2 / sigma^2)

A road is the analytic integral of the same kernel along each 3D segment,
weighted by its kg/(m s) rate. Its nominal total is rate times segment length.
No road is converted to a single point.

Terrain and buildings truncate these kernels. For inventory inputs, each
point or complete road feature is explicitly normalized over the fluid mesh to preserve
its declared emitted mass. All segments of one LineString share one factor,
so adding collinear vertices does not change the normalized source density.
The report retains the unnormalized fluid fractions,
normalization factors and input-mesh hashes. An independent higher quadrature
rule must verify each normalization to relative error below 1e-8. The transport
source quadrature audit remains active; unresolved inputs raise. Nonfinite
normalization factors or audit results are rejected before changing the source.
Overflowing input numbers, road lengths and declared totals are invalid.

full_space_emission_kg_s records the nominal total of the original unbounded
kernels, also the declared target for fluid normalization. fluid_emission_kg_s
records what was actually integrated for transport. Concentration uses kg/m^3,
and the source density uses kg/(m^3 s). Legacy peak-strength Gaussian inputs
retain their original unnormalized interpretation.

This regularization distributes an emission over nearby fluid. sigma_m is an
explicit numerical/source-width assumption requiring sensitivity checks. It
does not model a hot stack plume, deposition or chemical reactions.

## Open boundaries

The default outlet_policy="open" selects

    q.n = max(u.n, 0) * c + min(u.n, 0) * background_concentration

in three P1 face moments. Select outlet_policy="outflow" explicitly to reject
incoming velocity at the nominal outlet. Outgoing air carries the interior concentration;
incoming air carries the supplied background. This also handles changing flow
direction within a facet. Strong inlet data and closed solid/slip faces retain
their definitions.

The open boundary uses parameters.open_quadrature_degree (default 12, minimum 6).
An independent rule of degree at least 20 audits its moments. Acceptance requires
relative moment error at most 1e-3 or absolute summed error at most 1e-12.
Increase the open-boundary quadrature degree when this audit fails. Neither
concentration clipping nor removal of negative wind samples implements this
boundary condition.

The constant-background sign-changing-flow regression and an independent
exponential incoming-flow solution verify the condition. Regular refinements
4/8/12 give concentration L2 rates about 1.88/1.95. The finest relative error is
about 0.25%. A stretched-mesh probe converged only at about first order; this
result is retained as an accuracy limitation.

## Data sources and interpretation

SMHI distinguishes industrial point sources and traffic line sources in its
[model-input guidance](https://www.smhi.se/referenslaboratorium/las-mer/luftkvalitetsmodeller/indata-till-luftkvalitetsmodeller).
The public [national inventory](https://www.smhi.se/data/luftkvalitet/nationella-emissionsdatabasen)
is distributed on a 1 km grid. That does not establish street-specific rates in
a 250 m city domain. Göteborg publishes
[traffic-volume information](https://goteborg.se/wps/portal?uri=gbglnk%3A2024513151615613);
converting it to emissions requires additional defensible inputs.

The Johanneberg verification uses real terrain/buildings and clearly labelled
test emission rates, as requested. It is a numerical scenario, not an observed
pollution reconstruction or an emission inventory. Point/road metadata and the
original input hash travel in the completed Core Package.
