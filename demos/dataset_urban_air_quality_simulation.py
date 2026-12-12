"""Steady wind and passive pollutant dispersion over Chalmers Johanneberg."""

from dtcc_core import datasets
import dtcc_sim
from dtcc_sim.advection_diffusion import concentration_slice, load_emissions

center_x = 319970.0
center_y = 6397910.0
L = 250.0
bounds = (center_x - L / 2, center_y - L / 2, center_x + L / 2, center_y + L / 2)
output_dir = "output/dataset_urban_air_quality_simulation"
emissions = load_emissions("examples/emissions/johanneberg_point_scenario.json")
height = emissions["features"][0]["geometry"]["coordinates"][2]

result = datasets.urban_air_quality_simulation(
    bounds=bounds, mesh_crs="EPSG:3006", emissions=emissions,
    concentration_unit="kg/m^3", output_dir=output_dir,
    parameters={"diffusivity": 0.01},
    wind_parameters={
        "mesh_domain_height": 80.0, "mesh_max_mesh_size": 12.5,
        "mesh_lod": "lod2", "mesh_cache_dir": "output/city-mesh-cache",
        "mesh_min_building_detail": 0.5, "wind_speed": 5.0, "wind_dir_deg": 270.0,
        "turbulence_model": "mixing_length", "inlet_profile": "log_law",
        "wall_model": "log_law", "side_top_boundary": "slip",
        "grad_div_gamma": 1.0, "backflow_beta": 2.0,
    },
)
result.info()
section = concentration_slice(result, height=height)
section.save(f"{output_dir}/concentration_slice.vtu")
section.plot(field="concentration", projection="xy", coordinate_unit="m",
             scale_bar=True, theme="light",
             title=f"Johanneberg test tracer at z = {height:.2f} m")
