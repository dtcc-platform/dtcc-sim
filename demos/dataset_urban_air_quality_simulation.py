"""Offline computed wind and an assumed pollutant release around one box."""

from pathlib import Path
from dtcc_core import datasets
import dtcc_sim
from dtcc_sim.navierstokes.domains import bluff_body_mesh
from dtcc_sim.advection_diffusion import concentration_slice

output_dir = "output/dataset_urban_air_quality_simulation"
mesh = bluff_body_mesh().repair_boundary_corners()
mesh_path = Path(output_dir)/"input.dtcc"
mesh.save(mesh_path)

result = datasets.urban_air_quality_simulation(
    bounds=[0., 0., 6., 2.], mesh_path=mesh_path, output_dir=output_dir,
    source_center=(1., 1., .5), source_sigma=.5, source_strength=1.e-6,
    concentration_unit="kg/m^3", outlet_policy="open",
    parameters={"diffusivity": .01},
    wind_parameters={
        "nu": .5, "wind_speed": 1., "wind_dir_deg": 270.,
        "turbulence_model": "mixing_length", "inlet_profile": "log_law",
        "wall_model": "log_law", "wall_function_height": .1, "z0": .05,
        "u_ref_height": 1., "side_top_boundary": "slip",
        "grad_div_gamma": 1., "backflow_beta": 2.,
        "petsc_options": {"ksp_type": "preonly", "pc_type": "lu",
                          "pc_factor_mat_solver_type": "mumps"},
    },
)
result.info()
section = concentration_slice(result, height=.5)
section.save(Path(output_dir)/"concentration_slice.vtu")
section.plot(field="concentration", projection="xy", coordinate_unit="m",
             scale_bar=True, theme="light",
             title="Steady concentration at z = 0.5 m; wind +x; gap: building")
