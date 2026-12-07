"""Compare the dataset workflow with the saved computed-wind building reference."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from dolfinx import mesh as dmesh
from dtcc_core import datasets
from dtcc_core.model import VolumeMesh
from dtcc_core.datasets import load_model_package
import dtcc_sim
from tools.verification.advection_diffusion_obstacle import obstacle_mesh
from tools.verification.advection_diffusion_constrained_building import source_values


def verify(output, reuse_completed=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    baseline = Path("output/verification/advection-diffusion-constrained-refinement/n4/mixed-state.npz")
    if not baseline.exists():
        raise FileNotFoundError("Extract the n4 constrained-refinement building reference before this comparison")
    origin = np.array([319845., 6397785., 12.])
    if reuse_completed:
        result = load_model_package(output/"dataset/dispersion.dtccpkg")
    else:
        domain, tags = obstacle_mesh(4)
        native = VolumeMesh(
            vertices=domain.geometry.x.copy()+origin,
            cells=np.asarray(domain.geometry.dofmaps[0]).copy(),
            boundary_faces=dmesh.entities_to_geometry(domain, 2, tags.indices).copy(),
            boundary_markers=tags.values.copy(),
        )
        native.transform.srs = "EPSG:3006"
        path = output/"input.dtcc"
        native.save(path)
        peak = float(source_values(np.array([[1.1, 1., .5]]))[0])
        result = datasets.urban_air_quality_simulation(
            bounds=[origin[0], origin[1], origin[0]+6., origin[1]+2.],
            mesh_path=path, output_dir=output/"dataset",
            source_center=tuple(origin+[1.1, 1., .5]), source_sigma=.3,
            source_strength=peak, parameters={"diffusivity": .01},
            wind_parameters=dict(
                nu=.5, turbulence_model="mixing_length", inlet_profile="log_law",
                wall_model="log_law", wall_function_height=.1, z0=.05,
                wind_speed=1., u_ref_height=1., side_top_boundary="slip",
                grad_div_gamma=1., backflow_beta=2.,
                petsc_options={"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"},
            ),
        )
    fields = {f.name: f for f in result.fields}
    with np.load(baseline) as old:
        distance, node_ids = cKDTree(old["points"]).query(result.vertices-origin)
        assert distance.max() <= 1e-12 and len(np.unique(node_ids)) == len(node_ids)
        old_cell_ids = {tuple(sorted(cell)): i for i, cell in enumerate(old["cells"])}
        cell_ids = np.array([old_cell_ids[tuple(sorted(cell))] for cell in node_ids[result.cells]])
        old_flux = np.einsum("tvai,ti->tva", old["basis_coefficients"], old["flux"][old["flux_ids"]]).mean(axis=1)
        concentration_difference = float(abs(fields["concentration"].values.ravel()-old["concentration"][node_ids]).max())
        flux_difference = float(abs(fields["scalar_flux"].values.reshape(-1, 3)-old_flux[cell_ids]).max())
    moved = output/"moved.dtccpkg"
    moved.write_bytes((output/"dataset/dispersion.dtccpkg").read_bytes())
    restored = load_model_package(moved)
    for actual in restored.fields:
        expected = fields[actual.name]
        np.testing.assert_array_equal(actual.values.ravel(), expected.values.ravel())
        assert (actual.unit, actual.association, actual.dim) == (expected.unit, expected.association, expected.dim)
    completed = next(step for step in restored.dataset_context.provenance.processing_steps
                     if isinstance(step, dict) and step.get("backend") == "bounded_cg1_bdm1")
    assert completed["coupling"]["projection"] == "none"
    assert completed["workflow"]["wind"]["stop_reason"] == "converged"
    assert completed["provenance"]["reference"] == "https://arxiv.org/abs/1506.06099v2"
    report = dict(
        passed=bool(completed["passed"] and concentration_difference < 1e-8 and flux_difference < 1e-8),
        scenario="n4 building tunnel with translated EPSG:3006 native mesh and original Gaussian source",
        cells=len(result.cells), maximum_coordinate_matching_distance=float(distance.max()),
        maximum_concentration_difference=concentration_difference,
        maximum_cell_mean_flux_difference=flux_difference,
        tolerance=1e-8, reference_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),
        package_fields_exact=True, package_provenance=completed,
    )
    (output/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({k: v for k, v in report.items() if k != "package_provenance"}), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="output/verification/dispersion-dataset")
    parser.add_argument("--reuse-completed", action="store_true", help="Audit an existing completed package without rerunning the PDEs")
    args = parser.parse_args()
    if not verify(args.output, args.reuse_completed)["passed"]:
        raise SystemExit("Dataset/reference comparison failed")
