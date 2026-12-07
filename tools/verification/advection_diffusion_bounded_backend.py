"""Replay a saved computed-wind case through the reusable bounded library API."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dtcc_sim.advection_diffusion import BoundedAdvectionDiffusionSolver, TransportBoundary
from tools.verification.advection_diffusion_mixing import prepare_wind
from tools.verification.advection_diffusion_constrained_building import source_values, rule, samples
from dtcc_sim.advection_diffusion._bounded_kernel import geometry
from tools.verification.advection_diffusion_constrained_wind_local import audit_saved


def replay(output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    baseline = Path("output/verification/advection-diffusion-constrained-refinement/n4")
    if not (baseline/"accepted-wind.npz").exists():
        raise FileNotFoundError("Extract the saved constrained-refinement n4 baseline before replay")
    domain, _, wind, velocity = prepare_wind("mixing_length", 4, True, output)
    with np.load(baseline/"accepted-wind.npz") as old:
        np.testing.assert_array_equal(domain.geometry.x, old["coordinates"])
        np.testing.assert_array_equal(velocity.x.array, old["velocity_coefficients"])
        np.testing.assert_array_equal(velocity.function_space.tabulate_dof_coordinates(), old["velocity_dof_coordinates"])
        np.testing.assert_array_equal(samples(wind.eddy_viscosity, domain, old["quadrature_points"]), old["eddy_at_volume_quadrature"])
    case = output/"library-n4"
    solver = BoundedAdvectionDiffusionSolver(
        mesh=domain, velocity=velocity, diffusivity=.01+wind.eddy_viscosity/.7,
        source=lambda x: source_values(x.T), output_dir=case, boundaries=[
            TransportBoundary("concentration", selector=lambda x: np.isclose(x[0], 0.), value=0.),
            TransportBoundary("outflow", selector=lambda x: np.isclose(x[0], 6.)),
            TransportBoundary("closed", selector=lambda x: ~np.isclose(x[0], 0.) & ~np.isclose(x[0], 6.)),
        ])
    c = solver.simulate()
    points = c.function_space.tabulate_dof_coordinates(); cells = c.function_space.dofmap.list.copy()
    with np.load(baseline/"mixed-state.npz") as old:
        np.testing.assert_array_equal(points, old["points"])
        np.testing.assert_array_equal(cells, old["cells"])
        np.testing.assert_array_equal(solver.face_vertices, old["faces"])
        c_delta = float(abs(c.x.array-old["concentration"]).max())
        q_delta = float(abs(solver.flux_moments.ravel()-old["flux"]).max())
        np.testing.assert_allclose(c.x.array, old["concentration"], atol=1e-10, rtol=0.)
        np.testing.assert_allclose(solver.flux_moments.ravel(), old["flux"], atol=1e-10, rtol=0.)
    g = geometry(points, cells)
    np.savez(case/"mixed-state.npz", points=points, cells=cells, concentration=c.x.array,
        flux=solver.flux_moments.ravel(), faces=g["faces"], face_ids=g["face_ids"],
        flux_ids=g["ids"], signs=g["signs"], basis_coefficients=g["coeff"], source_cells=solver.cell_source_integrals)
    independent = audit_saved(domain, velocity, case)
    result = dict(passed=bool(solver.diagnostics["passed"] and independent["passed"]),
        maximum_concentration_difference=c_delta, maximum_flux_moment_difference=q_delta,
        independent_audit=independent, diagnostics=solver.diagnostics,
        baseline_sha256={name: hashlib.sha256((baseline/name).read_bytes()).hexdigest() for name in ("accepted-wind.npz", "mixed-state.npz")},
        github_pushed=False, runtime="serial real Float64 DOLFINx0.11")
    (output/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="output/verification/bounded-backend")
    args = parser.parse_args()
    if not replay(args.output)["passed"]:
        raise SystemExit("Library replay failed")
