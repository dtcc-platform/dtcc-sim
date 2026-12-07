"""Controlled building-obstacle checks for computed-wind scalar transport."""

import argparse
import hashlib
import json
from pathlib import Path

from dolfinx import fem, mesh
from mpi4py import MPI
import numpy as np
import ufl

from dtcc_sim import NavierStokesParameters, NavierStokesSolver
from dtcc_sim.advection_diffusion import (
    AdvectionDiffusionParameters, AdvectionDiffusionSolver,
)


def integral(domain, expression):
    return float(domain.comm.allreduce(
        fem.assemble_scalar(fem.form(expression)), op=MPI.SUM))


def obstacle_mesh(n):
    """Conforming fluid mesh around a 1 m cube in a 6 × 2 × 2 m tunnel."""
    if n < 2 or n % 2:
        raise ValueError("Use an even resolution n >= 2 to align building faces")
    parent = mesh.create_box(MPI.COMM_WORLD, [[0., 0., 0.], [6., 2., 2.]],
                             [6*n, 2*n, 2*n])
    cells = np.arange(parent.topology.index_map(3).size_local, dtype=np.int32)
    mid = mesh.compute_midpoints(parent, 3, cells)
    solid = ((mid[:, 0] > 2) & (mid[:, 0] < 3)
             & (mid[:, 1] > .5) & (mid[:, 1] < 1.5) & (mid[:, 2] < 1))
    domain, _, _, _ = mesh.create_submesh(parent, 3, cells[~solid])
    domain.topology.create_entities(2)
    domain.topology.create_connectivity(2, 3)
    faces = mesh.exterior_facet_indices(domain.topology)
    mid = mesh.compute_midpoints(domain, 2, faces)
    # One building: wall marker 0, roof marker 1, canonical negative bbox tags.
    values = np.zeros(len(faces), dtype=np.int32)
    values[np.isclose(mid[:, 2], 1.)] = 1
    for axis, coordinate, marker in [(0, 0, -3), (0, 6, -4),
                                      (1, 0, -5), (1, 2, -6),
                                      (2, 0, -1), (2, 2, -2)]:
        values[np.isclose(mid[:, axis], coordinate)] = marker
    order = np.argsort(faces)
    return domain, mesh.meshtags(domain, 2, faces[order], values[order])


def run_case(n, output=None):
    domain, tags = obstacle_mesh(n)
    original_mesh = domain.geometry.x.copy()
    case_dir = Path(output)/f"n{n}" if output else None
    params = NavierStokesParameters(
        nu=.5, nu_t=.03, wind_speed=1., side_top_boundary="slip",
        petsc_options={"ksp_type": "preonly", "pc_type": "lu",
                       "pc_factor_mat_solver_type": "mumps"})

    def inlet(x):
        return np.array([x[2]*(4-x[2])/4, np.zeros(x.shape[1]),
                         np.zeros(x.shape[1])])

    wind = NavierStokesSolver(mesh=domain, markers=tags, params=params,
                             inlet_expression=inlet,
                             output_dir=case_dir/"wind" if case_dir else None)
    velocity, _ = wind.simulate()
    original_wind = velocity.x.array.copy()
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 10})
    flux_tags = mesh.meshtags(domain, 2, tags.indices, tags.values+100)
    ds = ufl.Measure("ds", domain=domain, subdomain_data=flux_tags,
                     metadata={"quadrature_degree": 10})
    normal = ufl.FacetNormal(domain)
    x = ufl.SpatialCoordinate(domain)
    shape = ufl.exp(-((x[0]-1.1)**2+(x[1]-1.)**2+(x[2]-.5)**2)/.3**2)
    source = shape/integral(domain, shape*dx)
    diffusivity = .01+params.nu_t/.7
    transport = AdvectionDiffusionSolver(
        mesh=domain, velocity=velocity, source=source,
        dirichlet=[(lambda points: np.isclose(points[0], 0.), 0.)],
        params=AdvectionDiffusionParameters(diffusivity=diffusivity),
        output_dir=case_dir/"transport" if case_dir else None)
    concentration = transport.simulate()
    assert transport.velocity is velocity
    np.testing.assert_array_equal(velocity.x.array, original_wind)
    np.testing.assert_array_equal(domain.geometry.x, original_mesh)
    advective = concentration*ufl.dot(velocity, normal)
    raw_diffusive = -diffusivity*ufl.dot(ufl.grad(concentration), normal)
    emitted = integral(domain, source*dx)
    bc_flux = integral(domain, advective*ds+raw_diffusive*ds(97))
    raw_flux = integral(domain, (advective+raw_diffusive)*ds)
    wall_tags = (100, 101, 99)
    solid_flux = sum(integral(domain, abs(advective)*ds(t)) for t in wall_tags)
    flow_in = integral(domain, -ufl.dot(velocity, normal)*ds(97))
    backflow = integral(domain, ufl.max_value(-ufl.dot(velocity, normal), 0.)*ds(96))
    transverse = np.sqrt(integral(domain, (velocity[1]**2+velocity[2]**2)*dx))
    volume = integral(domain, fem.Constant(domain, 1.)*dx)
    building_area = sum(integral(domain, fem.Constant(domain, 1.)*ds(t)) for t in (100, 101))
    report = dict(
        n=n, fluid_volume=volume, building_surface_area=building_area,
        cells=domain.topology.index_map(3).size_global,
        velocity_degree=velocity.function_space.ufl_element().degree,
        wind_stop_reason=wind.diagnostics["stop_reason"],
        wind_convergence=wind.diagnostics["convergence"],
        transverse_wind_l2=transverse, emission_rate=emitted,
        boundary_condition_flux_estimate=bc_flux,
        relative_flux_defect=abs(bc_flux-emitted)/emitted,
        raw_all_boundary_gradient_flux=raw_flux,
        raw_all_boundary_relative_defect=abs(raw_flux-emitted)/emitted,
        solid_advective_leakage=solid_flux,
        building_raw_gradient_diffusive_flux=sum(integral(domain, raw_diffusive*ds(t)) for t in (100, 101)),
        inflow_volume_flux=flow_in, outlet_backflow_fraction=backflow/flow_in,
        molecular_viscosity=params.nu, eddy_viscosity=params.nu_t,
        molecular_diffusivity=.01, turbulent_schmidt=.7,
        transport=transport.diagnostics,
    )
    if case_dir:
        if domain.comm.size == 1:
            plot_slices(concentration, velocity, case_dir/"midheight.png")
        if domain.comm.rank == 0:
            (case_dir/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


def plot_slices(concentration, velocity, path):
    """Nodal mid-height slices with the physical building hole explicitly masked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.patches import Rectangle

    V = concentration.function_space
    speed = fem.Function(V)
    speed.interpolate(fem.Expression(ufl.sqrt(ufl.dot(velocity, velocity)),
                                     V.element.interpolation_points))
    points = V.tabulate_dof_coordinates()
    selected = np.isclose(points[:, 2], .5)
    xy = points[selected, :2]
    triangulation = mtri.Triangulation(xy[:, 0], xy[:, 1])
    mid = xy[triangulation.triangles].mean(axis=1)
    triangulation.set_mask((mid[:, 0] > 2) & (mid[:, 0] < 3)
                           & (mid[:, 1] > .5) & (mid[:, 1] < 1.5))
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    for ax, values, label in zip(axes,
            (speed.x.array[selected], concentration.x.array[selected]),
            ("Wind speed [m/s]", "Concentration [mass units/m³]")):
        artist = ax.tricontourf(triangulation, values, levels=24, cmap="viridis", extend="both")
        ax.add_patch(Rectangle((2, .5), 1, 1, facecolor="lightgray", edgecolor="black"))
        ax.set(aspect="equal", xlabel="x [m]", ylabel="y [m]")
        fig.colorbar(artist, ax=ax, label=label)
    axes[0].set_title("Computed wind and steady emissions around a cube · z=0.5 m")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def study(output, resolutions=(4, 6)):
    if len(resolutions) < 2 or any(b <= a for a, b in zip(resolutions, resolutions[1:])):
        raise ValueError("Use at least two increasing mesh resolutions")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cases = [run_case(n, output) for n in resolutions]
    checks = dict(
        conforming_geometry=all(np.isclose(c["fluid_volume"], 23., rtol=1e-10, atol=1e-12) and np.isclose(c["building_surface_area"], 5., rtol=1e-10, atol=1e-12) for c in cases),
        full_quadratic_wind=all(c["velocity_degree"] == 2 for c in cases),
        wind_accepted=all(c["wind_stop_reason"] == "converged" for c in cases),
        wind_deflects=all(c["transverse_wind_l2"] > .01 for c in cases),
        source_normalized=all(abs(c["emission_rate"]-1.) < 1e-10 for c in cases),
        no_solid_advection=all(c["solid_advective_leakage"] < 1e-9 for c in cases),
        no_outlet_backflow=all(c["outlet_backflow_fraction"] < 1e-8 for c in cases),
        flux_refinement=all(b["relative_flux_defect"] < a["relative_flux_defect"] for a,b in zip(cases,cases[1:])),
        finest_flux=cases[-1]["relative_flux_defect"] < .02,
    )
    report = dict(cases=cases, checks=checks, passed=all(checks.values()),
                  mpi_ranks=MPI.COMM_WORLD.size,
                  verification_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if MPI.COMM_WORLD.rank == 0:
        (output/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise RuntimeError("Building-obstacle checks failed; inspect summary.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="output/verification/advection-diffusion-obstacle")
    parser.add_argument("--resolutions", nargs="+", type=int, default=[4, 6])
    args = parser.parse_args()
    study(args.output, args.resolutions)
