"""Verify same-mesh P2 Navier–Stokes wind driving P1 SUPG transport."""

import argparse
import hashlib
import json
from pathlib import Path

import dolfinx
from dolfinx import fem, mesh
from mpi4py import MPI
import numpy as np
from petsc4py import PETSc
import ufl

from dtcc_sim import NavierStokesParameters, NavierStokesSolver
from dtcc_sim.advection_diffusion import (
    AdvectionDiffusionParameters, AdvectionDiffusionSolver,
)


def integral(domain, expression):
    return float(domain.comm.allreduce(
        fem.assemble_scalar(fem.form(expression)), op=MPI.SUM))


def channel(n):
    """Two-metre channel, no-slip z walls, slip y walls and open outlet."""
    domain = mesh.create_box(MPI.COMM_WORLD, [[0., 0., 0.], [2., 1., 1.]],
                             [2*n, n, n])
    domain.topology.create_entities(2)
    domain.topology.create_connectivity(2, 3)
    faces = mesh.exterior_facet_indices(domain.topology)
    mid = mesh.compute_midpoints(domain, 2, faces)
    values = np.full(len(faces), -1, dtype=np.int32)
    for axis, coordinate, marker in [(0, 0, -3), (0, 2, -4),
                                      (1, 0, -5), (1, 1, -6)]:
        values[np.isclose(mid[:, axis], coordinate)] = marker
    order = np.argsort(faces)
    tags = mesh.meshtags(domain, 2, faces[order], values[order])
    params = NavierStokesParameters(
        nu=.1, nu_t=.03, wind_speed=1., side_top_boundary="slip",
        petsc_options={"ksp_type": "preonly", "pc_type": "lu",
                       "pc_factor_mat_solver_type": "mumps"})

    def inlet(x):
        return np.array([4*x[2]*(1-x[2]), np.zeros(x.shape[1]),
                         np.zeros(x.shape[1])])

    original = domain.geometry.x.copy()
    flow = NavierStokesSolver(mesh=domain, markers=tags, params=params,
                             inlet_expression=inlet)
    velocity, pressure = flow.simulate()
    np.testing.assert_array_equal(domain.geometry.x, original)
    x = ufl.SpatialCoordinate(domain)
    exact = ufl.as_vector((4*x[2]*(1-x[2]), 0., 0.))
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 10})
    report = dict(
        n=n, velocity_degree=velocity.function_space.ufl_element().degree,
        velocity_l2_error=np.sqrt(integral(domain, ufl.inner(velocity-exact, velocity-exact)*dx)),
        pressure_l2_error=np.sqrt(integral(domain, (pressure-8*params.nu_eff*(2-x[0]))**2*dx)),
        wind_stop_reason=flow.diagnostics["stop_reason"],
        wind_convergence=flow.diagnostics["convergence"],
    )
    return domain, tags, velocity, params, report


def manufactured(n):
    domain, _, velocity, params, report = channel(n)
    x = ufl.SpatialCoordinate(domain)
    exact_velocity = ufl.as_vector((4*x[2]*(1-x[2]), 0., 0.))
    exact = 1+ufl.sin(np.pi*x[0]/2)*ufl.sin(np.pi*x[1])*ufl.sin(np.pi*x[2])
    diffusivity = .01+params.nu_t/.7
    # The source uses analytical wind, independently of the computed field.
    source = ufl.div(exact_velocity*exact)-diffusivity*ufl.div(ufl.grad(exact))
    original_wind = velocity.x.array.copy()
    original_mesh = domain.geometry.x.copy()
    solver = AdvectionDiffusionSolver(
        mesh=domain, velocity=velocity, source=source,
        dirichlet=[(lambda points: np.ones(points.shape[1], dtype=bool), exact)],
        params=AdvectionDiffusionParameters(diffusivity=diffusivity))
    solution = solver.simulate()
    assert solver.velocity is velocity
    np.testing.assert_array_equal(velocity.x.array, original_wind)
    np.testing.assert_array_equal(domain.geometry.x, original_mesh)
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 10})
    report.update(l2_error=np.sqrt(integral(domain, (solution-exact)**2*dx)),
                  diffusivity=diffusivity, transport=solver.diagnostics)
    return report


def emission(n, schmidt_numbers=(.5, .7, 1.), output=None):
    """A smooth positive source of one mass unit/s in one computed wind."""
    domain, tags, velocity, params, report = channel(n)
    x = ufl.SpatialCoordinate(domain)
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 10})
    flux_tags = mesh.meshtags(domain, 2, tags.indices, -tags.values)
    ds = ufl.Measure("ds", domain=domain, subdomain_data=flux_tags,
                     metadata={"quadrature_degree": 10})
    normal = ufl.FacetNormal(domain)
    shape = ufl.exp(-((x[0]-.6)**2+(x[1]-.5)**2+(x[2]-.5)**2)/.2**2)
    source = shape/integral(domain, shape*dx)
    original = velocity.x.array.copy()
    results = []
    for schmidt in schmidt_numbers:
        if not np.isfinite(schmidt) or schmidt <= 0:
            raise ValueError("Schmidt numbers must be finite and positive")
        diffusivity = .01+params.nu_t/schmidt
        name = f"plume-n{n}-sc{schmidt:g}"
        solver = AdvectionDiffusionSolver(
            mesh=domain, velocity=velocity, source=source,
            dirichlet=[(lambda points: np.isclose(points[0], 0.), 0.)],
            params=AdvectionDiffusionParameters(diffusivity=diffusivity),
            output_dir=Path(output)/name if output else None)
        c = solver.simulate()
        np.testing.assert_array_equal(velocity.x.array, original)
        advective = integral(domain, c*ufl.dot(velocity, normal)*ds)
        inlet_diffusive = integral(domain, -diffusivity*ufl.dot(ufl.grad(c), normal)*ds(3))
        raw_flux = integral(domain, ufl.dot(velocity*c-diffusivity*ufl.grad(c), normal)*ds)
        emitted = integral(domain, source*dx)
        leakage = sum(integral(domain, abs(c*ufl.dot(velocity, normal))*ds(marker))
                      for marker in (1, 5, 6))
        results.append(dict(
            schmidt=schmidt, molecular_diffusivity=.01, eddy_viscosity=params.nu_t,
            emission_rate=emitted,
            advective_outward_flux=advective,
            inlet_raw_gradient_diffusive_flux=inlet_diffusive,
            prescribed_other_diffusive_flux=0.,
            boundary_condition_flux_estimate=advective+inlet_diffusive,
            relative_flux_defect=abs(advective+inlet_diffusive-emitted)/emitted,
            raw_all_boundary_gradient_flux=raw_flux,
            raw_all_boundary_relative_defect=abs(raw_flux-emitted)/emitted,
            solid_advective_leakage=leakage, **solver.diagnostics))
        if output and domain.comm.size == 1:
            plot_slice(c, Path(output)/f"{name}.png", schmidt)
    return dict(**report, emissions=results)


def plot_slice(concentration, path, schmidt):
    """Plot the actual P1 nodal values on the channel mid-height plane."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    points = concentration.function_space.tabulate_dof_coordinates()
    selected = np.isclose(points[:, 2], .5)
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    artist = ax.tricontourf(points[selected, 0], points[selected, 1],
                           concentration.x.array[selected], levels=24, cmap="viridis")
    ax.set(aspect="equal", xlabel="x [m]", ylabel="y [m]",
           title=f"Steady source in computed channel wind · z=0.5 m · Scₜ={schmidt:g}")
    fig.colorbar(artist, ax=ax, label="Concentration [mass units/m³]")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def study(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    refinement = [manufactured(n) for n in (4, 6, 8)]
    rates = [float(np.log(a["l2_error"]/b["l2_error"])/np.log(b["n"]/a["n"]))
             for a, b in zip(refinement, refinement[1:])]
    plumes = [emission(n, (.7,), output) for n in (4, 8, 12)]
    sensitivity = emission(12, (.5, 1.), output)
    wind_reports = refinement+plumes+[sensitivity]
    plume_reports = [p["emissions"][0] for p in plumes]
    all_emissions = plume_reports+sensitivity["emissions"]
    checks = dict(
        exact_wind=all(r["velocity_l2_error"] < 1e-7 and r["pressure_l2_error"] < 1e-7 for r in wind_reports),
        full_quadratic_wind=all(r["velocity_degree"] == 2 for r in wind_reports),
        wind_accepted=all(r["wind_stop_reason"] == "converged" for r in wind_reports),
        scalar_refinement=all(rate > 1.5 for rate in rates),
        source_normalization=all(abs(r["emission_rate"]-1.) < 1e-10 for r in all_emissions),
        flux_refinement=all(a["relative_flux_defect"] > b["relative_flux_defect"] for a, b in zip(plume_reports, plume_reports[1:])),
        finest_flux=plume_reports[-1]["relative_flux_defect"] < .01,
        finest_positive=plume_reports[-1]["concentration_min"] > -1e-10,
        walls_impermeable=all(r["solid_advective_leakage"] < 1e-9 for r in all_emissions),
    )
    root = Path(__file__).resolve().parents[2]
    files = [Path(__file__), root/"dtcc_sim/advection_diffusion/solver.py",
             root/"dtcc_sim/_flow/solver.py"]
    result = dict(checks=checks, passed=all(checks.values()), refinement=refinement,
                  l2_rates=rates, plumes=plumes, sensitivity=sensitivity,
                  runtime=dict(dolfinx=dolfinx.__version__, petsc=PETSc.Sys.getVersion(),
                               mpi_ranks=MPI.COMM_WORLD.size),
                  source_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    if MPI.COMM_WORLD.rank == 0:
        (output/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
        print(json.dumps(dict(checks=checks, l2_rates=rates), indent=2))
    if not result["passed"]:
        raise RuntimeError("Coupled wind/transport verification failed; inspect summary.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="output/verification/advection-diffusion-wind")
    study(parser.parse_args().output)
