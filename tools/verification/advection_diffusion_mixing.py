"""Independent variable-diffusion checks and accepted RANS scalar coupling."""

import argparse
import json
from pathlib import Path

from dolfinx import fem, io, mesh
from mpi4py import MPI
import numpy as np
import ufl

from dtcc_sim import NavierStokesParameters, NavierStokesSolver
from dtcc_sim.advection_diffusion import AdvectionDiffusionSolver
from tools.verification.abl_homogeneity import flat_box
from tools.verification.advection_diffusion_obstacle import obstacle_mesh, integral, plot_slices


def linear_reference(n=8):
    """c=1+x, D=.1+.1x, u=1, s=.9: catches omission of grad(D)."""
    domain = mesh.create_unit_interval(MPI.COMM_WORLD, n)
    x = ufl.SpatialCoordinate(domain)
    solver = AdvectionDiffusionSolver(
        mesh=domain, velocity=(1.,), source=.9, diffusivity=.1+.1*x[0],
        dirichlet=[(lambda p: np.ones(p.shape[1], dtype=bool), 1+x[0])])
    c = solver.simulate()
    error = np.sqrt(integral(domain, (c-1-x[0])**2*ufl.dx))
    return dict(l2_error=error, **solver.diagnostics)


def manufactured(n):
    domain = mesh.create_unit_square(MPI.COMM_WORLD, n, n)
    x = ufl.SpatialCoordinate(domain)
    sx, sy = ufl.sin(np.pi*x[0]), ufl.sin(np.pi*x[1])
    cx, cy = ufl.cos(np.pi*x[0]), ufl.cos(np.pi*x[1])
    coefficient = .03+.04*x[0]+.02*x[1]
    exact = 1+sx*sy
    # Analytically expanded forcing, independent of the assembled operator.
    source = .96*np.pi*cx*sy+.38*np.pi*sx*cy+2*np.pi**2*coefficient*sx*sy
    solver = AdvectionDiffusionSolver(
        mesh=domain, velocity=(1., .4), source=source, diffusivity=coefficient,
        dirichlet=[(lambda p: np.ones(p.shape[1], dtype=bool), exact)])
    c = solver.simulate()
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 10})
    return dict(n=n, l2_error=np.sqrt(integral(domain, (c-exact)**2*dx)), **solver.diagnostics)


def prepare_wind(model, n, building, case_dir=None):
    """Prepare one accepted wind for same-field transport comparisons."""
    domain, tags = obstacle_mesh(n) if building else flat_box(2., 1., 1., 1/n)
    params = NavierStokesParameters(
        nu=.5, turbulence_model=model, inlet_profile="log_law",
        wall_model="log_law", wall_function_height=.1, z0=.05,
        wind_speed=1., u_ref_height=1., side_top_boundary="slip",
        grad_div_gamma=1., backflow_beta=2.,
        petsc_options={"ksp_type": "preonly", "pc_type": "lu",
                       "pc_factor_mat_solver_type": "mumps"})
    wind = NavierStokesSolver(mesh=domain, markers=tags, params=params,
                             output_dir=case_dir/"wind" if case_dir else None)
    original_coordinates = domain.geometry.x.copy()
    velocity, _ = wind.simulate()
    np.testing.assert_array_equal(domain.geometry.x, original_coordinates)
    return domain, tags, wind, velocity


def closure_case(model, n=8, building=False, output=None):
    name = f"{'building' if building else 'flat'}-{model}-n{n}"
    case_dir = Path(output)/name if output else None
    domain, tags, wind, velocity = prepare_wind(model, n, building, case_dir)
    original_coordinates = domain.geometry.x.copy()
    params = wind.params
    eddy = wind.eddy_viscosity
    assert eddy is not None
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 10})
    volume = integral(domain, fem.Constant(domain, 1.)*dx)
    mean = integral(domain, eddy*dx)/volume
    accepted_mean = wind.diagnostics["turbulence"]["eddy_viscosity_m2_s"]["mean"]
    # A coefficient snapshot must not depend on later edits to returned wind.
    original_velocity = velocity.x.array.copy()
    velocity.x.array[:] *= 1.1
    snapshot_mean = integral(domain, eddy*dx)/volume
    velocity.x.array[:] = original_velocity
    assert abs(snapshot_mean-mean) < 1e-12
    coefficient = .01+eddy/.7
    x = ufl.SpatialCoordinate(domain)
    center = (1.1, 1., .5) if building else (.5, .5, .4)
    width = .3 if building else .2
    shape = ufl.exp(-sum((x[i]-center[i])**2 for i in range(3))/width**2)
    source = shape/integral(domain, shape*dx)
    transport = AdvectionDiffusionSolver(
        mesh=domain, velocity=velocity, source=source, diffusivity=coefficient,
        dirichlet=[(lambda p: np.isclose(p[0], 0.), 0.)],
        output_dir=case_dir/"transport" if case_dir else None)
    c = transport.simulate()
    np.testing.assert_array_equal(velocity.x.array, original_velocity)
    np.testing.assert_array_equal(domain.geometry.x, original_coordinates)
    flux_tags = mesh.meshtags(domain, 2, tags.indices, tags.values+100)
    ds = ufl.Measure("ds", domain=domain, subdomain_data=flux_tags,
                     metadata={"quadrature_degree": 10})
    normal = ufl.FacetNormal(domain)
    advective = c*ufl.dot(velocity, normal)
    raw_diffusive = -coefficient*ufl.dot(ufl.grad(c), normal)
    emitted = integral(domain, source*dx)
    boundary_flux = integral(domain, advective*ds+raw_diffusive*ds(97))
    raw_flux = integral(domain, (advective+raw_diffusive)*ds)
    solids = (99, 100, 101) if building else (99,)
    leakage = sum(integral(domain, abs(advective)*ds(t)) for t in solids)
    backflow = integral(domain, ufl.max_value(-ufl.dot(velocity, normal), 0.)*ds(96))
    inflow = integral(domain, -ufl.dot(velocity, normal)*ds(97))
    report = dict(name=name, closure=model, n=n, building=building,
                  eddy_viscosity_mean=mean, accepted_eddy_viscosity_mean=accepted_mean,
                  closure_relative_mean_difference=abs(mean-accepted_mean)/max(abs(mean), 1e-30),
                  snapshot_mean_difference=abs(snapshot_mean-mean),
                  wind_stop_reason=wind.diagnostics["stop_reason"],
                  wind_convergence=wind.diagnostics["convergence"],
                  molecular_viscosity=params.nu, molecular_diffusivity=.01,
                  turbulent_schmidt=.7, emission_rate=emitted,
                  relative_flux_defect=abs(boundary_flux-emitted)/emitted,
                  raw_all_boundary_relative_defect=abs(raw_flux-emitted)/emitted,
                  solid_advective_leakage=leakage, outlet_backflow_fraction=backflow/inflow,
                  transport=transport.diagnostics)
    if case_dir:
        if domain.comm.size == 1 and building:
            plot_slices(c, velocity, case_dir/"midheight.png")
        Q = fem.functionspace(domain, ("DG", 0))
        samples = []
        for label, expr in (("eddy_viscosity", eddy), ("effective_diffusivity", coefficient)):
            sampled = fem.Function(Q, name=label)
            sampled.interpolate(fem.Expression(expr, Q.element.interpolation_points))
            samples.append(sampled)
        with io.XDMFFile(domain.comm, case_dir/"mixing-samples.xdmf", "w") as f:
            f.write_mesh(domain)
            for sampled in samples:
                f.write_function(sampled)
        if domain.comm.rank == 0:
            (case_dir/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


def study(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    linear = linear_reference()
    refinement = [manufactured(n) for n in (8, 16, 32)]
    rates = [float(np.log(a["l2_error"]/b["l2_error"])/np.log(2))
             for a, b in zip(refinement, refinement[1:])]
    cases = [closure_case(model, output=output) for model in ("abl", "mixing_length")]
    cases.append(closure_case("mixing_length", n=4, building=True, output=output))
    checks = dict(
        variable_diffusion_linear_exact=bool(linear["l2_error"] < 1e-10),
        variable_diffusion_refines=all(rate > 1.7 for rate in rates),
        wind_accepted=all(c["wind_stop_reason"] == "converged" for c in cases),
        accepted_closure_matches=all(c["closure_relative_mean_difference"] < 1e-3 for c in cases),
        snapshot_stable=all(c["snapshot_mean_difference"] < 1e-12 for c in cases),
        spatially_varying_mixing=all(c["transport"]["diffusivity_sample_max"] > 1.05*c["transport"]["diffusivity_sample_min"] for c in cases),
        source_budget=all(c["relative_flux_defect"] < .02 for c in cases),
        solid_advection=all(c["solid_advective_leakage"] < 1e-9 for c in cases),
        no_outlet_backflow=all(c["outlet_backflow_fraction"] < 1e-8 for c in cases),
    )
    report = dict(linear_reference=linear, refinement=refinement, l2_rates=rates,
                  cases=cases, checks=checks, passed=all(checks.values()), mpi_ranks=MPI.COMM_WORLD.size)
    if MPI.COMM_WORLD.rank == 0:
        (output/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise RuntimeError("Variable-mixing checks failed; inspect summary.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="output/verification/advection-diffusion-mixing")
    study(parser.parse_args().output)
