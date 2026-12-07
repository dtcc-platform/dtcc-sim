"""Sharp-inlet maximum-principle and independent inlet-flux stress checks."""

import argparse
import json
import math
from pathlib import Path

from dolfinx import fem, io, mesh
from mpi4py import MPI
import numpy as np
from scipy.integrate import quad
import ufl

from tools.verification.advection_diffusion_positivity import graph_solve
from tools.verification.advection_diffusion_limited import limited_solve
from tools.verification.advection_diffusion_obstacle import integral


def sharp_inlet(n, output=None, diffusivity=.0001, cfl=.005):
    """Zero-source channel with 0/1 inlet: the continuous solution is in [0,1]."""
    domain = mesh.create_unit_square(MPI.COMM_WORLD, n, n)
    low, low_diagnostic, system = graph_solve(domain, (1., 0.), diffusivity, 0.,
        [(lambda p: np.isclose(p[0], 0.), lambda p: (p[1] <= .5).astype(float))],
        return_system=True)
    report = dict(n=n, diffusivity=diffusivity, cfl=cfl, low_order=low_diagnostic,
                  expected_bounds=[0., 1.])
    try:
        c, diagnostic = limited_solve(low, system, cfl=cfl)
    except RuntimeError as exc:
        report.update(status="failed", error=str(exc), physical_bounds_passed=False)
        return report
    overshoot = max(0., diagnostic["concentration_max"]-1.)
    report.update(status="converged", limited=diagnostic, overshoot=overshoot,
                  physical_bounds_passed=diagnostic["concentration_min"] >= -1e-12 and overshoot < 1e-6)
    if output:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        with io.XDMFFile(domain.comm, output/f"sharp-d{diffusivity:g}-n{n}.xdmf", "w") as f:
            f.write_mesh(domain)
            f.write_function(c)
        plot_sharp(c, output/f"sharp-d{diffusivity:g}-n{n}.png", n)
    return report


def plot_sharp(c, path, n):
    """Display actual nodal values and the mid-channel profile without clipping."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    V = c.function_space
    points = V.tabulate_dof_coordinates()
    triangles = mtri.Triangulation(points[:, 0], points[:, 1], V.dofmap.list)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    artist = axes[0].tripcolor(triangles, c.x.array, shading="gouraud", cmap="viridis")
    axes[0].set(aspect="equal", xlabel="x [m]", ylabel="y [m]", title=f"Sharp inlet · n={n}")
    fig.colorbar(artist, ax=axes[0], label="Concentration [normalized]")
    selected = np.flatnonzero(np.isclose(points[:, 0], .5))
    selected = selected[np.argsort(points[selected, 1])]
    axes[1].plot(points[selected, 1], c.x.array[selected], "o-", ms=3)
    axes[1].axhline(1., color="red", ls="--", label="Continuous upper bound")
    axes[1].axhline(0., color="gray", ls="--")
    axes[1].set(xlabel="y [m]", ylabel="Concentration [normalized]", title="Mid-channel nodal profile")
    axes[1].legend(fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def inlet_reference(diffusivity=.003):
    """Exact section-integrated fluxes for a separable Gaussian in a unit box.

    Integrating y gives C'-D C''=S(x), C(0)=0, C'(1)=0. Hence
    outward inlet flux = integral_0^1 exp(-x/D) S(x) dx.
    """
    y_integral = .1*math.sqrt(math.pi)*math.erf(5.)
    source = lambda x: y_integral*math.exp(-((x-.25)/.1)**2)
    total = quad(source, 0., 1., epsabs=1e-15, epsrel=1e-12)[0]
    inlet = quad(lambda x: math.exp(-x/diffusivity)*source(x),
                 0., 1., epsabs=1e-15, epsrel=1e-12)[0]
    return dict(source_total=total, inlet_outward_flux=inlet,
                advective_outflow=total-inlet)


def boundary_case(nx, ny, reference, grading=0.):
    domain = mesh.create_unit_square(MPI.COMM_WORLD, nx, ny)
    if grading:
        domain.geometry.x[:, 0] = np.expm1(grading*domain.geometry.x[:, 0])/np.expm1(grading)
    x = ufl.SpatialCoordinate(domain)
    source = ufl.exp(-((x[0]-.25)**2+(x[1]-.5)**2)/.1**2)
    low, _, system = graph_solve(domain, (1., 0.), .003, source,
        [(lambda p: np.isclose(p[0], 0.), 0.)], return_system=True)
    c, diagnostic = limited_solve(low, system, cfl=.05)
    inlet = mesh.locate_entities_boundary(domain, 1, lambda p: np.isclose(p[0], 0.))
    tags = mesh.meshtags(domain, 1, inlet, np.ones(len(inlet), dtype=np.int32))
    ds = ufl.Measure("ds", domain=domain, subdomain_data=tags,
                     metadata={"quadrature_degree": 10})
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 10})
    normal = ufl.FacetNormal(domain)
    emitted = integral(domain, source*dx)
    advective = integral(domain, c*normal[0]*ufl.ds)
    gradient = integral(domain, -.003*ufl.dot(ufl.grad(c), normal)*ds(1))
    exact = reference["inlet_outward_flux"]
    assembled = float(system["b"].sum())
    unique_x = np.unique(domain.geometry.x[:, 0])
    diagnostic.update(nx=nx, ny=ny, grading=grading,
        inlet_cell_width=float(unique_x[1]-unique_x[0]),
        source_total=emitted, assembled_source=assembled,
        source_quadrature_relative_error=abs(assembled-emitted)/emitted,
        assembled_reaction_budget_error=abs(advective+diagnostic["inlet_reaction_outward_flux"]-assembled)/max(abs(assembled), 1e-30),
        advective_outflow=advective,
        inlet_gradient_outward_flux=gradient,
        inlet_reaction_error=abs(diagnostic["inlet_reaction_outward_flux"]-exact),
        inlet_gradient_error=abs(gradient-exact),
        inlet_reaction_relative_error=abs(diagnostic["inlet_reaction_outward_flux"]-exact)/exact,
        inlet_gradient_relative_error=abs(gradient-exact)/exact,
        advective_outflow_error=abs(advective-reference["advective_outflow"]),
        relative_bc_flux_error=abs(advective+gradient-emitted)/emitted,
        relative_reaction_budget_error=abs(advective+diagnostic["inlet_reaction_outward_flux"]-emitted)/emitted)
    return diagnostic


def reference_check(reference):
    """Check the exact flux independently by collocation of the integrated ODE."""
    from scipy.integrate import solve_bvp
    D = .003
    factor = .1*math.sqrt(math.pi)*math.erf(5.)
    def equation(x, y):
        source = factor*np.exp(-((x-.25)/.1)**2)
        return np.vstack((y[1], (y[1]-source)/D))
    def boundary(left, right):
        return np.array((left[0], right[1]))
    grid = np.linspace(0., 1., 100)
    guess = np.vstack((reference["source_total"]*grid,
                       factor*np.exp(-((grid-.25)/.1)**2)))
    solution = solve_bvp(equation, boundary, grid, guess, tol=1e-10, max_nodes=10000)
    inlet = D*float(solution.sol(0.)[1])
    outflow = float(solution.sol(1.)[0])
    error = abs(inlet-reference["inlet_outward_flux"])/reference["inlet_outward_flux"]
    return dict(status=int(solution.status), inlet_outward_flux=inlet,
                advective_outflow=outflow, inlet_relative_error=error,
                passed=solution.status == 0 and error < 1e-6)


def summarize(sharp, boundary, graded, reference):
    """Keep numerical-method validation failures separate from experiment completion."""
    return dict(sharp_inlet=sharp, boundary_reference=reference,
        independent_reference_check=reference_check(reference),
        boundary_refinement=boundary, graded_boundary_refinement=graded,
        sharp_convergence_passed=all(c["status"] == "converged" for c in sharp),
        physical_bounds_passed=all(c["physical_bounds_passed"] for c in sharp),
        uniform_inlet_sign_passed=boundary[-1]["inlet_reaction_outward_flux"] >= 0,
        uniform_inlet_accuracy_passed=boundary[-1]["inlet_reaction_relative_error"] < .05,
        graded_inlet_accuracy_passed=max(graded[-1]["inlet_reaction_relative_error"],
                                        graded[-1]["inlet_gradient_relative_error"]) < .05,
        assembled_budget_passed=all(c["assembled_reaction_budget_error"] < 1e-8 for c in boundary+graded),
        source_quadrature_passed=all(c["source_quadrature_relative_error"] < 1e-6 for c in boundary+graded))


def study(output):
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("The stress experiment requires one MPI rank")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    sharp = []
    for D, relaxation in ((.0001, .005), (.001, .05)):
        for n in (16, 32):
            case = sharp_inlet(n, output, diffusivity=D, cfl=relaxation)
            sharp.append(case)
            (output/f"sharp-d{D:g}-n{n}.json").write_text(json.dumps(case, indent=2)+"\n")
            print("sharp", D, n, case["status"], case.get("overshoot"), flush=True)
    reference = inlet_reference()
    boundary, graded = [], []
    for nx, ny, grading in ((12,8,0.), (24,16,0.), (48,32,0.), (64,32,4.), (128,32,4.)):
        case = boundary_case(nx, ny, reference, grading=grading)
        (graded if grading else boundary).append(case)
        (output/f"boundary-g{grading:g}-n{nx}.json").write_text(json.dumps(case, indent=2)+"\n")
        print("boundary", nx, grading, case["inlet_reaction_relative_error"], flush=True)
    report = summarize(sharp, boundary, graded, reference)
    report["validation_passed"] = (report["sharp_convergence_passed"] and
        report["physical_bounds_passed"] and report["graded_inlet_accuracy_passed"] and
        report["assembled_budget_passed"] and report["source_quadrature_passed"] and
        report["independent_reference_check"]["passed"])
    (output/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k.endswith("passed")},indent=2))
    if not report["validation_passed"]:
        raise RuntimeError("Stress validation failed its physical criteria; inspect saved results")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="output/verification/advection-diffusion-stress")
    study(parser.parse_args().output)
