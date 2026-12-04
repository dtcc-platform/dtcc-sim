"""Serial low-order graph-diffusion experiment; production SUPG is unchanged."""

import argparse
import json
from pathlib import Path

from dolfinx import fem, io, mesh
from dolfinx.fem import petsc as fp
from mpi4py import MPI
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
import ufl

from dtcc_sim.advection_diffusion import AdvectionDiffusionParameters, AdvectionDiffusionSolver
from tools.verification.advection_diffusion_mixing import prepare_wind
from tools.verification.advection_diffusion_obstacle import integral, plot_slices


def graph_solve(domain, velocity, diffusivity, source, dirichlet, *, return_system=False):
    """Add symmetric zero-sum graph diffusion to the unmodified Galerkin matrix.

    d_ij=-max(a_ij,a_ji,0), d_ii=-sum_{j!=i}d_ij. This is the
    low-order AFC baseline, without antidiffusive correction or clipping.
    It is a serial research comparison, not a distributed solver API.
    """
    if domain.comm.size != 1:
        raise RuntimeError("The graph-diffusion experiment requires one MPI rank")
    V = fem.functionspace(domain, ("Lagrange", 1))
    trial, test = ufl.TrialFunction(V), ufl.TestFunction(V)
    velocity = ufl.as_vector(velocity) if isinstance(velocity, tuple) else velocity
    source = fem.Constant(domain, float(source)) if np.isscalar(source) else source
    measure = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 6})
    a = (diffusivity*ufl.inner(ufl.grad(trial), ufl.grad(test))
         + ufl.div(velocity*trial)*test)*measure
    matrix = fp.assemble_matrix(fem.form(a))
    matrix.assemble()
    rhs = fp.assemble_vector(fem.form(source*test*measure))
    try:
        indptr, indices, data = matrix.getValuesCSR()
        A = sparse.csr_matrix((data.copy(), indices.copy(), indptr.copy()), shape=matrix.getSize())
        b = rhs.array.copy()
    finally:
        matrix.destroy()
        rhs.destroy()
    offdiag = A.maximum(A.T).tocsr()
    offdiag.setdiag(0.)
    offdiag.data = np.maximum(offdiag.data, 0.)
    offdiag.eliminate_zeros()
    diffusion = -offdiag+sparse.diags(np.asarray(offdiag.sum(axis=1)).ravel())
    low = (A+diffusion).tocsr()
    fixed = np.zeros(len(b), dtype=bool)
    c = fem.Function(V, name="concentration")
    for selector, value in dirichlet:
        facets = mesh.locate_entities_boundary(domain, domain.topology.dim-1, selector)
        dofs = fem.locate_dofs_topological(V, domain.topology.dim-1, facets)
        if fixed[dofs].any():
            raise ValueError("Overlapping graph-experiment Dirichlet data")
        data = fem.Function(V)
        if isinstance(value, ufl.core.expr.Expr):
            data.interpolate(fem.Expression(value, V.element.interpolation_points))
        elif callable(value):
            data.interpolate(value)
        else:
            data.x.array[:] = value
        c.x.array[dofs] = data.x.array[dofs]
        fixed[dofs] = True
    if not fixed.any():
        raise ValueError("Graph experiment requires Dirichlet data")
    free = np.flatnonzero(~fixed)
    constrained = np.flatnonzero(fixed)
    reduced = low[free][:, free]
    reduced_rhs = b[free]-low[free][:, constrained]@c.x.array[constrained]
    c.x.array[free] = spsolve(reduced, reduced_rhs)
    residual = low@c.x.array-b
    off = reduced.copy()
    off.setdiag(0.)
    off.eliminate_zeros()
    max_offdiag = float(np.max(off.data, initial=0.))
    min_column = float(np.min(np.asarray(reduced.sum(axis=0)), initial=0.))
    relative = np.linalg.norm(residual[free])/max(np.linalg.norm(reduced_rhs), 1e-30)
    diagnostic = dict(
        concentration_min=float(c.x.array.min()), concentration_max=float(c.x.array.max()),
        relative_algebraic_residual=float(relative), modified_edges=offdiag.nnz//2,
        maximum_free_offdiagonal=max_offdiag, minimum_free_column_sum=min_column,
        minimum_reduced_rhs=float(np.min(reduced_rhs)),
        graph_row_sum_max=float(np.max(abs(np.asarray(diffusion.sum(axis=1))))),
        graph_column_sum_max=float(np.max(abs(np.asarray(diffusion.sum(axis=0))))),
        graph_energy=float(c.x.array@(diffusion@c.x.array)),
        assembled_source=float(b.sum()),
        inlet_reaction_outward_flux=float(-residual[constrained].sum()),
        finite=bool(np.isfinite(c.x.array).all()))
    if not diagnostic["finite"] or relative > 1e-10:
        raise RuntimeError(f"Graph experiment linear solve failed: {diagnostic}")
    if return_system:
        return c, diagnostic, dict(A=A, b=b, diffusion=diffusion, low=low,
                                   fixed=fixed, free=free, constrained=constrained,
                                   reduced_rhs=reduced_rhs)
    return c, diagnostic


def manufactured(n):
    domain = mesh.create_unit_square(MPI.COMM_WORLD, n, n)
    x = ufl.SpatialCoordinate(domain)
    sx, sy = ufl.sin(np.pi*x[0]), ufl.sin(np.pi*x[1])
    cx, cy = ufl.cos(np.pi*x[0]), ufl.cos(np.pi*x[1])
    D = .03+.04*x[0]+.02*x[1]
    exact = 1+sx*sy
    source = .96*np.pi*cx*sy+.38*np.pi*sx*cy+2*np.pi**2*D*sx*sy
    c, diagnostic = graph_solve(domain, (1., .4), D, source,
        [(lambda p: np.ones(p.shape[1], dtype=bool), exact)])
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 10})
    return dict(n=n, l2_error=np.sqrt(integral(domain, (c-exact)**2*dx)), **diagnostic)


def compare(n, output):
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("The graph-diffusion experiment requires one MPI rank")
    output = Path(output)/f"n{n}"
    output.mkdir(parents=True, exist_ok=True)
    domain, tags, wind, velocity = prepare_wind("mixing_length", n, True)
    D = .01+wind.eddy_viscosity/.7
    x = ufl.SpatialCoordinate(domain)
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 10})
    shape = ufl.exp(-((x[0]-1.1)**2+(x[1]-1.)**2+(x[2]-.5)**2)/.3**2)
    source = shape/integral(domain, shape*dx)
    dirichlet = [(lambda p: np.isclose(p[0], 0.), 0.)]
    flux_tags = mesh.meshtags(domain, 2, tags.indices, tags.values+100)
    ds = ufl.Measure("ds", domain=domain, subdomain_data=flux_tags,
                     metadata={"quadrature_degree": 10})
    normal = ufl.FacetNormal(domain)
    results = {}
    solutions = {}
    original_wind, original_coordinates = velocity.x.array.copy(), domain.geometry.x.copy()
    for method in ("supg", "none", "graph_low_order"):
        if method == "graph_low_order":
            c, diagnostic = graph_solve(domain, velocity, D, source, dirichlet)
        else:
            solver = AdvectionDiffusionSolver(mesh=domain, velocity=velocity,
                source=source, diffusivity=D, dirichlet=dirichlet,
                params=AdvectionDiffusionParameters(stabilization=method))
            c = solver.simulate()
            diagnostic = dict(solver.diagnostics)
        np.testing.assert_array_equal(velocity.x.array, original_wind)
        np.testing.assert_array_equal(domain.geometry.x, original_coordinates)
        advective = integral(domain, c*ufl.dot(velocity, normal)*ds)
        inlet_diffusive = integral(domain, -D*ufl.dot(ufl.grad(c), normal)*ds(97))
        negative = integral(domain, ufl.max_value(-c, 0.)*dx)
        total = integral(domain, c*dx)
        diagnostic.update(
            method=method, emission_rate=integral(domain, source*dx),
            boundary_condition_flux_estimate=advective+inlet_diffusive,
            relative_flux_defect=abs(advective+inlet_diffusive-1.),
            integrated_negative_concentration=negative, integrated_concentration=total,
            solid_advective_leakage=sum(integral(domain, abs(c*ufl.dot(velocity, normal))*ds(t)) for t in (99, 100, 101)))
        if method == "graph_low_order":
            diagnostic["reaction_budget_defect"] = abs(advective+diagnostic["inlet_reaction_outward_flux"]-1.)
        results[method], solutions[method] = diagnostic, c
        with io.XDMFFile(domain.comm, output/f"{method}.xdmf", "w") as f:
            f.write_mesh(domain)
            f.write_function(c)
        plot_slices(c, velocity, output/f"{method}.png")
    c, baseline = solutions["graph_low_order"], solutions["supg"]
    results["graph_low_order"]["l2_difference_from_supg"] = np.sqrt(integral(domain, (c-baseline)**2*dx))
    results["graph_low_order"]["peak_ratio_to_supg"] = results["graph_low_order"]["concentration_max"]/results["supg"]["concentration_max"]
    graph = results["graph_low_order"]
    checks = dict(
        graph_nonnegative=graph["concentration_min"] >= -1e-12,
        nonpositive_free_offdiagonals=graph["maximum_free_offdiagonal"] <= 1e-12,
        nonnegative_free_column_sums=graph["minimum_free_column_sum"] >= -1e-12,
        nonnegative_rhs=graph["minimum_reduced_rhs"] >= -1e-12,
        conservative_graph=graph["graph_row_sum_max"] < 1e-12 and graph["graph_column_sum_max"] < 1e-12,
        reaction_budget=graph["reaction_budget_defect"] < 1e-6,
    )
    report = dict(n=n, cells=domain.topology.index_map(3).size_global,
                  wind_convergence=wind.diagnostics["convergence"], methods=results,
                  checks=checks, passed=all(checks.values()))
    (output/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise RuntimeError("Graph comparison criteria failed; inspect summary.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--output", default="output/verification/advection-diffusion-positivity-comparison")
    args = parser.parse_args()
    compare(args.n, args.output)
