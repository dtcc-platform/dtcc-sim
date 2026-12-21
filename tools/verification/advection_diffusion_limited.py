"""Serial flux correction with optional prescribed bounds and a checked steady residual."""

import argparse
import json
import time
from pathlib import Path

from dolfinx import fem, io, mesh
from mpi4py import MPI
import numpy as np
from scipy import sparse
import ufl

from tools.verification.advection_diffusion_positivity import graph_solve
from tools.verification.advection_diffusion_mixing import prepare_wind
from tools.verification.advection_diffusion_obstacle import integral


def limited_solve(low_solution, system, *, cfl=.9, max_iterations=50000, rtol=1e-10,
                  upper_bound=None, acceleration="none", source_augmentation=False, initial_values=None):
    """Limit pairwise antidiffusion using the source-inclusive low-order update.

    The pseudo-time iteration is used only to find a stationary solution.
    Its cfl changes relaxation, not the limiter predictor's unit step.
    Outgoing antidiffusion is limited by nonnegativity; an optional prescribed
    upper bound limits incoming flux. Anderson proposals are accepted only
    within the bounds and with a smaller actual nonlinear residual. No nodal
    clipping is applied. Optional symmetric source augmentation makes the low-order
    predictor compatible with available nodal bounds. It is an experimental
    graph stabilization, not the well-balanced MCL algorithm. Explicit initial
    values may replace the low-order starting iterate; boundary data, source
    and equations are retained, and inadmissible data raise without clipping.
    """
    if low_solution.function_space.mesh.comm.size != 1:
        raise RuntimeError("Limited flux correction experiment requires one MPI rank")
    if not 0 < cfl <= 1:
        raise ValueError("Use 0 < cfl <= 1")
    if acceleration not in ("none", "anderson"):
        raise ValueError("acceleration must be 'none' or 'anderson'")
    if upper_bound is not None:
        if (isinstance(upper_bound, (bool, np.bool_))
                or not isinstance(upper_bound, (int, float, np.integer, np.floating))
                or not np.isfinite(upper_bound) or upper_bound <= 0):
            raise ValueError("upper_bound must be a finite positive scalar")
        upper_bound = float(upper_bound)
    started = time.perf_counter()
    L, b = system["low"], system["b"]
    fixed, free = system["fixed"], system["free"]
    edges = sparse.triu(system["diffusion"], k=1).tocoo()
    i, j, diffusion = edges.row, edges.col, -edges.data
    if source_augmentation:
        topology = abs(system["A"])+abs(system["A"].T)+abs(system["diffusion"])
        topology.setdiag(0.)
        topology.eliminate_zeros()
        edges = sparse.triu(topology, k=1).tocoo()
        i, j = edges.row, edges.col
        diffusion = -np.asarray(system["diffusion"][i, j]).ravel()
    diagonal = L.diagonal()
    if np.any(diagonal[free] <= 0):
        raise RuntimeError("Low-order diagonal must be positive")
    weight = np.ones(len(b))
    weight[free] = 1./diagonal[free]
    u = low_solution.x.array.copy()
    boundary = u[fixed].copy()
    if initial_values is not None:
        if np.iscomplexobj(initial_values):
            raise ValueError("Initial values must be real")
        candidate = np.asarray(initial_values, dtype=float)
        if candidate.shape != u.shape or not np.isfinite(candidate).all():
            raise ValueError("Initial values must be a finite vector with the scalar DOF shape")
        if not np.allclose(candidate[fixed], boundary, atol=1e-12, rtol=0.):
            raise ValueError("Initial values must preserve prescribed boundary data")
        u = candidate.copy()
        u[fixed] = boundary
    if u.min() < -1e-12 or (upper_bound is not None and u.max() > upper_bound+1e-12):
        raise ValueError(("Low-order" if initial_values is None else "Explicit")
                         +" initial data do not satisfy the prescribed bounds")
    scale = max(np.linalg.norm(system["reduced_rhs"]), 1e-30)
    n = len(u)

    residual_evaluations = 0
    source_augmented_edges = 0
    source_augmentation_max = 0.
    iteration = -1
    def correction(values):
        nonlocal residual_evaluations, source_augmented_edges, source_augmentation_max
        residual_evaluations += 1
        base_rhs = b-L@values
        current_weight = weight
        current_diffusion = diffusion
        source_augmented_edges = 0
        source_augmentation_max = 0.
        if source_augmentation:
            numerator = base_rhs+diagonal*values
            strength = np.zeros(n)
            demands = [(np.maximum(-numerator, 0.),
                        np.bincount(i, weights=np.maximum(values[j], 0.), minlength=n)
                        + np.bincount(j, weights=np.maximum(values[i], 0.), minlength=n))]
            if upper_bound is not None:
                demands.append((np.maximum(numerator-upper_bound*diagonal, 0.),
                    np.bincount(i, weights=np.maximum(upper_bound-values[j], 0.), minlength=n)
                    + np.bincount(j, weights=np.maximum(upper_bound-values[i], 0.), minlength=n)))
            for bound_index, (demand, available) in enumerate(demands):
                active = (demand > 1e-12*np.maximum(diagonal, 1e-30)) & ~fixed
                bad = np.flatnonzero(active & (available <= 0))
                if len(bad):
                    k = bad[0]
                    label = "lower" if bound_index == 0 else "upper"
                    neighbours = np.r_[j[i == k], i[j == k]]
                    error = RuntimeError(
                        f"Source bound has no available neighbour capacity: {label}, "
                        f"node={k}, value={values[k]:.12g}, "
                        f"numerator={numerator[k]:.12g}, demand={demand[k]:.12g}")
                    error.failure_details = dict(
                        iteration=int(iteration), bound=label, node=int(k),
                        value=float(values[k]), numerator=float(numerator[k]),
                        demand=float(demand[k]), available_capacity=float(available[k]),
                        neighbour_indices=neighbours.tolist(),
                        neighbour_values=values[neighbours].tolist(),
                        neighbour_fixed=fixed[neighbours].tolist(),
                        minimum_free_concentration=float(values[free].min()))
                    raise error
                required = np.zeros(n)
                np.divide(demand, available, out=required, where=active)
                strength = np.maximum(strength, required)
            extra = np.maximum(strength[i], strength[j])
            pair = extra*(values[i]-values[j])
            base_rhs -= (np.bincount(i, weights=pair, minlength=n)
                         - np.bincount(j, weights=pair, minlength=n))
            augmented_diagonal = (diagonal
                + np.bincount(i, weights=extra, minlength=n)
                + np.bincount(j, weights=extra, minlength=n))
            current_weight = np.ones(n)
            current_weight[free] = 1./augmented_diagonal[free]
            current_diffusion = diffusion+extra
            source_augmented_edges = int(np.count_nonzero(extra))
            source_augmentation_max = float(extra.max(initial=0.))
        predictor = values+current_weight*base_rhs
        predictor[fixed] = boundary
        if not np.isfinite(predictor).all() or predictor[free].min() < -1e-12:
            raise RuntimeError("Source-inclusive predictor is not nonnegative")
        if upper_bound is not None and predictor[free].max() > upper_bound+1e-12:
            raise RuntimeError(
                f"Source-inclusive predictor exceeds the prescribed upper bound: "
                f"max={predictor[free].max():.12g}, cap={upper_bound:g}")
        raw = current_diffusion*(values[i]-values[j])
        outgoing = (np.bincount(i, weights=np.minimum(raw, 0.), minlength=n)
                    + np.bincount(j, weights=np.minimum(-raw, 0.), minlength=n))
        capacity = np.minimum(0., -predictor/current_weight)
        ratio = np.ones(n)
        # Ratios already at least one need no division, avoiding tiny-rate overflow.
        np.divide(capacity, outgoing, out=ratio, where=(outgoing < 0) & (capacity > outgoing))
        ratio = np.maximum(0., np.minimum(1., ratio))
        ratio[fixed] = 1.
        alpha = np.where(raw > 0, ratio[j], ratio[i])
        if upper_bound is not None:
            incoming = (np.bincount(i, weights=np.maximum(raw, 0.), minlength=n)
                        + np.bincount(j, weights=np.maximum(-raw, 0.), minlength=n))
            capacity_plus = np.maximum(0., (upper_bound-predictor)/current_weight)
            ratio_plus = np.ones(n)
            np.divide(capacity_plus, incoming, out=ratio_plus,
                      where=(incoming > 0) & (capacity_plus < incoming))
            ratio_plus = np.maximum(0., np.minimum(1., ratio_plus))
            ratio_plus[fixed] = 1.
            alpha = np.minimum(alpha, np.where(raw > 0, ratio_plus[i], ratio_plus[j]))
        flux = alpha*raw
        divergence = (np.bincount(i, weights=flux, minlength=n)
                      - np.bincount(j, weights=flux, minlength=n))
        return base_rhs+divergence, divergence, alpha, current_weight

    history = []
    state_history, step_history = [], []
    accepted_accelerations = rejected_accelerations = 0
    for iteration in range(max_iterations+1):
        residual, correction_rhs, alpha, current_weight = correction(u)
        relative = np.linalg.norm(residual[free])/scale
        if iteration % 500 == 0:
            history.append(dict(iteration=iteration, relative_residual=float(relative)))
        if relative <= rtol:
            break
        if iteration == max_iterations:
            raise RuntimeError(
                f"Limited steady residual did not converge: {relative:g}; "
                f"iterations={iteration}, min={u.min():g}, max={u.max():g}, "
                f"accelerations={accepted_accelerations}, rejected={rejected_accelerations}")
        step = cfl*current_weight*residual
        step[fixed] = 0.
        base = u+step
        base[fixed] = boundary
        if acceleration == "anderson":
            state_history.append(u.copy())
            step_history.append(step.copy())
            state_history = state_history[-7:]
            step_history = step_history[-7:]
            if len(state_history) > 1:
                du = np.column_stack([b-a for a, b in zip(state_history, state_history[1:])])
                dr = np.column_stack([b-a for a, b in zip(step_history, step_history[1:])])
                coefficients = np.linalg.lstsq(dr[free], step[free], rcond=1e-12)[0]
                proposal = base-(du+dr)@coefficients
                proposal[fixed] = boundary
                accepted = False
                if np.isfinite(proposal).all() and np.linalg.norm(coefficients) < 1e6:
                    for backtrack in range(11):
                        factor = 2.**(-backtrack)
                        trial = base+factor*(proposal-base)
                        trial[fixed] = boundary
                        if trial[free].min() < -1e-12:
                            continue
                        if upper_bound is not None and trial[free].max() > upper_bound+1e-12:
                            continue
                        try:
                            trial_residual, _, _, _ = correction(trial)
                        except RuntimeError:
                            continue
                        trial_relative = np.linalg.norm(trial_residual[free])/scale
                        if trial_relative < relative*(1-1e-4*factor):
                            base, accepted = trial, True
                            accepted_accelerations += 1
                            break
                if not accepted:
                    rejected_accelerations += 1
        u = base
        if not np.isfinite(u).all() or u[free].min() < -1e-12:
            raise RuntimeError("Limited update violated nonnegativity")
        if upper_bound is not None and u[free].max() > upper_bound+1e-12:
            raise RuntimeError("Limited update violated the prescribed upper bound")
    if history[-1]["iteration"] != iteration:
        history.append(dict(iteration=iteration, relative_residual=float(relative)))
    result = fem.Function(low_solution.function_space, name="concentration")
    result.x.array[:] = u
    diagnostic = dict(
        iterations=iteration, cfl=cfl, relative_nonlinear_residual=float(relative),
        upper_bound=upper_bound, acceleration=acceleration,
        initialization="low_order" if initial_values is None else "explicit",
        source_augmentation=source_augmentation,
        source_augmented_edges=source_augmented_edges,
        source_augmentation_max=source_augmentation_max,
        accepted_accelerations=accepted_accelerations,
        rejected_accelerations=rejected_accelerations,
        residual_evaluations=residual_evaluations,
        elapsed_seconds=time.perf_counter()-started,
        concentration_min=float(u.min()), concentration_max=float(u.max()),
        limited_edge_count=int(np.count_nonzero(alpha < 1-1e-12)),
        total_corrected_edges=len(alpha),
        conservative_flux_sum=float(correction_rhs.sum()),
        dirichlet_reaction_outward_flux=float(residual[fixed].sum()),
        inlet_reaction_outward_flux=float(residual[fixed].sum()),
        finite=bool(np.isfinite(u).all()), history=history)
    return result, diagnostic


def reference(n, linear=False, cfl=.9, return_solution=False, **solver_options):
    domain = (mesh.create_unit_interval(MPI.COMM_WORLD, n) if linear
              else mesh.create_unit_square(MPI.COMM_WORLD, n, n))
    x = ufl.SpatialCoordinate(domain)
    if linear:
        D, exact, velocity, source = .001+.002*x[0], x[0], (1.,), .998
    else:
        sx, sy = ufl.sin(np.pi*x[0]), ufl.sin(np.pi*x[1])
        cx, cy = ufl.cos(np.pi*x[0]), ufl.cos(np.pi*x[1])
        D, exact, velocity = .03+.04*x[0]+.02*x[1], 1+sx*sy, (1., .4)
        source = .96*np.pi*cx*sy+.38*np.pi*sx*cy+2*np.pi**2*D*sx*sy
    low, low_diagnostic, system = graph_solve(domain, velocity, D, source,
        [(lambda p: np.ones(p.shape[1], dtype=bool), exact)], return_system=True)
    result, diagnostic = limited_solve(low, system, cfl=cfl, **solver_options)
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 10})
    ds = ufl.Measure("ds", domain=domain, metadata={"quadrature_degree": 10})
    normal = ufl.FacetNormal(domain)
    advective = integral(domain, result*ufl.dot(ufl.as_vector(velocity), normal)*ds)
    raw_flux = integral(domain, ufl.dot(ufl.as_vector(velocity)*result-D*ufl.grad(result), normal)*ds)
    emitted = integral(domain, source*dx)
    budget = abs(advective+diagnostic["dirichlet_reaction_outward_flux"]-emitted)/max(abs(emitted), 1e-30)
    report = dict(n=n, linear=linear,
                l2_error=np.sqrt(integral(domain, (result-exact)**2*dx)),
                low_l2_error=np.sqrt(integral(domain, (low-exact)**2*dx)),
                source_total=emitted, raw_boundary_flux=raw_flux,
                raw_boundary_relative_error=abs(raw_flux-emitted)/max(abs(emitted), 1e-30),
                reaction_budget_relative_error=budget, **diagnostic)
    return (report, result) if return_solution else report


def render_saved_concentration(path):
    """Render actual exported nodal values, including negative round-off."""
    import xml.etree.ElementTree as ET
    import h5py
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.patches import Rectangle

    path = Path(path)
    document = ET.parse(path)
    def read(item):
        filename, dataset = item.text.strip().split(":", 1)
        with h5py.File(path.parent/filename, "r") as f:
            return f[dataset][:]
    points = read(document.find(".//Geometry/DataItem"))
    attribute = document.find(".//Attribute[@Name='concentration']")
    if attribute.get("Center") != "Node":
        raise ValueError("Saved concentration must be nodal")
    values = read(attribute.find("DataItem")).ravel()
    if len(values) != len(points) or not np.isfinite(values).all():
        raise ValueError("Invalid saved nodal concentration")
    selected = np.isclose(points[:, 2], .5)
    xy, field = points[selected, :2], values[selected]
    triangles = mtri.Triangulation(xy[:, 0], xy[:, 1])
    mid = xy[triangles.triangles].mean(axis=1)
    triangles.set_mask((mid[:, 0] > 2) & (mid[:, 0] < 3)
                       & (mid[:, 1] > .5) & (mid[:, 1] < 1.5))
    fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
    artist = ax.tricontourf(triangles, field, levels=24, cmap="viridis", extend="both")
    ax.add_patch(Rectangle((2, .5), 1, 1, facecolor="lightgray", edgecolor="black"))
    ax.set(aspect="equal", xlabel="x [m]", ylabel="y [m]",
           title=f"Limited steady concentration · z=0.5 m · {path.parent.name} · {path.stem}")
    fig.colorbar(artist, ax=ax, label="Concentration [mass units/m³]")
    fig.text(.13, -.025,
             f"Global saved extrema: min={values.min():.3g}, max={values.max():.5g}",
             fontsize=10)
    fig.savefig(path.with_suffix(".png"), dpi=140, bbox_inches="tight")
    plt.close(fig)
    return dict(minimum=float(values.min()), maximum=float(values.max()))


def acceptance(report):
    """Check measured bounds, converged flux balance and relaxation independence."""
    cases = report["cases"].values()
    return dict(
        nonnegative=all(d["concentration_min"] >= -1e-12 for d in cases),
        steady_residual=all(d["relative_nonlinear_residual"] <= 1e-10 for d in cases),
        antisymmetric_flux=all(abs(d["conservative_flux_sum"]) < 1e-12 for d in cases),
        numerical_budget=all(d["reaction_budget_defect"] < 1e-6 for d in cases),
        solid_advection=all(d["solid_advective_leakage"] < 1e-9 for d in cases),
        relaxation_independence=bool(report["cfl_l2_difference"] < 1e-8),
    )


def compare(n, output):
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("Limited flux correction experiment requires one MPI rank")
    output = Path(output)/f"n{n}"
    output.mkdir(parents=True, exist_ok=True)
    domain, tags, wind, velocity = prepare_wind("mixing_length", n, True)
    original_wind, original_mesh = velocity.x.array.copy(), domain.geometry.x.copy()
    D = .01+wind.eddy_viscosity/.7
    x = ufl.SpatialCoordinate(domain)
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 10})
    shape = ufl.exp(-((x[0]-1.1)**2+(x[1]-1.)**2+(x[2]-.5)**2)/.3**2)
    source = shape/integral(domain, shape*dx)
    low, low_diagnostic, system = graph_solve(domain, velocity, D, source,
        [(lambda p: np.isclose(p[0], 0.), 0.)], return_system=True)
    results = {}
    solutions = {}
    ds = ufl.Measure("ds", domain=domain,
        subdomain_data=mesh.meshtags(domain, 2, tags.indices, tags.values+100),
        metadata={"quadrature_degree": 10})
    normal = ufl.FacetNormal(domain)
    for cfl in (.9, .45):
        c, diagnostic = limited_solve(low, system, cfl=cfl)
        np.testing.assert_array_equal(velocity.x.array, original_wind)
        np.testing.assert_array_equal(domain.geometry.x, original_mesh)
        advection = integral(domain, c*ufl.dot(velocity, normal)*ds)
        flux = advection+integral(domain, -D*ufl.dot(ufl.grad(c), normal)*ds(97))
        diagnostic.update(
            emission_rate=integral(domain, source*dx),
            boundary_condition_flux_estimate=flux, relative_flux_defect=abs(flux-1.),
            reaction_budget_defect=abs(advection+diagnostic["inlet_reaction_outward_flux"]-1.),
            integrated_negative_concentration=integral(domain, ufl.max_value(-c, 0.)*dx),
            integrated_concentration=integral(domain, c*dx),
            solid_advective_leakage=sum(integral(domain, abs(c*ufl.dot(velocity, normal))*ds(t)) for t in (99, 100, 101)))
        name = f"limited-cfl{cfl:g}"
        results[name], solutions[name] = diagnostic, c
        with io.XDMFFile(domain.comm, output/f"{name}.xdmf", "w") as f:
            f.write_mesh(domain)
            f.write_function(c)
        render_saved_concentration(output/f"{name}.xdmf")
    a, b = solutions.values()
    report = dict(n=n, cases=results, low_order=low_diagnostic,
        cfl_l2_difference=np.sqrt(integral(domain, (a-b)**2*dx)),
        wind_convergence=wind.diagnostics["convergence"])
    report["checks"] = acceptance(report)
    report["passed"] = all(report["checks"].values())
    (output/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise RuntimeError("Limited building criteria failed; inspect summary.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--output", default="output/verification/advection-diffusion-limited")
    args = parser.parse_args()
    compare(args.n, args.output)
