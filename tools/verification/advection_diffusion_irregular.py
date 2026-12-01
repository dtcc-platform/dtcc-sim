"""Distorted-mesh and sharper-profile verification of the serial source-bound experiment."""

import argparse
import json
from pathlib import Path

from dolfinx import fem, io, mesh
from mpi4py import MPI
import numpy as np
import ufl

from tools.verification.advection_diffusion_limited import limited_solve
from tools.verification.advection_diffusion_positivity import graph_solve
from tools.verification.advection_diffusion_obstacle import integral


def make_domain(n, distorted=True):
    """Build alternating triangles with bounded interior-vertex jitter."""
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("Irregular source verification requires one MPI rank")
    domain = mesh.create_unit_square(MPI.COMM_WORLD, n, n,
                                    diagonal=mesh.DiagonalType.left_right)
    cells = domain.geometry.dofmaps[0]
    points = domain.geometry.x
    original = points.copy()
    if distorted:
        interior = np.all((points[:, :2] > 1e-12) & (points[:, :2] < 1-1e-12), axis=1)
        rng = np.random.default_rng(1729+n)
        points[interior, :2] += rng.uniform(-.18/n, .18/n, size=(interior.sum(), 2))
    def determinants(p):
        a, b = p[cells[:, 1], :2]-p[cells[:, 0], :2], p[cells[:, 2], :2]-p[cells[:, 0], :2]
        return a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]
    before, after = determinants(original), determinants(points)
    if np.any(before*after <= 0):
        raise RuntimeError("Distortion inverts or degenerates a triangle")
    lengths = np.stack([np.linalg.norm(points[cells[:, a], :2]-points[cells[:, b], :2], axis=1)
                        for a,b in ((0,1),(1,2),(2,0))], axis=1)
    quality = 2*np.sqrt(3)*abs(after)/np.sum(lengths**2, axis=1)
    return domain, dict(seed=1729+n, jitter_fraction=.18 if distorted else 0.,
                        cell_count=len(cells), h_max=float(lengths.max()),
                        minimum_quality=float(quality.min()),
                        minimum_area=float(abs(after).min()/2), inverted_cells=0)


def exact_values(points, power, background=1.):
    return background+(np.sin(np.pi*points[:,0])*np.sin(np.pi*points[:,1]))**power


def case(n, profile="smooth", distorted=True, relaxations=(.45,.225), output=None, background=1., initial_fraction=None,
         initial_profile="constant", max_iterations=50000, return_solutions=False, initial_builder=None):
    """Check independently expanded sources with a declared starting-state recipe.

    An optional initial_builder(low, system) supplies a full starting vector.
    It is mutually exclusive with the built-in initial fraction.
    """
    power, scale = {"smooth": (1,1.), "sharp": (4,.1)}[profile]
    domain, geometry = make_domain(n, distorted)
    x = ufl.SpatialCoordinate(domain)
    sx, sy = ufl.sin(np.pi*x[0]), ufl.sin(np.pi*x[1])
    cx, cy = ufl.cos(np.pi*x[0]), ufl.cos(np.pi*x[1])
    fx, fy = sx**power, sy**power
    dfx, dfy = power*np.pi*sx**(power-1)*cx, power*np.pi*sy**(power-1)*cy
    if power == 1:
        ddfx, ddfy = -np.pi**2*sx, -np.pi**2*sy
    else:
        ddfx = power*np.pi**2*((power-1)*sx**(power-2)*cx**2-sx**power)
        ddfy = power*np.pi**2*((power-1)*sy**(power-2)*cy**2-sy**power)
    D, exact = scale*(.03+.04*x[0]+.02*x[1]), background+fx*fy
    velocity = ufl.as_vector((1.,.4))
    source = (1-.04*scale)*dfx*fy+(.4-.02*scale)*fx*dfy-D*(ddfx*fy+fx*ddfy)
    low, baseline, system = graph_solve(domain, velocity, D, source,
        [(lambda p: np.ones(p.shape[1],dtype=bool), exact)], return_system=True)
    original, original_rhs = low.x.array.copy(), system["b"].copy()
    dx = ufl.Measure("dx",domain=domain,metadata={"quadrature_degree":10})
    ds = ufl.Measure("ds",domain=domain,metadata={"quadrature_degree":10})
    normal = ufl.FacetNormal(domain)
    source_total = integral(domain,source*dx)
    source_l1 = integral(domain,abs(source)*dx)
    assembled_source = float(system["b"].sum())
    exact_total = .48 if power == 1 else 0.
    normalization = max(source_l1,1e-30)
    initial = None
    if initial_builder is not None and initial_fraction is not None:
        raise ValueError("Choose an initial builder or an initial fraction")
    if initial_builder is not None:
        initial = initial_builder(low, system)
    if initial_fraction is not None:
        if not 0 < initial_fraction < 1:
            raise ValueError("Use an interior initial fraction strictly between zero and one")
        initial = np.full_like(original, (background+1.)*initial_fraction)
        if initial_profile == "bubble":
            points=low.function_space.tabulate_dof_coordinates()
            initial *= 16*points[:,0]*(1-points[:,0])*points[:,1]*(1-points[:,1])
        elif initial_profile != "constant":
            raise ValueError("initial_profile must be constant or bubble")
        initial[system["fixed"]] = original[system["fixed"]]
    fields, reports = [], []
    for relaxation in relaxations:
        try:
            result, diagnostic = limited_solve(low,system,cfl=relaxation,
                upper_bound=background+1.,acceleration="anderson",source_augmentation=True,
                initial_values=initial,max_iterations=max_iterations)
            advective = integral(domain,result*ufl.dot(velocity,normal)*ds)
            raw_flux = integral(domain,ufl.dot(velocity*result-D*ufl.grad(result),normal)*ds)
            diagnostic.update(status="converged",
                exact_lower_undershoot=max(background-diagnostic["concentration_min"],0.),
                l2_error=float(np.sqrt(integral(domain,(result-exact)**2*dx))),
                raw_boundary_flux=raw_flux,
                raw_flux_normalized_error=abs(raw_flux-exact_total)/normalization,
                numerical_budget_normalized_error=abs(advective+diagnostic["dirichlet_reaction_outward_flux"]-assembled_source)/normalization,
                physical_budget_normalized_error=abs(advective+diagnostic["dirichlet_reaction_outward_flux"]-source_total)/normalization)
            fields.append(result)
            if output:
                out=Path(output)
                out.mkdir(parents=True,exist_ok=True)
                name=f"{profile}-{'jitter' if distorted else 'regular'}-n{n}-w{relaxation:g}"
                if background != 1.:
                    name+=f"-b{background:g}"
                with io.XDMFFile(domain.comm,out/f"{name}.xdmf","w") as f:
                    f.write_mesh(domain)
                    f.write_function(result)
                if relaxation == relaxations[0]:
                    plot_field(result,out/f"{name}.png",profile,n,power,background)
        except (RuntimeError,ValueError) as exc:
            diagnostic=dict(status="failed",cfl=relaxation,error_type=type(exc).__name__,error=str(exc))
            if hasattr(exc, "failure_details"):
                details = dict(exc.failure_details)
                details["coordinates"] = low.function_space.tabulate_dof_coordinates()[details["node"]].tolist()
                diagnostic["failure_details"] = details
        np.testing.assert_array_equal(low.x.array,original)
        np.testing.assert_array_equal(system["b"],original_rhs)
        reports.append(diagnostic)
    difference = (float(np.sqrt(integral(domain,(fields[0]-fields[1])**2*dx)))
                  if len(fields)==2 and len(relaxations)==2 else None)
    report = dict(n=n,profile=profile,power=power,background=background,diffusivity_scale=scale,distorted=distorted,
                initial_fraction=initial_fraction,initial_profile="custom" if initial_builder is not None else initial_profile,
                initial_builder_supplied=initial_builder is not None,max_iterations=max_iterations,geometry=geometry,source_total=source_total,source_l1=source_l1,
                exact_source_total=exact_total,assembled_source=assembled_source,
                source_quadrature_normalized_error=abs(assembled_source-source_total)/normalization,
                exact_source_normalized_error=abs(source_total-exact_total)/normalization,
                low_order=baseline,cases=reports,relaxation_l2_difference=difference)
    return (report,fields) if return_solutions else report


def plot_field(c,path,profile,n,power,background=1.):
    """Show the mesh, actual P1 concentration and nodal error without clipping."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    V=c.function_space
    points=V.tabulate_dof_coordinates()
    tri=mtri.Triangulation(points[:,0],points[:,1],V.dofmap.list)
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout="constrained")
    axes[0].triplot(tri,lw=.25,color=".3")
    axes[0].set_title("Actual mesh")
    for ax,values,title in ((axes[1],c.x.array,"Concentration"),
                           (axes[2],abs(c.x.array-exact_values(points,power,background)),"Absolute nodal error")):
        artist=ax.tripcolor(tri,values,shading="gouraud")
        fig.colorbar(artist,ax=ax)
        ax.set_title(title)
    for ax in axes:
        ax.set(aspect="equal",xlabel="x",ylabel="y")
    fig.suptitle(f"{profile.capitalize()} manufactured source · n={n}")
    fig.savefig(path,dpi=140)
    plt.close(fig)


def study(output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    groups={}
    for profile in ("smooth","sharp"):
        cases=[]
        for n in (16,32,64):
            report=case(n,profile,output=output)
            cases.append(report)
            (output/f"{profile}-n{n}.json").write_text(json.dumps(report,indent=2)+"\n")
            print(profile,n,[(d["status"],d.get("iterations"),d.get("l2_error")) for d in report["cases"]],flush=True)
        rates=[]
        for a,b in zip(cases,cases[1:]):
            if a["cases"][0]["status"]==b["cases"][0]["status"]=="converged":
                rates.append(float(np.log(a["cases"][0]["l2_error"]/b["cases"][0]["l2_error"])/np.log(a["geometry"]["h_max"]/b["geometry"]["h_max"])))
        groups[profile]=dict(cases=cases,h_max_rates=rates)
    zero_background=[case(n,"sharp",background=0.) for n in (16,32,64)]
    (output/"zero-background.json").write_text(json.dumps(zero_background,indent=2)+"\n")
    print("zero-background",[(c["n"],[(d["status"],d.get("error")) for d in c["cases"]]) for c in zero_background],flush=True)
    all_cases=[c for g in groups.values() for c in g["cases"]]
    results=[d for c in all_cases for d in c["cases"]]
    converged=all(d["status"]=="converged" for d in results)
    checks=dict(
        all_converged=converged,
        mesh_quality=all(c["geometry"]["minimum_quality"]>.2 for c in all_cases),
        prescribed_bounds=converged and all(d["concentration_min"]>=-1e-12 and d["concentration_max"]<=2+1e-12 for d in results),
        actual_residual=converged and all(d["relative_nonlinear_residual"]<=1e-10 for d in results),
        refinement=all(len(g["h_max_rates"])==2 and all(r>0 for r in g["h_max_rates"]) and g["h_max_rates"][-1]>1.8 for g in groups.values()),
        relaxation_independence=all(c["relaxation_l2_difference"] is not None and c["relaxation_l2_difference"]<1e-8 for c in all_cases),
        numerical_conservation=converged and all(d["numerical_budget_normalized_error"]<1e-8 and abs(d["conservative_flux_sum"])<1e-12 for d in results),
        source_quadrature=all(g["cases"][-1]["source_quadrature_normalized_error"]<1e-8 and g["cases"][-1]["exact_source_normalized_error"]<1e-8 for g in groups.values()))
    zero_passed=all(d["status"]=="converged" and d["concentration_min"]>=-1e-12 and d["concentration_max"]<=1+1e-12 and d["relative_nonlinear_residual"]<=1e-10 for c in zero_background for d in c["cases"])
    report=dict(groups=groups,checks=checks,scoped_checks_passed=all(checks.values()),
                exact_lower_range_preserved=converged and all(d["exact_lower_undershoot"]<=1e-12 for d in results),
                zero_background=zero_background,zero_background_checks_passed=zero_passed,
                all_tested_cases_passed=all(checks.values()) and zero_passed)
    (output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(checks,indent=2),flush=True)
    if not report["all_tested_cases_passed"]:
        raise RuntimeError("Check scoped results and retained zero-background failures")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="output/verification/advection-diffusion-irregular")
    study(parser.parse_args().output)
