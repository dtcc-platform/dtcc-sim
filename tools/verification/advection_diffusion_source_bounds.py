"""Capped-source refinement and conservation checks for source-aware graph stabilization."""

import argparse
import json
from pathlib import Path

from dolfinx import fem, io
from mpi4py import MPI
import numpy as np
import ufl

from tools.verification.advection_diffusion_limited import reference
from tools.verification.advection_diffusion_bounded import front
from tools.verification.advection_diffusion_obstacle import integral


def source_case(n, output=None):
    reports, fields = [], []
    for relaxation in (.45, .225):
        report, field = reference(n, cfl=relaxation, upper_bound=2.,
            acceleration="anderson", source_augmentation=True, return_solution=True)
        reports.append(report)
        fields.append(field)
        if output:
            output = Path(output)
            output.mkdir(parents=True, exist_ok=True)
            name = f"source-n{n}-w{relaxation:g}"
            with io.XDMFFile(field.function_space.mesh.comm, output/f"{name}.xdmf", "w") as f:
                f.write_mesh(field.function_space.mesh)
                f.write_function(field)
            plot_source(field, output/f"{name}.png", n, relaxation)
    V = fields[0].function_space
    np.testing.assert_array_equal(V.tabulate_dof_coordinates(), fields[1].function_space.tabulate_dof_coordinates())
    np.testing.assert_array_equal(V.dofmap.list, fields[1].function_space.dofmap.list)
    difference = fem.Function(V)
    difference.x.array[:] = fields[0].x.array-fields[1].x.array
    dx = ufl.Measure("dx", domain=V.mesh, metadata={"quadrature_degree": 10})
    return dict(n=n, cases=reports, relaxation_l2_difference=float(np.sqrt(integral(V.mesh, difference**2*dx))))


def plot_source(c, path, n, relaxation):
    """Plot actual P1 nodal values with a midline exact-solution comparison."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    V = c.function_space
    points = V.tabulate_dof_coordinates()
    triangles = mtri.Triangulation(points[:,0],points[:,1],V.dofmap.list)
    fig, axes = plt.subplots(1,2,figsize=(12,4),constrained_layout=True,
                             gridspec_kw={"wspace":.2})
    artist = axes[0].tripcolor(triangles,c.x.array,shading="gouraud",cmap="viridis")
    fig.colorbar(artist,ax=axes[0],label="c")
    axes[0].set(aspect="equal",xlabel="x",ylabel="y",title=f"Capped source · n={n} · ω={relaxation:g}")
    selected=np.flatnonzero(np.isclose(points[:,0],.5))
    selected=selected[np.argsort(points[selected,1])]
    y=points[selected,1]
    axes[1].plot(y,c.x.array[selected],"o-",ms=3,label="P1 nodal values")
    axes[1].plot(y,1+np.sin(np.pi*y),"k--",label="Exact values")
    axes[1].axhline(2.,color="red",ls=":",label="Known upper bound")
    axes[1].set(xlabel="y",ylabel="c",title="Midline profile")
    axes[1].legend(fontsize=8)
    fig.savefig(path,dpi=140)
    plt.close(fig)


def study(output):
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("Source-bound verification requires one MPI rank")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    sources=[]
    for n in (8,16,32,64):
        case=source_case(n,output)
        sources.append(case)
        (output/f"source-n{n}.json").write_text(json.dumps(case,indent=2)+"\n")
        print(n,[(d["iterations"],d["l2_error"],d["source_augmented_edges"]) for d in case["cases"]],flush=True)
    rates=[float(np.log2(a["cases"][0]["l2_error"]/b["cases"][0]["l2_error"])) for a,b in zip(sources,sources[1:])]
    affine=reference(8,linear=True,cfl=.45,upper_bound=1.,acceleration="anderson",source_augmentation=True)
    uncapped=[reference(n,cfl=.45,acceleration="anderson",source_augmentation=True) for n in (8,16,32)]
    front_control=front(16,.0001,source_augmentation=True)
    cases=[d for c in sources for d in c["cases"]]
    checks=dict(bounds=all(d["concentration_min"]>=1-1e-10 and d["concentration_max"]<=2+1e-12 for d in cases),
        actual_residual=all(d["relative_nonlinear_residual"]<=1e-10 for d in cases),
        refinement=all(rate>1.8 for rate in rates),
        relaxation_independence=all(c["relaxation_l2_difference"]<1e-8 for c in sources),
        raw_flux_refinement=all(a["cases"][k]["raw_boundary_relative_error"]>b["cases"][k]["raw_boundary_relative_error"] for a,b in zip(sources,sources[1:]) for k in (0,1)) and all(d["raw_boundary_relative_error"]<.001 for d in sources[-1]["cases"]),
        conservation=all(d["reaction_budget_relative_error"]<1e-8 and abs(d["conservative_flux_sum"])<1e-12 for d in cases),
        affine_source_balance=bool(affine["l2_error"]<1e-8 and affine["relative_nonlinear_residual"]<=1e-10),
        uncapped_accuracy=all(a["l2_error"]/b["l2_error"]>3.5 for a,b in zip(uncapped,uncapped[1:])),
        front_control=all(d["status"]=="converged" and d["lower_bound_passed"] and d["upper_bound_passed"] and d["source_augmented_edges"]==0 and d["relative_nonlinear_residual"]<=1e-10 for d in front_control["cases"]))
    report=dict(sources=sources,rates=rates,affine=affine,uncapped=uncapped,
                front_control=front_control,checks=checks,passed=all(checks.values()))
    (output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(checks,indent=2))
    if not report["passed"]:
        raise RuntimeError("Source-aware graph checks failed; inspect saved results")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="output/verification/advection-diffusion-source-bounds")
    study(parser.parse_args().output)
