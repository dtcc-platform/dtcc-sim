"""Zero-background refinement with independent admissible initial iterates."""

import argparse
import json
from pathlib import Path

from dolfinx import fem
from mpi4py import MPI
import numpy as np
import ufl

from tools.verification.advection_diffusion_irregular import case
from tools.verification.advection_diffusion_obstacle import integral


def compare_starts(n, output=None):
    reports,fields=[],[]
    for fraction in (.25,.75):
        print("start",n,fraction,flush=True)
        report,solutions=case(n,"sharp",background=0.,initial_fraction=fraction,
            relaxations=(.45,),output=Path(output)/f"initial-{fraction:g}" if output else None,
            return_solutions=True)
        reports.append(report)
        fields.append(solutions[0] if solutions else None)
        print("result",n,fraction,[(d["status"],d.get("iterations"),d.get("l2_error"),d.get("error")) for d in report["cases"]],flush=True)
    difference=None
    if all(c is not None for c in fields):
        V=fields[0].function_space
        np.testing.assert_array_equal(V.tabulate_dof_coordinates(),fields[1].function_space.tabulate_dof_coordinates())
        np.testing.assert_array_equal(V.dofmap.list,fields[1].function_space.dofmap.list)
        delta=fem.Function(V)
        delta.x.array[:]=fields[0].x.array-fields[1].x.array
        dx=ufl.Measure("dx",domain=V.mesh,metadata={"quadrature_degree":10})
        difference=float(np.sqrt(integral(V.mesh,delta**2*dx)))
    return dict(n=n,cases=reports,initialization_l2_difference=difference)


def study(output):
    if MPI.COMM_WORLD.size!=1:
        raise RuntimeError("Initialization refinement requires one MPI rank")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    reports=[]
    for n in (16,32,64):
        report=compare_starts(n,output)
        reports.append(report)
        (output/f"n{n}.json").write_text(json.dumps(report,indent=2)+"\n")
        if any(c["cases"][0]["status"]!="converged" for c in report["cases"]):
            break
    cases=[c["cases"][0] for r in reports for c in r["cases"]]
    rates=[]
    for a,b in zip(reports,reports[1:]):
        if a["cases"][0]["cases"][0]["status"]==b["cases"][0]["cases"][0]["status"]=="converged":
            rates.append(float(np.log(a["cases"][0]["cases"][0]["l2_error"]/b["cases"][0]["cases"][0]["l2_error"])
                         /np.log(a["cases"][0]["geometry"]["h_max"]/b["cases"][0]["geometry"]["h_max"])))
    converged=len(reports)==3 and all(c["status"]=="converged" for c in cases)
    checks=dict(all_converged=converged,
        bounds=converged and all(c["concentration_min"]>=-1e-12 and c["concentration_max"]<=1+1e-12 for c in cases),
        actual_residual=converged and all(c["relative_nonlinear_residual"]<=1e-10 for c in cases),
        refinement=len(rates)==2 and all(r>0 for r in rates) and rates[-1]>1.8,
        initialization_independence=converged and all(r["initialization_l2_difference"] is not None and r["initialization_l2_difference"]<1e-8 for r in reports),
        numerical_conservation=converged and all(c["numerical_budget_normalized_error"]<1e-8 and abs(c["conservative_flux_sum"])<1e-12 for c in cases))
    report=dict(meshes=reports,h_max_rates=rates,checks=checks,
                scoped_checks_passed=all(checks.values()),
                relaxation_independence_validated=False,
                material_limit="The full 50000-iteration omega=0.225 n16 control fails; omega=0.45 is explicit, not an automatic fallback")
    (output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(checks,indent=2),flush=True)
    if not report["scoped_checks_passed"]:
        raise RuntimeError("Initialization refinement checks failed; inspect retained results")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="output/verification/advection-diffusion-initialization/refinement")
    study(parser.parse_args().output)
