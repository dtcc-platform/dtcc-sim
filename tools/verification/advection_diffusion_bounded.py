"""Prescribed-bound and safeguarded-acceleration verification for the serial prototype."""

import argparse
import json
from pathlib import Path

from dolfinx import io, mesh
from mpi4py import MPI
import numpy as np
import ufl

from tools.verification.advection_diffusion_limited import limited_solve, reference
from tools.verification.advection_diffusion_positivity import graph_solve
from tools.verification.advection_diffusion_obstacle import integral
from tools.verification.advection_diffusion_stress import plot_sharp


def section_measures(points, values):
    """Measure the exact P1 section integral on aligned unit-channel planes."""
    integrals = []
    for x in (0., .25, .5, .75, 1.):
        selected = np.flatnonzero(np.isclose(points[:, 0], x))
        selected = selected[np.argsort(points[selected, 1])]
        y, c = points[selected, 1], values[selected]
        integrals.append(float(np.sum(.5*(c[1:]+c[:-1])*np.diff(y))))
    incoming = integrals[0]
    return dict(section_integrals=integrals,
                physical_section_relative_error=max(abs(v-incoming) for v in integrals)/incoming,
                advective_net_outflow=integrals[-1]-incoming,
                incoming_concentration_flux=incoming)


def front(n, diffusivity, relaxations=(.45, .225), acceleration="anderson", output=None,
          source_augmentation=False):
    domain = mesh.create_unit_square(MPI.COMM_WORLD, n, n)
    low, low_diagnostic, system = graph_solve(domain, (1., 0.), diffusivity, 0.,
        [(lambda p: np.isclose(p[0], 0.), lambda p: (p[1] <= .5).astype(float))],
        return_system=True)
    original = low.x.array.copy()
    results, solutions = [], []
    for relaxation in relaxations:
        try:
            c, diagnostic = limited_solve(low, system, cfl=relaxation,
                upper_bound=1., acceleration=acceleration,
                source_augmentation=source_augmentation)
        except RuntimeError as exc:
            results.append(dict(cfl=relaxation, status="failed", error=str(exc)))
            continue
        np.testing.assert_array_equal(low.x.array, original)
        diagnostic.update(status="converged",
            lower_bound_passed=diagnostic["concentration_min"] >= -1e-12,
            upper_bound_passed=diagnostic["concentration_max"] <= 1+1e-12)
        diagnostic.update(section_measures(c.function_space.tabulate_dof_coordinates(), c.x.array))
        diagnostic["numerical_budget_error"] = abs(
            diagnostic["advective_net_outflow"]+diagnostic["inlet_reaction_outward_flux"]
        )/diagnostic["incoming_concentration_flux"]
        results.append(diagnostic)
        solutions.append(c)
        if output:
            out = Path(output)
            out.mkdir(parents=True, exist_ok=True)
            name = f"bounded-d{diffusivity:g}-n{n}-w{relaxation:g}"
            with io.XDMFFile(domain.comm, out/f"{name}.xdmf", "w") as f:
                f.write_mesh(domain)
                f.write_function(c)
            plot_sharp(c, out/f"{name}.png", n)
    difference = None
    if len(solutions) == 2:
        difference = float(np.sqrt(integral(domain, (solutions[0]-solutions[1])**2*ufl.dx)))
    return dict(n=n, diffusivity=diffusivity, acceleration=acceleration,
                low_order=low_diagnostic, cases=results, relaxation_l2_difference=difference)


def study(output):
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("Bounded prototype verification requires one MPI rank")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fronts = []
    for D in (.001, .0001):
        for n in (16, 32):
            r = front(n, D, output=output)
            fronts.append(r)
            (output/f"front-d{D:g}-n{n}.json").write_text(json.dumps(r, indent=2)+"\n")
            print("front", D, n, [(c["status"], c.get("iterations")) for c in r["cases"]], flush=True)
    unaccelerated = front(16, .0001, relaxations=(.45,), acceleration="none")
    linear = reference(8, linear=True, cfl=.45, upper_bound=1., acceleration="anderson")
    source_cap = []
    for n in (8,16,32):
        try:
            capped = reference(n, cfl=.45, upper_bound=2., acceleration="anderson")
            source_cap.append(dict(n=n,status="converged",result=capped))
        except RuntimeError as exc:
            source_cap.append(dict(n=n,status="failed",error=str(exc)))
    smooth = [reference(n, cfl=.45, acceleration="anderson") for n in (8, 16, 32)]
    rates = [float(np.log2(a["l2_error"]/b["l2_error"])) for a,b in zip(smooth,smooth[1:])]
    all_fronts = [c for f in fronts for c in f["cases"]]
    checks = dict(fronts_converged=all(c["status"] == "converged" for c in all_fronts),
        physical_bounds=all(c.get("lower_bound_passed", False) and c.get("upper_bound_passed", False) for c in all_fronts),
        actual_residual=all(c.get("relative_nonlinear_residual", 1.) <= 1e-10 for c in all_fronts),
        physical_section_accuracy=all(c.get("physical_section_relative_error",1.) < .001 for c in all_fronts),
        numerical_budget=all(c.get("numerical_budget_error",1.) < 1e-8 for c in all_fronts),
        relaxation_independence=all(f["relaxation_l2_difference"] is not None and f["relaxation_l2_difference"] < 1e-8 for f in fronts),
        linear_source_balance=bool(linear["l2_error"] < 1e-8),
        smooth_accuracy=all(rate > 1.8 for rate in rates))
    report = dict(fronts=fronts, unaccelerated=unaccelerated, linear=linear,
                  smooth=smooth, rates=rates, checks=checks,
                  scoped_checks_passed=all(checks.values()), source_cap_probe=source_cap)
    report["general_validation_passed"] = report["scoped_checks_passed"] and all(c["status"] == "converged" for c in source_cap)
    (output/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(checks, indent=2))
    if not report["general_validation_passed"]:
        raise RuntimeError("Check the scoped results and the unresolved general source-cap probe")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="output/verification/advection-diffusion-bounded")
    study(parser.parse_args().output)
