"""Reproduce the signed-source capacity failure with structured state diagnostics."""

import argparse
import json
from pathlib import Path

from tools.verification.advection_diffusion_irregular import case


def reproduce(output=None):
    result=case(32,"sharp",background=0.,initial_fraction=.25,
                relaxations=(.45,),max_iterations=50000)
    diagnostic=result["cases"][0]
    details=diagnostic.get("failure_details")
    captured=bool(details and details["bound"]=="lower"
        and details["demand"]>0 and details["available_capacity"]==0.
        and max(details["neighbour_values"])<=0.
        and min(details["neighbour_values"])>=-1e-12)
    report=dict(case=result,numerical_case_passed=diagnostic["status"]=="converged",
                failure_capture_passed=captured,
                interpretation="Failure capture verifies the diagnostic, not a converged numerical solution")
    if output is not None:
        out=Path(output)
        out.mkdir(parents=True,exist_ok=True)
        (out/"baseline.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="output/verification/advection-diffusion-capacity")
    report=reproduce(parser.parse_args().output)
    print(json.dumps(report,indent=2))
    if not report["numerical_case_passed"]:
        raise SystemExit("Signed-source case remains unresolved; structured diagnostics saved")
