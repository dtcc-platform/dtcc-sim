"""Verify saved wake comparisons with certified exact uniform-mesh integration."""
import argparse
import json
from pathlib import Path
import numpy as np
from tools.verification.advection_diffusion_constrained_refinement import common_refinement_comparison


def summarize(output,exact):
    """Retain the original failed screen and report stronger verified measurements."""
    output=Path(output)
    original=json.loads((output/'summary.json').read_text())
    if original['status']!='completed':raise RuntimeError('Complete the PDE study first')
    certified=bool(exact['coarse_n']==8 and exact['fine_n']==12 and exact['all_parent_cells_certified']
        and exact['maximum_parent_containment_violation']<1e-10 and abs(exact['physical_volume']-23.)<1e-9)
    keys=('concentration_relative_l2_difference','flux_relative_l2_difference')
    certified=certified and all(np.isfinite(exact[k]) and exact[k]>=0 for k in keys)
    checks={k:v for k,v in original['checks'].items() if k not in ('comparison_quadrature','uniform8_to12_screen')}
    checks.update(nonuniform_integration_stable=all(original['quadrature_sensitivity'][n]<.01 for n in ('source-L1','source-L2','wake')),
        exact_uniform_integration_certified=certified,uniform8_to12_screen=all(exact[k]<=.05 for k in keys))
    selected={n:dict(original['comparisons'][n][-1],integration='degree10; degree6/10 sensitivity below1%') for n in ('source-L1','source-L2','wake')}
    selected['uniform8']=exact
    result=dict(checks=checks,passed=all(checks.values()),selected_comparisons=selected,
        original_study_passed=original['passed'],original_failed_checks=[k for k,v in original['checks'].items() if not v],
        original_checks_and_results_unchanged=True,original_quadrature_sensitivity=original['quadrature_sensitivity'],
        thresholds=dict(relative_solution_difference=.05,comparison_sensitivity=.01,parent_containment=1e-10),
        interpretation='Provisional resolution screens with exact uniform reference-change integration; not exact solution errors or observed validation')
    (output/'verified-comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def verify(output):
    output=Path(output)
    old=Path('output/verification/advection-diffusion-constrained-wind-local')
    exact=common_refinement_comparison(old/'uniform8/mixed-state.npz',8,output/'uniform12/mixed-state.npz',12)
    exact['original_quadrature_failure_retained']=True
    (output/'common-uniform8-12.json').write_text(json.dumps(exact,indent=2)+'\n')
    return summarize(output,exact)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='output/verification/advection-diffusion-constrained-wake');args=p.parse_args()
    result=verify(args.output);print(json.dumps(result),flush=True)
    if not result['passed']:raise SystemExit('Saved comparison verification failed')
