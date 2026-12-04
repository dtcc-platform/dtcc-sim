"""Building/wake transport refinement with frozen mixing-length coefficients."""
import argparse
import json
from pathlib import Path
import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI
from tools.verification.advection_diffusion_obstacle import obstacle_mesh
from tools.verification.advection_diffusion_mixing import prepare_wind
from tools.verification.advection_diffusion_constrained_building import samples,rule
from tools.verification.advection_diffusion_constrained_local import mesh_data,statistics,refine_core,refine_marked,certify_nesting
from tools.verification.advection_diffusion_constrained_wind_local import Locator,restrict_function,SavedField,solve_case,nested_difference,sampled_difference

WAKE_LO=np.array([1.5,.25,0.]);WAKE_HI=np.array([4.5,1.75,1.5])


def wake_mesh(source_mesh):
    """Refine cells whose bounding boxes overlap the fixed building/wake prism."""
    d=mesh_data(source_mesh);v=d['vertices']
    marked=np.flatnonzero(np.all((v.max(axis=1)>WAKE_LO+1e-12)&(v.min(axis=1)<WAKE_HI-1e-12),axis=1)).astype(np.int32)
    refined,audit,links=refine_marked(source_mesh,marked)
    audit.update(region_lo=WAKE_LO.tolist(),region_hi=WAKE_HI.tolist(),marking='positive bounding-box overlap',marked_volume=float(d['volumes'][marked].sum()))
    return refined,audit,links


def mixing_formula(gradient,distance,params):
    """Evaluate the accepted mixing-length scalar coefficient independently."""
    length=.41*(distance+params.wall_offset)
    if params.mixing_length_limit is not None:length=length/(1+length/params.mixing_length_limit)
    floor=max(1e-6*params.friction_velocity/(.41*params.wall_offset),1e-10)
    strain=(gradient+gradient.swapaxes(-1,-2))/2
    return .01+length**2*np.sqrt(2*np.sum(strain*strain,axis=(-2,-1))+floor**2)/.7


def wall_distance_formula(potential,gradient,scale):
    """Evaluate Poisson-potential distance with its prescribed denominator floor."""
    value=np.maximum(potential,0.)
    slope=np.linalg.norm(gradient,axis=-1)
    return 2*value/np.maximum(np.sqrt(slope*slope+2*value)+slope,1e-12*max(scale,1.))


def exact_gradient(function):
    """Represent derivatives of a continuous quadratic field exactly as DG1."""
    degree=function.function_space.ufl_element().degree
    if degree not in (1,2):raise ValueError('Coefficient degree must be one or two')
    shape=function.ufl_shape+(3,)
    V=fem.functionspace(function.function_space.mesh,('DG',degree-1,shape))
    result=fem.Function(V)
    result.interpolate(fem.Expression(ufl.grad(function),V.element.interpolation_points))
    return result


def restrict_mixing(velocity,D,domain,parent,source_domain,params,*,relative_tolerance=0.):
    """Restrict the original closure and audit it using physical polynomial traces."""
    if not np.isfinite(relative_tolerance) or relative_tolerance<0:
        raise ValueError("Relative transfer tolerance must be finite and nonnegative")
    coefficients=list(ufl.algorithms.extract_coefficients(D))
    scalars=[f for f in coefficients if f.ufl_shape==()]
    vectors=[f for f in coefficients if f.ufl_shape==(3,)]
    if len(scalars)!=1 or len(vectors)!=1:raise ValueError('Expected one P2 wall potential and one P2 accepted velocity')
    wall,closure_velocity=scalars[0],vectors[0]
    if wall.function_space.ufl_element().degree!=2 or closure_velocity.function_space.ufl_element().degree!=2:
        raise ValueError('Unexpected closure coefficient degrees')
    np.testing.assert_array_equal(closure_velocity.x.array,velocity.x.array)
    for f in coefficients:
        if not isinstance(f,fem.Function):raise TypeError('Finite-element closure functions required')
    locator=Locator(source_domain)
    replacements={f:restrict_function(f,domain,locator) for f in coefficients+[velocity]}
    target_u=replacements[velocity];target_D=ufl.replace(D,replacements)
    np.testing.assert_array_equal(replacements[closure_velocity].x.array,target_u.x.array)
    source_grad=exact_gradient(closure_velocity)
    potential_grad=exact_gradient(wall)
    scale=float(np.ptp(source_domain.geometry.x,axis=0).max())
    xref,lam,_=rule(6)
    native_grad=samples(ufl.grad(closure_velocity),source_domain,xref).reshape(-1,len(lam),3,3)
    native_wall=samples(wall,source_domain,xref).reshape(-1,len(lam))
    native_wall_grad=samples(ufl.grad(wall),source_domain,xref).reshape(-1,len(lam),3)
    native_distance=wall_distance_formula(native_wall,native_wall_grad,scale)
    native_expected=mixing_formula(native_grad,native_distance,params)
    native_actual=samples(D,source_domain,xref).reshape(native_expected.shape)
    native_error=float(abs(native_actual-native_expected).max())
    if not np.isfinite(native_actual).all() or native_error>1e-10:raise RuntimeError('Independent formula does not reproduce accepted closure')
    target=mesh_data(domain);parent=np.asarray(parent,dtype=np.int32)
    if len(parent)!=len(target['cells']):raise ValueError('Parent map length mismatch')
    actual_u=samples(target_u,domain,xref).reshape(-1,len(lam),3)
    actual_grad=samples(ufl.grad(target_u),domain,xref).reshape(-1,len(lam),3,3)
    actual_D=samples(target_D,domain,xref).reshape(-1,len(lam))
    errors=dict(velocity=0.,velocity_gradient=0.,diffusivity=0.,wall_potential=0.,wall_potential_gradient=0.,native_closure_formula=native_error)
    scales={name:1. for name in errors}
    target_wall=samples(replacements[wall],domain,xref).reshape(-1,len(lam))
    target_wall_grad=samples(ufl.grad(replacements[wall]),domain,xref).reshape(-1,len(lam),3)
    for start in range(0,len(parent),256):
        end=min(start+256,len(parent));vertices=target['vertices'][start:end]
        points=np.einsum('qv,tva->tqa',lam,vertices).reshape(-1,3)
        ids=np.repeat(parent[start:end],len(lam))
        bary=np.einsum('qi,qij->qj',np.c_[np.ones(len(points)),points],locator.inv[ids])
        if bary.min()<-1e-10 or bary.max()>1+1e-10:raise RuntimeError('Invalid parent containment')
        old_u=velocity.eval(points,ids).reshape(-1,len(lam),3)
        old_g=source_grad.eval(points,ids).reshape(-1,len(lam),3,3)
        old_w=wall.eval(points,ids).reshape(-1,len(lam))
        old_wg=potential_grad.eval(points,ids).reshape(-1,len(lam),3)
        distance=wall_distance_formula(old_w,old_wg,scale)
        expected=dict(velocity=old_u,velocity_gradient=old_g,diffusivity=mixing_formula(old_g,distance,params),wall_potential=old_w,wall_potential_gradient=old_wg)
        actual=dict(velocity=actual_u[start:end],velocity_gradient=actual_grad[start:end],diffusivity=actual_D[start:end],wall_potential=target_wall[start:end],wall_potential_gradient=target_wall_grad[start:end])
        for name in expected:
            if not np.isfinite(actual[name]).all() or not np.isfinite(expected[name]).all():raise RuntimeError('Nonfinite coefficient audit')
            errors[name]=max(errors[name],float(abs(actual[name]-expected[name]).max()))
            scales[name]=max(scales[name],float(abs(actual[name]).max()),float(abs(expected[name]).max()))
    if any(error>1e-10+relative_tolerance*scales[name] for name,error in errors.items()):raise RuntimeError(f'Frozen mixing restriction changed coefficients: {errors}; scales: {scales}')
    report=dict(maximum_errors=errors,reference_scales=scales,absolute_tolerance=1e-10,relative_tolerance=relative_tolerance,quadrature_degree=6,target_cells=len(parent),closure_expression_preserved=True,old_gradient_representation='exact DG1 derivative of accepted P2 velocity',mixing_formula='independent Poisson-potential distance; .41*(distance+offset), strain norm, optional Blackadar limit; molecular .01 and Schmidt .7')
    return target_u,target_D,report


def study(output):
    if MPI.COMM_WORLD.size!=1:raise RuntimeError('Serial controlled wake study')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    (output/'summary.json').write_text(json.dumps(dict(status='in_progress',passed=False))+'\n')
    base,_,wind,u=prepare_wind('mixing_length',4,True,output/'wind-replay');D=.01+wind.eddy_viscosity/.7
    checkpoint=Path('output/verification/advection-diffusion-constrained-refinement/n4/accepted-wind.npz')
    with np.load(checkpoint) as old:
        np.testing.assert_array_equal(base.geometry.x,old['coordinates'])
        np.testing.assert_array_equal(u.x.array,old['velocity_coefficients'])
        np.testing.assert_array_equal(u.function_space.tabulate_dof_coordinates(),old['velocity_dof_coordinates'])
        np.testing.assert_array_equal(samples(wind.eddy_viscosity,base,old['quadrature_points']),old['eddy_at_volume_quadrature'])
    coordinates=base.geometry.x.copy()
    originals=[(f,f.x.array.copy()) for f in list(ufl.algorithms.extract_coefficients(D))+[u]]
    (output/'wind-diagnostics.json').write_text(json.dumps(wind.diagnostics,indent=2,default=float)+'\n')
    source,_,source_links=refine_core(base)
    candidate,geometry,links=wake_mesh(source)
    np.savez(output/'wake-links.npz',**links)
    parent=source_links['parent_certified'][links['parent_certified']]
    transfers={};reports={};domains={'wake':candidate}
    velocity,diffusivity,transfer=restrict_mixing(u,D,candidate,parent,base,wind.params)
    transfers['wake']=dict(transfer=transfer,geometry=geometry,statistics=statistics(candidate))
    print('wake geometry and transfer',json.dumps(transfers['wake']),flush=True)
    reports['wake']=solve_case(candidate,velocity,diffusivity,output,'wake',wind.diagnostics)
    (output/'progress.json').write_text(json.dumps(dict(transfers=transfers,reports=reports),indent=2)+'\n')
    reference,_=obstacle_mesh(12)
    parent12,worst,volume=certify_nesting(base,reference)
    np.savez(output/'uniform12-parent.npz',parent=parent12)
    velocity,diffusivity,transfer=restrict_mixing(u,D,reference,parent12,base,wind.params)
    transfers['uniform12']=dict(transfer=transfer,containment=worst,volume=volume)
    print('reference transfer',json.dumps(transfers['uniform12']),flush=True)
    reports['uniform12']=solve_case(reference,velocity,diffusivity,output,'uniform12',wind.diagnostics)
    domains['uniform12']=reference
    np.testing.assert_array_equal(base.geometry.x,coordinates)
    for f,values in originals:np.testing.assert_array_equal(f.x.array,values)
    oldroot=Path('output/verification/advection-diffusion-constrained-wind-local')
    uniform8,_=obstacle_mesh(8)
    source2,_,_=refine_core(source)
    fields={'wake':SavedField(candidate,output/'wake/mixed-state.npz'),'uniform12':SavedField(reference,output/'uniform12/mixed-state.npz'),
        'source-L1':SavedField(source,oldroot/'local-L1/mixed-state.npz'),'source-L2':SavedField(source2,oldroot/'local-L2/mixed-state.npz'),'uniform8':SavedField(uniform8,oldroot/'uniform8/mixed-state.npz')}
    nested=nested_difference(fields['source-L1'],fields['wake'],links['parent_certified'])
    comparisons={}
    for name in ('source-L1','source-L2','uniform8','wake'):
        comparisons[name]=[sampled_difference(fields[name],fields['uniform12'],degree) for degree in (6,10)]
        (output/'comparisons-progress.json').write_text(json.dumps(comparisons,indent=2)+'\n')
        print('comparison',name,json.dumps(comparisons[name]),flush=True)
    sensitivity={n:max(abs(a[k]-b[k])/b[k] for k in ('concentration_l2_difference','flux_l2_difference')) for n,(a,b) in comparisons.items()}
    final=comparisons['wake'][-1];old=comparisons['source-L1'][-1];delta=comparisons['uniform8'][-1]
    with np.load(oldroot/'uniform8/mixed-state.npz') as a:uniform8_dofs=len(a['points'])+len(a['flux'])
    checks=dict(all_solves=all(r['passed'] for r in reports.values()),coefficient_restriction=True,comparison_quadrature=max(sensitivity.values())<.01,
        concentration=final['concentration_relative_l2_difference']<=.05,flux=final['flux_relative_l2_difference']<=.05,
        improves_source_only=all(final[k]<old[k] for k in ('concentration_l2_difference','flux_l2_difference')),
        fewer_cells_than_uniform8=reports['wake']['cells']<70656,
        fewer_dofs_than_uniform8=reports['wake']['concentration_dofs']+reports['wake']['flux_dofs']<uniform8_dofs,
        uniform8_to12_screen=max(delta['concentration_relative_l2_difference'],delta['flux_relative_l2_difference'])<=.05)
    result=dict(status='completed',reports=reports,transfers=transfers,comparisons=comparisons,quadrature_sensitivity=sensitivity,nested_source_to_wake=nested,checks=checks,passed=all(checks.values()),previous_monotonic_failure_retained=True,exact_solution_available=False,wind_recomputed_on_refined_mesh=False,production_solver_changed=False,github_pushed=False)
    (output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='output/verification/advection-diffusion-constrained-wake');a=p.parse_args()
    if not study(a.output)['passed']:raise SystemExit('Wake refinement did not meet all working screens')
