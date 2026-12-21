"""Frozen computed-wind transport on source-targeted and uniform meshes."""
import argparse
import json
from pathlib import Path
import numpy as np
import ufl
from dolfinx import fem,geometry as dg
from mpi4py import MPI
from tools.verification.advection_diffusion_obstacle import obstacle_mesh
from tools.verification.advection_diffusion_mixing import prepare_wind
from tools.verification.advection_diffusion_constrained import solve_qp
from tools.verification.advection_diffusion_constrained_building import assemble,finish_case,mumps_solve,rule,samples
from tools.verification.advection_diffusion_constrained_local import mesh_data,statistics,refine_core,certify_nesting


class Locator:
    """Locate points on actual tetrahedra with barycentric containment checks."""
    def __init__(self,domain):
        self.domain=domain;self.data=mesh_data(domain)
        padding=1e-12*max(1.,float(np.ptp(domain.geometry.x,axis=0).max()))
        self.tree=dg.bb_tree(domain,3,padding=padding)
        v=self.data['vertices']
        self.inv=np.linalg.inv(np.concatenate([np.ones(v.shape[:2]+(1,)),v],axis=2))

    def locate(self,points):
        points=np.asarray(points,dtype=float)
        hit=dg.compute_collisions_points(self.tree,points)
        ids=hit.array;owner=np.repeat(np.arange(len(points)),np.diff(hit.offsets))
        bary=np.einsum('qi,qij->qj',np.c_[np.ones(len(owner)),points[owner]],self.inv[ids])
        valid=(bary.min(axis=1)>=-1e-10)&(bary.max(axis=1)<=1+1e-10)
        first=np.full(len(points),len(ids),dtype=int)
        np.minimum.at(first,owner[valid],np.flatnonzero(valid))
        if np.any(first==len(ids)):raise RuntimeError('Point outside physical fluid mesh')
        return ids[first].astype(np.int32)


def restrict_function(function,domain,locator):
    """Restrict a continuous polynomial coefficient without reducing its degree."""
    element=function.function_space.ufl_element()
    if element.discontinuous:raise ValueError('Only continuous coefficient transfer is supported')
    V=fem.functionspace(domain,element)
    result=fem.Function(V,name=function.name)
    def values(x):
        points=np.ascontiguousarray(x.T)
        return function.eval(points,locator.locate(points)).T
    result.interpolate(values)
    return result


def restrict_coefficients(velocity,diffusivity,domain,parent,source_domain):
    """Preserve the accepted closure algebra and its full coefficient functions."""
    locator=Locator(source_domain);replacements={}
    for coefficient in list(ufl.algorithms.extract_coefficients(diffusivity))+[velocity]:
        if coefficient in replacements:continue
        if not isinstance(coefficient,fem.Function):
            raise TypeError('Closure transfer requires finite-element Function coefficients')
        replacements[coefficient]=restrict_function(coefficient,domain,locator)
    u=replacements[velocity];D=ufl.replace(diffusivity,replacements)
    new=mesh_data(domain);_,lam,_=rule(6)
    physical=np.einsum('qv,tva->tqa',lam,new['vertices'])
    reference=np.einsum('tqi,tij->tqj',np.concatenate([np.ones(physical.shape[:2]+(1,)),physical],axis=2),locator.inv[parent])
    if reference.min()<-1e-10:raise RuntimeError('Transferred cell crosses a source coefficient cell')
    actual_u=samples(u,domain,lam[:,1:]).reshape(len(parent),len(lam),3)
    actual_D=samples(D,domain,lam[:,1:]).reshape(len(parent),len(lam))
    actual_grad=samples(ufl.grad(u),domain,lam[:,1:]).reshape(len(parent),len(lam),3,3)
    errors=dict(velocity=0.,diffusivity=0.,velocity_gradient=0.)
    transforms=np.einsum('tvi,tij->tvj',np.concatenate([np.ones(new['vertices'].shape[:2]+(1,)),new['vertices']],axis=2),locator.inv[parent])
    _,representatives,inverse=np.unique(np.round(transforms,11).reshape(len(parent),-1),axis=0,return_index=True,return_inverse=True)
    for group,representative in enumerate(representatives):
        cells=np.flatnonzero(inverse==group);ref=reference[representative,:,1:]
        for name,expression,actual,shape in [('velocity',velocity,actual_u,(3,)),('diffusivity',diffusivity,actual_D,()),('velocity_gradient',ufl.grad(velocity),actual_grad,(3,3))]:
            expected=fem.Expression(expression,ref).eval(source_domain,parent[cells]).reshape((len(cells),len(lam))+shape)
            errors[name]=max(errors[name],float(abs(expected-actual[cells]).max()))
    if max(errors.values())>1e-10:raise RuntimeError(f'Frozen coefficient restriction changed values: {errors}')
    return u,D,dict(maximum_errors=errors,target_cells=len(parent),affine_maps=len(representatives),quadrature_degree=6,closure_expression_preserved=True)


class SavedField(Locator):
    """Evaluate the saved actual P1 concentration and affine BDM1 vector field."""
    def __init__(self,domain,path):
        super().__init__(domain)
        with np.load(path) as a:self.saved={k:a[k] for k in a.files}
        np.testing.assert_array_equal(self.saved['points'],self.data['points'])
        np.testing.assert_array_equal(self.saved['cells'],self.data['cells'])
        self.q=np.einsum('tvai,ti->tva',self.saved['basis_coefficients'],self.saved['flux'][self.saved['flux_ids']])

    def evaluate(self,points,cells=None):
        if cells is None:cells=self.locate(points)
        bary=np.einsum('qi,qij->qj',np.c_[np.ones(len(points)),points],self.inv[cells])
        if bary.min()<-1e-10 or bary.max()>1+1e-10:raise RuntimeError('Invalid field containment')
        return np.einsum('qi,qi->q',bary,self.saved['concentration'][self.saved['cells'][cells]]),np.einsum('qv,qva->qa',bary,self.q[cells])


def nested_difference(coarse,fine,parent):
    """Exactly integrate squared affine differences on certified child cells."""
    vertices=fine.data['vertices'];T=len(vertices)
    c0,q0=coarse.evaluate(vertices.reshape(-1,3),np.repeat(parent,4))
    c0=c0.reshape(T,4);q0=q0.reshape(T,4,3)
    c1=fine.saved['concentration'][fine.saved['cells']];q1=fine.q
    mass=lambda v:float(fine.data['volumes']@((np.sum(v,axis=1)**2+np.sum(v*v,axis=1))/20))
    dc=mass(c1-c0);cn=mass(c1);dq=sum(mass((q1-q0)[:,:,i]) for i in range(3));qn=sum(mass(q1[:,:,i]) for i in range(3))
    return dict(concentration_relative_l2_difference=float(np.sqrt(dc/cn)),flux_relative_l2_difference=float(np.sqrt(dq/qn)),integration='exact affine-square integral on certified nested tetrahedra')


def sampled_difference(first,second,degree):
    """Estimate cross-mesh differences without claiming an exact common mesh."""
    _,lam,w=rule(degree);dc=dq=cn=qn=0.
    for start in range(0,len(second.data['cells']),256):
        v=second.data['vertices'][start:start+256]
        points=np.einsum('qv,tva->tqa',lam,v).reshape(-1,3)
        ids=np.repeat(np.arange(start,start+len(v)),len(w)).astype(np.int32)
        c0,q0=first.evaluate(points);c1,q1=second.evaluate(points,ids)
        weights=(second.data['volumes'][start:start+len(v),None]*6*w).ravel()
        dc+=float(weights@(c1-c0)**2);dq+=float(weights@np.sum((q1-q0)**2,axis=1))
        cn+=float(weights@c1**2);qn+=float(weights@np.sum(q1*q1,axis=1))
    return dict(degree=degree,concentration_l2_difference=float(np.sqrt(dc)),flux_l2_difference=float(np.sqrt(dq)),concentration_relative_l2_difference=float(np.sqrt(dc/cn)),flux_relative_l2_difference=float(np.sqrt(dq/qn)))


def audit_saved(domain,velocity,case):
    """Check saved geometric budgets, boundary moments and exported values."""
    import h5py
    from scipy.spatial import cKDTree
    case=Path(case)
    with np.load(case/'mixed-state.npz') as saved:a={k:saved[k] for k in saved.files}
    points,cells=a['points'],a['cells'];v=points[cells]
    volumes=abs(np.linalg.det(v[:,1:]-v[:,:1]))/6
    gradients=np.linalg.inv(np.concatenate([np.ones(v.shape[:2]+(1,)),v],axis=2))[:,1:,:].transpose(0,2,1)
    q=np.einsum('tvai,ti->tva',a['basis_coefficients'],a['flux'][a['flux_ids']])
    defect=np.einsum('tva,tva->t',q,gradients)*volumes-a['source_cells']
    counts=np.bincount(a['face_ids'].ravel(),minlength=len(a['faces']))
    owners=np.full(len(counts),len(cells),dtype=int)
    np.minimum.at(owners,a['face_ids'].ravel(),np.repeat(np.arange(len(cells)),4))
    _,lam,w=rule(8,2);budget=closed=outlet=backflow=inflow=leak=0.
    for f in np.flatnonzero(counts==1):
        p=points[a['faces'][f]];mid=p.mean(axis=0);t=owners[f]
        normal=np.cross(p[1]-p[0],p[2]-p[0])/2
        if normal@(mid-v[t].mean(axis=0))<0:normal=-normal
        area=np.linalg.norm(normal);normal/=area
        x=lam@p;b=velocity.eval(x,np.full(len(x),t,dtype=np.int32));bn=b@normal
        moments=a['flux'][3*f:3*f+3];budget+=moments.sum()
        if np.isclose(mid[0],0.,atol=1e-10,rtol=0.):
            inflow+=float((2*area*w)@np.maximum(-bn,0.));continue
        if np.isclose(mid[0],6.,atol=1e-10,rtol=0.):
            c=lam@a['concentration'][a['faces'][f]]
            residual=np.einsum('q,qi->i',2*area*w*((lam@moments)*3/area-bn*c),lam)
            outlet=max(outlet,float(abs(residual).max()))
            backflow+=float((2*area*w)@np.maximum(-bn,0.))
        else:
            closed=max(closed,float(abs(moments).max()))
            leak+=float((2*area*w)@abs(bn))
    with h5py.File(case/'concentration.h5') as h:
        distance,ids=cKDTree(points).query(h['Mesh/mesh/geometry'][:])
        if distance.max()>1e-13 or len(np.unique(ids))!=len(ids):raise RuntimeError('Export coordinate mismatch')
        np.testing.assert_array_equal(h['Function/concentration/0'][:,0],a['concentration'][ids])
    result=dict(maximum_cell_error=float(abs(defect).max()),summed_cell_errors=float(abs(defect).sum()),global_budget_error=float(abs(budget-a['source_cells'].sum())),closed_flux_max=closed,outlet_moment_error=outlet,outlet_backflow_fraction=backflow/max(inflow,1e-30),closed_wind_leakage=leak,export_preserved_exactly=True)
    result['passed']=bool(result['maximum_cell_error']<1e-10 and result['summed_cell_errors']<1e-8 and result['global_budget_error']<1e-8 and closed<1e-12 and outlet<1e-10 and result['outlet_backflow_fraction']<1e-8 and leak<1e-8)
    (case/'independent-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['passed']:raise RuntimeError(f'Independent saved-field audit failed: {result}')
    return result


def solve_case(domain,velocity,D,output,name,diagnostics):
    case=Path(output)/name;case.mkdir(parents=True,exist_ok=True)
    (case/'summary.json').write_text(json.dumps(dict(status='in_progress',passed=False))+'\n')
    model=assemble(domain,velocity,D,degree=10)
    N=model['N'];free=np.setdiff1d(np.arange(len(model['g'])),model['fixed'])
    lower=np.full(len(free),-np.inf);upper=np.full(len(free),np.inf);lower[free<N]=0.
    print('QP',name,len(model['cells']),len(free),flush=True)
    z,dual,report=solve_qp(model['H'][free][:,free],model['g'][free],model['constraints'][:,free],model['rhs'],lower,upper,max_iterations=100,linear_solve=mumps_solve,progress=lambda r:print(name,json.dumps(r),flush=True))
    full=np.zeros(len(model['g']));full[free]=z
    report.update(case_name=name,status='completed',linear_solver='MUMPS',frozen_base_wind_n=4)
    report=finish_case(model,full,dual,report,4,case,diagnostics)
    report['independent_audit']=audit_saved(domain,velocity,case)
    (case/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['passed']:raise RuntimeError(f'Numerical acceptance failed: {name}')
    return report


def study(output):
    if MPI.COMM_WORLD.size!=1:raise RuntimeError('Serial frozen-wind study')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    (output/'summary.json').write_text(json.dumps(dict(status='in_progress',passed=False))+'\n')
    base,_,wind,u=prepare_wind('mixing_length',4,True,output/'base');D=.01+wind.eddy_viscosity/.7
    prior=Path('output/verification/advection-diffusion-constrained-refinement/n4')
    with np.load(prior/'accepted-wind.npz') as old:
        np.testing.assert_array_equal(base.geometry.x,old['coordinates'])
        np.testing.assert_array_equal(u.x.array,old['velocity_coefficients'])
        np.testing.assert_array_equal(u.function_space.tabulate_dof_coordinates(),old['velocity_dof_coordinates'])
        np.testing.assert_array_equal(samples(wind.eddy_viscosity,base,old['quadrature_points']),old['eddy_at_volume_quadrature'])
    (output/'wind-diagnostics.json').write_text(json.dumps(wind.diagnostics,indent=2,default=float)+'\n')
    snapshots=[(f,f.x.array.copy()) for f in ufl.algorithms.extract_coefficients(D)]+[(u,u.x.array.copy())]
    baseline=solve_case(base,u,D,output,'base',wind.diagnostics)
    with np.load(prior/'mixed-state.npz') as old,np.load(output/'base/mixed-state.npz') as new:
        np.testing.assert_allclose(old['concentration'],new['concentration'],atol=1e-12,rtol=0.)
    reports={'base':baseline};domains={'base':base};transfers={};parents={};previous=base
    for level in (1,2):
        domain,geometry,links=refine_core(previous);name=f'local-L{level}'
        np.savez(output/f'mesh-links-L{level}.npz',**links)
        parent=links['parent_certified'] if level==1 else parents['local-L1'][links['parent_certified']]
        parents[name]=parent
        velocity,diffusivity,transfer=restrict_coefficients(u,D,domain,parent,base)
        transfers[name]=dict(transfer=transfer,geometry=geometry,statistics=statistics(domain))
        reports[name]=solve_case(domain,velocity,diffusivity,output,name,wind.diagnostics)
        domains[name]=domain;previous=domain
        (output/'progress.json').write_text(json.dumps(dict(reports=reports,transfers=transfers),indent=2)+'\n')
    uniform,_=obstacle_mesh(8);parent,worst,volume=certify_nesting(base,uniform)
    np.savez(output/'uniform-parent.npz',parent=parent)
    velocity,diffusivity,transfer=restrict_coefficients(u,D,uniform,parent,base)
    transfers['uniform8']=dict(transfer=transfer,containment=worst,volume=volume)
    reports['uniform8']=solve_case(uniform,velocity,diffusivity,output,'uniform8',wind.diagnostics)
    domains['uniform8']=uniform;parents['uniform8']=parent
    for f,a in snapshots:np.testing.assert_array_equal(f.x.array,a)
    fields={k:SavedField(v,output/k/'mixed-state.npz') for k,v in domains.items()}
    nested={k:nested_difference(fields['base'],fields[k],parents[k]) for k in parents}
    with np.load(output/'mesh-links-L2.npz') as a:nested['local-L1-to-L2']=nested_difference(fields['local-L1'],fields['local-L2'],a['parent_certified'])
    comparisons={name:[sampled_difference(fields[name],fields['uniform8'],degree) for degree in (6,10)] for name in ('base','local-L1','local-L2')}
    quadrature={name:max(abs(a[key]-b[key])/b[key] for key in ('concentration_l2_difference','flux_l2_difference')) for name,(a,b) in comparisons.items()}
    final=comparisons['local-L2'][-1]
    checks=dict(all_solves=all(r['passed'] for r in reports.values()),frozen_coefficients=True,comparison_quadrature=max(quadrature.values())<.01,
        concentration_screen=final['concentration_relative_l2_difference']<=.05,flux_screen=final['flux_relative_l2_difference']<=.05,
        decreasing=all(comparisons['local-L2'][-1][key]<comparisons['local-L1'][-1][key]<comparisons['base'][-1][key] for key in ('concentration_l2_difference','flux_l2_difference')),
        fewer_cells=reports['local-L2']['cells']<reports['uniform8']['cells'],
        fewer_dofs=reports['local-L2']['concentration_dofs']+reports['local-L2']['flux_dofs']<reports['uniform8']['concentration_dofs']+reports['uniform8']['flux_dofs'])
    result=dict(status='completed',reports=reports,transfers=transfers,nested_comparisons=nested,uniform_comparisons=comparisons,comparison_quadrature_sensitivity=quadrature,checks=checks,passed=all(checks.values()),exact_solution_available=False,wind_recomputed_on_refined_mesh=False,production_solver_changed=False,github_pushed=False)
    (output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='output/verification/advection-diffusion-constrained-wind-local');args=p.parse_args()
    if not study(args.output)['passed']:raise SystemExit('Frozen-wind local refinement did not meet all working screens')
