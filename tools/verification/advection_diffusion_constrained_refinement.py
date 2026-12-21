"""Independent 3D exact-solution and coupled-field refinement checks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from dolfinx import fem,io,geometry as dg
from scipy import sparse
import ufl

from tools.verification.advection_diffusion_obstacle import obstacle_mesh
from tools.verification.advection_diffusion_constrained_building import assemble,rule,mumps_solve
from tools.verification.advection_diffusion_constrained import solve_qp


def exact_data(points):
    """Compact C3 concentration, smooth coefficients and independently expanded source."""
    p=np.asarray(points)
    t=p-np.array([.5,.5,0.])
    active=np.all((t>0)&(t<1),axis=-1)
    if not np.any(active):
        return np.zeros(p.shape[:-1]),np.zeros_like(p),np.zeros(p.shape[:-1])
    s=np.sin(np.pi*t);c=np.cos(np.pi*t)
    f=s**4
    first=4*np.pi*s**3*c
    second=4*np.pi**2*(3*s**2*c**2-s**4)
    value=np.prod(f,axis=-1)
    grad=np.stack([first[...,i]*f[...,(i+1)%3]*f[...,(i+2)%3] for i in range(3)],axis=-1)
    lap=sum(second[...,i]*f[...,(i+1)%3]*f[...,(i+2)%3] for i in range(3))
    value=np.where(active,value,0.)
    grad=np.where(active[...,None],grad,0.)
    lap=np.where(active,lap,0.)
    beta=np.stack([1+.1*p[...,1]**2,.05*p[...,2]**2,.02*p[...,0]**2],axis=-1)
    D=.03+.002*p[...,0]+.001*p[...,1]+.001*p[...,2]
    source=np.sum((beta-np.array([.002,.001,.001]))*grad,axis=-1)-D*lap
    flux=beta*value[...,None]-D[...,None]*grad
    return value,flux,source



def audit_reference_solution(m,c,q,analytic_exterior=False):
    """Audit the exact profile, optionally integrating its zero exterior exactly."""
    g=m['geometry']
    _,lam,w=rule(20)
    cerror=qerror=source_l1=exterior_cerror=0.
    source_audit=np.zeros(len(m['cells']))
    analytic_cells=0
    for t,cell in enumerate(m['cells']):
        p=m['points'][cell];volume=g['volumes'][t]
        outside=bool(np.any((p.max(axis=0)<=np.array([.5,.5,0.]))|(p.min(axis=0)>=np.array([1.5,1.5,1.]))))
        if analytic_exterior and outside:
            values=c[cell]
            ce=volume*((values.sum())**2+np.sum(values**2))/20
            qvertices=np.einsum('vai,i->va',g['coeff'][t],q[g['ids'][t]])
            qe=volume*(np.sum(qvertices.sum(axis=0)**2)+np.sum(qvertices**2))/20
            analytic_cells+=1
        else:
            weights=w*6*volume
            exact,flux,source=exact_data(lam@p)
            cval=lam@c[cell]
            qval=np.einsum('qv,vai,i->qa',lam,g['coeff'][t],q[g['ids'][t]])
            ce=float(weights@(cval-exact)**2)
            qe=float(weights@np.sum((qval-flux)**2,axis=1))
            source_l1+=float(weights@abs(source));source_audit[t]=weights@source
        cerror+=float(ce);qerror+=float(qe)
        if outside:exterior_cerror+=float(ce)
    return dict(concentration_squared_error=cerror,flux_squared_error=qerror,source_l1=source_l1,
                source_audit=source_audit,bbox_exterior_concentration_squared_error=exterior_cerror,
                analytic_exterior_cells=analytic_cells,error_quadrature_degree=20)


def manufactured(n,output):
    domain,_=obstacle_mesh(n)
    return manufactured_on_domain(domain,output,f'manufactured-n{n}',resolution=n)


def manufactured_on_domain(domain,output,case_name,resolution=None,analytic_exterior=False):
    """Solve the fixed tunnel reference on a supplied conforming serial mesh."""
    if domain.comm.size!=1:raise RuntimeError('Manufactured reference requires one MPI rank')
    n=resolution
    out=Path(output)/case_name;out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(dict(status='in_progress',passed=False))+'\n')
    W=fem.functionspace(domain,('Lagrange',2,(3,)))
    velocity=fem.Function(W)
    x=ufl.SpatialCoordinate(domain)
    velocity.interpolate(fem.Expression(ufl.as_vector((1+.1*x[1]**2,.05*x[2]**2,.02*x[0]**2)),W.element.interpolation_points))
    D=.03+.002*x[0]+.001*x[1]+.001*x[2]
    m=assemble(domain,velocity,D,degree=8,source_evaluator=lambda p:exact_data(p)[2],source_degree=18)
    N=m['N'];free=np.setdiff1d(np.arange(len(m['g'])),m['fixed'])
    H=m['H'][free][:,free];B=m['constraints'][:,free]
    lower=np.full(len(free),-np.inf);upper=np.full(len(free),np.inf)
    lower[free<N]=0.;upper[free<N]=1.
    print('manufactured QP',n,H.shape,flush=True)
    z,dual,r=solve_qp(H,m['g'][free],B,m['rhs'],lower,upper,linear_solve=mumps_solve,
        progress=lambda d:print('manufactured progress',n,json.dumps(d),flush=True))
    full=np.zeros(len(m['g']));full[free]=z
    c,q=full[:N],full[N:];g=m['geometry']
    audit=audit_reference_solution(m,c,q,analytic_exterior)
    cerror,qerror,source_l1=audit['concentration_squared_error'],audit['flux_squared_error'],audit['source_l1']
    source_audit=audit['source_audit']
    defects=(g['signs']*q[g['ids']]).sum(axis=1)-m['source']
    r.update(n=n,case_name=case_name,status='completed',cells=len(m['cells']),
        concentration_dofs=N,flux_dofs=len(q),free_primal_dofs=len(free),constraint_rows=B.shape[0],
        relative_concentration_l2_error=float(np.sqrt(cerror)/np.sqrt((35/128)**3)),
        bbox_exterior_concentration_l2_error=float(np.sqrt(audit['bbox_exterior_concentration_squared_error'])),
        analytic_exterior_audit=analytic_exterior,analytic_exterior_cells=audit['analytic_exterior_cells'],concentration_min=float(c.min()),concentration_max=float(c.max()),
        concentration_l2_error=float(np.sqrt(cerror)),flux_l2_error=float(np.sqrt(qerror)),
        source_quadrature_normalized_error=float(abs(source_audit-m['source']).sum()/source_l1),
        net_source_normalized_error=float(abs(m['source'].sum())/source_l1),
        cell_balance_normalized_error=float(abs(defects).sum()/source_l1),
        boundary_moment_residual=float(abs(m['outlet']@full).max()),
        physical_bounds_passed=bool(c.min()>=-1e-12 and c.max()<=1+1e-12),
        objective_quadrature_degree=8,source_quadrature_degree=18,error_quadrature_degree=20)
    r['passed']=bool(r['physical_bounds_passed'] and r['source_quadrature_normalized_error']<1e-8 and r['cell_balance_normalized_error']<1e-8)
    (out/'summary.json').write_text(json.dumps(r,indent=2)+'\n')
    np.savez(out/'state.npz',points=m['points'],cells=m['cells'],concentration=c,flux=q,flux_ids=g['ids'],basis_coefficients=g['coeff'],source_cells=m['source'])
    field=fem.Function(m['V'],name='concentration');field.x.array[:]=c
    with io.XDMFFile(domain.comm,out/'concentration.xdmf','w') as f:
        f.write_mesh(domain);f.write_function(field)
    print(json.dumps(r),flush=True)
    return r


class Field:
    """Evaluate actual saved P1 and BDM1 functions on their own tetrahedra."""
    def __init__(self,path,n):
        with np.load(path) as s:self.data={k:s[k] for k in s.files}
        self.domain,_=obstacle_mesh(n)
        V=fem.functionspace(self.domain,('Lagrange',1))
        np.testing.assert_array_equal(V.tabulate_dof_coordinates(),self.data['points'])
        np.testing.assert_array_equal(V.dofmap.list,self.data['cells'])
        self.tree=dg.bb_tree(self.domain,3)
        self.dims=np.array([6*n,2*n,2*n])
        centers=self.data['points'][self.data['cells']].mean(axis=1)
        keys=np.ravel_multi_index(np.floor(centers*n).astype(int).T,self.dims)
        unique,counts=np.unique(keys,return_counts=True)
        if not np.all(counts==6):raise ValueError('Expected six native tetrahedra per fluid voxel')
        self.voxels=np.full((int(np.prod(self.dims)),6),-1,dtype=int)
        self.voxels[unique]=np.argsort(keys,kind='stable').reshape(-1,6)
        self.n=n
        p=self.data['points'][self.data['cells']]
        self.inverses=np.linalg.inv(np.concatenate([np.ones((len(p),4,1)),p],axis=2))
        self.qcoeff=np.einsum('tvai,ti->tva',self.data['basis_coefficients'],self.data['flux'][self.data['flux_ids']])

    def locate_reference(self,points):
        candidates=dg.compute_collisions_points(self.tree,points)
        colliding=dg.compute_colliding_cells(self.domain,candidates,points)
        offsets=colliding.offsets
        ids=colliding.array
        owner=np.repeat(np.arange(len(points)),np.diff(offsets))
        bary=np.einsum('qi,qij->qj',np.c_[np.ones(len(owner)),points[owner]],self.inverses[ids])
        valid=(bary.min(axis=1)>=-1e-10)&(bary.max(axis=1)<=1+1e-10)
        first=np.full(len(points),len(ids),dtype=int)
        np.minimum.at(first,owner[valid],np.flatnonzero(valid))
        if np.any(first==len(ids)):raise RuntimeError('Comparison point outside the physical fluid mesh')
        return ids[first]

    def locate(self,points,reference=False):
        points=np.asarray(points)
        if reference:
            cells=self.locate_reference(points)
        else:
            if np.any(points< -1e-12) or np.any(points>np.array([6.,2.,2.])+1e-12):
                raise RuntimeError('Comparison point outside the physical box')
            cube=np.minimum(np.maximum(np.floor(points*self.n).astype(int),0),self.dims-1)
            candidates=self.voxels[np.ravel_multi_index(cube.T,self.dims)]
            valid=candidates>=0
            probe=np.einsum('qi,qkij->qkj',np.c_[np.ones(len(points)),points],self.inverses[np.maximum(candidates,0)])
            valid &= (probe.min(axis=2)>=-1e-12)&(probe.max(axis=2)<=1+1e-12)
            cells=candidates[np.arange(len(points)),valid.argmax(axis=1)].copy()
            # Match the reference trace representative on shared coarse faces.
            chosen=probe[np.arange(len(points)),valid.argmax(axis=1)]
            missing=(valid.sum(axis=1)!=1)|(chosen.min(axis=1)<=1e-10)
            if missing.any():cells[missing]=self.locate_reference(points[missing])
        return cells

    def evaluate(self,points,reference=False):
        points=np.asarray(points)
        cells=self.locate(points,reference)
        lam=np.einsum('qi,qij->qj',np.c_[np.ones(len(points)),points],self.inverses[cells])
        if lam.min()<-1e-10:raise RuntimeError('Invalid barycentric location')
        c=np.einsum('qi,qi->q',lam,self.data['concentration'][self.data['cells'][cells]])
        q=np.einsum('qv,qva->qa',lam,self.qcoeff[cells])
        return c,q


def compare(coarse_path,coarse_n,fine_path,fine_n,degree=6):
    coarse=Field(coarse_path,coarse_n);fine=Field(fine_path,fine_n)
    _,lam,w=rule(degree)
    vertices=fine.data['points'][fine.data['cells']]
    volumes=abs(np.linalg.det(vertices[:,1:]-vertices[:,:1]))/6
    dc=dq=cnorm=qnorm=0.
    for start in range(0,len(vertices),128):
        p=vertices[start:start+128]
        points=np.einsum('qv,tva->tqa',lam,p).reshape(-1,3)
        weights=(volumes[start:start+128,None]*6*w).ravel()
        c0,q0=coarse.evaluate(points);c1,q1=fine.evaluate(points)
        dc+=float(weights@(c1-c0)**2);dq+=float(weights@np.sum((q1-q0)**2,axis=1))
        cnorm+=float(weights@c1**2);qnorm+=float(weights@np.sum(q1**2,axis=1))
    return dict(coarse_n=coarse_n,fine_n=fine_n,quadrature_degree=degree,
        concentration_l2_difference=float(np.sqrt(dc)),flux_l2_difference=float(np.sqrt(dq)),
        concentration_relative_l2_difference=float(np.sqrt(dc/cnorm)),flux_relative_l2_difference=float(np.sqrt(dq/qnorm)))




def same_mesh_difference(m,c0,q0,c1,q1):
    """Integrate two actual P1/BDM1 fields on one identical mesh."""
    _,lam,w=rule(6)
    dc=dq=cnorm=qnorm=0.
    g=m['geometry']
    for t,cell in enumerate(m['cells']):
        weights=w*6*g['volumes'][t]
        a,b=lam@c0[cell],lam@c1[cell]
        qa=np.einsum('qv,vai,i->qa',lam,g['coeff'][t],q0[g['ids'][t]])
        qb=np.einsum('qv,vai,i->qa',lam,g['coeff'][t],q1[g['ids'][t]])
        dc+=float(weights@(b-a)**2);dq+=float(weights@np.sum((qb-qa)**2,axis=1))
        cnorm+=float(weights@b**2);qnorm+=float(weights@np.sum(qb**2,axis=1))
    return dict(concentration_relative_l2_difference=float(np.sqrt(dc/cnorm)),flux_relative_l2_difference=float(np.sqrt(dq/qnorm)))


def quadrature_study(output):
    """Compare two integration orders using one identical accepted wind/closure."""
    from tools.verification.advection_diffusion_mixing import prepare_wind
    from tools.verification.advection_diffusion_constrained_building import finish_case,samples
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    domain,_,wind,velocity=prepare_wind('mixing_length',4,True,output)
    D=.01+wind.eddy_viscosity/.7
    baseline=Path('output/verification/advection-diffusion-constrained-building/n4')
    with np.load(baseline/'accepted-wind.npz') as old:
        np.testing.assert_array_equal(velocity.x.array,old['velocity_coefficients'])
        np.testing.assert_array_equal(velocity.function_space.tabulate_dof_coordinates(),old['velocity_dof_coordinates'])
    states=[];reports=[]
    for degree in (10,14):
        m=assemble(domain,velocity,D,degree)
        N=m['N'];free=np.setdiff1d(np.arange(len(m['g'])),m['fixed'])
        lower=np.full(len(free),-np.inf);upper=np.full(len(free),np.inf);lower[free<N]=0.
        print('quadrature QP',degree,flush=True)
        z,dual,r=solve_qp(m['H'][free][:,free],m['g'][free],m['constraints'][:,free],m['rhs'],lower,upper,
            linear_solve=mumps_solve,progress=lambda d:print('quadrature progress',degree,json.dumps(d),flush=True))
        full=np.zeros(len(m['g']));full[free]=z
        case=output/f'degree-{degree}';case.mkdir(exist_ok=True)
        r['linear_solver']='MUMPS'
        r=finish_case(m,full,dual,r,4,case,wind.diagnostics)
        xref,_,_=rule(degree)
        np.savez(case/'accepted-wind.npz',coordinates=domain.geometry.x,velocity_coefficients=velocity.x.array,
            velocity_dof_coordinates=velocity.function_space.tabulate_dof_coordinates(),velocity_cell_dofs=velocity.function_space.dofmap.list,
            quadrature_points=xref,eddy_at_volume_quadrature=samples(wind.eddy_viscosity,domain,xref))
        states.append((full[:N].copy(),full[N:].copy()));reports.append(r)
    delta=same_mesh_difference(m,*states[0],*states[1])
    with np.load(baseline/'mixed-state.npz') as old:
        baseline_difference=float(abs(states[0][0]-old['concentration']).max())
    result=dict(cases=reports,comparison=delta,baseline_n4_max_difference=baseline_difference,
        threshold=.01,passed=all(r['passed'] for r in reports) and baseline_difference<1e-8 and all(v<.01 for v in delta.values()))
    (output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return result




def comparison_pair(output,a,b):
    output=Path(output)
    paths=[output/f'n{n}'/'mixed-state.npz' for n in (a,b)]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    hashes['comparison_code']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cache=output/f'comparison-n{a}-n{b}.json'
    if cache.exists():
        saved=json.loads(cache.read_text())
        if saved.get('input_hashes')==hashes:return saved
    pair=[]
    for degree in (6,10):
        print('compare coupled fields',a,b,degree,flush=True)
        r=compare(paths[0],a,paths[1],b,degree)
        pair.append(r);print(json.dumps(r),flush=True)
    sensitivity={key:abs(pair[1][key]-pair[0][key])/max(pair[1][key],1e-30)
                 for key in ('concentration_l2_difference','flux_l2_difference')}
    result=dict(norms=pair,integration_relative_changes=sensitivity,input_hashes=hashes)
    cache.write_text(json.dumps(result,indent=2)+'\n')
    return result


def coupled_comparison(output):
    """Screen mesh sensitivity and separately check the norm integration order."""
    output=Path(output)
    cases=[json.loads((output/f'n{n}'/'summary.json').read_text()) for n in (4,6,8)]
    if not all(c['passed'] for c in cases):raise RuntimeError('An input coupled solve failed its own gates')
    results=[comparison_pair(output,a,b) for a,b in ((4,6),(6,8))]
    fine=[r['norms'][-1] for r in results]
    checks=dict(input_solve_acceptance=all(c['passed'] for c in cases),
        concentration_difference_decreases=fine[1]['concentration_l2_difference']<fine[0]['concentration_l2_difference'],
        flux_difference_decreases=fine[1]['flux_l2_difference']<fine[0]['flux_l2_difference'],
        finest_concentration_change=fine[-1]['concentration_relative_l2_difference']<.05,
        finest_flux_change=fine[-1]['flux_relative_l2_difference']<.05,
        comparison_quadrature=all(all(v<.01 for v in r['integration_relative_changes'].values()) for r in results))
    result=dict(comparisons=results,checks=checks,passed=all(checks.values()),
        relative_mesh_change_target=.05,comparison_quadrature_target=.01,
        exact_coupled_solution_available=False)
    (output/'coupled-comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return result



def interpolation_study(output,resolutions=(2,4,6)):
    """Distinguish nodal interpolation error from the computed method's error."""
    output=Path(output);results=[]
    _,lam,w=rule(20)
    for n in resolutions:
        path=output/f'manufactured-n{n}'
        with np.load(path/'state.npz') as saved:
            points=saved['points'];cells=saved['cells']
        exact_nodes=exact_data(points)[0]
        error=norm=0.
        for cell in cells:
            p=points[cell];weights=w*abs(np.linalg.det(p[1:]-p[0]))
            exact=exact_data(lam@p)[0]
            interpolated=lam@exact_nodes[cell]
            error+=float(weights@(interpolated-exact)**2);norm+=float(weights@exact**2)
        r=json.loads((path/'summary.json').read_text())
        results.append(dict(n=n,nodal_interpolant_l2_error=float(np.sqrt(error)),
            numerical_l2_error=r['concentration_l2_error'],exact_concentration_l2_norm=float(np.sqrt(norm)),
            numerical_relative_l2_error=float(r['concentration_l2_error']/np.sqrt(norm))))
    (output/'interpolation-summary.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results),flush=True)
    return dict(cases=results,passed=True,interpretation_only=True)



def manufactured_summary(output,resolutions):
    if len(resolutions)<3 or any(b<=a for a,b in zip(resolutions,resolutions[1:])):
        raise ValueError('Use at least three increasing resolutions for accuracy acceptance')
    output=Path(output)
    cases=[json.loads((output/f'manufactured-n{n}'/'summary.json').read_text()) for n in resolutions]
    rates={key:[float(np.log(a[key]/b[key])/np.log(b['n']/a['n'])) for a,b in zip(cases,cases[1:])] for key in ('concentration_l2_error','flux_l2_error')}
    result=dict(cases=cases,rates=rates,passed=all(c['passed'] for c in cases) and all(v>1.5 for v in rates['concentration_l2_error']) and all(v>.8 for v in rates['flux_l2_error']))
    (output/'manufactured-summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(rates=rates,passed=result['passed'])),flush=True)
    return result



def common_refinement_comparison(coarse_path,coarse_n,fine_path,fine_n):
    """Certify parent containment and exactly integrate affine-field differences."""
    from math import lcm
    coarse=Field(coarse_path,coarse_n);fine=Field(fine_path,fine_n)
    integration_n=lcm(coarse_n,fine_n)
    domain,_=obstacle_mesh(integration_n)
    V=fem.functionspace(domain,('Lagrange',1))
    points=V.tabulate_dof_coordinates();cells=V.dofmap.list
    totals=np.zeros(4);volume=0.;violation=0.
    for start in range(0,len(cells),2048):
        vertices=points[cells[start:start+2048]]
        centers=vertices.mean(axis=1)
        volumes=abs(np.linalg.det(vertices[:,1:]-vertices[:,:1]))/6
        if np.any(volumes<=0):raise RuntimeError('Degenerate integration tetrahedron')
        sampled=[]
        for field in (coarse,fine):
            parent=field.locate(centers)
            bary=np.einsum('tvi,tij->tvj',np.concatenate([np.ones(vertices.shape[:2]+(1,)),vertices],axis=2),field.inverses[parent])
            local_violation=max(float(-bary.min()),float(bary.max()-1.),0.)
            violation=max(violation,local_violation)
            if local_violation>1e-10:
                raise RuntimeError('Integration tetrahedron crosses an original element face; exact integration is not certified')
            c=np.einsum('tvi,ti->tv',bary,field.data['concentration'][field.data['cells'][parent]])
            q=np.einsum('tvi,tia->tva',bary,field.qcoeff[parent])
            sampled.append((c,q))
        c0,q0=sampled[0];c1,q1=sampled[1]
        dc,dq=c1-c0,q1-q0
        def scalar_square(a):return (np.sum(a,axis=1)**2+np.sum(a*a,axis=1))/20
        def vector_square(a):return (np.sum(np.sum(a,axis=1)**2,axis=1)+np.sum(a*a,axis=(1,2)))/20
        totals += [volumes@scalar_square(dc),volumes@vector_square(dq),volumes@scalar_square(c1),volumes@vector_square(q1)]
        volume+=float(volumes.sum())
        if start%131072==0:print('certified common integration',coarse_n,fine_n,start,len(cells),flush=True)
    if abs(volume-23.)>1e-9:raise RuntimeError('Common integration mesh does not cover the fluid volume')
    return dict(coarse_n=coarse_n,fine_n=fine_n,integration_n=integration_n,integration_cells=len(cells),
        physical_volume=volume,maximum_parent_containment_violation=violation,all_parent_cells_certified=True,
        concentration_l2_difference=float(np.sqrt(totals[0])),flux_l2_difference=float(np.sqrt(totals[1])),
        concentration_relative_l2_difference=float(np.sqrt(totals[0]/totals[2])),flux_relative_l2_difference=float(np.sqrt(totals[1]/totals[3])),
        integration_method='Exact tetrahedral P1 mass formula after parent-containment certification; no quadrature norm estimate')


def common_refinement_study(output):
    output=Path(output);results=[]
    for a,b in ((4,6),(6,8)):
        r=common_refinement_comparison(output/f'n{a}'/'mixed-state.npz',a,output/f'n{b}'/'mixed-state.npz',b)
        results.append(r)
        (output/f'common-comparison-n{a}-n{b}.json').write_text(json.dumps(r,indent=2)+'\n')
        print(json.dumps(r),flush=True)
    checks=dict(concentration_difference_decreases=results[1]['concentration_l2_difference']<results[0]['concentration_l2_difference'],
        flux_difference_decreases=results[1]['flux_l2_difference']<results[0]['flux_l2_difference'],
        finest_concentration_change=results[-1]['concentration_relative_l2_difference']<.05,
        finest_flux_change=results[-1]['flux_relative_l2_difference']<.05,
        exact_parent_containment=all(r['all_parent_cells_certified'] for r in results))
    result=dict(comparisons=results,checks=checks,passed=all(checks.values()),relative_mesh_change_target=.05,
        original_quadrature_comparison_retained=True,exact_coupled_solution_available=False)
    (output/'common-comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['manufactured','quadrature','compare','interpolation','pair','common'],default='manufactured')
    parser.add_argument('--resolutions',type=int,nargs='+',default=[2,4,6])
    parser.add_argument('--output',default='output/verification/advection-diffusion-constrained-refinement')
    args=parser.parse_args();output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    if args.mode=='quadrature':result=quadrature_study(output/'quadrature')
    elif args.mode=='compare':result=coupled_comparison(output)
    elif args.mode=='common':result=common_refinement_study(output)
    elif args.mode=='pair':
        if len(args.resolutions)!=2:raise ValueError('Pair comparison needs two resolutions')
        r=comparison_pair(output,*args.resolutions);result=dict(pair=r,passed=all(v<.01 for v in r['integration_relative_changes'].values()))
    elif args.mode=='interpolation':result=interpolation_study(output,args.resolutions)
    else:
        cases=[manufactured(n,output) for n in args.resolutions]
        result=manufactured_summary(output,args.resolutions)
    if not result['passed']:raise SystemExit('Refinement study failed its stated gates')
