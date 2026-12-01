"""Serial tetrahedral bounded mixed transport with computed wind and closed walls."""

import argparse
import json
import math
from pathlib import Path

from dolfinx import fem,io
from mpi4py import MPI
import numpy as np
from scipy import sparse

from dtcc_sim.advection_diffusion._bounded_qp import solve_qp,mumps_solve
from dtcc_sim.advection_diffusion._bounded_kernel import rule,samples,geometry
from tools.verification.advection_diffusion_mixing import prepare_wind


def restore_velocity(domain,saved):
    """Restore the flow solver's collapsed Taylor--Hood velocity ordering."""
    import basix.ufl
    velocity_element=basix.ufl.element('Lagrange',domain.basix_cell(),2,shape=(3,))
    pressure_element=basix.ufl.element('Lagrange',domain.basix_cell(),1)
    mixed=fem.functionspace(domain,basix.ufl.mixed_element([velocity_element,pressure_element]))
    V,_=mixed.sub(0).collapse()
    np.testing.assert_array_equal(domain.geometry.x,saved['coordinates'])
    if 'velocity_dof_coordinates' in saved:
        np.testing.assert_array_equal(V.tabulate_dof_coordinates(),saved['velocity_dof_coordinates'])
        np.testing.assert_array_equal(V.dofmap.list,saved['velocity_cell_dofs'])
    velocity=fem.Function(V)
    velocity.x.array[:]=saved['velocity_coefficients']
    return velocity


def source_values(points):
    """Unit emission normalized analytically over the box minus the solid cube."""
    center=np.array([1.1,1.,.5]);sigma=.3
    def box(lo,hi):
        return float(np.prod([sigma*np.sqrt(np.pi)/2*(math.erf((hi[i]-center[i])/sigma)-math.erf((lo[i]-center[i])/sigma)) for i in range(3)]))
    normalization=box([0,0,0],[6,2,2])-box([2,.5,0],[3,1.5,1])
    return np.exp(-np.sum((points-center)**2,axis=-1)/sigma**2)/normalization


def assemble(domain,velocity,diffusivity,degree=10,diffusivity_values=None,source_evaluator=source_values,source_degree=None):
    """Use full FE coefficient samples in the mixed objective and outlet moments."""
    V=fem.functionspace(domain,('Lagrange',1))
    points=V.tabulate_dof_coordinates();cells=V.dofmap.list.copy()
    N=len(points);T=len(cells)
    m=geometry(points,cells)
    size=N+3*len(m['faces'])
    xref,lam,w=rule(degree)
    _,source_lam,source_w=rule(source_degree if source_degree is not None else degree)
    beta=samples(velocity,domain,xref).reshape(T,len(w),3)
    D=(samples(diffusivity,domain,xref) if diffusivity_values is None
       else np.array(diffusivity_values,copy=True)).reshape(T,len(w))
    if not np.isfinite(beta).all() or not np.isfinite(D).all() or D.min()<=0:
        raise ValueError('Nonfinite wind or nonpositive diffusivity')
    row=[];col=[];data=[];g=np.zeros(size);source=np.zeros(T)
    for t,cell in enumerate(cells):
        weights=w*6*m['volumes'][t]
        p=points[cell];source[t]=(source_w*6*m['volumes'][t])@source_evaluator(source_lam@p)
        qbasis=np.einsum('qv,vai->qia',lam,m['coeff'][t])
        cbasis=D[t,:,None,None]*m['gradients'][t][None,:,:]-lam[:,:,None]*beta[t,:,None,:]
        residual=np.concatenate([cbasis,qbasis],axis=1)
        H=np.einsum('q,qia,qja->ij',weights/D[t],residual,residual)
        H[4:,4:]+=np.outer(m['signs'][t],m['signs'][t])/m['volumes'][t]
        indices=np.r_[cell,N+m['ids'][t]]
        row.extend(np.repeat(indices,16));col.extend(np.tile(indices,16));data.extend(H.ravel())
        g[N+m['ids'][t]]+=m['signs'][t]*source[t]/m['volumes'][t]
    H=sparse.coo_matrix((data,(row,col)),shape=(size,size)).tocsr()
    B=sparse.coo_matrix((m['signs'].ravel(),(np.repeat(np.arange(T),12),(N+m['ids']).ravel())),shape=(T,size)).tocsr()
    # Inlet concentration is prescribed. Solid/side/top total flux is zero.
    inlet=np.isclose(points[:,0],0.)
    fixed=list(np.flatnonzero(inlet))
    outlet_rows=[];outlet_cols=[];outlet_data=[]
    boundary=np.flatnonzero(m['incidence']==1)
    face_types={};outlet_count=0
    face_x,face_lam,face_w=rule(6,2)
    for f in boundary:
        verts=m['faces'][f];p=points[verts];mid=p.mean(axis=0)
        t=m['owners'][f];k=int(np.flatnonzero(m['face_ids'][t]==f)[0])
        if np.isclose(mid[0],0.):face_types[int(f)]='inlet';continue
        if np.isclose(mid[0],6.):
            face_types[int(f)]='outlet'
            cell=cells[t];local=[int(np.flatnonzero(cell==v)[0]) for v in verts]
            bary=np.zeros((len(face_w),4));bary[:,local]=face_lam
            bsample=fem.Expression(velocity,bary[:,1:]).eval(domain,np.array([t],dtype=np.int32)).reshape(-1,3)
            bn=bsample@m['normals'][t,k]
            weights=face_w*2*m['areas'][t,k]
            adv=np.einsum('q,qi,qj->ij',weights*bn,face_lam,face_lam)
            # Integral q.n*lambda_i = sum_j (1+delta_ij)/4 * endpoint_moment_j.
            mass=(np.ones((3,3))+np.eye(3))/4
            for i in range(3):
                r=3*outlet_count+i
                outlet_rows.extend([r]*6)
                outlet_cols.extend(list(N+3*f+np.arange(3))+list(verts))
                outlet_data.extend(list(mass[i])+list(-adv[i]))
            outlet_count+=1
        else:
            face_types[int(f)]='closed'
            fixed.extend(N+3*f+np.arange(3))
    outlet=sparse.coo_matrix((outlet_data,(outlet_rows,outlet_cols)),shape=(3*outlet_count,size)).tocsr()
    fixed=np.unique(fixed)
    constraints=sparse.vstack([B,outlet],format='csr')
    return dict(V=V,points=points,cells=cells,N=N,H=H,g=g,B=B,source=source,
                constraints=constraints,rhs=np.r_[source,np.zeros(3*outlet_count)],
                fixed=fixed,outlet=outlet,face_types=face_types,geometry=m,
                wind_samples=beta,diffusivity_samples=D,degree=degree)


def run_case(n,output,degree=10,linear_solver="mumps"):
    if MPI.COMM_WORLD.size!=1:raise RuntimeError('Serial constrained building prototype')
    if linear_solver not in ('mumps','superlu'):raise ValueError('Unknown linear solver')
    case_dir=Path(output)/f'n{n}';case_dir.mkdir(parents=True,exist_ok=True)
    try:
        domain,tags,wind,velocity=prepare_wind('mixing_length',n,True,case_dir)
    except RuntimeError as exc:
        report=dict(n=n,passed=False,failed_stage='wind_acceptance',error=str(exc),
                    transport_run=False,acceptance_tolerances_changed=False)
        (case_dir/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)
        return report
    coordinates=domain.geometry.x.copy();wind_values=velocity.x.array.copy()
    reference_points,_,_=rule(degree)
    eddy_values=samples(wind.eddy_viscosity,domain,reference_points).copy()
    np.savez(case_dir/'accepted-wind.npz',velocity_coefficients=wind_values,
        coordinates=coordinates,eddy_at_volume_quadrature=eddy_values,quadrature_points=reference_points,
        velocity_dof_coordinates=velocity.function_space.tabulate_dof_coordinates(),
        velocity_cell_dofs=velocity.function_space.dofmap.list)
    (case_dir/'wind-diagnostics.json').write_text(json.dumps(wind.diagnostics,indent=2,default=float)+'\n')
    diffusivity=.01+wind.eddy_viscosity/.7
    m=assemble(domain,velocity,diffusivity,degree)
    N=m['N'];free=np.setdiff1d(np.arange(len(m['g'])),m['fixed'])
    H=m['H'][free][:,free];B=m['constraints'][:,free]
    lower=np.full(len(free),-np.inf);upper=np.full(len(free),np.inf);lower[free<N]=0.
    print('mixed QP',n,H.shape,B.shape,flush=True)
    try:
        z,dual,report=solve_qp(H,m['g'][free],B,m['rhs'],lower,upper,max_iterations=100,
            linear_solve=mumps_solve if linear_solver=='mumps' else None,
            progress=lambda data:print('mixed progress',n,json.dumps(data),flush=True))
    except RuntimeError as exc:
        report=dict(n=n,passed=False,failed_stage='mixed_QP',error=str(exc),
                    wind_accepted=True,acceptance_tolerances_changed=False)
        (case_dir/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)
        return report
    full=np.zeros(len(m['g']));full[free]=z
    np.testing.assert_array_equal(domain.geometry.x,coordinates)
    np.testing.assert_array_equal(velocity.x.array,wind_values)
    np.testing.assert_array_equal(samples(wind.eddy_viscosity,domain,reference_points),eddy_values)
    report['linear_solver']=linear_solver
    return finish_case(m,full,dual,report,n,case_dir,wind.diagnostics)


def finish_case(m,full,dual,report,n,case_dir,wind_diagnostics):
    """Independently check a mixed candidate and export its unmodified fields."""
    N=m['N']
    case_dir=Path(case_dir)
    c=full[:N];q=full[N:];geom=m['geometry']
    cell_defect=(geom['signs']*q[geom['ids']]).sum(axis=1)-m['source']
    flux={kind:sum(q[3*f:3*f+3].sum() for f,k in m['face_types'].items() if k==kind) for kind in ('inlet','outlet','closed')}
    _,high_lam,high_w=rule(18)
    high_source=np.array([high_w@source_values(high_lam@m['points'][cell])*6*geom['volumes'][t] for t,cell in enumerate(m['cells'])])
    qcoeff=np.einsum('tvai,ti->tva',geom['coeff'],q[geom['ids']])
    div=np.einsum('tva,tva->t',qcoeff,geom['gradients'])
    geometric_defect=div*geom['volumes']-m['source']
    report.update(n=n,quadrature_degree=m['degree'],cells=len(m['cells']),concentration_dofs=N,flux_dofs=len(q),
        concentration_min=float(c.min()),concentration_max=float(c.max()),upper_cap=None,
        source_total=float(m['source'].sum()),analytic_source_total=1.,
        source_integral_error=float(abs(m['source'].sum()-1.)),
        cell_source_quadrature_error=float(abs(m['source']-high_source).sum()),
        maximum_cell_balance_error=float(abs(cell_defect).max()),
        sum_absolute_cell_balance_errors=float(abs(cell_defect).sum()),
        geometric_divergence_balance_error=float(abs(geometric_defect).max()),
        flux_by_boundary=flux,global_budget_error=float(abs(sum(flux.values())-m['source'].sum())),
        maximum_outlet_moment_residual=float(abs(m['outlet']@full).max()),
        closed_wall_normal_flux_max=float(max((abs(q[3*f:3*f+3]).max() for f,k in m['face_types'].items() if k=='closed'),default=0.)),
        wind_stop_reason=wind_diagnostics['stop_reason'],wind_convergence=wind_diagnostics['convergence'],
        velocity_degree=2,
        diffusivity_min=float(m['diffusivity_samples'].min()),diffusivity_max=float(m['diffusivity_samples'].max()),
        full_FE_wind_used=True,wind_and_eddy_and_mesh_unchanged=True,production_solver_changed=False)
    report['checks']=dict(wind_accepted=report['wind_stop_reason']=='converged',positive=bool(c.min()>=-1e-12),
        kkt=report['relative_kkt_residual']<=1e-10,balance=report['relative_balance_residual']<=1e-10,
        source=report['cell_source_quadrature_error']<1e-8 and report['source_integral_error']<1e-8,
        local_conservation=report['sum_absolute_cell_balance_errors']<1e-8,
        global_conservation=report['global_budget_error']<1e-8,
        closed_walls=report['closed_wall_normal_flux_max']<1e-12,
        outlet_moments=report['maximum_outlet_moment_residual']<1e-10,
        geometry_divergence=report['geometric_divergence_balance_error']<1e-10)
    report['passed']=all(report['checks'].values())
    concentration=fem.Function(m['V'],name='concentration');concentration.x.array[:]=c
    with io.XDMFFile(m['V'].mesh.comm,case_dir/'concentration.xdmf','w') as f:
        f.write_mesh(m['V'].mesh);f.write_function(concentration)
    np.savez(case_dir/'mixed-state.npz',points=m['points'],cells=m['cells'],concentration=c,flux=q,
        face_ids=geom['face_ids'],faces=geom['faces'],flux_ids=geom['ids'],signs=geom['signs'],
        basis_coefficients=geom['coeff'],source_cells=m['source'],multipliers=dual)
    (case_dir/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resolutions',type=int,nargs='+',default=[2,4])
    parser.add_argument('--degree',type=int,default=10)
    parser.add_argument('--linear-solver',choices=['mumps','superlu'],default='mumps')
    parser.add_argument('--output',default='output/verification/advection-diffusion-constrained-building')
    args=parser.parse_args();output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    cases=[run_case(n,output,args.degree,args.linear_solver) for n in args.resolutions]
    report=dict(cases=cases,passed=all(r['passed'] for r in cases),production_solver_changed=False,github_pushed=False)
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['passed']:raise SystemExit('Constrained building study failed acceptance')
