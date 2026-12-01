"""Serial conservative BDM1/CG1 constrained least-squares research prototype.

The weighted primitive Type-2 functional follows arXiv:1506.06099v2,
equations 4.1--4.5. H(div)-conforming BDM1 fluxes replace the paper's equal-order flux space.
RT0 remains an explicit lower-order comparison.
The stabilized functional in section 4.3 is not implemented.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from dtcc_sim.advection_diffusion._bounded_qp import solve_qp


def coefficients(points, kind, variable_diffusion):
    """Evaluate independently expanded manufactured data in physical coordinates."""
    x,y=points[...,0],points[...,1]
    D=.003+.004*x+.002*y if variable_diffusion else np.full_like(x,.003)
    if kind=="affine":
        exact=x+.4*y
        source=np.full_like(x,1.16-(.004+.4*.002 if variable_diffusion else 0.))
    elif kind=="sharp":
        sx,sy=np.sin(np.pi*x),np.sin(np.pi*y)
        cx,cy=np.cos(np.pi*x),np.cos(np.pi*y)
        fx,fy=sx**4,sy**4
        dfx,dfy=4*np.pi*sx**3*cx,4*np.pi*sy**3*cy
        ddx=4*np.pi**2*(3*sx**2*cx**2-sx**4)
        ddy=4*np.pi**2*(3*sy**2*cy**2-sy**4)
        exact=fx*fy
        source=((.996 if variable_diffusion else 1.)*dfx*fy
                +(.398 if variable_diffusion else .4)*fx*dfy-D*(ddx*fy+fx*ddy))
    elif kind=="emission":
        exact=np.zeros_like(x)
        source=np.exp(-((x-.25)**2+(y-.5)**2)/.1**2)
    else:raise ValueError("Unknown manufactured problem")
    return exact,source,D


def triangle_rule(degree):
    import basix
    q,w=basix.make_quadrature(basix.CellType.triangle,degree)
    return np.c_[1-q.sum(axis=1),q],w


def assemble(points,cells,kind,variable_diffusion,degree=6,flux_space="BDM1"):
    """Assemble physical least-squares residuals and integrated cell balances."""
    points=np.asarray(points)[:,:2]
    cells=np.asarray(cells)
    N,T=len(points),len(cells)
    pairs=np.stack([cells[:,[1,2]],cells[:,[2,0]],cells[:,[0,1]]],axis=1)
    edges,inverse=np.unique(np.sort(pairs.reshape(-1,2),axis=1),axis=0,return_inverse=True)
    ids=inverse.reshape(T,3)
    E=len(edges)
    signs=np.empty((T,3))
    incidence=np.zeros(E,dtype=int)
    for t in range(T):
        for i in range(3):
            e=ids[t,i]
            signs[t,i]=1 if incidence[e]==0 else -1
            incidence[e]+=1
    if np.any(incidence>2):raise ValueError("Nonmanifold flux mesh")
    if flux_space not in ("RT0","BDM1"):raise ValueError("flux_space must be RT0 or BDM1")
    if flux_space=="BDM1":
        # Endpoint normal values times half edge length; their sum is edge flux.
        ids=(2*ids[:,:,None]+np.arange(2)).reshape(T,6)
        signs=np.repeat(signs,2,axis=1)
        incidence=np.repeat(incidence,2)
        E*=2
    F=ids.shape[1]
    basis_coefficients=np.empty((T,3,2,F))
    lam,weights=triangle_rule(degree)
    rows,cols,data=[],[],[]
    g=np.zeros(N+E)
    source_cells=np.zeros(T)
    source_nodes=np.zeros(N)
    areas=np.empty(T)
    beta=np.array([1.,.4])
    for t,cell in enumerate(cells):
        p=points[cell]
        det=np.linalg.det(np.array([p[1]-p[0],p[2]-p[0]]))
        area=abs(det)/2
        areas[t]=area
        gradients=np.linalg.inv(np.c_[np.ones(3),p])[1:,:].T
        x=lam@p
        _,s,D=coefficients(x,kind,variable_diffusion)
        w=weights*abs(det)
        if flux_space=="RT0":
            Q=((p[:,None,:]-p[None,:,:])/(2*area)*signs[t,:,None]).transpose(0,2,1)
        else:
            moments=np.zeros((6,6))
            for i,local_edge in enumerate(((1,2),(2,0),(0,1))):
                endpoints=sorted(local_edge,key=lambda k:cell[k])
                a,b=p[endpoints[0]],p[endpoints[1]]
                tangent=b-a
                normal=np.array([tangent[1],-tangent[0]])
                if normal@((a+b)/2-p[i])<0:normal=-normal
                for k,vertex in enumerate(endpoints):
                    moments[2*i+k,2*vertex:2*vertex+2]=normal/2
            Q=(np.linalg.inv(moments)*signs[t][None,:]).reshape(3,2,6)
        basis_coefficients[t]=Q
        flux_basis=np.einsum('qv,vai->qia',lam,Q)
        constitutive=np.concatenate([D[:,None,None]*gradients[None,:,:]-lam[:,:,None]*beta,flux_basis],axis=1)
        H=np.einsum('q,qia,qja->ij',w/D,constitutive,constitutive)
        # The divergence least-squares term is constant on the equality-feasible set.
        H[3:,3:]+=np.outer(signs[t],signs[t])/area
        integral=float(w@s)
        source_cells[t]=integral
        source_nodes[cell]+=np.einsum('q,qi->i',w*s,lam)
        local=np.r_[cell,N+ids[t]]
        g[N+ids[t]]+=signs[t]*integral/area
        rows.extend(np.repeat(local,3+F))
        cols.extend(np.tile(local,3+F))
        data.extend(H.ravel())
    H=sparse.coo_matrix((data,(rows,cols)),shape=(N+E,N+E)).tocsr()
    B=sparse.coo_matrix((signs.ravel(),(np.repeat(np.arange(T),F),(N+ids).ravel())),shape=(T,N+E)).tocsr()
    return dict(H=H,g=g,B=B,source_cells=source_cells,source_nodes=source_nodes,
                edges=edges,edge_ids=ids,signs=signs,incidence=incidence,areas=areas,
                points=points,cells=cells,N=N,E=E,basis_coefficients=basis_coefficients,flux_space=flux_space)


def reference(n,kind='sharp',distorted=True,variable_diffusion=True,upper_bound=True,degree=6,flux_space='BDM1',initial_active_lower=False):
    from dolfinx import fem
    from tools.verification.advection_diffusion_well_balanced import prepare
    model,low,system,problem=prepare(n,kind,distorted,variable_diffusion)
    source_original=system['b'].copy()
    low_original=low.x.array.copy()
    matrix_original=system['A'].copy()
    points=low.function_space.tabulate_dof_coordinates()
    cells=low.function_space.dofmap.list.copy()
    m=assemble(points,cells,kind,variable_diffusion,degree,flux_space)
    N=m['N']
    source_difference=float(np.max(abs(m['source_nodes']-source_original)))
    if degree==6:np.testing.assert_allclose(m['source_nodes'],source_original,atol=3e-16,rtol=3e-13)
    fixed=np.flatnonzero(system['fixed'])
    free=np.setdiff1d(np.arange(len(m['g'])),fixed)
    z_boundary=np.zeros(len(m['g']))
    z_boundary[fixed]=low.x.array[fixed]
    H=m['H'][free][:,free]
    g=m['g'][free]-m['H'][free][:,fixed]@z_boundary[fixed]
    B=m['B'][:,free]
    rhs=m['source_cells']-m['B'][:,fixed]@z_boundary[fixed]
    lower=np.full(len(free),-np.inf)
    upper=np.full(len(free),np.inf)
    lower[free<N]=0.
    cap=None if kind=='emission' or not upper_bound else (1.4 if kind=='affine' else 1.)
    if cap is not None:upper[free<N]=cap
    start=None
    if initial_active_lower:
        start=np.zeros(len(free),dtype=np.int8)
        start[free<N]=-1
    reduced,multipliers,report=solve_qp(H,g,B,rhs,lower,upper,initial_active=start)
    z=z_boundary.copy()
    z[free]=reduced
    c,q=z[:N],z[N:]
    # Recompute balance from individual outward cell-face integrals.
    face_flux=m['signs']*q[m['edge_ids']]
    cell_defect=face_flux.sum(axis=1)-m['source_cells']
    exterior=m['incidence']==1
    boundary_flux=float(q[exterior].sum())
    high=assemble(points,cells,kind,variable_diffusion,14,flux_space)
    source_l1=0.
    error=0.
    flux_error=0.
    constitutive_error=0.
    lam,w=triangle_rule(14)
    for t,cell in enumerate(cells):
        p=points[cell,:2]
        x=lam@p
        exact,s,D=coefficients(x,kind,variable_diffusion)
        weights=w*2*m['areas'][t]
        value=lam@c[cell]
        source_l1+=float(weights@abs(s))
        if kind!='emission':error+=float(weights@(value-exact)**2)
        gradients=np.linalg.inv(np.c_[np.ones(3),p])[1:,:].T
        gradc=c[cell]@gradients
        qvalues=np.einsum('qv,vai,i->qa',lam,m['basis_coefficients'][t],q[m['edge_ids'][t]])
        constitutive_error+=float(weights@np.sum((qvalues-value[:,None]*[1.,.4]+D[:,None]*gradc)**2,axis=1))
        if kind=='affine':
            qexact=exact[:,None]*[1.,.4]-D[:,None]*[1.,.4]
            flux_error+=float(weights@np.sum((qvalues-qexact)**2,axis=1))
    np.testing.assert_array_equal(system['b'],source_original)
    np.testing.assert_array_equal(low.x.array,low_original)
    assert (system['A']!=matrix_original).nnz==0
    field=fem.Function(low.function_space,name='concentration')
    field.x.array[:]=c
    source_scale=max(source_l1,1e-30)
    # Original single-field Galerkin residual is diagnostic, not this QP's equation.
    original_residual=system['A']@c-source_original
    report.update(n=n,kind=kind,distorted=distorted,variable_diffusion=variable_diffusion,
        declared_upper_bound=cap,quadrature_degree=degree,flux_space=flux_space,
        concentration_min=float(c.min()),concentration_max=float(c.max()),
        physical_bounds_passed=bool(c.min()>=-1e-12 and (cap is None or c.max()<=cap+1e-12)),
        l2_error=None if kind=='emission' else float(np.sqrt(error)),
        affine_flux_l2_error=float(np.sqrt(flux_error)) if kind=='affine' else None,
        constitutive_l2_defect=float(np.sqrt(constitutive_error)),
        maximum_cell_balance_defect=float(abs(cell_defect).max()),
        sum_absolute_cell_defects_normalized=float(abs(cell_defect).sum()/source_scale),
        boundary_outward_flux=boundary_flux,assembled_source_total=float(m['source_cells'].sum()),
        global_budget_normalized_error=float(abs(boundary_flux-m['source_cells'].sum())/source_scale),
        source_quadrature_normalized_error=float(abs(m['source_cells']-high['source_cells']).sum()/source_scale),
        nodal_source_baseline_max_difference=source_difference,
        original_galerkin_relative_residual=float(np.linalg.norm(original_residual[system['free']])/max(np.linalg.norm(system['reduced_rhs']),1e-30)),
        geometry=problem['geometry'],flux_dofs=len(q),concentration_dofs=N,
        production_solver_changed=False,source_modified=False,concentration_clipped=False,
        initial_active_lower=initial_active_lower)
    return report,field,m,q,multipliers


def study(output,flux_space='BDM1'):
    from dolfinx import io
    from tools.verification.advection_diffusion_well_balanced import prepare
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    reports=[]
    for kind,n,distorted,variable in [('affine',8,False,False),('affine',8,True,True),
                                     ('emission',32,True,True),('sharp',16,True,True),
                                     ('sharp',32,True,True),('sharp',64,True,True)]:
        print('constrained reference',kind,n,flush=True)
        r,field,m,q,multipliers=reference(n,kind,distorted,variable,flux_space=flux_space)
        reports.append(r)
        name=f'{kind}-n{n}-j{int(distorted)}-v{int(variable)}'
        (output/f'{name}.json').write_text(json.dumps(r,indent=2)+'\n')
        np.savez(output/f'{name}-state.npz',points=m['points'],cells=m['cells'],
                 concentration=field.x.array,flux=q,edge_ids=m['edge_ids'],signs=m['signs'],
                 edges=m['edges'],source_cells=m['source_cells'],multipliers=multipliers,
                 basis_coefficients=m['basis_coefficients'],incidence=m['incidence'])
        with io.XDMFFile(field.function_space.mesh.comm,output/f'{name}.xdmf','w') as f:
            f.write_mesh(field.function_space.mesh)
            f.write_function(field)
        print(json.dumps(r),flush=True)
    # Keep the coarse quadrature failures visible; they are not accepted controls.
    coarse=[]
    for kind,n in [('emission',16),('sharp',8)]:
        r,_,_,_,_=reference(n,kind,True,True,flux_space=flux_space)
        r['accepted']=False
        r['rejection_reason']='cell-source quadrature error exceeds 1e-8'
        coarse.append(r)
    repeat,repeat_field,_,_,_=reference(32,'sharp',True,True,flux_space=flux_space,initial_active_lower=True)
    saved=np.load(output/'sharp-n32-j1-v1-state.npz')
    agreement=float(abs(repeat_field.x.array-saved['concentration']).max())
    model,_,baseline,_=prepare(32,'sharp',True,True)
    captured=Path('output/verification/advection-diffusion-capacity')
    np.testing.assert_array_equal(model.points,np.load(captured/'state-coordinates.npy'))
    with np.load(captured/'failed-state.npz') as original:
        np.testing.assert_array_equal(baseline['b'],original['source'])
    sparse.save_npz(output/'original-A.npz',baseline['A'])
    np.savez(output/'original-source.npz',source=baseline['b'],points=model.points)
    sharp=[r for r in reports if r['kind']=='sharp']
    rates=[float(np.log(a['l2_error']/b['l2_error'])/np.log(a['geometry']['h_max']/b['geometry']['h_max'])) for a,b in zip(sharp,sharp[1:])]
    checks=dict(kkt=all(r['relative_kkt_residual']<=1e-10 for r in reports),
        bounds=all(r['physical_bounds_passed'] for r in reports),
        conservation=all(r['sum_absolute_cell_defects_normalized']<1e-8 and r['global_budget_normalized_error']<1e-8 for r in reports),
        affine_accuracy=all(r['l2_error']<1e-8 for r in reports if r['kind']=='affine'),
        source_quadrature=all(r['source_quadrature_normalized_error']<1e-8 for r in reports),
        sharp_refinement=len(rates)==2 and all(rate>1.5 for rate in rates),
        independent_active_set_agreement=agreement<1e-8,original_mesh_and_nodal_source_match=True)
    result=dict(cases=reports,coarse_rejected_diagnostics=coarse,independent_active_start=repeat,
        original_n32_active_start_max_difference=agreement,sharp_h_max_rates=rates,checks=checks,passed=all(checks.values()),
        method=f'{flux_space}/CG1 weighted primitive Type2 constrained least squares; paper-inspired adaptation, not stabilized reproduction',
        original_n32_covered=True,original_n64_run=True,production_solver_changed=False,github_pushed=False)
    (output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(checks=checks,rates=rates,passed=result['passed'])),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='output/verification/advection-diffusion-constrained')
    parser.add_argument('--flux-space',choices=['RT0','BDM1'],default='BDM1')
    args=parser.parse_args()
    result=study(args.output,args.flux_space)
    if not result['passed']:raise SystemExit('Constrained prototype does not satisfy all study gates')
