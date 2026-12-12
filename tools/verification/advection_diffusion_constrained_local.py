"""Geometry-targeted local refinement of the fixed sharp transport reference."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from dolfinx import fem,mesh,geometry as dg
from mpi4py import MPI
from tools.verification.advection_diffusion_obstacle import obstacle_mesh
from tools.verification.advection_diffusion_constrained_refinement import manufactured_on_domain

LO=np.array([.5,.5,0.]);HI=np.array([1.5,1.5,1.])


def mesh_data(domain):
    V=fem.functionspace(domain,('Lagrange',1))
    points=V.tabulate_dof_coordinates();cells=V.dofmap.list.copy()
    vertices=points[cells]
    volumes=abs(np.linalg.det(vertices[:,1:]-vertices[:,:1]))/6
    if not np.isfinite(volumes).all() or np.any(volumes<=0):raise RuntimeError('Invalid tetrahedral geometry')
    return dict(points=points,cells=cells,vertices=vertices,volumes=volumes)


def core_cells(data):
    v=data['vertices']
    cells=np.flatnonzero(np.all((v.max(axis=1)>LO+1e-12)&(v.min(axis=1)<HI-1e-12),axis=1)).astype(np.int32)
    if not np.all(v[cells].min(axis=1)>=LO-1e-12) or not np.all(v[cells].max(axis=1)<=HI+1e-12):
        raise RuntimeError('Target support cuts a mesh cell; aligned support expected')
    if abs(data['volumes'][cells].sum()-1.)>1e-10:raise RuntimeError('Target support volume changed')
    return cells



def exact_exterior_error(data,concentration):
    """Integrate P1 error over the complement of the certified aligned support."""
    core=core_cells(data)
    outside=np.ones(len(data['cells']),dtype=bool);outside[core]=False
    c=concentration[data['cells'][outside]]
    squared=float(data['volumes'][outside]@((c.sum(axis=1)**2+np.sum(c*c,axis=1))/20))
    return float(np.sqrt(squared))


def exterior_audit(domain):
    domain.topology.create_entities(2);domain.topology.create_connectivity(2,3)
    facets=mesh.exterior_facet_indices(domain.topology)
    ids=mesh.entities_to_geometry(domain,2,facets)
    p=domain.geometry.x[ids];mid=p.mean(axis=1)
    areas=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)/2
    close=lambda a,b:np.isclose(a,b,atol=1e-10,rtol=0.)
    box=np.any(close(mid,np.array([0.,0.,0.]))|close(mid,np.array([6.,2.,2.])),axis=1)
    withinx=(mid[:,0]>=2-1e-10)&(mid[:,0]<=3+1e-10)
    withiny=(mid[:,1]>=.5-1e-10)&(mid[:,1]<=1.5+1e-10)
    withinz=(mid[:,2]>=-1e-10)&(mid[:,2]<=1+1e-10)
    building=((close(mid[:,0],2)|close(mid[:,0],3))&withiny&withinz
              |(close(mid[:,1],.5)|close(mid[:,1],1.5))&withinx&withinz
              |close(mid[:,2],1)&withinx&withiny)
    if not np.all(box|building):raise RuntimeError('Refinement exposes a nonphysical interior boundary')
    if abs(areas.sum()-60.)>1e-9 or abs(areas[building].sum()-5.)>1e-9:
        raise RuntimeError('Physical exterior surface area changed')
    return dict(total_exterior_area=float(areas.sum()),building_area=float(areas[building].sum()),
                artificial_exterior_facets=int(np.count_nonzero(~(box|building))))


def statistics(domain):
    d=mesh_data(domain);selected=core_cells(d);v=d['vertices']
    lengths=np.stack([np.linalg.norm(v[:,a]-v[:,b],axis=1) for a,b in ((0,1),(0,2),(0,3),(1,2),(1,3),(2,3))],axis=1)
    quality=12*(3*d['volumes'])**(2/3)/np.sum(lengths**2,axis=1)
    if abs(d['volumes'].sum()-23.)>1e-9:raise RuntimeError('Fluid volume changed')
    return dict(cells=len(v),vertices=len(d['points']),fluid_volume=float(d['volumes'].sum()),core_cells=len(selected),
        core_volume=float(d['volumes'][selected].sum()),global_max_edge=float(lengths.max()),
        core_max_edge=float(lengths[selected].max()),core_median_max_edge=float(np.median(lengths[selected].max(axis=1))),
        minimum_quality=float(quality.min()),**exterior_audit(domain))


def certify_nesting(domain,refined):
    """Certify containment and volume tiling from physical cell vertices."""
    old=mesh_data(domain);new=mesh_data(refined)
    tree=dg.bb_tree(domain,3)
    inv=np.linalg.inv(np.concatenate([np.ones(old['vertices'].shape[:2]+(1,)),old['vertices']],axis=2))
    parent=np.full(len(new['cells']),-1,dtype=np.int32);worst=0.
    for start in range(0,len(parent),2048):
        vertices=new['vertices'][start:start+2048]
        hits=dg.compute_collisions_points(tree,vertices.mean(axis=1))
        ids=hits.array;owner=np.repeat(np.arange(len(vertices)),np.diff(hits.offsets))
        homogeneous=np.concatenate([np.ones(vertices.shape[:2]+(1,)),vertices],axis=2)
        bary=np.einsum('tvi,tij->tvj',homogeneous[owner],inv[ids])
        violation=np.maximum(np.maximum(-bary.min(axis=(1,2)),bary.max(axis=(1,2))-1),0.)
        valid=violation<=1e-10
        first=np.full(len(vertices),len(ids),dtype=int)
        np.minimum.at(first,owner[valid],np.flatnonzero(valid))
        if np.any(first==len(ids)):raise RuntimeError('A refined cell is not contained in an original fluid tetrahedron')
        parent[start:start+len(vertices)]=ids[first]
        worst=max(worst,float(violation[first].max()))
    sums=np.bincount(parent,weights=new['volumes'],minlength=len(old['cells']))
    relative=float(np.max(abs(sums-old['volumes'])/old['volumes']))
    if relative>1e-10:raise RuntimeError('Children do not tile their certified parent volumes')
    return parent,worst,relative


def refine_core(domain):
    """Split target edges and certify nesting from actual physical coordinates."""
    return refine_marked(domain,core_cells(mesh_data(domain)))


def refine_marked(domain,selected):
    """Refine marked cells and retain physical nesting certificates."""
    old=mesh_data(domain)
    selected=np.asarray(selected,dtype=np.int32)
    if not len(selected):raise ValueError("At least one cell must be selected")
    domain.topology.create_entities(1);domain.topology.create_connectivity(3,1)
    edges=mesh.compute_incident_entities(domain.topology,selected,3,1)
    refined,reported,_=mesh.refine(domain,edges,option=mesh.RefinementOption.parent_cell)
    reported=reported.copy()
    new=mesh_data(refined)
    parent,worst,relative=certify_nesting(domain,refined)
    audit=dict(marked_cells=len(selected),marked_edges=len(edges),parent_containment_violation=worst,
        maximum_parent_volume_relative_error=relative,reported_parent_id_mismatch_count=int(np.count_nonzero(parent!=reported)),
        reported_parent_ids_used=False,geometric_parents_certified=True)
    return refined,audit,dict(parent_certified=parent,parent_reported=reported,marked_cells=selected,marked_edges=edges,
        old_points=old['points'],old_cells=old['cells'],new_points=new['points'],new_cells=new['cells'])


def study(output,levels=2):
    if MPI.COMM_WORLD.size!=1:raise RuntimeError('Local reference study requires one MPI rank')
    if levels<1:raise ValueError('Use at least one local refinement level')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    baseline=Path('output/verification/advection-diffusion-constrained-refinement/manufactured-n8')
    reference=json.loads((baseline/'summary.json').read_text())
    with np.load(baseline/'state.npz') as state:
        baseline_dofs=len(state['points'])+len(state['flux'])
    domain,_=obstacle_mesh(4)
    base=statistics(domain);records=[]
    for level in range(1,levels+1):
        domain,certificate,links=refine_core(domain)
        geometry=statistics(domain)
        print('local geometry',level,json.dumps(dict(geometry=geometry,certificate=certificate)),flush=True)
        np.savez(output/f'mesh-links-L{level}.npz',**links)
        start=time.perf_counter()
        r=manufactured_on_domain(domain,output,f'local-L{level}',analytic_exterior=True)
        with np.load(output/f'local-L{level}'/'state.npz') as saved:
            concentration=saved['concentration']
        r['exterior_concentration_l2_error']=exact_exterior_error(mesh_data(domain),concentration)
        r['exterior_error_method']='exact affine-square integral outside certified union-of-cells support'
        r.update(base_n=4,local_levels=level,geometry=geometry,refinement_certificate=certificate,
            solve_and_audit_seconds=time.perf_counter()-start,total_primal_dofs=r['concentration_dofs']+r['flux_dofs'])
        r['checks']=dict(original_numerical_and_physical_gates=r['passed'],
            concentration_target=r['relative_concentration_l2_error']<=.05,
            concentration_better_than_uniform8=r['concentration_l2_error']<reference['concentration_l2_error'],
            flux_better_than_uniform8=r['flux_l2_error']<reference['flux_l2_error'],
            fewer_cells_than_uniform8=r['cells']<reference['cells'],fewer_dofs_than_uniform8=r['total_primal_dofs']<baseline_dofs)
        r['target_met']=all(r['checks'].values())
        (output/f'local-L{level}'/'summary.json').write_text(json.dumps(r,indent=2)+'\n')
        records.append(r)
        print('local result',level,json.dumps(r),flush=True)
    result=dict(base_geometry=base,cases=records,uniform8=reference,uniform8_total_primal_dofs=baseline_dofs,
        concentration_target=.05,passed=records[-1]['target_met'] and all(r['passed'] for r in records),
        source_and_equation_unchanged=True,automatic_error_estimator=False,prior_uniform_accuracy_failures_retained=True,
        production_solver_changed=False,github_pushed=False)
    (output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result



def audit_saved_case(case_dir):
    """Check saved normal fluxes, geometric divergence, outlet moments and exports."""
    import h5py
    from scipy.spatial import cKDTree
    from tools.verification.advection_diffusion_constrained_building import rule
    case_dir=Path(case_dir)
    r=json.loads((case_dir/'summary.json').read_text())
    if not r.get('passed'):raise RuntimeError('Saved solve has not passed its own gates')
    with np.load(case_dir/'state.npz') as saved:data={k:saved[k] for k in saved.files}
    points,cells=data['points'],data['cells'];vertices=points[cells]
    volumes=abs(np.linalg.det(vertices[:,1:]-vertices[:,:1]))/6
    gradients=np.linalg.inv(np.concatenate([np.ones(vertices.shape[:2]+(1,)),vertices],axis=2))[:,1:,:].transpose(0,2,1)
    qcoeff=np.einsum('tvai,ti->tva',data['basis_coefficients'],data['flux'][data['flux_ids']])
    defect=np.einsum('tva,tva->t',qcoeff,gradients)*volumes-data['source_cells']
    local_faces=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])
    faces,inverse,counts=np.unique(np.sort(cells[:,local_faces].reshape(-1,3),axis=1),axis=0,return_inverse=True,return_counts=True)
    if np.any(counts>2):raise RuntimeError('Nonmanifold normal-flux mesh')
    np.testing.assert_array_equal(data['flux_ids'][:,::3]//3,inverse.reshape(-1,4))
    owners=np.full(len(faces),len(cells),dtype=int)
    np.minimum.at(owners,inverse,np.repeat(np.arange(len(cells)),4))
    _,lam,w=rule(6,2)
    budget=0.;closed=0.;outlet_residual=0.
    for f in np.flatnonzero(counts==1):
        face=points[faces[f]];mid=face.mean(axis=0)
        moments=data['flux'][3*f:3*f+3]
        budget+=float(moments.sum())
        if np.isclose(mid[0],0.,atol=1e-10,rtol=0.):continue
        if not np.isclose(mid[0],6.,atol=1e-10,rtol=0.):
            closed=max(closed,float(abs(moments).max()));continue
        normal=np.cross(face[1]-face[0],face[2]-face[0])/2
        if normal@(mid-vertices[owners[f]].mean(axis=0))<0:normal=-normal
        area=np.linalg.norm(normal);normal/=area
        x=lam@face
        beta=np.stack([1+.1*x[:,1]**2,.05*x[:,2]**2,.02*x[:,0]**2],axis=1)
        c=lam@data['concentration'][faces[f]]
        residual=np.einsum('q,qi->i',w*2*area*((lam@moments)*3/area-(beta@normal)*c),lam)
        outlet_residual=max(outlet_residual,float(abs(residual).max()))
    with h5py.File(case_dir/'concentration.h5') as h:
        distance,indices=cKDTree(points).query(h['Mesh/mesh/geometry'][:])
        if distance.max()>1e-13 or len(np.unique(indices))!=len(indices):raise RuntimeError('Export coordinate mapping changed')
        np.testing.assert_array_equal(h['Function/concentration/0'][:,0],data['concentration'][indices])
    result=dict(maximum_geometric_cell_balance_error=float(abs(defect).max()),
        sum_absolute_geometric_cell_errors=float(abs(defect).sum()),
        global_budget_error=abs(budget-float(data['source_cells'].sum())),
        closed_face_moment_max=closed,outlet_moment_residual=outlet_residual,
        concentration_export_preserved_exactly=True)
    result['passed']=bool(result['maximum_geometric_cell_balance_error']<1e-10 and result['global_budget_error']<1e-10 and closed<1e-12 and outlet_residual<1e-10)
    (case_dir/'independent-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='output/verification/advection-diffusion-constrained-local')
    p.add_argument('--levels',type=int,default=2)
    p.add_argument('--mode',choices=['study','audit'],default='study')
    args=p.parse_args()
    if args.mode=='study':r=study(args.output,args.levels)
    else:
        cases=[audit_saved_case(Path(args.output)/f'local-L{i}') for i in range(1,args.levels+1)]
        r=dict(cases=cases,passed=all(c['passed'] for c in cases))
        (Path(args.output)/'independent-audits.json').write_text(json.dumps(r,indent=2)+'\n')
    if not r['passed']:raise SystemExit('Local refinement did not meet all working targets')
