"""Audit saved mixed transport fields and full FE wind without another flow solve."""

import argparse
import json
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial import cKDTree
from dolfinx import fem

from tools.verification.advection_diffusion_obstacle import obstacle_mesh,plot_slices
from tools.verification.advection_diffusion_constrained_building import rule,restore_velocity


def audit(case_dir):
    case_dir=Path(case_dir)
    report=json.loads((case_dir/'summary.json').read_text())
    if not report.get('algebraic_converged'):
        raise ValueError('Audit requires a completed mixed solve')
    domain,_=obstacle_mesh(report['n'])
    with np.load(case_dir/'accepted-wind.npz') as saved_wind,np.load(case_dir/'mixed-state.npz') as state_file:
        state={key:state_file[key] for key in state_file.files}
        np.testing.assert_array_equal(domain.geometry.x,saved_wind['coordinates'])
        velocity=restore_velocity(domain,saved_wind)
        V=fem.functionspace(domain,('Lagrange',1))
        np.testing.assert_array_equal(V.tabulate_dof_coordinates(),state['points'])
        np.testing.assert_array_equal(V.dofmap.list,state['cells'])
        c=fem.Function(V);c.x.array[:]=state['concentration']
        faces=state['faces'];face_ids=state['face_ids'];cells=state['cells'];points=state['points']
        counts=np.bincount(face_ids.ravel(),minlength=len(faces))
        owners=np.full(len(faces),-1)
        for t in range(len(cells)):
            for f in face_ids[t]:
                if owners[f]<0:owners[f]=t
        _,lam,w=rule(8,2)
        inflow=0.;backflow=0.;closed_leak=0.;outlet_trace_error=0.;outlet_advective_norm=0.
        boundary_expressions={}
        for counter,f in enumerate(np.flatnonzero(counts==1)):
            t=int(owners[f]);vertices=faces[f];p=points[vertices]
            normal=np.cross(p[1]-p[0],p[2]-p[0])/2
            if normal@(p.mean(axis=0)-points[cells[t]].mean(axis=0))<0:normal=-normal
            area=np.linalg.norm(normal);normal/=area
            local=[int(np.flatnonzero(cells[t]==v)[0]) for v in vertices]
            bary=np.zeros((len(w),4));bary[:,local]=lam
            key=bary[:,1:].tobytes()
            if key not in boundary_expressions:
                boundary_expressions[key]=fem.Expression(velocity,bary[:,1:])
            b=boundary_expressions[key].eval(domain,np.array([t],dtype=np.int32)).reshape(-1,3)
            if counter%500==0:print('boundary audit',counter,flush=True)
            bn=b@normal;weights=w*2*area;mid=p.mean(axis=0)
            if np.isclose(mid[0],0.):inflow+=float(weights@np.maximum(-bn,0.))
            elif np.isclose(mid[0],6.):
                backflow+=float(weights@np.maximum(-bn,0.))
                qn=lam@state['flux'][3*f:3*f+3]*3/area
                adv=bn*(lam@state['concentration'][vertices])
                outlet_trace_error+=float(weights@(qn-adv)**2)
                outlet_advective_norm+=float(weights@adv**2)
            else:closed_leak+=float(weights@abs(bn))
        print('boundary integrals complete',flush=True)
        with h5py.File(case_dir/'concentration.h5') as h:
            distance,indices=cKDTree(points).query(h['Mesh/mesh/geometry'][:])
            assert distance.max()<1e-13
            np.testing.assert_array_equal(h['Function/concentration/0'][:,0],state['concentration'][indices])
        # The independent numerical flux is not identified with beta*c-D*grad(c).
        xref,body_lam,body_w=rule(report['quadrature_degree'])
        np.testing.assert_array_equal(xref,saved_wind['quadrature_points'])
        eddy=saved_wind['eddy_at_volume_quadrature'].reshape(len(cells),len(body_w))
        volume_velocity=fem.Expression(velocity,xref)
        volume_values=volume_velocity.eval(domain,np.arange(len(cells),dtype=np.int32)).reshape(len(cells),len(body_w),3)
        energy=0.;l2=0.
        for t,cell in enumerate(cells):
            if t%2000==0:print('constitutive audit',t,flush=True)
            p=points[cell];volume=abs(np.linalg.det(p[1:]-p[0]))/6
            grad=np.linalg.inv(np.c_[np.ones(4),p])[1:,:].T
            gradc=state['concentration'][cell]@grad
            value=body_lam@state['concentration'][cell]
            b=volume_values[t]
            q=np.einsum('qv,vai,i->qa',body_lam,state['basis_coefficients'][t],state['flux'][state['flux_ids'][t]])
            D=.01+eddy[t]/.7
            residual=q-value[:,None]*b+D[:,None]*gradc
            norm2=np.sum(residual**2,axis=1)
            energy+=float((body_w*6*volume/D)@norm2)
            l2+=float((body_w*6*volume)@norm2)
        result=dict(inflow_volume_flux=inflow,outlet_backflow_fraction=backflow/max(inflow,1e-30),
            absolute_closed_boundary_wind_leakage=closed_leak,
            outlet_pointwise_trace_l2_defect=float(np.sqrt(outlet_trace_error)),
            outlet_trace_relative_l2_defect=float(np.sqrt(outlet_trace_error/max(outlet_advective_norm,1e-30))),
            constitutive_flux_l2_defect=float(np.sqrt(l2)),weighted_constitutive_energy=energy,
            concentration_export_preserved_exactly=True,inlet_concentration_max=float(abs(state['concentration'][np.isclose(points[:,0],0.)]).max()),
            outlet_condition='P1 facet moments, not pointwise equality',accuracy_reference_available=False)
        result['passed']=bool(result['outlet_backflow_fraction']<1e-8 and closed_leak<1e-8 and result['inlet_concentration_max']<1e-12)
        plot_slices(c,velocity,case_dir/'midheight.png')
    (case_dir/'boundary-and-export-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case_dir');args=parser.parse_args()
    if not audit(args.case_dir)['passed']:raise SystemExit('Boundary audit failed')
