"""Serial source-balanced scalar reference experiment with continuous algebraic residuals."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


class BalancedReference:
    """Balance nodal source fluxes and limit corrected convective bar states."""

    def __init__(self,A,C,b,points,cells,fixed,nodal_source,velocity,h):
        self.A,self.C,self.b=A,C,b.copy()
        self.D=(A-C).tocsr()
        self.fixed=fixed.copy()
        self.free=np.flatnonzero(~fixed)
        self.constrained=np.flatnonzero(fixed)
        self.points=points
        self.n=len(b)
        velocity=np.asarray(velocity,dtype=float)
        speed=np.linalg.norm(velocity)
        if velocity.shape!=(2,) or speed==0 or points.shape[1]<2 or cells.shape[1]!=3:
            raise ValueError("Reference experiment requires a nonzero constant XY velocity")
        edges=np.vstack((cells[:,[0,1]],cells[:,[1,2]],cells[:,[2,0]]))
        edges=np.unique(np.sort(edges,axis=1),axis=0)
        self.i,self.j=edges[:,0],edges[:,1]
        self.e=len(edges)
        self.I,self.J=np.r_[self.i,self.j],np.r_[self.j,self.i]
        cij=np.asarray(C[self.i,self.j]).ravel()
        cji=np.asarray(C[self.j,self.i]).ravel()
        self.d=np.maximum(np.maximum(abs(cij),abs(cji)),1e-12*speed*h)
        self.dd=np.r_[self.d,self.d]
        self.cc=np.r_[cij,cji]
        self.ac=np.bincount(self.I,weights=2*self.dd,minlength=self.n)
        if np.any(self.ac<=0):
            raise ValueError("Reference graph has an isolated vertex")
        self.shift=self.b/self.ac
        self.P=(nodal_source[self.i]+nodal_source[self.j])*(
            (points[self.i,:2]-points[self.j,:2])@velocity)/(4*speed**2)
        self.PP=np.r_[self.P,-self.P]
        self.ghost_a=self.I.copy()
        self.ghost_b=self.I.copy()
        self.lambda_a=np.zeros(2*self.e)
        self.lambda_b=np.zeros(2*self.e)
        incident=[[] for _ in range(self.n)]
        for cell in cells:
            for vertex in cell:incident[vertex].append(cell)
        for position,(i,j) in enumerate(zip(self.I,self.J)):
            if fixed[i]:continue
            direction=points[i,:2]-points[j,:2]
            for cell in incident[i]:
                a_vertex,b_vertex=cell[cell!=i]
                va,vb=points[a_vertex,:2]-points[i,:2],points[b_vertex,:2]-points[i,:2]
                determinant=va[0]*vb[1]-va[1]*vb[0]
                la=(direction[0]*vb[1]-direction[1]*vb[0])/determinant
                lb=(va[0]*direction[1]-va[1]*direction[0])/determinant
                tolerance=1e-12*max(1.,abs(la),abs(lb))
                if min(la,lb)>=-tolerance:
                    self.ghost_a[position],self.ghost_b[position]=a_vertex,b_vertex
                    self.lambda_a[position],self.lambda_b[position]=la,lb
                    break
            else:
                raise ValueError("Opposite reconstruction ray has no incident cell; use full Dirichlet boundary data")
        self.source_nonnegative=bool(np.all(self.b[self.free]>=0.))
        off=self.D.copy()
        off.setdiag(0.)
        off.eliminate_zeros()
        tolerance=100*np.finfo(float).eps*max(abs(self.D.diagonal()).max(),1e-30)
        self.diffusion_diagnostics=dict(
            maximum_offdiagonal=float(off.data.max(initial=0.)),
            positive_offdiagonal_count=int(np.count_nonzero(off.data>tolerance)),
            sign_tolerance=float(tolerance),
            nonpositive_offdiagonals=bool(np.all(off.data<=tolerance)))
        from scipy.sparse.csgraph import connected_components
        negative=(off < -tolerance).astype(bool)
        _,labels=connected_components(negative+negative.T,directed=False)
        touches=np.bincount(labels,weights=self.fixed.astype(int))
        self.diffusion_diagnostics["diffusion_components_reach_boundary"]=bool(
            np.all(touches[labels[self.free]]>0))

    def divergence(self,flux):
        return (np.bincount(self.i,weights=flux,minlength=self.n)
                -np.bincount(self.j,weights=flux,minlength=self.n))

    def evaluate(self,u):
        if np.shape(u)!=(self.n,) or not np.isfinite(u).all():
            raise ValueError("Reference residual requires a finite full scalar vector")
        I,J=self.I,self.J
        bar=.5*(u[I]+u[J])-self.cc*(u[J]-u[I])/(2*self.dd)
        ghost_delta=(self.lambda_a*(u[self.ghost_a]-u[I])
                     +self.lambda_b*(u[self.ghost_b]-u[I]))
        qplus=np.maximum(.5*ghost_delta,np.maximum(u[I],u[J])-bar-self.shift[I])
        qminus=np.minimum(.5*ghost_delta,np.minimum(u[I],u[J])-bar-self.shift[I])
        ratio=np.ones(2*self.e)
        positive=(self.b[I]<=0)&(self.PP>0)&(self.PP>qplus)
        negative=(self.b[I]>=0)&(self.PP<0)&(self.PP<qminus)
        np.divide(qplus,self.PP,out=ratio,where=positive)
        np.divide(qminus,self.PP,out=ratio,where=negative)
        ratio=np.minimum(1.,np.maximum(0.,ratio))
        ratio[self.fixed[I]]=1.
        balancing=np.minimum(ratio[:self.e],ratio[self.e:])*self.P
        source_bar=bar+np.r_[balancing,-balancing]+self.shift[I]
        lower=np.full(self.n,np.inf)
        upper=np.full(self.n,-np.inf)
        np.minimum.at(lower,I,source_bar)
        np.maximum.at(upper,I,source_bar)
        i,j,d=self.i,self.j,self.d
        raw=d*(u[i]-u[j])-2*d*balancing
        upper_i=2*d*(upper[i]-source_bar[:self.e])
        lower_i=2*d*(source_bar[:self.e]-lower[i])
        upper_j=2*d*(upper[j]-source_bar[self.e:])
        lower_j=2*d*(source_bar[self.e:]-lower[j])
        upper_i[self.fixed[i]]=lower_i[self.fixed[i]]=np.inf
        upper_j[self.fixed[j]]=lower_j[self.fixed[j]]=np.inf
        limited=np.where(raw>0,np.minimum(raw,np.minimum(upper_i,lower_j)),
                         np.maximum(raw,np.maximum(-lower_i,-upper_j)))
        limited[self.fixed[i]&self.fixed[j]]=raw[self.fixed[i]&self.fixed[j]]
        correction=raw-limited
        beta=np.zeros(self.e)
        np.divide(correction,raw,out=beta,where=raw!=0)
        beta=np.minimum(1.,np.maximum(0.,beta))
        residual=self.A@u+self.divergence(correction)-self.b
        bar_residual=(self.D@u-np.bincount(I,weights=2*self.dd*(source_bar-u[I]),minlength=self.n)
                      -self.divergence(limited))
        corrected=source_bar+np.r_[limited,-limited]/(2*self.dd)
        free_edges=~self.fixed[I]
        violation=max(float(np.max(lower[I][free_edges]-corrected[free_edges],initial=0.)),
                      float(np.max(corrected[free_edges]-upper[I][free_edges],initial=0.)))
        return residual,dict(beta=beta,balancing=2*d*balancing,
            correction_sum=float(self.divergence(correction).sum()),
            identity_error=float(np.max(abs(residual-bar_residual),initial=0.)),
            bar_bound_violation=violation,
            balancing_ratio_min=float(ratio.min()),finite=bool(np.isfinite(residual).all()))

    def solve(self,initial,omega=.5,max_iterations=5000,rtol=1e-10):
        """Use explicit damped frozen-flux solves; accept by the actual residual."""
        if not 0<omega<=1:raise ValueError("Use 0 < omega <= 1")
        u=initial.copy()
        boundary=u[self.constrained].copy()
        scale=max(np.linalg.norm(self.b[self.free]
                  -self.A[self.free][:,self.constrained]@boundary),1e-30)
        history=[]
        for iteration in range(max_iterations+1):
            residual,data=self.evaluate(u)
            relative=np.linalg.norm(residual[self.free])/scale
            if iteration%100==0:
                history.append(dict(iteration=iteration,residual=float(relative)))
                print("iteration",iteration,"residual",relative,"range",u.min(),u.max(),flush=True)
            if relative<=rtol or iteration==max_iterations:break
            viscosity=data["beta"]*self.d
            diagonal=np.bincount(self.I,weights=np.r_[viscosity,viscosity],minlength=self.n)
            lap=sparse.coo_matrix((np.r_[-viscosity,-viscosity],
                (self.I,self.J)),shape=self.A.shape).tocsr()+sparse.diags(diagonal)
            matrix=self.A+lap
            rhs=self.b+self.divergence(data["beta"]*data["balancing"])
            target=u.copy()
            target[self.free]=spsolve(matrix[self.free][:,self.free],
                 rhs[self.free]-matrix[self.free][:,self.constrained]@boundary)
            u=(1-omega)*u+omega*target
            u[self.constrained]=boundary
            if not np.isfinite(u).all():raise RuntimeError("Nonfinite source-balanced iterate")
        if history[-1]["iteration"]!=iteration:
            history.append(dict(iteration=iteration,residual=float(relative)))
        return u,dict(algebraic_converged=bool(relative<=rtol),iterations=iteration,
            relative_nonlinear_residual=float(relative),omega=omega,
            concentration_min=float(u.min()),concentration_max=float(u.max()),
            conservative_correction_sum=data["correction_sum"],
            bar_identity_error=data["identity_error"],bar_bound_violation=data["bar_bound_violation"],
            history=history,**self.diffusion_diagnostics)


def prepare(n,kind="affine",distorted=False,variable_diffusion=False):
    from dolfinx import fem
    from dolfinx.fem import petsc as fp
    import ufl
    from tools.verification.advection_diffusion_irregular import make_domain
    from tools.verification.advection_diffusion_positivity import graph_solve
    domain,geometry=make_domain(n,distorted)
    x=ufl.SpatialCoordinate(domain)
    velocity=(1.,.4)
    D=.003
    if variable_diffusion:D=.1*(.03+.04*x[0]+.02*x[1])
    if kind=="affine":
        exact=x[0]+.4*x[1]
        source=1.16 if not variable_diffusion else 1.16-.004-.4*.002
    elif kind=="sharp":
        power,scale=4,.1
        sx,sy=ufl.sin(np.pi*x[0]),ufl.sin(np.pi*x[1])
        cx,cy=ufl.cos(np.pi*x[0]),ufl.cos(np.pi*x[1])
        fx,fy=sx**power,sy**power
        dfx,dfy=power*np.pi*sx**(power-1)*cx,power*np.pi*sy**(power-1)*cy
        ddfx=power*np.pi**2*((power-1)*sx**(power-2)*cx**2-sx**power)
        ddfy=power*np.pi**2*((power-1)*sy**(power-2)*cy**2-sy**power)
        exact=fx*fy
        source=((1-.04*scale)*dfx*fy+(.4-.02*scale)*fx*dfy-D*(ddfx*fy+fx*ddfy)
                if variable_diffusion else dfx*fy+.4*fx*dfy-D*(ddfx*fy+fx*ddfy))
    elif kind=="emission":
        exact=0.
        source=ufl.exp(-((x[0]-.25)**2+(x[1]-.5)**2)/.1**2)
    else:raise ValueError("kind must be affine, sharp or emission")
    low,_,system=graph_solve(domain,velocity,D,source,
        [(lambda p:np.ones(p.shape[1],dtype=bool),exact)],return_system=True)
    V=low.function_space
    trial,test=ufl.TrialFunction(V),ufl.TestFunction(V)
    dx=ufl.Measure("dx",domain=domain,metadata={"quadrature_degree":6})
    matrix=fp.assemble_matrix(fem.form(ufl.dot(ufl.as_vector(velocity),ufl.grad(trial))*test*dx))
    matrix.assemble()
    try:
        indptr,indices,data=matrix.getValuesCSR()
        C=sparse.csr_matrix((data.copy(),indices.copy(),indptr.copy()),shape=matrix.getSize())
    finally:matrix.destroy()
    nodal=fem.Function(V)
    if np.isscalar(source):nodal.x.array[:]=source
    else:nodal.interpolate(fem.Expression(source,V.element.interpolation_points))
    model=BalancedReference(system["A"],C,system["b"],V.tabulate_dof_coordinates(),
        V.dofmap.list,system["fixed"],nodal.x.array.copy(),velocity,geometry["h_max"])
    return model,low,system,dict(exact=exact,source=source,diffusivity=D,geometry=geometry,
                                kind=kind,n=n,distorted=distorted,variable_diffusion=variable_diffusion)


def reference(n,kind="affine",distorted=False,variable_diffusion=False,omega=.5,max_iterations=5000):
    from dolfinx import fem
    import ufl
    from tools.verification.advection_diffusion_obstacle import integral
    model,low,system,problem=prepare(n,kind,distorted,variable_diffusion)
    initial=low.x.array.copy()
    initial[model.free]=0.
    original_source=system["b"].copy()
    original_matrix=system["A"].copy()
    original_low=low.x.array.copy()
    u,report=model.solve(initial,omega,max_iterations)
    np.testing.assert_array_equal(system["b"],original_source)
    np.testing.assert_array_equal(low.x.array,original_low)
    assert (system["A"]!=original_matrix).nnz==0
    field=fem.Function(low.function_space,name="reference_concentration")
    field.x.array[:]=u
    dx=ufl.Measure("dx",domain=low.function_space.mesh,metadata={"quadrature_degree":10})
    source_l1=integral(low.function_space.mesh,abs(problem["source"])*dx)
    residual,_=model.evaluate(u)
    advective=integral(low.function_space.mesh,field*ufl.dot(ufl.as_vector((1.,.4)),ufl.FacetNormal(low.function_space.mesh))*ufl.ds)
    source_total=float(system["b"].sum())
    budget=abs(advective-residual[model.fixed].sum()-source_total)/max(source_l1,1e-30)
    upper=None if kind=="emission" else (1.4 if kind=="affine" else 1.)
    report.update(n=n,kind=kind,distorted=distorted,variable_diffusion=variable_diffusion,
        l2_error=None if kind=="emission" else float(np.sqrt(integral(low.function_space.mesh,(field-problem["exact"])**2*dx))),
        numerical_budget_normalized_error=float(budget),
        physical_bounds_passed=bool(u.min()>=-1e-12 and (upper is None or u.max()<=upper+1e-12)),
        source_nonnegative=model.source_nonnegative,constant_diffusion=not variable_diffusion,
        declared_upper_bound=upper,h_max=problem["geometry"]["h_max"],
        source_total=source_total,source_l1=source_l1)
    report["positivity_conditions_checked"]=bool(
        not variable_diffusion and model.source_nonnegative
        and model.diffusion_diagnostics["nonpositive_offdiagonals"]
        and model.diffusion_diagnostics["diffusion_components_reach_boundary"]
        and initial[model.fixed].min()>=0.)
    if kind=="emission":
        import math
        sigma=.1
        total=(sigma*np.sqrt(np.pi)/2)**2*(math.erf(.75/sigma)+math.erf(.25/sigma))*(
               math.erf(.5/sigma)+math.erf(.5/sigma))
        report["independent_source_integral"]=float(total)
        report["source_quadrature_relative_error"]=abs(source_total-total)/total
    return report,field



def study(output):
    """Separate reference-equation checks from acceptance of the original case."""
    from dolfinx import fem,io
    from mpi4py import MPI
    import ufl
    from tools.verification.advection_diffusion_obstacle import integral
    if MPI.COMM_WORLD.size!=1:
        raise RuntimeError("Source-balanced reference study requires one MPI rank")
    baseline=Path("output/verification/advection-diffusion-capacity")
    required=[baseline/"failed-state.npz",baseline/"state-coordinates.npy"]
    if not all(p.is_file() for p in required):
        raise FileNotFoundError("Restore the captured capacity-state inputs from the evidence archive before running the full reference study")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    def save(field,name):
        with io.XDMFFile(field.function_space.mesh.comm,output/f"{name}.xdmf","w") as f:
            f.write_mesh(field.function_space.mesh)
            f.write_function(field)
    affine=[]
    for distorted in (False,True):
        r,field=reference(8,"affine",distorted,omega=.5,max_iterations=3000)
        affine.append(r)
        save(field,f"affine-{'distorted' if distorted else 'uniform'}")
    sharp=[]
    for n in (8,16,32):
        print("constant signed reference",n,flush=True)
        r,field=reference(n,"sharp",omega=.25,max_iterations=3000)
        sharp.append(r)
        save(field,f"diagnostic-constant-sharp-n{n}")
    rates=[float(np.log2(a["l2_error"]/b["l2_error"])) for a,b in zip(sharp,sharp[1:])]
    emission=[]
    for n in (16,32):
        print("nonnegative emission",n,flush=True)
        r,field=reference(n,"emission",omega=.25,max_iterations=3000)
        emission.append(r)
        save(field,f"emission-n{n}")
    model,low,system,problem=prepare(32,"sharp",True,True)
    with np.load(baseline/"failed-state.npz") as captured:
        np.testing.assert_array_equal(system["b"],captured["source"])
        old_values=captured["values"].copy()
    np.testing.assert_array_equal(model.points,np.load(baseline/"state-coordinates.npy"))
    raw_scale=np.linalg.norm(system["b"][model.free]-system["A"][model.free][:,model.constrained]@low.x.array[model.constrained])
    np.testing.assert_equal(raw_scale,np.linalg.norm(system["reduced_rhs"]))
    probes={}
    for name,u in (("zero",np.zeros(model.n)),("captured",old_values)):
        r,data=model.evaluate(u)
        probes[name]={k:data[k] for k in ("finite","identity_error","bar_bound_violation","correction_sum")}
        probes[name]["free_residual_norm"]=float(np.linalg.norm(r[model.free]))
    sparse.save_npz(output/"original-A.npz",system["A"])
    sparse.save_npz(output/"original-C.npz",model.C)
    np.savez(output/"original-inputs.npz",source=system["b"],points=model.points,
             cells=low.function_space.dofmap.list,fixed=model.fixed,
             boundary_values=low.x.array[model.fixed])
    original,fields=[],[]
    for omega in (.5,.25):
        print("original experimental extension",omega,flush=True)
        r,field=reference(32,"sharp",True,True,omega=omega,max_iterations=3000)
        original.append(r)
        fields.append(field)
        save(field,f"diagnostic-unaccepted-original-w{omega:g}")
    V=fields[0].function_space
    np.testing.assert_array_equal(V.tabulate_dof_coordinates(),fields[1].function_space.tabulate_dof_coordinates())
    np.testing.assert_array_equal(V.dofmap.list,fields[1].function_space.dofmap.list)
    delta=fem.Function(V)
    delta.x.array[:]=fields[0].x.array-fields[1].x.array
    difference=float(np.sqrt(integral(V.mesh,delta**2*ufl.dx)))
    checks=dict(
        affine=all(r["algebraic_converged"] and r["l2_error"]<1e-8 for r in affine),
        zero_and_captured_residuals_finite=all(p["finite"] and p["identity_error"]<1e-12 for p in probes.values()),
        constant_reference_algebraic_refinement=all(r["algebraic_converged"] for r in sharp) and all(rate>1.8 for rate in rates),
        positive_emission=all(r["algebraic_converged"] and r["physical_bounds_passed"] and r["positivity_conditions_checked"] and r["numerical_budget_normalized_error"]<1e-8 and r["source_quadrature_relative_error"]<1e-8 for r in emission),
        original_algebraic_convergence=all(r["algebraic_converged"] for r in original),
        original_relaxation_agreement=difference<1e-8,
        original_numerical_conservation=all(r["numerical_budget_normalized_error"]<1e-8 for r in original))
    accepted=all(checks.values()) and all(r["physical_bounds_passed"] for r in original)
    report=dict(affine=affine,constant_signed=sharp,constant_signed_rates=rates,
        positive_emission=emission,original_state_probes=probes,original=original,
        original_field_l2_difference=difference,reference_checks=checks,
        reference_checks_passed=all(checks.values()),original_case_accepted=accepted,
        original_bounds_passed=all(r["physical_bounds_passed"] for r in original),
        physical_matrix_and_source_unchanged=True,residual_scale_matches_baseline=True,
        original_n64_run=False)
    (output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(dict(checks=checks,original_case_accepted=accepted),indent=2),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="output/verification/advection-diffusion-well-balanced")
    result=study(parser.parse_args().output)
    if not result["original_case_accepted"]:
        raise SystemExit("Source-balanced residual verified; original nonnegativity criterion is not satisfied")
