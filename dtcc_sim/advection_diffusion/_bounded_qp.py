"""Sparse equality- and bound-constrained mixed transport solves."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def solve_qp(H,g,B,rhs,lower,upper,max_iterations=300,tolerance=1e-10,initial_active=None,permc_spec="COLAMD",progress=None,linear_solve=None):
    """Solve a convex equality/bound QP by a primal-dual active-set iteration.

    Bounds can be infinite. Fixed values must be eliminated by the caller.
    An optional linear_solve callable receives each unchanged KKT matrix and
    right-hand side; otherwise SuperLU uses permc_spec. The progress callback
    receives independently recomputed residuals.
    Every candidate solves the original cell-balance equalities. No solution
    values are clipped. Failure to meet independently recomputed KKT tests raises.
    """
    size=len(g)
    scale=np.maximum(abs(H.diagonal()),1e-30)
    active=np.zeros(size,dtype=np.int8) if initial_active is None else np.array(initial_active,dtype=np.int8,copy=True)
    if active.shape!=(size,) or not np.isin(active,[-1,0,1]).all():raise ValueError("Invalid initial active set")
    if np.any((active==-1)&~np.isfinite(lower)) or np.any((active==1)&~np.isfinite(upper)):
        raise ValueError("Active bounds must be finite")
    seen=set()
    for iteration in range(max_iterations):
        fixed=np.flatnonzero(active)
        free=np.flatnonzero(active==0)
        z=np.zeros(size)
        z[active==-1]=lower[active==-1]
        z[active==1]=upper[active==1]
        Hf=H[free][:,free]
        Bf=B[:,free]
        K=sparse.bmat([[Hf,Bf.T],[Bf,None]],format='csc')
        target=np.r_[g[free]-H[free][:,fixed]@z[fixed],rhs-B[:,fixed]@z[fixed]]
        solution=(spsolve(K,target,permc_spec=permc_spec) if linear_solve is None
                  else linear_solve(K,target))
        z[free]=solution[:len(free)]
        multiplier=solution[len(free):]
        gradient=H@z-g+B.T@multiplier
        projected=z-gradient/scale
        next_active=np.zeros(size,dtype=np.int8)
        next_active[projected<lower]=-1
        next_active[projected>upper]=1
        bound_violation=max(float(np.max(lower-z,initial=0.)),float(np.max(z-upper,initial=0.)))
        # Lower-bound multipliers require gradient>=0; upper-bound require <=0.
        kkt=gradient.copy()
        kkt[active==-1]=np.minimum(kkt[active==-1],0.)
        kkt[active==1]=np.maximum(kkt[active==1],0.)
        normalization=max(np.linalg.norm(g),np.linalg.norm(H@z),np.linalg.norm(B.T@multiplier),1e-30)
        relative=float(np.linalg.norm(kkt)/normalization)
        equality_scale=np.linalg.norm(rhs)
        if equality_scale==0:
            # Homogeneous balances use absolute tolerance with row-throughput scaling.
            equality_scale=max(1.,np.linalg.norm(abs(B)@abs(z)))
        eq=float(np.linalg.norm(B@z-rhs)/max(equality_scale,1e-30))
        if progress is not None:
            progress(dict(iteration=iteration+1,kkt=relative,balance=eq,bounds=bound_violation))
        if not np.isfinite(z).all():raise RuntimeError('Nonfinite QP candidate')
        if bound_violation<=1e-12 and relative<=tolerance and eq<=tolerance:
            return z,multiplier,dict(iterations=iteration+1,relative_kkt_residual=relative,
                relative_balance_residual=eq,bound_violation=bound_violation,
                active_lower=int(np.sum(active==-1)),active_upper=int(np.sum(active==1)),
                algebraic_converged=True)
        key=next_active.tobytes()
        if key in seen:raise RuntimeError(f'Active-set cycle at iteration {iteration+1}: kkt={relative}, balance={eq}, bounds={bound_violation}')
        seen.add(key)
        active=next_active
    raise RuntimeError('QP active-set iteration limit exhausted')



def _refine_linear_solution(matrix,target,initial,correction,max_steps=3):
    """Correct residuals of the unchanged system with reusable factors."""
    wide=matrix.astype(np.longdouble)
    absolute=abs(wide)
    rhs=np.asarray(target,dtype=np.longdouble)
    current=np.asarray(initial,dtype=float).copy()
    def residual_and_error(value):
        x=value.astype(np.longdouble)
        residual=rhs-wide@x
        denominator=absolute@abs(x)+abs(rhs)
        error=float(np.max(abs(residual)/np.maximum(denominator,np.longdouble(1e-300)),initial=0.))
        return residual,error
    residual,initial_error=residual_and_error(current)
    best=current.copy();best_error=initial_error
    for _ in range(max_steps):
        delta=np.asarray(correction(np.asarray(residual,dtype=float)))
        if not np.isfinite(delta).all():raise RuntimeError("Nonfinite linear residual correction")
        current=current+delta
        residual,error=residual_and_error(current)
        if error<=best_error:
            best=current.copy();best_error=error
    return best,dict(initial_componentwise_backward_error=initial_error,
        final_componentwise_backward_error=best_error,residual_correction_steps=max_steps)


def mumps_solve(matrix,target):
    """Solve a KKT system with MUMPS LU and three residual-correction solves.

    Corrections reuse the same factors and equations. Extended-precision
    residuals improve algebraic accuracy without relaxing QP acceptance.
    """
    from petsc4py import PETSc
    csr=matrix.tocsr()
    A=PETSc.Mat().createAIJ(size=csr.shape,csr=(csr.indptr.astype(PETSc.IntType),
        csr.indices.astype(PETSc.IntType),csr.data),comm=PETSc.COMM_SELF)
    b=A.createVecRight();x=b.duplicate();ksp=PETSc.KSP().create(PETSc.COMM_SELF)
    try:
        b.array[:]=target
        ksp.setOperators(A);ksp.setType('preonly')
        pc=ksp.getPC();pc.setType('lu');pc.setFactorSolverType('mumps')
        ksp.solve(b,x)
        if ksp.getConvergedReason()<=0:raise RuntimeError('MUMPS KKT solve failed')
        initial=x.array.copy()
        def correction(residual):
            b.array[:]=residual
            ksp.solve(b,x)
            if ksp.getConvergedReason()<=0:raise RuntimeError("MUMPS residual correction failed")
            return x.array.copy()
        refined,_=_refine_linear_solution(csr,target,initial,correction)
        return refined
    finally:
        ksp.destroy();x.destroy();b.destroy();A.destroy()
