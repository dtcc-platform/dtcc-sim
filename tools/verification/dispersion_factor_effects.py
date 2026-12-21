"""Exact affine-field two-factor differences with independent cubature audit."""
import numpy as np


def factorial_effects(c00,c10,c01,c11,volumes):
    """Compare four matched fields; norm percentages are not additive shares."""
    fields=[np.asarray(x,dtype=float) for x in [c00,c10,c01,c11]]
    volume=np.asarray(volumes,dtype=float)
    if (fields[0].ndim not in (2,3) or fields[0].shape[1]!=4
        or any(x.shape!=fields[0].shape or not np.isfinite(x).all() for x in fields)
        or volume.shape!=(len(fields[0]),) or not np.isfinite(volume).all()
        or np.any(volume<=0)):
        raise ValueError("Use finite matched affine tetrahedral fields and positive volumes")
    a,b,c,d=fields
    velocity=b-a;mixing=c-a;interaction=d-b-c+a;total=d-a
    velocity_after_mixing=d-c;mixing_after_velocity=d-b
    symmetric_velocity=(velocity+velocity_after_mixing)/2
    symmetric_mixing=(mixing+mixing_after_velocity)/2
    def inner(x,y):
        product=x.sum(1)*y.sum(1)+(x*y).sum(1)
        if product.ndim==2:product=product.sum(1)
        return float(np.sum(volume*product/20))
    def norm(x):return np.sqrt(max(0.,inner(x,x)))
    reference=norm(a)
    if reference<=0:raise ValueError("Reference field norm must be positive")
    terms=dict(velocity_at_original_mixing=velocity,mixing_at_original_velocity=mixing,
        interaction=interaction,combined=total,
        velocity_at_refined_mixing=velocity_after_mixing,
        mixing_at_refined_velocity=mixing_after_velocity,
        symmetric_velocity=symmetric_velocity,symmetric_mixing=symmetric_mixing)
    alpha=(5+3*np.sqrt(5))/20;beta=(5-np.sqrt(5))/20
    lam=np.full((4,4),beta);np.fill_diagonal(lam,alpha)
    def cubature(x):
        v=np.einsum("qv,tv...->tq...",lam,x);s=v*v
        if s.ndim==3:s=s.sum(2)
        return np.sqrt(np.sum(volume[:,None]*s/4))
    audit=max(abs(norm(x)-cubature(x))/max(norm(x),reference*1e-14)
        for x in [a,*terms.values()])
    decomposition=velocity+mixing+interaction
    symmetric=symmetric_velocity+symmetric_mixing
    closure=max(norm(total-decomposition),norm(total-symmetric))/reference
    vectors=[velocity,mixing,interaction]
    diagonal=sum(inner(x,x) for x in vectors)
    cross=2*sum(inner(vectors[i],vectors[j]) for i in range(3) for j in range(i))
    squared_defect=abs(inner(total,total)-diagonal-cross)/max(reference**2,diagonal+abs(cross))
    if audit>1e-10 or closure>1e-12 or squared_defect>1e-12:
        raise RuntimeError("Two-factor affine integration or decomposition audit failed")
    return dict(reference_l2_norm=float(reference),
        relative_l2_changes={k:float(norm(v)/reference) for k,v in terms.items()},
        independent_cubature_maximum_relative_disagreement=float(audit),
        decomposition_field_relative_defect=float(closure),
        squared_norm_identity_relative_defect=float(squared_defect),
        reference="same frozen-wind, original-diffusivity field on the fixed refined transport mesh",
        additive_norm_percentages=False,true_error_established=False,
        symmetric_attribution="average field increments over the two factor orders; norms need not add",
        mixing_factor="entire saved diffusivity field; molecular term fixed")
