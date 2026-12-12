"""Two separated compact plumes with weak diffusion and prescribed velocity."""
import numpy as np
from tools.verification.advection_diffusion_constrained_local import mesh_data,exterior_audit

ORIGINS=np.array([[.5,.5,0.],[4.,.5,0.]])
AMPLITUDES=np.array([.6,.9])
CONCENTRATION_SQUARED_NORM=float(np.sum(AMPLITUDES**2)*(35/128)**3)


def exact_data(points):
    """Return concentration, total flux and independently expanded forcing."""
    p=np.asarray(points)
    value=np.zeros(p.shape[:-1]);gradient=np.zeros_like(p);laplacian=np.zeros(p.shape[:-1])
    for origin,amplitude in zip(ORIGINS,AMPLITUDES):
        t=p-origin;active=np.all((t>0)&(t<1),axis=-1)
        s=np.sin(np.pi*t);c=np.cos(np.pi*t)
        f=s**4;first=4*np.pi*s**3*c
        second=4*np.pi**2*(3*s**2*c**2-s**4)
        value+=amplitude*np.where(active,np.prod(f,axis=-1),0.)
        grad=np.stack([first[...,i]*f[...,(i+1)%3]*f[...,(i+2)%3] for i in range(3)],axis=-1)
        lap=sum(second[...,i]*f[...,(i+1)%3]*f[...,(i+2)%3] for i in range(3))
        gradient+=amplitude*np.where(active[...,None],grad,0.)
        laplacian+=amplitude*np.where(active,lap,0.)
    beta=np.stack([1+.1*p[...,1]**2,.05*p[...,2]**2,.02*p[...,0]**2],axis=-1)
    D=.003+.0002*p[...,0]+.0001*p[...,1]+.0001*p[...,2]
    flux=beta*value[...,None]-D[...,None]*gradient
    source=np.sum((beta-np.array([.0002,.0001,.0001]))*gradient,axis=-1)-D*laplacian
    return value,flux,source


def exterior_mask(vertices):
    """Classify cells outside the union of the aligned lobe supports."""
    inside=np.zeros(len(vertices),dtype=bool)
    for lo in ORIGINS:
        hi=lo+1
        overlap=np.all((vertices.max(1)>lo+1e-12)&(vertices.min(1)<hi-1e-12),axis=1)
        if np.any(vertices[overlap].min(1)<lo-1e-12) or np.any(vertices[overlap].max(1)>hi+1e-12):
            raise RuntimeError("Lobe support cuts a mesh cell")
        inside|=overlap
    return ~inside


def statistics(domain):
    data=mesh_data(domain);outside=exterior_mask(data["vertices"])
    volume=float(data["volumes"].sum());support=float(data["volumes"][~outside].sum())
    if abs(volume-23)>1e-9 or abs(support-2)>1e-10:
        raise RuntimeError("Fluid or lobe-support volume changed")
    return dict(cells=len(data["cells"]),vertices=len(data["points"]),
        fluid_volume=volume,support_volume=support,support_cells=int((~outside).sum()),
        **exterior_audit(domain))
