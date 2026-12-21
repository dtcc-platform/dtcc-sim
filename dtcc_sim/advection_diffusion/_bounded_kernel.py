"""Affine tetrahedral CG1/BDM1 geometry and quadrature."""

import basix
import numpy as np
from dolfinx import fem


def rule(degree,dimension=3):
    cell=basix.CellType.tetrahedron if dimension==3 else basix.CellType.triangle
    x,w=basix.make_quadrature(cell,degree)
    return x,np.c_[1-x.sum(axis=1),x],w


def samples(expression,domain,reference_points):
    cells=np.arange(domain.topology.index_map(3).size_local,dtype=np.int32)
    return fem.Expression(expression,reference_points).eval(domain,cells)


def geometry(points,cells):
    """Build BDM1 bases with shared, oriented endpoint normal-flux moments."""
    T=len(cells)
    local_faces=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])
    triples=np.sort(cells[:,local_faces].reshape(-1,3),axis=1)
    faces,inverse=np.unique(triples,axis=0,return_inverse=True)
    face_ids=inverse.reshape(T,4)
    F=len(faces)
    owners=np.full(F,-1,dtype=int);incidence=np.zeros(F,dtype=int)
    signs=np.ones((T,4))
    for t in range(T):
        for k,f in enumerate(face_ids[t]):
            if incidence[f]:signs[t,k]=-1
            else:owners[f]=t
            incidence[f]+=1
    if np.any(incidence>2):raise ValueError('Nonmanifold tetrahedral mesh')
    ids=(3*face_ids[:,:,None]+np.arange(3)).reshape(T,12)
    signs12=np.repeat(signs,3,axis=1)
    coeff=np.empty((T,4,3,12));volumes=np.empty(T)
    gradients=np.empty((T,4,3));normals=np.empty((T,4,3));areas=np.empty((T,4))
    for t,cell in enumerate(cells):
        p=points[cell]
        volumes[t]=abs(np.linalg.det(p[1:]-p[0]))/6
        gradients[t]=np.linalg.inv(np.c_[np.ones(4),p])[1:,:].T
        M=np.zeros((12,12))
        for k,face in enumerate(local_faces):
            vertices=sorted(face,key=lambda i:cell[i])
            a,b,c=p[vertices]
            normal=np.cross(b-a,c-a)/2
            if normal@((a+b+c)/3-p[k])<0:normal=-normal
            area=np.linalg.norm(normal)
            areas[t,k]=area;normals[t,k]=normal/area
            for j,vertex in enumerate(vertices):M[3*k+j,3*vertex:3*vertex+3]=normal/3
        coeff[t]=(np.linalg.inv(M)*signs12[t][None,:]).reshape(4,3,12)
    return dict(faces=faces,face_ids=face_ids,owners=owners,incidence=incidence,
                ids=ids,signs=signs12,coeff=coeff,volumes=volumes,gradients=gradients,
                normals=normals,areas=areas,local_faces=local_faces)
