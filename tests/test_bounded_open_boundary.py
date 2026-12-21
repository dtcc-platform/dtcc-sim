"""Independent upwind open-boundary solutions and strict outflow regression."""
import numpy as np
import pytest
pytest.importorskip("dolfinx")
from dolfinx import mesh,fem
from mpi4py import MPI
from petsc4py import PETSc
import ufl
from dtcc_sim.advection_diffusion import BoundedAdvectionDiffusionSolver as Solver,TransportBoundary as Boundary
if MPI.COMM_WORLD.size!=1 or np.dtype(PETSc.ScalarType)!=np.dtype("float64"):
    pytest.skip("Serial real transport",allow_module_level=True)
pytestmark=[pytest.mark.fenics,pytest.mark.simulation]


def boundaries(background,kind="open"):
    return [Boundary("concentration",selector=lambda p:np.isclose(p[0],0.),value=background),
            Boundary(kind,selector=lambda p:np.isclose(p[0],1.),value=background if kind=="open" else None),
            Boundary("closed",selector=lambda p:~np.isclose(p[0],0.)&~np.isclose(p[0],1.))]


def test_same_facet_incoming_and_outgoing_wind_has_exact_background_solution():
    d=mesh.create_unit_cube(MPI.COMM_WORLD,3,3,3)
    x=ufl.SpatialCoordinate(d)
    s=Solver(mesh=d,velocity=ufl.as_vector((x[1]-.5,0.,0.)),source=0.,diffusivity=.2,
             boundaries=boundaries(1.))
    c=s.simulate()
    np.testing.assert_allclose(c.x.array,1.,atol=2e-10,rtol=0)
    centers=c.function_space.tabulate_dof_coordinates()[c.function_space.dofmap.list].mean(axis=1)
    np.testing.assert_allclose(s.cell_flux,np.column_stack((centers[:,1]-.5,np.zeros((len(centers),2)))),atol=2e-10,rtol=0)
    assert s.diagnostics["passed"] and s.diagnostics["maximum_outlet_moment_residual"]<1e-10


def test_strict_outflow_still_rejects_incoming_wind():
    d=mesh.create_unit_cube(MPI.COMM_WORLD,2,2,2)
    s=Solver(mesh=d,velocity=(-1.,0.,0.),source=0.,boundaries=boundaries(1.,kind="outflow"))
    with pytest.raises(ValueError,match="incoming velocity"):
        s.simulate()


def test_nonzero_background_incoming_open_flux_has_second_order_reference():
    from dtcc_sim.advection_diffusion._bounded_kernel import rule
    errors=[]
    flux_errors=[]
    resolutions=np.array([4,8,12])
    for n in resolutions:
        d=mesh.create_box(MPI.COMM_WORLD,[[0.,0.,0.],[1.,1.,1.]],[n,n,n])
        b=boundaries(2.)
        b[0]=Boundary("concentration",selector=lambda p:np.isclose(p[0],0.),value=1.)
        s=Solver(mesh=d,velocity=(-1.,0.,0.),source=0.,diffusivity=.2,boundaries=b)
        c=s.simulate()
        points=c.function_space.tabulate_dof_coordinates()
        cells=c.function_space.dofmap.list
        _,lam,w=rule(16)
        p=lam@points[cells]
        actual=c.x.array[cells]@lam.T
        exact=(2-np.exp(-p[:,:,0]/.2)).T
        volume=abs(np.linalg.det(points[cells][:,1:]-points[cells][:,:1]))/6
        errors.append(float(np.sqrt(np.sum((actual-exact.T)**2*(6*volume[:,None]*w)))))
        flux_errors.append(float(np.sqrt(np.sum(volume[:,None]*(s.cell_flux-[-2.,0.,0.])**2))))
        assert s.diagnostics["flux_by_boundary"]["open"]==pytest.approx(-2.,abs=2e-10)
        assert s.diagnostics["passed"]
    rates=np.log(np.array(errors[:-1])/errors[1:])/np.log(resolutions[1:]/resolutions[:-1])
    print("Open-reference concentration errors/rates",errors,rates.tolist(),"flux errors",flux_errors)
    assert rates.min()>1.8,(errors,rates)
    assert np.all(np.diff(flux_errors)<0),flux_errors
    exact_norm=np.sqrt(4-4*.2*(1-np.exp(-5))+.1*(1-np.exp(-10)))
    assert errors[-1]/exact_norm<.01,errors
