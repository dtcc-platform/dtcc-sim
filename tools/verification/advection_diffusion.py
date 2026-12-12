"""Verify steady SUPG transport: python -m tools.verification.advection_diffusion."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh
import ufl

from dtcc_sim.advection_diffusion import AdvectionDiffusionParameters, AdvectionDiffusionSolver


def boundary_layer(n=20, diffusivity=.001, stabilization="supg", output_dir=None):
    domain = mesh.create_unit_interval(MPI.COMM_WORLD, n)
    solver = AdvectionDiffusionSolver(mesh=domain, velocity=(1.,), source=0.,
        dirichlet=[(lambda x: np.isclose(x[0], 0.), 0.),
                   (lambda x: np.isclose(x[0], 1.), 1.)],
        params=AdvectionDiffusionParameters(diffusivity=diffusivity, stabilization=stabilization),
        output_dir=output_dir)
    solution = solver.simulate()
    count = solution.function_space.dofmap.index_map.size_local
    x = solution.function_space.tabulate_dof_coordinates()[:count, 0]
    exact = (np.exp((x-1)/diffusivity)-np.exp(-1/diffusivity))/(-np.expm1(-1/diffusivity))
    local_error = float(np.max(np.abs(solution.x.array[:count]-exact))) if count else 0.
    error = domain.comm.allreduce(local_error, op=MPI.MAX)
    return dict(n=n, nodal_max_error=error, **solver.diagnostics), (x, solution.x.array[:count].copy())


def manufactured(n, dimension=2, variable_velocity=False):
    domain = (mesh.create_unit_square(MPI.COMM_WORLD, n, n) if dimension == 2
              else mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n))
    x = ufl.SpatialCoordinate(domain)
    exact = 1.+ufl.sin(np.pi*x[0])*ufl.sin(np.pi*x[1])
    if dimension == 3:
        exact = 1.+(exact-1)*ufl.sin(np.pi*x[2])
    velocity = ufl.as_vector([1.+x[0] if variable_velocity else 1., .4]+([.2] if dimension == 3 else []))
    diffusivity = .05
    source = ufl.div(velocity*exact)-diffusivity*ufl.div(ufl.grad(exact))
    solver = AdvectionDiffusionSolver(mesh=domain, velocity=velocity, source=source,
        dirichlet=[(lambda points: np.ones(points.shape[1], dtype=bool), exact)],
        params=AdvectionDiffusionParameters(diffusivity=diffusivity))
    original = domain.geometry.x.copy()
    solution = solver.simulate()
    np.testing.assert_array_equal(domain.geometry.x, original)
    measure = ufl.Measure('dx', domain=domain, metadata={'quadrature_degree': 10})
    error2 = fem.assemble_scalar(fem.form((solution-exact)**2*measure))
    error = np.sqrt(domain.comm.allreduce(error2, op=MPI.SUM))
    return dict(n=n, dimension=dimension, variable_velocity=variable_velocity,
                l2_error=float(error), **solver.diagnostics)


def diffusion_limit(n=8):
    domain = mesh.create_unit_square(MPI.COMM_WORLD, n, n)
    x = ufl.SpatialCoordinate(domain)
    solver = AdvectionDiffusionSolver(mesh=domain, velocity=(0., 0.), source=0.,
        dirichlet=[(lambda points: np.ones(points.shape[1], dtype=bool), x[0])])
    solution = solver.simulate()
    count = solution.function_space.dofmap.index_map.size_local
    coordinates = solution.function_space.tabulate_dof_coordinates()[:count, 0]
    local_error = float(np.max(np.abs(solution.x.array[:count]-coordinates))) if count else 0.
    return dict(nodal_max_error=domain.comm.allreduce(local_error, op=MPI.MAX), **solver.diagnostics)


def emission_balance(n):
    """Resolved 1D source with c(0)=0 and zero outlet diffusive flux."""
    domain = mesh.create_unit_interval(MPI.COMM_WORLD,n)
    x = ufl.SpatialCoordinate(domain)
    diffusivity = .1
    exact = x[0]-diffusivity*ufl.exp((x[0]-1)/diffusivity)+diffusivity*np.exp(-1/diffusivity)
    solver = AdvectionDiffusionSolver(mesh=domain,velocity=(1.,),source=1.,
        dirichlet=[(lambda points: np.isclose(points[0],0.),0.)],
        params=AdvectionDiffusionParameters(diffusivity=diffusivity))
    solution = solver.simulate()
    normal = ufl.FacetNormal(domain)
    flux = (solution-diffusivity*ufl.grad(solution)[0])*normal[0]
    net = domain.comm.allreduce(fem.assemble_scalar(fem.form(flux*ufl.ds)),op=MPI.SUM)
    source_total = domain.comm.allreduce(fem.assemble_scalar(fem.form(fem.Constant(domain,1.)*ufl.dx)),op=MPI.SUM)
    measure = ufl.Measure('dx',domain=domain,metadata={'quadrature_degree':10})
    l2 = np.sqrt(domain.comm.allreduce(fem.assemble_scalar(fem.form((solution-exact)**2*measure)),op=MPI.SUM))
    return dict(n=n,emission_rate=float(source_total),net_outward_flux=float(net),
        relative_flux_defect=float(abs(net-source_total)/source_total),l2_error=float(l2),**solver.diagnostics)


def plume(output, nx=100, ny=25, name="plume"):
    """One nonnegative source, inlet c=0 and zero normal diffusive flux elsewhere."""
    domain = mesh.create_rectangle(MPI.COMM_WORLD, ((0., 0.), (4., 1.)), (nx, ny))
    x = ufl.SpatialCoordinate(domain)
    source = ufl.exp(-((x[0]-.7)**2+(x[1]-.5)**2)/(.1**2))
    solver = AdvectionDiffusionSolver(mesh=domain, velocity=(1., 0.), source=source,
        dirichlet=[(lambda points: np.isclose(points[0], 0.), 0.)],
        params=AdvectionDiffusionParameters(diffusivity=.01), output_dir=output/name)
    solution = solver.simulate()
    if domain.comm.size == 1:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.tri as tri
        points = solution.function_space.tabulate_dof_coordinates()
        triangles = solution.function_space.dofmap.list
        fig, ax = plt.subplots(figsize=(10,3), constrained_layout=True)
        artist = ax.tripcolor(tri.Triangulation(points[:,0],points[:,1],triangles), solution.x.array, shading='gouraud', cmap='viridis')
        ax.set(aspect='equal', xlabel='x [m]', ylabel='y [m]', title='Steady passive scalar · prescribed wind 1 m/s')
        fig.colorbar(artist, ax=ax, label='Concentration [arbitrary units]')
        fig.savefig(output/f"{name}.png", dpi=140)
        plt.close(fig)
    normal=ufl.FacetNormal(domain)
    net=domain.comm.allreduce(fem.assemble_scalar(fem.form(ufl.dot(solution*ufl.as_vector((1.,0.))-.01*ufl.grad(solution),normal)*ufl.ds)),op=MPI.SUM)
    emitted=domain.comm.allreduce(fem.assemble_scalar(fem.form(source*ufl.dx(metadata={"quadrature_degree":8}))),op=MPI.SUM)
    return dict(nx=nx,ny=ny,emission_rate=float(emitted),net_outward_flux=float(net),
        relative_flux_defect=float(abs(net-emitted)/emitted),**solver.diagnostics)


def study(output):
    output = Path(output)
    if MPI.COMM_WORLD.rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    MPI.COMM_WORLD.barrier()
    layer, layer_data = boundary_layer(output_dir=output/'boundary-layer')
    unstabilized, plain_data = boundary_layer(stabilization='none')
    if MPI.COMM_WORLD.size == 1:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
        xx=np.linspace(0.,1.,2000)
        exact=(np.exp((xx-1)/.001)-np.exp(-1/.001))/(-np.expm1(-1/.001))
        ax.plot(xx,exact,'k-',label='Exact solution')
        for (coords,values),label in [(plain_data,'Unstabilized P1'),(layer_data,'SUPG P1')]:
            order=np.argsort(coords);ax.plot(coords[order],values[order],'.-',label=label)
        ax.set(xlabel='x [m]',ylabel='Concentration [arbitrary units]',title='High-Peclet boundary layer: stabilization comparison')
        ax.legend();fig.savefig(output/'boundary-layer.png',dpi=140);plt.close(fig)
    small_pe, _ = boundary_layer(diffusivity=100.)
    smooth = [manufactured(n) for n in (8,16,32)]
    variable = [manufactured(n, variable_velocity=True) for n in (8,16,32)]
    spatial3d = [manufactured(n, dimension=3) for n in (4,8,12)]
    zero = diffusion_limit()
    budgets = [emission_balance(n) for n in (32,64,128)]
    plume_result = plume(output)
    plume_medium = plume(output,200,50,"plume-medium")
    plume_refined = plume(output,400,100,"plume-refined")
    def rates(cases):
        return [float(np.log(a['l2_error']/b['l2_error'])/np.log(b['n']/a['n'])) for a,b in zip(cases,cases[1:])]
    checks = dict(boundary_layer_nodal_accuracy=layer['nodal_max_error']<1e-10,
        boundary_layer_bounded=layer['concentration_min']>-1e-12 and layer['concentration_max']<1+1e-12,
        unstabilized_negative_control=unstabilized['concentration_min']<-.05,
        diffusion_dominated_accuracy=small_pe['nodal_max_error']<1e-10,
        zero_wind_diffusion=zero['nodal_max_error']<1e-11,
        manufactured_2d_convergence=min(rates(smooth))>1.5,
        conservative_variable_velocity=min(rates(variable))>1.5,
        manufactured_3d_convergence=min(rates(spatial3d))>1.5,
        source_budget_converges=all(b['relative_flux_defect']<a['relative_flux_defect'] and b['l2_error']<a['l2_error'] for a,b in zip(budgets,budgets[1:])),
        source_budget_accuracy=budgets[-1]['relative_flux_defect']<.01,
        plume_finite=bool(plume_result['finite'] and plume_refined['finite']),
        plume_undershoot_decreases=plume_refined['concentration_min']>=plume_medium['concentration_min']>=plume_result['concentration_min'],
        plume_gradient_flux_converges=plume_refined['relative_flux_defect']<plume_medium['relative_flux_defect']<plume_result['relative_flux_defect'],
        plume_source_budget=plume_refined['relative_flux_defect']<.01)
    report=dict(parameters=asdict(AdvectionDiffusionParameters()), boundary_layer=layer,
        unstabilized=unstabilized, diffusion_dominated=small_pe,
        manufactured_2d=smooth, manufactured_variable_velocity=variable,
        manufactured_3d=spatial3d, convergence_rates=dict(smooth=rates(smooth),variable=rates(variable),three_dimensional=rates(spatial3d)),
        zero_wind=zero, emission_budgets=budgets, plume=plume_result, plume_medium=plume_medium, plume_refined=plume_refined, checks=checks, passed=all(checks.values()))
    if MPI.COMM_WORLD.rank == 0:
        (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2), flush=True)
    if not report['passed']:
        raise RuntimeError('SUPG verification failed; inspect summary.json')
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('output/verification/advection-diffusion'))
    study(parser.parse_args().output)
