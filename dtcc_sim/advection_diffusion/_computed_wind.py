"""Same-mesh coupling of accepted wind and bounded scalar transport."""

from copy import deepcopy
import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from ..coordinates import local_mesh_coordinates, write_coordinate_frame
from ..timing import phase


def validate_runtime():
    """Reject unsupported numerical environments before preparing geometry."""
    try:
        from petsc4py import PETSc
        from mpi4py import MPI
        import dolfinx
    except ModuleNotFoundError as exc:
        raise RuntimeError("Dispersion requires the real DOLFINx 0.11 environment with PETSc MUMPS") from exc
    import importlib.util
    if MPI.COMM_WORLD.size != 1 or np.dtype(PETSc.ScalarType) != np.dtype("float64") or not dolfinx.__version__.startswith("0.11."):
        raise RuntimeError("Dispersion requires serial real Float64 DOLFINx 0.11")
    if not PETSc.Sys.hasExternalPackage("mumps") or importlib.util.find_spec("scipy") is None:
        raise RuntimeError("Dispersion requires PETSc MUMPS and dtcc-sim[advection-diffusion]")


def _check_gaussian_resolution(adapter, center, width, degree):
    """Require the assembly rule to sample the Gaussian's e-folding radius."""
    from ._bounded_kernel import rule

    _, barycentric, weights = rule(degree)
    barycentric = barycentric[weights > 0.]
    points = adapter.template.vertices[adapter.dof_to_native]
    cells = adapter.space.dofmap.list
    for start in range(0, len(cells), 512):
        offsets = points[cells[start:start + 512]] - center
        nearby = ((offsets.min(axis=1) <= width) & (offsets.max(axis=1) >= -width)).all(axis=1)
        samples = np.einsum("qv,tva->tqa", barycentric, offsets[nearby])
        if np.any(np.linalg.norm(samples, axis=-1) <= width):
            return
    raise ValueError(
        "Gaussian source is unresolved by the source quadrature; widen the source, "
        "refine the mesh or increase source_quadrature_degree"
    )


def solve(mesh, *, source, source_center, wind_parameters, parameters,
          turbulent_schmidt, background_concentration, concentration_unit,
          mesh_crs=None, output_dir=None, outlet_policy="open", gaussian_width=None,
          wind_state=None):
    """Use full accepted P2 velocity and closure on one private numerical mesh."""
    validate_runtime()
    from dolfinx import geometry
    from ._bounded_native import NativeTransport
    from .boundaries import TransportBoundary
    from .bounded_solver import BoundedAdvectionDiffusionSolver
    from .._flow.solver import BndCat, _dolfinx_to_volume_mesh
    from ..navierstokes import NavierStokesSolver
    with phase("mesh_conversion"):
        adapter = NativeTransport(mesh, (), mesh_crs, require_markers=True)
    domain = adapter.mesh
    domain.geometry.x[:] = adapter.original_backend_coordinates
    point = np.asarray(source_center, dtype=float).reshape(-1, 3)
    tree = geometry.bb_tree(domain, 3)
    candidates = geometry.compute_collisions_points(tree, point)
    containing = geometry.compute_colliding_cells(domain, candidates, point)
    if any(not len(containing.links(i)) for i in range(len(point))):
        raise ValueError("source_center must lie in the fluid volume, outside buildings")
    if gaussian_width is not None:
        degree = parameters.source_quadrature_degree or parameters.quadrature_degree
        _check_gaussian_resolution(adapter, point[0], gaussian_width, degree)
    wind_output = Path(output_dir) / "wind" if output_dir is not None else None
    if wind_state is None:
        wind = NavierStokesSolver(mesh=domain, markers=adapter.tags, params=wind_parameters,
                                  mesh_crs=adapter.frame.crs, output_dir=wind_output)
        with phase("wind"):
            velocity, pressure = wind.simulate()
    else:
        with phase("wind_reuse"):
            velocity, pressure, wind = _replay_wind(adapter, wind_state, wind_output)
    if wind.diagnostics.get("stop_reason") != "converged" or wind.eddy_viscosity is None:
        raise RuntimeError("Dispersion requires an accepted wind and its accepted closure")
    categories = set(map(int, wind.category_markers.values))
    if not {int(BndCat.INLET), int(BndCat.OUTLET)} <= categories:
        raise ValueError("Dispersion needs nonempty wind inlet and outlet boundaries")
    closed = sorted(categories-{int(BndCat.INLET), int(BndCat.OUTLET)})
    boundaries = [
        TransportBoundary("concentration", tags=int(BndCat.INLET), value=background_concentration),
        TransportBoundary(outlet_policy, tags=int(BndCat.OUTLET),
                          value=background_concentration if outlet_policy == "open" else None),
    ]
    if closed:
        boundaries.append(TransportBoundary("closed", tags=closed))
    with phase("wind_postprocessing"):
        native_wind = _dolfinx_to_volume_mesh(domain, velocity, pressure, deepcopy(adapter.template))
        names = {f.name for f in native_wind.fields}
        adapter.template.fields = [f for f in adapter.template.fields if f.name not in names]+native_wind.fields
    effective = parameters.diffusivity+wind.eddy_viscosity/turbulent_schmidt
    transport = BoundedAdvectionDiffusionSolver._from_native_backend(
        adapter, velocity=velocity, source=source, diffusivity=effective,
        boundaries=boundaries, facet_tags=wind.category_markers, params=parameters,
        concentration_unit=concentration_unit, output_dir=output_dir)
    before = velocity.x.array.copy()
    with phase("transport"):
        result = transport.simulate()
    np.testing.assert_array_equal(velocity.x.array, before)
    np.testing.assert_array_equal(domain.geometry.x, adapter.original_backend_coordinates)
    transport.diagnostics["coupling"] = {
        "velocity": "full same-mesh accepted P2 Function",
        "diffusivity": "molecular_diffusivity + accepted_eddy_viscosity / turbulent_schmidt",
        "turbulent_schmidt": turbulent_schmidt,
        "velocity_coefficients_sha256": hashlib.sha256(before.tobytes()).hexdigest(),
        "velocity_degree": 2, "velocity_scalar_dofs": len(before),
        "native_wind_fields": "vertex previews; not the numerical coupling input",
        "projection": "none", "wind_unchanged": True, "outlet_policy": outlet_policy,
        "boundary_policy": "wind inlet: prescribed concentration; default upwind open outlet or explicit strict outflow; all remaining slip/solid faces: zero total scalar flux",
    }
    return result, transport, wind


def _replay_wind(adapter, state, output_dir):
    from .._flow.solver import _FlowSolver, categorize_boundary

    domain = adapter.mesh
    diagnostics = state.metadata["diagnostics"]
    tags = categorize_boundary(domain, adapter.tags, diagnostics["num_buildings"],
                               diagnostics["inlet_markers"], diagnostics["outlet_markers"])
    with local_mesh_coordinates(domain, crs=adapter.frame.crs):
        velocity, pressure, eddy = state.restore(domain)
        prepared = _FlowSolver._prepare_xdmf_fields(domain, velocity, pressure) if output_dir is not None else None
    if output_dir is not None:
        output_path = output_dir / "solution.xdmf"
        _FlowSolver._write_solution_xdmf(domain, velocity, pressure, output_path, prepared=prepared)
        write_coordinate_frame(output_path, adapter.frame)
    return velocity, pressure, SimpleNamespace(
        diagnostics=diagnostics, eddy_viscosity=eddy, category_markers=tags,
    )
