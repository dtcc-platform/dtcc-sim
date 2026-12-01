"""Native Core mesh and field adaptation for serial bounded transport."""

from copy import deepcopy
from dataclasses import replace
import numpy as np
import ufl
from dolfinx import fem
from scipy.spatial import cKDTree
from ..coordinates import MeshCoordinateFrame, input_crs
from ..fenics import _mesh_from_dtcc


def _match(source, target):
    """Return a bijection from target points to source points."""
    distance, ids = cKDTree(source).query(target)
    tolerance = 64*np.finfo(float).eps*max(1., float(np.ptp(source, axis=0).max()))
    if distance.max(initial=0.) > tolerance or len(np.unique(ids)) != len(source) or len(target) != len(source):
        raise ValueError("Core/backend vertices must match bijectively without merging")
    return ids


class NativeTransport:
    """Own a local backend copy and map accepted fields to a Core VolumeMesh."""

    def __init__(self, mesh, boundaries, mesh_crs, *, require_markers=False):
        from mpi4py import MPI
        if MPI.COMM_WORLD.size != 1:
            raise RuntimeError("Native bounded transport currently requires one MPI rank")
        points, cells = np.asarray(mesh.vertices), np.asarray(mesh.cells)
        if points.dtype != np.float64 or points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError("Core mesh requires nonempty finite Float64 vertices with shape (N,3)")
        if cells.ndim != 2 or cells.shape[1] != 4 or not len(cells) or cells.dtype.kind not in "iu" or cells.min() < 0 or cells.max() >= len(points):
            raise ValueError("Core mesh requires tetrahedral integer cells referencing valid vertices")
        if len(np.unique(cells)) != len(points) or len(np.unique(points, axis=0)) != len(points):
            raise ValueError("Core mesh vertices must be unique and used by tetrahedra")
        self.template = deepcopy(mesh)
        crs = input_crs(mesh, declared=mesh_crs)
        self.frame = MeshCoordinateFrame(tuple(map(float, points.min(axis=0))), crs)
        local = self.frame.to_local(points)
        private = deepcopy(mesh)
        private.vertices = local.copy()
        private.fields = []
        self.mesh, self.tags = _mesh_from_dtcc(private, require_markers=require_markers or any(b.tags for b in boundaries))
        self.backend_to_native = _match(local, self.mesh.geometry.x)
        self.original_backend_coordinates = points[self.backend_to_native].copy()
        self.space = fem.functionspace(self.mesh, ("Lagrange", 1))
        self.dof_to_native = _match(local, self.space.tabulate_dof_coordinates())
        self.native_to_dof = np.argsort(self.dof_to_native)
        backend_cells = self.dof_to_native[self.space.dofmap.list]
        lookup = {tuple(sorted(cell)): i for i, cell in enumerate(cells)}
        if len(lookup) != len(cells):
            raise ValueError("Core mesh contains duplicate tetrahedra")
        try:
            self.cell_to_native = np.array([lookup[tuple(sorted(cell))] for cell in backend_cells])
        except KeyError as exc:
            raise ValueError("Core/backend tetrahedra do not match") from exc
        if len(self.cell_to_native) != len(cells) or len(np.unique(self.cell_to_native)) != len(cells):
            raise ValueError("Core/backend tetrahedra must match bijectively")
        self.native_to_cell = np.argsort(self.cell_to_native)

    def coefficient(self, value, shape, name):
        from dtcc_core.model import Field
        if isinstance(value, Field):
            if name == "concentration boundary" and value.association != "vertex":
                raise ValueError("Concentration boundary Field must have vertex association")
            count = len(self.template.vertices) if value.association == "vertex" else len(self.template.cells)
            if value.association not in ("vertex", "cell") or value.dim != (3 if shape else 1):
                raise ValueError(f"{name} Field requires vertex/cell association and dim={3 if shape else 1}")
            values = np.asarray(value.values)
            if values.dtype.kind not in "fi" or values.size != count*(3 if shape else 1) or not np.isfinite(values).all():
                raise ValueError(f"{name} Field has invalid size or nonfinite values")
            values = values.reshape((count,)+shape)
            if value.association == "vertex":
                space = fem.functionspace(self.mesh, ("Lagrange", 1, shape)) if shape else self.space
                mapped = values[self.dof_to_native]
                result = fem.Function(space, name=name)
                result.x.array[:] = mapped.ravel()
            else:
                space = fem.functionspace(self.mesh, ("DG", 0, shape)) if shape else fem.functionspace(self.mesh, ("DG", 0))
                result = fem.Function(space, name=name)
                result.x.array[space.dofmap.list.ravel()[:, None]*space.dofmap.bs+np.arange(space.dofmap.bs)] = values[self.cell_to_native].reshape(-1, space.dofmap.bs)
            return result
        if callable(value) and not isinstance(value, ufl.core.expr.Expr):
            return self.frame.input_callback(value)
        return value

    def boundaries(self, boundaries):
        return [replace(b, selector=self.frame.input_callback(b.selector) if b.selector is not None else None,
                        value=self.coefficient(b.value, (), "concentration boundary") if b.kind in ("concentration", "open") else None)
                for b in boundaries]

    def result(self, solver, unit):
        from dtcc_core.model import Field
        result = deepcopy(self.template)
        if self.frame.crs:
            result.transform.srs = self.frame.crs
        budget_unit = f"({unit}) m^3/s"
        fields = [
            Field(name="concentration", association="vertex", dim=1, unit=unit,
                  values=solver.solution.x.array[self.native_to_dof].copy(),
                  description="Bounded CG1 concentration"),
            Field(name="scalar_flux", association="cell", dim=3, unit=f"({unit}) m/s",
                  values=solver.cell_flux[self.native_to_cell].copy(),
                  description="Cell mean of conservative total BDM1 flux beta*c-D*grad(c)"),
            Field(name="source_integral", association="cell", dim=1, unit=budget_unit,
                  values=solver.cell_source_integrals[self.native_to_cell].copy(),
                  description="Integrated scalar source in each tetrahedron"),
            Field(name="cell_balance_error", association="cell", dim=1, unit=budget_unit,
                  values=solver.cell_balance_errors[self.native_to_cell].copy(),
                  description="Integrated numerical flux divergence minus source"),
        ]
        names = {f.name for f in fields}
        result.fields = [f for f in result.fields if f.name not in names]+fields
        return result
