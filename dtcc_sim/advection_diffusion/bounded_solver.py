"""Opt-in serial conservative bounded transport on local affine tetrahedra."""

import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
import dolfinx
import ufl
from dolfinx import fem, io, mesh as dmesh
from dtcc_core.common import get_python_logger
from petsc4py import PETSc
from ..timing import phase
from .parameters import BoundedAdvectionDiffusionParameters
from .boundaries import TransportBoundary
from ._bounded_coefficients import Coefficient


_logger = get_python_logger("dtcc-sim")


def _hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _readonly(array):
    result = np.array(array, copy=True)
    result.flags.writeable = False
    return result


class BoundedAdvectionDiffusionSolver:
    """Solve steady div(beta*c-D*grad(c))=source with CG1/BDM1 constraints.

    Concentration is bounded during the solve. Every exterior facet needs one
    TransportBoundary. Core VolumeMesh inputs return a separate Core VolumeMesh;
    callbacks use input coordinates and numerical assembly uses a local frame.
    DOLFINx inputs share their supplied local metric frame and return a Function.
    Backend concentration and conservative flux remain available on the solver.
    The method requires serial real Float64 DOLFINx 0.11, SciPy and PETSc MUMPS.
    """

    def __init__(self, *, mesh, velocity, source, boundaries, facet_tags=None,
                 diffusivity=None, params=None, output_dir=None, mesh_crs=None, concentration_unit="1"):
        if not dolfinx.__version__.startswith("0.11."):
            raise RuntimeError("Bounded transport requires DOLFINx 0.11.x")
        if np.dtype(PETSc.ScalarType) != np.dtype("float64"):
            raise RuntimeError("Bounded transport requires real Float64 PETSc")
        if not isinstance(concentration_unit, str) or not concentration_unit.strip():
            raise ValueError("concentration_unit must be a nonempty unit string")
        self.concentration_unit = concentration_unit.strip()
        self._native = None
        from dtcc_core.model import VolumeMesh
        boundaries = tuple(boundaries)
        if not boundaries or any(not isinstance(b, TransportBoundary) for b in boundaries):
            raise TypeError("boundaries must contain TransportBoundary specifications")
        if isinstance(mesh, VolumeMesh):
            if facet_tags is not None:
                raise ValueError("Core meshes carry boundary markers; omit facet_tags")
            if not PETSc.Sys.hasExternalPackage("mumps"):
                raise RuntimeError("Bounded transport requires PETSc built with MUMPS")
            if importlib.util.find_spec("scipy") is None:
                raise RuntimeError("Install dtcc-sim[advection-diffusion] for bounded transport")
            from ._bounded_native import NativeTransport
            self._native = NativeTransport(mesh, boundaries, mesh_crs)
            mesh, facet_tags = self._native.mesh, self._native.tags
            velocity = self._native.coefficient(velocity, (3,), "velocity")
            source = self._native.coefficient(source, (), "source")
            if diffusivity is not None:
                diffusivity = self._native.coefficient(diffusivity, (), "diffusivity")
            boundaries = self._native.boundaries(boundaries)
        elif mesh_crs is not None:
            raise ValueError("mesh_crs is supported for Core VolumeMesh inputs")
        if mesh.comm.size != 1:
            raise RuntimeError("Bounded transport currently requires one MPI rank")
        if mesh.topology.cell_type != dmesh.CellType.tetrahedron or mesh.geometry.cmaps[0].degree != 1:
            raise ValueError("Bounded transport requires affine tetrahedral meshes")
        if mesh.geometry.x.dtype != np.dtype("float64") or not np.isfinite(mesh.geometry.x).all():
            raise ValueError("Use finite Float64 mesh coordinates in a local metric frame")
        if not PETSc.Sys.hasExternalPackage("mumps"):
            raise RuntimeError("Bounded transport requires PETSc built with MUMPS; use the real FEniCSx runtime with MUMPS")
        if importlib.util.find_spec("scipy") is None:
            raise RuntimeError("Install dtcc-sim[advection-diffusion] for the bounded transport backend")
        self.params = params if params is not None else BoundedAdvectionDiffusionParameters()
        if not isinstance(self.params, BoundedAdvectionDiffusionParameters):
            raise TypeError("params must be BoundedAdvectionDiffusionParameters")
        self.mesh = mesh
        self.boundaries = tuple(boundaries)
        if not self.boundaries or any(not isinstance(b, TransportBoundary) for b in self.boundaries):
            raise TypeError("boundaries must contain TransportBoundary specifications")
        self.facet_tags = facet_tags
        self._velocity = Coefficient(mesh, velocity, (3,), "velocity")
        self._source = Coefficient(mesh, source, (), "source")
        self._diffusivity = Coefficient(mesh, self.params.diffusivity if diffusivity is None else diffusivity, (), "diffusivity")
        self._boundary_data = [(b, Coefficient(mesh, b.value, (), "concentration boundary") if b.kind in ("concentration", "open") else None) for b in self.boundaries]
        self.output_dir = Path(output_dir).expanduser().resolve() if output_dir else None
        self._reset()

    @classmethod
    def _from_native_backend(cls, adapter, *, velocity, source, diffusivity,
                             boundaries, facet_tags, params, output_dir=None,
                             concentration_unit="1"):
        """Bind same-backend wind expressions without a field projection."""
        solver = cls(
            mesh=adapter.mesh, velocity=velocity,
            source=adapter.coefficient(source, (), "source"),
            diffusivity=diffusivity, boundaries=adapter.boundaries(boundaries),
            facet_tags=facet_tags, params=params, output_dir=output_dir,
            concentration_unit=concentration_unit,
        )
        solver._native = adapter
        return solver

    def _reset(self):
        self.solution = None
        self.result = None
        self.diagnostics = {}
        for name in ("flux_moments", "face_vertices", "cell_flux", "cell_balance_errors",
                     "cell_face_indices", "cell_face_signs", "cell_source_integrals"):
            setattr(self, name, None)
        self.boundary_faces = {}

    def simulate(self):
        """Return a Core VolumeMesh for native input, otherwise a backend Function."""
        if self._native is None:
            return self._simulate()
        from ..coordinates import write_coordinate_frame, input_mesh_coordinates
        from . import _bounded_native
        adapter = self._native
        self.mesh.geometry.x[:] = adapter.frame.to_local(adapter.original_backend_coordinates)
        output_dir = self.output_dir
        self.output_dir = None
        try:
            self._simulate()
            self.diagnostics["coordinate_frame"] = adapter.frame.as_dict()
            self.diagnostics["concentration_unit"] = self.concentration_unit
            self.diagnostics["provenance"]["native_adapter_sha256"] = hashlib.sha256(Path(_bounded_native.__file__).read_bytes()).hexdigest()
            self.diagnostics["provenance"]["input_vertices_sha256"] = _hash(adapter.template.vertices)
            self.diagnostics["provenance"]["input_cells_sha256"] = _hash(adapter.template.cells)
            self.result = adapter.result(self, self.concentration_unit)
            if output_dir is not None:
                output_dir.mkdir(parents=True, exist_ok=True)
                self.mesh._dtcc_coordinate_frame = adapter.frame
                self.mesh._dtcc_input_coordinates = adapter.original_backend_coordinates
                with input_mesh_coordinates(self.mesh):
                    with io.XDMFFile(self.mesh.comm, output_dir/"concentration.xdmf", "w") as output:
                        output.write_mesh(self.mesh)
                        output.write_function(self.solution)
                self.result.save(output_dir/"transport.vtu")
                write_coordinate_frame(output_dir/"concentration.xdmf", adapter.frame)
                (output_dir/"diagnostics.json").write_text(json.dumps(self.diagnostics, indent=2)+"\n")
            return self.result
        except Exception:
            self.solution = self.result = None
            raise
        finally:
            self.output_dir = output_dir
            self.mesh.geometry.x[:] = adapter.original_backend_coordinates

    def _simulate(self):
        """Assemble and solve on the supplied numerical coordinate frame."""
        from . import _bounded_assembly, _bounded_kernel, _bounded_qp, _bounded_coefficients, parameters, boundaries
        import scipy
        import sys
        self._reset()
        coordinates = self.mesh.geometry.x.copy()
        coefficients = [self._velocity, self._source, self._diffusivity]+[c for _, c in self._boundary_data if c is not None]
        snapshots = []
        for coefficient in coefficients:
            if coefficient.expression is not None:
                for field in ufl.algorithms.extract_coefficients(coefficient.expression):
                    if isinstance(field, fem.Function):
                        snapshots.append((field, field.x.array.copy()))
        _logger.info("Assembling bounded transport")
        with phase("transport_assembly"):
            m = _bounded_assembly.assemble(self.mesh, self._velocity, self._diffusivity, self._source,
                                           self._boundary_data, self.facet_tags, self.params)
        N = m["N"]
        free = np.setdiff1d(np.arange(len(m["g"])), m["fixed"])
        full = np.zeros(len(m["g"]))
        full[m["fixed"]] = m["fixed_values"]
        lower = np.full(len(free), -np.inf)
        upper = np.full(len(free), np.inf)
        if self.params.lower_bound is not None:
            lower[free < N] = self.params.lower_bound
        if self.params.upper_bound is not None:
            upper[free < N] = self.params.upper_bound
        _logger.info(f"Solving bounded transport with {len(free):,} free unknowns")
        try:
            with phase("transport_solve"):
                reduced, _, report = _bounded_qp.solve_qp(
                    m["H"][free][:, free], m["g"][free]-m["H"][free][:, m["fixed"]]@m["fixed_values"],
                    m["constraints"][:, free], m["rhs"]-m["constraints"][:, m["fixed"]]@m["fixed_values"],
                    lower, upper, max_iterations=self.params.max_iterations, tolerance=1e-10,
                    linear_solve=_bounded_qp.mumps_solve)
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(f"Bounded transport solve failed; check boundary/source feasibility and max_iterations: {exc}") from exc
        full[free] = reduced
        c, q = full[:N], full[N:]
        g = m["geometry"]
        cell_defect = (g["signs"]*q[g["ids"]]).sum(axis=1)-m["source"]
        qcoeff = np.einsum("tvai,ti->tva", g["coeff"], q[g["ids"]])
        geometric_defect = np.einsum("tva,tva->t", qcoeff, g["gradients"])*g["volumes"]-m["source"]
        flux = {kind: float(sum(q[3*f:3*f+3].sum() for f, value in m["face_types"].items() if value == kind)) for kind in ("concentration", "closed", "outflow", "open")}
        high_x, high_lam, high_w = _bounded_kernel.rule(max(18, m["source_degree"]+8))
        high_source = np.empty(len(m["cells"]))
        source_l1 = 0.
        for t, cell in enumerate(m["cells"]):
            p = high_lam@m["points"][cell]
            values = self._source.sample(high_x, np.array([t], dtype=np.int32), p[None, ...])[0]
            weights = high_w*6*g["volumes"][t]
            high_source[t] = weights@values
            source_l1 += float(weights@abs(values))
        source_error = float(abs(high_source-m["source"]).sum())
        closed_max = max((float(abs(q[3*f:3*f+3]).max()) for f, kind in m["face_types"].items() if kind == "closed"), default=0.)
        outlet_error = float(abs(m["outlet"]@full-m["outlet_rhs"]).max(initial=0.))
        open_audit = _bounded_assembly.audit_open_boundary(m, self._velocity, c, q)
        bounds = bool((self.params.lower_bound is None or c.min() >= self.params.lower_bound-1e-12)
                      and (self.params.upper_bound is None or c.max() <= self.params.upper_bound+1e-12))
        report.update(constraint_residual_normalization="rhs L2; max(1,row throughput L2) for homogeneous reduced rhs", formulation="bounded_mixed_cg1_bdm1", cells=len(m["cells"]),
            concentration_dofs=N, flux_dofs=len(q), concentration_min=float(c.min()), concentration_max=float(c.max()),
            source_total=float(m["source"].sum()), source_quadrature_error=source_error,
            source_quadrature_relative_error=source_error/max(source_l1, 1e-30),
            maximum_cell_balance_error=float(abs(cell_defect).max()),
            sum_absolute_cell_balance_errors=float(abs(cell_defect).sum()),
            geometric_divergence_balance_error=float(abs(geometric_defect).max()),
            flux_by_boundary=flux, global_budget_error=float(abs(sum(flux.values())-m["source"].sum())),
            closed_wall_normal_flux_max=closed_max, maximum_outlet_moment_residual=outlet_error,
            diffusivity_min=float(min(m["diffusivity_samples"].min(), m["diffusivity_vertex_samples"].min())), diffusivity_max=float(max(m["diffusivity_samples"].max(), m["diffusivity_vertex_samples"].max())),
            objective_quadrature_degree=m["degree"], source_quadrature_degree=m["source_degree"],
            open_boundary_quadrature_degree=m["open_degree"],
            source_audit_quadrature_degree=max(18, m["source_degree"]+8), boundary_conditions=m["boundary_summary"],
            open_boundary_audit=open_audit, parameters=dataclasses.asdict(self.params))
        report["checks"] = dict(bounds=bounds, kkt=report["relative_kkt_residual"] <= 1e-10,
            constraints=report["relative_balance_residual"] <= 1e-10,
            source=source_error < 1e-8 and report["source_quadrature_relative_error"] < 1e-8,
            local_conservation=report["sum_absolute_cell_balance_errors"] < 1e-8,
            global_conservation=report["global_budget_error"] < 1e-8,
            geometric_divergence=report["geometric_divergence_balance_error"] < 1e-10,
            closed_walls=closed_max < 1e-12, outlet_moments=outlet_error < 1e-10,
            open_boundary_quadrature=open_audit["passed"])
        report["passed"] = all(report["checks"].values())
        report["provenance"] = dict(reference="https://arxiv.org/abs/1506.06099v2",
            formulation="weighted primitive Type-2 CG1/BDM1 adaptation; not stabilized section4.3",
            dolfinx=dolfinx.__version__, scipy=scipy.__version__, numpy=np.__version__, petsc=PETSc.Sys.getVersion(), scalar="float64", mpi_ranks=1,
            numerical_source_sha256={Path(module.__file__).name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                for module in (_bounded_assembly, _bounded_kernel, _bounded_qp, _bounded_coefficients, parameters, boundaries, sys.modules[__name__])},
            mesh_coordinates_sha256=_hash(coordinates), cell_connectivity_sha256=_hash(m["cells"]),
            wind_samples_sha256=_hash(m["wind_samples"]), diffusivity_samples_sha256=_hash(m["diffusivity_samples"]),
            source_cell_integrals_sha256=_hash(m["source"]),
            objective_csr_sha256={k: _hash(getattr(m["H"], k)) for k in ("indptr", "indices", "data")},
            constraint_csr_sha256={k: _hash(getattr(m["constraints"], k)) for k in ("indptr", "indices", "data")},
            objective_linear_sha256=_hash(m["g"]), fixed_ids_sha256=_hash(m["fixed"]),
            fixed_values_sha256=_hash(m["fixed_values"]),
            boundary_assignment_sha256=_hash(np.array([(f, ("concentration", "closed", "outflow", "open").index(kind)) for f, kind in sorted(m["face_types"].items())], dtype=np.int64)))
        self.diagnostics = report
        if not report["passed"]:
            raise RuntimeError(f"Bounded transport acceptance failed: {[k for k,v in report['checks'].items() if not v]}")
        np.testing.assert_array_equal(self.mesh.geometry.x, coordinates)
        for field, values in snapshots:
            np.testing.assert_array_equal(field.x.array, values)
        concentration = fem.Function(m["V"], name="concentration")
        concentration.x.array[:] = c
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            with io.XDMFFile(self.mesh.comm, self.output_dir/"concentration.xdmf", "w") as output:
                output.write_mesh(self.mesh)
                output.write_function(concentration)
            (self.output_dir/"diagnostics.json").write_text(json.dumps(report, indent=2)+"\n")
        self.flux_moments = _readonly(q.reshape(-1, 3))
        self.face_vertices = _readonly(g["faces"])
        self.cell_face_indices = _readonly(g["face_ids"])
        self.cell_face_signs = _readonly(g["signs"][:, ::3])
        self.cell_source_integrals = _readonly(m["source"])
        self.cell_flux = _readonly(qcoeff.mean(axis=1))
        self.cell_balance_errors = _readonly(geometric_defect)
        self.boundary_faces = {kind: _readonly(np.array([f for f,v in m["face_types"].items() if v == kind], dtype=np.int32)) for kind in flux}
        self.solution = concentration
        return concentration
