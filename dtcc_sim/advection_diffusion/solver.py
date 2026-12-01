"""Steady conservative passive-scalar transport with residual-based SUPG.

Solve div(velocity*c - diffusivity*grad(c)) = source on an affine simplicial
DOLFINx mesh. Strong Dirichlet data are supplied on selected facets; all other
facets have zero diffusive normal flux. Advective flux is determined by velocity.
This numerical interface uses the supplied mesh frame and does not mutate it.
"""

from pathlib import Path
import json
import uuid

import basix
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
import dolfinx
from dolfinx import fem, io, mesh as dmesh
from dolfinx.fem.petsc import LinearProblem
import ufl

from .parameters import AdvectionDiffusionParameters


def _streamline_tau(mesh, velocity, diffusivity):
    """Directional P1 cell length and the classical coth(Pe)-1/Pe parameter.

    The length is 2|u|/sum_i |u.grad(phi_i)| for barycentric basis functions.
    The coth expression is optimal for the uniform 1D constant-coefficient
    problem; its multidimensional extension is a modelling choice, not a
    positivity guarantee. Series and asymptotic branches avoid cancellation.
    """
    tdim, gdim = mesh.topology.dim, mesh.geometry.dim
    inverse = ufl.JacobianInverse(mesh)
    gradients = [ufl.as_vector([inverse[i, j] for j in range(gdim)])
                 for i in range(tdim)]
    gradients.append(-sum(gradients))
    speed = ufl.sqrt(ufl.dot(velocity, velocity))
    safe_speed = ufl.max_value(speed, 1e-14)
    directional_sum = sum(abs(ufl.dot(velocity, gradient)) for gradient in gradients)
    length = 2*safe_speed/ufl.max_value(directional_sum, 1e-30)
    pe = safe_speed*length/(2*diffusivity)
    safe_pe = ufl.max_value(pe, 1e-12)
    small = pe/3-pe**3/45+2*pe**5/945
    ordinary = 1/ufl.tanh(safe_pe)-1/safe_pe
    chi = ufl.conditional(ufl.lt(pe, 1e-3), small,
                          ufl.conditional(ufl.gt(pe, 50.), 1-1/safe_pe, ordinary))
    return ufl.conditional(ufl.gt(speed, 1e-14), length*chi/(2*safe_speed), 0.)


def _diffusivity_range(mesh, coefficient):
    """Check positivity at assembly quadrature points and cell vertices.

    Samples are not a proof of global positivity for arbitrary UFL expressions.
    """
    cell = basix.CellType[mesh.ufl_domain().ufl_cell().cellname]
    points, _ = basix.make_quadrature(cell, 6)
    points = np.concatenate((points, basix.cell.geometry(cell)))
    cells = np.arange(mesh.topology.index_map(mesh.topology.dim).size_local,
                      dtype=np.int32)
    values = fem.Expression(coefficient, points).eval(mesh, cells)
    minimum = mesh.comm.allreduce(float(values.min()) if values.size else np.inf, op=MPI.MIN)
    maximum = mesh.comm.allreduce(float(values.max()) if values.size else -np.inf, op=MPI.MAX)
    finite = mesh.comm.allreduce(bool(np.isfinite(values).all()), op=MPI.LAND)
    if not finite or minimum <= 0:
        raise ValueError("Diffusivity must be finite and strictly positive at assembly samples")
    return minimum, maximum


class AdvectionDiffusionSolver:
    """Numerical prototype for steady transport with explicit boundary data.

    ``dirichlet`` is a sequence of (facet-selector, value) pairs. Values may
    be scalars, interpolation callbacks, or scalar UFL expressions. Source
    and velocity may be UFL expressions; a tuple supplies constant velocity.
    Optional diffusivity overrides params.diffusivity with a scalar or same-mesh
    scalar UFL coefficient. Positivity is checked at cell quadrature points and
    vertices before assembly.
    Meshes must be local metric affine intervals, triangles or tetrahedra.
    The result of simulate() is a DOLFINx scalar Function, not a Core model.
    """

    def __init__(self, *, mesh, velocity, source, dirichlet, params=None,
                 output_dir=None, diffusivity=None):
        if not dolfinx.__version__.startswith("0.11."):
            raise RuntimeError("Advection–diffusion requires DOLFINx 0.11.x")
        if np.dtype(PETSc.ScalarType) != np.dtype("float64"):
            raise RuntimeError("Advection–diffusion requires real Float64 PETSc")
        self.params = params if params is not None else AdvectionDiffusionParameters()
        if not isinstance(self.params, AdvectionDiffusionParameters):
            raise TypeError("params must be AdvectionDiffusionParameters")
        if mesh.geometry.cmaps[0].degree != 1 or mesh.topology.cell_type not in (
                dmesh.CellType.interval, dmesh.CellType.triangle, dmesh.CellType.tetrahedron):
            raise ValueError("Use an affine simplicial numerical mesh")
        if np.isscalar(source) and not np.isfinite(source):
            raise ValueError("Source must be finite")
        if isinstance(velocity, (tuple, list, np.ndarray)):
            array = np.asarray(velocity)
            if array.dtype.kind not in "fi" or not np.isfinite(array).all():
                raise ValueError("Velocity must contain finite real values")
        self.mesh = mesh
        self.velocity = (ufl.as_vector(velocity) if isinstance(velocity, (tuple, list, np.ndarray))
                         else velocity)
        self.source = (fem.Constant(mesh, PETSc.ScalarType(float(source)))
                       if np.isscalar(source) or isinstance(source, ufl.constantvalue.Zero)
                       else ufl.as_ufl(source))
        if self.velocity.ufl_shape != (mesh.geometry.dim,) or self.source.ufl_shape != ():
            raise ValueError("Velocity must match mesh dimension and source must be scalar")
        for coefficient in (self.velocity, self.source):
            domains = ufl.domain.extract_domains(coefficient)
            if any(domain != mesh.ufl_domain() for domain in domains):
                raise ValueError("Source and velocity must use the supplied mesh")
        value = self.params.diffusivity if diffusivity is None else diffusivity
        self._constant_diffusivity = None
        if np.isscalar(value):
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0:
                raise ValueError("Diffusivity must be finite and strictly positive")
            self._constant_diffusivity = float(value)
            self.diffusivity = fem.Constant(mesh, PETSc.ScalarType(value))
        else:
            self.diffusivity = ufl.as_ufl(value)
        if self.diffusivity.ufl_shape != ():
            raise ValueError("Diffusivity must be scalar")
        if any(domain != mesh.ufl_domain()
               for domain in ufl.domain.extract_domains(self.diffusivity)):
            raise ValueError("Diffusivity must use the supplied mesh")
        self.dirichlet = tuple(dirichlet)
        if not self.dirichlet:
            raise ValueError("This prototype requires Dirichlet boundary data")
        self.output_dir = Path(output_dir).expanduser().resolve() if output_dir else None
        self.solution = None
        self.diagnostics = {}

    def simulate(self):
        """Solve and return concentration; report algebraic residual and extrema."""
        self.solution = None
        self.diagnostics = {}
        mesh = self.mesh
        V = fem.functionspace(mesh, ("Lagrange", 1))
        concentration, test = ufl.TrialFunction(V), ufl.TestFunction(V)
        diffusivity = self.diffusivity
        dmin, dmax = _diffusivity_range(mesh, diffusivity)
        transport = ufl.div(self.velocity*concentration)
        measure = ufl.Measure("dx", domain=mesh, metadata={"quadrature_degree": 6})
        a = (diffusivity*ufl.inner(ufl.grad(concentration), ufl.grad(test))
             + transport*test)*measure
        rhs = self.source*test*measure
        if self.params.stabilization == "supg":
            tau = _streamline_tau(mesh, self.velocity, diffusivity)
            direction = ufl.dot(self.velocity, ufl.grad(test))
            strong_operator = transport-ufl.div(diffusivity*ufl.grad(concentration))
            a += tau*direction*strong_operator*measure
            rhs += tau*direction*self.source*measure
        bcs = []
        covered = set()
        for selector, value in self.dirichlet:
            facets = dmesh.locate_entities_boundary(mesh, mesh.topology.dim-1, selector)
            dofs = fem.locate_dofs_topological(V, mesh.topology.dim-1, facets)
            if covered.intersection(map(int, dofs)):
                raise ValueError("Dirichlet selectors must not overlap at a degree of freedom")
            covered.update(map(int, dofs))
            data = fem.Function(V)
            if isinstance(value, ufl.core.expr.Expr):
                data.interpolate(fem.Expression(value, V.element.interpolation_points))
            elif callable(value):
                data.interpolate(value)
            elif np.isscalar(value):
                if not np.isfinite(value):
                    raise ValueError("Dirichlet values must be finite")
                data.x.array[:] = value
            else:
                raise TypeError("Dirichlet data must be scalar, a callback or a UFL expression")
            if not np.isfinite(data.x.array).all():
                raise ValueError("Dirichlet values must be finite")
            bcs.append(fem.dirichletbc(data, dofs))
        count = mesh.comm.allreduce(len(covered), op=MPI.SUM)
        if not count:
            raise ValueError("Dirichlet selectors did not match the mesh boundary")
        problem = LinearProblem(a, rhs, bcs=bcs,
            petsc_options_prefix=f"advection_diffusion_{uuid.uuid4().hex}_",
            petsc_options={"ksp_type": "preonly", "pc_type": "lu",
                           "ksp_error_if_not_converged": True})
        result = problem.solve()
        result.name = "concentration"
        reason = int(problem.solver.getConvergedReason())
        residual = problem.b.duplicate()
        try:
            problem.A.mult(result.x.petsc_vec, residual)
            residual.axpy(-1., problem.b)
            absolute = float(residual.norm())
            relative = absolute/max(float(problem.b.norm()), 1e-30)
        finally:
            residual.destroy()
        owned = V.dofmap.index_map.size_local*V.dofmap.index_map_bs
        values = result.x.array[:owned]
        minimum = mesh.comm.allreduce(float(values.min()) if len(values) else np.inf, op=MPI.MIN)
        maximum = mesh.comm.allreduce(float(values.max()) if len(values) else -np.inf, op=MPI.MAX)
        finite = mesh.comm.allreduce(bool(np.isfinite(values).all()), op=MPI.LAND)
        self.diagnostics = dict(stabilization=self.params.stabilization,
            diffusivity=self._constant_diffusivity,
            diffusivity_sample_min=dmin, diffusivity_sample_max=dmax,
            diffusivity_sampling="cell quadrature degree 6 and vertices",
            ksp_reason=reason,
            absolute_algebraic_residual=absolute, relative_algebraic_residual=relative,
            concentration_min=minimum, concentration_max=maximum,
            finite=bool(finite), dolfinx=dolfinx.__version__,
            petsc=list(PETSc.Sys.getVersion()), scalar_type=str(np.dtype(PETSc.ScalarType)))
        if not finite or reason <= 0 or relative > 1e-10:
            raise RuntimeError(f"Advection–diffusion linear solve failed: {self.diagnostics}")
        self.solution = result
        if self.output_dir:
            if mesh.comm.rank == 0:
                self.output_dir.mkdir(parents=True, exist_ok=True)
            mesh.comm.barrier()
            with io.XDMFFile(mesh.comm, self.output_dir/"concentration.xdmf", "w") as output:
                output.write_mesh(mesh)
                output.write_function(result)
            if mesh.comm.rank == 0:
                (self.output_dir/"diagnostics.json").write_text(json.dumps(self.diagnostics, indent=2)+"\n")
        return result
