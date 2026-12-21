"""Same-frame coefficient sampling without implicit finite-element projection."""

import numpy as np
import ufl
from dolfinx import fem


class Coefficient:
    """Sample a constant, same-mesh expression, or physical-coordinate callback."""

    def __init__(self, domain, value, shape, name):
        self.domain, self.shape, self.name = domain, shape, name
        self.constant = self.expression = self.callback = None
        self.expressions = {}
        if callable(value) and not isinstance(value, ufl.core.expr.Expr):
            self.callback = value
        elif isinstance(value, (tuple, list, np.ndarray)) or np.isscalar(value):
            array = np.asarray(value)
            if array.dtype.kind not in "fi" or array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"{name} must contain finite real values with shape {shape}")
            self.constant = array.astype(float, copy=True)
        else:
            try:
                self.expression = ufl.as_ufl(value)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"{name} must be a constant, same-mesh expression, or callback") from exc
            if self.expression.ufl_shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            if any(d != domain.ufl_domain() for d in ufl.domain.extract_domains(self.expression)):
                raise ValueError(f"{name} must use the supplied mesh")
            if not ufl.domain.extract_domains(self.expression):
                try:
                    values = float(self.expression) if shape == () else [float(self.expression[i]) for i in range(shape[0])]
                    self.constant = np.array(values, dtype=float)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{name} without a mesh domain must be a real constant") from exc
                if not np.isfinite(self.constant).all():
                    raise ValueError(f"{name} must be finite")
                self.expression = None

    def physical(self, points):
        shape = points.shape[:-1] + self.shape
        if self.constant is not None:
            return np.broadcast_to(self.constant, shape).copy()
        values = np.asarray(self.callback(points.reshape(-1, 3).T.copy()))
        expected = self.shape + (int(np.prod(points.shape[:-1])),)
        if self.shape == () and values.shape == ():
            values = np.full(expected, values)
        if values.dtype.kind not in "fi" or values.shape != expected or not np.isfinite(values).all():
            raise ValueError(f"{self.name} callback must return finite real values with shape {expected}")
        return np.moveaxis(values, -1, 0).reshape(shape).astype(float, copy=False)

    def sample(self, reference, cells, physical):
        if self.expression is None:
            return self.physical(physical)
        key = np.ascontiguousarray(reference).tobytes()
        if key not in self.expressions:
            self.expressions[key] = fem.Expression(self.expression, reference, comm=self.domain.comm)
        values = self.expressions[key].eval(self.domain, cells).reshape(physical.shape[:-1] + self.shape)
        if not np.isfinite(values).all():
            raise ValueError(f"{self.name} is nonfinite at assembly samples")
        return values

    def nodal(self, space):
        if self.expression is None:
            return self.physical(space.tabulate_dof_coordinates())
        value = fem.Function(space)
        value.interpolate(fem.Expression(self.expression, space.element.interpolation_points, comm=self.domain.comm))
        if not np.isfinite(value.x.array).all():
            raise ValueError(f"{self.name} is nonfinite at boundary nodes")
        return value.x.array.copy()
