"""Settings for steady passive-scalar transport on a numerical mesh."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class AdvectionDiffusionParameters:
    """Constant diffusivity [m²/s] and optional residual-based SUPG."""

    diffusivity: float = .01
    stabilization: str = "supg"

    def __post_init__(self):
        if (isinstance(self.diffusivity, bool)
                or not isinstance(self.diffusivity, (int, float))
                or not math.isfinite(self.diffusivity) or self.diffusivity <= 0):
            raise ValueError("diffusivity must be finite and strictly positive")
        if self.stabilization not in ("supg", "none"):
            raise ValueError("stabilization must be 'supg' or 'none'")


@dataclass(frozen=True)
class BoundedAdvectionDiffusionParameters:
    """Serial CG1/BDM1 transport settings with explicit concentration bounds."""

    diffusivity: float = .01
    lower_bound: float | None = 0.
    upper_bound: float | None = None
    quadrature_degree: int = 10
    source_quadrature_degree: int | None = None
    max_iterations: int = 100
    open_quadrature_degree: int = 12

    def __post_init__(self):
        from numbers import Integral, Real
        if isinstance(self.diffusivity, bool) or not isinstance(self.diffusivity, Real) or not math.isfinite(self.diffusivity) or self.diffusivity <= 0:
            raise ValueError("diffusivity must be finite and strictly positive")
        object.__setattr__(self, "diffusivity", float(self.diffusivity))
        for name in ("lower_bound", "upper_bound"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)):
                raise ValueError(f"{name} must be a finite real number or None")
            if value is not None:
                object.__setattr__(self, name, float(value))
        if self.lower_bound is not None and self.upper_bound is not None and self.lower_bound >= self.upper_bound:
            raise ValueError("lower_bound must be smaller than upper_bound")
        for name in ("quadrature_degree", "source_quadrature_degree", "max_iterations", "open_quadrature_degree"):
            value = getattr(self, name)
            if name == "source_quadrature_degree" and value is None:
                continue
            minimum = 1 if name == "max_iterations" else 6 if name == "open_quadrature_degree" else 2
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
            object.__setattr__(self, name, int(value))
