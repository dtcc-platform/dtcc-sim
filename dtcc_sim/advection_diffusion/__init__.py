"""Experimental steady transport APIs with numerical classes loaded on demand."""

from .parameters import AdvectionDiffusionParameters, BoundedAdvectionDiffusionParameters
from .boundaries import TransportBoundary

__all__ = ["AdvectionDiffusionParameters", "AdvectionDiffusionSolver",
           "BoundedAdvectionDiffusionParameters", "BoundedAdvectionDiffusionSolver", "TransportBoundary"]


def __getattr__(name):
    if name == "AdvectionDiffusionSolver":
        from .solver import AdvectionDiffusionSolver
        globals()[name] = AdvectionDiffusionSolver
        return AdvectionDiffusionSolver
    if name == "BoundedAdvectionDiffusionSolver":
        from .bounded_solver import BoundedAdvectionDiffusionSolver
        globals()[name] = BoundedAdvectionDiffusionSolver
        return BoundedAdvectionDiffusionSolver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
