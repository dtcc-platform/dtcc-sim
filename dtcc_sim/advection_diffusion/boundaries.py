"""Explicit boundary specifications for conservative scalar transport."""

from dataclasses import dataclass
from numbers import Integral


@dataclass(frozen=True)
class TransportBoundary:
    """Classify exterior facets by physical midpoint selector or integer tags.

    Kinds: concentration prescribes nodal values; closed sets zero total normal
    scalar flux; outflow imposes advective P1 face moments. Open boundaries
    use prescribed background for incoming flow and interior concentration for
    outgoing flow in P1 face moments.
    A selector receives coordinates shaped (3, number_of_exterior_facets) and
    returns one Boolean per facet midpoint. Tag selectors require facet_tags
    from the same mesh. Concentration values are scalars, scalar same-mesh UFL
    expressions/Functions, or callbacks receiving coordinates shaped (3, N).
    """

    kind: str
    selector: object = None
    tags: tuple[int, ...] = ()
    value: object = None

    def __post_init__(self):
        if self.kind not in ("concentration", "closed", "outflow", "open"):
            raise ValueError("Boundary kind must be concentration, closed, outflow, or open")
        tags = self.tags
        if isinstance(tags, Integral) and not isinstance(tags, bool):
            tags = (int(tags),)
        else:
            try:
                tags = tuple(tags)
            except TypeError as exc:
                raise ValueError("tags must contain integer facet tags") from exc
        if any(isinstance(tag, bool) or not isinstance(tag, Integral) for tag in tags):
            raise ValueError("tags must contain integers")
        object.__setattr__(self, "tags", tuple(int(tag) for tag in tags))
        if (self.selector is None) == (not tags):
            raise ValueError("Specify exactly one boundary selector or nonempty tags")
        if self.selector is not None and not callable(self.selector):
            raise TypeError("Boundary selector must be callable")
        if self.kind in ("concentration", "open") and self.value is None:
            raise ValueError("A concentration or open boundary requires an explicit value")
        if self.kind not in ("concentration", "open") and self.value is not None:
            raise ValueError("Only concentration and open boundaries accept a value")
