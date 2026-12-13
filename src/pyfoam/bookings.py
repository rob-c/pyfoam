"""What a build leaves behind for the histograms of ``TFoam`` that no event depends on.

ROOT fills three sets of them as it goes: ``fHistEdg``, the weights of one cell's exploration
along each edge, emptied for the next cell; ``fHistDbg``, the search for that cell's cut, drawn
over the last cell's; and ``fHistWt``, the weights of the events made. They are looked at when
a foam is written, or when somebody debugs one, so what is kept here as the build goes is only
what they can be made from: the last exploration's points, each cell's edges and the events'
weights.
"""

from __future__ import annotations

from array import array
from typing import Any, NamedTuple

import numpy as np

from .search import carve_total, deepest_valley, varedu_levels
from .tally import Tally

__all__ = ["Bookings", "Explored"]

#: ``fHistWt``'s bins, and how far past the largest weight rejection allows it goes.
WEIGHT_BINS = 100
WEIGHT_RANGE = 1.5


class Explored(NamedTuple):
    """What ``Explore`` found out about one cell, and what it found it out from."""

    best: int
    xdiv: float
    intg: float
    driv: float
    prim: float
    #: The points, as fractions of the cell, and the weight of each.
    alpha: Any
    weights: Any
    #: The weights along each edge, a row of bins for each.
    edges: Any
    #: The sum of the weights, and of their squares.
    sums: list[float]

    @property
    def effective(self) -> float:
        """How many events of one weight the exploration was worth, ``(sum w)**2 / sum w**2``."""
        return effective(self.sums)


def effective(sums: list[float]) -> float:
    """The effective number of events of weights summing to ``sums[0]``, squares ``sums[1]``."""
    return 0.0 if sums[1] == 0.0 else sums[0] * sums[0] / sums[1]


class Bookings:
    """A foam's histograms, made when they are asked for."""

    def __init__(self, name: str, dim: int, bins: int, opt_drive: int, max_weight: float) -> None:
        self._name, self._dim, self._bins = name, dim, bins
        self._carved = opt_drive != 1
        self._weights = Tally(
            "HistWt", "Histogram of MC weight", WEIGHT_BINS, 0.0, WEIGHT_RANGE * max_weight)
        #: ``fNEffev``: how many events of weight one the whole build was worth.
        self.effective = 0
        self._cells = 0
        self._searched: list[Any] = []
        self._last: Explored | None = None
        self._generated = array("d")
        self._held: tuple[list[Tally], list[Tally]] | None = None

    def hold(self, weights: Tally, edges: list[Tally], search: list[Tally]) -> None:
        """Take up the histograms of a foam built before, which no exploration here made."""
        self._weights = weights
        self._held = edges, search

    def explored(self, result: Explored) -> None:
        """One more cell explored: its effective events, and what its histograms hold."""
        self.effective += int(result.effective)
        self._cells += 1
        self._last = result
        if self._carved:
            self._searched.append(result.edges)

    def generated(self, weight: float) -> None:
        """One more event's weight, before any rejection."""
        self._generated.append(weight)

    def generated_many(self, weights: Any) -> None:
        """A batch of events' weights."""
        self.weights().fill_many(weights, np.ones(weights.shape))

    def weights(self) -> Tally:
        """``fHistWt``: the weights of the events made."""
        waiting, self._generated = self._generated, array("d")
        self._weights.fill((weight, 1.0) for weight in waiting)
        return self._weights

    def edges(self) -> list[Tally]:
        """``fHistEdg``: along each edge, the weights of the last cell explored."""
        if self._held is not None:
            return self._held[0]
        made = [self._edge("HistEdge", "Edge Histogram No. ", k, True) for k in range(self._dim)]
        if self._last is not None:
            for k, tally in enumerate(made):
                points = self._last.alpha[:, k].tolist()
                tally.fill(zip(points, self._last.weights.tolist(), strict=True))
        return made

    def search(self) -> list[Tally]:
        """``fHistDbg``: along each edge, the bins of the cut the last search settled on and the
        bins outside it. Nothing empties these, so their entries are every cell's."""
        if self._held is not None:
            return self._held[1]
        made = [self._edge("HistDebug", "Debug Histogram ", k, False) for k in range(self._dim)]
        for edges in self._searched:
            _draw_valleys(made, edges)
        if not self._carved and self._last is not None:
            levels = varedu_levels(
                self._last.sums, self._last.edges, self._squares(), float(len(self._last.weights)))
            for tally, row in zip(made, levels, strict=True):
                tally.contents[1:-1] = row
                tally.entries = self._cells * self._bins
        return made

    def _squares(self) -> Any:
        return np.array([tally.squares[1:-1] for tally in self.edges()])

    def _edge(self, kind: str, title: str, edge: int, squares: bool) -> Tally:
        return Tally(
            f"{self._name}_{kind}_{edge}", f"{title}{edge}", self._bins, 0.0, 1.0, squares=squares)


def _draw_valleys(made: list[Tally], edges: Any) -> None:
    """What ``Carver`` leaves in ``fHistDbg`` of one cell: the highest bin's content all along,
    and the valley's own over the valley. An edge of negative bins ends the search there."""
    for tally, row in zip(made, edges, strict=True):
        bins = row.tolist()
        highest = carve_total(bins)[0]
        if highest < 0:
            return
        first, last, level = deepest_valley(bins, highest)
        tally.put(1, tally.bins, highest)
        tally.put(first + 1, last + 1, level)
