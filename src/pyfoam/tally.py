"""The histograms a foam books: what each ``TH1D`` of ROOT's ``TFoam`` holds, number for number.

A foam written to a file takes its histograms with it: the weights of the events made, the two
its weight monitor reads its limit from, and for each edge the weights of the last cell
explored and the search for its cut. Each is kept here as the numbers ROOT's histogram keeps -
the contents with their under- and overflow, the squares where it has them, how many times it
was filled, and the four sums its mean and spread come from - so that whoever writes one has
them all, and nobody else pays for them.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from .contraction import fmuladd

__all__ = ["Tally"]


class Tally:
    """One ``TH1D``: named, over ``[low, high)`` in ``bins`` bins, with or without ``Sumw2``."""

    def __init__(
        self, name: str, title: str, bins: int, low: float, high: float, *, squares: bool = False,
    ) -> None:
        self.name, self.title = name, title
        self.bins, self.low, self.high = bins, low, high
        #: ``fArray``: the underflow, the bins and the overflow.
        self.contents = np.zeros(bins + 2)
        #: ``fSumw2``: the squares of the weights in each, or nothing where ROOT keeps none.
        self.squares: Any = np.zeros(bins + 2) if squares else None
        #: ``fEntries``: how many times it was filled or set.
        self.entries = 0
        #: ``fTsumw``, ``fTsumw2``, ``fTsumwx`` and ``fTsumwx2``, of what fell in the range.
        self.sums = (0.0, 0.0, 0.0, 0.0)

    def found(self, x: float) -> int:
        """``TAxis::FindBin``: 0 below the range, and ``bins + 1`` at or above it. What is not
        a number fails ROOT's ``x < fXmax``, and so lands in the overflow."""
        if x < self.low:
            return 0
        if not x < self.high:
            return self.bins + 1
        return 1 + int(self.bins * (x - self.low) / (self.high - self.low))

    def fill(self, pairs: Iterable[tuple[float, float]]) -> None:
        """``Fill(x, w)`` for each pair, one after another with ROOT's own arithmetic."""
        pairs = list(pairs)
        self._weighted(any(w != 1.0 for _x, w in pairs))
        contents = self.contents.tolist()
        squares = None if self.squares is None else self.squares.tolist()
        w0, w1, w2, w3 = self.sums
        for x, w in pairs:
            at = self.found(x)
            self.entries += 1
            contents[at] += w
            if squares is not None:
                squares[at] = fmuladd(w, w, squares[at])
            if 0 < at <= self.bins:
                w0 += w
                w1 = fmuladd(w, w, w1)
                w2 = fmuladd(w, x, w2)
                w3 = fmuladd(w * x, x, w3)
        self.contents[:] = contents
        if squares is not None:
            self.squares[:] = squares
        self.sums = w0, w1, w2, w3

    def _weighted(self, asked: bool) -> None:
        """``TH1::Sumw2``, which a histogram turns on for itself when it is first filled with a
        weight that is not one: what it counted until then is its own square."""
        if asked and self.squares is None:
            self.squares = self.contents.copy()

    def fill_many(self, x: Any, w: Any) -> None:
        """A batch at once: the same bins and contents, with the sums added whole."""
        self._weighted(bool(np.any(w != 1.0)))
        span = self.high - self.low
        inside = (x >= self.low) & (x < self.high)
        at = np.full(x.shape, self.bins + 1, dtype=np.int64)
        at[x < self.low] = 0
        at[inside] = 1 + (self.bins * (x[inside] - self.low) / span).astype(np.int64)
        self.entries += int(x.size)
        np.add.at(self.contents, at, w)
        if self.squares is not None:
            np.add.at(self.squares, at, w * w)
        x, w = x[inside], w[inside]
        added = (w.sum(), (w * w).sum(), (w * x).sum(), (w * x * x).sum())
        w0, w1, w2, w3 = (float(had + more) for had, more in zip(self.sums, added, strict=True))
        self.sums = w0, w1, w2, w3

    def put(self, first: int, last: int, value: float) -> None:
        """``SetBinContent(bin, value)`` of every bin from ``first`` to ``last``, counted from 1:
        each is an entry, and there is no mean of what was never filled."""
        self.contents[first : last + 1] = value
        self.entries += last + 1 - first
