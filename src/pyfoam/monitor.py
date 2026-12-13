"""``TFoamMaxwt``: the monitor of the weights a foam's events were made with.

ROOT's ``TFoam`` hands every event's weight - accepted or rejected - to a
small class of two histograms, one counting the weights and one summing
them, over ``[0, 5)`` in a thousand bins. ``GetMCeff`` then answers the
question a generator's author asks before unweighting: how low can the
largest weight be cut for the average to move by no more than ``eps``?
That limit is what ``TFoam::GetWtParams`` reports as ``WtMax``, and the
average over it is the efficiency ``TFoam::Finalize`` prints.

The histograms are kept with ROOT's own under- and overflow slots, filled by
``TAxis::FindBin``'s own expression, so the limit found is the one ROOT finds.
Nobody looks at them between one event and the next, so a weight is only put
by until somebody does.
"""

from __future__ import annotations

from array import array
from typing import Any

import numpy as np

from .tally import Tally

__all__ = ["WeightMonitor"]

#: The range and binning ``TFoam::Initialize`` gives its monitor: ``TFoamMaxwt(5.0, 1000)``.
WMAX = 5.0
BINS = 1000


def _in_order(values: Any) -> float:
    """The sum a C loop makes, one addend after another, which NumPy's pairwise ``sum`` is not."""
    return float(np.cumsum(values)[-1])


class WeightMonitor:
    """The two histograms of ``TFoamMaxwt``, and the weight limit read from them."""

    def __init__(self, wmax: float = WMAX, bins: int = BINS) -> None:
        self.wmax = wmax
        self.bins = bins
        self._counted = Tally("TFoamMaxwt_hst_Wt1", "Histo of weight   ", bins, 0.0, wmax)
        self._summed = Tally("TFoamMaxwt_hst_Wt2", "Histo of weight**2", bins, 0.0, wmax)
        self._waiting = array("d")

    def hold(self, counted: Tally, summed: Tally) -> None:
        """Take up the histograms of a foam whose events were made before."""
        self._counted, self._summed = counted, summed

    def histograms(self) -> tuple[Tally, Tally]:
        """``fWtHst1`` and ``fWtHst2``, with every weight in them."""
        if self._waiting:
            weights, self._waiting = self._waiting, array("d")
            self._counted.fill((wt, 1.0) for wt in weights)
            self._summed.fill((wt, wt) for wt in weights)
        return self._counted, self._summed

    @property
    def entries(self) -> int:
        """How many weights were handed in: the histograms' ``fEntries``."""
        return self._counted.entries + len(self._waiting)

    @property
    def counts(self) -> Any:
        """``TFoamMaxwt_hst_Wt1``: how many weights fell in each bin, underflow first."""
        return self.histograms()[0].contents

    @property
    def weights(self) -> Any:
        """``TFoamMaxwt_hst_Wt2``: the sum of the weights that fell in each bin."""
        return self.histograms()[1].contents

    def fill(self, wt: float) -> None:
        """``TFoamMaxwt::Fill``: one more weight."""
        self._waiting.append(wt)

    def fill_many(self, wts: Any) -> None:
        """A batch of weights at once, to the same histograms ``fill`` makes one by one."""
        wts = np.asarray(wts, dtype=np.float64)
        counted, summed = self.histograms()
        counted.fill_many(wts, np.ones(wts.shape))
        summed.fill_many(wts, wts)

    def printed(self) -> str:
        """The two lines ``TH1::Print`` writes when ``GetMCeff`` prints its histograms."""
        lines = ""
        for name, contents in (("Wt1", self.counts), ("Wt2", self.weights)):
            total = _in_order(contents[1:-1])
            lines += (
                f"TH1.Print Name  = TFoamMaxwt_hst_{name}, Entries= {self.entries}, "
                f"Total sum= {total:g}\n"
            )
        return lines

    def efficiency(self, eps: float) -> tuple[float, float, str]:
        """``TFoamMaxwt::GetMCeff``: the efficiency, the weight limit, and what ROOT prints.

        The limit is lowered a bin at a time from the top of the range, the
        weights above it counted as if they were the limit, until the
        average has moved by more than ``eps``; the limit reported is the
        upper edge of the bin where that happened, so it is over-estimated
        and the efficiency under-estimated, as ROOT's comment says. A limit
        that moves the average at once, or only at the last bin, is
        undefined, and ROOT says so on the way out. The arithmetic is
        IEEE's, as ROOT's is: an empty monitor divides by zero and carries
        the not-a-number on rather than stopping.
        """
        said = self.printed()
        total = np.float64(_in_order(self.counts))
        summed = np.float64(_in_order(self.weights))
        if total == 0.0 or summed == 0.0:
            said += (
                "TFoamMaxwt::Make: zero content of histogram !!!,sum,sumWt ="
                f"{total:g}{summed:g}\n"
            )
        with np.errstate(divide="ignore", invalid="ignore"):
            average = summed / total
            edge = self._first_moved(average, total, eps)
            if edge == self.bins + 1:
                said += "+++++ wtLim undefined. Higher uper limit in histogram\n"
                return 0.0, 1.0e200, said
            if edge == 1:
                said += "+++++ wtLim undefined. Lower uper limit in histogram\n"
                return -1.0, 0.0, said
            limit = edge * self.wmax / self.bins
            return float(average / np.float64(limit)), limit, said

    def _first_moved(self, average: Any, total: Any, eps: float) -> int:
        """The highest bin whose lower edge, taken as the limit, moves the average by ``eps``.

        Zero when no bin does - which is where ROOT's own loop leaves its
        counter, and what makes the limit it then reports zero.
        """
        index = np.arange(self.bins + 2, dtype=np.float64)
        centres = (index - 0.5) * self.wmax / self.bins
        for edge in range(self.bins + 1, 0, -1):
            low = (edge - 1.0) * self.wmax / self.bins
            capped = np.where(index >= edge, low, centres)
            moved = np.float64(_in_order(self.counts * capped)) / total
            if abs(1.0 - moved / average) > eps:
                return edge
        return 0
