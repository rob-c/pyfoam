"""``Carver`` and ``Varedu``: where a cell of the foam is cut, from its edges' histograms."""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["HIGH", "VLOW", "carve_total", "carver", "deepest_valley", "varedu", "varedu_levels"]

#: ``gHigh`` and ``gVlow`` in ``TFoam.cxx``: the starting minimum and maximum.
HIGH = 1.0e150
VLOW = -1.0e150


def carver(content: Any) -> tuple[int, float]:
    """``Carver``: the edge and cut that carve away the most of the maximum weight.

    For each edge, the carve is how far the bins fall below the highest one;
    the edge with the largest total is cut at the lower end of its deepest
    valley (or its upper end, when the valley starts at the edge). An edge
    whose every bin is negative stops the search where it is, as in ROOT.
    """
    k_best, x_best = -1, 0.5
    carv_max = VLOW
    n_bin = content.shape[1]
    for k, row in enumerate(content):
        bins = [float(b) for b in row]
        bin_max, carv_tot = carve_total(bins)
        if bin_max < 0:
            return k_best, x_best
        if carv_tot > carv_max:
            carv_max = carv_tot
            j_low, j_up, _ = deepest_valley(bins, bin_max)
            k_best = k
            x_best = j_low / n_bin if j_low != 0 else (j_up + 1) / n_bin
    return k_best, x_best


def carve_total(bins: list[float]) -> tuple[float, float]:
    """The highest bin (``TMath::Max`` from ``gVlow``) and how far all bins fall below it."""
    bin_max = VLOW
    for b in bins:
        bin_max = bin_max if bin_max >= b else b
    carv_tot = 0.0
    for b in bins:
        carv_tot = carv_tot + (bin_max - b)
    return bin_max, carv_tot


def deepest_valley(bins: list[float], bin_max: float) -> tuple[int, int, float]:
    """The first and last bin of the run carving most below ``bin_max``, first found first, and
    the content it is carved down to."""
    j_low, j_up, level = 0, len(bins) - 1, VLOW
    carv_one = VLOW
    for i, the_bin in enumerate(bins):
        i_low = _walk(bins, the_bin, range(i, -1, -1))
        i_up = _walk(bins, the_bin, range(i, len(bins)))
        carve = (i_up - i_low + 1) * (bin_max - the_bin)
        if carve > carv_one:
            carv_one, j_low, j_up, level = carve, i_low, i_up, the_bin
    return j_low, j_up, level


def _walk(bins: list[float], level: float, steps: range) -> int:
    """How far from its start ``steps`` goes before reaching a bin above ``level``."""
    reached = steps[0]
    for j in steps:
        if level < bins[j]:
            break
        reached = j
    return reached


def varedu(sums: list[float], nent: float, content: Any, sumw2: Any) -> tuple[int, float]:
    """``Varedu``: the edge and cut that most reduce the spread of the weights.

    For each edge, every run of bins is tried as the inside of a cut; the
    edge whose best run gains most over the uncut cell wins, cut at the
    run's lower end (or upper end, when the run starts at the edge). Its
    arithmetic is ROOT's, square roots of NaN and all: the runs are summed
    left to right exactly as ROOT's ``for`` loops add them (``cumsum``, not
    ``sum``), each bin's error is the square of the square root of its
    entry, and the spreads are ROOT's expression evaluated elementwise, so
    the answer is the same to the last bit as the loops ROOT wrote.

    ROOT records an improvement with ``>=``, so of equal gains the last edge
    wins, and inside an edge the first run of the smallest spread; both are
    kept here.
    """
    n_bin = content.shape[1]
    with np.errstate(all="ignore"):
        ssw = np.sqrt(np.float64(sums[1])) / np.sqrt(np.float64(nent))
        bests, x_mins, x_maxs = _best_runs(sums[1], content, sumw2, float(nent), n_bin)
        gains = np.where(bests < HIGH, ssw - bests, 0.0)
        if np.any(gains >= 0.0):
            k_best = int(np.flatnonzero(gains == gains.max())[-1])
            x_min, x_max = float(x_mins[k_best]), float(x_maxs[k_best])
            return k_best, (x_max if int(n_bin * x_min) == 0 else x_min)
    return -1, 0.5


def _best_runs(
    sums_all: float, content: Any, sumw2: Any, nent: float, n_bin: int,
) -> tuple[Any, Any, Any]:
    """Every edge's best run of bins: the smallest spread, and the run, first found first.

    A row of the triangle for edge ``k`` is ``cumsum`` of the bins from
    ``j_lo`` up — ROOT's running sum, in its order — so the values are the
    ones its loop computes, not the differences of a total. The runs a row
    never reaches are NaN, which no comparison in ROOT ever selects and
    ``nanargmin`` passes over here; the first of the smallest wins there as
    the first strict improvement wins in the loop. An edge whose runs are
    all NaN keeps ROOT's starting answers: the spread ``gHigh`` and a cut at
    zero.
    """
    dims = content.shape[0]
    bests = np.full(dims, HIGH)
    x_mins = np.zeros(dims)
    x_maxs = np.zeros(dims)
    steps = np.arange(n_bin)
    with np.errstate(all="ignore"):
        for k in range(dims):
            errors = np.square(np.sqrt(np.asarray(sumw2[k], dtype=np.float64)))
            row = np.asarray(content[k], dtype=np.float64)
            asw = np.full((n_bin, n_bin), np.nan)
            assw = np.full((n_bin, n_bin), np.nan)
            for start in range(n_bin):
                length = n_bin - start
                asw[start, :length] = np.cumsum(row[start:])
                assw[start, :length] = np.cumsum(errors[start:])
            x_lo = (np.arange(1, n_bin + 1) - 1.0) / n_bin
            x_up = (np.arange(1, n_bin + 1)[:, None] + steps) * 1.0 / n_bin
            widths = x_up - x_lo[:, None]
            inside = np.sqrt(assw) / np.sqrt(nent * widths) * widths
            rest = 1.0 - x_up + x_lo[:, None]
            outside = np.sqrt(sums_all - assw) / np.sqrt(nent * rest) * rest
            spread = (inside + outside).ravel()
            if not np.all(np.isnan(spread)):
                at = int(np.nanargmin(spread))
                start, step = at // n_bin, at % n_bin
                bests[k] = spread[at]
                x_mins[k] = x_lo[start]
                x_maxs[k] = (start + 1 + step) * 1.0 / n_bin
    return bests, x_mins, x_maxs


def varedu_levels(sums: list[float], content: Any, sumw2: Any, nent: float) -> Any:
    """What ``Varedu`` draws of its search: along each edge, how far the spread of the weights
    is above their mean inside the best run of bins, over the run, and outside it, over the rest.
    """
    dims, n_bin = content.shape
    _, x_mins, x_maxs = _best_runs(sums[1], content, sumw2, nent, n_bin)
    levels = np.empty((dims, n_bin))
    centres = (np.arange(1, n_bin + 1) - 0.5) / n_bin
    with np.errstate(all="ignore"):
        for k in range(dims):
            low, high = x_mins[k], x_maxs[k]
            run = slice(round(low * n_bin), round(high * n_bin))
            inside = np.float64(np.cumsum([0.0, *content[k][run]])[-1])
            squares = np.float64(np.cumsum([0.0, *np.square(np.sqrt(sumw2[k][run]))])[-1])
            spread_in = np.sqrt(squares) / np.sqrt(nent * (high - low)) * (high - low)
            rest = 1.0 - high + low
            spread_out = np.sqrt(sums[1] - squares) / np.sqrt(nent * rest) * rest
            within = (centres > low) & (centres < high)
            level_in = (spread_in - inside / nent) / (high - low)
            level_out = (spread_out - (sums[0] - inside) / nent) / rest
            levels[k] = np.where(within, level_in, level_out)
    return levels
