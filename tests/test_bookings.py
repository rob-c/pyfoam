"""A foam's histograms against ROOT's: ``root_macro/booked.C`` wrote three foams with ROOT
6.40.04, and ``data/booked-6.40.json`` is what their histograms held."""

import json
from pathlib import Path

import numpy as np
import pytest

from pyfoam import Foam, TRandom3
from pyfoam.bookings import Bookings, Explored
from pyfoam.contraction import CONTRACTS
from pyfoam.tally import Tally

ROOTS = json.loads((Path(__file__).parent / "data" / "booked-6.40.json").read_text())


def slope(x):
    return x[:, 0] * x[:, 0] * x[:, 1]


def peak(x):
    a, b = (x[:, 0] - 0.3) / 0.2, (x[:, 1] - 0.6) / 0.1
    return 1 / (1 + a * a + b * b)


def built(name, density, opt_drive, n_cells, events):
    foam = Foam(density, 2, TRandom3(4357), name=name, n_cells=n_cells, n_sampl=60,
                opt_drive=opt_drive)
    foam.initialize()
    for _ in range(events):
        foam.make_event()
    return foam


def same(ours, roots):
    """To the bit where ROOT's compiler fused the sums as the engine does; else to 12 digits."""
    if CONTRACTS:
        assert list(ours) == list(roots)
    else:
        assert list(ours) == pytest.approx(list(roots), rel=1e-12, abs=1e-14)


def agree(tally, roots, dense=lambda values, size: values):
    size = tally.bins + 2
    assert (tally.name, tally.title) == (roots["name"], roots["title"])
    assert [tally.low, tally.high] == pytest.approx(roots["range"])
    assert tally.entries == roots["entries"]
    same(tally.contents, dense(roots["contents"], size))
    same(tally.sums, roots["sums"])
    if tally.squares is None:
        assert not roots["squares"]
    else:
        same(tally.squares, dense(roots["squares"], size))


def spread(sparse, size):
    values = np.zeros(size)
    for at, value in sparse.items():
        values[int(at)] = value
    return values


@pytest.mark.parametrize(
    ("name", "density", "drive", "cells", "events"),
    [("Carved", peak, 2, 20, 30), ("Varied", peak, 1, 20, 30), ("Sloped", slope, 1, 8, 0)],
)
def test_the_histograms_are_root_s(name, density, drive, cells, events):
    foam, roots = built(name, density, drive, cells, events), ROOTS[name]
    assert (foam.bookings.effective, foam.n_calls) == (roots["effective"], roots["calls"])
    assert list(foam.alpha) == roots["alpha"]
    agree(foam.bookings.weights(), roots["weights"])
    for ours, theirs in zip(foam.bookings.edges(), roots["edges"], strict=True):
        agree(ours, theirs)
    for ours, theirs in zip(foam.bookings.search(), roots["search"], strict=True):
        agree(ours, theirs)
    for ours, theirs in zip(foam.monitor.histograms(), roots["monitor"], strict=True):
        agree(ours, theirs, spread)


def test_a_batch_of_events_is_booked_as_one_after_another_is():
    foam = built("Carved", peak, 2, 20, 0)
    foam.make_events(50)
    booked = foam.bookings.weights()
    assert booked.entries == foam.nev_gen == foam.monitor.entries
    assert booked.sums[2] == pytest.approx(foam.sum_wt)


def test_a_batch_fills_the_bins_and_sums_one_at_a_time_fills():
    x = np.array([-1.0, 0.0, 0.3, 0.99, 1.0, np.nan, 0.5])
    w = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    one = Tally("one", "", 4, 0.0, 1.0, squares=True)
    many = Tally("many", "", 4, 0.0, 1.0, squares=True)
    one.fill(zip(x.tolist(), w.tolist(), strict=True))
    many.fill_many(x, w)
    assert one.entries == many.entries == 7
    assert list(one.contents) == list(many.contents) == [1.0, 2.0, 3.0, 7.0, 4.0, 11.0]
    assert list(one.squares) == list(many.squares)
    assert one.sums == pytest.approx(many.sums)


def test_a_foam_that_explored_nothing_has_empty_histograms():
    for drive in (1, 2):
        empty = Bookings("F", 2, 8, drive, 1.1)
        assert [tally.entries for tally in (*empty.edges(), *empty.search())] == [0] * 4
        assert empty.weights().entries == 0


def test_the_search_is_not_drawn_past_an_edge_of_negative_bins():
    """``Carver`` gives a cell up at the first edge no bin of which is above nought."""
    booked = Bookings("F", 2, 2, 2, 1.1)
    edges = np.array([[3.0, 1.0], [-1.0, -2.0]])
    booked.explored(Explored(0, 0.5, 1.0, 1.0, 1.0, np.zeros((1, 2)), np.ones(1), edges, [1, 0]))
    first, second = booked.search()
    assert (list(first.contents), first.entries) == ([0.0, 3.0, 1.0, 0.0], 3)
    assert (list(second.contents), second.entries) == ([0.0] * 4, 0)
    assert booked.effective == 0
