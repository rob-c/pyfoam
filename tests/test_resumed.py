"""A foam taken up where another left it, its cells checked, and its density changed on the way."""

from __future__ import annotations

import numpy as np
import pytest

from pyfoam import TFoam, TRandom3
from pyfoam.cells import Cell, faults
from pyfoam.engine import Foam
from pyfoam.tally import Tally


class Slope:
    def Density(self, ndim, x):
        return float(x[0] * x[1])


def built(events=0):
    foam = TFoam("Slope")
    foam.SetkDim(2)
    foam.SetnCells(20)
    foam.SetnSampl(50)
    foam.SetChat(0)
    foam.SetPseRan(TRandom3(11))
    foam.SetRho(Slope())
    foam.Initialize()
    for _ in range(events):
        foam.MakeEvent()
    return foam


def twin_of(foam):
    """An engine with nothing built, given the cells and the histograms of ``foam``'s."""
    first = foam._foam
    other = Foam(first.density, 2, first.rng, n_cells=20, chat_level=0)
    cells = [_copied(cell) for cell in first.cells]
    _relate(cells, first.cells)
    other.resume(cells)
    return first, other


def _copied(cell):
    made = Cell(None, cell.serial)
    for name in ("active", "xdiv", "best", "volume", "intg", "driv", "prim"):
        setattr(made, name, getattr(cell, name))
    return made


def _relate(cells, first):
    for cell, model in zip(cells, first, strict=True):
        for name in ("parent", "dau0", "dau1"):
            other = getattr(model, name)
            setattr(cell, name, None if other is None else cells[other.serial])


def test_a_foam_resumed_from_its_cells_has_the_tables_and_places_it_had():
    first, other = twin_of(built())
    assert [cell.serial for cell in other.active] == [cell.serial for cell in first.active]
    assert list(other.prim_acu) == list(first.prim_acu)
    for mine, theirs in zip(other.cells, first.cells, strict=True):
        assert (list(mine.posi), list(mine.size)) == (list(theirs.posi), list(theirs.size))


def test_the_histograms_a_foam_is_handed_are_the_ones_it_goes_on_filling():
    first, other = twin_of(built(events=5))
    weights = first.bookings.weights()
    edges, search = first.bookings.edges(), first.bookings.search()
    other.bookings.hold(weights, edges, search)
    counted, summed = first.monitor.histograms()
    other.monitor.hold(counted, summed)
    assert other.bookings.edges() is edges and other.bookings.search() is search
    before = weights.entries
    other.make_event()
    assert other.bookings.weights() is weights and weights.entries > before
    assert other.monitor.histograms() == (counted, summed) and counted.entries > 5


def test_a_histogram_keeps_squares_from_its_first_weight_that_is_not_one():
    """``TH1::Fill(x, w)`` calls ``Sumw2`` itself then, and not before: a foam that has made no
    event writes ``TFoamMaxwt_hst_Wt2`` with no squares at all."""
    plain, batch = Tally("plain", "", 2, 0.0, 1.0), Tally("batch", "", 2, 0.0, 1.0)
    plain.fill([(0.1, 1.0), (0.6, 1.0)])
    batch.fill_many(np.array([0.1, 0.6]), np.ones(2))
    assert plain.squares is None and batch.squares is None
    plain.fill([(0.1, 3.0)])
    batch.fill_many(np.array([0.1]), np.array([3.0]))
    assert list(plain.squares) == list(batch.squares) == [0.0, 10.0, 1.0, 0.0]


def test_a_sound_foam_is_found_so(capsys):
    foam = built()
    assert foam.CheckAll(0) == 0
    assert capsys.readouterr() == ("", "")
    assert foam.CheckAll(1) == 0
    said = capsys.readouterr()
    assert said.out.strip("/ \n") == "FOAM_Checks"
    assert said.err == (
        "Info in <TFoam::CheckAll>: Check has found 0 errors and 0 warnings \n\n"
    )


def test_a_cell_that_disagrees_with_its_relations_is_named(capsys):
    foam = built()
    leaf = next(cell for cell in foam._foam.cells[1:] if cell.active)
    leaf.driv = 0.0
    leaf.active = False
    foam._foam.cells[0].active = True
    foam._foam.cells[0].driv = 0.0
    assert foam.CheckAll(1) == 1
    said = capsys.readouterr().err
    assert f"Error in <TFoam::CheckAll>: ERROR: Cell's no {leaf.serial}  has no daughter" in said
    assert "Warning in <TFoam::CheckAll>: Warning: Cell no. 0 is active but empty" in said
    assert "Check has found 1 errors and 1 warnings" in said
    assert foam.CheckAll(0) == 1
    assert capsys.readouterr().err == (
        "Info in <TFoam::CheckAll>: Check - found total 1  errors \n\n"
    )


def test_every_way_two_cells_can_disagree_is_found():
    root, mother, one, two = (Cell(None, at) for at in range(4))
    mother.parent, mother.dau0, mother.dau1 = root, one, two
    mother.active, one.active, two.active = False, True, True
    one.parent = two.parent = mother
    cells = [root, mother, one, two]
    assert list(faults(cells)) == []
    mother.active = True
    assert list(faults(cells)) == [(1, "has two daughters and is active")]
    mother.active, mother.dau1 = False, None
    assert list(faults(cells)) == [
        (1, "has only one daughter"), (3, "parent not pointing to this cell")
    ]  # fmt: skip
    mother.dau1, two.parent = two, root
    assert list(faults(cells)) == [(1, "daughter 1 not pointing to this cell")]
    two.parent = None
    assert list(faults(cells)) == [(1, "daughter 1 not pointing to this cell")]


def test_a_built_foam_takes_another_density_and_another_generator():
    """``SetRho`` and ``SetPseRan`` are how a foam read back from a file is set going again."""
    asked, events = [], []
    for foam in (built(), built(events=7)):
        foam.SetRho(lambda ndim, point: asked.append(ndim) or 1.0)
        foam.SetPseRan(TRandom3(5))
        foam.MakeEvent()
        events.append(list(foam.GetMCvect()))
    assert asked and set(asked) == {2}
    assert events[0] == events[1]
    with pytest.raises(ValueError, match="is not a density PyFoam can evaluate"):
        foam.SetRho(object())
