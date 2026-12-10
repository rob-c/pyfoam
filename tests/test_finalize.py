"""``Finalize``, ``GetWtParams`` and the weight monitor, against what real ROOT prints.

``tests/data/finalfoam-6.40-*.txt`` are the standard output of ROOT 6.40.04
running ``tests/root_macro/finalfoam.C``: a foam built with ``Chat`` on, two
thousand events, ``Finalize``, and then the numbers behind the report to
seventeen digits. PyFoam run the same way has to print the same text - the
foam's name in the banner, the monitor's histograms, the report - and so the
same numbers to the last bit. The density is a product of coordinates, as in
the event-for-event test, so no ``libm`` stands between the two.

Where the ROOT oracle is installed the files are checked against ROOT
itself as well, so they cannot drift from what ROOT prints.
"""

import os
import subprocess
import tempfile

import pytest

from pyfoam import Foam, TFoam, TFoamIntegrand, TRandom3
from pyfoam.contraction import CONTRACTS

HERE = os.path.dirname(__file__)
#: Where the project keeps the ROOT 6.40.04 oracle.
ORACLE = os.path.expanduser("~/.local/root-oracle/bin/root")
#: The macro that made the reference files, next to this one.
MACRO = os.path.join(HERE, "root_macro", "finalfoam.C")
#: ROOT's ``SetOptRej`` for each reference file.
REJECTION = {"rejection": 1, "weighted": 0}


class Product(TFoamIntegrand):
    """The macro's integrand, in the same multiplication order."""

    def Density(self, ndim: int, x) -> float:
        return x[0] * x[0] * x[1]


def _reference(kind: str) -> str:
    with open(os.path.join(HERE, "data", f"finalfoam-6.40-{kind}.txt")) as handle:
        return handle.read()


def _built(rejection: int) -> TFoam:
    foam = TFoam("FoamX")
    foam.SetkDim(2)
    foam.SetnCells(200)
    foam.SetOptRej(rejection)
    foam.SetChat(1)
    foam.SetRho(Product())
    foam.SetPseRan(TRandom3(4357))
    foam.Initialize()
    for _ in range(2000):
        foam.MakeEvent()
    return foam


@pytest.mark.parametrize("kind", sorted(REJECTION))
def test_finalize_prints_and_answers_what_root_s_does(
    kind: str, capsys: pytest.CaptureFixture
) -> None:
    foam = _built(REJECTION[kind])
    norm = foam.Finalize()
    integral = foam.GetIntegMC()
    weights = foam.GetWtParams(0.0005)
    report, numbers = _reference(kind).split("norm ")
    assert capsys.readouterr().out == report
    expected = [float(word) for word in numbers.split() if not word.isalpha()]
    made = [*norm, *integral, *weights]
    if CONTRACTS:
        assert made == expected
    else:
        # The files were printed by ROOT on arm64, whose compiler fuses the sum of the
        # squared weights and the variance read from it; unfused, those two round twice
        # and leave ROOT's numbers in the last digits, which is all this tolerance spans.
        assert made == pytest.approx(expected, rel=1e-12)
    assert foam.GetIntNorm() == norm


@pytest.mark.skipif(not os.path.exists(ORACLE), reason="the ROOT oracle is not installed here")
@pytest.mark.parametrize("kind", sorted(REJECTION))
def test_the_reference_files_are_what_root_prints(kind: str) -> None:
    with tempfile.TemporaryDirectory() as work:
        ran = subprocess.run(
            [ORACLE, "-b", "-q", "-l", f"{MACRO}(4357, {REJECTION[kind]})"],
            check=True, cwd=work, capture_output=True, text=True, timeout=300,
        )
    assert ran.stdout.split("\n", 1)[1] == _reference(kind)


def test_the_banner_names_the_foam(capsys: pytest.CaptureFixture) -> None:
    foam = TFoam("Mine")
    foam.SetkDim(2)
    foam.SetnCells(20)
    foam.SetRhoInt(lambda ndim, x: x[0] * x[1])
    foam.SetPseRan(TRandom3(4357))
    foam.Initialize()
    assert f"F                   {'Mine':>40}                   F\n" in capsys.readouterr().out


def test_a_foam_without_a_name_is_named_as_roofit_s_is(capsys: pytest.CaptureFixture) -> None:
    foam = Foam(lambda points: points[:, 0], 1, TRandom3(4357), n_cells=10, chat_level=1)
    foam.initialize()
    assert f"{'TFOAM':>40}" in capsys.readouterr().out


def test_set_rho_int_takes_a_plain_function_of_the_dimension_and_the_point() -> None:
    by_function, by_object = TFoam("A"), TFoam("B")
    by_function.SetRhoInt(lambda ndim, x: x[0] * x[0] * x[1])
    by_object.SetRho(Product())
    events = []
    for foam in (by_function, by_object):
        foam.SetkDim(2)
        foam.SetnCells(50)
        foam.SetChat(0)
        foam.SetPseRan(TRandom3(4357))
        foam.Initialize()
        foam.MakeEvent()
        events.append(tuple(foam.GetMCvect()))
    assert events[0] == events[1]


def test_a_quiet_foam_s_finalize_still_prints_the_monitor_as_root_s_does(
    capsys: pytest.CaptureFixture,
) -> None:
    foam = TFoam("FoamX")
    foam.SetkDim(2)
    foam.SetnCells(50)
    foam.SetChat(0)
    foam.SetRho(Product())
    foam.SetPseRan(TRandom3(4357))
    foam.Initialize()
    for _ in range(500):
        foam.MakeEvent()
    foam.Finalize()
    printed = capsys.readouterr().out.splitlines()
    assert [line.split(",")[0] for line in printed] == [
        "TH1.Print Name  = TFoamMaxwt_hst_Wt1",
        "TH1.Print Name  = TFoamMaxwt_hst_Wt2",
    ]


def test_the_engine_s_own_finalize_is_quiet_unless_it_chats(
    capsys: pytest.CaptureFixture,
) -> None:
    foam = Foam(lambda points: points[:, 0], 1, TRandom3(4357), n_cells=10)
    foam.initialize()
    assert foam.weight_limit()[:3] == (0.0, 0.0, 0.0)
    foam.make_event()
    assert foam.finalize() == foam.get_integ_mc()
    assert capsys.readouterr().out == ""
