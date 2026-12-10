"""TFoam's diagnostics, printed as ROOT's ``SetChat`` prints them.

The banners are ``TFoam`` 1.02M's own, from ``TFoam::Initialize``'s
progress reports: the settings on the way in, the totals on the way out,
and with ``Chat`` 2 the cell list. Nothing here draws a random number.
"""

from __future__ import annotations

import math
import sys
from typing import Any

#: The box and padding used by ROOT's TFoam 1.02M diagnostics.
BORDER = "F" * 80
SPACE = "F" + " " * 78 + "F"


def _write(text: str) -> None:
    sys.stdout.write(text)


def _text(text: str) -> str:
    return f"F                   {text:>40}                   F\n"


def _integer(name: str, value: Any, description: str) -> str:
    return f"F {name:>10} = {value:>10} = {description:>50} F\n"


def _real(name: str, value: Any, description: str) -> str:
    shown = value if isinstance(value, str) else f"{value:.8g}"
    return f"F {name:>10} = {shown:>15}   =    {description:>40} F\n"


def _pair(name: str, value: float, error: float, description: str) -> str:
    return f"F {name:>10} = {value:>15.8g} +- {error:>15.8g}  = {description:>25} F\n"


def _open() -> str:
    return BORDER + "\n" + SPACE + "\n"


def _close() -> str:
    return SPACE + "\n" + BORDER + "\n"


def header(foam: Any) -> None:
    text = _open()
    for title in (
        "****************************************",
        "******      TFoam::Initialize    ******",
        "****************************************",
        foam.name,
    ):
        text += _text(title)
    text += _real("  Version", "1.02M", "  Release date:  2005.04.10")
    for name, value, description in (
        ("     kDim", foam.dim, " Dimension of the hyper-cubical space             "),
        ("   nCells", foam.n_cells, " Requested number of Cells (half of them active)  "),
        ("   nSampl", foam.n_sampl, " No of MC events in exploration of a cell         "),
        ("     nBin", foam.n_bin, " No of bins in histograms, MC exploration of cell "),
        (" EvPerBin", foam.ev_per_bin, " Maximum No effective_events/bin, MC exploration  "),
        (" OptDrive", foam.opt_drive, " Type of Driver   =1,2 for Sigma,WtMax            "),
        ("   OptRej", foam.opt_rej, " MC rejection on/off for OptRej=0,1               "),
    ):
        text += _integer(name, value, description)
    text += _real(" MaxWtRej", foam.max_wt_rej, " Maximum wt in rejection for wt=1 evts")
    _write(text + _close())


def progress(foam: Any) -> None:
    last = len(foam.cells) - 1
    every = 100 if last >= 10000 else 10
    if last and last % every == 0:
        _write(str(foam.dim) if foam.dim < 10 else ".")
        if last % (100 * every) == 0:
            _write(f"|{last}\n")


def line() -> None:
    _write("\n")


def summary(foam: Any) -> None:
    text = _open() + _text("***  TFoam::Initialize FINISHED!!!  ***")
    text += _integer("    nCalls", foam.n_calls, "Total number of function calls         ")
    text += _real("    XPrime", foam.prime, "Primary total integral                 ")
    text += _real("    XDiver", foam.cells[0].driv, "Driver  total integral                 ")
    text += _real("  mcResult", foam.cells[0].intg, "Estimate of the true MC Integral       ")
    _write(text + _close())


def finale(foam: Any) -> None:
    """``TFoam::Finalize``'s report: the generation's totals, weights, integral and efficiency."""
    result, error = foam.get_integ_mc()
    average, limit, sigma, _ = foam.weight_limit(0.0005)
    rule = "----------------------------------------"
    text = _open()
    for title in (
        "****************************************",
        "******     TFoam::Finalize       ******",
        "****************************************",
    ):
        text += _text(title)
    text += _integer("    NevGen", _counted(foam.nev_gen),
                     "Number of generated events in the MC generation   ")
    text += _integer("    nCalls", foam.n_calls,
                     "Total number of function calls                    ")
    text += _text(rule)
    text += _real("     AveWt", average, "Average MC weight                      ")
    text += _real("     WtMin", foam.wt_min, "Minimum MC weight (absolute)           ")
    text += _real("     WtMax", foam.wt_max, "Maximum MC weight (absolute)           ")
    text += _text(rule)
    text += _real("    XPrime", foam.prime, "Primary total integral, R_prime        ")
    text += _real("    XDiver", foam.cells[0].driv, "Driver  total integral, R_loss         ")
    text += _text(rule)
    text += _pair("    IntMC", result, error, "Result of the MC Integral")
    text += _real(" mCerelat", _over(error, result), "Relative error of the MC integral      ")
    text += _real(" <w>/WtMax", _over(average, limit) if limit > 0.0 else 0.0,
                  "MC efficiency, acceptance rate")
    text += _real(" Sigma/<w>", _over(sigma, average), "MC efficiency, variance/ave_wt")
    text += _real("     WtMax", limit, "WtMax(esp= 0.0005)            ")
    text += _real("     Sigma", sigma, "variance of MC weight         ")
    if foam.opt_rej == 1:
        text += _real("<OveW>/<W>", _over(foam.sum_ove, foam.sum_wt),
                      "Contrib. of events wt>MaxWtRej")
    _write(text + _close())


def _counted(count: float) -> Any:
    """A count kept as a double, shown as ROOT's stream shows one: whole where it is whole."""
    return f"{count:.8g}"


def _over(above: float, below: float) -> float:
    """A ratio as C++ makes it, where nothing generated gives not-a-number rather than an error."""
    return above / below if below else math.nan


def cells(foam: Any) -> None:
    for cell in foam.cells:
        text = f"Cell[{cell.serial}]={{ \n"
        text += f" Status= {int(cell.active)}, Volume= {cell.volume:.8g},"
        text += f" TrueInteg= {cell.intg:.8g}, DriveInteg= {cell.driv:.8g},"
        text += f" PrimInteg= {cell.prim:.8g},\n"
        text += f" Xdiv= {cell.xdiv:.8g}, Best= {cell.best},"
        text += f" Parent=  {{{cell.parent.serial if cell.parent is not None else -1}}} "
        text += (
            f" Daught0= {{{cell.dau0.serial if cell.dau0 is not None else -1}}}"
            f"  Daught1= {{{cell.dau1.serial if cell.dau1 is not None else -1}}} \n"
        )
        text += "   Posi= (" + ",".join(f"{value:12.7g}" for value in cell.posi) + "),\n"
        text += "   Size= (" + ",".join(f"{value:12.7g}" for value in cell.size) + "),\n}\n"
        _write(text)
