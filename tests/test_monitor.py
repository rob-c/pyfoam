"""The weight monitor: ``TFoamMaxwt``'s two histograms and the limit read from them."""

import math

import numpy as np
import pytest

from pyfoam.monitor import WeightMonitor


def test_weights_are_binned_as_root_s_axis_bins_them() -> None:
    monitor = WeightMonitor(5.0, 1000)
    monitor.fill_many([-0.5, 0.0, 0.004999, 0.005, 4.999, 5.0, 7.0, math.nan])
    assert monitor.entries == 8
    assert monitor.counts[0] == 1.0  # below the range: the underflow
    assert monitor.counts[1] == 2.0 and monitor.counts[2] == 1.0
    assert monitor.counts[1000] == 1.0
    # at the upper edge, above it, and not a number: all fail ROOT's ``x < fXmax``
    assert monitor.counts[1001] == 3.0
    assert monitor.weights[2] == 0.005


def test_one_weight_at_a_time_fills_what_a_batch_fills() -> None:
    weights = np.linspace(0.0, 1.2, 500)
    one, many = WeightMonitor(), WeightMonitor()
    for weight in weights:
        one.fill(float(weight))
    many.fill_many(weights)
    assert one.entries == many.entries == 500
    assert np.array_equal(one.counts, many.counts)
    assert np.array_equal(one.weights, many.weights)


def _root_s_loop(monitor: WeightMonitor, eps: float) -> int:
    """``TFoamMaxwt::GetMCeff``'s search, written out as ROOT writes it: where ``ibX`` stops."""
    bins, wmax = monitor.bins, monitor.wmax
    total = sum(monitor.counts)
    average = sum(monitor.weights) / total
    for edge in range(bins + 1, 0, -1):
        low = (edge - 1.0) * wmax / bins
        summed = 0.0
        for index in range(bins + 2):
            centre = (index - 0.5) * wmax / bins
            summed += monitor.counts[index] * (low if index >= edge else centre)
        if abs(1.0 - summed / total / average) > eps:
            return edge
    return 0


def test_the_limit_is_the_upper_edge_of_the_bin_that_moves_the_average() -> None:
    monitor = WeightMonitor()
    # weights at the centres of their bins, where ROOT's reading of the histogram is exact
    monitor.fill_many(np.full(1000, 0.5025))
    monitor.fill_many(np.full(10, 2.0025))
    efficiency, limit, said = monitor.efficiency(0.0005)
    edge = _root_s_loop(monitor, 0.0005)
    assert 1 < edge < 401  # the ten heavy weights can be cut some way before the mean moves
    assert limit == edge * 5.0 / 1000
    assert efficiency == pytest.approx((1000 * 0.5025 + 10 * 2.0025) / 1010 / limit, rel=1e-14)
    assert said == (
        "TH1.Print Name  = TFoamMaxwt_hst_Wt1, Entries= 1010, Total sum= 1010\n"
        "TH1.Print Name  = TFoamMaxwt_hst_Wt2, Entries= 1010, Total sum= 522.525\n"
    )


def test_a_limit_at_the_top_of_the_range_is_undefined() -> None:
    monitor = WeightMonitor()
    monitor.fill_many(np.full(100, 9.0))  # every weight in the overflow
    efficiency, limit, said = monitor.efficiency(0.0005)
    assert (efficiency, limit) == (0.0, 1.0e200)
    assert said.endswith("+++++ wtLim undefined. Higher uper limit in histogram\n")


def test_a_limit_at_the_bottom_of_the_range_is_undefined() -> None:
    monitor = WeightMonitor()
    monitor.fill_many(np.full(100, 0.0025))  # every weight at the centre of the first bin
    efficiency, limit, said = monitor.efficiency(0.0005)
    assert (efficiency, limit) == (-1.0, 0.0)
    assert said.endswith("+++++ wtLim undefined. Lower uper limit in histogram\n")


def test_a_limit_no_cut_reaches_is_zero_as_root_s_loop_leaves_it() -> None:
    monitor = WeightMonitor()
    monitor.fill_many(np.full(100, 0.004))
    efficiency, limit, said = monitor.efficiency(10.0)  # no cut moves the mean tenfold
    assert (efficiency, limit) == (math.inf, 0.0)
    assert said.count("\n") == 2


def test_an_empty_monitor_says_so_and_carries_not_a_number_on() -> None:
    efficiency, limit, said = WeightMonitor().efficiency(0.0005)
    assert math.isnan(efficiency) and limit == 0.0
    assert "TFoamMaxwt::Make: zero content of histogram !!!,sum,sumWt =00\n" in said


def test_the_fused_multiply_add_rounds_once_and_follows_the_machine() -> None:
    from pyfoam import contraction

    # 1 + 2**-27 squared is 1 + 2**-26 + 2**-54: the product rounded alone loses the last
    # term, and the fused operation, rounding only the difference, keeps it
    a = 1.0 + 2.0**-27
    assert contraction.fma(a, a, -1.0) == 2.0**-26 + 2.0**-54
    assert contraction._separate_fma(a, a, -1.0) == 2.0**-26
    assert 2.0**-26 + 2.0**-54 != 2.0**-26
    expected = contraction.fma(a, a, -1.0) if contraction.CONTRACTS else a * a + -1.0
    assert contraction.fmuladd(a, a, -1.0) == expected
    assert contraction._c_fma()(a, a, -1.0) == contraction.fma(a, a, -1.0)
