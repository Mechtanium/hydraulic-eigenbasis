"""Paper 1, checks of ``paper1_hydraulic_eigenbasis.ipynb`` against the printed values, in the order of the sections.

The notebook runs once. Results may differ from the printed values by one unit in the last printed
digit, quantities at rounding level have upper limits, and run times are not tested.
"""
import numpy as np
import pytest
from conftest import run_notebook


@pytest.fixture(scope="module")
def nb():
    return run_notebook("paper1_hydraulic_eigenbasis.ipynb")


def test_time_constants_5(nb, agrees):
    agrees(nb.sealed_days, "5.8")


def test_slow_modes_6_table_1(nb, agrees):
    table = ["0.38 0.235 4.2 0.907", "3.8 0.782 9.5 0.718", "38 0.974 70 0.716", "380 0.997 180 0.716", "3.8e3 0.9997 180 0.716"]
    for row, printed in zip(nb.slow_modes, table, strict=True):
        agrees(row, printed)
    ratio, estimate = nb.slow_modes[1:, 1], nb.slow_modes[1:, 0] / (1 + nb.slow_modes[1:, 0])
    assert np.abs(estimate / ratio - 1).max() < 0.0125                              # relation (17)
    agrees(nb.offset_fault, "2.6 0.72")
    agrees(nb.gap_ratio, "6.3")
    assert nb.lower_bound <= 4.8e-4 < nb.slow_eigenvalue
    agrees(nb.slow_eigenvalue / nb.lower_bound, "1.8e2")
    agrees(nb.years, "1.12 1.10")


def test_distances_7_table_2(nb, agrees):
    table = ["0.20 0.97 1.80 1.49", "0.20 0.20 0.18 0.0084", "1.10 1.10 1.48 0.034", "0.20 0.45 1.80 1.49", "0.20 0.28 1.80 1.49"]
    for row, printed in zip(nb.distances, table, strict=True):
        agrees(row, printed)
    agrees(nb.distances[0, 3] / nb.distances[1, 3], "1.8e2")
    agrees(nb.step_estimate, "1.52")
    agrees(nb.fault_time_constants, "11.7 0.17")
    agrees(nb.kernel, "2.5e-11 3.4e-6")


def test_pancake_effect_8(nb, agrees):
    assert (nb.below, nb.level, nb.first_depth) == (7948, 6, 7949)
    agrees(nb.two_term, "7954")
    assert (nb.anisotropic_counts, nb.layered_count) == ([814, 85], 3343)
    agrees(100 * nb.depth_errors, "100 30")


def test_phase_coupling_9_table_3(nb, agrees):
    table = {                      # swing, pair coupling, share and shape-alone share at both contrasts
        ("smooth saturation, M = 2", "total"): "0.10 0.06 0.07 0.06 0.05 0.77 0.88",
        ("smooth saturation, M = 2", "water"): "0.31 0.18 0.21 0.17 0.15 0.79 0.89",
        ("smooth saturation, M = 2", "oil"): "0.31 0.19 0.21 0.17 0.17 0.70 0.84",
        ("front at 1, M = 0.5", "total"): "0.46 0.33 0.36 0.28 0.28 0.69 0.84",
        ("front at 1, M = 2", "total"): "0.40 0.15 0.14 0.17 0.15 0.77 0.89",
        ("front at 1, M = 10", "total"): "0.79 0.43 0.48 0.47 0.42 0.82 0.90",
        ("front at 1, M = 2", "water"): "1.00 0.99 0.97 0.55 0.48 0.87 0.92",
        ("front at 1, M = 2", "oil"): "1.00 0.88 0.88 0.53 0.56 0.74 0.77",
    }
    for case, printed in table.items():
        mild, strong = (nb.coupling[sigma, *case] for sigma in nb.fields)
        agrees([mild["swing"], *(row[key] for key in ("pair", "share", "shape") for row in (mild, strong))], printed)
    assert len(nb.coupling) == 40                                                   # 20 mobilities on two fields
    for row in nb.coupling.values():
        assert max(row["pair"], row["share"]) <= row["swing"] + 1e-9                # bound (31) for pairs and for the share
        assert row["share"] < row["shape"]
    uniform = [nb.coupling[sigma, "uniform", "total"] for sigma in nb.fields]
    assert max(row["pair"] for row in uniform) < 1e-9
    agrees([row["shape"] for row in uniform], "0.75 0.87")
    agrees(nb.contrasts, "1364 7.9e4")


def test_number_of_modes_10_1(nb):
    assert nb.enough_modes == [7, 24, None]                                         # None, more than 120


def test_mesh_refinement_10_2(nb, agrees):
    assert np.abs(nb.uniform[-1] / nb.uniform_exact - 1).max() < 2e-5
    agrees(nb.fault[-1, :2], "0.0857482 6.0242")
    agrees(nb.fault_exact[:5], "0.0857481 6.0234 13.697 15.030 15.424")
    agrees(100 * np.abs(nb.random_field[0] / nb.random_field[1] - 1).max(), "0.7")
    for eigenvalues in (nb.uniform, nb.random_field):
        steps = np.diff(eigenvalues, axis=0)
        orders = np.log2(steps[:-1] / steps[1:])
        assert np.all((1.95 < orders) & (orders < 2.05))


def test_eigensolver_cost_10_2(nb, agrees):
    assert [row[0] for row in nb.cost[::3]] == [2673, 10465, 41409, 164737]
    agrees(nb.cost[-1][3], "265")                                                   # memory of 200 modes, MB
    assert max(row[-1] for row in nb.cost) < 1e-7                                   # residuals
