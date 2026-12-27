"""Paper 2, checks of ``paper2_bounds_and_checks.ipynb`` against the printed values, in the order of the sections.

The notebook runs once. Results may differ from the printed values by one unit in the last printed
digit, quantities at rounding level have upper limits, and run times are not tested.
"""
import numpy as np
import pytest
from conftest import run_notebook


@pytest.fixture(scope="module")
def nb():
    return run_notebook("paper2_bounds_and_checks.ipynb")


def test_modes_3_1(nb, agrees):
    agrees(nb.lam_weighted[:3], "0.0857 6.03 13.7")                                 # titles of Figure 1
    agrees(nb.lam_shape[:3], "2.47 9.87 15.4")
    agrees(nb.lam_shape[0] / nb.lam_weighted[0], "29")
    assert np.all(nb.fault_share[[2, 3, 5, 6, 7, 8, 9, 10, 11]] > 0.5)              # third, fourth, sixth to twelfth
    assert np.all(nb.fault_share[[0, 1, 4]] < 0.1)
    agrees(nb.KB * np.pi**2 / (nb.X1 - nb.X0) ** 2, "15.8")
    agrees(100 * (nb.one_element / nb.exact - 1)[[2, 11]], "11 2.7e2")
    assert np.abs(nb.lam_weighted / nb.exact - 1).max() < 0.0065


def test_mesh_convergence_table_1(nb, agrees):
    agrees(nb.mesh_table[:, 0], "2673 10465 41409 164737", 0)
    agrees(nb.mesh_table[:, 1], "0.0857493 0.0857487 0.0857483 0.0857482")
    agrees(nb.mesh_table[:, 2], "6.0563 6.0346 6.0265 6.0242")
    agrees(nb.mesh_table[:, 3], "0.97434 0.97433 0.97433 0.97432")
    agrees(nb.mesh_table[:, 4], "1.29e-4 3.21e-5 8.03e-6 2.01e-6")
    agrees(nb.limits, "0.0857481 6.0234")
    agrees(nb.limits[0] / nb.bound, "0.97432")
    agrees(nb.order_shape, "2.000 2.000 2.000")
    agrees(nb.order_1, "0.68 1.80")
    agrees(nb.order_2, "1.41 1.83")
    agrees(nb.mesh_table[0, 1] / nb.limits[0] - 1, "1.4e-5")
    agrees(100 * (nb.mesh_table[0, 2] / nb.limits[1] - 1), "0.55")


def test_time_constants_and_well_3_2(nb, agrees):
    agrees(nb.tau, "11.66 0.1651")
    agrees(nb.hand_estimate, "6.071")
    agrees(100 * (nb.hand_estimate / np.array([nb.mesh_table[0, 2], nb.limits[1]]) - 1), "0.25 0.8")
    agrees(nb.mean_pressure, "0.356")
    agrees(nb.one_mode_gap, "1.1e-4")
    agrees(nb.bdf2_errors, "5.5e-5 1.2e-5 2.8e-6")
    agrees(nb.bdf2_orders, "2.2 2.1")
    agrees(nb.unit_days, "35")
    agrees(nb.unit_days * nb.tau[1], "5.8")
    agrees(nb.unit_days * np.array([nb.tau[0], 1 / nb.two_tank]) / 365.25, "1.12 1.10")
    agrees(nb.well_bdf2_error, "8e-5")
    agrees(nb.far_error_2_modes, "4e-4")
    agrees(100 * nb.field_error_2_modes, "3.7")
    agrees(100 * nb.well_error_1000_modes, "8")
    agrees([row[0] for row in nb.run_times], "2673 10465 41409", 0)


def test_fault_bound_3_3_table_2(nb, agrees):
    agrees([nb.bound, nb.two_tank], "0.0880 0.0872")
    table = {
        "permeability": ("4.2 9.5 70 180 180", "0.235 0.782 0.974 0.997 0.9997"),
        "thickness": ("70 89 45 23", "0.974 0.987 0.994 0.997"),
        "volume": ("15 38 70 121", "0.972 0.974 0.974 0.974"),
        "gap": ("11.5 7.5 5.7 4.4", "6.30 10.1 13.9 20.7"),
        "off_mesh": ("71 72", "0.983 0.974"),
    }
    assert set(nb.sensitivity) == set(table)
    for name, (separation, ratio) in table.items():
        agrees(nb.sensitivity[name][:, 0], separation)
        agrees(nb.sensitivity[name][:, 1], ratio)
    agrees(nb.volume_ratios, "0.12 0.30 0.55 0.98")


def test_plan_modes_3_4(nb, agrees):
    assert (nb.below, nb.level) == (7948, 6)
    agrees(nb.two_term, "7954")
    assert (nb.first_depth_thin, nb.first_depth_thick) == (7949, 13)
    assert (nb.layered_count, nb.homogenized_count) == (3343, 4181)
    assert nb.grid_first_depth == 100                                               # 99 plan modes precede it


def test_mobility_front_3_5(nb, agrees):
    swing = lambda a: int(np.argmin(abs(nb.swings - a)))
    agrees(nb.k_front.max() / nb.k_front.min(), "1364")
    assert nb.share_weighted[0] < 1e-12
    agrees(nb.share_shape[0], "0.64")
    agrees(nb.share_weighted[[swing(0.3), swing(0.9)]], "0.21 0.50")
    agrees([nb.share_shape.min(), nb.share_shape.max()], "0.55 0.64")
    agrees(100 * nb.off_diagonal_ratio_midrange, "71")
    agrees(100 * nb.off_diagonal_ratio_mean, "59")
    agrees(100 * nb.diagonal_ratio_mean, "95")
    agrees(nb.f_mean, "1.06")
    agrees(nb.relative_coupling_max[swing(0.3)], "0.215")
    agrees(nb.relative_bound[swing(0.3)], "0.43")
    assert np.all(nb.relative_coupling_max[1:] <= nb.relative_bound[1:])
    agrees(nb.swings[nb.relative_bound >= 1 - 1e-6][0], "0.5")


def test_random_fields_3_5_table_3(nb, agrees):
    table = {                      # contrast median and maximum, weighted and shape-alone share, relative coupling
        "sigma = 1.6": ("1.4e3 4.2e3", "0.18 0.64", "0.26"),
        "sigma = 2.5": ("8.4e4 4.7e5", "0.13 0.76", "0.27"),
        "sigma = 3.5": ("7.8e6 8.6e7", "0.085 0.83", "0.28"),
        "layered and faulted": ("2.9e7 6.5e8", "0.11 0.70", "0.26"),
    }
    assert set(nb.coupling_table) == set(table)
    for name, (contrast, shares, coupling) in table.items():
        row = nb.coupling_table[name]
        assert len(row["contrast"]) == 20
        agrees([np.median(row["contrast"]), max(row["contrast"])], contrast)
        assert max(row["share_a0"]) < 1e-10
        agrees([np.median(row["share_weighted"]), np.median(row["share_shape"])], shares)
        agrees(max(row["relative_coupling"]), coupling)
        assert max(row["relative_coupling"]) <= 0.43 and max(row["bound_ratio"]) <= 1
        assert max(row["residual"]) < 3e-8 and max(row["orthogonality"]) < 1e-13


def test_reduced_models_3_5_table_4(nb, agrees):
    table = {                      # weighted, cosine, POD from another scenario, POD from the test scenario
        (0.3, 10): ("1.1e-2 2.4e-2 4.0e-2", 5.2e-6),
        (0.3, 40): ("3.4e-3 6.3e-3 8.5e-3", 1.7e-9),
        (0.3, 300): ("9.6e-4 4.1e-4 8.5e-3", 1.7e-9),
        (0.9, 10): ("3.3e-2 1.4e-1 1.9e-1", 6.2e-5),
        (0.9, 40): ("2.1e-2 2.7e-2 4.1e-2", 7.6e-9),
    }
    for case, (printed, own_pod) in table.items():
        late = nb.rom_errors[case][:, -1]
        agrees(late[:3], printed)
        assert own_pod / 5 < late[3] < 5 * own_pod                                  # sensitive to rounding
    for a in (0.3, 0.9):
        weighted, cosine = nb.rom_errors[a, 100][:2]
        assert cosine[-1] < weighted[-1]
        for n in (10, 40, 100, 300):
            assert nb.rom_errors[a, n][1, 0] < nb.rom_errors[a, n][0, 0]            # early time, near the well
    agrees(100 * nb.diagonal_only[[0, -1]], "2.9 24")


def test_discussion_3_6(nb, agrees):
    agrees(100 * nb.node_share, "60")
    agrees(100 * nb.element_share, "50")                                            # integral over the elements alone


def test_five_figures(nb):
    assert len(nb.plt.get_fignums()) == 5
