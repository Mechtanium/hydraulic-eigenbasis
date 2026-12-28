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
    assert max(nb.resistance_errors) < 0.0125                                       # printed as 1.2 per cent
    agrees(100 * nb.excess_over_two_tank, "0.9 7")
    agrees(100 * (1 / nb.sensitivity["permeability"][1, 1] - 1), "28")


def test_plan_modes_3_4(nb, agrees):
    assert (nb.below, nb.level) == (7948, 6)
    agrees(nb.two_term, "7954")
    assert (nb.first_depth_thin, nb.first_depth_thick) == (7949, 13)
    assert (nb.layered_count, nb.homogenized_count) == (3343, 4181)
    assert nb.anisotropic_counts == [814, 85]
    agrees(100 * nb.depth_varying, "4")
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
    agrees(nb.epsilon, " ".join(f"{a:.6f}" for a in nb.swings))                     # the bound (18) equals the swing
    assert np.all(nb.relative_coupling_max[1:] <= nb.epsilon[1:]) and np.all(nb.share_weighted[1:] <= nb.epsilon[1:])
    agrees(nb.near_diagonal_up_to, "0.14")
    agrees(nb.refined_shares, "0.21 0.22 0.23 0.50 0.53 0.54")     # three meshes at a = 0.3 and 0.9


def test_random_fields_3_5_table_3(nb, agrees):
    table = {                      # contrast median and maximum, weighted and shape-alone share, relative coupling
        "sigma = 1.6": ("1.4e3 4.2e3", "0.18 0.64", "0.26"),
        "sigma = 2.5": ("8.4e4 4.7e5", "0.13 0.76", "0.27"),
        "sigma = 3.5": ("7.8e6 8.6e7", "0.085 0.82", "0.28"),
        "layered and faulted": ("2.9e7 6.5e8", "0.093 0.70", "0.27"),
    }
    assert list(nb.SIGMA) == list(table) and len(nb.base["contrast"]) == 80
    share, coupling, epsilon = nb.base["share"], nb.base["coupling"], nb.base["epsilon"]   # field, shape, swing (, basis)
    for i, (contrast, shares, largest) in enumerate(table.values()):
        family = slice(20 * i, 20 * i + 20)
        agrees([np.median(nb.base["contrast"][family]), nb.base["contrast"][family].max()], contrast)
        agrees(np.median(share[family, 0, 1], axis=0), shares)
        agrees(coupling[family, 0, 1].max(), largest)
        assert abs(np.median(nb.fine["share"][family, 0, 1, 0]) - np.median(share[family, 0, 1, 0])) < 0.005
    assert share[:, :, 0, 0].max() < 1e-10 and nb.base["residual"].max() < 3e-8 and nb.base["orthogonality"].max() < 1e-13
    agrees(abs(nb.fine["share"][:, 0, 1, 0] - share[:, 0, 1, 0]).max(), "0.08")
    smaller = (share[..., 1:, 0] < share[..., 1:, 1]).sum(axis=0)                          # shape, swing
    assert np.all(smaller[0] == 80) and np.all(smaller[:, 0] == 80)
    agrees(smaller[1:, 1].min(), "76")
    assert nb.base["remainder"].max() <= 1 + 1e-9                                          # bound (17)
    ratios = [(part / epsilon[..., 1:]).max() for part in (share[..., 1:, 0], coupling[..., 1:])]    # bound (18)
    assert max(ratios) <= 1
    agrees(100 * np.array(ratios), "85 97")


def test_reduced_models_3_5_table_4(nb, agrees):
    table = """
        0.3  10  3.0  12   4.8  5.8  22   60 60
        0.3  40  1.1  5.7  3.4  2.9  11   59 52
        0.3 100  0.70 1.9  3.4  1.8  4.4  48 44
        0.9  10  9.1  20   13   13   24   57 52
        0.9  40  4.6  9.2  10   7.2  10   45 40
        0.9 100  2.0  2.8  10   4.1  4.1  33 32
        0.3  10  40   80   59   0.94 61   20 20
        0.3  40  18   77   54   0.50 61   20 20
        0.3 100  12   71   54   0.30 61   20 20
        0.9  10  29   75   49   1.2  53   20 20
        0.9  40  13   73   43   0.58 53   20 20
        0.9 100  8.6  70   43   0.25 53   20 20""".split("\n")[1:]
    assert len(nb.model_table) == len(table)
    for row, printed in zip(nb.model_table, table):
        agrees(row, printed)
    wins, fine_wins = (nb.wins(study["errors"][:, 0]).sum(axis=0) for study in (nb.base, nb.fine))    # swing, N, time
    agrees(wins[..., 2], "80 79 68 77 65 53")
    agrees([80 - wins[..., 0].max(), 80 - wins[..., 0].min()], "49 57")                    # early time 0.01
    assert abs(fine_wins - wins)[..., 2:].max() <= 3
    agrees(20 - nb.wins(nb.base["errors"][:20, 0]).sum(axis=0)[:, 2, 2], "12 15")          # sigma = 1.6 with 100 modes
    agrees(nb.wins(nb.base["errors"][:, 1:]).sum(axis=(0, 1))[:, 0, 2], "320 278", 3)      # four other wells
    agrees([np.median(nb.base["tau"][:60]), np.median(nb.base["tau"][60:])], "0.29 66")
    other = (nb.base["errors"][:, 0, :, :, 0, 2] < nb.base["pod_errors"][:, :, :, 0, 2]).sum(axis=0)
    agrees([other.min(), other.max()], "59 80")
    assert max(np.median(nb.base["pod_errors"][group, :, 0, 1, 2], axis=0).max() for group in (~nb.faulted, nb.faulted)) < 2.5e-4
    assert nb.base["pod_vectors"].max() < 30
    changes = 100 * nb.base["diagonal_only"][~nb.faulted]
    agrees([*np.median(changes, axis=0)[[0, -1]], *changes.max(axis=0)[[0, -1]]], "1.3 12 4.3 52")
    assert nb.reference_error < 1e-10


def test_fault_with_pore_space_3_5(nb, agrees):
    agrees(np.median(nb.fluid["trapped"]), "22")
    assert 0.5e-4 < np.median(nb.fluid["share"][:, 0, 1, 0]) < 2e-4                        # printed as 1e-4
    agrees(100 * np.median(nb.fluid["errors"][:, 0, 0, :2, :, 2], axis=0).T, "46 43 80 77")


def test_discussion_3_6(nb, agrees):
    agrees(100 * np.median(nb.base["tight"][~nb.faulted], axis=0), "71 9")


def test_five_figures(nb):
    assert len(nb.plt.get_fignums()) == 5
