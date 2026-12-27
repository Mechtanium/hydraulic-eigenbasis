"""Paper 1, checks of ``paper1_hydraulic_eigenbasis.ipynb`` against the values of Sections 8, 9 and 10.2.

Results may differ from the listed values by one unit in the last digit, quantities at rounding
level have upper limits, and run times are not tested.
"""
import numpy as np
import pytest
from conftest import run_notebook


@pytest.fixture(scope="module")
def nb():
    return run_notebook("paper1_hydraulic_eigenbasis.ipynb")


def test_pancake_effect_8(nb, agrees):
    assert (nb.below, nb.level, nb.first_depth) == (7948, 6, 7949)
    agrees(nb.two_term, "7954")


def test_phase_coupling_9(nb, agrees):
    assert len(nb.coupling) == 40                                                   # 20 mobilities on two fields
    for row in nb.coupling.values():
        assert row["coupling"] <= row["bound"] + 1e-9                               # inequality (21)
        assert 1 - row["delta"] - 1e-9 <= row["eig_min"] and row["eig_max"] <= 1 + row["delta"] + 1e-9
    for sigma in (1.6, 2.5):
        assert nb.coupling[sigma, "uniform", "total"]["coupling"] < 1e-9
    front = lambda ratio: [nb.coupling[1.6, f"front at 1, R = {ratio:g}", phase]["coupling"] for phase in ("water", "oil", "total")]
    agrees(front(0.5), "0.994 0.953 0.332")
    agrees(front(2), "0.994 0.884 0.146")
    agrees(front(10), "0.995 0.612 0.434")


def test_mesh_refinement_10_2(nb, agrees):
    assert np.abs(nb.uniform[-1] / nb.uniform_exact - 1).max() < 2e-5
    agrees(nb.fault[-1, :2], "0.0857482 6.0242")
    agrees(nb.fault_exact[:5], "0.0857481 6.0234 13.697 15.030 15.424")
    agrees(nb.random_field[-1], "11.7422 19.6321 27.0131 42.8040 49.2391")
    for eigenvalues in (nb.uniform, nb.random_field):
        steps = np.diff(eigenvalues, axis=0)
        orders = np.log2(steps[:-1] / steps[1:])
        assert np.all((1.95 < orders) & (orders < 2.05))


def test_eigensolver_cost_10_2(nb):
    assert [row[0] for row in nb.cost[::3]] == [2673, 10465, 41409, 164737]
    assert max(row[-1] for row in nb.cost) < 1e-7                                   # residuals
