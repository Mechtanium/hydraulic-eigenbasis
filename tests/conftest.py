"""Shared tools of the paper tests, a notebook runner and a comparison with printed numbers."""
import json
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
matplotlib.use("Agg")


def run_notebook(name):
    """Run the code cells of a notebook and return its variables."""
    space = {}
    for cell in json.loads((ROOT / name).read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), space)
    return SimpleNamespace(**space)


@pytest.fixture(scope="session")
def agrees():
    def check(values, printed, units=1.0):
        """Assert agreement with printed numbers within ``units`` of their last digits."""
        values, printed = np.ravel(values), printed.split()
        assert len(values) == len(printed)
        for value, text in zip(values, printed):
            assert abs(value - float(text)) <= units * 10.0 ** Decimal(text).as_tuple().exponent, (value, text)
    return check
