# Hydraulic eigenbasis

Code for two papers on the eigenbasis of the porosity-weighted flow operator of reservoir rock.

| Paper | Notebook | Tests |
| --- | --- | --- |
| 1. *The Hydraulic Eigenbasis: Spectral Theory of the Flow Operator in Porous Rock* | [paper1_hydraulic_eigenbasis.ipynb](paper1_hydraulic_eigenbasis.ipynb) | [tests/test_paper1.py](tests/test_paper1.py) |
| 2. *Spectral Properties of the Finite-Element Flow Operator for Single-Phase Flow in Sealed Heterogeneous Reservoirs: Bounds and Numerical Checks* | [paper2_bounds_and_checks.ipynb](paper2_bounds_and_checks.ipynb) | [tests/test_paper2.py](tests/test_paper2.py) |

The notebooks follow the sections of the papers. They create the test cases, load the library and then alternate between the computation of a section and its tables and figures. The package `eigenbasis` holds the shared functions.

## Use

The code needs Python 3.12 or later.

```bash
python -m pip install -r requirements.txt
jupyter lab
```

The tests run both notebooks and compare the results with the values of the papers, within one unit of the last printed digit. Run times depend on the computer and are not tested.

```bash
python -m pytest
```

A notebook takes one to four minutes on a laptop. The study of 80 random fields in the second notebook shares its work between up to six processes.

## Licence

The code is available under the [MIT License](LICENSE).
