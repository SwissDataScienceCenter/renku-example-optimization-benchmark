"""Physician scheduling (MILP).

Mathematical formulation (Pyomo) of the ``physiciansched3-3.mps`` instance. The data file
``physiciansched3-3.mps`` sits next to this script; the generic MILP formulation and
the MPS reader are in ``../mps_formulation.py``.

Instance (checked against the HiGHS MPS reader):
    minimise, 266,227 constraints (319 =, 6,567 >=,
    259,341 <=), 79,555 variables (72,141 binary,
    7,414 continuous), 1,062,479 nonzeros.

Rows (r1, r2, ...) and columns (c1, c2, ...) are anonymised in the data
file, so the model is stated in the generic form of mps_formulation.py:
    min  c'x   s.t.  L <= A x <= U,  l <= x <= u,  x_j binary for j in J_int.

Usage:
    python physiciansched3_3/model.py                  # solve with HiGHS, 300 s time limit
    python physiciansched3_3/model.py --relax          # LP relaxation
    python physiciansched3_3/model.py --solver scip --time-limit 3600 --tee
    python physiciansched3_3/model.py --build-only     # only build the Pyomo model
    python physiciansched3_3/model.py --mip-gap 0.01 --threads 4 --option mip_heuristic_effort=0.2

Results go to results/<instance>-<solver>.json (status, objective, bound,
gap), .csv (nonzero variable values) and .log (solver log).
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from mps_formulation import build_model, read_mps  # noqa: E402
from solve import cli  # noqa: E402

#: Data file of this use case.
MPS_FILE = HERE / "physiciansched3-3.mps"

#: Tuned solver defaults: solver -> {"mip": {...}, "lp": {...}}. Override with
#: --option key=value, or ignore with --no-defaults.
# HiGHS simplex does not finish the LP relaxation in 5 min; IPM solves it in
# about 30 s.
SOLVER_OPTIONS = {"highs": {"mip": {}, "lp": {"solver": "ipm"}}}


def build(relax: bool = False):
    """Return the Pyomo model of this use case."""
    return build_model(read_mps(MPS_FILE), relax=relax)


if __name__ == "__main__":
    cli(MPS_FILE, __doc__.splitlines()[0], SOLVER_OPTIONS)
