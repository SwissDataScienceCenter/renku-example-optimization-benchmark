"""Building energy system optimisation (MILP).

Mathematical formulation (Pyomo) of the ``buildingenergy.mps`` instance. The data file
``buildingenergy.mps`` sits next to this script; the generic MILP formulation and
the MPS reader are in ``../mps_formulation.py``.

Instance (checked against the HiGHS MPS reader):
    minimise, 277,594 constraints (26,281 =, 78,841 >=,
    172,472 <=), 154,978 variables
    (26,287 general integer, 128,691 continuous), 788,969 nonzeros.

Rows (c1, c2, ...) and columns (x1, x2, ...) are anonymised in the data
file, so the model is stated in the generic form of mps_formulation.py:
    min  c'x   s.t.  L <= A x <= U,  l <= x <= u,  x_j integer for j in J_int.

Usage:
    python buildingenergy/model.py                  # solve with HiGHS, 300 s time limit
    python buildingenergy/model.py --relax          # LP relaxation
    python buildingenergy/model.py --solver scip --time-limit 3600 --tee
    python buildingenergy/model.py --build-only     # only build the Pyomo model
    python buildingenergy/model.py --mip-gap 0.01 --threads 4 --option mip_heuristic_effort=0.2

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
MPS_FILE = HERE / "buildingenergy.mps"

#: Tuned solver defaults: solver -> {"mip": {...}, "lp": {...}}. Override with
#: --option key=value, or ignore with --no-defaults.
# The LP relaxation solves faster with the default dual simplex (about 1 min)
# than with the interior-point method.
SOLVER_OPTIONS = {"highs": {"mip": {}, "lp": {}}}


def build(relax: bool = False):
    """Return the Pyomo model of this use case."""
    return build_model(read_mps(MPS_FILE), relax=relax)


if __name__ == "__main__":
    cli(MPS_FILE, __doc__.splitlines()[0], SOLVER_OPTIONS)
