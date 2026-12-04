"""Unit commitment of the Irish electricity system (MILP).

Mathematical formulation (Pyomo) of the ``irish-electricity.mps`` instance. The data file
``irish-electricity.mps`` sits next to this script; the generic MILP formulation and
the MPS reader are in ``../mps_formulation.py``.

Instance (checked against the HiGHS MPS reader):
    minimise, 104,259 constraints (10,537 =, 36,195 >=,
    57,527 <=), 61,728 variables (9,888 binary,
    51,840 continuous), 523,257 nonzeros.

The names in the data file are readable: 54 generating units over 96 time
periods (e.g. p_<unit>_<period>), with binary commitment, start-up and
shut-down variables (u, v, w) and piecewise-linear cost segments (delta).
Constraint groups include production cost (Prodcost, PWL_*), power limits
(PowerLowerLimit, UpperPowerLimit), ramping (RampUpSlow, RampdownFast, ...),
minimum up and down times (Up_consecOn_*, MinDown*), the logic linking u, v
and w (Link_u_v, Link_v_w, UV_pair, ...) and hot or cold start-up costs
(C12_hotstart, C12_coldstart*). The model keeps the generic form of
mps_formulation.py, so these names appear as indices of the sets I and J:
    min  c'x   s.t.  L <= A x <= U,  l <= x <= u,  x_j binary for j in J_int.

Usage:
    python irish_electricity/model.py                  # solve with HiGHS, 300 s time limit
    python irish_electricity/model.py --relax          # LP relaxation
    python irish_electricity/model.py --solver scip --time-limit 3600 --tee
    python irish_electricity/model.py --build-only     # only build the Pyomo model
    python irish_electricity/model.py --mip-gap 0.01 --threads 4 --option mip_heuristic_effort=0.2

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
MPS_FILE = HERE / "irish-electricity.mps"

#: Tuned solver defaults: solver -> {"mip": {...}, "lp": {...}}. Override with
#: --option key=value, or ignore with --no-defaults.
# HiGHS simplex ends the LP relaxation with status "unknown"; IPM solves it
# to optimality in about 30 s.
SOLVER_OPTIONS = {"highs": {"mip": {}, "lp": {"solver": "ipm"}}}


def build(relax: bool = False):
    """Return the Pyomo model of this use case."""
    return build_model(read_mps(MPS_FILE), relax=relax)


if __name__ == "__main__":
    cli(MPS_FILE, __doc__.splitlines()[0], SOLVER_OPTIONS)
