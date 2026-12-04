"""Read an MPS data file and build its mathematical formulation in Pyomo.

Every use case in this folder is a mixed-integer linear programme (MILP) whose
data, meaning the coefficients, bounds and integrality, is stored in an MPS
file. The formulation is the same for all of them:

    min / max   sum_{j in J} c_j x_j + c_0
    s.t.        L_i <= sum_{(i,j) in NZ} a_ij x_j <= U_i     for all i in I
                l_j <= x_j <= u_j                            for all j in J
                x_j integer                                  for all j in J_int

with
    I       constraint rows                      J      variables (columns)
    J_int   integer variables, a subset of J     NZ     nonzero pairs (i, j) of A
    c_j     objective coefficients               c_0    objective constant
    a_ij    constraint coefficients
    L_i, U_i  row bounds (+-inf when absent: E rows have L_i = U_i,
              L rows have L_i = -inf, G rows have U_i = +inf; RANGES give both)
    l_j, u_j  variable bounds

``read_mps`` parses the data file in fixed or free MPS format: ROWS, COLUMNS
with INTORG/INTEND markers, RHS, RANGES, BOUNDS (UP LO FX FR MI PL BV LI UI)
and OBJSENSE. ``build_model`` declares the sets, parameters, variables,
constraints and objective above as a Pyomo ``ConcreteModel``.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pyomo.environ as pyo
from pyomo.core.expr.numeric_expr import LinearExpression

INF = math.inf


@dataclass
class MPSData:
    """Contents of an MPS file, as plain Python containers."""

    name: str = ""
    sense: str = "min"                                   # "min" or "max"
    obj_name: str | None = None
    obj_constant: float = 0.0                            # c_0
    rows: list[str] = field(default_factory=list)        # I, in file order
    row_type: dict[str, str] = field(default_factory=dict)       # E / L / G
    cols: list[str] = field(default_factory=list)        # J, in file order
    integer: set[str] = field(default_factory=set)       # J_int
    obj: dict[str, float] = field(default_factory=dict)  # c_j (nonzero only)
    # Row-wise sparse matrix: row -> list of (column, coefficient).
    a: dict[str, list[tuple[str, float]]] = field(default_factory=lambda: defaultdict(list))
    rhs: dict[str, float] = field(default_factory=dict)
    ranges: dict[str, float] = field(default_factory=dict)
    lb: dict[str, float] = field(default_factory=dict)   # l_j (default 0)
    ub: dict[str, float] = field(default_factory=dict)   # u_j (default +inf)

    # ------------------------------------------------------------------ bounds
    def row_bounds(self, row: str) -> tuple[float, float]:
        """Return (L_i, U_i) from the row type, RHS and RANGES entries."""
        kind, b = self.row_type[row], self.rhs.get(row, 0.0)
        r = self.ranges.get(row)
        if kind == "E":
            if r is None:
                return b, b
            return (b, b + abs(r)) if r >= 0 else (b - abs(r), b)
        if kind == "L":
            return (-INF if r is None else b - abs(r)), b
        if kind == "G":
            return b, (INF if r is None else b + abs(r))
        raise ValueError(f"Unknown row type {kind!r} for row {row}")

    def col_bounds(self, col: str) -> tuple[float, float]:
        return self.lb.get(col, 0.0), self.ub.get(col, INF)

    @property
    def nnz(self) -> int:
        return sum(len(entries) for entries in self.a.values())

    def summary(self) -> str:
        n_bin = sum(1 for j in self.integer if self.col_bounds(j) == (0.0, 1.0))
        return (
            f"{self.name}: {self.sense}imise, {len(self.rows):,} constraints, "
            f"{len(self.cols):,} variables ({n_bin:,} binary, "
            f"{len(self.integer) - n_bin:,} general integer, "
            f"{len(self.cols) - len(self.integer):,} continuous), "
            f"{self.nnz:,} nonzeros"
        )


def read_mps(path: str | Path) -> MPSData:
    """Parse an MPS file (fixed or free format; names must not contain spaces)."""
    data = MPSData()
    section = None
    in_int_block = False
    seen_cols: set[str] = set()
    free_rows: set[str] = set()  # extra N rows besides the objective: ignored

    with open(path, encoding="ascii", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\r\n")
            if not line.strip() or line.startswith("*"):
                continue
            tok = line.split()

            if not line[0].isspace():  # section header
                section = tok[0].upper()
                if section == "NAME":
                    data.name = tok[1] if len(tok) > 1 else ""
                elif section == "OBJSENSE" and len(tok) > 1:
                    data.sense = "max" if tok[1].upper().startswith("MAX") else "min"
                elif section == "ENDATA":
                    break
                elif section not in {"ROWS", "COLUMNS", "RHS", "RANGES", "BOUNDS",
                                     "OBJSENSE"}:
                    raise ValueError(f"Unsupported MPS section {section!r} in {path}")
                continue

            if section == "OBJSENSE":
                data.sense = "max" if tok[0].upper().startswith("MAX") else "min"

            elif section == "ROWS":
                kind, row = tok[0].upper(), tok[1]
                if kind == "N":
                    if data.obj_name is None:
                        data.obj_name = row
                    else:
                        free_rows.add(row)
                else:
                    data.rows.append(row)
                    data.row_type[row] = kind

            elif section == "COLUMNS":
                if len(tok) >= 3 and tok[1].strip("'\"").upper() == "MARKER":
                    marker = tok[2].strip("'\"").upper()
                    in_int_block = marker == "INTORG"
                    continue
                col = tok[0]
                if col not in seen_cols:
                    seen_cols.add(col)
                    data.cols.append(col)
                    if in_int_block:
                        data.integer.add(col)
                for row, val in zip(tok[1::2], tok[2::2]):
                    v = float(val)
                    if row == data.obj_name:
                        data.obj[col] = data.obj.get(col, 0.0) + v
                    elif row in free_rows:
                        continue
                    elif row in data.row_type:
                        data.a[row].append((col, v))
                    else:
                        raise ValueError(f"Column {col} refers to unknown row {row}")

            elif section in {"RHS", "RANGES"}:
                # The set name is optional: an odd token count means it is present.
                pairs = tok[1:] if len(tok) % 2 == 1 else tok
                for row, val in zip(pairs[0::2], pairs[1::2]):
                    v = float(val)
                    if section == "RHS" and row == data.obj_name:
                        data.obj_constant = -v  # MPS convention: RHS of obj = -c_0
                    elif row in data.row_type:
                        (data.rhs if section == "RHS" else data.ranges)[row] = v

            elif section == "BOUNDS":
                kind = tok[0].upper()
                # Bound set name is optional too: "UP BND x 4" or "UP x 4".
                needs_value = kind not in {"FR", "MI", "PL", "BV"}
                if needs_value:
                    col, val = (tok[2], float(tok[3])) if len(tok) >= 4 else (tok[1], float(tok[2]))
                else:
                    col = tok[2] if len(tok) >= 3 else tok[1]
                    val = None
                if col not in seen_cols:
                    raise ValueError(f"Bound on unknown column {col}")
                if kind == "UP":
                    data.ub[col] = val
                    if val < 0 and data.lb.get(col, 0.0) == 0.0:
                        data.lb[col] = -INF  # classic MPS rule for negative UP
                elif kind == "LO":
                    data.lb[col] = val
                elif kind == "FX":
                    data.lb[col] = data.ub[col] = val
                elif kind == "FR":
                    data.lb[col], data.ub[col] = -INF, INF
                elif kind == "MI":
                    data.lb[col] = -INF
                elif kind == "PL":
                    data.ub[col] = INF
                elif kind == "BV":
                    data.integer.add(col)
                    data.lb[col], data.ub[col] = 0.0, 1.0
                elif kind == "LI":
                    data.integer.add(col)
                    data.lb[col] = val
                elif kind == "UI":
                    data.integer.add(col)
                    data.ub[col] = val
                    if val < 0 and data.lb.get(col, 0.0) == 0.0:
                        data.lb[col] = -INF
                else:
                    raise ValueError(f"Unsupported bound type {kind!r} (column {col})")

    if data.obj_name is None:
        raise ValueError(f"No objective (N) row in {path}")
    if not data.name or data.name.lower() == "unknown":  # e.g. files written by Pyomo
        data.name = Path(path).stem
    return data


def _finite(v: float) -> float | None:
    return None if math.isinf(v) else v


def build_model(data: MPSData, relax: bool = False) -> pyo.ConcreteModel:
    """Build the Pyomo formulation of an MPS instance.

    With ``relax=True`` the integrality of J_int is dropped (LP relaxation).
    """
    m = pyo.ConcreteModel(name=data.name)

    # ---------------------------------------------------------------- sets
    m.I = pyo.Set(initialize=data.rows, ordered=True, doc="constraint rows")
    m.J = pyo.Set(initialize=data.cols, ordered=True, doc="variables")
    m.J_int = pyo.Set(within=m.J, initialize=[j for j in data.cols if j in data.integer],
                      ordered=True, doc="integer variables")
    m.NZ = pyo.Set(within=m.I * m.J, dimen=2, ordered=True, doc="nonzeros of A",
                   initialize=[(i, j) for i in data.rows for j, _ in data.a.get(i, ())])

    # ---------------------------------------------------------- parameters
    m.c = pyo.Param(m.J, initialize=data.obj, default=0.0, doc="objective coefficients")
    m.c0 = pyo.Param(initialize=data.obj_constant, doc="objective constant")
    m.a = pyo.Param(m.NZ, doc="constraint coefficients",
                    initialize={(i, j): v for i in data.rows for j, v in data.a.get(i, ())})
    row_bounds = {i: data.row_bounds(i) for i in data.rows}
    m.L = pyo.Param(m.I, within=pyo.Any, doc="row lower bound (None = -inf)",
                    initialize={i: _finite(lo) for i, (lo, _) in row_bounds.items()})
    m.U = pyo.Param(m.I, within=pyo.Any, doc="row upper bound (None = +inf)",
                    initialize={i: _finite(hi) for i, (_, hi) in row_bounds.items()})
    col_bounds = {j: data.col_bounds(j) for j in data.cols}
    m.l = pyo.Param(m.J, within=pyo.Any, doc="variable lower bound (None = -inf)",
                    initialize={j: _finite(lo) for j, (lo, _) in col_bounds.items()})
    m.u = pyo.Param(m.J, within=pyo.Any, doc="variable upper bound (None = +inf)",
                    initialize={j: _finite(hi) for j, (_, hi) in col_bounds.items()})

    # ----------------------------------------------------------- variables
    integer = set(m.J_int)

    def domain(model, j):
        if relax or j not in integer:
            return pyo.Reals
        return pyo.Binary if (model.l[j], model.u[j]) == (0.0, 1.0) else pyo.Integers

    m.x = pyo.Var(m.J, within=domain, bounds=lambda model, j: (model.l[j], model.u[j]))

    # --------------------------------------------------------- constraints
    # Row-wise column lists so that each row is built in O(row length).
    row_cols = {i: [j for j, _ in data.a.get(i, ())] for i in data.rows}

    def row_rule(model, i):
        cols = row_cols[i]
        lo, hi = model.L[i], model.U[i]
        if not cols:  # empty row: 0 must lie in [L_i, U_i]
            if (lo is not None and lo > 0) or (hi is not None and hi < 0):
                raise ValueError(f"Empty row {i} is infeasible")
            return pyo.Constraint.Skip
        if lo is None and hi is None:
            return pyo.Constraint.Skip
        expr = LinearExpression(constant=0.0,
                                linear_coefs=[model.a[i, j] for j in cols],
                                linear_vars=[model.x[j] for j in cols])
        return (lo, expr, hi)

    m.row = pyo.Constraint(m.I, rule=row_rule)

    # ----------------------------------------------------------- objective
    obj_cols = [j for j in data.cols if j in data.obj]
    m.obj = pyo.Objective(
        expr=LinearExpression(constant=pyo.value(m.c0),
                              linear_coefs=[m.c[j] for j in obj_cols],
                              linear_vars=[m.x[j] for j in obj_cols]),
        sense=pyo.maximize if data.sense == "max" else pyo.minimize,
    )
    return m


def load(path: str | Path, relax: bool = False, verbose: bool = True) -> pyo.ConcreteModel:
    """Read ``path`` and return its Pyomo model, printing timings if ``verbose``."""
    t0 = time.perf_counter()
    data = read_mps(path)
    t1 = time.perf_counter()
    model = build_model(data, relax=relax)
    t2 = time.perf_counter()
    if verbose:
        print(data.summary())
        print(f"read MPS {t1 - t0:.1f} s, build Pyomo model {t2 - t1:.1f} s")
    return model

