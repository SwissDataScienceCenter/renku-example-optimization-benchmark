# Use cases

Three mixed-integer linear programmes (MILP). Each has a Pyomo formulation
(`model.py`) and an MPS data file:

| Use case | Formulation | Data | Constraints | Variables (binary / integer / continuous) | Nonzeros |
|---|---|---|---|---|---|
| Building energy system | `buildingenergy/model.py` | `buildingenergy/buildingenergy.mps` | 277,594 | 154,978 (0 / 26,287 / 128,691) | 788,969 |
| Irish electricity unit commitment | `irish_electricity/model.py` | `irish_electricity/irish-electricity.mps` | 104,259 | 61,728 (9,888 / 0 / 51,840) | 523,257 |
| Physician scheduling | `physiciansched3_3/model.py` | `physiciansched3_3/physiciansched3-3.mps` | 266,227 | 79,555 (72,141 / 0 / 7,414) | 1,062,479 |

All three minimise their objective.

## Formulation

`mps_formulation.py` reads an MPS file and declares it as a Pyomo
`ConcreteModel` with sets, parameters, variables, constraints and objective:

```
min   sum_{j in J} c_j x_j + c_0
s.t.  L_i <= sum_{(i,j) in NZ} a_ij x_j <= U_i     for all i in I    (m.row)
      l_j <= x_j <= u_j                            for all j in J    (m.x bounds)
      x_j integer                                  for all j in J_int
```

| Pyomo component | Meaning |
|---|---|
| `m.I`, `m.J`, `m.J_int`, `m.NZ` | rows, variables, integer variables, nonzeros of A |
| `m.c`, `m.c0`, `m.a` | objective coefficients, objective constant, matrix coefficients |
| `m.L`, `m.U`, `m.l`, `m.u` | row and variable bounds (`None` means unbounded) |
| `m.x`, `m.row`, `m.obj` | variables, constraints, objective |

The reader was checked against the HiGHS 1.16 MPS reader on all three files:
the row and column counts, nonzeros, bounds, costs and integrality are
identical.

## Run

Create the environment from `../environment.yml` (Pyomo 6.11, HiGHS, SCIP,
CBC), then run from the repository root:

```bash
conda env create -f environment.yml && conda activate optimization-benchmark

python use-cases/irish_electricity/model.py --build-only        # build the model only
python use-cases/irish_electricity/model.py --relax             # LP relaxation
python use-cases/irish_electricity/model.py --time-limit 3600   # MILP with HiGHS
python use-cases/physiciansched3_3/model.py --solver scip --mip-gap 0.01 --tee
python use-cases/buildingenergy/model.py --solver cbc --threads 4
python use-cases/buildingenergy/model.py --option mip_heuristic_effort=0.3
```

| Option | Meaning |
|---|---|
| `--solver` | `highs` (default), `scip`, `cbc`; `glpk`, `gurobi`, `cplex` if installed |
| `--time-limit` | seconds, default 300 |
| `--mip-gap` | relative gap at which to stop, solver default if unset |
| `--threads` | solver threads (HiGHS, CBC, Gurobi, CPLEX) |
| `--option key=value` | any native solver option, repeatable |
| `--relax` | solve the LP relaxation instead of the MILP |
| `--no-defaults` | ignore the tuned options in `SOLVER_OPTIONS` of `model.py` |
| `--output-dir` | where results go, default `results/` |

Each solve writes `results/<instance>-<solver>[-lp].json` (termination,
objective, dual bound, gap, timings, options), a `.csv` with the nonzero
variable values of the best solution found, and the solver `.log`.

Executable solvers (SCIP, CBC) are killed at 1.2 × time limit + 120 s, and the
run is reported as `killedAtHardTimeLimit`: CBC checks its own limit only after
the root LP, which on irish-electricity runs for more than 15 minutes.

Each `model.py` holds tuned defaults in `SOLVER_OPTIONS`. With HiGHS the LP
relaxations of irish-electricity and physiciansched3-3 use the interior-point
solver (`solver=ipm`): with the default simplex, the irish-electricity LP ends with status "unknown" and the
physiciansched3-3 LP does not finish in 5 minutes. buildingenergy keeps the
default simplex, which is faster there.

HiGHS measures `time_limit` from the start of the Python process, so solve one
model per process (the command line does this).

In your own code:

```python
import sys
sys.path.insert(0, "use-cases")
from mps_formulation import load
from solve import solve, summarise

model = load("use-cases/irish_electricity/irish-electricity.mps")  # ConcreteModel
opt, results, seconds = solve(model, "highs", time_limit=600, mip_gap=0.01)
print(summarise(model, results, "irish-electricity", "highs", False, seconds, 0, {}).line())
```

These are hard instances. Short runs on a laptop (Apple M-series, 10 cores,
2026-12-04) did not reach proven optimality:

| Instance | Solver, limit | Best solution | Dual bound | Gap |
|---|---|---|---|---|
| buildingenergy | HiGHS, 300 s | 34,004.02 | 33,246.22 | 2.23 % |
| irish-electricity | HiGHS, 300 s | 3,822,544.21 | 3,642,623.04 | 4.71 % |
| irish-electricity | SCIP, 120 s | none | 3,619,275.01 | – |
| physiciansched3-3 | HiGHS, 300 s | none | 2,610,962.83 | – |

LP relaxation optima: buildingenergy 33,246.215059, irish-electricity
2,546,254.563336, physiciansched3-3 2,432,694.766159.

The MPS files take about 110 MB together. Store them with Git LFS or in a
data connector rather than committing them directly.
