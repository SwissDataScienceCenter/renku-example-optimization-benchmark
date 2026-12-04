"""Solve a use-case model with a Pyomo solver and save the results.

Used by the ``model.py`` script of each use case:

    python <use-case>/model.py [--solver highs|scip|cbc|gurobi|cplex]
                               [--time-limit S] [--mip-gap G] [--threads N]
                               [--option key=value ...] [--relax]
                               [--build-only] [--output-dir DIR] [--tee]

Each run writes to ``--output-dir`` (default: ``results/``):
    <instance>-<solver>[-lp].json   status, objective, bound, gap, timings, options
    <instance>-<solver>[-lp].csv    nonzero variable values of the best solution
    <instance>-<solver>[-lp].log    solver log
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pyomo.environ as pyo
from pyomo.common.errors import ApplicationError

from mps_formulation import build_model, read_mps

logging.getLogger("pyomo").setLevel(logging.ERROR)

#: Friendly solver names -> Pyomo SolverFactory names.
SOLVER_ALIASES = {"highs": "appsi_highs"}

#: Option names for the generic settings, per Pyomo solver.
GENERIC_OPTIONS = {
    "appsi_highs": {"time_limit": "time_limit", "mip_gap": "mip_rel_gap", "threads": "threads"},
    "scip": {"time_limit": "limits/time", "mip_gap": "limits/gap"},
    "cbc": {"time_limit": "seconds", "mip_gap": "ratioGap", "threads": "threads"},
    "glpk": {"time_limit": "tmlim", "mip_gap": "mipgap"},
    "gurobi": {"time_limit": "TimeLimit", "mip_gap": "MIPGap", "threads": "Threads"},
    "cplex": {"time_limit": "timelimit", "mip_gap": "mip_tolerances_mipgap",
              "threads": "threads"},
}

#: Hard wall-clock limit for executable solvers: factor * time limit + grace.
HARD_LIMIT_FACTOR = 1.2
HARD_LIMIT_GRACE_S = 120

#: Terminations after which a solution may be loaded.
_WITH_SOLUTION = {
    pyo.TerminationCondition.optimal,
    pyo.TerminationCondition.globallyOptimal,
    pyo.TerminationCondition.locallyOptimal,
    pyo.TerminationCondition.feasible,
    pyo.TerminationCondition.maxTimeLimit,
    pyo.TerminationCondition.maxIterations,
    pyo.TerminationCondition.maxEvaluations,
    pyo.TerminationCondition.userInterrupt,
}


@dataclass
class SolveResult:
    instance: str
    solver: str
    problem: str                   # "MILP" or "LP relaxation"
    status: str
    termination: str
    objective: float | None        # best solution found (primal bound)
    bound: float | None            # dual bound (for minimisation: lower bound)
    gap: float | None              # relative gap |objective - bound| / |objective|
    solve_time_s: float
    build_time_s: float
    options: dict = field(default_factory=dict)
    finished: str = ""

    def line(self) -> str:
        fmt = lambda v: "n/a" if v is None else f"{v:,.6f}"  # noqa: E731
        gap = "n/a" if self.gap is None else f"{100 * self.gap:.4f} %"
        return (f"{self.solver}: {self.termination} | objective {fmt(self.objective)} | "
                f"bound {fmt(self.bound)} | gap {gap} | {self.solve_time_s:.1f} s")


def _float(v) -> float | None:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isinf(v) or math.isnan(v) else v


def solve(model: pyo.ConcreteModel, solver: str = "highs", time_limit: float | None = 300,
          mip_gap: float | None = None, threads: int | None = None,
          options: dict | None = None, tee: bool = False,
          log_path: Path | None = None) -> tuple[pyo.SolverFactory, object, float]:
    """Run ``solver`` on ``model``; return (solver object, results, wall time).

    ``log_path``, if given, receives the solver log.
    """
    name = SOLVER_ALIASES.get(solver, solver)
    opt = pyo.SolverFactory(name)
    if not opt.available(exception_flag=False):
        raise RuntimeError(f"Solver '{solver}' ({name}) is not available in this environment")
    names = GENERIC_OPTIONS.get(name, {})
    for key, value in (("time_limit", time_limit), ("mip_gap", mip_gap), ("threads", threads)):
        if value is not None:
            if key not in names:
                print(f"warning: --{key.replace('_', '-')} is not mapped for {name}; "
                      f"pass it with --option")
                continue
            opt.options[names[key]] = value
    for key, value in (options or {}).items():
        opt.options[key] = value
    kwargs = {}
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if name == "appsi_highs":
            opt.options["log_file"] = str(log_path)
        else:
            kwargs["logfile"] = str(log_path)
    if time_limit is not None and not name.startswith("appsi_"):
        # Executable solvers (scip, cbc, ...) may overrun their own limit, e.g.
        # CBC checks it only after the root LP. Pyomo kills the process after
        # this hard limit; the run is then reported as killed, without solution.
        kwargs["timelimit"] = int(time_limit * HARD_LIMIT_FACTOR + HARD_LIMIT_GRACE_S)
    start = time.perf_counter()
    try:
        results = opt.solve(model, tee=tee, load_solutions=False, **kwargs)
    except (ApplicationError, subprocess.TimeoutExpired):
        if "timelimit" not in kwargs or time.perf_counter() - start < kwargs["timelimit"]:
            raise
        print(f"warning: {name} killed after the hard limit of {kwargs['timelimit']} s")
        results = None
    return opt, results, time.perf_counter() - start


def _bounds_from_scip_log(log_path: Path | None) -> tuple[float | None, float | None]:
    """Return (primal, dual) bound from a SCIP log; Pyomo drops them sometimes."""
    if log_path is None or not log_path.is_file():
        return None, None
    found = {}
    for line in log_path.read_text(errors="replace").splitlines():
        m = re.match(r"(Primal|Dual) Bound\s*:\s*([-+0-9.eE]+)", line.strip())
        if m:
            v = _float(m.group(2))
            found[m.group(1)] = None if v is None or abs(v) >= 1e20 else v
    return found.get("Primal"), found.get("Dual")


def summarise(model, results, instance, solver, relax, solve_time, build_time,
              options, log_path: Path | None = None) -> SolveResult:
    """Load the best solution (if any) and collect objective, bound and gap.

    ``results`` is None when the solver process was killed at the hard limit.
    """
    if results is None:
        return SolveResult(
            instance=instance, solver=solver, problem="LP relaxation" if relax else "MILP",
            status="aborted", termination="killedAtHardTimeLimit", objective=None,
            bound=None, gap=None, solve_time_s=round(solve_time, 3),
            build_time_s=round(build_time, 3), options=options,
            finished=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    term = results.solver.termination_condition
    objective = None
    if term in _WITH_SOLUTION:
        try:
            model.solutions.load_from(results)
            # None if the solver returned no (complete) solution.
            objective = _float(pyo.value(model.obj, exception=False))
        except Exception:  # no feasible solution available
            pass
    minimise = model.obj.sense == pyo.minimize
    lb, ub = _float(results.problem.lower_bound), _float(results.problem.upper_bound)
    bound = lb if minimise else ub
    if bound is None and SOLVER_ALIASES.get(solver, solver) == "scip":
        bound = _bounds_from_scip_log(log_path)[1]
    if objective is not None and term == pyo.TerminationCondition.optimal and bound is None:
        bound = objective
    gap = None
    if objective is not None and bound is not None:
        gap = abs(objective - bound) / max(abs(objective), 1e-10)
    return SolveResult(
        instance=instance, solver=solver, problem="LP relaxation" if relax else "MILP",
        status=str(results.solver.status), termination=str(term), objective=objective,
        bound=bound, gap=gap, solve_time_s=round(solve_time, 3),
        build_time_s=round(build_time, 3), options=options,
        finished=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def write_outputs(model, result: SolveResult, out_dir: Path) -> tuple[Path, Path | None]:
    """Write the result summary (JSON) and the nonzero solution values (CSV)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{result.instance}-{result.solver}" + ("-lp" if result.problem != "MILP" else "")
    json_path = out_dir / f"{stem}.json"
    json_path.write_text(json.dumps(asdict(result), indent=2) + "\n")
    if result.objective is None:
        return json_path, None
    csv_path = out_dir / f"{stem}.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variable", "value"])
        for j in model.J:
            v = model.x[j].value
            if v is not None and abs(v) > 1e-9:
                w.writerow([j, repr(v)])
    return json_path, csv_path


def _parse_option(text: str) -> tuple[str, object]:
    key, sep, value = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"expected key=value, got {text!r}")
    for cast in (int, float):
        try:
            return key, cast(value)
        except ValueError:
            pass
    return key, value


def cli(mps_file: Path, description: str, solver_options: dict | None = None) -> SolveResult | None:
    """Command-line entry point shared by the use-case ``model.py`` scripts.

    ``solver_options`` maps a solver name to defaults for the MILP (``"mip"``)
    and the LP relaxation (``"lp"``); ``--option`` overrides them.
    """
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--mps", type=Path, default=mps_file, help="MPS data file")
    p.add_argument("--solver", default="highs", help="highs, scip, cbc, glpk, gurobi, cplex")
    p.add_argument("--time-limit", type=float, default=300, help="seconds")
    p.add_argument("--mip-gap", type=float, default=None,
                   help="relative MIP gap at which to stop (solver default if unset)")
    p.add_argument("--threads", type=int, default=None, help="solver threads")
    p.add_argument("--option", type=_parse_option, action="append", default=[],
                   metavar="KEY=VALUE", help="extra solver option, repeatable")
    p.add_argument("--relax", action="store_true", help="solve the LP relaxation")
    p.add_argument("--build-only", action="store_true", help="build the model, do not solve")
    p.add_argument("--output-dir", type=Path, default=Path("results"),
                   help="where to write the JSON summary and CSV solution")
    p.add_argument("--no-defaults", action="store_true",
                   help="ignore the use case's tuned solver options")
    p.add_argument("--tee", action="store_true", help="show the solver log")
    args = p.parse_args()

    t0 = time.perf_counter()
    data = read_mps(args.mps)
    model = build_model(data, relax=args.relax)
    build_time = time.perf_counter() - t0
    print(data.summary())
    print(f"model built in {build_time:.1f} s")
    if args.build_only:
        return None

    options = {}
    if not args.no_defaults:
        options.update((solver_options or {}).get(args.solver, {}).get(
            "lp" if args.relax else "mip", {}))
    options.update(dict(args.option))
    if options:
        print(f"solver options: {options}")

    stem = f"{data.name}-{args.solver}" + ("-lp" if args.relax else "")
    log_path = args.output_dir / f"{stem}.log"
    _, results, solve_time = solve(model, args.solver, args.time_limit, args.mip_gap,
                                   args.threads, options, args.tee, log_path)
    used = {"time_limit": args.time_limit, "mip_gap": args.mip_gap,
            "threads": args.threads, **options}
    result = summarise(model, results, data.name, args.solver, args.relax, solve_time,
                       build_time, {k: v for k, v in used.items() if v is not None},
                       log_path)
    print(result.line())
    json_path, csv_path = write_outputs(model, result, args.output_dir)
    print(f"wrote {json_path}" + (f", {csv_path}" if csv_path else "") + f" and {log_path}")
    return result
