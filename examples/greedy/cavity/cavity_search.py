"""
Parallel search of the shape parameters (eps_u, eps_p, eps_t) for the greedy cavity experiment.

Every combination of the grids below is one run of cavity_model.solve in its own single-threaded process.
The problem, candidate grids, tolerances, validation points and test mesh are those of cavity_greedy.py.
Stored for every run:
    res_val         final validation residual Res_V (random points off the candidate grids),
    err_u, err_p    final errors against the finite element reference,
    history         M, err_u, err_p and Res every monitor_every steps (so smaller M can be read off),
    termination     breakdowns are stored too, but marked as not admissible.
The parameters are chosen as in the thesis: smallest Res_V, breakdowns excluded. The reference is not used
for the choice; the smallest Err_u is printed next to it for comparison.

Run with:  python cavity_search.py            (nohup python -u cavity_search.py > search.log 2>&1 &)
Output:    output/shape_search/parallel_<name>.jsonl, one line per finished run. A restarted search skips the
           finished runs; if all are finished, only the tables are printed.
"""

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"             # before the first import of numpy; inherited by the processes

import contextlib
import io
import itertools
import json
import multiprocessing as mp
from time import perf_counter

import _paths  # noqa: F401
import cavity_greedy as experiment
import cavity_model as cm
import grids
import numpy as np
from error_measures import training_residuals
from shape_parameters import BREAKDOWN

# ============================== settings =================================
workers = 24                    # parallel processes (at most the number of cores; about 1 GB each at M = 4000)

kernel = "DIV"                  # velocity kernel: "DIAG" or "DIV"
rule = "fgreedy"                # selection rule: "fgreedy" or "geometric"
M_max = 4500                    # maximal number of scalar functionals (DIV: 18 per 4 points, 1000 points)
search_grid = {
    "Gaussian": dict(u=[4.5, 5.5, 6.5, 8.0, 10.0], p=[2.5, 3.5, 5.0, 7.0, 9.0], t=[2.0, 3.0, 4.0, 5.5, 7.0]),
    "Matern":   dict(u=[1.5, 2.0, 3.0, 4.0, 5.5], p=[1.0, 2.0, 3.0, 4.0, 6.0], t=[1.5, 2.5, 4.0, 5.5, 7.5])}
n_best = 10                     # rows of the printed tables
# =========================================================================

_HERE = os.path.dirname(os.path.abspath(__file__))


def search_settings():
    """Everything a run depends on besides the family and the shape parameters."""
    e = experiment
    return dict(nu=e.nu, ramp_time=e.ramp_time, T=e.T, kernel=kernel, rule=rule, M_max=M_max,
                n_space=e.n_space, n_time=e.n_time, eps_G=e.eps_G, pivot_tol=e.pivot_tol, gn_options=e.gn_options,
                validation=e.validation, n_test=e.n_test, n_test_t=e.n_test_t, monitor_every=e.monitor_every)


def _number(x):
    """JSON has no NaN or infinity."""
    return float(x) if x is not None and np.isfinite(x) else None


def run(task):
    """One parameter combination; returns its line of the output file."""
    family, eps, s = task
    entry = dict(family=family, eps=eps, settings=s)
    start = perf_counter()
    problem = cm.RegularizedCavity(s["nu"], s["ramp_time"], s["T"], experiment.reference_dir)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result = cm.solve(problem, s["rule"], s["kernel"], family, eps, s["n_space"], s["n_time"], s["M_max"],
                              eps_G=s["eps_G"], pivot_tol=s["pivot_tol"], gn_options=s["gn_options"],
                              n_test=s["n_test"], n_test_t=s["n_test_t"], monitor_every=s["monitor_every"])
        points = grids.random_space_time_cylinder(problem.lows, problem.highs, t_max=s["T"], **s["validation"])
        velocity_pressure = cm.driver.build_kernel(s["kernel"], family, *eps, s["nu"])
        validation = training_residuals(cm.greedy_problem(problem, velocity_pressure, points, column_memory=0),
                                        result.approximation)
    except (np.linalg.LinAlgError, FloatingPointError) as exc:      # as in src/shape_parameters.py
        return dict(entry, termination="error", message=f"{type(exc).__name__}: {exc}", admissible=False,
                    M=0, res=None, res_val=None, err_u=None, err_p=None, history=[], time=perf_counter() - start)
    last = result.records[-1]
    history = [[r["M"]] + [_number(r.get(key)) for key in ("err_u", "err_p", "res_all")]
               for r in result.records if r.get("err_u") is not None]
    res_val = _number(validation["res_all"])
    return dict(entry, termination=result.termination, message=result.message,
                admissible=result.termination not in BREAKDOWN and res_val is not None, M=int(result.M),
                res=_number(last["res_all"]), res_val=res_val, err_u=_number(last.get("err_u")),
                err_p=_number(last.get("err_p")), history=history, time=perf_counter() - start)


def load(path, settings):
    """Finished runs with the same settings, {(family, eps): entry}."""
    entries = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:            # empty, or cut off when the search was stopped
                    continue
                if entry["settings"] == settings:
                    entries[entry["family"], tuple(entry["eps"])] = entry
    return entries


def report(family, entries):
    """Table of the best runs by Res_V, and the comparison with the smallest Err_u."""
    def row(e):
        values = " ".join(f"{np.nan if e[key] is None else e[key]:10.3e}" for key in ("res_val", "err_u", "err_p"))
        return (f"  {e['eps'][0]:6g} {e['eps'][1]:6g} {e['eps'][2]:6g}  {values}  {e['M']:5d}  {e['time']:6.0f}"
                f"  {e['termination']}")

    admissible = sorted((e for e in entries if e["admissible"]), key=lambda e: e["res_val"])
    print(f"\n{family}: {len(entries)} runs, {len(entries) - len(admissible)} excluded")
    print("   eps_u  eps_p  eps_t       Res_V      Err_u      Err_p      M  time/s  termination")
    for e in admissible[:n_best]:
        print(row(e))
    with_error = [e for e in entries if e["err_u"] is not None]
    if with_error:
        print("  smallest Err_u, excluded runs included:")
        print(row(min(with_error, key=lambda e: e["err_u"])))
    if not admissible:
        print("  No admissible run: enlarge the shape parameters or reduce M_max.")
        return
    best = admissible[0]
    print(f"  -> chosen by Res_V: eps_u, eps_p, eps_t = {', '.join(f'{v:g}' for v in best['eps'])}")
    for name, value in zip("upt", best["eps"]):
        values = search_grid[family][name]
        if len(values) > 1 and value in (min(values), max(values)):
            print(f"     eps_{name} = {value:g} is at the end of its grid: extend the grid there.")


def main():
    settings = json.loads(json.dumps(search_settings()))
    problem = cm.RegularizedCavity(experiment.nu, experiment.ramp_time, experiment.T, experiment.reference_dir)
    if not problem.has_reference:
        raise FileNotFoundError(f"No reference {problem.reference}; write it with fem/cavity.py.")
    name = (f"parallel_{problem.prefix}{kernel}_{rule}_Re{1 / problem.nu:g}_T{experiment.T:g}"
            f"_n{experiment.n_space}x{experiment.n_time}_M{M_max}.jsonl")
    path = os.path.join(_HERE, "output", "shape_search", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    combinations = [(family, eps) for family, g in search_grid.items()
                    for eps in itertools.product(*([float(v) for v in g[f]] for f in "upt"))]
    done = load(path, settings)
    tasks = [(family, eps, settings) for family, eps in combinations if (family, eps) not in done]
    print(f"{len(combinations)} combinations, {len(combinations) - len(tasks)} already finished, "
          f"{workers} processes\n{path}", flush=True)
    if tasks:
        start = perf_counter()
        # spawn: no BLAS state is inherited; a new process per run returns its memory
        with (mp.get_context("spawn").Pool(min(workers, len(tasks)), maxtasksperchild=1) as pool,
              open(path, "a", encoding="utf-8") as fh):
            fh.write("\n")                              # ends a line cut off by an earlier stop
            for i, e in enumerate(pool.imap_unordered(run, tasks, chunksize=1), 1):
                fh.write(json.dumps(e) + "\n")
                fh.flush()
                done[e["family"], tuple(e["eps"])] = e
                error = "   -   " if e["err_u"] is None else f"{e['err_u']:.2e}"
                print(f"[{i}/{len(tasks)}, {(perf_counter() - start) / 60:.0f} min] {e['family']} {e['eps']}: "
                      f"{e['termination']}, M = {e['M']}, Err_u = {error}, {e['time']:.0f} s", flush=True)
    for family in search_grid:
        report(family, [done[c] for c in combinations if c[0] == family])


if __name__ == "__main__":
    main()
