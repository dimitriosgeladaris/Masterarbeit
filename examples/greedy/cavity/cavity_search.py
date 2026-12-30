"""
Parallel search of the shape parameters (eps_u, eps_p, eps_t) for the greedy cavity experiment.

Every combination of the grids below is one run of cavity_model.solve in its own single-threaded process.
The problem, candidate grids, tolerances, validation points and test mesh are those of cavity_greedy.py.
Stored for every run:
    res_val         final validation residual Res_V (random points off the candidate grids),
    res_val_rms     root mean square of the momentum residual at the validation points,
    res_val_inner   maximum of the momentum residual at the validation points with wall distance > h (the
                    momentum candidates start at the distance h = 1/(n_space-1), and Res_V is usually attained
                    in the strip between them and the wall),
    res_val_weighted  root mean square of wall distance times momentum residual at the validation points
                    (from the 3rd run on; the velocity is prescribed at the wall, so a residual close to it
                    has little effect),
    err_u, err_p    final errors against the finite element reference,
    history         M, err_u, err_p and Res every monitor_every steps (so smaller M can be read off),
    termination     breakdowns are stored too, but marked as not admissible.
The parameters are chosen by the smallest res_val_weighted, breakdowns excluded (Res_V, the criterion of the other
experiments, is dominated by the strip along the wall without momentum candidates). The reference is not used for
the choice; the runs with the smallest Res_V, res_val_rms, res_val_inner and Err_u are printed for comparison.

Run with:  python cavity_search.py            (nohup python -u cavity_search.py > search.log 2>&1 &)
Output:    output/shape_search/parallel_<name>.jsonl, one line per finished run. A restarted search skips the
           finished runs; if all are finished, only the tables are printed. If a process dies (e.g. out of
           memory), no new runs are started, the running ones are finished and stored, and the search stops
           with an error.

Several jobs:  python cavity_search.py K N    (K = 0, ..., N-1) does only every N-th combination, starting with
           the K-th, and writes its own file parallel_<name>_part<K>of<N>.jsonl (see cavity_search.sub).
           python cavity_search.py report     prints the tables of all finished runs of all files, runs nothing.
"""

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"             # before the first import of numpy; inherited by the processes

import contextlib
import glob
import io
import itertools
import json
import multiprocessing as mp
import sys
from multiprocessing.connection import wait
from time import perf_counter

import _paths  # noqa: F401
import cavity_greedy as experiment
import cavity_model as cm
import grids
import numpy as np
from shape_parameters import BREAKDOWN

# ============================== settings =================================
workers = 2                     # parallel processes (= request_cpus in cavity_search.sub; about 1 GB each at M = 4000)

kernel = "DIV"                  # velocity kernel: "DIAG" or "DIV"
rule = "fgreedy"                # selection rule: "fgreedy" or "geometric"
M_max = 4500                    # maximal number of scalar functionals (DIV: 18 per 4 points, 1000 points)
# 3rd run: around the best triples of the first two grids by res_val_inner, same M_max; finished runs are reused.
# 1st run (coarse): Gaussian u=[4.5, 5.5, 6.5, 8.0], p=[2.5, 5.0, 9.0], t=[2.0, 3.5, 6.0];
#                   Matern   u=[1.5, 2.2, 3.2, 4.8], p=[1.0, 2.5, 5.0], t=[1.5, 3.0, 6.0].
# 2nd run (around the best Res_V): Gaussian u=[3.5, 4.0, 4.5, 5.0], p=[1.5, 2.5, 3.5], t=[4.5, 6.0, 8.0];
#                   Matern   u=[1.8, 2.2, 2.7, 3.2], p=[0.5, 1.0, 1.5], t=[1.0, 1.5, 2.0].
search_grid = {
    "Gaussian": dict(u=[5.0, 5.5, 6.0, 6.5, 7.0, 7.5], p=[2.0, 2.5, 3.25, 4.0, 5.0, 6.0],
                     t=[2.5, 3.0, 3.5, 4.25, 5.0, 6.0, 7.5]),
    "Matern":   dict(u=[2.7, 3.2, 4.0, 4.8, 6.0], p=[2.5, 3.5, 5.0, 6.5, 8.0], t=[3.0, 4.5, 6.0, 8.0, 10.0])}
monitor_every = 100             # errors and Res every ... steps (own value: it only affects the stored history)
n_best = 10                     # rows of the printed tables
# =========================================================================

_HERE = os.path.dirname(os.path.abspath(__file__))


def search_settings():
    """Everything a run depends on besides the family and the shape parameters."""
    e = experiment
    return dict(nu=e.nu, ramp_time=e.ramp_time, T=e.T, kernel=kernel, rule=rule, M_max=M_max,
                n_space=e.n_space, n_time=e.n_time, eps_G=e.eps_G, pivot_tol=e.pivot_tol, gn_options=e.gn_options,
                validation=e.validation, n_test=e.n_test, n_test_t=e.n_test_t, monitor_every=monitor_every)


def _number(x):
    """JSON has no NaN or infinity."""
    return float(x) if x is not None and np.isfinite(x) else None


def validation_residuals(validation, approx, problem, h):
    """Res_V as in error_measures.training_residuals, and the momentum residuals of the docstring."""
    residuals = {c: validation.residuals(approx, c) for c in dict.fromkeys(validation.cycle)}
    momentum, x = residuals["Lt"], validation.candidates["Lt"][:, 1:]
    wall_distance = np.minimum(x - problem.lows, problem.highs - x).min(axis=1)
    return dict(res_val=_number(max(float(np.max(r)) for r in residuals.values())),
                res_val_rms=_number(np.sqrt(np.mean(momentum ** 2))),
                res_val_inner=_number(np.max(momentum[wall_distance > h])),
                res_val_weighted=_number(np.sqrt(np.mean((wall_distance * momentum) ** 2))))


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
        validation = validation_residuals(cm.greedy_problem(problem, velocity_pressure, points, column_memory=0),
                                          result.approximation, problem, 1.0 / (s["n_space"] - 1))
    except (np.linalg.LinAlgError, FloatingPointError) as exc:      # as in src/shape_parameters.py
        return dict(entry, termination="error", message=f"{type(exc).__name__}: {exc}", admissible=False,
                    M=0, res=None, res_val=None, res_val_rms=None, res_val_inner=None, res_val_weighted=None,
                    err_u=None, err_p=None, history=[], time=perf_counter() - start)
    last = result.records[-1]
    history = [[r["M"]] + [_number(r.get(key)) for key in ("err_u", "err_p", "res_all")]
               for r in result.records if r.get("err_u") is not None]
    res_val = validation["res_val"]
    return dict(entry, termination=result.termination, message=result.message,
                admissible=result.termination not in BREAKDOWN and res_val is not None, M=int(result.M),
                res=_number(last["res_all"]), **validation, err_u=_number(last.get("err_u")),
                err_p=_number(last.get("err_p")), history=history, time=perf_counter() - start)


def _process(task, sender):
    """Main function of a process: one run, its result is sent to the search."""
    with sender:
        sender.send(run(task))


def run_all(tasks):
    """Results of the tasks in the order they finish, at most ``workers`` processes at a time. Every run has
    its own process, which returns its memory; spawn: no BLAS state is inherited. A process that ends without
    a result (killed, or an exception not handled in ``run``) stops the search as described above."""
    context = mp.get_context("spawn")
    waiting, running, failed = list(reversed(tasks)), {}, []
    while running or (waiting and not failed):
        while waiting and not failed and len(running) < workers:
            task = waiting.pop()
            receiver, sender = context.Pipe(duplex=False)
            process = context.Process(target=_process, args=(task, sender), daemon=True)
            process.start()
            sender.close()
            running[receiver] = process, task
        ready = wait([*running, *(process.sentinel for process, _ in running.values())])
        for receiver, (process, task) in list(running.items()):
            if receiver not in ready and process.sentinel not in ready:
                continue
            try:
                entry = receiver.recv() if receiver.poll() else None
            except (EOFError, OSError):                 # ended without a result
                entry = None
            process.join()
            receiver.close()
            del running[receiver]
            if entry is None:
                failed.append(f"{task[0]} {task[1]} (exit code {process.exitcode})")
                print(f"Process died: {failed[-1]}. No new runs, waiting for {len(running)} running.", flush=True)
            else:
                yield entry
    if failed:
        raise RuntimeError(f"No result from {', '.join(failed)}; {len(waiting)} runs not started. Exit code -9: "
                           "killed, probably out of memory (reduce workers). Start again to continue.")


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
    """Tables of the best runs by res_val_weighted (the choice) and by Res_V, and the best runs by the others."""
    columns = ("res_val", "res_val_rms", "res_val_inner", "res_val_weighted", "err_u", "err_p")

    def row(e):
        values = " ".join(f"{np.nan if e.get(key) is None else e[key]:10.3e}" for key in columns)
        return (f"  {e['eps'][0]:6g} {e['eps'][1]:6g} {e['eps'][2]:6g}  {values}  {e['M']:5d}  {e['time']:6.0f}"
                f"  {e['termination']}")

    admissible = [e for e in entries if e["admissible"]]
    print(f"\n{family}: {len(entries)} runs, {len(entries) - len(admissible)} excluded")
    header = "   eps_u  eps_p  eps_t       Res_V        RMS      inner   weighted      Err_u      Err_p      M  time/s  termination"
    best = None
    without = sum(e.get("res_val_weighted") is None for e in admissible)
    if without:
        print(f"  {without} admissible runs do not store the weighted residual: not considered for the choice")
    for key, name in (("res_val_weighted", "weighted"), ("res_val", "Res_V")):
        ranked = sorted((e for e in admissible if e.get(key) is not None), key=lambda e: e[key])
        if ranked:
            print(f"  smallest {name}:\n{header}")
            for e in ranked[:n_best]:
                print(row(e))
            if key == "res_val_weighted":
                best = ranked[0]
    for key, name in (("res_val_rms", "RMS"), ("res_val_inner", "inner")):
        with_value = [e for e in admissible if e.get(key) is not None]
        if with_value:
            print(f"  smallest {name}:")
            print(row(min(with_value, key=lambda e: e[key])))
    with_error = [e for e in entries if e["err_u"] is not None]
    if with_error:
        print("  smallest Err_u, excluded runs included:")
        print(row(min(with_error, key=lambda e: e["err_u"])))
    if not admissible:
        print("  No admissible run: enlarge the shape parameters or reduce M_max.")
        return
    if best is None:
        return
    print(f"  -> chosen by the weighted residual: eps_u, eps_p, eps_t = {', '.join(f'{v:g}' for v in best['eps'])}")
    for name, value in zip("upt", best["eps"]):
        values = search_grid[family][name]
        if len(values) > 1 and value in (min(values), max(values)):
            print(f"     eps_{name} = {value:g} is at the end of its grid: extend the grid there.")


def load_all(stem, settings):
    """Finished runs of the whole search and of all its parts."""
    entries = {}
    for path in sorted(glob.glob(glob.escape(stem) + "*.jsonl")):
        entries.update(load(path, settings))
    return entries


def main():
    report_only = sys.argv[1:] == ["report"]
    part, n_parts = (0, 1) if report_only or len(sys.argv) == 1 else map(int, sys.argv[1:])
    if not 0 <= part < n_parts:
        raise ValueError(f"part {part} of {n_parts}: need 0 <= K < N")
    settings = json.loads(json.dumps(search_settings()))
    problem = cm.RegularizedCavity(experiment.nu, experiment.ramp_time, experiment.T, experiment.reference_dir)
    if not problem.has_reference:
        raise FileNotFoundError(f"No reference {problem.reference}; write it with fem/cavity.py.")
    name = (f"parallel_{problem.prefix}{kernel}_{rule}_Re{1 / problem.nu:g}_T{experiment.T:g}"
            f"_n{experiment.n_space}x{experiment.n_time}_M{M_max}")
    stem = os.path.join(_HERE, "output", "shape_search", name)
    path = stem + (f"_part{part}of{n_parts}" if n_parts > 1 else "") + ".jsonl"
    os.makedirs(os.path.dirname(path), exist_ok=True)

    combinations = [(family, eps) for family, g in search_grid.items()
                    for eps in itertools.product(*([float(v) for v in g[f]] for f in "upt"))]
    done = load_all(stem, settings)
    own = combinations[part::n_parts]
    tasks = [(family, eps, settings) for family, eps in own if (family, eps) not in done]
    print(f"part {part} of {n_parts}: {len(own)} of {len(combinations)} combinations, "
          f"{len(own) - len(tasks)} already finished, {workers} processes\n{path}", flush=True)
    if tasks and not report_only:
        start = perf_counter()
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("\n")                              # ends a line cut off by an earlier stop
            for i, e in enumerate(run_all(tasks), 1):
                fh.write(json.dumps(e) + "\n")
                fh.flush()
                done[e["family"], tuple(e["eps"])] = e
                error = "   -   " if e["err_u"] is None else f"{e['err_u']:.2e}"
                print(f"[{i}/{len(tasks)}, {(perf_counter() - start) / 60:.0f} min] {e['family']} {e['eps']}: "
                      f"{e['termination']}, M = {e['M']}, Err_u = {error}, {e['time']:.0f} s", flush=True)
    done = load_all(stem, settings)
    missing = sum(c not in done for c in combinations)
    if missing:
        print(f"\n{missing} of {len(combinations)} combinations are not finished yet.")
        if not report_only:
            return
    for family in search_grid:
        report(family, [done[c] for c in combinations if c[0] == family and c in done])


if __name__ == "__main__":
    main()
