r"""
Kernel choice and shape-parameter search of the numerical experiments (thesis Section
subsubsec:error_measures, Remark "Choice of kernels and shape parameters").

An experiment either fixes its kernel or lets it be chosen as in the thesis. Both are described
by one KernelSpec:

    KernelSpec(velocity="divfree", family="Matern", eps=dict(u=3.0, p=6.0, t=6.0))       # fixed
    KernelSpec(velocity="divfree", family="Matern",
               search=dict(u=[2, 3, 4], p=[4, 6, 8], t=[4, 6, 8]))                        # search

and ``resolve_kernel`` returns the kernel to use (running the search if the spec asks for it).

Kernel (eq. ns_product_kernel, eq. stokes_joint_kernel)
-------------------------------------------------------
K((t,x),(t',x')) = psi(t - t') diag(W(x - x'), phi_p(x - x')) with the velocity kernel
W = phi_u I_d ('diagonal', componentwise) or W = Phi_div[phi_u] ('divfree', d >= 2). The
factors and their shape parameters (r -> eps r) are

    'u'  phi_u, spatial velocity generator     eps_u
    'p'  phi_p, spatial pressure kernel        eps_p      (not for Burgers)
    't'  psi,   shared temporal factor (d = 1) eps_t      (not for stationary Stokes)

so the parameters are (eps_u, eps_p, eps_t) for Navier--Stokes, (eps_u, eps_p) for Stokes and
(eps_u, eps_t) for Burgers. Each factor is a Gaussian or a Matern generator (kernels.make_profile);
the Matern smoothness is fixed by the regularity the collocation functionals need (order (d+5)/2,
kernels.MaternProfile), so the shape parameter is the only free parameter of a factor.

Search (Section subsubsec:error_measures)
-----------------------------------------
For a prescribed expansion cap M_max, the greedy method (greedy.CyclicGreedy) is run for every
combination of the search grids, and the combination with the smallest final training residual

    Res(s_k) = max_A max_{(t,x) in Omega_{G,A}} R_A[s_k](t, x)        (error_measures.py)

is chosen. With a validation set (``make_validation``) the combination with the smallest
validation residual

    Res_V(s_k) = max_A max_{(t,x) in Omega_{V,A}} R_A[s_k](t, x)

is chosen instead: Omega_{V,A} are random points of the region of condition A off the candidate
grids (``validation_points``), and R_A is the same residual as in Res. Res alone can favour
narrow kernels that satisfy the equations at the candidates but not between them; Res_V detects
this (the validation of the Forschungsarbeit, PDEGreedyWave._val_score, which used the RMS of the
residuals instead of the maximum). Combinations for which the Cholesky factorization breaks down
before a prescribed termination criterion is met are excluded (termination 'cholesky_breakdown'; also
'recovery_failed', which CyclicGreedy treats like a breakdown, a non-finite Res, and a
LinAlgError / FloatingPointError raised outside the incremental update). The prescribed criteria are 'tolerance', 'exhausted', 'M_max',
'M_max_exceeded' (and 'max_steps' if a step limit is set). One kernel family is used for all
factors and the families are searched separately (Remark "Choice of kernels and shape
parameters"); the chosen parameters are then kept fixed in the convergence experiments.

Additions to the thesis
-----------------------
* ``family`` may also be a dict per factor (e.g. dict(u="Matern", p="Matern", t="Gaussian")) when
  the kernel is set by hand; the thesis experiments use one family for all factors.
* Ties in Res are broken by grid order (first combination in itertools.product order).
* Optional JSON cache of a search (``cache``): it is reused only if the stored settings (spec,
  dimension, viscosity, M_max, rule, eps_G, greedy options and the user's ``cache_key``, e.g. the
  candidate grid sizes) equal the current ones.
* Optional ``build_kernel`` (eps -> kernel) in place of KernelSpec.build, for kernels the spec
  cannot build (e.g. W = Phi_diff, Matern generators of another order). The spec then only gives
  the search grids (or the fixed parameters) and labels; its ``velocity`` and ``family`` are names
  in the printout and the cache settings and are not used to build the kernel.

Dimitrios Geladaris 12/2026
"""

import itertools
import json
import os
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

import kernels
from error_measures import box_boundary_points, training_residuals
from greedy import CyclicGreedy

FACTORS = ("u", "p", "t")
FACTOR_LABEL = {"u": "eps_u", "p": "eps_p", "t": "eps_t"}

# Terminations that count as breakdown of the Cholesky factorization (excluded from the search).
BREAKDOWN = ("cholesky_breakdown", "recovery_failed")


def kernel_factors(pressure, time):
    """Factors with a shape parameter: ('u', 'p', 't') minus 'p' (no pressure) and 't' (stationary)."""
    return tuple(f for f in FACTORS if f == "u" or (f == "p" and pressure) or (f == "t" and time))


def _fmt(v):
    return f"{v:g}" if isinstance(v, (int, float, np.floating, np.integer)) else str(v)


def format_eps(eps):
    """'eps_u = 3, eps_p = 6, eps_t = 6'."""
    return ", ".join(f"{FACTOR_LABEL[f]} = {_fmt(eps[f])}" for f in FACTORS if f in eps)


# =============================================================================
# 1. Kernel specification
# =============================================================================
@dataclass
class KernelSpec:
    """Kernel of an experiment: fixed (``eps``) or chosen by the search (``search``).

    velocity : 'diagonal' (W = phi_u I_d) or 'divfree' (W = Phi_div, d >= 2).
    family   : 'Gaussian' or 'Matern' for all factors, or a dict factor -> family.
    eps      : fixed shape parameters, dict factor -> value (keys 'u', 'p', 't' as needed).
    search   : search grids, dict factor -> list of values (used when eps is None).
    Exactly one of eps and search is given.
    """

    velocity: str = "divfree"
    family: object = "Gaussian"
    eps: dict = None
    search: dict = None

    def __post_init__(self):
        if (self.eps is None) == (self.search is None):
            raise ValueError("Give either fixed shape parameters (eps) or search grids (search).")
        for f in dict(self.eps or {}, **(self.search or {})):
            if f not in FACTORS:
                raise ValueError(f"Unknown kernel factor '{f}'. Factors: {', '.join(FACTORS)}.")
        if isinstance(self.family, dict):
            for f, fam in self.family.items():
                if f not in FACTORS:
                    raise ValueError(f"Unknown kernel factor '{f}' in family.")
                kernels.make_profile(fam, 1, 1.0)           # checks the name
        else:
            kernels.make_profile(self.family, 1, 1.0)

    @property
    def is_search(self):
        return self.eps is None

    def family_of(self, factor):
        if isinstance(self.family, dict):
            if factor not in self.family:
                raise ValueError(f"No family given for factor '{factor}'.")
            return self.family[factor]
        return self.family

    def family_label(self):
        if not isinstance(self.family, dict):
            return self.family
        fams = set(self.family.values())
        return fams.pop() if len(fams) == 1 else ", ".join(f"{f}: {v}" for f, v in self.family.items())

    def grids(self, factors):
        """Search grid per factor (all factors needed by the problem must be given)."""
        missing = [f for f in factors if f not in self.search]
        if missing:
            raise ValueError(f"Search grid missing for {', '.join(FACTOR_LABEL[f] for f in missing)}.")
        return {f: [float(v) for v in np.atleast_1d(self.search[f])] for f in factors}

    def build(self, dim, nu, pressure=True, time=True, eps=None):
        """kernels.VelocityPressureKernel with the given (default: the fixed) shape parameters."""
        eps = self.eps if eps is None else eps
        if eps is None:
            raise ValueError("This spec has no fixed shape parameters; run the search (resolve_kernel).")
        factors = kernel_factors(pressure, time)
        missing = [f for f in factors if f not in eps]
        if missing:
            raise ValueError(f"Shape parameter missing: {', '.join(FACTOR_LABEL[f] for f in missing)}.")
        velocity = kernels.make_velocity_kernel(
            self.velocity, kernels.make_profile(self.family_of("u"), dim, float(eps["u"])))
        pressure_kernel = None
        if pressure:
            pressure_kernel = kernels.RadialScalarKernel(
                kernels.make_profile(self.family_of("p"), dim, float(eps["p"])))
        time_kernel = kernels.make_profile(self.family_of("t"), 1, float(eps["t"])) if time else None
        return kernels.VelocityPressureKernel(velocity, pressure_kernel, time_kernel, nu=nu)

    def to_dict(self):
        return dict(velocity=self.velocity, family=self.family, eps=self.eps,
                    search=None if self.search is None else
                    {f: [float(v) for v in np.atleast_1d(g)] for f, g in self.search.items()})


# =============================================================================
# 2. Grid search over the shape parameters
# =============================================================================
@dataclass
class SearchEntry:
    """One parameter combination of the search."""

    eps: dict
    termination: str
    message: str = ""
    res_all: float = np.nan          # final Res(s_k)
    res: dict = field(default_factory=dict)   # final Res_A(s_k)
    res_val_all: float = np.nan      # final Res_V(s_k) (NaN without validation set)
    res_val: dict = None             # final Res_V,A(s_k)
    M: int = 0
    k: int = 0
    time: float = 0.0
    admissible: bool = False

    @property
    def validated(self):
        return self.res_val is not None

    @property
    def score(self):
        """Selection criterion: Res_V with a validation set, otherwise Res."""
        return self.res_val_all if self.validated else self.res_all

    def to_dict(self):
        num = lambda v: None if not np.isfinite(v) else float(v)
        return dict(eps=self.eps, termination=self.termination, message=self.message,
                    res_all=num(self.res_all), res=self.res, res_val_all=num(self.res_val_all),
                    res_val=self.res_val, M=self.M, k=self.k, time=self.time, admissible=self.admissible)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        for key in ("res_all", "res_val_all"):
            d[key] = np.nan if d.get(key) is None else float(d[key])
        return cls(**d)


@dataclass
class ShapeSearchResult:
    """Result of search_shape_parameters.

    entries  : all combinations in grid order (SearchEntry).
    best     : the admissible entry with the smallest final Res (Res_V with a validation set).
    settings : what the search depends on (used to validate a cache).
    """

    entries: list
    best: SearchEntry
    settings: dict
    time: float = 0.0

    @property
    def eps(self):
        return dict(self.best.eps)

    @property
    def n_excluded(self):
        return sum(not e.admissible for e in self.entries)

    @property
    def validated(self):
        return self.best.validated

    def summary(self):
        val = f", Res_V = {self.best.res_val_all:.3e}" if self.validated else ""
        return (f"best of {len(self.entries)} combinations ({self.n_excluded} excluded): "
                f"{format_eps(self.best.eps)}, Res = {self.best.res_all:.3e}{val}, M = {self.best.M}")

    def table(self):
        """Markdown table of all combinations (best marked with *; the criterion of an excluded
        combination is given in parentheses)."""
        factors = [f for f in FACTORS if f in self.best.eps]
        head = ([FACTOR_LABEL[f] for f in factors] + ["termination", "k", "M", "Res"]
                + (["Res_V"] if self.validated else []) + ["time [s]"])
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for e in self.entries:
            values = [e.res_all] + ([e.res_val_all] if self.validated else [])
            cells = [f"{v:.3e}" if np.isfinite(v) else "-" for v in values]
            if not e.admissible:
                cells[-1] = f"excluded ({cells[-1]})"
            elif e is self.best:
                cells[-1] += " *"
            row = ([_fmt(e.eps[f]) for f in factors] + [e.termination, str(e.k), str(e.M)] + cells
                   + [f"{e.time:.1f}"])
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        best = self.entries.index(self.best)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(dict(settings=self.settings, best=best, time=self.time,
                           entries=[e.to_dict() for e in self.entries]), fh, indent=1)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        entries = [SearchEntry.from_dict(e) for e in data["entries"]]
        return cls(entries=entries, best=entries[data["best"]], settings=data["settings"],
                   time=data.get("time", 0.0))


def _json_safe(x):
    """Settings in the form they have after a JSON round trip (for the cache comparison)."""
    return json.loads(json.dumps(x, default=str))


def search_settings(spec, dim, nu, pressure, time, M_max, rule, eps_G, greedy_options, cache_key,
                    validation_key=None):
    """Settings of a search; ``validation_key`` (None: no validation set) is only included when
    given, so caches of searches without validation set stay valid."""
    settings = dict(spec=spec.to_dict(), dim=dim, nu=nu, pressure=pressure, time=time,
                    M_max=M_max, rule=rule if isinstance(rule, str) else type(rule).__name__,
                    eps_G=eps_G, greedy_options=greedy_options or {}, cache_key=cache_key)
    if validation_key is not None:
        settings["validation"] = validation_key
    return _json_safe(settings)


def validation_points(lows, highs, n_interior, n_boundary, n_initial=0, t_min=0.0, t_max=None, seed=1):
    """Random validation points Omega_{V,A} on the box Omega = prod_i (lows_i, highs_i).

    Stationary (t_max None): returns (X_L, X_B) with n_interior uniform points of Omega and
    n_boundary points on its boundary (error_measures.box_boundary_points; for d = 1 each point is
    x_min or x_max with probability 1/2).
    Time-dependent: returns (X_Lt, X_B, X_B0) with rows (t, x): n_interior points uniform in
    (t_min, t_max] x Omega, n_boundary points with t uniform in (t_min, t_max] and x on the boundary
    of Omega, and n_initial points with t = t_min and x uniform in Omega.
    The points are drawn independently of the candidate grids and of the test set (seed).
    """
    lows, highs = np.atleast_1d(np.asarray(lows, float)), np.atleast_1d(np.asarray(highs, float))
    d = lows.size
    rng = np.random.default_rng(seed)

    def boundary(n):
        if d == 1:
            return np.where(rng.random(n) < 0.5, lows[0], highs[0]).reshape(n, 1)
        return box_boundary_points(lows, highs, n, rng)

    def interior(n):
        return rng.uniform(lows, highs, size=(int(n), d))

    if t_max is None:
        return interior(n_interior), boundary(int(n_boundary))

    def times(n):                                           # uniform in (t_min, t_max]
        return (t_max - rng.uniform(0.0, t_max - t_min, size=int(n))).reshape(-1, 1)

    X_Lt = np.hstack([times(n_interior), interior(n_interior)])
    X_B = np.hstack([times(n_boundary), boundary(int(n_boundary))])
    X_B0 = np.hstack([np.full((int(n_initial), 1), float(t_min)), interior(n_initial)])
    return X_Lt, X_B, X_B0


def search_shape_parameters(spec, make_problem, dim, nu, pressure=True, time=True, M_max=1000,
                            rule="fgreedy", eps_G=1e-6, greedy_options=None, verbose=True,
                            cache_key=None, build_kernel=None, make_validation=None,
                            validation_key=None):
    """Grid search of Section subsubsec:error_measures.

    spec          : KernelSpec with search grids.
    make_problem  : kernel -> greedy problem (stokes_greedy.StokesGreedyProblem,
                    navier_stokes_greedy.NavierStokesGreedyProblem) with the experiment's
                    candidate grids and data.
    dim, nu       : spatial dimension and viscosity of the kernel.
    pressure, time: whether the problem has a pressure (not Burgers) and is time-dependent.
    M_max, rule, eps_G : as for greedy.CyclicGreedy (rule 'fgreedy' or 'geometric').
    greedy_options: further CyclicGreedy options (pivot_tol, max_steps, ...). The residual
                    maxima are only needed at the end, so diagnostics_every defaults to never.
    build_kernel  : optional eps -> kernel (eps: dict factor -> value), used instead of
                    spec.build(dim, nu, pressure, time, eps=eps).
    make_validation : optional kernel -> greedy problem of the same class as make_problem whose
                    candidate grids are the validation sets Omega_{V,A} (validation_points). The
                    final s_k of every run is evaluated there (training_residuals), and the
                    combination with the smallest Res_V is chosen (module docstring).
    validation_key: JSON-serializable description of the validation sets (sizes, seed) for the
                    cache settings (default True when make_validation is given).
    Returns a ShapeSearchResult; raises RuntimeError if every combination is excluded.
    """
    factors = kernel_factors(pressure, time)
    grids = spec.grids(factors)
    options = dict(diagnostics_every=10 ** 12)
    options.update(greedy_options or {})
    combos = list(itertools.product(*(grids[f] for f in factors)))
    if verbose:
        print(f"Shape-parameter search ({spec.family_label()}, {spec.velocity}, {rule}, M_max = {M_max}): "
              f"{len(combos)} combinations of " + ", ".join(FACTOR_LABEL[f] for f in factors))
    start = perf_counter()
    entries = []
    for values in combos:
        eps = dict(zip(factors, values))
        t0 = perf_counter()
        try:
            kernel = (spec.build(dim, nu, pressure, time, eps=eps) if build_kernel is None
                      else build_kernel(eps))
            problem = make_problem(kernel)
            result = CyclicGreedy(problem, rule=rule, M_max=M_max, eps_G=eps_G, **options).run()
            val = (None if make_validation is None else
                   training_residuals(make_validation(kernel), result.approximation))
        except (np.linalg.LinAlgError, FloatingPointError) as exc:
            # Numerical failure outside the incremental update (which CyclicGreedy handles);
            # configuration errors (ValueError, ...) are raised.
            entry = SearchEntry(eps=eps, termination="error", message=f"{type(exc).__name__}: {exc}",
                                time=perf_counter() - t0)
        else:
            last = result.records[-1]
            res_all = float(last["res_all"])
            res_val_all = np.nan if val is None else float(val["res_all"])
            admissible = (result.termination not in BREAKDOWN and np.isfinite(res_all)
                          and (val is None or np.isfinite(res_val_all)))
            entry = SearchEntry(eps=eps, termination=result.termination, message=result.message,
                                res_all=res_all, res=dict(last["res"]), res_val_all=res_val_all,
                                res_val=None if val is None else dict(val["res"]), M=result.M,
                                k=result.k, time=perf_counter() - t0, admissible=bool(admissible))
        entries.append(entry)
        if verbose:
            state = f"Res = {entry.res_all:.3e}"
            if entry.validated:
                state += f"  Res_V = {entry.res_val_all:.3e}"
            if not entry.admissible:
                state += "  excluded"
            print(f"  {format_eps(eps):40s} {entry.termination:>18s}  M = {entry.M:5d}  {state}"
                  f"  ({entry.time:.1f} s)")
    admissible = [e for e in entries if e.admissible]
    if not admissible:
        raise RuntimeError("Every parameter combination broke down before a termination criterion "
                           "was met; enlarge the shape parameters or reduce M_max.")
    best = min(admissible, key=lambda e: e.score)            # first minimizer in grid order
    if make_validation is not None and validation_key is None:
        validation_key = True
    out = ShapeSearchResult(entries=entries, best=best, time=perf_counter() - start,
                            settings=search_settings(spec, dim, nu, pressure, time, M_max, rule,
                                                     eps_G, greedy_options, cache_key, validation_key))
    if verbose:
        print("  -> " + out.summary())
    return out


# =============================================================================
# 3. Resolve the kernel of an experiment
# =============================================================================
@dataclass
class KernelChoice:
    """Kernel used by an experiment: the spec, its shape parameters and (if searched) the search."""

    kernel: kernels.VelocityPressureKernel
    eps: dict
    spec: KernelSpec
    search: ShapeSearchResult = None

    def describe(self):
        how = "set by hand" if self.search is None else self.search.summary()
        return f"{self.spec.family_label()}, {self.spec.velocity}: {format_eps(self.eps)} ({how})"


def resolve_kernel(spec, dim, nu, pressure=True, time=True, make_problem=None, M_max=None,
                   rule="fgreedy", eps_G=1e-6, greedy_options=None, cache=None, cache_key=None,
                   verbose=True, build_kernel=None, make_validation=None, validation_key=None):
    """Kernel of an experiment from a KernelSpec.

    Fixed spec: the kernel with the given shape parameters (the other arguments are unused).
    Search spec: search_shape_parameters with make_problem, M_max, rule, eps_G, greedy_options;
    the selected parameters are returned for the convergence experiments. With ``cache`` (path
    of a JSON file) a stored search with the same settings is reused and a new one is saved;
    ``cache_key`` (any JSON-serializable value, e.g. the candidate grid sizes) is part of those
    settings, since the candidate grids and data inside make_problem cannot be compared.
    ``build_kernel`` (eps -> kernel) replaces spec.build for the search and the returned kernel
    (see search_shape_parameters). ``make_validation`` and ``validation_key``: selection by the
    validation residual Res_V (see search_shape_parameters).
    Returns a KernelChoice.
    """
    def build(eps):
        return spec.build(dim, nu, pressure, time, eps=eps) if build_kernel is None else build_kernel(eps)

    if not spec.is_search:
        eps = {f: float(spec.eps[f]) for f in kernel_factors(pressure, time)}
        return KernelChoice(build(eps), eps, spec)
    if make_problem is None or M_max is None:
        raise ValueError("The shape-parameter search needs make_problem and M_max.")
    if make_validation is not None and validation_key is None:
        validation_key = True
    settings = search_settings(spec, dim, nu, pressure, time, M_max, rule, eps_G, greedy_options,
                               cache_key, validation_key)
    search = None
    if cache is not None and os.path.exists(cache):
        stored = ShapeSearchResult.load(cache)
        if stored.settings == settings:
            search = stored
            if verbose:
                print(f"Shape-parameter search loaded from {cache}: {search.summary()}")
        elif verbose:
            print(f"Cached search {cache} has other settings; searching again.")
    if search is None:
        search = search_shape_parameters(spec, make_problem, dim, nu, pressure, time, M_max, rule,
                                         eps_G, greedy_options, verbose, cache_key, build_kernel,
                                         make_validation, validation_key)
        if cache is not None:
            search.save(cache)
    eps = search.eps
    return KernelChoice(build(eps), eps, spec, search)
