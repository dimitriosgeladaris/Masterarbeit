r"""
Experiment: Wendland's differential divergence-free kernel vs. the projected kernel,
both built from the radial generators of the thesis.

Problem (Wendland, SINUM 47(4), 2009, Section 5; identical to stokes_2d.py):
    -nu Delta u + grad p = 0,  div u = 0  in (0,1)^2,  u = exact velocity on the boundary,  nu = 1,
    u = (20 x y^3, 5 x^4 - 5 y^4),  p = 60 x^2 y - 20 y^3 + const.

Symmetric collocation s_M = (s_u, s_p) with momentum functionals at the interior grid
points and velocity values at the boundary grid points (grid width h), for the
velocity kernels
    "divfree_diff" : Phi_diff[varphi] = (-Delta I + grad grad^T) varphi     (Wendland 2009)
    "divfree"      : Phi_div[varphi], the projected kernel of the thesis
    "diagonal"     : varphi I_2 with incompressibility collocated at the interior points
and a scalar pressure kernel varphi_p of the same family. Generators:
    gaussian : phi(r) = exp(-(ep r)^2) for varphi_u (all three kernels) and varphi_p.
    matern   : Phi_div, varphi I_2 and varphi_p: the Matern function of minimal order
               tau = (d+5)/2 = 7/2 (thesis), phi(r) = exp(-ep r) ((ep r)^2 + 3 ep r + 3) / 15  (C^4);
               Phi_diff: the Matern function of order tau + 1 = (d+7)/2 = 9/2,
               phi(r) = exp(-ep r) ((ep r)^3 + 6 (ep r)^2 + 15 ep r + 15) / 105  (C^6).
Phi_diff[varphi] = Phi_div[-Delta varphi] is one Sobolev order rougher than Phi_div[varphi]
and its momentum x momentum block nu^2 Delta^2 Phi_diff needs six derivatives of varphi.
With the order 9/2 for Phi_diff both divergence-free kernels have velocity native spaces of
Sobolev order 7/2 (Wendland's Corollary 3.5, thesis Corollary "Divergence-free Sobolev native
space"), so the predicted rates agree and the comparison isolates the construction.

Errors on an N_eval x N_eval grid of [0,1]^2:
    ||e_u||_inf, ||e_u||_2, ||e_p||_inf, ||e_p||_2,
with e_u = u - s_u (pointwise Euclidean norm) and e_p = p - s_p - mean(p - s_p), the mean
taken over the grid: the pressure is only determined up to a constant, and removing the
mean gives the L2(Omega)/R norm. ||.||_2 is the RMS over the grid (approximates the
L2(Omega) norm, |Omega| = 1).
Also reported: number of functionals M, Cholesky condition estimate of the diagonally
scaled Gram matrix, fit time, max |div s_u|. Cholesky failures (numerically singular
Gram matrix in double precision) are reported as such. The velocity errors of Wendland's
published Table 5.1 (his C^8 Wendland generator, quad-double precision) are listed for
reference only.

Outputs in examples/collocation/figures/:
    stokes_kernel_comparison_convergence.png  errors and condition vs. h, both generators
    stokes_kernel_comparison_kernels.png      the kernels: profiles, tails, Fourier weights
    stokes_kernel_comparison_error_maps.png   |e_u| and |e_p| maps for one study and h
    stokes_kernel_comparison.md               all tables (errors, orders, Wendland's e_u values)

Everything kernel-specific lives in src/differential_kernel.py.

Run with:  python stokes_kernel_comparison.py      (~2 min with 4 workers)
"""

import _paths  # noqa: F401  (examples/common and src on sys.path)

import os
from concurrent.futures import ProcessPoolExecutor
from time import time

import matplotlib.pyplot as plt
import numpy as np

import flow_model  # noqa: F401
import flow_plots
import differential_kernel as DK
import kernels
from flow_model import grids, StokesCollocation

# ============================== settings =================================
# Each study: generator of varphi_u and varphi_p, their shape parameters and the grid
# levels n (h = 1/n).
studies = {
    "gaussian": dict(title=r"Gaussian $\varphi$, $\varepsilon_u = \varepsilon_p = 3$",
                     generator="Gaussian", ep=3.0, ep_pressure=3.0, levels=[4, 6, 8, 10, 12]),
    "matern": dict(title=r"Matérn $\varphi$, $\tau = 7/2$ ($\Phi_{\mathrm{diff}}$: $9/2$), "
                         r"$\varepsilon_u = 0.5$, $\varepsilon_p = 2$",
                   generator="Matern", ep=0.5, ep_pressure=2.0, levels=[4, 8, 16, 32]),
}

kernel_variants = ["divfree_diff", "divfree", "diagonal"]

N_eval = 101                 # evaluation grid (Wendland: 300 x 300)
map_study, map_level = "matern", 16   # error maps
N_map = 81
n_workers = 4                # parallel runs (1 = sequential)
save_figures = True
# =========================================================================

nu = 1.0

KERNEL_LABEL = {
    "divfree_diff": r"$\Phi_{\mathrm{diff}}[\varphi]$ (Wendland 2009)",
    "divfree": r"$\Phi_{\mathrm{div}}[\varphi]$ (projected)",
    "diagonal": r"$\varphi\, I_2$ (diagonal)",
}
KERNEL_TEXT = {"divfree_diff": "Phi_diff[phi] (Wendland 2009)", "divfree": "Phi_div[phi] (projected)",
               "diagonal": "phi I (diagonal)"}
# Categorical slots 1-3 in fixed order, plus a distinct marker per kernel.
KERNEL_COLOR = {"divfree_diff": "#257de0", "divfree": "#f47230", "diagonal": "#f2a600"}
KERNEL_MARKER = {"divfree_diff": "o", "divfree": "s", "diagonal": "^"}
GENERATOR_STYLE = {"Gaussian": "-", "Matern": "--"}

ERROR_KEYS = ["u_inf", "u_l2", "p_inf", "p_l2"]
ERROR_TEXT = {"u_inf": "||e_u||_inf", "u_l2": "||e_u||_2", "p_inf": "||e_p||_inf", "p_l2": "||e_p||_2"}

# Wendland (2009), Table 5.1: ||e_u||_inf and ||e_u||_2 for Phi_diff with his C^8 Wendland
# generator (support radius 10). He reports no pressure values. Literature values only.
WENDLAND_TABLE = {
    4: (1.9335e-01, 8.4643e-02),
    8: (6.8463e-03, 1.4669e-03),
    16: (3.3125e-04, 6.0479e-05),
    32: (1.8936e-05, 3.2883e-06),
    64: (1.1634e-06, 2.0282e-07),
}
WENDLAND_KEYS = ["u_inf", "u_l2"]


# ------------------------------------------------------------------ problem
def u_exact(X):
    x, y = X[:, 0], X[:, 1]
    return np.column_stack([20 * x * y ** 3, 5 * x ** 4 - 5 * y ** 4])


def p_exact(X):
    x, y = X[:, 0], X[:, 1]
    return 60 * x ** 2 * y - 20 * y ** 3


def pressure_error(p_s, X):
    """|p - s_p - mean(p - s_p)| at X: the pressure error modulo constants."""
    e = np.ravel(p_exact(X) - p_s)
    return np.abs(e - e.mean())


def f_func(X):
    return np.zeros((len(X), 2))


def collocation_points(n):
    """Interior points X_L and boundary points X_B of the grid with width h = 1/n."""
    return grids.box_interior_grid([0, 0], [1, 1], n + 1), grids.box_boundary_grid([0, 0], [1, 1], n + 1)


def build(study, variant):
    return DK.build_kernel(variant, 2, study["ep"], nu, generator=study["generator"],
                           ep_pressure=study.get("ep_pressure"))


def applicable(study, variant):
    """None if the kernel can be collocated, else the reason (generator not smooth enough)."""
    velocity = build(study, variant).velocity
    order = velocity.ORDER["lap2W"]
    if order > velocity.profile.smoothness:
        return (f"not applicable: the momentum x momentum block needs {order} derivatives of phi, "
                f"the generator is only C^{velocity.profile.smoothness}")
    return None


def fit(study, variant, n):
    X_L, X_B = collocation_points(n)
    kernel = build(study, variant)
    X_D = X_L if variant == "diagonal" else None
    return StokesCollocation(kernel, f_func, u_exact, X_L, X_B, divergence_points=X_D).fit()


# --------------------------------------------------------------------- runs
def evaluate(model, n_eval):
    X = grids.box_closure_grid([0, 0], [1, 1], n_eval)
    chunk = lambda fun: flow_model.evaluate_in_chunks(fun, X, chunk=1500)
    e_u = np.linalg.norm(chunk(model.velocity) - u_exact(X), axis=1)
    e_p = pressure_error(chunk(model.pressure), X)
    div = chunk(model.divergence)
    rms = lambda e: float(np.sqrt(np.mean(e ** 2)))
    return dict(u_inf=e_u.max(), u_l2=rms(e_u), p_inf=e_p.max(), p_l2=rms(e_p),
                div_max=float(np.abs(div).max()))


def run_variant(study, variant, n_eval):
    """All grid levels of one (study, kernel variant); stops after the first Cholesky failure."""
    reason = applicable(study, variant)
    if reason is not None:
        return [dict(n=n, h=1.0 / n, status="n/a", reason=reason) for n in study["levels"]]
    rows = []
    failed = False
    for n in study["levels"]:
        row = dict(n=n, h=1.0 / n, status="ok")
        if failed:
            row["status"] = "skipped"
            rows.append(row)
            continue
        start = time()
        try:
            model = fit(study, variant, n)
        except np.linalg.LinAlgError:
            row["status"] = "singular"
            failed = True
            rows.append(row)
            continue
        row.update(M=len(model.b), cond=model.solver.cond_estimate, t_fit=time() - start)
        row.update(evaluate(model, n_eval))
        row["t_total"] = time() - start
        rows.append(row)
    return rows


def _job(args):
    name, study, variant, n_eval = args
    return name, variant, run_variant(study, variant, n_eval)


def run_all():
    jobs = [(name, study, v, N_eval) for name, study in studies.items() for v in kernel_variants]
    results = {name: {} for name in studies}
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            outputs = list(pool.map(_job, jobs))
    else:
        outputs = [_job(j) for j in jobs]
    for name, variant, rows in outputs:
        results[name][variant] = rows
    return results


# ------------------------------------------------------------------ tables
def orders(rows, key):
    """Observed orders log(e_{k-1}/e_k) / log(h_{k-1}/h_k) between consecutive successful levels."""
    out = [None]
    for prev, cur in zip(rows[:-1], rows[1:]):
        if prev["status"] == cur["status"] == "ok" and prev[key] > 0 and cur[key] > 0:
            out.append(np.log(prev[key] / cur[key]) / np.log(prev["h"] / cur["h"]))
        else:
            out.append(None)
    return out


STATUS_TEXT = {"singular": "Cholesky failed (numerically singular)", "skipped": "skipped"}


def tables(results):
    """Markdown tables for all studies (also printed)."""
    lines = []
    for name, study in studies.items():
        ep_p = study.get("ep_pressure") or study["ep"]
        lines.append(f"## {name}: generator {study['generator']}, ep_u = {study['ep']:g}, ep_p = {ep_p:g}")
        lines.append("")
        for variant, rows in results[name].items():
            lines.append(f"**{KERNEL_TEXT[variant]}**")
            lines.append("")
            if all(r["status"] == "n/a" for r in rows):
                lines.append(rows[0]["reason"] + " (Phi_diff[phi] = Phi_div[-Delta phi] has Sobolev order "
                             "tau - 1 < d/2 + 2; its diagonal Gram entries nu^2 Delta^3 phi(0) are unbounded).")
                lines.append("")
                continue
            lines.append("| h | M | cond | " + " | ".join(ERROR_TEXT[k] for k in ERROR_KEYS)
                         + " | max abs div s_u | time [s] |")
            lines.append("|" + "---|" * (len(ERROR_KEYS) + 5))
            rates = {k: orders(rows, k) for k in ERROR_KEYS}
            for i, r in enumerate(rows):
                if r["status"] != "ok":
                    lines.append(f"| 1/{r['n']} | " + " | ".join(
                        [STATUS_TEXT[r["status"]]] + [""] * (len(ERROR_KEYS) + 3)) + " |")
                    continue
                cells = [f"{r[k]:.3e}" + (f" ({rates[k][i]:.2f})" if rates[k][i] is not None else "")
                         for k in ERROR_KEYS]
                lines.append(f"| 1/{r['n']} | {r['M']} | {r['cond']:.1e} | " + " | ".join(cells)
                             + f" | {r['div_max']:.1e} | {r['t_total']:.1f} |")
            lines.append("")
    lines.append("## Reference: Wendland (2009), Table 5.1")
    lines.append("")
    lines.append("Phi_diff with Wendland's C^8 compactly supported generator (support radius 10), "
                 "quad-double precision; literature values for the same problem, not computed here "
                 "(velocity only, he reports no pressure values). Observed orders in brackets.")
    lines.append("")
    lines.append("| h | " + " | ".join(ERROR_TEXT[k] for k in WENDLAND_KEYS) + " |")
    lines.append("|" + "---|" * (len(WENDLAND_KEYS) + 1))
    ns = sorted(WENDLAND_TABLE)
    for i, n in enumerate(ns):
        cells = []
        for j in range(len(WENDLAND_KEYS)):
            v = WENDLAND_TABLE[n][j]
            o = (np.log(WENDLAND_TABLE[ns[i - 1]][j] / v) / np.log(2)) if i else None
            cells.append(f"{v:.4e}" + (f" ({o:.2f})" if o is not None else ""))
        lines.append(f"| 1/{n} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------- plots
def plot_convergence(results):
    cols = [("u_inf", r"$\|e_u\|_{L^\infty}$"), ("u_l2", r"$\|e_u\|_{L^2}$"),
            ("p_inf", r"$\|e_p\|_{L^\infty}$ (mean removed)"), ("p_l2", r"$\|e_p\|_{L^2}$ (mean removed)"),
            ("cond", "condition estimate (scaled Gram)")]
    fig, axes = plt.subplots(len(studies), len(cols), figsize=(3.9 * len(cols), 3.6 * len(studies)),
                             squeeze=False)
    singular_line = 1.0 / np.finfo(float).eps
    for i, (name, study) in enumerate(studies.items()):
        for j, (key, title) in enumerate(cols):
            ax = axes[i, j]
            for variant, rows in results[name].items():
                ok = [r for r in rows if r["status"] == "ok"]
                if not ok:
                    continue
                style = dict(color=KERNEL_COLOR[variant], marker=KERNEL_MARKER[variant], ms=6, lw=2)
                ax.loglog([r["h"] for r in ok], [r[key] for r in ok], label=KERNEL_LABEL[variant], **style)
                bad = [r["h"] for r in rows if r["status"] == "singular"]
                if key == "cond" and bad:
                    ax.loglog(bad, [singular_line] * len(bad), ls="none", marker="x", ms=8, mew=2,
                              color=KERNEL_COLOR[variant])
            if key == "cond":
                ax.axhline(singular_line, color="#999999", lw=1, ls=":")
                ax.text(0.02, singular_line, r"$1/\epsilon_{\mathrm{mach}}$ (x: Cholesky failed)",
                        transform=ax.get_yaxis_transform(), va="top", ha="left", fontsize=8, color="#555555")
            ax.set_xlabel("h")
            ax.set_title(title, fontsize=10)
            ax.grid(True, which="major", color="#e5e5e5", lw=0.6)
            ax.set_xticks([1.0 / n for n in study["levels"]])
            ax.set_xticklabels([f"1/{n}" for n in study["levels"]])
            ax.xaxis.set_minor_locator(plt.NullLocator())
            ax.invert_xaxis()
        missing = [KERNEL_LABEL[v] for v, rows in results[name].items() if all(r["status"] == "n/a" for r in rows)]
        label = study["title"] + ("\n(not applicable: " + ", ".join(missing) + ")" if missing else "")
        axes[i, 0].set_ylabel(label, fontsize=9)
    handles = {}
    for ax in axes.ravel():
        for h_, l_ in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l_, h_)
    fig.legend(list(handles.values()), list(handles.keys()), loc="lower center",
               ncol=min(5, len(handles)), fontsize=9, frameon=False)
    fig.suptitle(r"Stokes problem of Wendland (2009): velocity kernels compared ($\nu = 1$, $\Omega = (0,1)^2$)")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    return fig


def fourier_weight(profile, omega):
    """hat(varphi)(omega) for ep = 1, d = 2 (thesis normalization): Gaussian 2^(-1) exp(-omega^2/4)
    (Example "Gaussian"), Matern (1 + omega^2)^(-tau) (eq. div_free_matern_function)."""
    if isinstance(profile, kernels.GaussianProfile):
        return 0.5 * np.exp(-omega ** 2 / 4)
    return (1 + omega ** 2) ** (-profile.tau)


def generator_label(profile):
    if isinstance(profile, kernels.GaussianProfile):
        return "Gaussian"
    return rf"Matérn $\tau = {round(2 * profile.tau)}/2$"


def plot_kernels():
    """Phi_diff[varphi] and Phi_div[varphi] for both generator families (ep = 1), each with the
    generator of the comparison (Matern: 9/2 for Phi_diff, 7/2 for Phi_div)."""
    r = np.linspace(0.0, 12.0, 1201)
    Z = np.stack([r, np.zeros_like(r)], axis=-1)[None]
    omega = np.logspace(-2, 2, 300)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for generator in ("Gaussian", "Matern"):
        W = {key: DK.VELOCITY_KERNELS[key](DK.make_velocity_profile(key, generator, 2, 1.0))
             for key in ("divfree_diff", "divfree")}
        weights = {"divfree_diff": omega ** 2 * fourier_weight(W["divfree_diff"].profile, omega),
                   "divfree": fourier_weight(W["divfree"].profile, omega)}
        for key, ker in W.items():
            T = ker.tensors(Z, ("W",))["W"][0]
            label = f"{KERNEL_LABEL[key]}, {generator_label(ker.profile)}"
            style = dict(color=KERNEL_COLOR[key], lw=2, ls=GENERATOR_STYLE[generator])
            near = r <= 6
            axes[0].plot(r[near], T[near, 0, 0] / T[0, 0, 0], label=label, **style)
            axes[1].semilogy(r[1:], np.abs(T[1:]).max(axis=(1, 2)) / T[0, 0, 0], label=label, **style)
            axes[2].loglog(omega, weights[key] / weights[key].max(), label=label, **style)
    axes[0].axhline(0, color="#999999", lw=0.8)
    axes[0].set_title(r"$W_{11}(r e_1) / W_{11}(0)$", fontsize=10)
    axes[1].semilogy(r[r > 2], 0.5 / r[r > 2] ** 2, color="#999999", ls=":", lw=1.2, label=r"$\propto r^{-2}$")
    axes[1].set_ylim(1e-8, 2)
    axes[1].set_title(r"largest entry $|W_{il}(r e_1)| / W_{11}(0)$: algebraic tail of $\Phi_{\mathrm{div}}$",
                      fontsize=10)
    for ax in axes[:2]:
        ax.set_xlabel(r"$r$ ($\varepsilon = 1$)")
        ax.grid(True, color="#e5e5e5", lw=0.6)
    axes[2].set_ylim(1e-12, 2)
    axes[2].set_xlabel(r"$\|\omega\|$")
    axes[2].set_title(r"Fourier weight: $\hat\varphi$ (projected), $\|\omega\|^2\hat\varphi$ (differential), "
                      "normalized", fontsize=10)
    axes[2].grid(True, which="major", color="#e5e5e5", lw=0.6)
    axes[1].legend(fontsize=7, loc="lower left")
    fig.suptitle(r"Divergence-free velocity kernels (solid: Gaussian, dashed: Matérn, $\tau = 9/2$ for "
                 r"$\Phi_{\mathrm{diff}}$, $7/2$ for $\Phi_{\mathrm{div}}$), "
                 r"$\Phi_{\mathrm{diff}}[\varphi] = \Phi_{\mathrm{div}}[-\Delta\varphi]$")
    fig.tight_layout()
    return fig


def plot_error_maps():
    study = studies[map_study]
    x = np.linspace(0, 1, N_map)
    X, Y = np.meshgrid(x, x)
    P = np.column_stack([X.ravel(), Y.ravel()])
    fields = {}
    for variant in kernel_variants:
        if applicable(study, variant) is not None:
            continue
        try:
            model = fit(study, variant, map_level)
        except np.linalg.LinAlgError:
            continue
        eu = np.linalg.norm(model.velocity(P) - u_exact(P), axis=1)
        ep = pressure_error(model.pressure(P), P)
        fields[variant] = (eu.reshape(X.shape), ep.reshape(X.shape))
    titles = (r"$|u - s_u|$", r"$|p - s_p - \mathrm{mean}(p - s_p)|$")
    fig, axes = plt.subplots(2, len(fields), figsize=(4.2 * len(fields), 7.6), squeeze=False)
    for i, title in enumerate(titles):
        norm = flow_plots.error_norm(*[f[i] for f in fields.values()])
        for j, (variant, f) in enumerate(fields.items()):
            ax = axes[i, j]
            flow_plots.plot_field(ax, x, x, f[i], f"{title}\n{KERNEL_LABEL[variant]}", "absolute error",
                                  cmap="inferno", norm=norm)
            ax.set_aspect("equal")
            ax.set_title(ax.get_title(), fontsize=9)
    fig.suptitle(f"Error maps, {study['title']}, h = 1/{map_level}")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------- main
def run():
    start = time()
    results = run_all()
    text = tables(results)
    print(text)
    print(f"\nAll runs took {time() - start:.1f} seconds.")
    if save_figures:
        os.makedirs(flow_plots.FIG_DIR, exist_ok=True)
        path = os.path.join(flow_plots.FIG_DIR, "stokes_kernel_comparison.md")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("# Stokes kernel comparison (generated by stokes_kernel_comparison.py)\n\n"
                     "Generators: Gaussian; Matern of minimal order tau = (d+5)/2 = 7/2 for Phi_div, "
                     "phi I and the pressure, Matern of order (d+7)/2 = 9/2 for Phi_diff. "
                     "Errors with observed orders in brackets. cond: Cholesky estimate of the "
                     "diagonally scaled Gram matrix.\n\n" + text)
        print(f"Tables saved to {path}")
    flow_plots.finish(plot_convergence(results), "stokes_kernel_comparison_convergence", save_figures)
    flow_plots.finish(plot_kernels(), "stokes_kernel_comparison_kernels", save_figures)
    if map_study in studies:
        flow_plots.finish(plot_error_maps(), "stokes_kernel_comparison_error_maps", save_figures)
    return results


if __name__ == "__main__":
    run()
