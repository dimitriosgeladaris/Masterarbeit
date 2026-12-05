r"""
Experiment: Wendland's differential divergence-free kernel vs. the projected kernel.

Problem (Wendland, SINUM 47(4), 2009, Section 5; identical to stokes_2d.py):
    -nu Delta u + grad p = 0,  div u = 0  in (0,1)^2,  u = exact velocity on the boundary,  nu = 1,
    u = (20 x y^3, 5 x^4 - 5 y^4),  p = 60 x^2 y - 20 y^3 + const.

Symmetric collocation s_M = (s_u, s_p) with momentum functionals at the interior grid
points and velocity values at the boundary grid points (grid width h), for the
velocity kernels
    "divfree_diff" : Phi_diff[varphi] = (-Delta I + grad grad^T) varphi     (Wendland 2009)
    "divfree"      : Phi_div[varphi], the projected kernel of the thesis
    "diagonal"     : varphi I_2 with incompressibility collocated at the interior points
and a scalar pressure kernel. Since Phi_diff[varphi] = Phi_div[-Delta varphi], the
projected kernel with a generator one Sobolev order rougher is the counterpart with the
same Sobolev order: Phi_div[phi_{C6}] vs. Phi_diff[phi_{C8}] (both tau = 4.5 in d = 2).

Studies (settings below):
    wendland_2009 : Wendland's setting, C^8 Wendland function scaled to support radius 10
                    (ep = 0.1) for velocity and pressure; his Table 5.1 is printed alongside.
                    He used quad-double arithmetic, we use double precision.
    local_support : the same generators with support radius 1 (ep = 1).
    gaussian      : Gaussian generators, ep = 3 (the setting of stokes_2d.py).
Errors (as in Wendland's Table 5.1) on an N_eval x N_eval grid of [0,1]^2:
    ||e_u||_inf, ||Delta e_u||_inf, ||e_u||_2, ||Delta e_u||_2, ||grad e_p||_inf, ||grad e_p||_2,
with e_u = u - s_u, e_p = p - s_p, pointwise Euclidean norms, and ||.||_2 the RMS over the
grid (approximates the L2(Omega) norm, |Omega| = 1). grad e_p avoids the pressure constant.
Also reported: number of functionals M, Cholesky condition estimate of the diagonally
scaled Gram matrix, fit time, max |div s_u|. Cholesky failures (numerically singular
Gram matrix in double precision) are reported as such.

Outputs in examples/figures/:
    stokes_kernel_comparison_convergence.png  errors and condition vs. h, all studies
    stokes_kernel_comparison_kernels.png      the kernels: profiles, tails, Fourier weights
    stokes_kernel_comparison_error_maps.png   |e_u| and |grad e_p| maps for one study and h
    stokes_kernel_comparison.md               all tables (errors, orders, Wendland's table)

Everything kernel-specific lives in src/differential_kernel.py.

Run with:  python stokes_kernel_comparison.py      (~3 min with 4 workers)
"""

import os
from concurrent.futures import ProcessPoolExecutor
from time import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import j0

import flow_model  # noqa: F401  (puts ../src on sys.path)
import flow_plots
import differential_kernel as DK
from flow_model import grids, StokesCollocation

# ============================== settings =================================
# Each study: generator of varphi_u and varphi_p, shape parameter ep (Wendland: support
# radius 1/ep) and grid levels n (h = 1/n). Wendland's table goes to h = 1/64
# (add 64 to "levels"; needs a few GB of memory and is singular in double precision).
studies = {
    "wendland_2009": dict(title=r"Wendland's setting: $\varphi = \varphi_{C^8}$, support radius 10",
                          generator="Wendland_C8", ep=0.1, levels=[4, 8, 16, 32]),
    "local_support": dict(title=r"$\varphi = \varphi_{C^8}$, support radius 1",
                          generator="Wendland_C8", ep=1.0, levels=[4, 8, 16, 32]),
    "gaussian": dict(title=r"Gaussian $\varphi$, $\varepsilon = 3$",
                     generator="Gaussian", ep=3.0, levels=[4, 6, 8, 10, 12]),
}

# Velocity kernels: key -> (velocity kernel, generator of varphi_u or None = study generator).
# "divfree_matched" uses a generator one Sobolev order rougher (only for Wendland generators).
kernel_variants = {
    "divfree_diff": ("divfree_diff", None),
    "divfree": ("divfree", None),
    "divfree_matched": ("divfree", "Wendland_C6"),
    "diagonal": ("diagonal", None),
}

N_eval = 101                 # evaluation grid (Wendland: 300 x 300)
map_study, map_level = "local_support", 16   # error maps
N_map = 81
n_workers = 4                # parallel runs (1 = sequential)
save_figures = True
# =========================================================================

nu = 1.0

KERNEL_LABEL = {
    "divfree_diff": r"$\Phi_{\mathrm{diff}}[\varphi]$ (Wendland 2009)",
    "divfree": r"$\Phi_{\mathrm{div}}[\varphi]$ (projected)",
    "divfree_matched": r"$\Phi_{\mathrm{div}}[\varphi_{C^6}]$ (projected, same order as $\Phi_{\mathrm{diff}}$)",
    "diagonal": r"$\varphi\, I_2$ (diagonal)",
}
KERNEL_TEXT = {"divfree_diff": "Phi_diff[phi] (Wendland 2009)", "divfree": "Phi_div[phi] (projected)",
               "divfree_matched": "Phi_div[phi_C6] (projected, same order)", "diagonal": "phi I (diagonal)"}
# Categorical slots 1-4 in fixed order, plus a distinct marker per kernel.
KERNEL_COLOR = {"divfree_diff": "#257de0", "divfree": "#f47230", "divfree_matched": "#00b894",
                "diagonal": "#f2a600"}
KERNEL_MARKER = {"divfree_diff": "o", "divfree": "s", "divfree_matched": "D", "diagonal": "^"}

ERROR_KEYS = ["u_inf", "lap_inf", "u_l2", "lap_l2", "gp_inf", "gp_l2"]
ERROR_TEXT = {"u_inf": "||e_u||_inf", "lap_inf": "||Lap e_u||_inf", "u_l2": "||e_u||_2",
              "lap_l2": "||Lap e_u||_2", "gp_inf": "||grad e_p||_inf", "gp_l2": "||grad e_p||_2"}

# Wendland (2009), Table 5.1 (columns as ERROR_KEYS) and the orders of Theorem 4.11.
WENDLAND_TABLE = {
    4: (1.9335e-01, 5.0578e+01, 8.4643e-02, 1.0289e+01, 3.8917e+01, 1.1865e+01),
    8: (6.8463e-03, 1.1666e+01, 1.4669e-03, 8.9352e-01, 4.7894e+00, 6.9091e-01),
    16: (3.3125e-04, 2.6241e+00, 6.0479e-05, 1.2125e-01, 8.5801e-01, 8.0065e-02),
    32: (1.8936e-05, 5.9224e-01, 3.2883e-06, 1.9686e-02, 1.6156e-01, 9.7144e-03),
    64: (1.1634e-06, 1.3868e-01, 2.0282e-07, 3.3334e-03, 3.0745e-02, 1.2243e-03),
}
WENDLAND_ORDERS = (3.5, 1.5, 4.5, 2.5, 1.5, 2.5)


# ------------------------------------------------------------------ problem
def u_exact(X):
    x, y = X[:, 0], X[:, 1]
    return np.column_stack([20 * x * y ** 3, 5 * x ** 4 - 5 * y ** 4])


def lap_u_exact(X):
    x, y = X[:, 0], X[:, 1]
    return np.column_stack([120 * x * y, 60 * x ** 2 - 60 * y ** 2])


def grad_p_exact(X):
    x, y = X[:, 0], X[:, 1]
    return np.column_stack([120 * x * y, 60 * x ** 2 - 60 * y ** 2])


def f_func(X):
    return np.zeros((len(X), 2))


def collocation_points(n):
    """Interior points X_L and boundary points X_B of the grid with width h = 1/n."""
    return grids.box_interior_grid([0, 0], [1, 1], n + 1), grids.box_boundary_grid([0, 0], [1, 1], n + 1)


def variants_for(study):
    """Kernel variants that apply to a study (the matched one only for Wendland_C8)."""
    keys = list(kernel_variants)
    if study["generator"] != "Wendland_C8":
        keys.remove("divfree_matched")
    return keys


def build(study, variant):
    kind, gen_u = kernel_variants[variant]
    return DK.build_kernel(kind, 2, study["ep"], nu, generator=gen_u or study["generator"],
                           generator_pressure=study["generator"])


def fit(study, variant, n):
    X_L, X_B = collocation_points(n)
    kernel = build(study, variant)
    X_D = X_L if kernel_variants[variant][0] == "diagonal" else None
    return StokesCollocation(kernel, f_func, u_exact, X_L, X_B, divergence_points=X_D).fit()


# --------------------------------------------------------------------- runs
def evaluate(model, n_eval):
    X = grids.box_closure_grid([0, 0], [1, 1], n_eval)
    chunk = lambda fun: flow_model.evaluate_in_chunks(fun, X, chunk=1500)
    e_u = np.linalg.norm(chunk(model.velocity) - u_exact(X), axis=1)
    e_lap = np.linalg.norm(chunk(lambda P: model.apply("A", P).reshape(-1, 2)) - lap_u_exact(X), axis=1)
    e_gp = np.linalg.norm(chunk(lambda P: model.apply("Q", P).reshape(-1, 2)) - grad_p_exact(X), axis=1)
    div = chunk(model.divergence)
    rms = lambda e: float(np.sqrt(np.mean(e ** 2)))
    return dict(u_inf=e_u.max(), lap_inf=e_lap.max(), u_l2=rms(e_u), lap_l2=rms(e_lap),
                gp_inf=e_gp.max(), gp_l2=rms(e_gp), div_max=float(np.abs(div).max()))


def run_variant(study, variant, n_eval):
    """All grid levels of one (study, kernel variant); stops after the first Cholesky failure."""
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
    jobs = [(name, study, v, N_eval) for name, study in studies.items() for v in variants_for(study)]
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


def fmt(v, spec=".3e"):
    return "–" if v is None else format(v, spec)


def tables(results):
    """Markdown tables for all studies (also printed)."""
    lines = []
    for name, study in studies.items():
        lines.append(f"## {name}: generator {study['generator']}, ep = {study['ep']:g}"
                     f" (support radius {1 / study['ep']:g})" if "Wendland" in study["generator"] else
                     f"## {name}: generator {study['generator']}, ep = {study['ep']:g}")
        lines.append("")
        for variant, rows in results[name].items():
            lines.append(f"**{KERNEL_TEXT[variant]}**")
            lines.append("")
            lines.append("| h | M | cond | " + " | ".join(ERROR_TEXT[k] for k in ERROR_KEYS)
                         + " | max abs div s_u | time [s] |")
            lines.append("|" + "---|" * (len(ERROR_KEYS) + 5))
            rates = {k: orders(rows, k) for k in ERROR_KEYS}
            for i, r in enumerate(rows):
                if r["status"] != "ok":
                    lines.append(f"| 1/{r['n']} | " + " | ".join(
                        ["Cholesky failed (numerically singular)" if r["status"] == "singular" else "skipped"]
                        + [""] * (len(ERROR_KEYS) + 3)) + " |")
                    continue
                cells = [f"{r[k]:.3e}" + (f" ({rates[k][i]:.2f})" if rates[k][i] is not None else "")
                         for k in ERROR_KEYS]
                lines.append(f"| 1/{r['n']} | {r['M']} | {r['cond']:.1e} | " + " | ".join(cells)
                             + f" | {r['div_max']:.1e} | {r['t_total']:.1f} |")
            lines.append("")
        if name == "wendland_2009" and "divfree_diff" in results[name]:
            lines.append("**Wendland (2009), Table 5.1 (quad-double precision), observed orders in brackets; "
                         "last row: orders of Theorem 4.11**")
            lines.append("")
            lines.append("| h | " + " | ".join(ERROR_TEXT[k] for k in ERROR_KEYS) + " |")
            lines.append("|" + "---|" * (len(ERROR_KEYS) + 1))
            ns = sorted(WENDLAND_TABLE)
            for i, n in enumerate(ns):
                cells = []
                for j in range(len(ERROR_KEYS)):
                    v = WENDLAND_TABLE[n][j]
                    o = (np.log(WENDLAND_TABLE[ns[i - 1]][j] / v) / np.log(2)) if i else None
                    cells.append(f"{v:.4e}" + (f" ({o:.2f})" if o is not None else ""))
                lines.append(f"| 1/{n} | " + " | ".join(cells) + " |")
            lines.append("| theory | " + " | ".join(f"{o:g}" for o in WENDLAND_ORDERS) + " |")
            lines.append("")
            lines.append("**Ratio ours / Wendland for Phi_diff**")
            lines.append("")
            lines.append("| h | " + " | ".join(ERROR_TEXT[k] for k in ERROR_KEYS) + " |")
            lines.append("|" + "---|" * (len(ERROR_KEYS) + 1))
            for r in results[name]["divfree_diff"]:
                if r["status"] == "ok" and r["n"] in WENDLAND_TABLE:
                    lines.append(f"| 1/{r['n']} | " + " | ".join(
                        f"{r[k] / WENDLAND_TABLE[r['n']][j]:.2f}" for j, k in enumerate(ERROR_KEYS)) + " |")
            lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------- plots
def plot_convergence(results):
    cols = [("u_inf", r"$\|u - s_u\|_{\infty}$"), ("lap_inf", r"$\|\Delta(u - s_u)\|_{\infty}$"),
            ("gp_inf", r"$\|\nabla(p - s_p)\|_{\infty}$"), ("cond", "condition estimate (scaled Gram)")]
    fig, axes = plt.subplots(len(studies), len(cols), figsize=(4.3 * len(cols), 3.6 * len(studies)),
                             squeeze=False)
    singular_line = 1.0 / np.finfo(float).eps
    for i, (name, study) in enumerate(studies.items()):
        for j, (key, title) in enumerate(cols):
            ax = axes[i, j]
            for variant, rows in results[name].items():
                ok = [r for r in rows if r["status"] == "ok"]
                style = dict(color=KERNEL_COLOR[variant], marker=KERNEL_MARKER[variant], ms=6, lw=2)
                ax.loglog([r["h"] for r in ok], [r[key] for r in ok], label=KERNEL_LABEL[variant], **style)
                bad = [r["h"] for r in rows if r["status"] == "singular"]
                if key == "cond" and bad:
                    ax.loglog(bad, [singular_line] * len(bad), ls="none", marker="x", ms=8, mew=2,
                              color=KERNEL_COLOR[variant])
            if name == "wendland_2009" and key in ERROR_KEYS:
                jcol = ERROR_KEYS.index(key)
                ns = [n for n in sorted(WENDLAND_TABLE) if n <= max(study["levels"])]
                ax.loglog([1 / n for n in ns], [WENDLAND_TABLE[n][jcol] for n in ns], ls="--", lw=1.2,
                          marker="o", mfc="none", ms=7, color="#555555", label="Wendland (2009), Table 5.1")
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
        axes[i, 0].set_ylabel(study["title"], fontsize=9)
    handles, labels = {}, {}
    for ax in axes.ravel():
        for h_, l_ in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l_, h_)
    fig.legend(list(handles.values()), list(handles.keys()), loc="lower center",
               ncol=min(5, len(handles)), fontsize=9, frameon=False)
    fig.suptitle(r"Stokes problem of Wendland (2009): velocity kernels compared ($\nu = 1$, $\Omega = (0,1)^2$)")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    return fig


def fourier_radial_2d(phi, omega, support=1.0, n_nodes=4000):
    """hat(phi)(omega) = int_0^support phi(r) J_0(omega r) r dr (2D radial, up to 2 pi)."""
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    r = 0.5 * support * (x + 1)
    w = 0.5 * support * w
    return np.array([np.sum(w * phi(r) * j0(om * r) * r) for om in omega])


def plot_kernels():
    """The velocity kernels for Wendland generators with support radius 1."""
    c8 = DK.make_generator("Wendland_C8", 2, 1.0)
    c6 = DK.make_generator("Wendland_C6", 2, 1.0)
    W = {"divfree_diff": DK.DifferentialDivergenceFreeVelocityKernel(c8),
         "divfree": DK.VELOCITY_KERNELS["divfree"](c8),
         "divfree_matched": DK.VELOCITY_KERNELS["divfree"](c6)}
    r = np.linspace(0.0, 3.0, 601)
    Z = np.stack([r, np.zeros_like(r)], axis=-1)[None]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for key, ker in W.items():
        T = ker.tensors(Z, ("W",))["W"][0]
        style = dict(color=KERNEL_COLOR[key], lw=2)
        axes[0].plot(r, T[:, 0, 0] / T[0, 0, 0], label=KERNEL_LABEL[key], **style)
        axes[0].plot(r, T[:, 1, 1] / T[0, 0, 0], ls="--", **style)
        axes[1].semilogy(r[1:], np.abs(T[1:]).max(axis=(1, 2)) / T[0, 0, 0], label=KERNEL_LABEL[key], **style)
    axes[0].axhline(0, color="#999999", lw=0.8)
    axes[0].set_title(r"$W_{11}(r e_1)$ (solid), $W_{22}(r e_1)$ (dashed), scaled by $W_{11}(0)$", fontsize=10)
    axes[1].semilogy(r[r > 1], 0.05 / r[r > 1] ** 2, color="#999999", ls=":", lw=1.2, label=r"$\propto r^{-2}$")
    axes[1].set_ylim(1e-6, 2)
    axes[1].set_title(r"largest entry $|W_{il}(r e_1)| / W_{11}(0)$: compact support vs. tail", fontsize=10)
    for ax in axes[:2]:
        ax.set_xlabel(r"$r$ (support radius of $\varphi$ = 1)")
        ax.grid(True, color="#e5e5e5", lw=0.6)
    omega = np.logspace(-2, 2, 200)
    hat8 = fourier_radial_2d(c8.phi, omega)
    hat6 = fourier_radial_2d(c6.phi, omega)
    weights = {"divfree_diff": omega ** 2 * hat8, "divfree": hat8, "divfree_matched": hat6}
    for key, wgt in weights.items():
        axes[2].loglog(omega, np.abs(wgt) / np.abs(wgt).max(), color=KERNEL_COLOR[key], lw=2,
                       label=KERNEL_LABEL[key])
    axes[2].set_ylim(1e-12, 2)
    axes[2].set_xlabel(r"$\|\omega\|$")
    axes[2].set_title(r"Fourier weight: $\hat\varphi$ (projected), $\|\omega\|^2\hat\varphi$ (differential), "
                      "normalized", fontsize=10)
    axes[2].grid(True, which="major", color="#e5e5e5", lw=0.6)
    axes[1].legend(fontsize=8, loc="lower left")
    fig.suptitle(r"Divergence-free velocity kernels from Wendland functions, $\Phi_{\mathrm{diff}}[\varphi]"
                 r" = \Phi_{\mathrm{div}}[-\Delta\varphi]$")
    fig.tight_layout()
    return fig


def plot_error_maps():
    study = studies[map_study]
    x = np.linspace(0, 1, N_map)
    X, Y = np.meshgrid(x, x)
    P = np.column_stack([X.ravel(), Y.ravel()])
    fields = {}
    for variant in variants_for(study):
        try:
            model = fit(study, variant, map_level)
        except np.linalg.LinAlgError:
            continue
        eu = np.linalg.norm(model.velocity(P) - u_exact(P), axis=1)
        eg = np.linalg.norm(model.apply("Q", P).reshape(-1, 2) - grad_p_exact(P), axis=1)
        fields[variant] = (eu.reshape(X.shape), eg.reshape(X.shape))
    titles = (r"$|u - s_u|$", r"$|\nabla p - \nabla s_p|$")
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
