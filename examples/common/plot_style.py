"""
Common plot template for the experiments of this project.

Standard matplotlib style (``plt.style.use("default")``) with the conventions already used in
greedy_Forschungsarbeit and examples/common/flow_plots.py:

* solution fields: ``pcolormesh`` with ``viridis`` and a labelled colorbar; absolute errors:
  ``inferno`` on a log scale;
* curves: the default color cycle C0, C1, ... (one color per method/entity, fixed order), a grid
  ``which="both", linestyle=":", linewidth=0.8``, legends with a frame;
* color is never the only distinction (color blindness, gray-scale print): the curves of one panel
  differ in line style (LINESTYLES; selection rules: RULE_STYLE), or in line style and marker;
* collocation points: interior blue circles, boundary red squares, initial green triangles,
  further classes orange crosses (POINTS); the curves of a condition carry the same marker
  (``condition_curve``; both selection rules in one panel: ``rule_condition_curve``), those of a velocity kernel the marker KERNEL_MARKER;
* names and symbols of the thesis (RULE_NAME, KERNEL_NAME, FAMILY_NAME, SYMBOL, LABEL);
* figures are WIDTH = 7 in wide, for \\includegraphics[width=\\textwidth] (5.5 in in the thesis): the
  10 pt font is then printed at about 8 pt. Every figure has a short title (``suptitle``): what is
  shown, the problem, the velocity kernel and the generator (``setting``); the other run settings
  (shape parameters, grids, ...) belong in the caption;
* text is rendered by LaTeX in Computer Modern, the font of the thesis (USE_LATEX): all labels must be
  valid LaTeX; without a LaTeX installation matplotlib's own fonts are used;
* figures are saved as vector PDF (thesis) and PNG preview (``save``).

Usage:
    import plot_style as ps
    ps.apply()
    fig, ax = plt.subplots(figsize=ps.FIGSIZE["wide"], layout="constrained")
    ...; ps.grid(ax); ps.save(fig, "figures/name")
"""

import os
import shutil

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullFormatter

FIELD_CMAP = "viridis"
ERROR_CMAP = "inferno"
COLORS = [f"C{i}" for i in range(10)]               # matplotlib default cycle, used in this order
LINESTYLES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1, 1, 1)), (0, (8, 3))]
MARKERS = ["o", "s", "^", "x", "D", "v"]
POINTS = {"interior": dict(color="blue", marker="o", linestyle="-"),
          "boundary": dict(color="red", marker="s", linestyle="--"),
          "initial": dict(color="green", marker="^", linestyle="-."),
          "other": dict(color="orange", marker="x", linestyle=":")}
WIDTH = 7.0                                         # figure width in inches, printed at \textwidth
FIGSIZE = {"single": (5.6, 4.0), "wide": (WIDTH, 3.0), "2x2": (WIDTH, 5.4), "3x2": (WIDTH, 7.8),
           "fields": (WIDTH, 4.6)}                  # fields: 2 x 3 square panels
DPI_PNG = 200
USE_LATEX = all(shutil.which(tool) for tool in ("latex", "dvipng"))     # text in the font of the thesis

# Names and symbols of the thesis, shared by all experiments.
RULE_NAME = {"fgreedy": r"$f$-greedy", "geometric": "geometric greedy"}
RULE_STYLE = {"fgreedy": "-", "geometric": "--"}
RULE_STYLE_2 = {"fgreedy": "-.", "geometric": ":"}  # second quantity in the same panel
RULE_SHADE = {"interior": "dodgerblue", "boundary": "lightcoral", "initial": "mediumseagreen",
              "other": "saddlebrown"}               # second shade of the POINTS colors: geometric greedy
KERNEL_NAME = {"DIAG": r"$\varphi_u I_d$", "DIFF": r"$\Phi_{\mathrm{diff}}$", "DIV": r"$\Phi_{\mathrm{div}}$"}
KERNEL_MARKER = {"DIAG": "o", "DIFF": "s", "DIV": "^"}
FAMILY_NAME = {"Gaussian": "Gaussian", "Matern": "Matérn"}
SYMBOL = {"res": r"$\mathrm{Res}(s_k)$", "res_cond": r"$\mathrm{Res}_{\mathcal{A}}(s_k)$",
          "err_u": r"$\mathrm{Err}_u(s_k)$", "err_p": r"$\mathrm{Err}_p(s_k)$",
          "err_div": r"$\mathrm{Err}_{\mathrm{div}}(s_k)$",
          "speed": r"$\|s_u\|_2$", "pressure": r"$s_p^\circ$", "div": r"$|\nabla\cdot s_u|$",
          "speed_error": r"$\|s_u - u^*\|_2$", "pressure_error": r"$|s_p^\circ - (p^*)^\circ|$"}
LABEL = {"M": "expansion size $M_k$", "k": "greedy step $k$", "gn": "Gauss–Newton iteration $k$",
         "functionals": "number of functionals"}


def apply():
    """Standard matplotlib style plus the saving defaults of the template."""
    plt.style.use("default")
    mpl.rcParams.update({"savefig.bbox": "tight", "figure.dpi": 100, "pdf.fonttype": 42,
                         "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 8.5,
                         "ytick.labelsize": 8.5, "legend.fontsize": 8, "legend.handlelength": 2.8, "lines.linewidth": 1.4})
    if USE_LATEX:
        mpl.rcParams.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
                             "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{amsmath,amssymb}"})


def grid(ax):
    """Dotted grid (call it last); on a log x axis only the powers of ten are labelled."""
    ax.grid(True, which="both", linestyle=":", linewidth=0.8)
    if ax.get_xscale() == "log":
        ax.xaxis.set_minor_formatter(NullFormatter())


def legend(ax_or_fig, **kw):
    return ax_or_fig.legend(**dict(dict(frameon=True), **kw))


def setting(problem, family, kernel=None):
    """Second part of the figure titles, e.g. 'Stokes vortex, Phi_div, Gaussian'; kernel: velocity kernel
    DIAG, DIFF or DIV (None for the scalar Burgers equation)."""
    return ", ".join([problem] + ([KERNEL_NAME[kernel]] if kernel else []) + [FAMILY_NAME[family]])


def suptitle(fig, shown, setting):
    """Short title above the figure: what is shown and for which problem and kernel (``setting``)."""
    fig.suptitle(f"{shown}: {setting}", fontsize=11)


def condition_curve(kind, linestyle=None):
    """Plot keywords of the curve of one condition (key of POINTS): its color, line style and marker.
    ``linestyle`` overrides the line style where it already marks the selection rule."""
    st = POINTS[kind]
    return dict(color=st["color"], linestyle=linestyle or st["linestyle"], marker=st["marker"],
                markersize=4, markevery=0.12)


def rule_condition_curve(kind, rule):
    """As condition_curve, for both selection rules in one panel: marker and hue = condition; line
    style, shade and filled/open markers = rule. The markers of the curves are shifted against each
    other, so that coinciding curves remain visible."""
    second = rule == "geometric"
    start = 0.03 * {"interior": 0, "boundary": 0, "initial": 1, "other": 2}[kind] + 0.09 * second
    style = dict(condition_curve(kind, RULE_STYLE[rule]), markevery=(start, 0.18))
    if second:
        style.update(color=RULE_SHADE[kind], markerfacecolor="white")
    return style


def rule_panel(ax, curves, title, ylabel, color, xlabel=LABEL["M"], xscale="log", yscale="log"):
    """One quantity for every selection rule (curves: rule -> (x, y)): line style = rule."""
    ax.set(xscale=xscale, yscale=yscale)       # before plotting: a curve may be empty (no reference: NaN errors)
    for rule, (x, y) in curves.items():
        ax.plot(x, y, color=color, ls=RULE_STYLE[rule], label=RULE_NAME[rule])
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    grid(ax)
    legend(ax)


def log_norm(*arrays):
    """Log color scale from the 1 % quantile to the maximum of the positive values (None if none)."""
    pos = np.concatenate([np.ravel(a)[np.ravel(a) > 0] for a in arrays])
    return error_norm(max(np.percentile(pos, 1), pos.max() * 1e-12), pos.max()) if pos.size else None


def log_field(ax, x, y, F, label, title, norm=None):
    """Error field on a log color scale; values below the scale are drawn at its lower end."""
    norm = norm or log_norm(F)
    return field(ax, x, y, np.maximum(F, norm.vmin) if norm else F, label, cmap=ERROR_CMAP, norm=norm, title=title)


def spatial_axes(ax, domain, nbins=5):
    """Square axes x_1, x_2 of the spatial domain (dict with x_min, ..., y_max)."""
    ax.set_xlim(domain["x_min"], domain["x_max"])
    ax.set_ylim(domain["y_min"], domain["y_max"])
    ax.set_aspect("equal")
    ax.locator_params(nbins=nbins)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")


def flow_figure(points_projection=None):
    """2 x 3 figure of the 2D flow problems, every error below its field: velocity, pressure, points
    (top), velocity error, pressure error, divergence (bottom). Returns the figure and its axes in the
    order of ``flow_fields`` (velocity, pressure, their errors, divergence), then the points panel."""
    fig = plt.figure(figsize=FIGSIZE["fields"], layout="constrained")
    axes = [fig.add_subplot(2, 3, i) for i in (1, 2, 4, 5, 6)]
    return fig, axes + [fig.add_subplot(2, 3, 3, projection=points_projection)]


def flow_axes(axes, domain):
    """Spatial axes of the 2D panels of ``flow_figure``, tick numbers on every panel, x_1 only at the
    bottom and x_2 only on the left."""
    for ax in axes:
        spatial_axes(ax, domain, nbins=2)
        ax.label_outer()
        ax.tick_params(labelbottom=True, labelleft=True)


def flow_fields(axes, x, U, P, D, U_true, P_true):
    """Panels common to all 2D flow problems, in the first five of ``axes``: speed with streamlines,
    pressure, velocity error, pressure error, divergence. Arrays [iy, ix(, 2)]; pressures mean-free. The
    symbols are in the titles instead of at the colorbars (wider panels)."""
    field(axes[0], x, x, np.linalg.norm(U, axis=-1), None, title=f"Velocity {SYMBOL['speed']}")
    axes[0].streamplot(x, x, U[..., 0], U[..., 1], color="white", linewidth=0.5, density=0.8, arrowsize=0.5)
    field(axes[1], x, x, P, None, title=f"Pressure {SYMBOL['pressure']}")
    log_field(axes[2], x, x, np.linalg.norm(U - U_true, axis=-1), None, f"Velocity error {SYMBOL['speed_error']}")
    log_field(axes[3], x, x, np.abs(P - P_true), None, f"Pressure error {SYMBOL['pressure_error']}")
    log_field(axes[4], x, x, np.abs(D), None, f"Divergence {SYMBOL['div']}")


def points_legend(ax, ncol=3, drop=0.24, markerscale=1.0):
    """Compact legend of the point classes below the panel (narrow enough for one column of a figure)."""
    return legend(ax, loc="upper center", bbox_to_anchor=(0.5, -drop), ncol=ncol, fontsize=7, handlelength=1.0,
                  handletextpad=0.3, columnspacing=1.0, markerscale=markerscale)


def field(ax, x, y, F, label, cmap=FIELD_CMAP, norm=None, title=None):
    """F[iy, ix] on the tensor grid (x, y) with a labelled colorbar."""
    im = ax.pcolormesh(x, y, F, shading="auto", cmap=cmap, norm=norm, rasterized=True)
    ax.figure.colorbar(im, cax=ax.inset_axes([1.04, 0.0, 0.05, 1.0]), label=label)     # as high as the panel
    if title:
        ax.set_title(title)
    return im


def error_norm(vmin, vmax):
    return LogNorm(vmin=vmin, vmax=vmax)


def points(ax, P, kind, label=None, size=18, edge=None):
    """Collocation points of one class in the template style (optional white edge on fields)."""
    st = POINTS[kind]
    kw = dict(c=st["color"], marker=st["marker"], s=size, label=label, zorder=4, clip_on=False)
    if edge and st["marker"] != "x":
        kw.update(edgecolors=edge, linewidths=0.6)
    return ax.scatter(P[:, 0], P[:, 1], **kw)


def save(fig, path, formats=("pdf", "png")):
    """Save as <path>.pdf and <path>.png; returns the written paths."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out = []
    for ext in formats:
        fig.savefig(f"{path}.{ext}", dpi=DPI_PNG if ext == "png" else None)
        out.append(f"{path}.{ext}")
    plt.close(fig)
    return out
