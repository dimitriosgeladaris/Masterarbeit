"""
Common plot template for the experiments of this project.

Standard matplotlib style (``plt.style.use("default")``) with the conventions already used in
greedy_Forschungsarbeit and examples/common/flow_plots.py:

* solution fields: ``pcolormesh`` with ``viridis`` and a labelled colorbar; absolute errors:
  ``inferno`` on a log scale;
* curves: the default color cycle C0, C1, ... (one color per method/entity, fixed order), line
  styles to separate variants, a grid ``which="both", linestyle=":", linewidth=0.8``, legends with
  a frame, ``tight_layout``;
* collocation points: interior blue circles, boundary red squares, initial green triangles,
  further classes orange crosses (POINTS);
* figures are saved as vector PDF (thesis) and PNG preview (``save``).

Usage:
    import plot_style as ps
    ps.apply()
    fig, ax = plt.subplots(figsize=ps.FIGSIZE["wide"])
    ...; ps.grid(ax); ps.save(fig, "figures/name")
"""

import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

FIELD_CMAP = "viridis"
ERROR_CMAP = "inferno"
COLORS = [f"C{i}" for i in range(10)]               # matplotlib default cycle, used in this order
LINESTYLES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "x", "D", "v"]
POINTS = {"interior": dict(color="blue", marker="o"),
          "boundary": dict(color="red", marker="s"),
          "initial": dict(color="green", marker="^"),
          "other": dict(color="orange", marker="x")}
FIGSIZE = {"single": (8, 6), "wide": (14, 5), "triple": (15, 4), "fields": (12, 5)}   # fields: 2 square panels
DPI_PNG = 200


def apply():
    """Standard matplotlib style plus the saving defaults of the template."""
    plt.style.use("default")
    mpl.rcParams.update({"savefig.bbox": "tight", "figure.dpi": 100, "pdf.fonttype": 42})


def grid(ax):
    ax.grid(True, which="both", linestyle=":", linewidth=0.8)


def legend(ax_or_fig, **kw):
    return ax_or_fig.legend(**dict(dict(frameon=True), **kw))


def field(ax, x, y, F, label, cmap=FIELD_CMAP, norm=None, title=None):
    """F[iy, ix] on the tensor grid (x, y) with a labelled colorbar."""
    im = ax.pcolormesh(x, y, F, shading="auto", cmap=cmap, norm=norm, rasterized=True)
    ax.figure.colorbar(im, ax=ax, label=label)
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
