import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Method code, shared example modules and the full-collocation experiment folders. (The greedy
# experiment folders are not added: examples/greedy/stokes/stokes_greedy.py would shadow
# src/stokes_greedy.py.)
for sub in ("src", os.path.join("examples", "common"),
            *(os.path.join("examples", "collocation", pde) for pde in ("burgers", "stokes", "taylor_green"))):
    p = os.path.join(_ROOT, sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib  # noqa: E402

matplotlib.use("Agg")   # figures are written to files only


def pytest_configure(config):
    # The examples call plt.show(); under Agg this is a no-op.
    config.addinivalue_line("filterwarnings", "ignore:FigureCanvasAgg is non-interactive")
