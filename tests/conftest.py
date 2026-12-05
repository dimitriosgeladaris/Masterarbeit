import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("src", "examples"):
    p = os.path.join(_ROOT, sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib  # noqa: E402

matplotlib.use("Agg")   # figures are written to files only


def pytest_configure(config):
    # The examples call plt.show(); under Agg this is a no-op.
    config.addinivalue_line("filterwarnings", "ignore:FigureCanvasAgg is non-interactive")
