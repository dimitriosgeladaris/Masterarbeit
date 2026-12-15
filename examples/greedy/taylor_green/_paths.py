"""Put examples/common (problem definitions, shared drivers and plot template) and src (the methods)
on sys.path. Every script in this folder imports this module first."""

import os
import sys

_EXAMPLES = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _path in (os.path.join(_EXAMPLES, "common"), os.path.join(os.path.dirname(_EXAMPLES), "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)
