from .router import DIRS, NO_DIR, Network, Route, RouteCost, route, route_all, route_network

try:  # C++ core, built with CMake or `pip install .`
    from . import _core
except ImportError:  # pure-Python reference still works
    _core = None
