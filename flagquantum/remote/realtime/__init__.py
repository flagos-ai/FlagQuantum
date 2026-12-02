"""Frozen import compatibility for :mod:`flagquantum.realtime`.

Implementation and new consumers belong in the canonical sibling of Runtime.
Keep old submodules as aliases so imports and previously written pickles resolve
to the same classes, exceptions and enums, without loading a second copy.
"""

import sys
from importlib import import_module

from flagquantum.compute import realtime as _realtime

__all__ = _realtime.__all__

for _name in __all__:
    globals()[_name] = getattr(_realtime, _name)

for _name, _module in (
    ("protocol", import_module("flagquantum.realtime.protocol")),
    ("payload", import_module("flagquantum.realtime.payload")),
    ("service", import_module("flagquantum.realtime.service")),
    ("channels", import_module("flagquantum.realtime.channels")),
    ("session", import_module("flagquantum.realtime.session")),
):
    globals()[_name] = _module
    sys.modules[f"{__name__}.{_name}"] = _module
