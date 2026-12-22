"""Shared plotting style and figure lifetime controls.

Derived from ``cotengra/plot.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native plotting, modular layout and typing.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any


def show_and_close(fn: Any) -> Callable[..., Any]:
    @functools.wraps(fn)
    def wrapped(*args: Any, show_and_close: Any = True, **kwargs: Any) -> Any:
        import matplotlib.pyplot as plt

        fig, ax = fn(*args, **kwargs)

        if fig is not None:
            if show_and_close:
                plt.show()
                plt.close(fig)

        return fig, ax

    return wrapped


NEUTRAL_STYLE: dict[Any, Any] = {
    "axes.edgecolor": (0.5, 0.5, 0.5),
    "axes.facecolor": (0, 0, 0, 0),
    "axes.grid": True,
    "axes.labelcolor": (0.5, 0.5, 0.5),
    "axes.spines.right": False,
    "axes.spines.top": False,
    "figure.facecolor": (0, 0, 0, 0),
    "grid.alpha": 0.1,
    "grid.color": (0.5, 0.5, 0.5),
    "legend.frameon": False,
    "text.color": (0.5, 0.5, 0.5),
    "xtick.color": (0.5, 0.5, 0.5),
    "xtick.minor.visible": True,
    "ytick.color": (0.5, 0.5, 0.5),
    "ytick.minor.visible": True,
}


def use_neutral_style(fn: Any) -> Callable[..., Any]:
    @functools.wraps(fn)
    def new_fn(*args: Any, use_neutral_style: Any = True, **kwargs: Any) -> Any:
        import matplotlib as mpl

        if not use_neutral_style:
            return fn(*args, **kwargs)

        with mpl.rc_context(NEUTRAL_STYLE):
            return fn(*args, **kwargs)

    return new_fn
