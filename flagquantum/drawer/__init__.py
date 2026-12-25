"""
FlagQuantum circuit drawing module
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

from .circuits.hybrid_drawer import draw_hybrid
from .circuits.hybrid_layers import ClassicalLayer
from .circuits.ir_adapter import DrawableCircuit, to_drawable_circuit
from .circuits.latex_drawer import draw_latex
from .circuits.latex_figure import LatexFigure
from .circuits.style import available_styles, use_style
from .circuits.text_drawer import TextDrawer, draw_text

# mpl is an optional dependency; text mode works fine without matplotlib
try:
    from .circuits.mpl_drawer import MPLDrawer, draw_mpl

    _has_mpl = True
except ImportError:
    _has_mpl = False
    draw_mpl = None  # type: ignore[assignment]
    # `mypy` reports `misc` when this file is checked on its own and
    # `assignment` when the package is checked as a whole, so both codes are
    # listed and neither check sees an unused suppression.
    MPLDrawer = None  # type: ignore[assignment, misc]


_FORMATS = ("text", "mpl", "latex")


def draw(
    program: object, format: str = "text", **kwargs: Any
) -> str | tuple[Figure, Axes] | LatexFigure:
    """
    Draw a circuit diagram

    Args:
        program: FlagQuantum Circuit, CircuitIR, ExecutionPlan, or device object
        format: "text", "mpl", or "latex"
        **kwargs: Additional arguments passed to the specific drawer

    Returns:
        Text returns a string, mpl returns (fig, ax), and latex returns a
        lazy LatexFigure exposing source and Notebook image display.
    Raises:
        ValueError: When format is not a supported renderer
        ImportError: When format="mpl" is used but matplotlib is not installed
    """
    if format not in _FORMATS:
        # Returning the text diagram for an unrecognized format silently answers
        # a question the caller did not ask. A typo such as format="png" must
        # surface as an error instead of a diagram the caller cannot save.
        raise ValueError(
            f"unknown draw format {format!r}; expected one of "
            f"{', '.join(repr(name) for name in _FORMATS)}"
        )
    if format == "latex":
        return draw_latex(program, **kwargs)
    if format == "mpl":
        if not _has_mpl:
            raise ImportError(
                "matplotlib is required for `format='mpl'`. "
                "Install it with: pip install flagquantum[viz]"
            )
        return draw_mpl(program, **kwargs)
    return draw_text(program, **kwargs)


__all__ = [
    "DrawableCircuit",
    "TextDrawer",
    "draw_text",
    "to_drawable_circuit",
    "available_styles",
    "use_style",
    "draw",
    "LatexFigure",
    "draw_latex",
    "draw_hybrid",
    "ClassicalLayer",
]

if _has_mpl:
    __all__ += ["MPLDrawer", "draw_mpl"]
