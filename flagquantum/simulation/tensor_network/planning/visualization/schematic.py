"""Drawing primitives for tensor-network diagrams.

Derived from ``cotengra/schematic.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native plotting, modular layout and typing.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import functools
from math import atan2, pi
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt

from .schematic_math import (
    auto_colors,
    average_color,
    axonometric_project,
    coo_to_zorder,
    darken_color,
    distance,
    gen_points_around,
    get_angle,
    get_color,
    get_control_points,
    get_rotator_and_inverse,
    get_wong_color,
    hash_to_color,
    hash_to_nvalues,
    jitter_color,
    mean,
    mod_sat,
    parse_style_preset,
    set_coloring_seed,
    simple_scale,
)


class Drawing:
    """Draw 2D or pseudo-3D diagrams using matplotlib. This handles the
    axonometric projection and the z-ordering of the elements, as well as named
    preset styles for repeated elements, and the automatic adjustment of the
    figure limits. It also has basic support for drawing smooth curves and
    shaded areas around certain elements automatically.

    Parameters
    ----------
    background : color, optional
        The background color of the figure, defaults to transparent.
    drawcolor : color, optional
        The default color to draw lines and text in.
    shapecolor : color, optional
        The default color to fill shapes with.
    a : float
        The axonometric angle of the x-axis in degrees.
    b : float
        The axonometric angle of the y-axis in degrees.
    xscale : float
        A factor to scale the x-axis by.
    yscale : float
        A factor to scale the y-axis by.
    zscale : float
        A factor to scale the z-axis by.
    presets : dict
        A dictionary of named style presets. When you add an element to the
        drawing, you can specify a preset name to use as default styling.
    ax : matplotlib.axes.Axes
        The axes to draw on. If None, a new figure is created. If an external
        `ax` is supplied, then note that this `Drawing` instance will not
        automatically adjust the limits of the axes as elements are added.
    kwargs
        Passed to ``plt.figure`` if ``ax`` is None.
    """

    def __init__(
        self,
        background: Any = (0, 0, 0, 0),
        drawcolor: Any = (0.14, 0.15, 0.16, 1.0),
        shapecolor: Any = (0.45, 0.50, 0.55, 1.0),
        a: Any = 50,
        b: Any = 12,
        xscale: Any = 1,
        yscale: Any = 1,
        zscale: Any = 1,
        presets: Any = None,
        ax: Any = None,
        **kwargs: Any,
    ) -> None:
        if ax is None:
            self.fig: mpl.figure.Figure | mpl.figure.SubFigure = plt.figure(**kwargs)
            self.fig.set_facecolor(background)
            self.ax = self.fig.add_subplot(111)
            self.fig_owner = True
        else:
            self.ax = ax
            self.fig = self.ax.figure
            self.fig_owner = False

        self.ax.set_axis_off()
        self.ax.set_aspect("equal")
        self.ax.set_clip_on(False)

        self.drawcolor = drawcolor
        self.shapecolor = shapecolor

        self._xmin = None
        self._xmax = None
        self._ymin = None
        self._ymax = None
        self.presets = {} if presets is None else dict(presets)
        self.presets.setdefault(None, {})

        self._2d_project = functools.partial(
            simple_scale,
            xscale=xscale,
            yscale=yscale,
        )

        self._3d_project = functools.partial(
            axonometric_project,
            a=a,
            b=b,
            xscale=xscale,
            yscale=yscale,
            zscale=zscale,
        )
        self._coo_to_zorder = functools.partial(
            coo_to_zorder,
            xscale=xscale,
            yscale=yscale,
            zscale=zscale,
        )

    def _adjust_lims(self, x: Any, y: Any) -> Any:
        if not self.fig_owner:
            # if we don't own the figure, we shouldn't adjust the limits
            return

        xchange = ychange = False
        if self._xmin is None or x < self._xmin:
            xchange = True
            self._xmin = x

        if self._xmax is None or x > self._xmax:
            xchange = True
            self._xmax = x

        if self._ymin is None or y < self._ymin:
            ychange = True
            self._ymin = y

        if self._ymax is None or y > self._ymax:
            ychange = True
            self._ymax = y

        if xchange and self._xmin != self._xmax:
            dx = self._xmax - self._xmin
            plot_xmin = self._xmin - dx * 0.01
            plot_xmax = self._xmax + dx * 0.01
            self.ax.set_xlim(plot_xmin, plot_xmax)
        if ychange and self._ymin != self._ymax:
            dy = self._ymax - self._ymin
            plot_ymin = self._ymin - dy * 0.01
            plot_ymax = self._ymax + dy * 0.01
            self.ax.set_ylim(plot_ymin, plot_ymax)

    def text(self, coo: Any, text: Any, preset: Any = None, **kwargs: Any) -> Any:
        """Place text at the specified coordinate.

        Parameters
        ----------
        coo : tuple[int, int] or tuple[int, int, int]
            The 2D or 3D coordinate of the text. If 3D, the coordinate will be
            projected onto the 2D plane, and a z-order will be assigned.
        text : str
            The text to place.
        preset : str, optional
            A preset style to use for the text.
        kwargs
            Specific style options passed to ``matplotlib.axes.Axes.text``.
        """
        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("color", self.drawcolor)
        style.setdefault("horizontalalignment", "center")
        style.setdefault("verticalalignment", "center")
        style.setdefault("clip_on", False)
        zorder_delta = style.pop("zorder_delta", 0.02)

        if len(coo) == 2:
            x, y = self._2d_project(*coo)
            style.setdefault("zorder", zorder_delta)
        else:
            x, y = self._3d_project(*coo)
            style.setdefault("zorder", self._coo_to_zorder(*coo) + zorder_delta)

        self.ax.text(x, y, text, **style)
        self._adjust_lims(x, y)

    def text_between(
        self, cooa: Any, coob: Any, text: Any, preset: Any = None, **kwargs: Any
    ) -> Any:
        """Place text between two coordinates.

        Parameters
        ----------
        cooa, coob : tuple[int, int] or tuple[int, int, int]
            The 2D or 3D coordinates of the text endpoints. If 3D, the
            coordinates will be projected onto the 2D plane, and a z-order
            will be assigned based on average z-order of the endpoints.
        text : str
            The text to place.
        center : float, optional
            The position of the text along the line, where 0.0 is the start and
            1.0 is the end. Default is 0.5.
        preset : str, optional
            A preset style to use for the text.
        kwargs
            Specific style options passed to ``matplotlib.axes.Axes.text``.
        """
        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("color", self.drawcolor)
        style.setdefault("horizontalalignment", "center")
        style.setdefault("verticalalignment", "center")
        style.setdefault("clip_on", False)
        center = style.pop("center", 0.5)
        zorder_delta = style.pop("zorder_delta", 0.02)

        if len(cooa) == 2:
            xa, ya = self._2d_project(*cooa)
            xb, yb = self._2d_project(*coob)
            style.setdefault("zorder", zorder_delta)
        else:
            style.setdefault(
                "zorder",
                mean(self._coo_to_zorder(*coo) for coo in [cooa, coob]) + zorder_delta,
            )
            xa, ya = self._3d_project(*cooa)
            xb, yb = self._3d_project(*coob)

        # compute midpoint
        x = xa * (1 - center) + xb * center
        y = ya * (1 - center) + yb * center

        # compute angle
        if xa <= xb:
            angle = atan2(yb - ya, xb - xa) * 180 / pi
        else:
            angle = atan2(ya - yb, xa - xb) * 180 / pi
        style.setdefault("rotation", angle)

        self.ax.text(x, y, text, **style)
        self._adjust_lims(x, y)

    def label_ax(
        self, x: Any, y: Any, text: Any, preset: Any = None, **kwargs: Any
    ) -> Any:
        """Place text at the specified location, using the axis coordinates
        rather than 2D or 3D data coordinates.

        Parameters
        ----------
        x, y : float
            The x and y positions of the text, relative to the axis.
        text : str
            The text to place.
        preset : str, optional
            A preset style to use for the text.
        kwargs
            Specific style options passed to ``matplotlib.axes.Axes.text``.
        """
        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("color", self.drawcolor)
        style.setdefault("horizontalalignment", "center")
        style.setdefault("verticalalignment", "center")
        style.setdefault("transform", self.ax.transAxes)
        self.ax.text(x, y, text, **style)
        self._adjust_lims(x, y)

    def label_fig(
        self, x: Any, y: Any, text: Any, preset: Any = None, **kwargs: Any
    ) -> Any:
        """Place text at the specified location, using the figure coordinates
        rather than 2D or 3D data coordinates.

        Parameters
        ----------
        x, y : float
            The x and y positions of the text, relative to the figure.
        text : str
            The text to place.
        preset : str, optional
            A preset style to use for the text.
        kwargs
            Specific style options passed to ``matplotlib.axes.Axes.text``.
        """
        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("color", self.drawcolor)
        style.setdefault("horizontalalignment", "center")
        style.setdefault("verticalalignment", "center")
        style.setdefault("transform", self.fig.transFigure)
        self.ax.text(x, y, text, **style)
        self._adjust_lims(x, y)

    def _parse_style_for_marker(
        self, coo: Any, preset: Any = None, **kwargs: Any
    ) -> Any:
        style = parse_style_preset(self.presets, preset, **kwargs)
        if "color" in style:
            # assume coloring whole shape
            style.setdefault("facecolor", style.pop("color"))
        style.setdefault("facecolor", self.shapecolor)
        style.setdefault("edgecolor", darken_color(style["facecolor"]))
        style.setdefault("linewidth", 1)
        style.setdefault("radius", 0.25)
        zorder_delta = style.pop("zorder_delta", 0.01)

        if len(coo) == 2:
            x, y = self._2d_project(*coo)
            style.setdefault("zorder", zorder_delta)
        else:
            x, y = self._3d_project(*coo)
            style.setdefault("zorder", self._coo_to_zorder(*coo) + zorder_delta)

        return x, y, style

    def _adjust_lims_for_marker(self, x: Any, y: Any, r: Any) -> Any:
        for x, y in [
            (x - 1.1 * r, y),
            (x + 1.1 * r, y),
            (x, y - 1.1 * r),
            (x, y + 1.1 * r),
        ]:
            self._adjust_lims(x, y)

    def circle(self, coo: Any, preset: Any = None, **kwargs: Any) -> Any:
        """Draw a circle at the specified coordinate.

        Parameters
        ----------
        coo : tuple[int, int] or tuple[int, int, int]
            The 2D or 3D coordinate of the circle. If 3D, the coordinate will
            be projected onto the 2D plane, and a z-order will be assigned.
        preset : str, optional
            A preset style to use for the circle.
        kwargs
            Specific style options passed to ``matplotlib.patches.Circle``.
        """
        x, y, style = self._parse_style_for_marker(coo, preset=preset, **kwargs)
        circle = mpl.patches.Circle((x, y), **style)
        self.ax.add_artist(circle)
        self._adjust_lims_for_marker(x, y, style["radius"])

    def wedge(
        self, coo: Any, theta1: Any, theta2: Any, preset: Any = None, **kwargs: Any
    ) -> Any:
        """Draw a wedge at the specified coordinate.

        Parameters
        ----------
        coo : tuple[int, int] or tuple[int, int, int]
            The 2D or 3D coordinate of the wedge. If 3D, the coordinate will
            be projected onto the 2D plane, and a z-order will be assigned.
        theta1 : float
            The angle in degrees of the first edge of the wedge.
        theta2 : float
            The angle in degrees of the second edge of the wedge.
        preset : str, optional
            A preset style to use for the wedge.
        kwargs
            Specific style options passed to ``matplotlib.patches.Wedge``.
        """
        x, y, style = self._parse_style_for_marker(coo, preset=preset, **kwargs)

        # wedge uses r, not radius
        style["r"] = style.pop("radius")
        # and is not filled by default
        style.setdefault("fill", True)

        wedge = mpl.patches.Wedge((x, y), theta1=theta1, theta2=theta2, **style)

        self.ax.add_artist(wedge)
        self._adjust_lims_for_marker(x, y, style["r"])

    def dot(self, coo: Any, preset: Any = None, **kwargs: Any) -> Any:
        """Draw a small circle with no border. Alias for circle with defaults
        `radius=0.1` and `linewidth=0.0`.

        Parameters
        ----------
        coo : tuple[int, int] or tuple[int, int, int]
            The 2D or 3D coordinate of the dot. If 3D, the coordinate will
            be projected onto the 2D plane, and a z-order will be assigned.
        preset : str, optional
            A preset style to use for the dot.
        kwargs
            Specific style options passed to ``matplotlib.patches.Circle``.
        """
        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("radius", 0.1)
        style.setdefault("linewidth", 0.0)
        self.circle(coo, **style)

    def regular_polygon(self, coo: Any, preset: Any = None, **kwargs: Any) -> Any:
        """Draw a regular polygon at the specified coordinate.

        Parameters
        ----------
        coo : tuple[int, int] or tuple[int, int, int]
            The 2D or 3D coordinate of the polygon. If 3D, the coordinate will
            be projected onto the 2D plane, and a z-order will be assigned.
        n : int
            The number of sides of the polygon.
        orientation : float, optional
            The orientation of the polygon in radians. Default is 0.0.
        preset : str, optional
            A preset style to use for the polygon.
        kwargs
            Specific style options passed to ``matplotlib.patches.Polygon``.
        """
        x, y, style = self._parse_style_for_marker(coo, preset=preset, **kwargs)

        n = style.pop("n", 3)
        orientation = style.pop("orientation", 0.0)

        rpoly = mpl.patches.RegularPolygon(
            (x, y), numVertices=n, orientation=orientation, **style
        )
        self.ax.add_artist(rpoly)
        self._adjust_lims_for_marker(x, y, style["radius"])

    def marker(self, coo: Any, preset: Any = None, **kwargs: Any) -> Any:
        """Draw a 'marker' at the specified coordinate. This is a shorthand for
        creating polygons with shape specified by a single character.

        Parameters
        ----------
        coo : tuple[int, int] or tuple[int, int, int]
            The 2D or 3D coordinate of the marker. If 3D, the coordinate will
            be projected onto the 2D plane, and a z-order will be assigned.
        marker : str, optional
            The marker shape to draw. One of ``"o.v^<>sDphH8"``.
        preset : str, optional
            A preset style to use for the marker.
        kwargs
            Specific style options.
        """
        style = parse_style_preset(self.presets, preset, **kwargs)
        marker = style.pop("marker", "s")
        if marker in ("o", "."):
            return self.circle(coo, preset=preset, **style)

        if isinstance(marker, int):
            n = marker
            orientation = 0.0
        else:
            n, orientation = {
                "v": (3, pi / 3),
                "^": (3, 0),
                "<": (3, pi / 2),
                ">": (3, -pi / 2),
                "s": (4, pi / 4),
                "D": (4, 0),
                "p": (5, 0),
                "h": (6, 0),
                "H": (6, pi / 2),
                "8": (8, 0),
            }[marker]

        self.regular_polygon(coo, preset=preset, n=n, orientation=orientation, **style)

    def square(self, coo: Any, preset: Any = None, **kwargs: Any) -> Any:
        return self.marker(coo, preset=preset, marker="s", **kwargs)

    def cube(self, coo: Any, preset: Any = None, **kwargs: Any) -> Any:
        """Draw a cube at the specified coordinate, which must be 3D.

        Parameters
        ----------
        coo : tuple[int, int, int]
            The 3D coordinate of the cube. The coordinate will
            be projected onto the 2D plane, and a z-order will be assigned.
        preset : str, optional
            A preset style to use for the cube.
        kwargs
            Specific style options passed to ``matplotlib.patches.Polygon``.
        """
        style = parse_style_preset(self.presets, preset, **kwargs)

        r = style.pop("radius", 0.25)
        x, y, z = coo
        xm, xp = x - r, x + r
        ym, yp = y - r, y + r
        zm, zp = z - r, z + r

        faces = [
            ((xm, ym, zm), (xm, ym, zp), (xm, yp, zp), (xm, yp, zm)),
            ((xp, ym, zm), (xp, ym, zp), (xp, yp, zp), (xp, yp, zm)),
            ((xp, ym, zm), (xp, ym, zp), (xm, ym, zp), (xm, ym, zm)),
            ((xp, yp, zm), (xp, yp, zp), (xm, yp, zp), (xm, yp, zm)),
            ((xp, ym, zm), (xp, yp, zm), (xm, yp, zm), (xm, ym, zm)),
            ((xp, ym, zp), (xp, yp, zp), (xm, yp, zp), (xm, ym, zp)),
        ]
        for face in faces:
            self.shape(face, preset=preset, **style)

    def line(self, cooa: Any, coob: Any, preset: Any = None, **kwargs: Any) -> Any:
        """Draw a line between two coordinates.

        Parameters
        ----------
        cooa, coob : tuple[int, int] or tuple[int, int, int]
            The 2D or 3D coordinates of the line endpoints. If 3D, the
            coordinates will be projected onto the 2D plane, and a z-order
            will be assigned based on average z-order of the endpoints.
        shorten : float or tuple[float, float], optional
            Shorten the line by this *absolute* amount at each end. If a tuple,
            the first value is the start shortening, the second the end
            shortening.
        stretch : float
            Stretch the line by this *relative* factor. 1.0 is no stretch, 0.5
            is half length, 2.0 is double length. Default is 1.0.
        arrowhead : bool or dict, optional
            Draw an arrowhead at the end of the line. Default is False. If a
            dict, it is passed as keyword arguments to the arrowhead method.
        text_between : str, optional
            Add text along the line.
        preset : str, optional
            A preset style to use for the line.
        kwargs
            Specific style options passed to ``matplotlib.lines.Line2D``.

        See Also
        --------
        Drawing.arrowhead, Drawing.curve
        """
        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("color", self.drawcolor)
        style.setdefault("solid_capstyle", "round")
        style.setdefault("text", None)
        stretch = style.pop("stretch", None)
        shorten = style.pop("shorten", None)
        arrowhead = style.pop("arrowhead", None)
        text = style.pop("text")
        zorder_delta = style.pop("zorder_delta", 0.0)

        if len(cooa) == 2:
            xa, ya = self._2d_project(*cooa)
            xb, yb = self._2d_project(*coob)
            style.setdefault("zorder", zorder_delta)
        else:
            style.setdefault(
                "zorder",
                mean(self._coo_to_zorder(*coo) for coo in [cooa, coob]) + zorder_delta,
            )
            xa, ya = self._3d_project(*cooa)
            xb, yb = self._3d_project(*coob)

        if stretch is not None:
            # shorten around center
            center = (xa + xb) / 2, (ya + yb) / 2
            xa, xb = [center[0] + stretch * (x - center[0]) for x in (xa, xb)]
            ya, yb = [center[1] + stretch * (y - center[1]) for y in (ya, yb)]

        if shorten is not None:
            forward, inverse = get_rotator_and_inverse((xa, ya), (xb, yb))
            radius_value = forward(xb, yb)[0]
            try:
                start, end = shorten
            except TypeError:
                start = end = shorten
            ra = (start, 0.0)
            rb = (radius_value - end, 0.0)
            xa, ya = inverse(*ra)
            xb, yb = inverse(*rb)

        if arrowhead is not None:
            if arrowhead is True:
                arrowhead = {}
            else:
                arrowhead = dict(arrowhead)
            self.arrowhead(cooa, coob, preset=preset, **(style | arrowhead))

        line = mpl.lines.Line2D([xa, xb], [ya, yb], **style)
        self.ax.add_artist(line)

        if text:
            if isinstance(text, str):
                text = {"text": text}
            else:
                text = dict(text)

            # don't want to pass full style dict to text_between
            text.setdefault("zorder", style["zorder"])
            self.text_between(cooa, coob, **text)

        self._adjust_lims(xa, ya)
        self._adjust_lims(xb, yb)

    def line_offset(
        self,
        cooa: Any,
        coob: Any,
        offset: Any,
        midlength: Any = 0.5,
        relative: Any = True,
        preset: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Draw a line between two coordinates, but curving out by a given
        offset perpendicular to the line.

        Parameters
        ----------
        cooa, coob : tuple[int, int] or tuple[int, int, int]
            The 2D or 3D coordinates of the line endpoints. If 3D, the
            coordinates will be projected onto the 2D plane, and a z-order
            will be assigned based on average z-order of the endpoints.
        offset : float
            The offset of the curve from the line, as a fraction of the total
            line length. This is always processed in the 2D projected plane.
        midlength : float
            The length of the middle straight section, as a fraction of the
            total line length. Default is 0.5.
        arrowhead : bool or dict, optional
            Draw an arrowhead at the end of the line. Default is False. If a
            dict, it is passed as keyword arguments to the arrowhead method.
        text_between : str, optional
            Add text along the line.
        relative : bool, optional
            If ``True`` (the default), then ``offset`` is taken as a fraction
            of the line length, else in absolute units.
        preset : str, optional
            A preset style to use for the line.
        kwargs
            Specific style options passed to ``curve``.
        """
        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("arrowhead", None)
        style.setdefault("text", None)
        arrowhead = style.pop("arrowhead")
        text = style.pop("text")
        zorder_delta = style.pop("zorder_delta", 0.0)

        if len(cooa) == 2:
            xs, ys = zip(
                *[self._2d_project(*coo) for coo in [cooa, coob]], strict=False
            )
            style.setdefault("zorder", zorder_delta)
        else:
            style.setdefault(
                "zorder",
                mean(self._coo_to_zorder(*coo) for coo in [cooa, coob]) + zorder_delta,
            )
            xs, ys = zip(
                *[self._3d_project(*coo) for coo in [cooa, coob]], strict=False
            )

        cooa = xs[0], ys[0]
        coob = xs[1], ys[1]
        forward, inverse = get_rotator_and_inverse(cooa, coob)
        radius_value = forward(*coob)[0]

        if relative:
            offset *= radius_value

        endlength = (1 - midlength) / 2
        cooml = inverse(endlength * radius_value, offset)
        coomm = inverse(radius_value / 2, offset)
        coomr = inverse((1 - endlength) * radius_value, offset)
        curve_pts = [cooa, cooml, coomm, coomr, coob]

        if arrowhead is not None:
            if arrowhead is True:
                arrowhead = {}
            else:
                arrowhead = dict(arrowhead)

            # want to correct center for midlength
            center = arrowhead.pop("center", 0.5)
            arrowhead["center"] = min(max(0.0, 0.5 + (center - 0.5) / midlength), 1.0)
            self.arrowhead(cooml, coomr, preset=preset, **(style | arrowhead))

        self.curve(curve_pts, preset=preset, **style)

        if text:
            if isinstance(text, str):
                text = {"text": text}
            else:
                text = dict(text)
            # don't want to pass full style dict to text_between
            text.setdefault("zorder", style["zorder"])
            self.text_between(cooml, coomr, **text)

        for coo in curve_pts:
            self._adjust_lims(*coo)

    def arrowhead(self, cooa: Any, coob: Any, preset: Any = None, **kwargs: Any) -> Any:
        """Draw just a arrowhead on the line between ``cooa`` and ``coob``.

        Parameters
        ----------
        cooa, coob : tuple[int, int] or tuple[int, int, int]
            The coordinates of the start and end of the line. If 3D, the
            coordinates will be projected onto the 2D plane, and a z-order
            will be assigned based on average z-order of the endpoints.
        reverse : bool or "both", optional
            Reverse the direction by switching ``cooa`` and ``coob``. If
            ``"both"``, draw an arrowhead in both directions. Default is
            False.
        center : float, optional
            The position of the arrowhead along the line, where 0 is the start
            and 1 is the end. Default is 0.5.
        width : float, optional
            The width of the arrowhead. Default is 0.05.
        length : float, optional
            The length of the arrowhead. Default is 0.1.
        preset : str, optional
            A preset style to use for the arrowhead, including the above
            options.
        kwargs
            Specific style options passed to ``matplotlib.lines.Line2D``.
        """
        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("color", self.drawcolor)
        style.setdefault("center", 0.5)
        style.setdefault("width", 0.05)
        style.setdefault("length", 0.1)
        style.setdefault("reverse", False)

        reverse = style.pop("reverse")
        if reverse == "both":
            self.arrowhead(cooa, coob, preset=preset, **style)
        if reverse:
            cooa, coob = coob, cooa

        zorder_delta = style.pop("zorder_delta", 0.0)
        if len(cooa) != 2:
            style.setdefault(
                "zorder",
                mean(self._coo_to_zorder(*coo) for coo in [cooa, coob]) + zorder_delta,
            )
            cooa = self._3d_project(*cooa)
            coob = self._3d_project(*coob)
        else:
            style.setdefault("zorder", zorder_delta)
            cooa = self._2d_project(*cooa)
            coob = self._2d_project(*coob)

        forward, inverse = get_rotator_and_inverse(cooa, coob)
        rb = forward(*coob)

        center = style.pop("center")
        width = style.pop("width")
        length = style.pop("length")
        lab = rb[0]
        xc = center * lab
        arrow_x = xc - length * lab
        arrow_y = width * lab

        aa, ab, ac = [
            inverse(arrow_x, arrow_y),
            inverse(xc, 0),
            inverse(arrow_x, -arrow_y),
        ]

        line = mpl.lines.Line2D(*zip(*(aa, ab, ac), strict=False), **style)
        self.ax.add_artist(line)
        for x, y in [aa, ab, ac]:
            self._adjust_lims(x, y)

    def curve(self, coos: Any, preset: Any = None, **kwargs: Any) -> Any:
        """Draw a smooth line through the given coordinates.

        Parameters
        ----------
        coos : Sequence[tuple[int, int]] or Sequence[tuple[int, int, int]]
            The 2D or 3D coordinates of the line. If 3D, the coordinates will
            be projected onto the 2D plane, and a z-order will be assigned
            based on average z-order of the endpoints.
        smoothing : float, optional
            The amount of smoothing to apply to the curve. 0.0 is no smoothing,
            1.0 is maximum smoothing. Default is 0.5.
        shorten : float or tuple[float, float], optional
            Shorten the line by this *absolute* amount at each end. If a tuple,
            the first value is the start shortening, the second the end
            shortening. The shortening is calculated with respect to the first
            and last segments of the curve.
        preset : str, optional
            A preset style to use for the curve.
        kwargs
            Specific style options passed to ``matplotlib.lines.Line2D``.
        """
        from matplotlib.path import Path

        style = parse_style_preset(self.presets, preset, **kwargs)
        if "color" in style:
            # presume that edge color is being specified
            style.setdefault("edgecolor", style.pop("color"))
        style.setdefault("edgecolor", self.drawcolor)
        style.setdefault("fill", False)
        style.setdefault("capstyle", "round")
        style.setdefault("smoothing", 1 / 2)
        smoothing = style.pop("smoothing")
        shorten = style.pop("shorten", None)

        zorder_delta = style.pop("zorder_delta", 0.0)
        if len(coos[0]) != 2:
            style.setdefault(
                "zorder",
                mean(self._coo_to_zorder(*coo) for coo in coos) + zorder_delta,
            )
            coos = [self._3d_project(*coo) for coo in coos]
        else:
            style.setdefault("zorder", zorder_delta)
            coos = [self._2d_project(*coo) for coo in coos]

        count = len(coos)

        if shorten is not None:
            try:
                start, end = shorten
            except TypeError:
                start = end = shorten
            # shorten first segment
            _, inverse = get_rotator_and_inverse(coos[0], coos[1])
            ra = (start, 0.0)
            coos[0] = inverse(*ra)
            # shorten last segment
            forward, inverse = get_rotator_and_inverse(coos[-2], coos[-1])
            radius_value = forward(*coos[-1])[0]
            rb = (radius_value - end, 0.0)
            coos[-1] = inverse(*rb)

        if count <= 2 or smoothing == 0.0:
            path = coos
            moves = [Path.MOVETO] + [Path.LINETO] * (count - 1)
            control_pts: dict[Any, Any] = {}
        else:
            control_pts = {}
            for i in range(1, count - 1):
                control_pts[i, "l"], control_pts[i, "r"] = get_control_points(
                    coos[i - 1],
                    coos[i],
                    coos[i + 1],
                    spacing=smoothing / 2,
                )

            path = [coos[0], control_pts[1, "l"], coos[1]]
            moves = [Path.MOVETO, Path.CURVE3, Path.CURVE3]

            for i in range(1, count - 2):
                path.extend((control_pts[i, "r"], control_pts[i + 1, "l"], coos[i + 1]))
                moves.extend((Path.CURVE4, Path.CURVE4, Path.CURVE4))

            path.extend((control_pts[count - 2, "r"], coos[count - 1]))
            moves.extend((Path.CURVE3, Path.CURVE3))

        curve = mpl.patches.PathPatch(Path(path, moves), **style)
        self.ax.add_patch(curve)

        for coo in coos:
            self._adjust_lims(*coo)
        for coo in control_pts.values():
            self._adjust_lims(*coo)

    def shape(self, coos: Any, preset: Any = None, **kwargs: Any) -> Any:
        """Draw a closed shape with (sharp) corners at the given coordinates.

        Parameters
        ----------
        coos : sequence of coordinates
            The coordinates of the corners' of the shape.
        preset : str, optional
            A preset style to use for the shape.
        kwargs
            Specific style options passed to ``matplotlib.patches.PathPatch``.

        See Also
        --------
        Drawing.patch
        """
        from matplotlib.path import Path

        style = parse_style_preset(self.presets, preset, **kwargs)
        if "color" in style:
            style.setdefault("facecolor", style.pop("color"))
        style.setdefault("facecolor", self.shapecolor)
        style.setdefault("edgecolor", darken_color(style["facecolor"]))
        style.setdefault("linewidth", 1)
        style.setdefault("joinstyle", "round")
        zorder_delta = style.pop("zorder_delta", 0.0)

        if len(coos[0]) != 2:
            style.setdefault(
                "zorder",
                mean(self._coo_to_zorder(*coo) for coo in coos) + zorder_delta,
            )
            coos = [self._3d_project(*coo) for coo in coos]
        else:
            style.setdefault("zorder", zorder_delta)
            coos = [self._2d_project(*coo) for coo in coos]

        path = [coos[0]]
        moves = [Path.MOVETO]
        for coo in coos[1:]:
            path.append(coo)
            moves.append(Path.LINETO)
        path.append(coos[0])
        moves.append(Path.CLOSEPOLY)

        curve = mpl.patches.PathPatch(Path(path, moves), **style)
        self.ax.add_patch(curve)

        for coo in coos:
            self._adjust_lims(*coo)

    def rectangle(self, cooa: Any, coob: Any, preset: Any = None, **kwargs: Any) -> Any:
        style = parse_style_preset(self.presets, preset, **kwargs)
        radius = style.pop("radius", 0.25)

        forward, inverse = get_rotator_and_inverse(cooa, coob)

        # rotate both onto y=0
        xa, _ = forward(*cooa)
        xb, _ = forward(*coob)
        points = [
            (xa - radius, -radius),
            (xa - radius, +radius),
            (xb + radius, +radius),
            (xb + radius, -radius),
        ]
        points = [inverse(*coo) for coo in points]
        self.shape(points, **style)

    def patch(self, coos: Any, preset: Any = None, **kwargs: Any) -> Any:
        """Draw a closed smooth patch through given coordinates.

        Parameters
        ----------
        coos : sequence of coordinates
            The coordinates of the 'corners' of the patch, the outline is
            guaranteed to pass through these points.
        smoothing : float
            The smoothing factor, the higher the smoother. The default is
            0.5.
        preset : str, optional
            A preset style to use for the patch.
        kwargs
            Specific style options passed to ``matplotlib.patches.PathPatch``.

        See Also
        --------
        Drawing.shape, Drawing.curve
        """
        from matplotlib.path import Path

        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("linestyle", ":")
        style.setdefault("edgecolor", (0.5, 0.5, 0.5, 0.75))
        style.setdefault("facecolor", (0.5, 0.5, 0.5, 0.25))
        style.setdefault("smoothing", 1 / 2)
        smoothing = style.pop("smoothing")
        zorder_delta = style.pop("zorder_delta", -0.01)

        if len(coos[0]) != 2:
            # use min so the patch appears *just* behind the elements
            # its meant to highlight
            style.setdefault(
                "zorder",
                min(self._coo_to_zorder(*coo) for coo in coos) + zorder_delta,
            )
            coos = [self._3d_project(*coo) for coo in coos]
        else:
            style.setdefault("zorder", -0.01)
            coos = [self._2d_project(*coo) for coo in coos]

        count = len(coos)

        control_pts = {}
        for i in range(count):
            control_pts[i, "l"], control_pts[i, "r"] = get_control_points(
                coos[(i - 1) % count],
                coos[i],
                coos[(i + 1) % count],
                spacing=smoothing / 2,
            )

        path = [coos[0]]
        moves = [Path.MOVETO]
        for ia in range(count):
            ib = (ia + 1) % count
            path.append(control_pts[ia, "r"])
            path.append(control_pts[ib, "l"])
            path.append(coos[ib])
            moves.append(Path.CURVE4)
            moves.append(Path.CURVE4)
            moves.append(Path.CURVE4)

        curve = mpl.patches.PathPatch(Path(path, moves), **style)
        self.ax.add_patch(curve)

        for coo in coos:
            self._adjust_lims(*coo)
        for coo in control_pts.values():
            self._adjust_lims(*coo)

    def patch_around(self, coos: Any, *, preset: Any = None, **kwargs: Any) -> Any:
        """Draw a patch around the given coordinates, by contructing a convex
        hull around the points, optionally including an extra uniform or per
        coordinate radius.

        Parameters
        ----------
        coos : sequence[tuple[int, int]] or sequence[tuple[int, int, int]]
            The coordinates of the points to draw the patch around. If 3D, the
            coordinates will be projected onto the 2D plane, and a z-order will
            be assigned based on *min* z-order of the endpoints.
        radius : float or sequence[float], optional
            The radius of the patch around each point. If a sequence, must be
            the same length as ``coos``. Default is 0.0.
        resolution : int, optional
            The number of points to use pad around each point. Default is 12.
        preset : str, optional
            A preset style to use for the patch.
        kwargs
            Specific style options passed to ``matplotlib.patches.PathPatch``.
        """
        import numpy as np
        from scipy.spatial import ConvexHull

        style = parse_style_preset(self.presets, preset, **kwargs)
        radius = style.pop("radius", 0.0)
        resolution = style.pop("resolution", 12)
        zorder_delta = style.pop("zorder_delta", -0.01)

        if isinstance(radius, (int, float)):
            radius = [radius] * len(coos)

        if len(coos[0]) != 2:
            # use min so the patch appears *just* behind the elements
            # its meant to highlight
            style.setdefault(
                "zorder",
                min(self._coo_to_zorder(*coo) for coo in coos) + zorder_delta,
            )
            coos = [self._3d_project(*coo) for coo in coos]
        else:
            style.setdefault("zorder", zorder_delta)

        expanded_pts = []
        for coo, r in zip(coos, radius, strict=False):
            if r == 0:
                expanded_pts.append(coo)
            else:
                expanded_pts.extend(gen_points_around(coo, r, resolution))

        if len(expanded_pts) <= 3:
            # need at least 3 points to make convex hull
            boundary_pts = expanded_pts
        else:
            expanded_array = np.array(expanded_pts)
            hull = ConvexHull(expanded_array)
            boundary_pts = expanded_array[hull.vertices].tolist()

        self.patch(boundary_pts, **style)

    def patch_around_circles(
        self,
        cooa: Any,
        ra: Any,
        coob: Any,
        rb: Any,
        padding: Any = 0.2,
        pinch: Any = True,
        preset: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Draw a smooth patch around two circles.

        Parameters
        ----------
        cooa : tuple[int, int] or tuple[int, int, int]
            The coordinates of the center of the first circle. If 3D, the
            coordinates will be projected onto the 2D plane, and a z-order
            will be assigned based on average z-order of the endpoints.
        ra : int
            The radius of the first circle.
        coob : tuple[int, int] or tuple[int, int, int]
            The coordinates of the center of the second circle. If 3D, the
            coordinates will be projected onto the 2D plane, and a z-order
            will be assigned based on average z-order of the endpoints.
        rb : int
            The radius of the second circle.
        padding : float, optional
            The amount of padding to add around the circles. Default is 0.2.
        pinch : bool or float, optional
            If or how much to pinch the patch in between the circles.
            Default is to match the padding.
        preset : str, optional
            A preset style to use for the patch.
        kwargs
            Specific style options passed to ``matplotlib.patches.PathPatch``.

        See Also
        --------
        Drawing.patch
        """
        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("smoothing", 1.0)
        zorder_delta = style.pop("zorder_delta", -0.01)

        if pinch is True:
            pinch = 1 - padding

        if len(cooa) != 2:
            style.setdefault(
                "zorder",
                min(self._coo_to_zorder(*coo) for coo in [cooa, coob]) + zorder_delta,
            )
            cooa = self._3d_project(*cooa)
            coob = self._3d_project(*coob)
        else:
            style.setdefault("zorder", zorder_delta)
            cooa = self._2d_project(*cooa)
            coob = self._2d_project(*coob)

        forward, inverse = get_rotator_and_inverse(cooa, coob)
        xb = forward(*coob)[0]
        rl = (1 + padding) * ra
        rr = (1 + padding) * rb
        rcoos = [
            # left loop
            (0, -rl),
            (-rl * 2**-0.5, -rl * 2**-0.5),
            (-rl, 0),
            (-rl * 2**-0.5, +rl * 2**-0.5),
            (0, +rl),
            # above pinch point
            (xb / 2, (1 - float(pinch)) * (ra + rb)),
            # right loop
            (xb, +rr),
            (xb + rr * 2**-0.5, +rr * 2**-0.5),
            (xb + rr, 0),
            (xb + rr * 2**-0.5, -rr * 2**-0.5),
            (xb, -rr),
            # below pinch point
            (xb / 2, (float(pinch) - 1) * (ra + rb)),
        ]

        pcoos = [inverse(*rcoo) for rcoo in rcoos]
        self.patch(pcoos, preset=preset, **style)

    def savefig(self, fname: Any, dpi: Any = 300, bbox_inches: Any = "tight") -> Any:
        figure = (
            self.fig
            if isinstance(self.fig, mpl.figure.Figure)
            else self.fig.get_figure(root=True)
        )
        figure.savefig(fname, dpi=dpi, bbox_inches=bbox_inches)


__all__ = [
    "parse_style_preset",
    "simple_scale",
    "axonometric_project",
    "coo_to_zorder",
    "get_color",
    "mod_sat",
    "auto_colors",
    "darken_color",
    "average_color",
    "jitter_color",
    "set_coloring_seed",
    "hash_to_nvalues",
    "hash_to_color",
    "mean",
    "distance",
    "get_angle",
    "get_rotator_and_inverse",
    "get_control_points",
    "gen_points_around",
    "get_wong_color",
    "Drawing",
]
