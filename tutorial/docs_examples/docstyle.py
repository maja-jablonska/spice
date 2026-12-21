"""Shared look for the static figures in ``docs/img``.

Every companion notebook in this folder saves its documentation figures through
:func:`save_doc_fig`, which renders the figure twice (light and dark theme) with
the same palette and typography as the animated gallery in
``tutorial/showcase`` (see ``tutorial/showcase/common.py``), so static and
animated figures read as one set. PNGs are saved with a transparent background,
so they sit directly on the Furo page colour in either mode.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

DOCS_IMG = Path(__file__).resolve().parents[2] / "docs" / "img"

# Same values as tutorial/showcase/common.py THEMES (the dataviz reference palette:
# categorical slots blue, orange, aqua, red validate all-pairs in both modes).
# ``diverging``: two hues around a neutral that matches the page lightness, so
# near-zero regions recede instead of glowing (RdBu's white midpoint is fine on
# a light page but becomes a white block on a dark one).
# ``mesh_edge``: faint facet outline for 3D stars, so a dark-coloured star keeps
# its silhouette on the dark page.
THEMES = {
    "light": dict(fg="#0b0b0b", muted="#52514e", grid="#e2e1dc",
                  series=["#2a78d6", "#eb6834", "#1baf7a", "#e34948"],
                  diverging="RdBu_r", mesh_edge=(1, 1, 1, 0.18)),
    "dark": dict(fg="#f0efec", muted="#c3c2b7", grid="#3a3a37",
                 series=["#3987e5", "#d95926", "#199e70", "#e66767"],
                 diverging="cmr.iceburn", mesh_edge=(1, 1, 1, 0.14)),
}
_current_mode = "light"


def diverging_cmap() -> str:
    """Diverging colormap for the theme being rendered (use inside ``make_fig``)."""
    import cmasher  # noqa: F401  (registers the cmr.* colormaps)
    return THEMES[_current_mode]["diverging"]


def theme_rc(mode: str) -> dict:
    t = THEMES[mode]
    return {
        "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
        "savefig.transparent": True,
        "text.color": t["fg"], "axes.labelcolor": t["fg"], "axes.titlecolor": t["fg"],
        "axes.edgecolor": t["muted"], "xtick.color": t["muted"], "ytick.color": t["muted"],
        "xtick.labelcolor": t["muted"], "ytick.labelcolor": t["muted"],
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.visible": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": t["grid"], "grid.linewidth": 0.6,
        "axes.prop_cycle": cycler(color=t["series"]),
        "lines.linewidth": 1.8, "lines.markersize": 5,
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "axes.titleweight": "normal", "axes.titlepad": 8, "axes.titlelocation": "left",
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "legend.frameon": False, "legend.fontsize": 9.5, "legend.handlelength": 1.6,
    }


@contextmanager
def doc_theme(mode: str = "light"):
    """Context manager applying the docs theme (``"light"`` or ``"dark"``)."""
    global _current_mode
    previous, _current_mode = _current_mode, mode
    try:
        with plt.style.context("default"), mpl.rc_context(theme_rc(mode)):
            yield THEMES[mode]
    finally:
        _current_mode = previous


# The default observer sits on +z (``los_vector = [0, 0, -1]``), so matplotlib's
# stock camera (elev 30 deg) shows the observer-facing hemisphere edge-on, at the
# top of the sphere. Tipping the camera towards +z puts it in view.
VIEW_3D = (55.0, -60.0)
ZOOM_3D = 1.45


def _tidy_3d(ax, t, view=VIEW_3D):
    """Present a star, not a box: hide the mplot3d panes/axes (the colourbar and the
    LOS / rotation-axis arrows drawn by ``spice.plots.plot_3D`` carry the frame),
    and recolour those arrows to the theme."""
    if view is not None:
        ax.view_init(elev=view[0], azim=view[1])
    ax.set_axis_off()
    # The hidden +/-1.5 R box still sets the projection scale; zoom so the star,
    # not the empty box, fills the panel.
    ax.set_box_aspect((1, 1, 1), zoom=ZOOM_3D)
    for coll in ax.collections:
        label = coll.get_label()
        if isinstance(coll, Poly3DCollection):
            coll.set_edgecolor(t["mesh_edge"])
            coll.set_linewidth(0.3)
        elif label == "LOS vector":
            coll.set_color(t["series"][1])
            coll.set_linewidth(2.2)
        elif label == "Rotation axis":
            coll.set_color(t["fg"])
            coll.set_linewidth(2.2)
    if ax.get_legend() is not None:
        handles, labels = ax.get_legend_handles_labels()
        loc = ax.get_legend()._loc
        ax.legend(handles, labels, loc=loc, frameon=False, fontsize=9.5)
    ax.title.set_color(t["fg"])


def tidy_figure(fig, t, view3d=VIEW_3D):
    """Apply theme touches that rcParams cannot reach (3D panes, colourbars)."""
    for ax in fig.axes:
        if ax.name == "3d":
            _tidy_3d(ax, t, view3d)
        elif ax.get_label() == "<colorbar>":
            ax.tick_params(colors=t["muted"], labelsize=9, length=2.5, width=0.6)
            for s in ax.spines.values():
                s.set_visible(False)
            for lab in (ax.yaxis.label, ax.xaxis.label):
                lab.set_color(t["fg"])
                lab.set_fontsize(10.5)
        else:
            leg = ax.get_legend()
            if leg is not None:
                leg.set_frame_on(False)
                for txt in leg.get_texts():
                    txt.set_color(t["fg"])


def save_doc_fig(name: str, make_fig, dpi: int = 150, out_dir: Path | None = None,
                 view3d=VIEW_3D):
    """Render ``make_fig()`` in the light and dark docs themes and save
    ``<name>.png`` / ``<name>_dark.png`` into ``docs/img``.

    ``view3d`` is the (elev, azim) camera for any 3D axes; ``None`` keeps the
    camera ``make_fig`` set."""
    out_dir = Path(out_dir) if out_dir is not None else DOCS_IMG
    for mode, suffix in (("light", ""), ("dark", "_dark")):
        with doc_theme(mode) as t:
            fig = make_fig()
            tidy_figure(fig, t, view3d)
            fig.savefig(out_dir / f"{name}{suffix}.png", dpi=dpi, bbox_inches="tight",
                        transparent=True)
            plt.close(fig)
    print(f"saved {name}.png / {name}_dark.png")
