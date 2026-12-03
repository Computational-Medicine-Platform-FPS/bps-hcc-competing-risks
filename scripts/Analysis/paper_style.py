"""
Shared style of the paper's figures.

Figures are drawn at their printed size, 160 mm wide (the text width of A4
with 25 mm margins and of US Letter with 1-inch margins), so the font sizes
below are the sizes on the page. Colour says which outcome (Okabe-Ito palette,
safe for colour-blind readers); grey level and line style say which model.
Images carry panel letters, axes, legends and data labels only: titles,
captions and footnotes live in the manuscript.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.transforms import ScaledTranslation

MM = 1 / 25.4  # inches per millimetre
WIDTH = 160 * MM
MAX_HEIGHT = 210 * MM

OUTCOME = {"HCC": "#D55E00", "Death": "#0072B2", "Event-free": "#BBBBBB"}
OUTCOME_LABEL = {
    "HCC": "HCC",
    "Death": "Death or transplant",
    "Event-free": "Event-free",
}
# The reference model in black, its binary variant dashed, the scores in grey.
MODEL = {
    "ebm": {"color": "black", "ls": "-"},
    "binary": {"color": "black", "ls": "--"},
    "score": {"color": "#8C8C8C", "ls": "-"},
}
BAND_ALPHA = 0.18


def use():
    """Apply the paper's rcParams (call once, before creating figures)."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = [f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in installed]
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": family,
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "legend.borderaxespad": 0.3,
            "axes.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "lines.linewidth": 0.8,
            "lines.markersize": 2.5,
            "patch.linewidth": 0.5,
            "errorbar.capsize": 1.2,
            "pdf.fonttype": 42,  # TrueType: text stays editable in the PDF
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.dpi": 150,
            "savefig.dpi": 600,
        }
    )


def figure(height_mm, width_mm=160, **kwargs):
    """A figure of the printed size, laid out by constrained layout."""
    assert height_mm <= MAX_HEIGHT / MM, f"taller than {MAX_HEIGHT / MM:.0f} mm"
    fig = plt.figure(
        figsize=(width_mm * MM, height_mm * MM), layout="constrained", **kwargs
    )
    fig.get_layout_engine().set(
        w_pad=1.5 * MM, h_pad=1.5 * MM, wspace=0.04, hspace=0.04
    )
    return fig


def letter(ax, s, dx_mm=-7.0, dy_mm=1.5):
    """Bold lowercase panel letter at the top left of the axes, offset in
    millimetres so every panel's letter sits the same distance from its axes."""
    offset = ScaledTranslation(dx_mm * MM, dy_mm * MM, ax.figure.dpi_scale_trans)
    ax.text(
        0,
        1,
        s,
        transform=ax.transAxes + offset,
        fontsize=8,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def save(fig, out, name):
    """Vector PDF and 600 dpi PNG, at the drawn size (no tight cropping). The
    PDF carries no creation date, so the same figure is the same file."""
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
