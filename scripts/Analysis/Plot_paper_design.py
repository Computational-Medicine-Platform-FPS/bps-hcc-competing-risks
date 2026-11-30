"""
The paper's design figure, in the style of scripts/Analysis/paper_style.py:
- a: the two designs on one time axis, drawn from params.yaml: development
  (history window, prediction date, outcome window) and the comparison with
  the scores (history window, landmark, follow-up with the washout);
- b: the flow of patients, from the counts of
  scripts/Analysis/Flow_counts.py (Figure1_flow_counts.csv; counts
  under 10 shown as "<10");
- c: how the released model turns features into an absolute risk, with the
  reference model's shape functions as sparklines when the glass-box
  aggregates are there (scripts/Analysis/Extract_glassbox.py).

    pixi run python scripts/Analysis/Plot_paper_design.py
"""

import argparse
import pathlib

import pandas as pd
import paper_style as ps
import yaml
from matplotlib.patches import FancyBboxPatch

ps.use()

GREY = "#E6E6E6"
EDGE = "#4D4D4D"


def fmt(n):
    return "<10" if n < 10 else f"{n:,}"


def box(ax, x, y, w, h, text, fc="white", bold=False, ha="center", **kw):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="square,pad=0",
            fc=fc,
            ec=EDGE,
            lw=0.5,
            transform=ax.transAxes,
            clip_on=False,
        )
    )
    tx = x + w / 2 if ha == "center" else x + 0.015
    ax.text(
        tx,
        y + h / 2,
        text,
        ha=ha,
        va="center",
        transform=ax.transAxes,
        fontweight="bold" if bold else "normal",
        **kw,
    )


def arrow(ax, x0, y0, x1, y1):
    ax.annotate(
        "",
        (x1, y1),
        (x0, y0),
        xycoords="axes fraction",
        arrowprops={
            "arrowstyle": "-|>",
            "lw": 0.5,
            "color": EDGE,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 6,
        },
    )


def timeline(ax, params):
    """Months relative to the prediction date (development) or the landmark
    (comparison), both lanes from the parameters."""
    history = params["set_history_params"]["history"] / 365 * 12
    horizon = params["set_history_params"]["horizon"] / 365 * 12
    sc = params["score_comparison_params"]
    follow = max(sc["horizons_months"])
    washout = max(sc["washout_months"])
    lanes = {
        "Development\n(outcome-anchored)": [
            (-history, 0, GREY, "Features: 12 months of records"),
            (
                0,
                horizon,
                ps.OUTCOME["HCC"] + "33",
                "Outcome: HCC, death\nor transplant, event-free",
            ),
        ],
        "Evaluation\n(routine encounters)": [
            (-history, 0, GREY, "Features: 12 months of records"),
            (0, washout, "#FFFFFF", "Washout"),
            (
                washout,
                follow,
                ps.OUTCOME["Death"] + "22",
                "Follow-up: HCC, death or transplant (competing),\ncensoring at 31 Dec 2024",
            ),
        ],
    }
    for k, (lane, spans) in enumerate(lanes.items()):
        y = 1 - k
        for x0, x1, fc, text in spans:
            ax.barh(y, x1 - x0, left=x0, height=0.5, color=fc, edgecolor=EDGE, lw=0.5)
            washout_span = fc == "#FFFFFF"
            if washout_span:  # light hatching, so the label stays legible
                ax.barh(
                    y,
                    x1 - x0,
                    left=x0,
                    height=0.5,
                    color="none",
                    edgecolor="#BBBBBB",
                    lw=0,
                    hatch="////",
                )
            ax.text(
                (x0 + x1) / 2,
                y,
                text,
                ha="center",
                va="center",
                fontsize=5.5,
                bbox={"fc": "white", "ec": "none", "pad": 0.5}
                if washout_span
                else None,
            )
        ax.text(-history - 1.5, y, lane, ha="right", va="center", fontsize=6)
    ax.plot([0, 0], [-0.5, 1.35], color="black", lw=0.8)
    ax.text(0, 1.4, "Prediction date or landmark", ha="center", va="bottom", fontsize=6)
    ax.set_ylim(-0.5, 1.75)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-history, follow)
    ax.set_xticks([-history, 0, 6, horizon, 24, follow])
    ax.set_xlabel(
        "Months from the prediction date (development) or the landmark (evaluation)"
    )


def flow(ax, counts):
    c = dict(zip(counts["step"], counts["patients"], strict=True))
    excl1 = [
        (k.removeprefix("Excluded: "), v)
        for k, v in c.items()
        if k.startswith("Excluded:")
        and "study period" not in k
        and "prediction date" not in k
        and v > 0
    ]
    short = {
        "without a cirrhosis record (ICD-10-CM or ICD-9-CM)": "no cirrhosis record",
        "with HCC within 6 months of the cirrhosis record": "HCC within 6 months of cirrhosis",
        "with a pregnancy-related record": "pregnancy-related record",
        "under 18 at the cirrhosis record, or undated transplant": "under 18, or undated transplant",
    }
    n_final = c["Analytical cohort"]
    ax.set_axis_off()
    xm, wm, xs, ws = 0.0, 0.32, 0.38, 0.62
    main = [
        (0.90, "Raw extract", c["Raw extract"]),
        (0.58, "Adults with cirrhosis", c["Cohort with cirrhosis"]),
        (0.30, "Development set", n_final),
    ]
    for y, name, n in main:
        box(ax, xm, y - 0.04, wm, 0.08, f"{name}\n{n:,}", bold=False)
    for (y0, _, _), (y1, _, _) in zip(main[:-1], main[1:], strict=True):
        arrow(ax, xm + wm / 2, y0 - 0.04, xm + wm / 2, y1 + 0.04)
    groups = [
        (0.74, ["Excluded"] + [f"{fmt(v)} {short.get(k, k)}" for k, v in excl1]),
        (
            0.44,
            [
                "Excluded",
                f"{fmt(c['Excluded: HCC, death or transplant before the study period'])} HCC, death or transplant before 2021",
                f"{fmt(c['Excluded: not eligible at a prediction date'])} not eligible at any prediction date",
            ],
        ),
    ]
    for y, lines in groups:
        h = 0.035 * len(lines)
        box(ax, xs, y - h / 2, ws, h, "\n".join(lines), ha="left", fontsize=5.5)
        arrow(ax, xm + wm / 2, y, xs, y)
    outcomes = [
        (0.16, f"{fmt(c['HCC'])} ({100 * c['HCC'] / n_final:.1f}%) HCC"),
        (
            0.07,
            f"{fmt(c['Death or transplant without HCC'])} ({100 * c['Death or transplant without HCC'] / n_final:.1f}%) death or transplant\n"
            f"without HCC (death {fmt(c['  death'])}, transplant {fmt(c['  liver transplant'])})",
        ),
        (
            -0.04,
            f"{fmt(c['Event-free'])} ({100 * c['Event-free'] / n_final:.1f}%) event-free",
        ),
    ]
    ax.plot(
        [xm + wm / 2] * 2,
        [0.26, -0.04],
        color=EDGE,
        lw=0.5,
        transform=ax.transAxes,
        clip_on=False,
    )
    for y, text in outcomes:
        h = 0.07 if "\n" in text else 0.045
        box(ax, xs, y - h / 2, ws, h, text, ha="left", fontsize=5.5)
        arrow(ax, xm + wm / 2, y, xs, y)
    ax.text(
        xs,
        0.215,
        "Within 12 months of the prediction date",
        fontsize=5.5,
        style="italic",
        transform=ax.transAxes,
    )


def schematic(fig, cell, curves, n_features):
    """Features -> shape functions -> softmax -> recalibration -> risk.

    n_features is the released model's count (glass-box model_size.csv): age,
    sex, the diagnosis groups and 8 tests x 5 statistics, so the diagnosis
    groups are what is left after the other 42.
    """
    n_groups = n_features - 2 - 8 * 5
    sub = cell.subgridspec(1, 1)
    ax = fig.add_subplot(sub[0])
    ax.set_axis_off()
    # (centre, height, text); the second box holds the sparklines
    steps = [
        (
            0.92,
            0.12,
            f"{n_features} features\nage, sex, {n_groups} diagnosis groups,\n8 tests × 5 statistics (12 months)",
        ),
        (0.64, 0.26, "One shape function per feature\nand outcome, no interactions"),
        (0.37, 0.09, "Sum and softmax\nP(event-free), P(HCC), P(death or transplant)"),
        (
            0.17,
            0.09,
            "Fine–Gray recalibration at laboratory visits\nlog-odds of HCC and of death vs event-free",
        ),
        (-0.01, 0.07, "Risk of HCC by 6, 12, 24, 36 months"),
    ]
    for k, (y, h, text) in enumerate(steps):
        last = k == len(steps) - 1
        box(ax, 0.02, y - h / 2, 0.96, h, "", fc=GREY if last else "white")
        ty = y + h / 2 - 0.045 if k == 1 else y
        ax.text(
            0.5,
            ty,
            text,
            ha="center",
            va="center",
            fontsize=5.5,
            transform=ax.transAxes,
        )
        if not last:
            ny, nh, _ = steps[k + 1]
            arrow(ax, 0.5, y - h / 2, 0.5, ny + nh / 2)
    if curves is None:
        return ax
    # Sparklines: the reference model's AFP, albumin and bilirubin contrasts
    for k, var in enumerate(["AFP", "Albumin", "Bilirubin"]):
        ins = ax.inset_axes([0.07 + k * 0.31, 0.55, 0.25, 0.1])
        for contrast, outcome in (("hcc", "HCC"), ("death", "Death")):
            c = curves[
                (curves["model"] == "ternary")
                & (curves["variable"] == var)
                & (curves["statistic"] == "median")
                & (curves["contrast"] == contrast)
            ]
            ins.step(c["x"], c["mean"], where="mid", color=ps.OUTCOME[outcome], lw=0.6)
        ins.axhline(0, color="black", lw=0.3)
        ins.set_xticks([])
        ins.set_yticks([])
        ins.spines["left"].set_visible(False)
        ins.set_xlabel(var, fontsize=5, labelpad=1)
    return ax


def main(counts_path, glassbox, out):
    params = yaml.safe_load(open("params.yaml"))
    counts = pd.read_csv(counts_path)
    curves_path = glassbox / "curves.csv"
    curves = pd.read_csv(curves_path) if curves_path.exists() else None
    # The feature count comes from the model, never typed in: it was 110 once
    size = pd.read_csv(glassbox / "model_size.csv").set_index("item")["value"]
    n_features = int(size["features"])
    fig = ps.figure(170)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.3, 1], width_ratios=[1.45, 1])
    ax = fig.add_subplot(gs[0, :])
    timeline(ax, params)
    ps.letter(ax, "a", dx_mm=-30)
    ax = fig.add_subplot(gs[1, 0])
    flow(ax, counts)
    ps.letter(ax, "b", dx_mm=-2)
    ax = schematic(fig, gs[1, 1], curves, n_features)
    ps.letter(ax, "c", dx_mm=-2)
    ps.save(fig, out, "fig_design")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--counts",
        type=pathlib.Path,
        default=pathlib.Path("remote_results/paper/Figure1_flow_counts.csv"),
    )
    parser.add_argument(
        "--glassbox", type=pathlib.Path, default=pathlib.Path("remote_results/glassbox")
    )
    parser.add_argument(
        "--output", type=pathlib.Path, default=pathlib.Path(".local/figures")
    )
    args = parser.parse_args()
    main(args.counts, args.glassbox, args.output)
