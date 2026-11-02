"""
The paper's figure on the released model as a usable output, in the style of
scripts/Analysis/paper_style.py:
- a, b: the worked example, two hypothetical patients with the same aMAP score
  (scripts/Analysis/Extract_glassbox.py, vignettes.csv): each feature group's
  contribution to the log-odds of HCC and of death or transplant against
  event-free; c: their class probabilities and recalibrated 12-month HCC risk;
- d: calibration of the released recalibration at laboratory visits, 12 and 24
  months (src/train_final.py, visits_calibration.csv);
- e, f: cumulative incidence of HCC and of death or transplant by the EBM's
  predicted class at the aMAP landmark (src/run_score_comparison.py).
Prints the numbers the legend quotes.

    pixi run python scripts/Analysis/Plot_paper_deploy.py
"""

# %%
import argparse
import pathlib

import numpy as np
import pandas as pd
import paper_style as ps
from matplotlib.patches import Patch
from Plot_score_comparison import band, calibration_points

ps.use()

ORDER = [
    "AFP",
    "Platelets",
    "Albumin",
    "Bilirubin",
    "PT",
    "Age",
    "Sex",
    "Diagnoses",
    "Other tests",
]


def contributions(ax, v, name, xlim):
    """Horizontal bars: the feature groups' contributions for one patient."""
    c = v[v["vignette"] == name].set_index("item")
    groups = [g for g in c.index if g in ORDER or g in ("MPV", "AST", "ALT")]
    rows = c.loc[groups, ["hcc", "death"]]
    other = rows.loc[[g for g in groups if g in ("MPV", "AST", "ALT")]].sum()
    rows = rows.drop([g for g in groups if g in ("MPV", "AST", "ALT")])
    rows.loc["Other tests"] = other
    rows = rows.reindex([g for g in ORDER if g in rows.index])
    y = np.arange(len(rows))[::-1]
    for dy, (col, outcome) in zip(
        (0.18, -0.18), (("hcc", "HCC"), ("death", "Death")), strict=True
    ):
        ax.barh(y + dy, rows[col], height=0.34, color=ps.OUTCOME[outcome])
    inputs = {
        k.removeprefix("input "): val
        for k, val in c["hcc"].items()
        if k.startswith("input ")
    }
    label = [f"{g} ({inputs[g]:g})" if g in inputs else g for g in rows.index]
    ax.set_yticks(y, label)
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, color="black", lw=0.4)
    ax.set_xlim(*xlim)
    ax.set_xlabel("Log-odds contribution vs event-free")


def probabilities(ax, v, names):
    """Stacked class probabilities of each patient, with the recalibrated risk."""
    for x, name in enumerate(names):
        c = v[v["vignette"] == name].set_index("item")["hcc"]
        bottom = 0
        for item, outcome in (
            ("P(HCC)", "HCC"),
            ("P(death or transplant)", "Death"),
            ("P(event-free)", "Event-free"),
        ):
            ax.bar(x, c[item], 0.55, bottom=bottom, color=ps.OUTCOME[outcome])
            bottom += c[item]
        ax.text(
            x,
            1.02,
            f"{c['12-month HCC risk (recalibrated)']:.1%}",
            ha="center",
            va="bottom",
            fontsize=6,
        )
    ax.set_xticks(
        range(len(names)), [n.replace(" profile", "\nprofile") for n in names]
    )
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_ylabel("EBM class probability")


def visit_calibration(ax, cal):
    top = 0
    for h, mfc in ((12, "black"), (24, "white")):
        pts = calibration_points(cal, "ebm_released", h)
        ax.errorbar(
            pts["predicted_decile"],
            pts["observed_freq"],
            yerr=[
                pts["observed_freq"] - pts["lower_ci"],
                pts["upper_ci"] - pts["observed_freq"],
            ],
            color="black",
            marker="o",
            mfc=mfc,
            lw=0.6,
            label=f"{h} months",
        )
        top = max(top, pts["predicted_decile"].max(), pts["upper_ci"].max())
    ax.plot([0, top * 1.05], [0, top * 1.05], color="black", lw=0.5, ls=":")
    ax.set_xlim(0, top * 1.05)
    ax.set_ylim(0, top * 1.05)
    ax.set_xlabel("Predicted risk of HCC\n(visit-based recalibration)")
    ax.set_ylabel("Observed risk at laboratory visits")
    ax.legend(loc="upper left")


def class_cif(ax, cif, groups, col, ylabel, legend):
    c = cif[(cif["washout"] == 0) & (cif["stratification"] == "ebm_class")]
    g = groups[(groups["washout"] == 0) & (groups["stratification"] == "ebm_class")]
    for lab in ("HCC", "Death", "Event-free"):
        med, lo, hi = band(c[c["group"] == lab], "month", col)
        n = int(g.loc[g["group"] == lab, "n"].median())
        name = {
            "HCC": "Predicted HCC",
            "Death": "Predicted death or transplant",
            "Event-free": "Predicted event-free",
        }[lab]
        ax.step(
            med.index,
            med,
            where="post",
            color=ps.OUTCOME[lab],
            label=f"{name} (n = {n:,})",
        )
        ax.fill_between(
            med.index,
            lo,
            hi,
            step="post",
            color=ps.OUTCOME[lab],
            alpha=ps.BAND_ALPHA,
            lw=0,
        )
    long = int(c["month"].max())
    ax.set_xlim(0, long)
    ax.set_xticks(range(0, long + 1, 12))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Months since landmark")
    ax.set_ylabel(ylabel)
    if legend:
        ax.legend(loc="upper left")


def main(sc, fm, gb, out):
    v = pd.read_csv(gb / "vignettes.csv")
    names = list(dict.fromkeys(v["vignette"]))
    fig = ps.figure(108)
    # Top: the worked example; bottom, wider: calibration and triage
    gs = fig.add_gridspec(2, 1)
    top = gs[0].subgridspec(1, 3, width_ratios=[1, 1, 0.8])
    bottom = gs[1].subgridspec(1, 3)
    contrib = v[v["item"].isin(ORDER + ["MPV", "AST", "ALT"])]
    span = max(contrib["hcc"].abs().max(), contrib["death"].abs().max()) * 1.1
    axes = [fig.add_subplot(top[k]) for k in range(3)]
    for ax, name in zip(axes[:2], names, strict=True):
        contributions(ax, v, name, (-span, span))
    # One legend for the whole figure, in a single line above it: the
    # outcomes in a-c and the predicted classes in e-f share the colours
    fig.legend(
        handles=[
            Patch(color=ps.OUTCOME["HCC"], label="HCC"),
            Patch(color=ps.OUTCOME["Death"], label="Death or transplant"),
            Patch(color=ps.OUTCOME["Event-free"], label="Event-free"),
        ],
        loc="outside upper center",
        ncol=3,
    )
    probabilities(axes[2], v, names)
    cal = pd.read_csv(fm / "visits_calibration.csv")
    axes += [fig.add_subplot(bottom[k]) for k in range(3)]
    visit_calibration(axes[3], cal)
    cif = pd.read_csv(sc / "aMAP_risk_score_cif.csv")
    groups = pd.read_csv(sc / "aMAP_risk_score_groups.csv")
    class_cif(axes[4], cif, groups, "cif_hcc", "Cumulative incidence of HCC", False)
    class_cif(
        axes[5],
        cif,
        groups,
        "cif_death",
        "Cumulative incidence\nof death or transplant",
        False,
    )
    for ax, letter in zip(axes, "abcdef", strict=True):
        ps.letter(ax, letter, dx_mm=-16 if letter in "ab" else -7)
    ps.save(fig, out, "fig_deploy")

    # Numbers for the legend
    print(v[~v["item"].isin(ORDER + ["MPV", "AST", "ALT"])].to_string(index=False))
    gray = pd.read_csv(sc / "aMAP_risk_score_gray.csv")
    gray = gray[(gray["washout"] == 0) & (gray["stratification"] == "ebm_class")]
    for cause, p in gray.groupby("cause")["pvalue"]:
        print(
            f"Gray's test, predicted class, cause {cause}: median p {p.median():.1e}, max {p.max():.1e}"
        )
    released = pd.read_csv(fm / "visits_released.csv")
    print(released.groupby("horizon")[["oe", "slope"]].median().round(3))
    long = cif["month"].max()
    end = cif[
        (cif["washout"] == 0)
        & (cif["stratification"] == "ebm_class")
        & (cif["month"] == long)
    ]
    print(end.groupby("group")[["cif_hcc", "cif_death"]].median().round(3))


# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--score-comparison",
        type=pathlib.Path,
        default=pathlib.Path("remote_results/score_comparison"),
    )
    parser.add_argument(
        "--final-model",
        type=pathlib.Path,
        default=pathlib.Path("remote_results/final_model"),
    )
    parser.add_argument(
        "--glassbox", type=pathlib.Path, default=pathlib.Path("remote_results/glassbox")
    )
    parser.add_argument(
        "--output", type=pathlib.Path, default=pathlib.Path(".local/figures")
    )
    args = parser.parse_args()
    main(args.score_comparison, args.final_model, args.glassbox, args.output)
