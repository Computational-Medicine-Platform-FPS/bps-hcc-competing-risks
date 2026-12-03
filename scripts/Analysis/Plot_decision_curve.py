"""
Paper figure and table for the decision curves of src/decision_curve.py.

Reads its aggregate outputs and writes, in the style of
scripts/Analysis/paper_style.py:
- ed_decision_curve.png/.pdf: one row per score. Left, net benefit at 12
  months of flagging the patients whose recalibrated risk reaches each
  threshold, for the EBM, the score and flagging everyone. Right, who is
  flagged at a few thresholds, per 1,000 patients: HCC by 12 months, death or
  transplant first, and neither.
- ed_decision_curve_washout.png/.pdf: the same after the 6-month washout.
- decision_curve_table.csv/.md: the companion table, both scores, with and
  without the washout.
The EBM is the one recalibrated like the score (cross-fitted Fine-Gray at the
landmark), so both are compared on the same footing.

Curves and bars are medians over the 20 CV repeats; bands span the min-max over
repeats, i.e. variability from model training.

    pixi run python scripts/Analysis/Plot_decision_curve.py \
        --input remote_results/decision_curve --output .local/figures
"""

import argparse
import pathlib

import pandas as pd
import paper_style as ps
from matplotlib.patches import Patch

ps.use()

SCORES = {"aMAP_risk_score": "aMAP", "toronto_score": "THRI"}
HORIZON = 12.0
# Thresholds of the bars and the table: around the 1.5% a year at which
# surveillance in cirrhosis is deemed cost-effective, up to where the scores
# stop flagging anyone.
SHOWN = [0.01, 0.015, 0.02, 0.03, 0.05]
# The curves stop where the scores flag almost no one; beyond, only the EBM's
# tail remains.
MAX_THRESHOLD = 0.05
NEITHER = "#E8E8E8"


def read(src, score, washout=0):
    """The score's decision curve at HORIZON for one washout, per 1,000
    patients."""
    d = pd.read_csv(src / f"{score}_decision_curve.csv")
    d = d[(d["horizon"] == HORIZON) & (d["washout"] == washout)].copy()
    for c in ["net_benefit", "frac_flagged", "hcc_flagged", "death_flagged"]:
        d[c] *= 1000
    return d


def panel_curve(ax, d, label):
    """Net benefit against the threshold of the EBM, the score and treat-all,
    with flagging no one at zero, up to MAX_THRESHOLD."""
    d = d[d["threshold"] <= MAX_THRESHOLD]
    styles = {
        "ebm": ("EBM", ps.MODEL["ebm"]),
        "score": (label, ps.MODEL["score"]),
        "treat_all": ("Everyone", {"color": "#8C8C8C", "ls": ":"}),
    }
    for marker, (name, st) in styles.items():
        g = d[d["marker"] == marker].groupby("threshold")["net_benefit"]
        x = g.median().index * 100
        ax.plot(x, g.median(), color=st["color"], ls=st["ls"], label=name)
        ax.fill_between(
            x, g.min(), g.max(), color=st["color"], alpha=ps.BAND_ALPHA, lw=0
        )
    ax.axhline(0, color="black", lw=0.4)
    top = d.loc[d["marker"] != "treat_all", "net_benefit"].max()
    ax.set_ylim(-0.15 * top, 1.1 * top)
    ax.set_xlim(d["threshold"].min() * 100, d["threshold"].max() * 100)
    ax.set_xlabel(f"Threshold: risk of HCC by {HORIZON:g} months (%)")
    ax.set_ylabel("Net benefit per 1,000 patients")
    ax.legend(loc="upper right")


def panel_flagged(ax, d, label):
    """Patients flagged per 1,000 at each SHOWN threshold, the score's bar
    hatched beside the EBM's, split into HCC by HORIZON, death or transplant
    first, and neither."""
    med = (
        d[d["marker"].isin(["score", "ebm"])]
        .groupby(["threshold", "marker"])[
            ["frac_flagged", "hcc_flagged", "death_flagged"]
        ]
        .median()
    )
    width = 0.38
    for i, pt in enumerate(SHOWN):
        for k, marker in enumerate(["score", "ebm"]):
            m = med.loc[(pt, marker)]
            parts = [
                (m["hcc_flagged"], ps.OUTCOME["HCC"]),
                (m["death_flagged"], ps.OUTCOME["Death"]),
                (m["frac_flagged"] - m["hcc_flagged"] - m["death_flagged"], NEITHER),
            ]
            x = i + (k - 0.5) * width
            bottom = 0.0
            for height, color in parts:
                ax.bar(
                    x,
                    height,
                    width,
                    bottom=bottom,
                    color=color,
                    hatch="////" if marker == "score" else None,
                    edgecolor="white",
                    lw=0,
                )
                bottom += height
            ax.annotate(
                f"{bottom:.0f}",
                (x, bottom),
                xytext=(0, 1),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=5,
            )
    ax.set_xticks(range(len(SHOWN)), [f"{pt * 100:g}%" for pt in SHOWN])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Flagged per 1,000 patients")
    ax.set_ylim(0, med["frac_flagged"].max() * 1.15)
    ax.legend(
        handles=[
            Patch(facecolor="white", edgecolor="#555555", hatch="////", label=label),
            Patch(facecolor="white", edgecolor="#555555", label="EBM"),
            Patch(color=ps.OUTCOME["HCC"], label=f"HCC by {HORIZON:g} months"),
            Patch(color=ps.OUTCOME["Death"], label="Death or transplant first"),
            Patch(color=NEITHER, label="Neither"),
        ],
        loc="upper right",
    )


def one(x):
    """x to one decimal, without the "-0.0" a small negative value rounds to."""
    s = f"{x:.1f}"
    return "0.0" if s == "-0.0" else s


def fmt(g):
    """Median [min, max] over repeats of one column."""
    return f"{one(g.median())} [{one(g.min())}, {one(g.max())}]"


def table_rows(src, score, label):
    """One row per washout and SHOWN threshold: net benefit of each marker, and
    who each marker flags, per 1,000 patients."""
    rows = []
    for washout in (0, 6):
        d = read(src, score, washout)
        for pt in SHOWN:
            at = d[d["threshold"] == pt]
            by = {m: g for m, g in at.groupby("marker")}
            row = {
                "Score": label,
                "Washout (months)": washout,
                "Threshold": f"{pt * 100:g}%",
                "Net benefit, EBM": fmt(by["ebm"]["net_benefit"]),
                "Net benefit, score": fmt(by["score"]["net_benefit"]),
                "Net benefit, everyone": fmt(by["treat_all"]["net_benefit"]),
            }
            for m, name in (("ebm", "EBM"), ("score", "score")):
                g = by[m][["frac_flagged", "hcc_flagged", "death_flagged"]].median()
                row[f"Flagged, {name} (HCC; death or transplant)"] = (
                    f"{g['frac_flagged']:.0f} ({g['hcc_flagged']:.1f}; "
                    f"{g['death_flagged']:.1f})"
                )
            rows.append(row)
    return rows


def main(src, out):
    out.mkdir(parents=True, exist_ok=True)
    # The same figure without and after the washout (time counted from its end).
    for washout, name in ((0, "ed_decision_curve"), (6, "ed_decision_curve_washout")):
        fig = ps.figure(110)
        axes = fig.subplots(len(SCORES), 2)
        for i, (score, label) in enumerate(SCORES.items()):
            d = read(src, score, washout)
            panel_curve(axes[i, 0], d, label)
            panel_flagged(axes[i, 1], d, label)
        for ax, letter in zip(axes.flat, "abcd", strict=True):
            ps.letter(ax, letter)
        ps.save(fig, out, name)

    rows = []
    for score, label in SCORES.items():
        rows += table_rows(src, score, label)
    table = pd.DataFrame(rows)
    table.to_csv(out / "decision_curve_table.csv", index=False)
    (out / "decision_curve_table.md").write_text(table.to_markdown(index=False))
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--input", type=pathlib.Path, default=pathlib.Path("data/decision_curve")
    )
    parser.add_argument(
        "--output", type=pathlib.Path, default=pathlib.Path(".local/figures")
    )
    args = parser.parse_args()
    main(args.input, args.output)
