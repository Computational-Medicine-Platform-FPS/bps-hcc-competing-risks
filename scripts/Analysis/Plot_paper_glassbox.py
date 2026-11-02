"""
The paper's glass-box figures, from the aggregates of
scripts/Analysis/Extract_glassbox.py (pulled to remote_results/glassbox/), in
the style of scripts/Analysis/paper_style.py:
- fig_glassbox: a, signal map (each feature group's mean absolute contribution
  to the log-odds of HCC and of death or transplant, against event-free);
  b-j, shape functions of age and of all eight laboratory tests (AFP,
  platelets; albumin, prothrombin time, bilirubin; AST, ALT, platelet volume)
  as contrasts against event-free, with the patients' density. The binary EBM's curve,
  nearly the HCC contrast (it is g_hcc - q g_death, q about 0.2), is shown
  against its prediction in ed_binary_relation, not here.
- ed_binary_relation: the binary EBM's curve against its first-order
  prediction from the ternary contrasts, h ~ g_hcc - q g_death.
- ed_lab_statistics: the five statistics of each laboratory test.
- ed_other_shape_functions: the binary features (sex, diagnosis groups),
  present against absent.
- ed_released_shr: the released model on the absolute-risk scale: each
  variable's subdistribution hazard ratio for HCC.
Prints the numbers the legends quote (ED2 correlations).

    pixi run python scripts/Analysis/Plot_paper_glassbox.py \
        --input remote_results/glassbox --output .local/figures
"""

# %%
import argparse
import pathlib

import numpy as np
import pandas as pd
import paper_style as ps
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox

ps.use()

# variable -> (statistic shown, x label, clinical reference values)
VARS = {
    "AFP": ("median", "AFP, 12-month median (µg/L)", [20]),
    "Platelets": ("median", "Platelets, 12-month median (10$^9$/L)", [150]),
    "Age": ("value", "Age (years)", []),
    "Albumin": ("median", "Albumin, 12-month median (g/L)", [28, 35]),
    "PT": ("median", "Prothrombin time, 12-month median (s)", []),
    "Bilirubin": ("median", "Bilirubin, 12-month median (µmol/L)", [34, 51]),
    "AST": ("median", "AST, 12-month median (IU/L)", []),
    "ALT": ("median", "ALT, 12-month median (IU/L)", []),
    "MPV": ("median", "MPV, 12-month median (fL)", []),
}
MAIN = ["AFP", "Platelets", "Age", "Albumin", "PT", "Bilirubin"]
# Fig. 3: age, then every laboratory test of the model (cancer markers, liver
# reserve, liver injury)
SHAPES = ["Age", "AFP", "Platelets", "Albumin", "PT", "Bilirubin", "AST", "ALT", "MPV"]
LABS = ["AFP", "Platelets", "MPV", "Albumin", "PT", "Bilirubin", "AST", "ALT"]
STAT_STYLE = {
    "median": ("black", "-"),
    "mean": ("#555555", "--"),
    "max": ("#888888", "-."),
    "min": ("#888888", ":"),
}  # the SD has its own scale, not the level's: left out of the level axes
CONTRAST = {
    "hcc": ("HCC", "HCC vs event-free"),
    "death": ("Death", "Death or transplant vs event-free"),
}
YLABEL = "Log-odds contribution\nvs event-free"


def curve(curves, model, var, contrast, stat=None):
    stat = stat or VARS[var][0]
    c = curves[
        (curves["model"] == model)
        & (curves["variable"] == var)
        & (curves["statistic"] == stat)
        & (curves["contrast"] == contrast)
    ]
    assert len(c), (model, var, stat, contrast)
    return c["x"].to_numpy(), c["mean"].to_numpy(), c["sd"].to_numpy()


def references(ax, values):
    for v in values:
        ax.axvline(v, color="#999999", lw=0.5, ls=":", zorder=0)
        ax.text(
            v,
            1.0,
            f"{v:g}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=5.5,
            color="#777777",
        )


def density_strip(ax, dens, var):
    d = dens[(dens["variable"] == var) & (dens["statistic"] == VARS[var][0])]
    ax.bar(
        d["left"],
        d["n"],
        width=d["right"] - d["left"],
        align="edge",
        color="#CCCCCC",
        lw=0,
    )
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(d["left"].min(), d["right"].max())


def shape_panel(fig, cell, curves, dens, var, binary=False, ylabel=True):
    """A shape-function panel: the ternary contrasts with their fold s.d., the
    binary curve, reference lines, and the density strip below."""
    sub = cell.subgridspec(2, 1, height_ratios=[4, 1], hspace=0.05)
    ax = fig.add_subplot(sub[0])
    strip = fig.add_subplot(sub[1], sharex=ax)
    for contrast, (outcome, label) in CONTRAST.items():
        x, m, s = curve(curves, "ternary", var, contrast)
        ax.step(x, m, where="mid", color=ps.OUTCOME[outcome], label=label)
        ax.fill_between(
            x,
            m - s,
            m + s,
            step="mid",
            color=ps.OUTCOME[outcome],
            alpha=ps.BAND_ALPHA,
            lw=0,
        )
    if binary:
        x, m, _ = curve(curves, "binary", var, "hcc")
        ax.step(
            x, m, where="mid", **ps.MODEL["binary"], label="Binary EBM, HCC vs rest"
        )
    ax.axhline(0, color="black", lw=0.4)
    references(ax, VARS[var][2])
    ax.tick_params(labelbottom=False)
    if ylabel:
        ax.set_ylabel(YLABEL)
    density_strip(strip, dens, var)
    strip.set_xlabel(VARS[var][1])
    return ax


def curve_handles(binary=False):
    h = [Line2D([], [], color=ps.OUTCOME[o], label=lab) for o, lab in CONTRAST.values()]
    if binary:
        h.append(Line2D([], [], **ps.MODEL["binary"], label="Binary EBM, HCC vs rest"))
    h.append(Patch(color="#CCCCCC", label="Patients (bins under 10 empty)"))
    return h


# Diagnosis groups (ICD-10-CM blocks of the BPS chronic-condition registry)
# in words, for the labels
GROUP_NAMES = {
    "Sex": "Male sex",
    "PT": "Prothrombin time",
    "MPV": "Platelet volume",
    "B15-B19": "Viral hepatitis",
    "E10-E14": "Diabetes",
    "E70-E90": "Metabolic disorders",
    "E00-E07": "Thyroid disorders",
    "E65-E68": "Obesity",
    "F10-F19": "Substance use",
    "F40-F48": "Anxiety disorders",
    "I10-I15": "Hypertension",
    "I30-I52": "Heart disease",
    "J40-J47": "Chronic airway disease",
    "K70": "Alcohol (K70)",
    "K74": "Fibrosis and cirrhosis code",
    "K76": "Other liver disease",
    "K20-K31": "Oesophagus, stomach, duodenum",
    "N17-N19": "Kidney failure",
    "N20-N23": "Urolithiasis",
    "F00-F09": "Organic mental disorders",
    "I70-I79": "Arterial disease",
    "M60-M79": "Soft-tissue disorders",
    "M80-M94": "Osteopathies",
}


# Diagnosis groups labelled on the signal map: the ones the text discusses
LABELLED_DIAGNOSES = ["B15-B19", "E10-E14", "E70-E90", "K70", "I30-I52", "J40-J47"]


def place_labels(ax, points, obstacles):
    """Label each point (in order of importance) at the first offset whose
    text overlaps no earlier label, marker, tick label or the legend, and
    stays inside the axes; offsets further out get a leader line."""
    near = [(4, 2), (4, -8), (-4, 2), (-4, -8)]
    far = [
        (dx, dy)
        for dy in (14, -16, 24, -26, 36, -38, 50)
        for dx in (10, -10, 24, -24, 40, -40)
    ]
    renderer = ax.figure.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    taken = [
        t.get_window_extent(renderer)
        for t in ax.get_xticklabels() + ax.get_yticklabels()
    ]
    if ax.get_legend() is not None:
        taken.append(ax.get_legend().get_window_extent(renderer))
    for x, y in obstacles:  # every marker, a few pixels around it
        px, py = ax.transData.transform((x, y))
        taken.append(Bbox.from_extents(px - 4, py - 4, px + 4, py + 4))
    for x, y, text, color in points:
        for dx, dy in near + far:
            leader = (dx, dy) not in near
            t = ax.annotate(
                text,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=5.5,
                color=color,
                ha="left" if dx >= 0 else "right",
                va="center",
                arrowprops={
                    "arrowstyle": "-",
                    "lw": 0.3,
                    "color": "#999999",
                    "shrinkA": 1,
                    "shrinkB": 2,
                }
                if leader
                else None,
            )
            # the text alone: an annotation's extent includes its leader line
            t.update_positions(renderer)
            box = Text.get_window_extent(t, renderer).expanded(1.04, 1.15)
            inside = frame.contains(box.x0, box.y0) and frame.contains(box.x1, box.y1)
            if inside and not any(box.overlaps(o) for o in taken):
                taken.append(box)
                break
            t.remove()
        else:
            raise RuntimeError(f"no room for the label {text!r}")


def signal_map(ax, imp):
    """Each feature group's importance for the two contrasts. Below the
    diagonal a group speaks more for HCC, above it for death or transplant."""
    t = imp[imp["model"] == "ternary"].pivot(
        index="group", columns="contrast", values=["mean", "sd"]
    )
    named = set(LABS) | {"Age", "Sex"}
    diag = t[~t.index.isin(named)]
    top = set(LABELLED_DIAGNOSES) & set(diag.index)
    styles = {
        "lab": {"color": "black", "mfc": "black", "ms": 3},
        "demo": {"color": "black", "mfc": "white", "ms": 3},
        "dx": {"color": "#999999", "mfc": "#999999", "ms": 2},
    }
    labels = []
    for g in t["mean"].max(axis=1).sort_values(ascending=False).index:
        m, s = t.loc[g, "mean"], t.loc[g, "sd"]
        kind = "lab" if g in LABS else "demo" if g in ("Age", "Sex") else "dx"
        ax.errorbar(
            m["hcc"],
            m["death"],
            xerr=s["hcc"],
            yerr=s["death"],
            fmt="o",
            lw=0.4,
            capsize=0,
            **styles[kind],
        )
        if kind != "dx" or g in top:
            labels.append(
                (
                    m["hcc"],
                    m["death"],
                    GROUP_NAMES.get(g, g),
                    "black" if kind != "dx" else "#555555",
                )
            )
    hi = t["mean"].max().max() * 1.12
    ax.plot([0, hi], [0, hi], color="#999999", lw=0.5, ls="--", zorder=0)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Mean |contribution|, HCC vs event-free")
    ax.set_ylabel("Mean |contribution|,\ndeath or transplant vs event-free")
    ax.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color="black",
                ms=3,
                label="Laboratory test (5 statistics)",
            ),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color="black",
                mfc="white",
                ms=3,
                label="Age, sex",
            ),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color="#999999",
                ms=2,
                label="Diagnosis group",
            ),
        ],
        loc="upper left",
    )
    ax.figure.canvas.draw()  # final layout before measuring the labels
    place_labels(
        ax, labels, list(zip(t[("mean", "hcc")], t[("mean", "death")], strict=True))
    )


def fig_glassbox(curves, dens, imp, out):
    fig = ps.figure(205)
    gs = fig.add_gridspec(4, 3, height_ratios=[1.15, 1, 1, 1])
    ax = fig.add_subplot(gs[0, :2])
    signal_map(ax, imp)
    ps.letter(ax, "a", dx_mm=-14)
    key = fig.add_subplot(gs[0, 2])
    key.axis("off")
    key.legend(handles=curve_handles(), loc="center left")
    for k, var in enumerate(SHAPES):
        a = shape_panel(
            fig, gs[1 + k // 3, k % 3], curves, dens, var, ylabel=k % 3 == 0
        )
        ps.letter(a, "bcdefghij"[k])
    ps.save(fig, out, "fig_glassbox")


def ed_binary_relation(rel, dens, out):
    fig = ps.figure(110)
    gs = fig.add_gridspec(2, 3)
    print("ED binary relation (density-weighted over the patients):")
    for k, var in enumerate(MAIN):
        ax = fig.add_subplot(gs[k // 3, k % 3])
        r = rel[(rel["variable"] == var) & (rel["statistic"] == VARS[var][0])]
        ax.step(
            r["x"],
            r["g_hcc"],
            where="mid",
            color=ps.OUTCOME["HCC"],
            lw=0.6,
            label="Ternary, HCC vs event-free",
        )
        ax.step(
            r["x"],
            r["pred_const"],
            where="mid",
            color="#888888",
            lw=1.2,
            label="Predicted: g$_{HCC}$ − q̄·g$_{death}$",
        )
        ax.step(
            r["x"], r["binary"], where="mid", **ps.MODEL["binary"], label="Binary EBM"
        )
        ax.axhline(0, color="black", lw=0.4)
        references(ax, VARS[var][2])
        ax.set_xlabel(VARS[var][1])
        if k % 3 == 0:
            ax.set_ylabel("Log-odds contribution")
        if k == 0:
            ax.legend(loc="lower right")
        ps.letter(ax, "abcdef"[k])
        # density-weighted RMSE of the binary curve from each, all centred alike
        d = dens[(dens["variable"] == var) & (dens["statistic"] == VARS[var][0])]
        w = np.interp(r["x"], (d["left"] + d["right"]) / 2, d["n"], left=0, right=0)
        w = w / w.sum()

        def centred(c):
            return c - (w * c).sum()

        b = centred(r["binary"])

        def rmse(c):
            return np.sqrt((w * (b - centred(r[c])) ** 2).sum())

        print(
            f"  {var}: RMSE of the binary curve from the HCC contrast {rmse('g_hcc'):.3f}, "
            f"from g_hcc - q g_death {rmse('pred_const'):.3f} (q {r['q_mean'].iloc[0]:.2f}); "
            f"binary curve s.d. {np.sqrt((w * b**2).sum()):.3f}"
        )
    ps.save(fig, out, "ed_binary_relation")


def ed_lab_statistics(curves, out):
    fig = ps.figure(205)
    axes = fig.subplots(len(LABS), 2, sharex="row")
    for i, lab in enumerate(LABS):
        for j, contrast in enumerate(CONTRAST):
            ax = axes[i, j]
            for stat, (color, ls) in STAT_STYLE.items():
                x, m, _ = curve(curves, "ternary", lab, contrast, stat)
                ax.step(x, m, where="mid", color=color, ls=ls, lw=0.7, label=stat)
            ax.axhline(0, color="black", lw=0.4)
            if j == 0:
                ax.set_ylabel(lab)
            if i == len(LABS) - 1:
                ax.set_xlabel("Value of the statistic (display units)")
    axes[-1, 0].legend(loc="upper right", ncol=4, fontsize=5.5)
    for ax, letter in zip(axes[:, 0], "abcdefgh", strict=True):
        ps.letter(ax, letter)
    ps.save(fig, out, "ed_lab_statistics")


def ed_other(curves, dens, imp, out, n_flags=20):
    fig = ps.figure(95)
    # Binary features: the contribution when present minus when absent (the
    # continuous variables are all in fig_glassbox).
    ax = fig.add_subplot(fig.add_gridspec(1, 1)[0])
    t = curves[(curves["model"] == "ternary") & (curves["x"].isin([0.0, 1.0]))]
    t = t[~t["variable"].isin(VARS)]
    eff = t.pivot_table(index=["variable", "contrast"], columns="x", values="mean")
    eff = (eff[1.0] - eff[0.0]).unstack("contrast")
    sd = (
        t.pivot_table(index=["variable", "contrast"], columns="x", values="sd")
        .max(axis=1)
        .unstack("contrast")
    )
    i = imp[imp["model"] == "ternary"].pivot(
        index="group", columns="contrast", values="mean"
    )
    i = i.rename(index={"Sex": "Male"})
    order = (
        i.loc[i.index.isin(eff.index)]
        .max(axis=1)
        .sort_values(ascending=False)
        .index[:n_flags]
    )
    y = np.arange(len(order))[::-1]
    for dy, (contrast, (outcome, label)) in zip(
        (0.15, -0.15), CONTRAST.items(), strict=True
    ):
        ax.errorbar(
            eff.loc[order, contrast],
            y + dy,
            xerr=sd.loc[order, contrast],
            fmt="o",
            ms=2.5,
            lw=0.5,
            color=ps.OUTCOME[outcome],
            label=label,
        )
    ax.axvline(0, color="black", lw=0.4)
    ax.set_yticks(
        y,
        [
            "Male sex"
            if v == "Male"
            else GROUP_NAMES[v]
            if v in GROUP_NAMES and f"({v})" in GROUP_NAMES[v]
            else f"{GROUP_NAMES[v]} ({v})"
            if v in GROUP_NAMES
            else v
            for v in order
        ],
    )
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Log-odds contribution, present minus absent")
    ax.legend(loc="lower right")
    ps.save(fig, out, "ed_other_shape_functions")


def ed_released(curves, dens, out):
    fig = ps.figure(110)
    gs = fig.add_gridspec(2, 3)
    for k, var in enumerate(MAIN):
        sub = gs[k // 3, k % 3].subgridspec(2, 1, height_ratios=[4, 1], hspace=0.05)
        ax = fig.add_subplot(sub[0])
        strip = fig.add_subplot(sub[1], sharex=ax)
        x, m, _ = curve(curves, "released", var, "shr")
        ax.step(x, np.exp(m), where="mid", color="black")
        ax.axhline(1, color="black", lw=0.4)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        references(ax, VARS[var][2])
        ax.tick_params(labelbottom=False)
        if k % 3 == 0:
            ax.set_ylabel("Subdistribution hazard\nratio for HCC")
        density_strip(strip, dens, var)
        strip.set_xlabel(VARS[var][1])
        ps.letter(ax, "abcdef"[k])
    ps.save(fig, out, "ed_released_shr")


def main(src, out):
    curves = pd.read_csv(src / "curves.csv")
    dens = pd.read_csv(src / "density.csv")
    imp = pd.read_csv(src / "importance.csv")
    rel = pd.read_csv(src / "binary_relation.csv")
    fig_glassbox(curves, dens, imp, out)
    ed_binary_relation(rel, dens, out)
    ed_lab_statistics(curves, out)
    ed_other(curves, dens, imp, out)
    ed_released(curves, dens, out)
    print(pd.read_csv(src / "model_size.csv").to_string(index=False))


# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--input", type=pathlib.Path, default=pathlib.Path("remote_results/glassbox")
    )
    parser.add_argument(
        "--output", type=pathlib.Path, default=pathlib.Path(".local/figures")
    )
    args = parser.parse_args()
    main(args.input, args.output)
