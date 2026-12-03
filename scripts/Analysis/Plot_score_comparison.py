"""
Paper figures and tables for the comparison against published HCC risk scores.

Reads the aggregate outputs of src/run_score_comparison.py and writes, in the
style of scripts/Analysis/paper_style.py (legends and titles are in the
manuscript text, not in the images):
- fig_scores.png/.pdf (main figure): one row per score: time-dependent AUC,
  net benefit at 12 months (with --decision-curve, the outputs of
  src/decision_curve.py; without, sensitivity at equal follow-up load), and the
  cumulative incidence of HCC and of death or transplant at the longest
  horizon in the score's high-risk group against binary-EBM and EBM groups of
  identical size.
- ed_sensitivity_load.png/.pdf: sensitivity for HCC by 12 months when each
  marker flags the same share of patients, one panel per score.
- ed_calibration_landmarks.png/.pdf: decile calibration of the uncalibrated
  EBM, and of the EBM and the score after cross-fitted Fine-Gray
  recalibration, at 12 months and the longest horizon.
- ed_subgroups.png/.pdf: the concordance difference, EBM minus score, overall,
  after the washout and within subgroups at the landmark.
- ed_binary_landmarks.png/.pdf: the ternary EBM against the binary one (HCC
  against the rest, trained on the same patients and folds) at each score's
  landmark: AUC and sensitivity.
- ed_flagged_over_time.png/.pdf: cumulative incidence of HCC and of death or
  transplant over time in the score's high-risk group and in the binary-EBM
  and EBM groups of the same size.
- ed_thri_hcv_cured.png/.pdf and score_comparison_table_supplement.csv/.md:
  the main figure's row and table for THRI with every HCV patient taken as
  cured, the other bound for the sustained virological response that diagnosis
  codes do not record (src/scores/score_computation.py).
- score_comparison_table.csv/.md: the companion table;
  score_comparison_table_binary.csv/.md: the same for the ternary EBM against
  the binary one; score_comparison_table_subgroups.csv/.md: discrimination
  and calibration within subgroups (sex, age, etiology, prevalent or incident
  cirrhosis).
Each score is evaluated in its own landmark cohort and the scores are never
compared with each other.

Curves and bars are medians over the 20 CV repeats; bands and error bars span
the min-max over repeats, i.e. variability from model training, not sampling
uncertainty (that is the per-repeat CIs of the AUC and concordance
differences, reported in the tables and the subgroup figure as their medians).

    pixi run python scripts/Analysis/Plot_score_comparison.py \
        --input data/score_comparison --output data/score_comparison_paper

The inputs are aggregates, so it also runs on the pulled copy:

    pixi run python scripts/Analysis/Plot_score_comparison.py \
        --input remote_results/score_comparison --output .local/figures \
        --decision-curve remote_results/decision_curve
"""

import argparse
import pathlib

import numpy as np
import pandas as pd
import paper_style as ps
from matplotlib.patches import Patch
from Plot_decision_curve import panel_curve
from Plot_decision_curve import read as read_decision_curve

ps.use()

SCORES = {
    "aMAP_risk_score": ("aMAP", "high_risk"),
    "toronto_score": ("THRI", "high_risk"),
}
SUPPLEMENT_SCORES = {
    "toronto_score_hcv_cured": ("THRI (HCV cured)", "high_risk"),
}
# Subgroup tables: the subgroup columns of src/run_score_comparison.py, and the
# order of their levels ("Unknown" comes after these).
SUBGROUP_NAMES = {
    "sex": "Sex",
    "age": "Age at landmark (years)",
    "etiology": "Etiology recorded by the landmark",
    "cirrhosis": "Cirrhosis, prevalent or incident",
    "complete_labs": "Key laboratory tests in the history",
    "landmark_year": "Year of the landmark",
}
LEVEL_ORDER = [
    "Female",
    "Male",
    "<60",
    "60–69",
    "≥70",
    "Viral hepatitis",
    "Alcohol",
    "MASLD",
    "Other",
    "None recorded",
    "Prevalent",
    "Incident",
    "All measured",
    "Some missing",
]
LEVEL_LABEL = {"Female": "Women", "Male": "Men"}


def band(df, x, y):
    """Median, min and max of y over repeats at each x."""
    g = df.groupby(x)[y]
    return g.median(), g.min(), g.max()


def line(ax, x, med, lo, hi, model, label, step=False):
    """A model's median curve and its band over repeats, in the model's style."""
    st = ps.MODEL[model]
    if step:
        ax.step(x, med, where="post", color=st["color"], ls=st["ls"], label=label)
        ax.fill_between(
            x, lo, hi, step="post", color=st["color"], alpha=ps.BAND_ALPHA, lw=0
        )
    else:
        ax.plot(x, med, marker="o", color=st["color"], ls=st["ls"], label=label)
        ax.fill_between(x, lo, hi, color=st["color"], alpha=ps.BAND_ALPHA, lw=0)


def panel_auc(ax, auc, markers):
    """AUC(t) for HCC of each marker. `markers` maps the column suffix in the
    auc file ("score", "ebm") to (label, model style)."""
    # No washout here: the washout is a sensitivity analysis and lives in the table.
    a = auc[auc["washout"] == 0]
    for col, (label, model) in markers.items():
        med, lo, hi = band(a, "horizon", f"auc_{col}")
        line(ax, med.index, med, lo, hi, model, label)
    ax.set_xticks(sorted(a["horizon"].unique()))
    ax.set_xlabel("Months since landmark")
    ax.set_ylabel("AUC(t) for HCC")
    ax.legend(loc="upper right")


def panel_load(ax, load, markers, horizon=12):
    """Sensitivity for HCC by `horizon` when each marker flags the same share."""
    lo_ = load[(load["washout"] == 0) & (load["horizon"] == horizon)]
    for col, (label, model) in markers.items():
        med, lo, hi = band(lo_[lo_["marker"] == col], "frac_flagged", "sens")
        line(ax, med.index * 100, med, lo, hi, model, label)
    ax.set_xlabel("Patients flagged (%)")
    ax.set_ylabel(f"Sensitivity for HCC by {horizon} months")
    ax.set_ylim(0, 1)


def flagged_groups(src, score, group):
    """Cumulative incidence over time in the score's `group` and in the
    binary-EBM and EBM groups of the same size (no washout), one frame per
    marker, and the longest horizon. The binary file holds the same EBM groups,
    which is checked; THRI with HCV cured has no binary comparison."""
    main = pd.read_csv(src / f"{score}_cif.csv")
    main = main[(main["washout"] == 0) & (main["group"] == group)]
    groups = {
        "score": main[main["stratification"] == "score"],
        "ebm": main[main["stratification"] == "ebm_matched"],
    }
    binary_file = src / f"{score}_binary_cif.csv"
    if binary_file.exists():
        binary = pd.read_csv(binary_file)
        binary = binary[(binary["washout"] == 0) & (binary["group"] == group)]
        same = binary[binary["stratification"] == "ebm_matched"]
        cols = ["repeat", "month", "cif_hcc", "cif_death"]
        pd.testing.assert_frame_equal(
            same[cols].reset_index(drop=True),
            groups["ebm"][cols].reset_index(drop=True),
        )
        groups["binary"] = binary[binary["stratification"] == "score"]
    return {k: groups[k] for k in ("score", "binary", "ebm") if k in groups}, int(
        main["month"].max()
    )


def panel_flagged(ax, groups, long, label, legend=True):
    """Bars: cumulative incidence of HCC and of death or transplant by the
    longest horizon in each group, medians with the min-max over repeats."""
    names = {
        "score": f"{label}\nhigh risk",
        "binary": "Binary EBM\nsame size",
        "ebm": "EBM\nsame size",
    }
    width = 0.38
    top = 0
    for x, (marker, g) in enumerate(groups.items()):
        at = g[g["month"] == long]
        for k, (col, outcome) in enumerate(
            (("cif_hcc", "HCC"), ("cif_death", "Death"))
        ):
            v = at[col]
            xpos = x + (k - 0.5) * width
            ax.bar(
                xpos,
                v.median(),
                width,
                color=ps.OUTCOME[outcome],
                yerr=[[v.median() - v.min()], [v.max() - v.median()]],
                error_kw={"lw": 0.5, "capsize": 1},
            )
            ax.text(
                xpos,
                v.max() + 0.008,
                f"{v.median():.1%}",
                ha="center",
                va="bottom",
                fontsize=5.5,
            )
            top = max(top, v.max())
    ax.set_xticks(range(len(groups)), [names[m] for m in groups])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(f"Cumulative incidence by {long} months")
    ax.set_ylim(0, top * 1.22)
    if not legend:
        return
    ax.legend(
        handles=[
            Patch(color=ps.OUTCOME["HCC"], label=ps.OUTCOME_LABEL["HCC"]),
            Patch(color=ps.OUTCOME["Death"], label=ps.OUTCOME_LABEL["Death"]),
        ],
        loc="upper right",
    )


def panel_flagged_time(ax, groups, label, col, ylabel):
    """Cumulative incidence of one event over time in each group."""
    names = {
        "score": f"{label} high risk",
        "binary": "Binary EBM, same size",
        "ebm": "EBM, same size",
    }
    for marker, g in groups.items():
        med, lo, hi = band(g, "month", col)
        line(ax, med.index, med, lo, hi, marker, names[marker], step=True)
    long = int(max(g["month"].max() for g in groups.values()))
    ax.set_xlim(0, long)
    ax.set_xticks(range(0, long + 1, 12))
    ax.set_xlabel("Months since landmark")
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)


def score_row(axes, src, score, label, group, legend=True, dc_src=None):
    """One row of the main figure: AUC, net benefit (from dc_src) or else
    sensitivity at equal load, and the high-risk group against binary-EBM and
    EBM groups of the same size."""
    markers = {"score": (label, "score"), "ebm": ("EBM", "ebm")}
    panel_auc(axes[0], pd.read_csv(src / f"{score}_auc.csv"), markers)
    if dc_src is not None and (dc_src / f"{score}_decision_curve.csv").exists():
        panel_curve(axes[1], read_decision_curve(dc_src, score), label)
    else:
        panel_load(axes[1], pd.read_csv(src / f"{score}_load.csv"), markers)
    groups, long = flagged_groups(src, score, group)
    panel_flagged(axes[2], groups, long, label, legend)


def table_rows(src, score, label, group):
    """One table row per washout for one score. Patient and event counts come
    from repeat 0: every repeat holds the same patients, only predictions differ."""
    auc = pd.read_csv(src / f"{score}_auc.csv")
    conc = pd.read_csv(src / f"{score}_concordance.csv")
    cif = pd.read_csv(src / f"{score}_cif.csv")
    grp = pd.read_csv(src / f"{score}_groups.csv")
    brier = pd.read_csv(src / f"{score}_brier.csv")
    # Absent for the binary comparison: the released recalibration is the EBM's.
    released_file = src / f"{score}_released.csv"
    released = pd.read_csv(released_file) if released_file.exists() else None
    long = int(auc["horizon"].max())
    rows = []
    for washout in sorted(auc["washout"].unique()):
        a = auc[auc["washout"] == washout]
        g = grp[
            (grp["washout"] == washout)
            & (grp["stratification"] == "score")
            & (grp["repeat"] == 0)
        ]
        row = {
            "Score": label,
            "Washout (months)": washout,
            "Patients": int(g["n"].sum()),
            "HCC": int(g["n_hcc"].sum()),
            "Death/transplant": int(g["n_death"].sum()),
        }
        for h in sorted(int(h) for h in a["horizon"].unique()):
            ah = a[a["horizon"] == h]
            row[f"AUC {h} mo, score"] = f"{ah['auc_score'].median():.3f}"
            row[f"AUC {h} mo, EBM"] = f"{ah['auc_ebm'].median():.3f}"
            row[f"ΔAUC {h} mo (95% CI)"] = (
                f"{ah['delta_auc'].median():+.3f} "
                f"({ah['delta_ci_low'].median():+.3f}, "
                f"{ah['delta_ci_high'].median():+.3f})"
            )
        c = conc[conc["washout"] == washout]
        row[f"ΔC to {long} mo (95% CI)"] = (
            f"{c['delta_c'].median():+.3f} "
            f"({c['ci_low'].median():+.3f}, {c['ci_high'].median():+.3f})"
        )
        cf = cif[
            (cif["washout"] == washout)
            & (cif["group"] == group)
            & (cif["month"] == long)
        ]
        for strat, name in (("score", "score"), ("ebm_matched", "EBM")):
            s = cf[cf["stratification"] == strat]
            row[f"High-risk {long} mo HCC / death, {name}"] = (
                f"{s['cif_hcc'].median():.1%} / {s['cif_death'].median():.1%}"
            )
        row["High-risk group size (%)"] = (
            f"{g.loc[g['group'] == group, 'n'].sum() / g['n'].sum():.1%}"
        )
        # The other end: HCC in the low-risk category, and the share of all
        # HCC observed it would leave out of surveillance.
        low = cif[
            (cif["washout"] == washout)
            & (cif["group"] == "low_risk")
            & (cif["month"] == long)
        ]
        gw = grp[(grp["washout"] == washout) & (grp["group"] == "low_risk")]
        total = (
            grp[(grp["washout"] == washout)]
            .groupby(["stratification", "repeat"])["n_hcc"]
            .sum()
        )
        for strat, name in (("score", "score"), ("ebm_matched", "EBM")):
            gs = gw[gw["stratification"] == strat].set_index("repeat")["n_hcc"]
            share = (gs / total[strat].loc[gs.index]).median()
            row[f"Low-risk {long} mo HCC; share of HCC, {name}"] = (
                f"{low.loc[low['stratification'] == strat, 'cif_hcc'].median():.1%}; "
                f"{share:.1%}"
            )
        row["Low-risk group size (%)"] = (
            f"{g.loc[g['group'] == 'low_risk', 'n'].sum() / g['n'].sum():.1%}"
        )
        for h in (12, long):
            for model, name in (
                ("score_recalibrated", "score"),
                ("ebm_recalibrated", "EBM"),
            ):
                # IPA: 1 - Brier / Brier of the covariate-free Aalen-Johansen model.
                b = brier[(brier["model"] == model) & (brier["times"] == h)]["IPA"]
                row[f"IPA {h} mo, {name} (recalibrated) [range]"] = (
                    f"{b.median():.1%} [{b.min():.1%}, {b.max():.1%}]"
                    if washout == 0
                    else "—"
                )
        # The recalibration released with the model (fitted at lab visits),
        # refitted without each CV fold's patients.
        if released is not None:
            r = released[released["horizon"] == 12]
            row["Released recalibration, 12 mo O/E; slope"] = (
                f"{r['oe'].median():.2f}; {r['slope'].median():.2f}"
                if washout == 0
                else "—"
            )
        # A statistic not estimable (a horizon past everyone's follow-up) is NaN.
        rows.append(
            {k: "—" if isinstance(v, str) and "nan" in v else v for k, v in row.items()}
        )
    return rows


def subgroup_rows(src, score, label, horizon=12):
    """One row per subgroup level (no washout): patients and HCC from repeat 0,
    then medians over repeats of the AUCs at `horizon`, the concordance
    difference with its CI and the observed/expected of the recalibrated EBM and
    of the released recalibration. A dash marks too few HCC cases, or no
    follow-up past the horizon, to compute it."""
    s = pd.read_csv(src / f"{score}_subgroups.csv", dtype={"level": str})
    tau = int(s["horizon"].max())
    s = s[s["horizon"] == horizon]
    rank = {lev: i for i, lev in enumerate(LEVEL_ORDER)}

    def fmt(x, spec):
        return "—" if pd.isna(x) else format(x, spec)

    def count(n):
        # counts under 10 patients are not reported
        return "<10" if n < 10 else int(n)

    rows = []
    for sub, name in SUBGROUP_NAMES.items():
        g = s[s["subgroup"] == sub]
        # Listed levels first, then the rest in order.
        for level in sorted(
            g["level"].unique(), key=lambda v: (rank.get(v, len(rank)), v)
        ):
            x = g[g["level"] == level]
            first = x[x["repeat"] == 0].iloc[0]
            dc = x[["delta_c", "ci_low", "ci_high"]].median()
            rows.append(
                {
                    "Score": label,
                    "Subgroup": name,
                    "Level": level,
                    "Patients": count(first["n"]),
                    "HCC": count(first["n_hcc"]),
                    f"HCC by {horizon} mo": count(first["hcc_by_horizon"]),
                    f"AUC {horizon} mo, score": fmt(x["auc_score"].median(), ".3f"),
                    f"AUC {horizon} mo, EBM": fmt(x["auc_ebm"].median(), ".3f"),
                    f"ΔAUC {horizon} mo": fmt(
                        (x["auc_ebm"] - x["auc_score"]).median(), "+.3f"
                    ),
                    f"ΔC to {tau} mo (95% CI)": (
                        "—"
                        if pd.isna(dc["delta_c"])
                        else f"{dc['delta_c']:+.3f} "
                        f"({dc['ci_low']:+.3f}, {dc['ci_high']:+.3f})"
                    ),
                    f"O/E {horizon} mo, recalibrated EBM": fmt(
                        x["oe_recalibrated"].median(), ".2f"
                    ),
                    f"O/E {horizon} mo, released recalibration": fmt(
                        x["oe_released"].median(), ".2f"
                    ),
                }
            )
    return rows


def forest_rows(src, score, horizon=12):
    """Rows of the subgroup forest: overall without and with washout, then each
    subgroup level with an estimate (too few HCC cases leaves none). Medians
    over repeats of the concordance difference and of its CI bounds."""
    conc = pd.read_csv(src / f"{score}_concordance.csv")
    rows = []
    for washout, name in ((0, "Overall"), (6, "Overall, 6-month washout")):
        c = conc[conc["washout"] == washout][["delta_c", "ci_low", "ci_high"]]
        rows.append((name, *c.median().to_numpy(), False))
    s = pd.read_csv(src / f"{score}_subgroups.csv", dtype={"level": str})
    s = s[s["horizon"] == horizon]
    rank = {lev: i for i, lev in enumerate(LEVEL_ORDER)}
    for sub, name in SUBGROUP_NAMES.items():
        rows.append((name, np.nan, np.nan, np.nan, True))
        g = s[s["subgroup"] == sub]
        for level in sorted(
            g["level"].unique(), key=lambda v: (rank.get(v, len(rank)), v)
        ):
            x = g[g["level"] == level]
            n_hcc = int(x.loc[x["repeat"] == 0, "n_hcc"].iloc[0])
            dc = x[["delta_c", "ci_low", "ci_high"]].median()
            if pd.isna(dc["delta_c"]):
                continue
            rows.append(
                (
                    f"{LEVEL_LABEL.get(level, level)} ({n_hcc} HCC)",
                    *dc.to_numpy(),
                    False,
                )
            )
    return rows


def panel_forest(ax, rows):
    y = np.arange(len(rows))[::-1]
    for yi, (name, est, lo, hi, header) in zip(y, rows, strict=True):
        if header:
            continue
        ax.plot([lo, hi], [yi, yi], color="black", lw=0.8)
        ax.plot(est, yi, "o", color="black", ms=2.5)
    ax.axvline(0, color="black", lw=0.5, ls=":")
    ax.set_yticks(y, [r[0] for r in rows])
    for tick, r in zip(ax.get_yticklabels(), rows, strict=True):
        if r[4]:
            tick.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("ΔC, EBM − score (95% CI)")


CAL_STYLE = {
    "ebm_raw": ("EBM, uncalibrated", "ebm", "s"),
    "ebm_recalibrated": ("EBM, recalibrated", "ebm", "o"),
    "score_recalibrated": ("score, recalibrated", "score", "o"),
}


def calibration_points(cal, model, h):
    """Median over repeats of each decile's predicted and observed risk."""
    c = cal[(cal["model"] == model) & (cal["times"] == h)].copy()
    c["decile"] = c.groupby("repeat")["predicted_decile"].rank(method="first")
    return c.groupby("decile")[
        ["predicted_decile", "observed_freq", "lower_ci", "upper_ci"]
    ].median()


def panel_calibration(ax, cal, label, models, h):
    top = 0.0
    for model in models:
        name, style, mk = CAL_STYLE[model]
        name = name.replace("score", label)
        pts = calibration_points(cal, model, h)
        color = ps.MODEL[style]["color"]
        ax.errorbar(
            pts["predicted_decile"],
            pts["observed_freq"],
            yerr=[
                pts["observed_freq"] - pts["lower_ci"],
                pts["upper_ci"] - pts["observed_freq"],
            ],
            color=color,
            marker=mk,
            lw=0.6,
            mfc="white" if model == "ebm_raw" else color,
            label=name,
        )
        top = max(top, pts["predicted_decile"].max(), pts["upper_ci"].max())
    ax.plot([0, top * 1.05], [0, top * 1.05], color="black", lw=0.5, ls=":")
    ax.set_xlim(0, top * 1.05)
    ax.set_ylim(0, top * 1.05)
    ax.set_xlabel(f"Predicted risk of HCC by {h} months")
    ax.set_ylabel(f"Observed risk by {h} months")
    ax.legend(loc="upper left")


def calibration_figure(src, out):
    """Extended Data: the uncalibrated EBM, then both markers after recalibration."""
    fig = ps.figure(100)
    axes = fig.subplots(len(SCORES), 3)
    for i, (score, (label, _)) in enumerate(SCORES.items()):
        cal = pd.read_csv(src / f"{score}_calibration.csv")
        panel_calibration(axes[i, 0], cal, label, ["ebm_raw"], 12)
        panel_calibration(
            axes[i, 1], cal, label, ["score_recalibrated", "ebm_recalibrated"], 12
        )
        panel_calibration(
            axes[i, 2],
            cal,
            label,
            ["score_recalibrated", "ebm_recalibrated"],
            int(cal["times"].max()),
        )
    for ax, letter in zip(axes.flat, "abcdef", strict=True):
        ps.letter(ax, letter)
    ps.save(fig, out, "ed_calibration_landmarks")


def main(src, out, dc_src=None):
    out.mkdir(parents=True, exist_ok=True)

    # Main figure: one row per score.
    fig = ps.figure(100)
    axes = fig.subplots(len(SCORES), 3, width_ratios=[1, 1, 1.15])
    rows = []
    for i, (score, (label, group)) in enumerate(SCORES.items()):
        # One legend for the bars' colours, in the first row
        score_row(axes[i], src, score, label, group, legend=i == 0, dc_src=dc_src)
        rows += table_rows(src, score, label, group)
    for ax, letter in zip(axes.flat, "abcdef", strict=True):
        ps.letter(ax, letter)
    ps.save(fig, out, "fig_scores")
    write_table(rows, out, "score_comparison_table")

    # Sensitivity when each marker flags the same share, both scores.
    fig = ps.figure(55)
    axes = fig.subplots(1, len(SCORES))
    for i, (score, (label, _)) in enumerate(SCORES.items()):
        markers = {"score": (label, "score"), "ebm": ("EBM", "ebm")}
        panel_load(axes[i], pd.read_csv(src / f"{score}_load.csv"), markers)
        axes[i].legend(loc="lower right")
        ps.letter(axes[i], "ab"[i])
    ps.save(fig, out, "ed_sensitivity_load")

    calibration_figure(src, out)

    # Subgroups: the concordance difference within each, both scores.
    fig = ps.figure(135)
    axes = fig.subplots(1, len(SCORES))
    for i, (ax, (score, (label, _))) in enumerate(
        zip(axes, SCORES.items(), strict=True)
    ):
        # Each landmark cohort has its own counts: rows labelled per panel
        panel_forest(ax, forest_rows(src, score))
        ax.set_xlabel(f"ΔC, EBM − {label} (95% CI)")
        ps.letter(ax, "ab"[i], dx_mm=-40)
    ps.save(fig, out, "ed_subgroups")

    # THRI with every HCV patient taken as cured.
    fig = ps.figure(52)
    axes = fig.subplots(len(SUPPLEMENT_SCORES), 3, width_ratios=[1, 1, 1.15])
    axes = np.atleast_2d(axes)
    rows = []
    for i, (score, (label, group)) in enumerate(SUPPLEMENT_SCORES.items()):
        score_row(axes[i], src, score, label, group)
        rows += table_rows(src, score, label, group)
    for ax, letter in zip(axes.flat, "abc", strict=True):
        ps.letter(ax, letter)
    ps.save(fig, out, "ed_thri_hcv_cured")
    write_table(rows, out, "score_comparison_table_supplement")

    # The ternary EBM against the binary one, at each score's landmark.
    fig = ps.figure(95)
    axes = fig.subplots(len(SCORES), 2)
    rows = []
    for i, (score, (label, group)) in enumerate(SCORES.items()):
        markers = {
            "score": (f"Binary EBM, {label} landmark", "binary"),
            "ebm": ("EBM", "ebm"),
        }
        panel_auc(axes[i, 0], pd.read_csv(src / f"{score}_binary_auc.csv"), markers)
        panel_load(axes[i, 1], pd.read_csv(src / f"{score}_binary_load.csv"), markers)
        for row in table_rows(src, f"{score}_binary", f"{label} landmark", group):
            rows.append(
                {
                    k.replace(", EBM", ", ternary EBM")
                    .replace(", score", ", binary EBM")
                    .replace("Score", "Landmark"): v
                    for k, v in row.items()
                }
            )
    for ax, letter in zip(axes.flat, "abcd", strict=True):
        ps.letter(ax, letter)
    ps.save(fig, out, "ed_binary_landmarks")
    write_table(rows, out, "score_comparison_table_binary")

    # Who the flagged groups are over time: HCC and death or transplant.
    fig = ps.figure(95)
    axes = fig.subplots(len(SCORES), 2)
    for i, (score, (label, group)) in enumerate(SCORES.items()):
        groups, _ = flagged_groups(src, score, group)
        panel_flagged_time(
            axes[i, 0], groups, label, "cif_hcc", "Cumulative incidence\nof HCC"
        )
        panel_flagged_time(
            axes[i, 1],
            groups,
            label,
            "cif_death",
            "Cumulative incidence\nof death or transplant",
        )
        axes[i, 1].legend(loc="upper left")
    for ax, letter in zip(axes.flat, "abcd", strict=True):
        ps.letter(ax, letter)
    ps.save(fig, out, "ed_flagged_over_time")

    rows = []
    for score, (label, _) in SCORES.items():
        rows += subgroup_rows(src, score, label)
    write_table(rows, out, "score_comparison_table_subgroups")


def write_table(rows, out, name):
    table = pd.DataFrame(rows)
    table.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.md").write_text(table.to_markdown(index=False))
    print(table.T.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--input", type=pathlib.Path, default=pathlib.Path("data/score_comparison")
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("data/score_comparison_paper"),
    )
    parser.add_argument(
        "--decision-curve",
        type=pathlib.Path,
        default=None,
        help="outputs of src/decision_curve.py: net benefit in the main figure",
    )
    args = parser.parse_args()
    main(args.input, args.output, args.decision_curve)
