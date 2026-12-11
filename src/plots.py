"""All figures for the report, notebooks and README.

Usage:  python -m src.plots      # (re)draw every figure whose inputs exist

Every function reads either the raw data or the CSVs in results/ and writes a PNG
to results/figures/. A consistent palette is used throughout: each model and each
feature group always has the same colour, and titles state the takeaway.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve  # noqa: E402

from . import data  # noqa: E402
from .config import FIGURES_DIR, KEYS, LABEL, MODEL_NAMES, RESULTS_DIR  # noqa: E402

R, F = RESULTS_DIR, FIGURES_DIR

# --- palette (validated categorical order; fixed entity -> colour mapping) ----------
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_COLORS = dict(zip(MODEL_NAMES, SLOTS))
GROUP_COLORS = {"Demographics": SLOTS[0], "Engagement": SLOTS[1], "Forum": SLOTS[2],
                "Assessment": SLOTS[3]}
OUTCOME_ORDER = ["Distinction", "Pass", "Fail", "Withdrawn"]
OUTCOME_COLORS = dict(zip(OUTCOME_ORDER, SLOTS[:4]))
GREY, TEXT, TEXT2 = "#9c9c9c", "#191919", "#666666"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelcolor": TEXT2, "axes.edgecolor": "#cccccc",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#eeeeee", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "lines.linewidth": 2,
    "legend.frameon": False, "text.color": TEXT,
})


def _save(fig, name):
    fig.savefig(F / f"{name}.png")
    plt.close(fig)
    print(f"  results/figures/{name}.png")


def _subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=TEXT2, fontsize=9, va="bottom")


# =============================== EDA =================================================

def fig_outcomes():
    info = data.load_student_info()
    by_mod = pd.crosstab(info["code_module"], info["final_result"], normalize="index")[OUTCOME_ORDER]
    overall = info["final_result"].value_counts(normalize=True)[OUTCOME_ORDER]
    by_mod.loc["All modules"] = overall
    by_mod = by_mod.iloc[::-1]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    left = np.zeros(len(by_mod))
    for o in OUTCOME_ORDER:
        ax.barh(by_mod.index, by_mod[o], left=left, color=OUTCOME_COLORS[o], label=o,
                edgecolor="white", linewidth=2, height=0.7)
        for i, (v, l) in enumerate(zip(by_mod[o], left)):
            if v > 0.07:
                ax.text(l + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=8, color=TEXT)
        left += by_mod[o].to_numpy()
    at_risk = overall["Fail"] + overall["Withdrawn"]
    ax.set_title(f"{at_risk:.0%} of all enrolments end in Fail or Withdrawn", pad=22)
    _subtitle(ax, "Final result by module (OULAD, 32,593 enrolments)")
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    _save(fig, "eda_outcomes")


def _weekly_clicks_by_outcome():
    daily = data.load_daily_clicks()
    info = data.load_student_info()[KEYS + ["final_result"]]
    d = daily[daily["date"] >= 0].copy()
    d["week"] = d["date"] // 7
    wk = d.groupby(KEYS + ["week"], as_index=False)["sum_click"].sum()
    wk = info.merge(wk, on=KEYS, how="left")
    # Mean over ALL students in each outcome group (inactive weeks count as 0).
    n = info["final_result"].value_counts()
    tot = wk.groupby(["final_result", "week"])["sum_click"].sum().unstack(0)
    return (tot / n).fillna(0).loc[0:38]


def fig_weekly_clicks():
    m = _weekly_clicks_by_outcome()
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for o in OUTCOME_ORDER:
        ax.plot(m.index, m[o], color=OUTCOME_COLORS[o])
        wx = 28 if o == "Withdrawn" else 21  # where the lines are well separated
        ax.text(wx + 0.3, m.loc[wx, o] + 2.0, o, color=TEXT, va="bottom", fontsize=9)
    ax.axvline(18.5, color=GREY, ls="--", lw=1)
    ax.text(18.7, ax.get_ylim()[1] * 0.95, "midterm cut-off\n(~week 18)", color=TEXT2, fontsize=8, va="top")
    ax.set_xlabel("Week of course")
    ax.set_ylabel("Mean VLE clicks per student")
    ax.set_xlim(0, 38)
    ax.set_title("Engagement separates the outcome groups within the first few weeks", pad=22)
    _subtitle(ax, "Mean weekly clicks per student by final result (weeks with no activity count as 0)")
    _save(fig, "eda_weekly_clicks")


def fig_withdrawal_timing():
    reg = data.load_registration().merge(data.load_courses(), on=["code_module", "code_presentation"])
    info = data.load_student_info()
    reg = reg.merge(info[KEYS + ["final_result"]], on=KEYS)
    w = reg[(reg["final_result"] == "Withdrawn") & reg["date_unregistration"].notna()]
    frac = (w["date_unregistration"] / w["module_presentation_length"]).clip(-0.2, 1.0)
    before = (frac < 0.5).mean()

    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    bins = np.arange(-0.2, 1.0001, 0.025)
    counts, edges = np.histogram(frac, bins=bins)
    colors = [SLOTS[1] if e < 0.5 else SLOTS[0] for e in edges[:-1]]
    ax.bar(edges[:-1], counts, width=0.025 * 0.85, align="edge", color=colors)
    ax.axvline(0.5, color=GREY, ls="--", lw=1)
    ax.set_ylim(0, counts.max() * 1.35)
    ax.text(0.25, counts.max() * 1.12, f"{before:.0%} withdraw before the midpoint\n(excluded: already known)",
            ha="center", fontsize=9)
    ax.text(0.75, counts.max() * 1.12, f"{1 - before:.0%} withdraw after\n(kept: the model must predict these)",
            ha="center", fontsize=9)
    ax.set_xlabel("Withdrawal date (fraction of course length; <0 = before the course starts)")
    ax.set_ylabel("Students")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_title("Most withdrawals happen before the midterm cut-off", pad=22)
    _subtitle(ax, f"Timing of the {len(w):,} recorded withdrawals (the -20% bar groups all earlier ones)")
    _save(fig, "eda_withdrawal_timing")


def fig_cutoff_timeline():
    """Schematic: what the model may and may not see."""
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.set_xlim(-0.16, 1.08)
    ax.set_ylim(-0.25, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((-0.1, 0.42), 0.6, 0.16, boxstyle="round,pad=0,rounding_size=0.02",
                                color=SLOTS[0]))
    ax.add_patch(FancyBboxPatch((0.5, 0.42), 0.5, 0.16, boxstyle="round,pad=0,rounding_size=0.02",
                                color="#e6e6e6"))
    ax.text(0.2, 0.5, "Features built from this window only", ha="center", va="center", color="white",
            fontsize=10, fontweight="bold")
    ax.text(0.75, 0.5, "Hidden from the model", ha="center", va="center", color=TEXT2, fontsize=10)
    ax.plot([0.5, 0.5], [0.36, 0.7], color=TEXT, lw=2.5)
    ax.text(0.5, 0.76, "Cut-off = 50% of course length (day 117-135)", ha="center", fontsize=9.5,
            fontweight="bold")
    for x, lab in ((-0.1, "pre-course"), (0, "day 0"), (1.0, "course end")):
        ax.plot([x, x], [0.36, 0.42], color=TEXT2, lw=1)
        ax.text(x, 0.33, lab, ha="center", va="top", fontsize=8, color=TEXT2)
    ax.text(0.2, 0.16, "Used: clicks by activity type, forum activity,\ncoursework due & submitted (scores, lateness),"
            "\ndemographics and registration date", ha="center", va="top", fontsize=8.5, color=TEXT)
    ax.text(0.75, 0.16, "Not used: later clicks and scores, the exam.\nLabel = final_result at course end.\n"
            "Students already withdrawn are dropped.", ha="center", va="top", fontsize=8.5, color=TEXT2)
    ax.set_title("The midterm cut-off: nothing from after the cut-off reaches the model", loc="left")
    _save(fig, "method_cutoff_timeline")


def fig_feature_distributions():
    from .features import build_features
    df = build_features(0.5)
    feats = [("relative_clicks", "Clicks vs. module median"), ("active_days", "Active days"),
             ("days_since_last_active", "Days since last activity"),
             ("n_missing", "Assessments missed"), ("mean_score", "Mean assessment score"),
             ("forum_clicks", "Forum clicks")]
    fig, axes = plt.subplots(1, len(feats), figsize=(13, 3.4))
    for ax, (f, title) in zip(axes, feats):
        vals = [df.loc[df[LABEL] == k, f].dropna() for k in (0, 1)]
        bp = ax.boxplot(vals, widths=0.55, patch_artist=True, showfliers=False,
                        medianprops=dict(color=TEXT, lw=1.5))
        for patch, c in zip(bp["boxes"], (SLOTS[0], SLOTS[1])):
            patch.set_facecolor(c)
            patch.set_edgecolor("white")
        ax.set_xticks([1, 2], ["Not at risk", "At risk"], fontsize=8)
        ax.set_title(title, fontsize=9.5, loc="center", fontweight="normal")
        ax.grid(axis="x", visible=False)
    fig.suptitle("At-risk students engage less, go quiet earlier and miss more coursework (midterm features)",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    _save(fig, "eda_feature_distributions")


# =============================== RESULTS =============================================

def _per_trial(folds, metric):
    return folds.groupby(["model", "trial"])[metric].mean().reset_index()


def fig_model_comparison():
    folds = pd.read_csv(R / "main_folds.csv")
    base = pd.read_csv(R / "baselines_summary.csv").set_index("model")
    order = folds.groupby("model")["roc_auc"].mean().sort_values(ascending=False).index.tolist()
    metrics = [("roc_auc", "ROC-AUC"), ("f1", "F1"), ("recall", "Recall"), ("precision", "Precision")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), sharey=False)
    for ax, (m, label) in zip(axes, metrics):
        pt = _per_trial(folds, m)
        data_ = [pt.loc[pt["model"] == mod, m] for mod in order]
        bp = ax.boxplot(data_, vert=False, widths=0.6, patch_artist=True, showfliers=True,
                        medianprops=dict(color=TEXT, lw=1.5),
                        flierprops=dict(marker="o", markersize=3, markerfacecolor=GREY, markeredgecolor="none"))
        for patch, mod in zip(bp["boxes"], order):
            patch.set_facecolor(MODEL_COLORS[mod])
            patch.set_edgecolor("white")
        ax.set_yticks(range(1, len(order) + 1), order if ax is axes[0] else [""] * len(order))
        ax.invert_yaxis()
        rule = base.loc["Missed assessment OR low engagement", f"{m}_mean"]
        ax.axvline(rule, color=GREY, ls="--", lw=1)
        ax.set_title(label, loc="center", fontsize=11)
        ax.grid(axis="y", visible=False)
        for i, d in enumerate(data_, start=1):
            ax.text(d.mean(), i - 0.38, f"{d.mean():.3f}", ha="center", fontsize=7.5, color=TEXT2)
    axes[0].text(0, -0.2, "Box = spread of 25 trial means (each trial = 10-fold CV).  "
                 "Dashed line = best simple rule (missed an assessment OR < half median clicks).",
                 transform=axes[0].transAxes, fontsize=8, color=TEXT2)
    fig.suptitle("Tree ensembles lead on ROC-AUC; every model clearly beats the simple rule",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    _save(fig, "results_model_comparison")


def fig_roc_pr():
    oof = pd.read_csv(R / "main_oof_trial0.csv")
    y = oof[LABEL]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for m in MODEL_NAMES:
        s = oof[f"score::{m}"]
        fpr, tpr, _ = roc_curve(y, s)
        p, r, _ = precision_recall_curve(y, s)
        from sklearn.metrics import auc, average_precision_score
        a1.plot(fpr, tpr, color=MODEL_COLORS[m], label=f"{m} (AUC {auc(fpr, tpr):.3f})")
        a2.plot(r, p, color=MODEL_COLORS[m], label=f"{m} (AP {average_precision_score(y, s):.3f})")
    a1.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    a2.axhline(y.mean(), color=GREY, ls="--", lw=1)
    a2.text(0.02, y.mean() + 0.015, f"chance = at-risk rate ({y.mean():.0%})", color=TEXT2, fontsize=8)
    a1.set(xlabel="False positive rate", ylabel="True positive rate (recall)")
    a2.set(xlabel="Recall", ylabel="Precision", ylim=(0.3, 1.01))
    a1.set_title("ROC curves", loc="left")
    a2.set_title("Precision-recall curves", loc="left")
    a1.legend(loc="lower right", fontsize=8)
    a2.legend(loc="lower left", fontsize=8)
    fig.suptitle("Four of five models are nearly indistinguishable; Naive Bayes trails "
                 "(out-of-fold predictions, trial 1)", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    _save(fig, "results_roc_pr")


def fig_cd_diagram():
    tests = json.loads((R / "main_friedman.json").read_text())
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 4.6))
    for ax, key, label in ((axes[0], "roc_auc", "ROC-AUC"), (axes[1], "f1", "F1")):
        t = tests[key]
        ranks = pd.Series(t["avg_ranks"]).sort_values()
        k = len(ranks)
        ax.set_xlim(0.8, k + 0.2)
        ax.set_ylim(-1.6, 1.2)
        ax.axis("off")
        ax.plot([1, k], [0, 0], color=TEXT, lw=1)
        for r in range(1, k + 1):
            ax.plot([r, r], [0, 0.08], color=TEXT, lw=1)
            ax.text(r, 0.15, str(r), ha="center", fontsize=8, color=TEXT2)
        for i, (m, r) in enumerate(ranks.items()):
            yy = -0.35 - 0.25 * i
            ax.plot([r, r], [0, yy], color=MODEL_COLORS[m], lw=1.5)
            ax.plot(r, 0, "o", color=MODEL_COLORS[m], markersize=8, markeredgecolor="white")
            ax.text(r + 0.04 if r < (k + 1) / 2 else r - 0.04, yy, f"{m} ({r:.2f})",
                    ha="left" if r < (k + 1) / 2 else "right", va="center", fontsize=8.5)
        # CD bar
        ax.plot([1, 1 + t["cd"]], [0.6, 0.6], color=TEXT, lw=2)
        ax.text(1 + t["cd"] / 2, 0.7, f"CD = {t['cd']:.2f}", ha="center", fontsize=8)
        # cliques: models whose ranks differ by < CD are joined
        vals = ranks.to_numpy()
        cliques, y0 = [], -1.45
        for i in range(k):
            j = max(jj for jj in range(k) if vals[jj] - vals[i] < t["cd"])
            if j > i and not any(a <= i and j <= b for a, b in cliques):
                cliques.append((i, j))
        for n, (i, j) in enumerate(cliques):
            ax.plot([vals[i] - 0.03, vals[j] + 0.03], [y0 + 0.1 * n] * 2, color=TEXT, lw=3,
                    solid_capstyle="round")
        ax.text(k + 0.2, 0.6, f"{label}: Friedman p = {t['p_value']:.1e}", ha="right", fontsize=9,
                fontweight="bold")
    fig.suptitle("Average rank across 25 trials (1 = best); joined models are not significantly different",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    _save(fig, "results_cd_diagram")


def fig_confusion():
    oof = pd.read_csv(R / "main_oof_trial0.csv")
    m = "XGBoost"
    cm = confusion_matrix(oof[LABEL], oof[f"pred::{m}"].astype(int))
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cce3fd", "#1b64be"]))
    labels = [["Correctly not flagged", "False alarm"], ["Missed at-risk", "Correctly flagged"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{labels[i][j]}\n({cm[i, j] / cm[i].sum():.0%} of row)",
                    ha="center", va="center", fontsize=9, color="white" if cm[i, j] > cm.max() * 0.5 else TEXT)
    ax.set_xticks([0, 1], ["Predicted: not at risk", "Predicted: at risk"])
    ax.set_yticks([0, 1], ["Actual: not at risk", "Actual: at risk"])
    ax.grid(False)
    miss = cm[1, 0] / cm[1].sum()
    ax.set_title(f"XGBoost at the default threshold misses\n{miss:.0%} of at-risk students", fontsize=11)
    _save(fig, "results_confusion_xgboost")


def fig_threshold():
    t = pd.read_csv(R / "threshold_table.csv")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for col, c, lab in (("recall", SLOTS[1], "Recall (at-risk students caught)"),
                        ("precision", SLOTS[0], "Precision (flags that are correct)"),
                        ("flagged_pct", GREY, "Share of all students flagged")):
        ax.plot(t["threshold"], t[col], color=c, marker="o", markersize=4,
                ls="--" if col == "flagged_pct" else "-")
        ax.text(t["threshold"].iloc[-1] + 0.01, t[col].iloc[-1], lab, fontsize=8.5, va="center")
    row = t.iloc[(t["recall"] - 0.85).abs().argsort().iloc[0]]
    ax.axvline(row["threshold"], color=GREY, lw=1, ls=":")
    ax.text(row["threshold"] + 0.01, 0.12,
            f"threshold {row['threshold']:.2f}: recall {row['recall']:.0%},\nprecision {row['precision']:.0%}, "
            f"flags {row['flagged_pct']:.0%} of students", fontsize=8.5)
    ax.set(xlabel="Decision threshold on XGBoost risk score", ylim=(0, 1.02), xlim=(0.08, 0.92))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_title("Lowering the threshold trades false alarms for fewer missed students", pad=22)
    _subtitle(ax, "Out-of-fold predictions; a missed at-risk student costs more than an extra check-in email")
    fig.subplots_adjust(right=0.75)
    _save(fig, "results_threshold")


def fig_sweep():
    s = pd.read_csv(R / "sweep_summary.csv")
    pop = pd.read_csv(R / "sweep_population.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, m, label in ((axes[0], "roc_auc", "ROC-AUC"), (axes[1], "f1", "F1")):
        for mod in MODEL_NAMES:
            d = s[s["model"] == mod].sort_values("cutoff")
            ax.plot(d["cutoff"], d[f"{m}_mean"], color=MODEL_COLORS[mod], marker="o", markersize=4)
            ax.fill_between(d["cutoff"], d[f"{m}_mean"] - d[f"{m}_std"], d[f"{m}_mean"] + d[f"{m}_std"],
                            color=MODEL_COLORS[mod], alpha=0.12, lw=0)
            ax.text(d["cutoff"].iloc[-1] + 0.01, d[f"{m}_mean"].iloc[-1], mod, fontsize=8, va="center")
        ax.axvline(0.5, color=GREY, ls="--", lw=1)
        ax.set_xticks(pop["cutoff"], [f"{c:.0%}\n(~wk {d / 7:.0f})" for c, d in
                                       zip(pop["cutoff"], pop["median_cutoff_day"])], fontsize=8)
        ax.set_xlim(0.07, 0.88)
        ax.set_xlabel("Cut-off (fraction of course elapsed)")
        ax.set_title(label, loc="left")
    xgb = s[s["model"] == "XGBoost"].set_index("cutoff")["roc_auc_mean"]
    fig.suptitle(f"Useful predictions are possible early: XGBoost ROC-AUC is {xgb.loc[0.2]:.2f} at 20% of the course "
                 f"and {xgb.loc[0.5]:.2f} at the midpoint", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.text(0.01, -0.02, "Bands = ±1 SD over 5 trials × 10 folds. At each cut-off, students who have already "
             "withdrawn are excluded, so the population shrinks as the cut-off moves later.",
             fontsize=8, color=TEXT2)
    fig.tight_layout()
    _save(fig, "results_cutoff_sweep")


ABLATION_ORDER = ["All features", "All except Demographics", "All except Forum", "All except Engagement",
                  "All except Assessment", "Assessment only", "Engagement only", "Forum only",
                  "Demographics only"]


def fig_ablation():
    s = pd.read_csv(R / "ablation_summary.csv")
    models = ["XGBoost", "Random Forest", "Logistic Regression"]
    order = [o for o in ABLATION_ORDER if o in set(s["feature_set"])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    h = 0.26
    for ax, m, label in ((axes[0], "roc_auc", "ROC-AUC"), (axes[1], "f1", "F1")):
        for k, mod in enumerate(models):
            d = s[s["model"] == mod].set_index("feature_set").loc[order]
            ypos = np.arange(len(order)) + (k - 1) * h
            ax.barh(ypos, d[f"{m}_mean"], height=h * 0.9, color=MODEL_COLORS[mod], label=mod,
                    xerr=d[f"{m}_std"], error_kw=dict(ecolor=GREY, lw=0.8))
        allv = s[(s["model"] == "XGBoost") & (s["feature_set"] == "All features")][f"{m}_mean"].iloc[0]
        ax.axvline(allv, color=GREY, ls="--", lw=1)
        for i, fs in enumerate(order):
            v = s[(s["model"] == "XGBoost") & (s["feature_set"] == fs)][f"{m}_mean"].iloc[0]
            ax.text(0.405 if m == "roc_auc" else 0.005, i - h, f"{v:.3f}", fontsize=7.5, va="center",
                    color=TEXT)
        ax.set_xlim(0.4 if m == "roc_auc" else 0, 0.95 if m == "roc_auc" else 0.85)
        ax.set_title(label, loc="left")
        ax.grid(axis="y", visible=False)
        ax.axhline(4.5, color="#dddddd", lw=1)
    axes[0].set_yticks(range(len(order)), order)
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Assessment behaviour carries the most signal; demographics add almost nothing on top",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.text(0.01, -0.02, "Top: remove one group from the full set.  Bottom: one group on its own.  "
             "Labels = XGBoost.  5 trials × 10-fold CV.", fontsize=8, color=TEXT2)
    fig.tight_layout()
    _save(fig, "results_ablation")


def fig_imbalance():
    s = pd.read_csv(R / "imbalance_summary.csv")
    names = {"smote": "SMOTE", "none": "No resampling", "weight": "Class weights"}
    models = ["XGBoost", "Random Forest", "Logistic Regression", "SVM"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, (m, label) in zip(axes, (("recall", "Recall"), ("precision", "Precision"), ("roc_auc", "ROC-AUC"))):
        w = 0.26
        for k, strat in enumerate(["none", "smote", "weight"]):
            d = s[s["imbalance"] == strat].set_index("model").loc[models]
            ax.bar(np.arange(len(models)) + (k - 1) * w, d[f"{m}_mean"], width=w * 0.9,
                   color=SLOTS[k], label=names[strat])
        ax.set_xticks(range(len(models)), [m_.replace("Logistic Regression", "Log. Reg.") for m_ in models],
                      fontsize=8.5)
        ax.set_ylim(0.6, 0.95)
        ax.set_title(label, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("SMOTE and class weights both raise recall at some cost in precision; ROC-AUC is unchanged",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    _save(fig, "results_imbalance")


def fig_generalization():
    g = pd.read_csv(R / "generalization.csv")
    main = pd.read_csv(R / "main_summary.csv").set_index("model")
    lomo = g[g["setting"] == "Leave-one-module-out"]
    mods = sorted(lomo["held_out"].unique())
    models = ["XGBoost", "Random Forest", "Logistic Regression"]
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.26
    for k, mod in enumerate(models):
        d = lomo[lomo["model"] == mod].set_index("held_out").loc[mods]
        ax.bar(np.arange(len(mods)) + (k - 1) * w, d["roc_auc"], width=w * 0.9, color=MODEL_COLORS[mod],
               label=mod)
    temporal = g[(g["setting"].str.startswith("Temporal")) & (g["model"] == "XGBoost")]["roc_auc"].iloc[0]
    ax.axhline(main.loc["XGBoost", "roc_auc_mean"], color=GREY, ls="--", lw=1)
    ax.text(len(mods) - 0.5, main.loc["XGBoost", "roc_auc_mean"] + 0.004,
            f"XGBoost, random CV: {main.loc['XGBoost', 'roc_auc_mean']:.3f}", ha="right", fontsize=8,
            color=TEXT2)
    ax.set_xticks(range(len(mods)), [f"Module {m}\n(n={int(lomo[lomo['held_out'] == m]['n_test'].iloc[0]):,})"
                                     for m in mods], fontsize=8.5)
    ax.set_ylim(0.75, 0.97)
    ax.set_ylabel("ROC-AUC on held-out module")
    ax.legend(fontsize=8, loc="upper left", ncol=3)
    ax.grid(axis="x", visible=False)
    ax.set_title("The model transfers to unseen modules, with some variation by module", pad=22)
    _subtitle(ax, f"Train on six modules, test on the seventh.  Train 2013 → test 2014 (XGBoost): "
                  f"ROC-AUC {temporal:.3f}")
    _save(fig, "results_generalization")


def fig_fairness():
    f = pd.read_csv(R / "fairness.csv")
    f = f[f["variant"] == "With demographics"]
    attrs = ["Gender", "Age band", "Disability", "IMD band (deprivation)", "Highest education"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), sharey=True)
    labels, ypos, y = [], [], 0
    rows = []
    for a in attrs:
        d = f[f["attribute"] == a]
        labels.append(a)
        ypos.append(y)
        rows.append(None)
        y += 1
        for _, r in d.iterrows():
            labels.append(f"   {r['group']}  (n={r['n']:,})")
            ypos.append(y)
            rows.append(r)
            y += 1
    for ax, m, label, c in ((axes[0], "recall", "Recall: share of at-risk students caught", SLOTS[1]),
                            (axes[1], "false_positive_rate", "False-positive rate: share of others flagged",
                             SLOTS[0])):
        overall = None
        for yy, r in zip(ypos, rows):
            if r is None:
                continue
            ax.plot([0, r[m]], [yy, yy], color="#e0e0e0", lw=1)
            ax.plot(r[m], yy, "o", color=c, markersize=8, markeredgecolor="white")
            ax.text(r[m] + 0.01, yy, f"{r[m]:.2f}", va="center", fontsize=7.5)
        oof = pd.read_csv(R / "main_oof_trial0.csv")
        yv, pv = oof[LABEL], oof["pred::XGBoost"]
        overall = ((yv == 1) & (pv == 1)).sum() / (yv == 1).sum() if m == "recall" else \
            ((yv == 0) & (pv == 1)).sum() / (yv == 0).sum()
        ax.axvline(overall, color=GREY, ls="--", lw=1)
        ax.set_title(label, loc="left", fontsize=10)
        ax.set_xlim(0, 1)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, labels, fontsize=8.5)
    for t, r in zip(axes[0].get_yticklabels(), rows):
        if r is None:
            t.set_fontweight("bold")
    axes[0].invert_yaxis()
    fig.suptitle("Error rates differ by subgroup, mostly tracking each group's base rate (XGBoost, out-of-fold)",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    _save(fig, "results_fairness")


def fig_shap():
    import shap
    d = pd.read_pickle(R / "shap_xgboost.pkl")
    expl = shap.Explanation(values=d["values"], base_values=d["base_values"], data=d["data"].to_numpy(),
                            feature_names=list(d["data"].columns))
    plt.figure()
    shap.plots.beeswarm(expl, max_display=15, show=False, plot_size=(9, 6.5))
    ax = plt.gca()
    ax.set_title("What drives the XGBoost risk score (SHAP, held-out students)", loc="left",
                 fontweight="bold", fontsize=12)
    ax.set_xlabel("SHAP value (impact on log-odds of being at risk)")
    fig = plt.gcf()
    _save(fig, "results_shap_beeswarm")

    gi = pd.read_csv(R / "shap_group_importance.csv")
    fig, ax = plt.subplots(figsize=(7, 2.8))
    gi = gi.sort_values("mean_abs_shap")
    ax.barh(gi["group"], gi["mean_abs_shap"], color=[GROUP_COLORS[g] for g in gi["group"]], height=0.6)
    for i, v in enumerate(gi["mean_abs_shap"]):
        ax.text(v + 0.01, i, f"{v / gi['mean_abs_shap'].sum():.0%}", va="center", fontsize=9)
    ax.set_xlabel("Total mean |SHAP| of the group's features")
    ax.grid(axis="y", visible=False)
    ax.set_title("Share of model attribution by feature group", loc="left")
    _save(fig, "results_shap_groups")

    # Three illustrative held-out students: a confident catch, a borderline case, a miss.
    meta, score = d["meta"].reset_index(drop=True), d["score"]
    y = meta[LABEL].to_numpy()
    picks = {
        "Flagged correctly (high risk)": int(np.argmax(np.where(y == 1, score, -1))),
        "Borderline case": int(np.argmin(np.abs(score - 0.5))),
        "Missed: at risk but scored low": int(np.argmin(np.where(y == 1, score, 2))),
    }
    for i, (title, idx) in enumerate(picks.items(), start=1):
        plt.figure()
        shap.plots.waterfall(expl[idx], max_display=10, show=False)
        fig = plt.gcf()
        fig.set_size_inches(8, 5)
        plt.title(f"{title}: risk score {score[idx]:.2f}, actual result {meta.loc[idx, 'final_result']}",
                  loc="left", fontsize=10.5, fontweight="bold")
        _save(fig, f"results_shap_student_{i}")


EDA_FIGS = [fig_outcomes, fig_weekly_clicks, fig_withdrawal_timing, fig_cutoff_timeline,
            fig_feature_distributions]
RESULT_FIGS = {
    fig_model_comparison: ["main_folds.csv", "baselines_summary.csv"],
    fig_roc_pr: ["main_oof_trial0.csv"],
    fig_cd_diagram: ["main_friedman.json"],
    fig_confusion: ["main_oof_trial0.csv"],
    fig_threshold: ["threshold_table.csv"],
    fig_sweep: ["sweep_summary.csv"],
    fig_ablation: ["ablation_summary.csv"],
    fig_imbalance: ["imbalance_summary.csv"],
    fig_generalization: ["generalization.csv", "main_summary.csv"],
    fig_fairness: ["fairness.csv", "main_oof_trial0.csv"],
    fig_shap: ["shap_xgboost.pkl"],
}

if __name__ == "__main__":
    import sys
    only = set(sys.argv[1:])
    for fn in EDA_FIGS:
        if not only or fn.__name__ in only:
            fn()
    for fn, needs in RESULT_FIGS.items():
        if only and fn.__name__ not in only:
            continue
        if all((R / n).exists() for n in needs):
            fn()
        else:
            print(f"  skip {fn.__name__} (missing {[n for n in needs if not (R / n).exists()]})")
