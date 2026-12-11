# Results slides. exec'd inside deck_build.py (shares add, colours, pd, R, json).
GREY = "#4C6358"
main = pd.read_csv(R / "main_summary.csv").set_index("model")
base = pd.read_csv(R / "baselines_summary.csv").set_index("model")
fried = json.loads((R / "main_friedman.json").read_text())
gen = pd.read_csv(R / "generalization.csv")
shapg = pd.read_csv(R / "shap_group_importance.csv")
shapf = pd.read_csv(R / "shap_importance.csv")
thr = pd.read_csv(R / "threshold_table.csv")
fair = pd.read_csv(R / "fairness.csv")
GCOL = {"Engagement": LIME, "Assessment": AMBER, "Forum": SKY, "Demographics": CORAL}


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def hrow(label, frac, val, col, k, lw=360, sub=""):
    return (f'<div class="hbar rise" style="--i:{k};grid-template-columns:{lw}px 1fr 160px">'
            f'<p class="body" style="color:{TEXT};font-weight:700">{label}{sub}</p>'
            f'<div class="track"><div class="bar barx" style="--i:{k};--c:{col};width:{100 * frac:.1f}%;height:40px"></div></div>'
            f'<p class="mval">{val}</p></div>')


# ---------------------------------------------------------------- models
order_m = main.sort_values("roc_auc_mean", ascending=False).index.tolist()
rows = (f'<div class="mrow head"><p class="label">Model</p><p class="label">ROC-AUC · from 0.5</p>'
        f'<p class="label" style="text-align:right">AUC</p><p class="label" style="text-align:right">Precision</p><p class="label" style="text-align:right">Recall</p></div>')
for k, m in enumerate(order_m):
    r = main.loc[m]
    col = LIME if m == "XGBoost" else GREY
    rows += (f'<div class="mrow rise" style="--i:{k + 3}"><p class="mname">{m}</p>'
             f'<div class="track" style="display:flex;align-items:center"><div class="bar barx" style="--i:{k + 3};--c:{col};width:{(r.roc_auc_mean - .5) / .5 * 100:.1f}%"></div></div>'
             f'<p class="mval" style="color:{LIME if m == "XGBoost" else TEXT}">{r.roc_auc_mean:.3f}</p><p class="mval">{r.precision_mean:.2f}</p><p class="mval">{r.recall_mean:.2f}</p></div>')
x, nb = main.loc["XGBoost"], main.loc["Naive Bayes"]
add("models", f"""
<h2 class="t rise" style="--i:1">XGBOOST WINS · BARELY</h2>
<p class="sub rise" style="--i:2">Average over 25 repeats of 10-fold cross-validation, 24,612 students at the midpoint.</p>
<div>{rows}</div>
""", f"""Here are the headline numbers. Each row is one model, averaged over twenty-five repeats of ten-fold cross-validation, so two hundred and fifty test folds each.

The bar is ROC-AUC, which measures how well the model ranks at-risk students above everyone else. 0.5 is a coin flip, 1.0 is perfect. XGBoost comes out on top at {x.roc_auc_mean:.3f}, then Random Forest at {main.loc['Random Forest'].roc_auc_mean:.3f}, Logistic Regression {main.loc['Logistic Regression'].roc_auc_mean:.3f}, SVM {main.loc['SVM'].roc_auc_mean:.3f}. Naive Bayes is clearly behind at {nb.roc_auc_mean:.3f}.

The honest headline is that the top four are within about one point of AUC of each other. The standard deviations are around 0.006, so the run-to-run noise is about the same size as the gaps.

The models also make different trade-offs. XGBoost is the most precise: when it flags someone, {pct(x.precision_mean)} of the time that student really is at risk, but it catches {pct(x.recall_mean)} of them. Logistic Regression catches more, {pct(main.loc['Logistic Regression'].recall_mean)}, but with more false alarms. On F1 they're all about 0.77.

So the takeaway is: the features do the heavy lifting, not the choice of algorithm. Even plain logistic regression gets you most of the way.""", section=None)

# ---------------------------------------------------------------- ranks (Friedman / Nemenyi)
fa = fried["roc_auc"]
ranks = fa["avg_ranks"] if isinstance(fa["avg_ranks"], dict) else json.loads(fa["avg_ranks"].replace("'", '"'))
cd = fa["cd"]
W, L0, L1 = 1664, 120, 1544
def rx(r):
    return L0 + (r - 1) / 4 * (L1 - L0)
svg = f'<svg class="fadein" style="--i:3" aria-label="Average ranks on ROC-AUC: XGBoost 1, Random Forest 2, Logistic Regression 3, SVM 4, Naive Bayes 5; critical difference {cd:.2f}." viewBox="0 0 {W} 400" width="{W}" height="400" xmlns="http://www.w3.org/2000/svg">'
svg += f'<line x1="{L0}" x2="{L1}" y1="150" y2="150" stroke="#ECF3EE" stroke-opacity="0.35" stroke-width="3"/>'
for r in range(1, 6):
    svg += f'<line x1="{rx(r):.0f}" x2="{rx(r):.0f}" y1="136" y2="164" stroke="#ECF3EE" stroke-opacity="0.35" stroke-width="3"/>'
    svg += f'<text x="{rx(r):.0f}" y="110" fill="{MUTED}" font-family="JetBrains Mono" font-weight="700" font-size="28" text-anchor="middle">{r}</text>'
for m, r in ranks.items():
    col = LIME if m == "XGBoost" else (SKY if m != "Naive Bayes" else CORAL)
    svg += f'<circle cx="{rx(r):.0f}" cy="150" r="20" fill="{col}" stroke="#0A1512" stroke-width="4"/>'
    svg += f'<text x="{rx(r):.0f}" y="218" fill="{TEXT}" font-family="Inter" font-weight="800" font-size="32" text-anchor="middle">{m.replace("Logistic Regression", "Log. Regression")}</text>'
cdw = cd / 4 * (L1 - L0)
svg += (f'<line x1="{L0}" x2="{L0 + cdw:.0f}" y1="320" y2="320" stroke="{AMBER}" stroke-width="6"/>'
        f'<line x1="{L0}" x2="{L0}" y1="304" y2="336" stroke="{AMBER}" stroke-width="6"/><line x1="{L0 + cdw:.0f}" x2="{L0 + cdw:.0f}" y1="304" y2="336" stroke="{AMBER}" stroke-width="6"/>'
        f'<text x="{L0 + cdw + 28:.0f}" y="330" fill="{AMBER}" font-family="JetBrains Mono" font-weight="700" font-size="28">CRITICAL DIFFERENCE = {cd:.2f} RANKS</text></svg>')
add("ranks", f"""
<h2 class="t rise" style="--i:1">SAME ORDER · 25 OF 25</h2>
<p class="sub rise" style="--i:2">Average rank of each model on ROC-AUC across the 25 repeats (1 = best). The amber bar is the gap needed to call two models different.</p>
<div class="chart" style="height:400px">{svg}</div>
""", f"""Are those small gaps real? I tested it two ways.

First, the Friedman test, which ranks the five models within each of the twenty-five repeats. The ranking on ROC-AUC was identical in every single repeat: XGBoost first, Random Forest second, Logistic Regression third, SVM fourth, Naive Bayes last. That gives a chi-squared of {fa['friedman_chi2']:.0f} and a p-value around ten to the minus twenty.

The amber bar is the Nemenyi critical difference, {cd:.2f} ranks. Models closer together than that aren't distinguishable by this test, so by Nemenyi, neighbours like XGBoost and Random Forest are not significantly different, but XGBoost versus Logistic Regression, SVM or Naive Bayes is.

Second, pairwise Wilcoxon signed-rank tests with Holm correction, which are more sensitive. Those call every pair significant on AUC, because the ordering never flips.

One caveat I want to be upfront about: the twenty-five repeats reuse the same data, so these p-values are optimistic. That's why I focus on effect size: statistically real, but the top four are within about a point of AUC. In practice, any of them would do.

And the ranking depends on the metric: on F1 the SVM ranks first, and on recall Logistic Regression does.""")

# ---------------------------------------------------------------- vs rules
br = base.loc["Missed assessment OR low engagement"]
add("rules", f"""
<h2 class="t rise" style="--i:1">BEATS THE RULE OF THUMB</h2>
<p class="sub rise" style="--i:2">Of the students each method flags, how many are really at risk, when both catch about {pct(x.recall_mean)} of them.</p>
<div class="big2">
<div class="kpi rise" style="--i:3"><p class="num" style="color:{GREY}">{pct(br.precision_mean)}</p><p class="h3" style="margin-top:24px">Simple rule</p><p class="body" style="margin-top:12px">Missed any coursework, or clicks under half the median</p></div>
<div class="kpi rise" style="--i:4"><p class="num">{pct(x.precision_mean)}</p><p class="h3" style="margin-top:24px">MIDAS (XGBoost)</p><p class="body" style="margin-top:12px">All 43 features</p></div>
</div>
""", f"""Is a machine-learning model even needed? A tutor could just use a rule of thumb. So I tested three rules a teacher might actually use.

The best one was: flag the student if they've missed any coursework so far, or if their clicks are under half the course median. That rule catches {pct(br.recall_mean)} of the at-risk students, which is about the same as XGBoost's {pct(x.recall_mean)}.

The difference is in the false alarms. Of the students the rule flags, only {pct(br.precision_mean)} are really at risk. With the model, it's {pct(x.precision_mean)}. Same students caught, but roughly half as many wasted interventions. For an adviser with a limited number of hours, that matters.

In ROC-AUC terms, the rule scores {br.roc_auc_mean:.2f} versus the model's {x.roc_auc_mean:.3f}. And for completeness, flagging everyone gets an F1 of {base.loc['Flag everyone'].f1_mean:.2f}, which is the floor any model has to beat.""")

# ---------------------------------------------------------------- signals (SHAP groups)
tot = shapg.mean_abs_shap.sum()
sg = shapg.assign(share=shapg.mean_abs_shap / tot).sort_values("share", ascending=False)
bars = "".join(hrow(r.group, r.share / sg.share.max(), pct(r.share), GCOL[r.group], k + 3) for k, r in enumerate(sg.itertuples()))
share = dict(zip(sg.group, sg.share))
add("signals", f"""
<h2 class="t rise" style="--i:1">COURSEWORK SPEAKS LOUDEST</h2>
<p class="sub rise" style="--i:2">How much each feature group drives XGBoost's predictions (share of mean |SHAP| value).</p>
<div>{bars}</div>
""", f"""Now the second half of the question: which signals matter?

I used SHAP values on the XGBoost model. For every student, SHAP splits the prediction into a contribution from each feature, and averaging the size of those contributions tells you how much the model leans on each feature. Here I've summed them by group.

Assessment behaviour is about half of it, {pct(share['Assessment'])}: whether coursework was submitted, whether it was late, and the scores. Engagement with the course website is next at {pct(share['Engagement'])}. Demographics, things like prior education and deprivation, contribute only {pct(share['Demographics'])}. And forum activity is almost nothing, {pct(share['Forum'])}.

That's the encouraging part for an early-warning system: what students do matters far more than who they are. It's also actionable: you can't change someone's background, but you can chase a missing assignment.""")

# ---------------------------------------------------------------- top features
NICE = {"missing_rate": "Share of coursework missed", "days_since_last_active": "Days since last login",
        "weighted_score": "Weighted coursework score", "n_missing": "Assignments missed",
        "engagement_trend": "Activity fading or growing", "last14_clicks": "Clicks in the last 2 weeks",
        "min_score": "Lowest score", "education_ord": "Prior education"}
top = shapf.head(5)
bars = "".join(hrow(NICE.get(r.feature, r.feature), r.mean_abs_shap / top.mean_abs_shap.max(), f"{r.mean_abs_shap:.2f}", GCOL[r.group], k + 3, lw=560) for k, r in enumerate(top.itertuples()))
legend = '<div class="legend rise" style="--i:2">' + "".join(f'<div class="lg" style="--c:{GCOL[g]}"><div></div><p>{g.upper()}</p></div>' for g in ["Assessment", "Engagement"]) + '</div>'
add("top", f"""
<h2 class="t rise" style="--i:1">TOP 5 WARNING SIGNS</h2>
<p class="sub rise" style="--i:2">The five features that move XGBoost's predictions most (mean |SHAP| value, higher = more influence).</p>
{legend}
<div>{bars}</div>
""", """Zooming in to individual features, here are the top five.

Number one, by a distance: the share of coursework missed so far. A student who has skipped even one of the first assignments is a strong signal.

Two: days since the student last logged in at the cut-off. Recency beats volume: someone who clicked a lot in week two and nothing since is in trouble.

Three: the weighted coursework score so far. Four: the raw count of missed assignments, which overlaps with number one. Five: the engagement trend, whether activity in the second half of the window is fading compared with the first half.

Notice what's not here: total clicks, demographics, and the forum. All five are things a tutor could see in the system and act on today. The top demographic feature, prior education, is in eighth place.""")

# ---------------------------------------------------------------- who we miss
prof = [("Missed any coursework", "82%", "15%", "12%"),
        ("Median score so far", "60", "72", "79"),
        ("Days since last login", "37", "3", "3"),
        ("Clicks vs course median", "0.37×", "1.01×", "1.31×")]
hd = (f'<div class="mrow head" style="grid-template-columns:600px 1fr 1fr 1fr"><p class="label"></p>'
      f'<p class="label" style="text-align:right;color:{AMBER}">Caught · 6,610</p><p class="label" style="text-align:right;color:{CORAL}">Missed · 2,617</p><p class="label" style="text-align:right;color:{SKY}">Not at risk</p></div>')
body = "".join(f'<div class="mrow rise" style="--i:{k + 3};grid-template-columns:600px 1fr 1fr 1fr"><p class="mname">{a}</p><p class="mval">{b}</p><p class="mval" style="color:{CORAL}">{c}</p><p class="mval">{d}</p></div>' for k, (a, b, c, d) in enumerate(prof))
add("missed", f"""
<h2 class="t rise" style="--i:1">WHO WE MISS</h2>
<p class="sub rise" style="--i:2">At-risk students XGBoost caught vs missed, compared with students who passed. Values at the midpoint.</p>
<div>{hd}{body}</div>
""", """Every model makes mistakes, and it's worth asking who it misses.

At the default threshold, XGBoost misses about two thousand six hundred of the nine thousand two hundred at-risk students. This table compares them with the ones it caught and with the students who passed.

The caught students look the way you'd expect: most have missed coursework, their median score is 60, and they haven't logged in for over a month.

The missed students look almost exactly like the students who pass. Eighty-five percent haven't missed anything, their median score is 72, they logged in three days ago, and they click about as much as the median student.

So these students aren't being missed because the model is bad; at the midpoint, there's nothing in the data to distinguish them yet. Whatever goes wrong for them happens in the second half of the course. That's an important limit of any midpoint system: it finds students who are already struggling, not ones who are about to. A second checkpoint later in the course would be the natural fix.""")

# ---------------------------------------------------------------- threshold
def tr(t):
    return thr.iloc[(thr.threshold - t).abs().argmin()]
cards = ""
for k, (t, name, col) in enumerate([(0.3, "Wide net", SKY), (0.5, "Default", LIME), (0.7, "Cautious", AMBER)]):
    r = tr(t)
    cards += (f'<div class="card rise" style="--i:{k + 3};border-top:10px solid {col};padding:44px 40px">'
              f'<p class="label" style="color:{col}">Threshold {t:.1f} · {name}</p>'
              f'<p class="num" style="font-size:150px;color:{TEXT};margin-top:28px">{pct(r.recall)}</p><p class="h3" style="font-size:36px;margin-top:8px">of at-risk caught</p>'
              f'<p class="body" style="margin-top:28px">{pct(r.precision)} of flags correct<br>{pct(r.flagged_pct)} of students flagged</p></div>')
r3, r5, r7 = tr(.3), tr(.5), tr(.7)
add("threshold", f"""
<h2 class="t rise" style="--i:1">PICK YOUR ALERT LINE</h2>
<p class="sub rise" style="--i:2">The same XGBoost model at three alert thresholds, applied to all 24,612 students.</p>
<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:32px">{cards}</div>
""", f"""A model doesn't flag students on its own; it gives each one a risk score, and someone has to choose the cut-off for an alert. This is a policy decision, not a technical one.

At the default of 0.5, the model catches {pct(r5.recall)} of at-risk students, {pct(r5.precision)} of its flags are correct, and it flags {pct(r5.flagged_pct)} of the class.

Drop the threshold to 0.3, a wide net, and you catch {pct(r3.recall)}, but now only {pct(r3.precision)} of flags are right and you're flagging {pct(r3.flagged_pct)} of students. In numbers, that's {int(r3.false_alarms):,} false alarms instead of {int(r5.false_alarms):,}.

Raise it to 0.7 and almost every flag is right, {pct(r7.precision)}, but you miss four in ten at-risk students.

Which one is right depends on the intervention. If it's a cheap, friendly email, cast the wide net. If it's a tutor's phone call or a meeting, you want the cautious setting. A real deployment should choose this with the people doing the interventions.""")

# ---------------------------------------------------------------- generalization
gx = gen[gen.model == "XGBoost"]
tmp = gx[gx.setting.str.startswith("Temporal")].iloc[0]
lomo = gx[gx.setting == "Leave-one-module-out"].sort_values("roc_auc", ascending=False)
rows = hrow("Usual CV", (x.roc_auc_mean - .5) / .5, f"{x.roc_auc_mean:.3f}", GREY, 3, lw=420)
rows += hrow("2013 → 2014", (tmp.roc_auc - .5) / .5, f"{tmp.roc_auc:.3f}", SKY, 4, lw=420)
for k, r in enumerate(lomo.itertuples()):
    rows += hrow(f"New module {r.held_out}", (r.roc_auc - .5) / .5, f"{r.roc_auc:.3f}", LIME, k + 5, lw=420)
add("generalize", f"""
<h2 class="t rise" style="--i:1">NEW COURSE? STILL WORKS</h2>
<p class="sub rise" style="--i:2">XGBoost ROC-AUC on a year or a whole module it never trained on (bars start at 0.5).</p>
<div>{rows.replace('class="hbar rise" style="', 'class="hbar rise" style="margin:0 0 4px;').replace('height:40px', 'height:30px')}</div>
""", f"""Cross-validation mixes students from every course into training and test. But a real system would be trained on past courses and then used on a new one. So I tested two harder settings.

Temporal: train only on the 2013 courses and test on 2014. AUC drops just slightly, from {x.roc_auc_mean:.3f} to {tmp.roc_auc:.3f}.

Leave one module out: train on six modules and test on the seventh, which the model has never seen. That's a tough test, because the modules are different subjects with different course designs. AUC ranges from {lomo.roc_auc.min():.2f} to {lomo.roc_auc.max():.2f}. The weakest is module AAA, the smallest module, with fewer than seven hundred students and a much lower at-risk rate.

So performance carries over to new years and new courses with only a modest drop. That's mainly because the strongest features, missed coursework and recency, mean the same thing in any course. The relative-clicks features help here too, since they compare each student with their own course.""")

# ---------------------------------------------------------------- fairness
imd = fair[fair.attribute.str.startswith("IMD")]
wd = imd[imd.variant == "With demographics"].reset_index(drop=True)
wo = imd[imd.variant == "Without demographics"].reset_index(drop=True)
MX = 0.15
LBL = ["Most deprived 20%", "20–40%", "40–60%", "60–80%", "Least deprived 20%"]
rows = ""
for k in range(len(wd)):
    a, b = wd.false_positive_rate[k], wo.false_positive_rate[k]
    rows += (f'<div class="hbar rise" style="--i:{k + 4};grid-template-columns:420px 1fr 260px;margin:0 0 20px">'
             f'<p class="body" style="color:{TEXT};font-weight:700">{LBL[k]}</p>'
             f'<div class="track" style="height:auto;display:flex;flex-direction:column;gap:6px">'
             f'<div class="bar barx" style="--i:{k + 4};--c:{CORAL};width:{a / MX * 100:.1f}%;height:26px"></div>'
             f'<div class="bar barx" style="--i:{k + 4};--c:{SKY};width:{b / MX * 100:.1f}%;height:26px"></div></div>'
             f'<p class="mval">{pct(a, 1)} · <span style="color:{SOFT}">{pct(b, 1)}</span></p></div>')
legend = (f'<div class="legend rise" style="--i:3"><div class="lg" style="--c:{CORAL}"><div></div><p>WITH DEMOGRAPHICS</p></div>'
          f'<div class="lg" style="--c:{SKY}"><div></div><p>WITHOUT DEMOGRAPHICS</p></div></div>')
gap_w = wd.false_positive_rate.iloc[0] - wd.false_positive_rate.iloc[-1]
gap_o = wo.false_positive_rate.iloc[0] - wo.false_positive_rate.iloc[-1]
g = fair[(fair.attribute == "Gender")].set_index(["variant", "group"])
add("fairness", f"""
<h2 class="t rise" style="--i:1">WHO GETS FALSE ALARMS?</h2>
<p class="sub rise" style="--i:2">False-alarm rate by neighbourhood deprivation: of students who went on to pass, the share flagged anyway.</p>
{legend}
<div>{rows}</div>
""", f"""Finally, fairness. An early-warning system that treats groups differently could do real harm, so I checked performance for each demographic group.

The good news first: ranking quality is very even. ROC-AUC is between about 0.86 and 0.91 for every group I looked at, across gender, age, disability, education and deprivation.

But error rates are not even. This chart shows the false-alarm rate by deprivation band, meaning students who actually passed but got flagged anyway. For students from the most deprived fifth of neighbourhoods, it's {pct(wd.false_positive_rate.iloc[0], 1)}. For the least deprived fifth, {pct(wd.false_positive_rate.iloc[-1], 1)}. That's two and a half times higher. Part of this is that deprived students genuinely have a higher at-risk rate, 48 versus 30 percent, so the model learns to flag them more readily.

The blue bars are the same model retrained without any demographic features. The gap shrinks from {100 * gap_w:.1f} to {100 * gap_o:.1f} percentage points, and the group AUCs move by less than half a point. It doesn't disappear, because behaviour itself correlates with deprivation.

There's a similar pattern for gender: the model catches {pct(g.loc[('With demographics', 'Female')].recall)} of at-risk women versus {pct(g.loc[('With demographics', 'Male')].recall)} of at-risk men.

My recommendation would be to drop demographics, since they add little accuracy, and to monitor error rates by group in any real deployment.""")

# ---------------------------------------------------------------- limits
add("limits", f"""
<h2 class="t rise" style="--i:1">LIMITS</h2>
<ul class="dots rise" style="--i:2">
<li>One university, 2013–2014</li>
<li>Scores counted as known on submission</li>
<li>Clicks are not learning</li>
<li>No hyperparameter tuning</li>
</ul>
""", """A few honest limitations.

One university, seven modules, two years, and quite a while ago. The temporal and leave-one-module-out tests help, but I can't claim this transfers to a different institution or a modern platform without testing.

Two: OULAD records when coursework was submitted, but not when the mark was released. I treat a score as known the moment the work is submitted, so in reality the model would see scores maybe two weeks later than I assume. That slightly flatters the results at the cut-off.

Three: clicks are a proxy. Someone who downloads all the PDFs on day one and studies offline looks disengaged to the model.

Four: I fixed the model settings in advance rather than tuning them, to keep the comparison fair and avoid tuning on the test folds. Nested tuning might squeeze out a little more, though given how close the models are, I doubt it changes the story.

And the prediction is only half of a system. Whether flagging students and reaching out actually improves outcomes is a separate question that needs an intervention study.""")

# ---------------------------------------------------------------- takeaways
tk = [(f"{x.roc_auc_mean:.3f}", LIME, "ROC-AUC at the midpoint, ahead of simple rules"),
      (pct(share["Assessment"]), AMBER, "of the signal is coursework behaviour"),
      (f"{wd.false_positive_rate.iloc[0] / wd.false_positive_rate.iloc[-1]:.1f}×", CORAL, "false alarms, most vs least deprived")]
items = "".join(f'<div class="rise" style="--i:{k + 2};display:grid;grid-template-columns:520px 1fr;align-items:center;gap:48px"><p class="num" style="color:{c};font-size:150px">{n}</p><p class="h3">{t}</p></div>' for k, (n, c, t) in enumerate(tk))
add("takeaways", f"""
<h2 class="t rise" style="--i:1">TAKEAWAYS</h2>
<div style="display:flex;flex-direction:column;gap:48px">{items}</div>
""", f"""To wrap up, three things to remember.

One: by the midpoint of a course, we can identify at-risk students with a ROC-AUC of about 0.9, and that's after removing the students who had already dropped out. It clearly beats the simple rules a tutor might use, with about half the false alarms at the same catch rate. And the choice of algorithm barely matters.

Two: what students do matters much more than who they are. Half of the model's signal comes from coursework: missed, late, and scored. Recency of login is the top engagement signal. Demographics add little, and the forum adds almost nothing.

Three: it's not equally accurate for everyone. Students from the most deprived neighbourhoods get false alarms at two and a half times the rate of the least deprived. Dropping demographics narrows that, and any real system should monitor it.

Thanks for listening, I'm happy to take questions.""")

# ---------------------------------------------------------------- end
add("end", f"""
<div class="grow"></div>
<h1 class="hero rise" style="--i:1">THANKS!</h1>
<p class="lead rise" style="--i:2;margin-top:40px;font-size:44px;font-weight:700">Questions?</p>
<div class="grow"></div>
<p class="label rise" style="--i:3;color:#24382C">MIDAS · Soumil Chhabra · COSC 329</p>
""", """Thank you. I'm happy to take any questions, about the method, the results or the fairness analysis.""", cls="accent", foot=False, bg=BG_ACCENT)
