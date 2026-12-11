"""Generate the Slides deck files (project/deck.json, deck.css, slides/*.html) from results/."""
import json, datetime, html
from pathlib import Path
import pandas as pd

REPO = Path("/Users/soumilchhabra/cosc329-soumilchhabra")
R = REPO / "results"
S = Path(__file__).parent
ROOT = S / "deck"
(ROOT / "project" / "slides").mkdir(parents=True, exist_ok=True)

LIME, SKY, AMBER, CORAL = "#C5F57A", "#7CC4FF", "#FFB65C", "#FF8A80"
INK, TEXT, SOFT, MUTED = "#0B1613", "#ECF3EE", "#B7CABF", "#8FA69A"

FONTS = "https://fonts.googleapis.com/css2?family=Silkscreen:wght@400;700&family=Inter:wght@400;500;700;800&family=JetBrains+Mono:wght@500;700&display=swap"

CSS = f"""
:root{{--ink:{INK};--text:{TEXT};--soft:{SOFT};--muted:{MUTED};--lime:{LIME};--sky:{SKY};--amber:{AMBER};--coral:{CORAL};
--px:'Silkscreen','Courier New',monospace;--mono:'JetBrains Mono','Courier New',monospace;--sans:'Inter',Arial,sans-serif}}
body{{font-family:var(--sans);color:var(--text)}}
section{{padding:128px;background:linear-gradient(165deg,#0A1512 0%,#11261F 100%);color:var(--text);font-family:var(--sans);counter-increment:page;display:flex;flex-direction:column}}
section.alt{{background:linear-gradient(165deg,#0B141C 0%,#132634 100%)}}
section.accent{{background:{LIME};color:{INK}}}
section.cover{{padding:128px}}
.bg{{position:absolute;left:0;top:0;width:1920px;height:1080px}}
.eyebrow{{font-family:var(--mono);font-weight:500;font-size:24px;letter-spacing:.18em;text-transform:uppercase;color:var(--lime);margin:0 0 20px}}
.t{{font-family:var(--px);font-weight:400;font-size:72px;line-height:1.05;letter-spacing:-.03em;color:var(--text);margin:0 0 40px}}
.hero{{font-family:var(--px);font-weight:400;font-size:132px;line-height:1;letter-spacing:-.05em;color:var(--text);margin:0}}
.statement{{font-family:var(--sans);font-weight:800;font-size:72px;line-height:1.15;letter-spacing:-.02em;color:var(--text);margin:0;max-width:1500px}}
.lead{{font-size:32px;line-height:1.45;color:var(--soft);margin:0;max-width:1300px}}
.body{{font-size:32px;line-height:1.4;color:var(--soft);margin:0}}
.h3{{font-family:var(--sans);font-weight:800;font-size:44px;line-height:1.15;letter-spacing:-.02em;color:var(--text);margin:0}}
.label{{font-family:var(--mono);font-weight:500;font-size:24px;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);margin:0}}
.num{{font-family:var(--px);font-weight:400;font-size:132px;line-height:1;letter-spacing:-.05em;color:var(--lime);margin:0}}
.mega{{font-family:var(--px);font-weight:400;font-size:400px;line-height:.9;letter-spacing:-.06em;color:var(--amber);margin:0}}
.lime{{color:var(--lime)}} .sky{{color:var(--sky)}} .amber{{color:var(--amber)}} .coral{{color:var(--coral)}} .soft{{color:var(--soft)}}
.card{{background:rgba(236,243,238,.05);border:2px solid rgba(236,243,238,.16);border-radius:24px;padding:36px}}
.foot{{position:absolute;left:128px;bottom:56px;width:1664px;display:flex;justify-content:space-between;align-items:center}}
.foot .label{{font-size:24px;color:#6F877B}}
.pg::after{{content:counter(page)}}
.chip{{font-family:var(--mono);font-weight:500;font-size:24px;letter-spacing:.08em;text-transform:uppercase;color:var(--text);background:rgba(236,243,238,.07);border:2px solid rgba(236,243,238,.22);border-radius:999px;padding:10px 24px;margin:0}}
.grow{{flex:1}}
.mid{{flex:1;display:flex;flex-direction:column;justify-content:center;gap:40px}}
.t{{margin-bottom:16px}}
.sub{{font-family:var(--sans);font-size:32px;line-height:1.35;color:var(--soft);margin:0}}
.legend{{display:flex;gap:40px;flex-wrap:wrap}}
.lg{{display:flex;align-items:center;gap:14px}}
.lg div{{width:28px;height:28px;border-radius:6px;background:var(--c)}}
.lg p{{font-family:var(--mono);font-weight:700;font-size:24px;letter-spacing:.06em;margin:0;color:var(--text)}}
.rise{{animation:rise .6s cubic-bezier(.2,.8,.2,1) both;animation-delay:calc(var(--i,0) * 110ms)}}
@keyframes rise{{from{{opacity:0;transform:translateY(28px)}}to{{opacity:1;transform:translateY(0)}}}}
.barx{{animation:barx .9s cubic-bezier(.2,.8,.2,1) both;animation-delay:calc(var(--i,0) * 90ms + 200ms);transform-origin:left center}}
@keyframes barx{{from{{transform:scaleX(0)}}to{{transform:scaleX(1)}}}}
.fadein{{animation:fadein .8s ease both;animation-delay:calc(var(--i,0) * 110ms)}}
@keyframes fadein{{from{{opacity:0}}to{{opacity:1}}}}
/* cover */
.meta{{display:flex;gap:64px;margin-top:56px}}
.meta .m{{border-left:4px solid var(--lime);padding-left:20px}}
.meta .mv{{font-family:var(--mono);font-weight:500;font-size:28px;color:var(--text);margin:6px 0 0}}
/* stats */
.stats{{display:grid;grid-template-columns:1fr 1fr;gap:56px 96px}}
.stat .num{{font-size:150px}}
.stat .label{{margin-top:16px;font-size:28px}}
/* timeline */
.tl{{display:flex;height:170px;border-radius:20px;overflow:hidden}}
.tl .see{{width:832px;background:var(--lime);display:flex;align-items:center;padding-left:40px}}
.tl .hide{{width:832px;background:rgba(236,243,238,.08);display:flex;align-items:center;padding-left:40px;border-left:6px solid var(--text)}}
.tl .see p{{font-family:var(--mono);font-weight:700;font-size:36px;letter-spacing:.1em;color:{INK};margin:0}}
.tl .hide p{{font-family:var(--mono);font-weight:700;font-size:36px;letter-spacing:.1em;color:var(--muted);margin:0}}
.cols2{{display:grid;grid-template-columns:1fr 1fr;gap:64px}}
.ticks{{display:flex;justify-content:space-between;margin:-24px 0 0}}
ul.dots{{margin:0;padding-left:44px;font-size:44px;line-height:1.5;color:var(--soft)}}
ul.dots li{{margin:0 0 8px}}
/* feature cards */
.fgrid{{display:grid;grid-template-columns:repeat(4,1fr);gap:28px}}
.fcard{{display:flex;flex-direction:column;gap:20px;border-top:10px solid var(--c);padding:44px 40px 52px}}
.fcard .num{{font-size:170px;color:var(--c)}}
.fcard .h3{{font-size:40px}}
/* pipeline */
.route{{display:grid;grid-template-columns:repeat(5,1fr);gap:28px;position:relative;margin-bottom:48px}}
.step{{display:flex;flex-direction:column;gap:20px}}
.dot{{width:120px;height:120px;border-radius:28px;background:var(--c);display:flex;align-items:center;justify-content:center}}
.dot p{{font-family:var(--px);font-size:64px;color:{INK};margin:0}}
.step .h3{{font-size:40px}}
.step .body{{font-size:32px}}
.chips{{display:flex;gap:16px;flex-wrap:wrap}}
/* accent */
.accent .hero{{color:{INK}}}
.accent .eyebrow{{color:{INK}}}
.accent .lead{{color:#24382C}}
/* chart labels */
.cl{{position:absolute;font-family:var(--mono);font-weight:700;font-size:24px;letter-spacing:.04em;margin:0;width:300px}}
.chart{{position:relative;width:1664px}}
/* rows (model table) */
.mrow{{display:grid;grid-template-columns:420px 1fr 170px 170px 170px;align-items:center;gap:24px;padding:18px 0;border-bottom:2px solid rgba(236,243,238,.1)}}
.mrow.head{{padding:0 0 12px}}
.mname{{font-weight:800;font-size:36px;margin:0;color:var(--text)}}
.mval{{font-family:var(--mono);font-weight:700;font-size:32px;margin:0;text-align:right;color:var(--text)}}
.track{{position:relative;height:40px}}
.bar{{height:28px;border-radius:6px;background:var(--c)}}
.hbar{{display:grid;grid-template-columns:360px 1fr 140px;align-items:center;gap:24px;margin:0 0 22px}}
.hbar .bar{{height:44px}}
.big2{{display:grid;grid-template-columns:1fr 1fr;gap:40px}}
.kpi .num{{font-size:150px}}
"""

BG = ('<svg class="bg" aria-label="" viewBox="0 0 1920 1080" width="1920" height="1080" xmlns="http://www.w3.org/2000/svg">'
      '<defs><pattern id="g" width="64" height="64" patternUnits="userSpaceOnUse"><path d="M64 0H0V64" fill="none" stroke="#ECF3EE" stroke-opacity="0.045" stroke-width="2"/></pattern>'
      '<radialGradient id="r" cx="0.85" cy="1.05" r="0.6"><stop offset="0" stop-color="#C5F57A" stop-opacity="0.16"/><stop offset="1" stop-color="#C5F57A" stop-opacity="0"/></radialGradient></defs>'
      '<rect width="1920" height="1080" fill="url(#g)"/><rect width="1920" height="1080" fill="url(#r)"/></svg>')
BG_ACCENT = ('<svg class="bg" aria-label="" viewBox="0 0 1920 1080" width="1920" height="1080" xmlns="http://www.w3.org/2000/svg">'
             '<defs><pattern id="g" width="64" height="64" patternUnits="userSpaceOnUse"><path d="M64 0H0V64" fill="none" stroke="#0B1613" stroke-opacity="0.08" stroke-width="2"/></pattern></defs>'
             '<rect width="1920" height="1080" fill="url(#g)"/></svg>')
FOOT = '<div class="foot"><p class="label">COSC 329 · AT-RISK BY MIDTERM</p><p class="label pg"></p></div>'

SLIDES = []


def esc(s):
    return html.escape(s, quote=False)


def add(sid, body, notes, cls="", foot=True, bg=BG, section=None):
    if '<h2 class="t' in body:
        head, rest = body.split('</h2>', 1)
        body = head + '</h2><div class="mid">' + rest + '</div>'
    sec = f'<section id="{sid}" class="{cls}" data-transition="fade">{bg}{body}<aside>{esc(notes)}</aside></section>'
    (ROOT / "project" / "slides" / f"{sid}.html").write_text(sec)
    SLIDES.append((sid, section))


def fmt(x, d=3):
    return f"{x:.{d}f}"


# ---------------------------------------------------------------- 1 cover
add("cover", f"""
<div class="grow"></div>
<h1 class="hero rise" style="--i:0;font-size:240px;letter-spacing:-.06em;width:1274px;min-height:268px;box-sizing:border-box;flex:0 0 auto">MID<span class="lime">AS</span></h1>
<p class="lead rise" style="--i:1;margin-top:48px;font-size:44px;color:{TEXT};font-weight:700"><span class="lime">M</span>idpoint <span class="lime">I</span>dentification of <span class="lime">D</span>isengaged <span class="lime">A</span>t-risk <span class="lime">S</span>tudents</p>
<div class="grow"></div>
<p class="label rise" style="--i:2">Soumil Chhabra · COSC 329</p>
""", """Hi, I'm Soumil, and this is MIDAS, my COSC 329 project. MIDAS stands for Midpoint Identification of Disengaged At-risk Students. It's on early prediction of at-risk students.

The one-line version: if you only get to look at the first half of an online course, can you tell which students are going to fail or drop out, early enough that someone could still step in and help?

I'll walk through the problem, the dataset, how I set up the prediction so it's honest, then the results: how accurate it is, how early it works, which signals matter, and where it breaks down, including fairness.""", cls="cover", foot=False, section="Why at-risk prediction matters and what I asked")

# ---------------------------------------------------------------- 2 problem
add("problem", f"""
<div class="grow"></div>
<p class="mega rise" style="--i:1;width:1070px;min-height:385px;box-sizing:border-box;flex:0 0 auto">53%</p>
<p class="statement rise" style="--i:2;margin-top:24px">of enrolments end in <span class="amber">Fail</span> or <span class="amber">Withdrawn</span>.</p>
<div class="grow"></div>
""", """Start with the scale of the problem. In the Open University Learning Analytics Dataset, more than half of all course enrolments, 53 percent, end badly: 31 percent of students withdraw and another 22 percent fail.

That's normal for online distance learning: completion rates are notoriously low. And it's costly for students, who lose fees and time, and for the university.

The hope behind learning analytics is that the data the platform already collects (clicks, submissions, scores) can flag struggling students early, so a tutor can reach out while there's still time to change the outcome.""")

# ---------------------------------------------------------------- 3 early signal (weekly clicks)
wk = pd.read_csv(S / "weekly.csv", index_col=0).loc[0:36]
W, H = 1664, 440
ymax = 125
def pts(col):
    return " ".join(f"{i / 36 * W:.0f},{H - v / ymax * H:.0f}" for i, v in zip(wk.index, wk[col]))
cols = {"Distinction": LIME, "Pass": SKY, "Fail": AMBER, "Withdrawn": CORAL}
lines = "".join(f'<polyline points="{pts(c)}" fill="none" stroke="{col}" stroke-width="6" stroke-linejoin="round" stroke-linecap="round"/>' for c, col in cols.items())
cut_x = 18.5 / 36 * W
grid = "".join(f'<line x1="0" x2="{W}" y1="{H - y / ymax * H:.0f}" y2="{H - y / ymax * H:.0f}" stroke="#ECF3EE" stroke-opacity="0.08" stroke-width="2"/>' for y in (0, 40, 80, 120))
svg = (f'<svg class="fadein" style="--i:2" aria-label="Line chart: mean weekly clicks by final result. Distinction and Pass students click far more than Fail and Withdrawn students from week 0 onward." '
       f'viewBox="0 0 {W} {H}" width="{W}" height="{H}" xmlns="http://www.w3.org/2000/svg">{grid}'
       f'<line x1="{cut_x:.0f}" x2="{cut_x:.0f}" y1="0" y2="{H}" stroke="#ECF3EE" stroke-opacity="0.5" stroke-width="3" stroke-dasharray="10 10"/>{lines}</svg>')
labels = "".join(f'<p class="cl" style="left:{W - 300}px;top:{H - y / ymax * H - 34:.0f}px;color:{MUTED};text-align:right">{y}</p>' for y in (40, 80, 120))
legend = '<div class="legend">' + "".join(f'<div class="lg" style="--c:{col}"><div></div><p>{c.upper()}</p></div>' for c, col in cols.items()) + '</div>'
labels += f'<p class="cl" style="left:{cut_x + 16:.0f}px;top:0px;color:{SOFT}">MIDTERM CUT-OFF</p>'
labels += f'<p class="cl" style="left:0px;top:{H + 16}px;color:{MUTED}">WEEK 0</p><p class="cl" style="left:{W - 300}px;top:{H + 16}px;color:{MUTED};text-align:right">WEEK 36</p>'
add("early", f"""
<h2 class="t rise" style="--i:1">THE SIGNAL IS EARLY</h2>
<p class="sub rise" style="--i:2">Average clicks per student on the course website each week, split by how the student finished.</p>
{legend}
<div class="chart" style="height:{H + 60}px">{svg}{labels}</div>
""", """This chart is why early prediction is even plausible. Each line is the average number of clicks per week on the course website, split by how the student eventually finished.

Look at week zero: the Distinction and Pass students are already clicking two to three times more than the students who go on to fail or withdraw. The gap is there from the very first week and never closes.

The dashed line is roughly where my cut-off sits, the midpoint of the course. By then, a lot of evidence has piled up. The question is how well a model can turn that evidence into an accurate flag for each individual student, not just a difference in averages.""", cls="")

# ---------------------------------------------------------------- 4 question
add("question", f"""
<div class="grow"></div>
<p class="statement rise" style="--i:1">How accurately can we flag at-risk students at the <span class="lime">midpoint</span> of a course, and which signals matter most?</p>
<div class="grow"></div>
""", """So my research question has two halves.

First, accuracy: using only what's known at the midpoint of a course, how well can standard classifiers identify students who will end up failing or withdrawing?

Second, explanation: which kinds of features carry that signal? I grouped everything into four families: engagement with the course website, forum activity, assessment behaviour, and demographics. That grouping lets me ask questions like: do we even need demographic data, or is behaviour enough?

Later I also push on two extra questions: how early can you go before the predictions fall apart, and is the model fair across different groups of students?""", cls="alt")

# ---------------------------------------------------------------- 5 data
add("data", f"""
<h2 class="t rise" style="--i:1">OULAD</h2>
<div class="stats">
<div class="stat rise" style="--i:2"><p class="num">32.6K</p><p class="label">enrolments</p></div>
<div class="stat rise" style="--i:3"><p class="num sky" style="color:{SKY}">7</p><p class="label">modules</p></div>
<div class="stat rise" style="--i:4"><p class="num" style="color:{AMBER}">22</p><p class="label">course runs</p></div>
<div class="stat rise" style="--i:5"><p class="num" style="color:{CORAL}">10.6M</p><p class="label">click records</p></div>
</div>
""", """The data is OULAD, the Open University Learning Analytics Dataset. It's public and anonymised, and it's one of the standard benchmarks in this field.

It covers about thirty-two and a half thousand enrolments across seven modules and twenty-two runs of those modules in 2013 and 2014.

There are three kinds of information. Demographics: age band, education level, a deprivation index for where the student lives, disability, previous attempts. Then a clickstream: ten point six million rows recording how many times each student clicked each resource on each day. And assessments: what was due when, what each student submitted, when, and the score.

The label comes from the final result: Fail or Withdrawn counts as at risk; Pass or Distinction does not.""")

# ---------------------------------------------------------------- 6 cutoff
add("cutoff", f"""
<h2 class="t rise" style="--i:1">NO PEEKING PAST THE MIDPOINT</h2>
<div class="tl rise" style="--i:2"><div class="see"><p>WHAT THE MODEL SEES</p></div><div class="hide"><p>HIDDEN</p></div></div>
<div class="ticks"><p class="label">Day 0</p><p class="label lime">Cut-off · 50% of course</p><p class="label">End · final result</p></div>
<div class="cols2">
<ul class="dots rise" style="--i:3"><li>Clicks, recency, trend</li><li>Coursework due &amp; submitted</li><li>Demographics</li></ul>
<ul class="dots rise" style="--i:4;color:{MUTED}"><li>Later clicks and scores</li><li>The exam</li><li>The outcome (label)</li></ul>
</div>
""", """The most important design decision is the cut-off. To simulate a real early-warning system, I pick a day halfway through each course, and every single feature is built only from records dated before that day.

So the model can see clicks up to that point, which coursework was due and whether it was submitted and how it scored, and the demographics. It can't see anything after: no later activity, no exam, and obviously not the final result.

This matters because it's very easy to leak the future into a model like this, for example by using a student's total clicks over the whole course, which quietly includes the weeks after they withdrew. That makes results look amazing and means nothing. Because the cut-off is a fraction of each course's length, I can also slide it earlier or later, which I do in the results.""")

# ---------------------------------------------------------------- 7 twist
hist = pd.read_csv(S / "withdraw_hist.csv")
HW, HH = 1664, 340
bw = HW / len(hist)
mx = hist.n.max()
bars = ""
for k, r in hist.iterrows():
    h = r.n / mx * (HH - 10)
    col = AMBER if r.edge < 0.5 else SKY
    bars += f'<rect x="{k * bw + 4:.0f}" y="{HH - h:.0f}" width="{bw - 8:.0f}" height="{h:.0f}" rx="6" fill="{col}"/>'
cutx = (0.5 - (-0.2)) / 0.05 * bw
svg = (f'<svg class="fadein" style="--i:2" aria-label="Histogram of withdrawal timing: 79 percent of withdrawals happen before the course midpoint." viewBox="0 0 {HW} {HH}" width="{HW}" height="{HH}" xmlns="http://www.w3.org/2000/svg">'
       f'{bars}<line x1="{cutx:.0f}" x2="{cutx:.0f}" y1="0" y2="{HH}" stroke="#ECF3EE" stroke-opacity="0.6" stroke-width="3" stroke-dasharray="10 10"/></svg>')
labels = (f'<p class="cl" style="left:{cutx - 520:.0f}px;top:0px;width:500px;text-align:right;color:{AMBER};font-size:32px">79% BEFORE · EXCLUDED</p>'
          f'<p class="cl" style="left:{cutx + 20:.0f}px;top:0px;width:500px;color:{SKY};font-size:32px">21% AFTER · KEPT</p>'
          f'<p class="cl" style="left:0;top:{HH + 14}px;color:{MUTED}">BEFORE START</p>'
          f'<p class="cl" style="left:{cutx - 150:.0f}px;top:{HH + 14}px;color:{SOFT};text-align:center">MIDPOINT</p>'
          f'<p class="cl" style="left:{HW - 300}px;top:{HH + 14}px;color:{MUTED};text-align:right">COURSE END</p>')
add("twist", f"""
<h2 class="t rise" style="--i:1">79% QUIT BEFORE THE MIDPOINT</h2>
<p class="sub rise" style="--i:2">When the 10,063 withdrawn students left, measured as how far through the course they were.</p>
<div class="chart" style="height:{HH + 56}px">{svg}{labels}</div>
<p class="lead rise" style="--i:3;max-width:1664px;font-size:36px">Already gone, so excluded → <b class="lime">24,612 students left · 37.5% at risk</b></p>
""", """Here's something I didn't expect when I started. This is a histogram of when students withdraw, as a fraction of the course length. Seventy-nine percent of all withdrawals happen before the midpoint, many of them before the course even starts.

Those students are a trap. At the cut-off they have already left, so there's nothing to predict and nobody to help. But they're trivially easy to classify, because their recent activity is zero. If you leave them in, accuracy shoots up and the model looks great while solving a useless problem.

So I excluded anyone who had already unregistered by the cut-off. That leaves twenty-four thousand six hundred students still enrolled at the midpoint, of whom thirty-seven and a half percent end up failing or withdrawing later. Those are the students the model has to find. I also measured how much the inflated version would have overstated performance, which I'll show later.""")

# ---------------------------------------------------------------- 8 features
fc = [("Engagement", "17", LIME, "Clicks, active days, recency, trend"),
      ("Assessment", "13", AMBER, "Missed, late, scores"),
      ("Forum", "4", SKY, "Forum clicks and days"),
      ("Demographics", "9", CORAL, "Education, IMD, age, credits")]
cards = "".join(f'<div class="card fcard rise" style="--i:{k + 2};--c:{c}"><p class="num">{n}</p><p class="h3">{name}</p><p class="body">{d}</p></div>' for k, (name, n, c, d) in enumerate(fc))
add("features", f"""
<h2 class="t rise" style="--i:1">43 FEATURES · 4 GROUPS</h2>
<div class="fgrid">{cards}</div>
""", """From the raw tables I built forty-three features per student, in four groups.

Engagement is the biggest group: total clicks, clicks on each type of resource, how many days and weeks the student was active, how many days since they last logged in at the cut-off, and a trend feature that asks whether their activity is fading. Because some courses simply have more clickable stuff than others, I also express clicks relative to the median student in the same course run.

Assessment: how many pieces of coursework were due before the cut-off, how many were missed or late, and the scores, including the very first assessment.

Forum is a small group: OULAD only records clicks, not posts, so it's really forum engagement.

And demographics. Missing values, like a score when nothing has been submitted, are filled inside each training fold with a flag column, so the model can learn that 'no score yet' is itself informative. All the reasoning is documented in the repo.""")

# ---------------------------------------------------------------- 9 pipeline
steps = [("1", "Build features", "Before the cut-off", LIME),
         ("2", "Impute & scale", "Inside each fold", SKY),
         ("3", "SMOTE", "Training folds only", AMBER),
         ("4", "Train 5 models", "Identical folds", CORAL),
         ("5", "25 × 10-fold CV", "Grouped by student", LIME)]
st = "".join(f'<div class="step rise" style="--i:{k + 2};--c:{c}"><div class="dot"><p>{n}</p></div><p class="h3">{t}</p><p class="body">{d}</p></div>' for k, (n, t, d, c) in enumerate(steps))
add("pipeline", f"""
<h2 class="t rise" style="--i:1">THE PIPELINE</h2>
<div class="route">{st}</div>
<div class="chips rise" style="--i:8"><p class="chip" style="font-size:28px">Random Forest</p><p class="chip" style="font-size:28px">XGBoost</p><p class="chip" style="font-size:28px">Logistic Regression</p><p class="chip" style="font-size:28px">SVM</p><p class="chip" style="font-size:28px">Naive Bayes</p></div>
""", """Here's the full pipeline.

One: build the features at the cut-off. Two: impute missing values and scale, with everything fitted inside each training fold so the test fold never leaks into it.

Three: class imbalance. About 37 percent of students are at risk, so I use SMOTE, which creates synthetic minority examples, but only on the training folds. The test folds keep the real class balance, otherwise the scores would be meaningless.

Four: five classifiers: Random Forest, XGBoost, Logistic Regression, an RBF-kernel SVM and Gaussian Naive Bayes, all on identical folds so the comparison is paired.

Five: ten-fold stratified cross-validation, repeated twenty-five times with different shuffles. One detail: about 1,300 students took the same module twice, so the folds are grouped by student so nobody appears in both train and test. I report the mean and standard deviation of precision, recall, F1 and ROC-AUC.""")

# ---------------------------------------------------------------- 10 section
add("sec-results", f"""
<div class="grow"></div>
<h1 class="hero rise" style="--i:1">SO… DID IT<br>WORK?</h1>
<div class="grow"></div>

""", """So, did it work? I'll go through the results in four parts: how accurate the models are at the midpoint, how early you can push the cut-off, which signals actually drive the predictions, and who the model gets wrong.""", cls="accent", foot=False, bg=BG_ACCENT, section="Results: accuracy, timing, signals and fairness")

# results slides are appended by deck_results.py (imported below when results exist)
exec((S / "deck_results.py").read_text())

# ---------------------------------------------------------------- index
order = [s for s, _ in SLIDES]
sections, k = {}, 1
for sid, desc in SLIDES:
    if desc:
        sections[f"s{k}"] = {"description": desc, "start": sid}
        k += 1
if "Why at-risk prediction matters and what I asked" not in [v["description"] for v in sections.values()]:
    pass
deck = {"v": 5, "createdOnFiles": {"v": 1, "at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
        "lists": "css", "format": {"v": 1, "shared": ["project/deck.css"]},
        "title": "MIDAS — COSC 329", "cover": "cover", "order": order, "sections": sections,
        "faces": {"silkscreen": {"family": "Silkscreen", "href": "https://fonts.googleapis.com/css2?family=Silkscreen:wght@400;700&display=swap"},
                  "inter": {"family": "Inter", "href": "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;700;800&display=swap"},
                  "jetbrains-mono": {"family": "JetBrains Mono", "href": "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&display=swap"}},
        "designSystems": []}
(ROOT / "project" / "deck.json").write_text(json.dumps(deck, indent=1, ensure_ascii=False))
(ROOT / "project" / "deck.css").write_text(CSS)
print(len(order), "slides:", order)
