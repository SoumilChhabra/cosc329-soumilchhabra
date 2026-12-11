"""Backdrop for the demo segment (not part of the deck). Terminal goes at x=192,y=184, 1536x864."""
import re
from pathlib import Path
S = Path(__file__).parent; D = S / "deck" / "project" / "slides"
bg = re.search(r'<svg class="bg".*?</svg>', (D / "models.html").read_text()).group(0)
(D / "demo-bg.html").write_text(f'''<section id="demo-bg" style="padding:52px 192px">{bg}
<div style="display:flex;align-items:baseline;gap:36px">
<h2 class="t" style="margin:0">LIVE DEMO</h2>
<p class="label" style="color:#C5F57A;font-size:28px;text-transform:none;letter-spacing:.02em">python -m src.demo</p></div>
<div style="position:absolute;left:184px;top:176px;width:1552px;height:880px;border-radius:20px;background:#1E2531;
box-shadow:0 0 0 2px rgba(197,245,122,.35),0 30px 80px rgba(0,0,0,.55)"></div>
</section>''')
