import json, subprocess, sys
from pathlib import Path
from PIL import Image
S = Path(__file__).parent; D = S/"deck"/"project"; P = S/"preview"
deck = json.loads((D/"deck.json").read_text())
ids = sys.argv[1:] or deck["order"]
css = """* { margin: 0 } body { font: 32px/1.2 sans-serif; background:#000 }
body > section { width: 1920px !important; height: 1080px !important; overflow: hidden !important; box-sizing: border-box !important; position: relative; isolation: isolate }
section[hidden], aside, noscript { display: none !important }
p, li, h1, h2, h3 { overflow-wrap: break-word }
x-shape, x-icon, x-embed { display: block }
.grow { min-height: 0 } *, *::before { animation: none !important }
""" + (S/'font'/'local.css').read_text()
tiles=[]
exe = Path.home()/"Library/Caches/ms-playwright/chromium_headless_shell-1234/chrome-headless-shell-mac-arm64/chrome-headless-shell"
for i in ids:
    sec=(D/"slides"/f"{i}.html").read_text()
    html = f"<!doctype html><html><head><style>{css}</style><style>{(D/'deck.css').read_text()}</style><style>.bg{{z-index:-1}}</style></head><body>{sec}</body></html>"
    (S/"preview.html").write_text(html)
    out=P/f"{i}.png"; out.unlink(missing_ok=True)
    subprocess.run([str(exe), "--no-sandbox", "--disable-gpu", "--host-resolver-rules=MAP * ^NOTFOUND",
                    "--window-size=1920,1080", "--hide-scrollbars", f"--screenshot={out}", f"file://{S/'preview.html'}"], capture_output=True)
    tiles.append(Image.open(out).resize((960,540)))
for g in range(0, len(tiles), 4):
    sheet = Image.new("RGB", (1940, 1100), "white")
    for j, t in enumerate(tiles[g:g+4]):
        sheet.paste(t, ((j % 2)*980, (j//2)*560))
    sheet.save(P/f"sheet{g//4+1}.png")
print(len(ids), "slides rendered")
