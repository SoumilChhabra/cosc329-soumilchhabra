"""Build the MIDAS presentation video: slides + voiceover + demo screen recording + music bed.

python make_video.py <clip_dir> [out.mp4] [--preview N]   (--preview N: only the first N segments)

PLAN maps each video segment to its file(s). Voice clips are cleaned (high-pass, light
de-noise, gentle compression), dead air at the ends is trimmed, and the whole voice track is
loudness-normalised. A generated instrumental (music.py) plays underneath and ducks under speech.
"""
import subprocess, sys
from pathlib import Path

S = Path(__file__).parent
P = S / "preview"
PY = sys.executable
FADE, LEAD, PAD = 0.45, 0.35, 0.55       # crossfade, silence before speech, silence after speech
INTRO, OUTRO = 2.0, 3.5                  # music-only lead-in on the cover; hold on the last slide

# (slide id, audio file, options). DEMO = screen recording with its own narration recorded in sync.
PLAN = [
    ("cover", "001.m4a", {}),
    ("problem", "002.m4a", {}),
    ("early", "003.m4a", {}),
    ("question", "004.m4a", {"cut_end": 18.95}),        # drops "So, that's all I have for now."
    ("cutoff", "005.m4a", {}),
    ("twist", "006.m4a", {}),
    ("features", "007.m4a", {}),
    ("pipeline", "008.m4a", {}),
    ("DEMO", "009.m4a", {"video": "009.mov", "crop": "2204:1240:36:84"}),
    ("models", "010.m4a", {}),
    ("rules", "011.m4a", {}),
    ("signals", "012.m4a", {}),
    ("missed", "013.m4a", {}),
    ("fairness", "013 2.m4a", {}),                      # saved as "013 2" but it is the fairness clip
    ("takeaways", "014.m4a", {}),
    ("end", "015.m4a", {}),
]

args = [a for a in sys.argv[1:] if not a.startswith("--")]
LIMIT = int(sys.argv[sys.argv.index("--preview") + 1]) if "--preview" in sys.argv else None
if LIMIT:
    args = [a for a in args if a != str(LIMIT)]
clip_dir = Path(args[0]).expanduser()
plan = PLAN[:LIMIT] if LIMIT else PLAN
out = Path(args[1] if len(args) > 1 else clip_dir / ("MIDAS_preview.mp4" if LIMIT else "MIDAS_presentation.mp4")).expanduser()
work = clip_dir / ".build"; work.mkdir(exist_ok=True)

missing = [x for _, f, o in plan for x in [f, o.get("video")] if x and not (clip_dir / x).exists()]
if missing:
    sys.exit(f"Missing: {missing}")


def run(cmd):
    subprocess.run(cmd, check=True)


def dur(f):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


CLEAN = "highpass=f=80,afftdn=nr=10:nf=-45,acompressor=threshold=-22dB:ratio=2.5:attack=8:release=180:makeup=2"
SIL = "silenceremove=start_periods=1:start_threshold=-40dB:start_silence=0.12:start_duration=0.05:detection=rms"


def prep(k, sid, f, o):
    """Clean one voice clip -> wav. Demo narration keeps its timing (no silence trim)."""
    dst = work / f"{k:02d}.wav"
    af = [CLEAN]
    if "cut_end" in o:
        af.insert(0, f"atrim=end={o['cut_end']},afade=t=out:st={o['cut_end'] - 0.08}:d=0.08")
    if sid != "DEMO":
        af.append(f"{SIL},areverse,{SIL},areverse")
    run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(clip_dir / f), "-af", ",".join(af),
         "-ac", "1", "-ar", "48000", str(dst)])
    return dst


# ---- 1. slides + demo backdrop
has_demo = any(s == "DEMO" for s, _, _ in plan)
if has_demo:
    run([PY, "-I", str(S / "demo_bg.py")])
run([PY, "-I", str(S / "render.py"), *[s for s, _, _ in plan if s != "DEMO"], *(["demo-bg"] if has_demo else [])])

# ---- 2. voice clips and the timeline
voice, Dv, lead = [], [], []
for k, (sid, f, o) in enumerate(plan, 1):
    w = prep(k, sid, f, o)
    voice.append(w)
    if sid == "DEMO":
        Dv.append(dur(clip_dir / o["video"])); lead.append(0.0)   # narration recorded with the screen
    else:
        l = INTRO if k == 1 else LEAD
        Dv.append(l + dur(w) + (OUTRO if k == len(plan) else PAD)); lead.append(l)
start = [0.0]
for i in range(1, len(plan)):
    start.append(start[-1] + Dv[i - 1] - FADE)
total = start[-1] + Dv[-1]

# ---- 3. music bed
music = work / "music.wav"
run([PY, "-I", str(S / "music.py"), f"{total + 1:.1f}", str(music)])

# ---- 4. one ffmpeg graph
cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-stats"]
fc, idx = [], 0
for i, (sid, f, o) in enumerate(plan):
    if sid == "DEMO":
        cmd += ["-loop", "1", "-framerate", "30", "-t", f"{Dv[i]:.3f}", "-i", str(P / "demo-bg.png"),
                "-i", str(clip_dir / o["video"])]
        fc.append(f"[{idx}:v]setpts=PTS-STARTPTS[bg{i}];"
                  f"[{idx + 1}:v]crop={o['crop']},scale=1536:864:flags=lanczos,fps=30,setpts=PTS-STARTPTS[sc{i}];"
                  f"[bg{i}][sc{i}]overlay=192:184:eof_action=repeat,format=yuv420p,setsar=1,"
                  f"trim=duration={Dv[i]:.3f},setpts=PTS-STARTPTS[n{i}]")
        idx += 2
    else:
        cmd += ["-loop", "1", "-framerate", "30", "-t", f"{Dv[i]:.3f}", "-i", str(P / f"{sid}.png")]
        fc.append(f"[{idx}:v]format=yuv420p,setsar=1,setpts=PTS-STARTPTS[n{i}]")
        idx += 1
last = "[n0]"
for i in range(1, len(plan)):
    fc.append(f"{last}[n{i}]xfade=transition=fade:duration={FADE}:offset={start[i]:.3f}[x{i}]")
    last = f"[x{i}]"
fc.append(f"{last}fade=t=in:st=0:d=1.2,fade=t=out:st={total - 1.6:.3f}:d=1.6[vout]")

vstart = idx
for w in voice:
    cmd += ["-i", str(w)]
mix = []
for i in range(len(plan)):
    ms = int((start[i] + lead[i]) * 1000)
    trim = f"atrim=end={Dv[i]:.3f}," if plan[i][0] == "DEMO" else ""
    fc.append(f"[{vstart + i}:a]{trim}adelay={ms}:all=1[a{i}]")
    mix.append(f"[a{i}]")
fc.append("".join(mix) + f"amix=inputs={len(mix)}:normalize=0:duration=longest,"
          f"loudnorm=I=-16:TP=-2:LRA=9,aformat=sample_rates=48000:channel_layouts=stereo,asplit[vo][sc]")
cmd += ["-i", str(music)]
fc.append(f"[{vstart + len(plan)}:a]volume=-9dB,atrim=end={total:.3f}[m]")
fc.append("[m][sc]sidechaincompress=threshold=0.02:ratio=5:attack=120:release=900:knee=4[md]")
fc.append(f"[vo][md]amix=inputs=2:normalize=0:duration=longest,atrim=end={total:.3f},"
          f"afade=t=out:st={total - 2.5:.3f}:d=2.5,alimiter=limit=0.9[aout]")

cmd += ["-filter_complex", ";\n".join(fc), "-map", "[vout]", "-map", "[aout]", "-t", f"{total:.3f}",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)]
run(cmd)
print(f"\nWrote {out}  ({len(plan)} segments, {int(total // 60)}:{total % 60:04.1f})")
if not LIMIT and not 240 <= total <= 360:
    print(f"NOTE: the brief asks for 4-6 minutes; this is {int(total // 60)}:{int(total % 60):02d}.")
