"""Synthesise a light ambient instrumental bed (original, royalty-free).

python music.py <seconds> <out.wav>
Soft detuned pad + gentle plucked arpeggio + warm sub bass, C major, 84 bpm, with reverb.
"""
import sys
import wave

import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt

SR = 48000
T = float(sys.argv[1]); OUT = sys.argv[2]
N = int(T * SR)
rng = np.random.default_rng(329)
BPM = 84; BEAT = 60 / BPM; BAR = 4 * BEAT; CH = 2 * BAR          # one chord every 2 bars


def hz(m):
    return 440 * 2 ** ((m - 69) / 12)


# voicings (MIDI): Cmaj9, Am9, Fmaj7(#11-ish), Gsus/6
CHORDS = [[48, 55, 59, 62, 64], [45, 52, 55, 59, 60], [41, 48, 52, 55, 57], [43, 50, 55, 57, 62]]
ROOT = [36, 33, 29, 31]
t = np.arange(N) / SR
L = np.zeros(N); R = np.zeros(N)

# ---- pad: each chord with a slow attack/release, crossfading into the next
nch = int(np.ceil(T / CH)) + 1
for c in range(nch):
    s0 = c * CH - 1.5; s1 = (c + 1) * CH + 1.5
    a, b = max(0, int(s0 * SR)), min(N, int(s1 * SR))
    if a >= b:
        continue
    tt = t[a:b] - s0
    env = np.minimum(1, tt / 2.0) * np.minimum(1, (s1 - s0 - tt) / 2.0)
    env = np.clip(env, 0, 1) ** 1.5
    for k, m in enumerate(CHORDS[c % 4]):
        f = hz(m)
        for det, pan in ((-4, 0.3), (0, 0.5), (4, 0.7)):
            ff = f * 2 ** (det / 1200)
            ph = rng.uniform(0, 2 * np.pi)
            w = np.sin(2 * np.pi * ff * t[a:b] + ph) + 0.12 * np.sin(4 * np.pi * ff * t[a:b] + ph)
            w *= env * 0.06
            L[a:b] += w * (1 - pan); R[a:b] += w * pan
    # sub bass
    fb = hz(ROOT[c % 4])
    w = np.sin(2 * np.pi * fb * t[a:b]) * env * 0.10
    L[a:b] += w; R[a:b] += w

# slow breathing on the pad
lfo = 0.85 + 0.15 * np.sin(2 * np.pi * 0.07 * t)
L *= lfo; R *= lfo

# ---- plucked arpeggio (8th notes), enters after 2 bars, thinner in the middle of each chord
step = BEAT / 2
pattern = [0, 2, 1, 3, 2, 4, 3, 1]
nst = int(T / step)
for i in range(nst):
    st = i * step
    if st < 2 * BAR or st > T - 2 * BAR:
        continue
    c = int(st // CH) % 4
    if (i % 8) in (5, 7) and rng.random() < 0.5:
        continue
    m = CHORDS[c][pattern[i % 8]] + 12
    f = hz(m)
    a = int(st * SR); dur = 1.2; b = min(N, a + int(dur * SR))
    tt = t[a:b] - st
    env = np.exp(-tt * 4.5) * np.minimum(1, tt / 0.004)
    w = (np.sin(2 * np.pi * f * tt) + 0.25 * np.sin(4 * np.pi * f * tt) * np.exp(-tt * 8)) * env
    vel = 0.035 * rng.uniform(0.6, 1.0)
    pan = 0.35 if i % 2 else 0.65
    L[a:b] += w * vel * (1 - pan); R[a:b] += w * vel * pan

# ---- warmth: gentle low-pass, then reverb
sos = butter(2, 5000, "low", fs=SR, output="sos")
L, R = sosfilt(sos, L), sosfilt(sos, R)
ir_len = int(2.8 * SR)
ti = np.arange(ir_len) / SR
irL = rng.standard_normal(ir_len) * np.exp(-ti * 2.2); irR = rng.standard_normal(ir_len) * np.exp(-ti * 2.2)
irL[:int(0.02 * SR)] = 0; irR[:int(0.025 * SR)] = 0
irL /= np.abs(irL).sum() ** 0.5 * 30; irR /= np.abs(irR).sum() ** 0.5 * 30
wetL = fftconvolve(L, irL)[:N]; wetR = fftconvolve(R, irR)[:N]
L = 0.75 * L + 0.5 * wetL; R = 0.75 * R + 0.5 * wetR

# fades and normalise to -3 dBFS peak
fade = np.ones(N)
fi, fo = int(2.5 * SR), int(5 * SR)
fade[:fi] = np.linspace(0, 1, fi) ** 2; fade[-fo:] = np.linspace(1, 0, fo) ** 2
L *= fade; R *= fade
pk = max(np.abs(L).max(), np.abs(R).max())
L, R = L / pk * 0.7, R / pk * 0.7
pcm = (np.stack([L, R], 1) * 32767).astype(np.int16)
with wave.open(OUT, "wb") as wf:
    wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(pcm.tobytes())
print(f"wrote {OUT} ({T:.0f}s)")
