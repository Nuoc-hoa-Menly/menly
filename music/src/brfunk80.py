"""Brazilian funk / phonk khong loi ~1:20 (130 BPM, F# minor). Sang tac moi, tong hop bang numpy."""
import sys
import wave
import numpy as np

SR = 44100
BPM = 130
BEAT = 60 / BPM
BAR = 4 * BEAT
N_BARS = 43                       # 43 bar ~ 79.4s + cu hit ket
TOTAL = int((N_BARS * BAR + 1.3) * SR)
rng = np.random.default_rng(130)


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tt(n):
    return np.arange(n) / SR


def s(sec):
    return max(1, int(round(sec * SR)))


def sp(bar, step):
    return int(round((bar * BAR + step / 4 * BEAT) * SR))


def fft_filter(x, lo=None, hi=None, q=4):
    X = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(x.shape[0], 1 / SR)
    H = np.ones_like(f)
    if hi:
        H *= 1 / np.sqrt(1 + (f / hi) ** q)
    if lo:
        r = (f / lo) ** (q / 2)
        H *= r / np.sqrt(1 + r ** 2)
    if x.ndim == 2:
        H = H[:, None]
    return np.fft.irfft(X * H, n=x.shape[0], axis=0)


def add(buf, sig, start, pan=0.5):
    if sig.ndim == 1:
        sig = np.stack([sig * (1 - pan) * 2 ** 0.5, sig * pan * 2 ** 0.5], axis=1)
    end = min(start + len(sig), len(buf))
    if 0 <= start < len(buf):
        buf[start:end] += sig[: end - start]


def rms(x):
    return np.sqrt((x ** 2).mean()) + 1e-12


# ---------- am thanh ----------
def kick():
    n = s(0.22)
    t = tt(n)
    f = 60 + 160 * np.exp(-t / 0.012)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.09)
    y += fft_filter(rng.standard_normal(n), lo=2000) * np.exp(-t / 0.004) * 0.6
    return np.tanh(3 * y)


def clap():
    n = s(0.4)
    t = tt(n)
    env = np.zeros(n)
    for off in (0, 0.009, 0.018, 0.027):
        k = s(off)
        env[k:] += np.exp(-t[: n - k] / 0.004)
    k = s(0.027)
    env[k:] += 0.7 * np.exp(-t[: n - k] / 0.12)
    return np.tanh(2 * fft_filter(rng.standard_normal(n) * env, lo=1000, hi=6000))


def hat(decay=0.02):
    n = s(decay * 6)
    return fft_filter(rng.standard_normal(n), lo=8500) * np.exp(-tt(n) / decay)


def perc():
    """Tieng 'tum' go kieu tamborzao."""
    n = s(0.18)
    t = tt(n)
    f = 170 * (1 + 0.6 * np.exp(-t / 0.01))
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.06)
    y += fft_filter(rng.standard_normal(n), lo=1500, hi=5000) * np.exp(-t / 0.01) * 0.3
    return np.tanh(2 * y)


def crash():
    n = s(2.5)
    return fft_filter(rng.standard_normal((n, 2)), lo=3000, hi=13000) * np.exp(-tt(n) / 0.7)[:, None]


def cowbell(m, dur=0.3):
    f = mtof(m)
    n = s(dur)
    t = tt(n)
    sq = lambda fr: np.sign(np.sin(2 * np.pi * fr * t))
    y = fft_filter(sq(f) + 0.8 * sq(f * 1.48), lo=f * 0.8, hi=f * 5)
    env = np.exp(-t / 0.03) * 0.8 + np.exp(-t / 0.11) * 0.2
    return np.tanh(2.5 * y * env)


def pluck(m, dur):
    """Synth pluck lang man: saw + square detune, tat nhanh."""
    f = mtof(m)
    n = s(dur + 0.15)
    t = tt(n)
    out = np.zeros((n, 2))
    for c, pan in ((-10, 0.25), (0, 0.5), (10, 0.75)):
        fr = f * 2 ** (c / 1200)
        ph = (fr * t + rng.random()) % 1
        v = (2 * ph - 1) * 0.6 + np.sign(np.sin(2 * np.pi * fr * t)) * 0.3
        out[:, 0] += v * (1 - pan)
        out[:, 1] += v * pan
    bright = fft_filter(out, hi=6000)
    dark = fft_filter(out, hi=900)
    fenv = np.exp(-t / 0.08)[:, None]
    y = dark + (bright - dark) * fenv
    env = np.exp(-t / 0.35)
    off = s(dur)
    env[off:] *= np.linspace(1, 0, n - off)
    return y * env[:, None] / 3


def pad_chord(notes, dur):
    n = s(dur + 0.4)
    t = tt(n)
    out = np.zeros((n, 2))
    for m in notes:
        for c, pan in ((-14, 0.2), (-5, 0.4), (5, 0.6), (14, 0.8)):
            fr = mtof(m) * 2 ** (c / 1200)
            v = 2 * ((fr * t + rng.random()) % 1) - 1
            out[:, 0] += v * (1 - pan)
            out[:, 1] += v * pan
    env = np.clip(t / 0.5, 0, 1)
    off = s(dur)
    env[off:] *= np.linspace(1, 0, n - off)
    return out * env[:, None] / (4 * len(notes))


def bass808(m, dur, glide_to=None, drive=5):
    n = s(dur)
    t = tt(n)
    f = np.full(n, mtof(m)) * (1 + 1.2 * np.exp(-t / 0.01))
    if glide_to is not None:
        k = n // 3
        g = np.linspace(0, 1, n - k) ** 0.6
        f[k:] = mtof(m) * (mtof(glide_to) / mtof(m)) ** g
    y = np.sin(2 * np.pi * np.cumsum(f) / SR)
    env = np.ones(n)
    r = min(n, s(0.02))
    env[-r:] = np.linspace(1, 0, r)
    return np.tanh(drive * y * env)


# ---------- not nhac (sang tac moi, F# minor: F#m - D - E - C#) ----------
ROOTS = [42, 38, 40, 37]
PAD = [[54, 57, 61], [54, 57, 62], [56, 59, 64], [53, 56, 61]]
COW = [
    [78, None, 78, 81, None, 78, None, 80, 78, None, 85, None, 81, None, 80, 76],
    [78, None, 78, 81, None, 78, None, 80, 78, None, 86, None, 85, None, 81, 78],
    [76, None, 76, 80, None, 76, None, 78, 76, None, 83, None, 80, None, 78, 76],
    [73, None, 73, 77, None, 73, None, 80, 77, None, 80, None, 76, None, 77, None],
]
LEAD = [  # not 8
    [78, None, 81, None, 85, None, 83, 81],
    [81, None, None, 78, 81, None, 83, None],
    [80, None, 78, None, 76, None, 78, 80],
    [77, None, 73, None, 80, None, 77, None],
]
KICK_A = [0, 3, 6, 8, 10, 14]
KICK_B = [0, 3, 6, 10, 12, 14]
BASS_A = [(0, 3), (3, 3), (6, 2), (8, 2), (10, 4), (14, 2)]
BASS_B = [(0, 3), (3, 3), (6, 4), (10, 2), (12, 2), (14, 2)]
PERC = [2, 5, 9, 13]

# ---------- bo cuc ----------
SEC = {}
for b in range(0, 4):
    SEC[b] = "intro1"
for b in range(4, 8):
    SEC[b] = "intro2"
for b in range(8, 24):
    SEC[b] = "drop1"
for b in range(24, 28):
    SEC[b] = "break"
for b in range(28, 32):
    SEC[b] = "build"
for b in range(32, 43):
    SEC[b] = "drop2"
CUTS = {7, 15, 23, 31, 39}  # ngat im bat o phach cuoi

drums = np.zeros((TOTAL, 2))
bass = np.zeros((TOTAL, 2))
cow = np.zeros((TOTAL, 2))
lead = np.zeros((TOTAL, 2))
pad = np.zeros((TOTAL, 2))
fx = np.zeros((TOTAL, 2))
growl = np.zeros((TOTAL, 2))
stab = np.zeros((TOTAL, 2))
K, CL, CH, OH, PC, CR = kick(), clap(), hat(0.02), hat(0.07), perc(), crash()


def kick_punch():
    n = s(0.08)
    t = tt(n)
    f = 110 + 300 * np.exp(-t / 0.006)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.025)
    return np.tanh(4 * y)


def snare_body():
    n = s(0.2)
    t = tt(n)
    y = np.sin(2 * np.pi * 185 * t) * np.exp(-t / 0.04)
    y += fft_filter(rng.standard_normal(n), lo=1800, hi=10000) * np.exp(-t / 0.07) * 0.8
    return np.tanh(2 * y)


def impact():
    n = s(2.0)
    t = tt(n)
    f = 38 + 60 * np.exp(-t / 0.05)
    boom = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.6)
    nz = fft_filter(rng.standard_normal(n), lo=200, hi=3000) * np.exp(-t / 0.25) * 0.5
    return np.tanh(2.5 * (boom + nz))


def stab_chord(notes, octv=0):
    n = s(0.22)
    t = tt(n)
    out = np.zeros((n, 2))
    for m in notes:
        for c, pan in ((-12, 0.2), (0, 0.5), (12, 0.8)):
            fr = mtof(m + octv) * 2 ** (c / 1200)
            v = 2 * ((fr * t + rng.random()) % 1) - 1
            out[:, 0] += v * (1 - pan)
            out[:, 1] += v * pan
    out = np.tanh(2.5 * out / (3 * len(notes)) * 3)
    return fft_filter(out, lo=250, hi=7000) * np.exp(-t / 0.09)[:, None]


K2, SNB, IMPACT = kick_punch(), snare_body(), impact()
REV_CR = crash()[: s(BEAT)][::-1] * np.linspace(0, 1, s(BEAT))[:, None] ** 2 * 0.8

for bar in range(N_BARS):
    sec = SEC[bar]
    ci = bar % 4
    cut = bar in CUTS
    last = 12 if cut else 16       # step cuoi cung con am thanh
    drop = sec in ("drop1", "drop2")

    # Pad (intro, break, va lot nhe o drop 2)
    if sec in ("intro1", "intro2", "break", "build") or (sec == "drop2"):
        g = {"intro1": 0.55, "intro2": 0.45, "break": 0.6, "build": 0.4, "drop2": 0.35}[sec]
        add(pad, pad_chord(PAD[ci], BAR * (last / 16)) * g, sp(bar, 0))

    # Lead pluck: intro, break, drop2 (cung cowbell)
    if sec in ("intro1", "intro2", "break", "drop2") or (sec == "drop1" and bar >= 16):
        g = {"intro1": 0.45, "intro2": 0.6, "break": 0.6, "drop1": 0.55, "drop2": 0.75}[sec]
        octv = 12 if sec == "drop2" else 0
        pat = LEAD[ci]
        for i, m in enumerate(pat):
            if m is None or i * 2 >= last:
                continue
            j = i + 1
            while j < 8 and pat[j] is None:
                j += 1
            add(lead, pluck(m + octv - 12, (j - i) * BEAT / 2 * 0.9) * g, sp(bar, i * 2))

    # Cowbell
    if sec in ("intro2", "build") or drop:
        g = {"intro2": 0.5, "build": 0.6}.get(sec, 0.85)
        COW_OCT = -12  # tram hon 1 quang tam
        prev = None
        for st, m in enumerate(COW[ci]):
            if st >= last:
                break
            pan = 0.35 if st % 2 else 0.65
            if m is not None:
                add(cow, cowbell(m + COW_OCT, 0.22) * g, sp(bar, st), pan)
                prev = m
            elif drop and prev is not None:
                # lap cho trong bang not phu nhe -> chay lien not 16
                add(cow, cowbell(prev + COW_OCT, 0.15) * g * 0.55, sp(bar, st), pan)
            # lay not 32 o cuoi o nhip
            if drop and st in (13, 15) and prev is not None:
                add(cow, cowbell(prev + COW_OCT, 0.1) * g * 0.5, sp(bar, st) + s(BEAT / 8), 1 - pan)

    # Hi-hat
    if sec in ("intro2", "build") or drop:
        for st in range(1, last, 2):
            add(drums, CH * (0.3 if sec != "intro2" else 0.2), sp(bar, st), 0.62)
        if drop and bar % 2 and not cut:
            for i in range(6):
                add(drums, CH * (0.14 + 0.04 * i), sp(bar, 12) + i * s(BEAT / 8), 0.62)

    # Beat chinh
    if drop:
        d2 = sec == "drop2"
        kp = KICK_B if bar % 4 == 3 else KICK_A
        bp = BASS_B if bar % 4 == 3 else BASS_A
        for st in kp:
            if st < last:
                add(drums, K, sp(bar, st))
                add(drums, K2 * 0.6, sp(bar, st))
        for st in (4, 12):
            if st < last:
                add(drums, CL * 0.65, sp(bar, st))
                add(drums, SNB * 0.5, sp(bar, st))
        for st in PERC:
            if st < last:
                add(drums, PC * 0.5, sp(bar, st), 0.3 if st % 2 else 0.7)
        add(drums, OH * 0.3, sp(bar, 2), 0.4)
        if d2:  # drop 2: hi-hat 16 day hon
            for st in range(0, last, 2):
                add(drums, CH * 0.18, sp(bar, st), 0.38)
        root = ROOTS[ci]
        for st, ln in bp:
            if st >= last:
                continue
            ln = min(ln, last - st)
            glide = root + 12 if (st == 14 and bar % 2) else None
            dur = ln / 4 * BEAT
            add(bass, bass808(root, dur, glide, drive=8 if d2 else 7), sp(bar, st))
            # lop "gam" tan giua: 808 len 1 quang tam, cat cung -> nghe ro tren loa dien thoai
            g = np.clip(3 * bass808(root + 12, dur, None if glide is None else glide + 12, drive=4), -0.7, 0.7)
            add(growl, g, sp(bar, st))
        # Hop am stab
        stab_steps = [0, 6, 10] if d2 else [0, 6]
        for st in stab_steps:
            if st < last:
                add(stab, stab_chord(PAD[ci], 12 if d2 else 0), sp(bar, st), 0.5)
        if bar in (8, 32):
            add(fx, CR * 0.6, sp(bar, 0))
            add(fx, IMPACT, sp(bar, 0))
    elif sec == "intro2":
        add(bass, bass808(ROOTS[ci], BAR * 0.95 * last / 16, drive=3) * 0.55, sp(bar, 0))
        add(drums, CL * 0.45, sp(bar, 12))
    elif sec == "break":
        add(bass, bass808(ROOTS[ci], BAR * 0.95, drive=2) * 0.4, sp(bar, 0))

    # Cu ngat: 808 tut xuong lap vao khoang lang (bar 7, 31 de lang han + cymbal nguoc truoc drop)
    if bar in (7, 31):
        add(fx, REV_CR, sp(bar + 1, 0) - len(REV_CR))
    elif cut:
        add(bass, bass808(ROOTS[ci] + 12, BEAT * 0.9, glide_to=ROOTS[ci] - 12) * 0.8, sp(bar, 12))

# Build: snare don + riser
for i, st in enumerate(range(0, 16, 4)):
    add(drums, CL * 0.15, sp(28, st))
for i, st in enumerate(range(0, 16, 2)):
    add(drums, CL * (0.18 + 0.02 * i), sp(29, st))
for i, st in enumerate(range(16)):
    add(drums, CL * (0.3 + 0.015 * i), sp(30, st))
for i in range(24):
    add(drums, CL * (0.45 + 0.012 * i), sp(31, 0) + i * s(BEAT / 8))
a, b = sp(28, 0), sp(31, 12)
n = b - a
t = tt(n)
ramp = (t / t[-1]) ** 2
nz = rng.standard_normal((n, 2))
riser = fft_filter(nz, lo=600) * (1 - ramp)[:, None] * 0.3 + fft_filter(nz, lo=5000) * ramp[:, None] * 0.6
riser += (np.sin(2 * np.pi * np.cumsum(150 * 10 ** (t / t[-1])) / SR) * 0.15)[:, None]
add(fx, riser * ramp[:, None], a)

# Hit ket
add(drums, K, sp(N_BARS, 0))
add(drums, CL, sp(N_BARS, 0))
add(fx, CR * 0.5, sp(N_BARS, 0))
add(bass, bass808(42, 1.1, glide_to=18), sp(N_BARS, 0))
add(cow, cowbell(66, 0.6), sp(N_BARS, 0))
add(pad, pad_chord(PAD[0], 1.0) * 0.6, sp(N_BARS, 0))

# ---------- xu ly ----------
# Intro 1: loc toi nhu "nghe tu xa"
def sweep_mix(x, a, b, lo_hi=900):
    dark = fft_filter(x, hi=lo_hi)
    curve = np.ones(len(x))
    curve[:a] = 0
    curve[a:b] = np.linspace(0, 1, b - a) ** 2
    return dark * (1 - curve)[:, None] + x * curve[:, None]


lead = sweep_mix(lead, sp(2, 0), sp(4, 0))
pad = sweep_mix(pad, sp(2, 0), sp(4, 0), 700)
cow_b = fft_filter(cow, hi=1400)
mask = np.ones(TOTAL)
mask[sp(28, 0):sp(32, 0)] = np.linspace(0, 1, sp(32, 0) - sp(28, 0)) ** 2  # build mo dan
mask[sp(4, 0):sp(8, 0)] = np.linspace(0, 1, sp(8, 0) - sp(4, 0))
cow = cow_b * (1 - mask)[:, None] + cow * mask[:, None]
pad = fft_filter(pad, lo=150, hi=4000)
lead = fft_filter(lead, lo=200)
bass = fft_filter(bass, lo=28, hi=4000)
growl = fft_filter(growl, lo=250, hi=2500)

sc = np.ones(TOTAL)
for bar in range(N_BARS):
    if SEC[bar] in ("drop1", "drop2"):
        for st in KICK_A:
            k = sp(bar, st)
            m = s(0.13)
            sc[k:k + m] = np.minimum(sc[k:k + m], 0.3 + 0.7 * (tt(m) / 0.13))
for buf, depth in ((cow, 0.3), (lead, 0.5), (pad, 0.7)):
    buf *= (1 - depth + depth * sc)[:, None]


def reverb(x, sec=1.6, decay=0.4):
    n = s(sec)
    ir = rng.standard_normal((n, 2)) * np.exp(-tt(n) / decay)[:, None]
    ir = fft_filter(ir, lo=300, hi=7000)
    ir /= np.sqrt((ir ** 2).sum(axis=0))
    L = 1 << int(np.ceil(np.log2(len(x) + n)))
    return np.fft.irfft(np.fft.rfft(x, L, axis=0) * np.fft.rfft(ir, L, axis=0), L, axis=0)[: len(x)]


ref = rms(drums)
parts = {"drums": (drums, 1.0), "bass": (bass, 0.95), "cow": (cow, 0.75), "lead": (lead, 0.55),
         "pad": (pad, 0.4), "fx": (fx, 0.4), "growl": (growl, 0.45), "stab": (stab, 0.4)}
scaled = {k: v / rms(v) * ref * g for k, (v, g) in parts.items()}
lead_env = np.ones(TOTAL)
t30 = s(30.0)
lead_env[t30:] = 1.33
lead_env[t30 - s(0.5):t30] = np.linspace(1, 1.33, s(0.5))
scaled["lead"] = scaled["lead"] * lead_env[:, None]
wet = reverb(scaled["lead"] * 0.6 + scaled["pad"] * 0.5 + scaled["cow"] * 0.4 + scaled["drums"] * 0.08)
mix = sum(scaled.values()) + wet * 0.35
# Ha cac doan khong phai drop de drop noi bat hon (~ -3 dB), chuyen muot 1 beat
dm = np.full(TOTAL, 0.7)
for bar in range(N_BARS):
    if SEC[bar] in ("drop1", "drop2"):
        dm[sp(bar, 0):sp(bar + 1, 0)] = 1.0
dm[sp(N_BARS, 0):] = 1.0
k = s(BEAT * 0.25)
dm = np.convolve(dm, np.ones(k) / k, mode="same")
mix *= dm[:, None]

end = sp(N_BARS, 0) + s(1.0)
mix[end:] *= np.linspace(1, 0, TOTAL - end)[:, None] ** 2
mix -= mix.mean(axis=0)
mix /= np.abs(mix).max()
mix = np.tanh(2.9 * mix) / np.tanh(2.9)
mix *= 0.89 / np.abs(mix).max()

out = sys.argv[1]
with wave.open(out, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((mix * 32767).astype("<i2").tobytes())
print("ok", out, round(TOTAL / SR, 1), "s")
