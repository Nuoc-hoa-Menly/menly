"""Tao 3 kieu ket dai hon cho ban v4: A (fade dan), B (tape stop), C (vang vong)."""
import ast
import wave
import numpy as np

src = open("brfunk80.py").read()
tree = ast.parse(src)
NAMES = {"SR", "BPM", "BEAT", "BAR", "rng", "PAD", "ROOTS", "COW", "LEAD"}
keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))
        or (isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id in NAMES for t in n.targets))]
g = {}
exec(compile(ast.Module(body=keep, type_ignores=[]), "b", "exec"), g)
SR, BEAT, BAR, s, tt, sp, ff, add = (g[k] for k in ("SR", "BEAT", "BAR", "s", "tt", "sp", "fft_filter", "add"))
rng = g["rng"]
COW, LEAD, PAD = g["COW"], g["LEAD"], g["PAD"]
ST = BEAT / 4


def load(fn):
    w = wave.open(fn)
    return np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, 2) / 32768


def save(fn, x):
    x = x - x.mean(axis=0)
    x *= 0.89 / np.abs(x).max()
    with wave.open(fn, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def rms(x):
    return np.sqrt((x ** 2).mean()) + 1e-12


def join(*parts, xf=0.006):
    """Noi cac doan audio voi crossfade ngan tranh tieng 'tach'."""
    k = s(xf)
    out = parts[0].copy()
    for p in parts[1:]:
        p = p.copy()
        ramp = np.linspace(0, 1, k)[:, None]
        out[-k:] = out[-k:] * (1 - ramp) + p[:k] * ramp
        out = np.concatenate([out, p[k:]])
    return out


def reverb(x, sec=2.5, decay=0.7):
    n = s(sec)
    ir = rng.standard_normal((n, 2)) * np.exp(-tt(n) / decay)[:, None]
    ir = ff(ir, lo=300, hi=6000)
    ir /= np.sqrt((ir ** 2).sum(axis=0))
    L = 1 << int(np.ceil(np.log2(len(x) + n)))
    return np.fft.irfft(np.fft.rfft(x, L, axis=0) * np.fft.rfft(ir, L, axis=0), L, axis=0)[: len(x)]


x = load("menly_brfunk_80s_v4.wav")
main = x[: sp(43, 0)]                 # bo cu hit ket cu
loop = x[sp(41, 0): sp(43, 0)]        # 2 bar drop 2 cuoi (D - E)
bar1, bar2 = loop[: sp(1, 0)], loop[sp(1, 0):]
R = rms(x[sp(32, 0): sp(43, 0)])      # do to doan drop 2 de can level


def final_hit(length, boom_len=1.6):
    """Cu hit ket: kick + clap + crash + 808 tut sau + cowbell + pad F#m ngan vang."""
    buf = np.zeros((s(length), 2))
    add(buf, g["kick"](), 0)
    add(buf, g["clap"]() * 0.6, 0)
    add(buf, g["crash"]() * 0.5, 0)
    add(buf, g["impact"]() * 0.8, 0)
    add(buf, g["bass808"](42, boom_len, glide_to=18, drive=6), 0)
    add(buf, g["cowbell"](66, 0.6) * 0.8, 0)
    pad = g["pad_chord"](PAD[0], length * 0.6)
    add(buf, ff(pad, lo=150, hi=3500) * 2.5, 0)
    buf += reverb(buf * 0.5) * 0.5
    env = np.ones(len(buf))
    a = s(length * 0.45)
    env[a:] = np.linspace(1, 0, len(buf) - a) ** 2
    buf *= env[:, None]
    buf = np.tanh(2.0 * buf / np.abs(buf).max())
    return buf / np.abs(buf).max() * 0.89


# ---------- A: lap lai 2 bar, roi dong filter + nho dan, hit ket ----------
def end_A():
    fade = loop.copy()
    n = len(fade)
    dark = ff(fade, hi=500)
    c = np.linspace(0, 1, n) ** 1.5
    fade = fade * (1 - c)[:, None] + dark * c[:, None]
    fade *= np.linspace(1, 0.45, n)[:, None]
    return join(main, fade, final_hit(3.0))


# ---------- B: tape stop (cham dan roi tat) ----------
def tape_stop(seg):
    n = len(seg)
    speed = (1 - np.linspace(0, 1, n)) ** 1.3
    pos = np.cumsum(speed)
    pos = pos[pos < n - 1]
    out = np.stack([np.interp(pos, np.arange(n), seg[:, c]) for c in (0, 1)], axis=1)
    out *= np.linspace(1, 0.2, len(out))[:, None]
    return ff(out, hi=6000)


def end_B():
    stop = tape_stop(bar2)   # bar 42 cham dan roi tat
    silence = np.zeros((s(0.4), 2))
    return join(main, bar1, stop, silence, final_hit(3.0, 1.8))


# ---------- C: hit ket roi cowbell + pluck vang vong (delay ping-pong) ----------
def echo_tail(length=2.5 * BAR, curve=1.6):
    dry = np.zeros((s(length), 2))
    prev = None
    for st, m in enumerate(COW[0]):
        if m is not None:
            add(dry, g["cowbell"](m - 12, 0.2) * 0.7, s(BEAT + st * ST), 0.35 if st % 2 else 0.65)
    pat = LEAD[0]
    for i, m in enumerate(pat):
        if m is None:
            continue
        j = i + 1
        while j < 8 and pat[j] is None:
            j += 1
        add(dry, g["pluck"](m, (j - i) * BEAT * 0.9) * 1.6, s(BAR + BEAT + i * BEAT))  # cham gap doi
    # delay ping-pong 3/4 beat, feedback 0.55, moi lan lap toi dan
    out = dry.copy()
    d = s(0.75 * BEAT)
    tap = dry.copy()
    for k in range(1, 9):
        tap = ff(tap, hi=5000 - 450 * k) * 0.55
        tap = tap[:, ::-1]  # doi trai/phai
        shifted = np.zeros_like(out)
        shifted[k * d:] = tap[: len(out) - k * d]
        out += shifted
    out += reverb(out * 0.6) * 0.7
    pad = np.zeros_like(out)
    add(pad, ff(g["pad_chord"](PAD[0], length * 0.7), lo=150, hi=3000), 0)
    out += pad * 3
    env = np.linspace(1, 0, len(out)) ** curve
    out *= env[:, None]
    return out / rms(out[: s(BAR * 2)]) * R * 0.45


def end_C():
    hit = final_hit(2.2, 1.6)
    tail = echo_tail()
    k = s(1.2)
    both = np.zeros((max(len(hit), len(hit) - k + len(tail)), 2))
    both[: len(hit)] += hit
    both[len(hit) - k: len(hit) - k + len(tail)] += tail
    return join(main, both)


for name, fn in ():
    out = fn()
    save(f"menly_brfunk_end_{name}.wav", out)
    print(name, round(len(out) / SR, 1), "s, ket bat dau tu", round(len(main) / SR, 1), "s")


# ---------- C2: nhu C nhung KHONG co cu hit ----------
def end_C2():
    tail = echo_tail(3.4 * BAR, 1.2)
    # duoi vang mem cua phach cuoi drop (loc toi, khong chui) de noi sang doan vang vong
    last = main[-s(BEAT):].copy()
    bridge_src = np.concatenate([last, np.zeros((s(2.5), 2))])
    bridge = ff(reverb(bridge_src, 2.5, 0.6), hi=2500)[len(last):]
    bridge *= np.linspace(1, 0, len(bridge))[:, None] ** 2
    bridge *= R * 0.5 / rms(bridge[: s(0.5)])
    out = np.zeros((max(len(tail), len(bridge)), 2))
    out[: len(tail)] += tail
    out[: len(bridge)] += bridge
    # tat nhe phach cuoi cua drop trong 80ms tranh tieng 'tach'
    m = main.copy()
    k = s(0.08)
    m[-k:] *= np.linspace(1, 0.3, k)[:, None]
    return join(m, out)


out = end_C2()
save("menly_brfunk_end_C2.wav", out)
print("C2", round(len(out) / SR, 1), "s")
