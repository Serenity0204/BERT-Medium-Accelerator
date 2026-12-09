#!/usr/bin/env python3
"""Generate NPU test vectors, commands, and exact TFLM-style expected outputs."""
import math, random, sys
import numpy as np

BASE = 0x60000000
MEMB = 1 << 20
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
mem = np.zeros(MEMB, dtype=np.uint8)
cmds = []
checks = []   # (offset, expected bytes, stride, rows, cols, name)
top = 0x100

def alloc(n, align=16, skew=0):
    global top
    top = (top + align - 1) // align * align + skew
    a = top
    top += n
    assert top < MEMB
    return a

def wrap32(x):
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x >> 31 else x

def srdhm(a, b):
    if a == b == -(1 << 31):
        return (1 << 31) - 1
    ab = a * b
    nudge = (1 << 30) if ab >= 0 else 1 - (1 << 30)
    x = ab + nudge
    q = x // (1 << 31) if x >= 0 else -((-x) // (1 << 31))
    return wrap32(q)

def rdbp(x, e):
    mask = (1 << e) - 1
    rem = x & mask
    thr = (mask >> 1) + (1 if x < 0 else 0)
    return (x >> e) + (1 if rem > thr else 0)

def mbqm(x, m, shift):
    ls = max(shift, 0)
    rs = max(-shift, 0)
    return rdbp(srdhm(wrap32(x << ls), m), rs)

def quantize_multiplier(real):
    m, e = math.frexp(real)
    q = int(round(m * (1 << 31)))
    if q == (1 << 31):
        q //= 2
        e += 1
    return q, e

def cmd(f7, a, b):
    cmds.append((f7, a & 0xFFFFFFFF, b & 0xFFFFFFFF))

def gemm(T, K, N, xa, xs, wa, ws, km, ba, oa, os_, xoff, woff, mult, shift, zp, amin, amax):
    k4 = (K + 3) // 4
    tc = min(T, (4096 // k4) * 8)
    for t0 in range(0, T, tc):
        tt = min(tc, T - t0)
        for i, v in enumerate([K, tt, ws, os_, xoff, woff, mult, shift, zp, amin, amax]):
            cmd(0x00, v, i)
        cmd(0x10, BASE + xa + t0 * xs, (tt << 16) | xs)
        nb = (N + 15) // 16
        def lw(j):
            waddr = wa + (j * 16 if km else j * 16 * ws)
            cmd(0x20 | (j & 1) | (2 if km else 0), BASE + waddr, (BASE + ba + 64 * j) if ba is not None else 0)
        lw(0)
        if nb > 1:
            lw(1)
        for j in range(nb):
            cmd(0x30 | (j & 1), BASE + oa + t0 * os_ + 16 * j, min(16, N - 16 * j))
            if j + 2 < nb:
                lw(j + 2)
    cmd(0x40, 0, 0)

def test(name, T, K, N, xs=None, ws=None, km=False, os_=None, xoff=0, woff=0, bias=True,
         real=0.0013, zp=-3, relu=False, xskew=0, oskew=0):
    xs = xs or K
    os_ = os_ or N
    X = rng.integers(-128, 128, size=(T, xs), dtype=np.int64)
    if km:
        ws = ws or N
        W = rng.integers(-128, 128, size=(K, ws), dtype=np.int64)   # [k][n]
        Wn = W[:, :N].T
    else:
        ws = ws or K
        W = rng.integers(-128, 128, size=(N + 16, ws), dtype=np.int64)
        Wn = W[:N, :K]
    xa = alloc(T * xs, skew=xskew)
    mem[xa:xa + T * xs] = X.astype(np.int8).view(np.uint8).ravel()
    wa = alloc(W.size)
    mem[wa:wa + W.size] = W.astype(np.int8).view(np.uint8).ravel()
    B = rng.integers(-20000, 20000, size=((N + 15) // 16 * 16,), dtype=np.int64)
    ba = None
    if bias:
        ba = alloc(4 * B.size)
        mem[ba:ba + 4 * B.size] = B.astype(np.int32).view(np.uint8)
    else:
        B[:] = 0
    oa = alloc(T * os_ + 8, skew=oskew)
    mult, shift = quantize_multiplier(real)
    amin = zp if relu else -128
    amax = 127
    acc = (X[:, :K] + xoff) @ (Wn + woff).T + B[:N]
    exp = np.zeros((T, N), dtype=np.int64)
    for t in range(T):
        for n in range(N):
            v = mbqm(int(acc[t, n]), mult, shift) + zp
            exp[t, n] = min(max(v, amin), amax)
    gemm(T, K, N, xa, xs, wa, ws, km, ba, oa, os_, xoff, woff, mult, shift, zp, amin, amax)
    checks.append((oa, exp, os_, name))

which = sys.argv[2] if len(sys.argv) > 2 else "all"
if which in ("all", "fc"):
    test("fc", 125, 512, 48, xoff=56, real=0.0013)
if which in ("all", "fc_big"):
    test("fc_chunked_relu", 125, 2048, 32, xoff=128, real=0.00031, zp=-128, relu=True)
if which in ("all", "scores"):
    test("scores", 125, 64, 125, xs=512, ws=512, os_=125, xoff=-11, woff=3, bias=False,
         real=0.0021, zp=-37, oskew=3)
if which in ("all", "ctx", "netlist"):
    test("ctx", 125, 125, 64, xs=125, ws=64, km=True, os_=64, xoff=128, woff=13, bias=False,
         real=0.0042, zp=-14, xskew=1)
if which == "tiny":
    test("tiny", 8, 8, 16, xoff=0, bias=False, real=0.5, zp=0)
if which in ("all", "probe", "netlist"):
    test("probe_x19", 9, 16, 16, xs=19, real=0.0013)
    test("probe_w9", 3, 8, 5, xs=11, ws=9, real=0.0013, xskew=1)
if which in ("all", "small"):
    test("small_n2", 1, 512, 2, xoff=0, real=0.0002, zp=-128)

ew_expected = []
def qm_smaller(real):
    m, e = quantize_multiplier(real)
    assert e <= 0
    return m, e

def ew_test(n_quads):
    slots = []
    for slot in range(8):
        mode = slot % 4
        sa, sb, so = [float(10 ** rng.uniform(-3, 0)) for _ in range(3)]
        za, zb, zo = [int(rng.integers(-128, 128)) for _ in range(3)]
        p = dict(oa=-za, ob=-zb, zo=zo, mode=mode, l1=0, m1=0, r1=0, m2=0, r2=0)
        if mode == 0:
            m, sh = quantize_multiplier(sa * sb / so)
            p.update(lo=max(sh, 0), mo=m, ro=max(-sh, 0))
        else:
            ls = 7 if mode == 3 else 20
            mx = 2.0 * max(sa, sb)
            m1, s1 = qm_smaller(sa / mx)
            m2, s2 = qm_smaller(sb / mx)
            if mode == 3:
                so = so / 100.0
                om, os_ = qm_smaller(mx * mx / ((1 << (2 * ls)) * so))
            else:
                om, os_ = qm_smaller(mx / ((1 << ls) * so))
            p.update(l1=ls, m1=m1, r1=-s1, m2=m2, r2=-s2, lo=0, mo=om, ro=-os_)
        p.update(mn=-128, mx=127)
        if slot == 5:
            p.update(mn=zo, mx=127)  # relu-like clamp
        slots.append(p)
        fields = [p["oa"], p["ob"], p["l1"], p["m1"], p["r1"], p["m2"], p["r2"], p["lo"], p["mo"], p["ro"], p["zo"], p["mn"], p["mx"], p["mode"]]
        for f, v in enumerate(fields):
            cmd(0x60, v, (slot << 4) | f)
    def ref(p, a, b):
        a2, b2 = a + p["oa"], b + p["ob"]
        if p["mode"] == 0:
            raw = a2 * b2
        else:
            qa = mbqm(wrap32(a2 << p["l1"]), p["m1"], -p["r1"])
            qb = mbqm(wrap32(b2 << p["l1"]), p["m2"], -p["r2"])
            raw = qa + qb if p["mode"] == 1 else qa - qb
            if p["mode"] == 3:
                raw = wrap32(raw * raw)
        o = mbqm(wrap32(raw << p["lo"]), p["mo"], -p["ro"]) + p["zo"]
        return min(max(o, p["mn"]), p["mx"])
    pending = 0
    for q in range(n_quads):
        slot = q % 8
        a = rng.integers(-128, 128, size=4)
        b = rng.integers(-128, 128, size=4)
        aw = sum((int(x) & 0xFF) << (8 * i) for i, x in enumerate(a))
        bw = sum((int(x) & 0xFF) << (8 * i) for i, x in enumerate(b))
        cmd(0x70 | slot, aw, bw)
        exp = 0
        for i in range(4):
            exp |= (ref(slots[slot], int(a[i]), int(b[i])) & 0xFF) << (8 * i)
        ew_expected.append(exp)
        pending += 1
        if pending == 32 or q == n_quads - 1:
            for _ in range(pending):
                cmd(0x78, 0, 0)
            pending = 0

if which in ("all", "ew"):
    ew_test(2000)
if which == "netlist":
    ew_test(200)
np.save("ew_expected.npy", np.array(ew_expected, dtype=np.uint64))

with open("mem.hex", "w") as f:
    words = mem.view(np.uint32)
    f.write("\n".join(f"{w:08x}" for w in words))
with open("cmds.hex", "w") as f:
    for c in cmds:
        f.write(f"{c[0]:08x}\n{c[1]:08x}\n{c[2]:08x}\n")
    f.write("ffffffff\n")
np.save("checks.npy", np.array(checks, dtype=object), allow_pickle=True)
print(f"{len(cmds)} commands, tests: {[c[3] for c in checks]}")
