#!/usr/bin/env python3
"""Generate NPU test vectors, commands, and exact TFLM-style expected outputs."""
import math, random, re, sys
import numpy as np
import os

# output columns of the MAC array
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "srcs", "NPU.v")) as _f:
    COLS = int(re.search(r"parameter\s+COLS\s*=\s*(\d+)", _f.read()).group(1))

BASE = 0x60000000
MEMB = 1 << 23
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

def padded(n):
    # n rounded up to whole blocks of COLS columns
    return (n + COLS - 1) // COLS * COLS

def cmd(f7, a, b):
    cmds.append((f7, a & 0xFFFFFFFF, b & 0xFFFFFFFF))

def gemm(T, K, N, xa, xs, wa, ws, km, ba, oa, os_, xoff, woff, mult, shift, zp, amin, amax, xload=True, blk=0, oblk=0, wait=True):
    # blk: k-major W stored per block of COLS columns, block j at wa + j * blk (rows of COLS bytes, ws = COLS)
    # oblk: output stored per 16-column block too, block j at oa + j * oblk (rows os_ bytes apart)
    k4 = (K + 3) // 4
    tc = min(T, 128, (4096 // k4) * 16)
    for t0 in range(0, T, tc):
        tt = min(tc, T - t0)
        for i, v in enumerate([K, tt, ws, os_, xoff, woff, mult, shift, zp, amin, amax]):
            cmd(0x00, v, i)
        if xload:
            cmd(0x10, BASE + xa + t0 * xs, (tt << 16) | xs)
        nb = (N + COLS - 1) // COLS
        def lw(j):
            waddr = wa + (j * blk if blk else j * COLS if km else j * COLS * ws)
            cmd(0x20 | (j & 1) | (2 if km else 0), BASE + waddr, (BASE + ba + 4 * COLS * j) if ba is not None else 0)
        lw(0)
        if nb > 1:
            lw(1)
        for j in range(nb):
            cmd(0x30 | (j & 1), BASE + oa + t0 * os_ + j * (oblk or COLS), min(COLS, N - COLS * j))
            if j + 2 < nb:
                lw(j + 2)
    if wait:
        cmd(0x40, 0, 0)

def test(name, T, K, N, xs=None, ws=None, km=False, os_=None, xoff=0, woff=0, bias=True,
         real=0.0013, zp=-3, relu=False, xskew=0, oskew=0, extreme=False):
    xs = xs or K
    os_ = os_ or N
    def draw(shape):
        if extreme:
            return rng.choice(np.array([-128, -127, 127, 0, -1], dtype=np.int64), size=shape)
        return rng.integers(-128, 128, size=shape, dtype=np.int64)
    X = draw((T, xs))
    if km:
        ws = ws or N
        W = draw((K, ws))   # [k][n]
        Wn = W[:, :N].T
    else:
        ws = ws or K
        W = draw((padded(N), ws))
        Wn = W[:N, :K]
    xa = alloc(T * xs, skew=xskew)
    mem[xa:xa + T * xs] = X.astype(np.int8).view(np.uint8).ravel()
    wa = alloc(W.size)
    mem[wa:wa + W.size] = W.astype(np.int8).view(np.uint8).ravel()
    B = rng.integers(-20000, 20000, size=(padded(N),), dtype=np.int64)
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
    test("fc_full_relu", 125, 2048, 32, xoff=128, real=0.00031, zp=-128, relu=True)
    test("fc_chunked", 150, 1600, 24, xoff=-7, real=0.00035, zp=9)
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
if which in ("all", "edge", "netlist"):
    test("edge_hi", 37, 2048, 20, xoff=255, woff=-256, real=0.00000003, zp=5, extreme=True)
    test("edge_lo", 18, 300, 16, xoff=-256, woff=255, real=0.00000005, zp=-7, extreme=True, xskew=2)
    test("edge_t1", 1, 3, 16, xoff=-256, woff=-256, real=0.00001, zp=0, extreme=True)
def skip_test(name, T, K1, N1, N2, frac_dead=0.7, kmajor=False):
    # GEMM A (recorded, ReLU) -> GEMM B over A's output with k-skipping.
    X = rng.integers(-128, 128, size=(T, K1), dtype=np.int64)
    W1 = rng.integers(-128, 128, size=(N1, K1), dtype=np.int64)
    B1 = rng.integers(-20000, 20000, size=(N1,), dtype=np.int64)
    dead = rng.random(N1) < frac_dead
    B1[dead] = -50_000_000
    xa = alloc(X.size); mem[xa:xa + X.size] = X.astype(np.int8).view(np.uint8).ravel()
    w1 = alloc(W1.size); mem[w1:w1 + W1.size] = W1.astype(np.int8).view(np.uint8).ravel()
    b1 = alloc(4 * N1); mem[b1:b1 + 4 * N1] = B1.astype(np.int32).view(np.uint8)
    ya = alloc(T * N1, align=32)
    m1, s1 = quantize_multiplier(0.0011)
    zp1 = -128
    acc = (X + 3) @ W1.T + B1
    Y = np.array([[min(max(mbqm(int(acc[t, n]), m1, s1) + zp1, zp1), 127) for n in range(N1)] for t in range(T)])
    cmd(0x00, 0x3, 15)                      # record, clear
    gemm(T, K1, N1, xa, K1, w1, K1, False, b1, ya, N1, 3, 0, m1, s1, zp1, zp1, 127)
    checks.append((ya, Y.copy(), N1, name + "_a"))
    keep = (Y != zp1).any(axis=0)
    kp = int(keep.sum())
    assert 0 < kp < N1
    W2 = rng.integers(-128, 128, size=(padded(N2), N1), dtype=np.int64)
    B2 = rng.integers(-20000, 20000, size=(padded(N2),), dtype=np.int64)
    w2 = alloc(W2.size); mem[w2:w2 + W2.size] = W2.astype(np.int8).view(np.uint8).ravel()
    b2 = alloc(4 * B2.size); mem[b2:b2 + 4 * B2.size] = B2.astype(np.int32).view(np.uint8)
    oa = alloc(T * N2 + 8)
    m2, s2 = quantize_multiplier(0.0009)
    acc2 = (Y + 128) @ W2[:N2].T + B2[:N2]
    Z = np.array([[min(max(mbqm(int(acc2[t, n]), m2, s2) - 5, -128), 127) for n in range(N2)] for t in range(T)])
    if kmajor:                               # W2 stored [N1][padded N2] (k-major), gathered by row
        w2k = alloc(W2.size)
        mem[w2k:w2k + W2.size] = np.ascontiguousarray(W2.T).astype(np.int8).view(np.uint8).ravel()
        w2, ws2 = w2k, padded(N2)
    else:
        ws2 = N1
    cmd(0x00, 0x4 | (N1 << 16), 15)         # apply, rows of N1 bytes
    gemm(T, kp, N2, ya, N1, w2, ws2, kmajor, b2, oa, N2, 128, 0, m2, s2, -5, -128, 127)
    cmd(0x00, 0, 15)
    checks.append((oa, Z, N2, name + f"_b(k'={kp}/{N1})"))

if which in ("all", "skip", "netlist"):
    skip_test("skip", 37, 96, 160, 40)
    skip_test("skip2", 125, 64, 512, 24, frac_dead=0.9)
    skip_test("gath", 37, 96, 160, 40, kmajor=True)
    skip_test("gath2", 125, 64, 512, 32, frac_dead=0.9, kmajor=True)
if which in ("all", "skip"):
    skip_test("gath_wide", 125, 32, 2048, 32, frac_dead=0.3, kmajor=True)
def blocked(Wkn):
    # [K][N] -> [N/COLS][K][COLS] (N padded to COLS)
    K, N = Wkn.shape
    nb = (N + COLS - 1) // COLS
    P = np.zeros((K, nb * COLS), dtype=np.int64)
    P[:, :N] = Wkn
    return np.ascontiguousarray(P.reshape(K, nb, COLS).transpose(1, 0, 2))

def gs_pattern(T, K, zero, frac_dead=0.3, frac_group=0.4):
    # X with whole columns, per-group columns and single entries at `zero`, in runs
    X = rng.integers(-128, 128, size=(T, K), dtype=np.int64)
    kind = np.zeros(K, dtype=np.int64)
    k = 0
    while k < K:
        n = int(rng.integers(1, 70))
        kind[k:k + n] = rng.choice(3, p=[frac_dead, frac_group, 1 - frac_dead - frac_group])
        k += n
    for k in range(K):
        if kind[k] == 0:
            X[:, k] = zero
        elif kind[k] == 1:
            for g0 in range(0, T, 16):
                if rng.random() < 0.6:
                    X[g0:g0 + 16, k] = zero
                else:
                    sel = rng.random(min(16, T - g0)) < 0.7
                    X[g0:g0 + 16, k][sel] = zero
        else:
            X[rng.random(T) < 0.2, k] = zero
    # the last group's tail columns dead, so its last k/4 word is often empty
    X[(T - 1) // 16 * 16:, K - 5:] = zero
    return X

def gs_test(name, T, K, N, xoff, km=False, blkw=False):
    # plain GEMM with per-group k-skipping (bit 3), X from gs_pattern
    X = gs_pattern(T, K, max(-128, min(127, -xoff)))
    xa = alloc(X.size, skew=1)
    mem[xa:xa + X.size] = X.astype(np.int8).view(np.uint8).ravel()
    if km:
        Wkn = rng.integers(-128, 128, size=(K, N), dtype=np.int64)
        Wm = blocked(Wkn) if blkw else Wkn
        wa = alloc(Wm.size)
        mem[wa:wa + Wm.size] = Wm.astype(np.int8).view(np.uint8).ravel()
        Wn = Wkn.T
        ws = COLS if blkw else N
    else:
        Wn = rng.integers(-128, 128, size=(padded(N), K), dtype=np.int64)
        wa = alloc(Wn.size)
        mem[wa:wa + Wn.size] = Wn.astype(np.int8).view(np.uint8).ravel()
        Wn = Wn[:N]
        ws = K
    B = rng.integers(-20000, 20000, size=(padded(N),), dtype=np.int64)
    ba = alloc(4 * B.size)
    mem[ba:ba + 4 * B.size] = B.astype(np.int32).view(np.uint8)
    oa = alloc(T * N + 8)
    woff = -9
    mult, shift = quantize_multiplier(0.0007)
    acc = (X + xoff) @ (Wn + woff).T + B[:N]
    Z = np.array([[min(max(mbqm(int(acc[t, n]), mult, shift) + 4, -128), 127) for n in range(N)] for t in range(T)])
    cmd(0x00, 0x8, 15)
    gemm(T, K, N, xa, K, wa, ws, km, ba, oa, N, xoff, woff, mult, shift, 4, -128, 127, blk=(K * COLS if blkw else 0))
    cmd(0x00, 0, 15)
    checks.append((oa, Z, N, name))

def gs_skip_test(name, T, N1, N2, gs=True):
    # FFN-like chain: GEMM A copies X1 (identity W, out = X1) recording the
    # k-mask (dead value -128); GEMM B gathers W2 stored per block of columns
    # (merged bursts) and skips per group.
    X1 = gs_pattern(T, N1, -128)
    X1[:, rng.random(N1) < 0.05] = -128
    xa = alloc(X1.size)
    mem[xa:xa + X1.size] = X1.astype(np.int8).view(np.uint8).ravel()
    W1 = np.eye(N1, dtype=np.int64)
    w1 = alloc(W1.size)
    mem[w1:w1 + W1.size] = W1.astype(np.int8).view(np.uint8).ravel()
    ya = alloc(T * N1, align=32)
    cmd(0x00, 0x3, 15)
    gemm(T, N1, N1, xa, N1, w1, N1, False, None, ya, N1, -128, 0, 1 << 30, 1, 128, -128, 127)
    checks.append((ya, X1.copy(), N1, name + "_a"))
    keep = (X1 != -128).any(axis=0)
    kp = int(keep.sum())
    assert 0 < kp < N1
    W2 = rng.integers(-128, 128, size=(N1, N2), dtype=np.int64)    # [k][n]
    Wb = blocked(W2)
    w2 = alloc(Wb.size)
    mem[w2:w2 + Wb.size] = Wb.astype(np.int8).view(np.uint8).ravel()
    B2 = rng.integers(-20000, 20000, size=(padded(N2),), dtype=np.int64)
    b2 = alloc(4 * B2.size); mem[b2:b2 + 4 * B2.size] = B2.astype(np.int32).view(np.uint8)
    oa = alloc(T * N2 + 8)
    m2, s2 = quantize_multiplier(0.0009)
    acc2 = (X1 + 128) @ (W2 - 3) + B2[:N2]
    Z = np.array([[min(max(mbqm(int(acc2[t, n]), m2, s2) - 5, -128), 127) for n in range(N2)] for t in range(T)])
    cmd(0x00, (0xC if gs else 0x4) | (N1 << 16), 15)
    gemm(T, kp, N2, ya, N1, w2, COLS, True, b2, oa, N2, 128, -3, m2, s2, -5, -128, 127, blk=N1 * COLS)
    cmd(0x00, 0, 15)
    checks.append((oa, Z, N2, name + f"_b(k'={kp}/{N1})"))

def vblk_test(name, T, K, N, R, head=0, n1=0):
    # GEMM A writes V per block of COLS columns [n1/COLS][T][COLS], one GEMM per
    # n1 columns (heads); GEMM B reads head's V as blocked k-major W (the P.V of
    # an attention layer).
    n1 = n1 or N
    hb = (n1 + COLS - 1) // COLS                 # blocks per head
    X = rng.integers(-128, 128, size=(T, K), dtype=np.int64)
    W1 = rng.integers(-128, 128, size=(N + COLS, K), dtype=np.int64)
    xa = alloc(X.size); mem[xa:xa + X.size] = X.astype(np.int8).view(np.uint8).ravel()
    w1 = alloc(W1.size); mem[w1:w1 + W1.size] = W1.astype(np.int8).view(np.uint8).ravel()
    va = alloc(N // n1 * hb * T * COLS + 8)
    m1, s1 = quantize_multiplier(0.0004)
    V = np.array([[min(max(mbqm(int(a), m1, s1) + 3, -128), 127) for a in row] for row in (X + 5) @ W1[:N].T])
    for h in range(N // n1):
        gemm(T, K, n1, xa, K, w1 + h * n1 * K, K, False, None, va + h * hb * T * COLS, COLS, 5, 0, m1, s1, 3,
             -128, 127, oblk=T * COLS)
        for j in range(hb):
            cols = V[:, h * n1:(h + 1) * n1][:, COLS * j:COLS * j + COLS]
            checks.append((va + (h * hb + j) * T * COLS, cols, COLS, f"{name}_a{h}.{j}"))
    P = rng.integers(-128, 128, size=(R, T), dtype=np.int64)
    pa = alloc(P.size); mem[pa:pa + P.size] = P.astype(np.int8).view(np.uint8).ravel()
    m2, s2 = quantize_multiplier(0.0006)
    acc = (P + 128) @ (V[:, head * n1:(head + 1) * n1] - 3)
    Z = np.array([[min(max(mbqm(int(a), m2, s2) - 7, -128), 127) for a in row] for row in acc])
    oa = alloc(R * n1 + 8)
    gemm(R, T, n1, pa, T, va + head * hb * T * COLS, COLS, True, None, oa, n1, 128, -3, m2, s2, -7, -128, 127,
         blk=T * COLS)
    checks.append((oa, Z, n1, name + "_b"))

if which in ("all", "gs", "vblk"):
    vblk_test("vblk_deg", 125, 32, 100, 1)
    vblk_test("vblk_head", 37, 24, 128, 37, head=1, n1=64)

if which in ("gs", "netlist"):
    gs_test("gs_row", 125, 301, 40, 7)
    gs_test("gs_km_blk", 125, 258, 36, -128, km=True, blkw=True)
    gs_skip_test("gs_skip", 125, 512, 48)
if which == "gs":
    gs_test("gs_chunk", 150, 130, 20, 128)
    gs_test("gs_km", 37, 64, 32, -5, km=True)
    gs_test("gs_xoff_out", 20, 33, 16, 200)
    gs_skip_test("merge_only", 125, 320, 32, gs=False)
    gs_skip_test("gs_skip_wide", 125, 1024, 16)
if which in ("all", "xupper", "netlist"):
    # 8 groups x 275 words: X buffer words above 2048
    test("x_upper", 125, 1100, 16, xoff=-3, real=0.0004, zp=2, xskew=1)
if which in ("all", "small"):
    test("small_n2", 1, 512, 2, xoff=0, real=0.0002, zp=-128)

def dp_run(name, X, W, xoff, woff, real, gs=False):
    # GEMM of the given X [T][K] and W [N][K]
    T, K = X.shape
    N = W.shape[0]
    Wm = np.zeros((padded(N), K), dtype=np.int64)
    Wm[:N] = W
    xa = alloc(X.size); mem[xa:xa + X.size] = X.astype(np.int8).view(np.uint8).ravel()
    wa = alloc(Wm.size); mem[wa:wa + Wm.size] = Wm.astype(np.int8).view(np.uint8).ravel()
    B = rng.integers(-500, 500, size=(padded(N),), dtype=np.int64)
    ba = alloc(4 * B.size); mem[ba:ba + 4 * B.size] = B.astype(np.int32).view(np.uint8)
    oa = alloc(T * N + 8)
    mult, shift = quantize_multiplier(real)
    acc = (X + xoff) @ (W + woff).T + B[:N]
    Z = np.array([[min(max(mbqm(int(acc[t, n]), mult, shift) + 1, -128), 127) for n in range(N)] for t in range(T)])
    if gs:
        cmd(0x00, 0x8, 15)
    gemm(T, K, N, xa, K, wa, K, False, ba, oa, N, xoff, woff, mult, shift, 1, -128, 127)
    if gs:
        cmd(0x00, 0, 15)
    checks.append((oa, Z, N, name))

# Odd and short K, and operands at the ends of the range: -128 * -128 makes the
# largest low half of the packed product, +16384, and a negative one borrows
# from the high half. The multiplier keeps outputs mid-range, so an error of
# 65536 shows.
def dp_test(K, T=20, N=32):
    lo = np.full((T, K), -128, dtype=np.int64)
    dp_run(f"dp_min_k{K}", lo, np.full((N, K), -128, dtype=np.int64), 0, 0, 100 / (K * 16384))
    ends = np.array([-128, 127], dtype=np.int64)
    dp_run(f"dp_mix_k{K}", rng.choice(ends, size=(T, K), p=[0.7, 0.3]), rng.choice(ends, size=(N, K), p=[0.7, 0.3]),
           3, -2, 60 / (math.sqrt(K) * 16384))
    dp_run(f"dp_rand_k{K}", rng.integers(-128, 128, size=(T, K)), rng.integers(-128, 128, size=(N, K)),
           9, -5, 40 / (math.sqrt(K) * 5000))

def dp_gs_test(name, T, K, N, xoff, woff, low):
    # per group, the k/4 words have 0 to 4 set bits; every group's total is odd.
    # low: every nonzero x and every w is -128
    zero = max(-128, min(127, -xoff))
    X = np.full((T, K), zero, dtype=np.int64)
    for g, g0 in enumerate(range(0, T, 16)):
        rows = min(16, T - g0)
        cols = []
        for w in range((K + 3) // 4):
            bits = min(4, K - 4 * w)
            n = min(bits, (w + g) % 5)
            cols += [4 * w + int(b) for b in rng.choice(bits, size=n, replace=False)]
        if len(cols) % 2 == 0:
            if cols:
                cols.pop(int(rng.integers(len(cols))))
            else:
                cols = [1]
        for k in cols:
            sel = rng.random(rows) < 0.8
            sel[int(rng.integers(rows))] = True
            v = np.full(rows, -128) if low else rng.integers(-128, 128, size=rows)
            v[v == zero] = 1 if zero != 1 else 2
            X[g0:g0 + rows, k][sel] = v[sel]
    W = np.full((N, K), -128, dtype=np.int64) if low else rng.integers(-128, 128, size=(N, K))
    dp_run(name, X, W, xoff, woff, 100 / (K * 16384) if low else 40 / (math.sqrt(K) * 5000), gs=True)

if which in ("all", "dp", "netlist"):
    for K in (1, 2, 3, 5, 125):
        dp_test(K)
if which in ("all", "dp"):
    # the largest sum an accumulator has to hold: 2048 * 16384
    dp_run("dp_min_k2048", np.full((16, 2048), -128), np.full((16, 2048), -128), 0, 0, 100 / (2048 * 16384))
if which in ("all", "dp", "gs", "netlist"):
    dp_gs_test("dp_gs_min", 96, 43, 32, 0, 0, True)
    dp_gs_test("dp_gs_rand", 96, 61, 32, 11, -7, False)
    dp_gs_test("dp_gs_xo128", 40, 22, 16, 128, 9, False)
if which == "perf":
    test("perf", 125, 512, 64)

def requant(acc, mult, shift, zp, amin=-128, amax=127):
    # mbqm over an int64 array (acc fits in int32)
    ab = (acc.astype(np.int64) << max(shift, 0)) * mult
    x = ab + np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    q = np.where(x >= 0, x >> 31, -((-x) >> 31))
    rs = max(-shift, 0)
    mask = (1 << rs) - 1
    q = (q >> rs) + ((q & mask) > ((mask >> 1) + (q < 0)))
    return np.clip(q + zp, amin, amax)

def put(a, **kw):
    b = np.ascontiguousarray(a).astype(np.int8).view(np.uint8).ravel()
    at = alloc(b.size, **kw)
    mem[at:at + b.size] = b
    return at

status_expected = []
def kmask_count(n):
    # STATUS with the k-mask count (after a WAIT: STATUS does not queue)
    cmd(0x40, 0, 0)
    cmd(0x58, 0, 0)
    status_expected.append(n)

def put32(a):
    at = alloc(4 * a.size)
    mem[at:at + 4 * a.size] = a.astype(np.int32).view(np.uint8)
    return at

# ---------------- row unit: ADD and LayerNorm ----------------
def row_cfg(o_base, a_stride, b_stride, o_stride, rows, words, mono=0, fwd=False, small=False):
    cmd(0x00, BASE + o_base, 11)
    cmd(0x00, (b_stride << 16) | a_stride, 12)
    cmd(0x00, o_stride, 13)
    cmd(0x00, (int(small) << 20) | (int(fwd) << 19) | (mono << 16) | (words << 8) | rows, 14)

def fwd_gemm(name, X, N):
    """GEMM on X rows the previous row job forwarded into the X buffer (no LOAD_X)."""
    T, K = X.shape
    W = rng.integers(-128, 128, size=(padded(N), K), dtype=np.int64)
    B = rng.integers(-20000, 20000, size=(padded(N),), dtype=np.int64)
    wa = alloc(W.size); mem[wa:wa + W.size] = W.astype(np.int8).view(np.uint8).ravel()
    ba = alloc(4 * B.size); mem[ba:ba + 4 * B.size] = B.astype(np.int32).view(np.uint8)
    oa = alloc(T * N + 8)
    xoff, woff, zp = 37, -5, 3
    mult, shift = quantize_multiplier(0.00071)
    acc = (X + xoff) @ (W[:N] + woff).T + B[:N]
    exp = np.zeros((T, N), dtype=np.int64)
    for t in range(T):
        for n in range(N):
            exp[t, n] = min(max(mbqm(int(acc[t, n]), mult, shift) + zp, -128), 127)
    gemm(T, K, N, 0, K, wa, K, False, ba, oa, N, xoff, woff, mult, shift, zp, -128, 127, xload=False)
    checks.append((oa, exp, N, name))

# The quantized steps of the TFLite reference. A step's parameters: its
# arithmetic params in the order of SLOT_KEYS (mode 0 MUL, 1 ADD, 2 SUB, 3
# squared difference).
SLOT_KEYS = ["oa", "ob", "l1", "m1", "r1", "m2", "r2", "lo", "mo", "ro", "zo", "mn", "mx", "mode"]

def ref_op(p, a, b):
    a2 = np.asarray(a, dtype=np.int64) + p["oa"]
    b2 = np.asarray(b, dtype=np.int64) + p["ob"]
    big = 1 << 62
    if p["mode"] == 0:
        raw = a2 * b2
    else:
        qa = requant(a2 << p["l1"], p["m1"], -p["r1"], 0, -big, big)
        qb = requant(b2 << p["l1"], p["m2"], -p["r2"], 0, -big, big)
        raw = qa + qb if p["mode"] == 1 else qa - qb
        if p["mode"] == 3:
            raw = raw * raw
    return requant(raw << p["lo"], p["mo"], -p["ro"], p["zo"], p["mn"], p["mx"])

def sat8(v):
    return np.clip(v, -128, 127)

# The LayerNorms of models/bert_npu.tflite: steps SQD, gain, mean * gain, SUB,
# x * gain, ADD, and the residual ADD in front.
REAL_LN = [
    [[35,-95,7,1073741824,0,1142771151,7,0,1338775719,18,-128,-128,127,3], [128,128,0,0,0,0,0,0,1077952646,7,-128,-128,127,0], [-95,128,0,0,0,0,0,0,1662680959,9,3,-128,127,0],
     [-11,-3,20,1855509947,1,1073741824,0,0,1073741824,18,3,-128,127,2], [35,128,0,0,0,0,0,0,1239495086,6,-58,-128,127,0],
     [58,-3,20,1073741824,0,1703825642,5,0,1098225501,18,-56,-128,127,1], [35,24,20,1073741824,0,1087348612,1,0,1073741824,18,-35,-128,127,1]],
    [[54,-11,7,1073741824,0,2020745576,9,0,2129629777,19,-128,-128,127,3], [128,128,0,0,0,0,0,0,1077952482,7,-128,-128,127,0], [-11,128,0,0,0,0,0,0,1715416755,12,-48,-128,127,0],
     [48,48,20,2075160691,1,1073741824,0,0,1073741824,18,-48,-128,127,2], [54,128,0,0,0,0,0,0,1390209304,7,-85,-128,127,0],
     [85,48,20,1073741824,0,1637654111,4,0,1073741824,18,-85,-128,127,1], [54,56,20,1073741824,0,1795983735,1,0,1073741824,18,-54,-128,127,1]],
    [[65,123,7,1073741824,0,1147822450,10,0,1903132531,19,-128,-128,127,3], [128,128,0,0,0,0,0,0,1077952584,7,-128,-128,127,0], [123,128,0,0,0,0,0,0,1513255672,12,-51,-128,127,0],
     [55,51,20,2102184192,1,1073741824,0,0,1073741824,18,-51,-128,127,2], [65,128,0,0,0,0,0,0,1465043488,6,-82,-128,127,0],
     [82,51,20,1073741824,0,1111252934,4,0,1073741824,18,-82,-128,127,1], [54,56,20,1073741824,0,1795983735,1,0,1073741824,18,-54,-128,127,1]],
    [[79,80,7,1073741824,0,1958302465,11,0,1653503502,19,-128,-128,127,3], [128,128,0,0,0,0,0,0,1077952570,7,-128,-128,127,0], [80,128,0,0,0,0,0,0,1208153377,13,-47,-128,127,0],
     [48,47,20,2123505631,1,1073741824,0,0,1073741824,18,-47,-128,127,2], [79,128,0,0,0,0,0,0,1165862162,7,-94,-128,127,0],
     [94,47,20,1073741824,0,1889752401,5,0,1073741824,18,-94,-128,127,1], [79,82,20,1073741824,0,1978704909,1,0,1073741824,18,-79,-128,127,1]],
    [[92,128,7,1073741824,0,2036870726,11,0,1466934561,19,-128,-128,127,3], [128,128,0,0,0,0,0,0,1077952553,7,-128,-128,127,0], [128,128,0,0,0,0,0,0,1255093121,11,-9,-128,127,0],
     [15,9,20,2107285977,1,1073741824,0,0,1073741824,18,-9,-128,127,2], [92,128,0,0,0,0,0,0,1299589697,6,-74,-128,127,0],
     [74,9,20,1073741824,0,2109083515,6,0,1073741824,18,-74,-128,127,1], [79,82,20,1073741824,0,1978704909,1,0,1073741824,18,-79,-128,127,1]],
    [[83,128,7,1073741824,0,1400159276,11,0,1590000632,19,-128,-128,127,3], [128,128,0,0,0,0,0,0,1077952529,7,-128,-128,127,0], [128,128,0,0,0,0,0,0,1967541536,14,-60,-128,127,0],
     [61,60,20,2133243549,1,1073741824,0,0,1073741824,18,-60,-128,127,2], [83,128,0,0,0,0,0,0,1145367148,7,-95,-128,127,0],
     [95,60,20,1073741824,0,1630152561,5,0,1073741824,18,-95,-128,127,1], [83,74,20,1073741824,0,1992374314,1,0,1073741824,18,-83,-128,127,1]],
    [[95,128,7,1073741824,0,1561448870,11,0,1424913318,19,-128,-128,127,3], [128,128,0,0,0,0,0,0,1077952557,7,-128,-128,127,0], [128,128,0,0,0,0,0,0,1632731587,12,-19,-128,127,0],
     [25,19,20,2120245958,1,1073741824,0,0,1073741824,18,-19,-128,127,2], [95,128,0,0,0,0,0,0,1998402585,7,-75,-128,127,0],
     [75,19,20,1073741824,0,1911155198,6,0,1074922227,18,-76,-128,127,1], [83,74,20,1073741824,0,1992374314,1,0,1073741824,18,-83,-128,127,1]],
    [[78,128,7,1073741824,0,1910811179,12,0,1676276482,19,-128,-128,127,3], [128,128,0,0,0,0,0,0,1077952566,7,-128,-128,127,0], [128,128,0,0,0,0,0,0,1506029519,14,-75,-128,127,0],
     [76,75,20,2137846660,1,1073741824,0,0,1073741824,18,-75,-128,127,2], [78,128,0,0,0,0,0,0,1155748011,7,-97,-128,127,0],
     [97,75,20,1073741824,0,1466383090,5,0,1073741824,18,-97,-128,127,1], [78,76,20,1073741824,0,2136321536,1,0,1073741824,18,-78,-128,127,1]],
    [[97,128,7,1073741824,0,2109015149,11,0,1403346894,19,-128,-128,127,3], [128,128,0,0,0,0,0,0,1077952604,7,-128,-128,127,0], [128,128,0,0,0,0,0,0,1157972107,11,12,-128,127,0],
     [-5,-12,20,2110301432,1,1073741824,0,0,1073741824,18,12,-128,127,2], [97,128,0,0,0,0,0,0,1197056181,6,-72,-128,127,0],
     [72,-12,20,1073741824,0,1090099495,5,0,1077898330,18,-73,-128,127,1], [78,76,20,1073741824,0,2136321536,1,0,1073741824,18,-78,-128,127,1]],
    [[75,-127,7,1073741824,0,1238575170,11,0,1717691823,19,-128,-128,127,3], [128,128,0,0,0,0,0,0,1077952621,7,-128,-128,127,0], [-127,128,0,0,0,0,0,0,2051053382,14,-64,-128,127,0],
     [63,64,20,2122059132,1,1073741824,0,0,1073741824,18,-64,-128,127,2], [75,128,0,0,0,0,0,0,1160134159,7,-94,-128,127,0],
     [94,64,20,1073741824,0,1401146724,5,0,1073741824,18,-94,-128,127,1], [75,73,20,2130126378,1,1073741824,0,0,1082491177,18,-75,-128,127,1]],
    [[109,128,7,1073741824,0,1891479626,10,0,1262643706,19,-128,-128,127,3], [128,128,0,0,0,0,0,0,1077952496,7,-128,-128,127,0], [128,128,0,0,0,0,0,0,1232907450,7,-52,-128,127,0],
     [66,52,20,2045167194,1,1073741824,0,0,1073741824,18,-52,-128,127,2], [109,128,0,0,0,0,0,0,1230704718,3,-85,-128,127,0],
     [85,52,20,1073741824,0,1888100279,6,0,1073922892,18,-85,-128,127,1], [75,73,20,2130126378,1,1073741824,0,0,1082491177,18,-75,-128,127,1]],
    [[85,128,7,1073741824,0,1260607393,11,0,1555333191,19,-128,-128,127,3], [128,128,0,0,0,0,0,0,1077952660,7,-128,-128,127,0], [128,128,0,0,0,0,0,0,1666189882,13,-77,-128,127,0],
     [79,77,20,2141359012,1,1073741824,0,0,1073741824,18,-77,-128,127,2], [85,128,0,0,0,0,0,0,1274331809,7,-105,-128,127,0],
     [105,77,20,1073741824,0,1928270141,6,0,1073741824,18,-105,-128,127,1], [85,85,20,2079698716,1,1073741824,0,0,1108738968,18,-85,-128,127,1]],
    [[125,128,7,1073741824,0,2011582656,10,0,1110729536,19,-128,-128,127,3], [128,128,0,0,0,0,0,0,1077952627,7,-128,-128,127,0], [128,128,0,0,0,0,0,0,1807052739,8,-80,-128,127,0],
     [95,80,20,2058552779,1,1073741824,0,0,1073741824,18,-80,-128,127,2], [125,128,0,0,0,0,0,0,1746634697,4,-94,-128,127,0],
     [94,80,20,1073741824,0,1944326244,6,0,1073741824,18,-94,-128,127,1], [85,85,20,2079698716,1,1073741824,0,0,1108738968,18,-85,-128,127,1]],
    [[95,128,7,1073741824,0,1467363703,11,0,1422908530,19,-128,-128,127,3], [128,128,0,0,0,0,0,0,1077952644,7,-128,-128,127,0], [128,128,0,0,0,0,0,0,1116723162,12,-95,-128,127,0],
     [97,95,20,1073741824,0,2107602301,1,0,1094059827,18,-95,-128,127,2], [95,128,0,0,0,0,0,0,1209705095,7,-116,-128,127,0],
     [116,95,20,1073741824,0,1589541086,6,0,1074308741,18,-116,-128,127,1], [95,94,20,2129120108,1,1073741824,0,0,1083002786,18,-95,-128,127,1]],
    [[123,128,7,1073741824,0,1937224574,10,0,1129093997,19,-128,-128,127,3], [128,128,0,0,0,0,0,0,1077952571,7,-128,-128,127,0], [128,128,0,0,0,0,0,0,1913205527,10,-14,-128,127,0],
     [19,14,20,1073741824,0,2133068911,1,0,1080997898,18,-14,-128,127,2], [123,128,0,0,0,0,0,0,1877380514,5,-107,-128,127,0],
     [107,14,20,1073741824,0,1900949801,5,0,1076961893,18,-108,-128,127,1], [95,94,20,2129120108,1,1073741824,0,0,1083002786,18,-95,-128,127,1]],
    [[108,128,7,1073741824,0,1507978231,10,0,1274898489,19,-128,-128,127,3], [128,128,0,0,0,0,0,0,1077952523,7,-128,-128,127,0], [128,128,0,0,0,0,0,0,1378286475,11,-47,-128,127,0],
     [55,47,20,1073741824,0,2145945242,1,0,1074511579,18,-47,-128,127,2], [108,128,0,0,0,0,0,0,1100805445,6,-110,-128,127,0],
     [110,47,20,1073741824,0,1204387243,5,0,1074120903,18,-110,-128,127,1], [108,108,20,2073386877,1,1073741824,0,0,1112114210,18,-108,-128,127,1]],
    [[109,128,7,1073741824,0,1958079960,10,0,1263998601,19,-128,-128,127,3], [128,128,0,0,0,0,0,0,1077952537,7,-128,-128,127,0], [128,128,0,0,0,0,0,0,1272390866,10,19,-128,127,0],
     [-2,-19,20,2130063916,1,1073741824,0,0,1073741824,18,19,-128,127,2], [109,128,0,0,0,0,0,0,1571179762,6,-98,-128,127,0],
     [98,-19,20,1073741824,0,1208942821,5,0,1073741824,18,-98,-128,127,1], [108,108,20,2073386877,1,1073741824,0,0,1112114210,18,-108,-128,127,1]],
]

def first_reaching(f, lo, hi, values):
    # per v: the smallest z in [lo, hi] with f(z) >= v, else hi + 1
    first = []
    for v in values:
        a, b = lo, hi + 1
        while a < b:
            mid = (a + b) // 2
            if f(mid) >= v: b = mid
            else: a = mid + 1
        first.append(a)
    return first

def bound_c(g, lo, hi, values, first, s, cl, ch):
    for v, z in zip(values, first):
        if z <= hi: cl = max(cl, (v << s) - g(z))
        if z > lo: ch = min(ch, (v << s) - g(z - 1) - 1)
    return (cl, ch) if cl <= ch else None

M_TRIES = [0, 1, -1, 2, -2, 3, -3]
NONE = 1 << 62

def solve_mul(p):
    """(m, C, s - 27) of unit M for one MUL step, or None."""
    a = (-128 + p["oa"], 127 + p["oa"]); b = (-128 + p["ob"], 127 + p["ob"])
    ends = [x * y for x in a for y in b]
    lo, hi = min(ends), max(ends)
    f = lambda z: min(max(mbqm(z, p["mo"], -p["ro"]) + p["zo"], -128), 127)
    values = range(-127, 128)
    first = first_reaching(f, lo, hi, values)
    s = p["ro"] + 24
    for step in M_TRIES:
        m = ((p["mo"] + 64) >> 7) + step
        if m >= 1 << 24: continue
        r = bound_c(lambda z: z * m + ((1 << 24) if z >= 0 else 0), lo, hi, values, first, s, -NONE, NONE)
        if not r: continue
        cl, ch = r
        neg = ch if cl == -NONE else cl if ch == NONE else cl + (ch - cl) // 2
        pos = neg + (1 << 24)
        if neg >> 40 != pos >> 40 or neg < -(1 << 46) or pos > 1 << 46: continue
        return m, pos, s - 27
    return None

INT8 = np.arange(-128, 128, dtype=np.int64)

def solve_lin(p, unit_a=False):
    """(ma, mb, C) with sat8((a * ma + b * mb + C) >>> 23) == the ADD or SUB
    step p over all 65536 pairs, or None; unit_a: ma = 2^23 (unit L)."""
    F = ref_op(p, INT8[:, None], INT8[None, :])
    o = p["mo"] / 2**31 * 2.0 ** (p["lo"] - p["ro"] + p["l1"])
    ma0 = round(p["m1"] / 2**31 / 2**p["r1"] * o * 2**23)
    mb0 = round(p["m2"] / 2**31 / 2**p["r2"] * o * 2**23) * (-1 if p["mode"] == 2 else 1)
    for da, db in [(x, y) for x in M_TRIES[:5] for y in M_TRIES[:5]]:
        ma, mb = ma0 + da, mb0 + db
        if unit_a:
            ma = 1 << 23
        if not (-(1 << 24) <= ma < 1 << 24 and -(1 << 24) <= mb < 1 << 24): continue
        z = INT8[:, None] * ma + INT8[None, :] * mb
        cl = np.where(F > -128, (F << 23) - z, -NONE).max()
        ch = np.where(F < 127, ((F + 1) << 23) - 1 - z, NONE).min()
        if cl <= ch:
            c = int(ch if cl == -NONE else cl if ch == NONE else cl + (ch - cl) // 2)
            return ma, mb, c
    return None

def sqd_entries(f):
    """Table 12 from f(d), d = 0 .. 2^14 - 1 (non-decreasing), or None."""
    out = []
    for i in range(1024):
        w = f[16 * i:16 * i + 16]
        v0 = int(w[0])
        if int(w[15]) > v0 + 1: return None
        t = int(np.argmax(w > v0)) if w[15] > v0 else 0
        out.append(v0 << 4 | t)
    return out

def solve_sqd(p):
    """(table 11, table 12) of unit Q for the squared-difference step, or None."""
    if p["l1"] != 7 or p["m1"] != 1 << 30 or p["r1"] != 0 or p["zo"] != -128: return None
    sb = requant((INT8 + p["ob"]) << 7, p["m2"], -p["r2"], 0, -NONE, NONE)
    off = 64 * p["oa"] - sb
    if off.min() < -32768 or off.max() > 32767: return None
    d = np.arange((1 << 14) + 1, dtype=np.int64)
    f = requant(d * d, p["mo"], -p["ro"], 0, 0, 255)
    assert (np.diff(f) >= 0).all()
    dmax = max(int((64 * (127 + p["oa"]) - sb).max()), int((sb - 64 * (-128 + p["oa"])).max()))
    if dmax >= 1 << 14 and f[1 << 14] != 255: return None
    t = sqd_entries(f[:1 << 14])
    return ([int(v) for v in off], t) if t else None

class Cst:
    """Constants of one LayerNorm with its residual ADD: the hardware tables
    (t10: {index: value}, t11: 256 offsets, t12: 1024 entries) and the steps
    they stand for, on numpy arrays."""

def table10(m, a, l):
    # m: (m, C, sel, oa, ob) of the M sets; a: (ma, mb, C) of SUB, ADD; l: (mb, C)
    bad = int(os.environ.get("GEN_BAD_C", "0"))     # mutation: every C off by bad units
    t = {}
    for k, (mk, c, sel, oa, ob) in enumerate(m):
        c += bad << (sel + 19)
        t[k] = mk
        t[3 + 2 * k], t[4 + 2 * k] = c & 0xFFFFFFFF, (c >> 32) & 0xFFFF
        t[9 + k] = ((c - (1 << 24)) >> 24) & 0xFFFF
        t[12 + k] = (ob & 0x3FF) << 16 | (oa & 0x3FF)
    t[15] = sum(x[2] << (4 * k) for k, x in enumerate(m))
    for k, (ma, mb, c) in enumerate(a):
        c += bad << 16
        t[16 + 4 * k], t[17 + 4 * k] = ma & 0x1FFFFFF, mb & 0x1FFFFFF
        t[18 + 4 * k], t[19 + 4 * k] = c & 0xFFFFFFFF, (c >> 32) & 0xFF
    mb, c = l
    c += bad << 16
    t[24], t[25], t[26] = mb & 0x1FFFFFF, c & 0xFFFFFFFF, (c >> 32) & 0xFF
    return t

def proven_cst(P):
    """Constants of seven steps as software derives them, or None."""
    q = solve_sqd(P[0])
    m = [solve_mul(P[k]) for k in (2, 4, 1)] if q else [None]
    if not all(m): return None
    a = [solve_lin(P[3]), solve_lin(P[5])]
    l = solve_lin(P[6], unit_a=True)
    if not (all(a) and l): return None
    c = Cst()
    c.t10 = table10([(*mk, P[k]["oa"], P[k]["ob"]) for mk, k in zip(m, (2, 4, 1))], a, l[1:])
    c.t11, c.t12 = q
    c.res = lambda a, b: ref_op(P[6], a, b)
    c.sqd = lambda x, mean: ref_op(P[0], x, mean)
    c.gain = lambda iv, g: ref_op(P[1], iv, g)
    c.offset = lambda beta, mean, g: ref_op(P[3], beta, ref_op(P[2], mean, g))
    c.out = lambda x, g, off: ref_op(P[5], ref_op(P[4], x, g), off)
    return c

real_cache = {}

def real_cst(k):
    if k not in real_cache:
        real_cache[k] = proven_cst([dict(zip(SLOT_KEYS, v)) for v in REAL_LN[k]])
        assert real_cache[k], f"LayerNorm {k} not proven"
    return real_cache[k]

def rand_cst():
    """Constants of random steps of the model's shapes (any zero points) that can be proven."""
    z = lambda: int(rng.integers(-127, 129))
    zo = lambda: int(rng.integers(-128, 128))
    om = lambda: int(rng.integers(1 << 30, (1 << 31) - 1))
    base = dict(l1=0, m1=0, r1=0, m2=0, r2=0, lo=0, mn=-128, mx=127)
    mul = lambda ro: dict(base, oa=z(), ob=z(), mo=om(), ro=ro, zo=zo(), mode=0)
    add = lambda mode: dict(base, oa=z(), ob=z(), l1=20, m1=om(), r1=int(rng.integers(0, 3)), m2=om(),
                            r2=int(rng.integers(0, 3)), mo=om(), ro=int(rng.integers(18, 20)), zo=zo(), mode=mode)
    while True:
        res = add(1)
        res["r1"] = 0
        res["m1"] = 1 << 30
        res["mo"] = 1 << 30
        res["ro"] = 18
        res["r2"] = 0
        P = [dict(base, oa=z(), ob=z(), l1=7, m1=1 << 30, m2=om(), r2=int(rng.integers(0, 8)), mo=om(),
                  ro=int(rng.integers(18, 21)), zo=-128, mode=3),
             mul(int(rng.integers(6, 9))), mul(int(rng.integers(6, 9))), add(2),
             mul(int(rng.integers(3, 19))), add(1), res]
        c = proven_cst(P)
        if c: return c

# Q's cases over all raw jobs: |d| >= 2^14, t = 0, |d|[3:0] below / at / above t
q_cases = np.zeros(5, dtype=np.int64)

def raw_cst():
    """Arbitrary hardware constants; the expected rows follow the hardware's formulas."""
    u = lambda lo, hi, n=None: rng.integers(lo, hi, size=n)
    m = []
    for k in range(3):
        sel = int(u(0, 5))
        c = int(u(-(1 << (31 + sel)), 1 << (31 + sel)))
        m.append((int(u(1 << 22, 1 << 24)), c, sel, int(u(-127, 129)), int(u(-127, 129))))
    lin = lambda: (int(u(-(1 << 24), 1 << 24)), int(u(-(1 << 24), 1 << 24)), int(u(-(1 << 31), 1 << 31)))
    a = [lin(), lin()]
    l = lin()[1:]
    c = Cst()
    c.t10 = table10(m, a, l)
    c.t11 = [int(v) for v in u(-32768, 32768, 256)]
    v0 = u(0, 255, 1024)
    t = u(0, 16, 1024)
    top = rng.random(1024) < 0.05
    v0[top], t[top] = 255, 0
    c.t12 = [int(v) for v in (v0 << 4 | t)]
    off = np.array(c.t11, dtype=np.int64)
    ent = np.array(c.t12, dtype=np.int64)

    def m_mul(k, x, y):
        mk, cc, sel, oa, ob = m[k]
        p = (np.asarray(x) + oa) * (np.asarray(y) + ob)
        pos = cc & ((1 << 48) - 1)
        neg = (pos & ~(0xFFFF << 24)) | ((((cc - (1 << 24)) >> 24) & 0xFFFF) << 24)
        sgn = lambda v: v - (1 << 48) if v >> 47 else v
        return sat8((p * mk + np.where(p < 0, sgn(neg), sgn(pos))) >> (27 + sel))

    def lin_op(k, x, y):
        ma, mb, cc = a[k]
        return sat8((np.asarray(x) * ma + np.asarray(y) * mb + cc) >> 23)

    def sqd(x, mean):
        d = 64 * np.asarray(x) + off[int(mean) + 128]
        mag = np.abs(d)
        e = ent[np.minimum(mag >> 4, 1023)]
        t_, low = e & 15, mag & 15
        over = mag >= 1 << 14
        for i, hit in enumerate((over, ~over & (t_ == 0), ~over & (t_ != 0) & (low < t_),
                                 ~over & (t_ != 0) & (low == t_), ~over & (low > t_) & (t_ != 0))):
            q_cases[i] += int(np.sum(hit))
        return np.where(over, 255, (e >> 4) + ((t_ != 0) & (low >= t_))) - 128

    c.res = lambda x, y: sat8((np.asarray(x) * (1 << 23) + np.asarray(y) * l[0] + l[1]) >> 23)
    c.sqd = sqd
    c.gain = lambda iv, g: m_mul(2, iv, g)
    c.offset = lambda beta, mean, g: lin_op(0, beta, m_mul(0, mean, g))
    c.out = lambda x, g, off_: lin_op(1, m_mul(1, x, g), off_)
    return c

def get_cst(which_):
    return rand_cst() if which_ == "rand" else raw_cst() if which_ == "raw" else real_cst(which_)

tables = {}     # what the tables hold: (table, index) -> value

def table_wr(sel, i, v):
    if tables.get((sel, i)) != v:
        tables[sel, i] = v
        cmd(0x60, v, (1 << 31) | (sel << 16) | i)

def cst_tables(c):
    for i, v in c.t10.items():
        table_wr(10, i, v)
    for i in range(128):
        table_wr(11, i, (c.t11[2 * i] & 0xFFFF) | (c.t11[2 * i + 1] & 0xFFFF) << 16)
    for i in range(512):
        table_wr(12, i, c.t12[2 * i] | c.t12[2 * i + 1] << 16)

def res_tables(mb, c):
    table_wr(10, 24, mb & 0x1FFFFFF)
    table_wr(10, 25, c & 0xFFFFFFFF)
    table_wr(10, 26, (c >> 32) & 0xFF)

def perm_rows(reps, nx=512):
    # row r: a permutation of base row reps[r] (same mean and variance, so the
    # same (inv, mean) offset-cache key), the first use of a base unpermuted
    nb = max(reps) + 1
    base = np.zeros((nb, nx), dtype=np.int64)
    for b in range(nb):              # spread means and variances over the bases
        c = int(rng.integers(-100, 100)); w = int(rng.integers(4, 128))
        base[b] = np.clip(rng.integers(c - w, c + w + 1, size=nx), -128, 127)
    out, seen = [], set()
    for b in reps:
        out.append(base[b] if b not in seen else base[b][rng.permutation(nx)])
        seen.add(b)
    return np.array(out, dtype=np.int64)

# offset cache: repeats near and far (16 entries, replaced in order), runs of one base
CACHE_REPS = [0, 1, 2, 0, 3, 1, 4, 5, 2, 6, 0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 1, 18, 19,
              0, 3, 3, 5, 19, 18, 4, 4, 4, 2, 2, 6, 7, 8, 8]

def sat_rows(n, nx):
    # all -128, all 127, alternating both ways, then random extremes
    alt = np.where(np.arange(nx) & 1, 127, -128)
    kinds = [np.full(nx, -128), np.full(nx, 127), alt, -1 - alt,
             np.where(rng.random(nx) < 0.5, 127, -128), np.full(nx, 0)]
    return np.array([kinds[r % len(kinds)] for r in range(n)], dtype=np.int64)

def ffx_over(name, X):
    """The ffx pair over rows a row job left in the small X buffer."""
    T, K = X.shape
    zp, xoff = -128, 5
    alive = rng.random(2048) < 0.2
    src = rng.integers(0, K, size=2048)
    W1 = np.zeros((2048, K), dtype=np.int64)
    W1[np.arange(2048), src] = alive
    Y = np.where(alive[None, :], np.clip(X[:, src] + xoff + zp, -128, 127), zp)
    w1 = put(W1)
    cmd(0x00, 0x13, 15)
    gemm(T, K, 2048, 0, K, w1, K, False, None, alloc(T * 2048), 2048, xoff, 0, 1 << 30, 1, zp, -128, 127, xload=False, wait=False)
    n = max(1, int((Y != zp).any(axis=0).sum()))
    ffx_ffn2(name, Y, zp, rng.integers(-128, 128, size=(2048, 32)), rng.integers(-20000, 20000, size=32),
             -3, *quantize_multiplier(0.004 / math.sqrt(n)), -5)

def add_test(name, rows, words, astr=None, bstr=None, ostr=None, cst="raw", skew=0, gather=0, fwd_n=0,
             small=False, A=None, B=None):
    # ADD job: out[r] = L(A[r], B[r]) (astr 0: one A row; gather: A rows picked
    # through the offset table), constants of LayerNorm cst or raw (mb, C)
    nb = 4 * words
    astr = nb if astr is None else astr
    bstr = nb if bstr is None else bstr
    ostr = nb if ostr is None else ostr
    if isinstance(cst, tuple):
        mb, c = cst
    elif cst == "raw":
        mb, c = int(rng.integers(-(1 << 24), 1 << 24)), int(rng.integers(-(1 << 30), 1 << 30))
    if cst == "raw" or isinstance(cst, tuple):
        res_tables(mb, c)
        res = lambda a, b: sat8((a * (1 << 23) + b * mb + c) >> 23)
    else:
        k = get_cst(cst)
        cst_tables(k)
        res = k.res
    na = gather if gather else 1 if astr == 0 else rows
    if A is None:
        A = rng.integers(-128, 128, size=(na, max(astr, nb)), dtype=np.int64)
        B = rng.integers(-128, 128, size=(rows, max(bstr, nb)), dtype=np.int64)
    aa = alloc(A.size); mem[aa:aa + A.size] = A.astype(np.int8).view(np.uint8).ravel()
    ba = alloc(B.size); mem[ba:ba + B.size] = B.astype(np.int8).view(np.uint8).ravel()
    ids = [int(v) for v in rng.integers(0, gather, size=rows)] if gather else None
    if gather:
        for r, ix in enumerate(ids): table_wr(9, r, ix * A.shape[1])
    arow = lambda r: ids[r] if gather else 0 if astr == 0 else r
    exp = np.array([res(A[arow(r), :nb], B[r, :nb]) for r in range(rows)], dtype=np.int64)
    oa = alloc(rows * ostr + 16, skew=skew)
    row_cfg(oa, 0xFFFF if gather else astr, bstr, ostr, rows, words, fwd=fwd_n > 0 or small, small=small)
    cmd(0x18, BASE + aa, BASE + ba)
    if fwd_n:
        fwd_gemm(name + "_fwd_gemm", exp, fwd_n)
    checks.append((oa, exp, ostr, name))
    if small:
        ffx_over(name + "_ffx", exp)
    cmd(0x40, 0, 0)

def ln_test(name, rows, cst="rand", ostr_extra=0, fuse=False, astr=None, gather=0, fwd_n=0, reps=None, W=128,
            sat=False, small=False, sharp=True, twice=False):
    # gather: A rows picked from a table of `gather` rows through the offset table (a_stride 0xFFFF)
    # fuse: ADD+LN job, LN of L(A[r], B[r]) (A rows astr apart, 0 = broadcast)
    # cst: a LayerNorm of REAL_LN, "rand" (random proven) or "raw" (arbitrary)
    # sharp: variance thresholds at each row's sum2 and sum2 + 1, so an error of
    # one in sum2 shows; else few inverse values, so rows share gains
    # twice: queue the job a second time (other output rows) behind the first
    nb = 4 * W
    astr = nb if astr is None else astr
    k = get_cst(cst)
    def mk_mean():
        sc = float(10 ** rng.uniform(-0.5, 0.5)); zi = int(rng.integers(-20, 20)); zo = int(rng.integers(-20, 20))
        def f(sm):
            avg = sm / nb
            v = avg * sc - zi * sc
            r = math.floor(v + 0.5) if v >= 0 else -math.floor(-v + 0.5)
            return min(max(r + zo, -128), 127)
        return f
    meanf, varf = mk_mean(), mk_mean()
    def thresholds(f):
        t = []
        for idx in range(256):
            v = idx - 128
            lo_, hi_ = -65536, 65024
            if f(hi_) < v:
                t.append(131071); continue
            while lo_ < hi_:
                mid = (lo_ + hi_) // 2
                if f(mid) >= v: hi_ = mid
                else: lo_ = mid + 1
            t.append(lo_)
        return t
    if fuse:
        A = rng.integers(-128, 128, size=(gather if gather else 1 if astr == 0 else rows, nb), dtype=np.int64)
        ids = [int(v) for v in rng.integers(0, gather, size=rows)] if gather else None
        B = rng.integers(-128, 128, size=(rows, nb), dtype=np.int64)
        if sat:
            A, B = sat_rows(len(A), nb), sat_rows(rows, nb)
        elif reps:                   # constant broadcast A: ADD(A, B) keeps B's permutations
            assert astr == 0 and not gather and len(reps) == rows
            A[:] = 0
            B = perm_rows(reps, nb)
        elif rows >= 4:              # repeated rows: the row unit reuses gain and offset
            B[2] = B[1]
            B[3] = np.clip(B[1] + 2, -128, 127)
        aa = alloc(A.size); mem[aa:aa + A.size] = A.astype(np.int8).view(np.uint8).ravel()
        ba = alloc(B.size); mem[ba:ba + B.size] = B.astype(np.int8).view(np.uint8).ravel()
        arow = lambda r: ids[r] if gather else 0 if astr == 0 else r
        X = np.array([k.res(A[arow(r)], B[r]) for r in range(rows)], dtype=np.int64)
        if gather:
            for r, ix in enumerate(ids): table_wr(9, r, ix * nb)
    else:
        X = rng.integers(-128, 128, size=(rows, nb), dtype=np.int64)
        X[0, :] = 7                      # constant row: variance at the low end
        if sat:
            X = sat_rows(rows, nb)
        elif reps:
            assert len(reps) == rows
            X = perm_rows(reps, nb)
        elif rows >= 4:                  # repeated rows: the row unit reuses gain and offset
            X[2] = X[1]
            X[3] = np.clip(X[1] + 3, -128, 127)
        xa = alloc(X.size); mem[xa:xa + X.size] = X.astype(np.int8).view(np.uint8).ravel()
    mthr, vthr = thresholds(meanf), thresholds(varf)
    means = [meanf(int(X[r].sum())) for r in range(rows)]
    sums = [int(np.sum(k.sqd(X[r], means[r]))) for r in range(rows)]
    if sharp:
        edges = sorted({e for sm in set(sums) for e in (sm, sm + 1)})[:255]
        vthr = [-131072] + edges + [131071] * (255 - len(edges))
        varf = lambda sm: max(i for i in range(256) if vthr[i] <= sm) - 128
        inv = [int(x) for x in rng.integers(-128, 128, size=256)]
    else:   # few values: rows of different means often share the gain
        inv = [int(x) for x in rng.choice(rng.integers(-128, 128, size=3), size=256)]
    gamma = rng.integers(-128, 128, size=nb); beta = rng.integers(-128, 128, size=nb)
    for i in range(256):
        table_wr(0, i, mthr[i] & 0x3FFFF)
        table_wr(1, i, vthr[i] & 0x3FFFF)
        table_wr(2, i, 0x100 | (inv[i] & 0xFF))
    def words_of(v):
        b = np.array(v, dtype=np.int64).astype(np.int8).view(np.uint8)
        return [int(b[4*i]) | int(b[4*i+1]) << 8 | int(b[4*i+2]) << 16 | int(b[4*i+3]) << 24 for i in range(len(b) // 4)]
    for i, w in enumerate(words_of(gamma)): table_wr(4, i, w)
    for i, w in enumerate(words_of(beta)): table_wr(5, i, w)
    cst_tables(k)
    ostr = nb + ostr_extra
    exp = np.zeros((rows, nb), dtype=np.int64)
    for r in range(rows):
        var = varf(sums[r])
        if os.environ.get("GEN_DEBUG"): print(name, r, "mean", means[r], "var", var, "x", X[r].min(), X[r].max())
        g = k.gain(inv[var + 128], gamma)
        exp[r] = k.out(X[r], g, k.offset(beta, means[r], g))
    outs = []
    for n in range(2 if twice else 1):
        oa = alloc(rows * ostr)
        if fuse:
            row_cfg(oa, 0xFFFF if gather else astr, nb, ostr, rows, W, fwd=fwd_n > 0 or small, small=small)
            cmd(0x1B, BASE + aa, BASE + ba)
        else:
            row_cfg(oa, nb, 0, ostr, rows, W, fwd=fwd_n > 0 or small, small=small)
            cmd(0x19, BASE + xa, 0)
        outs.append(oa)
    if fwd_n:
        fwd_gemm(name + "_fwd_gemm", exp, fwd_n)
    for n, oa in enumerate(outs):
        checks.append((oa, exp, ostr, name + "'" * n))
    if small:
        ffx_over(name + "_ffx", exp)
    cmd(0x40, 0, 0)

def sat_shl(x, e):
    th = (1 << (31 - e)) - 1
    if x > th: return (1 << 31) - 1
    if x < -th: return -(1 << 31)
    return x << e

def get_reciprocal(x):
    """tflite::GetReciprocal(x, 12, &nbu) (checked against gemmlowp)."""
    clz = 32 - x.bit_length()
    nbu = 12 - clz
    ssmo = wrap32((x << clz) - (1 << 31))
    sm = ssmo + 0x7FFFFFFF
    hd = (sm + 1) // 2 if sm >= 0 else -((-sm + 1) // 2)
    xx = wrap32(1515870810 + srdhm(hd, -1010580540))
    for _ in range(3):
        hdx = srdhm(hd, xx)
        om = wrap32((1 << 29) - hdx)
        xx = wrap32(xx + sat_shl(srdhm(xx, om), 2))
    return sat_shl(xx, 1), nbu

def smx_test(name, rows, n, istr, ostr, iskew=0, oskew=0, mono=False, classes=3):
    # mono: non-decreasing pre rows, max taken from the load-time class maxima
    pre = [[int(v) for v in rng.integers(-128, 128, size=256)] for _ in range(classes)]
    if mono:
        pre = [sorted(p) for p in pre]
    pre[2] = [-100] * 256                      # constant class (padding-like)
    cls = [int(c) for c in rng.integers(0, classes, size=n)]
    decay = float(rng.uniform(0.02, 0.2))
    exp0 = [min(int(round(math.exp(-k * decay) * (1 << 31))), (1 << 31) - 1) for k in range(256)]
    cut = int(rng.integers(60, 256))
    exp0 = [e if k <= cut else 0 for k, e in enumerate(exp0)]
    accum = [e >> 12 for e in exp0]
    for i, c in enumerate(cls): cmd(0x60, c, (1 << 31) | (3 << 16) | i)
    for c in range(classes):
        for v in range(256): cmd(0x60, pre[c][v] & 0xFF, (1 << 31) | (6 << 16) | (c * 256 + v))
    for k in range(256):
        cmd(0x60, exp0[k], (1 << 31) | (7 << 16) | k)
        cmd(0x60, accum[k], (1 << 31) | (8 << 16) | k)
    X = rng.integers(-128, 128, size=(rows, istr), dtype=np.int64)
    xa = alloc(X.size + 4, skew=iskew); mem[xa:xa + X.size] = X.astype(np.int8).view(np.uint8).ravel()
    oa = alloc(rows * ostr + 16, skew=oskew)
    exp = np.zeros((rows, n), dtype=np.int64)
    for r in range(rows):
        v = [pre[cls[i]][int(X[r, i]) + 128] for i in range(n)]
        mx = max(v)
        sm = sum(accum[mx - x] for x in v)
        scale, nbu = get_reciprocal(sm)
        for i in range(n):
            o = rdbp(srdhm(scale, exp0[mx - v[i]]), nbu + 23) - 128
            exp[r, i] = min(max(o, -128), 127)
    row_cfg(oa, istr, 0, ostr, rows, n, 1 if mono else 0)
    cmd(0x1A, BASE + xa, 0)
    cmd(0x40, 0, 0)
    checks.append((oa, exp, ostr, name))

def copy_test(name, rows, piece, srcskew=3):
    """npu_copy_rows: identity GEMM, W = 64x64 identity with rows 64 bytes apart."""
    ident = np.eye(64, dtype=np.int64)
    wa = alloc(64 * 64, align=32); mem[wa:wa + 4096] = ident.astype(np.int8).view(np.uint8).ravel()
    X = rng.integers(-128, 128, size=(rows, 512), dtype=np.int64)
    xa = alloc(X.size + 64, align=32, skew=srcskew); mem[xa:xa + X.size] = X.astype(np.int8).view(np.uint8).ravel()
    oa = alloc(rows * 64, align=32)
    for p0 in range(0, 64, piece):
        gemm(rows, piece, piece, xa + p0, 512, wa, 64, False, None, oa + p0, 64, 0, 0, 1 << 30, 1, 0, -128, 127)
    checks.append((oa, X[:, :64].copy(), 64, name))

if which in ("all", "copy", "netlist"):
    copy_test("copy16", 125, 16)
    copy_test("copy32", 125, 32)

if which in ("all", "smx", "netlist"):
    smx_test("smx_125", 9, 125, 125, 125, iskew=1, oskew=3)
    smx_test("smx_short", 4, 37, 40, 44, iskew=2)
    smx_test("smx_mono", 9, 125, 125, 125, iskew=3, oskew=1, mono=True, classes=4)
    smx_test("smx_mono_short", 5, 37, 40, 44, iskew=1, mono=True)
if which in ("all", "smx"):
    # two columns per cycle: lengths 1 to 3 end on a half-filled step
    smx_test("smx_len1", 3, 1, 4, 4, iskew=3)
    smx_test("smx_len2_mono", 3, 2, 4, 4, iskew=1, mono=True)
    smx_test("smx_len3_mono", 4, 3, 5, 7, iskew=2, oskew=1, mono=True)

def ffx_x1(T, K1, zp, p_dead, last_only):
    # FFN1 input: per group of 16 rows each column is all zp (probability
    # p_dead) or mostly random. With more than one group, group 1 is all zp;
    # with last_only, group 1 is nonzero in column K1 - 1 only, group 2 in
    # column 0 only, and group 3 is all zp.
    X = rng.integers(-128, 128, size=(T, K1), dtype=np.int64)
    for g0 in range(0, T, 16):
        rows = X[g0:g0 + 16]
        rows[:, rng.random(K1) < p_dead] = zp
        if p_dead:
            # whole columns of the group at byte 0: nonzero unless zp is 0
            rows[:, rng.random(K1) < 0.15] = 0
            rows[rng.random(rows.shape) < 0.2] = zp
    if last_only:
        if T > 16:
            X[16:32] = zp
            X[16:32, K1 - 1] = 1 if zp != 1 else 2
        if T > 32:
            X[32:48] = zp
            X[32 + rng.integers(min(16, T - 32)), 0] = 1 if zp != 1 else 2
        if T > 48:
            X[48:64] = zp
    elif T > 16 and p_dead:
        X[16:32] = zp
    return X

def ffx_ffn1(T, K1, zp, alive, p_dead, sat=False, last_only=False, one_src=False):
    """Row job forwarding ln1 into the small buffer, then FFN1 as ffx RUNs.
    Column n of FFN1's output Y copies a column of ln1 (saturating for some n
    with sat), or is zp everywhere unless alive[n]. Returns Y (not in DDR)."""
    N1 = 2048
    X1 = ffx_x1(T, K1, zp, p_dead, last_only)
    if one_src:
        X1[:, 0] = rng.integers(-128, 128, size=T)
    src = rng.integers(0, K1 - 1, size=N1)     # K1 - 1 only feeds columns 2044..2047
    if last_only:
        src[src == 0] = 1
        src[2044:] = K1 - 1
        src[:4] = 0
    if one_src:
        src[:] = 0
    gain = np.ones(N1, dtype=np.int64)
    B1 = np.zeros(N1, dtype=np.int64)
    if sat:
        gain[rng.random(N1) < 0.15] = 3
        B1[rng.random(N1) < 0.03] = 1_000_000      # constant 127
        B1[rng.random(N1) < 0.03] = -1_000_000     # constant -128
    gain[~alive] = 0
    B1[~alive] = 0
    W1 = np.zeros((N1, K1), dtype=np.int64)
    W1[np.arange(N1), src] = gain
    Y = np.clip((X1[:, src] + (-zp)) * gain + B1 + zp, -128, 127)
    res_tables(1 << 23, 0)                     # a + b
    aa = put(X1)
    zero = put(np.zeros((T, K1), dtype=np.int64))
    la = alloc(T * K1)
    row_cfg(la, K1, K1, K1, T, K1 // 4, fwd=True, small=True)
    cmd(0x18, BASE + aa, BASE + zero)
    w1 = put(W1)
    cmd(0x00, 0x13, 15)                      # record, clear, ffx
    gemm(T, K1, N1, 0, K1, w1, K1, False, put32(B1), ffn1_at, N1, -zp, 0, 1 << 30, 1, zp, -128, 127, xload=False, wait=False)
    checks.append((la, X1, K1, f"ffx_ln1_{len(checks)}"))
    return Y

def ffx_ffn2(name, Y, zp, W2, B2, woff, mult, shift, zp2):
    """FFN2 over the ffx result: K = 2048, rows of W kept at their own k."""
    T, N2 = Y.shape[0], W2.shape[1]
    wb = put(blocked(W2), align=16)
    pad = np.zeros(padded(N2), dtype=np.int64)
    pad[:N2] = B2
    oa = alloc(T * N2 + 8)
    Z = requant((Y - zp) @ (W2 + woff) + B2, mult, shift, zp2)
    cmd(0x00, 0x2C | (2048 << 16), 15)       # apply, group skip, full
    gemm(T, 2048, N2, 0, 2048, wb, COLS, True, put32(pad), oa, N2, -zp, woff, mult, shift, zp2, -128, 127,
         xload=False, blk=2048 * COLS)
    cmd(0x00, 0, 15)
    cmd(0x40, 0, 0)
    checks.append((oa, Z, N2, f"{name}(kept={int((Y != zp).any(axis=0).sum())})"))

def ffx_chain(name, T, K1=32, zp=-128, kept=0.3, p_dead=0.5, N2=32, sat=False, last_only=False, xray=False):
    alive = rng.random(2048) < kept
    one_src = False
    if isinstance(kept, (list, tuple)):      # exactly these columns
        alive = np.zeros(2048, dtype=bool)
        alive[list(kept)] = True
        one_src = True
    if last_only:
        alive[2044:] = [True, False, True, True]
        alive[:4] = [False, True, False, False]
    Y = ffx_ffn1(T, K1, zp, alive, p_dead, sat=sat, last_only=last_only, one_src=one_src)
    if xray:
        # each output column reads one column of Y back unchanged
        pick = rng.choice(2048, size=N2, replace=False)
        pick[:12] = [0, 1, 2, 3, 4, 7, 8, 2040, 2044, 2045, 2046, 2047]
        pick = np.array(pick)
        W2 = np.zeros((2048, N2), dtype=np.int64)
        W2[pick, np.arange(N2)] = 1
        ffx_ffn2(name, Y, zp, W2, np.zeros(N2, dtype=np.int64), 0, 1 << 30, 1, zp)
    else:
        n = max(1, int((Y != zp).any(axis=0).sum()))
        ffx_ffn2(name, Y, zp, rng.integers(-128, 128, size=(2048, N2)), rng.integers(-20000, 20000, size=N2),
                 -3, *quantize_multiplier(0.004 / math.sqrt(n)), -5)

def ffx_then_load(T):
    # a LOAD_X right behind ffx RUNs (no CFG write between) waits for their drain
    ffx_ffn1(T, 32, -128, rng.random(2048) < 0.3, 0.5)
    D = rng.integers(-128, 128, size=(T, 32), dtype=np.int64)
    cmd(0x10, BASE + put(D), (T << 16) | 32)
    cmd(0x00, 0, 15)
    W = rng.integers(-128, 128, size=(48, 32), dtype=np.int64)
    wa = put(W)
    oa = alloc(T * 16 + 8)
    mult, shift = quantize_multiplier(0.001)
    gemm(T, 32, 16, 0, 32, wa, 32, False, None, oa, 16, 2, 1, mult, shift, 0, -128, 127, xload=False)
    checks.append((oa, requant((D + 2) @ (W[:16] + 1).T, mult, shift, 0), 16, "ffx_then_load"))

if which.startswith("ffx") or which == "netlist":
    ffn1_at = alloc(128 * 2048)              # FFN1's output address: never written
if which == "ffx":
    ffx_chain("ffx_k512", 125, K1=512, kept=0.3, sat=True)
    ffx_chain("ffx_all", 125, zp=7, kept=1.0, p_dead=0.0, sat=True, N2=16)
    ffx_chain("ffx_sparse", 125, kept=0.03, p_dead=0.7)
    ffx_chain("ffx_none", 125, kept=0.0)
    ffx_chain("ffx_one_first", 125, kept=[0], N2=16)
    ffx_chain("ffx_one_last", 37, zp=-1, kept=[2047], N2=16)
    ffx_chain("ffx_one_mid", 16, kept=[1234], N2=16)
    ffx_chain("ffx_37", 37, zp=-20, kept=0.5, sat=True)
    ffx_chain("ffx_16", 16, kept=0.15)
    ffx_chain("ffx_1", 1, zp=3, kept=0.6)
if which == "ffx2":
    ffx_chain("ffx_xray", 125, zp=7, kept=0.4, N2=128, sat=True, xray=True)
    ffx_chain("ffx_lastword", 125, kept=0.05, p_dead=0.3, last_only=True, N2=64, xray=True)
    ffx_chain("ffx_lastword_w", 125, zp=5, kept=0.02, p_dead=0.3, last_only=True)
    ffx_chain("ffx_1_xray", 1, kept=0.2, N2=64, xray=True)
    ffx_then_load(37)
    # the old modes right after: LOAD_X with its own bitmap, k-mask gather, forwarding
    gs_test("after_gs", 125, 301, 40, 7)
    gs_skip_test("after_gs_skip", 37, 128, 32)
    test("after_fc", 125, 128, 32, xoff=56)
    ln_test("after_fwd", 5, fwd_n=16)
if which in ("ffx_net", "netlist"):
    ffx_chain("ffx_37", 37, zp=-20, kept=0.5, sat=True)
    ffx_chain("ffx_xray", 16, zp=7, kept=0.4, N2=48, xray=True)
    ffx_chain("ffx_1", 1, zp=3, kept=0.05)
    gs_test("after_gs", 20, 61, 16, 7)

if which in ("all", "row", "ew", "netlist"):
    add_test("add", 5, 128, 512, 516, 512)
    add_test("add_short", 3, 20, 96, 80, 84, skew=4)
    add_test("add_identity", 3, 2, cst=(1 << 23, 0))
    add_test("add_bcast", 4, 33, astr=0)
    add_test("add_gather", 9, 7, gather=5)
    add_test("add_t1_w1", 1, 1)
    add_test("add_fwd", 37, 128, cst=3, fwd_n=16)
    add_test("add_small", 19, 64, small=True)
if which in ("all", "ew"):
    # every pair of operand values
    a_all = np.repeat(INT8, 256).reshape(128, 512)
    b_all = np.tile(INT8, 256).reshape(128, 512)
    add_test("add_all_pairs", 128, 128, cst=int(rng.integers(len(REAL_LN))), A=a_all, B=b_all)
    add_test("add_all_pairs_raw", 128, 128, cst="raw", A=a_all, B=b_all)
if which in ("all", "row", "netlist"):
    ln_test("ln", 6, ostr_extra=32)
    ln_test("addln", 5, fuse=True)
    ln_test("addln_bcast", 4, ostr_extra=64, fuse=True, astr=0, cst=2)
    ln_test("addln_gather", 7, fuse=True, gather=11, cst=5)
if which in ("all", "row", "netlist", "fwd"):
    ln_test("ln_fwd", 5, fwd_n=16, cst=3)
    ln_test("addln_fwd", 37, fuse=True, fwd_n=40, cst=4)
if which in ("all", "row", "lncache", "netlist"):
    ln_test("ln_cache", len(CACHE_REPS), reps=CACHE_REPS, cst="raw", sharp=False)
    ln_test("addln_cache", len(CACHE_REPS), fuse=True, astr=0, reps=CACHE_REPS, fwd_n=24, cst=8, sharp=False)

if which == "lnf_tiny":
    ln_test("f_tiny", 3, fuse=True, cst=0, W=4)

if which in ("all", "row", "lnf", "lnf_net"):
    ln_test("f_before", 4, fuse=True, cst="raw")          # other constants, then the model's
    ln_test("f_ln", 8, ostr_extra=32, cst=0)
    ln_test("f_addln", 9, fuse=True, cst=1)
    ln_test("f_bcast", 4, ostr_extra=64, fuse=True, astr=0, cst=7)
    ln_test("f_gather", 7, fuse=True, gather=11, cst=10)
    ln_test("f_t1", 1, fuse=True, cst=12)
    ln_test("f_t2", 2, fuse=True, cst=16, fwd_n=16)
    ln_test("f_rand", 6)
    ln_test("f_rand_addln", 6, fuse=True, twice=True)     # the second job queued behind the first
    for w in (1, 2, 3, 5, 16, 127):                       # odd and one word: Q's second word idle
        ln_test(f"f_w{w}", 6, fuse=w & 1 == 0, cst=(0, 1, 7, 10, 12, 16)[w % 6], W=w)
    ln_test("f_w2_cache", len(CACHE_REPS), W=2, reps=CACHE_REPS, sharp=False)
    ln_test("f_sat", 6, cst=0, sat=True)
    ln_test("f_sat_rand", 6, sat=True)
    ln_test("f_sat_addln", 6, fuse=True, cst=12, sat=True)
    add_test("f_add", 3, 20, 96, 80, 84, skew=4)
    smx_test("f_smx", 4, 37, 40, 44, iskew=2)
    ln_test("f_after", 5, fuse=True, cst=9)               # after an ADD job and a softmax
    ln_test("f_raw", 12, cst="raw", twice=True)
    ln_test("f_raw_sat", 6, fuse=True, cst="raw", sat=True)
    ln_test("f_raw_w1", 7, fuse=True, cst="raw", W=1)
    ln_test("f_raw_w127", 5, cst="raw", W=127)

if which in ("all", "row", "lnf", "lnfc"):
    ln_test("f_ln_cache", len(CACHE_REPS), reps=CACHE_REPS, cst=1)
    ln_test("f_addln_cache", len(CACHE_REPS), fuse=True, astr=0, reps=CACHE_REPS, fwd_n=24, cst=16, sharp=False)
    ln_test("f_rand_cache", len(CACHE_REPS), fuse=True, astr=0, reps=CACHE_REPS, sharp=False)
    ln_test("f_raw_cache", len(CACHE_REPS), reps=CACHE_REPS, cst="raw")
    ln_test("f_t125", 125, fuse=True, cst=10, fwd_n=24, sharp=False)

if which in ("lnf", "lnfx"):
    ln_test("f_small", 37, fuse=True, cst=7, small=True, sharp=False)
    ln_test("f_small_ln", 19, cst=12, small=True)
    ln_test("f_after_small", 3, fuse=True, cst=0, fwd_n=16)
    for k in range(len(REAL_LN)):                         # every LayerNorm of the model
        ln_test(f"f_model{k}", 3, fuse=True, cst=k)
    # every case of Q's table: several means per job (the low bits of |d|)
    for n in range(3):
        ln_test(f"f_qtab{n}", 16, cst="raw", W=(128, 37, 2)[n])
    assert (q_cases > 0).all(), f"Q cases not covered: {q_cases}"

if which == "lnf_perf":
    # one 125-row ADD+LN job with the row mix of the model: 28% of the rows
    # compute a gain, 53% compute an offset. LNF_PERF_FAST=0 runs the plain passes.
    nb, rows = 512, 125
    P = [dict(zip(SLOT_KEYS, v)) for v in REAL_LN[1]]
    k_ = real_cst(1)
    # Rows of one width class differ in k elements raised by one: a different
    # sum (so a different mean), nearly the same sum2 (so the same variance).
    widths = [8, 14, 20, 28, 40, 56]
    patterns = []
    for w in widths:
        half = rng.integers(0, w + 1, size=nb // 2)
        patterns.append(np.concatenate([half, -half]) - P[0]["oa"])
    meanf = lambda sm: min(max(sm + P[0]["oa"] * nb - 64, -128), 127)
    # (width, k) per row, following the 16-entry offset cache
    cache, seq, key = [], [], (0, 0)
    counts = dict(same=29, kept_new=35, kept_cached=26, new_new=31, new_cached=4)
    plan = [k for k, n in counts.items() for _ in range(n)]
    rng.shuffle(plan)
    used = [{0} for _ in widths]
    for kind in ["new_new"] + plan[1:]:
        other = [w for w in range(len(widths)) if w != key[0]]
        kept = [k for k in cache if k[0] == key[0] and k != key]
        cached = [k for k in cache if k[0] != key[0]]
        if kind == "same" and seq:
            pass
        elif kind == "kept_cached" and kept:
            key = kept[int(rng.integers(len(kept)))]
        elif kind == "new_cached" and cached:
            key = cached[int(rng.integers(len(cached)))]
        else:
            w = key[0] if kind.startswith("kept") else other[int(rng.integers(len(other)))]
            free = [k for k in range(121) if k not in used[w]]
            key = (w, free[int(rng.integers(len(free)))])
            used[w].add(key[1])
            cache = (cache + [key])[-16:]
        seq.append(key)
    X = []
    for w, k in seq:
        x = patterns[w][rng.permutation(nb)]
        x[rng.choice(nb, size=k, replace=False)] += 1
        X.append(x)
    X = np.array(X, dtype=np.int64)
    mid = [int(k_.sqd(p, meanf(int(p.sum()))).sum()) for p in patterns]
    assert mid == sorted(mid)
    edges = [(a + b) // 2 for a, b in zip(mid, mid[1:])]
    varf = lambda sm: sum(sm >= e for e in edges)
    def thr(f):
        return [min(first_reaching(f, -65536, 65024, [v])[0], 131071) for v in range(-128, 128)]
    inv = [int(x) for x in rng.integers(-128, 128, size=256)]
    gamma = rng.integers(-128, 128, size=nb); beta = rng.integers(-128, 128, size=nb)
    mt, vt = thr(meanf), thr(varf)
    for i in range(256):
        table_wr(0, i, mt[i] & 0x3FFFF); table_wr(1, i, vt[i] & 0x3FFFF); table_wr(2, i, 0x100 | (inv[i] & 0xFF))
    for i in range(128):
        table_wr(4, i, int(np.array(gamma[4*i:4*i+4]).astype(np.int8).view(np.uint32)[0]))
        table_wr(5, i, int(np.array(beta[4*i:4*i+4]).astype(np.int8).view(np.uint32)[0]))
    cst_tables(k_)
    res_tables(1 << 23, 0)                     # a + b: with A = 0 the rows are B
    A = np.zeros((1, nb), dtype=np.int64)
    aa = put(A); ba = put(X)
    oa = alloc(rows * nb)
    exp = np.zeros((rows, nb), dtype=np.int64)
    for r in range(rows):
        mean = meanf(int(X[r].sum()))
        iv = inv[varf(int(k_.sqd(X[r], mean).sum())) + 128]
        g = k_.gain(iv, gamma)
        exp[r] = k_.out(X[r], g, k_.offset(beta, mean, g))
    row_cfg(oa, 0, nb, nb, rows, 128)
    cmd(0x1B, BASE + aa, BASE + ba)
    cmd(0x40, 0, 0)
    checks.append((oa, exp, nb, "lnf_perf"))

# cycle comparison of one FFN1 + FFN2 pair (T 125, K 512, N 2048 and 512):
# "ffn_base" is the row job alone, "ffn_old" the path through DDR, "ffn_new"
# the ffx path. FFN_KEPT sets the fraction of FFN1 columns that are not dead.
if which in ("ffn_base", "ffn_old", "ffn_new"):
    T, K1, N1, N2, zp = 125, 512, 2048, 512, -128
    kept = float(os.environ.get("FFN_KEPT", "0.3"))
    alive = rng.random(N1) < kept
    X1 = ffx_x1(T, K1, zp, 0.55, False)
    X1[16:32] = ffx_x1(16, K1, zp, 0.55, False)
    src = rng.integers(0, K1, size=N1)
    W1 = np.zeros((N1, K1), dtype=np.int64)
    W1[np.arange(N1), src] = alive
    Y = np.where(alive[None, :], X1[:, src], zp)
    W2 = rng.integers(-128, 128, size=(N1, N2))
    B2 = rng.integers(-20000, 20000, size=N2)
    res_tables(1 << 23, 0)                     # a + b
    aa = put(X1)
    zero = put(np.zeros((T, K1), dtype=np.int64))
    la = alloc(T * K1)
    w1 = put(W1)
    wb = put(blocked(W2), align=16)
    b2 = put32(B2)
    ya = alloc(T * N1, align=32)
    oa = alloc(T * N2 + 8)
    mult, shift = quantize_multiplier(0.004 / math.sqrt(max(1, alive.sum())))
    row_cfg(la, K1, K1, K1, T, K1 // 4, fwd=True, small=which == "ffn_new")
    cmd(0x18, BASE + aa, BASE + zero)
    cmd(0x40, 0, 0)
    checks.append((la, X1, K1, "ffn_ln1"))
    if which != "ffn_base":
        new = which == "ffn_new"
        cmd(0x00, 0x13 if new else 0x3, 15)
        gemm(T, K1, N1, 0, K1, w1, K1, False, None, ya, N1, 128, 0, 1 << 30, 1, zp, -128, 127, xload=False, wait=not new)
        kp = int((Y != zp).any(axis=0).sum())
        Z = requant((Y - zp) @ (W2 - 3) + B2, mult, shift, -5)
        if new:
            cmd(0x00, 0x2C | (N1 << 16), 15)
            gemm(T, N1, N2, 0, N1, wb, COLS, True, b2, oa, N2, 128, -3, mult, shift, -5, -128, 127, xload=False, blk=N1 * COLS)
        else:
            cmd(0x00, 0, 15)
            cmd(0x40, 0, 0)
            kmask_count(kp)
            cmd(0x00, 0xC | (N1 << 16), 15)
            gemm(T, kp, N2, ya, N1, wb, COLS, True, b2, oa, N2, 128, -3, mult, shift, -5, -128, 127, blk=N1 * COLS)
            checks.append((ya, Y, N1, "ffn1"))
        cmd(0x00, 0, 15)
        cmd(0x40, 0, 0)
        checks.append((oa, Z, N2, f"ffn2(kept={kp})"))

# ---- column blocks: partial last blocks, page crossings, gather ----
def plain_gemm(name, T, K, N, km=False, blkw=False, oblk=False, wskew=None, oskew=None, sparse_out=0):
    # wskew / oskew: place W (block j at wa + j * blk) / the output at that byte
    # offset from a 4 KB boundary (negative: just below the next one)
    X = rng.integers(-128, 128, size=(T, K), dtype=np.int64)
    Wn = rng.integers(-128, 128, size=(N, K), dtype=np.int64)
    Wp = np.zeros((padded(N), K), dtype=np.int64); Wp[:N] = Wn
    Wm = blocked(Wn.T) if blkw else Wp.T if km else Wp
    xa = put(X, skew=1)
    if wskew is None:
        wa = put(Wm)
    else:
        wa = put(Wm, align=4096, skew=wskew % 4096)
    B = rng.integers(-20000, 20000, size=padded(N))
    mult, shift = quantize_multiplier(0.01 / math.sqrt(K) / 10)
    Z = requant((X + 7) @ (Wn - 4).T + B[:N], mult, shift, 2)
    ws = COLS if blkw else padded(N) if km else K
    stride = COLS if oblk else N
    size = padded(N) // COLS * T * COLS if oblk else T * N
    oa = alloc(size + 8) if oskew is None else alloc(size + 8, align=4096, skew=oskew % 4096)
    gemm(T, K, N, xa, K, wa, ws, km or blkw, put32(B), oa, stride, 7, -4, mult, shift, 2, -128, 127,
         blk=K * COLS if blkw else 0, oblk=T * COLS if oblk else 0)
    if oblk:
        for j in range(padded(N) // COLS):
            checks.append((oa + j * T * COLS, Z[:, COLS * j:COLS * j + COLS], COLS, f"{name}.{j}"))
    else:
        checks.append((oa, Z, N, name))

def part_tests():
    # N that is no multiple of COLS, every kind of W layout
    for i, N in enumerate((1, 3, COLS - 1, COLS + 1, 2 * COLS + 7, 3 * COLS - 3)):
        plain_gemm(f"part_n{N}", 19, 12, N, oskew=None if i % 2 else 4096 - 30)
    plain_gemm("part_km", 21, 10, 2 * COLS + 5, km=True)
    plain_gemm("part_blk", 21, 33, 2 * COLS + 5, blkw=True, oblk=True)

def page_tests():
    # blocked W: a run whose page boundary lies at each word offset of a row
    for o in range(COLS // 4):
        plain_gemm(f"page_w{4 * o}", 17, 60, COLS + 5, blkw=True, wskew=-(7 * COLS + 4 * o))
    # longer than one burst, and boundaries at many offsets
    plain_gemm("page_w_long", 9, 700, COLS, blkw=True, wskew=-(50 * COLS + 8))
    # blocked output: the boundary at each byte offset of a row
    for o in range(COLS):
        plain_gemm(f"page_o{o}", 5, 6, COLS + 3, oblk=True, oskew=-(2 * COLS + o))
    # unaligned full-width rows across a page
    for o in range(1, COLS):
        plain_gemm(f"page_u{o}", 3, 5, COLS, oskew=-(COLS + 3 + o))

def gather_page_test(name, frac, o, T=19, N1=400):
    # GEMM A records which columns of Y are live (Y = X1[:, src], else -128);
    # GEMM B gathers W2 from blocks of N1 rows of COLS bytes. A page boundary of
    # block 0 lies o bytes into row kb; the rows around it are kept.
    K1, N2 = 8, COLS + 2
    kb = 60
    keep = rng.random(N1) < frac
    keep[kb - 2:kb + 3] = True
    if frac < 1:
        keep[[kb - 4, kb + 5]] = False
    X1 = rng.integers(-127, 128, size=(T, K1), dtype=np.int64)
    src = rng.integers(0, K1, size=N1)
    W1 = np.zeros((N1, K1), dtype=np.int64)
    W1[np.arange(N1), src] = keep
    Y = np.where(keep[None, :], X1[:, src], -128)
    ya = alloc(T * N1, align=32)
    cmd(0x00, 0x3, 15)
    gemm(T, K1, N1, put(X1), K1, put(W1), K1, False, None, ya, N1, 128, 0, 1 << 30, 1, -128, -128, 127)
    checks.append((ya, Y, N1, name + "_a"))
    kp = int(keep.sum())
    kmask_count(kp)
    W2 = rng.integers(-128, 128, size=(N1, N2), dtype=np.int64)
    wb = put(blocked(W2), align=4096, skew=4096 - (kb * COLS + o))
    B2 = rng.integers(-20000, 20000, size=padded(N2))
    m2, s2 = quantize_multiplier(0.03 / math.sqrt(kp) / 10)
    oa = alloc(T * N2 + 8)
    cmd(0x00, 0x4 | (N1 << 16), 15)
    gemm(T, kp, N2, ya, N1, wb, COLS, True, put32(B2), oa, N2, 128, -3, m2, s2, -5, -128, 127, blk=N1 * COLS)
    cmd(0x00, 0, 15)
    checks.append((oa, requant((Y + 128) @ (W2 - 3) + B2[:N2], m2, s2, -5), N2, name + f"_b(k'={kp}/{N1})"))

def ffx_vcols_test():
    # ffx RUNs with every possible number of valid columns in the last one. The
    # first pair (N = 2048) leaves zp in all columns at or above 2 COLS; the later
    # ones record N < 2048 columns, so FFN2 sees zp there only if the last RUN
    # wrote none of the columns past N: not in the X buffer, not in the bitmap,
    # not in the k-mask.
    T, K1, N2, zp = 37, 16, COLS + 4, -128
    for v, N in enumerate([2048] + [2 * COLS + i for i in range(1, COLS + 1)]):
        if v and v % 2 == 0 and v not in (COLS, COLS - 1):
            continue
        X1 = rng.integers(-127, 128, size=(T, K1), dtype=np.int64)
        src = rng.integers(0, K1, size=2048 + COLS)     # rows past N hold weights too
        W1 = np.zeros((2048 + COLS, K1), dtype=np.int64)
        W1[np.arange(2048 + COLS), src] = 1
        alive = rng.random(2048) < 0.5
        alive[:4] = True
        if v == 0:
            alive[2 * COLS:] = False
            W1[np.flatnonzero(~alive)] = 0
        else:
            alive[N - 3:N] = True
            alive[N:] = False
            W1[np.flatnonzero(~alive[:N])] = 0
        Y = np.where(alive[None, :], X1[:, src[:2048]], zp)
        res_tables(1 << 23, 0)                     # X1 + zeros
        zero = put(np.zeros((T, K1), dtype=np.int64))
        la = alloc(T * K1)
        row_cfg(la, K1, K1, K1, T, K1 // 4, fwd=True, small=True)
        cmd(0x18, BASE + put(X1), BASE + zero)
        checks.append((la, X1, K1, f"ffx_vcols_ln1_{v}"))
        cmd(0x00, 0x13, 15)
        gemm(T, K1, N, 0, K1, put(W1), K1, False, None, ffn1_at, N, 128, 0, 1 << 30, 1, zp, -128, 127, xload=False, wait=False)
        kmask_count(int(alive.sum()))
        W2 = rng.integers(-128, 128, size=(2048, N2))
        m2, s2 = quantize_multiplier(0.004 / math.sqrt(max(1, alive.sum())))
        ffx_ffn2(f"ffx_vcols_n{N}", Y, zp, W2, rng.integers(-20000, 20000, size=N2), -3, m2, s2, -5)

if which in ("all", "part"):
    part_tests()
if which in ("gs", "page"):
    page_tests()
    for i, frac in enumerate((0.03, 0.3, 0.7, 1.0)):
        # the boundary between two rows, and inside one
        gather_page_test(f"gpage_{int(100 * frac)}a", frac, 0)
        gather_page_test(f"gpage_{int(100 * frac)}b", frac, 4 * (1 + i % (COLS // 4 - 1)))

if which in ("ffx", "ffxv"):
    ffx_vcols_test()

np.save("status_expected.npy", np.array(status_expected, dtype=np.uint64))

with open("mem.hex", "w") as f:
    words = mem.view(np.uint32)
    f.write("\n".join(f"{w:08x}" for w in words) + "\n")
with open("cmds.hex", "w") as f:
    for c in cmds:
        f.write(f"{c[0]:08x}\n{c[1]:08x}\n{c[2]:08x}\n")
    f.write("ffffffff\n")
np.save("checks.npy", np.array(checks, dtype=object), allow_pickle=True)
print(f"mem {top} bytes, {len(cmds)} commands, tests: {[c[3] for c in checks]}")
