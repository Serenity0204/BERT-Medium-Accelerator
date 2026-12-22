#!/usr/bin/env python3
"""Generate NPU test vectors, commands, and exact TFLM-style expected outputs."""
import math, random, sys
import numpy as np
import os

BASE = 0x60000000
MEMB = 1 << 22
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

def gemm(T, K, N, xa, xs, wa, ws, km, ba, oa, os_, xoff, woff, mult, shift, zp, amin, amax, xload=True, blk=0, oblk=0, wait=True):
    # blk: k-major W stored per 16-column block, block j at wa + j * blk (rows of 16 bytes, ws = 16)
    # oblk: output stored per 16-column block too, block j at oa + j * oblk (rows os_ bytes apart)
    k4 = (K + 3) // 4
    tc = min(T, 128, (4096 // k4) * 16)
    for t0 in range(0, T, tc):
        tt = min(tc, T - t0)
        for i, v in enumerate([K, tt, ws, os_, xoff, woff, mult, shift, zp, amin, amax]):
            cmd(0x00, v, i)
        if xload:
            cmd(0x10, BASE + xa + t0 * xs, (tt << 16) | xs)
        nb = (N + 15) // 16
        def lw(j):
            waddr = wa + (j * blk if blk else j * 16 if km else j * 16 * ws)
            cmd(0x20 | (j & 1) | (2 if km else 0), BASE + waddr, (BASE + ba + 64 * j) if ba is not None else 0)
        lw(0)
        if nb > 1:
            lw(1)
        for j in range(nb):
            cmd(0x30 | (j & 1), BASE + oa + t0 * os_ + j * (oblk or 16), min(16, N - 16 * j))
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
        W = draw((N + 16, ws))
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
    W2 = rng.integers(-128, 128, size=(N2 + 16, N1), dtype=np.int64)
    B2 = rng.integers(-20000, 20000, size=((N2 + 15) // 16 * 16,), dtype=np.int64)
    w2 = alloc(W2.size); mem[w2:w2 + W2.size] = W2.astype(np.int8).view(np.uint8).ravel()
    b2 = alloc(4 * B2.size); mem[b2:b2 + 4 * B2.size] = B2.astype(np.int32).view(np.uint8)
    oa = alloc(T * N2 + 8)
    m2, s2 = quantize_multiplier(0.0009)
    acc2 = (Y + 128) @ W2[:N2].T + B2[:N2]
    Z = np.array([[min(max(mbqm(int(acc2[t, n]), m2, s2) - 5, -128), 127) for n in range(N2)] for t in range(T)])
    if kmajor:                               # W2 stored [N1][N2+16] (k-major), gathered by row
        w2k = alloc(W2.size)
        mem[w2k:w2k + W2.size] = np.ascontiguousarray(W2.T).astype(np.int8).view(np.uint8).ravel()
        w2, ws2 = w2k, N2 + 16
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
    # [K][N] -> [N/16][K][16] (N padded to 16)
    K, N = Wkn.shape
    nb = (N + 15) // 16
    P = np.zeros((K, nb * 16), dtype=np.int64)
    P[:, :N] = Wkn
    return np.ascontiguousarray(P.reshape(K, nb, 16).transpose(1, 0, 2))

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
        ws = 16 if blkw else N
    else:
        Wn = rng.integers(-128, 128, size=(N + 16, K), dtype=np.int64)
        wa = alloc(Wn.size)
        mem[wa:wa + Wn.size] = Wn.astype(np.int8).view(np.uint8).ravel()
        Wn = Wn[:N]
        ws = K
    B = rng.integers(-20000, 20000, size=((N + 15) // 16 * 16,), dtype=np.int64)
    ba = alloc(4 * B.size)
    mem[ba:ba + 4 * B.size] = B.astype(np.int32).view(np.uint8)
    oa = alloc(T * N + 8)
    woff = -9
    mult, shift = quantize_multiplier(0.0007)
    acc = (X + xoff) @ (Wn + woff).T + B[:N]
    Z = np.array([[min(max(mbqm(int(acc[t, n]), mult, shift) + 4, -128), 127) for n in range(N)] for t in range(T)])
    cmd(0x00, 0x8, 15)
    gemm(T, K, N, xa, K, wa, ws, km, ba, oa, N, xoff, woff, mult, shift, 4, -128, 127, blk=(K * 16 if blkw else 0))
    cmd(0x00, 0, 15)
    checks.append((oa, Z, N, name))

def gs_skip_test(name, T, N1, N2, gs=True):
    # FFN-like chain: GEMM A copies X1 (identity W, out = X1) recording the
    # k-mask (dead value -128); GEMM B gathers W2 stored per 16-column block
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
    B2 = rng.integers(-20000, 20000, size=((N2 + 15) // 16 * 16,), dtype=np.int64)
    b2 = alloc(4 * B2.size); mem[b2:b2 + 4 * B2.size] = B2.astype(np.int32).view(np.uint8)
    oa = alloc(T * N2 + 8)
    m2, s2 = quantize_multiplier(0.0009)
    acc2 = (X1 + 128) @ (W2 - 3) + B2[:N2]
    Z = np.array([[min(max(mbqm(int(acc2[t, n]), m2, s2) - 5, -128), 127) for n in range(N2)] for t in range(T)])
    cmd(0x00, (0xC if gs else 0x4) | (N1 << 16), 15)
    gemm(T, kp, N2, ya, N1, w2, 16, True, b2, oa, N2, 128, -3, m2, s2, -5, -128, 127, blk=N1 * 16)
    cmd(0x00, 0, 15)
    checks.append((oa, Z, N2, name + f"_b(k'={kp}/{N1})"))

def vblk_test(name, T, K, N, R, n0, n1):
    # GEMM A writes V per 16-column block [N/16][T][16]; GEMM B reads columns
    # n0 .. n0 + n1 of it as blocked k-major W (the P.V of an attention layer).
    X = rng.integers(-128, 128, size=(T, K), dtype=np.int64)
    W1 = rng.integers(-128, 128, size=(N, K), dtype=np.int64)
    xa = alloc(X.size); mem[xa:xa + X.size] = X.astype(np.int8).view(np.uint8).ravel()
    w1 = alloc(W1.size); mem[w1:w1 + W1.size] = W1.astype(np.int8).view(np.uint8).ravel()
    va = alloc(T * N + 8)
    m1, s1 = quantize_multiplier(0.0004)
    V = np.array([[min(max(mbqm(int(a), m1, s1) + 3, -128), 127) for a in row] for row in (X + 5) @ W1.T])
    gemm(T, K, N, xa, K, w1, K, False, None, va, 16, 5, 0, m1, s1, 3, -128, 127, oblk=T * 16)
    for j in range(N // 16):
        checks.append((va + j * T * 16, V[:, 16 * j:16 * j + 16], 16, f"{name}_a{j}"))
    P = rng.integers(-128, 128, size=(R, T), dtype=np.int64)
    pa = alloc(P.size); mem[pa:pa + P.size] = P.astype(np.int8).view(np.uint8).ravel()
    m2, s2 = quantize_multiplier(0.0006)
    acc = (P + 128) @ (V[:, n0:n0 + n1] - 3)
    Z = np.array([[min(max(mbqm(int(a), m2, s2) - 7, -128), 127) for a in row] for row in acc])
    oa = alloc(R * n1 + 8)
    gemm(R, T, n1, pa, T, va + n0 * T, 16, True, None, oa, n1, 128, -3, m2, s2, -7, -128, 127, blk=T * 16)
    checks.append((oa, Z, n1, name + "_b"))

if which in ("all", "gs", "vblk"):
    vblk_test("vblk_deg", 125, 32, 96, 1, 0, 96)
    vblk_test("vblk_head", 37, 24, 128, 37, 64, 64)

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
    Wm = np.zeros((N + 16, K), dtype=np.int64)
    Wm[:N] = W
    xa = alloc(X.size); mem[xa:xa + X.size] = X.astype(np.int8).view(np.uint8).ravel()
    wa = alloc(Wm.size); mem[wa:wa + Wm.size] = Wm.astype(np.int8).view(np.uint8).ravel()
    B = rng.integers(-500, 500, size=((N + 15) // 16 * 16,), dtype=np.int64)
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

# Two k per cycle: odd and short K, and operands at the ends of the range. Two
# lanes of -128 * -128 make a low half of +32768 in the DSP's sum, which reads
# as 0x8000. The multiplier keeps outputs mid-range, so an error of 65536 shows.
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

ew_expected = []
def qm_smaller(real):
    m, e = quantize_multiplier(real)
    assert e <= 0
    return m, e

def ew_test(n_quads):
    slots = []
    for slot in range(8):
        mode = slot % 4
        while True:
            sa, sb, so = [float(10 ** rng.uniform(-3, 0)) for _ in range(3)]
            mx = 2.0 * max(sa, sb)
            lim = mx * mx / ((1 << 14) * so / 100.0) if mode == 3 else mx / ((1 << 20) * so)
            if mode == 0 or lim < 0.5:
                break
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

def make_slot(slot, mode):
    """Random parameters for one EW slot, written with EW_CFG commands."""
    while True:
        # redraw scales whose output multiplier would need a left shift
        sa, sb, so = [float(10 ** rng.uniform(-3, 0)) for _ in range(3)]
        mx = 2.0 * max(sa, sb)
        lim = mx * mx / ((1 << 14) * so / 100.0) if mode == 3 else mx / ((1 << 20) * so)
        if mode == 0 or lim < 0.5:
            break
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
    fields = [p["oa"], p["ob"], p["l1"], p["m1"], p["r1"], p["m2"], p["r2"], p["lo"], p["mo"], p["ro"], p["zo"], p["mn"], p["mx"], p["mode"]]
    for f, v in enumerate(fields):
        cmd(0x60, v, (slot << 4) | f)
    return p

def ew_ref(p, a, b):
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

def row_cfg(o_base, a_stride, b_stride, o_stride, rows, words, slot, fwd=False, small=False):
    cmd(0x00, BASE + o_base, 11)
    cmd(0x00, (b_stride << 16) | a_stride, 12)
    cmd(0x00, o_stride, 13)
    cmd(0x00, (int(small) << 20) | (int(fwd) << 19) | (slot << 16) | (words << 8) | rows, 14)

def fwd_gemm(name, X, N):
    """GEMM on X rows the previous row job forwarded into the X buffer (no LOAD_X)."""
    T, K = X.shape
    W = rng.integers(-128, 128, size=(N + 16, K), dtype=np.int64)
    B = rng.integers(-20000, 20000, size=((N + 15) // 16 * 16,), dtype=np.int64)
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

def ew_row_test(name, rows, words, astr, bstr, ostr, mode=1, skew=0):
    p = make_slot(6, mode)
    nb = words * 4
    A = rng.integers(-128, 128, size=(rows, astr), dtype=np.int64)
    B = rng.integers(-128, 128, size=(rows, bstr), dtype=np.int64)
    aa = alloc(A.size); mem[aa:aa + A.size] = A.astype(np.int8).view(np.uint8).ravel()
    ba = alloc(B.size); mem[ba:ba + B.size] = B.astype(np.int8).view(np.uint8).ravel()
    oa = alloc(rows * ostr + 16, skew=skew)
    exp = np.array([[ew_ref(p, int(A[r, i]), int(B[r, i])) for i in range(nb)] for r in range(rows)])
    row_cfg(oa, astr, bstr, ostr, rows, words, 6)
    cmd(0x18, BASE + aa, BASE + ba)
    cmd(0x40, 0, 0)
    checks.append((oa, exp, ostr, name))

def perm_rows(reps):
    # row r: a permutation of base row reps[r] (same mean and variance, so the
    # same (inv, mean) offset-cache key), the first use of a base unpermuted
    nb = max(reps) + 1
    base = np.zeros((nb, 512), dtype=np.int64)
    for b in range(nb):              # spread means and variances over the bases
        c = int(rng.integers(-100, 100)); w = int(rng.integers(4, 128))
        base[b] = np.clip(rng.integers(c - w, c + w + 1, size=512), -128, 127)
    out, seen = [], set()
    for b in reps:
        out.append(base[b] if b not in seen else base[b][rng.permutation(512)])
        seen.add(b)
    return np.array(out, dtype=np.int64)

# offset cache: repeats near and far (16 entries, replaced in order), runs of one base
CACHE_REPS = [0, 1, 2, 0, 3, 1, 4, 5, 2, 6, 0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 1, 18, 19,
              0, 3, 3, 5, 19, 18, 4, 4, 4, 2, 2, 6, 7, 8, 8]

def ln_test(name, rows, ostr_extra=0, fuse=False, astr=512, gather=0, fwd_n=0, reps=None):
    # gather: A rows picked from a table of `gather` rows through the offset table (a_stride 0xFFFF)
    # fuse: ADD+LN job, LN of slot 6 = ADD(A[r], B[r]) (A rows astr apart, 0 = broadcast)
    W = 128
    P = [make_slot(0, 3), make_slot(1, 0), make_slot(2, 0), make_slot(3, 2), make_slot(4, 0), make_slot(5, 1)]
    if fuse:
        P6 = make_slot(6, 1)
    def mk_mean():
        sc = float(10 ** rng.uniform(-0.5, 0.5)); zi = int(rng.integers(-20, 20)); zo = int(rng.integers(-20, 20))
        def f(sm):
            avg = sm / 512.0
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
    mthr, vthr = thresholds(meanf), thresholds(varf)
    inv = [int(x) for x in rng.integers(-128, 128, size=256)]
    gamma = rng.integers(-128, 128, size=512); beta = rng.integers(-128, 128, size=512)
    for i in range(256):
        cmd(0x60, mthr[i] & 0x3FFFF, (1 << 31) | (0 << 16) | i)
        cmd(0x60, vthr[i] & 0x3FFFF, (1 << 31) | (1 << 16) | i)
        cmd(0x60, 0x100 | (inv[i] & 0xFF), (1 << 31) | (2 << 16) | i)
    def words_of(v):
        b = np.array(v, dtype=np.int64).astype(np.int8).view(np.uint8)
        return [int(b[4*i]) | int(b[4*i+1]) << 8 | int(b[4*i+2]) << 16 | int(b[4*i+3]) << 24 for i in range(len(b) // 4)]
    for i, w in enumerate(words_of(gamma)): cmd(0x60, w, (1 << 31) | (4 << 16) | i)
    for i, w in enumerate(words_of(beta)): cmd(0x60, w, (1 << 31) | (5 << 16) | i)
    if fuse:
        A = rng.integers(-128, 128, size=(gather if gather else 1 if astr == 0 else rows, 512), dtype=np.int64)
        ids = [int(v) for v in rng.integers(0, gather, size=rows)] if gather else None
        B = rng.integers(-128, 128, size=(rows, 512), dtype=np.int64)
        if reps:                     # constant broadcast A: ADD(A, B) keeps B's permutations
            assert astr == 0 and not gather and len(reps) == rows
            A[:] = min(max(-int(P6["oa"]), -128), 127)   # a + oa = 0 where possible: less saturation
            B = perm_rows(reps)
        elif rows >= 4:              # repeated rows: the row unit reuses gain and offset
            B[2] = B[1]
            B[3] = np.clip(B[1] + 2, -128, 127)
        aa = alloc(A.size); mem[aa:aa + A.size] = A.astype(np.int8).view(np.uint8).ravel()
        ba = alloc(B.size); mem[ba:ba + B.size] = B.astype(np.int8).view(np.uint8).ravel()
        arow = lambda r: ids[r] if gather else 0 if astr == 0 else r
        X = np.array([[ew_ref(P6, int(A[arow(r), i]), int(B[r, i])) for i in range(512)]
                      for r in range(rows)], dtype=np.int64)
        if gather:
            for r, ix in enumerate(ids): cmd(0x60, ix * 512, (1 << 31) | (9 << 16) | r)
    else:
        X = rng.integers(-128, 128, size=(rows, 512), dtype=np.int64)
        X[0, :] = 7                      # constant row: variance at the low end
        if reps:
            assert len(reps) == rows
            X = perm_rows(reps)
        elif rows >= 4:                  # repeated rows: the row unit reuses gain and offset
            X[2] = X[1]
            X[3] = np.clip(X[1] + 3, -128, 127)
        xa = alloc(X.size); mem[xa:xa + X.size] = X.astype(np.int8).view(np.uint8).ravel()
    ostr = 512 + ostr_extra
    oa = alloc(rows * ostr)
    exp = np.zeros((rows, 512), dtype=np.int64)
    for r in range(rows):
        x = [int(v) for v in X[r]]
        mean = meanf(sum(x))
        sq = [ew_ref(P[0], xi, mean) for xi in x]
        var = varf(sum(sq))
        if os.environ.get("GEN_DEBUG"): print(name, r, "mean", mean, "var", var, "x", min(x), max(x))
        iv = inv[var + 128]
        for i in range(512):
            g = ew_ref(P[1], iv, int(gamma[i]))
            mm = ew_ref(P[2], mean, g)
            off = ew_ref(P[3], int(beta[i]), mm)
            mx = ew_ref(P[4], x[i], g)
            exp[r, i] = ew_ref(P[5], mx, off)
    if fuse:
        row_cfg(oa, 0xFFFF if gather else astr, 512, ostr, rows, W, 6, fwd=fwd_n > 0)
        cmd(0x1B, BASE + aa, BASE + ba)
    else:
        row_cfg(oa, 512, 0, ostr, rows, W, 0, fwd=fwd_n > 0)
        cmd(0x19, BASE + xa, 0)
    if fwd_n:
        fwd_gemm(name + "_fwd_gemm", exp, fwd_n)
    cmd(0x40, 0, 0)
    checks.append((oa, exp, ostr, name))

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

if which in ("all", "row", "netlist"):
    ew_row_test("ewrow_add", 5, 128, 512, 516, 512)
    ew_row_test("ewrow_sub_short", 3, 20, 80, 96, 84, mode=2, skew=4)
    ln_test("ln", 6, ostr_extra=32)
    ln_test("addln", 5, fuse=True)
    ln_test("addln_bcast", 4, ostr_extra=64, fuse=True, astr=0)
    ln_test("addln_gather", 7, fuse=True, gather=11)
if which in ("all", "row", "netlist", "fwd"):
    ln_test("ln_fwd", 5, fwd_n=16)
    ln_test("addln_fwd", 37, fuse=True, fwd_n=40)
if which in ("all", "row", "lncache", "netlist"):
    ln_test("ln_cache", len(CACHE_REPS), reps=CACHE_REPS)
    ln_test("addln_cache", len(CACHE_REPS), fuse=True, astr=0, reps=CACHE_REPS, fwd_n=24)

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

def put32(a):
    at = alloc(4 * a.size)
    mem[at:at + 4 * a.size] = a.astype(np.int32).view(np.uint8)
    return at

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
    ident = [0, 0, 0, 0, 0, 0, 0, 1, 1 << 30, 0, 0, -128, 127, 0]   # MUL slot: a * 1
    for f, v in enumerate(ident):
        cmd(0x60, v, f)
    aa = put(X1)
    one = put(np.ones((T, K1), dtype=np.int64))
    la = alloc(T * K1)
    row_cfg(la, K1, K1, K1, T, K1 // 4, 0, fwd=True, small=True)
    cmd(0x18, BASE + aa, BASE + one)
    w1 = put(W1)
    cmd(0x00, 0x13, 15)                      # record, clear, ffx
    gemm(T, K1, N1, 0, K1, w1, K1, False, put32(B1), ffn1_at, N1, -zp, 0, 1 << 30, 1, zp, -128, 127, xload=False, wait=False)
    checks.append((la, X1, K1, f"ffx_ln1_{len(checks)}"))
    return Y

def ffx_ffn2(name, Y, zp, W2, B2, woff, mult, shift, zp2):
    """FFN2 over the ffx result: K = 2048, rows of W kept at their own k."""
    T, N2 = Y.shape[0], W2.shape[1]
    wb = put(blocked(W2), align=16)
    pad = np.zeros((N2 + 15) // 16 * 16, dtype=np.int64)
    pad[:N2] = B2
    oa = alloc(T * N2 + 8)
    Z = requant((Y - zp) @ (W2 + woff) + B2, mult, shift, zp2)
    cmd(0x00, 0x2C | (2048 << 16), 15)       # apply, group skip, full
    gemm(T, 2048, N2, 0, 2048, wb, 16, True, put32(pad), oa, N2, -zp, woff, mult, shift, zp2, -128, 127,
         xload=False, blk=2048 * 16)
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
    W = rng.integers(-128, 128, size=(32, 32), dtype=np.int64)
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
    for f, v in enumerate([0, 0, 0, 0, 0, 0, 0, 1, 1 << 30, 0, 0, -128, 127, 0]):
        cmd(0x60, v, f)
    aa = put(X1)
    one = put(np.ones((T, K1), dtype=np.int64))
    la = alloc(T * K1)
    w1 = put(W1)
    wb = put(blocked(W2), align=16)
    b2 = put32(B2)
    ya = alloc(T * N1, align=32)
    oa = alloc(T * N2 + 8)
    mult, shift = quantize_multiplier(0.004 / math.sqrt(max(1, alive.sum())))
    row_cfg(la, K1, K1, K1, T, K1 // 4, 0, fwd=True, small=which == "ffn_new")
    cmd(0x18, BASE + aa, BASE + one)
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
            gemm(T, N1, N2, 0, N1, wb, 16, True, b2, oa, N2, 128, -3, mult, shift, -5, -128, 127, xload=False, blk=N1 * 16)
        else:
            cmd(0x00, 0, 15)
            cmd(0x40, 0, 0)
            cmd(0x58, 0, 0)
            cmd(0x00, 0xC | (N1 << 16), 15)
            gemm(T, kp, N2, ya, N1, wb, 16, True, b2, oa, N2, 128, -3, mult, shift, -5, -128, 127, blk=N1 * 16)
            checks.append((ya, Y, N1, "ffn1"))
        cmd(0x00, 0, 15)
        cmd(0x40, 0, 0)
        checks.append((oa, Z, N2, f"ffn2(kept={kp})"))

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
print(f"mem {top} bytes, {len(cmds)} commands, tests: {[c[3] for c in checks]}")
