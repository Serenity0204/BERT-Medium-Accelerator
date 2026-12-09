#!/usr/bin/env python3
import numpy as np
words = [int(l.strip(), 16) for l in open("mem_out.hex") if l.strip() and not l.startswith("//")]
mem = np.array(words, dtype=np.uint32).view(np.uint8)
ok = True
for oa, exp, os_, name in np.load("checks.npy", allow_pickle=True):
    T, N = exp.shape
    got = np.array([[np.int8(mem[oa + t * os_ + n].astype(np.uint8).view(np.int8)) for n in range(N)] for t in range(T)])
    bad = np.argwhere(got != exp)
    # bytes just past each row must stay untouched (strobes)
    print(f"{name}: {T}x{N} mismatches={len(bad)}")
    if len(bad):
        ok = False
        for t, n in bad[:8]:
            print(f"   t={t} n={n} got={got[t,n]} exp={exp[t,n]}")
print("PASS" if ok else "FAIL")
orig = np.array([int(l.strip(), 16) for l in open("mem.hex") if l.strip()], dtype=np.uint32).view(np.uint8)
mask = np.ones(len(orig), dtype=bool)
for oa, exp, os_, name in np.load("checks.npy", allow_pickle=True):
    T, N = exp.shape
    for t in range(T):
        mask[oa + t * os_: oa + t * os_ + N] = False
diff = np.argwhere((orig != mem[:len(orig)]) & mask)
print(f"stray writes: {len(diff)}" + (f" first at {hex(diff[0][0])}" if len(diff) else ""))
if len(diff):
    print("FAIL")

ew_exp = np.load("ew_expected.npy")
ew_got = [int(l, 16) for l in open("ew_out.txt") if l.strip()]
bad = [i for i in range(len(ew_exp)) if i >= len(ew_got) or ew_got[i] != int(ew_exp[i])]
print(f"ew: {len(ew_exp)} quads, mismatches={len(bad)}")
for i in bad[:6]:
    print(f"   #{i} slot={i%8} got={ew_got[i] if i < len(ew_got) else None:08x} exp={int(ew_exp[i]):08x}")
if bad:
    print("FAIL")
