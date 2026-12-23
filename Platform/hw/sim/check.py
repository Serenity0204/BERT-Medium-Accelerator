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
orig = np.array([int(l.strip(), 16) for l in open("mem.hex") if l.strip()], dtype=np.uint32).view(np.uint8)
mask = np.ones(len(orig), dtype=bool)
for oa, exp, os_, name in np.load("checks.npy", allow_pickle=True):
    T, N = exp.shape
    for t in range(T):
        mask[oa + t * os_: oa + t * os_ + N] = False
diff = np.argwhere((orig != mem[:len(orig)]) & mask)
print(f"stray writes: {len(diff)}" + (f" first at {hex(diff[0][0])}" if len(diff) else ""))
ok = ok and not len(diff)

status_exp = np.load("status_expected.npy")
status_got = [int(l, 16) for l in open("status_out.txt") if l.strip()]
bad = [i for i in range(len(status_exp)) if i >= len(status_got) or status_got[i] != int(status_exp[i])]
print(f"k-mask counts: {len(status_exp)}, mismatches={len(bad)}")
for i in bad[:6]:
    print(f"   #{i} got={status_got[i] if i < len(status_got) else None} exp={int(status_exp[i])}")
print("PASS" if ok and not bad else "FAIL")
