#!/usr/bin/env python3
# Random RV32IM program for tb_cpu_eq.v: gen_cpu.py seed out.hex
# Code at 0x60000000, data in four 16 KB-apart windows from 0x60100000 (same
# D-cache sets, different tags), MMIO at 0x40000000. It loops forever.
import random, sys

r = random.Random(int(sys.argv[1]))

def R(f7, rs2, rs1, f3, rd, op): return f7 << 25 | rs2 << 20 | rs1 << 15 | f3 << 12 | rd << 7 | op
def I(imm, rs1, f3, rd, op): return (imm & 0xfff) << 20 | rs1 << 15 | f3 << 12 | rd << 7 | op
def S(imm, rs2, rs1, f3): return (imm >> 5 & 0x7f) << 25 | rs2 << 20 | rs1 << 15 | f3 << 12 | (imm & 31) << 7 | 0x23
def B(imm, rs2, rs1, f3):
    return (imm >> 12 & 1) << 31 | (imm >> 5 & 0x3f) << 25 | rs2 << 20 | rs1 << 15 | f3 << 12 | \
        (imm >> 1 & 15) << 8 | (imm >> 11 & 1) << 7 | 0x63
def J(imm, rd):
    return (imm >> 20 & 1) << 31 | (imm >> 1 & 0x3ff) << 21 | (imm >> 11 & 1) << 20 | (imm >> 12 & 0xff) << 12 | rd << 7 | 0x6f
def U(imm20, rd, op): return (imm20 & 0xfffff) << 12 | rd << 7 | op

FREE = list(range(5 + 1, 24)) + [30, 31]          # x5 is the second link register
BASES = [24, 25, 26, 27]
last = [6]                                        # recent destinations, for hazards

def rd():
    d = r.choice(FREE + [0])
    last.append(d)
    del last[:-4]
    return d
def rs():
    return r.choice(last) if r.random() < 0.5 else r.choice(FREE + [0, 1])
def off(align):
    s = r.choice([0, 1, 1, 2, 5, 5, 63])
    o = s * 32 + r.randrange(8) * 4 + r.randrange(4)
    o &= ~(align - 1)
    if r.random() < 0.01: o |= r.randrange(4)     # now and then misaligned
    return o & 0x7ff

def simple():
    k = r.random()
    if k < 0.22:
        f3 = r.randrange(8)
        f7 = 0x20 if f3 in (0, 5) and r.random() < 0.5 else 0
        return [R(f7, rs(), rs(), f3, rd(), 0x33)]
    if k < 0.34:
        f3 = r.randrange(8)
        if f3 in (1, 5):
            return [I((0x400 if f3 == 5 and r.random() < 0.5 else 0) | r.randrange(32), rs(), f3, rd(), 0x13)]
        return [I(r.randrange(-2048, 2048), rs(), f3, rd(), 0x13)]
    if k < 0.37: return [U(r.getrandbits(20), rd(), r.choice([0x37, 0x17]))]
    if k < 0.57:
        f3 = r.choice([0, 1, 2, 2, 2, 4, 5])
        return [I(off(1 << (f3 & 3)), r.choice(BASES), f3, rd(), 0x03)]
    if k < 0.75:
        f3 = r.choice([0, 1, 2, 2])
        return [S(off(1 << f3), rs(), r.choice(BASES), f3)]
    if k < 0.83: return [R(1, rs(), rs(), r.randrange(8), rd(), 0x33)]     # mul / div
    if k < 0.85: return [I(r.choice([0xB00, 0xB80]), 0, 2, rd(), 0x73)]   # csrrs mcycle
    if k < 0.89: return [R(r.getrandbits(7), rs(), rs(), r.randrange(8), rd(), 0x0b)]   # NPU
    if k < 0.91: return [I(r.randrange(64) * 4, 29, 2, rd(), 0x03)]       # MMIO load
    if k < 0.93: return [S(r.randrange(64) * 4, rs(), 29, 2)]             # MMIO store
    if k < 0.96: return [I(r.choice([0, 1, 2]), r.choice(BASES), 2, 0, 0x0f)]   # cbo.inval/clean/flush
    if k < 0.962: return [I(0, 0, 1, 0, 0x0f)]                            # fence.i
    if k < 0.965: return [0x0ff0000f]                                     # fence
    if k < 0.967: return [I(0, 0, 0, 0, 0x73) | 0xfff00000]               # not implemented
    d = rd()                                                              # load then use
    return [I(off(4), r.choice(BASES), 2, d, 0x03), R(0, d, rs(), 0, rd(), 0x33)]

def straight(n):
    out = []
    while len(out) < n: out += simple()
    return out

code, fixups = [], []
def pc(): return len(code) * 4

# Read every register before writing any: their values right after a reset
for reg in range(0, 32, 2):
    code.append(R(0, reg + 1, reg, 0, 0, 0x33))
for reg in FREE + [5]:
    code += [U(r.getrandbits(20), reg, 0x37), I(r.randrange(-2048, 2048), reg, 0, reg, 0x13)]
for i, reg in enumerate(BASES): code.append(U(0x60100 + 4 * i, reg, 0x37))
code.append(U(0x40000, 29, 0x37))
loop_top = pc()
NF = 12
while len(code) < 3500:
    k = r.random()
    if k < 0.50: code += straight(r.randrange(1, 8))
    elif k < 0.68:                                   # forward branch
        body = straight(r.randrange(1, 6))
        a, b = rs(), rs()
        if r.random() < 0.3: b = a
        code += [B(4 * len(body) + 4, b, a, r.choice([0, 1, 4, 5, 6, 7]))] + body
    elif k < 0.76:                                   # loop
        body = straight(r.randrange(1, 10))
        code += [I(r.randrange(1, 12), 0, 0, 28, 0x13)] + body + [I(-1, 28, 0, 28, 0x13)]
        code += [B(-4 * (len(body) + 1), 0, 28, 1)]
    elif k < 0.92:                                   # call
        fixups.append((len(code), r.randrange(NF), 1))
        code.append(0)
        if r.random() < 0.3: code += [R(0, 1, rs(), 0, rd(), 0x33)]
    else:                                            # indirect jump over a block
        body = straight(r.randrange(1, 4))
        o = r.choice([0, 4])
        code += [U(0, 30, 0x17), I(4 * len(body) + 12 - o, 30, 0, 30, 0x13), I(o, 30, 0, r.choice([0, 7]), 0x67)] + body
code.append(J(loop_top - pc(), 0))

funcs = []
for f in range(NF):
    funcs.append(pc())
    code += straight(r.randrange(1, 6))
    k = r.random()
    if f < NF // 2 and k < 0.4:                      # calls a leaf through x5
        fixups.append((len(code), r.randrange(NF // 2, NF), 5))
        code.append(0)
        code += straight(r.randrange(0, 3))
    elif k < 0.7:                                    # return address through memory
        code += [S(0x7e0, 1, 24, 2)] + straight(r.randrange(0, 2)) + [I(0x7e0, 24, 2, 1, 0x03)]
    link = 5 if f >= NF // 2 else 1
    if f >= NF // 2:
        # leaves are entered through x1 from the main loop and x5 from functions
        code += [I(0, 0, 0, 0, 0x13)]
    code.append(("ret", f))
# leaf functions get two entries so each return uses the link it was called by
leaf_x5 = {}
final = []
for w in code:
    final.append(I(0, 1, 0, 0, 0x67) if isinstance(w, tuple) else w)
for f in range(NF // 2, NF):
    leaf_x5[f] = len(final) * 4
    final += straight(r.randrange(1, 5)) + [I(0, 5, 0, 0, 0x67)]
for at, f, link in fixups:
    final[at] = J((leaf_x5[f] if link == 5 else funcs[f]) - at * 4, link)
assert len(final) <= 16384
with open(sys.argv[2], "w") as o:
    for w in final: o.write("%08x\n" % w)
