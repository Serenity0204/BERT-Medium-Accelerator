#!/bin/bash
# Lockstep CPU equivalence (tb_cpu_eq.v): working tree against a git revision.
# Usage: bash run_cpu_eq.sh [ref-rev] [cycles] [seeds...]
# WORK sets the build directory, SRC the sources under test.
set -e
cd "$(dirname "$0")"
SIM=$(pwd)
S=${SRC:-$SIM/../srcs/sources_1/imports}
REF=${1:-7abe90b}; CYC=${2:-1000000}; shift 2 2>/dev/null || shift $#
W=${WORK:-$SIM/eq_work}
rm -rf "$W"; mkdir -p "$W/ref"
# every module of the reference gets a _ref suffix; SoC and BootROM are left out
git ls-tree --name-only "$REF" ../srcs/sources_1/imports/ | grep -E '\.s?v$' |
    grep -vE '/(SoC|BootROM)\.v$' | while read -r f; do
    b=$(basename "$f"); git show "$REF:./$f" > "$W/ref/${b%.*}_ref.${b##*.}"
done
python3 - "$W/ref" <<'PY'
import glob, re, sys
fs = glob.glob(sys.argv[1] + "/*")
names = set()
for f in fs:
    names |= set(re.findall(r"^[\s\ufeff]*module\s+(\w+)", open(f, encoding="utf-8-sig", errors="replace").read(), re.M))
pat = re.compile(r"(?<![.\w`$])(%s)\b(?=\s*[#(;]|\s+\w+\s*\()" % "|".join(sorted(names)))
for f in fs:
    s = open(f, errors="replace").read()
    open(f, "w").write(pat.sub(lambda m: m.group(1) + "_ref", s))
PY
# which register file the reference has, for tb_cpu_eq.v
RF=; grep -q regs1 "$W/ref/Register_ref.v" && RF=-DREF_RAM
DUT=$(ls "$S"/*.v "$S"/*.sv | grep -vE '/(SoC|BootROM)\.v$')
verilator --binary --timing -Wno-fatal -O3 --x-assign 0 --top-module tb -Mdir "$W/obj" -j 4 \
    +incdir+"$S" +incdir+"$SIM/../srcs/sources_1" -DFWD_CHECK $RF tb_cpu_eq.v "$W"/ref/* $DUT > "$W/build.log" 2>&1 ||
    { grep -m20 -A5 Error "$W/build.log"; exit 1; }
for s in "${@:-1}"; do
    python3 gen_cpu.py "$s" "$W/prog$s.hex"
    "$W/obj/Vtb" +seed=$s +cycles=$CYC +hex="$W/prog$s.hex" > "$W/seed$s.log" &
done
wait
for s in "${@:-1}"; do
    grep -E "^seed=|PASS|FAIL|^ERROR" "$W/seed$s.log" | head -12
    echo "consistency-check messages: $(grep -c MISMATCH "$W/seed$s.log")"
done
