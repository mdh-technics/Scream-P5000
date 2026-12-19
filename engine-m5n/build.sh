#!/bin/bash
# build.sh [--p5000] [OUT] : build engine-m5n (Mistral 5 Nano on two P100s, or on two Quadro P5000s with --p5000) with nvcc.
#   bash engine-m5n/build.sh                # sm_60, engine-m5n/m5n (the P100 build, unchanged)
#   ARCH=sm_61 bash engine-m5n/build.sh     # Titan Xp and other GP102 / GP104 cards (README.md, "Other cards")
#   bash engine-m5n/build.sh --p5000        # sm_61 (M5N_ARCH=61), engine-m5n/build-p5000/m5n
# The engine knows what it was built for: only an sm_60 build reads prompts in FP16 by default (serve/run_server.sh).
# The m5n kernels already compute in f32 throughout (f16 only for K/V storage, cublasSgemm for the dense prompt GEMMs), so
# the P5000 build differs only in the target arch and the output directory.
# Guarded like q4e's gradi.sh: no build under 30 GiB free RAM, and nvcc stops when MemAvailable falls under 20 GiB.
#
# The sm_60 build runs engine-mg/tools/sassfix.py between ptxas and fatbinary: it takes the register bank conflicts out of the FP16
# read's products (the same instructions, other register numbers; read back and compared), so the results keep every bit. A few minutes
# more the first time (the plans are kept in ~/.cache/sassfix). M5N_SASSFIX=0, or no python3: plain nvcc. SASSFIX=FILE: the tool's place.
set -u
D=$(cd "$(dirname "$0")" && pwd)
P5000=0
if [ "${1:-}" = "--p5000" ]; then P5000=1; shift; fi
if [ "$P5000" = 1 ]; then OUT=${1:-$D/build-p5000/m5n}; else OUT=${1:-$D/m5n}; fi
if [ "$P5000" = 1 ]; then ARCH=sm_61; fi
mkdir -p "$(dirname "$OUT")"
avail() { awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo; }
[ "$(avail)" -lt 30 ] && { echo "build: only $(avail) GiB free, no build"; exit 1; }
CXX=${CXX:-g++-13}; PY=${PY:-python3}
ARCH=${ARCH:-sm_60}
[[ "$ARCH" =~ ^sm_[0-9]+$ ]] || { echo "build: ARCH=$ARCH: sm_60 (the default) or sm_61"; exit 1; }
FIX=${SASSFIX:-$D/../engine-mg/tools/sassfix.py}
if [ "$ARCH" != sm_60 ] || [ "${M5N_SASSFIX:-1}" = 0 ] || [ ! -f "$FIX" ] || ! command -v "$PY" > /dev/null; then FIX=; fi
W=$(mktemp -d "${TMPDIR:-/tmp}/m5nbuild.XXXXXX"); trap 'rm -rf "$W"' EXIT
F="-O3 -std=c++17 -arch=$ARCH -DM5N_ARCH=${ARCH#sm_} -ccbin $CXX -diag-suppress 177 -lineinfo ${M5N_NVFLAGS:-}"
steps() {
  set -e
  if [ -z "$FIX" ]; then
    nvcc $F -c -o "$W/m5n.o" "$D/src/m5n.cu"
  else   # nvcc's own steps with one more behind ptxas
    mkdir -p "$W/k"; cd "$W/k"
    nvcc $F --keep --keep-dir "$W/k" --dryrun -c -o "$W/m5n.o" "$D/src/m5n.cu" 2>&1 | sed -n 's/^#\$ //p' > "$W/steps.sh"
    awk -v py="$PY" -v fix="$FIX" -v names="${M5N_SASSFIX_KERNELS:-k_hgc,k_hg3,k_moe_up64,k_moe_half2}" '
      /^[A-Za-z_][A-Za-z_0-9]*=/ { p = index($0, "="); v = substr($0, p + 1); gsub(/"/, "\\\"", v); print "export " substr($0, 1, p) "\"" v "\""; next }
      { print $0 " || exit 1" }
      /(^|[ \/"])ptxas / { if (match($0, /-o "[^"]+\.cubin"/)) { c = substr($0, RSTART + 4, RLENGTH - 5); print py " \"" fix "\" \"" c "\" \"" c ".fix\" " names " && mv \"" c ".fix\" \"" c "\" || exit 1" } }
    ' "$W/steps.sh" > "$W/steps2.sh"
    grep -q "$FIX" "$W/steps2.sh" || { echo "error: no ptxas step found for sassfix (M5N_SASSFIX=0 builds without it)"; exit 1; }
    SASSFIX_QUIET=1 SASSFIX_CACHE="${SASSFIX_CACHE:-$HOME/.cache/sassfix}" bash "$W/steps2.sh"
  fi
  nvcc $F -c -o "$W/gguf_min.o" "$D/src/gguf_min.cpp"
  nvcc $F -c -o "$W/q4e_serve.o" "$D/src/q4e_serve.cpp"
  nvcc -arch="$ARCH" -ccbin "$CXX" -o "$OUT.new" "$W/m5n.o" "$W/gguf_min.o" "$W/q4e_serve.o" -lcublas
}
rm -f "$OUT.new"
(renice -n 5 $BASHPID > /dev/null; steps > "$OUT.log" 2>&1) &
P=$!
while kill -0 $P 2>/dev/null; do
  if [ "$(avail)" -lt 20 ]; then echo "build: RAM low ($(avail) GiB), stopped"; pkill -P $P; kill $P; exit 1; fi
  sleep 2
done
wait $P || echo "build: failed, see $OUT.log"
grep -iE "error|warning|CHECK" "$OUT.log" | head -30
grep "^sassfix.*HFMA2" "$OUT.log" | awk '{a += $(NF-2); b += $NF; n++} END {if (n) print "sassfix: " n " kernels, bank conflicts " a " -> " b}'
[ -x "$OUT.new" ] && mv "$OUT.new" "$OUT" && echo "build: $OUT ($ARCH)"
