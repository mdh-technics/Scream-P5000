#!/bin/bash
# build.sh [--p5000] [OUT] : build engine-mg (Muse Glimmer 1.5 on two P100s, or on two Quadro P5000s with --p5000) with nvcc.
#   bash engine-mg/build.sh                 # sm_60, engine-mg/mg (the P100 build, unchanged)
#   bash engine-mg/build.sh --p5000         # sm_61 (MG_ARCH=61, f32 paths), engine-mg/build-p5000/mg
# Guarded like q4e's gradi.sh: no build under 30 GiB free RAM, and nvcc stops when MemAvailable falls under 20 GiB.
# After ptxas, tools/sassfix.py takes the register bank conflicts out of the hot kernels (the same instructions, other register numbers; read
# back and compared): nvcc's own steps (--dryrun) with one more between ptxas and fatbinary. MG_SASSFIX=0: plain nvcc.
# Only reading's product and attention: +4 % reading at 185 W (22 Dec 2026); the writing kernels gained nothing.
set -u
D=$(cd "$(dirname "$0")" && pwd)
P5000=0
if [ "${1:-}" = "--p5000" ]; then P5000=1; shift; fi
if [ "$P5000" = 1 ]; then OUT=${1:-$D/build-p5000/mg}; else OUT=${1:-$D/mg}; fi
ARCH=sm_60; ARCHDEF=()
if [ "$P5000" = 1 ]; then ARCH=sm_61; ARCHDEF=(-DMG_ARCH=61); fi
mkdir -p "$(dirname "$OUT")"
avail() { awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo; }
[ "$(avail)" -lt 30 ] && { echo "build: only $(avail) GiB free, no build"; exit 1; }
CXX=${CXX:-g++-13}; PY=${PY:-python3}
W=$(mktemp -d "${TMPDIR:-/tmp}/mgbuild.XXXXXX"); trap 'rm -rf "$W"' EXIT
F="-O3 -std=c++17 -arch=$ARCH ${ARCHDEF[*]} -ccbin $CXX -diag-suppress 177 -lineinfo -I$D/src"
steps() {
  set -e
  $CXX -O3 -std=c++17 -I"$D/src" -c "$D/src/gguf_min.cpp" -o "$W/gguf.o"
  $CXX -O3 -std=c++17 -I"$D/src" -c "$D/src/q4e_serve.cpp" -o "$W/serve.o"
  if [ "${MG_SASSFIX:-1}" = 0 ]; then
    nvcc $F -c -o "$W/mg.o" "$D/src/mg.cu"
  else
    mkdir -p "$W/k"; cd "$W/k"
    nvcc $F --keep --keep-dir "$W/k" --dryrun -c -o "$W/mg.o" "$D/src/mg.cu" 2>&1 | sed -n 's/^#\$ //p' > "$W/steps.sh"
    awk -v py="$PY" -v fix="$D/tools/sassfix.py" -v names="${MG_SASSFIX_KERNELS:-DenseKTILb1,k_gemm3,k_fa}" '
      /^[A-Za-z_][A-Za-z_0-9]*=/ { p = index($0, "="); v = substr($0, p + 1); gsub(/"/, "\\\"", v); print "export " substr($0, 1, p) "\"" v "\""; next }
      { print $0 " || exit 1" }
      /(^|[ \/"])ptxas / { if (match($0, /-o "[^"]+\.cubin"/)) { c = substr($0, RSTART + 4, RLENGTH - 5); print py " " fix " \"" c "\" \"" c ".fix\" " names " && mv \"" c ".fix\" \"" c "\" || exit 1" } }
    ' "$W/steps.sh" > "$W/steps2.sh"
    grep -q sassfix "$W/steps2.sh" || { echo "error: no ptxas step found for sassfix"; exit 1; }
    SASSFIX_QUIET=1 SASSFIX_CACHE="${SASSFIX_CACHE:-$HOME/.cache/sassfix}" bash "$W/steps2.sh"
  fi
  nvcc -ccbin $CXX -o "$OUT.new" "$W/mg.o" "$W/gguf.o" "$W/serve.o" -lcublas
}
(steps > "$OUT.log" 2>&1) &
P=$!
while kill -0 $P 2>/dev/null; do
  if [ "$(avail)" -lt 20 ]; then echo "build: RAM low ($(avail) GiB), stopped"; pkill -P $P; kill $P; exit 1; fi
  sleep 1
done
wait $P || echo "build: failed, see $OUT.log"
grep -iE "error|warning|CHECK" "$OUT.log" | head -30
grep "^sassfix" "$OUT.log" | awk '{a += $(NF-2); b += $NF; n++} END {if (n) print "sassfix: " n " kernels, bank conflicts " a " -> " b}'
[ -x "$OUT.new" ] && mv "$OUT.new" "$OUT" && echo "build: $OUT"
