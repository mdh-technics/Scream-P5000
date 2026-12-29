#!/bin/bash
# run.sh [--port 8081] [--host 127.0.0.1] [--ctx N] [--alias muse-glimmer-1.5]
# Starts Meta's Muse Glimmer 1.5 30B INT4/Q4_K on two Quadro P5000 16 GB with engine-mg.
# Default model directory: /mnt/ext_data/development/strata/models/p5000-m5n-mg/mg
# Stop with Ctrl+C. Extra arguments are passed to serve/mg_server.py.
# Environment overrides: MG_MODEL_DIR, MG_MODEL, MG_DRAFTER (empty disables),
# MG_MMPROJ (empty disables), MG_BIN, MG_TOK, PY.
set -euo pipefail
say() { echo "run.sh: $*"; }
die() { echo "run.sh: $*" >&2; exit 1; }

ROOT=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$ROOT/.." && pwd)
MODEL_DIR=${MG_MODEL_DIR:-/mnt/ext_data/development/strata/models/p5000-m5n-mg/mg}
MODEL=${MG_MODEL:-$MODEL_DIR/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}
DRAFTER=${MG_DRAFTER-$MODEL_DIR/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}
MMPROJ=${MG_MMPROJ-$MODEL_DIR/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf}
ENGINE=${MG_BIN:-$ROOT/build-p5000/mg}
TOK=${MG_TOK:-$REPO/engine-m5n/serve/m5n_tok}
PY=${PY:-python3}

PORT=8081 HOST=127.0.0.1 CTX=262144 ALIAS=muse-glimmer-1.5
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --port) [ $# -ge 2 ] || die "--port PORT"; PORT=$2; shift 2 ;;
    --host) [ $# -ge 2 ] || die "--host ADDRESS"; HOST=$2; shift 2 ;;
    --ctx|-c) [ $# -ge 2 ] || die "--ctx N"; CTX=$2; shift 2 ;;
    --alias) [ $# -ge 2 ] || die "--alias NAME"; ALIAS=$2; shift 2 ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    --) shift; EXTRA+=("$@"); break ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

[ -x "$ENGINE" ] || die "no engine at $ENGINE (build: bash $ROOT/build.sh --p5000)"
[ -x "$TOK" ] || die "no tokenizer at $TOK"
[ -f "$MODEL" ] || die "missing model $MODEL"
if [ -n "$DRAFTER" ] && [ ! -f "$DRAFTER" ]; then
  say "WARNING: no drafter at $DRAFTER; writing works without it"
  DRAFTER=""
fi
if [ -n "$MMPROJ" ] && [ ! -f "$MMPROJ" ]; then
  say "WARNING: no mmproj at $MMPROJ; pictures disabled"
  MMPROJ=""
fi
[ -c /dev/nvidia0 ] && [ -c /dev/nvidia1 ] || say "WARNING: no NVIDIA device nodes; the engine needs both P5000 cards"
"$PY" -c 'import gguf, jinja2' 2>/dev/null || die "no gguf/jinja2 in $PY (install: python3 -m pip install --user --break-system-packages gguf)"

if ! "$PY" - "$HOST" "$PORT" <<'PY'
import socket, sys
host, port = sys.argv[1], int(sys.argv[2])
target = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
s = socket.socket()
s.settimeout(0.5)
try:
    busy = s.connect_ex((target, port)) == 0
except OSError:
    busy = False
finally:
    s.close()
sys.exit(1 if busy else 0)
PY
then
  die "port $PORT on $HOST is already in use; choose another with --port N"
fi

ARGS=(--model "$MODEL" --alias "$ALIAS" --host "$HOST" --port "$PORT" -c "$CTX")
[ -z "$DRAFTER" ] || ARGS+=(--drafter "$DRAFTER")
[ -z "$MMPROJ" ] || ARGS+=(--mmproj "$MMPROJ")
[ ${#EXTRA[@]} -eq 0 ] || ARGS+=("${EXTRA[@]}")

say "Muse Glimmer 1.5 on http://$HOST:$PORT (ctx $CTX, engine-mg P5000 build)"
say "model: $MODEL"
[ -z "$DRAFTER" ] || say "drafter: $DRAFTER"
[ -z "$MMPROJ" ] || say "mmproj: $MMPROJ"
say "Ctrl+C stops server, engine, tokenizer and picture encoder"
exec env PY="$PY" MG_BIN="$ENGINE" MG_TOK="$TOK" bash "$ROOT/serve/run_server.sh" "${ARGS[@]}"
