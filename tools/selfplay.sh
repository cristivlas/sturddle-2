#!/usr/bin/env bash
#
# Self-play data generation under fastchess: ENGINE vs itself (default: sturddle).
# Sturddle-specific options are passed only if the engine's filename has "sturddle".
# Optionally pinned to a single NUMA node via numactl.
#
set -euo pipefail

ROOT=$(dirname "$(dirname "$(realpath "$0")")")

FASTCHESS=${FASTCHESS:-$HOME/Projects/fastchess/fastchess}
ENGINE=${ENGINE:-$ROOT/dist/sturddle-2.8.0-Linux-x86_64}
TB=${TB:-$HOME/Projects/syzygy/3-4-5}
BOOK=${BOOK:-}
HASH=${HASH:-256}
THREADS=${THREADS:-1}
DEPTH=${DEPTH:-16}
PLIES=${PLIES:-2}
OUTDIR=${OUTDIR:-$ROOT/train-data}
LOG_DIR=${LOG_DIR:-}
EXT_PLIES=${EXT_PLIES:-0}
EXT_DEPTH=${EXT_DEPTH:-35}
GAMES_DEFAULT=1000000

die() { printf 'error: %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<USAGE
Usage: ${0##*/} [options] [games]

  [games]                number of games (default: $GAMES_DEFAULT; with --ext-plies, the book's line count)

Options:
  -N, --node <n>         pin CPU and memory to NUMA node <n> via numactl. Omit to run unpinned on the whole machine.
  -j, --concurrency <n>  concurrent games. Default: CPUs on the node when --node is given, else all CPUs available to
                         this process, divided by THREADS. More than that is an error.
  -b, --book <path>      opening book (required)
  -f, --format <fmt>     book format: epd or pgn. Default: inferred from the book's extension.
  -p, --plies <n>        plies to take from each PGN opening (default: $PLIES)
  -d, --depth <n>        search depth (default: $DEPTH)
  -a, --adjudicate       end games early by resignation, draw and tablebase adjudication.
                         Default: off, to keep more endgame positions.
  --ext-plies <n>        search the first <n> plies at --ext-depth (Sturddle, EPD book only; default: 0)
  --ext-depth <n>        depth of the ext plies (default: $EXT_DEPTH)
  -l, --log-dir <dir>    keep Sturddle engine logs in <dir>, created if missing. Default: no engine logs.
  -n, --dry-run          print the command line and exit; no run, no files written
  -h, --help             this text

Env overrides:
  FASTCHESS ENGINE TB BOOK BOOK_FORMAT PLIES HASH THREADS DEPTH EXT_PLIES EXT_DEPTH CONCURRENCY OUTDIR LOG_DIR SEED

Examples:
  ${0##*/} -b book.epd                       # unpinned, 1M games, all CPUs
  ${0##*/} -b book.epd --node 0              # pinned to node 0
  ${0##*/} -b book.epd --node 1 250000
  ${0##*/} -b books/8moves.pgn -p 16
  ${0##*/} -b book.epd -j 8 --dry-run
  ${0##*/} -b book.epd --adjudicate
  ${0##*/} -b blunders.epd --ext-plies 1
USAGE
}

DRY_RUN=0
ADJUDICATE=0
NODE=
POSITIONAL=()
while (( $# )); do
    case $1 in
        -h|--help)         usage; exit 0 ;;
        -n|--dry-run)      DRY_RUN=1 ;;
        -a|--adjudicate)   ADJUDICATE=1 ;;
        -N|--node)         [[ ${2:-} ]] || die "--node needs a value"; NODE=$2; shift ;;
        --node=*)          NODE=${1#*=} ;;
        -j|--concurrency)  [[ ${2:-} ]] || die "--concurrency needs a value"; CONCURRENCY=$2; shift ;;
        --concurrency=*)   CONCURRENCY=${1#*=} ;;
        -b|--book)         [[ ${2:-} ]] || die "--book needs a value"; BOOK=$2; shift ;;
        --book=*)          BOOK=${1#*=} ;;
        -f|--format)       [[ ${2:-} ]] || die "--format needs a value"; BOOK_FORMAT=$2; shift ;;
        --format=*)        BOOK_FORMAT=${1#*=} ;;
        -p|--plies)        [[ ${2:-} ]] || die "--plies needs a value"; PLIES=$2; shift ;;
        --plies=*)         PLIES=${1#*=} ;;
        -d|--depth)        [[ ${2:-} ]] || die "--depth needs a value"; DEPTH=$2; shift ;;
        --depth=*)         DEPTH=${1#*=} ;;
        --ext-plies)       [[ ${2:-} ]] || die "--ext-plies needs a value"; EXT_PLIES=$2; shift ;;
        --ext-plies=*)     EXT_PLIES=${1#*=} ;;
        --ext-depth)       [[ ${2:-} ]] || die "--ext-depth needs a value"; EXT_DEPTH=$2; shift ;;
        --ext-depth=*)     EXT_DEPTH=${1#*=} ;;
        -l|--log-dir)      [[ ${2:-} ]] || die "--log-dir needs a value"; LOG_DIR=$2; shift ;;
        --log-dir=*)       LOG_DIR=${1#*=} ;;
        --)                shift; POSITIONAL+=("$@"); break ;;
        -*)                die "unknown option '$1' (try --help)" ;;
        *)                 POSITIONAL+=("$1") ;;
    esac
    shift
done
set -- "${POSITIONAL[@]+"${POSITIONAL[@]}"}"

(( $# <= 1 )) || die "too many arguments (try --help)"
GAMES=${1:-}
[[ -z $GAMES || $GAMES =~ ^[0-9]+$ ]] || die "games must be an integer, got '$GAMES'"

[[ $PLIES =~ ^[0-9]+$ ]] || die "plies must be an integer, got '$PLIES'"
(( PLIES >= 1 )) || die "plies must be >= 1"

[[ $HASH =~ ^[1-9][0-9]*$ ]] || die "hash must be a positive integer, got '$HASH'"
[[ $DEPTH =~ ^[1-9][0-9]*$ ]] || die "depth must be a positive integer, got '$DEPTH'"
[[ $EXT_PLIES =~ ^[0-9]+$ ]] || die "ext plies must be an integer, got '$EXT_PLIES'"
[[ $EXT_DEPTH =~ ^[1-9][0-9]*$ ]] || die "ext depth must be a positive integer, got '$EXT_DEPTH'"

USE_NUMA=0
[[ -n $NODE ]] && USE_NUMA=1

[[ -n $BOOK ]] || die "no opening book (pass --book or set BOOK)"
[[ -r $BOOK ]] || die "opening book not readable at $BOOK"

if [[ -z ${BOOK_FORMAT:-} ]]; then
    case ${BOOK,,} in
        *.epd) BOOK_FORMAT=epd ;;
        *.pgn) BOOK_FORMAT=pgn ;;
        *) die "cannot infer book format from '${BOOK##*/}'; pass --format epd|pgn" ;;
    esac
fi
case $BOOK_FORMAT in
    epd|pgn) ;;
    *) die "book format must be epd or pgn, got '$BOOK_FORMAT'" ;;
esac

[[ -x $FASTCHESS ]] || die "fastchess not executable at $FASTCHESS"
[[ -x $ENGINE    ]] || die "engine not executable at $ENGINE"
[[ -d $TB        ]] || die "tablebase dir not found at $TB"
compgen -G "$TB/*.rtbw" >/dev/null || die "no .rtbw files in $TB"

ENGINE_NAME=${ENGINE##*/}
DEV_MODE=
EXT_OPTS=()
if (( EXT_PLIES )); then
    # plies are counted from the FEN; PGN books send startpos
    [[ $BOOK_FORMAT == epd ]] || die "--ext-plies needs an EPD book"
    [[ $ENGINE_NAME == *sturddle* ]] || die "--ext-plies needs a Sturddle engine"
    # fastchess ignores unknown or out of range options
    EXT_MAX=$("$ENGINE" --dev-mode -l /dev/null <<< uci | awk '$3 == "ExtPlies" {print $NF}')
    [[ -n $EXT_MAX ]] || die "$ENGINE_NAME has no ExtPlies option"
    (( EXT_PLIES <= EXT_MAX && EXT_DEPTH <= EXT_MAX )) || die "--ext-plies and --ext-depth must be <= $EXT_MAX"
    # fastchess wraps around the book, replaying identical games
    [[ -n $GAMES ]] || GAMES=$(grep -c . "$BOOK") || die "no positions in $BOOK"
    DEV_MODE="--dev-mode "
    EXT_OPTS=(option.ExtPlies="$EXT_PLIES" option.ExtDepth="$EXT_DEPTH")
fi
GAMES=${GAMES:-$GAMES_DEFAULT}

if (( USE_NUMA )); then
    [[ $NODE =~ ^[0-9]+$ ]] || die "NUMA node must be an integer, got '$NODE'"
    command -v numactl >/dev/null || die "numactl not installed (omit --node to run unpinned)"

    AVAIL_NODES=$(numactl --hardware | awk '/^available:/ {print $2}')
    (( NODE < AVAIL_NODES )) || die "node $NODE out of range (system has $AVAIL_NODES node(s))"

    mapfile -t NODE_CPUS < <(numactl --hardware | awk -v n="$NODE" '$1=="node" && $2==n && $3=="cpus:" {for(i=4;i<=NF;i++) print $i}')
    MAX_CPU=${#NODE_CPUS[@]}
    (( MAX_CPU > 0 )) || die "could not determine CPU list for node $NODE"

    # --membind can't spill to other nodes, overcommitting gets OOM-killed
    # free plus inactive page cache, which the kernel reclaims on demand
    NODE_MEMINFO=/sys/devices/system/node/node$NODE/meminfo
    [[ -r $NODE_MEMINFO ]] || die "cannot read $NODE_MEMINFO"
    FREE_MB=$(awk '$3=="MemFree:" || $3=="Inactive(file):" {kb+=$4} END {print int(kb/1024)}' "$NODE_MEMINFO")
    WHERE="node $NODE"
else
    MAX_CPU=$(nproc)                            # respects taskset/cgroup affinity
    FREE_MB=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
    WHERE="unpinned"
fi

[[ $THREADS =~ ^[1-9][0-9]*$ ]] || die "threads must be a positive integer, got '$THREADS'"
(( THREADS <= MAX_CPU )) || die "threads $THREADS exceeds $MAX_CPU available CPU(s) ($WHERE)"

CONCURRENCY=${CONCURRENCY:-$(( MAX_CPU / THREADS ))}
[[ $CONCURRENCY =~ ^[1-9][0-9]*$ ]] || die "concurrency must be a positive integer, got '$CONCURRENCY'"
(( CONCURRENCY * THREADS <= MAX_CPU )) || die "concurrency $CONCURRENCY x $THREADS thread(s) exceeds $MAX_CPU available CPU(s) ($WHERE)"

WANT_MB=$(( HASH * 2 * CONCURRENCY ))           # two engines per game
if [[ -n ${FREE_MB:-} ]] && (( WANT_MB > FREE_MB * 85 / 100 )); then
    die "want ${WANT_MB}MB of hash ($HASH x 2 x $CONCURRENCY) but $WHERE allows $(( FREE_MB * 85 / 100 ))MB (85% of ${FREE_MB}MB available)"
fi

GUID=$(cat /proc/sys/kernel/random/uuid)
SEED=${SEED:-$(( (RANDOM << 15 | RANDOM) & 0x7fffffff ))}
PGN="$OUTDIR/train-data-$GUID.pgn"
LOG="$OUTDIR/train-data-$GUID.log"
CONFIG="$OUTDIR/train-data-$GUID.json"

ENGINE_OPTS=()
ENGINE_LOG="-l /dev/null"
[[ -n $LOG_DIR ]] && ENGINE_LOG="-s -l '$LOG_DIR/sturddle.log'"
[[ $ENGINE_NAME == *sturddle* ]] && ENGINE_OPTS=(args="$DEV_MODE$ENGINE_LOG" option.OwnBook=true option.BestBookMove=false "${EXT_OPTS[@]+"${EXT_OPTS[@]}"}")

ADJUDICATE_OPTS=()
(( ADJUDICATE )) && ADJUDICATE_OPTS=(-resign movecount=10 score=700 twosided=true -draw movenumber=40 movecount=8 score=10 -tb "$TB" -tbadjudicate BOTH)

CMD=()
(( USE_NUMA )) && CMD+=(numactl --cpunodebind="$NODE" --membind="$NODE" --)
CMD+=("$FASTCHESS"
    -engine cmd="$ENGINE" name="$ENGINE_NAME-w" "${ENGINE_OPTS[@]+"${ENGINE_OPTS[@]}"}"
    -engine cmd="$ENGINE" name="$ENGINE_NAME-b" "${ENGINE_OPTS[@]+"${ENGINE_OPTS[@]}"}"
    -each proto=uci tc=inf depth="$DEPTH" option.Threads="$THREADS" option.Hash="$HASH" option.SyzygyPath="$TB"
    -rounds "$GAMES" -games 1 -repeat 1 -concurrency "$CONCURRENCY"
    -openings file="$BOOK" format="$BOOK_FORMAT" order=random plies="$PLIES"
    -srand "$SEED"
    "${ADJUDICATE_OPTS[@]+"${ADJUDICATE_OPTS[@]}"}"
    -recover
    -pgnout file="$PGN"
    -log file="$LOG" level=warn
    -config outname="$CONFIG"
)

echo "$WHERE ($MAX_CPU cpus) | concurrency $CONCURRENCY x $THREADS thread(s) | $GAMES games | seed $SEED"
echo "book ${BOOK##*/} ($BOOK_FORMAT, $PLIES plies)"
(( EXT_PLIES )) && echo "ext: first $EXT_PLIES plies at depth $EXT_DEPTH"
echo "-> $PGN"

if (( DRY_RUN )); then
    printf 'dry run, nothing written:\n'
    printf '%q ' "${CMD[@]}"; printf '\n'
    exit 0
fi

mkdir -p "$OUTDIR" ${LOG_DIR:+"$LOG_DIR"}
exec "${CMD[@]}"
