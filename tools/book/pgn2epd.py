#!/usr/bin/env python3
# Extract the positions of PGN games into an EPD book, to replay games from every ply.
import argparse
import io
import logging
import math
import multiprocessing
import os
import re
import signal
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from itertools import islice
from pathlib import Path

import chess.engine
import chess.pgn
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import chess_engine as engine

CHUNK_SIZE = 4 << 20  # bytes of PGN per worker task
MAX_WINDOWS_JOBS = 61  # ProcessPoolExecutor limit on Windows

CHANCES_SLOPE = 0.00368208  # winning chances: 2 / (1 + exp(-slope * cp)) - 1
CHANCES_CAP_CP = 1000
MATE_BLUNDER_CP = 700  # mate given up for less, or walked into from more than minus this
MATE_SCORE_CP = 100_000
CONFIRM_EVALS = 3  # own evals after the move that can confirm a drop

EVAL_TOKEN = r"(?:[+-]?M\d+|[+-]\d+(?:\.\d+)?|\d+\.\d+)"
# "<eval>/<depth> <time>", mover POV
CUTECHESS_EVAL_RE = re.compile(
    rf"(?P<eval>{EVAL_TOKEN})/(?P<depth>\d+)(?:\s+\d+(?:\.\d+)?\s*(?:ms|s)?)?\s*\}}?\s*$"
)
# "<eval> d=<depth> <time>", white POV
D_KEY_EVAL_RE = re.compile(
    rf"(?<![^\s])(?P<eval>{EVAL_TOKEN})\s+d=(?P<depth>\d+)(?:\s+\d+(?:\.\d+)?\s*(?:ms|s))?\s*\}}?\s*$"
)


def full_fen(state, board):
    return f"{engine.epd_native(state)} {board.halfmove_clock} {board.fullmove_number}"


def positions(game, step, stop=None):
    """Every step-th position, up to the stop-th move if given."""
    board = game.board()
    state = engine.BoardState(board)
    ply = 0
    for i, node in enumerate(game.mainline()):
        if i == stop:
            return
        if not node.comment.startswith("book"):
            if ply % step == 0:
                yield full_fen(state, board)
            ply += 1
        if not node.move:
            return  # positions after a null move are not from real play
        board.push(node.move)
        state.apply(node.move)
    if ply % step == 0 and not board.is_game_over():
        yield full_fen(state, board)


def parse_eval(comment, mover):
    """Score from a move comment; None if missing or at depth <= 1."""
    comment = comment.split(",", 1)[0]  # the score comes first
    if m := CUTECHESS_EVAL_RE.search(comment):
        pov = mover
    elif m := D_KEY_EVAL_RE.search(comment):
        pov = chess.WHITE
    else:
        return None
    token = m["eval"]
    if int(m["depth"]) <= 1:
        return None
    if "M" in token:
        if not (mate := int(token.replace("M", ""))):
            return None
        score = chess.engine.Mate(mate)
    else:
        score = chess.engine.Cp(round(float(token) * (100 if "." in token else 1)))
    return chess.engine.PovScore(score, pov)


def cp(score, mover, mate_score=MATE_SCORE_CP):
    return score.pov(mover).score(mate_score=mate_score)


def winning_chances(score, mover):
    x = max(-CHANCES_CAP_CP, min(CHANCES_CAP_CP, cp(score, mover, CHANCES_CAP_CP)))
    return 2 / (1 + math.exp(-CHANCES_SLOPE * x)) - 1


def mate_sign(score, mover):
    pov = score.pov(mover)
    if not pov.is_mate():
        return 0
    return 1 if pov > chess.engine.Cp(0) else -1


def is_blunder(before, after, mover, drop):
    had, has = mate_sign(before, mover), mate_sign(after, mover)
    if had > 0 and has <= 0:
        return cp(after, mover) < MATE_BLUNDER_CP
    if has < 0 and had >= 0:
        return cp(before, mover) > -MATE_BLUNDER_CP
    return winning_chances(before, mover) - winning_chances(after, mover) > drop


def scan(game):
    """Per mainline move: mover, forced, score and repetition."""
    board = game.board()
    movers, forced, scores, repeats = [], [], [], []
    for node in game.mainline():
        if not node.move:
            break
        movers.append(board.turn)
        forced.append(len(list(islice(board.legal_moves, 2))) == 1)
        scores.append(None if forced[-1] or node.comment.startswith("book") else parse_eval(node.comment, board.turn))
        board.push(node.move)
        repeats.append(board.is_repetition(2))
    return movers, forced, scores, repeats


def blunder_plies(movers, forced, scores, repeats, drop, max_deficit):
    """Mainline indices of the confirmed blunders."""
    for k in range(1, len(scores) - 1):
        mover, before, after, own = movers[k], scores[k - 1], scores[k + 1], scores[k]
        if forced[k + 1] and k + 3 < len(scores):
            after = scores[k + 3]
        if repeats[k] or repeats[k + 1] or before is None or after is None or own is None:
            continue
        if cp(before, mover) < -max_deficit:
            continue
        if not is_blunder(before, after, mover, drop):
            continue
        # walking into mate needs no confirmation
        own_later = [s for s in scores[k + 2 : k + 2 + 2 * CONFIRM_EVALS : 2] if s is not None]
        if mate_sign(after, mover) < 0 or any(is_blunder(own, s, mover, drop) for s in own_later):
            yield k


def blunder_positions(game, drop, max_deficit):
    """Positions one ply before, at and after each blunder."""
    keep = {i for k in blunder_plies(*scan(game), drop, max_deficit) for i in range(k - 1, k + 2)}
    if not keep:
        return
    last = max(keep)
    board = game.board()
    state = engine.BoardState(board)
    for i, node in enumerate(game.mainline()):
        if i in keep:
            yield full_fen(state, board)
        if i == last:
            return
        board.push(node.move)
        state.apply(node.move)


def first_blunder(game, drop, max_deficit):
    return next(blunder_plies(*scan(game), drop, max_deficit), None)


def game_offset(f, pos):
    """Offset of the first game that starts after pos (or EOF)."""
    f.seek(pos)
    f.readline()  # skip the partial line
    while True:
        offset = f.tell()
        line = f.readline()
        if not line or line.startswith(b"[Event "):
            return offset


def split_pgn(path):
    """Split a PGN file into (path, start, end) chunks of whole games."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        offsets = sorted({0, size} | {game_offset(f, pos) for pos in range(CHUNK_SIZE, size, CHUNK_SIZE)})
    return [(path, start, end) for start, end in zip(offsets, offsets[1:])]


def read_file(extract, find_cut, chunk):
    path, start, end = chunk
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(end - start)
    fens = []
    errors = []
    cuts = []
    with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8", errors="replace", newline=None) as f:
        while True:
            offset = start + f.tell()
            game = chess.pgn.read_game(f)
            if game is None:
                break
            if game.errors:
                errors.append(f"{path}:{offset}: {'; '.join(map(str, game.errors))}")
            elif find_cut and (stop := find_cut(game)) is not None:
                cuts.append(f"{path}:{offset}: blunder at ply {stop + 1}")
                fens.extend(extract(game, stop=stop))
            else:
                fens.extend(extract(game))
    return fens, errors, cuts


def init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the main process handles Ctrl+C
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    logging.getLogger("chess.pgn").setLevel(logging.CRITICAL)  # read_file reports bad games


def interrupt(signum, frame):
    raise KeyboardInterrupt


def find_pgns(paths):
    for path in map(Path, paths):
        if path.is_dir():
            yield from sorted(p for p in path.rglob("*") if p.suffix.lower() == ".pgn" and p.is_file())
        else:
            yield path


def fail(parser, error):
    logging.error(error)
    sys.exit(f"{parser.prog}: error: {error}")


def main():
    max_jobs = MAX_WINDOWS_JOBS if sys.platform == "win32" else math.inf
    jobs = max(1, min((os.cpu_count() or 1) // 2, max_jobs))

    parser = argparse.ArgumentParser(description="Extract positions from PGN games into an EPD book")
    parser.add_argument("paths", nargs="+", help="PGN files or folders (symlinked folders are skipped)")
    parser.add_argument("-o", "--output", required=True, help="EPD output file")
    parser.add_argument("-s", "--step", type=int, help="keep every Nth ply of each game (default: 1)")
    parser.add_argument("-b", "--blunders", action="store_true", help="keep only the positions around blunders")
    parser.add_argument("--cut-blunders", action="store_true", help="stop each game before its first blunder")
    parser.add_argument("--drop", type=float, default=0.3, help="blunder drop in winning chances (default: 0.3)")
    parser.add_argument("--max-deficit", type=int, default=300, help="skip moves made from below -N cp (default: 300)")
    parser.add_argument("-j", "--jobs", type=int, default=jobs, help="worker processes (default: half the cores)")
    parser.add_argument("--log", help="log file (default: OUTPUT.log)")
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, interrupt)

    if args.step is None:
        args.step = 1
    elif args.blunders:
        parser.error("--blunders cannot be combined with --step")
    if args.blunders and args.cut_blunders:
        parser.error("--blunders cannot be combined with --cut-blunders")
    if args.jobs < 1:
        parser.error("jobs must be >= 1")
    if args.jobs > max_jobs:
        parser.error(f"jobs must be <= {max_jobs}")
    if args.step < 1:
        parser.error("step must be >= 1")
    if args.blunders:
        extract = partial(blunder_positions, drop=args.drop, max_deficit=args.max_deficit)
    else:
        extract = partial(positions, step=args.step)
    find_cut = partial(first_blunder, drop=args.drop, max_deficit=args.max_deficit) if args.cut_blunders else None
    if args.log is None:
        args.log = f"{args.output}.log"

    missing = [path for path in args.paths if not Path(path).exists()]
    if missing:
        parser.error(f'not found: {", ".join(missing)}')

    try:
        logging.basicConfig(
            filename=args.log,
            filemode="w",
            encoding="utf-8",
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
        )
    except OSError as e:
        parser.error(e)
    logging.info(" ".join(sys.argv))

    print("scanning for PGN files", file=sys.stderr)
    pgns = list(find_pgns(args.paths))
    if not pgns:
        parser.error("no PGN files found")
    folders = Counter(path.parent for path in pgns)
    for folder, count in sorted(folders.items()):
        print(f"{folder}: {count:,} PGN files", file=sys.stderr)
    print(f"found {len(pgns):,} PGN files in {len(folders):,} folders", file=sys.stderr)

    seen = set()
    total = 0
    bad_games = 0
    cut_games = 0
    tmp = f"{args.output}.tmp"  # a failed run must not leave a partial book
    pool = ProcessPoolExecutor(args.jobs, initializer=init_worker)
    try:
        chunks = [chunk for path in pgns for chunk in split_pgn(path)]
        with open(tmp, "w") as out:
            results = pool.map(partial(read_file, extract, find_cut), chunks)
            with tqdm(results, total=len(chunks), unit="chunk", dynamic_ncols=True) as progress:
                for fens, errors, cuts in progress:
                    total += len(fens)
                    bad_games += len(errors)
                    cut_games += len(cuts)
                    for message in errors:
                        logging.warning(message)
                        progress.write(message, file=sys.stderr)
                    for message in cuts:
                        logging.info(message)
                    for fen in fens:
                        key = " ".join(fen.split()[:4])  # ignore move counters
                        if key not in seen:
                            seen.add(key)
                            out.write(fen + "\n")
                    progress.set_postfix(positions=f"{total:,}", unique=f"{len(seen):,}", bad=bad_games, refresh=False)
        if seen:
            os.replace(tmp, args.output)
    except (OSError, BrokenProcessPool) as e:
        fail(parser, e)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        for worker in multiprocessing.active_children():  # don't wait for chunks in progress
            worker.terminate()
        Path(tmp).unlink(missing_ok=True)

    if not seen:
        fail(parser, "no positions found")

    summary = f"{len(pgns)} files, {total} positions, {len(seen)} unique -> {args.output}"
    logging.info(summary)
    print(summary)
    if args.cut_blunders:
        cut = f"cut {cut_games} games at their first blunder"
        logging.info(cut)
        print(cut, file=sys.stderr)
    if bad_games:
        skipped = f"skipped {bad_games} bad games"
        logging.info(skipped)
        print(skipped, file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        sys.exit(130)
