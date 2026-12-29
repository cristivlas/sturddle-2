#!/usr/bin/env python3
# Extract the positions of PGN games into an EPD book, to replay games from every ply.
import argparse
import hashlib
import io
import logging
import math
import multiprocessing
import os
import re
import signal
import sys
import tempfile
import traceback
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing, contextmanager
from functools import partial
from itertools import compress, islice
from pathlib import Path
from typing import NamedTuple

import chess.engine
import chess.pgn
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import chess_engine as engine

CHUNK_SIZE = 4 << 20  # bytes of PGN per worker task
BUCKETS = 128  # files that positions are split into for deduplication
SLOTS = 1 << 27  # hash slots for estimating the unique count
RECORD = np.dtype([("hash", "S16"), ("index", np.int64)])
MAX_WINDOWS_JOBS = 61  # ProcessPoolExecutor limit on Windows

CHANCES_SLOPE = 0.00368208  # winning chances: 2 / (1 + exp(-slope * cp)) - 1
CHANCES_CAP_CP = 1000
MATE_BLUNDER_CP = 700  # mate given up for less, or walked into from more than minus this
MATE_SCORE_CP = 100_000
CONFIRM_EVALS = 3  # own evals after the move that can confirm a drop

# plainly formatted games; python-chess reads the others
SPACE = rb"[ \t]*(?:\r?\n[ \t]*(?=\S))?"  # no blank lines, they end the game
HEADERS_RE = re.compile(rb"(?:\r?\n)*((?:\[[^\n]*\n)+)\r?\n(?=[^\s\[%;])")
SETUP_RE = re.compile(rb"^\[(?:FEN|Variant)\b[^\r\n]*", re.MULTILINE)
FEN_RE = re.compile(rb'\[FEN[ \t]+"([^"]*)"\][ \t]*')
MOVE_RE = re.compile(
    SPACE + rb"(?:\d+\.(?:\.\.)?" + SPACE + rb")?"
    rb"(([KQRBN])?([a-h])?([1-8])?x?([a-h][1-8])(?:=([QRBN]))?|O-O(?:-O)?)"
    rb"[+#]?[!?]{0,2}(?:[ \t]*\$\d+)*(?=[\s{]|\Z)(?:" + SPACE + rb"\{([^{}]*)\})?"
)
END_RE = re.compile(SPACE + rb"(?:1-0|0-1|1/2-1/2|\*)[ \t]*(?:\r?\n[ \t]*(?:\r?\n|\Z)|\Z)")
NEXT_GAME_RE = re.compile(rb"\n\s*\n(?=\[)")
SQUARES = {name.encode(): square for square, name in enumerate(chess.SQUARE_NAMES)}
PROMOTIONS = {b"N": chess.KNIGHT, b"B": chess.BISHOP, b"R": chess.ROOK, b"Q": chess.QUEEN}

EVAL_TOKEN = r"(?:[+-]?M\d+|[+-]\d+(?:\.\d+)?|\d+\.\d+)"
# "<eval>/<depth> <time>", mover POV
CUTECHESS_EVAL_RE = re.compile(
    rf"(?P<eval>{EVAL_TOKEN})/(?P<depth>\d+)(?:\s+\d+(?:\.\d+)?\s*(?:ms|s)?)?\s*\}}?\s*$"
)
# "<eval> d=<depth> <time>", white POV
D_KEY_EVAL_RE = re.compile(
    rf"(?<![^\s])(?P<eval>{EVAL_TOKEN})\s+d=(?P<depth>\d+)(?:\s+\d+(?:\.\d+)?\s*(?:ms|s))?\s*\}}?\s*$"
)


class Game(NamedTuple):
    fens: list
    turns: list  # side to move, forced, repetition; only for finding blunders
    comments: list
    over: bool
    errors: list


class LimitReached(Exception):
    pass


def turn_info(board):
    return board.turn, len(list(islice(board.legal_moves, 2))) == 1, board.is_repetition(2)


class GameBuilder(chess.pgn.GameBuilder):
    """Stops after max_moves mainline moves."""

    def __init__(self, max_moves, blunders):
        super().__init__()
        self.max_moves = max_moves
        self.blunders = blunders
        self.fens = []
        self.turns = []

    def visit_board(self, board):
        if len(self.variation_stack) > 1:
            return
        self.board = board
        self.fens.append(board.fen())
        if self.blunders:
            self.turns.append(turn_info(board))

    def begin_parse_san(self, board, san):
        if len(self.variation_stack) == 1 and len(board.move_stack) >= self.max_moves:
            raise LimitReached


def skip_game(data, pos):
    m = NEXT_GAME_RE.search(data, pos)
    return m.end() if m else len(data)


def read_python_chess(f, data, pos, max_moves, blunders):
    """The game at pos and the offset of the next one; None at EOF."""
    f.seek(pos)
    builder = GameBuilder(max_moves, blunders)
    ended = True
    try:
        if chess.pgn.read_game(f, Visitor=lambda: builder) is None:
            return None
        pos = f.tell()
    except LimitReached:
        ended = False
        pos = skip_game(data, f.tell() - 1)
    if builder.game.errors:
        return Game([], [], [], False, builder.game.errors), pos
    nodes = list(builder.game.mainline())
    count = len(builder.fens)
    over = ended and builder.board.is_game_over()
    for i, node in enumerate(nodes, 1):
        if not node.move:  # positions after a null move are not from real play
            count = i
            over = True
            break
    comments = [node.comment for node in nodes[:count]]
    return Game(builder.fens[:count], builder.turns[:count], comments, over, []), pos


def find_sources(board, piece, to):
    if piece == b"N":
        return board.knights & chess.BB_KNIGHT_ATTACKS[to]
    if piece == b"K":
        return board.kings & chess.BB_KING_ATTACKS[to]
    diagonal = chess.BB_DIAG_ATTACKS[to][chess.BB_DIAG_MASKS[to] & board.occupied]
    if piece == b"B":
        return board.bishops & diagonal
    straight = (
        chess.BB_RANK_ATTACKS[to][chess.BB_RANK_MASKS[to] & board.occupied]
        | chess.BB_FILE_ATTACKS[to][chess.BB_FILE_MASKS[to] & board.occupied]
    )
    if piece == b"R":
        return board.rooks & straight
    return board.queens & (diagonal | straight)


def find_pawn(board, file, to):
    target = chess.BB_SQUARES[to]
    if file:
        if not target & board.occupied_co[not board.turn]:
            return 0  # en passant or illegal
        return board.pawns & chess.BB_PAWN_ATTACKS[not board.turn][to]
    if target & board.occupied:
        return 0
    back, start = (target >> 8, chess.BB_RANK_2) if board.turn else (target << 8, chess.BB_RANK_7)
    if back & board.occupied:
        return board.pawns & back
    return board.pawns & start & (back >> 8 if board.turn else back << 8)


def find_move(board, san, piece, file, rank, target, promotion):
    """Same as board.parse_san(), except that the move may leave the king in check."""
    if target and not (promotion if piece else rank):
        to = SQUARES[target]
        own = board.occupied_co[board.turn]
        if piece:
            sources = 0 if own & chess.BB_SQUARES[to] else find_sources(board, piece, to)
        else:
            sources = find_pawn(board, file, to) if (to // 8 in (0, 7)) == bool(promotion) else 0
        sources &= own
        if file:
            sources &= chess.BB_FILES[file[0] - ord("a")]
        if rank:
            sources &= chess.BB_RANKS[rank[0] - ord("1")]
        if sources and not sources & (sources - 1):
            return chess.Move(chess.msb(sources), to, PROMOTIONS.get(promotion))
    return board.parse_san(san.decode())


class Node:
    __slots__ = ("move", "fen", "turn", "children")

    def __init__(self, move, fen, turn):
        self.move = move
        self.fen = fen
        self.turn = turn
        self.children = {}


class Reader:
    """Fast PGN reader; remembers the lines already played, as games often share them."""

    def __init__(self, max_moves, blunders):
        self.max_moves = max_moves
        self.blunders = blunders
        self.roots = {}

    def node(self, move, board, state):
        fen = f"{engine.epd_native(state)} {board.halfmove_clock} {board.fullmove_number}"
        return Node(move, fen, turn_info(board) if self.blunders else None)

    def root(self, headers):
        """Starting position; None if it takes python-chess to set it up."""
        fen = chess.STARTING_FEN
        if setup := SETUP_RE.findall(headers):
            m = FEN_RE.fullmatch(setup[0])
            if len(setup) > 1 or not m:
                return None
            fen = m[1].decode()
        if fen not in self.roots:
            board = chess.Board(fen)
            if not board.is_valid():
                return None
            self.roots[fen] = board, self.node(None, board, engine.BoardState(board))
        return self.roots[fen]

    def read(self, data, pos):
        """The game at pos and the offset of the next one; None if python-chess should read it."""
        try:
            return self.read_plain(data, pos)
        except ValueError:
            return None

    def read_plain(self, data, pos):
        headers = HEADERS_RE.match(data, pos)
        if not headers or not (root := self.root(headers[1])):
            return None
        pos = headers.end()
        start, node = root
        path = [node]
        comments = []
        board = None

        def replay():
            board = start.copy()
            for node in path[1:]:
                board.push(node.move)
            return board

        def game(over):
            turns = [node.turn for node in path] if self.blunders else []
            return Game([node.fen for node in path], turns, comments, over, [])

        while m := MOVE_RE.match(data, pos):
            if len(comments) >= self.max_moves:
                return game(False), skip_game(data, m.start(1))
            *san, comment = m.groups()
            child = node.children.get(san[0])
            if child is None:
                if board is None:
                    board = replay()
                    state = engine.BoardState(board)
                move = find_move(board, *san)
                board.push(move)
                if board.was_into_check():
                    return None
                state.apply(move)
                child = node.children[san[0]] = self.node(move, board, state)
            node = child
            path.append(node)
            comment = comment.decode(errors="replace") if comment else ""
            comments.append(comment.removeprefix(" ").removesuffix(" "))
            pos = m.end()

        end = END_RE.match(data, pos)
        if not end:
            return None
        return game((board or replay()).is_game_over()), end.end()


def positions(game, step, stop=None):
    """Every step-th position, up to the stop-th move if given."""
    ply = 0
    for i, comment in enumerate(game.comments, 1):
        if not comment.startswith("book"):
            if ply % step == 0:
                yield game.fens[i - 1]
            ply += 1
        if i == stop:
            return
    if ply % step == 0 and not game.over:
        yield game.fens[-1]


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
    movers, forced, scores, repeats = [], [], [], []
    for comment, (mover, only_move, _), (_, _, repeat) in zip(game.comments, game.turns, game.turns[1:]):
        movers.append(mover)
        forced.append(only_move)
        scores.append(None if only_move or comment.startswith("book") else parse_eval(comment, mover))
        repeats.append(repeat)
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


def blunder_positions(game, drop, max_deficit, max_ply):
    """Positions one ply before, at and after each blunder, up to max_ply."""
    keep = {i for k in blunder_plies(*scan(game), drop, max_deficit) for i in range(k - 1, k + 2) if i <= max_ply}
    return [game.fens[i] for i in sorted(keep)]


def first_blunder(game, drop, max_deficit, max_ply):
    return next((k for k in blunder_plies(*scan(game), drop, max_deficit) if k <= max_ply), None)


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


def read_file(extract, find_cut, max_moves, blunders, test, chunk):
    path, start, end = chunk
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(end - start)
    fens = {}
    total = 0
    errors = []
    cuts = []
    tested = 0
    mismatches = []
    reader = Reader(max_moves, blunders)
    pos = 0
    with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8", errors="replace", newline="\n") as f:
        while True:
            offset = start + pos
            result = reader.read(data, pos)
            if test or not result:
                expected = read_python_chess(f, data, pos, max_moves, blunders)
                if result:
                    tested += 1
                    if result != expected:
                        mismatches.append(f"{path}:{offset}: parsers disagree")
                result = expected
            if not result:
                break
            game, pos = result
            if game.errors:
                errors.append(f"{path}:{offset}: {'; '.join(map(str, game.errors))}")
                continue
            stop = {}
            if find_cut and (cut := find_cut(game)) is not None:
                cuts.append(f"{path}:{offset}: blunder at ply {cut + 1}")
                stop = {"stop": cut}
            for fen in extract(game, **stop):
                fens.setdefault(fen.rsplit(" ", 2)[0], fen)  # ignore move counters
                total += 1
    lines = "".join(fen + os.linesep for fen in fens.values()).encode()
    hashes = b"".join(hashlib.blake2b(key.encode(), digest_size=16).digest() for key in fens)
    return lines, hashes, total, errors, cuts, tested, mismatches


class PositionStore:
    """Deduplicates positions on disk, keeping the first of each in order."""

    def __init__(self, folder):
        self.count = 0
        self.used = np.zeros(SLOTS, bool)
        self.free = SLOTS
        self.lines = open(Path(folder, "lines"), "w+b")
        self.buckets = [open(Path(folder, f"bucket{i}"), "w+b") for i in range(BUCKETS)]

    def close(self):
        for f in (self.lines, *self.buckets):
            f.close()

    def add(self, lines, hashes):
        self.lines.write(lines)
        records = np.empty(len(hashes) // 16, RECORD)
        records["hash"] = np.frombuffer(hashes, "S16")
        records["index"] = np.arange(self.count, self.count + len(records))
        self.count += len(records)
        bucket = np.frombuffer(hashes, np.uint8)[::16] % BUCKETS
        for i, f in enumerate(self.buckets):
            f.write(records[bucket == i].tobytes())
        slots = np.unique(np.frombuffer(hashes, np.uint64)[::2] % SLOTS)
        self.free -= len(slots) - np.count_nonzero(self.used[slots])
        self.used[slots] = True

    def estimate_unique(self):
        return round(SLOTS * math.log(SLOTS / max(self.free, 1)))

    def write_unique(self, path):
        unique = 0
        keep = np.zeros(self.count // 8 + 1, np.uint8)  # one bit per line
        for f in self.buckets:
            f.seek(0)
            records = np.frombuffer(f.read(), RECORD)
            _, first = np.unique(records["hash"], return_index=True)
            index = records["index"][first]
            np.bitwise_or.at(keep, index >> 3, (1 << (index & 7)).astype(np.uint8))
            unique += len(first)
        self.lines.seek(0)
        with open(path, "wb") as out:
            for i in range(0, len(keep), CHUNK_SIZE >> 3):
                bits = np.unpackbits(keep[i : i + (CHUNK_SIZE >> 3)], bitorder="little").tobytes()
                out.writelines(compress(islice(self.lines, len(bits)), bits))
        return unique


def run_chunks(pool, func, chunks, window):
    """Ordered results, with at most window chunks in memory."""
    chunks = iter(chunks)
    pending = deque(pool.submit(func, chunk) for chunk in islice(chunks, window))
    while pending:
        while not pending[0].done():
            wait([pending[0]], timeout=0.2)  # Ctrl+C can't interrupt an untimed wait on Windows
        yield pending.popleft().result()
        pending.extend(pool.submit(func, chunk) for chunk in islice(chunks, 1))


def init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the main process handles Ctrl+C
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    logging.getLogger("chess.pgn").setLevel(logging.CRITICAL)  # read_file reports bad games


def on_interrupt(handler):
    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


def interrupt(signum, frame):
    on_interrupt(signal.SIG_IGN)
    raise KeyboardInterrupt


@contextmanager
def interruptible():
    on_interrupt(interrupt)
    try:
        yield
    finally:
        on_interrupt(signal.SIG_IGN)


def find_pgns(paths):
    for path in map(Path, paths):
        if path.is_dir():
            yield from sorted(p for p in path.rglob("*") if p.suffix.lower() == ".pgn" and p.is_file())
        else:
            yield path


def fail(parser, error):
    logging.error(error)
    print(f"{parser.prog}: error: {error}", file=sys.stderr)
    sys.exit(1)


def main():
    max_jobs = MAX_WINDOWS_JOBS if sys.platform == "win32" else math.inf
    jobs = max(1, min((os.cpu_count() or 1) // 2, max_jobs))

    parser = argparse.ArgumentParser(description="Extract positions from PGN games into an EPD book")
    parser.add_argument("paths", nargs="+", help="PGN files or folders (symlinked folders are skipped)")
    parser.add_argument("-o", "--output", required=True, help="EPD output file")
    parser.add_argument("-s", "--step", type=int, help="keep every Nth ply of each game (default: 1)")
    parser.add_argument("--max-ply", type=int, default=math.inf, help="skip positions after ply N (default: no limit)")
    parser.add_argument("-b", "--blunders", action="store_true", help="keep only the positions around blunders")
    parser.add_argument("--cut-blunders", action="store_true", help="stop each game before its first blunder")
    parser.add_argument("--drop", type=float, default=0.3, help="blunder drop in winning chances (default: 0.3)")
    parser.add_argument("--max-deficit", type=int, default=300, help="skip moves made from below -N cp (default: 300)")
    parser.add_argument("-j", "--jobs", type=int, default=jobs, help="worker processes (default: half the cores)")
    parser.add_argument("--test", action="store_true", help="compare our PGN parser with python-chess")
    parser.add_argument("--log", help="log file (default: OUTPUT.log)")
    args = parser.parse_args()

    on_interrupt(interrupt)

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
    if args.max_ply < 1:
        parser.error("max-ply must be >= 1")
    blunder_args = {"drop": args.drop, "max_deficit": args.max_deficit, "max_ply": args.max_ply}
    if args.blunders:
        extract = partial(blunder_positions, **blunder_args)
    else:
        extract = partial(positions, step=args.step, stop=args.max_ply + 1)
    find_cut = partial(first_blunder, **blunder_args) if args.cut_blunders else None
    max_moves = args.max_ply + 1
    blunders = args.blunders or args.cut_blunders
    if blunders:
        max_moves += 2 * CONFIRM_EVALS + 1  # evals that can confirm a blunder at the limit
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

    total = 0
    unique = 0
    bad_games = 0
    cut_games = 0
    tested_games = 0
    bad_parses = 0
    folder = Path(args.output).resolve().parent
    pool = ProcessPoolExecutor(args.jobs, initializer=init_worker)
    try:
        chunks = [chunk for path in pgns for chunk in split_pgn(path)]
        on_interrupt(signal.SIG_IGN)  # the temp folder must not be left behind
        with (
            tempfile.TemporaryDirectory(prefix="pgn2epd-", dir=folder, ignore_cleanup_errors=True) as tmp,
            closing(PositionStore(tmp)) as store,
            interruptible(),
        ):
            read = partial(read_file, extract, find_cut, max_moves, blunders, args.test)
            results = run_chunks(pool, read, chunks, 2 * args.jobs)
            with tqdm(results, total=len(chunks), unit="chunk", dynamic_ncols=True) as progress:
                for lines, hashes, count, errors, cuts, tested, mismatches in progress:
                    total += count
                    bad_games += len(errors)
                    cut_games += len(cuts)
                    tested_games += tested
                    bad_parses += len(mismatches)
                    for message in errors + mismatches:
                        logging.warning(message)
                        progress.write(message, file=sys.stderr)
                    for message in cuts:
                        logging.info(message)
                    store.add(lines, hashes)
                    unique = f"~{store.estimate_unique():,}"
                    progress.set_postfix(positions=f"{total:,}", unique=unique, bad=bad_games, refresh=False)
            if total:
                print("removing duplicates", file=sys.stderr)
                book = Path(tmp, "book")  # a failed run must not leave a partial book
                unique = store.write_unique(book)
                os.replace(book, args.output)
        pool.shutdown()
    except (OSError, BrokenProcessPool) as e:
        fail(parser, e)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        for worker in multiprocessing.active_children():  # don't wait for chunks in progress
            worker.terminate()

    if not total:
        fail(parser, "no positions found")

    summary = f"{len(pgns)} files, {total} positions, {unique} unique -> {args.output}"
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
    if args.test:
        result = f"test: {tested_games} games compared, {bad_parses} mismatches"
        logging.info(result)
        print(result, file=sys.stderr)
        if bad_parses:
            sys.exit(1)


if __name__ == "__main__":
    status = 0
    try:
        main()
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        status = 130
    except SystemExit as e:
        status = e.code or 0
    except Exception:
        traceback.print_exc()
        status = 1
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    if status:
        os._exit(status)  # a normal exit can hang on the terminated workers
