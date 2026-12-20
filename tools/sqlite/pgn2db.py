#!/usr/bin/env python3
# Construct training DBs from PGNs that contain evaluations.
import argparse
import math
import os
import re
import chess
import chess.engine
import chess.pgn as pgn
import chess.syzygy
import logging
import random
import sys
from dbutils.sqlite import SQLConn
from itertools import islice
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import chess_engine as engine

CCRL_TRANSLATE_EVAL = str.maketrans(',', '.', '#]')
MIN_DEPTH_ERROR = '--min-depth requires cutechess or fastchess PGN'
DEPTH_RE = re.compile(r'\s*[+-]?[\w.,#]+/(\d+)')

BLUNDER_DROP = 0.3  # drop in winning chances
BLUNDER_MAX_DEFICIT = 300  # moves made from below -N cp are not blunders
CHANCES_SLOPE = 0.00368208  # winning chances: 2 / (1 + exp(-slope * cp)) - 1
CHANCES_CAP_CP = 1000
MATE_BLUNDER_CP = 700  # mate given up for less, or walked into from more than minus this
MATE_SCORE_CP = 100_000
CONFIRM_EVALS = 3  # own evals after the move that can confirm a drop

class Statistics:
    def __init__(self, args):
        self.color = args.color
        self.syzygy = args.syzygy
        self.skip_blunders = args.skip_blunders
        self.positions_parsed = 0
        self.positions_filtered_book = 0
        self.positions_filtered_check = 0
        self.positions_filtered_capture = 0
        self.positions_filtered_color = 0
        self.positions_filtered_depth = 0
        self.positions_filtered_limit = 0
        self.positions_filtered_mismatch = 0
        self.positions_filtered_blunder = 0
        self.positions_inserted = 0
        self.white_wins = 0
        self.black_wins = 0
        self.draws = 0
        self.file_size = 0
        self.estimated_avg_game_size = 0
        self.games = 0
        self.games_with_no_eval = 0
        self.games_with_no_result = 0
        self.games_below_min_elo = 0
        self.games_lost_on_time = 0
        self.games_filtered_opening = 0
        self.games_readjudicated = 0
        self.games_with_blunder = 0

    def log_summary(self):
        total_filtered = (
            self.positions_filtered_book +
            self.positions_filtered_check +
            self.positions_filtered_capture +
            self.positions_filtered_color +
            self.positions_filtered_depth +
            self.positions_filtered_limit +
            self.positions_filtered_mismatch +
            self.positions_filtered_blunder
        )
        total_games = self.games
        positions_inserted = self.positions_inserted

        logging.info("=" * 70)
        logging.info("Processing Summary:")
        logging.info("=" * 70)

        if self.color is not None:
            logging.info(f"Filtered by color: {self.color}")

        # Report actual vs estimated game size
        if total_games > 0 and self.file_size > 0:
            actual_avg_game_size = self.file_size / total_games
            logging.info(f"Average game size: {actual_avg_game_size:.1f} bytes (estimated: {self.estimated_avg_game_size} bytes)")
            logging.info("-" * 70)

        logging.info(f"Total positions parsed: {self.positions_parsed:,}")

        if self.positions_parsed > 0:
            duplicates = self.positions_parsed - self.positions_inserted - total_filtered
            logging.info(f"Duplicates: {duplicates:,} ({duplicates/self.positions_parsed*100:.2f}%)")
            logging.info(f"Total positions filtered: {total_filtered:,} ({total_filtered/self.positions_parsed*100:.2f}%)")
            logging.info(f"  - Filtered (book): {self.positions_filtered_book:,} ({self.positions_filtered_book/self.positions_parsed*100:.2f}%)")
            logging.info(f"  - Filtered (check): {self.positions_filtered_check:,} ({self.positions_filtered_check/self.positions_parsed*100:.2f}%)")
            logging.info(f"  - Filtered (capture): {self.positions_filtered_capture:,} ({self.positions_filtered_capture/self.positions_parsed*100:.2f}%)")
            logging.info(f"  - Filtered (color): {self.positions_filtered_color:,} ({self.positions_filtered_color/self.positions_parsed*100:.2f}%)")
            logging.info(f"  - Filtered (depth): {self.positions_filtered_depth:,} ({self.positions_filtered_depth/self.positions_parsed*100:.2f}%)")
            logging.info(f"  - Filtered (eval limit): {self.positions_filtered_limit:,} ({self.positions_filtered_limit/self.positions_parsed*100:.2f}%)")
            logging.info(f"  - Filtered (mismatch): {self.positions_filtered_mismatch:,} ({self.positions_filtered_mismatch/self.positions_parsed*100:.2f}%)")
            logging.info(f"  - Filtered (blunder): {self.positions_filtered_blunder:,} ({self.positions_filtered_blunder/self.positions_parsed*100:.2f}%)")
            logging.info(f"Positions inserted: {positions_inserted:,} ({positions_inserted/self.positions_parsed*100:.2f}%)")
        else:
            logging.info(f"Total positions filtered: {total_filtered:,}")
            logging.info(f"Positions inserted: {positions_inserted:,}")

        logging.info("-" * 70)
        logging.info(f"Total games processed: {total_games:,}")
        logging.info(f"Games without eval: {self.games_with_no_eval:,}")
        logging.info(f"Games with no result: {self.games_with_no_result:,}")
        logging.info(f"Games below ELO requirements: {self.games_below_min_elo:,}")
        logging.info(f"Games lost on time: {self.games_lost_on_time:,}")
        logging.info(f"Games filtered by opening: {self.games_filtered_opening:,}")
        if self.syzygy:
            logging.info(f"Games re-adjudicated (syzygy): {self.games_readjudicated:,}")
        if self.skip_blunders:
            logging.info(f"Games with blunders: {self.games_with_blunder:,}")

        if total_games > 0:
            logging.info(f"  - White wins: {self.white_wins:,} ({self.white_wins/total_games*100:.2f}%)")
            logging.info(f"  - Black wins: {self.black_wins:,} ({self.black_wins/total_games*100:.2f}%)")
            logging.info(f"  - Draws: {self.draws:,} ({self.draws/total_games*100:.2f}%)")
        else:
            logging.info(f"  - White wins: {self.white_wins:,}")
            logging.info(f"  - Black wins: {self.black_wins:,}")
            logging.info(f"  - Draws: {self.draws:,}")

        logging.info("=" * 70)


def get_game_outcome(game, stats):
    """Extract game outcome from PGN headers"""
    result = game.headers.get('Result', '*')

    if result == '1/2-1/2':
        stats.draws += 1
        return 0, 0  # Draw
    elif result == '1-0':
        stats.white_wins += 1
        return 1, -1  # White wins, Black loses
    elif result == '0-1':
        stats.black_wins += 1
        return -1, 1  # White loses, Black wins
    else:
        stats.games_with_no_result += 1
        return None, None  # Game in progress or unknown result


def count_outcome(stats, white_outcome, delta):
    if white_outcome > 0:
        stats.white_wins += delta
    elif white_outcome < 0:
        stats.black_wins += delta
    else:
        stats.draws += delta


def tablebase_outcome(tablebase, board):
    """Game outcome from white's side; cursed wins and blessed losses are draws."""
    wdl = tablebase.probe_wdl(board)
    outcome = (wdl > 1) - (wdl < -1)
    return outcome if board.turn else -outcome


def is_mismatch(score, outcome, threshold):
    """Eval strongly disagrees with the outcome, both from the side to move."""
    return (score > threshold and outcome == -1) or (score < -threshold and outcome == 1)


def board_epd(board):
    return engine.epd_native(engine.BoardState(board))


def in_tablebase(board, tablebase, tb_pieces):
    return tablebase and not board.castling_rights and chess.popcount(board.occupied) <= tb_pieces


def eval_comment(node, lichess):
    """The eval part of a move comment, or None."""
    if lichess:
        comment = node.comment.strip()
        return comment if comment.startswith('[%eval') else None
    return node.comment.split('/')[0].strip() or None


def parse_score(comment, lichess, convert_comma):
    """Score in an eval comment, from the side the PGN reports it for; None if unreadable or mate in 0."""
    try:
        comment = re.sub(r'\([^)]*\)', '', comment).strip()
        if lichess:
            text = comment.split()[1][:-1]
        else:
            parts = comment.strip('{}').split()
            if not parts:
                return None
            text = parts[1].translate(CCRL_TRANSLATE_EVAL) if parts[0].startswith('[%eval') else parts[0]
        if convert_comma:
            text = text.replace(',', '.')
        if text.startswith(('#', 'M', '+M', '-M')):
            mate = int(text.replace('#', '').replace('M', ''))
            return chess.engine.Mate(mate) if mate else None
        return chess.engine.Cp(int(float(text) * 100))
    except (ValueError, IndexError, OverflowError):
        logging.exception(comment)
        return None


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


def is_blunder(before, after, mover):
    had, has = mate_sign(before, mover), mate_sign(after, mover)
    if had > 0 and has <= 0:
        return cp(after, mover) < MATE_BLUNDER_CP
    if has < 0 and had >= 0:
        return cp(before, mover) > -MATE_BLUNDER_CP
    return winning_chances(before, mover) - winning_chances(after, mover) > BLUNDER_DROP


def first_blunder(movers, forced, scores, keys, lichess):
    """Mainline index of the first confirmed blunder, or None; keys has one more position than scores."""
    seen = {keys[0]}
    repeats = []  # the position after each move occurred before
    for key in keys[1:]:
        repeats.append(key in seen)
        seen.add(key)
    for k in range(1, len(scores) - 1):
        mover, before, after = movers[k], scores[k - 1], scores[k + 1]
        # a lichess eval comes after the move, so it already shows the blunder
        own = before if lichess else scores[k]
        if forced[k + 1] and k + 3 < len(scores):
            after = scores[k + 3]
        if repeats[k] or repeats[k + 1] or before is None or after is None or own is None:
            continue
        if cp(before, mover) < -BLUNDER_MAX_DEFICIT:
            continue
        if not is_blunder(before, after, mover):
            continue
        # walking into mate needs no confirmation
        own_later = [s for s in scores[k + 2 : k + 2 + 2 * CONFIRM_EVALS : 2] if s is not None]
        if mate_sign(after, mover) < 0 or any(is_blunder(own, s, mover) for s in own_later):
            return k
    return None


class SanRecorder(pgn.GameBuilder):
    """Builds games that keep each move's PGN text as node.san_text."""
    def parse_san(self, board, san):
        self.san = san
        return super().parse_san(board, san)

    def visit_move(self, board, move):
        super().visit_move(board, move)
        self.variation_stack[-1].san_text = self.san


class PGNReader:
    """Reads the games of a PGN file and the line each one starts on."""
    def __init__(self, f):
        self.f = f
        self.line = 0
        self.start = None

    def readline(self):
        text = self.f.readline()
        self.line += 1
        if self.start is None and text.strip():
            self.start = self.line
        return text

    def __iter__(self):
        while True:
            self.start = None
            game = pgn.read_game(self, Visitor=SanRecorder)
            if game is None:
                return
            yield game


def pgn_to_epd(args, game, lichess, line, stats, tablebase, tb_pieces):
    """
    Extracts positions with evaluations and their corresponding next move (best response)
    Returns a list of (epd, score, move_uci, move_san, move_from, move_to, outcome) tuples

    IMPORTANT:
    The evaluation score is interpreted to be from the current node position, BEFORE the move
    is made -- for "normal" PGNs, assumed to be created by cutechess-cli from UCI responses,
    and AFTER the move is made -- for lichess evaluated/annotated games.
    """
    if lichess and args.min_depth:
        raise ValueError(MIN_DEPTH_ERROR)

    board = game.board()
    epd_list = []

    mate_score = args.mate_score
    debug = args.debug

    # Get game outcome
    white_outcome, black_outcome = get_game_outcome(game, stats)
    if white_outcome is None:
        return epd_list  # Skip games without clear outcomes

    mainline = list(game.mainline())
    ply_count = len(mainline)
    tb_outcome = None
    movers, forced, scores, keys = [], [], [], []  # for --skip-blunders
    for node_index in range(ply_count):
        # the first tablebase position decides the game, the moves after it are dropped
        if in_tablebase(board, tablebase, tb_pieces):
            tb_outcome = tablebase_outcome(tablebase, board)
            break

        current_node = mainline[node_index]
        stats.positions_parsed += 1

        # Side for whom the evaluation applies
        side_to_move = board.turn

        # Get the move from current position
        current_move = current_node.move

        comment = eval_comment(current_node, lichess)
        if not comment:
            # If no evaluation, skip the rest of the game
            stats.games_with_no_eval += 1
            # logging.debug(f'no eval, skipping game {game.headers.get("GameStartTime", "")}')
            assert stats.positions_parsed > 0
            stats.positions_parsed -= 1  # hack: keep stats straight
            break

        if debug:
            logging.debug(f'{node_index}: {current_move}')

        book = comment.lower().startswith('book')
        score = None
        if args.skip_blunders:
            movers.append(side_to_move)
            keys.append(board._transposition_key())
            forced.append(len(list(islice(board.legal_moves, 2))) == 1)
            if not book:
                score = parse_score(comment, lichess, args.convert_comma)
            usable = score is not None and not forced[-1]
            if usable and (depth := DEPTH_RE.match(current_node.comment)):
                usable = int(depth[1]) > 1
            scores.append(chess.engine.PovScore(score, chess.WHITE if lichess else side_to_move) if usable else None)

        if (args.color == 'white' and board.turn != chess.WHITE) or (args.color == 'black' and board.turn != chess.BLACK):
            logging.debug('--- color\n')
            stats.positions_filtered_color += 1
            board.push(current_move)
            continue

        if book:
            logging.debug('--- book\n')
            stats.positions_filtered_book += 1
            board.push(current_move)
            continue  # skip book moves

        if args.min_depth:
            match = DEPTH_RE.match(current_node.comment)
            if not match:
                raise ValueError(f'no depth in comment: {current_node.comment!r}')
            if int(match.group(1)) < args.min_depth:
                logging.debug('--- depth\n')
                stats.positions_filtered_depth += 1
                board.push(current_move)
                continue

        if args.no_check and board.is_check():
            logging.debug('--- in-check\n')
            stats.positions_filtered_check += 1
            board.push(current_move)
            continue

        capture = board.is_capture(current_move)
        epd = None if args.no_capture and capture else board_epd(board)

        # Make the move
        board.push(current_move)
        check = board.is_check()

        if args.no_check and check:
            logging.debug('--- check\n')
            stats.positions_filtered_check += 1
            continue

        if args.no_capture and capture:
            logging.debug('--- capture\n')
            stats.positions_filtered_capture += 1
            continue

        # the PGN move text, which python-chess reads without the check mark
        move_san = current_node.san_text
        if check:
            move_san += '#' if board.is_checkmate() else '+'

        if not args.skip_blunders:
            score = parse_score(comment, lichess, args.convert_comma)
        if score is None:
            continue
        if score.is_mate() and not mate_score:
            stats.positions_filtered_limit += 1
            continue
        score = score.score(mate_score=mate_score)
        if debug:
            logging.debug(f'{epd}, {current_move}, {move_san}, {score}')

        if args.limit is not None and abs(score) > args.limit:
            stats.positions_filtered_limit += 1
            continue

        if lichess:
            if args.eval_before_always:
                pass
            else:
                if node_index + 1 >= ply_count:
                    assert stats.positions_parsed > 0
                    stats.positions_parsed -= 1  # hack: keep stats straight
                    break

                epd = board_epd(board)  # the position after applying current move
                side_to_move = board.turn
                # Get the move following the EPD
                next_node = mainline[node_index + 1]
                current_move = next_node.move
                move_san = board.san(current_move)

            # Lichess evaluation is always from white's perspective in the PGN.
            # If side-to-move is black, negate the score to get black's perspective.
            if not side_to_move:
                score = -score

        move_from = current_move.from_square
        move_to = current_move.to_square

        # Get outcome from side-to-move perspective
        outcome = white_outcome if side_to_move else black_outcome

        # Filter positions where eval strongly disagrees with game outcome
        # (with --syzygy, after the game, once the outcome is final)
        if args.discard_mismatch and not tablebase and is_mismatch(score, outcome, args.discard_mismatch):
            logging.debug(f'--- mismatch: score {score}, outcome {outcome}\n')
            stats.positions_filtered_mismatch += 1
            continue

        if debug:
            logging.debug(f"{['black', 'white'][side_to_move]} score: {score}, result: {outcome} ({game.headers.get('Result', '*')})")
            logging.debug(f"+++ {epd}, {score}, {current_move.uci()}, {move_san}, {outcome}\n")
        epd_list.append((epd, score, current_move.uci(), move_san, move_from, move_to, outcome))

    if args.skip_blunders:
        keys.append(board._transposition_key())
        ply = first_blunder(movers, forced, scores, keys, lichess)
        if ply is not None:
            logging.info(f'{args.pgn_file}:{line}: blunder at ply {ply + 1}')
            stats.games_with_blunder += 1
            stats.positions_filtered_blunder += len(epd_list)
            count_outcome(stats, white_outcome, -1)
            return []

    if tb_outcome is not None and tb_outcome != white_outcome:
        stats.games_readjudicated += 1
        count_outcome(stats, white_outcome, -1)
        count_outcome(stats, tb_outcome, 1)
        epd_list = [e[:-1] + (tb_outcome if e[0].split()[1] == 'w' else -tb_outcome,) for e in epd_list]

    if args.discard_mismatch and tablebase:
        kept = [e for e in epd_list if not is_mismatch(e[1], e[-1], args.discard_mismatch)]
        stats.positions_filtered_mismatch += len(epd_list) - len(kept)
        epd_list = kept

    return epd_list


def check_minimum_elo(args, game):
    min_elo = args.min_elo or 0

    elos = { color: int(game.headers.get(f'{color}Elo', '0')) for color in ['Black', 'White'] }
    for color, elo in elos.items():
        if elo and elo < min_elo:
            logging.debug(f'{elos}: {color} {elo} < {min_elo}')
            return False

        if args.elo_diff is not None:
            if abs(elos['White'] - elos['Black']) > args.elo_diff:
                logging.debug(f'{elos}: unbalanced game, ELO diff > {args.elo_diff}')
                return False

        if args.strong_black and elos['Black'] < elos['White']:
            logging.debug(f'{elos}: weaker black player')
            return False

    return True


def check_opening(allowed_openings, game):
    """Check if game opening is in the allowed list"""
    if allowed_openings is None:
        return True

    opening = game.headers.get('Opening', '').strip()
    if not opening:
        logging.debug(f'No opening header found, filtering out game')
        return False

    # Strip everything after colon to get base opening name
    # e.g., "Sicilian: Najdorf Variation" -> "Sicilian"
    base_opening = opening.split(':')[0].strip()

    # Normalize opening name for comparison (case-insensitive)
    opening_lower = opening.lower()
    base_opening_lower = base_opening.lower()

    # Check if either full opening or base opening matches
    match = opening_lower in allowed_openings or base_opening_lower in allowed_openings

    if match:
        logging.debug(f'Opening matched: "{opening}" (base: "{base_opening}")')
    # else:
    #     logging.debug(f'Opening not in allowed list: "{opening}" (base: "{base_opening}")')

    return match


def load_openings(filename):
    """Load opening names from a text file, one per line"""
    if filename is None:
        return None

    openings = set()
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            opening = line.strip()
            if opening:
                # Store in lowercase for case-insensitive matching
                openings.add(opening.lower())

    logging.info(f"Loaded {len(openings)} opening(s) from {filename}")
    return openings


def main(args, stats):
    # Load allowed openings if specified
    allowed_openings = load_openings(args.openings)

    tablebase, tb_pieces = None, 0
    if args.syzygy:
        tablebase = chess.syzygy.open_tablebase(args.syzygy)
        if not tablebase.wdl:
            raise SystemExit(f'no syzygy tables in {args.syzygy}')
        tb_pieces = max(len(name) - 1 for name in tablebase.wdl)  # 'KQvK': 3 pieces
        logging.info(f"Syzygy: {len(tablebase.wdl)} tables, up to {tb_pieces} pieces")

    with SQLConn(args.output) as sqlconn:
        # Use EPD as primary key to eliminate duplicates.
        pk = 'PRIMARY KEY' if args.unique else ''

        sqlconn.exec(f'''
            CREATE TABLE IF NOT EXISTS position(
                epd text {pk},
                score integer,
                best_move_uci text,
                best_move_san text,
                best_move_from integer,
                best_move_to integer,
                outcome integer
            )''')

        # Estimate total number of games based on file size
        file_size = os.path.getsize(args.pgn_file)
        avg_game_size = args.game_size  # bytes
        num_games = file_size // avg_game_size

        # Store for statistics
        stats.file_size = file_size
        stats.estimated_avg_game_size = avg_game_size

        logging.info(f"Processing PGN file: {args.pgn_file}")
        logging.info(f"Output database: {args.output}")
        logging.info(f"Estimated games: {num_games}\n")

        if args.shuffle:
            logging.info("Shuffle mode: ENABLED (shuffling positions within each game)\n")

        # Open PGN file and process games sequentially
        # errors='replace': tolerate stray non-UTF-8 bytes (e.g. Latin-1 in opening book headers)
        with open(args.pgn_file, 'r', encoding='utf-8-sig', errors='replace') as pgn_data:
            reader = PGNReader(pgn_data)
            pending = 0  # inserted since the last commit

            # with the average rate, ETA = elapsed * bytes left / bytes read
            progress = tqdm(reader, total=num_games, smoothing=0)
            for game in progress:
                stats.games += 1
                pos = pgn_data.buffer.tell()
                if pos > 1 << 20:  # past the read-ahead noise
                    progress.total = stats.games * file_size // pos

                if not check_opening(allowed_openings, game):
                    stats.games_filtered_opening += 1
                    continue

                if not check_minimum_elo(args, game):
                    stats.games_below_min_elo += 1
                    continue

                if game.headers.get('Termination', '') == 'time forfeit':
                    stats.games_lost_on_time += 1
                    continue

                lichess = args.lichess or game.headers.get('Site', '').lower().startswith('https://lichess.org/')
                epd_list = pgn_to_epd(args, game, lichess, reader.start, stats, tablebase, tb_pieces)

                if not epd_list:
                    continue

                # Shuffle positions within this game if requested
                if args.shuffle:
                    random.shuffle(epd_list)

                csr = sqlconn.executemany('''
                    INSERT OR IGNORE INTO position(epd, score, best_move_uci, best_move_san, best_move_from, best_move_to, outcome)
                    VALUES(?, ?, ?, ?, ?, ?, ?)''',
                    epd_list)

                assert args.unique or csr.rowcount == len(epd_list)
                stats.positions_inserted += csr.rowcount
                pending += csr.rowcount

                if pending >= args.commit_threshold:
                    sqlconn.commit()
                    pending = 0

    stats.log_summary()


def configure_logging(args):
    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(
        filename=args.logfile,
        format='%(asctime)s;%(levelname)s;%(message)s',
        level=log_level,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Parse PGN file and output SQLite database of evaluated positions')
    parser.add_argument('pgn_file', help='PGN input file')
    parser.add_argument('-c', '--commit-threshold', type=int, default=10000, help='commit when number of inserted positions exceeds this value')
    parser.add_argument('-g', '--game-size', default=2300, type=int, help='estimated bytes per game in PGN file (default: 2300)')
    parser.add_argument('-o', '--output', help='sqlite3 output file (default: input filename with .db extension)')
    parser.add_argument('-v', '--debug', action='store_true')
    parser.add_argument('--color', choices=['black', 'white'], help="add only moves from the specified side to the database")
    parser.add_argument('--convert-comma', action='store_true', help='replace comma with decimal point in score')
    parser.add_argument('--elo-diff', type=int)
    parser.add_argument('--eval-before-always', action='store_true', help='Always apply eval score to position BEFORE making the move')
    parser.add_argument('--lichess', action='store_true', help='parse lichess eval format (https://database.lichess.org/)')
    parser.add_argument('--limit', type=int, help='absolute eval limit, in centipawns')
    parser.add_argument('--discard-mismatch', type=int, help='discard positions where |eval| > threshold (in centipawns) AND game outcome disagrees')
    parser.add_argument('--logfile', type=str, help='log file (default: output filename with .log extension)')
    parser.add_argument('--mate-score', type=int, default=15000, help='mate score in centipawns (default: 15000, 0 skips close-to-mate positions)')
    parser.add_argument('--min-depth', type=int, help='discard moves searched below this depth (cutechess / fastchess PGN only)')
    parser.add_argument('--min-elo', type=int, help='if specified, only include games with minimum player ELO')
    parser.add_argument('--openings', type=str, help='text file containing allowed opening names (one per line, case-insensitive)')
    parser.add_argument('--capture', action='store_false', dest='no_capture', help='include capturing moves (default: False)')
    parser.add_argument('--no-capture', action='store_true', default=True, help='exclude capturing moves (default: True)')
    parser.add_argument('--check', action='store_false', dest='no_check', help='include in-check position and checking moves (default: False)')
    parser.add_argument('--no-check', action='store_true', help='exclude in-check position and checking moves (default: True)')
    parser.add_argument('--skip-blunders', action='store_true', help='skip games with a blunder')
    parser.add_argument('--shuffle', action='store_true', default=True, help='shuffle positions within each game before inserting into database (default: True)')
    parser.add_argument('--no-shuffle', action='store_false', dest='shuffle')
    parser.add_argument('--unique', action='store_true', dest='unique', default=True, help="store unique positions (use EPD as primary key, default: True)")
    parser.add_argument('--no-unique', action='store_false', dest='unique', help="allow multiple entries for a position (no EPD primary key)")
    parser.add_argument('--strong-black', action='store_true', help='discard games where black player is weaker than white')
    parser.add_argument('--syzygy', help='syzygy dir: the first tablebase position decides the game, later moves are dropped')

    args = parser.parse_args()

    if args.lichess and args.min_depth:
        parser.error(MIN_DEPTH_ERROR)

    # Infer output filenames from input if not provided
    def infer_output_name(filename, extension):
        base_name = os.path.splitext(filename)[0]
        return base_name + extension

    if args.output is None:
        args.output = infer_output_name(os.path.basename(args.pgn_file), '.db')

    if args.logfile is None:
        args.logfile = infer_output_name(args.output, '.log')

    configure_logging(args)

    stats = Statistics(args)

    try:
        main(args, stats)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        logging.warning("User interrupted")
        stats.log_summary()
