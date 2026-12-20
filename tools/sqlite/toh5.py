#!/usr/bin/env python3
import argparse
import os
import sys

import chess
import h5py
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'sqlite')))
from dbutils.sqlite import SQLConn
from tqdm import tqdm

BATCH_ROWS = 65536
UINT64_MASK = (1 << 64) - 1

# bitboard index of each piece: black and white kings, pawns, knights, bishops, rooks, queens
PIECE_INDEX = {c: i for i, c in enumerate('kKpPnNbBrRqQ')}
EMPTY_SQUARES = {str(n): n for n in range(1, 9)}


def encode(epd):
    """The 12 bitboards and the side to move of an EPD; castling and en passant are dropped."""
    placement, turn = epd.split(' ', 2)[:2]
    bitboards = [0] * 12
    square = 56  # a8
    for c in placement:
        if c == '/':
            square -= 16
        elif c in EMPTY_SQUARES:
            square += EMPTY_SQUARES[c]
        else:
            bitboards[PIECE_INDEX[c]] |= 1 << square
            square += 1
    bitboards.append(int(turn == 'w'))
    return bitboards


def check_encoding(epd, encoded):
    board = chess.Board(epd)
    board.castling_rights = 0
    board.ep_square = None
    actual = decode(np.asarray(encoded, dtype=np.uint64)).epd()
    assert board.epd() == actual, (board.epd(), actual)


'''
Convert encoding back to board, for verification.
'''
def decode(array):
    turn = array[12]
    bitboards = [int(x) for x in list(array[:12])]
    assert len(bitboards) == 12, bitboards
    board = chess.Board(fen=None)
    for b in bitboards:
        board.occupied |= b
    for b in bitboards[::2]:
        board.occupied_co[chess.BLACK] |= b
    for b in bitboards[1::2]:
        board.occupied_co[chess.WHITE] |= b
    board.kings = bitboards[0] | bitboards[1]
    board.pawns = bitboards[2] | bitboards[3]
    board.knights = bitboards[4] | bitboards[5]
    board.bishops = bitboards[6] | bitboards[7]
    board.rooks = bitboards[8] | bitboards[9]
    board.queens = bitboards[10] | bitboards[11]
    board.turn = turn
    return board


def add_range_to_query(args, query):
    if args.begin or args.row_count:
        query += f' LIMIT {-1 if args.row_count is None else args.row_count}'
    if args.begin:
        query += f' OFFSET {args.begin}'
    return query


def check_schema(sql):
    """Check if the database has the new schema with best_move fields"""
    # Just check if the columns exist in the schema without loading all rows
    try:
        # Test query that will fail if columns don't exist
        sql.exec("SELECT best_move_from, best_move_to, outcome FROM position LIMIT 1")
        return True
    except:
        return False


def main(args):
    clip = args.clip
    dtype = np.uint64

    with SQLConn(*args.input) as sql:
        has_new_schema = check_schema(sql)

        if has_new_schema:
            print("Detected new schema with best_move fields and outcome.")
            output_shape = (0, 17)  # 13 board state + score + outcome + from + to
            query_fields = "epd, score, outcome, best_move_from, best_move_to"
        else:
            print("Detected old schema (epd, score, depth only).")
            output_shape = (0, 14)  # 13 board state + score
            query_fields = "epd, score"

        count_query = add_range_to_query(args, "SELECT * FROM position")

        if not args.begin and args.row_count:
            count = args.row_count
        else:
            count = sql.exec(f'SELECT COUNT(*) FROM ({count_query})', echo=True).fetchone()[0]

        if args.row_count is not None and count < args.row_count:
            args.row_count = count
            args.output = output_path(args)  # re-generate output file name to include actual row count

        print(f'\nWriting out: {args.output}')

        with h5py.File(args.output, 'x') as f:
            out = f.create_dataset('data', shape=(count, output_shape[1]), dtype=dtype)
            buf = np.zeros((BATCH_ROWS, output_shape[1]), dtype=dtype)
            start = 0  # first row of out that buf holds
            i = -1

            query = add_range_to_query(args, f'SELECT {query_fields} from position')
            rows = sql.exec(query, echo=True)
            with tqdm(total=count, desc='Encoding') as progress:
                for i, row in enumerate(rows):
                    encoded = encode(row[0])
                    if args.test:
                        check_encoding(row[0], encoded)

                    # negative scores are stored as two's complement
                    encoded.append(min(max(int(row[1]), -clip), clip) & UINT64_MASK)

                    if has_new_schema:
                        # outcome -1, 0, 1 is stored as 0, 1, 2
                        encoded += [(row[2] or 0) + 1, row[3] or 0, row[4] or 0]

                    buf[i - start] = encoded
                    if i - start == BATCH_ROWS - 1:
                        out[start:i + 1] = buf
                        f.flush()
                        progress.update(BATCH_ROWS)
                        start = i + 1

                end = i + 1
                if end > start:
                    out[start:end] = buf[:end - start]
                    progress.update(end - start)


def format(num):
    if num >= 1e9:
        return f'{num / 1e9:.1f}G'
    elif num >= 1e6:
        return f'{num / 1e6:.1f}M'
    elif num >= 1e3:
        return f'{num / 1e3:.1f}K'
    else:
        return str(num)


def output_path(args):
    base_name = os.path.splitext(os.path.basename(args.input[0]))[0]

    if args.begin is None and args.row_count is None:
        return base_name + ".h5"

    return f"{base_name}-{format(args.begin) if args.begin else 0}-{format(args.row_count) if args.row_count else 'all'}.h5"


if __name__ == '__main__':
    try:
        parser = argparse.ArgumentParser(description='Convert training data from sqlite3 to H5')
        parser.add_argument('input', nargs=1)
        parser.add_argument('-b', '--begin', type=int)
        parser.add_argument('-c', '--clip', type=int, default=15000, help="clip score (default: 15000)")
        parser.add_argument('-o', '--output')
        parser.add_argument('-r', '--row-count', type=int)
        parser.add_argument('-t', '--test', action='store_true')

        args = parser.parse_args()

        if args.output is None:
            args.output = output_path(args)

        main(args)

    except KeyboardInterrupt:
        pass
