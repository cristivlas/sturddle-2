/*
 * Sturddle Chess Engine (C) 2022 - 2026 Cristian Vlasceanu
 * --------------------------------------------------------------------------
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 * --------------------------------------------------------------------------
 * Third-party files included in this project are subject to copyright
 * and licensed as stated in their respective header notes.
 * --------------------------------------------------------------------------
 */
#pragma once

#include <algorithm>
#include <limits>
#include <span>
#include <thread>
#include "chess.h"
#include "hash_table.h"
#include "utility.h"


INLINE constexpr int16_t checkmated(int ply)
{
    return -CHECKMATE + ply;
}


INLINE constexpr int16_t checkmating(int ply)
{
    return CHECKMATE + ply;
}


INLINE constexpr bool is_valid(score_t score)
{
    return score > SCORE_MIN;
}


namespace search
{
    struct Context;
    class TranspositionTable;

    /*
     * Search algorithms
     */
    score_t negamax(Context&, TranspositionTable&);
    score_t mtdf(Context&, score_t, TranspositionTable&);
    score_t iterative(Context&, TranspositionTable&, int);

    INLINE score_t _negamax(Context& ctxt, TranspositionTable& tbl) noexcept
    {
        return cython_wrapper::call_nogil(negamax, ctxt, tbl);
    }
    INLINE score_t _mtdf(Context& ctxt, score_t score, TranspositionTable& tbl) noexcept
    {
        return cython_wrapper::call_nogil(mtdf, ctxt, score, tbl);
    }
    INLINE score_t _iterative(Context& ctxt, TranspositionTable& tbl, int max_iter_count) noexcept
    {
        return cython_wrapper::call_nogil(iterative, ctxt, tbl, max_iter_count);
    }

    using BaseMove = chess::BaseMove;
    using Color = chess::Color;
    using Move = chess::Move;
    using MovesList = chess::MovesList;
    using State = chess::State;

    /*
     * Butterfly table for history counts and counter-move heuristics.
     * https://www.chessprogramming.org/index.php?title=Butterfly_Boards
     */
    template<typename T> struct MoveTable
    {
        MoveTable()
        {
            clear();
        }

        INLINE void clear()
        {
            std::fill_n(&_table[0][0], 64 * 64, T());
        }

        INLINE T& operator[](const Move& move)
        {
            ASSERT(move);
            return _table[move.from_square()][move.to_square()];
        }


        INLINE const T& lookup(const Move& move) const
        {
            ASSERT(move);
            return _table[move.from_square()][move.to_square()];
        }

        T _table[64][64] = {};
    };


    template<typename T> struct PieceMoveTable
    {
        PieceMoveTable()
        {
            clear();
        }

        INLINE void clear()
        {
            std::fill_n(&_table[0][0], 7 * 64, T());
        }

        INLINE T& lookup(chess::PieceType piece_type, const Move& move)
        {
            return lookup_impl(piece_type, move);
        }

        INLINE const T& lookup(chess::PieceType piece_type, const Move& move) const
        {
            return const_cast<PieceMoveTable*>(this)->lookup_impl(piece_type, move);
        }

    private:
        INLINE T& lookup_impl(chess::PieceType piece_type, const Move& move)
        {
            ASSERT(piece_type != chess::PieceType::NONE);
            ASSERT(move);

            if (piece_type == chess::PieceType::NONE || move.is_none())
                return _table[0][0];

            return _table[piece_type][move.to_square()];
        }

        T _table[7][64] = {};
    };

    /* Continuation history: scores of moves, by piece type and destination, that follow a given previous move */
    using ContinuationRow = std::array<std::array<int16_t, 64>, 7>;

    using KillerMoves = std::array<Move, 2>;
    using KillerMovesTable = std::array<KillerMoves, PLY_MAX>;


    enum class TT_Type : uint8_t
    {
        NONE = 0,
        UPPER,
        EXACT,
        LOWER,
    };


#pragma pack(push, 2)

    class TT_Entry
    {
    public:
        uint64_t    _hash = 0;
        TT_Type     _type : 2;
        uint8_t     _generation : 5;
        bool        _pv : 1;
        int8_t      _depth = std::numeric_limits<int8_t>::min();
        BaseMove    _best_move;
        BaseMove    _hash_move;
        int16_t     _eval = SCORE_MIN; /* static eval */
        int16_t     _value = SCORE_MIN; /* search score */

        TT_Entry() : _type(TT_Type::NONE), _generation(0), _pv(false) {}

        INLINE bool is_exact() const { return _type == TT_Type::EXACT; }
        INLINE bool is_lower() const { return _type == TT_Type::LOWER; }
        INLINE bool is_upper() const { return _type == TT_Type::UPPER; }
        INLINE bool is_valid() const { return _type != TT_Type::NONE; }

        INLINE bool matches(const State& state) const
        {
            return _hash == state.hash();
        }

        template<typename C>
        INLINE const int16_t* lookup_score(C& ctxt) const
        {
            if (_depth >= ctxt.depth())
            {
                ASSERT(is_valid());

                if (is_lower())
                {
                    ctxt._alpha = std::max<score_t>(ctxt._alpha, _value);
                }
                else if (is_upper())
                {
                    ctxt._beta = std::min<score_t>(ctxt._beta, _value);
                }
                else
                {
                    ctxt._alpha = ctxt._beta = _value;
                }

                if (ctxt._alpha >= ctxt._beta)
                {
                    if (is_upper())
                    {
                        return &ctxt._beta; // return the tightened beta
                    }
                    else
                    {
                        return &_value; // return TT value for lower/exact
                    }
                }
            }

            return nullptr;
        }
    };
#pragma pack(pop)


    using HashTable = hash_table<TT_Entry>;

#if CORRECTION_HISTORY
    constexpr int CORRECTION_BITS = 14;
    constexpr int CORRECTION_GRAIN = 256; /* per centipawn */
    constexpr int CORRECTION_WEIGHT_SCALE = 256;

    /* 2^64 / golden ratio, spreads bits into the high bits (Knuth) */
    constexpr uint64_t FIBONACCI_HASH = 0x9E3779B97F4A7C15ULL;

    /* xxHash64 prime, so white and black hash differently */
    constexpr uint64_t XXHASH64_PRIME_2 = 0xC2B2AE3D27D4EB4FULL;

    /* pawn structure slot: hash of white and black pawns, top bits */
    INLINE size_t pawn_correction_index(const State& state)
    {
        const uint64_t white = state.pawns & state.occupied_co(chess::WHITE);
        const uint64_t black = state.pawns & state.occupied_co(chess::BLACK);
        return ((white * FIBONACCI_HASH) ^ (black * XXHASH64_PRIME_2)) >> (64 - CORRECTION_BITS);
    }
#endif /* CORRECTION_HISTORY */

    /*
     * Hash table, counter moves, historical counts.
     * Under SMP the hash table is shared between threads.
     */
    class TranspositionTable
    {
    #if USE_BUTTERFLY_TABLES
        using HistoryCounters = MoveTable<std::pair<int, int>>;
        using IndexedMoves = MoveTable<BaseMove>;
    #else
        using HistoryCounters = PieceMoveTable<std::pair<int, int>>;
        using IndexedMoves = PieceMoveTable<BaseMove>;
    #endif /* USE_BUTTERFLY_TABLES */

        using PlyHistoryCounters = std::array<MoveTable<std::pair<int, int>>, 2>;
        using PlyHistory = std::array<PlyHistoryCounters, PLY_HISTORY_MAX>;

        /* https://www.chessprogramming.org/Countermove_Heuristic */
        IndexedMoves        _countermoves[2];

        KillerMovesTable    _killer_moves; /* killer moves at each ply */
        HistoryCounters     _hcounters[2]; /* History heuristic counters. */

        /* [previous move][move] scores, by side to move and by how far back the previous move is */
        using ContinuationTable = PieceMoveTable<ContinuationRow>;
        using ContinuationTables = std::array<ContinuationTable, CONT_HISTORY_PLIES>;
        std::vector<ContinuationTables> _cont_history = std::vector<ContinuationTables>(CONTINUATION_HISTORY ? 2 : 0);

        template<typename C, typename F>
        static void visit_cont_history(const C&, const BaseMove&, F&&);
        template<typename C> void cont_history_adjust(const C&, const BaseMove&, int delta);

    #if CORRECTION_HISTORY
       /*
        * The idea is that static eval (NNUE) errors tend to repeat for the same pawn structure.
        * Each time a node finishes searching, the code compares the search result with the static eval.
        * Only search results that prove the eval wrong update the table.
        * The difference goes into a running average stored in the slot for that pawn structure and side to move.
        * The next time the static eval is computed for any position with the same pawn structure,
        * the stored average is added to it. So the eval comes "pre-corrected" by what the search learned.
        */
        using CorrectionTable = std::array<int16_t, 1 << CORRECTION_BITS>;
        CorrectionTable     _pawn_correction[2] = {};
    #endif /* CORRECTION_HISTORY */

        static HashTable    _table;        /* shared hashtable */

        void clear(); /* clear search stats, bump up generation */

    public:
        TranspositionTable() = default;
        ~TranspositionTable() = default;

        TranspositionTable(const TranspositionTable&);
        TranspositionTable(TranspositionTable&&) = default;
        TranspositionTable& operator=(TranspositionTable) noexcept;

        void swap(TranspositionTable&) noexcept;

        int _tid = 0;
        int16_t _iteration = 0;
        int16_t _eval_depth = 0;
        PlyHistory _ply_history;

        /* search window bounds */
        score_t _w_alpha = SCORE_MIN;
        score_t _w_beta = SCORE_MAX;
        bool _reset_window = false;
        bool _analysis = false;

        /* Stats for current thread */
        size_t _check_nodes = 0;
        size_t _eval_count = 0;
        size_t _endgame_nodes = 0;
        size_t _futility_prune_count = 0;
        size_t _history_counters = 0;
        size_t _history_counters_hit = 0;
        size_t _hits = 0;
        size_t _killers = 0;
        size_t _late_move_prune_count = 0;
        size_t _nodes = 0;
        size_t _nps = 0; /* nodes per second */
        size_t _null_move_cutoffs = 0;
        size_t _null_move_failed = 0;
        size_t _null_move_not_ok = 0;
        size_t _reductions = 0;
        size_t _retry_reductions = 0;
        size_t _tb_hits = 0;

        unsigned _pass = 0; /* MTD(f) pass */

        void clear_history();

        /* Re-initialize before new search or new game*/
        void init(bool new_game);

        static INLINE void prefetch(uint64_t hash) { _table.prefetch(hash); }

        template<typename C>
        BaseMove lookup_countermove(const C& ctxt) const;

        const KillerMoves* get_killer_moves(int ply) const
        {
            ASSERT(ply < PLY_MAX);
            return &_killer_moves[ply];
        }

        template<typename C> const int16_t* lookup(C& ctxt);

        template<TT_Type=TT_Type::NONE, typename C=struct Context>
        void store(C& ctxt, int depth, score_t alpha);

        void update_entry(Context&, TT_Entry&, TT_Type, int depth);
        bool update_and_store(Context&, TT_Type);

        template<typename C> void store_countermove(C& ctxt);
        void store_killer_move(const Context&);

        const std::pair<int, int>& historical_counters(const State&, Color, const Move&) const;
        float history_score(int ply, const State&, Color, const Move&) const;

        size_t hits() const { return _hits; }
        size_t nodes() const { return _nodes; }

        /* percent usage (size over capacity) */
        static double usage();

        /* nodes per second */
        size_t nps() const { return _nps; }
        void set_nps(size_t nps) { _nps = nps; }

        void history_update_cutoffs(const Move&);
        void history_update_non_cutoffs(const Move&);

        template<typename C> int lookup_cont_history_rows(const C&, ContinuationRow* rows[]);
        template<typename C> float cont_history_score(const C&, const BaseMove&) const;
        template<typename C> void cont_history_update(const C&, const BaseMove&, std::span<const BaseMove> quiets);
        template<typename C> void cont_history_fail_low(const C&);
        template<typename C> void cont_history_tt_cutoff(const C&);

    #if CORRECTION_HISTORY
        score_t eval_correction(const State& state) const
        {
            return _pawn_correction[state.turn][pawn_correction_index(state)] / CORRECTION_GRAIN;
        }
    #endif /* CORRECTION_HISTORY */

        void update_correction(Context&, score_t alpha);

        void update_stats(const Context&);

        static size_t max_hash_size();

        /* return size of hash table */
        static size_t get_hash_size();

        /* set hash table size in MB */
        static void set_hash_size(size_t);

        size_t tb_hits() const { return _tb_hits; }
    };


    /*
     * https://www.chessprogramming.org/History_Heuristic
     * https://www.chessprogramming.org/Relative_History_Heuristic
     */
    INLINE const std::pair<int, int>&
    TranspositionTable::historical_counters(const State& state, Color turn, const Move& move) const
    {
        ASSERT(move);

    #if USE_BUTTERFLY_TABLES
        return _hcounters[turn].lookup(move);
    #else
        const auto pt = state.piece_type_at(move.from_square());
        return _hcounters[turn].lookup(pt, move);
    #endif /* USE_BUTTERFLY_TABLES */
    }


    INLINE float
    TranspositionTable::history_score(int ply, const State& state, Color turn, const Move& move) const
    {
        float score = 0;
        if (ply < PLY_HISTORY_MAX)
        {
            const auto& h = _ply_history[ply][turn].lookup(move);
            if (h.second)
                score = h.first / double(h.second * HISTORY_SCORE_DIV);
        }
        const auto& counters = historical_counters(state, turn, move);
        ASSERT(counters.first <= counters.second);

        /* blend scores */
        return score + (counters.second < 1 ? 0 : (double(HISTORY_SCORE_MUL) * counters.first) / counters.second);
    }


    /* Gravity-style decay: halve both counts at HIST_MAX, preserving the ratio. */
    INLINE void saturate_history_update(std::pair<int, int>& c, int delta_first)
    {
        if (c.second >= HIST_MAX)
        {
            c.first  /= 2;
            c.second /= 2;
        }
        c.first += delta_first;
        ++c.second;
    }


    INLINE void TranspositionTable::history_update_non_cutoffs(const Move& move)
    {
        if (move)
        {
            ASSERT(move._state);
            ASSERT(!move._state->is_capture());

            const auto turn = !move._state->turn; /* side that moved */
        #if USE_BUTTERFLY_TABLES
            auto& counters = _hcounters[turn][move];
        #else
            const auto pt = move._state->piece_type_at(move.to_square());
            auto& counters = _hcounters[turn].lookup(pt, move);
        #endif /* USE_BUTTERFLY_TABLES */

            saturate_history_update(counters, 0);
        }
    }


    INLINE void TranspositionTable::history_update_cutoffs(const Move& move)
    {
        ASSERT(move);
        ASSERT(move._state);
        ASSERT(!move._state->is_capture());

        const auto turn = !move._state->turn; /* side that moved */

    #if USE_BUTTERFLY_TABLES
        auto& counts = _hcounters[turn][move];
    #else
        const auto pt = move._state->piece_type_at(move.to_square());
        ASSERT(pt != chess::PieceType::NONE);
        auto& counts = _hcounters[turn].lookup(pt, move);
    #endif /* USE_BUTTERFLY_TABLES */
        saturate_history_update(counts, 1);
    }


    template<typename C>
    INLINE BaseMove TranspositionTable::lookup_countermove(const C& ctxt) const
    {
    #if USE_BUTTERFLY_TABLES
        return _countermoves[ctxt.turn()].lookup(ctxt._move);
    #else
        const auto pt = ctxt.state().piece_type_at(ctxt._move.to_square());
        return _countermoves[ctxt.turn()].lookup(pt, ctxt._move);
    #endif /* USE_BUTTERFLY_TABLES */
    }


    template<typename C>
    INLINE const int16_t* TranspositionTable::lookup(C& ctxt)
    {
        if (ctxt.is_root() || ctxt._excluded)
            return nullptr;

        /* expect repetitions to be dealt with before calling into this function */
        ASSERT(!ctxt.is_repeated());

        if (!ctxt.tt_entry().is_valid() || ctxt.tt_entry()._depth < ctxt.depth())
            StorageView<HashTable::Result>::store(ctxt._state->tt_result, ctxt._state->has_tt_result, _table.probe(ctxt.state(), ctxt.depth()));
        else
            ASSERT(ctxt.tt_entry()._hash == ctxt.state().hash());

        /* the probe above may reset the slot; null move verification must not write back */
        if (ctxt._is_null_verify)
            ctxt.tt_result()._replacement_slot = -1;

        if (ctxt.tt_entry().is_valid())
        {
            ASSERT(ctxt.tt_entry().matches(ctxt.state()));

            if constexpr(EXTRA_STATS)
                ++_hits;
        }

        /* http://www.talkchess.com/forum3/viewtopic.php?topic_view=threads&p=305236&t=30788 */
        if (!ctxt.is_pv_node() && !ctxt.is_retry())
        {
            if (auto value = ctxt.tt_entry().lookup_score(ctxt))
            {
                ctxt._score = *value;

                if (CONTINUATION_HISTORY && ctxt.tt_entry().is_lower())
                    cont_history_tt_cutoff(ctxt);

                return value;
            }

        #if TT_SPILLED_BOUNDS
            SpilledBounds::Bounds spilled;
            if (_table.spilled_bounds().lookup(ctxt.state().hash(), spilled))
            {
                const bool lower_cut = spilled.lower_depth >= ctxt.depth() && spilled.lower >= ctxt._beta;
                const bool upper_cut = spilled.upper_depth >= ctxt.depth() && spilled.upper <= ctxt._alpha;

                /* crossed bounds: the deeper one wins */
                if (lower_cut && (!upper_cut || spilled.lower_depth >= spilled.upper_depth))
                    return &(ctxt._score = spilled.lower);

                if (upper_cut)
                    return &(ctxt._score = spilled.upper);
            }
        #endif /* TT_SPILLED_BOUNDS */
        }

        if (ctxt._move)
            ctxt.set_counter_move(lookup_countermove(ctxt));

        return nullptr;
    }


    template<TT_Type T, typename C>
    INLINE void TranspositionTable::store(C& ctxt, int depth, score_t alpha)
    {
        ASSERT(ctxt._score > SCORE_MIN);
        ASSERT(ctxt._score < SCORE_MAX);

        if (ctxt.tt_result()._replacement_slot >= 0)
        {
            auto type = T;

            /* type unknown at compile-time? */
            if constexpr(T == TT_Type::NONE)
            {
                type = TT_Type::EXACT;
                if (ctxt._score >= ctxt._beta)
                {
                    type = TT_Type::LOWER;
                }
                else if (ctxt._score <= alpha)
                {
                    type = TT_Type::UPPER;
                }
            }

            update_entry(ctxt, ctxt.tt_entry(), type, depth);
            _table.store(ctxt.tt_result());
        }
    }


    template<typename C>
    INLINE void TranspositionTable::store_countermove(C& ctxt)
    {
        if (ctxt._move)
        {
            ASSERT(ctxt._cutoff_move);
    #if USE_BUTTERFLY_TABLES
            _countermoves[ctxt.turn()][ctxt._move] = ctxt._cutoff_move;
    #else
            const auto pt = ctxt.state().piece_type_at(ctxt._move.to_square());
            _countermoves[ctxt.turn()].lookup(pt, ctxt._move) = ctxt._cutoff_move;
    #endif /* USE_BUTTERFLY_TABLES */

            ctxt.set_counter_move(ctxt._cutoff_move);
        }
    }


    /* Rows keyed by the moves that led to ctxt, most recent first; returns how many. */
    template<typename C>
    INLINE int TranspositionTable::lookup_cont_history_rows(const C& ctxt, ContinuationRow* rows[])
    {
        int count = 0;

        for (const C* prev = &ctxt; count < CONT_HISTORY_PLIES && prev && prev->_move; prev = prev->_parent)
        {
            const auto piece_type = prev->state().piece_type_at(prev->_move.to_square());
            rows[count] = &_cont_history[ctxt.turn()][count].lookup(piece_type, prev->_move);
            ++count;
        }
        return count;
    }


    /* Call f with the table entry of move (made at ctxt) keyed by each of the previous moves. */
    template<typename C, typename F>
    INLINE void TranspositionTable::visit_cont_history(const C& ctxt, const BaseMove& move, F&& f)
    {
        const auto piece_type = ctxt.state().piece_type_at(move.from_square());
        const auto to_square = move.to_square();

        for (auto* row : ctxt.cont_history_rows())
            f((*row)[piece_type][to_square]);
    }


    template<typename C>
    INLINE float TranspositionTable::cont_history_score(const C& ctxt, const BaseMove& move) const
    {
        int score = 0;
        visit_cont_history(ctxt, move, [&score](int16_t value) { score += value; });

        return float(CONT_HISTORY_MUL) * score / CONT_HISTORY_MAX;
    }


    template<typename C>
    INLINE void TranspositionTable::cont_history_adjust(const C& ctxt, const BaseMove& move, int delta)
    {
        visit_cont_history(ctxt, move, [delta](int16_t& value)
        {
            /* gravity: the closer to the bound, the smaller the change */
            value += delta - value * abs(delta) / CONT_HISTORY_MAX;
        });
    }


    /* Bonus for the move that caused the cutoff, malus for the quiet moves searched before it. */
    template<typename C>
    INLINE void TranspositionTable::cont_history_update(const C& ctxt, const BaseMove& move, std::span<const BaseMove> quiets)
    {
        const int bonus = std::min<int>(CONT_HISTORY_BONUS * ctxt.depth(), CONT_HISTORY_BONUS_MAX);

        cont_history_adjust(ctxt, move, bonus);

        for (const auto& quiet : quiets)
            cont_history_adjust(ctxt, quiet, -bonus);
    }


    /*
     * ctxt._score <= alpha -> ctxt (STM) is refuted -> ctxt._move is strong, parent._move is refuted.
     * The parent's cutoff update already credits ctxt._move; add more only on surprise, i.e.
     * ctxt._move searched late, or ctxt._score well below static eval.
     */
    template<typename C>
    INLINE void TranspositionTable::cont_history_fail_low(const C& ctxt)
    {
        if (ctxt.is_root()
            || !ctxt._move
            || ctxt._excluded
            || ctxt._is_null_verify
            || ctxt.is_capture()
            || ctxt.is_promotion()
            || ctxt.is_check()
            || ctxt.depth() < HISTORY_MIN_DEPTH)
            return;

        ASSERT(ctxt._parent);
        auto& parent = *ctxt._parent;
        const auto eval = ctxt.static_eval();

        const bool late = parent.next_move_index() > CONT_HISTORY_FAIL_LOW_MOVES;
        const bool below_eval = is_valid(eval) && ctxt._score + CONT_HISTORY_FAIL_LOW_MARGIN <= eval;
        const int scale = CONT_HISTORY_FAIL_LOW_LATE * late + CONT_HISTORY_FAIL_LOW_EVAL * below_eval;

        if (scale == 0)
            return;

        const int bonus = std::min<int>(CONT_HISTORY_BONUS * ctxt.depth(), CONT_HISTORY_BONUS_MAX) * scale / 100;
        cont_history_adjust(parent, ctxt._move, bonus);
    }


    /* A TT cutoff skips the move loop, so credit the quiet best move from the entry here. */
    template<typename C>
    INLINE void TranspositionTable::cont_history_tt_cutoff(const C& ctxt)
    {
        const auto& move = ctxt.tt_entry()._best_move;

        if (!move
            || move.promotion()
            || ctxt.state().is_capture(move)
            || ctxt.depth() < HISTORY_MIN_DEPTH)
            return;

        const int bonus = std::min<int>(CONT_HISTORY_BONUS * ctxt.depth(), CONT_HISTORY_BONUS_MAX) * CONT_HISTORY_TT_SCALE / 100;
        cont_history_adjust(ctxt, move, bonus);
    }


    void stop_threads();

} /* namespace search */
