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
/*
 * TranspositionTable and related data structs.
 * Search algorithms: Negamax with TranspositionTable, MTD(f)
 */
#include <memory>
#include <sstream>
#include <utility>
#include "context.h"
#include "search.h"
#include "thread_pool.hpp"
#include "utility.h"

#if USE_ENDTABLES
#include "tbprobe.h"
#endif

#if __linux__
#include <fstream>
#include <limits>
#include <sys/sysinfo.h>
#elif __APPLE__
#include <mach/mach.h>
#elif _WIN32
#include "ms_windows.h"
#endif /* _WIN32 */


using namespace chess;
using namespace search;


static size_t mem_avail()
{
#if USE_MMAP_HASH_TABLE
    if (sizeof(void*) == 8)
        return 32 * 1024 * ONE_MEGABYTE;
    else
        return 1024 * ONE_MEGABYTE;
#else
#if __linux__
    std::ifstream meminfo("/proc/meminfo");
    std::string key;
    size_t kb = 0;
    while (meminfo >> key >> kb)
    {
        if (key == "MemAvailable:")
            return kb * 1024;
        meminfo.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }

    struct sysinfo info = {};
    if (sysinfo(&info) == 0)
        return size_t(info.freeram) * info.mem_unit;

#elif __APPLE__
    vm_size_t page_size = 0;
    vm_statistics64_data_t vm_stats = {};
    mach_port_t mach_port = mach_host_self();
    on_scope_exit cleanup([&mach_port]() {
        mach_port_deallocate(mach_task_self(), mach_port);
    });
    mach_msg_type_number_t count = sizeof(vm_stats) / sizeof(natural_t);

    if (host_page_size(mach_port, &page_size) == KERN_SUCCESS &&
        host_statistics64(mach_port, HOST_VM_INFO, (host_info64_t)&vm_stats, &count) == KERN_SUCCESS)
    {
        return static_cast<size_t>(vm_stats.free_count * page_size);
    }
#elif _WIN32
    MEMORYSTATUSEX statex = {};
    statex.dwLength = sizeof (statex);

    if (::GlobalMemoryStatusEx(&statex))
        return statex.ullAvailVirtual;
#endif
    /* failover to psutil via Cython */
    return static_cast<size_t>(cython_wrapper::call(search::Context::_vmem_avail));

#endif /* USE_MMAP_HASH_TABLE */
}


HashTable TranspositionTable::_table(DEFAULT_HASH_TABLE_SIZE);


TranspositionTable::TranspositionTable(const TranspositionTable& other)
    : _countermoves{other._countermoves[BLACK], other._countermoves[WHITE]}
    , _killer_moves(other._killer_moves)
    , _hcounters{other._hcounters[BLACK], other._hcounters[WHITE]}
    , _cont_history(other._cont_history)
#if CORRECTION_HISTORY
    , _pawn_correction{other._pawn_correction[BLACK], other._pawn_correction[WHITE]}
#endif /* CORRECTION_HISTORY */
    , _tid(other._tid)
    , _iteration(other._iteration)
    , _eval_depth(other._eval_depth)
    , _ply_history(other._ply_history)
    , _w_alpha(other._w_alpha)
    , _w_beta(other._w_beta)
    , _reset_window(other._reset_window)
    , _analysis(other._analysis)
{
}


TranspositionTable& TranspositionTable::operator=(TranspositionTable other) noexcept
{
    swap(other);
    return *this;
}


void TranspositionTable::swap(TranspositionTable& other) noexcept
{
    using std::swap;

    swap(_countermoves[BLACK], other._countermoves[BLACK]);
    swap(_countermoves[WHITE], other._countermoves[WHITE]);
    swap(_killer_moves, other._killer_moves);
    swap(_hcounters[BLACK], other._hcounters[BLACK]);
    swap(_hcounters[WHITE], other._hcounters[WHITE]);
    swap(_cont_history, other._cont_history);
#if CORRECTION_HISTORY
    swap(_pawn_correction[BLACK], other._pawn_correction[BLACK]);
    swap(_pawn_correction[WHITE], other._pawn_correction[WHITE]);
#endif /* CORRECTION_HISTORY */
    swap(_tid, other._tid);
    swap(_iteration, other._iteration);
    swap(_eval_depth, other._eval_depth);
    swap(_ply_history, other._ply_history);
    swap(_w_alpha, other._w_alpha);
    swap(_w_beta, other._w_beta);
    swap(_reset_window, other._reset_window);
    swap(_analysis, other._analysis);
}


/* static */ size_t TranspositionTable::max_hash_size()
{
    const size_t cur_size = _table.byte_capacity();
    const size_t max_mem = mem_avail() + cur_size;

    return max_mem / ONE_MEGABYTE;
}


/* static */ size_t TranspositionTable::get_hash_size()
{
    return _table.byte_capacity() / ONE_MEGABYTE;
}


/* static */ void TranspositionTable::set_hash_size(size_t MB)
{
    bool ok = true;
    try
    {
        _table.resize(MB);
    }
    catch (...)
    {
        ok = false;
    }
    if (ok)
    {
        std::ostringstream out;
        out << "set_hash_size: requested=" << MB << " new="
            << get_hash_size() << " free=" << mem_avail() / ONE_MEGABYTE;

        Context::log_message(LogLevel::DEBUG, out.str());
    }
    else
    {
        Context::log_message(LogLevel::ERROR, "set_hash_size: failed.");
    }
}


/* Prepare for new search. This clears MOST of the state.
 * Before a new game, _ply_history, _killer_moves and the
 * thread-shared hash_table must be also cleared.
 */
void TranspositionTable::clear()
{
    _iteration = 0;
    _eval_depth = 0;

    /* Clear aspiration window */
    _w_alpha = SCORE_MIN;
    _w_beta = SCORE_MAX;
    _reset_window = false;

    /* Clear metrics */
    _check_nodes = 0;
    _eval_count = 0;
    _endgame_nodes = 0;
    _futility_prune_count = 0;
    _history_counters = 0;
    _history_counters_hit = 0;
    _hits = 0;
    _late_move_prune_count = 0;
    _nodes = 0;
    _nps = 0; /* nodes per second */
    _null_move_cutoffs = 0;
    _null_move_failed = 0;
    _null_move_not_ok = 0;
    _reductions = 0;
    _retry_reductions = 0;
    _tb_hits = 0;

    clear_history();
}


void TranspositionTable::clear_history()
{
    for (auto color : { BLACK, WHITE })
    {
        _countermoves[color].clear();
        _hcounters[color].clear();
    }

    for (auto& tables : _cont_history)
        for (auto& table : tables)
            table.clear();

    _table.increment_generation();
}


void TranspositionTable::init(bool new_game)
{
    clear();

    if (new_game)
    {
        search::Context::log_message(LogLevel::DEBUG, "init: game");
        _table.clear(true);

        Context::clear_caches_and_stacks();

        _killer_moves.fill({});
        _ply_history.fill({});
        Context::set_last_search(SCORE_MIN, 0);
    #if CORRECTION_HISTORY
        _pawn_correction[BLACK].fill(0);
        _pawn_correction[WHITE].fill(0);
    #endif /* CORRECTION_HISTORY */
    }
    else
    {
        search::Context::log_message(LogLevel::DEBUG, "init: search");
        shift_left_2(_killer_moves.begin(), _killer_moves.end());
        shift_left_2(_ply_history.begin(), _ply_history.end());
    }

    _eval_depth = 0; /* Reset selective depth */
}


/* skip bounds that do not contradict the static eval */
void TranspositionTable::update_correction(Context& ctxt, score_t alpha)
{
#if CORRECTION_HISTORY
    const auto score = ctxt._score;
    const auto eval = ctxt._eval_uncorrected;

    if (!is_valid(eval)
        || ctxt.is_root()
        || ctxt._excluded
        || ctxt.is_cancelled()
        || ctxt.depth() < 1
        || ctxt.is_check()
        || abs(score) >= MATE_HIGH
        || abs(eval) >= MATE_HIGH
        || (ctxt._best_move && ctxt.state().is_capture(ctxt._best_move))
        || (score >= ctxt._beta && score <= ctxt._eval)
        || (score <= alpha && score >= ctxt._eval))
        return;

    auto& entry = _pawn_correction[ctxt.turn()][pawn_correction_index(ctxt.state())];

    const int weight = std::min(ctxt.depth() + 1, CORRECTION_WEIGHT_MAX);
    const int limit = CORRECTION_MAX * CORRECTION_GRAIN;
    const int error = std::clamp<int>(score - eval, -CORRECTION_MAX, CORRECTION_MAX);
    const int value = (entry * (CORRECTION_WEIGHT_SCALE - weight) + error * CORRECTION_GRAIN * weight) / CORRECTION_WEIGHT_SCALE;

    entry = std::clamp(value, -limit, limit);
#endif /* CORRECTION_HISTORY */
}


/* static */ double TranspositionTable::usage()
{
    return (100.0 * _table.size()) / _table.capacity();
}


void TranspositionTable::update_stats(const Context& ctxt)
{
    if (ctxt.is_check())
        ++_check_nodes;

    if (ctxt.state().is_endgame())
        ++_endgame_nodes;
}


bool TranspositionTable::update_and_store(Context& ctxt, TT_Type tt_type)
{
    if (ctxt.depth() > 0 && ctxt.tt_result()._replacement_slot >= 0)
    {
        update_entry(ctxt, ctxt.tt_entry(), tt_type, ctxt.depth());
        _table.store(ctxt.tt_result());
        return true;
    }

    return false;
}


void TranspositionTable::update_entry(Context& ctxt, TT_Entry& entry, TT_Type type, int depth)
{
    ASSERT(ctxt._score > SCORE_MIN);
    ASSERT(ctxt._score < SCORE_MAX);

    if (type == TT_Type::LOWER || type == TT_Type::EXACT)
    {
        entry._best_move = ctxt._best_move;
    }
    entry._type = type;
    entry._generation = _table.generation();
    /* A position once on the PV keeps its flag. */
    entry._pv = ctxt.is_pv_node() || (entry._hash == ctxt.state().hash() && entry._pv);
    entry._eval = ctxt.uncorrected_eval(); /* static eval */
    entry._value = ctxt._score;
    entry._hash_move = ctxt._best_move;
    entry._hash = ctxt.state().hash();
    entry._depth = depth;
}


void TranspositionTable::store_killer_move(const Context& ctxt)
{
    ASSERT(STORE_DRAW_SCORES || ctxt._score); /* do not store draws */

#if KILLER_MOVE_HEURISTIC
    ASSERT(ctxt._ply < PLY_MAX);

    if (ctxt.depth() < KILLER_MOVES_MIN_DEPTH)
        return;

    const auto& move = ctxt._cutoff_move;
    if (!move)
        return;

    ASSERT(!ctxt.state().is_capture(move));

    auto& killers = _killer_moves[ctxt._ply];

    if (killers[0] != move)
    {
        killers[1] = killers[0];
        killers[0] = move;
        killers[0]._score = ctxt._score;
        killers[0]._state = nullptr; /* prevent accidental use */
    }
#endif /* KILLER_MOVE_HEURISTIC */
}


/*
 * https://www.stmintz.com/ccc/index.php?id=76542
 */
NOINLINE bool verify_null_move(Context& ctxt, Context& null_move_ctxt)
{
    /* consistency checks */
    ASSERT(null_move_ctxt.is_null_move());
    ASSERT(ctxt.next_move_index() == 0);
    ASSERT(!ctxt._best_move);
    ASSERT(&ctxt == null_move_ctxt._parent);

    /* ply + 2: see singular extension */
    ContextBuffer buf;
    auto verify_ctxt = ctxt.clone(buf, ctxt._ply + 2);

    ASSERT(verify_ctxt->turn() == ctxt.turn());
    ASSERT(!verify_ctxt->is_null_move());

    verify_ctxt->set_tt(ctxt.get_tt());
    verify_ctxt->_max_depth = verify_ctxt->_ply + std::max<int>(NULL_MOVE_MIN_DRAUGHT, null_move_ctxt.depth());
    verify_ctxt->_alpha = ctxt._beta - 1;
    verify_ctxt->_beta = ctxt._beta;
    verify_ctxt->_score = SCORE_MIN;
    verify_ctxt->_multicut_allowed = ctxt._multicut_allowed;
    verify_ctxt->_null_move_allowed[0] = ctxt._null_move_allowed[0];
    verify_ctxt->_null_move_allowed[1] = ctxt._null_move_allowed[1];
    verify_ctxt->_null_move_allowed[ctxt.turn()] = false;
    verify_ctxt->_nnue_prev_offs = 3; /* skip 2 plies */
    verify_ctxt->_is_null_verify = true;

    if (negamax(*verify_ctxt, *ctxt.get_tt()) >= ctxt._beta)
        return true; /* verification successful */

    if constexpr(EXTRA_STATS)
        ++ctxt.get_tt()->_null_move_failed;

    return false;
}


/*
 * https://www.chessprogramming.org/Multi-Cut
 * https://skemman.is/bitstream/1946/9180/1/research-report.pdf
 */
static bool multicut(Context& ctxt, TranspositionTable& table)
{
    if (ctxt.is_root()
        || !ctxt._multicut_allowed
        || ctxt.depth() <= 5
        || ctxt.is_pv_node()
        || ctxt._excluded
        || ctxt.is_mate_bound()
        || ctxt.is_evasion()
        || ctxt.is_check()
       )
        return false;

    /* try only if this position has failed high before */
    if (!ctxt.tt_entry().is_lower() || ctxt.tt_entry()._value + MULTICUT_MARGIN < ctxt._beta)
        return false;

    const auto& state = ctxt.state();

    if (state.passed_pawns(!state.turn, BB_RANK_2 | BB_RANK_7) != BB_EMPTY)
        return false;

    /* side to move has only king and pawns? */
    if (state.just_king_and_pawns())
        return false;

    int move_count = 0, cutoffs = 0;
    const auto reduction = (ctxt.depth() - 1) / 2;

    BaseMove best_move;
    score_t best_score = SCORE_MIN;

    while (auto next_ctxt = ctxt.next(false, 0, move_count))
    {
        next_ctxt->_multicut_allowed = false;
        next_ctxt->_max_depth -= reduction;

        const auto score = -negamax(*next_ctxt, table);

        if (ctxt.is_cancelled())
            return false;

        if (score >= ctxt._beta)
        {
            if (!best_move || score > best_score)
            {
                best_score = score;
                best_move = next_ctxt->_move;
            }

            if (++cutoffs >= MULTICUT_C)
            {
                ctxt._score = score >= MATE_HIGH ? ctxt._beta : score;
                ctxt._best_move = best_move;
                return true;
            }
        }

        if (++move_count >= MULTICUT_M)
            break;
    }

    ASSERT(ctxt._score == SCORE_MIN);
    ctxt.rewind();

    ASSERT(ctxt.next_move_index() == 0);

    return false;
}


#if USE_ENDTABLES
/*
 * Syzygy endgame tablebase probing (https://www.chessprogramming.org/Syzygy_Bases).
 */
static bool probe_endtables(Context& ctxt, TranspositionTable& table)
{
    if (!ctxt.is_root() && !ctxt._excluded && ctxt.can_probe_endtables())
    {
        const auto& board = ctxt.state();
        const auto result = ::tb_probe_wdl(
            board.occupied_co(WHITE),
            board.occupied_co(BLACK),
            board.kings,
            board.queens,
            board.rooks,
            board.bishops,
            board.knights,
            board.pawns,
            ctxt._fifty,
            board.castling_rights,
            board.en_passant_square == Square::UNDEFINED ? 0 : board.en_passant_square,
            board.turn == WHITE
        );

        if (result != TB_RESULT_FAILED)
        {
            ++table._tb_hits;

            score_t score = 0;
            TT_Type tt_type = TT_Type::EXACT;

            if (result == TB_WIN)
            {
                score = MATE_HIGH - 1 - ctxt._ply;
                tt_type = TT_Type::LOWER;
            }
            else if (result == TB_LOSS)
            {
                score = MATE_LOW + 1 + ctxt._ply;
                tt_type = TT_Type::UPPER;
            }

            if ((tt_type == TT_Type::EXACT) || (tt_type == TT_Type::LOWER ? score >= ctxt._beta : score <= ctxt._alpha))
            {
                ctxt._score = score;

            /* Storing to TT may be a bad idea with MTD(f) -- based on some 2min+2sec empirical play-test evidence. */
            /* Null-window searches pollute TT with artificial bounds, re-probing TB could be cheaper than TT thrashing? */
            #if 0
                table.update_and_store(ctxt, tt_type);
            #endif
                return true;
            }
        }
    }
    return false;
}


static BaseMove best_move_from_tb_result(unsigned result)
{
    ASSERT(result != TB_RESULT_FAILED);
    static constexpr PieceType PROMO_TABLE[5] = {
        PieceType::NONE,
        PieceType::QUEEN,
        PieceType::ROOK,
        PieceType::BISHOP,
        PieceType::KNIGHT,
    };

    const auto promo = TB_GET_PROMOTES(result);
    ASSERT(promo >= 0 && promo < 5);

    return chess::BaseMove(Square(TB_GET_FROM(result)), Square(TB_GET_TO(result)), PROMO_TABLE[promo]);
}


static bool probe_root(Context& ctxt, TranspositionTable& table)
{
    ASSERT(ctxt.is_root());

    /* tb_probe_root not thread-safe, main-thread only */
    if (ctxt.tid() == 0 && ctxt.can_probe_endtables())
    {
        const auto& board = ctxt.state();
        const auto result = tb_probe_root(
            board.occupied_co(WHITE),
            board.occupied_co(BLACK),
            board.kings,
            board.queens,
            board.rooks,
            board.bishops,
            board.knights,
            board.pawns,
            ctxt._fifty,
            board.castling_rights,
            board.en_passant_square == Square::UNDEFINED ? 0 : board.en_passant_square,
            board.turn,
            nullptr);

        if (result == TB_RESULT_CHECKMATE || result == TB_RESULT_STALEMATE)
            return false; /* terminal: normal search scores it correctly */

        if (result != TB_RESULT_FAILED)
        {
            ++table._tb_hits;

            const auto wdl = TB_GET_WDL(result);
            const auto dtz = TB_GET_DTZ(result);

            switch (wdl)
            {
                case TB_LOSS:
                   /* Fall through to normal search. Do not use the move from the
                    * probe result - search will find the move that maximizes
                    * resistance (longest mate) among equivalent losing moves --
                    * don't make it easy for the opponent. Do not impose the TB
                    * score as a window bound either: WDL probes fail inside the
                    * tree whenever the halfmove clock is non-zero, so the search
                    * cannot corroborate the bound and only thrashes against it.
                    */
                    break;

                case TB_BLESSED_LOSS:
                case TB_DRAW:
                case TB_CURSED_WIN:
                    ctxt._score = 0;
                    ctxt._best_move = best_move_from_tb_result(result);
                    return true;

                case TB_WIN:
                    ctxt._score = MATE_HIGH - dtz;
                    ctxt._best_move = best_move_from_tb_result(result);
                    return true;
            }
        }
    }
    return false;
}
#else

static inline bool probe_endtables(Context&, TranspositionTable&) { return false; }
static inline bool probe_root(Context&, TranspositionTable&) { return false; }

#endif /* USE_ENDTABLES */


static INLINE void update_pruned(Context& ctxt, const Context& next, size_t& count)
{
    ASSERT(!ctxt.is_root());
    ++ctxt._pruned_count;

    if constexpr(EXTRA_STATS)
        ++count;
}


score_t search::negamax(Context& ctxt, TranspositionTable& table)
{
    ASSERT(ctxt._beta > SCORE_MIN);
    ASSERT(ctxt._score <= ctxt._alpha);
    ASSERT(ctxt._alpha < ctxt._beta);
    ASSERT(ctxt.is_root() || !ctxt._move || ctxt._move._group < MoveOrder::UNORDERED_MOVES);
    ASSERT(ctxt.get_tt() == &table);

    if (ctxt.is_root())
    {
        /* MultiPV ranks root moves by searching them */
        if (MULTIPV == 1 && probe_root(ctxt, table))
            return ctxt._score;
    }
    else
    {
        if (ctxt.is_fifty_move_rule_draw())
            return 0;

        /* Update the Zobrist hash incrementally. */
        zobrist_update(ctxt._parent->state(), ctxt._move, *ctxt._state);

        if (ctxt.is_repeated())
            return 0;
        /*
         * Mating distance pruning: skip the search if a shorter mate was found.
         * https://www.chessprogramming.org/Mate_Distance_Pruning
         */
        ctxt._alpha = std::max(checkmated(ctxt._ply), ctxt._alpha);
        ctxt._beta = std::min(checkmating(ctxt._ply + 1), ctxt._beta);

        if (ctxt._alpha >= ctxt._beta)
        {
            return ctxt._score = ctxt._alpha;
        }
    }

    if (ctxt.is_cancelled())
        return ctxt._score = 0;

    /*
     * https://www.chessprogramming.org/Node_Types#PV
     */
    ctxt._is_pv = ctxt._algorithm > NEGAMAX
        && !ctxt.is_null_move()
        && (ctxt.is_leftmost() || ctxt._alpha + 1 < ctxt._beta);

    /* prevent overflow */
    ctxt._max_depth = std::min<int>(ctxt._max_depth, PLY_MAX - 1);

    if (ctxt._alpha + 1 < ctxt._beta)
    {
        ASSERT(ctxt._algorithm != NEGASCOUT || ctxt.is_leftmost() || ctxt.is_retry() || ctxt.is_first_pv_move());
    }

    ASSERT(!ctxt.is_retry() || ctxt._can_forward_prune == -1);

    if constexpr(!COUNT_VALID_MOVES_AS_NODES)
        ++table._nodes;

    /* transposition table lookup */
    if (const auto* p = table.lookup(ctxt))
    {
        ASSERT(ctxt._score == *p);
        ASSERT(!ctxt._excluded);

        ctxt._prune_reason = PruneReason::PRUNE_TT;
        return *p;
    }

    const score_t entry_alpha = ctxt._alpha;

    if (ctxt.is_leaf())
    {
        ctxt._score = ctxt.evaluate();

        ASSERT(ctxt._score > SCORE_MIN);
        ASSERT(ctxt._score < SCORE_MAX);
    }
    else if (probe_endtables(ctxt, table))
    {
        ctxt._prune_reason = PruneReason::PRUNE_END_TABLES;
        return ctxt._score;
    }
    else
    {
        ASSERT(ctxt._alpha < ctxt._beta);
        auto eval = ctxt.tt_entry()._eval;
        if (is_valid(eval))
        {
            ASSERT(!ctxt.is_root());
            ctxt._eval = eval;
            ctxt.correct_eval();
            eval = ctxt._eval;
        }
        else
        {
            ctxt.eval_with_nnue();
            eval = ctxt._eval;
        }

    #if REVERSE_FUTILITY_PRUNING
        /*
         * Reverse futility pruning: static eval stored in TT beats beta by a margin and
         * not in check, and no move w/ scores above MATE_HIGH in the hash table? Prune.
         */
        if (   !ctxt.is_root()
            && !ctxt._excluded /* no reverse pruning during singular extension */
            && !ctxt.is_pv_node()
            && ctxt.depth() > 0
            && ctxt.depth() < 7
            && eval < MATE_HIGH
            && eval > ctxt._beta + std::max<score_t>(REVERSE_FUTILITY_MARGIN * ctxt.depth(), ctxt.improvement<THEM>())
            && !ctxt.is_check())
        {
            ASSERT(eval > SCORE_MIN);
            ASSERT(eval < SCORE_MAX);

            ctxt._prune_reason = PruneReason::PRUNE_REVERSE_FUTILITY;
            return eval;
        }
    #endif /* REVERSE_FUTILITY_PRUNING */

    #if RAZORING
        if (  !ctxt.is_root()
            && ctxt.depth() > 0
            && eval > SCORE_MIN
            && eval < ctxt._alpha - RAZOR_INTERCEPT - RAZOR_DEPTH_COEFF * pow2(ctxt.depth())
            && eval + eval_captures(ctxt, eval) < ctxt._alpha)
        {
            ctxt._prune_reason = PruneReason::PRUNE_RAZOR;
            return ctxt._alpha;
        }
    #endif /* RAZORING */

        if (multicut(ctxt, table))
        {
            ASSERT(ctxt._score < SCORE_MAX);
            ctxt._prune_reason = PruneReason::PRUNE_MULTICUT;
            return ctxt._score;
        }

        if (!ctxt.is_root())
        {
            /* Internal Iterative Reduction: reduce depth when TT miss means we lack move ordering guidance. */
            if (ctxt.depth() >= 6
                && !ctxt.is_null_move()
                && !ctxt._is_null_verify
                && !ctxt.tt_entry().is_valid()
                && ctxt.is_tactically_quiet()
                && !ctxt.is_retry()
               )
            {
                ctxt._max_depth -= ctxt.is_pv_node() ? 2 : 1;
            }
        #if IMPROVEMENT_EXTENSION
            else
            {
                ctxt._max_depth += ctxt.lmr_eval_feedback();
            }
        #endif /* IMPROVEMENT_EXTENSION */
        }

        bool null_move = ctxt.is_null_move_ok();

        if constexpr(EXTRA_STATS)
            table._null_move_not_ok += !null_move;

        const auto root_depth = table._iteration;
        int move_count = 0, futility = -1;

        std::array<BaseMove, CONT_HISTORY_QUIETS> quiets; /* searched before the cutoff */
        size_t quiet_count = 0;

        score_t a = SCORE_MIN, b = SCORE_MAX, s = SCORE_MIN;

        /* iterate over moves */
        while (auto next_ctxt = ctxt.next(null_move, futility, move_count))
        {
            auto full_depth = next_ctxt->_max_depth; /* for retry; updated after extensions */

            if (next_ctxt->is_null_move())
            {
                null_move = false;

                /* save, in case null-move verification fails */
                a = ctxt._alpha, b = ctxt._beta, s = ctxt._score;
            }
            else
            {
                if constexpr(EXTRA_STATS)
                    table._history_counters += next_ctxt->_move._group == MoveOrder::HISTORY_COUNTERS;

                /* Futility pruning, 2nd pass. */
                /* (1st pass happens during move generation) */
                if (futility > 0)
                {
                    ASSERT(move_count > 0);
                    const auto val = futility - next_ctxt->evaluate_material();

                    if (val < ctxt._alpha && next_ctxt->can_prune<true>())
                    {
                        next_ctxt->_prune_reason = PruneReason::PRUNE_FUTILITY;
                        update_pruned(ctxt, *next_ctxt, table._futility_prune_count);
                        continue;
                    }
                }

                /*
                 * Do not extend at root, or if already deeper than twice the depth at root
                 */
                if (!ctxt.is_root() && ctxt._ply < root_depth * 2)
                {
                #if SINGULAR_EXTENSION
                   /*
                    * https://www.chessprogramming.org/Singular_Extensions
                    *
                    * Implementation adapted from idea in SF:
                    * Check if the move matches a lower-bound TT entry (beta cutoff);
                    * if it does, search with reduced depth; if the result of the search
                    * does not beat beta, it means the move is singular (the only cutoff
                    * in the current position).
                    */
                    if (ctxt.depth() >= (ctxt.is_pv_node() ? SINGULAR_MIN_DEPTH_PV : SINGULAR_MIN_DEPTH_NON_PV)
                        && ctxt.tt_entry().is_lower()
                        && next_ctxt->_move == ctxt.tt_entry()._best_move
                        && abs(ctxt.tt_entry()._value) < MATE_HIGH
                        && !ctxt._excluded
                        && ctxt.tt_entry()._depth >= ctxt.depth() - 3
                       )
                    {
                        ASSERT(is_valid(ctxt.tt_entry()._value));

                        const auto margin = ctxt.tt_entry()._pv && !ctxt.is_pv_node() ? SINGULAR_MARGIN_TT_PV : SINGULAR_MARGIN_NORMAL;
                        const auto s_beta = std::max(score_t(ctxt.tt_entry()._value) - margin * ctxt.depth() / SINGULAR_DEPTH_SCALE, MATE_LOW);

                        /*
                         * Hack: use ply + 2 for the singular search to avoid clobbering
                         * _move_maker's _moves / _states stacks for the current context.
                         */
                        ContextBuffer buf;
                        auto s_ctxt = ctxt.clone(buf, ctxt._ply + 2);
                        s_ctxt->tt_result()._replacement_slot = -1; /* prevent TT writeback */
                        s_ctxt->set_tt(ctxt.get_tt());
                        s_ctxt->_excluded = next_ctxt->_move;
                        s_ctxt->_max_depth = s_ctxt->_ply + (ctxt.depth() - 1) / 2;
                        ASSERT(s_ctxt->depth() == (ctxt.depth() - 1) / 2);
                        s_ctxt->_alpha = s_beta - 1;
                        s_ctxt->_beta = s_beta;
                        s_ctxt->_score = SCORE_MIN;
                        s_ctxt->_multicut_allowed = ctxt._multicut_allowed;
                        s_ctxt->_null_move_allowed[0] = ctxt._null_move_allowed[0];
                        s_ctxt->_null_move_allowed[1] = ctxt._null_move_allowed[1];

                        s_ctxt->_nnue_prev_offs = 3; /* skip 2 plies */

                        const auto eval = negamax(*s_ctxt, table);

                        if (eval < s_beta)
                        {
                            ++next_ctxt->_max_depth; /* extend once */

                            if (!ctxt.is_pv_node()
                                && eval + SINGULAR_DOUBLE_EXT_MARGIN < s_beta
                                && next_ctxt->_double_ext < DOUBLE_EXT_MAX)
                            {
                                ++next_ctxt->_max_depth; /* extend more */
                                ++next_ctxt->_double_ext;
                            }
                        }
                        else if (s_beta >= ctxt._beta)
                        {
                           /*
                            * Got another fail-high from the (reduced) search that skipped the known
                            * cutoff move, so there must be multiple cutoffs, do 2nd multicut pruning.
                            */
                            ctxt._prune_reason = PruneReason::PRUNE_SINGULAR;
                            return s_beta;
                        }
                        else if (ctxt.tt_entry()._value >= ctxt._beta && next_ctxt->can_reduce())
                        {
                            next_ctxt->_max_depth -= 2;
                        }
                    }
                #endif /* SINGULAR_EXTENSION */

                    next_ctxt->extend(); /* apply fractional extensions */
                }

                /* Late-move reduction and pruning */
                full_depth = next_ctxt->_max_depth; /* save before LMR */

                if (move_count && next_ctxt->late_move_reduce(move_count) == LMRAction::Prune)
                {
                    next_ctxt->_prune_reason = PruneReason::PRUNE_LMP;
                    update_pruned(ctxt, *next_ctxt, table._late_move_prune_count);
                    continue;
                }

                if (!next_ctxt->is_retry())
                {
                    ++move_count;
                    if (futility < 0)
                        futility = ctxt.futility_margin();
                }
            }

            /*
             * Recursively search next move; retry at full depth if needed.
             */
            score_t move_score;
            FailHigh fail_high = FailHigh::None;
            for (;;)
            {
                move_score = -negamax(*next_ctxt, table);

                if (ctxt.is_cancelled())
                {
                    if (move_score < SCORE_MAX)
                        ctxt._score = move_score;
                    return ctxt._score;
                }

                fail_high = ctxt.is_beta_cutoff(next_ctxt, move_score);

                if (fail_high != FailHigh::Retry)
                    break;

                /* Retry: reset next_ctxt for full-depth/full-window search */
                next_ctxt->prepare_retry(full_depth);
            }

            if (fail_high == FailHigh::Cutoff)
            {
                ASSERT(ctxt._score == move_score);
                ASSERT(ctxt._cutoff_move || next_ctxt->is_null_move());

                if (next_ctxt->is_null_move())
                {
                    if (ctxt.should_verify_null_move() && !verify_null_move(ctxt, *next_ctxt))
                    {
                        ctxt._alpha = a, ctxt._beta = b, ctxt._score = s;
                        continue;
                    }

                    if constexpr(EXTRA_STATS)
                        ++table._null_move_cutoffs;

                    /* verification not expected to modify ctxt._score */
                    ASSERT(ctxt._score == move_score);

                    /* do not trust checkmate results from heuristic */
                    if (ctxt._score > MATE_HIGH)
                        ctxt._score = ctxt._beta;

                    return ctxt._score;
                }
                else if (!next_ctxt->is_capture() && next_ctxt->is_promotion() == 0)
                {
                    /*
                     * Store data for move reordering heuristics.
                     */

                    /* sanity checks */
                    ASSERT (next_ctxt->_move);
                    ASSERT (next_ctxt->_move == ctxt._cutoff_move);
                    ASSERT (!ctxt.state().is_capture(ctxt._cutoff_move));

                    /* zero may be a path-dependent draw: skipped unless STORE_DRAW_SCORES */
                    if ((STORE_DRAW_SCORES || move_score) && ctxt.depth() > 0)
                    {
                        if (ctxt._ply < PLY_HISTORY_MAX && abs(move_score) < MATE_HIGH)
                        {
                            auto& h = table._ply_history[ctxt._ply][ctxt.turn()][next_ctxt->_move];
                            saturate_history_update(h, next_ctxt->improvement<THEM>() / ctxt.depth());
                        }

                        if (ctxt.depth() >= COUNTER_MOVE_MIN_DEPTH)
                            table.store_countermove(ctxt);

                        if (ctxt._alpha + KILLER_MOVES_DEPTH_MARGIN / ctxt.depth() + KILLER_MOVES_MARGIN >= ctxt._beta)
                            table.store_killer_move(ctxt);

                        if (next_ctxt->depth() >= HISTORY_MIN_DEPTH && !next_ctxt->is_check())
                        {
                            table.history_update_cutoffs(next_ctxt->_move);
                            if constexpr(CONTINUATION_HISTORY)
                                table.cont_history_update(ctxt, next_ctxt->_move, std::span(quiets.data(), quiet_count));
                        }
                    }
                }
                if constexpr(EXTRA_STATS)
                    table._history_counters_hit += (next_ctxt->_move._group == MoveOrder::HISTORY_COUNTERS);

                break; /* found a cutoff */
            }
            else if (!next_ctxt->is_capture() && next_ctxt->depth() >= HISTORY_MIN_DEPTH && !next_ctxt->is_check())
            {
                table.history_update_non_cutoffs(next_ctxt->_move);
                if (CONTINUATION_HISTORY && next_ctxt->_move && quiet_count < quiets.size())
                    quiets[quiet_count++] = next_ctxt->_move;
            }

            /*
             * If the 1st move fails low at root it may be unlikely for the
             * subsequent moves to improve things much (assuming reasonable
             * move ordering); readjust the aspiration window and retry.
             *
             * https://www.chessprogramming.org/PVS_and_Aspiration
             */
            if (ASPIRATION_WINDOW
                && ctxt.is_root()
                && move_count == 1
                && move_score < MATE_HIGH
                && move_score > -MATE_HIGH
                && move_score < table._w_alpha
                && ctxt.tid() == 0 /* main thread */
                && ctxt.evaluate<false>() < table._w_alpha)
            {
                ASSERT(!next_ctxt->is_null_move());
                table._reset_window = true;

                return move_score;
            }
        }
        ASSERT(ctxt._score <= ctxt._alpha || ctxt._best_move);

        if (move_count == 0)
        {
            if (ctxt._excluded || ctxt.has_pruned_moves() || ctxt.has_moves())
                ctxt._score = ctxt.evaluate<false>();
            else
                ctxt._score = ctxt.is_check() ? checkmated(ctxt._ply) : 0;
        }

        ASSERT(ctxt._score < SCORE_MAX);
        ASSERT(ctxt._score > SCORE_MIN);

        if (move_count > 0)
            table.update_correction(ctxt, entry_alpha);

        if (CONTINUATION_HISTORY && move_count > 0 && ctxt._score <= entry_alpha)
            table.cont_history_fail_low(ctxt);
    }

    /*
     * The conventional wisdom is to not store root nodes
     * (https://www.stmintz.com/ccc/index.php?id=93686)
     */
    if ((STORE_DRAW_SCORES || ctxt._score) && !ctxt.is_root() && ctxt.depth() > 0 && !ctxt._excluded && !ctxt.is_cancelled())
    {
        table.store(ctxt, ctxt.depth(), entry_alpha);
    }

    if constexpr(EXTRA_STATS)
        table.update_stats(ctxt);

    return ctxt._score;
}


/*
 * https://en.wikipedia.org/wiki/MTD(f)
 */
score_t search::mtdf(Context& ctxt, score_t first, TranspositionTable& table)
{
    ASSERT_ALWAYS(ctxt._algorithm == Algorithm::MTDF);
    ASSERT_ALWAYS(ctxt.is_root());

    if (first == 0 && table._iteration == 1)
        first = ctxt.evaluate<true>();

    auto lower = ctxt._alpha;
    auto upper = ctxt._beta;

    auto g = first;

    table._pass = 0;

    while (lower < upper)
    {
#if MTDF_CSTAR_BISECT
        /*
            https://people.csail.mit.edu/plaat/mtdf.html

            "In MTD terms the idea of C* is to bisect the interval formed by the upper
            and lower bounds, reducing the number of AlphaBetaWithMemory calls. On the
            down side, bisection yields a value for the search window, beta, that turns
            out to be not as efficient as MTD(f)'s choice."
        */

        auto b = (lower + upper + 1) / 2;
#else

        auto b = std::max(g, lower + 1);

#endif /* MTDF_CSTAR_BISECT */

        ctxt._score = std::max<score_t>(SCORE_MIN, b - 1);
        ctxt._alpha = b - 1;
        ctxt._beta = b;

        g = negamax(ctxt, table);

        ASSERT(g < SCORE_MAX); /* sanity check */

        if (ctxt.is_cancelled() || table._reset_window)
            break;

        if (g < b)
            upper = g;
        else
            lower = g;

        ctxt.reset(MTDF_REORDER_MOVES, false);

        table._pass++;
        table._reset_window = false;
    }

    return (ctxt._score = g);
}


static score_t search_iteration(Context& ctxt, TranspositionTable& table, score_t prev_score)
{
    score_t score = 0;

    switch (ctxt._algorithm)
    {
    case Algorithm::NEGAMAX:
    case Algorithm::NEGASCOUT:
        score = negamax(ctxt, table);
        break;

    case Algorithm::MTDF:
        score = mtdf(ctxt, prev_score, table);
        break;

    default:
        ASSERT_ALWAYS(false);
    }

    if (ctxt._best_move)
    {
        ctxt._prev = ctxt._best_move; /* save for next iteration */
    }
    else
    {
        ctxt._best_move = ctxt._prev;
    }
    return score;
}

#if SMP
/****************************************************************************
 * Lazy SMP. https://www.chessprogramming.org/Lazy_SMP
 ****************************************************************************/
using ThreadPool = thread_pool<std::vector<std::function<void()>>, false>;

static std::unique_ptr<ThreadPool> threads;

static size_t start_threads()
{
    Context::ensure_stacks();

    if (!threads || threads->get_thread_count() + 1 != size_t(SMP_CORES))
    {
        if (SMP_CORES <= 1)
            return 0;

        threads = std::make_unique<ThreadPool>(SMP_CORES - 1);
        Context::log_message(LogLevel::INFO, "Started engine threads");
    }

    return threads->get_thread_count();
}


void search::stop_threads()
{
    if (threads)
    {
        threads.reset();
        Context::log_message(LogLevel::INFO, "Stopped engine threads");
    }
}


struct TaskData
{
    Context* _ctxt = nullptr;
    TranspositionTable _tt;
    ContextBuffer _raw_mem;
};


/*
 * Ctor and dtor set up / clean up a multi-threaded search iteration.
 */
class SMPTasks
{
    SMPTasks(const SMPTasks&) = delete;
    SMPTasks& operator=(const SMPTasks&) = delete;

    Context& _root;

public:
    /* static, preserve TTs between iterations */
    static std::vector<TaskData> _tables;


    SMPTasks(Context& ctxt, TranspositionTable& table, score_t score)
        : _root(ctxt)
    {
        const auto thread_count = start_threads();
        ASSERT(thread_count + 1 == size_t(SMP_CORES));

        if (table._iteration == 1)
        {
            _tables.resize(thread_count);
            for (size_t i = 0; i != thread_count; ++i)
                _tables[i]._tt = table;

            /* run 1st iteration on one thread only */
            return;
        }

        for (size_t i = 0; i < thread_count; ++i)
        {
            _tables[i]._tt._iteration = table._iteration;

            _tables[i]._ctxt = _root.clone(_tables[i]._raw_mem);
            _tables[i]._tt._w_alpha = _tables[i]._ctxt->_alpha;
            _tables[i]._tt._w_beta = _tables[i]._ctxt->_beta;
            _tables[i]._ctxt->_max_depth += (i % 2) == 0;
            _tables[i]._ctxt->set_tt(&_tables[i]._tt);

            /* pass context and TT pointers to thread task */
            auto t_ctxt = _tables[i]._ctxt;
            auto tt = &_tables[i]._tt;

            threads->push_task([t_ctxt, tt, score]() mutable {
                tt->_tid = ThreadPool::thread_id();
                cpu::update_thread_binding();
                search_iteration(*t_ctxt, *tt, score);
            });
        }
    }

    ~SMPTasks()
    {
        if (threads)
        {
            Context::cancel();
            threads->wait_for_tasks([] { Context::cancel(); });
        }
    }

    void do_report()
    {
        if (Context::_report)
        {
            static std::vector<Context*> ctxts;
            ctxts.clear();

            for (auto& table : _tables)
            {
                if (table._ctxt && table._ctxt->get_tt())
                {
                    ctxts.emplace_back(table._ctxt);
                    ASSERT(ctxts.back()->get_tt() == &table._tt);
                }
            }
            cython_wrapper::call(Context::_report, Context::_engine, ctxts);
        }
    }
};

#else

/* dummy structs */
struct TaskData
{
    TranspositionTable _tt;
};
struct SMPTasks
{
    static std::vector<TaskData> _tables;
    Context* _ctxt = nullptr;
    SMPTasks(Context& ctxt, TranspositionTable&, score_t) : _ctxt(&ctxt)
    {}
    void do_report()
    {
        if (Context::_report)
        {
            static std::vector<Context*> ctxts;
            ctxts.clear();
            ctxts.emplace_back(_ctxt);
            cython_wrapper::call(Context::_report, Context::_engine, ctxts);
        }
    }
};

void search::stop_threads() {}

#endif /* SMP */

std::vector<TaskData> SMPTasks::_tables;


/*
 * MultiPV: per-line search state, swapped in and out of the root
 * context and the TT around each pass.
 */
struct RootLine
{
    score_t         _score = 0;
    score_t         _prev_score = 0;
    score_t         _w_alpha = SCORE_MIN;
    score_t         _w_beta = SCORE_MAX;
    int             _mate_detected = 0;
    int             _depth = 0; /* iteration of the last search; 0 if never searched */
    BaseMove        _best_move;
    BaseMove        _prev;
    uint8_t         _path_len = 1;
    Context::Path   _path;

    void load(Context& ctxt, TranspositionTable& table) const
    {
        ctxt._best_move = _best_move;
        ctxt._prev = _prev;
        ctxt._mate_detected = _mate_detected;
        ctxt._path_len = _path_len;
        ctxt._path = _path;
        table._w_alpha = _w_alpha;
        table._w_beta = _w_beta;
    }

    void save(const Context& ctxt, const TranspositionTable& table)
    {
        _best_move = ctxt._best_move;
        _prev = ctxt._prev;
        _mate_detected = ctxt._mate_detected;
        _path_len = ctxt._path_len;
        _path = ctxt._path;
        _w_alpha = table._w_alpha;
        _w_beta = table._w_beta;
    }
};


static void open_search_window(Context& ctxt, TranspositionTable& table)
{
    ctxt._alpha = table._w_alpha = SCORE_MIN;
    ctxt._beta = table._w_beta = SCORE_MAX;
}


static void sort_by_score(std::vector<RootLine>::iterator first, std::vector<RootLine>::iterator last)
{
    std::stable_sort(first, last, [](const RootLine& a, const RootLine& b) { return a._score > b._score; });
}


/*
 * Adaptive time management. After each iteration, spend less time if the best
 * move is stable, more if it just changed or the score dropped. Stop when half
 * the target is used: the next iteration likely won't finish.
 */
class TimeKeeper
{
    BaseMove _best_move;
    int _stable = 0;
    score_t _score = SCORE_MIN;
    const score_t _prev_move_score = Context::prev_move_score();

public:
    INLINE bool should_stop(const BaseMove& best_move, score_t score, int iteration)
    {
        const int64_t optimum = Context::time_optimum();
        if (optimum <= 0)
            return false;

        _stable = (best_move == _best_move) ? _stable + 1 : 0;
        _best_move = best_move;

        /* deeper searches flip the best move less often, so require a longer streak */
        const int stable_iters = std::max<int>(TM_STABLE_ITERS, iteration / TM_STABLE_ITER_DIV);

        int pct = 100;
        if (_stable >= stable_iters)
            pct = TM_STABLE_PCT;
        else if (_stable < TM_UNSTABLE_ITERS)
            pct = TM_UNSTABLE_PCT;

        const auto ref_score = std::max(_score, _prev_move_score);
        if (is_valid(ref_score) && ref_score - score >= TM_FALL_CP)
            pct = pct * TM_FALL_PCT / 100;

        _score = score;

        return Context::elapsed_milliseconds() > optimum * pct / 100 * TM_NEW_ITER_PCT / 100;
    }
};


/*
 * Search with iterative deepening.
 */
score_t search::iterative(Context& ctxt, TranspositionTable& table, int max_iter_count)
{
    ASSERT(ctxt.is_root());

    max_iter_count = std::min(PLY_MAX, max_iter_count);

    const size_t max_lines = MULTIPV;
    const bool multi = max_lines > 1;

    std::vector<RootLine> root_lines(1);
    if (multi)
        root_lines.reserve(max_lines);

    bool exhausted = false; /* found fewer root moves than max_lines */
    int completed = 0;      /* last completed iteration */
    TimeKeeper time_keeper;

    for (int i = 1; i != max_iter_count;)
    {
        table._iteration = i;
        ASSERT(ctxt.iteration() == i);

        Context::clear_root_exclusions();
        ctxt._has_singleton = false;

        bool cancelled = false;
        bool singleton = false;

        for (size_t k = 0; k != root_lines.size();)
        {
            auto& current_line = root_lines[k];

            /* a line without a usable move from the previous iteration is searched with a full window */
            const bool fresh = multi && (!current_line._prev || ctxt.is_excluded(current_line._prev));

            if (multi)
            {
                current_line.load(ctxt, table);
                if (fresh)
                    ctxt._prev = BaseMove();
            }

            ctxt.set_search_window(current_line._score, current_line._prev_score);

            if (fresh)
                open_search_window(ctxt, table);

            ctxt.reset();

            {   /* SMP scope start */
                SMPTasks tasks(ctxt, table, current_line._score);

                /* main thread search */
                const auto completed_best = ctxt._prev;
                const auto iter_score = search_iteration(ctxt, table, current_line._score);

                cancelled = ctxt.is_cancelled();

                if (cancelled)
                {
                    if constexpr(IGNORE_CANCELLED_ITER)
                        ctxt._best_move = completed_best;
                }
                else
                {
                    current_line._score = iter_score; /* retain the score for completed iterations */

                    if (table._reset_window)
                    {
                    #if 0 /* debug */
                        std::cout << "WINDOW RESET(" << i << "): " << current_line._score << " (";
                        std::cout << table._w_alpha << ", " << table._w_beta << ")\n";
                    #endif

                        ctxt.cancel();
                        table._reset_window = false;

                        if (multi)
                            current_line.save(ctxt, table);

                        continue; /* retry the current line */
                    }

                    tasks.do_report();
                }

            }   /* SMP scope end */

            if (k == 0)
                singleton = ctxt._has_singleton;

            if (multi)
            {
                if (cancelled || (k && !ctxt._best_move))
                {
                    if (cancelled && k == 0)
                    {
                        current_line.save(ctxt, table); /* keep partial line, same as MultiPV 1 */
                        current_line._depth = i;
                    }
                    else if (!cancelled) /* all root moves are taken by the lines before */
                    {
                        root_lines.resize(k);
                        exhausted = true;
                    }
                    else if (current_line._depth == 0) /* stopped before the new line was ever searched */
                    {
                        root_lines.resize(k);
                    }
                    if (cancelled)
                        sort_by_score(root_lines.begin(), root_lines.begin() + k);

                    root_lines[0].load(ctxt, table);
                    break;
                }

                current_line.save(ctxt, table);
                current_line._depth = i;

                if (ctxt._best_move) /* none only if the root has no legal moves */
                {
                    Context::exclude_root_move(ctxt._best_move);

                    if (k + 1 == root_lines.size() && root_lines.size() < max_lines && !exhausted)
                        root_lines.emplace_back();
                }
            }

            if (cancelled)
                break;

            ++k;
        }

        if (multi && !cancelled)
        {
            sort_by_score(root_lines.begin(), root_lines.end());
            root_lines[0].load(ctxt, table);
        }

        const auto score = root_lines[0]._score;

        ASSERT(ctxt.iteration());

        /* post iteration info if there's a registered callback;
         * report on cancellation too so that PV stays in sync with bestmove
        */
        if (Context::_on_iter)
        {
            IterationInfo info = { score, table.nodes(), 0, 0, table.tb_hits() };
            info.depth = i;
            for (auto& t : SMPTasks::_tables)
            {
                info.nodes += t._tt.nodes();
                info.tbhits += t._tt.tb_hits();
            }
            const auto ms = Context::elapsed_milliseconds();
            info.knps = ms ? decltype(info.knps)(info.nodes) / ms : info.nodes;
            info.milliseconds = ms;

            if (multi)
            {
                for (size_t k = 0; k != root_lines.size(); ++k)
                {
                    root_lines[k].load(ctxt, table);
                    info.score = root_lines[k]._score;
                    info.multipv = k + 1;
                    info.depth = root_lines[k]._depth;
                    (*Context::_on_iter)(Context::_engine, &ctxt, &info);
                }
                root_lines[0].load(ctxt, table);
            }
            else
            {
                (*Context::_on_iter)(Context::_engine, &ctxt, &info);
            }
        }

        if (cancelled)
            break;

        completed = i;

        if (singleton && !table._analysis)
            break;

        if (time_keeper.should_stop(ctxt._best_move, score, i))
            break;

        if (i++ == 1)
            ctxt.update_root_accumulators();
    }

    /* skip ponder misses, analysis and fixed-time searches */
    if (completed && Context::time_optimum() > 0)
        Context::set_last_search(root_lines[0]._score, completed);

    return root_lines[0]._score;
}
