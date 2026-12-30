// SPDX-License-Identifier: Apache-2.0
// Who changes places in one scan of the exchange of experts, decided in ONE call (formhp_xchg_plan.py): the steps of BufSwapHost._ram_exchange, formhp_lent_heat.step, formhp_heat_order.direct / best and
// formhp_xchg_batch.many in their order, by the one rank they share (the share of the last rounds an expert was used in). Each step sees what the ones before it have taken: the experts, the rows.
//
//   lent rows   every free one takes a layer's hottest in RAM behind the one the 5090's own row is for; where none is free, the coldest who lives in one goes back onto his standby for a hotter one in RAM
//   RAM         a card with its one free row takes the hottest in RAM that beats its coldest by the margin, the cards in their order; a card without a free row sends its coldest away
//   V100 / 3080 place against place, straight from card to card, every other layer in turn
//   other pairs with a V100 that need the RAM (formhp_heat_order's plans): the few with the greatest gain
//   3080 / 5090 place against place, by the verdict from before all of it (the 5090's next expert has the 3080's free row first)
//
// Among equals the first index goes, as in the numpy forms. A layer in which the 5090 has another number of free rows than its one, or a 3080 a free place besides its own, gets no pair of 3080 and 5090 here: ``left``
// names it, the steps look at it one by one.
// Nothing is allocated that the caller sees; -1 = arguments this form does not take, -2 = more orders than there is room for.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

struct FormhpXchgIn {
    const uint8_t* tier;        // [L, E] where everybody lives
    const void* slot;           // [L, E] int32 (``wide``) or int16: his row there
    const int32_t* cpu_row;     // [L, E] his row in RAM
    const double* score;        // [L, E] the rank
    const uint8_t* movable;     // [L, E] who may go now
    const uint8_t* lent;        // [L, E] who lives in a lent row, has his standby in RAM and may go; null = no row is lent
    const int32_t* code;        // [U] the cards: the 5090, the 3080s, the V100s, in the order they choose
    const int32_t* lent_code;   // [U] the code whose cells hold a row of the card too (INT32_MIN = none)
    const int32_t* rank;        // [U] equal numbers = equally fast
    const int32_t* cap;         // [L, U] the card's rows
    const int32_t* first_lent;  // [L] the 5090's rows from here on are lent
    const int32_t* cell;        // [n_out] rows nobody may have besides the taken ones: layer * U + card ..
    const int32_t* row;         // [n_out] .. and which
    const uint8_t* busy;        // [L, U] something is under way there
    const int32_t* ready;       // [L, U] whose copy lies in RAM already, -1 = nobody's
    const uint8_t* over;        // [L] as many exchanges under way as it may have
    const uint8_t* past;        // [L] the 5090 is no place to go to for the pairs over the RAM
    const uint8_t* straight;    // [U, U] experts change places between these two (slow, fast) from card to card, both ways
    const double* need;         // [U, U] by how much the hotter one on the slow card has to lead for a pair over the RAM
    double margin, pick_margin, lead;
    int32_t wide, L, E, U, chain, cpu, n_out, begin, most, late, parity, halves, straight_most, best_most;
};

namespace {
constexpr int32_t kCards = 16, kTop = 8, kWidth = 12;
enum Kind : int32_t { kFill = 0, kOut = 1, kLoad = 2, kDemote = 3, kAway = 4, kStraight = 5, kBest = 6, kPair = 7, kNoRow = 8 };

struct Pair {
    int32_t l, s, t, hot, cold;
    double gain;
};

// What a scan writes on: kept from one to the next, or the system would hand out fresh pages in every round.
struct Room {
    std::vector<uint64_t> who, taken;
    std::vector<uint8_t> ram, more;
    std::vector<int32_t> free_own, free_lent, top, n_top;
};

// a bit for every one of the 64 cells from ``p`` on that is ``v``
inline uint64_t equal(const uint8_t* p, uint8_t v)
{
    uint64_t m = 0;
#if defined(__SSE2__)
    const __m128i q = _mm_set1_epi8(static_cast<char>(v));
    for (int32_t i = 0; i < 4; ++i)
        m |= static_cast<uint64_t>(static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16 * i)), q)))) << (16 * i);
#else
    for (int32_t i = 0; i < 64; ++i)
        m |= static_cast<uint64_t>(p[i] == v) << i;
#endif
    return m;
}

class Scan {
public:
    Scan(const FormhpXchgIn& in, Room& r)
        : x(in), L(in.L), E(in.E), U(in.U), W((in.E + 63) / 64), who_(r.who), taken_(r.taken), ram_(r.ram), more_(r.more), free_own_(r.free_own), free_lent_(r.free_lent), top_(r.top), n_top_(r.n_top)
    {
    }

    int run(int32_t* out, int32_t most, int32_t* n_out, uint8_t* left, uint8_t* open, uint8_t* wanted, int32_t* info)
    {
        to_ = out;
        room_ = most;
        if (!who_lives_where() || !free_rows())
            return -1;
        for (int32_t i = 0; i < 6; ++i)
            info[i] = 0;
        info[0] = -1;
        std::vector<uint8_t> roomy(L, 0);
        for (int32_t l = 0; l < L; ++l) {
            for (int32_t u = 1; u < x.chain; ++u)
                roomy[l] |= free_of(l, u) > 1;
            info[5] += roomy[l];
        }
        std::vector<uint8_t> over(x.over, x.over + L);
        std::fill(open, open + static_cast<size_t>(L) * U, uint8_t{0});
        std::fill(wanted, wanted + static_cast<size_t>(L) * U, uint8_t{0});
        std::vector<int32_t> hot0(L, -1), cold0(L, -1), est0(L);
        std::vector<uint8_t> ok0(L, 0);
        for (int32_t l = 0; l < L; ++l) {                                  // the 5090's next one, before anybody has gone
            est0[l] = own(l) + lent(l);
            for (int32_t u = 1; u < x.chain; ++u)
                hot0[l] = hotter(l, hot0[l], end(l, u, true));
            cold0[l] = end(l, 0, false);
            ok0[l] = hot0[l] >= 0 && cold0[l] >= 0 && s(l, hot0[l]) >= s(l, cold0[l]) + x.pick_margin;
        }
        int32_t ups = 0;
        if (x.lent != nullptr)
            lent_rows();
        const bool stopped = with_the_ram(over, wanted, open, &ups, info);
        if (!stopped) {
            straight_pairs(ok0, hot0, wanted, open, info);
            if (2 * ups < x.most)
                pairs_over_the_ram(over);
        }
        for (int32_t l = 0; l < L; ++l) {
            left[l] = 0;
            if (over[l])
                continue;
            if (roomy[l]) {
                left[l] = 1;
                continue;
            }
            const int32_t mine = own(l), theirs = lent(l);
            const bool ok = ok0[l] && !(mine <= 0 && theirs > 0 && ram_[l]);
            if (est0[l] <= 0) {
                left[l] = 1;
                continue;
            }
            if (est0[l] == 1 && !ok) {
                ++info[hot0[l] >= 0 ? 1 : 2];
                continue;
            }
            ++info[4];
            if (mine + theirs != 1 || (est0[l] > 1 && theirs > 0)) {        // (no row, a free place, a lent row nobody has filled)
                left[l] = 1;
                continue;
            }
            if (!ok) {
                ++info[hot0[l] >= 0 ? 1 : 2];
                continue;
            }
            const int32_t h = hot0[l], c = cold0[l], u = card_[tier(l, h)], b = first(l, u);      // (nobody has taken either: the V100s leave the 3080 alone he lies on, and who goes to the RAM closes the layer)
            if (b < 0) {
                order(kNoRow, l, h, u, slot(l, h), 0, -1, c, 0, slot(l, c), u, -1);
                continue;
            }
            order(kPair, l, h, u, slot(l, h), 0, first(l, 0), c, 0, slot(l, c), u, b);
        }
        *n_out = n_;
        return n_ > room_ ? -2 : 0;
    }

private:
    const FormhpXchgIn& x;
    const int32_t L, E, U, W;                             // (W words of 64 experts a layer)
    int32_t* to_ = nullptr;
    int32_t room_ = 0, n_ = 0, words_ = 1;
    uint8_t card_[256];
    std::vector<uint64_t>&who_, &taken_;                  // [L, U + 2, W] who may still go: of every card, of the RAM, of the lent rows; [L, U, words_] the rows that are not free
    std::vector<uint8_t>&ram_, &more_;                    // [L] somebody lives in RAM; [L] more of them than the hottest
    std::vector<int32_t>&free_own_, &free_lent_, &top_, &n_top_;    // [L, U]; [L]; [L, kTop] the hottest in RAM; how many

    size_t at(int32_t l, int32_t e) const { return static_cast<size_t>(l) * static_cast<size_t>(E) + static_cast<size_t>(e); }
    double s(int32_t l, int32_t e) const { return x.score[at(l, e)]; }
    int32_t tier(int32_t l, int32_t e) const { return x.tier[at(l, e)]; }
    int32_t slot(int32_t l, int32_t e) const { return x.wide ? static_cast<const int32_t*>(x.slot)[at(l, e)] : static_cast<const int16_t*>(x.slot)[at(l, e)]; }
    uint64_t* who(int32_t l, int32_t u) const { return who_.data() + (static_cast<size_t>(l) * (U + 2) + u) * static_cast<size_t>(W); }
    uint64_t* rows(int32_t l, int32_t u) const { return taken_.data() + (static_cast<size_t>(l) * U + u) * static_cast<size_t>(words_); }
    bool may(int32_t l, int32_t e) const { return card_[tier(l, e)] <= U && (who(l, card_[tier(l, e)])[e >> 6] >> (e & 63) & 1) != 0; }
    void gone(int32_t l, int32_t e) const { who(l, card_[tier(l, e)])[e >> 6] &= ~(uint64_t{1} << (e & 63)); }
    void back(int32_t l, int32_t e) const { who(l, card_[tier(l, e)])[e >> 6] |= uint64_t{1} << (e & 63); }
    int32_t own(int32_t l) const { return free_own_[static_cast<size_t>(l) * U]; }
    int32_t lent(int32_t l) const { return free_lent_[l]; }
    int32_t free_of(int32_t l, int32_t u) const { return free_own_[static_cast<size_t>(l) * U + u] + (u == 0 ? free_lent_[l] : 0); }
    int32_t cap(int32_t l, int32_t u) const { return std::max(0, x.cap[static_cast<size_t>(l) * U + u]); }
    int32_t split(int32_t l, int32_t u) const { return u == 0 && x.first_lent != nullptr ? std::clamp(x.first_lent[l], 0, cap(l, u)) : cap(l, u); }

    // the bits of word ``w`` that stand for ``from`` .. ``to`` - 1
    static uint64_t between(int32_t w, int32_t from, int32_t to)
    {
        const int32_t a = std::clamp(from - 64 * w, 0, 64), b = std::clamp(to - 64 * w, 0, 64);
        const auto below = [](int32_t n) { return n >= 64 ? ~uint64_t{0} : (uint64_t{1} << n) - 1; };
        return below(b) & ~below(a);
    }

    int32_t first(int32_t l, int32_t u, int32_t from = 0) const
    {
        const uint64_t* t = rows(l, u);
        for (int32_t w = from >> 6; w < words_; ++w)
            if (const uint64_t f = ~t[w] & between(w, from, cap(l, u)); f != 0)
                return 64 * w + __builtin_ctzll(f);
        return -1;
    }

    int32_t free_between(int32_t l, int32_t u, int32_t from, int32_t to) const
    {
        const uint64_t* t = rows(l, u);
        int32_t n = 0;
        for (int32_t w = 0; w < words_; ++w)
            n += __builtin_popcountll(~t[w] & between(w, from, to));
        return n;
    }

    void take(int32_t l, int32_t u, int32_t r)
    {
        rows(l, u)[r >> 6] |= uint64_t{1} << (r & 63);
        --(u == 0 && r >= split(l, 0) ? free_lent_[l] : free_own_[static_cast<size_t>(l) * U + u]);
    }

    int32_t hotter(int32_t l, int32_t a, int32_t b) const { return a < 0 ? b : b < 0 ? a : s(l, b) > s(l, a) || (s(l, b) == s(l, a) && b < a) ? b : a; }

    template <typename F>
    void each(const uint64_t* m, F&& f) const
    {
        for (int32_t w = 0; w < W; ++w)
            for (uint64_t b = m[w]; b != 0; b &= b - 1)
                f(64 * w + __builtin_ctzll(b));
    }

    // the hottest or the coldest of a card who may go, -1 = nobody
    int32_t end(int32_t l, int32_t u, bool top) const
    {
        const double* q = x.score + at(l, 0);
        int32_t best = -1;
        double v = top ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
        each(who(l, u), [&](int32_t e) {
            if (best < 0 || (top ? q[e] > v : q[e] < v)) {
                best = e;
                v = q[e];
            }
        });
        return best;
    }

    void rank_ram(int32_t l)
    {
        const double* q = x.score + at(l, 0);
        int32_t* t = top_.data() + static_cast<size_t>(l) * kTop;
        int32_t k = 0, all = 0;
        each(who(l, U), [&](int32_t e) {
            ++all;
            const double v = q[e];
            if (k == kTop && !(v > q[t[k - 1]]))
                return;
            int32_t p = k < kTop ? k++ : kTop - 1;                           // (equal ones by their index)
            for (; p > 0 && v > q[t[p - 1]]; --p)
                t[p] = t[p - 1];
            t[p] = e;
        });
        n_top_[l] = k;
        more_[l] = all > k;
    }

    int32_t hottest_in_ram(int32_t l)
    {
        for (int32_t turn = 0; turn < 2; ++turn) {
            const int32_t* t = top_.data() + static_cast<size_t>(l) * kTop;
            for (int32_t k = 0; k < n_top_[l]; ++k)
                if (may(l, t[k]))
                    return t[k];
            if (!more_[l])
                return -1;
            rank_ram(l);
        }
        return -1;
    }

    // the cells ``v`` of a layer's 64 from ``p`` on; behind the layer's end stands nobody
    uint64_t cells(const uint8_t* p, int32_t w, uint8_t v) const
    {
        const int32_t n = E - 64 * w;
        if (n >= 64)
            return equal(p + 64 * w, v);
        uint8_t last[64] = {0};
        std::copy(p + 64 * w, p + E, last);
        return equal(last, v) & ((uint64_t{1} << n) - 1);
    }

    bool who_lives_where()
    {
        if (x.tier == nullptr || x.slot == nullptr || x.cpu_row == nullptr || x.score == nullptr || x.movable == nullptr || x.code == nullptr || x.lent_code == nullptr || x.rank == nullptr || x.cap == nullptr ||
            x.busy == nullptr || x.ready == nullptr || x.over == nullptr || x.past == nullptr || x.straight == nullptr || x.need == nullptr || L < 1 || E < 1 || U < 1 || U > kCards || x.chain < 1 ||
            x.chain > U || x.n_out < 0 || (x.n_out > 0 && (x.cell == nullptr || x.row == nullptr)) || x.cpu < 0 || x.cpu > 255 || (x.lent != nullptr && x.first_lent == nullptr))
            return false;
        for (auto& c : card_)
            c = static_cast<uint8_t>(U + 1);
        for (int32_t u = 0; u < U; ++u) {
            if (x.code[u] < 0 || x.code[u] > 255 || x.code[u] == x.cpu || card_[x.code[u]] != U + 1)
                return false;
            card_[x.code[u]] = static_cast<uint8_t>(u);
        }
        card_[x.cpu] = static_cast<uint8_t>(U);
        const int64_t all = static_cast<int64_t>(L) * U;
        int32_t most = 1;
        for (int64_t i = 0; i < all; ++i)
            most = std::max(most, x.cap[i]);
        words_ = (most + 63) / 64;
        for (int32_t u = 0; u < U; ++u) {
            const int32_t t = x.lent_code[u];
            if (t != std::numeric_limits<int32_t>::min() && (t < 0 || t > 255 || card_[t] <= U))
                return false;                                                  // (a cell that holds a row of two of these cards)
        }
        who_.resize(static_cast<size_t>(L) * (U + 2) * W);
        taken_.assign(static_cast<size_t>(all) * words_, 0);
        ram_.assign(L, 0);
        top_.resize(static_cast<size_t>(L) * kTop);
        n_top_.assign(L, 0);
        more_.assign(L, 0);
        std::vector<uint64_t> go(W), here(W);
        for (int32_t l = 0; l < L; ++l) {
            const uint8_t* t = x.tier + at(l, 0);
            for (int32_t w = 0; w < W; ++w)
                go[w] = ~cells(x.movable + at(l, 0), w, 0);
            for (int32_t u = 0; u <= U; ++u) {
                uint64_t any = 0;
                for (int32_t w = 0; w < W; ++w) {
                    here[w] = cells(t, w, static_cast<uint8_t>(u == U ? x.cpu : x.code[u]));
                    who(l, u)[w] = here[w] & go[w];
                    any |= here[w];
                    if (u < U && x.lent_code[u] != std::numeric_limits<int32_t>::min())
                        here[w] |= cells(t, w, static_cast<uint8_t>(x.lent_code[u]));
                }
                if (u == U)
                    ram_[l] = any != 0;
                else
                    each(here.data(), [&](int32_t e) { mark(l, u, slot(l, e)); });
            }
            for (int32_t w = 0; w < W; ++w)
                who(l, U + 1)[w] = x.lent == nullptr ? 0 : ~cells(x.lent + at(l, 0), w, 0) & (w == W - 1 && E % 64 != 0 ? (uint64_t{1} << (E % 64)) - 1 : ~uint64_t{0});
            rank_ram(l);
        }
        return true;
    }

    void mark(int32_t l, int32_t u, int32_t r) const
    {
        if (r >= 0 && r < 64 * words_)
            rows(l, u)[r >> 6] |= uint64_t{1} << (r & 63);
    }

    bool free_rows()
    {
        const int64_t all = static_cast<int64_t>(L) * U;
        for (int32_t k = 0; k < x.n_out; ++k) {
            if (x.cell[k] < 0 || x.cell[k] >= all)
                return false;
            mark(x.cell[k] / U, x.cell[k] % U, x.row[k]);
        }
        free_own_.resize(static_cast<size_t>(all));
        free_lent_.resize(L);
        for (int32_t l = 0; l < L; ++l) {
            for (int32_t u = 0; u < U; ++u)
                free_own_[static_cast<size_t>(l) * U + u] = free_between(l, u, 0, split(l, u));
            free_lent_[l] = free_between(l, 0, split(l, 0), cap(l, 0));
        }
        return true;
    }

    void order(int32_t kind, int32_t l, int32_t hot, int32_t from, int32_t from_row, int32_t to, int32_t to_row, int32_t cold = -1, int32_t c_from = -1, int32_t c_row = -1, int32_t c_to = -1,
               int32_t c_to_row = -1)
    {
        if (n_ < room_) {
            const int32_t v[kWidth] = {kind, l, hot, from, from_row, to, to_row, cold, c_from, c_row, c_to, c_to_row};
            std::copy(v, v + kWidth, to_ + static_cast<size_t>(n_) * kWidth);
        }
        ++n_;
    }

    void lent_rows()
    {
        std::vector<int32_t> first(L, -1), fill(L);
        for (int32_t l = 0; l < L; ++l) {
            fill[l] = std::min(lent(l), own(l) + lent(l) - 1);                 // (one row of the 5090 stays free, whichever it is)
            if (own(l) != 1 || x.busy[static_cast<size_t>(l) * U])
                continue;
            const int32_t c = end(l, 0, false), h = hottest_in_ram(l);         // (its own row takes the hottest, for a prompt leaves it where it is)
            if (c >= 0 && h >= 0 && s(l, h) >= s(l, c) + x.margin) {
                first[l] = h;
                gone(l, h);
            }
        }
        std::vector<std::pair<double, int32_t>> turn;
        for (int32_t l = 0; l < L; ++l)
            if (fill[l] > 0)
                if (const int32_t h = hottest_in_ram(l); h >= 0)
                    turn.emplace_back(-s(l, h), l);
        std::stable_sort(turn.begin(), turn.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        int32_t n = 0;
        for (const auto& [_, l] : turn)
            for (int32_t k = 0; k < fill[l] && n < x.most; ++k) {
                const int32_t h = hottest_in_ram(l), r = this->first(l, 0, split(l, 0));
                if (h < 0 || r < 0)
                    break;
                order(kFill, l, h, -1, x.cpu_row[at(l, h)], 0, r);
                gone(l, h);
                take(l, 0, r);
                ++n;
            }
        for (int32_t l = 0; l < L; ++l) {
            if (fill[l] > 0)
                continue;
            const int32_t c = end(l, U + 1, false), h = hottest_in_ram(l);
            if (c >= 0 && h >= 0 && s(l, h) >= s(l, c) + x.margin)
                order(kOut, l, -1, -1, -1, -1, -1, c, 0, slot(l, c));
        }
        for (int32_t l = 0; l < L; ++l)
            if (first[l] >= 0) {
                back(l, first[l]);
                rank_ram(l);
            }
    }

    bool with_the_ram(std::vector<uint8_t>& over, uint8_t* wanted, uint8_t* open, int32_t* ups, int32_t* info)
    {
        std::vector<int32_t> hot(static_cast<size_t>(L) * U, -1), cold(static_cast<size_t>(L) * U, -1);
        std::vector<uint8_t> full(static_cast<size_t>(L) * U, 0), any(L, 0);
        for (int32_t l = 0; l < L; ++l) {
            int32_t took[kCards], n = 0;
            for (int32_t u = 0; u < U; ++u) {
                const size_t i = static_cast<size_t>(l) * U + u;
                const int32_t f = free_own_[i];                                  // (what is free of the lent rows is no buffer row)
                cold[i] = end(l, u, false);
                open[i] = f == 1 && !x.busy[i];
                full[i] = f <= 0 && !x.busy[i] && cold[i] >= 0;
                if (open[i] && cold[i] >= 0)
                    if (const int32_t h = hottest_in_ram(l); h >= 0 && s(l, h) >= s(l, cold[i]) + x.margin) {
                        hot[i] = h;
                        wanted[i] = 1;
                        gone(l, took[n++] = h);
                    }
                any[l] |= full[i] || hot[i] >= 0;
            }
            for (int32_t u = x.chain; u < U; ++u) {                              // (a card outside the chain with a free place besides its own row: nobody else fills it, and nobody has to leave for him who comes)
                const size_t i = static_cast<size_t>(l) * U + u;
                if (free_own_[i] > 1 && !x.busy[i])
                    if (const int32_t h = hottest_in_ram(l); h >= 0) {
                        hot[i] = h;
                        wanted[i] = any[l] = 1;
                        gone(l, took[n++] = h);
                    }
            }
            for (int32_t k = 0; k < n; ++k)
                back(l, took[k]);
        }
        for (int32_t q = 0; q < L; ++q) {
            const int32_t l = (x.begin + q) % L;
            if (!any[l])
                continue;
            if (x.late && *ups >= x.most) {
                info[0] = l;                                                     // (the next scan begins here)
                return true;
            }
            for (int32_t u = 0; u < U; ++u) {
                const size_t i = static_cast<size_t>(l) * U + u;
                const int32_t h = hot[i], c = cold[i];
                if (h < 0 && !full[i])
                    continue;
                if (h < 0) {
                    const int32_t e = x.ready[i];
                    const bool there = e >= 0 && e < E && may(l, e) && tier(l, e) == x.code[u];
                    order(there ? kDemote : kAway, l, -1, -1, -1, -1, -1, there ? e : c, u, slot(l, there ? e : c));
                    if (there) {
                        gone(l, e);
                        over[l] |= u < x.chain;
                    }
                    continue;
                }
                const int32_t r = first(l, u);
                const bool beside = x.late && c >= 0 && free_own_[i] == 1 && may(l, c);      // (the one who will have to go sets out for the RAM now: both switch late in this round)
                order(kLoad, l, h, -1, x.cpu_row[at(l, h)], u, r, beside ? c : -1, beside ? u : -1, beside ? slot(l, c) : -1);
                gone(l, h);
                take(l, u, r);
                over[l] |= u < x.chain;
                ++*ups;
            }
        }
        return false;
    }

    void straight_pairs(const std::vector<uint8_t>& ok0, const std::vector<int32_t>& hot0, const uint8_t* wanted, const uint8_t* open, int32_t* info)
    {
        const int32_t S = U - x.chain, T = x.chain - 1;
        if (S < 1 || T < 1)
            return;
        std::vector<std::vector<Pair>> turns(static_cast<size_t>(std::min(S, T)));
        for (int32_t l = 0; l < L; ++l) {
            if (l % 2 == x.parity)
                continue;
            const auto takes = [&](int32_t u) { return open[static_cast<size_t>(l) * U + u] && !wanted[static_cast<size_t>(l) * U + u]; };
            const int32_t next = ok0[l] ? card_[tier(l, hot0[l])] : -1;
            double g[kCards][kCards];
            int32_t hi[kCards], lo[kCards];
            const double none = -std::numeric_limits<double>::infinity();
            for (int32_t i = 0; i < T; ++i)
                lo[i] = takes(1 + i) && next != 1 + i ? end(l, 1 + i, false) : -1;
            for (int32_t j = 0; j < S; ++j) {
                const int32_t v = x.chain + j;
                hi[j] = takes(v) ? end(l, v, true) : -1;
                for (int32_t i = 0; i < T; ++i) {
                    g[j][i] = hi[j] >= 0 && lo[i] >= 0 && x.straight[static_cast<size_t>(v) * U + 1 + i] ? s(l, hi[j]) - s(l, lo[i]) : none;
                    if (!(g[j][i] >= x.lead))
                        g[j][i] = none;
                }
            }
            for (auto& turn : turns) {
                int32_t bj = -1, bi = -1;
                for (int32_t j = 0; j < S; ++j)
                    for (int32_t i = 0; i < T; ++i)
                        if (g[j][i] != none && (bj < 0 || g[j][i] > g[bj][bi]))
                            bj = j, bi = i;
                if (bj < 0)
                    break;
                turn.push_back({l, x.chain + bj, 1 + bi, hi[bj], lo[bi], g[bj][bi]});
                for (int32_t i = 0; i < T; ++i)
                    g[bj][i] = none;
                for (int32_t j = 0; j < S; ++j)
                    g[j][bi] = none;
            }
        }
        std::vector<Pair> all;
        for (const auto& turn : turns)
            all.insert(all.end(), turn.begin(), turn.end());
        std::stable_sort(all.begin(), all.end(), [](const Pair& a, const Pair& b) { return a.gain > b.gain; });
        info[3] = static_cast<int32_t>(all.size());
        if (static_cast<int32_t>(all.size()) > x.straight_most)
            all.resize(static_cast<size_t>(x.straight_most));
        for (const Pair& p : all) {
            const int32_t a = first(p.l, p.t), b = first(p.l, p.s);              // (each card had its one free row, nobody in RAM took it, and it is in one pair of the layer at the most)
            order(kStraight, p.l, p.hot, p.s, slot(p.l, p.hot), p.t, a, p.cold, p.t, slot(p.l, p.cold), p.s, b);
            gone(p.l, p.hot);
            gone(p.l, p.cold);
            take(p.l, p.t, a);
            take(p.l, p.s, b);
        }
    }

    void pairs_over_the_ram(const std::vector<uint8_t>& over)
    {
        std::vector<Pair> all;
        int32_t ranks[kCards];
        std::copy(x.rank, x.rank + U, ranks);
        std::sort(ranks, ranks + U);
        const int32_t* last = std::unique(ranks, ranks + U);
        std::vector<uint8_t> done(L, 0);
        for (const int32_t* r = ranks; r != last; ++r)
            for (int32_t l = 0; l < L; ++l) {
                if (done[l] || (x.halves && l % 2 != x.parity) || (*r == 0 && x.past[l]))
                    continue;
                Pair best{-1, -1, -1, -1, -1, 0.0};
                for (int32_t t = 0; t < U; ++t)
                    for (int32_t v = x.chain; v < U && x.rank[t] == *r; ++v) {
                        if (x.rank[v] <= *r || x.straight[static_cast<size_t>(v) * U + t])
                            continue;
                        const int32_t h = end(l, v, true), c = end(l, t, false);
                        if (h >= 0 && c >= 0 && (best.l < 0 || s(l, h) - s(l, c) > best.gain))
                            best = {l, v, t, h, c, s(l, h) - s(l, c)};
                    }
                if (best.l >= 0 && best.gain >= x.need[static_cast<size_t>(best.s) * U + best.t]) {
                    all.push_back(best);
                    done[l] = 1;
                }
            }
        std::stable_sort(all.begin(), all.end(), [](const Pair& a, const Pair& b) { return a.gain > b.gain; });
        int32_t n = 0;
        for (const Pair& p : all)
            if (!over[p.l] && n < x.best_most) {
                order(kBest, p.l, p.hot, p.s, slot(p.l, p.hot), p.t, -1, p.cold, p.t, slot(p.l, p.cold), p.s, -1);
                ++n;
            }
    }
};
}  // namespace

extern "C" {

int formhp_xchg_plan_size(void) { return static_cast<int>(sizeof(FormhpXchgIn)); }

// ``out`` [most, 12]: kind, layer, the expert that comes, his card (-1 = the RAM), his row, the card he goes to, the row there, the expert that goes, his card, his row, the card he goes to, the row there.
// ``left`` [L]; ``open`` / ``wanted`` [L, U]: the card had its one free row and nothing under way there when the RAM's step began, and somebody in RAM took it; ``info`` [6]: the layer the RAM's step
// ends at (-1 = it went through), layers whose 5090 keeps what it has / has nobody to take, straight pairs in all, layers looked at for the 5090, layers in which a 3080 has a free place besides its
// buffer row.
int formhp_xchg_plan(const FormhpXchgIn* in, int32_t* out, int32_t most, int32_t* n, uint8_t* left, uint8_t* open, uint8_t* wanted, int32_t* info)
{
    if (in == nullptr || out == nullptr || n == nullptr || left == nullptr || open == nullptr || wanted == nullptr || info == nullptr || most < 0)
        return -1;
    static thread_local Room room;
    return Scan(*in, room).run(out, most, n, left, open, wanted, info);
}

}  // extern "C"
