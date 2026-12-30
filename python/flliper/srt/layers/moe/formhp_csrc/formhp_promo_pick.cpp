// SPDX-License-Identifier: Apache-2.0
// nemochonk-1221 (k46f):
// Basalt's promotion rule for EVERY layer in one call -- the arithmetic of formhp_promo.pick_numpy, bit for bit (finite counters):
//   admitted = uses >= admit_uses
//   cand     = movable & admitted & is_cand[T]                  hot  = argmax over E of (cand ? looks : -inf)      (first index of the max; 0 if none)
//   on_h     = movable & (T == host_tier)                       vmin = min over E of (on_h ? looks : +inf)
//   tie      = on_h & (looks <= vmin)                           cold = argmin over E of (tie ? stamp : INT64_MAX) (first index of the min; 0 if none)
//   ok       = any(cand) & any(on_h) & (looks[hot] >= looks[cold] + margin)
// ONE pass over a layer's experts (the victim's tie on the stamp is kept on the way: a smaller look restarts it, an equal look with a smaller stamp
// takes it -- the first index among equal stamps, as numpy's argmin); no allocation, the caller owns every buffer (row-major [L, E]). ``is_cand`` is a
// 256-entry table over the tier codes (int8 cells: the code & 0xff). ``out`` = [L, 5] int64: hot, cold, ok, has_c, has_h.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

template <typename Slot>
static void rows_held(const uint8_t* tier, const Slot* slot, int32_t E, const uint8_t* card, int32_t stride, uint8_t* held)
{
    const uint32_t trash = static_cast<uint32_t>(stride) - 1;
    for (int32_t e = 0; e < E; ++e) {
        const uint32_t r = static_cast<uint32_t>(static_cast<int32_t>(slot[e]));     // (-1 = no row: the largest there is)
        held[static_cast<size_t>(card[tier[e]]) * static_cast<size_t>(stride) + (r < trash ? r : trash)] = 1;
    }
}

extern "C" {

int formhp_promo_abi(void) { return 7; }

int formhp_promo_pick(const double* looks, const double* uses, const int64_t* stamp, const int8_t* tier, const uint8_t* movable, int32_t L, int32_t E,
                      int32_t host_tier, const uint8_t* is_cand, double admit_uses, double margin, int64_t* out, uint8_t* admitted)
{
    if (looks == nullptr || uses == nullptr || stamp == nullptr || tier == nullptr || movable == nullptr || is_cand == nullptr || out == nullptr ||
        admitted == nullptr || L < 0 || E <= 0)
        return -1;
    const double ninf = -std::numeric_limits<double>::infinity();
    const double pinf = std::numeric_limits<double>::infinity();
    const int64_t imax = std::numeric_limits<int64_t>::max();
    const int8_t ht = static_cast<int8_t>(host_tier);
    for (int32_t l = 0; l < L; ++l) {
        const int64_t base = static_cast<int64_t>(l) * E;
        const double* lk = looks + base;
        const double* us = uses + base;
        const int64_t* st = stamp + base;
        const int8_t* tt = tier + base;
        const uint8_t* mv = movable + base;
        uint8_t* ad = admitted + base;
        double bmax = ninf, vmin = pinf;
        int64_t ib = 0, ic = 0, smin = imax;
        bool any_c = false, any_h = false;
        for (int32_t e = 0; e < E; ++e) {          // branch-free (conditional moves): the cells' order is random, a branch would mispredict
            const double v = lk[e];
            const bool adm = us[e] >= admit_uses;
            ad[e] = adm ? 1 : 0;
            const bool m = mv[e] != 0;
            const int8_t t = tt[e];
            const bool cand = m & adm & (is_cand[static_cast<uint8_t>(t)] != 0);
            const bool onh = m & (t == ht);
            any_c |= cand;
            any_h |= onh;
            const bool up = cand & (v > bmax);      // numpy argmax: the first index of the maximum
            bmax = up ? v : bmax;
            ib = up ? e : ib;
            const bool take = onh & ((v < vmin) | ((v == vmin) & (st[e] < smin)));   // a smaller look restarts the tie; an equal one with an older stamp takes it
            vmin = take ? v : vmin;
            smin = take ? st[e] : smin;
            ic = take ? e : ic;
        }
        if (smin == imax)
            ic = 0;                                 // numpy: every candidate value INT64_MAX -> argmin 0
        int64_t* o = out + static_cast<int64_t>(l) * 5;
        o[0] = ib;
        o[1] = ic;
        o[2] = (any_c && any_h && lk[ib] >= lk[ic] + margin) ? 1 : 0;
        o[3] = any_c ? 1 : 0;
        o[4] = any_h ? 1 : 0;
    }
    return 0;
}


// ---- k46f:
// the fresh heat's decay and the exchange's blend, bit for bit the numpy forms (CascadeExecutor._fresh_decay and BufSwapHost._heat_with_fresh)
// -- the same IEEE operations in the same order, the row sums by numpy's pairwise summation (8 accumulators, blocks of 128). The usage's own decay
// (decay_usage: one multiply a row) stays numpy: a C form measured no faster (0.036 vs 0.031 ms at 28 x 512).

static double pw_sum(const double* a, int64_t n)
{
    if (n < 8) {
        double res = 0.0;
        for (int64_t i = 0; i < n; ++i)
            res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; ++j)
            r[j] = a[j];
        int64_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; ++j)
                r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i)
            res += a[i];
        return res;
    }
    int64_t n2 = n / 2;
    n2 -= n2 % 8;
    return pw_sum(a, n2) + pw_sum(a + n2, n - n2);
}

static inline double np_max(double a, double b) { return (a >= b || std::isnan(a)) ? a : b; }   // numpy's maximum (NaN propagates)

// The fresh decode heat as of ``now`` (every seen layer: x factor[l] = 0.5 ** (dt / half_s), both fresh arrays; fresh_t = now), then the blend
// out = max(heat, blend), blend = (F >= fresh_min_e ? F : 0) / (tf > 0 ? tf : 1) * (max(tu, tf) * w) on a layer with tf >= fresh_min, else 0
// (tf / tu = the layer's fresh / usage totals). stats[0] = layers with fresh_min, stats[1] = cells the blend leads. -> 1 no layer has fresh_min
// (out untouched: the caller keeps the usage), 0 out written, -1 bad arguments.
int formhp_heat_fresh(const double* heat, double* fresh, double* fresh_dec, double* fresh_t, const double* factor, int32_t L, int32_t E, double now,
                      double fresh_min, double fresh_min_e, double w, double* out, int64_t* stats)
{
    if (heat == nullptr || fresh == nullptr || fresh_dec == nullptr || fresh_t == nullptr || factor == nullptr || out == nullptr || stats == nullptr ||
        L < 0 || E < 0)
        return -1;
    int64_t n_ok = 0, led = 0;
    for (int32_t l = 0; l < L; ++l) {
        const double prev = fresh_t[l];
        if (prev == prev) {                          // seen: x 0.5 ** (dt / half_s), the factor from numpy's power (the caller)
            const double f = factor[l];
            double* a = fresh + static_cast<int64_t>(l) * E;
            double* b = fresh_dec + static_cast<int64_t>(l) * E;
            for (int32_t e = 0; e < E; ++e) {
                a[e] *= f;
                b[e] *= f;
            }
        }
        fresh_t[l] = now;
        double tf = 0.0;
        tf += pw_sum(fresh_dec + static_cast<int64_t>(l) * E, E);
        if (tf >= fresh_min)
            ++n_ok;
    }
    stats[0] = n_ok;
    stats[1] = 0;
    if (n_ok == 0)
        return 1;
    for (int32_t l = 0; l < L; ++l) {
        const double* F = fresh_dec + static_cast<int64_t>(l) * E;
        const double* H = heat + static_cast<int64_t>(l) * E;
        double* o = out + static_cast<int64_t>(l) * E;
        double tf = 0.0;
        tf += pw_sum(F, E);
        if (tf >= fresh_min) {
            double tu = 0.0;
            tu += pw_sum(H, E);
            const double den = tf > 0.0 ? tf : 1.0;
            const double sc = np_max(tu, tf) * w;
            for (int32_t e = 0; e < E; ++e) {
                const double num = F[e] >= fresh_min_e ? F[e] : 0.0;
                const double bl = num / den * sc;
                o[e] = np_max(H[e], bl);
                led += bl > H[e] ? 1 : 0;
            }
        } else {
            for (int32_t e = 0; e < E; ++e) {
                o[e] = np_max(H[e], 0.0);
                led += 0.0 > H[e] ? 1 : 0;
            }
        }
    }
    stats[1] = led;
    return 0;
}


// ---- k46g: the driver's spare rule (CascadeSwapDriver._spares, the card branch, taken = none)
// for n (layer, card) pairs at once -- the first spare row and the number of spare rows of each. Pair i: the cells of its layer (rows_t / rows_s
// [n, E], the tier codes and the slots), its card code, the LENT code that holds a home there too (INT32_MIN = none), its rows (cap), and the rows
// the rule leaves out besides the homes (quarantined / NACKed slots, the rows a flight reserved, the fill gate's locked 5090 slots: excl[eoff[i] ..
// eoff[i + 1]]). A row is spare when it is < cap, no cell holding a home of the card sits on it and it is not left out.
int formhp_spare_first(const int8_t* rows_t, const int32_t* rows_s, int32_t E, int32_t n, const int32_t* code, const int32_t* lent,
                       const int32_t* cap, const int32_t* eoff, const int32_t* excl, int32_t* first, int32_t* count)
{
    if (rows_t == nullptr || rows_s == nullptr || code == nullptr || lent == nullptr || cap == nullptr || eoff == nullptr || first == nullptr ||
        count == nullptr || E < 0 || n < 0)
        return -1;
    std::vector<uint8_t> taken;
    for (int32_t i = 0; i < n; ++i) {
        const int32_t c = cap[i];
        if (c <= 0) {
            first[i] = -1;
            count[i] = 0;
            continue;
        }
        taken.assign(static_cast<size_t>(c), 0);
        const int8_t* t = rows_t + static_cast<int64_t>(i) * E;
        const int32_t* sl = rows_s + static_cast<int64_t>(i) * E;
        const bool has_lent = lent[i] != std::numeric_limits<int32_t>::min();
        for (int32_t e = 0; e < E; ++e) {
            const int32_t tc = static_cast<int32_t>(t[e]);
            if (tc == code[i] || (has_lent && tc == lent[i])) {
                const int32_t r = sl[e];
                if (r >= 0 && r < c)
                    taken[static_cast<size_t>(r)] = 1;
            }
        }
        for (int32_t k = eoff[i]; k < eoff[i + 1]; ++k) {
            const int32_t r = excl[k];
            if (r >= 0 && r < c)
                taken[static_cast<size_t>(r)] = 1;
        }
        int32_t f = -1, cnt = 0;
        for (int32_t r = 0; r < c; ++r) {
            if (!taken[static_cast<size_t>(r)]) {
                if (f < 0)
                    f = r;
                ++cnt;
            }
        }
        first[i] = f;
        count[i] = cnt;
    }
    return 0;
}


// ---- nemochonk-422b-1225 (formhp_ram_rule.verdict): RAM <-> cards, every layer and every card in one pass -- the arithmetic of verdict_numpy, bit for
// bit. ``score`` ranks, ``test`` is what the margin is asked of (the same array, or the looks without their tie-break); ``codes`` = the cards in the order
// they choose, ``open`` [L, U] = this card may take an expert now. cold = the card's movable expert with the least score (first index), hot = the hottest
// movable expert in RAM no card before it took, when test[hot] >= test[cold] + margin; -1 = nobody.
int formhp_ram_pick(const double* score, const double* test, const int8_t* tier, const uint8_t* movable, int32_t L, int32_t E, const int32_t* codes,
                    int32_t U, int32_t cpu_code, const uint8_t* open, double margin, int32_t* hot, int32_t* cold)
{
    constexpr int32_t kMax = 16;
    if (score == nullptr || test == nullptr || tier == nullptr || movable == nullptr || codes == nullptr || open == nullptr || hot == nullptr ||
        cold == nullptr || L < 0 || E <= 0 || U <= 0 || U > kMax)
        return -1;
    int8_t card[256];
    for (int i = 0; i < 256; ++i)
        card[i] = -1;
    for (int32_t u = 0; u < U; ++u)
        card[static_cast<uint8_t>(static_cast<int8_t>(codes[u]))] = static_cast<int8_t>(u);
    const int8_t cpu = static_cast<int8_t>(cpu_code);
    const double pinf = std::numeric_limits<double>::infinity();
    for (int32_t l = 0; l < L; ++l) {
        const int64_t base = static_cast<int64_t>(l) * E;
        const double* s = score + base;
        const double* q = test + base;
        const int8_t* t = tier + base;
        const uint8_t* mv = movable + base;
        int32_t* h = hot + static_cast<int64_t>(l) * U;
        int32_t* c = cold + static_cast<int64_t>(l) * U;
        double low[kMax], top[kMax];
        int32_t ti[kMax];
        int32_t nt = 0;
        for (int32_t u = 0; u < U; ++u) {
            low[u] = pinf;
            h[u] = c[u] = -1;
        }
        for (int32_t e = 0; e < E; ++e) {
            if (!mv[e])
                continue;
            const double v = s[e];
            if (t[e] == cpu) {
                if (nt == U && !(v > top[nt - 1]))
                    continue;
                int32_t p = nt < U ? nt++ : U - 1;            // the U hottest, equal ones by their index
                for (; p > 0 && v > top[p - 1]; --p) {
                    top[p] = top[p - 1];
                    ti[p] = ti[p - 1];
                }
                top[p] = v;
                ti[p] = e;
            } else {
                const int32_t u = card[static_cast<uint8_t>(t[e])];
                if (u >= 0 && (c[u] < 0 || v < low[u])) {
                    low[u] = v;
                    c[u] = e;
                }
            }
        }
        const uint8_t* op = open + static_cast<int64_t>(l) * U;
        for (int32_t u = 0, k = 0; u < U && k < nt; ++u)
            if (op[u] && c[u] >= 0 && q[ti[k]] >= q[c[u]] + margin)
                h[u] = ti[k++];
    }
    return 0;
}


// ---- nemochonk-422b-1225 (CascadeSwapDriver._spares, the CPU tier): the rows 0 .. n-1 of one layer that no cell of tier ``cpu`` or ``lent`` (its row is pinned) names, ascending in
// ``out`` -> how many; -1 = more rows than this form takes (the numpy form decides).
int32_t formhp_cpu_spares(const uint8_t* tier, const int32_t* row, int32_t E, int32_t n, int32_t cpu, int32_t lent, int32_t* out)
{
    constexpr int32_t kRows = 4096;
    if (tier == nullptr || row == nullptr || out == nullptr || E < 0 || n < 0 || n > kRows)
        return -1;
    uint8_t held[kRows] = {0};
    for (int32_t e = 0; e < E; ++e)
        if ((tier[e] == cpu || tier[e] == lent) && row[e] >= 0 && row[e] < n)
            held[row[e]] = 1;
    int32_t k = 0;
    for (int32_t r = 0; r < n; ++r)
        if (!held[r])
            out[k++] = r;
    return k;
}


// ---- ds41-1229 (formhp_bufswap_exec.BufSwapHost._rows_now): the free rows of EVERY layer and card in one look -- what formhp_spare_first answers for a list of pairs, without a list.
// ``code`` / ``lent`` [U] = the cards' codes and the code whose cells hold a row there too (INT32_MIN = none), ``cap`` [L, U] = the cards' rows, ``cell`` / ``row`` [n] = the rows left out
// besides the homes, each with its cell (layer * U + card), ``split`` [L, U] = a row (the first of the lent ones). ``slot``: ``wide`` = int32, else int16.
// -> 0; ``out`` [5, L, U]: the first free row (-1 = none), how many are free, how many of them lie in front of ``split``, how many experts have ``code``, the first free row from ``split`` on (-1 = none).
// -1 = arguments this form does not take.
// A byte a row; the cells of a layer are marked without a branch (their order is random, a branch would mispredict two of three): whoever lives on no card asked for is marked in a place nobody reads.
int formhp_rows_now(const uint8_t* tier, const void* slot, int32_t wide, int32_t L, int32_t E, const int32_t* code, const int32_t* lent, int32_t U, const int32_t* cap, const int32_t* split,
                    int32_t n, const int32_t* cell, const int32_t* row, int32_t* out)
{
    constexpr int32_t kMax = 16;
    if (tier == nullptr || slot == nullptr || code == nullptr || lent == nullptr || cap == nullptr || split == nullptr || out == nullptr || L < 0 || E < 0 || U <= 0 || U > kMax || n < 0 ||
        (n > 0 && (cell == nullptr || row == nullptr)))
        return -1;
    uint8_t card[256];
    for (auto& c : card)
        c = static_cast<uint8_t>(U);
    for (int32_t u = 0; u < U; ++u) {
        if (code[u] < 0 || code[u] > 255)
            return -1;
        for (const int32_t t : {code[u], lent[u]}) {
            if (t == std::numeric_limits<int32_t>::min())
                continue;
            if (t < 0 || t > 255 || (card[t] != U && card[t] != u))      // (a cell that holds a row of two of these cards: the 5090's slot, the RAM's row)
                return -1;
            card[t] = static_cast<uint8_t>(u);
        }
    }
    const int64_t cells = static_cast<int64_t>(L) * U;
    int32_t most = 0;
    for (int64_t i = 0; i < cells; ++i)
        most = cap[i] > most ? cap[i] : most;
    const int32_t stride = most + 1;                                      // (the last byte of a card is nobody's row)
    std::vector<int32_t> next(static_cast<size_t>(n)), head(static_cast<size_t>(L), -1);
    for (int32_t k = 0; k < n; ++k) {
        if (cell[k] < 0 || cell[k] >= cells)
            return -1;
        next[static_cast<size_t>(k)] = head[static_cast<size_t>(cell[k] / U)];
        head[static_cast<size_t>(cell[k] / U)] = k;
    }
    int32_t *first = out, *count = out + cells, *below = out + 2 * cells, *here = out + 3 * cells, *behind = out + 4 * cells;
    std::vector<uint8_t> held(static_cast<size_t>(U + 1) * static_cast<size_t>(stride));
    for (int32_t l = 0; l < L; ++l) {
        std::fill(held.begin(), held.end(), uint8_t{0});
        const int64_t base = static_cast<int64_t>(l) * E;
        if (wide)
            rows_held(tier + base, static_cast<const int32_t*>(slot) + base, E, card, stride, held.data());
        else
            rows_held(tier + base, static_cast<const int16_t*>(slot) + base, E, card, stride, held.data());
        for (int32_t k = head[static_cast<size_t>(l)]; k >= 0; k = next[static_cast<size_t>(k)])
            if (row[k] >= 0 && row[k] < most)
                held[static_cast<size_t>(cell[k] % U) * static_cast<size_t>(stride) + static_cast<size_t>(row[k])] = 1;
        for (int32_t u = 0; u < U; ++u) {
            const int64_t i = static_cast<int64_t>(l) * U + u;
            const uint8_t* h = held.data() + static_cast<size_t>(u) * static_cast<size_t>(stride);
            const int32_t c = cap[i] > 0 ? cap[i] : 0, cut = split[i] < 0 ? 0 : split[i] < c ? split[i] : c;
            const auto look = [h](int32_t from, int32_t to, int32_t* n_free) {
                int32_t k = 0;
                for (int32_t r = from; r < to; ++r)
                    k += h[r] == 0;
                *n_free = k;
                const void* f = k > 0 ? std::memchr(h + from, 0, static_cast<size_t>(to - from)) : nullptr;
                return f == nullptr ? -1 : static_cast<int32_t>(static_cast<const uint8_t*>(f) - h);
            };
            int32_t n_low = 0, n_high = 0, n_here = 0;
            const int32_t low = look(0, cut, &n_low), high = look(cut, c, &n_high);
            const uint8_t t = static_cast<uint8_t>(code[u]);
            for (int32_t e = 0; e < E; ++e)
                n_here += tier[base + e] == t;
            first[i] = low >= 0 ? low : high;
            count[i] = n_low + n_high;
            below[i] = n_low;
            here[i] = n_here;
            behind[i] = high;
        }
    }
    return 0;
}

}  // extern "C"
