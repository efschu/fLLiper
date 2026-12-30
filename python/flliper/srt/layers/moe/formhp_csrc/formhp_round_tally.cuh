// SPDX-License-Identifier: Apache-2.0
// v100-1225 (FORMHP-ROUND-TALLY): who computed which expert of which row, in a recorded round. Included by formhp_xchg_kernels.cu, so every card of the server has it (both builds; formhp_round_tally.py).
//
// The calls of the experts' kernels in a recorded round run without Python. This kernel stands behind them in the recording and counts the tables they were handed: a place other than -1 is a lookup
// that is computed, digit j, base 4, of its row's number for the row's j-th expert, the router's weight of the counted ones beside it. It writes into the card's own part of host memory; the host
// adds up what all cards wrote (formhp_round_tally_judge) and holds it against what the router asked for (part 0 of its own record: the experts, -1 = none).
//
// Most rounds are not looked at: then a launch reads a few words and ends. A round that was given up (the abort word) is never written down: what the tables hold then is old.
#ifndef FORMHP_ROUND_TALLY_CUH
#define FORMHP_ROUND_TALLY_CUH

#include <stddef.h>
#include <string.h>

#define FORMHP_RT_PARTS 4       // tables a layer
#define FORMHP_RT_LAYERS 60     // layers a launch (the parameters stay below 4 KiB)
#define FORMHP_RT_THREADS 256
#define FORMHP_RT_RECENT 32     // records kept: 16 of every n-th round, 16 of those asked for by their number
#define FORMHP_RT_HEAD 128      // u32 in front of a record's entries: [0..63] the layers' stamps (round + 1; 0 while they are written), [64] rows [65] parts [66] experts a row
#define FORMHP_RT_ASK 65        // u32 the host writes: [0] every n-th round, 0 = none; [1 + (round & 63)] = round + 1: that one, too

#ifdef FORMHP_SEATROWS_NOT_SENT      // FORMHP-SEATROWS, where the state has it: a row the host kept back is marked in its first weight, its answer is not read
#define FORMHP_RT_SENT(first_weight) (__float_as_uint(first_weight) != FORMHP_SEATROWS_NOT_SENT)
#else
#define FORMHP_RT_SENT(first_weight) true
#endif

struct FormhpRoundTallyRow {
    const int32_t* slots[FORMHP_RT_PARTS];   // i32 [rows, topk], nullptr = there is no such part
    const float* w[FORMHP_RT_PARTS];         // f32 [rows, topk]
};

struct FormhpRoundTally {
    const formhp_u64* round;   // the protocol round this launch belongs to (a word of the card)
    const formhp_u64* abort;   // != 0: the round was given up
    const uint32_t* ask;       // host memory, FORMHP_RT_ASK words
    uint32_t* ring;            // host memory, FORMHP_RT_RECENT records of rec_words each
    uint32_t* memo;            // a word of the card or nullptr: what the launch of layer 0 decided, for the round's other launches (they read no host memory then)
    const int32_t* lut;        // != nullptr: part lut_part holds no places but what this table (n_lut entries) has the places of
    uint32_t n_lut, lut_part, rec_words, max_rows, first, rows, topk, parts, ids_at, pad;   // first = the launch's first layer; ids_at != 0: part 0's table goes along, 16 bit an entry, that many u32
                                                                                            // into the record
};

template <int N>
struct FormhpRoundTallyTab {
    FormhpRoundTallyRow row[N];
};

template <int N>
__global__ void __launch_bounds__(FORMHP_RT_THREADS)
formhp_round_tally_kernel(const FormhpRoundTally t, const FormhpRoundTallyTab<N> tab, const uint32_t n)
{
    __shared__ uint32_t s_rec, s_round;      // the record + 1 (0 = not looked at), the round
    if (threadIdx.x == 0) {
        const uint32_t r = (uint32_t) formhp_ld_relaxed_sys(t.round);
        uint32_t rec = 0u;
        if (formhp_ld_relaxed_sys(t.abort) == 0ull) {
            if (t.memo != nullptr && t.first != 0u) {
                rec = *(volatile uint32_t*) t.memo;
            } else {
                const uint32_t every = formhp_ld_relaxed_sys_u32(t.ask);
                if (every != 0u && r % every == 0u) rec = 1u + ((r / every) & 15u);
                else if (formhp_ld_relaxed_sys_u32(t.ask + 1 + (r & 63u)) == r + 1u) rec = 17u + (r & 15u);
            }
        }
        if (t.memo != nullptr && t.first == 0u) *(volatile uint32_t*) t.memo = rec;
        s_round = r;
        s_rec = rec;
    }
    __syncthreads();
    if (s_rec == 0u) return;
    const uint32_t r = s_round, tid = threadIdx.x, step = blockDim.x;
    uint32_t* const rec = t.ring + (size_t) (s_rec - 1u) * t.rec_words;
    uint32_t* const at = rec + FORMHP_RT_HEAD;
    for (uint32_t i = tid; i < n; i += step) formhp_st_wt_u32(rec + t.first + i, 0u);        // who reads the record meanwhile sees that it is being written
    __threadfence_system();
    __syncthreads();
    const uint32_t per = t.parts * t.rows, total = n * per;
    for (uint32_t i = tid; i < total; i += step) {
        const uint32_t l = i / per, q = i - l * per, p = q / t.rows, row = q - p * t.rows;
        const int32_t* s = tab.row[l].slots[p];
        const float* w = tab.row[l].w[p];
        uint32_t digits = 0u;
        float sum = 0.0f;
        if (s != nullptr && FORMHP_RT_SENT(w[row * t.topk])) {
            const bool look = t.lut != nullptr && p == t.lut_part;
            for (uint32_t j = 0; j < t.topk; ++j) {
                int32_t x = s[row * t.topk + j];
                if (look) x = (x >= 0 && (uint32_t) x < t.n_lut) ? t.lut[x] : -1;
                if (x >= 0) {
                    digits += 1u << (2u * j);
                    sum += w[row * t.topk + j];
                }
            }
        }
        uint32_t* const e = at + 2u * (((size_t) (t.first + l) * t.parts + p) * t.max_rows + row);
        formhp_st_wt_u32(e, digits);
        formhp_st_wt_u32(e + 1, __float_as_uint(sum));
    }
    if (t.ids_at != 0u) {                    // [layer][row][(topk + 1) / 2] behind the entries of all layers
        const uint32_t half = (t.topk + 1u) / 2u, words = n * t.rows * half;
        uint32_t* const ids = rec + t.ids_at;
        for (uint32_t i = tid; i < words; i += step) {
            const uint32_t l = i / (t.rows * half), q = i - l * t.rows * half, row = q / half, j = 2u * (q - row * half);
            const int32_t* s = tab.row[l].slots[0];
            const uint32_t a = (uint32_t) s[row * t.topk + j] & 0xffffu, b = j + 1u < t.topk ? (uint32_t) s[row * t.topk + j + 1u] & 0xffffu : 0xffffu;
            formhp_st_wt_u32(ids + ((size_t) (t.first + l) * t.max_rows + row) * half + j / 2u, a | (b << 16));
        }
    }
    if (tid == 0u) {
        formhp_st_wt_u32(rec + 64, t.rows);
        formhp_st_wt_u32(rec + 65, t.parts);
        formhp_st_wt_u32(rec + 66, t.topk);
    }
    __threadfence_system();
    __syncthreads();
    for (uint32_t i = tid; i < n; i += step) formhp_st_release_sys_u32(rec + t.first + i, r + 1u);     // the layer's entries are there
}

// what the launcher refuses: 0 = fine, else the CUDA error code of an invalid value
static inline int formhp_round_tally_check(const FormhpRoundTally* t, const FormhpRoundTallyRow* rows, int32_t n)
{
    if (t == nullptr || rows == nullptr || n < 1 || n > FORMHP_RT_LAYERS || t->round == nullptr || t->abort == nullptr || t->ask == nullptr || t->ring == nullptr) return 1;
    if (t->parts < 1u || t->parts > FORMHP_RT_PARTS || t->rows < 1u || t->rows > t->max_rows || t->topk < 1u || t->topk > 16u || t->first + (uint32_t) n > 64u) return 1;
    if (t->lut != nullptr && (n != 1 || t->lut_part >= t->parts)) return 1;
    for (int32_t i = 0; i < n; ++i) {
        for (uint32_t p = 0; p < t->parts; ++p)
            if (rows[i].slots[p] != nullptr && rows[i].w[p] == nullptr) return 1;
        if (t->ids_at != 0u && rows[i].slots[0] == nullptr) return 1;
    }
    return 0;
}

// FORMHP-PASS-TALLY's count of one window (formhp_pass_tally.py), in one launch: out[part][row] = 4 x the row's number + the sum of its weights (FP64, as the torch chain has it), added up over the calls of a
// part -- each was handed some of the window's rows. ``ids``: the experts the rows ask for, 16 bit each. Both lie in page-locked host memory; the pass's end waits for them as for everything it left behind.
#define FORMHP_PT_CALLS 64
#define FORMHP_PT_THREADS 256
#define FORMHP_PT_BLOCKS 48

struct FormhpPassTallyCall {
    const int32_t* slots;      // i32 [rows, topk]
    const float* w;            // f32 [rows, topk]
    uint32_t part, first, rows, topk;
};

struct FormhpPassTally {
    double* out;               // [parts, rows]
    int16_t* ids;              // [rows, ids_topk] or nullptr
    const int32_t* want;       // where the ids come from
    uint32_t n_calls, parts, rows, ids_topk;
};

struct FormhpPassTallyCalls {
    FormhpPassTallyCall c[FORMHP_PT_CALLS];
};

__global__ void __launch_bounds__(FORMHP_PT_THREADS)
formhp_pass_tally_kernel(const FormhpPassTally t, const FormhpPassTallyCalls calls)
{
    const uint32_t step = gridDim.x * blockDim.x, at = blockIdx.x * blockDim.x + threadIdx.x, total = t.parts * t.rows;
    for (uint32_t i = at; i < total; i += step) {
        const uint32_t part = i / t.rows, row = i - part * t.rows;
        uint32_t digits = 0u;
        double sum = 0.0;
        for (uint32_t c = 0; c < t.n_calls; ++c) {
            if (calls.c[c].part != part || row < calls.c[c].first || row - calls.c[c].first >= calls.c[c].rows) continue;
            const uint32_t k = calls.c[c].topk, from = (row - calls.c[c].first) * k;
            const int32_t* s = calls.c[c].slots + from;
            const float* w = calls.c[c].w + from;
            for (uint32_t j = 0; j < k; ++j)
                if (s[j] >= 0) {
                    digits += 1u << (2u * j);
                    sum += (double) w[j];
                }
        }
        t.out[i] = 4.0 * (double) digits + sum;
    }
    if (t.ids != nullptr) {
        const uint32_t n = t.rows * t.ids_topk;
        for (uint32_t i = at; i < n; i += step) t.ids[i] = (int16_t) t.want[i];
    }
}

struct FormhpRoundTallyCard {       // a card's records, as the host's thread reads them
    const uint32_t* ring;
    uint32_t rec_words, max_rows, parts, own;      // own = the first part that was computed (the host's part 0 is what the router asked for)
};

static inline bool formhp_round_tally_whole(const uint32_t* rec, int32_t layers, uint32_t stamp)
{
    for (int32_t l = 0; l < layers; ++l)
        if (__atomic_load_n(rec + l, __ATOMIC_ACQUIRE) != stamp) return false;
    return true;
}

extern "C" {

// [0] sizeof the parameters [1] offsetof n_lut [2] sizeof a row [3] FORMHP_RT_PARTS [4] _LAYERS [5] _RECENT [6] _HEAD [7] _ASK (both builds; the Python mirror refuses another layout)
int formhp_round_tally_abi(uint64_t* out, int n)
{
    const uint64_t v[8] = {sizeof(FormhpRoundTally), offsetof(FormhpRoundTally, n_lut), sizeof(FormhpRoundTallyRow), FORMHP_RT_PARTS, FORMHP_RT_LAYERS, FORMHP_RT_RECENT, FORMHP_RT_HEAD, FORMHP_RT_ASK};
    if (n < 8) return -1;
    for (int i = 0; i < 8; ++i) out[i] = v[i];
    return 8;
}

// one launch behind the calls it counts (legal while a graph is recorded): ``n`` layers from ``t->first`` on. threads: the simulation's, 0 = as on the card
int formhp_round_tally_launch(const FormhpRoundTally* t, const FormhpRoundTallyRow* rows, int32_t n, int32_t threads, void* stream)
{
    const int bad = formhp_round_tally_check(t, rows, n);
    if (bad != 0) return bad;
    const uint32_t m = (uint32_t) n;
    if (n == 1) {
        FormhpRoundTallyTab<1> tab;
        tab.row[0] = rows[0];
#ifdef FORMHP_HOST_SIM
        formhp_sim_run_block(threads > 0 ? (unsigned) threads : FORMHP_RT_THREADS, [&] { formhp_round_tally_kernel<1>(*t, tab, m); });
#else
        formhp_round_tally_kernel<1><<<1, FORMHP_RT_THREADS, 0, (cudaStream_t) stream>>>(*t, tab, m);
#endif
    } else {
        FormhpRoundTallyTab<FORMHP_RT_LAYERS> tab = {};
        for (int32_t i = 0; i < n; ++i) tab.row[i] = rows[i];
#ifdef FORMHP_HOST_SIM
        formhp_sim_run_block(threads > 0 ? (unsigned) threads : FORMHP_RT_THREADS, [&] { formhp_round_tally_kernel<FORMHP_RT_LAYERS>(*t, tab, m); });
#else
        formhp_round_tally_kernel<FORMHP_RT_LAYERS><<<1, FORMHP_RT_THREADS, 0, (cudaStream_t) stream>>>(*t, tab, m);
#endif
    }
#ifdef FORMHP_HOST_SIM
    (void) stream;
    return 0;
#else
    (void) threads;
    return (int) cudaGetLastError();
#endif
}

// [0] sizeof the parameters [1] sizeof a call [2] FORMHP_PT_CALLS
int formhp_pass_tally_abi(uint64_t* out, int n)
{
    const uint64_t v[3] = {sizeof(FormhpPassTally), sizeof(FormhpPassTallyCall), FORMHP_PT_CALLS};
    if (n < 3) return -1;
    for (int i = 0; i < 3; ++i) out[i] = v[i];
    return 3;
}

int formhp_pass_tally_launch(const FormhpPassTally* t, const FormhpPassTallyCall* calls, int32_t threads, void* stream)
{
    if (t == nullptr || calls == nullptr || t->out == nullptr || t->parts < 1u || t->rows < 1u || t->n_calls > FORMHP_PT_CALLS || (t->ids != nullptr && (t->want == nullptr || t->ids_topk < 1u))) return 1;
    FormhpPassTallyCalls all = {};
    for (uint32_t i = 0; i < t->n_calls; ++i) {
        const FormhpPassTallyCall& c = calls[i];
        if (c.slots == nullptr || c.w == nullptr || c.part >= t->parts || c.topk < 1u || c.topk > 16u || c.first > t->rows || c.rows > t->rows - c.first) return 1;
        all.c[i] = c;
    }
    const uint32_t work = t->parts * t->rows, want = (work + 4u * FORMHP_PT_THREADS - 1u) / (4u * FORMHP_PT_THREADS), blocks = want < 1u ? 1u : want > FORMHP_PT_BLOCKS ? FORMHP_PT_BLOCKS : want;
#ifdef FORMHP_HOST_SIM
    (void) blocks;
    (void) stream;
    formhp_sim_run_block(threads > 0 ? (unsigned) threads : FORMHP_PT_THREADS, [&] { formhp_pass_tally_kernel(*t, all); });
    return 0;
#else
    (void) threads;
    formhp_pass_tally_kernel<<<blocks, FORMHP_PT_THREADS, 0, (cudaStream_t) stream>>>(*t, all);
    return (int) cudaGetLastError();
#endif
}

// The host's thread, without Python's lock. out[i] = the round + 1 record i of a card holds, 0 = none that is whole
int formhp_round_tally_rounds(const FormhpRoundTallyCard* c, int32_t layers, uint32_t* out)
{
    if (c == nullptr || out == nullptr || layers < 1 || layers > 64) return -1;
    for (uint32_t i = 0; i < FORMHP_RT_RECENT; ++i) {
        const uint32_t* rec = c->ring + (size_t) i * c->rec_words;
        const uint32_t stamp = __atomic_load_n(rec, __ATOMIC_ACQUIRE);
        out[i] = stamp != 0u && formhp_round_tally_whole(rec, layers, stamp) ? stamp : 0u;
    }
    return 0;
}

// One round of all cards (cards[0] = the host's): -> the rows that do not come out at one computation a lookup and the router's weights, the first ``max_out`` of them as layer << 16 | row;
// -1 - k: card k has no whole record of it (not yet, or no longer); -1001: the cards counted different numbers of rows. ``count`` = the rows looked at
int formhp_round_tally_judge(const FormhpRoundTallyCard* cards, int32_t n_cards, int32_t layers, uint32_t index, uint32_t stamp, float tol, uint32_t* out, int32_t max_out, uint32_t* count)
{
    if (cards == nullptr || n_cards < 1 || n_cards > 16 || layers < 1 || layers > 64 || index >= FORMHP_RT_RECENT || stamp == 0u) return -1000;
    const uint32_t* rec[16];
    for (int32_t c = 0; c < n_cards; ++c) {
        rec[c] = cards[c].ring + (size_t) index * cards[c].rec_words;
        if (!formhp_round_tally_whole(rec[c], layers, stamp)) return -1 - c;
    }
    const uint32_t rows = rec[0][64];
    int bad = 0;
    for (int32_t c = 1; c < n_cards; ++c)
        if (rec[c][64] != rows) bad = -1001;
    if (bad == 0 && rows <= cards[0].max_rows) {
        for (int32_t l = 0; l < layers; ++l)
            for (uint32_t row = 0; row < rows; ++row) {
                uint64_t digits = 0ull;
                double w = 0.0;
                for (int32_t c = 0; c < n_cards; ++c)
                    for (uint32_t p = cards[c].own; p < cards[c].parts; ++p) {
                        const uint32_t* e = rec[c] + FORMHP_RT_HEAD + 2u * (((size_t) l * cards[c].parts + p) * cards[c].max_rows + row);
                        float x;
                        memcpy(&x, e + 1, 4);
                        digits += e[0];
                        w += (double) x;
                    }
                const uint32_t* e = rec[0] + FORMHP_RT_HEAD + 2u * ((size_t) l * cards[0].parts * cards[0].max_rows + row);
                float want;
                memcpy(&want, e + 1, 4);
                const double off = w - (double) want;
                if (digits != (uint64_t) e[0] || !(off <= (double) tol && off >= -(double) tol)) {
                    if (bad < max_out && out != nullptr) out[bad] = (uint32_t) l << 16 | row;
                    ++bad;
                }
            }
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    for (int32_t c = 0; c < n_cards; ++c)
        if (!formhp_round_tally_whole(rec[c], layers, stamp)) return -1 - c;       // overwritten meanwhile
    if (count != nullptr) *count = rows;
    return bad;
}

}  // extern "C"

#endif  // FORMHP_ROUND_TALLY_CUH
