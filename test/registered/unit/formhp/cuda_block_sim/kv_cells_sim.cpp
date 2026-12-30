// SPDX-License-Identifier: MIT AND Apache-2.0
// kv_cells_sim <seed> <resident> <calls> <what> -- formhp_kvstream_many.cuh on the CPU, its blocks really beside each other (grid_together.hpp: a process a block, ``resident`` of them at a
// time), on a pool several sessions share. After every call each selected cell is looked up as the attention does and its BYTES on the card are held against that cell's row.
//
// The selections (`selection`) and the checks 1 to 3 are Basalt's test of the same kernel, tests/models/qwen4exp/kernels/kv_stream_parity.cpp of v0.10.0 (whole blocks, a partial one, the
// tail; every selected block resident with the host copy's bytes; the map inverts itself; the call leaves its own words at zero; no overflow, the counters add up):
//   Copyright (c) 2026 Jesus Gulfo, MIT License (the text stands in formhp_kvstream_kernels.cuh). Theirs runs on a card; here the blocks come in an order the dice choose.
// Added: sessions with a common beginning, a session that ends between the store and the resolve while another stream already writes its rows, writes and load-backs of other streams before and
// DURING the call, a pool that is just full / too full / cut to a live part, a dropped map, today's one-block kernel in between.
#include "grid_together.hpp"

#include <algorithm>
#include <set>

#define FORMHP_HOST_SIM 1
#undef __shared__
#define __shared__ static __attribute__((section("simsmem")))
extern unsigned char __start_simsmem[], __stop_simsmem[];

inline const int* words_of_the_grid = nullptr;                                // the running call's ctl: a block may be held up at its ticket and at its last count
inline int late_block = -1;
template <class T> T sim_add(T* p, T v) {
    const int* q = (const int*) p;
    if (words_of_the_grid && (q == words_of_the_grid + 39 || q == words_of_the_grid + 41)) sim::stroll(2);
    else sim::stroll(4999);
    return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST);
}
inline int atomicAdd(int* p, int v) { return sim_add(p, v); }
#define atomicAdd(p, v) sim_atomic_add(p, v)
inline int sim_atomic_add(int* p, int v) { return sim_add(p, v); }
inline unsigned long long sim_atomic_add(unsigned long long* p, unsigned long long v) { return sim_add(p, v); }
inline int atomicExch(int* p, int v) { sim::stroll(4999); return __atomic_exchange_n(p, v, __ATOMIC_SEQ_CST); }
inline int atomicCAS(int* p, int c, int v) { sim::stroll(997); __atomic_compare_exchange_n(p, &c, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); return c; }
inline uint4 __ldcv(const uint4* p) { return *p; }
template <class T> T __ldcg(const T* p) { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
inline void __threadfence() {}
inline void __threadfence_system() {}
inline int __float2int_rn(float v) { return (int) std::nearbyintf(v); }
inline int __shfl_up_sync(unsigned, int v, int o) { const int* b = sim::exchange(v); const int r = sim::lane() >= o ? b[sim::lane() - o] : v; sim::done(); return r; }
inline unsigned long long formhp_now_ns() { return (unsigned long long) (sim::clock_s() * 1e9); }
struct SimDim { int x; };
inline int threads_a_block = 0;
#define blockDim (SimDim{threads_a_block})
#define FORMHP_LOOK() sim::poll()
#include "formhp_kvstream_many.cuh"

using namespace formhp_kvs;

namespace {
int g_bad = 0;
#define FAIL(...) do { if (g_bad++ < 6) { std::fprintf(stderr, "  "); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } } while (0)

constexpr int HEADS = 2, DIM = 256, VALUES = HEADS * DIM, GROUPS = VALUES / 64, ROW = VALUES + 2 * GROUPS;
int BLOCKS = 6000, SLOTS = 2600, CAP = 600;                                    // pool blocks, card pages, lanes a query
constexpr int LINES = 12, STRIDE = 9000, PAGE = 64;                           // sessions, positions of one, rows the pool hands out at a time

struct Session { int len = 0; bool on = false, reading = false; std::vector<int> row; };

// A selection like qsa_block_topk's: ascending cells, whole blocks, the tail block's cells, and one partial block. (Basalt)
std::vector<int32_t> selection(int64_t n_kv, int64_t width, std::mt19937& rng) {
    std::vector<int32_t> ids;
    if (n_kv <= width) {
        for (int64_t c = 0; c < n_kv; ++c) ids.push_back((int32_t) c);
        return ids;
    }
    const int64_t n_bid = n_kv / 4, tail = n_kv - n_bid * 4;
    std::set<int64_t> blocks;
    const int64_t want_full = (width - tail) / 4, part = (width - tail) % 4;
    std::uniform_int_distribution<int64_t> any(0, n_bid - 1), recent(std::max<int64_t>(0, n_bid - 2048), n_bid - 1);
    while ((int64_t) blocks.size() < want_full + (part ? 1 : 0)) blocks.insert(rng() % 2 ? recent(rng) : any(rng));
    int64_t partial_block = part ? *std::next(blocks.begin(), (long) (rng() % blocks.size())) : -1;
    for (int64_t b : blocks) {
        const int64_t take = b == partial_block ? part : 4;
        for (int64_t i = 0; i < take; ++i) ids.push_back((int32_t) (b * 4 + i));
    }
    for (int64_t c = n_bid * 4; c < n_kv; ++c) ids.push_back((int32_t) c);
    std::sort(ids.begin(), ids.end());
    return ids;
}

// the packed cell as formhp_kvint8.quantize_rows writes it (its own arithmetic here, in double)
void pack(const uint16_t* x, uint8_t* out) {
    for (int g = 0; g < GROUPS; ++g) {
        double top = 0.0;
        for (int i = 0; i < 64; ++i) top = std::max(top, (double) std::fabs(__bfloat162float({x[g * 64 + i]})));
        const __half s = __float2half_rn((float) std::min(top / 127.0, 65504.0));
        const double sf = __half2float(s);
        for (int i = 0; i < 64; ++i) out[g * 64 + i] = (uint8_t) (int8_t) (sf > 0 ? std::max(-127.0, std::min(127.0, std::nearbyint(__bfloat162float({x[g * 64 + i]}) / sf))) : 0.0);
        std::memcpy(out + VALUES + 2 * g, &s, 2);
    }
}
// the same cell? a step of a code and of a scale is rounding, not another row
bool same_cell(const uint8_t* a, const uint8_t* b) {
    for (int i = 0; i < VALUES; ++i) if (std::abs((int) (int8_t) a[i] - (int) (int8_t) b[i]) > 1) return false;
    for (int g = 0; g < GROUPS; ++g) {
        uint16_t p, q;
        std::memcpy(&p, a + VALUES + 2 * g, 2); std::memcpy(&q, b + VALUES + 2 * g, 2);
        if (std::abs((int) p - (int) q) > 1) return false;
    }
    return true;
}
template <class T> T* shared_of(size_t n, int fill) { T* p = (T*) sim::shared(n * sizeof(T)); std::memset(p, fill, n * sizeof(T)); return p; }
}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    sim::init();
    const unsigned seed = (unsigned) std::atoi(argv[1]);
    const int resident = std::atoi(argv[2]), calls = std::atoi(argv[3]);
    const std::string what = argv[4];                                         // "all", or one hard case at every call: full, over, live, drop, end, rows, old
    std::mt19937 rng(seed);
    if (what == "full" || what == "over") { SLOTS = 1100; CAP = 1200; }       // the call's blocks take every page of the card
    sim::before = [] { std::memset(__start_simsmem, 0xff, (size_t) (__stop_simsmem - __start_simsmem)); };
    sim::run_block(RT, 16, [] {});                                            // the fibers' stacks, once: the blocks' processes inherit them

    const long long pool_rows = (long long) BLOCKS * 4;
    Map m = {};
    m.page_table = shared_of<int32_t>((size_t) BLOCKS, 0xff); m.slot_block = shared_of<int32_t>((size_t) SLOTS, 0xff); m.slot_stamp = shared_of<int32_t>((size_t) SLOTS, 0xff);
    m.slot_ref = shared_of<int32_t>((size_t) SLOTS, 0); m.ctl = shared_of<int32_t>((size_t) kCtlInts, 0);
    m.miss_block = shared_of<int32_t>((size_t) SLOTS, 0); m.miss_slot = shared_of<int32_t>((size_t) SLOTS, 0);
    m.ring_cap = what == "drop" ? 40 : 30000;
    m.ring = shared_of<int32_t>((size_t) (m.ring_cap + kRingSlack), 0);
    m.n_blocks = BLOCKS; m.n_slots = SLOTS; m.block_stamp = shared_of<int32_t>((size_t) BLOCKS, 0xff); m.recent_win = 8;
    uint8_t *host[2], *card[2], *mine[2];
    std::vector<uint8_t> truth[2];
    for (int a = 0; a < 2; ++a) {
        host[a] = shared_of<uint8_t>((size_t) pool_rows * ROW, 0);
        card[a] = shared_of<uint8_t>((size_t) SLOTS * 4 * ROW, 0x55);
        mine[a] = shared_of<uint8_t>((size_t) 64 * ROW, 0x55);
        truth[a].assign((size_t) pool_rows * ROW, 0);
    }
    Runs runs = {};
    runs.n = 2;
    for (int a = 0; a < 2; ++a) { runs.src[a] = host[a]; runs.dst[a] = card[a]; runs.len[a] = 4 * ROW; }
    int32_t* r2t = shared_of<int32_t>((size_t) LINES * STRIDE, 0);
    words_of_the_grid = m.ctl;

    // the pool hands out whole pages of rows, in no order
    std::vector<int> pages;
    for (int p = 1; p < pool_rows / PAGE; ++p) pages.push_back(p);
    std::shuffle(pages.begin(), pages.end(), rng);
    std::vector<int> holders((size_t) (pool_rows / PAGE), 0);
    std::vector<Session> ses(LINES);
    const auto grow = [&](int s, int len) {                                   // rows for positions up to len
        Session& S = ses[(size_t) s];
        while ((int) S.row.size() < len) {
            if (pages.empty()) return false;
            const int p = pages.back(); pages.pop_back();
            holders[(size_t) p] = 1;
            for (int i = 0; i < PAGE; ++i) { if (S.row.size() < STRIDE) r2t[s * STRIDE + (int) S.row.size()] = p * PAGE + i; S.row.push_back(p * PAGE + i); }
        }
        return true;
    };
    const auto end = [&](int s) {
        Session& S = ses[(size_t) s];
        for (size_t i = 0; i < S.row.size(); i += PAGE) { const int p = S.row[i] / PAGE; if (--holders[(size_t) p] == 0) pages.insert(pages.begin(), p); }
        S = Session{};
        std::memset(r2t + s * STRIDE, 0, STRIDE * 4);
    };
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint8_t> cell((size_t) ROW);
    const auto invent = [&](uint8_t* out) {                                   // a packed cell no other one resembles
        for (int i = 0; i < VALUES; i += 4) { const uint32_t v = rng(); for (int e = 0; e < 4; ++e) out[i + e] = (uint8_t) (int8_t) ((int) (v >> (8 * e) & 0xff) % 255 - 127); }
        for (int g = 0; g < GROUPS; ++g) { const __half h = __float2half_rn(0.001f + (float) (rng() % 1000) * 0.001f); std::memcpy(out + VALUES + 2 * g, &h, 2); }
    };
    struct Write { int row; bool back; std::vector<uint8_t> k, v; };           // another stream's: the cell's bytes into the host copy, then a word into the ring
    const auto writes_of = [&](int s, int from, int to, bool back) {
        std::vector<Write> w;
        for (int i = from; i < to; ++i) {
            Write x{ses[(size_t) s].row[(size_t) i], back, std::vector<uint8_t>((size_t) ROW), std::vector<uint8_t>((size_t) ROW)};
            invent(x.k.data()); invent(x.v.data());
            std::memcpy(truth[0].data() + (size_t) x.row * ROW, x.k.data(), ROW); std::memcpy(truth[1].data() + (size_t) x.row * ROW, x.v.data(), ROW);
            w.push_back(std::move(x));
        }
        return w;
    };
    const auto do_writes = [&](const std::vector<Write>& w, bool slowly) {
        for (const Write& x : w) {
            std::memcpy(host[0] + (size_t) x.row * ROW, x.k.data(), ROW); std::memcpy(host[1] + (size_t) x.row * ROW, x.v.data(), ROW);
            if (slowly) sim::stroll(24);
            ring_push(m, x.back ? -(x.row + 1) : x.row + 1);
        }
    };
    const auto start = [&](int s, int len, int parent) {                      // a prompt read by another stream; its beginning may be another session's rows
        Session& S = ses[(size_t) s];
        S.on = true;
        int common = 0;
        if (parent >= 0) {
            common = std::min(len, ses[(size_t) parent].len) / PAGE * PAGE;
            for (int i = 0; i < common; ++i) { S.row.push_back(ses[(size_t) parent].row[(size_t) i]); r2t[s * STRIDE + i] = S.row.back(); }
            for (int i = 0; i < common; i += PAGE) ++holders[(size_t) (S.row[(size_t) i] / PAGE)];
        }
        if (!grow(s, len)) { end(s); return; }
        S.len = len;
        do_writes(writes_of(s, common, len, false), false);
    };

    int32_t *lanes = shared_of<int32_t>((size_t) 64 * CAP, 0xff), *rows = shared_of<int32_t>((size_t) 64 * CAP, 0xff), *rows_out = shared_of<int32_t>((size_t) 64 * CAP, 0x55);
    int64_t *lens8 = shared_of<int64_t>(64, 0), *loc8 = shared_of<int64_t>(64, 0);
    int32_t *lens4 = shared_of<int32_t>(64, 0), *loc4 = shared_of<int32_t>(64, 0), *req = shared_of<int32_t>(64, 0);
    constexpr int WIDE = VALUES + 40;                                        // K and V are views of a wider tensor, a gap between the heads
    uint16_t* x[2] = {shared_of<uint16_t>((size_t) 64 * WIDE, 0), shared_of<uint16_t>((size_t) 64 * WIDE, 0)};
    const auto grid = [&](const char* name, int blocks, int threads, int res, const std::function<void()>& fn) {
        threads_a_block = threads;
        sim::launch_together(name, {blocks, 1, 1}, threads, 16, res, seed * 7919u + rng() % 100000u, [&] { if (sim::cur == 0 && sim::block.x == late_block) usleep(40000); fn(); });
        sim::beside = nullptr;
        late_block = -1;
    };

    long long cells = 0, foreign = 0, shared_rounds = 0, ended = 0, just_full = 0, overflows = 0, own_rows = 0, drops = 0, most_blocks = 0, resident_cells = 0;
    unsigned long long lookups = 0;
    for (int call = 0; call < calls; ++call) {
        // sessions come, end and share a beginning
        if (ses[0].on == false) start(0, 1500 + (int) (rng() % 3000), -1);
        for (int s = 1; s < LINES - 1; ++s) if (!ses[(size_t) s].on && rng() % 4 == 0) start(s, 200 + (int) (rng() % 2500), rng() % 2 ? 0 : -1);
        const bool hard = what == "all";
        const bool full = what == "full" || (hard && call % 9 == 7), over = what == "over" && call % 2 == 1;
        // who decodes: up to four rows of up to eight sessions
        std::vector<int> who;
        for (int s = 0; s < LINES - 1; ++s) if (ses[(size_t) s].on && ses[(size_t) s].len + 8 < STRIDE) who.push_back(s);
        std::shuffle(who.begin() + 1, who.end(), rng);
        const int many = full || over ? 8 : 1 + (int) (rng() % 5);
        if ((int) who.size() > many) who.resize((size_t) many);
        std::vector<std::array<int, 2>> q;                                    // (session, position)
        for (int s : who) {
            const int k = 1 + (int) (rng() % 4), l = ses[(size_t) s].len;
            if (!grow(s, l + k)) continue;
            for (int i = 0; i < k; ++i) q.push_back({s, l + i});
            ses[(size_t) s].len += k;
        }
        const int n_q = (int) q.size() + (int) (rng() % 3), used = (int) q.size();   // rows nobody uses: a recorded round has a fixed number
        std::fill(loc4, loc4 + 64, -1); std::fill(loc8, loc8 + 64, -1);
        for (int i = 0; i < n_q; ++i) {
            for (int a = 0; a < 2; ++a)
                for (int h = 0; h < HEADS; ++h)
                    for (int d = 0; d < DIM; ++d) {
                        const float big = i % 5 == 0 && d < 64 ? 30.f : 1.f;
                        x[a][(size_t) i * WIDE + (size_t) h * (DIM + 8) + d] = d / 64 == 3 && i % 7 == 2 ? 0 : __float2bfloat16_rn(nd(rng) * big).b;
                    }
            loc4[i] = i < used ? ses[(size_t) q[(size_t) i][0]].row[(size_t) q[(size_t) i][1]] : (rng() % 2 ? -1 : 0);
            loc8[i] = loc4[i];
        }
        const bool wide = call % 2;
        // the pass's own cells, stored in one launch
        Cells c = {};
        c.loc = wide ? (const void*) loc8 : loc4; c.loc8 = wide; c.n = n_q; c.heads = HEADS; c.head_dim = DIM; c.row_bytes = ROW;
        for (int a = 0; a < 2; ++a) { c.x[a] = x[a]; c.card[a] = mine[a]; c.host[a] = host[a]; c.cell_step[a] = WIDE; c.head_step[a] = DIM + 8; }
        grid("store", n_q, kStoreThreads, resident, [&] { store_kernel(m, c); });
        std::vector<uint16_t> flat((size_t) VALUES);
        for (int i = 0; i < used; ++i)
            for (int a = 0; a < 2; ++a) {
                for (int v = 0; v < VALUES; ++v) flat[(size_t) v] = x[a][(size_t) i * WIDE + (size_t) (v / DIM) * (DIM + 8) + (size_t) (v % DIM)];
                pack(flat.data(), truth[a].data() + (size_t) loc4[i] * ROW);
                if (!same_cell(host[a] + (size_t) loc4[i] * ROW, truth[a].data() + (size_t) loc4[i] * ROW)) FAIL("call %d: cell %d (%s) stored wrongly", call, i, a ? "V" : "K");
                if (std::memcmp(mine[a] + (size_t) i * ROW, host[a] + (size_t) loc4[i] * ROW, ROW)) FAIL("call %d: cell %d on the card is not the host's", call, i);
            }
        // what other streams have done since the last call: a load-back over some of a decoding session's old rows, a drop somebody asks for
        std::set<int> gone;
        if (rng() % 3 == 0) {
            const int s = who[rng() % who.size()], at = (int) (rng() % (unsigned) (ses[(size_t) s].len / PAGE)) * PAGE;
            if (at + PAGE <= ses[(size_t) s].len - 4) { const auto w = writes_of(s, at, at + PAGE, true); do_writes(w, false); foreign += (long long) w.size(); }
        }
        if (what == "flood") {                                                // a whole session loaded back at once: the ring holds more entries than its block reads at a time
            const auto w = writes_of(who[0], 0, ses[(size_t) who[0]].len / PAGE * PAGE - PAGE, call % 3 != 0);
            do_writes(w, false); foreign += (long long) w.size();
        }
        if (what == "drop" ? call % 3 == 2 : what == "over" ? call % 4 == 1 : hard && call % 13 == 11) m.ctl[18] = 1;   // (beyond the pages with an empty card: more claims than pages)
        // a session ends here, between the store and the resolve; the next owner of its rows is already writing while the call runs
        std::vector<Write> during;
        if ((what == "end" || (hard && call % 4 == 1)) && who.size() > 1) {
            const int s = who.back();
            const std::vector<int> left = ses[(size_t) s].row;
            const int l = ses[(size_t) s].len;
            end(s);
            for (auto& e : q) if (e[0] == s) e[0] = -1;
            gone.insert(s);
            ++ended;
            Session& L = ses[LINES - 1];                                     // the line of a prompt that is being read
            if (L.on) end(LINES - 1);
            L.on = L.reading = true;
            const int from = std::max(0, l - 40) / PAGE * PAGE;
            for (int i = from; i < (int) left.size(); ++i) {
                const int p = left[(size_t) i] / PAGE;
                if (i % PAGE == 0) {
                    const auto it = std::find(pages.begin(), pages.end(), p);
                    if (it == pages.end()) { i += PAGE - 1; continue; }         // another session holds it too
                    pages.erase(it); holders[(size_t) p] = 1;
                }
                r2t[(LINES - 1) * STRIDE + (int) L.row.size()] = left[(size_t) i];
                L.row.push_back(left[(size_t) i]);
            }
            L.len = (int) L.row.size();
            during = writes_of(LINES - 1, 0, L.len, false);
        } else if (rng() % 2 && ses[LINES - 1].on) {
            during = writes_of(LINES - 1, 0, std::min(ses[LINES - 1].len, 30), rng() % 2);
        }
        foreign += (long long) during.size();
        if (!during.empty()) sim::beside = [&] { do_writes(during, true); };
        // the selection
        std::fill(lanes, lanes + 64 * CAP, -1);
        std::set<int> want;                                                   // the blocks of this call
        unsigned long long looks = 0;
        int strangers = 0;
        std::set<int> lines;
        for (int i = 0; i < n_q; ++i) {
            const int s = i < used ? q[(size_t) i][0] : -1;
            const int n_kv = i < used && s >= 0 ? q[(size_t) i][1] + 1 : 0;
            lens4[i] = n_kv; lens8[i] = n_kv; req[i] = s >= 0 ? s : 0;
            if (s < 0) { for (int j = 0; j < CAP; ++j) lanes[i * CAP + j] = (int) (rng() % 5000); continue; }   // a row that has ended: whatever still lies there
            lines.insert(s);
            const int width = full || over ? CAP : std::min(CAP, 40 + (int) (rng() % (unsigned) CAP));
            std::vector<int32_t> sel = selection(n_kv, std::min(n_kv, width), rng);
            while ((int) sel.size() < CAP && rng() % 3) sel.push_back(n_kv + (int) (rng() % 50));                    // behind the row's end: not attended
            std::copy(sel.begin(), sel.end(), lanes + i * CAP);
        }
        if (full || over) {                                                   // the card's pages just full, or 30 too few
            const int room = SLOTS + (over ? 30 : 0);
            std::set<int> seen;
            for (int i = 0; i < n_q; ++i)
                for (int j = 0; j < CAP; ++j) {
                    int& p = lanes[i * CAP + j];
                    if (p < 0 || p >= lens4[i]) continue;
                    const int b = r2t[req[i] * STRIDE + p] >> 2;
                    if (!seen.count(b)) { if ((int) seen.size() >= room) p = -1; else seen.insert(b); }
                }
        }
        const bool by_row = what == "rows" || (hard && call % 5 == 3), old = what == "old" ? call % 2 : hard && call % 6 == 4;
        for (int i = 0; i < n_q; ++i)
            for (int j = 0; j < CAP; ++j) {
                const int p = lanes[i * CAP + j];
                rows[i * CAP + j] = p >= 0 && p < lens4[i] ? r2t[req[i] * STRIDE + p] : -1;
            }
        const bool strange = !old && rng() % 6 == 0 && used > 0 && q[0][0] >= 0;   // a line of the table that names a row outside the pool
        const int32_t spared = r2t[req[0] * STRIDE + std::max(0, lanes[0])];
        if (strange) { if (lanes[0] >= 0 && lanes[0] < lens4[0]) { r2t[req[0] * STRIDE + lanes[0]] = (int32_t) pool_rows + 7; for (int i = 0; i < n_q; ++i) for (int j = 0; j < CAP; ++j) { const int p = lanes[i * CAP + j]; if (p >= 0 && p < lens4[i]) rows[i * CAP + j] = r2t[req[i] * STRIDE + p]; } } }
        for (int i = 0; i < n_q; ++i)
            for (int j = 0; j < CAP; ++j) {
                const int row = rows[i * CAP + j];
                if (row < 0) continue;
                if (row >= pool_rows) { ++strangers; continue; }
                want.insert(row >> 2);
                const int left = j ? rows[i * CAP + j - 1] : -1;
                if (left < 0 || (left >> 2) != (row >> 2)) ++looks;
            }
        int before[kCtlInts];
        std::memcpy(before, m.ctl, sizeof before);
        const int live = what == "live" || (hard && call % 11 == 9) ? SLOTS - 400 - (int) (rng() % 300) : 0;
        if ((what == "live" || hard) && live != m.ctl[kCtlLive]) grid("set_live", 1, 256, 1, [&] { set_live_kernel(m, live); });
        const int have = live ? live : SLOTS;

        // the call
        Pick p = {};
        p.lanes = by_row ? rows : lanes; p.n_q = n_q; p.cap = CAP;
        if (!by_row) { p.r2t = r2t; p.stride = STRIDE; p.max_col = STRIDE - 1; p.len = wide ? (const void*) lens8 : lens4; p.len8 = wide; p.req = req; p.req8 = 0; }
        Own own = {};
        if (rng() % 8) { own.loc = c.loc; own.loc8 = c.loc8; own.n = n_q; own.src[0] = mine[0]; own.src[1] = mine[1]; own_rows += n_q; }
        const int blocks = old ? 1 : (n_q * CAP + RT - 1) / RT;
        late_block = rng() % 2 ? (int) (rng() % (unsigned) blocks) : -1;
        if (old) grid("resolve (one block)", 1, RT, resident, [&] { resolve_kernel(m, runs, rows, nullptr, n_q, CAP); });
        else grid("resolve", blocks, RT, resident, [&] { resolve_many_kernel(m, runs, p, own); });
        if (by_row && !old) grid("translate", 3, 256, 3, [&] { translate_kernel(m, rows, rows_out, (long long) n_q * CAP); });
        grid("copy", 3, 128, 3, [&] { copy_kernel(m, runs); });
        if (strange) r2t[req[0] * STRIDE + std::max(0, lanes[0])] = spared;

        // 1. every selected cell: its block has a page, and there lie its bytes
        std::set<int> homeless;
        for (int i = 0; i < n_q; ++i)
            for (int j = 0; j < CAP; ++j) {
                const int row = rows[i * CAP + j];
                const int pg = row >= 0 && row < pool_rows ? m.page_table[row >> 2] : -1, at = pg >= 0 ? pg * 4 + (row & 3) : -1;
                if (by_row && !old && rows_out[i * CAP + j] != at) FAIL("call %d: lane %d.%d translated to %d, not %d", call, i, j, rows_out[i * CAP + j], at);
                if (row < 0 || row >= pool_rows) continue;
                if (pg < 0) { homeless.insert(row >> 2); continue; }
                if (pg >= have) { FAIL("call %d: block %d lies on page %d of %d", call, row >> 2, pg, have); continue; }
                ++cells;
                for (int a = 0; a < 2; ++a)
                    if (!same_cell(card[a] + (size_t) at * ROW, truth[a].data() + (size_t) row * ROW)) FAIL("call %d: lane %d.%d (session %d, position %d, row %d): the card holds other bytes (%s)", call, i, j,
                                                                                                          req[i], by_row ? -1 : lanes[i * CAP + j], row, a ? "V" : "K");
            }
        const int need = (int) want.size();
        if ((int) homeless.size() != std::max(0, need - have)) FAIL("call %d: %zu of %d blocks have no page, %d pages", call, homeless.size(), need, have);
        overflows += need > have;
        just_full += need == have;
        most_blocks = std::max<long long>(most_blocks, blocks);
        // 2. the map inverts itself
        for (int b = 0; b < BLOCKS; ++b) if (m.page_table[b] < -1 || m.page_table[b] >= SLOTS || (m.page_table[b] >= 0 && m.slot_block[m.page_table[b]] != b)) { FAIL("call %d: the map is broken at block %d (%d)", call, b, m.page_table[b]); break; }
        for (int s = 0; s < SLOTS; ++s) if (m.slot_block[s] >= 0 && m.page_table[m.slot_block[s]] != s) { FAIL("call %d: page %d is not in the map", call, s); break; }
        // 2b. EVERY cell on the card is its row's, selected or not -- but for rows with a word still in the ring: the next call would hand them out as they are
        {
            const unsigned long long* rc = (const unsigned long long*) (m.ctl + 14);
            std::set<int> open;
            for (unsigned long long i = rc[0]; i < rc[1]; ++i) { const int v = m.ring[i % (unsigned long long) (m.ring_cap + kRingSlack)]; open.insert((v > 0 ? v : -v) - 1); }
            for (int s = 0; s < SLOTS; ++s)
                for (int i = 0; m.slot_block[s] > 0 && i < 4; ++i) {
                    const int row = m.slot_block[s] * 4 + i;
                    if (open.count(row)) continue;
                    ++resident_cells;
                    for (int a = 0; a < 2; ++a)
                        if (!same_cell(card[a] + ((size_t) s * 4 + i) * ROW, truth[a].data() + (size_t) row * ROW)) FAIL("call %d: page %d still holds other bytes for row %d (%s)", call, s, row, a ? "V" : "K");
                }
        }
        // 3. the call's own words are zero again, the counters add up
        if (m.ctl[kCtlTicket] || m.ctl[kCtlDone] || m.ctl[kCtlMiss] || m.ctl[kCtlSet]) FAIL("call %d: words left: %d %d %d %d", call, m.ctl[kCtlTicket], m.ctl[kCtlDone], m.ctl[kCtlMiss], m.ctl[kCtlSet]);
        const auto big = [](const int* w, int i) { unsigned long long v; std::memcpy(&v, w + i, 8); return v; };
        const unsigned long long l = big(m.ctl, 6) - big(before, 6), mi = big(m.ctl, 4) - big(before, 4), set = big(m.ctl, 32) - big(before, 32);
        const unsigned long long split = big(m.ctl, 24) - big(before, 24) + big(m.ctl, 26) - big(before, 26);
        if (m.ctl[0] != before[0] + 1 || big(m.ctl, 8) != big(before, 8) + 1) FAIL("call %d: epoch %d after %d", call, m.ctl[0], before[0]);
        if (l != looks) FAIL("call %d: %llu lookups, %llu expected", call, l, looks);
        if (need <= have && set != (unsigned long long) need) FAIL("call %d: a working set of %llu, %d expected", call, set, need);
        if (split != mi) FAIL("call %d: %llu misses, %llu by kind", call, mi, split);
        if (m.ctl[13] - before[13] != strangers) FAIL("call %d: %d rows outside the pool counted, %d there", call, m.ctl[13] - before[13], strangers);
        if ((need > have) != (m.ctl[3] != 0)) FAIL("call %d: overflow word %d with %d blocks for %d pages", call, m.ctl[3], need, have);
        m.ctl[3] = 0;
        drops += m.ctl[20] - before[20];
        lookups += l;
        shared_rounds += lines.count(0) && lines.size() > 1;
        if (g_bad > 5) break;
    }
    std::printf("%d calls, %lld selected cells byte-compared and %lld on the card, %llu lookups, %llu misses, %lld own rows, %lld writes of other streams (%d refreshed, %d evicted), %lld rounds with a common beginning, "
                "%lld sessions ended in a round, %lld calls that take every page, %lld beyond them, %lld maps dropped, up to %lld kernel blocks: %d failures\n",
                calls, cells, resident_cells, lookups, *(unsigned long long*) (m.ctl + 4), own_rows, foreign, m.ctl[21], m.ctl[22], shared_rounds, ended, just_full, overflows, drops, most_blocks, g_bad);
    return g_bad ? 1 : 0;
}
