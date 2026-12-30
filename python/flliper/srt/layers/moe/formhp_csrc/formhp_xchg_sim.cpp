// SPDX-License-Identifier: Apache-2.0
// Test-time library (formhp-v-1025): the UNMODIFIED exchange kernels of formhp_xchg_kernels.cu compiled for the host over the simulated
// primitives of formhp_host_sim.h, launched as one block of N std::threads. ctypes calls it with the same by-value endpoint struct the CUDA
// build takes (the Python mirror XchgEndpointC is verified against formhp_sim_abi). Not part of any production build.
#define FORMHP_HOST_SIM 1
#include "formhp_xchg_kernels.cu"

#include <functional>

extern "C" {

// the device drain switch of the CPU build (formhp_xchg_peerwait_memop_enable sets g_formhp_peerwait_on on the card)
void formhp_sim_peerwait_drain_enable(int on) { g_formhp_peerwait_on = on ? 1u : 0u; }

// formhp-spinwait-1110 (7xc5c4 fix 2): the CPU twin of formhp_xchg_peerwait_cas (the same contract: returns the found word, swaps only on a match)
uint32_t formhp_sim_cas_u32(uint32_t* p, uint32_t expect, uint32_t desired)
{
    __atomic_compare_exchange_n(p, &expect, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    return expect;
}

int formhp_sim_abi(uint64_t* out, int n)
{
    const uint64_t v[4] = {sizeof(FormhpXchgEndpoint), offsetof(FormhpXchgEndpoint, deadline_ns), offsetof(FormhpXchgEndpoint, counter_base),
                           FORMHP_XCHG_UNROLL_MAX};
    if (n < 4) return -1;
    for (int i = 0; i < 4; ++i) out[i] = v[i];
    return 4;
}

void formhp_sim_put(FormhpXchgEndpoint ep, const void* h, const int32_t* ids, const float* w, int32_t n_rows, int32_t layer, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] { formhp_xchg_put_kernel(ep, (const uint4*) h, ids, w, n_rows, layer); });
}

void formhp_sim_wait_add(FormhpXchgEndpoint ep, float* total, int32_t n_rows, int32_t layer, int32_t unroll, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] { formhp_xchg_wait_add_kernel(ep, (float4*) total, n_rows, layer, unroll); });
}

// formhp-peerpipe-1026 (D2a): the skip variants + the count self-test kernel
void formhp_sim_put_skip(FormhpXchgEndpoint ep, const void* h, const int32_t* ids, const float* w, int32_t n_rows, int32_t layer,
                         const uint8_t* tier_row, uint32_t n_experts, formhp_u64* seat_ctl, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads,
                         [&] { formhp_xchg_put_skip_kernel(ep, (const uint4*) h, ids, w, n_rows, layer, tier_row, n_experts, seat_ctl); });
}

void formhp_sim_wait_add_skip(FormhpXchgEndpoint ep, float* total, int32_t n_rows, int32_t layer, int32_t unroll, formhp_u64* seat_ctl,
                              int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] { formhp_xchg_wait_add_skip_kernel(ep, (float4*) total, n_rows, layer, unroll, seat_ctl); });
}

void formhp_sim_count_selftest(const int32_t* ids, uint32_t n_ids, const uint8_t* tier_row, uint32_t n_experts, uint32_t* out, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] { formhp_xchg_count_selftest_kernel(ids, n_ids, tier_row, n_experts, out); });
}

// S-E1 step 3 / s-e3 C.15: the LENT landing wait of the put kernels (one block of N threads), and its configuration (the same global the card build sets with cudaMemcpyToSymbol)
int formhp_sim_lent_config(const FormhpLentCfg* cfg) { return (int) formhp_xchg_lent_config(cfg); }

void formhp_sim_lent_wait(const int32_t* ids, uint32_t n_ids, const uint8_t* tier_row, uint32_t n_experts, int32_t layer, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] { formhp_lent_wait(ids, n_ids, tier_row, n_experts, layer); });
}

int formhp_sim_lent_abi(uint64_t* out, int n)
{
    if (n < 2) return -1;
    out[0] = sizeof(FormhpLentCfg);
    out[1] = offsetof(FormhpLentCfg, lent_code);
    return 2;
}

// formhp-peerdev-1026: the peer kernels (the device window of an expert peer), same one-block-of-N-threads harness
void formhp_sim_peer_wait(FormhpPeerEndpoint ep, void* h_out, int32_t* ids_out, float* w_out, int32_t n_rows, int32_t layer, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] { formhp_xchg_peer_wait_kernel(ep, (uint4*) h_out, ids_out, w_out, n_rows, layer); });
}

// formhp-peerpipe-1026 (D2b): the pre-armed layer-0 wait
void formhp_sim_peer_arm_wait(FormhpPeerEndpoint ep, void* h_out, int32_t* ids_out, float* w_out, int32_t n_rows, int32_t layer, const long long* arm,
                              formhp_u64* started, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads,
                         [&] { formhp_xchg_peer_arm_wait_kernel(ep, (uint4*) h_out, ids_out, w_out, n_rows, layer, arm, started, 0); });
}

// nemochonk-1219 (m1x): the same kernel as its graph's ONLY wait (the C++ round loop's arm graph; the card build bakes it through formhp_xchg_peerwait_arm_solo)
void formhp_sim_peer_arm_wait_solo(FormhpPeerEndpoint ep, void* h_out, int32_t* ids_out, float* w_out, int32_t n_rows, int32_t layer, const long long* arm,
                                   formhp_u64* started, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads,
                         [&] { formhp_xchg_peer_arm_wait_kernel(ep, (uint4*) h_out, ids_out, w_out, n_rows, layer, arm, started, 1); });
}

// formhp-peerchain-1029 (FORMHP-PEERCLS): the classify-folded wait and the lane function alone
void formhp_sim_peer_wait_cls(FormhpPeerEndpoint ep, FormhpPeerClassify c, void* h_out, int32_t* ids_out, float* w_out, int32_t n_rows, int32_t layer,
                              int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] { formhp_xchg_peer_wait_cls_kernel(ep, c, (uint4*) h_out, ids_out, w_out, n_rows, layer); });
}

void formhp_sim_peer_classify(FormhpPeerClassify c, const int32_t* ids, const float* w, int32_t n, int32_t layer, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] { formhp_xchg_peer_classify_kernel(c, ids, w, (uint32_t) n, layer); });
}

void formhp_sim_peer_put(FormhpPeerEndpoint ep, const void* partial, int32_t n_rows, int32_t layer, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] { formhp_xchg_peer_put_kernel(ep, (const uint4*) partial, n_rows, layer); });
}

// formhp-v100pfkern-1109: the prefill piece's kernels (one block of N threads), and their launch contract (the launcher's checks, minus the CUDA-only ones)
void formhp_sim_peer_wait_pf(FormhpPeerPfEndpoint ep, int32_t layer, void* h_out, int32_t* ids_out, float* w_out, int32_t* n_dev, int32_t B, int32_t phase,
                             int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] { formhp_xchg_peer_wait_pf_kernel(ep, layer, (uint4*) h_out, ids_out, w_out, n_dev, B, phase); });
}

// formhp-pfgridcopy-1122: the grid copy behind a HEAD wait; the blocks run one after the other in `order` (0: ascending, 1: descending -- the bytes and the
// block that ends the receive must not depend on it)
void formhp_sim_peer_copy_pf(FormhpPeerPfEndpoint ep, int32_t layer, void* h_out, int32_t* ids_out, float* w_out, const int32_t* n_dev, int32_t threads,
                             int32_t blocks, int32_t order)
{
    gridDim.x = (unsigned) blocks;
    for (int32_t b = 0; b < blocks; ++b) {
        blockIdx.x = (unsigned) (order ? blocks - 1 - b : b);
        formhp_sim_run_block((unsigned) threads, [&] { formhp_xchg_peer_copy_pf_kernel(ep, layer, (uint4*) h_out, ids_out, w_out, n_dev); });
    }
    blockIdx.x = 0;
    gridDim.x = 1;
}

void formhp_sim_peer_put_pf(FormhpPeerPfEndpoint ep, int32_t layer, const void* partial, const int32_t* n_dev, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] { formhp_xchg_peer_put_pf_kernel(ep, layer, (const uint4*) partial, n_dev); });
}

int formhp_sim_pf_contract(FormhpPeerPfEndpoint ep, int32_t layer, int32_t B, int32_t phase) { return formhp_pf_contract(ep, layer, B, phase); }

// formhp-devdraft-c-1028 (FORMHP-PUTDOOR): the fused put+door kernel, its two blocks run one after the other in `order` (0: put first,
// 1: door first -- the GPU runs them side by side, and the bytes must not depend on the order), and the two-launch reference.
void formhp_sim_putdoor_skip(FormhpXchgEndpoint xep, FormhpDoorEndpoint dep, const void* h, const int32_t* ids, const float* w, int32_t n_rows,
                             int32_t layer, const uint8_t* tier_row, uint32_t n_experts, formhp_u64* seat_ctl, const int32_t* door_ids,
                             const float* door_w, formhp_u64* door_ctl, int32_t threads, int32_t order)
{
    for (unsigned k = 0; k < 2u; ++k) {
        blockIdx.x = order ? 1u - k : k;
        formhp_sim_run_block((unsigned) threads, [&] {
            formhp_putdoor_skip_kernel(xep, dep, (const uint4*) h, ids, w, n_rows, layer, tier_row, n_experts, seat_ctl, door_ids, door_w,
                                       door_ctl);
        });
    }
    blockIdx.x = 0;
}

void formhp_sim_door_store_credit(FormhpDoorEndpoint dep, const void* x, const int32_t* ids, const float* w, int32_t n_rows, int32_t layer,
                                  formhp_u64* door_ctl, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] { formhp_door_store_credit_kernel(dep, (const uint4*) x, ids, w, n_rows, layer, door_ctl); });
}

// v100-1224 (FORMHP-DOOR-EARLY): in which order the words asked for ahead are read (0 flag, 1 the word behind it, 2 rows, 3 stamp), and who is called before each and behind the last
void formhp_sim_ask(const int32_t* order, void (*look)(int))
{
    for (int k = 0; k < 4; ++k) g_formhp_ask_order[k] = order != nullptr ? order[k] : k;
    g_formhp_ask_look = look;
}

// formhp-barput-1029 (FORMHP-PUTGRID / FORMHP-TAIL): the grid kernels, `blocks` blocks of `threads` run one after another in `order`
// (0: block 0 first, 1: the last block first -- it then takes ticket 0 and leads: the bytes must not depend on which block leads), and
// the reference door tail (formhp_door_wait_add_rows_kernel) in this library too, so one test drives both halves of the old pair.
static void formhp_sim_grid(unsigned blocks, unsigned threads, int order, const std::function<void()>& body)
{
    gridDim.x = blocks;
    for (unsigned k = 0; k < blocks; ++k) {
        blockIdx.x = order ? blocks - 1u - k : k;
        formhp_sim_run_block(threads, body);
    }
    blockIdx.x = 0;
    gridDim.x = 1;
}

// formhp-d2d-1029 (FORMHP-PEERPUTGRID): the peer's grid put, blocks one after another in `order` (the bytes must not depend on it)
void formhp_sim_peer_putgrid(FormhpPeerEndpoint ep, const void* partial, int32_t n_rows, int32_t layer, formhp_u64* grid_ctl, int32_t blocks,
                             int32_t threads, int32_t order)
{
    formhp_sim_grid((unsigned) blocks, (unsigned) threads, order,
                    [&] { formhp_xchg_peer_putgrid_kernel(ep, (const uint4*) partial, n_rows, layer, grid_ctl); });
}

void formhp_sim_putgrid(FormhpXchgEndpoint xep, FormhpDoorEndpoint dep, const void* h, const int32_t* ids, const float* w, int32_t n_rows, int32_t layer,
                        const uint8_t* tier_row, uint32_t n_experts, formhp_u64* seat_ctl, const int32_t* door_ids, const float* door_w,
                        formhp_u64* door_ctl, formhp_u64* grid_ctl, int32_t unroll, int32_t door_keep, int32_t blocks, int32_t threads,
                        int32_t order)
{
    formhp_sim_grid((unsigned) blocks, (unsigned) threads, order, [&] {
        formhp_putgrid_kernel(xep, dep, (const uint4*) h, ids, w, n_rows, layer, tier_row, n_experts, seat_ctl, door_ids, door_w, door_ctl, grid_ctl,
                              unroll, door_keep);
    });
}

void formhp_sim_tailx(FormhpXchgEndpoint xep, FormhpDoorEndpoint dep, float* total, void* out, const void* more, int32_t how, const int32_t* cpu_slots, int32_t topk, int32_t n_rows,
                     int32_t layer, int32_t unroll, formhp_u64* seat_ctl, const long long* n_cold, formhp_u64* door_ctl, formhp_u64* grid_ctl,
                     int32_t blocks, int32_t threads, int32_t order)
{
    formhp_sim_grid((unsigned) blocks, (unsigned) threads, order, [&] {
        if ((how & 1) != 0)
            formhp_tailq_kernel(xep, dep, (float4*) total, (uint2*) out, cpu_slots, topk, n_rows, layer, unroll, seat_ctl, n_cold, door_ctl, grid_ctl + 8, (const uint4*) more, (uint32_t) how >> 8);
        else
            formhp_tail_kernel(xep, dep, (float4*) total, (uint2*) out, cpu_slots, topk, n_rows, layer, unroll, seat_ctl, n_cold, door_ctl, grid_ctl + 8, (const uint4*) more);
    });
}

void formhp_sim_tail(FormhpXchgEndpoint xep, FormhpDoorEndpoint dep, float* total, void* out, const int32_t* cpu_slots, int32_t topk, int32_t n_rows,
                     int32_t layer, int32_t unroll, formhp_u64* seat_ctl, const long long* n_cold, formhp_u64* door_ctl, formhp_u64* grid_ctl,
                     int32_t blocks, int32_t threads, int32_t order)
{
    formhp_sim_tailx(xep, dep, total, out, nullptr, 0, cpu_slots, topk, n_rows, layer, unroll, seat_ctl, n_cold, door_ctl, grid_ctl, blocks, threads, order);
}

void formhp_sim_door_wait_add_rows_x(FormhpDoorEndpoint dep, int32_t layer, int32_t expect_rows, float* total, void* out, const int32_t* cpu_slots,
                                     int32_t topk, int32_t n_rows, int32_t unroll, const long long* n_cold, formhp_u64* door_ctl, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] {
        formhp_door_wait_add_rows_kernel(dep, layer, expect_rows, (float4*) total, (uint2*) out, cpu_slots, topk, n_rows, unroll, n_cold, door_ctl);
    });
}

// formhp-d2d-1029 (Q1 SOLL 4): the relaxed-load log of formhp_host_sim.h -- reset, then read (count; the first `n` addresses into `out`)
void formhp_sim_relaxed_reset(void) { g_formhp_sim_relaxed_n.store(0); }
uint64_t formhp_sim_relaxed_log(uint64_t* out, int n)
{
    const uint64_t c = g_formhp_sim_relaxed_n.load();
    for (int i = 0; i < n && (uint64_t) i < c && i < FORMHP_SIM_RELAXED_LOG; ++i) out[i] = g_formhp_sim_relaxed_addr[i];
    return c;
}

// v100-1226: the stretch to watch (formhp_host_sim.h), its counts by block, and which seats formhp_xchg_far_seats names
void formhp_sim_watch(uint64_t lo, uint64_t hi)
{
    g_formhp_sim_watch_lo = lo;
    g_formhp_sim_watch_hi = hi;
    for (auto& n : g_formhp_sim_watch_n) n.store(0);
}
void formhp_sim_watched(uint64_t* out, int n)
{
    for (int i = 0; i < n && i < 128; ++i) out[i] = g_formhp_sim_watch_n[i].load();
}
void formhp_sim_far(uint32_t seats) { g_formhp_sim_far = seats; }

// formhp-d2d-1029 (FORMHP-PEER-ORDER): the probe's prep and verify kernels (the verify's lanes = blocks, one after another)
void formhp_sim_order_prep(FormhpOrderTx c, uint32_t r, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] { formhp_order_prep_kernel(c, r); });
}

void formhp_sim_order_verify(FormhpOrderRx c, uint32_t r, int32_t threads)
{
    // the lanes one after another, the lane passed explicitly: blockIdx / gridDim of this header are process-wide (inline variables are
    // GNU_UNIQUE across every loaded copy of the library), so a probe verify may run while another thread drives a grid put
    for (uint32_t lane = 0; lane < c.lanes; ++lane)
        formhp_sim_run_block((unsigned) threads, [&] { formhp_order_verify_kernel(c, r, (int32_t) lane); });
}

// host twins of the pattern (the Python side builds expected bytes from the same functions in tests)
uint32_t formhp_order_expect_host(uint32_t kind, uint32_t mode, uint32_t salt, uint32_t r, uint32_t j, uint32_t rows, uint32_t hidden, uint32_t topk,
                                  uint32_t n_experts)
{
    return formhp_order_expect(kind, mode, salt, r, j, rows, hidden, topk, n_experts);
}

// formhp-v100-1106: the N-partner kernels (FormhpXchgEndpointN) over the same harness, one entry per kernel, the instance picked by
// ep.n_peers (1..FORMHP_XCHG_MAX_PEERS here; the card build has 3..). Returns -1 for an n_peers without an instance, 0 after the run.
#define FORMHP_SIMN_DISPATCH(n, ...)                                         \
    switch ((int) (n)) {                                                     \
    case 1: { constexpr int NP = 1; __VA_ARGS__; } break;                    \
    case 2: { constexpr int NP = 2; __VA_ARGS__; } break;                    \
    case 3: { constexpr int NP = 3; __VA_ARGS__; } break;                    \
    case 4: { constexpr int NP = 4; __VA_ARGS__; } break;                    \
    case 5: { constexpr int NP = 5; __VA_ARGS__; } break;                    \
    case 6: { constexpr int NP = 6; __VA_ARGS__; } break;                    \
    default: return -1;                                                      \
    }
static_assert(FORMHP_XCHG_MAX_PEERS == 6, "FORMHP_SIMN_DISPATCH lists 1..6");

int formhp_simn_put(FormhpXchgEndpointN ep, const void* h, const int32_t* ids, const float* w, int32_t n_rows, int32_t layer, int32_t threads)
{
    FORMHP_SIMN_DISPATCH(ep.n_peers, formhp_sim_run_block((unsigned) threads, [&] { formhp_xchgn_put_kernel<NP>(ep, (const uint4*) h, ids, w, n_rows, layer); }));
    return 0;
}

int formhp_simn_wait_add(FormhpXchgEndpointN ep, float* total, int32_t n_rows, int32_t layer, int32_t unroll, int32_t threads)
{
    FORMHP_SIMN_DISPATCH(ep.n_peers, formhp_sim_run_block((unsigned) threads, [&] { formhp_xchgn_wait_add_kernel<NP>(ep, (float4*) total, n_rows, layer, unroll); }));
    return 0;
}

int formhp_simn_put_skip(FormhpXchgEndpointN ep, const void* h, const int32_t* ids, const float* w, int32_t n_rows, int32_t layer,
                         const uint8_t* tier_row, uint32_t n_experts, formhp_u64* seat_ctl, int32_t threads)
{
    FORMHP_SIMN_DISPATCH(ep.n_peers, formhp_sim_run_block((unsigned) threads, [&] {
        formhp_xchgn_put_skip_kernel<NP>(ep, (const uint4*) h, ids, w, n_rows, layer, tier_row, n_experts, seat_ctl);
    }));
    return 0;
}

int formhp_simn_wait_add_skip(FormhpXchgEndpointN ep, float* total, int32_t n_rows, int32_t layer, int32_t unroll, formhp_u64* seat_ctl,
                              int32_t threads)
{
    FORMHP_SIMN_DISPATCH(ep.n_peers, formhp_sim_run_block((unsigned) threads, [&] {
        formhp_xchgn_wait_add_skip_kernel<NP>(ep, (float4*) total, n_rows, layer, unroll, seat_ctl);
    }));
    return 0;
}

int formhp_simn_count_selftest(const int32_t* ids, uint32_t n_ids, const uint8_t* tier_row, uint32_t n_experts, uint32_t* out, int32_t threads,
                               int32_t n_peers)
{
    FORMHP_SIMN_DISPATCH(n_peers, formhp_sim_run_block((unsigned) threads, [&] { formhp_xchgn_count_selftest_kernel<NP>(ids, n_ids, tier_row, n_experts, out); }));
    return 0;
}

int formhp_simn_putdoor_skip(FormhpXchgEndpointN xep, FormhpDoorEndpoint dep, const void* h, const int32_t* ids, const float* w, int32_t n_rows,
                             int32_t layer, const uint8_t* tier_row, uint32_t n_experts, formhp_u64* seat_ctl, const int32_t* door_ids,
                             const float* door_w, formhp_u64* door_ctl, int32_t threads, int32_t order)
{
    for (unsigned k = 0; k < 2u; ++k) {
        blockIdx.x = order ? 1u - k : k;
        FORMHP_SIMN_DISPATCH(xep.n_peers, formhp_sim_run_block((unsigned) threads, [&] {
            formhp_putdoorn_skip_kernel<NP>(xep, dep, (const uint4*) h, ids, w, n_rows, layer, tier_row, n_experts, seat_ctl, door_ids, door_w,
                                            door_ctl);
        }));
    }
    blockIdx.x = 0;
    return 0;
}

int formhp_simn_putgrid(FormhpXchgEndpointN xep, FormhpDoorEndpoint dep, const void* h, const int32_t* ids, const float* w, int32_t n_rows,
                        int32_t layer, const uint8_t* tier_row, uint32_t n_experts, formhp_u64* seat_ctl, const int32_t* door_ids,
                        const float* door_w, formhp_u64* door_ctl, formhp_u64* grid_ctl, int32_t unroll, int32_t door_keep, int32_t blocks,
                        int32_t threads, int32_t order)
{
    FORMHP_SIMN_DISPATCH(xep.n_peers, formhp_sim_grid((unsigned) blocks, (unsigned) threads, order, [&] {
        formhp_putgridn_kernel<NP>(xep, dep, (const uint4*) h, ids, w, n_rows, layer, tier_row, n_experts, seat_ctl, door_ids, door_w, door_ctl,
                                   grid_ctl, unroll, door_keep);
    }));
    return 0;
}

int formhp_simn_tailx(FormhpXchgEndpointN xep, FormhpDoorEndpoint dep, float* total, void* out, const void* more, int32_t how, const int32_t* cpu_slots, int32_t topk,
                     int32_t n_rows, int32_t layer, int32_t unroll, formhp_u64* seat_ctl, const long long* n_cold, formhp_u64* door_ctl,
                     formhp_u64* grid_ctl, int32_t blocks, int32_t threads, int32_t order)
{
    FORMHP_SIMN_DISPATCH(xep.n_peers, formhp_sim_grid((unsigned) blocks, (unsigned) threads, order, [&] {
        if ((how & 1) != 0)
            formhp_tailqn_kernel<NP>(xep, dep, (float4*) total, (uint2*) out, cpu_slots, topk, n_rows, layer, unroll, seat_ctl, n_cold, door_ctl, grid_ctl + 8, (const uint4*) more, (uint32_t) how >> 8);
        else
            formhp_tailn_kernel<NP>(xep, dep, (float4*) total, (uint2*) out, cpu_slots, topk, n_rows, layer, unroll, seat_ctl, n_cold, door_ctl, grid_ctl + 8, (const uint4*) more);
    }));
    return 0;
}

int formhp_simn_tail(FormhpXchgEndpointN xep, FormhpDoorEndpoint dep, float* total, void* out, const int32_t* cpu_slots, int32_t topk, int32_t n_rows,
                     int32_t layer, int32_t unroll, formhp_u64* seat_ctl, const long long* n_cold, formhp_u64* door_ctl, formhp_u64* grid_ctl,
                     int32_t blocks, int32_t threads, int32_t order)
{
    return formhp_simn_tailx(xep, dep, total, out, nullptr, 0, cpu_slots, topk, n_rows, layer, unroll, seat_ctl, n_cold, door_ctl, grid_ctl, blocks, threads, order);
}

// formhp-v100-1106: the N-lane probe kernels, the END poke, the peek and the read-back timing over the host simulation
void formhp_simn_order_prep(FormhpOrderTxN c, uint32_t r, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] { formhp_order_prep_n_kernel(c, r); });
}

void formhp_simn_order_verify(FormhpOrderRxN c, uint32_t r, int32_t threads)
{
    for (uint32_t lane = 0; lane < c.lanes; ++lane)
        formhp_sim_run_block((unsigned) threads, [&] { formhp_order_verify_n_kernel(c, r, (int32_t) lane); });
}

void formhp_sim_poke(void* slot, uint32_t h0, uint32_t h1, uint32_t h2, uint32_t h3, void* flag, uint32_t value)
{
    formhp_sim_run_block(1u, [&] { formhp_xchg_poke_kernel((uint8_t*) slot, make_uint4(h0, h1, h2, h3), (uint32_t*) flag, value); });
}

void formhp_sim_peek_u64(const void* src, formhp_u64* dst, uint32_t n)
{
    formhp_sim_run_block(4u, [&] { formhp_xchg_peek_u64_kernel((const formhp_u64*) src, dst, n); });
}

void formhp_simn_readback_time(FormhpXchgEndpointN ep, uint32_t reads, formhp_u64* out_ns)
{
    formhp_sim_run_block((unsigned) FORMHP_XCHG_MAX_PEERS, [&] { formhp_xchgn_readback_time_kernel(ep, reads, out_ns); });
}

int formhp_sim_grid_abi(uint64_t* out, int n)
{
    const uint64_t v[7] = {FORMHP_GRID_CTL_WORDS, FORMHP_PUTGRID_THREADS, FORMHP_PUTGRID_UNROLL_MAX, FORMHP_PUTGRID_BLOCKS_MAX,
                           FORMHP_TAIL_THREADS, FORMHP_TAIL_UNROLL_MAX, FORMHP_TAIL_BLOCKS_MAX};
    if (n < 7) return -1;
    for (int i = 0; i < 7; ++i) out[i] = v[i];
    return 7;
}
}  // extern "C"
