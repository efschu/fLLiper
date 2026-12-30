// SPDX-License-Identifier: Apache-2.0
// Test-time library (formhp-cpucold2-1026): the UNMODIFIED door wait kernel of formhp_door_kernels.cuh compiled for the host over the
// simulated primitives of formhp_host_sim.h (+ the FORMHP_HOST_SIM branch of formhp_door_device.cuh), launched as one block of one
// std::thread. ctypes passes the same by-value FormhpDoorEndpoint the CUDA build takes (formhp_graph_ops.DoorEndpointC). Not part of
// any production build.
#define FORMHP_HOST_SIM 1
#include "formhp_host_sim.h"
#include "formhp_door_device.cuh"
#include "formhp_door_kernels.cuh"

extern "C" {

int formhp_door_sim_abi(void) { return (int) sizeof(FormhpDoorEndpoint); }

void formhp_sim_door_wait(FormhpDoorEndpoint ep, int32_t role, int32_t layer, int32_t expect_rows)
{
    formhp_sim_run_block(1u, [&] { formhp_door_wait_kernel(ep, role, layer, expect_rows); });
}

// formhp-peerpipe-1026 (D2a): the store (with and without the deferred-DONE credit) and the skipping wait+copy, one block of `threads`
void formhp_sim_door_store(FormhpDoorEndpoint ep, const void* x, const int32_t* ids, const float* w, int32_t n_rows, int32_t layer, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] { formhp_door_store_kernel(ep, (const uint4*) x, ids, w, n_rows, layer); });
}

void formhp_sim_door_store_credit(FormhpDoorEndpoint ep, const void* x, const int32_t* ids, const float* w, int32_t n_rows, int32_t layer,
                                  formhp_u64* door_ctl, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] { formhp_door_store_credit_kernel(ep, (const uint4*) x, ids, w, n_rows, layer, door_ctl); });
}

void formhp_sim_door_wait_copy_skip(FormhpDoorEndpoint ep, int32_t layer, int32_t expect_rows, float* dst, int32_t n_rows, int32_t unroll,
                                    const long long* n_cold, formhp_u64* door_ctl, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads,
                         [&] { formhp_door_wait_copy_skip_kernel(ep, layer, expect_rows, (float4*) dst, n_rows, unroll, n_cold, door_ctl); });
}

// formhp-fenster-1027 (DOOR-ROWS): the fused wait + row-masked add + bf16 cast, and its self-test body
void formhp_sim_door_wait_add_rows(FormhpDoorEndpoint ep, int32_t layer, int32_t expect_rows, float* total, void* out, const int32_t* cpu_slots,
                                   int32_t topk, int32_t n_rows, int32_t unroll, const long long* n_cold, unsigned long long* door_ctl, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] {
        formhp_door_wait_add_rows_kernel(ep, layer, expect_rows, (float4*) total, (uint2*) out, cpu_slots, topk, n_rows, unroll, n_cold, door_ctl);
    });
}

void formhp_sim_door_add_rows_selftest(const void* src, float* total, void* out, const int32_t* cpu_slots, int32_t topk, int32_t n_rows,
                                       uint32_t hidden, int32_t unroll, int32_t threads)
{
    formhp_sim_run_block((unsigned) threads, [&] {
        formhp_door_add_rows_selftest_kernel((const uint4*) src, (float4*) total, (uint2*) out, cpu_slots, topk, n_rows, hidden, unroll);
    });
}

}  // extern "C"
