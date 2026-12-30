// SPDX-License-Identifier: Apache-2.0
// Form B spin-door: C launchers around the one-block kernels of formhp_door_kernels.cuh (WP15 part A).
// Plain stream launches only: every function is legal inside cudaStreamBeginCapture / cudaGraph capture.
#include "formhp_door_kernels.cuh"

extern "C" {

// Defaults for a PCIe-resident mirror: one fully populated endpoint is filled by the caller, this only sets the policy fields.
void formhp_door_endpoint_defaults(FormhpDoorEndpoint* ep)
{
    for (int i = 0; i < FORMHP_ABORT_MAX_PARTICIPANTS; ++i) ep->mirrors[i] = nullptr;
    ep->door = nullptr;
    ep->d_state = nullptr;
    ep->geom = formhp_geom_default();
    ep->deadline_ns = FORMHP_DOOR_DEADLINE_DONE_NS;
    ep->layers_per_round = FORMHP_DOOR_LAYERS_PER_ROUND;
    ep->self = FORMHP_PARTICIPANT_HOST;
    ep->n_mirrors = 0;
    ep->probe_mask = FORMHP_DOOR_PROBE_MASK;
    ep->load_mode = FORMHP_LD_ACQUIRE;
    ep->claim_mode = FORMHP_CLAIM_ATOMIC;
    ep->how = 0;
    ep->trace = nullptr;
}

static cudaError_t check_ep(const FormhpDoorEndpoint& ep)
{
    if (ep.door == nullptr || ep.d_state == nullptr || ep.layers_per_round == 0) return cudaErrorInvalidValue;
    if (((uintptr_t) ep.door & (FORMHP_DOOR_LINE_BYTES - 1u)) != 0) return cudaErrorInvalidValue;
    if (ep.geom.hidden % 4u != 0 || ep.geom.max_rows == 0 || ep.geom.nslot == 0) return cudaErrorInvalidValue;
    if (ep.n_mirrors < 0 || ep.n_mirrors > FORMHP_ABORT_MAX_PARTICIPANTS) return cudaErrorInvalidValue;
    if ((ep.probe_mask & (ep.probe_mask + 1u)) != 0) return cudaErrorInvalidValue;  // 2^k - 1
    if (ep.load_mode > FORMHP_LD_MMIO || ep.claim_mode > FORMHP_CLAIM_LOADSTORE) return cudaErrorInvalidValue;
    return cudaSuccess;
}

cudaError_t formhp_door_launch_store(FormhpDoorEndpoint ep, const void* x, const int32_t* ids, const float* w, int32_t n_rows,
                                     int32_t layer, cudaStream_t stream)
{
    cudaError_t e = check_ep(ep);
    if (e != cudaSuccess) return e;
    if (n_rows < 0 || (uint32_t) n_rows > ep.geom.max_rows || ((uintptr_t) x & 15u) != 0) return cudaErrorInvalidValue;
    formhp_door_store_kernel<<<1, FORMHP_DOOR_STORE_THREADS, 0, stream>>>(ep, (const uint4*) x, ids, w, n_rows, layer);
    return cudaGetLastError();
}

cudaError_t formhp_door_launch_respond(FormhpDoorEndpoint ep, const float* rows, int32_t n_rows, int32_t layer, cudaStream_t stream)
{
    cudaError_t e = check_ep(ep);
    if (e != cudaSuccess) return e;
    if (n_rows < 0 || (uint32_t) n_rows > ep.geom.max_rows || ((uintptr_t) rows & 15u) != 0) return cudaErrorInvalidValue;
    formhp_door_respond_kernel<<<1, FORMHP_DOOR_STORE_THREADS, 0, stream>>>(ep, (const float4*) rows, n_rows, layer);
    return cudaGetLastError();
}

cudaError_t formhp_door_launch_wait(FormhpDoorEndpoint ep, int32_t role, int32_t layer, int32_t expect_rows, cudaStream_t stream)
{
    cudaError_t e = check_ep(ep);
    if (e != cudaSuccess) return e;
    formhp_door_wait_kernel<<<1, 1, 0, stream>>>(ep, role, layer, expect_rows);
    return cudaGetLastError();
}

static cudaError_t check_copy(const FormhpDoorEndpoint& ep, const void* dst, int32_t n_rows, int32_t threads, int32_t unroll)
{
    cudaError_t e = check_ep(ep);
    if (e != cudaSuccess) return e;
    if (n_rows < 0 || (uint32_t) n_rows > ep.geom.max_rows || ((uintptr_t) dst & 15u) != 0) return cudaErrorInvalidValue;
    if (threads < 32 || threads > FORMHP_DOOR_COPY_THREADS_MAX || (threads & 31) != 0) return cudaErrorInvalidValue;
    if (unroll < 1 || unroll > FORMHP_DOOR_COPY_UNROLL_MAX) return cudaErrorInvalidValue;
    return cudaSuccess;
}

// Separate copy kernel with `unroll` reads in flight per thread (the default policy: FORMHP_DOOR_COPY_THREADS x FORMHP_DOOR_COPY_UNROLL).
cudaError_t formhp_door_launch_copy_resp_ex(FormhpDoorEndpoint ep, int32_t layer, float* dst, int32_t n_rows, int32_t threads, int32_t unroll,
                                            cudaStream_t stream)
{
    cudaError_t e = check_copy(ep, dst, n_rows, threads, unroll);
    if (e != cudaSuccess) return e;
    formhp_door_copy_resp_kernel<<<1, threads, 0, stream>>>(ep, layer, (float4*) dst, n_rows, unroll);
    return cudaGetLastError();
}

// Same signature as WP15 part A; now the MLP copy with the protocol defaults.
cudaError_t formhp_door_launch_copy_resp(FormhpDoorEndpoint ep, int32_t layer, float* dst, int32_t n_rows, cudaStream_t stream)
{
    return formhp_door_launch_copy_resp_ex(ep, layer, dst, n_rows, FORMHP_DOOR_COPY_THREADS, FORMHP_DOOR_COPY_UNROLL, stream);
}

// Legacy serial copy (A/B baseline only).
cudaError_t formhp_door_launch_copy_resp_serial(FormhpDoorEndpoint ep, int32_t layer, float* dst, int32_t n_rows, cudaStream_t stream)
{
    cudaError_t e = check_ep(ep);
    if (e != cudaSuccess) return e;
    if (n_rows < 0 || (uint32_t) n_rows > ep.geom.max_rows || ((uintptr_t) dst & 15u) != 0) return cudaErrorInvalidValue;
    formhp_door_copy_resp_serial_kernel<<<1, FORMHP_DOOR_STORE_THREADS, 0, stream>>>(ep, layer, (float4*) dst, n_rows);
    return cudaGetLastError();
}

// Producer wait + response copy in ONE one-block kernel (replaces formhp_door_launch_wait + formhp_door_launch_copy_resp on P).
cudaError_t formhp_door_launch_wait_copy(FormhpDoorEndpoint ep, int32_t layer, int32_t expect_rows, float* dst, int32_t n_rows, int32_t threads,
                                         int32_t unroll, cudaStream_t stream)
{
    cudaError_t e = check_copy(ep, dst, n_rows, threads, unroll);
    if (e != cudaSuccess) return e;
    formhp_door_wait_copy_kernel<<<1, threads, 0, stream>>>(ep, layer, expect_rows, (float4*) dst, n_rows, unroll);
    return cudaGetLastError();
}

// formhp-peerpipe-1026 (D2a): the store with the deferred-DONE credit step, and the wait+copy that defers the wait of a layer without
// CPU-tier entries (formhp_door_kernels.cuh). door_ctl: VRAM u64[FORMHP_DOOR_CTL_WORDS], 8 B aligned; n_cold: this layer's int64 count.
cudaError_t formhp_door_launch_store_credit(FormhpDoorEndpoint ep, const void* x, const int32_t* ids, const float* w, int32_t n_rows,
                                            int32_t layer, unsigned long long* door_ctl, cudaStream_t stream)
{
    cudaError_t e = check_ep(ep);
    if (e != cudaSuccess) return e;
    if (n_rows < 0 || (uint32_t) n_rows > ep.geom.max_rows || ((uintptr_t) x & 15u) != 0) return cudaErrorInvalidValue;
    if (door_ctl == nullptr || ((uintptr_t) door_ctl & 7u) != 0) return cudaErrorInvalidValue;
    formhp_door_store_credit_kernel<<<1, FORMHP_DOOR_STORE_THREADS, 0, stream>>>(ep, (const uint4*) x, ids, w, n_rows, layer, door_ctl);
    return cudaGetLastError();
}

cudaError_t formhp_door_launch_wait_copy_skip(FormhpDoorEndpoint ep, int32_t layer, int32_t expect_rows, float* dst, int32_t n_rows, int32_t threads,
                                              int32_t unroll, const long long* n_cold, unsigned long long* door_ctl, cudaStream_t stream)
{
    cudaError_t e = check_copy(ep, dst, n_rows, threads, unroll);
    if (e != cudaSuccess) return e;
    if (n_cold == nullptr || ((uintptr_t) n_cold & 7u) != 0 || door_ctl == nullptr || ((uintptr_t) door_ctl & 7u) != 0) return cudaErrorInvalidValue;
    formhp_door_wait_copy_skip_kernel<<<1, threads, 0, stream>>>(ep, layer, expect_rows, (float4*) dst, n_rows, unroll, n_cold, door_ctl);
    return cudaGetLastError();
}

int formhp_door_ctl_words(void) { return FORMHP_DOOR_CTL_WORDS; }

// formhp-fenster-1027 (DOOR-ROWS): wait (with the empty-layer defer) + read only the rows with a CPU-tier lookup + add into total +
// (out != null) the bf16 output row. total: f32 [n_rows, hidden] 16 B aligned; out: bf16 [n_rows, hidden] 8 B aligned or null;
// cpu_slots: int32 [n_rows, topk] (the door request's ids). n_rows <= min(geom.max_rows, FORMHP_DOOR_ROWS_MAX).
cudaError_t formhp_door_launch_wait_add_rows(FormhpDoorEndpoint ep, int32_t layer, int32_t expect_rows, float* total, void* out,
                                             const int32_t* cpu_slots, int32_t topk, int32_t n_rows, int32_t threads, int32_t unroll,
                                             const long long* n_cold, unsigned long long* door_ctl, cudaStream_t stream)
{
    cudaError_t e = check_copy(ep, total, n_rows, threads, unroll);
    if (e != cudaSuccess) return e;
    if (n_rows > FORMHP_DOOR_ROWS_MAX || cpu_slots == nullptr || topk <= 0 || (uint32_t) topk != ep.geom.topk) return cudaErrorInvalidValue;
    if (out != nullptr && ((uintptr_t) out & 7u) != 0) return cudaErrorInvalidValue;
    if (n_cold == nullptr || ((uintptr_t) n_cold & 7u) != 0 || door_ctl == nullptr || ((uintptr_t) door_ctl & 7u) != 0) return cudaErrorInvalidValue;
    formhp_door_wait_add_rows_kernel<<<1, threads, 0, stream>>>(ep, layer, expect_rows, (float4*) total, (uint2*) out, cpu_slots, topk, n_rows,
                                                                unroll, n_cold, door_ctl);
    return cudaGetLastError();
}

// Boot self-test launch of the add body (formhp_graph_ops.door_rows_selftest): src a device buffer standing in for the response.
cudaError_t formhp_door_launch_add_rows_selftest(const void* src, float* total, void* out, const int32_t* cpu_slots, int32_t topk, int32_t n_rows,
                                                 uint32_t hidden, int32_t threads, int32_t unroll, cudaStream_t stream)
{
    if (src == nullptr || total == nullptr || cpu_slots == nullptr || topk <= 0 || n_rows < 0 || n_rows > FORMHP_DOOR_ROWS_MAX) return cudaErrorInvalidValue;
    if (hidden % 4u != 0 || ((uintptr_t) src & 15u) != 0 || ((uintptr_t) total & 15u) != 0 || (out != nullptr && ((uintptr_t) out & 7u) != 0))
        return cudaErrorInvalidValue;
    if (threads < 32 || threads > FORMHP_DOOR_COPY_THREADS_MAX || (threads & 31) != 0 || unroll < 1 || unroll > FORMHP_DOOR_COPY_UNROLL_MAX)
        return cudaErrorInvalidValue;
    formhp_door_add_rows_selftest_kernel<<<1, threads, 0, stream>>>((const uint4*) src, (float4*) total, (uint2*) out, cpu_slots, topk, n_rows,
                                                                    hidden, unroll);
    return cudaGetLastError();
}

int formhp_door_rows_max(void) { return FORMHP_DOOR_ROWS_MAX; }

cudaError_t formhp_door_launch_round_advance(unsigned long long* d_state, cudaStream_t stream)
{
    if (d_state == nullptr) return cudaErrorInvalidValue;
    formhp_round_advance_kernel<<<1, 1, 0, stream>>>(d_state);
    return cudaGetLastError();
}

}  // extern "C"
