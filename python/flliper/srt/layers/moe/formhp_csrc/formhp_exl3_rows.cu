// SPDX-License-Identifier: MIT
//
// formhp_exl3_rows.cu -- the launch of formhp_exl3_rows.cuh (its header names the source: ExLlamaV3, MIT). C ABI, loaded by models/deepseek_v41_exl3_rows.py.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <utility>

namespace formhp_exl3_rows {
__device__ __forceinline__ float half_value(uint16_t b) { return __half2float(__ushort_as_half(b)); }
__device__ __forceinline__ uint16_t half_bits(float v) { return __half_as_ushort(__float2half_rn(v)); }
// the four bytes of ``v`` and ``start``
__device__ __forceinline__ uint32_t byte_sum(uint32_t v, uint32_t start) {
    uint32_t d;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(v), "r"(0x01010101u), "r"(start));
    return d;
}
__device__ __forceinline__ void copy_ahead(void* to, const void* from) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(to));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(from));
}
__device__ __forceinline__ void copies_end() { asm volatile("cp.async.commit_group;" ::); }
template <int left>
__device__ __forceinline__ void copies_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(left)); }
extern __shared__ uint32_t g_smem[];
}  // namespace formhp_exl3_rows
#define FRX_SHF(dst, lo, hi, by) asm("shf.r.wrap.b32 %0, %1, %2, " #by ";" : "=r"(dst) : "r"(lo), "r"(hi))
#define FRX_BFE16(dst, src, by) asm("bfe.u32 %0, %1, " #by ", 16;" : "=r"(dst) : "r"(src))
#define FRX_SMEM g_smem

#include "formhp_exl3_rows.cuh"

using namespace formhp_exl3_rows;

template <int bits, bool fp32>
static void* kernel_of(int M) { return M == 6 ? (void*) rows<bits, 6, fp32> : M == 8 ? (void*) rows<bits, 8, fp32> : M == 12 ? (void*) rows<bits, 12, fp32> : nullptr; }

static std::mutex g_lock;
static std::map<std::pair<void*, size_t>, int> g_seats;

extern "C" int formhp_exl3_rows_abi() { return (int) sizeof(Rows); }

// 0, or a cudaError_t; -1 = arguments the kernel does not take, -2 = no number of slices fits. Nothing is launched then. ``a->split`` = the slices that were taken.
extern "C" int formhp_exl3_rows_launch(Rows* a, void* stream) {
    if (refuses(a)) return -1;
    void* f = a->bits == 5 ? (a->fp32 ? kernel_of<5, true>(a->M) : kernel_of<5, false>(a->M)) : (a->fp32 ? kernel_of<6, true>(a->M) : kernel_of<6, false>(a->M));
    if (!f) return -1;
    int device = 0, sms = 0;
    cudaError_t e = cudaGetDevice(&device);
    if (e == cudaSuccess) e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (e != cudaSuccess) return (int) e;
    const auto seats = [&](int most) {
        const size_t bytes = shared_bytes(most, a->bits, a->M);
        std::lock_guard<std::mutex> lk(g_lock);
        int& s = g_seats[{f, bytes}];
        if (!s) {
            cudaFuncSetAttribute(f, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&s, f, kThreads, bytes) != cudaSuccess || s < 1) s = 1;
        }
        return s;
    };
    int least, most;
    bounds(a, least, most);
    if (a->split == 0) a->split = choose(a, sms, seats);
    if (a->split < least || a->split > most || a->split < 1) return -2;
    const int parts = up(a->k / 128, a->split);
    seats(parts);
    Rows by = *a;
    void* args[] = {&by};
    e = cudaLaunchKernel(f, dim3((unsigned) (a->mats * (a->widest / 128) * a->split)), dim3(kThreads), args, shared_bytes(parts, a->bits, a->M), reinterpret_cast<cudaStream_t>(stream));
    return (int) (e != cudaSuccess ? e : cudaGetLastError());
}
