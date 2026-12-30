// SPDX-License-Identifier: MIT AND Apache-2.0
//
// formhp_kvstream.cu - the C API of the KV streaming kernels (formhp-kvstream-1102): launches of formhp_kvstream_kernels.cuh with raw device
// pointers and a CUDA stream (the Python side passes torch's current stream: every launch is capturable). Loaded with ctypes
// (layers/moe/formhp_kvstream.py::lib). Device source adopted from Basalt (MIT), see the kernels header.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "formhp_kvstream_kernels.cuh"
#include "formhp_kvstream_many.cuh"

using namespace formhp_kvs;

extern "C" {

// ABI words the Python mirror checks: sizeof(Map), sizeof(Runs), RT, kCtlInts
int formhp_kvs_abi(uint64_t* out, int n) {
    if (n < 4) return -1;
    out[0] = sizeof(Map);
    out[1] = sizeof(Runs);
    out[2] = RT;
    out[3] = kCtlInts;
    return 0;
}

int formhp_kvs_request_drop(const Map* m, void* stream) {
    request_drop_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(*m);
    return (int) cudaGetLastError();
}

int formhp_kvs_reset(const Map* m, void* stream) {
    reset_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(*m);
    return (int) cudaGetLastError();
}

// formhp-seats-1109 (2b): the live ring size as a device word (see set_live_kernel); 1 = refused (fewer slots than the resolve block)
int formhp_kvs_set_live(const Map* m, int n_live, void* stream) {
    if (n_live != 0 && n_live < RT) return 1;
    set_live_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(*m, n_live);
    return (int) cudaGetLastError();
}

// 0 = launched; 1 = refused (fewer slots than the resolve block: the clock sweep would see a slot twice); else a CUDA error
int formhp_kvs_resolve(const Map* m, const int32_t* rows, int32_t* rows_out, int n_q, int cap, const Runs* r, void* stream) {
    if (n_q <= 0) return 0;
    if (m->n_slots < RT) return 1;
    resolve_kernel<<<1, RT, 0, (cudaStream_t) stream>>>(*m, *r, rows, rows_out, n_q, cap);
    int e = (int) cudaGetLastError();
    if (e != 0) return e;
    copy_kernel<<<96, 128, 0, (cudaStream_t) stream>>>(*m, *r);
    return (int) cudaGetLastError();
}

// v100-1224: the sizes the Python mirror checks: sizeof(Pick), sizeof(Own), sizeof(Cells)
int formhp_kvs_many_abi(uint64_t* out, int n) {
    if (n < 3) return -1;
    out[0] = sizeof(Pick);
    out[1] = sizeof(Own);
    out[2] = sizeof(Cells);
    return 0;
}

// v100-1224: the resolve on many blocks (formhp_kvstream_many.cuh); a thread a lane up to kMostBlocks blocks. rows_out (may be null): the lanes' rows in the arena. Return as formhp_kvs_resolve.
int formhp_kvs_resolve_many(const Map* m, const Runs* r, const Pick* p, const Own* own, int32_t* rows_out, void* stream) {
    if (p->n_q <= 0) return 0;
    if (m->n_slots < RT) return 1;
    const long long total = (long long) p->n_q * p->cap;
    long long blocks = (total + RT - 1) / RT;
    if (blocks > kMostBlocks) blocks = kMostBlocks;
    resolve_many_kernel<<<(int) blocks, RT, 0, (cudaStream_t) stream>>>(*m, *r, *p, *own);
    int e = (int) cudaGetLastError();
    if (e != 0) return e;
    if (rows_out != nullptr) {
        long long b = (total + 255) / 256;
        translate_kernel<<<(int) (b < 512 ? b : 512), 256, 0, (cudaStream_t) stream>>>(*m, p->lanes, rows_out, total);
        e = (int) cudaGetLastError();
        if (e != 0) return e;
    }
    copy_kernel<<<96, 128, 0, (cudaStream_t) stream>>>(*m, *r);
    return (int) cudaGetLastError();
}

int formhp_kvs_store(const Map* m, const Cells* c, void* stream) {
    if (c->n <= 0) return 0;
    store_kernel<<<c->n < 4096 ? c->n : 4096, kStoreThreads, 0, (cudaStream_t) stream>>>(*m, *c);
    return (int) cudaGetLastError();
}

int formhp_kvs_append(const Map* m, const int32_t* loc, const uint8_t* k_src, const uint8_t* v_src, int n, int row_bytes, uint8_t* host_k,
                      uint8_t* host_v, void* stream) {
    if (n <= 0) return 0;
    append_kernel<<<n < 4096 ? n : 4096, 128, 0, (cudaStream_t) stream>>>(*m, loc, k_src, v_src, n, row_bytes, host_k, host_v);
    return (int) cudaGetLastError();
}

int formhp_kvs_invalidate(const Map* m, const int32_t* rows, int n, void* stream) {
    if (n <= 0) return 0;
    invalidate_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(*m, rows, n);
    return (int) cudaGetLastError();
}

int formhp_kvs_gather(const uint8_t* src, const int32_t* idx, uint8_t* dst, int n, int row_bytes, void* stream) {
    if (n <= 0) return 0;
    gather_kernel<<<n < 4096 ? n : 4096, 128, 0, (cudaStream_t) stream>>>(src, idx, dst, n, row_bytes);
    return (int) cudaGetLastError();
}

// blocks: how many of the card's; a block takes as many rows at a time as its threads have words for
int formhp_kvs_gather_beside(const uint8_t* src, const int32_t* idx, uint8_t* dst, int n, int row_bytes, int blocks, void* stream) {
    if (n <= 0) return 0;
    const int span = row_bytes <= 512 * 16 ? 512 * 16 / row_bytes : 1;
    gather_beside_kernel<<<blocks < 1 ? 1 : blocks, 512, 0, (cudaStream_t) stream>>>(src, idx, dst, n, row_bytes, span);
    return (int) cudaGetLastError();
}

// Synchronous read of the counters: out = {misses, lookups, calls, overflow, max_need, bad_ids, ring_drops, refreshed, invalidated, max_set,
//                                          misses_new, misses_evicted, resolve_cycles, copy_cycles, working_set_sum}   (formhp-d2b1-1104: +5)
int formhp_kvs_counters(const Map* m, uint64_t* out) {
    int32_t c[kCtlInts] = {};
    if (cudaMemcpy(c, m->ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    const unsigned long long* h = reinterpret_cast<const unsigned long long*>(c + 24);
    out[0] = u[0];
    out[1] = u[1];
    out[2] = u[2];
    out[3] = (uint64_t) c[3];
    out[4] = (uint64_t) c[12];
    out[5] = (uint64_t) c[13];
    out[6] = (uint64_t) c[20];  // whole-map drops (ring full)
    out[7] = (uint64_t) c[21];  // refreshed rows
    out[8] = (uint64_t) c[22];  // invalidated rows
    out[9] = (uint64_t) c[23];  // formhp-ringset-1102: max working set of one call (hits + misses)
    out[10] = h[0];             // misses_new (H5a)
    out[11] = h[1];             // misses_evicted (H5a)
    out[12] = h[2];             // resolve_ns (%globaltimer window of the resolve block)
    out[13] = h[3];             // copy_ns (block-0 window of the copy launch)
    out[14] = h[4];             // working-set sum over calls (/ calls = average ring need per request)
    out[15] = (uint64_t) c[35];  // append_oob (formhp-kvs-oob-1111: rows past the pool limit, counted in append_kernel)
    out[16] = (uint64_t) c[36];  // oob_t: token position of the FIRST case
    out[17] = (uint64_t) c[37];  // oob_row: the row of the FIRST case
    out[18] = (uint64_t) c[38];  // oob_first: >=1 when [16..17] hold the first case
    return 0;
}

// A device-mapped pointer for pinned host memory allocated with cudaHostAlloc (0 on failure)
uint64_t formhp_kvs_host_alloc(uint64_t bytes, uint64_t* dev_ptr) {
    void* h = nullptr;
    void* d = nullptr;
    if (cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return 0;
    if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
        cudaFreeHost(h);
        return 0;
    }
    *dev_ptr = (uint64_t) d;
    return (uint64_t) h;
}

int formhp_kvs_host_free(uint64_t host_ptr) { return (int) cudaFreeHost((void*) host_ptr); }

}  // extern "C"
