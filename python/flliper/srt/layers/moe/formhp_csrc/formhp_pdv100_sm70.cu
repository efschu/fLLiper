// SPDX-License-Identifier: MIT
// formhp_pdv100_sm70.cu -- pd-v100 (21.12.2026): the Tesla V100 (sm_70) kernels of the V100 prefill group (formhp_pdv100_kern loads it over ctypes,
// built by formhp_v100_launch._build_so: nvcc sm_70, the V100 build cache). C ABI only, no torch headers.
//
//  * pdv100_gdp_scan       the Gated DeltaProduct prefill scan, fp32 -- PORT of Basalt v0.10.0 (MIT) src/models/mistral5/kernels/ops.cu
//                          scan_rows<N> / gdp_scan_kernel without bk::pdl_wait (no programmatic dependent launch on sm_70), the inputs as plain
//                          tensors, the state in the runtime pool's layout [H, V, K]. Rule per token: S <- decay S; for j < N:
//                          S <- S + beta_j (v_j - S k_j) k_j^T; o = S q K^-1/2 (q, k l2-normalised by the caller). Device 21.12.:
//                          rel 1.3e-7 against float64, 1.03 us a token and layer at 32k (flash_qla sm70 with V padded: 3.9 us).
//  * pdv100_mxfp4_unpack   MXFP4 (the checkpoint's form: two e2m1 codes a byte, low nibble first; an e8m0 scale per 32) -> fp16, one output
//                          per code, code x 2^(e - 127) in fp32 rounded once (exact for the checkpoint's scale range 2^-23 .. 2^13 of
//                          e2m1 values): the W4A16 experts' weights for a cuBLAS fp16 GEMM.
//  * pdv100_gather_rows    rows[i] of a (host, UVA) source -> row i of a device buffer, 16-B words, one warp a row: variant S's K/V picks.
//  * pdv100_index_epilogue the DSA indexer's scores from the GEMM of a query slice with the request's keys (cuBLAS, fp16 out [Tq * H, L]):
//                          score[t, n] = kscale[n] * sum_h w[t, h] relu(qk[t * H + h, n]) for n <= pos[t], -inf behind (the model's rule;
//                          relu(s x) = s relu(x) for the positive power-of-two key scale) -> fp32 [Tq, L].
//  * pdv100_sparse_attn    the sparse MQA attention of query rows over their picked K / V rows (int8 rows of formhp_kvint8: 64 codes a group
//                          + an fp16 scale a group, the row padded), WMMA 16x16x16 fp16 with fp32 accumulation, one block of 8 warps a query
//                          row, the 16 heads as the M of the products, keys in tiles of 32, online softmax in fp32, the output in registers
//                          -> fp16 [T, heads, 256] (v2 21.12.; v1 14.2 us a row at 2048 picks).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>
#include <math.h>

namespace pdv100 {

constexpr int kK = 128;      // the DeltaProduct's key width (Basalt kGdpK)
constexpr int kV = 64;       // its value width (Basalt kGdpV)
constexpr int kWarps = 8;    // warps a block (Basalt kScanWarps)

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

template <int N>
struct Row {
    float k[N][4], q[4], v[N], beta[N], decay;
};

template <int N>
__device__ __forceinline__ void row_load(Row<N>& x, const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                         const float* __restrict__ decay, const float* __restrict__ beta, int64_t t, int H, int h, int vv,
                                         int lane) {
    const float* qr = q + (t * H + h) * kK;
#pragma unroll
    for (int i = 0; i < 4; ++i) x.q[i] = qr[lane + 32 * i];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float* kr = k + ((t * H + h) * N + j) * kK;
#pragma unroll
        for (int i = 0; i < 4; ++i) x.k[j][i] = kr[lane + 32 * i];
        x.v[j] = v[((t * H + h) * N + j) * kV + vv];
        x.beta[j] = beta[(t * H + h) * N + j];
    }
    x.decay = decay[t * H + h];
}

template <int N>
__global__ void __launch_bounds__(kWarps * 32) gdp_scan_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                                               const float* __restrict__ v, const float* __restrict__ decay,
                                                               const float* __restrict__ beta, float* __restrict__ state,
                                                               float* __restrict__ out, int T, int H, float qscale) {
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * kWarps + (threadIdx.x >> 5);   // head * kV + value row
    if (gw >= H * kV) return;
    const int h = gw / kV, vv = gw % kV;
    float* srow = state + ((int64_t) h * kV + vv) * kK;
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = srow[lane + 32 * i];
    if (T <= 0) return;
    Row<N> cur, nxt;
    row_load<N>(cur, q, k, v, decay, beta, 0, H, h, vv, lane);
    for (int t = 0; t < T; ++t) {
        if (t + 1 < T) row_load<N>(nxt, q, k, v, decay, beta, t + 1, H, h, vv, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] *= cur.decay;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sk += s[i] * cur.k[j][i];
            sk = warp_sum(sk);
            const float d = cur.beta[j] * (cur.v[j] - sk);
#pragma unroll
            for (int i = 0; i < 4; ++i) s[i] += d * cur.k[j][i];
        }
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) o += s[i] * cur.q[i];
        o = warp_sum(o);
        if (lane == 0) out[((int64_t) t * H + h) * kV + vv] = o * qscale;
        cur = nxt;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) srow[lane + 32 * i] = s[i];
}

}  // namespace pdv100

// C ABI (ctypes; the build + ctypes pattern of layers/moe/formhp_zc.py -- no torch headers, so the .so is independent of the torch build):
// q [T, H, 128], k [T, H, N, 128], v [T, H, N, 64], decay [T, H] (= exp(g)), beta [T, H, N], state [H, 64, 128] (in / out), out [T, H, 64];
// all float32, contiguous device pointers of ONE device; N in {1, 2, 3}; ``stream`` = the caller's cudaStream_t (0 = legacy default).
// Returns 0 or a cudaError_t (launch error), -1 for bad arguments.
extern "C" int pdv100_gdp_scan(const float* q, const float* k, const float* v, const float* decay, const float* beta, float* state,
                               float* out, int T, int H, int N, void* stream) {
    if (T < 0 || H <= 0 || N < 1 || N > 3 || !q || !k || !v || !decay || !beta || !state || !out) return -1;
    const dim3 grid((H * pdv100::kV + pdv100::kWarps - 1) / pdv100::kWarps);
    const dim3 block(pdv100::kWarps * 32);
    const float qscale = 1.0f / sqrtf((float) pdv100::kK);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    switch (N) {
        case 1: pdv100::gdp_scan_kernel<1><<<grid, block, 0, st>>>(q, k, v, decay, beta, state, out, T, H, qscale); break;
        case 2: pdv100::gdp_scan_kernel<2><<<grid, block, 0, st>>>(q, k, v, decay, beta, state, out, T, H, qscale); break;
        default: pdv100::gdp_scan_kernel<3><<<grid, block, 0, st>>>(q, k, v, decay, beta, state, out, T, H, qscale); break;
    }
    return (int) cudaGetLastError();
}

// the geometry this build was made for (the caller checks it against the model's)
extern "C" int pdv100_gdp_scan_geometry(int* key_dim, int* value_dim, int* warps) {
    *key_dim = pdv100::kK;
    *value_dim = pdv100::kV;
    *warps = pdv100::kWarps;
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// pd-v100 variant S: the V100 reads the picked K/V rows of a prefill chunk straight from the ONE pinned host copy (UVA: a
// cudaHostAlloc / cudaHostRegister pointer is device-accessible) -- the measurement kernel of the bank: rows[i] of ``src`` (row_bytes each,
// a multiple of 16) -> row i of ``dst`` (device), 16-B loads, one warp a row. The serving path will be formhp_kvstream's gather (Basalt
// kv_stream.cu) built for sm_70; this kernel only measures what the link gives for scattered 272-B rows.
namespace pdv100 {
__global__ void gather_rows_kernel(const uint4* __restrict__ src, const int64_t* __restrict__ rows, uint4* __restrict__ dst, int n,
                                   int vec_per_row) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= n) return;
    const int64_t r = rows[warp];
    for (int i = lane; i < vec_per_row; i += 32) dst[(int64_t) warp * vec_per_row + i] = src[r * vec_per_row + i];
}
}  // namespace pdv100

extern "C" int pdv100_gather_rows(const void* src, const int64_t* rows, void* dst, int n, int row_bytes, void* stream) {
    if (n < 0 || row_bytes <= 0 || (row_bytes % 16) != 0 || !src || !rows || !dst) return -1;
    if (n == 0) return 0;
    const int threads = 256, rows_per_block = threads / 32;
    pdv100::gather_rows_kernel<<<(n + rows_per_block - 1) / rows_per_block, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint4*>(src), rows, reinterpret_cast<uint4*>(dst), n, row_bytes / 16);
    return (int) cudaGetLastError();
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// MXFP4 -> fp16
namespace pdv100 {
__constant__ float kE2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// packed [rows, k / 2] u8, scale [rows, k / 32] e8m0 -> out [rows, k] fp16; one thread a packed byte (two outputs)
__global__ void mxfp4_unpack_kernel(const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scale, __half2* __restrict__ out,
                                    int64_t rows, int k) {
    const int64_t half_k = k >> 1;
    const int64_t n = rows * half_k;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = i / half_k;
        const int64_t c = i - r * half_k;                 // byte column: values 2c, 2c + 1
        const uint8_t b = packed[i];
        const int e = (int) scale[r * (k >> 5) + (c >> 4)];
        const float s = ldexpf(1.0f, e - 127);            // 2^(e - 127), exact in fp32 for every e8m0 code but 255 (NaN, never in a checkpoint)
        out[i] = __floats2half2_rn(kE2M1[b & 15] * s, kE2M1[b >> 4] * s);
    }
}
}  // namespace pdv100

// rows = (experts x output rows of one stage), k = the stage's input width (a multiple of 32). Returns 0 or a cudaError_t, -1 bad arguments.
extern "C" int pdv100_mxfp4_unpack(const void* packed, const void* scale, void* out, long long rows, int k, void* stream) {
    if (rows < 0 || k <= 0 || (k % 32) != 0 || !packed || !scale || !out) return -1;
    if (rows == 0) return 0;
    const int64_t n = (int64_t) rows * (k / 2);
    const int threads = 256;
    const int64_t want = (n + threads - 1) / threads;
    const int blocks = (int) (want < 65535 * 8 ? want : 65535 * 8);
    pdv100::mxfp4_unpack_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint8_t*>(packed), reinterpret_cast<const uint8_t*>(scale), reinterpret_cast<__half2*>(out), (int64_t) rows, k);
    return (int) cudaGetLastError();
}

extern "C" int pdv100_abi() { return 1; }


// ---------------------------------------------------------------------------------------------------------------------------------------
// the DSA indexer's epilogue
namespace pdv100 {
__global__ void index_epilogue_kernel(const __half* __restrict__ qk, const float* __restrict__ w, const float* __restrict__ kscale,
                                      const int32_t* __restrict__ pos, float* __restrict__ out, int tq, int heads, int64_t L) {
    const int t = blockIdx.y;
    const int64_t n = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tq || n >= L) return;
    float acc = 0.f;
    for (int h = 0; h < heads; ++h) {
        const float x = __half2float(qk[((int64_t) t * heads + h) * L + n]);
        acc += w[t * heads + h] * fmaxf(x, 0.f);
    }
    out[(int64_t) t * L + n] = n <= (int64_t) pos[t] ? acc * kscale[n] : -INFINITY;
}
}  // namespace pdv100

extern "C" int pdv100_index_epilogue(const void* qk, const void* w, const void* kscale, const void* pos, void* out, int tq, int heads,
                                     long long L, void* stream) {
    if (tq < 0 || heads <= 0 || L < 0 || !qk || !w || !kscale || !pos || !out) return -1;
    if (tq == 0 || L == 0) return 0;
    const int threads = 256;
    const dim3 grid((unsigned) ((L + threads - 1) / threads), (unsigned) tq);
    pdv100::index_epilogue_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __half*>(qk), reinterpret_cast<const float*>(w), reinterpret_cast<const float*>(kscale),
        reinterpret_cast<const int32_t*>(pos), reinterpret_cast<float*>(out), tq, heads, (int64_t) L);
    return (int) cudaGetLastError();
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// the sparse MQA attention over picked int8 rows (WMMA, sm_70) -- v2: device the v1 kernel (one block of 4
// warps a query row, 60.7 KiB shared = ONE block an SM, byte loads, 2 of 4 warps in the QK, 6 barriers a tile) ran 14.2 us a row at 2048 picks.
// v2: 8 warps a block and 35 KiB shared (two blocks an SM: 16 warps), the running output in REGISTERS (its accumulator fragments, rescaled per
// head through the fragment's row map, probed once a block with store_matrix_sync), a row of codes as ONE 8-byte load a lane, the tile's K and
// V rows prefetched into registers a tile ahead (their latency under the QK / PV of the tile before), the QK split over all 8 warps (2 key
// tiles x 4 quarters of the dims), padded shared rows (528 B: no 512-B bank period in the fragment loads), 4 barriers a tile.
namespace pdv100 {
namespace wm = nvcuda::wmma;
constexpr int kAH = 16;      // query heads a row = the M of the products
constexpr int kAD = 256;     // head dim
constexpr int kAT = 32;      // keys a tile
constexpr int kAWarps = 8;
constexpr int kAGroup = 64;  // values a scale group of the int8 rows
constexpr int kALd = kAD + 8;            // padded fp16 row of Q / K / V in shared memory (halves)
constexpr int kAPLd = kAT + 8;           // padded probability row (halves)
constexpr int kAQuart = 4;               // the QK's dims in quarters of 64
constexpr int kARows = kAT / kAWarps;    // rows of a tile a warp loads
using AccFrag = wm::fragment<wm::accumulator, 16, 16, 16, float>;
constexpr int kAccN = AccFrag::num_elements;

struct AttnSmem {
    __half q[kAH * kALd];                // 8.25 KiB
    __half kv[kAT * kALd];               // 16.5 KiB: the tile's K, then its V (fp16); before the loop the fragment row map, after it the output
    float sp[kAQuart][kAH * kAT];        // 8 KiB: the QK's partial scores, a quarter of the dims each
    __half p[kAH * kAPLd];               // 1.25 KiB: the tile's probabilities
    float m[kAH], l[kAH], alpha[kAH];
    int rows[kAT];
};

struct TileRegs {
    uint2 kc[kARows], vc[kARows];        // 8 int8 codes a lane of each of the warp's rows
    __half ks[kARows], vs[kARows];       // their group's scale
    int src[kARows];
};

__device__ __forceinline__ void tile_load(TileRegs& R, const uint8_t* __restrict__ kbuf, const uint8_t* __restrict__ vbuf, int64_t row_bytes,
                                          const int32_t* __restrict__ prow, int k0, int warp, int lane) {
#pragma unroll
    for (int j = 0; j < kARows; ++j) {
        const int src = prow[k0 + warp + kAWarps * j];
        R.src[j] = src;
        if (src >= 0) {
            const uint8_t* kr = kbuf + (int64_t) src * row_bytes;
            const uint8_t* vr = vbuf + (int64_t) src * row_bytes;
            R.kc[j] = *reinterpret_cast<const uint2*>(kr + 8 * lane);
            R.vc[j] = *reinterpret_cast<const uint2*>(vr + 8 * lane);
            R.ks[j] = reinterpret_cast<const __half*>(kr + kAD)[(8 * lane) / kAGroup];
            R.vs[j] = reinterpret_cast<const __half*>(vr + kAD)[(8 * lane) / kAGroup];
        } else {
            R.kc[j] = make_uint2(0u, 0u);
            R.vc[j] = make_uint2(0u, 0u);
            R.ks[j] = __float2half(0.f);
            R.vs[j] = __float2half(0.f);
        }
    }
}

// 8 codes x their scale -> 8 fp16 (fp32 product rounded once: the v1 / reference rule), one 16-byte store
__device__ __forceinline__ void put_row(__half* __restrict__ dst, uint2 c, __half s) {
    const float sc = __half2float(s);
    const int8_t* b = reinterpret_cast<const int8_t*>(&c);
    __align__(16) __half h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = __float2half_rn((float) b[i] * sc);
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(h);
}

__global__ void __launch_bounds__(kAWarps * 32, 2) sparse_attn_kernel(const __half* __restrict__ q, const uint8_t* __restrict__ kbuf,
                                                                      const uint8_t* __restrict__ vbuf, int64_t row_bytes,
                                                                      const int32_t* __restrict__ picks, int topk, float scale,
                                                                      __half* __restrict__ out) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    AttnSmem& S = *reinterpret_cast<AttnSmem*>(smem_raw);
    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int32_t* prow = picks + (int64_t) t * topk;
    int* rowmap = reinterpret_cast<int*>(S.kv);             // [256]: fragment element (lane, i) -> its position in a 16 x 16 tile
    if (warp == 0) {
        AccFrag f;
#pragma unroll
        for (int i = 0; i < kAccN; ++i) f.x[i] = (float) (lane * kAccN + i);
        wm::store_matrix_sync(&S.sp[0][0], f, 16, wm::mem_row_major);
        __syncwarp();
        for (int pos = lane; pos < 256; pos += 32) rowmap[(int) S.sp[0][pos]] = pos;
    }
    {
        const uint4* qs = reinterpret_cast<const uint4*>(q + (int64_t) t * kAH * kAD);
        for (int i = threadIdx.x; i < kAH * kAD / 8; i += blockDim.x) {
            const int r = i / (kAD / 8), c8 = (i % (kAD / 8)) * 8;
            *reinterpret_cast<uint4*>(S.q + r * kALd + c8) = qs[i];
        }
    }
    if (threadIdx.x < kAH) {
        S.m[threadIdx.x] = -INFINITY;
        S.l[threadIdx.x] = 0.f;
    }
    __syncthreads();
    int rowof[kAccN];
#pragma unroll
    for (int i = 0; i < kAccN; ++i) rowof[i] = rowmap[lane * kAccN + i] / 16;
    TileRegs R;
    tile_load(R, kbuf, vbuf, row_bytes, prow, 0, warp, lane);
    AccFrag o0, o1;                                         // the output dims [32 w, 32 w + 32) of the 16 heads
    wm::fill_fragment(o0, 0.f);
    wm::fill_fragment(o1, 0.f);
    const int d0 = warp * 32;
    __syncthreads();                                        // every lane has read the row map before the first K tile lands on it
    for (int k0 = 0; k0 < topk; k0 += kAT) {
        // (1) the tile's K rows -> fp16
#pragma unroll
        for (int j = 0; j < kARows; ++j) {
            const int r = warp + kAWarps * j;
            put_row(S.kv + r * kALd + 8 * lane, R.kc[j], R.ks[j]);
            if (lane == 0) S.rows[r] = R.src[j];
        }
        __syncthreads();
        // (2) scores [16, 32] = Q K^T: warp w = key tile (w & 1) x quarter (w >> 1) of the dims, a partial each
        {
            const int nt = warp & 1, qt = warp >> 1;
            AccFrag acc;
            wm::fill_fragment(acc, 0.f);
#pragma unroll
            for (int kk = 0; kk < kAD / kAQuart; kk += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a;
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bfr;
                wm::load_matrix_sync(a, S.q + qt * (kAD / kAQuart) + kk, kALd);
                wm::load_matrix_sync(bfr, S.kv + nt * 16 * kALd + qt * (kAD / kAQuart) + kk, kALd);
                wm::mma_sync(acc, a, bfr, acc);
            }
            wm::store_matrix_sync(S.sp[qt] + nt * 16, acc, kAT, wm::mem_row_major);
        }
        __syncthreads();
        // (3) online softmax: warp w takes heads w and w + 8, a lane a key
        {
            const bool ok = S.rows[lane] >= 0;
#pragma unroll
            for (int hh = 0; hh < kAH / kAWarps; ++hh) {
                const int h = warp + kAWarps * hh;
                const int e = h * kAT + lane;
                const float x = ok ? ((S.sp[0][e] + S.sp[1][e]) + (S.sp[2][e] + S.sp[3][e])) * scale : -INFINITY;
                float mx = x;
#pragma unroll
                for (int o2 = 16; o2 >= 1; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
                const float m_old = S.m[h];
                const float m_new = fmaxf(m_old, mx);
                const float pv = (m_new == -INFINITY || !ok) ? 0.f : __expf(x - m_new);
                float sum = pv;
#pragma unroll
                for (int o2 = 16; o2 >= 1; o2 >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o2);
                S.p[h * kAPLd + lane] = __float2half_rn(pv);
                if (lane == 0) {
                    const float al = (m_old == -INFINITY) ? 0.f : __expf(m_old - m_new);
                    S.alpha[h] = al;
                    S.l[h] = S.l[h] * al + sum;
                    S.m[h] = m_new;
                }
            }
        }
        // (4) the tile's V rows -> fp16 over its K (every warp is past the QK), (5) the next tile's rows into registers
#pragma unroll
        for (int j = 0; j < kARows; ++j) put_row(S.kv + (warp + kAWarps * j) * kALd + 8 * lane, R.vc[j], R.vs[j]);
        if (k0 + kAT < topk) tile_load(R, kbuf, vbuf, row_bytes, prow, k0 + kAT, warp, lane);
        __syncthreads();
        // (6) O = alpha O + P V on the warp's two output tiles, in registers
#pragma unroll
        for (int i = 0; i < kAccN; ++i) {
            const float al = S.alpha[rowof[i]];
            o0.x[i] *= al;
            o1.x[i] *= al;
        }
#pragma unroll
        for (int kk = 0; kk < kAT; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a;
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> b0, b1;
            wm::load_matrix_sync(a, S.p + kk, kAPLd);
            wm::load_matrix_sync(b0, S.kv + kk * kALd + d0, kALd);
            wm::load_matrix_sync(b1, S.kv + kk * kALd + d0 + 16, kALd);
            wm::mma_sync(o0, a, b0, o0);
            wm::mma_sync(o1, a, b1, o1);
        }
        __syncthreads();
    }
    // out = O / l (0 for a head without a key), fp16
#pragma unroll
    for (int i = 0; i < kAccN; ++i) {
        const float l = S.l[rowof[i]];
        const float inv = l > 0.f ? 1.f / l : 0.f;
        o0.x[i] *= inv;
        o1.x[i] *= inv;
    }
    float* of = reinterpret_cast<float*>(S.kv);             // [16, 256] fp32 (16 KiB of the 16.5)
    wm::store_matrix_sync(of + d0, o0, kAD, wm::mem_row_major);
    wm::store_matrix_sync(of + d0 + 16, o1, kAD, wm::mem_row_major);
    __syncthreads();
    uint4* od = reinterpret_cast<uint4*>(out + (int64_t) t * kAH * kAD);
    for (int i = threadIdx.x; i < kAH * kAD / 8; i += blockDim.x) {
        __align__(16) __half h[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) h[u] = __float2half_rn(of[i * 8 + u]);
        od[i] = *reinterpret_cast<const uint4*>(h);
    }
}
}  // namespace pdv100

// q [T, 16, 256] fp16, kbuf / vbuf the packed int8 rows (row_bytes apart, a multiple of 16), picks [T, topk] int32 rows of kbuf / vbuf
// (-1 = not attended, topk a multiple of 32), scale = head_dim^-1/2 -> out [T, 16, 256] fp16.
extern "C" int pdv100_sparse_attn(const void* q, const void* kbuf, const void* vbuf, long long row_bytes, const void* picks, int T, int topk,
                                  float scale, void* out, void* stream) {
    if (T < 0 || topk <= 0 || (topk % pdv100::kAT) != 0 || row_bytes < pdv100::kAD + 2 * (pdv100::kAD / pdv100::kAGroup) || (row_bytes % 16) != 0
        || !q || !kbuf || !vbuf || !picks || !out) return -1;
    if (T == 0) return 0;
    const int smem = (int) sizeof(pdv100::AttnSmem);
    cudaError_t e = cudaFuncSetAttribute(pdv100::sparse_attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return (int) e;
    // two blocks an SM need 2 x 34.3 KiB: the 96-KiB carveout (the driver's default may pick 64)
    e = cudaFuncSetAttribute(pdv100::sparse_attn_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared);
    if (e != cudaSuccess) return (int) e;
    pdv100::sparse_attn_kernel<<<T, pdv100::kAWarps * 32, smem, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __half*>(q), reinterpret_cast<const uint8_t*>(kbuf), reinterpret_cast<const uint8_t*>(vbuf), (int64_t) row_bytes,
        reinterpret_cast<const int32_t*>(picks), topk, scale, reinterpret_cast<__half*>(out));
    return (int) cudaGetLastError();
}
