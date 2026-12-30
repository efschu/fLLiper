// desk/wna16-nbit-native-1030: N-bit (1..8) weight-only GEMV and dequant on the compressed-tensors pack-quantized DENSE
// bitstream exactly as it sits in the checkpoint (element e of a row at bits [e*B, e*B+B) of the little-endian int32 row;
// 32 codes = B words).
//
// Values: w = (c - z) * s with z = 2^(B-1) (symmetric) or the zero-point code (packed the same way along N, column g).
//
// nbit_gemv (decode, M <= 32 per launch, the host loops larger M): one warp per output row, each lane walks 32-code units (B coalesced int32 loads
//   per unit), decodes them with compile-time shifts, and accumulates  sum_i x_i * (c_i - z)  in fp32 per unit -- the
//   product of a bf16/fp16 activation and an integer |c - z| <= 255 is EXACT in fp32 -- then multiplies by the group
//   scale in fp32 (scale read in its checkpoint dtype). The weight the GEMV multiplies with is therefore exactly the
//   checkpoint's (c - z) * s; the only rounding is fp32 accumulation and the output cast.
// nbit_dequant (prefill transient): (c - z) * s computed exactly in fp32 and rounded ONCE (RNE) to the output dtype; the
//   caller multiplies with cuBLAS and drops the transient.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <cstdint>

namespace device::wna16_nbit {

template <int B>
__device__ __forceinline__ void load_unit(const uint32_t* __restrict__ p, uint32_t (&w)[B]) {
#pragma unroll
  for (int j = 0; j < B; ++j) w[j] = __ldg(p + j);
}

// code i (0..31) of a 32-code unit; i is a compile-time constant after unrolling, so every shift folds
template <int B>
__device__ __forceinline__ int code_at(const uint32_t (&w)[B], const int i) {
  const int pos = i * B;
  const int wi = pos >> 5;
  const int sh = pos & 31;
  uint32_t v = w[wi] >> sh;
  if (sh + B > 32) v |= w[(wi + 1 < B) ? wi + 1 : wi] << (32 - sh);
  return static_cast<int>(v & ((1u << B) - 1u));
}

template <int B>
__device__ __forceinline__ void decode_unit(const uint32_t* __restrict__ p, int (&c)[32]) {
  uint32_t w[B];
  load_unit<B>(p, w);
#pragma unroll
  for (int i = 0; i < 32; ++i) c[i] = code_at<B>(w, i);
}

// zero-point code of output row n, group column g (dense bitstream down the rows of a [ceil(N*B/32), G] int32 tensor)
template <int B>
__device__ __forceinline__ int zp_code(const uint32_t* __restrict__ zp, int64_t zp_stride, int n, int g) {
  const int pos = n * B;
  const int wz = pos >> 5;
  const int sh = pos & 31;
  uint32_t v = __ldg(zp + wz * zp_stride + g) >> sh;
  if (sh + B > 32) v |= __ldg(zp + (wz + 1) * zp_stride + g) << (32 - sh);
  return static_cast<int>(v & ((1u << B) - 1u));
}

template <typename T>
__device__ __forceinline__ void load_x32(const T* __restrict__ xr, float (&xv)[32]) {
  static_assert(sizeof(T) == 2, "16-bit activations");
  const uint4* p = reinterpret_cast<const uint4*>(xr);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint4 v = __ldg(p + q);
    const T* h = reinterpret_cast<const T*>(&v);
#pragma unroll
    for (int j = 0; j < 8; ++j) xv[q * 8 + j] = cast<float>(h[j]);
  }
}

template <int B, typename ActT, typename ScaleT, int MT>
__global__ void __launch_bounds__(128) gemv_kernel(
    const ActT* __restrict__ x,
    int64_t x_stride,
    int M,
    const uint32_t* __restrict__ w,
    int64_t w_stride,
    const ScaleT* __restrict__ s,
    int64_t s_stride,
    const uint32_t* __restrict__ zp,
    int64_t zp_stride,
    bool has_zp,
    const ActT* __restrict__ bias,
    bool has_bias,
    ActT* __restrict__ out,
    int64_t out_stride,
    int N,
    int K,
    int group) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp_id;
  if (n >= N) return;
  const int units = K >> 5;
  const uint32_t* wrow = w + static_cast<int64_t>(n) * w_stride;
  const ScaleT* srow = s + static_cast<int64_t>(n) * s_stride;
  float acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0.f;
  for (int u = lane; u < units; u += 32) {
    uint32_t wv[B];
    load_unit<B>(wrow + static_cast<int64_t>(u) * B, wv);
    const int g = (u << 5) / group;
    const int z = has_zp ? zp_code<B>(zp, zp_stride, n, g) : (1 << (B - 1));
    const float sc = cast<float>(srow[g]);
    float part[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) part[m] = 0.f;
    // 4 chunks of 8 codes: few live registers, one 16-byte x load per chunk and row
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float cz[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) cz[j] = static_cast<float>(code_at<B>(wv, q * 8 + j) - z);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        if (m < M) {
          const uint4 v = __ldg(reinterpret_cast<const uint4*>(x + m * x_stride + (u << 5)) + q);
          const ActT* h = reinterpret_cast<const ActT*>(&v);
#pragma unroll
          for (int j = 0; j < 8; ++j) part[m] = fmaf(cast<float>(h[j]), cz[j], part[m]);
        }
      }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = fmaf(part[m], sc, acc[m]);
  }
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    if (m < M) {
      float v = warp::reduce_sum(acc[m]);
      if (lane == 0) {
        if (has_bias) v += cast<float>(bias[n]);
        out[m * out_stride + n] = cast<ActT>(v);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Tensor-core decode / small-M kernel (M <= 64 per launch): mma.sync m16n8k16, A = activations, B = (c - z) as bf16/fp16
// -- an integer |c - z| <= 255 is exact in both -- so the tensor core multiplies with the exact checkpoint codes; the
// group scale is applied to the fp32 partial of each group AFTER the MMA (acc += partial_g * s_g). A block = 4 warps on
// the same 8*NT columns, each warp one quarter of K; the four partials are summed through shared memory.
// ---------------------------------------------------------------------------------------------------------------------

template <typename ActT>
__device__ __forceinline__ void mma_16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1);

template <>
__device__ __forceinline__ void mma_16816<bf16_t>(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <>
__device__ __forceinline__ void mma_16816<fp16_t>(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <typename ActT>
__device__ __forceinline__ uint32_t pack_int_pair(int lo, int hi) {
  // |lo|, |hi| <= 255: exact in bf16 and fp16
  if constexpr (std::is_same_v<ActT, bf16_t>) {
    __nv_bfloat162 v = __floats2bfloat162_rn(static_cast<float>(lo), static_cast<float>(hi));
    return *reinterpret_cast<uint32_t*>(&v);
  } else {
    __half2 v = __floats2half2_rn(static_cast<float>(lo), static_cast<float>(hi));
    return *reinterpret_cast<uint32_t*>(&v);
  }
}

// (c0 - z, c1 - z) as a bf16x2 / fp16x2 register, exact. Fast path (B <= 7 for bf16, B <= 8 for fp16): the code goes
// into the mantissa of 128.0 (bf16 0x4300) / 1024.0 (fp16 0x6400) and the packed (magic + z) pair `mzp` is subtracted --
// one OR and one HSUB2 per two codes, every value exact. Otherwise a float conversion (also exact, |c - z| <= 255).
template <typename ActT, int B>
struct CodePair {
  static constexpr bool kMagic = std::is_same_v<ActT, bf16_t> ? (B <= 7) : true;
  static __device__ __forceinline__ uint32_t magic_pair(int z) {
    if constexpr (std::is_same_v<ActT, bf16_t>) {
      __nv_bfloat162 m = __floats2bfloat162_rn(128.f + z, 128.f + z);
      return *reinterpret_cast<uint32_t*>(&m);
    } else {
      __half2 m = __floats2half2_rn(1024.f + z, 1024.f + z);
      return *reinterpret_cast<uint32_t*>(&m);
    }
  }
  static __device__ __forceinline__ uint32_t make(uint32_t c0, uint32_t c1, uint32_t mzp, int z) {
    if constexpr (kMagic) {
      if constexpr (std::is_same_v<ActT, bf16_t>) {
        const uint32_t v = (c1 << 16) | c0 | 0x43004300u;
        __nv_bfloat162 r = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&v), *reinterpret_cast<const __nv_bfloat162*>(&mzp));
        return *reinterpret_cast<uint32_t*>(&r);
      } else {
        const uint32_t v = (c1 << 16) | c0 | 0x64006400u;
        __half2 r = __hsub2(*reinterpret_cast<const __half2*>(&v), *reinterpret_cast<const __half2*>(&mzp));
        return *reinterpret_cast<uint32_t*>(&r);
      }
    } else {
      return pack_int_pair<ActT>(static_cast<int>(c0) - z, static_cast<int>(c1) - z);
    }
  }
};

// codes p and p+1 (p even) of a dense row of `words` int32
template <int B>
__device__ __forceinline__ void code_pair(const uint32_t* __restrict__ row, int words, int p, int& c0, int& c1) {
  const int bit = p * B;
  const int wi = bit >> 5;
  const int sh = bit & 31;
  const uint32_t lo = __ldg(row + wi);
  const uint32_t hi = (sh + 2 * B > 32 && wi + 1 < words) ? __ldg(row + wi + 1) : 0u;
  const uint32_t v = __funnelshift_r(lo, hi, sh);
  c0 = static_cast<int>(v & ((1u << B) - 1u));
  c1 = static_cast<int>((v >> B) & ((1u << B) - 1u));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  const unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  const int src_size = valid ? 16 : 0;  // 0: zero-fill (rows beyond M)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr), "l"(gmem), "r"(src_size));
}
__device__ __forceinline__ void cp_async8(void* smem, const void* gmem, bool valid) {
  const unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  const int src_size = valid ? 8 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(saddr), "l"(gmem), "r"(src_size));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N_>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N_)); }

// Tile kernel: a block = 4 warps x (NT n8 tiles) = 32*NT columns, MT16 m16 tiles of rows, one K slice (split-K over
// blocks: blockIdx.y). Per 64-code chunk, BOTH operands are staged in shared memory with cp.async (double buffer): the
// activation rows [rows, 64] and the packed words of the block's columns exactly as they are in the checkpoint row
// (64 codes = 2B words, copied as B 8-byte granules -- no repacking). Each lane decodes its B fragment from shared memory
// (funnel shift of two words), the tensor core multiplies the exact codes, the group scale is applied after the MMA.
// Partial sums: direct store (one slice) or an fp32 workspace [slices, M, N] summed by the last slice (semaphore).
__host__ __device__ constexpr int pad_row_words(int need) {
  int w = (need + 3) & ~3;
  while ((w & 31) != 4 && (w & 31) != 12 && (w & 31) != 20 && (w & 31) != 28) w += 4;
  return w;
}

// dynamic shared memory of one mma_kernel instance (must match the kernel's carve-up)
template <int B, typename ActT, int MT16, int NT, int WN, int STAGES, int KW>
constexpr int mma_smem_bytes() {
  return STAGES * KW * (MT16 * 16 * (64 + 8) * static_cast<int>(sizeof(ActT)) + 8 * NT * WN * pad_row_words(2 * B + 1) * 4);
}

template <int B, typename ActT, typename ScaleT, int MT16, int NT, int WN, int STAGES_MAX, int MINB = 1, int KW = 1>
__global__ void __launch_bounds__(32 * WN * KW, MINB) mma_kernel(
    const ActT* __restrict__ x,
    int64_t x_stride,
    int M,
    const uint32_t* __restrict__ w,
    int64_t w_stride,
    const ScaleT* __restrict__ s,
    int64_t s_stride,
    const uint32_t* __restrict__ zp,
    int64_t zp_stride,
    bool has_zp,
    const ActT* __restrict__ bias,
    bool has_bias,
    ActT* __restrict__ out,
    int64_t out_stride,
    float* __restrict__ ws,
    int* __restrict__ sem,
    int N,
    int K,
    int group,
    int chunks_per_slice) {
  // KW warp groups split each block's K range chunk by chunk (group kg takes chunks c_lo + KW*i + kg): more warps per
  // block on the same columns without a global split-K; their partials are summed through shared memory at the end.
  constexpr int KC = 64;
  constexpr int XS = KC + 8;         // padded activation row
  constexpr int ROWS = MT16 * 16;
  constexpr int COLS = 8 * NT * WN;  // columns of the block (WN warps side by side, NT n8 tiles each)
  constexpr int NTH = 32 * WN * KW;
  constexpr int CW = 2 * B;          // int32 words of one row per 64-code chunk
  constexpr bool G16 = (B % 2 == 0); // 16-byte granules (even B) or 8-byte (odd B)
  constexpr int GW = G16 ? 4 : 2;    // words per granule
  constexpr int GR = CW / GW;        // granules per row and chunk
  // padded word row: >= CW + 1 (the decode window reads one word past the chunk), a multiple of the granule, and
  // WS % 32 in {4, 12, 20, 28} so the 8 rows a quad-group reads land on 8 bank groups 4 apart (WS = 16 for B = 6 put
  // every second row on the same banks: 4-way conflicts on each window load)
  constexpr int WS = pad_row_words(CW + 1);
  // dynamic shared memory (opt-in above 48 KB, up to ~99 KB on sm_86 / sm_120): STAGES x KW x (activations + words)
  constexpr int STAGES = STAGES_MAX;
  static_assert(STAGES >= 2, "a double-buffered pipeline at least");
  constexpr int XG = (KW * ROWS * 8 + NTH - 1) / NTH;  // activation granules per thread and stage
  constexpr int WG = (KW * COLS * GR + NTH - 1) / NTH; // weight granules per thread and stage
  constexpr int XBYTES = STAGES * KW * ROWS * XS * static_cast<int>(sizeof(ActT));  // multiple of 16
  extern __shared__ __align__(16) unsigned char wna16_dsm[];
  auto& xs = *reinterpret_cast<ActT(*)[STAGES][KW][ROWS][XS]>(wna16_dsm);
  auto& wsm = *reinterpret_cast<uint32_t(*)[STAGES][KW][COLS][WS]>(wna16_dsm + XBYTES);
  static_assert(KW == 1 || (KW - 1) * ROWS * COLS * 4 <= XBYTES, "reduction buffer (reuses the activation stages)");
  const int warp_id = threadIdx.x >> 5;
  const int wn = warp_id % WN;
  const int kg = warp_id / WN;
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int t = lane & 3;
  const int nb = blockIdx.x * COLS;
  const int n0 = nb + wn * (8 * NT);
  const int total_chunks = K / KC;
  const int c_lo = blockIdx.y * chunks_per_slice;
  const int c_hi = min(total_chunks, c_lo + chunks_per_slice);
  const int n_super = (c_hi - c_lo + KW - 1) / KW;

  float acc[MT16][NT][4];
  float part[MT16][NT][4];
#pragma unroll
  for (int i = 0; i < MT16; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[i][j][r] = part[i][j][r] = 0.f;

  // staging addresses, computed once: per stage only the chunk offset is added
  const ActT* xsrc[XG];
  int xdst[XG];
  int xk[XG];
  bool xok[XG];
#pragma unroll
  for (int q = 0; q < XG; ++q) {
    const int e = threadIdx.x + q * NTH;
    const int kk = e / (ROWS * 8);
    const int e2 = e - kk * (ROWS * 8);
    const int r = e2 >> 3;
    const int gq = e2 & 7;
    const bool in = e < KW * ROWS * 8;
    xk[q] = in ? kk : 0;
    xok[q] = in && (r < M);
    xdst[q] = in ? ((kk * ROWS + r) * XS + gq * 8) : -1;
    xsrc[q] = x + static_cast<int64_t>(xok[q] ? r : 0) * x_stride + gq * 8;
  }
  const uint32_t* wsrc[WG];
  int wdst[WG];
  int wk[WG];
  bool wok[WG];
#pragma unroll
  for (int q = 0; q < WG; ++q) {
    const int e = threadIdx.x + q * NTH;
    const int kk = e / (COLS * GR);
    const int e2 = e - kk * (COLS * GR);
    const int r = e2 / GR;
    const int gq = e2 - r * GR;
    const int n = nb + r;
    const bool in = e < KW * COLS * GR;
    wk[q] = in ? kk : 0;
    wok[q] = in && (n < N);
    wdst[q] = in ? ((kk * COLS + r) * WS + gq * GW) : -1;
    wsrc[q] = w + static_cast<int64_t>(wok[q] ? n : 0) * w_stride + gq * GW;
  }
  auto stage = [&](int sc, int buf) {
    const int cb = c_lo + sc * KW;
    ActT* xb = &xs[buf][0][0][0];
    uint32_t* wb = &wsm[buf][0][0][0];
#pragma unroll
    for (int q = 0; q < XG; ++q) {
      const int c = cb + xk[q];
      if (xdst[q] >= 0 && c < c_hi) cp_async16(xb + xdst[q], xsrc[q] + c * KC, xok[q]);
    }
#pragma unroll
    for (int q = 0; q < WG; ++q) {
      const int c = cb + wk[q];
      if (wdst[q] >= 0 && c < c_hi) {
        if constexpr (G16)
          cp_async16(wb + wdst[q], wsrc[q] + c * CW, wok[q]);
        else
          cp_async8(wb + wdst[q], wsrc[q] + c * CW, wok[q]);
      }
    }
    cp_async_commit();
  };

  // this lane's two accumulator columns per n8 tile: scale row pointers; the scale of the warp group's NEXT chunk is
  // loaded one iteration ahead (no dependent global load on the chunk loop)
  const ScaleT* sp[NT][2];
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int n = n0 + 8 * j + 2 * t + h;
      sp[j][h] = n < N ? s + static_cast<int64_t>(n) * s_stride : nullptr;
    }
  auto load_scales = [&](float (&sc)[NT][2], int g) {
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) sc[j][h] = sp[j][h] ? cast<float>(sp[j][h][g]) : 0.f;
  };

  if (c_lo < c_hi) {
    int c_own = c_lo + kg;  // this warp group's current chunk
    float scur[NT][2], snxt[NT][2];
    if (c_own < c_hi) load_scales(scur, (c_own * KC) / group);
    if (c_own + KW < c_hi) load_scales(snxt, ((c_own + KW) * KC) / group);
    int zi[NT];
    uint32_t mz[NT];
    int g_z = -1;
    auto set_mz = [&](int g) {
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const int n = n0 + 8 * j + gid;
        zi[j] = has_zp ? (n < N ? zp_code<B>(zp, zp_stride, n, g) : 0) : (1 << (B - 1));
        mz[j] = CodePair<ActT, B>::magic_pair(zi[j]);
      }
      g_z = g;
    };
    set_mz(c_own < c_hi ? (c_own * KC) / group : 0);

#pragma unroll
    for (int q = 0; q < STAGES - 1; ++q) {
      if (q < n_super)
        stage(q, q);
      else
        cp_async_commit();
    }
    int buf = 0;
    int sbuf = STAGES - 1;
    for (int sc = 0; sc < n_super; ++sc, c_own += KW) {
      // one barrier per stage: after it the stage has landed for every thread AND every warp is done with the previous
      // stage, whose buffer the stage() right after refills
      cp_async_wait<STAGES - 2>();
      __syncthreads();
      if (sc + STAGES - 1 < n_super)
        stage(sc + STAGES - 1, sbuf);
      else
        cp_async_commit();
      sbuf = (sbuf + 1 == STAGES) ? 0 : sbuf + 1;

      if (c_own < c_hi) {
        const int g = (c_own * KC) / group;
        if (has_zp && g != g_z) set_mz(g);
        // K permutation inside the 64-code chunk (A and B alike, the dot product is unchanged): lane t of a quad owns
        // the 16 CONTIGUOUS codes [16t, 16t+16) of its column; at MMA step st its k slots {2t, 2t+1} carry codes
        // 16t+4st+{0,1} and {2t+8, 2t+9} carry 16t+4st+{2,3}: one contiguous bit window per lane, one 8-byte
        // activation read per row and step.
        uint32_t bq[NT][8];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const uint32_t* row = &wsm[buf][kg][wn * (8 * NT) + 8 * j + gid][0];
          constexpr int NWIN = (B % 2 == 0) ? (16 * B) / 32 + 1 : (16 * B + 16 + 31) / 32 + 1;
          const int o = 16 * t * B;
          uint32_t win[NWIN];
#pragma unroll
          for (int q = 0; q < NWIN; ++q) win[q] = row[(o >> 5) + q];
          if constexpr (B % 2 == 1) {
            const int sub = o & 31;  // 0 or 16
#pragma unroll
            for (int q = 0; q + 1 < NWIN; ++q) win[q] = __funnelshift_r(win[q], win[q + 1], sub);
          }
          // codes 2p and 2p+1 are ADJACENT in the window: one 2B-bit field per B fragment register; the fast path moves
          // the second code to bit 16 and ORs the magic exponent in (fused into LOP3s), then one HSUB2
#pragma unroll
          for (int p = 0; p < 8; ++p) {
            const int pa = 2 * p * B;
            const int wi = pa >> 5;
            const int sh = pa & 31;
            const uint32_t f = (sh + 2 * B <= 32) ? (win[wi] >> sh) : __funnelshift_r(win[wi], win[wi + 1], sh);
            constexpr uint32_t m = (1u << B) - 1u;
            if constexpr (CodePair<ActT, B>::kMagic) {
              constexpr uint32_t MAGIC = std::is_same_v<ActT, bf16_t> ? 0x43004300u : 0x64006400u;
              const uint32_t v = (f & m) | ((f << (16 - B)) & (m << 16)) | MAGIC;
              if constexpr (std::is_same_v<ActT, bf16_t>) {
                __nv_bfloat162 r = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&v),
                                           *reinterpret_cast<const __nv_bfloat162*>(&mz[j]));
                bq[j][p] = *reinterpret_cast<uint32_t*>(&r);
              } else {
                __half2 r = __hsub2(*reinterpret_cast<const __half2*>(&v), *reinterpret_cast<const __half2*>(&mz[j]));
                bq[j][p] = *reinterpret_cast<uint32_t*>(&r);
              }
            } else {
              bq[j][p] = pack_int_pair<ActT>(static_cast<int>(f & m) - zi[j], static_cast<int>((f >> B) & m) - zi[j]);
            }
          }
        }
#pragma unroll
        for (int st = 0; st < 4; ++st) {
#pragma unroll
          for (int i = 0; i < MT16; ++i) {
            const int r0 = i * 16 + gid;
            const int kk = 16 * t + 4 * st;
            const uint2 lo = *reinterpret_cast<const uint2*>(&xs[buf][kg][r0][kk]);
            const uint2 hi = *reinterpret_cast<const uint2*>(&xs[buf][kg][r0 + 8][kk]);
            const uint32_t a[4] = {lo.x, hi.x, lo.y, hi.y};
#pragma unroll
            for (int j = 0; j < NT; ++j) mma_16816<ActT>(part[i][j], a, bq[j][2 * st], bq[j][2 * st + 1]);
          }
        }
        // the chunk lies inside one group: acc += part * s_g
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int i = 0; i < MT16; ++i) {
            acc[i][j][0] = fmaf(part[i][j][0], scur[j][0], acc[i][j][0]);
            acc[i][j][1] = fmaf(part[i][j][1], scur[j][1], acc[i][j][1]);
            acc[i][j][2] = fmaf(part[i][j][2], scur[j][0], acc[i][j][2]);
            acc[i][j][3] = fmaf(part[i][j][3], scur[j][1], acc[i][j][3]);
            part[i][j][0] = part[i][j][1] = part[i][j][2] = part[i][j][3] = 0.f;
          }
#pragma unroll
        for (int j = 0; j < NT; ++j) scur[j][0] = snxt[j][0], scur[j][1] = snxt[j][1];
        if (c_own + 2 * KW < c_hi) load_scales(snxt, ((c_own + 2 * KW) * KC) / group);
      }
      buf = (buf + 1 == STAGES) ? 0 : buf + 1;
    }
  }

  // sum the KW warp groups' partials (shared memory of the finished pipeline reused as the buffer)
  if constexpr (KW > 1) {
    cp_async_wait<0>();
    __syncthreads();
    float* red = reinterpret_cast<float*>(wna16_dsm);  // [(KW-1)][ROWS][COLS] over the finished activation stages
    if (kg > 0) {
#pragma unroll
      for (int i = 0; i < MT16; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int r = i * 16 + gid + ((q & 2) ? 8 : 0);
            const int cl = wn * (8 * NT) + 8 * j + 2 * t + (q & 1);
            red[((kg - 1) * ROWS + r) * COLS + cl] = acc[i][j][q];
          }
    }
    __syncthreads();
    if (kg == 0) {
#pragma unroll
      for (int i = 0; i < MT16; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int r = i * 16 + gid + ((q & 2) ? 8 : 0);
            const int cl = wn * (8 * NT) + 8 * j + 2 * t + (q & 1);
#pragma unroll
            for (int g2 = 1; g2 < KW; ++g2) acc[i][j][q] += red[((g2 - 1) * ROWS + r) * COLS + cl];
          }
    }
  }

  // epilogue (warp group 0): fragment (row gid / gid+8, cols 2t / 2t+1 of each n8 tile). One slice: store. Several:
  // every slice writes its fp32 partial, the LAST slice of the column tile to arrive (semaphore) sums the partials in
  // slice order (deterministic), adds the bias, stores, and resets the semaphore -- no second kernel.
  if (gridDim.y == 1) {
    if (kg == 0) {
#pragma unroll
      for (int i = 0; i < MT16; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int r = i * 16 + gid + ((q & 2) ? 8 : 0);
            const int n = n0 + 8 * j + 2 * t + (q & 1);
            if (r < M && n < N) {
              float v = acc[i][j][q];
              if (has_bias) v += cast<float>(bias[n]);
              out[static_cast<int64_t>(r) * out_stride + n] = cast<ActT>(v);
            }
          }
    }
    return;
  }
  if (kg == 0) {
#pragma unroll
    for (int i = 0; i < MT16; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int r = i * 16 + gid + ((q & 2) ? 8 : 0);
          const int n = n0 + 8 * j + 2 * t + (q & 1);
          if (r < M && n < N) ws[(static_cast<int64_t>(blockIdx.y) * M + r) * N + n] = acc[i][j][q];
        }
  }
  __threadfence();
  __syncthreads();
  __shared__ int is_last;
  if (threadIdx.x == 0) is_last = (atomicAdd(&sem[blockIdx.x], 1) == static_cast<int>(gridDim.y) - 1);
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  const int slices = static_cast<int>(gridDim.y);
  for (int e = threadIdx.x; e < ROWS * COLS; e += NTH) {
    const int r = e / COLS;
    const int n = nb + (e - r * COLS);
    if (r < M && n < N) {
      float v = 0.f;
      for (int q = 0; q < slices; ++q) v += __ldcg(ws + (static_cast<int64_t>(q) * M + r) * N + n);
      if (has_bias) v += cast<float>(bias[n]);
      out[static_cast<int64_t>(r) * out_stride + n] = cast<ActT>(v);
    }
  }
  if (threadIdx.x == 0) sem[blockIdx.x] = 0;
}

template <int B, typename OutT, typename ScaleT>
__global__ void __launch_bounds__(256) dequant_kernel(
    const uint32_t* __restrict__ w,
    int64_t w_stride,
    const ScaleT* __restrict__ s,
    int64_t s_stride,
    const uint32_t* __restrict__ zp,
    int64_t zp_stride,
    bool has_zp,
    OutT* __restrict__ out,
    int64_t out_stride,
    int N,
    int K,
    int group) {
  static_assert(sizeof(OutT) == 2, "16-bit output");
  const int units = K >> 5;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int n = static_cast<int>(idx / units);
  const int u = static_cast<int>(idx - static_cast<int64_t>(n) * units);
  if (n >= N) return;
  int c[32];
  decode_unit<B>(w + static_cast<int64_t>(n) * w_stride + static_cast<int64_t>(u) * B, c);
  const int g = (u << 5) / group;
  const int z = has_zp ? zp_code<B>(zp, zp_stride, n, g) : (1 << (B - 1));
  const float sc = cast<float>(s[static_cast<int64_t>(n) * s_stride + g]);
  uint4 pk[4];
  OutT* h = reinterpret_cast<OutT*>(pk);
#pragma unroll
  for (int i = 0; i < 32; ++i) h[i] = cast<OutT>(__fmul_rn(static_cast<float>(c[i] - z), sc));
  uint4* o = reinterpret_cast<uint4*>(out + static_cast<int64_t>(n) * out_stride + (u << 5));
#pragma unroll
  for (int q = 0; q < 4; ++q) o[q] = pk[q];
}

}  // namespace device::wna16_nbit

namespace host::wna16_nbit {

inline void check_common(
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView s,
    tvm::ffi::TensorView zp,
    bool has_zp,
    int B,
    int64_t K,
    int64_t group) {
  using namespace host;
  RuntimeCheck(w.ndim() == 2 && w.stride(1) == 1 && w.dtype().bits == 32, "packed weight must be a row-major int32 matrix");
  RuntimeCheck(K % 32 == 0, "dense N-bit kernels need K % 32 == 0, got ", K);
  RuntimeCheck(w.size(1) * 32 == K * B, "packed weight has ", w.size(1), " words per row, a dense ", B, "-bit row of ", K,
               " codes needs ", K * B / 32);
  RuntimeCheck(group % 32 == 0 && group > 0, "group size must be a positive multiple of 32, got ", group);
  RuntimeCheck(s.ndim() == 2 && s.stride(1) == 1 && s.size(0) == w.size(0), "scale must be [N, groups] row-major");
  RuntimeCheck(s.size(1) * group >= K, "scale has ", s.size(1), " groups for K=", K, " group=", group);
  if (has_zp) RuntimeCheck(zp.ndim() == 2 && zp.stride(1) == 1 && zp.dtype().bits == 32, "zero point must be int32 2-D");
}

}  // namespace host::wna16_nbit

// out [M, N] act dtype; x [M, K] act dtype (rows 16-byte aligned); w int32 [N, K*B/32]; s [N, G] ScaleT;
// zp int32 [ceil(N*B/32), G] (dense down the rows) when has_zp; bias [N] act dtype when has_bias.
template <int B, typename ActT, typename ScaleT>
inline void wna16_nbit_gemv(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView s,
    tvm::ffi::TensorView zp,
    tvm::ffi::TensorView bias,
    int64_t group,
    int64_t has_zp,
    int64_t has_bias) {
  using namespace host;
  using namespace device::wna16_nbit;
  const int64_t M = x.size(0), K = x.size(1), N = w.size(0);
  host::wna16_nbit::check_common(w, s, zp, has_zp != 0, B, K, group);
  RuntimeCheck(x.stride(1) == 1 && (x.stride(0) * 2) % 16 == 0, "x rows must be contiguous and 16-byte aligned");
  RuntimeCheck(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "x must be 16-byte aligned");
  RuntimeCheck(out.size(0) == M && out.size(1) == N && out.stride(1) == 1, "out must be [M, N] row-major");
  RuntimeCheck(x.dtype().bits == 16 && out.dtype().bits == 16, "16-bit activations");
  const DLDevice device = x.device();
  const auto* xp = static_cast<const ActT*>(x.data_ptr());
  auto* op = static_cast<ActT*>(out.data_ptr());
  const dim3 grid(static_cast<unsigned>((N + 3) / 4));
  for (int64_t m0 = 0; m0 < M; m0 += 32) {
    const int mm = static_cast<int>((M - m0) < 32 ? (M - m0) : 32);
    const ActT* xc = xp + m0 * x.stride(0);
    ActT* oc = op + m0 * out.stride(0);
    auto launch = [&](auto kernel) {
      LaunchKernel(grid, dim3(128), device)(
          kernel, xc, x.stride(0), mm, static_cast<const uint32_t*>(w.data_ptr()), w.stride(0),
          static_cast<const ScaleT*>(s.data_ptr()), s.stride(0), static_cast<const uint32_t*>(zp.data_ptr()),
          has_zp ? zp.stride(0) : int64_t(0), has_zp != 0, static_cast<const ActT*>(bias.data_ptr()), has_bias != 0, oc,
          out.stride(0), static_cast<int>(N), static_cast<int>(K), static_cast<int>(group));
    };
    if (mm <= 1)
      launch(gemv_kernel<B, ActT, ScaleT, 1>);
    else if (mm <= 2)
      launch(gemv_kernel<B, ActT, ScaleT, 2>);
    else if (mm <= 4)
      launch(gemv_kernel<B, ActT, ScaleT, 4>);
    else if (mm <= 8)
      launch(gemv_kernel<B, ActT, ScaleT, 8>);
    else if (mm <= 16)
      launch(gemv_kernel<B, ActT, ScaleT, 16>);
    else
      launch(gemv_kernel<B, ActT, ScaleT, 32>);
  }
}

// Same contract as wna16_nbit_gemv plus ws fp32 [>= slices * min(M,64) * N] (split-K partials) and sem int32
// [>= ceil(N/64)] (zero between launches; the kernel resets it; never shared by concurrently running launches);
// tensor cores, M <= 64 per launch (the host loops larger M); K % 64 == 0.
template <int B, typename ActT, typename ScaleT>
inline void wna16_nbit_mma(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView s,
    tvm::ffi::TensorView zp,
    tvm::ffi::TensorView bias,
    tvm::ffi::TensorView ws,
    tvm::ffi::TensorView sem,
    int64_t group,
    int64_t has_zp,
    int64_t has_bias,
    int64_t slices,
    int64_t cfg) {
  using namespace host;
  using namespace device::wna16_nbit;
  const int64_t M = x.size(0), K = x.size(1), N = w.size(0);
  host::wna16_nbit::check_common(w, s, zp, has_zp != 0, B, K, group);
  RuntimeCheck(K % 64 == 0, "tensor-core N-bit kernel needs K % 64 == 0, got ", K);
  RuntimeCheck(group % 64 == 0, "tensor-core N-bit kernel needs a group multiple of 64 (or channel), got ", group);
  RuntimeCheck(x.stride(1) == 1 && (x.stride(0) * 2) % 16 == 0, "x rows must be contiguous and 16-byte aligned");
  RuntimeCheck(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "x must be 16-byte aligned");
  RuntimeCheck(out.size(0) == M && out.size(1) == N && out.stride(1) == 1, "out must be [M, N] row-major");
  RuntimeCheck(x.dtype().bits == 16 && out.dtype().bits == 16, "16-bit activations");
  const int64_t chunks = K / 64;
  RuntimeCheck(slices >= 1 && slices <= chunks, "slices must be in [1, K/64], got ", slices);
  const int64_t mrows = M < 64 ? M : 64;
  if (slices > 1) {
    RuntimeCheck(ws.dtype().bits == 32 && ws.numel() >= slices * mrows * N, "split-K workspace too small");
    RuntimeCheck(sem.dtype().bits == 32 && sem.numel() >= (N + 63) / 64, "split-K semaphore buffer too small");
  }
  const int cps = static_cast<int>((chunks + slices - 1) / slices);
  const int ns = static_cast<int>((chunks + cps - 1) / cps);
  const DLDevice device = x.device();
  const auto* xp = static_cast<const ActT*>(x.data_ptr());
  auto* op = static_cast<ActT*>(out.data_ptr());
  auto* wsp = static_cast<float*>(ws.data_ptr());
  auto* semp = static_cast<int*>(sem.data_ptr());
  int dev_id = 0;
  RuntimeDeviceCheck(cudaGetDevice(&dev_id));
  int smem_optin = 0;
  RuntimeDeviceCheck(cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_id));
  // cfg bits 0-7 tile, 8-11 pipeline stages (2..4, 0 = 4), 16-19 K warp groups (1/2). Tiles: 1 = 8 warps x 2 n8 tiles
  // (128 columns), 2 = 4 warps x 2 tiles (64), 3 = 4 warps x 4 tiles (128), 5 = 8 warps x 4 tiles (256),
  // 7 = 16 warps x 2 tiles (256). A tile/stage combination larger than the card's opt-in shared memory steps its stage
  // count down (never below 2).
  int sel = static_cast<int>(cfg & 255);
  if (sel == 0) sel = 2;
  int stg = static_cast<int>((cfg >> 8) & 15);
  if (stg < 2 || stg > 4) stg = 4;
  const int kwv = static_cast<int>((cfg >> 16) & 15) == 2 ? 2 : 1;
  for (int64_t m0 = 0; m0 < M; m0 += 64) {
    const int mm = static_cast<int>((M - m0) < 64 ? (M - m0) : 64);
    const ActT* xc = xp + m0 * x.stride(0);
    ActT* oc = op + m0 * out.stride(0);
    auto run = [&](auto kernel, int cols, int nth, int smem) {
      if (smem > 48 * 1024)
        RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      LaunchKernel(dim3(static_cast<unsigned>((N + cols - 1) / cols), static_cast<unsigned>(ns)), dim3(nth), device,
                   static_cast<std::size_t>(smem))(
          kernel, xc, x.stride(0), mm, static_cast<const uint32_t*>(w.data_ptr()), w.stride(0),
          static_cast<const ScaleT*>(s.data_ptr()), s.stride(0), static_cast<const uint32_t*>(zp.data_ptr()),
          has_zp ? zp.stride(0) : int64_t(0), has_zp != 0, static_cast<const ActT*>(bias.data_ptr()), has_bias != 0, oc,
          out.stride(0), wsp, semp, static_cast<int>(N), static_cast<int>(K), static_cast<int>(group), cps);
    };
    // launch <MT16, NT, WN, KW> with the largest stage count <= stg that fits the card
    auto go = [&](auto mt, auto nt, auto wnn, auto kw) {
      constexpr int MT = decltype(mt)::value, NTT = decltype(nt)::value, WNN = decltype(wnn)::value,
                    KWW = decltype(kw)::value;
      constexpr int cols = 8 * NTT * WNN, nth = 32 * WNN * KWW;
      constexpr int b4 = mma_smem_bytes<B, ActT, MT, NTT, WNN, 4, KWW>();
      constexpr int b3 = mma_smem_bytes<B, ActT, MT, NTT, WNN, 3, KWW>();
      constexpr int b2 = mma_smem_bytes<B, ActT, MT, NTT, WNN, 2, KWW>();
      if (stg >= 4 && b4 <= smem_optin)
        run(mma_kernel<B, ActT, ScaleT, MT, NTT, WNN, 4, 1, KWW>, cols, nth, b4);
      else if (stg >= 3 && b3 <= smem_optin)
        run(mma_kernel<B, ActT, ScaleT, MT, NTT, WNN, 3, 1, KWW>, cols, nth, b3);
      else {
        RuntimeCheck(b2 <= smem_optin, "N-bit tile needs ", b2, " B shared memory, the card offers ", smem_optin);
        run(mma_kernel<B, ActT, ScaleT, MT, NTT, WNN, 2, 1, KWW>, cols, nth, b2);
      }
    };
    using I1 = std::integral_constant<int, 1>;
    using I2 = std::integral_constant<int, 2>;
    using I4 = std::integral_constant<int, 4>;
    using I8 = std::integral_constant<int, 8>;
    using I16 = std::integral_constant<int, 16>;
    auto by_tile = [&](auto mt) {
      constexpr int MT = decltype(mt)::value;
      if constexpr (MT <= 2) {
        if (kwv == 2 && sel == 2) return go(mt, I2{}, I4{}, I2{});
      }
      if (sel == 1) return go(mt, I2{}, I8{}, I1{});
      if constexpr (MT <= 2) {
        if (sel == 3) return go(mt, I4{}, I4{}, I1{});
        if (sel == 5) return go(mt, I4{}, I8{}, I1{});
      } else {
        if (sel == 3 || sel == 5) return go(mt, I2{}, I8{}, I1{});  // NT=4 x MT16=4 spills
      }
      if (sel == 7) return go(mt, I2{}, I16{}, I1{});
      return go(mt, I2{}, I4{}, I1{});
    };
    if (mm <= 16)
      by_tile(I1{});
    else if (mm <= 32)
      by_tile(I2{});
    else
      by_tile(I4{});
  }
}

// out [N, K] OutT (rows 16-byte aligned); w, s, zp as above.
template <int B, typename OutT, typename ScaleT>
inline void wna16_nbit_dequant(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView s,
    tvm::ffi::TensorView zp,
    int64_t group,
    int64_t has_zp) {
  using namespace host;
  using namespace device::wna16_nbit;
  const int64_t N = w.size(0), K = out.size(1);
  host::wna16_nbit::check_common(w, s, zp, has_zp != 0, B, K, group);
  RuntimeCheck(out.size(0) == N && out.stride(1) == 1 && (out.stride(0) * 2) % 16 == 0, "out must be [N, K], 16B rows");
  RuntimeCheck(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "out must be 16-byte aligned");
  const int64_t total = N * (K / 32);
  const DLDevice device = w.device();
  LaunchKernel(dim3(static_cast<unsigned>((total + 255) / 256)), dim3(256), device)(
      dequant_kernel<B, OutT, ScaleT>, static_cast<const uint32_t*>(w.data_ptr()), w.stride(0),
      static_cast<const ScaleT*>(s.data_ptr()), s.stride(0), static_cast<const uint32_t*>(zp.data_ptr()),
      has_zp ? zp.stride(0) : int64_t(0), has_zp != 0, static_cast<OutT*>(out.data_ptr()), out.stride(0),
      static_cast<int>(N), static_cast<int>(K), static_cast<int>(group));
}
