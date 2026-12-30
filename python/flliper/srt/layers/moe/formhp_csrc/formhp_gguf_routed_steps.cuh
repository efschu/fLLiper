// SPDX-License-Identifier: Apache-2.0
// The five launches of formhp_gguf_routed.cuh (its head names what is whose; included from there).
#pragma once

namespace formhp_gguf {

#ifndef FORMHP_GGUF_STAGED
#define FORMHP_GGUF_STAGED() ((void) 0)                          // (the host simulation counts the blocks that come here)
#endif
// a format's grid in shared memory
template <int TY>
__device__ __forceinline__ void stage(uint32_t* s) {
    FORMHP_GGUF_STAGED();
    const uint32_t* t = Format<TY>::table();
    for (int i = threadIdx.x; i < Format<TY>::kGrid; i += kThreads) s[i] = t[i];
    __syncthreads();
}

// value i of a run of values, a warp a block of 32: the largest magnitude is code 127
__device__ __forceinline__ void quantize(float v, Q8* y, int i) {
    const int lane = i & 31;
    float most = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
    const float d = finite_half(most / 127.0f);                  // a value past fp16 stays a number
    float q = most == 0.0f ? 0.0f : roundf(v / d);
    q = q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q;
    const int c = (int) q;
    int sum = c;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    Q8* b = y + (i >> 5);
    b->q[lane] = (int8_t) c;
    if (lane == 0) {
        b->d = to_half(d);
        b->sum = (int16_t) sum;
    }
}

__device__ __forceinline__ float value(const Args& a, int i) {
    if (a.kind == 2) return static_cast<const float*>(a.x)[i];
    const uint16_t v = static_cast<const uint16_t*>(a.x)[i];
    return a.kind == 1 ? half_of(v) : float_of_bits((uint32_t) v << 16);
}

// block 0: the plan; the others: 256 values of x each
__global__ void __launch_bounds__(kThreads) prep(Args a) {
    const int me = threadIdx.x;
    if (blockIdx.x > 0) {
        const int i = (int) (blockIdx.x - 1) * kThreads + me;
        if (i < a.T * a.H) quantize(value(a, i), reinterpret_cast<Q8*>(a.work + work_of(a.T, a.K, a.H, a.I).xq), i);
        return;
    }
    __shared__ int id[kLanes], first[kLanes];
    Plan* p = reinterpret_cast<Plan*>(a.work);
    const int n = a.T * a.K;
    int e = me < n ? a.ids[me] : -1;
    if (e < 0 || e >= a.slots || a.w[me] == 0.0f) e = -1;
    id[me] = e;
    __syncthreads();
    int f = me;
    for (int j = me - 1; j >= 0; --j)
        if (id[j] == e) f = j;
    first[me] = e >= 0 ? f : kLanes;                             // the lane that asks for this expert first
    __syncthreads();
    if (me < n) {
        int before = 0, group = 0;
        for (int j = 0; j < n; ++j) {
            before += first[j] < f || (first[j] == f && j < me);
            group += first[j] == j && j < f;
        }
        p->entry[me] = e >= 0 ? before : -1;
        if (e >= 0) p->tok[before] = me / a.K;
        if (e >= 0 && f == me) {
            p->start[group] = before;
            p->slot[group] = e;
        }
    }
    if (me == 0) {
        int groups = 0, entries = 0;
        for (int j = 0; j < n; ++j) {
            groups += first[j] == j;
            entries += first[j] < kLanes;
        }
        p->start[groups] = entries;
        p->groups = groups;
        p->entries = entries;
    }
}

template <int TY, int NC, int KC>
__device__ __forceinline__ void two_rows(const uint8_t* row, int bytes, int r, int e, const Plan* p, const Q8* xq, float* dst, int width, const uint32_t* grid, int lane) {
    using F = Format<TY>;
    const Q8* x[NC];
    float s[NC][2];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        x[c] = xq + p->tok[e + c] * KC;
        s[c][0] = s[c][1] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < KC / 32; ++i) {
        const int k = lane + 32 * i;
        const Part wa = F::load(row, k, grid), wb = F::load(row + bytes, k, grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float d, f;
            F::apply(wa, x[c] + k, d, f);
            s[c][0] = __fmaf_rn(d, f, s[c][0]);
            F::apply(wb, x[c] + k, d, f);
            s[c][1] = __fmaf_rn(d, f, s[c][1]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s[c][j] += __shfl_xor_sync(0xffffffffu, s[c][j], o);
            if (lane == 2 * c + j) dst[(e + c) * width + r + j] = s[c][j];
        }
    }
}

template <int TY>
inline constexpr int kGuBlocks = FORMHP_GGUF_OLD_CARD ? 2 : TY == 16 ? 4 : 3;
// ... and how many activations a pass takes at once: three where the registers of that many blocks hold them (two of the six kernels still put five to eight words aside)
template <int TY>
inline constexpr int kTogether = FORMHP_GGUF_OLD_CARD ? (TY == 16 && FORMHP_GGUF_SM70 ? 2 : 3) : (TY == 19 ? 2 : 3);

template <int TY, int KC>
__global__ void __launch_bounds__(kThreads, kGuBlocks<TY>) gate_up(Args a) {
    static_assert(KC % 32 == 0, "a row of the first matrix is whole passes of a warp");
    __shared__ uint32_t grid[Format<TY>::kGrid];
    const Plan* p = reinterpret_cast<const Plan*>(a.work);
    // a block that has no expert is over before it unpacks the grid. (Below sm_90 alone: from there on it unpacks while the plan is still being made, and there is none to look into)
    if constexpr (FORMHP_GGUF_OLD_CARD)
        if ((int) blockIdx.y >= p->groups) return;
    stage<TY>(grid);
    grid_wait();
    grid_go();                                                   // behind the wait: the launches after this one read the plan before their own
    const Work at = work_of(a.T, a.K, a.H, a.I);
    const Q8* xq = reinterpret_cast<const Q8*>(a.work + at.xq);
    float* dst = reinterpret_cast<float*>(a.work + at.gu);
    const int groups = p->groups, lane = threadIdx.x & 31, r = blockIdx.x * kGuRows + 2 * (threadIdx.x >> 5), bytes = KC / 8 * Format<TY>::kBlock, width = 2 * a.I;
    if (r >= width) return;
    for (int g = blockIdx.y; g < groups; g += gridDim.y) {
        const uint8_t* row = a.gu + p->slot[g] * a.gu_step + r * bytes;
        for (int e = p->start[g], end = p->start[g + 1]; e < end;) {
            const int n = min(end - e, kTogether<TY>);
            if constexpr (kTogether<TY> == 3)
                if (n == 3) two_rows<TY, 3, KC>(row, bytes, r, e, p, xq, dst, width, grid, lane);
            if (n == 2) two_rows<TY, 2, KC>(row, bytes, r, e, p, xq, dst, width, grid, lane);
            if (n == 1) two_rows<TY, 1, KC>(row, bytes, r, e, p, xq, dst, width, grid, lane);
            e += n;
        }
    }
}

__global__ void __launch_bounds__(kThreads) act(Args a) {
    grid_go();
    grid_wait();
    const Work at = work_of(a.T, a.K, a.H, a.I);
    const float* gu = reinterpret_cast<const float*>(a.work + at.gu);
    const int n = reinterpret_cast<const Plan*>(a.work)->entries * a.I;
    for (int i = blockIdx.x * kThreads + threadIdx.x; i < n; i += gridDim.x * kThreads) {
        const int e = i / a.I, c = i - e * a.I;
        float g = gu[2 * e * a.I + c], u = gu[(2 * e + 1) * a.I + c];
        if (a.limit > 0.0f) {                                    // comparisons: a NaN stays one
            g = g > a.limit ? a.limit : g;
            u = u > a.limit ? a.limit : u < -a.limit ? -a.limit : u;
        }
        quantize(g / (1.0f + expf(-g)) * u, reinterpret_cast<Q8*>(a.work + at.hq), i);
    }
}

// lane t of eight does the calls t, t + 8, t + 16, ... of a row
template <int TY, int NC, int KC>
__device__ __forceinline__ void eight_lanes(const uint8_t* row, const Q8* x, int r, int e, float* dst, int width, const uint32_t* grid, int t) {
    using F = Format<TY>;
    float s[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
#pragma unroll
    for (int i = 0; i < KC / 8; ++i) {
        const int k = t + 8 * i;
        const Part w = F::load(row, k, grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float d, f;
            F::apply(w, x + c * KC + k, d, f);
            s[c] = __fmaf_rn(d, f, s[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
        if (t == c) dst[(e + c) * width + r] = s[c];
    }
}

template <int TY, int KC>
__global__ void __launch_bounds__(kThreads, 2) down(Args a) {
    static_assert(KC % 8 == 0, "a row of the second matrix is whole blocks");
    __shared__ uint32_t grid[Format<TY>::kGrid];
    const Plan* p = reinterpret_cast<const Plan*>(a.work);
    const Work at = work_of(a.T, a.K, a.H, a.I);
    const int groups = p->groups, bytes = KC / 8 * Format<TY>::kBlock, r0 = blockIdx.x * kDownRows, r = r0 + (threadIdx.x >> 3), t = threadIdx.x & 7;
    if constexpr (FORMHP_GGUF_OLD_CARD)
        if ((int) blockIdx.y >= groups) return;
    if ((int) blockIdx.y < groups) ahead(a.down + p->slot[blockIdx.y] * a.down_step + r0 * bytes, min(a.H - r0, kDownRows) * bytes);
    stage<TY>(grid);
    grid_wait();
    grid_go();
    if (r >= a.H) return;
    const Q8* hq = reinterpret_cast<const Q8*>(a.work + at.hq);
    float* dst = reinterpret_cast<float*>(a.work + at.d);
    for (int g = blockIdx.y; g < groups; g += gridDim.y) {
        const uint8_t* row = a.down + p->slot[g] * a.down_step + r * bytes;
        for (int e = p->start[g], end = p->start[g + 1]; e < end;) {
            const int n = end - e >= 4 ? 4 : end - e >= 2 ? 2 : 1;
            if (n == 4) eight_lanes<TY, 4, KC>(row, hq + e * KC, r, e, dst, a.H, grid, t);
            else if (n == 2) eight_lanes<TY, 2, KC>(row, hq + e * KC, r, e, dst, a.H, grid, t);
            else eight_lanes<TY, 1, KC>(row, hq + e * KC, r, e, dst, a.H, grid, t);
            e += n;
        }
    }
}

__global__ void __launch_bounds__(kThreads) total(Args a) {
    grid_wait();
    const Plan* p = reinterpret_cast<const Plan*>(a.work);
    const float* d = reinterpret_cast<const float*>(a.work + work_of(a.T, a.K, a.H, a.I).d);
    const int i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= a.T * a.H) return;
    const int t = i / a.H, c = i - t * a.H;
    float s = 0.0f;
    for (int k = t * a.K; k < (t + 1) * a.K; ++k) {
        const int e = p->entry[k];
        if (e >= 0) s = __fmaf_rn(a.w[k], d[e * a.H + c], s);
    }
    s *= a.scale;
    a.out[i] = a.add ? s + a.add[i] : s;
}

}  // namespace formhp_gguf
