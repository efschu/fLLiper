// SPDX-License-Identifier: Apache-2.0
//
// formhp_ds41_markov.cuh -- one step of the drafter's head of DeepSeek-V4.1 (models/deepseek_v41_markov.py): the likeliest token behind one that is known.
//
// The head says a value for every token of the vocabulary; what the token in front has to say comes on top: its row of one table (V x R) times the other. The largest sum is the draft, and the next step begins with it: five times a
// round, one behind the other. As three launches of torch (the product, the sum, the search) a step was 72 us on an RTX 5090, 47 of them reading the 66 MB of the table, 19 for the search of 129 280 values. Here a warp takes the
// table row by row, 32 threads eight values each, adds up, adds the head's value and keeps its best; nothing is written in between.
//
// Adapted from nothing: the largest value of a grid by a 64-bit atomic is an old trick (the value's bits so turned that they go up as it does, the token upside down below them, so that of two alike the first one wins), and whoever
// comes last, by a counter, hands the answer on and leaves both words as he found them, at 0: the launch stands in a recording and is run again.
//
// DRAWN. With a temperature T a token is drawn out of softmax(sums / T): the largest of sum + T g, g = -log(-log(1 - u)) of a number u of its own for every token (Gumbel). The numbers are a function of the token and of a key: the
// round's count, the conversation, the place in the draft, and the server's own start (the counter-based generator "squares" of B. Widynski, arXiv 2004.06278: five rounds of a 64-bit square; public domain). The sums themselves
// are written down: whoever takes the draft has to know what it was drawn from. T = 0 is the likeliest token, as without all this.
#pragma once

namespace formhp_ds41_markov {
constexpr int kThreads = 128, kWarps = kThreads / 32, kRank = 256, kRows = 128, kUnroll = 4;      // rows a block, rows a warp has on their way at once
constexpr int kMost = 4;                                                                          // conversations a launch

struct Step {
    const uint16_t* front;  // V x kRank: a row for the token in front
    const uint16_t* table;  // V x kRank: a row for every token that may follow
    const float* head;      // conversation c: V values from head + c * step
    const int64_t* prev;    // n: the tokens in front
    int64_t* out;           // n: the likeliest behind them
    formhp_u64* best;       // n, 0 between launches
    int32_t* done;          // 1, 0 between launches
    const float* want;      // a temperature for every conversation there may be; null = the likeliest token, and nothing below is touched
    float* rows;            // draft d = whose[c] * block + place: its sums, V values from rows + d * V
    float* heat;            // .. and the temperature it was drawn with, heat[d]
    const int64_t* whose;   // n
    int64_t* count;         // 1: goes up by one behind the last of a run's drafts
    int64_t step, seed;
    int32_t V, n, front_bf16, table_bf16, block, place;
};

__host__ __device__ inline bool refuses(const Step* a) {
    return !a || !a->front || !a->table || !a->head || !a->prev || !a->out || !a->best || !a->done || a->V < 1 || a->V % kRows || a->n < 1 || a->n > kMost || a->step < 0 ||
           (reinterpret_cast<uintptr_t>(a->table) & 15u) || (reinterpret_cast<uintptr_t>(a->front) & 15u) ||
           (a->want && (!a->rows || !a->heat || !a->whose || !a->count || a->block < 1 || a->place < 0 || a->place >= a->block));
}

__host__ __device__ inline uint32_t squares(formhp_u64 ctr, formhp_u64 key) {
    formhp_u64 x = ctr * key;
    const formhp_u64 y = x, z = y + key;
    x = x * x + y; x = (x >> 32) | (x << 32);
    x = x * x + z; x = (x >> 32) | (x << 32);
    x = x * x + y; x = (x >> 32) | (x << 32);
    return (uint32_t) ((x * x + z) >> 32);
}

// a key of its own for every draft: the digits of `seed` stirred by which one it is (splitmix64), odd
__host__ __device__ inline formhp_u64 key_of(formhp_u64 seed, formhp_u64 count, formhp_u64 draft) {
    formhp_u64 z = seed + count * 0x9e3779b97f4a7c15ull + draft * 0xd1342543de82ef95ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (z ^ (z >> 31)) | 1ull;
}

// -log(-log(1 - u)), u in the middle of one of 2^32 parts of (0, 1): the small ones, whose tokens win, keep all their digits, and the last 2^-24 are one number (they would be 1, and the noise without an end)
__host__ __device__ inline float gumbel(uint32_t r) { return -logf(-log1pf(-fminf(((float) r + 0.5f) * 2.3283064365386963e-10f, 0.99999994f))); }

// goes up as v does; no number is below every number
__device__ __forceinline__ uint32_t rising(float v) {
    const uint32_t b = __float_as_uint(v);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0u;
    return b & 0x80000000u ? ~b : b | 0x80000000u;
}

template <bool B>
__device__ __forceinline__ float value(uint32_t half) { return B ? __uint_as_float(half << 16) : half_value((uint16_t) half); }

template <bool B>
__device__ __forceinline__ void eight(const uint4& u, float* v) {
    v[0] = value<B>(u.x & 0xffffu), v[1] = value<B>(u.x >> 16), v[2] = value<B>(u.y & 0xffffu), v[3] = value<B>(u.y >> 16);
    v[4] = value<B>(u.z & 0xffffu), v[5] = value<B>(u.z >> 16), v[6] = value<B>(u.w & 0xffffu), v[7] = value<B>(u.w >> 16);
}

__device__ __forceinline__ float all_lanes(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int N, bool FB, bool TB, bool D>
__global__ void __launch_bounds__(kThreads) steps(Step a) {
    __shared__ formhp_u64 seen[kWarps][N];
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float v[N][8];
#pragma unroll
    for (int c = 0; c < N; ++c) eight<FB>(reinterpret_cast<const uint4*>(a.front + a.prev[c] * kRank)[lane], v[c]);
    formhp_u64 mine[N];
#pragma unroll
    for (int c = 0; c < N; ++c) mine[c] = 0;
    const int first = (int) blockIdx.x * kRows + warp * (kRows / kWarps);
    static_assert(kRows / kWarps == 32, "a lane keeps one row's sum");
    float own[N];
#pragma unroll
    for (int c = 0; c < N; ++c) own[c] = 0.0f;
    for (int r = first; r < first + kRows / kWarps; r += kUnroll) {
        uint4 u[kUnroll];
#pragma unroll
        for (int k = 0; k < kUnroll; ++k) u[k] = reinterpret_cast<const uint4*>(a.table + (size_t) (r + k) * kRank)[lane];
#pragma unroll
        for (int k = 0; k < kUnroll; ++k) {
            float w[8];
            eight<TB>(u[k], w);
#pragma unroll
            for (int c = 0; c < N; ++c) {
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) s = fmaf(w[i], v[c][i], s);
                s = all_lanes(s) + a.head[c * a.step + r + k];
                if (D) {
                    if (r + k - first == lane) own[c] = s;
                    continue;
                }
                const formhp_u64 x = ((formhp_u64) rising(s) << 32) | (0xffffffffu - (uint32_t) (r + k));
                if (x > mine[c]) mine[c] = x;
            }
        }
    }
    if (D) {
        const int row = first + lane;
#pragma unroll
        for (int c = 0; c < N; ++c) {
            const formhp_u64 draft = (formhp_u64) (a.whose[c] * a.block + a.place);
            const float T = a.want[a.whose[c]];
            a.rows[(size_t) draft * a.V + row] = own[c];
            float s = own[c];
            if (T > 0.0f) s = fmaf(T, gumbel(squares((formhp_u64) row, key_of((formhp_u64) a.seed, (formhp_u64) a.count[0], draft))), s);
            const uint32_t up = rising(s);
            uint32_t top = up;
#pragma unroll
            for (int o = 16; o; o >>= 1) { const uint32_t y = __shfl_xor_sync(0xffffffffu, top, o); top = y > top ? y : top; }
            uint32_t at = up == top ? 0xffffffffu - (uint32_t) row : 0u;                      // (of two alike the first)
#pragma unroll
            for (int o = 16; o; o >>= 1) { const uint32_t y = __shfl_xor_sync(0xffffffffu, at, o); at = y > at ? y : at; }
            mine[c] = ((formhp_u64) top << 32) | at;
        }
    }
    if (lane == 0)
#pragma unroll
        for (int c = 0; c < N; ++c) seen[warp][c] = mine[c];
    __syncthreads();
    if (tid) return;
#pragma unroll
    for (int c = 0; c < N; ++c) {
        formhp_u64 x = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) x = seen[w][c] > x ? seen[w][c] : x;
        atomicMax(a.best + c, x);
    }
    __threadfence();                                         // (everybody's best is in before he is counted)
    if (atomicAdd(a.done, 1) != a.V / kRows - 1) return;
    __threadfence();
#pragma unroll
    for (int c = 0; c < N; ++c) {
        a.out[c] = (int64_t) (0xffffffffu - (uint32_t) (atomicExch(a.best + c, (formhp_u64) 0) & 0xffffffffu));
        if (D) a.heat[a.whose[c] * a.block + a.place] = a.want[a.whose[c]];
    }
    if (D && a.place == a.block - 1) a.count[0] += 1;        // (every other block has read it)
    atomicExch(a.done, 0);
}
}  // namespace formhp_ds41_markov
