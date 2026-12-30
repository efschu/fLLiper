// SPDX-License-Identifier: Apache-2.0
// Whole matrices of IQ1_S / IQ2_XXS blocks as fp16, turned: [values in][rows out], the way ExLlamaV3's products (exl3_recon.add_experts) read an expert. For the large pieces of a prompt, where an expert has a hundred rows and more:
// unpacked once and multiplied on the tensor cores. The formats' arithmetic is llama.cpp's (MIT, licenses/ggml-MIT.txt), dequantize_row_iq1_s / _iq2_xxs of ggml-quants.c; the launch is ours.
// A block of the grid does 32 rows of one block column: a warp an octet of values, a lane a row, so that every store of a warp is 64 bytes in one piece.
#pragma once

#include "formhp_gguf_routed.cuh"

namespace formhp_gguf {

struct Unpack {
    const uint8_t* const* first;                                 // on the card: the first row of each matrix
    uint16_t* out;                                               // [matrices, in, rows] fp16
    int32_t matrices, rows, in, type;                            // rows a multiple of 32, in one of 256
};

template <int TY>
__global__ void __launch_bounds__(kThreads) unpack(Unpack a) {
    const int r = blockIdx.x * 32 + (threadIdx.x & 31), bytes = a.in / 256 * Format<TY>::kBlock;
    const uint8_t* b = a.first[blockIdx.z] + (int64_t) r * bytes + blockIdx.y * Format<TY>::kBlock;
    uint16_t* out = a.out + (int64_t) blockIdx.z * a.in * a.rows + r;
    const float d = half_at(b);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int o = (threadIdx.x >> 5) + 8 * i, k = o >> 2, p = o & 3;          // octet o = part p of call k
        float v[8];
        if constexpr (TY == 19) {
            const uint32_t q = __ldg(b + 2 + o), qh = __ldg(reinterpret_cast<const unsigned short*>(b + 34 + 2 * k));
            const uint32_t g = Format<19>::table()[q | (((qh >> 3 * p) & 7u) << 8)];                  // eight times 0, 1 or 2: values 0..3 in the low halves of the bytes
            const float s = d * (float) (((qh >> 11) & 0x0Eu) + 1u), first = (qh & 0x8000u ? -IQ1S_DELTA : IQ1S_DELTA) - 1.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = s * ((float) ((g >> (8 * (j & 3) + (j & 4))) & 0xfu) + first);
        } else {
            const uint8_t* c = b + 2 + 8 * k;
            const uint32_t aux = (uint32_t) __ldg(reinterpret_cast<const unsigned short*>(c + 4)) | (uint32_t) __ldg(reinterpret_cast<const unsigned short*>(c + 6)) << 16;
            const uint32_t* g = Format<16>::table() + 2 * (uint32_t) __ldg(c + p);
            const uint32_t seven = (aux >> 7 * p) & 0x7fu, sign = seven | (uint32_t) (__popc(seven) & 1) << 7;
            const float s = d * (0.5f + (float) (aux >> 28)) * 0.25f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float m = s * (float) ((g[j >> 2] >> 8 * (j & 3)) & 0xffu);
                v[j] = (sign >> j) & 1u ? -m : m;
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) out[(int64_t) (blockIdx.y * 256 + 8 * o + j) * a.rows] = to_half(v[j]);
    }
}

}  // namespace formhp_gguf
