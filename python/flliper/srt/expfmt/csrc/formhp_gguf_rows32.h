// SPDX-License-Identifier: Apache-2.0
// gguf-cpu-1229: rows of IQ1_S / IQ2_XXS with the cards' rounding of the activations (formhp_gguf_rows32.cpp)
#pragma once

#include <cstddef>
#include <cstdint>

namespace formhp_gguf32 {

bool has(int type);
size_t act_bytes(int n);                                                                               // of one token's n values; the address a multiple of 32
void quantize(int type, const float* x, void* dst, int n);                                             // n: a multiple of 256; for rows of this type alone
void rows_base(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1);
void rows_bmi2(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1);

}  // namespace formhp_gguf32
