// SPDX-License-Identifier: Apache-2.0
// gguf-cpu16-1229: rows of IQ1_S / IQ2_XXS with 16-bit activations, for a prompt's experts on the processor (formhp_gguf_rows16.cpp)
#pragma once

#include <cstddef>
#include <cstdint>

namespace formhp_gguf16 {

bool has(int type);
size_t act_bytes(int n);                                                                               // of one token's n values; the address a multiple of 32
void quantize(const float* x, void* dst, int n);                                                       // n: a multiple of 256; for rows of either type
void rows_base(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1);
void rows_bmi2(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1);

}  // namespace formhp_gguf16
