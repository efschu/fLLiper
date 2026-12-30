// SPDX-License-Identifier: Apache-2.0
// IQ2_XXS (and the other i-quants') rows of the CPU tier's GGUF experts and the activations' int8 form: Basalt's AVX2 code (third_party/basalt, MIT).

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include "third_party/basalt/compiler.hpp"

namespace basalt::log {
template <class... A> inline void error(const char*, const char*, A...) {}   // (its IQ4_NL entry names it; nothing here calls that one)
}  // namespace basalt::log

namespace basalt::kernels::cpu {   // (its header names the two, the entries above them call them)
void iq256_gu_rows_mode_base(int, int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int);
void iq256_rows_mode_base(int, int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int);
}  // namespace basalt::kernels::cpu

#define BASALT_IQ_VNNI 0
#define BASALT_IQ_BMI2 0
#define BASALT_IQ_EXPORT(name) name##_base
#include "third_party/basalt/iq_avx2_rows.inc"
#include "third_party/basalt/quantize_q8_K_avx2.inc"
