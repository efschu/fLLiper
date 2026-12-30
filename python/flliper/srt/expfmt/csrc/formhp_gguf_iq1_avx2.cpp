// SPDX-License-Identifier: Apache-2.0
// IQ1_S and IQ1_M rows of the CPU tier's GGUF experts: Basalt's AVX2 rows (third_party/basalt, MIT), a file of their own as there (both .inc files name their helpers alike). Built twice (kernel_impl/gguf_cpu.py): without BMI2,
// and with it (FGGUF_BMI2: the four grid indices by two `pdep`); formhp_gguf_cpu.cpp takes the second where the processor's `pdep` is no microcode.

#include <immintrin.h>

#include <cstring>

#include "ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_C        // (the 2048-entry grid of the 1-bit types is in the header for C alone)
#include "ggml-common.h"

#include "third_party/basalt/compiler.hpp"

#define BASALT_IQ1_VNNI 0
#ifdef FGGUF_BMI2
#define BASALT_IQ1_BMI2 1
#define BASALT_IQ1_EXPORT(name) name##_bmi2
#else
#define BASALT_IQ1_BMI2 0
#define BASALT_IQ1_EXPORT(name) name##_base
#endif
#include "third_party/basalt/iq1_avx2_rows.inc"
