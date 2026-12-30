// SPDX-License-Identifier: Apache-2.0
// formhp-expfmt-gguf-1030: the few ggml symbols the vendored quant sources (ggml_vendor/src/ggml-quants.c, ggml-cpu/quants.c,
// ggml-cpu/arch/x86/quants.c, ggml-cpu/vec.cpp) reference from ggml.c / ggml-cpu.c, which are NOT vendored (they are the graph
// runtime, not arithmetic). Every body below is ggml's own behaviour for the CPU types: the fp16 / e8m0 / ue4m3 tables are filled
// exactly as ggml_cpu_init() fills them (ggml-cpu.c), the type geometry is gguf's block table.
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#include "ggml.h"
#include "ggml-impl.h"

float ggml_table_f32_f16[1 << 16];
float ggml_table_f32_e8m0_half[1 << 8];
float ggml_table_f32_ue4m3[1 << 8];

static int g_tables_ready = 0;

void formhp_ggml_init_tables(void) {   // ggml_cpu_init()'s table loop, verbatim arithmetic
    if (g_tables_ready) return;
    for (int i = 0; i < (1 << 16); ++i) {
        union { uint16_t u16; ggml_fp16_t fp16; } u = {(uint16_t) i};
        ggml_table_f32_f16[i] = GGML_COMPUTE_FP16_TO_FP32(u.fp16);
    }
    for (int i = 0; i < (1 << 8); ++i) ggml_table_f32_e8m0_half[i] = GGML_E8M0_TO_FP32_HALF(i);
    for (int i = 0; i < (1 << 8); ++i) ggml_table_f32_ue4m3[i] = ggml_ue4m3_to_fp32((uint8_t) i);
    g_tables_ready = 1;
}

__attribute__((constructor)) static void formhp_ggml_glue_ctor(void) { formhp_ggml_init_tables(); }

void ggml_abort(const char * file, int line, const char * fmt, ...) {
    fprintf(stderr, "formhp_gguf_cpu: ggml abort at %s:%d: ", file, line);
    va_list args;
    va_start(args, fmt);
    vfprintf(stderr, fmt, args);
    va_end(args);
    fprintf(stderr, "\n");
    abort();
}

// gguf block geometry of the types the vendored sources ask about (ggml.c type_traits: blck_size, type_size)
static int blck(enum ggml_type t) {
    switch ((int) t) {
        case 0: case 1: case 24: case 25: case 26: case 27: case 28: case 30: return 1;
        case 2: case 3: case 6: case 7: case 8: case 9: case 20: case 39: return 32;
        case 40: return 64;
        case 41: case 42: return 128;
        default: return 256;
    }
}

static size_t tsize(enum ggml_type t) {
    switch ((int) t) {
        case 0: return 4; case 1: return 2; case 2: return 18; case 3: return 20; case 6: return 22; case 7: return 24;
        case 8: return 34; case 9: return 36; case 10: return 84; case 11: return 110; case 12: return 144; case 13: return 176;
        case 14: return 210; case 15: return 292; case 16: return 66; case 17: return 74; case 18: return 98; case 19: return 50;
        case 20: return 18; case 21: return 110; case 22: return 82; case 23: return 136; case 24: return 1; case 25: return 2;
        case 26: return 4; case 27: return 8; case 28: return 8; case 29: return 56; case 30: return 2; case 34: return 54;
        case 35: return 66; case 39: return 17; case 40: return 36; case 41: return 18; case 42: return 34;
        default: return 0;
    }
}

int64_t ggml_blck_size(enum ggml_type type) { return blck(type); }
size_t ggml_type_size(enum ggml_type type) { return tsize(type); }
size_t ggml_row_size(enum ggml_type type, int64_t ne) { return tsize(type) * (size_t) (ne / blck(type)); }
const char * ggml_type_name(enum ggml_type type) {
    static char buf[16];
    snprintf(buf, sizeof buf, "type%d", (int) type);
    return buf;
}
