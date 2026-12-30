/* SPDX-License-Identifier: Apache-2.0
 * crc32c (Castagnoli) for the C helpers of this directory: the SSE4.2 instruction where the CPU has it, slicing-by-8 otherwise. One text for l3d.c (formhp_l3d's pages) and pageio.c (the file backend's pages); both
 * loaders put it into the name of the library they build, so a change here never runs an old one. 7.5 to 8.3 GB/s a core with the instruction.
 *
 * Fremdprojekte: the tables' polynomial 0x82F63B78 is public (RFC 3720), slicing-by-8 as in many implementations; written for l3d.c. */
#ifndef FLLIPER_CRC32C_H
#define FLLIPER_CRC32C_H
#include <pthread.h>
#include <stdint.h>
#include <string.h>

static uint32_t crc_tab[8][256];
static int crc_ready = 0;
static pthread_once_t crc_once = PTHREAD_ONCE_INIT;

static void crc_init(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = (c & 1) ? (c >> 1) ^ 0x82F63B78u : (c >> 1);
        crc_tab[0][i] = c;
    }
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = crc_tab[0][i];
        for (int t = 1; t < 8; t++) {
            c = crc_tab[0][c & 0xff] ^ (c >> 8);
            crc_tab[t][i] = c;
        }
    }
    crc_ready = 1;
}

#if defined(__x86_64__)
__attribute__((target("sse4.2"))) static uint32_t crc_hw(const uint8_t *p, int64_t n, uint32_t c) {
    uint64_t c64 = c;
    while (n >= 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        c64 = __builtin_ia32_crc32di(c64, v);
        p += 8;
        n -= 8;
    }
    uint32_t c32 = (uint32_t)c64;
    while (n-- > 0) c32 = __builtin_ia32_crc32qi(c32, *p++);
    return c32;
}
#endif

static uint32_t crc_sw(const uint8_t *p, int64_t n, uint32_t c) {
    while (n >= 8) {
        uint32_t lo, hi;
        memcpy(&lo, p, 4);
        memcpy(&hi, p + 4, 4);
        lo ^= c;
        c = crc_tab[7][lo & 0xff] ^ crc_tab[6][(lo >> 8) & 0xff] ^ crc_tab[5][(lo >> 16) & 0xff] ^ crc_tab[4][lo >> 24] ^
            crc_tab[3][hi & 0xff] ^ crc_tab[2][(hi >> 8) & 0xff] ^ crc_tab[1][(hi >> 16) & 0xff] ^ crc_tab[0][hi >> 24];
        p += 8;
        n -= 8;
    }
    while (n-- > 0) c = crc_tab[0][(c ^ *p++) & 0xff] ^ (c >> 8);
    return c;
}

/* crc32c of n bytes, continuing ``crc`` (0 to start); the usual pre/post inversion is inside. */
static inline uint32_t crc32c_of(const uint8_t *p, int64_t n, uint32_t crc) {
    pthread_once(&crc_once, crc_init);
    uint32_t c = ~crc;
#if defined(__x86_64__)
    if (__builtin_cpu_supports("sse4.2")) return ~crc_hw(p, n, c);
#endif
    return ~crc_sw(p, n, c);
}

/* 1 = the hardware path is used */
static inline int32_t crc32c_hw(void) {
#if defined(__x86_64__)
    return __builtin_cpu_supports("sse4.2") ? 1 : 0;
#else
    return 0;
#endif
}

#endif
