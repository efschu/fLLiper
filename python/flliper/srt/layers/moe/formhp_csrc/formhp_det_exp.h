// SPDX-License-Identifier: Apache-2.0
// formhp-zca16-1029 (Q1 MUSS 1 on 1131d9447): ONE expf for every place that computes the CPU tier's SwiGLU -- the AVX2 door
// (layers/moe/csrc/formhp_nvfp4_avx2.cpp), the zero-copy assist on the 5090 and the 3080s (formhp_zc_kernels.cu through
// formhp_zc_math.cuh) and its host build (formhp_zc_sim.cpp). Before: the door and the host build called glibc expf, the device
// (float) exp((double) x) -- 6.3e-4 of the inputs differ by an ulp, under W4A16 the unrounded SwiGLU h carries it into the down
// projection, and the ZC self-test's eq >= 0.999 tore in 12 of 20 seeds (Q1 review, /tmp/q1rev/simcmp.py).
//
// Why this gives the same bits on the CPU and on both GPUs: it is built from operations IEEE 754 rounds exactly the same everywhere
// (fmaf, a float multiply, rintf with ties-to-even, integer bit construction of 2^n) -- no library call, no table, no contraction
// left to the compiler (every multiply-add is an explicit fmaf; the one free multiply x * log2e feeds rintf, the scaling multiply by
// 2^n is exact for every normal result). Inputs below -87.33654 (exp < FLT_MIN) return +0.0f, above 88.72283 +inf, NaN itself.
// Accuracy: Cephes expf polynomial on [-ln2/2, ln2/2] with a two-part ln2 (max ~1 ulp against the correctly rounded result).
//
// Fremdprojekte: the range reduction and polynomial are Cephes expf (Stephen L. Moshier, the "Cephes Math Library", free; the same
// coefficients as SSE/AVX expf ports such as sse_mathfun, zlib licence) -- coefficients taken over, code written here; SLEEF / CORE-MATH
// (Q1's suggestion) would bring a dependency for one function.
#pragma once

#include <stdint.h>

#if defined(__CUDACC__)
#define FORMHP_DET_HD __host__ __device__ __forceinline__
#include <math.h>
#include <string.h>
#define FORMHP_DET_FMA(a, b, c) fmaf((a), (b), (c))
#define FORMHP_DET_RINT(x) rintf(x)
#else
#define FORMHP_DET_HD static inline
#include <cmath>
#include <cstring>
#define FORMHP_DET_FMA(a, b, c) std::fmaf((a), (b), (c))
#define FORMHP_DET_RINT(x) std::rint(x)
#endif

FORMHP_DET_HD float formhp_det_bits_float(uint32_t u)
{
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f;
    memcpy(&f, &u, 4);
    return f;
#endif
}

FORMHP_DET_HD float formhp_det_expf(float x)
{
    if (!(x == x)) return x;                                   // NaN: itself
    if (x > 88.72283935546875f) return formhp_det_bits_float(0x7f800000u);   // +inf
    if (x < -87.33654022216797f) return 0.0f;                  // below FLT_MIN: +0
    const float n = FORMHP_DET_RINT(x * 1.44269504088896341f); // the free multiply feeds rint only
    float r = FORMHP_DET_FMA(-n, 0.693359375f, x);             // ln2 high part (exact in a few bits)
    r = FORMHP_DET_FMA(-n, -2.12194440e-4f, r);                // ln2 low part
    float p = 1.9875691500e-4f;
    p = FORMHP_DET_FMA(p, r, 1.3981999507e-3f);
    p = FORMHP_DET_FMA(p, r, 8.3334519073e-3f);
    p = FORMHP_DET_FMA(p, r, 4.1665795894e-2f);
    p = FORMHP_DET_FMA(p, r, 1.6666665459e-1f);
    p = FORMHP_DET_FMA(p, r, 5.0000001201e-1f);
    const float r2 = r * r;                                    // feeds an fmaf operand: not contractible
    float y = FORMHP_DET_FMA(p, r2, r);
    y = y + 1.0f;                                              // y in [0.70, 1.42]
    int ni = (int) n;                                          // -126 .. 128
    if (ni > 127) {                                            // 2^128 is not a float: two exact steps
        y = y * 2.0f;
        ni -= 1;
    }
    if (ni < -126) ni = -126;                                  // unreachable after the range check, kept for safety
    return y * formhp_det_bits_float((uint32_t) (ni + 127) << 23);   // exact for every normal result
}
