// Danu (GPL-3.0), 2026-12-08: powf for x > 0, the algorithm and tables of
// Arm's optimized-routines powf (math/scalar/ha/powf.c, Copyright (c)
// 2017-2026 Arm Limited, MIT OR Apache-2.0 WITH LLVM-exception), which is also
// glibc's powf since 2.28, in glibc's FMA variant: every a*b+c below is one
// fused multiply-add, which C and OpenCL both define exactly. Checked equal to
// glibc 2.39 powf(x, 10/3) for every positive normal float x. The constants
// are the same doubles, written as bit patterns so that the file is valid
// C++14, OpenCL C and C.
//
// Why: ACC results move with the last bit of pow(hflow, 10/3), and every C
// library rounds powf a little differently (glibc, Apple, Microsoft, the GPU
// drivers). With this one function the CPU solver gives the same bits on
// Linux, Windows and the OpenCL GPUs, the same bits as stock LISFLOOD-FP 8.3
// built with glibc. It needs doubles; the Metal back end (no doubles) and
// the Apple CPU build keep the platform pow.
//
// Only the path for positive normal x with |y log2 x| < 126 is here; anything
// else (never reached by the ACC face, which calls it with hflow > 0) falls
// back to the platform pow.
#pragma once

#if defined(__OPENCL_VERSION__)
// DANU_NO_FP64 is passed by the host when the device lacks doubles: some
// compilers (Apple's) define cl_khr_fp64 anyway and then treat double as float
#if defined(cl_khr_fp64) && !defined(DANU_NO_FP64)
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define DANU_HAVE_POWF 1
#endif
#define DANU_PW_FN static inline
#define DANU_PW_CONST __constant
#define DANU_PW_U32 uint
#define DANU_PW_U64 ulong
#define DANU_PW_ASU32(f) as_uint(f)
#define DANU_PW_ASF32(u) as_float(u)
#define DANU_PW_ASU64(d) as_ulong(d)
#define DANU_PW_ASF64(u) as_double(u)
#define DANU_PW_FALLBACK(x, y) pow(x, y)
#define DANU_PW_FMA(a, b, c) fma(a, b, c)
#else
#define DANU_HAVE_POWF 1
#include <stdint.h>
#include <string.h>
#include <math.h>
#define DANU_PW_FN static inline
#define DANU_PW_CONST static const
#define DANU_PW_U32 uint32_t
#define DANU_PW_U64 uint64_t
DANU_PW_FN uint32_t danu_pw_asu32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
DANU_PW_FN float danu_pw_asf32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
DANU_PW_FN uint64_t danu_pw_asu64(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
DANU_PW_FN double danu_pw_asf64(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
#define DANU_PW_ASU32(f) danu_pw_asu32(f)
#define DANU_PW_ASF32(u) danu_pw_asf32(u)
#define DANU_PW_ASU64(d) danu_pw_asu64(d)
#define DANU_PW_ASF64(u) danu_pw_asf64(u)
#define DANU_PW_FALLBACK(x, y) powf(x, y)
#define DANU_PW_FMA(a, b, c) fma(a, b, c)
#endif

#ifdef DANU_HAVE_POWF
// log2 table: (invc, logc) pairs, POWF_LOG2_TABLE_BITS 4
DANU_PW_CONST DANU_PW_U64 danu_pw_ltab[32] = {
	0x3ff661ec79f8f3beUL, 0xbfdefec65b963019UL, 0x3ff571ed4aaf883dUL, 0xbfdb0b6832d4fca4UL,
	0x3ff49539f0f010b0UL, 0xbfd7418b0a1fb77bUL, 0x3ff3c995b0b80385UL, 0xbfd39de91a6dcf7bUL,
	0x3ff30d190c8864a5UL, 0xbfd01d9bf3f2b631UL, 0x3ff25e227b0b8ea0UL, 0xbfc97c1d1b3b7af0UL,
	0x3ff1bb4a4a1a343fUL, 0xbfc2f9e393af3c9fUL, 0x3ff12358f08ae5baUL, 0xbfb960cbbf788d5cUL,
	0x3ff0953f419900a7UL, 0xbfaa6f9db6475fceUL, 0x3ff0000000000000UL, 0x0000000000000000UL,
	0x3fee608cfd9a47acUL, 0x3fb338ca9f24f53dUL, 0x3feca4b31f026aa0UL, 0x3fc476a9543891baUL,
	0x3feb2036576afce6UL, 0x3fce840b4ac4e4d2UL, 0x3fe9c2d163a1aa2dUL, 0x3fd40645f0c6651cUL,
	0x3fe886e6037841edUL, 0x3fd88e9c2c1b9ff8UL, 0x3fe767dcf5534862UL, 0x3fdce0a44eb17bccUL
};
DANU_PW_CONST DANU_PW_U64 danu_pw_lpoly[5] = {
	0x3fd27616c9496e0bUL, 0xbfd71969a075c67aUL, 0x3fdec70a6ca7baddUL, 0xbfe7154748bef6c8UL, 0x3ff71547652ab82bUL
};
// exp2 table, EXP2F_TABLE_BITS 5
DANU_PW_CONST DANU_PW_U64 danu_pw_etab[32] = {
	0x3ff0000000000000UL, 0x3fefd9b0d3158574UL, 0x3fefb5586cf9890fUL, 0x3fef9301d0125b51UL,
	0x3fef72b83c7d517bUL, 0x3fef54873168b9aaUL, 0x3fef387a6e756238UL, 0x3fef1e9df51fdee1UL,
	0x3fef06fe0a31b715UL, 0x3feef1a7373aa9cbUL, 0x3feedea64c123422UL, 0x3feece086061892dUL,
	0x3feebfdad5362a27UL, 0x3feeb42b569d4f82UL, 0x3feeab07dd485429UL, 0x3feea47eb03a5585UL,
	0x3feea09e667f3bcdUL, 0x3fee9f75e8ec5f74UL, 0x3feea11473eb0187UL, 0x3feea589994cce13UL,
	0x3feeace5422aa0dbUL, 0x3feeb737b0cdc5e5UL, 0x3feec49182a3f090UL, 0x3feed503b23e255dUL,
	0x3feee89f995ad3adUL, 0x3feeff76f2fb5e47UL, 0x3fef199bdd85529cUL, 0x3fef3720dcef9069UL,
	0x3fef5818dcfba487UL, 0x3fef7c97337b9b5fUL, 0x3fefa4afa2a490daUL, 0x3fefd0765b6e4540UL
};
DANU_PW_CONST DANU_PW_U64 danu_pw_epoly[3] = {
	0x3fac6af84b912394UL, 0x3fcebfce50fac4f3UL, 0x3fe62e42ff0c52d6UL
};
#define DANU_PW_SHIFT 0x42e8000000000000UL /* 0x1.8p+52 / 32 */

DANU_PW_FN float danu_powf(float x, float y)
{
	DANU_PW_U32 ix = DANU_PW_ASU32(x), iy = DANU_PW_ASU32(y);
	// x not a positive normal number, or y zero, infinite or NaN
	if (ix - 0x00800000u >= 0x7f800000u - 0x00800000u || 2u * iy - 1u >= 2u * 0x7f800000u - 1u)
		return DANU_PW_FALLBACK(x, y);

	// log2_inline
	DANU_PW_U32 tmp = ix - 0x3f330000u;
	int i = (int)((tmp >> (23 - 4)) % 16u);
	DANU_PW_U32 top = tmp & 0xff800000u;
	DANU_PW_U32 iz = ix - top;
	int k = (int)top >> 23; /* arithmetic shift */
	double invc = DANU_PW_ASF64(danu_pw_ltab[2 * i]);
	double logc = DANU_PW_ASF64(danu_pw_ltab[2 * i + 1]);
	double z = (double)DANU_PW_ASF32(iz);
	double r = DANU_PW_FMA(z, invc, -1.0);
	double y0 = logc + (double)k;
	double r2 = r * r;
	double yy = DANU_PW_FMA(DANU_PW_ASF64(danu_pw_lpoly[0]), r, DANU_PW_ASF64(danu_pw_lpoly[1]));
	double p = DANU_PW_FMA(DANU_PW_ASF64(danu_pw_lpoly[2]), r, DANU_PW_ASF64(danu_pw_lpoly[3]));
	double r4 = r2 * r2;
	double q = DANU_PW_FMA(DANU_PW_ASF64(danu_pw_lpoly[4]), r, y0);
	q = DANU_PW_FMA(p, r2, q);
	yy = DANU_PW_FMA(yy, r4, q);

	double ylogx = (double)y * yy;
	// |y log2 x| >= 126: over/underflow handling, not needed by ACC
	if (((DANU_PW_ASU64(ylogx) >> 47) & 0xffff) >= (DANU_PW_ASU64(126.0) >> 47))
		return DANU_PW_FALLBACK(x, y);

	// exp2_inline, without the fast round-to-int intrinsics
	double shift = DANU_PW_ASF64(DANU_PW_SHIFT);
	double kd = ylogx + shift;
	DANU_PW_U64 ki = DANU_PW_ASU64(kd);
	kd -= shift;
	double rr = ylogx - kd;
	DANU_PW_U64 t = danu_pw_etab[ki % 32];
	t += ki << (52 - 5);
	double s = DANU_PW_ASF64(t);
	double zz = DANU_PW_FMA(DANU_PW_ASF64(danu_pw_epoly[0]), rr, DANU_PW_ASF64(danu_pw_epoly[1]));
	double rr2 = rr * rr;
	double e = DANU_PW_FMA(DANU_PW_ASF64(danu_pw_epoly[2]), rr, 1.0);
	e = DANU_PW_FMA(zz, rr2, e);
	e = e * s;
	return (float)e;
}
#endif // DANU_HAVE_POWF
