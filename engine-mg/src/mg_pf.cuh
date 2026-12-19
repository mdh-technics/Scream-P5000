// mg_pf.cuh (20 Dec 2026): engine-mg's prompt-reading product, a chunk of tokens through a Q4_K matrix at once. Taken from engine-q4e's
// q4e_pf.cuh (4-5 Dec 2026: k_gemm, the Q4_K unit decoder, fold), unchanged in substance, for one dense Q4_K problem (DenseK):
// a block decodes its tile of weights to f16 in shared memory once a k-step of 64 columns (d sc q - dmin m, one rounding) and
// multiplies it with every token of its tile with HFMA2 (twice the f32 rate on sm_60). A lane keeps RL rows x TL tokens of sums
// in f16 for 64 columns (32 products a half), then folds them into f32. Tokens come as f16. The answers are close to the one-token
// path's (f32 throughout), not identical: q4e's and engine-m5n's prompt paths are judged the same way (KL against one token at a time).
#pragma once
#include <cublas_v2.h>

#include <algorithm>
#include <stdexcept>

#include "mg_kern.cuh"

namespace mg {

constexpr int KS = 64;   // columns a k-step: 8 uint4 of f16 a row of a tile

__device__ __forceinline__ half2 u2h(uint32_t u) {
    half2 h;
    memcpy(&h, &u, 4);
    return h;
}
__device__ __forceinline__ uint32_t h2u(half2 h) {
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}
__device__ __forceinline__ half2 dupf(float f) {
    const __half h = __float2half_rn(f);
    return __halves2half2(h, h);
}
// bytes 0, 1 (sel 0x4140) or 2, 3 (sel 0x4342) of w as the f16 pair 1024 + byte (exact)
__device__ __forceinline__ half2 b2h(uint32_t w, uint32_t sel) { return u2h(__byte_perm(w, 0x64646464u, sel)); }
// a tile's rows of 8 uint4, the columns turned by the row. SWZ 1 (20 Dec): turned by row + row / 8 as well: the MAC's weight
// loads (a quarter-warp reads rows 8 ni + r, ni = 0..7) fall on ONE bank group with row alone. Measured 20 Dec: -DMG_SWZ=1 is
// SLOWER (277 vs 347 tok/s, the same bits), so the default stays q4e's (0)
#ifndef MG_SWZ
#define MG_SWZ 0
#endif
__device__ __forceinline__ int swz(int row, int cu) { return row * 8 + ((cu + row + (MG_SWZ ? (row >> 3) : 0)) & 7); }

// A unit is one row's 32 values of a k-step: columns 16 h .. 16 h + 15 and 32 + 16 h .. 32 + 16 h + 15 of the 64 (h = 0, 1), decoded to
// 4 uint4 of f16: out[0], out[1] the first 16 columns, out[2], out[3] the second 16. Q4_K: the k-step is quarter j = (k0 / 64) % 4
// of superblock k0 / 256
struct Raw {
    uint4 a, c;
};
__device__ __forceinline__ void q4k_load(const uint8_t* __restrict__ row, int k0, int h, Raw& r) {
    const uint8_t* b = row + (size_t) (k0 >> 8) * QB;
    const int j = (k0 >> 6) & 3;
    r.c = __ldg((const uint4*) b);   // d, dmin, the 12 scale bytes
    r.a = __ldg((const uint4*) (b + 16 + 32 * j + 16 * h));
}
__device__ __forceinline__ void q4k_dec(const Raw& r, int k0, uint4* out) {
    const uint32_t wa[4] = {r.a.x, r.a.y, r.a.z, r.a.w};
    const int j = (k0 >> 6) & 3;
    int sc0, m0, sc1, m1;
    q4k_scales(r.c, j, sc0, m0, sc1, m1);
    __half_raw dr, mr;
    dr.x = (unsigned short) (r.c.x & 0xFFFFu);
    mr.x = (unsigned short) (r.c.x >> 16);
    const float d = __half2float(__half(dr)), dm = __half2float(__half(mr));
    const half2 a0 = dupf(d * (float) sc0), b0 = dupf(-dm * (float) m0), a1 = dupf(d * (float) sc1), b1 = dupf(-dm * (float) m1);
    const half2 o = u2h(0x64006400u);
    uint32_t lo[4], hi[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        lo[k] = wa[k] & 0x0F0F0F0Fu;
        hi[k] = (wa[k] >> 4) & 0x0F0F0F0Fu;
    }
    auto cv = [&](uint32_t v, half2 a, half2 b, uint32_t sel) { return h2u(__hfma2(__hsub2(b2h(v, sel), o), a, b)); };
    out[0] = make_uint4(cv(lo[0], a0, b0, 0x4140u), cv(lo[0], a0, b0, 0x4342u), cv(lo[1], a0, b0, 0x4140u), cv(lo[1], a0, b0, 0x4342u));
    out[1] = make_uint4(cv(lo[2], a0, b0, 0x4140u), cv(lo[2], a0, b0, 0x4342u), cv(lo[3], a0, b0, 0x4140u), cv(lo[3], a0, b0, 0x4342u));
    out[2] = make_uint4(cv(hi[0], a1, b1, 0x4140u), cv(hi[0], a1, b1, 0x4342u), cv(hi[1], a1, b1, 0x4140u), cv(hi[1], a1, b1, 0x4342u));
    out[3] = make_uint4(cv(hi[2], a1, b1, 0x4140u), cv(hi[2], a1, b1, 0x4342u), cv(hi[3], a1, b1, 0x4140u), cv(hi[3], a1, b1, 0x4342u));
}

// the f16 sums go to f32 every 64 columns. PR (20 Dec, q4e's FOLD 2): rows r and r + 1 are first added in f16 (each row's two halves
// into one f16 sum) and converted as one pair: half the f16 -> f32 conversions (quarter rate on sm_60), one more f16 rounding
template <int TL, int RL, int PR = 0>
__device__ __forceinline__ void fold(half2 (&a)[TL][RL], float (&s)[TL][RL]) {
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        if constexpr (PR) {
#pragma unroll
            for (int r = 0; r < RL; r += 2) {
                const float2 f = __half22float2(__hadd2(__lows2half2(a[i][r], a[i][r + 1]), __highs2half2(a[i][r], a[i][r + 1])));
                s[i][r] += f.x;
                s[i][r + 1] += f.y;
                a[i][r] = a[i][r + 1] = u2h(0u);
            }
        } else {
#pragma unroll
            for (int r = 0; r < RL; ++r) {
                const float2 f = __half22float2(a[i][r]);
                s[i][r] += f.x + f.y;
                a[i][r] = u2h(0u);
            }
        }
    }
}

#if MG_F32
// f32 Q4_K unit for sm_61 (k_gemm32): the nibble bytes go straight into the mantissa of 2^23 (no I2F), then the scale and
// offset in f32. o[0..15] the step's columns 16 h .. 16 h + 15 (sub-block 2 j), o[16..31] columns 32 + 16 h .. (2 j + 1).
__device__ __forceinline__ float t32_byte(uint32_t w, int k) {
    return __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7540u | (uint32_t) k)) - 8388608.f;
}
__device__ __forceinline__ void q4k_dec32(const Raw& r, int k0, float (&o)[32]) {
    const uint32_t wa[4] = {r.a.x, r.a.y, r.a.z, r.a.w};
    const int j = (k0 >> 6) & 3;
    int sc0, m0, sc1, m1;
    q4k_scales(r.c, j, sc0, m0, sc1, m1);
    __half_raw dr, mr;
    dr.x = (unsigned short) (r.c.x & 0xFFFFu);
    mr.x = (unsigned short) (r.c.x >> 16);
    const float d = __half2float(__half(dr)), dm = __half2float(__half(mr));
    const float a0 = d * (float) sc0, b0 = -dm * (float) m0, a1 = d * (float) sc1, b1 = -dm * (float) m1;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t lo = wa[k] & 0x0F0F0F0Fu, hi = (wa[k] >> 4) & 0x0F0F0F0Fu;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            o[4 * k + b] = fmaf(t32_byte(lo, b), a0, b0);
            o[16 + 4 * k + b] = fmaf(t32_byte(hi, b), a1, b1);
        }
    }
}
#endif

// Y[t][r] = W[r] . X[t] for the Q4_K rows 0..M-1 of W (nb superblocks a row), X: T rows of K f16 (ldx apart), Y: f32 rows ldy apart.
// Blocks (row tiles, token tiles)
template <bool IL = false>
struct DenseKT {   // IL (21 Dec): the rows interleaved in groups of 32 (mg_lr.cuh, IL32)
    const uint8_t* W;
    int M, K, nb;
    const __half* X;
    int ldx, T;
    float* Y;
    int ldy;
    struct Tile {
        int r0, t0, nt;
    };
    template <int BM, int BT>
    __device__ bool setup(Tile& c) const {
        c.r0 = blockIdx.x * BM;
        c.t0 = blockIdx.y * BT;
        c.nt = min(BT, T - c.t0);
        return c.nt > 0;
    }
    __device__ void wload(const Tile& c, int lr, int h, int k0, Raw& r) const {
        const int row = min(c.r0 + lr, M - 1);
        if (IL) {
            const uint4* p = (const uint4*) W + (((size_t) (row >> 5) * nb + (k0 >> 8)) * 9) * 32 + (row & 31);
            r.c = __ldg(p);
            r.a = __ldg(p + 32 * (1 + 2 * ((k0 >> 6) & 3) + h));
        } else {
            q4k_load(W + (size_t) row * nb * QB, k0, h, r);
        }
    }
    __device__ void wdec(const Tile&, const Raw& r, int k0, int, uint4* o) const { q4k_dec(r, k0, o); }
#if MG_F32
    __device__ bool idle(const Tile&, int) const { return false; }
    __device__ int cc0(const Tile& c, int lr0) const { return ((c.r0 + lr0) >> 3) & 15; }
    __device__ void wdec32(const Tile&, const Raw& r, int k0, int, float (&o)[32]) const { q4k_dec32(r, k0, o); }
#endif
    __device__ const uint4* xrow(const Tile& c, int tl) const { return tl < c.nt ? (const uint4*) (X + (size_t) (c.t0 + tl) * ldx) : nullptr; }
    template <int TL, int RL>
    __device__ void epi(const Tile& c, int tl0, int lr0, const float (&s)[TL][RL]) const {
#pragma unroll
        for (int i = 0; i < TL; ++i) {
            if (tl0 + i >= c.nt) break;
            float* y = Y + (size_t) (c.t0 + tl0 + i) * ldy + c.r0 + lr0;
            if (RL == 8 && c.r0 + lr0 + 7 < M && (ldy & 3) == 0) {
                *(float4*) y = make_float4(s[i][0], s[i][1], s[i][2], s[i][3]);
                *(float4*) (y + 4) = make_float4(s[i][4], s[i][5], s[i][6], s[i][7]);
            } else {
#pragma unroll
                for (int r = 0; r < RL; ++r)
                    if (c.r0 + lr0 + r < M) y[r] = s[i][r];
            }
        }
    }
};
using DenseK = DenseKT<false>;
inline bool g_il = !(std::getenv("MG_LR") && std::atoi(std::getenv("MG_LR")) == 0);   // MG_LR=0: ggml's row order, k_mv16 for one token

// The tiled product (q4e's k_gemm with Q4E_PF_ROT = Q4E_PF_EARLY = 1). NT threads: RG row groups of RL rows (BM = RG RL weight rows)
// x NT / RG token groups of TL tokens (BT tokens). A k-step: the block decodes BM x 64 weights and stages BT x 64 f16 activations;
// the next k-step's raw bytes are in flight meanwhile.
template <class P, int NT, int RG, int RL, int TL, int FK = 1, int PR = 0>   // FK: the f16 sums go to f32 every FK k-steps (1 = q4e); PR: fold's pairs
__global__ void __launch_bounds__(NT) k_gemm(const P p) {
    constexpr int BM = RG * RL, BT = (NT / RG) * TL, UPT = 2 * BM / NT, XPT = BT * 8 / NT;
    static_assert(NT % RG == 0 && (2 * BM) % NT == 0 && (BT * 8) % NT == 0 && RG >= 8, "mg_pf: tile shape");
    __shared__ uint4 sw[BM * 8];
    __shared__ uint4 sx[BT * 8];
    typename P::Tile c;
    if (!p.template setup<BM, BT>(c)) return;
    const int tid = threadIdx.x, ni = tid % RG, ti = tid / RG;
    Raw raw[UPT];
    uint4 xv[XPT];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int j = 0; j < UPT; ++j) {
            const int u = tid + j * NT;
            p.wload(c, u >> 1, u & 1, k0, raw[j]);
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {   // the token rows' pointers made here, not kept (8 registers: the 128 x 128 tile spilled, 20 Dec)
            const uint4* xr = p.xrow(c, (tid + j * NT) >> 3);
            xv[j] = xr ? __ldg(xr + (k0 >> 3) + ((tid + j * NT) & 7)) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    float s[TL][RL];
    half2 a[TL][RL];
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int r = 0; r < RL; ++r) s[i][r] = 0.f, a[i][r] = u2h(0u);
    fetch(0);
    for (int k0 = 0; k0 < p.K; k0 += KS) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < UPT; ++j) {
            const int u = tid + j * NT, lr = u >> 1, h = u & 1;
            uint4 o[4];
            p.wdec(c, raw[j], k0, h, o);
            sw[swz(lr, 2 * h)] = o[0];
            sw[swz(lr, 2 * h + 1)] = o[1];
            sw[swz(lr, 4 + 2 * h)] = o[2];
            sw[swz(lr, 5 + 2 * h)] = o[3];
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int v = tid + j * NT;
            sx[swz(v >> 3, v & 7)] = make_uint4(xv[j].y, xv[j].z, xv[j].w, xv[j].x);   // a quarter turn (the MAC below)
        }
        if (k0 + KS < p.K) fetch(k0 + KS);   // the raw registers are free once stored: the next step's loads before the barrier
        __syncthreads();
        int cc = tid & 7;
#pragma unroll
        for (int st = 0; st < 8; ++st) {
            uint4 wr[RL], xr[TL];
#pragma unroll
            for (int r = 0; r < RL; ++r) wr[r] = sw[swz(ni * RL + r, cc)];
#pragma unroll
            for (int i = 0; i < TL; ++i) xr[i] = sx[swz(ti * TL + i, cc)];
            cc = (cc + 1) & 7;
#define MG_PF_MAC(F, G)             \
    _Pragma("unroll") for (int i = 0; i < TL; ++i) _Pragma("unroll") for (int r = 0; r < RL; ++r) a[i][r] = __hfma2(u2h(wr[r].F), u2h(xr[i].G), a[i][r]);
            // x's columns 8 cc + 2 q .. stored a quarter turn on (component q - 1): the weight's and x's halves of one product then sit
            // in different register banks (q4e, 5 Dec SASS). The same products in the same order
            MG_PF_MAC(x, w) MG_PF_MAC(y, x) MG_PF_MAC(z, y) MG_PF_MAC(w, z)
#undef MG_PF_MAC
        }
        if (FK == 1 || (k0 / KS) % FK == FK - 1 || k0 + KS >= p.K) fold<TL, RL, PR>(a, s);
    }
    p.epi(c, ti * TL, ni * RL, s);
}

#if MG_F32
// The same product in f32 (sm_61, from q4e_pf.cuh's k_gemm32): weights are decoded to f32 and the f16 tokens staged to f32
// once a k-step; the sums are FFMA throughout. Shared rows are padded to 68 floats; 128 rows x 32 tokens is 42.5 KB, two
// blocks an SM; the default on the P5000 is 64 x 64 (34.8 KB, bit-identical sums). The sums are f32 from the start instead
// of f16 in stretches, so close to k_gemm's tokens, not identical.
template <class P, int NT, int RG, int RL, int TL>
__global__ void __launch_bounds__(NT, 2) k_gemm32(const P p) {
    constexpr int BM = RG * RL, BT = (NT / RG) * TL, UPT = 2 * BM / NT, XPT = BT * 8 / NT;
    static_assert(NT % RG == 0 && (2 * BM) % NT == 0 && (BT * 8) % NT == 0 && RG >= 8, "mg_pf: f32 tile shape");
    static_assert((BM + BT) * (KS + 4) * 4 <= 48 * 1024, "mg_pf: f32 tiles over the 48 KB of static shared memory");
    __shared__ __align__(16) float sw[BM][KS + 4];
    __shared__ __align__(16) float sx[BT][KS + 4];
    typename P::Tile c;
    if (!p.template setup<BM, BT>(c)) return;
    const int tid = threadIdx.x, ni = tid % RG, ti = tid / RG;
    const bool idle = p.idle(c, ti * TL);
    const uint4* xp[XPT];
#pragma unroll
    for (int j = 0; j < XPT; ++j) xp[j] = p.xrow(c, (tid + j * NT) >> 3);
    Raw raw[UPT];
    uint4 xv[XPT];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int j = 0; j < UPT; ++j) {
            const int u = tid + j * NT;
            p.wload(c, u >> 1, u & 1, k0, raw[j]);
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) xv[j] = xp[j] ? __ldg(xp[j] + (k0 >> 3) + ((tid + j * NT) & 7)) : make_uint4(0u, 0u, 0u, 0u);
    };
    float s[TL][RL];
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int r = 0; r < RL; ++r) s[i][r] = 0.f;
    fetch(0);
    for (int k0 = 0; k0 < p.K; k0 += KS) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < UPT; ++j) {
            const int u = tid + j * NT, lr = u >> 1, h = u & 1;
            float o[32];
            p.wdec32(c, raw[j], k0, h, o);
            // the unit's first 16 values are columns 16 h .. 16 h + 15, its second 16 are 32 + 16 h ..
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                *(float4*) &sw[lr][16 * h + 4 * k] = make_float4(o[4 * k], o[4 * k + 1], o[4 * k + 2], o[4 * k + 3]);
                *(float4*) &sw[lr][32 + 16 * h + 4 * k] = make_float4(o[16 + 4 * k], o[16 + 4 * k + 1], o[16 + 4 * k + 2], o[16 + 4 * k + 3]);
            }
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int v = tid + j * NT, row = v >> 3, ch = v & 7;
            const uint32_t u[4] = {xv[j].x, xv[j].y, xv[j].z, xv[j].w};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&u[h]));
                *reinterpret_cast<float2*>(&sx[row][8 * ch + 2 * h]) = f;
            }
        }
        if (k0 + KS < p.K) fetch(k0 + KS);
        __syncthreads();
        if (idle) continue;
        int cc = p.cc0(c, ni * RL);
#pragma unroll
        for (int st = 0; st < 16; ++st) {
            float4 wr[RL], xr[TL];
#pragma unroll
            for (int r = 0; r < RL; ++r) wr[r] = *reinterpret_cast<const float4*>(&sw[ni * RL + r][4 * cc]);
#pragma unroll
            for (int i = 0; i < TL; ++i) xr[i] = *reinterpret_cast<const float4*>(&sx[ti * TL + i][4 * cc]);
#pragma unroll
            for (int i = 0; i < TL; ++i)
#pragma unroll
                for (int r = 0; r < RL; ++r) {
                    s[i][r] = fmaf(wr[r].x, xr[i].x, s[i][r]);
                    s[i][r] = fmaf(wr[r].y, xr[i].y, s[i][r]);
                    s[i][r] = fmaf(wr[r].z, xr[i].z, s[i][r]);
                    s[i][r] = fmaf(wr[r].w, xr[i].w, s[i][r]);
                }
            cc = (cc + 1) & 15;
        }
    }
    p.epi(c, ti * TL, ni * RL, s);
}
#endif  // MG_F32

inline int cdiv(int a, int b) { return (a + b - 1) / b; }

}  // namespace mg
#include "mg_pf3.cuh"
namespace mg {

// MG_PF_HALF (21 Dec, lossy, off by default): reading's products with f16 sums for the whole row, as engine-m5n's M5N_PF_HALF
// (cuBLAS Hgemm; m5n's path was f32 before it, +13-18 % reading). Our k_gemm is f16 already (HFMA2, f16 sums of 64 columns, then
// f32), so here only the f32 folds go:
//   1: k_gemm folds once at the end of the row (f16 sums of K / 2 products a half): +5.5 % reading at 3.6k, +4.5 % at 33k, but
//      the product's relative error grows 8 times (1.1e-3 -> 8.4e-3) and the KL of a 3.6k prompt goes from 0.00128 to 0.00164;
//   2: cuBLAS Hgemm on the Q4_K weights decoded to f16 (the very f16 weights k_gemm uses: q4k_dec) for gate|up and down (the
//      large ones: gemmbench 20 Dec, cuBLAS 11.0 / 11.55 TFLOPS vs k_gemm 10.3 / 10.4 at 125 W; qkvg 7.7 vs 10.8), f16 out -> f32;
//   3: cuBLAS for every matrix.
//      both cuBLAS modes were slower in the engine: -0.5 / -3 % at 3.6k, -3 % at 33k.
// Acts on the plain rows only (MG_LR=0); with the interleaved rows (the default) reading always folds every 64 columns.
// A matrix is decoded once (the XSPLIT parts reuse it). Non-finite f16 outputs are counted (pf_half_report).
inline int g_pf_half = std::getenv("MG_PF_HALF") ? std::atoi(std::getenv("MG_PF_HALF")) : 0;

__global__ void k_q4k_f16(const uint8_t* __restrict__ W, int M, int nb, __half* __restrict__ Wh) {
    const int K = nb * QK, ks = K / KS;
    const size_t u = (size_t) blockIdx.x * blockDim.x + threadIdx.x;   // a unit: row, k-step, half (h)
    if (u >= (size_t) M * ks * 2) return;
    const int h = (int) (u & 1);
    const size_t rk = u >> 1;
    const int row = (int) (rk / ks), k0 = (int) (rk % ks) * KS;
    Raw r;
    q4k_load(W + (size_t) row * nb * QB, k0, h, r);
    uint4 o[4];
    q4k_dec(r, k0, o);
    uint4* d = (uint4*) (Wh + (size_t) row * K + k0);
    d[2 * h] = o[0];
    d[2 * h + 1] = o[1];
    d[4 + 2 * h] = o[2];
    d[5 + 2 * h] = o[3];
}
// Yh: T x M f16 (cuBLAS column-major M x T) -> Y rows ldy apart (f32); bad counts non-finite outputs
__global__ void k_h2f(const __half2* __restrict__ Yh, int M2, int T, float* __restrict__ Y, int ldy, unsigned* bad) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) M2 * T) return;
    const int t = (int) (i / M2), r = (int) (i % M2) * 2;
    const float2 v = __half22float2(Yh[i]);
    if (!isfinite(v.x) || !isfinite(v.y)) atomicAdd(bad, 1u);
    *(float2*) (Y + (size_t) t * ldy + r) = v;
}
struct HalfCtx {
    cublasHandle_t cb = nullptr;
    __half *wh = nullptr, *yh = nullptr;
    size_t yhn = 0;
    const uint8_t* last = nullptr;   // the matrix now in wh
    unsigned* bad = nullptr;
    long long calls = 0, decodes = 0;
};
inline HalfCtx g_hc[NC];
inline void gemm_half(const uint8_t* W, int M, int nb, const __half* X, int T, float* Y, int ldy, cudaStream_t st) {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    HalfCtx& H = g_hc[dev];
    const int K = nb * QK;
    if (!H.cb) {
        if (cublasCreate(&H.cb) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mg: cublasCreate failed");
        CK(cudaMalloc((void**) &H.wh, (size_t) 2 * FFC * N * sizeof(__half)));   // the largest matrix a card: gate|up
        CK(cudaMalloc((void**) &H.bad, sizeof(unsigned)));
        CK(cudaMemset(H.bad, 0, sizeof(unsigned)));
    }
    if ((size_t) M * K > (size_t) 2 * FFC * N || (M & 1)) throw std::runtime_error("mg: MG_PF_HALF matrix shape");
    if ((size_t) M * T > H.yhn) {
        CK(cudaStreamSynchronize(st));
        if (H.yh) CK(cudaFree(H.yh));
        H.yhn = (size_t) M * std::max(T, 1024);
        CK(cudaMalloc((void**) &H.yh, H.yhn * sizeof(__half)));
    }
    if (H.last != W) {
        const size_t units = (size_t) M * (K / KS) * 2;
        k_q4k_f16<<<(unsigned) ((units + 255) / 256), 256, 0, st>>>(W, M, nb, H.wh);
        H.last = W;
        ++H.decodes;
    }
    ++H.calls;
    const __half one = __float2half(1.f), zero = __float2half(0.f);
    cublasSetStream(H.cb, st);
    if (cublasHgemm(H.cb, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &one, H.wh, K, X, K, &zero, H.yh, M) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("mg: cublasHgemm failed");
    const size_t n2 = (size_t) (M / 2) * T;
    k_h2f<<<(unsigned) ((n2 + 255) / 256), 256, 0, st>>>((const __half2*) H.yh, M / 2, T, Y, ldy, H.bad);
}
// after a run: how often the half path ran and how many f16 outputs were not finite (inf / NaN), a card each
inline void pf_half_report() {
    if (g_pf_half < 2) {
        if (g_pf_half == 1) std::fprintf(stderr, "mg: MG_PF_HALF=1 (k_gemm, one fold a row)\n");
        return;
    }
    for (int c = 0; c < NC; ++c) {
        if (!g_hc[c].cb) continue;
        unsigned bad = 0;
        CK(cudaSetDevice(c));
        CK(cudaMemcpy(&bad, g_hc[c].bad, sizeof(unsigned), cudaMemcpyDeviceToHost));
        std::fprintf(stderr, "mg: MG_PF_HALF=%d card %d: %lld products, %lld decodes, %u non-finite f16 outputs\n", g_pf_half, c,
                     g_hc[c].calls, g_hc[c].decodes, bad);
    }
}
// Y = W . X for a chunk; the tile shapes are q4e's dense ones (MG_GEMM 0..3) and two larger ones (4: 256 threads, 128 rows x
// 128 tokens a block, 8 x 8 a lane: the default since 20 Dec, +4 %; 5: 128 x 64, 4 x 8 a lane). Every output is the same sum in the
// same order whatever the tile: the same bits
#if MG_F32
inline int g_gemm = std::getenv("MG_GEMM") ? std::atoi(std::getenv("MG_GEMM")) : 2;   // sm_61: 0 (128 x 32 f32), 1 (64 x 32), 2 (64 x 64; default, bit-identical and faster on the P5000)
// MG_PF_F16=1 (sm_61 only, off by default): the P100's f16 k_gemm for comparison; the default is the f32 k_gemm32.
inline int g_pf_f16 = std::getenv("MG_PF_F16") ? std::atoi(std::getenv("MG_PF_F16")) != 0 : 0;
#else
inline int g_gemm = std::getenv("MG_GEMM") ? std::atoi(std::getenv("MG_GEMM")) : 4;   // 20 Dec: 4 (128 x 128) +4 %, the same bits
#endif
inline int g_fold = std::getenv("MG_FOLD") ? std::atoi(std::getenv("MG_FOLD")) : 1;   // tile 2: k-steps a fold; tile 4: 1 plain, 2 / 4 plain every 2 / 4 k-steps, 3 pairs, 5 pairs every 2
inline void gemm_q4k(const uint8_t* W, int M, int nb, const __half* X, int T, float* Y, int ldy, cudaStream_t st) {
    if (!g_il && g_pf_half >= 2 && (g_pf_half == 3 || (size_t) M * nb * QK >= (size_t) 50000000)) {   // 2: gate|up (133 M), down (66 M)
        gemm_half(W, M, nb, X, T, Y, ldy, st);
        return;
    }
#if MG_F32
    if (!g_pf_f16) {
        if (g_il) {
            const DenseKT<true> p{W, M, nb * QK, nb, X, nb * QK, T, Y, ldy};
            switch (g_gemm) {
                case 1: k_gemm32<DenseKT<true>, 128, 8, 8, 2><<<dim3(cdiv(M, 64), cdiv(T, 32)), 128, 0, st>>>(p); break;   // 64 x 32
                case 2: k_gemm32<DenseKT<true>, 128, 8, 8, 4><<<dim3(cdiv(M, 64), cdiv(T, 64)), 128, 0, st>>>(p); break;    // 64 x 64
                default: k_gemm32<DenseKT<true>, 256, 16, 8, 2><<<dim3(cdiv(M, 128), cdiv(T, 32)), 256, 0, st>>>(p); break; // 128 x 32
            }
        } else {
            const DenseK p{W, M, nb * QK, nb, X, nb * QK, T, Y, ldy};
            switch (g_gemm) {
                case 1: k_gemm32<DenseK, 128, 8, 8, 2><<<dim3(cdiv(M, 64), cdiv(T, 32)), 128, 0, st>>>(p); break;   // 64 x 32
                case 2: k_gemm32<DenseK, 128, 8, 8, 4><<<dim3(cdiv(M, 64), cdiv(T, 64)), 128, 0, st>>>(p); break;    // 64 x 64
                default: k_gemm32<DenseK, 256, 16, 8, 2><<<dim3(cdiv(M, 128), cdiv(T, 32)), 256, 0, st>>>(p); break; // 128 x 32
            }
        }
        return;
    }
#endif
    if (g_il && gemm3(W, M, nb, X, T, Y, ldy, st)) return;
    if (g_il) {
        // tiles of 128 tokens; a rest of up to 64 in tiles of its size (22 Dec: a tile costs the same however many of its tokens are real,
        // so 175 tokens cost 256). The same bits in every tile
        static const bool rests = !(std::getenv("MG_REST") && std::atoi(std::getenv("MG_REST")) == 0);
        const int K = nb * QK, rest = T % 128, big = rests && rest > 0 && rest <= 64 ? T - rest : T;
        if (big > 0) k_gemm<DenseKT<true>, 256, 16, 8, 8><<<dim3(cdiv(M, 128), cdiv(big, 128)), 256, 0, st>>>(DenseKT<true>{W, M, K, nb, X, K, big, Y, ldy});
        if (big < T) {
            const DenseKT<true> p{W, M, K, nb, X + (size_t) big * K, K, T - big, Y + (size_t) big * ldy, ldy};
            if (T - big > 32) k_gemm<DenseKT<true>, 256, 16, 8, 4><<<dim3(cdiv(M, 128), 1), 256, 0, st>>>(p);
            else k_gemm<DenseKT<true>, 128, 16, 8, 4><<<dim3(cdiv(M, 128), 1), 128, 0, st>>>(p);
        }
        return;
    }
    const DenseK p{W, M, nb * QK, nb, X, nb * QK, T, Y, ldy};
    if (g_pf_half == 1) {   // one fold at the end of the row (K / 64 <= 156 k-steps)
        k_gemm<DenseK, 256, 16, 8, 8, 4096><<<dim3(cdiv(M, 128), cdiv(T, 128)), 256, 0, st>>>(p);
        return;
    }
    switch (g_gemm) {
        case 0: k_gemm<DenseK, 128, 16, 8, 4><<<dim3(cdiv(M, 128), cdiv(T, 32)), 128, 0, st>>>(p); break;
        case 1: k_gemm<DenseK, 128, 16, 8, 8><<<dim3(cdiv(M, 128), cdiv(T, 64)), 128, 0, st>>>(p); break;
        case 3: k_gemm<DenseK, 256, 16, 8, 4><<<dim3(cdiv(M, 128), cdiv(T, 64)), 256, 0, st>>>(p); break;
        case 4: {   // 128 x 128 (20 Dec)
            const dim3 g(cdiv(M, 128), cdiv(T, 128));
            if (g_fold == 2) k_gemm<DenseK, 256, 16, 8, 8, 2><<<g, 256, 0, st>>>(p);
            else if (g_fold == 4) k_gemm<DenseK, 256, 16, 8, 8, 4><<<g, 256, 0, st>>>(p);
            else if (g_fold == 3) k_gemm<DenseK, 256, 16, 8, 8, 1, 1><<<g, 256, 0, st>>>(p);
            else if (g_fold == 5) k_gemm<DenseK, 256, 16, 8, 8, 2, 1><<<g, 256, 0, st>>>(p);
            else k_gemm<DenseK, 256, 16, 8, 8><<<g, 256, 0, st>>>(p);
            break;
        }
        case 5: k_gemm<DenseK, 256, 32, 4, 8><<<dim3(cdiv(M, 128), cdiv(T, 64)), 256, 0, st>>>(p); break;   // 128 x 64, 4 x 8 a lane
        default:
            if (g_fold == 2) k_gemm<DenseK, 128, 8, 8, 4, 2><<<dim3(cdiv(M, 64), cdiv(T, 64)), 128, 0, st>>>(p);
            else if (g_fold == 4) k_gemm<DenseK, 128, 8, 8, 4, 4><<<dim3(cdiv(M, 64), cdiv(T, 64)), 128, 0, st>>>(p);
            else k_gemm<DenseK, 128, 8, 8, 4><<<dim3(cdiv(M, 64), cdiv(T, 64)), 128, 0, st>>>(p);
            break;
    }
}

}  // namespace mg
