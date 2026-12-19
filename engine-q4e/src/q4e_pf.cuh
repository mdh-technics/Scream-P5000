// q4e_pf.cuh: q4e's prompt-reading path (4 Dec 2026): a chunk of 256-1024 tokens through a layer at once.
//
// The products (the Q8_0 dense matrices, the HC mixers, the experts' Q4_K / Q5_K / Q6_K rows) take f16 activations. A block
// decodes its tile of weights to f16 in shared memory once a k-step of 64 columns and multiplies it with every token of its tile
// with HFMA2 (twice the f32 rate on sm_60). A lane keeps RL rows x TL tokens of sums: in f16 for 64 columns (32 products a half),
// then folded into f32 (the scheme of engine/src/p100_iq_gemm.cuh). The experts' weights are read once a chunk: the chunk's
// (token, choice) slots are grouped by expert on the card (k_pf_moe_*), and each expert's tokens go through its gate|up and its
// down as one product. GDN keeps the recurrence token after token with the state in registers (a warp a quarter of a head);
// everything around it runs over the whole chunk at once. Attention is causal over the cache and the chunk, f32, with an online
// softmax, up to QSA_LONG; from there on QSA as in q4e_win.cuh: the block scores of a tile of tokens at once (k_pf_idx_score, the
// same products as k_idx_score), k_idx_sel's selection a token and k_w_attn3 over the picked positions. The router,
// PLE's matrices, the indexer and every elementwise piece stay f32, as in q4e_win.cuh. q4e_pf_read.cuh runs it on both cards.
#pragma once
#include "q4e_win.cuh"

// the build's SM (q4e.cu / build.sh: -DQ4E_ARCH=61 for Quadro P5000, 60 otherwise); Q4E_F16=1: the P100's f16 prompt path on
// sm_61, the comparison build (q4e.cu). Direct includers get the defaults.
#ifndef Q4E_ARCH
#define Q4E_ARCH 60
#endif
#ifndef Q4E_F16
#define Q4E_F16 0
#endif
#ifndef Q4E_F32
#if defined(Q4E_TITAN)
#define Q4E_F32 0   // Titan Xp has its own f32 prompt path (k_gemm32 under Q4E_TITAN)
#else
#define Q4E_F32 (Q4E_ARCH >= 61 && !Q4E_F16)
#endif
#endif

// x staged a quarter turn on in k_gemm (fewer register bank clashes, the same bits); -DQ4E_PF_ROT=0: as it was
#ifndef Q4E_PF_ROT
#define Q4E_PF_ROT 1
#endif
// k_gemm issues the next k-step's loads before the barrier (5 Dec, the same bits); -DQ4E_PF_EARLY=0: after it, as it was
#ifndef Q4E_PF_EARLY
#define Q4E_PF_EARLY 1
#endif

namespace q4e {
namespace pf {

constexpr int KS = 64;                  // columns a k-step: 8 uint4 of f16 a row of a tile
constexpr int FFH = 256, NEXP_PF = 256;  // an expert's rows on a card, the experts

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
// a tile's rows of 8 uint4, the columns turned by the row: a quarter-warp's loads and stores fall on 8 different bank groups
__device__ __forceinline__ int swz(int row, int cu) { return row * 8 + ((cu + row) & 7); }

// ---------------------------------------------------------------- weight units
// A unit is one row's 32 values of a k-step: columns 16 h .. 16 h + 15 and 32 + 16 h .. 32 + 16 h + 15 of the 64 (h = 0, 1).
// Every type decodes it to 4 uint4 of f16: out[0], out[1] the first 16 columns, out[2], out[3] the second 16.
struct Raw {
    uint4 a, b, c;
    uint32_t s;
};

// Q8_0 values and scales apart (Mat.q8 / Mat.q8d): d q, q exact in f16, one rounding of the product
__device__ __forceinline__ void q8_load(const int8_t* __restrict__ q, const __half* __restrict__ d, int ldw, int row, int k0, int h, Raw& r) {
    const int8_t* qr = q + (size_t) row * ldw + k0;
    r.a = __ldg((const uint4*) (qr + 16 * h));
    r.b = __ldg((const uint4*) (qr + 32 + 16 * h));
    const unsigned short* dr = (const unsigned short*) d + (size_t) row * (ldw >> 5) + (k0 >> 5);
    r.s = (uint32_t) __ldg(dr) | ((uint32_t) __ldg(dr + 1) << 16);
}
__device__ __forceinline__ void q8_dec(const Raw& r, uint4* out) {
    const half2 o = u2h(0x64806480u);   // 1152 = 1024 + 128
    const half2 d0 = u2h((r.s & 0xFFFFu) * 0x10001u), d1 = u2h((r.s >> 16) * 0x10001u);
    auto cv = [&](uint32_t w, half2 dd, uint32_t sel) { return h2u(__hmul2(__hsub2(b2h(w ^ 0x80808080u, sel), o), dd)); };
    out[0] = make_uint4(cv(r.a.x, d0, 0x4140u), cv(r.a.x, d0, 0x4342u), cv(r.a.y, d0, 0x4140u), cv(r.a.y, d0, 0x4342u));
    out[1] = make_uint4(cv(r.a.z, d0, 0x4140u), cv(r.a.z, d0, 0x4342u), cv(r.a.w, d0, 0x4140u), cv(r.a.w, d0, 0x4342u));
    out[2] = make_uint4(cv(r.b.x, d1, 0x4140u), cv(r.b.x, d1, 0x4342u), cv(r.b.y, d1, 0x4140u), cv(r.b.y, d1, 0x4342u));
    out[3] = make_uint4(cv(r.b.z, d1, 0x4140u), cv(r.b.z, d1, 0x4342u), cv(r.b.w, d1, 0x4140u), cv(r.b.w, d1, 0x4342u));
}

// IQ3_S / IQ4_XS units (UD-Q3_K_XL's gate/up experts, 12 Dec 2026): k-step j holds 32-value blocks 2 j and 2 j + 1; a unit is
// values 16 h .. 16 h + 15 of each. IQ4_XS (136-byte superblocks as in the file): c.x d | scales_h, c.y scales_l, a / b the two
// blocks' 16 qs bytes. IQ3_S (q4e's 112-byte superblocks, q4e_iq.cuh): a the quarter's 16 qs bytes, c.x / c.y its sign bytes, b
// qh[8] | scales[4] | d. Aligned loads only
template <int TY>
__device__ __forceinline__ void iq_load(const uint8_t* __restrict__ b, int j, Raw& r) {
    if constexpr (TY == T_IQ4_XS) {
        const uint2 c = __ldg((const uint2*) b);
        r.c.x = c.x, r.c.y = c.y;
        const uint8_t* p = b + 8 + 32 * j;
        const uint2 a0 = __ldg((const uint2*) p), a1 = __ldg((const uint2*) (p + 8));
        const uint2 b0 = __ldg((const uint2*) (p + 16)), b1 = __ldg((const uint2*) (p + 24));
        r.a = make_uint4(a0.x, a0.y, a1.x, a1.y);
        r.b = make_uint4(b0.x, b0.y, b1.x, b1.y);
    } else {
        r.a = __ldg((const uint4*) (b + IQ3S_QS + 16 * j));
        const uint2 sg = __ldg((const uint2*) (b + IQ3S_SG + 8 * j));
        r.c.x = sg.x, r.c.y = sg.y;
        r.b = __ldg((const uint4*) (b + IQ3S_QH));
    }
}
// the unit's 32 values to f16 as q8_dec does: int8 values exact in f16, times the block's scale (one rounding of the product)
template <int TY>
__device__ __forceinline__ void iq_dec(const Raw& r, int j, int h, uint4* out) {
    const half2 o = u2h(0x64806480u);   // 1152 = 1024 + 128
    auto cv = [&](uint32_t w, half2 dd, uint32_t sel) { return h2u(__hmul2(__hsub2(b2h(w ^ 0x80808080u, sel), o), dd)); };
    if constexpr (TY == T_IQ4_XS) {
        __half_raw dr;
        dr.x = (unsigned short) (r.c.x & 0xFFFFu);
        const float d = __half2float(__half(dr));
        const uint32_t sh = r.c.x >> 16;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int ib = 2 * j + i;
            const int ls = (int) (((r.c.y >> (8 * (ib >> 1) + 4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
            const half2 dd = dupf(d * (float) (ls - 32));
            const uint4 w = i ? r.b : r.a;
            const uint32_t wa[4] = {w.x, w.y, w.z, w.w};
            uint32_t v[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t lo, hi;
                iq4_lut8(wa[k], lo, hi);
                v[k] = h ? hi : lo;
            }
            out[2 * i] = make_uint4(cv(v[0], dd, 0x4140u), cv(v[0], dd, 0x4342u), cv(v[1], dd, 0x4140u), cv(v[1], dd, 0x4342u));
            out[2 * i + 1] = make_uint4(cv(v[2], dd, 0x4140u), cv(v[2], dd, 0x4342u), cv(v[3], dd, 0x4140u), cv(v[3], dd, 0x4342u));
        }
    } else {   // IQ3_S
        __half_raw dr;
        dr.x = (unsigned short) (r.b.w & 0xFFFFu);
        const uint32_t scb = (r.b.z >> (8 * j)) & 0xFFu, fl = (r.b.w >> 7) & 512u;
        const float d = __half2float(__half(dr)) * (fl ? 0.25f : 1.f);   // IQ3_XXS rows: pad bit 0 (q4e_iq.cuh)
        const uint32_t qhw = j < 2 ? r.b.x : r.b.y;
        const uint32_t qsw[4] = {r.a.x, r.a.y, r.a.z, r.a.w};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const half2 dd = dupf(d * (float) (1 + 2 * (int) ((scb >> (4 * i)) & 0xFu)));
            const uint32_t qh = (qhw >> (8 * (2 * (j & 1) + i))) & 0xFFu;
            const uint32_t w = qsw[2 * i + h], sw = i ? r.c.y : r.c.x;
#pragma unroll
            for (int lp = 0; lp < 2; ++lp) {
                const int l = 2 * h + lp;
                const uint32_t g1 = iq3_grid(((w >> (16 * lp)) & 0xFFu) | ((qh << (8 - 2 * l)) & 256u) | fl);
                const uint32_t g2 = iq3_grid(((w >> (16 * lp + 8)) & 0xFFu) | ((qh << (7 - 2 * l)) & 256u) | fl);
                const uint32_t sb = (sw >> (8 * l)) & 0xFFu;
                const uint32_t v1 = iq3_signed(g1, sb), v2 = iq3_signed(g2, sb >> 4);
                out[2 * i + lp] = make_uint4(cv(v1, dd, 0x4140u), cv(v1, dd, 0x4342u), cv(v2, dd, 0x4140u), cv(v2, dd, 0x4342u));
            }
        }
    }
}

// K-quant rows (Q6_K padded to 224 bytes, KSB in q4e_fast.cuh): the k-step is quarter j = (k0 / 64) % 4 of superblock k0 / 256
template <int TY>
__device__ __forceinline__ void kq_load(const uint8_t* __restrict__ row, int k0, int h, Raw& r, const uint8_t* dq = nullptr) {
    const uint8_t* b = row + (size_t) (k0 >> 8) * KSB<TY>::B;
    const int j = (k0 >> 6) & 3;
    if constexpr (TY == T_IQ3_S || TY == T_IQ4_XS) {
        iq_load<TY>(b, j, r);
    } else if constexpr (TY == T_Q4_K) {
        r.c = __ldg((const uint4*) b);   // d, dmin, the 12 scale bytes
        r.a = __ldg((const uint4*) (b + 16 + 32 * j + 16 * h));
    } else if constexpr (TY == T_Q5_K) {
        r.c = __ldg((const uint4*) b);
        r.a = __ldg((const uint4*) (b + 48 + 32 * j + 16 * h));
        r.b = __ldg((const uint4*) (b + 16 + 16 * h));   // qh
    } else {   // Q6_K: ql[l], ql[l + 32] and qh[l] of half n2 = j / 2, l = 16 h ..; runs m = 2 o, 2 o + 1 (o = j % 2)
        const int n2 = j >> 1, o = j & 1;
        r.a = __ldg((const uint4*) (b + 64 * n2 + 16 * h));
        r.b = __ldg((const uint4*) (b + 64 * n2 + 32 + 16 * h));
        r.c = __ldg((const uint4*) (b + 128 + 32 * n2 + 16 * h));
        const uint8_t* sc = b + 192 + 8 * n2;
        r.s = (uint32_t) __ldg((const unsigned short*) (TY == T_Q6_KX ? dq : b + 208)) | ((uint32_t) __ldg(sc + h + 4 * o) << 16) | ((uint32_t) __ldg(sc + h + 4 * o + 2) << 24);
    }
}
// get_scale_min_k4 on the 12 scale bytes held in words c.y, c.z, c.w
__device__ __forceinline__ int kq_byte(const uint4& c, int i) {
    const uint32_t w = i < 4 ? c.y : (i < 8 ? c.z : c.w);
    return (int) ((w >> (8 * (i & 3))) & 0xFFu);
}
__device__ __forceinline__ void kq_scale_min(const uint4& c, int jj, int& sc, int& m) {
    if (jj < 4) {
        sc = kq_byte(c, jj) & 63;
        m = kq_byte(c, jj + 4) & 63;
    } else {
        sc = (kq_byte(c, jj + 4) & 0xF) | ((kq_byte(c, jj - 4) >> 6) << 4);
        m = (kq_byte(c, jj + 4) >> 4) | ((kq_byte(c, jj) >> 6) << 4);
    }
}
template <int TY>
__device__ __forceinline__ void kq_dec(const Raw& r, int k0, int h, uint4* out) {
    const uint32_t wa[4] = {r.a.x, r.a.y, r.a.z, r.a.w};
    if constexpr (TY == T_IQ3_S || TY == T_IQ4_XS) {
        iq_dec<TY>(r, (k0 >> 6) & 3, h, out);
    } else if constexpr (TY == T_Q4_K || TY == T_Q5_K) {
        const int j = (k0 >> 6) & 3;
        int sc0, m0, sc1, m1;
        kq_scale_min(r.c, 2 * j, sc0, m0);
        kq_scale_min(r.c, 2 * j + 1, sc1, m1);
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
            if constexpr (TY == T_Q5_K) {
                const uint32_t qh = k == 0 ? r.b.x : (k == 1 ? r.b.y : (k == 2 ? r.b.z : r.b.w));
                lo[k] |= ((qh >> (2 * j)) & 0x01010101u) << 4;
                hi[k] |= ((qh >> (2 * j + 1)) & 0x01010101u) << 4;
            }
        }
        auto cv = [&](uint32_t v, half2 a, half2 b, uint32_t sel) { return h2u(__hfma2(__hsub2(b2h(v, sel), o), a, b)); };
        out[0] = make_uint4(cv(lo[0], a0, b0, 0x4140u), cv(lo[0], a0, b0, 0x4342u), cv(lo[1], a0, b0, 0x4140u), cv(lo[1], a0, b0, 0x4342u));
        out[1] = make_uint4(cv(lo[2], a0, b0, 0x4140u), cv(lo[2], a0, b0, 0x4342u), cv(lo[3], a0, b0, 0x4140u), cv(lo[3], a0, b0, 0x4342u));
        out[2] = make_uint4(cv(hi[0], a1, b1, 0x4140u), cv(hi[0], a1, b1, 0x4342u), cv(hi[1], a1, b1, 0x4140u), cv(hi[1], a1, b1, 0x4342u));
        out[3] = make_uint4(cv(hi[2], a1, b1, 0x4140u), cv(hi[2], a1, b1, 0x4342u), cv(hi[3], a1, b1, 0x4140u), cv(hi[3], a1, b1, 0x4342u));
    } else {
        const int o4 = 4 * ((k0 >> 6) & 1);
        __half_raw dr;
        dr.x = (unsigned short) (r.s & 0xFFFFu);
        const float d = __half2float(__half(dr));
        const half2 a0 = dupf(d * (float) (int8_t) ((r.s >> 16) & 0xFFu)), a1 = dupf(d * (float) (int8_t) (r.s >> 24));
        const half2 o = u2h(0x64206420u);   // 1056 = 1024 + 32
        const uint32_t wb[4] = {r.b.x, r.b.y, r.b.z, r.b.w}, wc[4] = {r.c.x, r.c.y, r.c.z, r.c.w};
        uint32_t va[4], vb[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            va[k] = ((wa[k] >> o4) & 0x0F0F0F0Fu) | (((wc[k] >> o4) & 0x03030303u) << 4);
            vb[k] = ((wb[k] >> o4) & 0x0F0F0F0Fu) | (((wc[k] >> (o4 + 2)) & 0x03030303u) << 4);
        }
        auto cv = [&](uint32_t v, half2 a, uint32_t sel) { return h2u(__hmul2(__hsub2(b2h(v, sel), o), a)); };
        out[0] = make_uint4(cv(va[0], a0, 0x4140u), cv(va[0], a0, 0x4342u), cv(va[1], a0, 0x4140u), cv(va[1], a0, 0x4342u));
        out[1] = make_uint4(cv(va[2], a0, 0x4140u), cv(va[2], a0, 0x4342u), cv(va[3], a0, 0x4140u), cv(va[3], a0, 0x4342u));
        out[2] = make_uint4(cv(vb[0], a1, 0x4140u), cv(vb[0], a1, 0x4342u), cv(vb[1], a1, 0x4140u), cv(vb[1], a1, 0x4342u));
        out[3] = make_uint4(cv(vb[2], a1, 0x4140u), cv(vb[2], a1, 0x4342u), cv(vb[3], a1, 0x4140u), cv(vb[3], a1, 0x4342u));
    }
}

#if Q4E_F32
// ---------------------------------------------------------------- f32 units (sm_61)
// On GP104 (Quadro P5000) FP16 runs at 1/64 of the f32 rate: the decoders below produce f32 values, and k_gemm32 multiplies
// them in f32. Same weights, activations and sums as the f16 path, rounded differently (f32, not f16): the P100 release's
// answers at rounding level, as the M40 port's were. A byte becomes a float with a permute into 2^23's mantissa and one add
// (I2F is quarter rate); the bias and scale fold into one FMA a value.
__device__ __forceinline__ float b2f(uint32_t w, int i) {
    return __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7440u | i)) - 8388608.0f;
}
__device__ __forceinline__ float h2f(uint32_t u) { return __half2float(__ushort_as_half((unsigned short) u)); }
// Q8_0 values: q d, q the signed byte (the sign bit flipped like q8_dec, then -128), exact, one rounding of the product
__device__ __forceinline__ void q8_dec32(const Raw& r, float (&o)[32]) {
    const float d0 = h2f(r.s & 0xFFFFu), d1 = h2f(r.s >> 16);
    const float c0 = -128.0f * d0, c1 = -128.0f * d1;
    const uint32_t wa[4] = {r.a.x, r.a.y, r.a.z, r.a.w}, wb[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            o[4 * k + i] = fmaf(b2f(wa[k] ^ 0x80808080u, i), d0, c0);
            o[16 + 4 * k + i] = fmaf(b2f(wb[k] ^ 0x80808080u, i), d1, c1);
        }
}
// four signed int8 bytes of w as floats times scale (bias = -128 scale folds the sign flip into one FMA a value)
__device__ __forceinline__ void kq_s8x4(float* o, const uint32_t w, const float scale, const float bias) {
    const uint32_t u = w ^ 0x80808080u;
    o[0] = fmaf(b2f(u, 0), scale, bias);
    o[1] = fmaf(b2f(u, 1), scale, bias);
    o[2] = fmaf(b2f(u, 2), scale, bias);
    o[3] = fmaf(b2f(u, 3), scale, bias);
}
// K-quant values: d sc q - dmin m (Q4_K, Q5_K) or d sc (q - 32) (Q6_K), q exact
template <int TY>
__device__ __forceinline__ void kq_dec32(const Raw& r, int k0, int h, float (&o)[32]) {
    const uint32_t wa[4] = {r.a.x, r.a.y, r.a.z, r.a.w};
    if constexpr (TY == T_IQ3_S || TY == T_IQ4_XS) {   // UD-Q3_K_XL's experts: f32 from the grids, no f16 round trip
        const int j = (k0 >> 6) & 3;
        if constexpr (TY == T_IQ4_XS) {
            const float d = h2f(r.c.x & 0xFFFFu);
            const uint32_t sh = r.c.x >> 16;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ib = 2 * j + i;
                const int ls = (int) (((r.c.y >> (8 * (ib >> 1) + 4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
                const float sc = d * (float) (ls - 32), bias = -128.0f * sc;
                const uint4 w = i ? r.b : r.a;
                const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t lo, hi;
                    iq4_lut8(ww[k], lo, hi);
                    kq_s8x4(&o[16 * i + 4 * k], h ? hi : lo, sc, bias);
                }
            }
        } else {   // IQ3_S
            const float d = h2f(r.b.w & 0xFFFFu);
            const uint32_t scb = (r.b.z >> (8 * j)) & 0xFFu, qhw = j < 2 ? r.b.x : r.b.y;
            const uint32_t qsw[4] = {r.a.x, r.a.y, r.a.z, r.a.w};
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float sc = d * (float) (1 + 2 * (int) ((scb >> (4 * i)) & 0xFu)), bias = -128.0f * sc;
                const uint32_t qh = (qhw >> (8 * (2 * (j & 1) + i))) & 0xFFu;
                const uint32_t w = qsw[2 * i + h], sw = i ? r.c.y : r.c.x;
#pragma unroll
                for (int lp = 0; lp < 2; ++lp) {
                    const int l = 2 * h + lp, q = 2 * i + lp;
                    const uint32_t g1 = iq3_grid(((w >> (16 * lp)) & 0xFFu) | ((qh << (8 - 2 * l)) & 256u));
                    const uint32_t g2 = iq3_grid(((w >> (16 * lp + 8)) & 0xFFu) | ((qh << (7 - 2 * l)) & 256u));
                    const uint32_t sb = (sw >> (8 * l)) & 0xFFu;
                    kq_s8x4(&o[8 * q], iq3_signed(g1, sb), sc, bias);
                    kq_s8x4(&o[8 * q + 4], iq3_signed(g2, sb >> 4), sc, bias);
                }
            }
        }
    } else if constexpr (TY == T_Q4_K || TY == T_Q5_K) {
        const int j = (k0 >> 6) & 3;
        int sc0, m0, sc1, m1;
        kq_scale_min(r.c, 2 * j, sc0, m0);
        kq_scale_min(r.c, 2 * j + 1, sc1, m1);
        const float d = h2f(r.c.x & 0xFFFFu), dm = h2f(r.c.x >> 16);
        const float a0 = d * (float) sc0, b0 = -dm * (float) m0, a1 = d * (float) sc1, b1 = -dm * (float) m1;
        uint32_t lo[4], hi[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            lo[k] = wa[k] & 0x0F0F0F0Fu;
            hi[k] = (wa[k] >> 4) & 0x0F0F0F0Fu;
            if constexpr (TY == T_Q5_K) {
                const uint32_t qh = k == 0 ? r.b.x : (k == 1 ? r.b.y : (k == 2 ? r.b.z : r.b.w));
                lo[k] |= ((qh >> (2 * j)) & 0x01010101u) << 4;
                hi[k] |= ((qh >> (2 * j + 1)) & 0x01010101u) << 4;
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                o[4 * k + i] = fmaf(b2f(lo[k], i), a0, b0);
                o[16 + 4 * k + i] = fmaf(b2f(hi[k], i), a1, b1);
            }
    } else {
        const int o4 = 4 * ((k0 >> 6) & 1);
        const float d = h2f(r.s & 0xFFFFu);
        const float a0 = d * (float) (int8_t) ((r.s >> 16) & 0xFFu), a1 = d * (float) (int8_t) (r.s >> 24);
        const float b0 = -32.0f * a0, b1 = -32.0f * a1;
        const uint32_t wb[4] = {r.b.x, r.b.y, r.b.z, r.b.w}, wc[4] = {r.c.x, r.c.y, r.c.z, r.c.w};
        uint32_t va[4], vb[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            va[k] = ((wa[k] >> o4) & 0x0F0F0F0Fu) | (((wc[k] >> o4) & 0x03030303u) << 4);
            vb[k] = ((wb[k] >> o4) & 0x0F0F0F0Fu) | (((wc[k] >> (o4 + 2)) & 0x03030303u) << 4);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                o[4 * k + i] = fmaf(b2f(va[k], i), a0, b0);
                o[16 + 4 * k + i] = fmaf(b2f(vb[k], i), a1, b1);
            }
    }
}
// ---------------------------------------------------------------- DP4A units (sm_61, Q4E_PF_DP4A=1, lossy)
// The same 32-value unit as wdec32, as eight packed int8 words for the two 32-value groups of the k-step (wq[0..3] group 0,
// wq[4..7] group 1; each group's four words are the unit's 16 values, low half h=0 or high half h=1), with the f32 scale
// of each group's 16-value half and an optional affine offset per group (Q4_K / Q5_K).  k_gemm32_dp4a multiplies these with
// int8 activations (q8_1 per 32 values) using __dp4a and folds the int32 sums in f32.  Values and scales are the quantized
// weights' own; only the activations are rounded (q8 per 32), so the result is lossy against the f32 path.
__device__ __forceinline__ void q8_dp4a(const Raw& r, uint32_t (&wq)[8], float& sc0, float& sc1, float& off0, float& off1) {
    wq[0] = r.a.x, wq[1] = r.a.y, wq[2] = r.a.z, wq[3] = r.a.w;
    wq[4] = r.b.x, wq[5] = r.b.y, wq[6] = r.b.z, wq[7] = r.b.w;
    sc0 = h2f(r.s & 0xFFFFu), sc1 = h2f(r.s >> 16);
    off0 = off1 = 0.f;
}
template <int TY>
__device__ __forceinline__ void kq_dp4a(const Raw& r, int k0, int h, uint32_t (&wq)[8], float& sc0, float& sc1, float& off0, float& off1) {
    const uint32_t wa[4] = {r.a.x, r.a.y, r.a.z, r.a.w};
    off0 = off1 = 0.f;
    if constexpr (TY == T_IQ4_XS) {
        const int j = (k0 >> 6) & 3;
        const float d = h2f(r.c.x & 0xFFFFu);
        const uint32_t sh = r.c.x >> 16;
        auto ls_at = [&](int i) {
            const int ib = 2 * j + i;
            return (int) (((r.c.y >> (8 * (ib >> 1) + 4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
        };
        sc0 = d * (float) (ls_at(0) - 32), sc1 = d * (float) (ls_at(1) - 32);
        const uint4 w0 = r.a, w1 = r.b;
        const uint32_t ww[2][4] = {{w0.x, w0.y, w0.z, w0.w}, {w1.x, w1.y, w1.z, w1.w}};
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t lo, hi;
                iq4_lut8(ww[i][k], lo, hi);
                wq[4 * i + k] = h ? hi : lo;
            }
    } else if constexpr (TY == T_IQ3_S) {
        const int j = (k0 >> 6) & 3;
        const float d = h2f(r.b.w & 0xFFFFu);
        const uint32_t scb = (r.b.z >> (8 * j)) & 0xFFu, qhw = j < 2 ? r.b.x : r.b.y;
        sc0 = d * (float) (1 + 2 * (int) ((scb >> 0) & 0xFu));
        sc1 = d * (float) (1 + 2 * (int) ((scb >> 4) & 0xFu));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t qh = (qhw >> (8 * (2 * (j & 1) + i))) & 0xFFu;
            // select the word directly: indexing a local uint4 array by the run-time h would put it in local memory
            const uint32_t w = i ? (h ? r.a.w : r.a.z) : (h ? r.a.y : r.a.x), sw = i ? r.c.y : r.c.x;
#pragma unroll
            for (int lp = 0; lp < 2; ++lp) {
                const int l = 2 * h + lp, q = 2 * i + lp;
                const uint32_t g1 = iq3_grid(((w >> (16 * lp)) & 0xFFu) | ((qh << (8 - 2 * l)) & 256u));
                const uint32_t g2 = iq3_grid(((w >> (16 * lp + 8)) & 0xFFu) | ((qh << (7 - 2 * l)) & 256u));
                const uint32_t sb = (sw >> (8 * l)) & 0xFFu;
                wq[2 * q] = iq3_signed(g1, sb);
                wq[2 * q + 1] = iq3_signed(g2, sb >> 4);
            }
        }
    } else if constexpr (TY == T_Q4_K || TY == T_Q5_K) {
        const int j = (k0 >> 6) & 3;
        int s0, m0, s1, m1;
        kq_scale_min(r.c, 2 * j, s0, m0);
        kq_scale_min(r.c, 2 * j + 1, s1, m1);
        const float d = h2f(r.c.x & 0xFFFFu), dm = h2f(r.c.x >> 16);
        sc0 = d * (float) s0, sc1 = d * (float) s1;
        off0 = -dm * (float) m0, off1 = -dm * (float) m1;
        uint32_t lo[4], hi[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            lo[k] = wa[k] & 0x0F0F0F0Fu;
            hi[k] = (wa[k] >> 4) & 0x0F0F0F0Fu;
            if constexpr (TY == T_Q5_K) {
                const uint32_t qh = k == 0 ? r.b.x : (k == 1 ? r.b.y : (k == 2 ? r.b.z : r.b.w));
                lo[k] |= ((qh >> (2 * j)) & 0x01010101u) << 4;
                hi[k] |= ((qh >> (2 * j + 1)) & 0x01010101u) << 4;
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) wq[k] = lo[k], wq[4 + k] = hi[k];
    } else {   // Q6_K: q - 32 as signed bytes, per-16 scales
        const int o4 = 4 * ((k0 >> 6) & 1);
        const float d = h2f(r.s & 0xFFFFu);
        sc0 = d * (float) (int8_t) ((r.s >> 16) & 0xFFu);
        sc1 = d * (float) (int8_t) (r.s >> 24);
        const uint32_t wb[4] = {r.b.x, r.b.y, r.b.z, r.b.w}, wc[4] = {r.c.x, r.c.y, r.c.z, r.c.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t va = ((wa[k] >> o4) & 0x0F0F0F0Fu) | (((wc[k] >> o4) & 0x03030303u) << 4);
            const uint32_t vb = ((wb[k] >> o4) & 0x0F0F0F0Fu) | (((wc[k] >> (o4 + 2)) & 0x03030303u) << 4);
            wq[k] = ((va | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            wq[4 + k] = ((vb | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
    }
}
#endif  // Q4E_F32

// ---------------------------------------------------------------- the product
// FOLD: 0 the f16 sums go to f32 every 64 columns, 1 every 32, 2 every 64 with a lane's two rows' halves added in f16 first
template <int TL, int RL, int FOLD>
__device__ __forceinline__ void fold(half2 (&a)[TL][RL], float (&s)[TL][RL]) {
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        if constexpr (FOLD == 2) {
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

// The tiled product of a problem P (its tiles, weight rows, token rows and epilogue: see Dense8, HcUp, MoeGU, MoeDown).
// NT threads: RG row groups of RL rows (BM = RG RL weight rows) x NT / RG token groups of TL tokens (BT tokens). A k-step: the
// block decodes BM x 64 weights and stages BT x 64 f16 activations; the next k-step's raw bytes are in flight meanwhile.
// P::idle (Q4E_PF_TSKIP, the experts' tiles; 6 Dec, off by default): a token group past the tile's slots decodes and stages its
// share and leaves the products out (its sums went nowhere: the epilogue writes the tile's slots only). An expert's last tile
// is half empty on average and cost a whole one; a warp holds 32 / RG token groups, so whole warps drop out
template <class P, int NT, int RG, int RL, int TL, int FOLD>
__global__ void __launch_bounds__(NT) k_gemm(const P p) {
    constexpr int BM = RG * RL, BT = (NT / RG) * TL, UPT = 2 * BM / NT, XPT = BT * 8 / NT;
    static_assert(NT % RG == 0 && (2 * BM) % NT == 0 && (BT * 8) % NT == 0 && RG >= 8, "q4e_pf: tile shape");
    __shared__ uint4 sw[BM * 8];
    __shared__ uint4 sx[BT * 8];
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
#if Q4E_PF_ROT
            sx[swz(v >> 3, v & 7)] = make_uint4(xv[j].y, xv[j].z, xv[j].w, xv[j].x);   // a quarter turn (the MAC below)
#else
            sx[swz(v >> 3, v & 7)] = xv[j];
#endif
        }
#if Q4E_PF_EARLY
        if (k0 + KS < p.K) fetch(k0 + KS);   // the raw registers are free once stored: the next step's loads before the barrier
        __syncthreads();
#else
        __syncthreads();
        if (k0 + KS < p.K) fetch(k0 + KS);
#endif
        if (idle) continue;
        int cc = tid & 7;
#pragma unroll
        for (int st = 0; st < 8; ++st) {
            uint4 wr[RL], xr[TL];
#pragma unroll
            for (int r = 0; r < RL; ++r) wr[r] = sw[swz(ni * RL + r, cc)];
#pragma unroll
            for (int i = 0; i < TL; ++i) xr[i] = sx[swz(ti * TL + i, cc)];
            cc = (cc + 1) & 7;
#define Q4E_PF_MAC(F, G)             \
    _Pragma("unroll") for (int i = 0; i < TL; ++i) _Pragma("unroll") for (int r = 0; r < RL; ++r) a[i][r] = __hfma2(u2h(wr[r].F), u2h(xr[i].G), a[i][r]);
#if Q4E_PF_ROT
            // x's columns 8 cc + 2 q .. stored a quarter turn on (component q - 1): the weight's and x's halves of one product then
            // sit in different register banks (a uint4 load fills 4 aligned registers, component F in bank F; 574 of the loop's 1024
            // HFMA2 had two sources in one bank, 5 Dec SASS). The same products in the same order: the same bits
            Q4E_PF_MAC(x, w) Q4E_PF_MAC(y, x) Q4E_PF_MAC(z, y) Q4E_PF_MAC(w, z)
#else
            Q4E_PF_MAC(x, x) Q4E_PF_MAC(y, y) Q4E_PF_MAC(z, z) Q4E_PF_MAC(w, w)
#endif
#undef Q4E_PF_MAC
            if (FOLD == 1 && st == 3) fold<TL, RL, FOLD>(a, s);
        }
        fold<TL, RL, FOLD>(a, s);
    }
    p.epi(c, ti * TL, ni * RL, s);
}

#ifdef Q4E_TITAN
// ---------------------------------------------------------------- Titan Xp (Dec 9, 2026): the prompt-path product in f32
// On Titan Xp cards (sm_61) FP16 runs at 1/64 of the f32 rate: k_gemm (HFMA2, weights decoded to f16) and its decoders are the
// bottleneck of prompt reading. k_gemm32 is the same tiled product with the same P structures (wload, xrow, epi), but with
// weights decoded to f32 (the byte in the mantissa of 2^23, no I2F), tokens converted to f32 once a step, FFMA in f32 and no
// fold. Shared memory: each 8-column unit in two planes of 4 floats (a quarter warp's reads on 8 different bank groups, like
// swz for the f16 uint4s): (BM + BT) x 256 bytes, at most 48 KB on sm_61.
// The sums are not k_gemm's (f32 from the start instead of f16 in stretches): close tokens, not identical ones.

__device__ __forceinline__ float t32_byte(uint32_t w, int k) {   // byte k of w (0..255) as a float
    return __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7540u | (uint32_t) k)) - 8388608.f;
}
__device__ __forceinline__ float t32_h(uint32_t bits16) {
    return __half2float(__ushort_as_half((unsigned short) (bits16 & 0xFFFFu)));
}
// Q8_0: o[0..15] the step's columns 16 h .. 16 h + 15 (block 0), o[16..31] columns 32 + 16 h .. (block 1)
__device__ __forceinline__ void q8_dec32(const Raw& r, float* o) {
    const float d0 = t32_h(r.s), d1 = t32_h(r.s >> 16);
    const uint32_t wa[4] = {r.a.x ^ 0x80808080u, r.a.y ^ 0x80808080u, r.a.z ^ 0x80808080u, r.a.w ^ 0x80808080u};
    const uint32_t wb[4] = {r.b.x ^ 0x80808080u, r.b.y ^ 0x80808080u, r.b.z ^ 0x80808080u, r.b.w ^ 0x80808080u};
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            o[4 * k + b] = (t32_byte(wa[k], b) - 128.f) * d0;
            o[16 + 4 * k + b] = (t32_byte(wb[k], b) - 128.f) * d1;
        }
}
template <int TY>
__device__ __forceinline__ void kq_dec32(const Raw& r, int k0, int h, float* o) {
    const uint32_t wa[4] = {r.a.x, r.a.y, r.a.z, r.a.w};
    if constexpr (TY == T_IQ3_S || TY == T_IQ4_XS) {   // the f16 units as floats (exact)
        uint4 u[4];
        iq_dec<TY>(r, (k0 >> 6) & 3, h, u);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t uw[4] = {u[q].x, u[q].y, u[q].z, u[q].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __half22float2(u2h(uw[k]));
                o[8 * q + 2 * k] = f.x, o[8 * q + 2 * k + 1] = f.y;
            }
        }
    } else if constexpr (TY == T_Q4_K || TY == T_Q5_K) {
        const int j = (k0 >> 6) & 3;
        int sc0, m0, sc1, m1;
        kq_scale_min(r.c, 2 * j, sc0, m0);
        kq_scale_min(r.c, 2 * j + 1, sc1, m1);
        const float d = t32_h(r.c.x), dm = t32_h(r.c.x >> 16);
        const float a0 = d * (float) sc0, b0 = -dm * (float) m0, a1 = d * (float) sc1, b1 = -dm * (float) m1;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t lo = wa[k] & 0x0F0F0F0Fu, hi = (wa[k] >> 4) & 0x0F0F0F0Fu;
            if constexpr (TY == T_Q5_K) {
                const uint32_t qh = k == 0 ? r.b.x : (k == 1 ? r.b.y : (k == 2 ? r.b.z : r.b.w));
                lo |= ((qh >> (2 * j)) & 0x01010101u) << 4;
                hi |= ((qh >> (2 * j + 1)) & 0x01010101u) << 4;
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                o[4 * k + b] = fmaf(t32_byte(lo, b), a0, b0);
                o[16 + 4 * k + b] = fmaf(t32_byte(hi, b), a1, b1);
            }
        }
    } else {   // Q6_K (224-byte blocks: kq_load)
        const int o4 = 4 * ((k0 >> 6) & 1);
        const float d = t32_h(r.s);
        const float a0 = d * (float) (int8_t) ((r.s >> 16) & 0xFFu), a1 = d * (float) (int8_t) (r.s >> 24);
        const uint32_t wb[4] = {r.b.x, r.b.y, r.b.z, r.b.w}, wc[4] = {r.c.x, r.c.y, r.c.z, r.c.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t va = ((wa[k] >> o4) & 0x0F0F0F0Fu) | (((wc[k] >> o4) & 0x03030303u) << 4);
            const uint32_t vb = ((wb[k] >> o4) & 0x0F0F0F0Fu) | (((wc[k] >> (o4 + 2)) & 0x03030303u) << 4);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                o[4 * k + b] = (t32_byte(va, b) - 32.f) * a0;
                o[16 + 4 * k + b] = (t32_byte(vb, b) - 32.f) * a1;
            }
        }
    }
}

template <class P, int NT, int RG, int RL, int TL>
__global__ void __launch_bounds__(NT) k_gemm32(const P p) {
    constexpr int BM = RG * RL, BT = (NT / RG) * TL, UPT = 2 * BM / NT, XPT = BT * 8 / NT;
    static_assert(NT % RG == 0 && (2 * BM) % NT == 0 && (BT * 8) % NT == 0 && RG >= 8, "q4e_pf32: tile shape");
    static_assert((BM + BT) * 256 <= 49152, "q4e_pf32: more than 48 KB of shared memory");
    __shared__ float4 sw[2][BM * 8];
    __shared__ float4 sx[2][BT * 8];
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
            const int cu[4] = {2 * h, 2 * h + 1, 4 + 2 * h, 5 + 2 * h};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                sw[0][swz(lr, cu[q])] = make_float4(o[8 * q], o[8 * q + 1], o[8 * q + 2], o[8 * q + 3]);
                sw[1][swz(lr, cu[q])] = make_float4(o[8 * q + 4], o[8 * q + 5], o[8 * q + 6], o[8 * q + 7]);
            }
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int v = tid + j * NT;
            const float2 f0 = __half22float2(u2h(xv[j].x)), f1 = __half22float2(u2h(xv[j].y)), f2 = __half22float2(u2h(xv[j].z)),
                         f3 = __half22float2(u2h(xv[j].w));
            sx[0][swz(v >> 3, v & 7)] = make_float4(f0.x, f0.y, f1.x, f1.y);
            sx[1][swz(v >> 3, v & 7)] = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
        if (k0 + KS < p.K) fetch(k0 + KS);   // the raw registers are free: the next step's loads before the barrier
        __syncthreads();
        if (idle) continue;
        int cc = tid & 7;
#pragma unroll
        for (int st = 0; st < 8; ++st) {
#pragma unroll
            for (int pl = 0; pl < 2; ++pl) {
                float4 wr[RL], xr[TL];
#pragma unroll
                for (int r = 0; r < RL; ++r) wr[r] = sw[pl][swz(ni * RL + r, cc)];
#pragma unroll
                for (int i = 0; i < TL; ++i) xr[i] = sx[pl][swz(ti * TL + i, cc)];
#pragma unroll
                for (int i = 0; i < TL; ++i)
#pragma unroll
                    for (int r = 0; r < RL; ++r) {
                        float a = s[i][r];
                        a = fmaf(wr[r].x, xr[i].x, a);
                        a = fmaf(wr[r].y, xr[i].y, a);
                        a = fmaf(wr[r].z, xr[i].z, a);
                        a = fmaf(wr[r].w, xr[i].w, a);
                        s[i][r] = a;
                    }
            }
            cc = (cc + 1) & 7;
        }
    }
    p.epi(c, ti * TL, ni * RL, s);
}

#endif  // Q4E_TITAN

#if Q4E_F32
// The same product in f32 (sm_61): NT threads, RG row groups of RL rows (BM = RG RL weight rows) x NT / RG token groups of TL
// tokens. A k-step decodes BM x 64 weights and stages BT x 64 f32 activations; a lane owns TL tokens x RL rows of sums and walks
// the k-step's sixteen 4-value runs, one run a weight and x float4 a row and token. The shared rows are padded to 68 floats: a
// lane's float4 then meets a bank no other lane of its quarter-warp uses. The runs start on P::cc0 (the row block mod 16, the
// old 128-thread shape's tid & 15: the same sums for every tile shape); P::idle skips warps of slots past an expert tile's
// count (the same written values). 128 rows x 32 tokens is 43.5 KB: two blocks an SM.
template <class P, int NT, int RG, int RL, int TL>
__global__ void __launch_bounds__(NT, 2) k_gemm32(const P p) {
    constexpr int BM = RG * RL, BT = (NT / RG) * TL, UPT = 2 * BM / NT, XPT = BT * 8 / NT;
    static_assert(NT % RG == 0 && (2 * BM) % NT == 0 && (BT * 8) % NT == 0 && RG >= 8, "q4e_pf: f32 tile shape");
    static_assert((BM + BT) * (KS + 4) * 4 <= 48 * 1024, "q4e_pf: f32 tiles over the 48 KB of static shared memory");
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

// The same product with int8 activations (q8_1 per 32 values) and __dp4a (sm_61, Q4E_PF_DP4A=1, lossy).  Same tile shapes
// as k_gemm32; BT is 32 (the f32 path's production shapes).  A k-step stages BM x 64 int8 weights and BT x 64 int8
// activations, the weights with their per-16 scales/offsets, the activations with per-32 scales and sums.  Each 32-value
// group is accumulated in int32 (low and high 16 apart for Q6_K's per-16 scales) and folded into f32.
template <class P, int NT, int RG, int RL, int TL>
__global__ void __launch_bounds__(NT, 2) k_gemm32_dp4a(const P p) {
    constexpr int BM = RG * RL, BT = (NT / RG) * TL, UPT = 2 * BM / NT, XPT = BT * 8 / NT;
    static_assert(NT % RG == 0 && (2 * BM) % NT == 0 && (BT * 8) % NT == 0 && RG >= 8, "q4e_pf: dp4a tile shape");
    static_assert(BT == 32, "q4e_pf: dp4a tile needs 32 token rows");
    __shared__ __align__(16) int8_t sw[BM][68];
    __shared__ __align__(16) int8_t sx[BT][68];
    __shared__ float wsc[BM][2][2], woff[BM][2], xsc[BT][2];
    __shared__ int xsum[BT][2];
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
            uint32_t wq[8];
            float s0, s1, o0, o1;
            p.wdp4a(c, raw[j], k0, h, wq, s0, s1, o0, o1);
            uint32_t* swr = reinterpret_cast<uint32_t*>(sw[lr]);
            const int key = lr >> 5;
#pragma unroll
            for (int g = 0; g < 2; ++g)
#pragma unroll
                for (int w = 0; w < 4; ++w) swr[g * 8 + 4 * h + (w ^ key)] = wq[g * 4 + w];
            wsc[lr][0][h] = s0, wsc[lr][1][h] = s1;
            if (h == 0) woff[lr][0] = o0, woff[lr][1] = o1;
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int v = tid + j * NT, row = v >> 3, ch = v & 7;
            const uint32_t u[4] = {xv[j].x, xv[j].y, xv[j].z, xv[j].w};
            float f[8];
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u[h]));
                f[2 * h] = f2.x, f[2 * h + 1] = f2.y;
            }
            float amax = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(f[k]));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float sc = amax > 0.f ? amax * (1.f / 127.f) : 0.f;
            const float inv = amax > 0.f ? 127.f / amax : 0.f;
            int q[8], lsum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int qi = __float2int_rn(f[k] * inv);
                qi = max(-127, min(127, qi));
                q[k] = qi;
                lsum += qi;
            }
            uint32_t w0 = (uint32_t) (uint8_t) q[0] | ((uint32_t) (uint8_t) q[1] << 8) | ((uint32_t) (uint8_t) q[2] << 16) |
                          ((uint32_t) (uint8_t) q[3] << 24);
            uint32_t w1 = (uint32_t) (uint8_t) q[4] | ((uint32_t) (uint8_t) q[5] << 8) | ((uint32_t) (uint8_t) q[6] << 16) |
                          ((uint32_t) (uint8_t) q[7] << 24);
            uint32_t* sxr = reinterpret_cast<uint32_t*>(sx[row]);
            sxr[2 * ch] = w0, sxr[2 * ch + 1] = w1;
            lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
            lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
            if ((ch & 3) == 0) {
                const int g = ch >> 2;
                xsc[row][g] = sc, xsum[row][g] = lsum;
            }
        }
        if (k0 + KS < p.K) fetch(k0 + KS);
        __syncthreads();
        if (idle) continue;
        const int key = (ni * RL) >> 5;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            float ws0[RL], ws1[RL], wo[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) {
                const int row = ni * RL + r;
                ws0[r] = wsc[row][g][0], ws1[r] = wsc[row][g][1], wo[r] = woff[row][g];
            }
            float xs[TL];
            int xsm[TL];
#pragma unroll
            for (int i = 0; i < TL; ++i) {
                const int trow = ti * TL + i;
                xs[i] = xsc[trow][g], xsm[i] = xsum[trow][g];
            }
            // the two 16-value halves (w 0..3 and 4..7) one after the other, one int32 accumulator a lane and row: the same sums
            // in the same order, half the registers (no spills in the 128-thread IQ3_S and 256-thread Q6_K tiles)
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                int a[TL][RL];
#pragma unroll
                for (int i = 0; i < TL; ++i)
#pragma unroll
                    for (int r = 0; r < RL; ++r) a[i][r] = 0;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const int wi = half * 4 + w;
                    uint32_t xw[TL];
#pragma unroll
                    for (int i = 0; i < TL; ++i)
                        xw[i] = reinterpret_cast<const uint32_t*>(sx[ti * TL + i])[g * 8 + wi];
#pragma unroll
                    for (int r = 0; r < RL; ++r) {
                        const uint32_t ww = reinterpret_cast<const uint32_t*>(sw[ni * RL + r])[g * 8 + (wi ^ key)];
#pragma unroll
                        for (int i = 0; i < TL; ++i) a[i][r] = __dp4a((int) ww, (int) xw[i], a[i][r]);
                    }
                }
#pragma unroll
                for (int i = 0; i < TL; ++i)
#pragma unroll
                    for (int r = 0; r < RL; ++r) {
                        if (half == 0) s[i][r] = fmaf(xs[i], fmaf((float) a[i][r], ws0[r], wo[r] * (float) xsm[i]), s[i][r]);
                        else s[i][r] = fmaf(xs[i], (float) a[i][r] * ws1[r], s[i][r]);
                    }
            }
        }
    }
    p.epi(c, ti * TL, ni * RL, s);
}
#endif  // Q4E_F32
// Y[t][r] (+)= g_t scale W[r] . X[t] for Q8_0 rows, g_t = sigmoid(gs[t gstride]) or 1; blocks (row tiles, token tiles, splits):
// split z takes columns z K .. z K + K - 1 of the rows (ldw long) and of X, and writes Y + z ysplit
struct Dense8 {
    const int8_t* q;
    const __half* d;
    int M, K, ldw;
    const __half* X;
    int ldx, T;
    float* Y;
    int ldy;
    size_t ysplit;
    float scale;
    int acc;
    const float* gs;
    int gstride;
    struct Tile {
        int r0, t0, nt, z;
    };
    template <int BM, int BT>
    __device__ bool setup(Tile& c) const {
        c.r0 = blockIdx.x * BM;
        c.t0 = blockIdx.y * BT;
        c.nt = min(BT, T - c.t0);
        c.z = blockIdx.z;
        return c.nt > 0;
    }
    __device__ bool idle(const Tile&, int) const { return false; }
#if Q4E_F32
    __device__ int cc0(const Tile& c, int lr0) const { return ((c.r0 + lr0) >> 3) & 15; }
#endif
    __device__ void wload(const Tile& c, int lr, int h, int k0, Raw& r) const { q8_load(q, d, ldw, min(c.r0 + lr, M - 1), c.z * K + k0, h, r); }
    __device__ void wdec(const Tile&, const Raw& r, int, int, uint4* o) const { q8_dec(r, o); }
#ifdef Q4E_TITAN
    __device__ void wdec32(const Tile&, const Raw& r, int, int, float* o) const { q8_dec32(r, o); }
#endif
#if Q4E_F32
    __device__ void wdec32(const Tile&, const Raw& r, int, int, float (&o)[32]) const { q8_dec32(r, o); }
    __device__ void wdp4a(const Tile&, const Raw& r, int, int, uint32_t (&wq)[8], float& s0, float& s1, float& o0, float& o1) const {
        q8_dp4a(r, wq, s0, s1, o0, o1);
    }
#endif
    __device__ const uint4* xrow(const Tile& c, int tl) const {
        return tl < c.nt ? (const uint4*) (X + (size_t) (c.t0 + tl) * ldx + (size_t) c.z * K) : nullptr;
    }
    template <int TL, int RL>
    __device__ void epi(const Tile& c, int tl0, int lr0, const float (&s)[TL][RL]) const {
#pragma unroll
        for (int i = 0; i < TL; ++i) {
            if (tl0 + i >= c.nt) break;
            const int t = c.t0 + tl0 + i;
            const float g = (gs ? sigm(gs[(size_t) t * gstride]) : 1.f) * scale;
            float* y = Y + (size_t) c.z * ysplit + (size_t) t * ldy + c.r0 + lr0;
            if (RL == 8 && !acc && c.r0 + lr0 + 7 < M && (ldy & 3) == 0) {
                *(float4*) y = make_float4(g * s[i][0], g * s[i][1], g * s[i][2], g * s[i][3]);
                *(float4*) (y + 4) = make_float4(g * s[i][4], g * s[i][5], g * s[i][6], g * s[i][7]);
                continue;
            }
#if Q4E_F32
            if (RL == 4 && !acc && c.r0 + lr0 + 3 < M && (ldy & 3) == 0 && (c.z == 0 || (ysplit & 3) == 0)) {
                *(float4*) y = make_float4(g * s[i][0], g * s[i][1], g * s[i][2], g * s[i][3]);
                continue;
            }
#endif
#pragma unroll
            for (int r = 0; r < RL; ++r)
                if (c.r0 + lr0 + r < M) y[r] = (acc ? y[r] : 0.f) + g * s[i][r];
        }
    }
};

// The HC mixer's second product and the mix: gate[s N + i] = up[s N + i] . lo[t]; a tile's local row lr is stream lr % 4 of
// column (r0 + lr) / 4, so a lane's 8 rows are 2 columns x 4 streams; then mixed[t][i] = mean_s xn_s sigmoid(gate_s) with
// xn_s = res[t][s N + i] rs[t][s] w[s N + i], in f32 (the router's input) and f16 (the products')
struct HcUp {
    const int8_t* q;
    const __half* d;   // 8192 x 256 Q8_0
    const __half* lo;  // [T][256]
    int T, K;
    const float *res, *rs, *w;
    float* mixed;
    __half* mixed_h;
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
    __device__ bool idle(const Tile&, int) const { return false; }
#if Q4E_F32
    __device__ int cc0(const Tile& c, int lr0) const { return ((c.r0 + lr0) >> 3) & 15; }
#endif
    __device__ void wload(const Tile& c, int lr, int h, int k0, Raw& r) const { q8_load(q, d, LR, (lr & 3) * N + ((c.r0 + lr) >> 2), k0, h, r); }
    __device__ void wdec(const Tile&, const Raw& r, int, int, uint4* o) const { q8_dec(r, o); }
#ifdef Q4E_TITAN
    __device__ void wdec32(const Tile&, const Raw& r, int, int, float* o) const { q8_dec32(r, o); }
#endif
#if Q4E_F32
    __device__ void wdec32(const Tile&, const Raw& r, int, int, float (&o)[32]) const { q8_dec32(r, o); }
    __device__ void wdp4a(const Tile&, const Raw& r, int, int, uint32_t (&wq)[8], float& s0, float& s1, float& o0, float& o1) const {
        q8_dp4a(r, wq, s0, s1, o0, o1);
    }
#endif
    __device__ const uint4* xrow(const Tile& c, int tl) const { return tl < c.nt ? (const uint4*) (lo + (size_t) (c.t0 + tl) * LR) : nullptr; }
    template <int TL, int RL>
    __device__ void epi(const Tile& c, int tl0, int lr0, const float (&s)[TL][RL]) const {
        static_assert(RL % 4 == 0, "HcUp: whole columns a lane");
#pragma unroll
        for (int i = 0; i < TL; ++i) {
            if (tl0 + i >= c.nt) break;
            const int t = c.t0 + tl0 + i;
#pragma unroll
            for (int g = 0; g < RL / 4; ++g) {
                const int col = (c.r0 + lr0) / 4 + g;
                float m = 0.f;
#pragma unroll
                for (int s4 = 0; s4 < HC; ++s4) {
                    const int r = s4 * N + col;
                    m += res[(size_t) t * D + r] * rs[t * HC + s4] * w[r] * sigm(s[i][4 * g + s4]);
                }
                m *= 1.f / HC;
                mixed[(size_t) t * N + col] = m;
                mixed_h[(size_t) t * N + col] = __float2half_rn(m);
            }
        }
    }
};

// A chunk's experts: list holds each expert's slots (t * 8 + k: token t's k-th choice) in token order, tiles[i] = (expert, first
// index into list, count) of up to BT slots of one expert, *ntiles of them. skip (Q4E_PF_TSKIP): k_gemm's token groups past a
// tile's count leave the products out
struct MoeTiles {
    const int* list;
    const int4* tiles;
    const int* ntiles;
    int skip;
};
// the experts' gate and up (this card's 256 rows of each): a tile's local row lr is gate (lr / 4 even) or up (odd) row
// r0 + (lr / 8) 4 + lr % 4, so a lane's 8 rows are 4 gate rows and the same 4 up rows; h[slot][r] = silu(gate) up hscale (f16)
template <int TY>
struct MoeGU {
    const uint8_t *G, *U;
    size_t rb, eb;
    MoeTiles mt;
    const __half* x;   // [T][N] f16
    int K;
    __half* h;
    float hscale;
    struct Tile {
        int r0, t0, nt, e;
    };
    template <int BM, int BT>
    __device__ bool setup(Tile& c) const {
        if ((int) blockIdx.x >= *mt.ntiles) return false;
        const int4 tl = mt.tiles[blockIdx.x];
        c.e = tl.x;
        c.t0 = tl.y;
        c.nt = tl.z;
        c.r0 = blockIdx.y * (BM / 2);
        return true;
    }
    __device__ bool idle(const Tile& c, int tl0) const { return mt.skip && tl0 >= c.nt; }
#if Q4E_F32
    __device__ int cc0(const Tile& c, int lr0) const { return ((c.r0 >> 2) + (lr0 >> 3)) & 15; }
#endif
    __device__ void wload(const Tile& c, int lr, int h_, int k0, Raw& r) const {
        const uint8_t* m = ((lr >> 2) & 1) ? U : G;
        const uint8_t* row = m + (size_t) c.e * eb + (size_t) (c.r0 + (lr >> 3) * 4 + (lr & 3)) * rb;
        kq_load<TY>(row, k0, h_, r, TY == T_Q6_KX ? q6x_dgu(row + (size_t) (k0 >> 8) * Q6X_SB, k0 >> 8) : nullptr);
    }
    __device__ void wdec(const Tile&, const Raw& r, int k0, int h_, uint4* o) const { kq_dec<TY>(r, k0, h_, o); }
#ifdef Q4E_TITAN
    __device__ void wdec32(const Tile&, const Raw& r, int k0, int h_, float* o) const { kq_dec32<TY>(r, k0, h_, o); }
#endif
#if Q4E_F32
    __device__ void wdec32(const Tile&, const Raw& r, int k0, int h_, float (&o)[32]) const { kq_dec32<TY>(r, k0, h_, o); }
    __device__ void wdp4a(const Tile&, const Raw& r, int k0, int h_, uint32_t (&wq)[8], float& s0, float& s1, float& o0, float& o1) const {
        kq_dp4a<TY>(r, k0, h_, wq, s0, s1, o0, o1);
    }
#endif
    __device__ const uint4* xrow(const Tile& c, int tl) const {
        return tl < c.nt ? (const uint4*) (x + (size_t) (mt.list[c.t0 + tl] >> 3) * N) : nullptr;
    }
    template <int TL, int RL>
    __device__ void epi(const Tile& c, int tl0, int lr0, const float (&s)[TL][RL]) const {
        static_assert(RL == 8, "MoeGU: 4 gate and 4 up rows a lane");
#pragma unroll
        for (int i = 0; i < TL; ++i) {
            if (tl0 + i >= c.nt) break;
            const int slot = mt.list[c.t0 + tl0 + i];
            __half* hr = h + (size_t) slot * FFH + c.r0 + lr0 / 2;
#pragma unroll
            for (int r = 0; r < 4; ++r) hr[r] = __float2half_rn(silu(s[i][r]) * s[i][4 + r] * hscale);
        }
    }
};
// the experts' down (2048 rows of this card's 256 columns, one superblock a row): y[slot][r] = wsel[slot] W[r] . h[slot] / hscale
template <int TY>
struct MoeDown {
    const uint8_t* W;
    size_t rb, eb;
    MoeTiles mt;
    const __half* h;
    const float* wsel;
    float* y;
    float inv;
    int K;
    struct Tile {
        int r0, t0, nt, e;
    };
    template <int BM, int BT>
    __device__ bool setup(Tile& c) const {
        if ((int) blockIdx.x >= *mt.ntiles) return false;
        const int4 tl = mt.tiles[blockIdx.x];
        c.e = tl.x;
        c.t0 = tl.y;
        c.nt = tl.z;
        c.r0 = blockIdx.y * BM;
        return true;
    }
    __device__ bool idle(const Tile& c, int tl0) const { return mt.skip && tl0 >= c.nt; }
#if Q4E_F32
    __device__ int cc0(const Tile& c, int lr0) const { return ((c.r0 + lr0) >> 3) & 15; }
#endif
    __device__ void wload(const Tile& c, int lr, int h_, int k0, Raw& r) const {
        kq_load<TY>(W + (size_t) c.e * eb + (size_t) (c.r0 + lr) * rb, k0, h_, r, TY == T_Q6_KX ? q6x_ddn(W + (size_t) c.e * eb, c.r0 + lr) : nullptr);
    }
    __device__ void wdec(const Tile&, const Raw& r, int k0, int h_, uint4* o) const { kq_dec<TY>(r, k0, h_, o); }
#ifdef Q4E_TITAN
    __device__ void wdec32(const Tile&, const Raw& r, int k0, int h_, float* o) const { kq_dec32<TY>(r, k0, h_, o); }
#endif
#if Q4E_F32
    __device__ void wdec32(const Tile&, const Raw& r, int k0, int h_, float (&o)[32]) const { kq_dec32<TY>(r, k0, h_, o); }
    __device__ void wdp4a(const Tile&, const Raw& r, int k0, int h_, uint32_t (&wq)[8], float& s0, float& s1, float& o0, float& o1) const {
        kq_dp4a<TY>(r, k0, h_, wq, s0, s1, o0, o1);
    }
#endif
    __device__ const uint4* xrow(const Tile& c, int tl) const { return tl < c.nt ? (const uint4*) (h + (size_t) mt.list[c.t0 + tl] * FFH) : nullptr; }
    template <int TL, int RL>
    __device__ void epi(const Tile& c, int tl0, int lr0, const float (&s)[TL][RL]) const {
#pragma unroll
        for (int i = 0; i < TL; ++i) {
            if (tl0 + i >= c.nt) break;
            const int slot = mt.list[c.t0 + tl0 + i];
            const float g = wsel[slot] * inv;
            float* yr = y + (size_t) slot * N + c.r0 + lr0;
            if constexpr (RL == 8) {
                *(float4*) yr = make_float4(g * s[i][0], g * s[i][1], g * s[i][2], g * s[i][3]);
                *(float4*) (yr + 4) = make_float4(g * s[i][4], g * s[i][5], g * s[i][6], g * s[i][7]);
            }
#if Q4E_F32
            else if constexpr (RL == 4) {
                *(float4*) yr = make_float4(g * s[i][0], g * s[i][1], g * s[i][2], g * s[i][3]);
            }
#endif
            else {
#pragma unroll
                for (int r = 0; r < RL; ++r) yr[r] = g * s[i][r];
            }
        }
    }
};

// ---------------------------------------------------------------- f32 products (the router, PLE's matrices)
// Y[t][r] = W[r] . X[t], W f32 [M][K], X [T][ldx]: tiles of 64 rows x 64 tokens, 16 columns a step, 4 x 4 a lane
// TW uint16_t (7 Dec, I1): BF16 rows, each value made f32 as it is loaded (the high half of its f32: the same values and sums)
template <class TW = float>
__global__ void __launch_bounds__(256) k_pf_sgemm(const TW* __restrict__ W, int M, int K, const float* __restrict__ X, int ldx, int T,
                                                  float* __restrict__ Y, int ldy) {
    __shared__ float ws[16][64 + 4], xs[16][64 + 4];
    const int r0 = blockIdx.x * 64, t0 = blockIdx.y * 64, tid = threadIdx.x;
    const int tr = tid & 15, tt = tid >> 4;
    const int lrow = tid >> 2, lc = 4 * (tid & 3);
    const TW* wp = W + (size_t) min(r0 + lrow, M - 1) * K + lc;
    const float* xp = X + (size_t) min(t0 + lrow, T - 1) * ldx + lc;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        float4 wv;
        if constexpr (sizeof(TW) == 2) {
            const uint2 b = __ldg((const uint2*) (wp + k0));
            wv = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xFFFF0000u), __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xFFFF0000u));
        } else {
            wv = __ldg((const float4*) (wp + k0));
        }
        const float4 xv = __ldg((const float4*) (xp + k0));
        __syncthreads();
        ws[lc][lrow] = wv.x, ws[lc + 1][lrow] = wv.y, ws[lc + 2][lrow] = wv.z, ws[lc + 3][lrow] = wv.w;
        xs[lc][lrow] = xv.x, xs[lc + 1][lrow] = xv.y, xs[lc + 2][lrow] = xv.z, xs[lc + 3][lrow] = xv.w;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a[4], b[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) a[j] = ws[k][tr + 16 * j], b[j] = xs[k][tt + 16 * j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += b[i] * a[j];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = t0 + tt + 16 * i;
        if (t >= T) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = r0 + tr + 16 * j;
            if (r < M) Y[(size_t) t * ldy + r] = acc[i][j];
        }
    }
}

// ---------------------------------------------------------------- the HC mixer around the products
// k_w_combine + k_pf_xn in one kernel (5 Dec, the same bits): block (stream s, token t) takes the stream's 8 chunks of 256: each
// chunk's combine and sum of squares as k_w_combine's block makes them (sqp kept), then rs and xn as k_pf_xn makes them
__global__ void __launch_bounds__(256) k_pf_cxn(float* __restrict__ res, const float* __restrict__ full, const float* __restrict__ li,
                                                float* __restrict__ sqp, const float* __restrict__ w, __half* __restrict__ xn,
                                                float* __restrict__ rs, float eps) {
    const int s = blockIdx.x, t = blockIdx.y;
    __shared__ float cs[8];
    float r[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int i = s * N + c * 256 + threadIdx.x;
        r[c] = res[(size_t) t * D + i] + full[(size_t) t * N + i % N] * 2.f * sigm(li[t * (LR + HC) + LR + i / N]);
        res[(size_t) t * D + i] = r[c];
        const float q = block_sum(r[c] * r[c]);
        if (threadIdx.x == 0) cs[c] = q, sqp[t * 32 + 8 * s + c] = q;
    }
    __syncthreads();
    float a = 0.f;
    for (int b = 0; b < 8; ++b) a += cs[b];
    const float rsq = rsqrtf(a / N + eps);
    if (threadIdx.x == 0) rs[t * HC + s] = rsq;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int i = s * N + c * 256 + threadIdx.x;
        xn[(size_t) t * D + i] = __float2half_rn(r[c] * rsq * w[i]);
    }
}
// xn (f16, the first product's input) and the streams' rms: blocks (D / 256, T)
__global__ void k_pf_xn(const float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ sqp, __half* __restrict__ xn,
                        float* __restrict__ rs, float eps) {
    const int t = blockIdx.y;
    __shared__ float rsq;
    const int s = blockIdx.x / 8;
    if (threadIdx.x == 0) {
        float a = 0.f;
        for (int b = 0; b < 8; ++b) a += sqp[t * 32 + 8 * s + b];
        rsq = rsqrtf(a / N + eps);
        if (blockIdx.x % 8 == 0) rs[t * HC + s] = rsq;
    }
    __syncthreads();
    const int i = blockIdx.x * 256 + threadIdx.x;
    xn[(size_t) t * D + i] = __float2half_rn(res[(size_t) t * D + i] * rsq * w[i]);
}
// li's 4 inject rows in f32 (di's rows 256..259, xn from res): blocks of 2 tokens, warp (token w / 4, stream w % 4) takes all 4
// rows at once (res and w read once); the streams' partials added in order
__global__ void __launch_bounds__(256) k_pf_inject(const int8_t* __restrict__ q, const __half* __restrict__ d, const float* __restrict__ res,
                                                   const float* __restrict__ w, const float* __restrict__ rs, float* __restrict__ li, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, s4 = warp & 3, t = 2 * blockIdx.x + (warp >> 2);
    __shared__ float part[2][4][HC];
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    if (t < T) {
        const float r = rs[t * HC + s4];
        const float* xr = res + (size_t) t * D + s4 * N;
        const float* wr = w + s4 * N;
#pragma unroll 4
        for (int c = 4 * lane; c < N; c += 128) {
            const float4 xv = *(const float4*) (xr + c), wv = __ldg((const float4*) (wr + c));
            const float x0 = xv.x * r * wv.x, x1 = xv.y * r * wv.y, x2 = xv.z * r * wv.z, x3 = xv.w * r * wv.w;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const size_t row = LR + j;
                a[j] += __half2float(d[row * (D >> 5) + ((s4 * N + c) >> 5)]) * dot_s8x4((uint32_t) __ldg((const int*) (q + row * D + s4 * N + c)), x0, x1, x2, x3);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) a[j] = warp_sum(a[j]);
    if (lane == 0)
#pragma unroll
        for (int j = 0; j < 4; ++j) part[warp >> 2][j][s4] = a[j];
    __syncthreads();
    if (threadIdx.x < 8) {
        const int tl = threadIdx.x >> 2, j = threadIdx.x & 3, tt = 2 * blockIdx.x + tl;
        if (tt < T) li[tt * (LR + HC) + LR + j] = (((part[tl][j][0] + part[tl][j][1]) + part[tl][j][2]) + part[tl][j][3]) * (1.f / HC);
    }
}
// li[t][r] = the 4 streams' partials added in order (they carry the 1/HC already); lo = silu(li) in f16: blocks T of 256
__global__ void k_pf_lo(const float* __restrict__ p, size_t pst, float* __restrict__ li, __half* __restrict__ lo) {
    const int t = blockIdx.x, r = threadIdx.x;
    const size_t e = (size_t) t * LR + r;
    const float v = ((p[e] + p[pst + e]) + p[2 * pst + e]) + p[3 * pst + e];
    li[t * (LR + HC) + r] = v;
    lo[e] = __float2half_rn(silu(v));
}

// ---------------------------------------------------------------- GDN over a chunk
// conv (kernel 4) + silu over q | k | v (4096 channels, x[t < 0] from the state), the L2 norm of the q and k heads:
// blocks (32 heads of 128 channels, T); the same sums as k_w_gdn_conv
__global__ void __launch_bounds__(128) k_pf_gdn_conv(const float* __restrict__ x, int ldx, const float* __restrict__ w, const float* __restrict__ st,
                                                     float* __restrict__ y, float eps) {
    const int t = blockIdx.y, c = blockIdx.x * 128 + threadIdx.x;
    auto xin = [&](int tt) { return tt >= 0 ? x[(size_t) tt * ldx + c] : st[3 * c + 3 + tt]; };
    const float* wc = w + 4 * c;
    const float o = silu(wc[0] * xin(t - 3) + wc[1] * xin(t - 2) + wc[2] * xin(t - 1) + wc[3] * xin(t));
    if (blockIdx.x < 16) {
        const float s = block_sum(o * o);
        y[(size_t) t * 4096 + c] = o * rsqrtf(s + eps);
    } else {
        y[(size_t) t * 4096 + c] = o;
    }
}
// the conv state after the chunk: the last 3 inputs (4096 channels)
__global__ void k_pf_gdn_conv_state(const float* __restrict__ x, int ldx, float* __restrict__ st, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 4096) return;
    float v[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int tt = T - 3 + j;
        v[j] = tt >= 0 ? x[(size_t) tt * ldx + c] : st[3 * c + 3 + tt];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) st[3 * c + j] = v[j];
}
// each (token, value head)'s decay g = exp(softplus(alpha + dt_bias) ssm_a) and beta = sigmoid(beta logit)
__global__ void k_pf_gdn_gb(const float* __restrict__ qkvz, int ld, const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                            float2* __restrict__ gb, int T) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= T * 16) return;
    const int t = e >> 4, h = e & 15;
    const float* ba = qkvz + (size_t) t * ld + 6144;
    const float a = ba[16 + h] + dt_bias[h];
    const float sp = a > 20.f ? a : log1pf(__expf(a));
    gb[e] = make_float2(__expf(sp * ssm_a[h]), sigm(ba[h]));
}
// the recurrence: blocks (16 value heads x 4 quarters), a warp each; lane: column j of the head's state S[i][j] (i < 128) in
// registers. Token after token: S *= g, delta = (v - S^T k) beta, S += k delta, o = S^T q / sqrt(128). The next token's k, q,
// v, g are loaded while the current one is computed. cy [t][4096]: q | k | v after the conv; o [t][2048] before the norm.
__global__ void __launch_bounds__(32) k_pf_gdn_core(float* __restrict__ S, const float* __restrict__ cy, const float2* __restrict__ gb,
                                                    float* __restrict__ o, int T) {
    const int h = blockIdx.x >> 2, lane = threadIdx.x, j = (blockIdx.x & 3) * 32 + lane, kh = h & 7;
    __shared__ float4 ks[32], qs[32];
    float st[128];
    float* Sh = S + (size_t) h * 128 * 128 + j;
#pragma unroll
    for (int i = 0; i < 128; ++i) st[i] = Sh[i * 128];
    float4 kn = __ldg((const float4*) (cy + 1024 + kh * 128) + lane), qn = __ldg((const float4*) (cy + kh * 128) + lane);
    float vn = __ldg(cy + 2048 + h * 128 + j);
    float2 gn = gb[h];
    for (int t = 0; t < T; ++t) {
        const float vc = vn;
        const float2 g = gn;
        __syncwarp();
        ks[lane] = kn;
        qs[lane] = qn;
        __syncwarp();
        if (t + 1 < T) {
            const float* nx = cy + (size_t) (t + 1) * 4096;
            kn = __ldg((const float4*) (nx + 1024 + kh * 128) + lane);
            qn = __ldg((const float4*) (nx + kh * 128) + lane);
            vn = __ldg(nx + 2048 + h * 128 + j);
            gn = gb[(t + 1) * 16 + h];
        }
        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
        for (int i4 = 0; i4 < 32; ++i4) {
            const float4 k4 = ks[i4];
            st[4 * i4] *= g.x;
            st[4 * i4 + 1] *= g.x;
            st[4 * i4 + 2] *= g.x;
            st[4 * i4 + 3] *= g.x;
            p0 += st[4 * i4] * k4.x;
            p1 += st[4 * i4 + 1] * k4.y;
            p2 += st[4 * i4 + 2] * k4.z;
            p3 += st[4 * i4 + 3] * k4.w;
        }
        const float dlt = (vc - ((p0 + p1) + (p2 + p3))) * g.y;
        p0 = p1 = p2 = p3 = 0.f;
#pragma unroll
        for (int i4 = 0; i4 < 32; ++i4) {
            const float4 k4 = ks[i4], q4 = qs[i4];
            st[4 * i4] += k4.x * dlt;
            st[4 * i4 + 1] += k4.y * dlt;
            st[4 * i4 + 2] += k4.z * dlt;
            st[4 * i4 + 3] += k4.w * dlt;
            p0 += st[4 * i4] * q4.x;
            p1 += st[4 * i4 + 1] * q4.y;
            p2 += st[4 * i4 + 2] * q4.z;
            p3 += st[4 * i4 + 3] * q4.w;
        }
        o[(size_t) t * 2048 + h * 128 + j] = ((p0 + p1) + (p2 + p3)) * 0.08838834764831845f;
    }
#pragma unroll
    for (int i = 0; i < 128; ++i) Sh[i * 128] = st[i];
}
// the recurrence with 4 lanes a column: blocks (16 value heads x 4 quarters of 32 columns) of 128 threads (4 warps: one a
// scheduler); thread (column j = 32 quarter + tid / 4, rows 32 r .. 32 r + 31 of S[.][j], r = tid % 4). A token's S^T k and
// S^T q are 4 partial sums added with two shuffles. k, q (rows of 32 at 36 r: the 4 r of a quarter-warp on different banks),
// v, g and beta are staged TB tokens at a time.
__global__ void __launch_bounds__(128) k_pf_gdn_core4(float* __restrict__ S, const float* __restrict__ cy, const float2* __restrict__ gb,
                                                      float* __restrict__ o, int T) {
    constexpr int TB = 16, KP = 4 * 36;   // 20.6 KB of shared memory: 64 blocks fit 56 SMs in one round
    __shared__ __align__(16) float ks[TB][KP], qs[TB][KP];
    __shared__ float vs[TB][32];
    __shared__ float2 gs[TB];
    const int h = blockIdx.x >> 2, q4 = blockIdx.x & 3, kh = h & 7;
    const int tid = threadIdx.x, jl = tid >> 2, r = tid & 3, j = q4 * 32 + jl;
    float st[32];
    float* Sh = S + (size_t) h * 128 * 128 + (size_t) 32 * r * 128 + j;
#pragma unroll
    for (int m = 0; m < 32; ++m) st[m] = Sh[m * 128];
    for (int t0 = 0; t0 < T; t0 += TB) {
        const int nt = min(TB, T - t0);
        __syncthreads();
        for (int e = tid; e < nt * 64; e += 128) {   // k (c < 32) and q (c >= 32), a float4 each
            const int tt = e >> 6, c = e & 63, i4 = c & 31;
            const float* src = cy + (size_t) (t0 + tt) * 4096 + (c < 32 ? 1024 : 0) + kh * 128 + 4 * i4;
            float* dst = (c < 32 ? ks[tt] : qs[tt]) + (i4 >> 3) * 36 + 4 * (i4 & 7);
            *(float4*) dst = __ldg((const float4*) src);
        }
        for (int e = tid; e < nt * 32; e += 128) vs[e >> 5][e & 31] = __ldg(cy + (size_t) (t0 + (e >> 5)) * 4096 + 2048 + h * 128 + q4 * 32 + (e & 31));
        if (tid < nt) gs[tid] = gb[(t0 + tid) * 16 + h];
        __syncthreads();
        for (int tt = 0; tt < nt; ++tt) {
            const float2 g = gs[tt];
            const float* kr = ks[tt] + 36 * r;
            const float* qr = qs[tt] + 36 * r;
            float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
            float4 kk[8];   // the token's k rows, kept for the update
#pragma unroll
            for (int m4 = 0; m4 < 8; ++m4) kk[m4] = *(const float4*) (kr + 4 * m4);
#pragma unroll
            for (int m4 = 0; m4 < 8; ++m4) {
                const float4 k4 = kk[m4];
                st[4 * m4] *= g.x;
                st[4 * m4 + 1] *= g.x;
                st[4 * m4 + 2] *= g.x;
                st[4 * m4 + 3] *= g.x;
                p0 += st[4 * m4] * k4.x;
                p1 += st[4 * m4 + 1] * k4.y;
                p2 += st[4 * m4 + 2] * k4.z;
                p3 += st[4 * m4 + 3] * k4.w;
            }
            float sk = (p0 + p1) + (p2 + p3);
            sk += __shfl_xor_sync(0xffffffffu, sk, 1);
            sk += __shfl_xor_sync(0xffffffffu, sk, 2);
            const float dlt = (vs[tt][jl] - sk) * g.y;
            p0 = p1 = p2 = p3 = 0.f;
#pragma unroll
            for (int m4 = 0; m4 < 8; ++m4) {
                const float4 k4 = kk[m4], qv = *(const float4*) (qr + 4 * m4);
                st[4 * m4] += k4.x * dlt;
                st[4 * m4 + 1] += k4.y * dlt;
                st[4 * m4 + 2] += k4.z * dlt;
                st[4 * m4 + 3] += k4.w * dlt;
                p0 += st[4 * m4] * qv.x;
                p1 += st[4 * m4 + 1] * qv.y;
                p2 += st[4 * m4 + 2] * qv.z;
                p3 += st[4 * m4 + 3] * qv.w;
            }
            float sq = (p0 + p1) + (p2 + p3);
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            if (r == 0) o[(size_t) (t0 + tt) * 2048 + h * 128 + j] = sq * 0.08838834764831845f;
        }
    }
#pragma unroll
    for (int m = 0; m < 32; ++m) Sh[m * 128] = st[m];
}
// o = rms(o) w sigmoid(z) a head (blocks (16, T) of 128), f16 for ssm_out
__global__ void __launch_bounds__(128) k_pf_gdn_norm(const float* __restrict__ o, const float* __restrict__ qkvz, int ld, const float* __restrict__ nw,
                                                     __half* __restrict__ out, float eps) {
    const int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const float ov = o[(size_t) t * 2048 + h * 128 + j];
    const float ss = block_sum(ov * ov);
    out[(size_t) t * 2048 + h * 128 + j] = __float2half_rn(ov * rsqrtf(ss / 128.f + eps) * nw[j] * sigm(qkvz[(size_t) t * ld + 4096 + h * 128 + j]));
}

// ---------------------------------------------------------------- attention over the cache and the chunk
// Blocks: 4 tokens a block, their 8 query heads (32 rows of 256; qkv [t][4608] after k_w_attn_prep, which also put the chunk's
// K, V at pos0 + t); keys 0 .. pos0 + t a row, tiles of 32 keys, an online softmax. Lane (qr = tid / 8, kq = tid % 8): row qr,
// keys kq + 8 m of a tile for the scores, and 8 of every 64 columns of the row's output (4 kq, 32 + 4 kq). out: f16 [t][2048],
// times sigmoid(gate).
__global__ void __launch_bounds__(256) k_pf_attn(const float* __restrict__ qkv, const __half* __restrict__ K, const __half* __restrict__ V,
                                                 int pos0, int T, float scale, __half* __restrict__ out, KvTier kt = KvTier{}) {
    __shared__ float qs[32 * 260];
    __shared__ float kv[32 * 68];
    __shared__ float ps[32 * 33];
    const int tq0 = blockIdx.x * 4, tid = threadIdx.x, qr = tid >> 3, kq = tid & 7;
    const int tok = tq0 + (qr >> 3), hd = qr & 7;
    for (int e = tid; e < 32 * 64; e += 256) {   // the 32 rows' q, float4 a thread
        const int r = e >> 6, c4 = e & 63, tt = min(tq0 + (r >> 3), T - 1);
        *(float4*) (qs + r * 260 + 4 * c4) = *(const float4*) (qkv + (size_t) tt * 4608 + (r & 7) * 512 + 4 * c4);
    }
    const int nk = pos0 + min(tq0 + 4, T);   // keys of the block's last token, + 1
    const int last = pos0 + min(tok, T - 1);   // this row's last key
    float m = -INFINITY, l = 0.f;
    float4 o[4][2];
#pragma unroll
    for (int c = 0; c < 4; ++c) o[c][0] = o[c][1] = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k0 = 0; k0 < nk; k0 += 32) {
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int dc = 0; dc < 256; dc += 64) {
            __syncthreads();
            for (int e = tid; e < 32 * 16; e += 256) {
                const int r = e >> 4, c4 = e & 15;
                *(float4*) (kv + r * 68 + 4 * c4) = k0 + r < nk ? ldh4m(kv_at(K, kt.Kh, kt.bt, k0 + r) + dc + 4 * c4) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
            __syncthreads();
            const float* qrow = qs + qr * 260 + dc;
#pragma unroll 4
            for (int d4 = 0; d4 < 16; ++d4) {
                const float4 qv = *(const float4*) (qrow + 4 * d4);
#pragma unroll
                for (int mm = 0; mm < 4; ++mm) {
                    const float4 kk = *(const float4*) (kv + (kq + 8 * mm) * 68 + 4 * d4);
                    sc[mm] += qv.x * kk.x + qv.y * kk.y + qv.z * kk.z + qv.w * kk.w;
                }
            }
        }
        float mt = -INFINITY;
#pragma unroll
        for (int mm = 0; mm < 4; ++mm) {
            sc[mm] = k0 + kq + 8 * mm <= last ? sc[mm] * scale : -INFINITY;
            mt = fmaxf(mt, sc[mm]);
        }
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 4));
        const float mn = fmaxf(m, mt);   // finite: key k0 <= last always
        const float corr = __expf(m - mn);
        float ls = 0.f;
#pragma unroll
        for (int mm = 0; mm < 4; ++mm) {
            const float pv = __expf(sc[mm] - mn);
            ps[qr * 33 + kq + 8 * mm] = pv;
            ls += pv;
        }
        ls += __shfl_xor_sync(0xffffffffu, ls, 1);
        ls += __shfl_xor_sync(0xffffffffu, ls, 2);
        ls += __shfl_xor_sync(0xffffffffu, ls, 4);
        l = l * corr + ls;
        m = mn;
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int u = 0; u < 2; ++u) o[c][u].x *= corr, o[c][u].y *= corr, o[c][u].z *= corr, o[c][u].w *= corr;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            __syncthreads();
            for (int e = tid; e < 32 * 16; e += 256) {
                const int r = e >> 4, c4 = e & 15;
                *(float4*) (kv + r * 68 + 4 * c4) = k0 + r < nk ? ldh4m(kv_at(V, kt.Vh, kt.bt, k0 + r) + 64 * c + 4 * c4) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
            __syncthreads();
            const int kmax = min(32, nk - k0);
            for (int kk = 0; kk < kmax; ++kk) {
                const float pv = ps[qr * 33 + kk];
                const float4 v0 = *(const float4*) (kv + kk * 68 + 4 * kq), v1 = *(const float4*) (kv + kk * 68 + 32 + 4 * kq);
                o[c][0].x += pv * v0.x, o[c][0].y += pv * v0.y, o[c][0].z += pv * v0.z, o[c][0].w += pv * v0.w;
                o[c][1].x += pv * v1.x, o[c][1].y += pv * v1.y, o[c][1].z += pv * v1.z, o[c][1].w += pv * v1.w;
            }
        }
    }
    if (tok >= T) return;
    const float il = 1.f / l;
    const float* gate = qkv + (size_t) tok * 4608 + hd * 512 + 256;
    __half* orow = out + (size_t) tok * 2048 + hd * 256;
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int col = 64 * c + 32 * u + 4 * kq;
            const float4 v = o[c][u];
            orow[col] = __float2half_rn(v.x * il * sigm(gate[col]));
            orow[col + 1] = __float2half_rn(v.y * il * sigm(gate[col + 1]));
            orow[col + 2] = __float2half_rn(v.z * il * sigm(gate[col + 2]));
            orow[col + 3] = __float2half_rn(v.w * il * sigm(gate[col + 3]));
        }
}

// ---------------------------------------------------------------- MoE over a chunk
// the slots s < n (s = t * 8 + k) that picked expert blockIdx.x: their count
__global__ void k_pf_moe_count(const int* __restrict__ sel, int n, int* __restrict__ cnt) {
    const int e = blockIdx.x;
    int c = 0;
    for (int s = threadIdx.x; s < n; s += blockDim.x) c += sel[s] == e;
    c = (int) block_sum((float) c);
    if (threadIdx.x == 0) cnt[e] = c;
}
// one block of 256 (an expert a thread): each expert's first index into the list, and its tiles of up to BT slots
__global__ void k_pf_moe_scan(const int* __restrict__ cnt, int* __restrict__ off, int4* __restrict__ tiles, int* __restrict__ ntiles, int BT) {
    __shared__ int sc[NEXP_PF], st[NEXP_PF];
    const int e = threadIdx.x;
    const int c = cnt[e], nt = (c + BT - 1) / BT;
    sc[e] = c;
    st[e] = nt;
    __syncthreads();
    for (int o = 1; o < NEXP_PF; o <<= 1) {   // inclusive scans
        const int a = e >= o ? sc[e - o] : 0, b = e >= o ? st[e - o] : 0;
        __syncthreads();
        sc[e] += a;
        st[e] += b;
        __syncthreads();
    }
    const int o0 = sc[e] - c, t0 = st[e] - nt;
    off[e] = o0;
    for (int i = 0; i < nt; ++i) tiles[t0 + i] = make_int4(e, o0 + i * BT, min(BT, c - i * BT), 0);
    if (e == NEXP_PF - 1) *ntiles = st[e];
}
// expert blockIdx.x's slots in order into list[off[e] ..]
__global__ void __launch_bounds__(256) k_pf_moe_list(const int* __restrict__ sel, int n, const int* __restrict__ off, int* __restrict__ list) {
    const int e = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ int wc[8];
    int base = off[e];
    for (int s0 = 0; s0 < n; s0 += 256) {
        const int s = s0 + threadIdx.x;
        const bool hit = s < n && sel[s] == e;
        const unsigned b = __ballot_sync(0xffffffffu, hit);
        if (lane == 0) wc[warp] = __popc(b);
        __syncthreads();
        int before = 0, all = 0;
        for (int w = 0; w < 8; ++w) {
            before += w < warp ? wc[w] : 0;
            all += wc[w];
        }
        if (hit) list[base + before + __popc(b & ((1u << lane) - 1u))] = s;
        base += all;
        __syncthreads();
    }
}
// part[t][r] = (the 8 experts' rows in choice order) + the shared expert's row: blocks (N / 256, T)
__global__ void k_pf_moe_sum(const float* __restrict__ ye, const float* __restrict__ ysh, float* __restrict__ part) {
    const int t = blockIdx.y, r = blockIdx.x * 256 + threadIdx.x;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) s += ye[((size_t) t * 8 + k) * N + r];
    part[(size_t) t * N + r] = s + ysh[(size_t) t * N + r];
}
// the shared expert's h = silu(gate) up, f16 (blocks T of 256; a [t][512]: gate | up)
__global__ void k_pf_swiglu(const float* __restrict__ a, __half* __restrict__ h) {
    const int t = blockIdx.x, i = threadIdx.x;
    h[(size_t) t * FFH + i] = __float2half_rn(silu(a[(size_t) t * 2 * FFH + i]) * a[(size_t) t * 2 * FFH + FFH + i]);
}

// ---------------------------------------------------------------- PLE over a chunk (x[t] = the normed gated values)
// res[t] += gated[t] + silu(w0 x[t-9] + w1 x[t-6] + w2 x[t-3] + w3 x[t]), x[t < 0] = hist[-1 - t]: blocks (D / 256, T)
__global__ void k_pf_ple_conv(const float* __restrict__ xn, const float* __restrict__ w, const float* __restrict__ hist, const float* __restrict__ gated,
                              float* __restrict__ res) {
    const int t = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    auto xin = [&](int tt) { return tt >= 0 ? xn[(size_t) tt * D + c] : hist[(size_t) (-1 - tt) * D + c]; };
    const float o = w[4 * c] * xin(t - 9) + w[4 * c + 1] * xin(t - 6) + w[4 * c + 2] * xin(t - 3) + w[4 * c + 3] * xin(t);
    res[(size_t) t * D + c] += gated[(size_t) t * D + c] + silu(o);
}
// the history after the chunk: hist[k] = x[T - 1 - k]
__global__ void k_pf_ple_hist(const float* __restrict__ xn, float* __restrict__ hist, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float v[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int tt = T - 1 - k;
        v[k] = tt >= 0 ? xn[(size_t) tt * D + c] : hist[(size_t) (-1 - tt) * D + c];
    }
#pragma unroll
    for (int k = 0; k < 9; ++k) hist[(size_t) k * D + c] = v[k];
}

// ---------------------------------------------------------------- the exchange's sum (both cards: card 0's + card 1's)
__global__ void k_pf_add(const float* __restrict__ mine, const float* __restrict__ theirs, float* __restrict__ full, int c, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        full[i] = c == 0 ? mine[i] + theirs[i] : theirs[i] + mine[i];
}
// f16 of n values as HcUp makes mixed_h from mixed (Q4E_PF_HCSPLIT: the rows of mixed copied from the other card)
__global__ void k_pf_f16(const float* __restrict__ x, __half* __restrict__ y, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) y[i] = __float2half_rn(x[i]);
}

// ---------------------------------------------------------------- QSA over a chunk (the tokens at QSA_LONG and after)
// The block scores of T tokens at positions r0 .. r0 + T - 1: sc[t][j] = sum_h relu(q_h . k_j) / sqrt(128) for the token's visible
// blocks j < (r + 1) / 4, the same products in the same order as k_idx_score's (float4 groups in dimension order, heads in order).
// Tiles of 64 tokens x 64 blocks, 4 x 4 a thread; q and Kpool staged 32 dimensions at a time (rows of 9 float4: no conflicts)
template <int JB>   // blocks a thread: 4 (tiles of 64 tokens x 64 blocks) or 8 (64 x 128: fewer shared loads a product)
__global__ void __launch_bounds__(256) k_pf_idx_score(const float* __restrict__ iq, const __half* __restrict__ Kpool, int r0, int T,
                                                      float* __restrict__ sc, int scs, float* __restrict__ gm = nullptr, int gms = 0) {
    constexpr int NB = 16 * JB;   // a tile's blocks
    __shared__ float4 qs[64][9], ks[NB][9];
    const int j0 = blockIdx.x * NB, t0 = blockIdx.y * 64, tid = threadIdx.x;
    const int tn = min(64, T - t0);
    const int nvt = (r0 + t0 + tn) >> 2;   // the tile's last token's visible blocks
    if (j0 >= nvt) return;
    const int tj = tid & 15, ti = tid >> 4;
    float score[4][JB];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < JB; ++j) score[i][j] = 0.f;
    for (int h = 0; h < IDX_H; ++h) {
        float acc[4][JB];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < JB; ++j) acc[i][j] = 0.f;
        for (int d0 = 0; d0 < IDX_D; d0 += 32) {
            __syncthreads();
            for (int e = tid; e < 64 * 8; e += 256) {
                const int row = e >> 3, c4 = e & 7;
                const int t = min(t0 + row, T - 1);
                qs[row][c4] = *(const float4*) (iq + (size_t) t * IDX_H * IDX_D + h * IDX_D + d0 + 4 * c4);
            }
            for (int e = tid; e < NB * 8; e += 256) {
                const int row = e >> 3, c4 = e & 7;
                const int j = min(j0 + row, nvt - 1);
                const float4 v = ldh4(Kpool + (size_t) j * IDX_D + d0 + 4 * c4);
                ks[row][c4] = make_float4(v.y, v.z, v.w, v.x);   // a quarter turn: q's and k's value of a dim in different register banks
            }
            __syncthreads();
#pragma unroll
            for (int c4 = 0; c4 < 8; ++c4) {
                float4 qq[4], kk[JB];
#pragma unroll
                for (int i = 0; i < 4; ++i) qq[i] = qs[ti + 16 * i][c4];
#pragma unroll
                for (int j = 0; j < JB; ++j) kk[j] = ks[tj + 16 * j][c4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < JB; ++j) acc[i][j] += qq[i].x * kk[j].w + qq[i].y * kk[j].x + qq[i].z * kk[j].y + qq[i].w * kk[j].z;
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < JB; ++j) score[i][j] += fmaxf(acc[i][j], 0.f) * 0.08838834764831845f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = t0 + ti + 16 * i;
        const int nv = (r0 + t + 1) >> 2;
        float gmax[JB / 4];   // k_sel_bound's groups: this thread's blocks of tile j0 / 64 + h, quarter tj >> 2
#pragma unroll
        for (int h = 0; h < JB / 4; ++h) gmax[h] = -1.f;
#pragma unroll
        for (int j = 0; j < JB; ++j) {
            const int jj = j0 + tj + 16 * j;
            if (t < T && jj < nv) {
                sc[(size_t) t * scs + jj] = score[i][j];
                gmax[j >> 2] = fmaxf(gmax[j >> 2], score[i][j]);
            }
        }
        if (gm) {   // the four threads of a quarter (tj ^ 1, tj ^ 2: the same ti, the same warp)
#pragma unroll
            for (int h = 0; h < JB / 4; ++h) {
                float v = gmax[h];
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
                if (t < T && (tj & 3) == 0 && (j0 / 64 + h) * 4 < gms) gm[(size_t) t * gms + (j0 / 64 + h) * 4 + (tj >> 2)] = v;
            }
        }
    }
}
// k_pf_idx_score<8> unless Q4E_PF_SC8=0 (the same products in the same order: the same scores; 5 Dec, 64 tokens at 600k: 1.76 ms
// against 2.07, at 30k 0.172 against 0.160)
inline bool sc8_on() {
    static const bool v = [] { const char* e = std::getenv("Q4E_PF_SC8"); return !(e && std::string(e) == "0"); }();
    return v;
}
// the chunked read's QSA attention with K read into registers (5 Dec): blocks (G, T); thread (slice w = warp: dims 32 w .. 32 w + 31,
// position p = lane) takes its 32 dims of K row p straight from memory and makes all 8 heads' partial scores over them (q from shared
// memory, one value a warp: a broadcast); the 8 slices' partials added in slice order, then warp h makes head h's softmax over the
// tile; V staged, thread d = 32 w + lane keeps every head's output dim d. Other sums than k_w_attn3's; its parts' layout
// ([t][block][head][m, l, 256]), so k_pf_attn3c adds the blocks.
// Segments (5 Dec, long contexts): a tile never crosses a multiple of QSA_SEG positions, block g takes the tiles g, g + G, .. in order,
// so the sums are the same whether one launch takes every segment (K, V on the card, or through kt) or one launch a segment takes the
// rows staged from host memory (Ks, Vs: positions seg0 QSA_SEG ..). A launch from segment seg0 > 0 goes on from the blocks' m, l and
// sums in part; every launch leaves them there (empty blocks too: m -inf)
#ifdef Q4E_TITAN
#ifndef Q4E_QSA_SEG
#define Q4E_QSA_SEG 16384   // Titan Xp: 32 MiB reader buffers instead of 128 (-DQ4E_QSA_SEG=65536 through Q4E_NVFLAGS: as on P100)
#endif
constexpr int QSA_SEG = Q4E_QSA_SEG;
#else
constexpr int QSA_SEG = 65536;
#endif
// position p's row in segment s's staging: the segment's rows in order, or with a gather (smap: a block's place among the gathered
// ones, -1 for blocks no list holds: only the padding of a tile asks for those, and gets row 0)
__device__ __forceinline__ size_t seg_row(const int* smap, int p, int s) {
    const int r = p - s * QSA_SEG;
    return smap ? (size_t) max(smap[r >> 2], 0) * 4 + (r & 3) : (size_t) r;
}
// Q4E_PF_GATHER: segment s's blocks any list holds (bits from k_pf_cover) in block order: map[j] their place or -1, list[i] the
// block (global), cnt[0] how many. One block of 1024 threads, half a word of bits a thread (QSA_SEG / 4 blocks: 512 words)
__global__ void __launch_bounds__(1024) k_seg_list(const unsigned* __restrict__ need, int s, int* __restrict__ map, int* __restrict__ list,
                                                   int* __restrict__ cnt) {
    __shared__ int ws[32];
    const int tid = threadIdx.x, w0 = s * (QSA_SEG / 128), word = tid >> 1, half = tid & 1;
    const unsigned bits = (need[w0 + word] >> (16 * half)) & 0xFFFFu;
    const int c = __popc(bits);
    int x = c;   // inclusive prefix over the block's threads
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if ((tid & 31) >= o) x += y;
    }
    if ((tid & 31) == 31) ws[tid >> 5] = x;
    __syncthreads();
    if (tid < 32) {
        int v = ws[tid];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, v, o);
            if (tid >= o) v += y;
        }
        ws[tid] = v;
    }
    __syncthreads();
    int k = x - c + ((tid >> 5) ? ws[(tid >> 5) - 1] : 0);
    for (int i = 0; i < 16; ++i) {
        const int j = word * 32 + 16 * half + i;
        if (bits >> i & 1u) {
            map[j] = k;
            list[k] = s * (QSA_SEG / 4) + j;
            ++k;
        } else map[j] = -1;
    }
#ifdef Q4E_TITAN
    if (tid == (int) blockDim.x - 1) cnt[0] = k;   // QSA_SEG / 64 threads
#else
    if (tid == 1023) cnt[0] = k;
#endif
}
// the listed blocks' 4 rows of K and V from host memory into the staging, in list order: a warp a block, 16-byte loads
__global__ void __launch_bounds__(256) k_seg_gather(const __half* __restrict__ Kh, const __half* __restrict__ Vh, const int* __restrict__ list,
                                                    const int* __restrict__ cnt, __half* __restrict__ Ks, __half* __restrict__ Vs) {
    const int n = cnt[0], lane = threadIdx.x & 31;
    for (int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; i < n; i += (gridDim.x * blockDim.x) >> 5) {
        const size_t b = list[i];
        const uint4* kh = (const uint4*) (Kh + b * 4 * 256);
        const uint4* vh = (const uint4*) (Vh + b * 4 * 256);
        uint4 a[4], c[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) a[u] = kh[lane + 32 * u], c[u] = vh[lane + 32 * u];
        uint4* kd = (uint4*) (Ks + (size_t) i * 4 * 256);
        uint4* vd = (uint4*) (Vs + (size_t) i * 4 * 256);
#pragma unroll
        for (int u = 0; u < 4; ++u) kd[lane + 32 * u] = a[u], vd[lane + 32 * u] = c[u];
    }
}
// VH (5 Dec): the V tile staged as f16 (its values are f16 already: the same products) in the partial scores' place, 25 KB of
// shared memory a block instead of 41, so an SM runs two blocks
template <bool VH>
__global__ void __launch_bounds__(256, VH ? 2 : 1) k_pf_qsa(const float* __restrict__ qkv, const __half* __restrict__ K, const __half* __restrict__ V,
                                                const int* __restrict__ pl, const int* __restrict__ pln, int plstride, float scale,
                                                float* __restrict__ part, KvTier kt = KvTier{}, int seg0 = 0, int seg1 = 1 << 20,
                                                const __half* __restrict__ Ks = nullptr, const __half* __restrict__ Vs = nullptr,
                                                const int* __restrict__ smap = nullptr) {
    const int t = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = pln[t], G = gridDim.x, g = blockIdx.x;
    const int* plist = pl + (size_t) t * plstride;
    float* pp = part + ((size_t) t * G + g) * 8 * 258;
    __shared__ __align__(16) float qs[8][256];
    __shared__ __align__(16) float sb[VH ? 32 * 128 : 32 * 256];   // the 8 slices' partial scores [slice][head][33], then the V tile
    __shared__ __align__(16) float es[32][8];      // [position][head]
    __shared__ float fos[8];
    float (*ps)[8][33] = (float (*)[8][33]) sb;
    float (*vs)[256] = (float (*)[256]) sb;        // VH: __half [32][256]
    __half (*vsh)[256] = (__half (*)[256]) sb;
    const float* qt = qkv + (size_t) t * 4608;
    for (int e = threadIdx.x; e < 8 * 64; e += 256) ((float4*) qs)[e] = *(const float4*) (qt + (e >> 6) * 512 + 4 * (e & 63));
    float m = -INFINITY, l = 0.f, acc[8];   // m, l: head w's (warp w's lanes alike); acc: dim 32 w + lane of each head
    const int d = 32 * w + lane;
    if (seg0 == 0) {
#pragma unroll
        for (int h = 0; h < 8; ++h) acc[h] = 0.f;
    } else {
#pragma unroll
        for (int h = 0; h < 8; ++h) acc[h] = pp[h * 258 + 2 + d];
        m = pp[w * 258], l = pp[w * 258 + 1];
    }
    // the segments in order: list entries [a, b) lie in segment s (the list is ascending), their tiles numbered from tb
    for (int s = 0, a = 0, tb = 0; s < seg1 && a < n; ++s) {
        int lo = a, hi = n;
        const int lim = (s + 1) * QSA_SEG;
        while (lo < hi) {   // b: the first entry at or past the segment's end (every thread alike)
            const int mid = (lo + hi) >> 1;
            if (plist[mid] < lim) lo = mid + 1;
            else hi = mid;
        }
        const int b = lo, nt = (b - a + 31) / 32;
        if (s >= seg0)
            for (int tile = tb + ((g - tb % G) % G + G) % G; tile < tb + nt; tile += G) {
        const int j0 = a + (tile - tb) * 32, jn = min(32, b - j0);
        const int pos = lane < jn ? plist[j0 + lane] : s * QSA_SEG;
        float4 kr[8], vr[8];
        Q4E_ASSERT(!Ks || (pos >= s * QSA_SEG && pos < (s + 1) * QSA_SEG), "q4e chk: k_pf_qsa token %d entry %d of %d position %d segment %d\n",
                   t, j0 + lane, n, pos, s);
        const __half* kp = (Ks ? Ks + seg_row(smap, pos, s) * 256 : kv_at(K, kt.Kh, kt.bt, pos)) + 32 * w;
#pragma unroll
        for (int i = 0; i < 8; ++i) kr[i] = ldh4m(kp + 4 * i);
#pragma unroll
        for (int u = 0; u < 8; ++u) {   // the V tile, as k_w_attn3 loads it
            const int e = threadIdx.x + 256 * u, j = e >> 6, d4 = e & 63;
            const int p = j < jn ? plist[j0 + j] : s * QSA_SEG;
            vr[u] = ldh4m((Vs ? Vs + seg_row(smap, p, s) * 256 : kv_at(V, kt.Vh, kt.bt, p)) + 4 * d4);
        }
        float sp[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) sp[h] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float4 q4 = *(const float4*) &qs[h][32 * w + 4 * i];
                sp[h] += q4.x * kr[i].x;
                sp[h] += q4.y * kr[i].y;
                sp[h] += q4.z * kr[i].z;
                sp[h] += q4.w * kr[i].w;
            }
        __syncthreads();   // the last tile's V is read
#pragma unroll
        for (int h = 0; h < 8; ++h) ps[w][h][lane] = sp[h];
        __syncthreads();
        {   // warp w: head w's scores of the tile and its softmax
            float sv = 0.f;
#pragma unroll
            for (int s = 0; s < 8; ++s) sv += ps[s][w][lane];
            sv = lane < jn ? sv * scale : -INFINITY;
            float mt = sv;
#pragma unroll
            for (int o = 16; o; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
            const float ev = lane < jn ? __expf(sv - mt) : 0.f;
            float lt = ev;
#pragma unroll
            for (int o = 16; o; o >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, o);
            const float nm = fmaxf(m, mt), fo = __expf(m - nm), fc = __expf(mt - nm);
            l = l * fo + lt * fc;
            m = nm;
            es[lane][w] = ev * fc;
            if (lane == 0) fos[w] = fo;
        }
        __syncthreads();   // the partial scores are read
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int e = threadIdx.x + 256 * u, j = e >> 6, d4 = e & 63;
            if (VH) *(uint2*) &vsh[j][4 * d4] = make_uint2(h2u(__floats2half2_rn(vr[u].x, vr[u].y)), h2u(__floats2half2_rn(vr[u].z, vr[u].w)));
            else *(float4*) &vs[j][4 * d4] = vr[u];
        }
        __syncthreads();
        const float4 f0 = *(const float4*) &fos[0], f1 = *(const float4*) &fos[4];
        acc[0] *= f0.x, acc[1] *= f0.y, acc[2] *= f0.z, acc[3] *= f0.w, acc[4] *= f1.x, acc[5] *= f1.y, acc[6] *= f1.z, acc[7] *= f1.w;
        for (int j = 0; j < jn; ++j) {
            const float v = VH ? __half2float(vsh[j][d]) : vs[j][d];
            const float4 e0 = *(const float4*) &es[j][0], e1 = *(const float4*) &es[j][4];
            acc[0] += e0.x * v, acc[1] += e0.y * v, acc[2] += e0.z * v, acc[3] += e0.w * v;
            acc[4] += e1.x * v, acc[5] += e1.y * v, acc[6] += e1.z * v, acc[7] += e1.w * v;
        }
            }
        tb += nt, a = b;
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) pp[h * 258 + 2 + d] = acc[h];
    if (lane == 0) pp[w * 258] = m, pp[w * 258 + 1] = l;
}
// k_pf_qsap (8 Dec, Q4E_PF_QSAP=1): k_pf_qsa with the block's next tile's K and V rows loaded (as they are, f16, into registers)
// while the current one is scored and summed. The same tiles a block (segments, every G-th tile), the same products and sums in
// the same order: the same parts
template <bool VH>
__global__ void __launch_bounds__(256, VH ? 2 : 1) k_pf_qsap(const float* __restrict__ qkv, const __half* __restrict__ K, const __half* __restrict__ V,
                                                 const int* __restrict__ pl, const int* __restrict__ pln, int plstride, float scale,
                                                 float* __restrict__ part, KvTier kt = KvTier{}, int seg0 = 0, int seg1 = 1 << 20,
                                                 const __half* __restrict__ Ks = nullptr, const __half* __restrict__ Vs = nullptr,
                                                 const int* __restrict__ smap = nullptr) {
    const int t = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = pln[t], G = gridDim.x, g = blockIdx.x;
    const int* plist = pl + (size_t) t * plstride;
    float* pp = part + ((size_t) t * G + g) * 8 * 258;
    __shared__ __align__(16) float qs[8][256];
    __shared__ __align__(16) float sb[VH ? 32 * 128 : 32 * 256];
    __shared__ __align__(16) float es[32][8];
    __shared__ float fos[8];
    float (*ps)[8][33] = (float (*)[8][33]) sb;
    float (*vs)[256] = (float (*)[256]) sb;
    __half (*vsh)[256] = (__half (*)[256]) sb;
    const float* qt = qkv + (size_t) t * 4608;
    for (int e = threadIdx.x; e < 8 * 64; e += 256) ((float4*) qs)[e] = *(const float4*) (qt + (e >> 6) * 512 + 4 * (e & 63));
    float m = -INFINITY, l = 0.f, acc[8];
    const int d = 32 * w + lane;
    if (seg0 == 0) {
#pragma unroll
        for (int h = 0; h < 8; ++h) acc[h] = 0.f;
    } else {
#pragma unroll
        for (int h = 0; h < 8; ++h) acc[h] = pp[h * 258 + 2 + d];
        m = pp[w * 258], l = pp[w * 258 + 1];
    }
    // this block's tiles in order, as k_pf_qsa walks them: segment s, its entries [a, b), its tiles from tb, the tile
    int s = 0, a = 0, b = 0, tb = 0, nt = 0, tile = 0;
    auto seg_end = [&](int s_) {   // the first entry at or past segment s_'s end
        int lo = a, hi = n;
        const int lim = (s_ + 1) * QSA_SEG;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (plist[mid] < lim) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    };
    // to the first tile of this block at or after the current state's segment (false: none left)
    auto settle = [&]() {
        for (;;) {
            if (s >= seg1 || a >= n) return false;
            if (s >= seg0 && tile < tb + nt) return true;
            tb += nt, a = b, ++s;
            if (s >= seg1 || a >= n) return false;
            b = seg_end(s), nt = (b - a + 31) / 32;
            tile = tb + ((g - tb % G) % G + G) % G;
        }
    };
    b = seg_end(0), nt = (b - a + 31) / 32, tile = ((g % G) + G) % G;
    uint2 kc[8], vc[8], kn[8], vn[8];
    int cj0 = 0, cjn = 0, cs = 0, nj0 = 0, njn = 0, ns = 0;
    auto fetch = [&](int j0, int jn, int sg, uint2* kr, uint2* vr) {
        const int pos = lane < jn ? plist[j0 + lane] : sg * QSA_SEG;
        const __half* kp = (Ks ? Ks + seg_row(smap, pos, sg) * 256 : kv_at(K, kt.Kh, kt.bt, pos)) + 32 * w;
#pragma unroll
        for (int i = 0; i < 8; ++i) kr[i] = *(const uint2*) (kp + 4 * i);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int e = threadIdx.x + 256 * u, j = e >> 6, d4 = e & 63;
            const int p = j < jn ? plist[j0 + j] : sg * QSA_SEG;
            vr[u] = *(const uint2*) ((Vs ? Vs + seg_row(smap, p, sg) * 256 : kv_at(V, kt.Vh, kt.bt, p)) + 4 * d4);
        }
    };
    bool have = settle();
    if (have) {
        cj0 = a + (tile - tb) * 32, cjn = min(32, b - cj0), cs = s;
        fetch(cj0, cjn, cs, kc, vc);
    }
    while (have) {
        tile += G;
        const bool more = settle();
        if (more) {
            nj0 = a + (tile - tb) * 32, njn = min(32, b - nj0), ns = s;
            fetch(nj0, njn, ns, kn, vn);
        }
        const int jn = cjn;
        float sp[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) sp[h] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 k4 = h4f(kc[i]);
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float4 q4 = *(const float4*) &qs[h][32 * w + 4 * i];
                sp[h] += q4.x * k4.x;
                sp[h] += q4.y * k4.y;
                sp[h] += q4.z * k4.z;
                sp[h] += q4.w * k4.w;
            }
        }
        __syncthreads();   // the last tile's V is read
#pragma unroll
        for (int h = 0; h < 8; ++h) ps[w][h][lane] = sp[h];
        __syncthreads();
        {
            float sv = 0.f;
#pragma unroll
            for (int s8 = 0; s8 < 8; ++s8) sv += ps[s8][w][lane];
            sv = lane < jn ? sv * scale : -INFINITY;
            float mt = sv;
#pragma unroll
            for (int o = 16; o; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
            const float ev = lane < jn ? __expf(sv - mt) : 0.f;
            float lt = ev;
#pragma unroll
            for (int o = 16; o; o >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, o);
            const float nm = fmaxf(m, mt), fo = __expf(m - nm), fc = __expf(mt - nm);
            l = l * fo + lt * fc;
            m = nm;
            es[lane][w] = ev * fc;
            if (lane == 0) fos[w] = fo;
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int e = threadIdx.x + 256 * u, j = e >> 6, d4 = e & 63;
            if (VH) *(uint2*) &vsh[j][4 * d4] = vc[u];
            else *(float4*) &vs[j][4 * d4] = h4f(vc[u]);
        }
        __syncthreads();
        const float4 f0 = *(const float4*) &fos[0], f1 = *(const float4*) &fos[4];
        acc[0] *= f0.x, acc[1] *= f0.y, acc[2] *= f0.z, acc[3] *= f0.w, acc[4] *= f1.x, acc[5] *= f1.y, acc[6] *= f1.z, acc[7] *= f1.w;
        for (int j = 0; j < jn; ++j) {
            const float v = VH ? __half2float(vsh[j][d]) : vs[j][d];
            const float4 e0 = *(const float4*) &es[j][0], e1 = *(const float4*) &es[j][4];
            acc[0] += e0.x * v, acc[1] += e0.y * v, acc[2] += e0.z * v, acc[3] += e0.w * v;
            acc[4] += e1.x * v, acc[5] += e1.y * v, acc[6] += e1.z * v, acc[7] += e1.w * v;
        }
        have = more;
        cjn = njn;
#pragma unroll
        for (int u = 0; u < 8; ++u) kc[u] = kn[u], vc[u] = vn[u];
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) pp[h * 258 + 2 + d] = acc[h];
    if (lane == 0) pp[w * 258] = m, pp[w * 258 + 1] = l;
}
// k_pf_qsa2 (16 Dec, Q4E_PF_QSA2=1): k_pf_qsa's parts bit for bit with fewer instructions and shared-memory reads a product (after
// JahadTK/Project-Neo attnc.cu (MIT), k_qsa_attend_c: q in registers, 4 heads x 2 keys of scores and 8 heads x 4 dims of sums a
// thread, the next rows loaded while a step is used). A block is 64 threads (two warps) for block g of G of token t and takes
// k_pf_qsa's tiles (segments, every G-th tile of 32 list entries) in k_pf_qsa's order, a tile in steps of 8 rows: its K steps, the
// softmax, its V steps.
// - a step's 8 rows go through shared memory as f32: warp w loads rows 4 w .. 4 w + 3 whole (16 bytes a lane, a row a load, where
//   k_pf_qsa's K loads take 8 bytes of 32 rows), converts every value once and stores dims 32 ds + 4 i of a row at
//   buf[row][8 ds + ((i + ds) & 7)] (no bank conflicts); the next step's rows are loaded while this one is used. Lane j resolves
//   tile entry j's row (list, block table or staging map) once a tile, while the tile before is used; a step's loads take the rows
//   from it by shuffle (16 Dec, sm_75: 10.0 -> 8.0 us a token at ~36k against the list read before each step's loads)
// - scores: thread (ds, kp) = (tid & 7, tid >> 3 & 3) of warp w keeps q of heads 4 w .. 4 w + 3, dims 32 ds .. 32 ds + 31 in 128
//   registers and makes keys 2 kp, 2 kp + 1 of the step: k_pf_qsa's slice-ds sums (0, then + q_d k_d for d = 32 ds .. 32 ds + 31 in
//   order), into P[key][slice ds, heads 4 w ..] (slot (2 ds + (w ^ ds >> 2)) ^ (key & 7): no bank conflicts)
// - after a tile's K steps warp w does k_pf_qsa's softmax of heads 4 w .. 4 w + 3 (lane: key): 0 + P0 + .. + P7 in slice order, the
//   scale and mask, the max and sum butterflies, m and l; e and fo into P's slots this thread has read (e of key j: P[j][w ^ (j & 7)],
//   fo: P[0][2 + w])
// - sums: thread tid keeps dims 4 tid .. 4 tid + 3 of all 8 heads, times fo once a tile, then + e_j v_j over the tile's keys in order
// Only the work's split, the loads and the staging differ: every product, sum, max, exp and their order are k_pf_qsa's (its PTX: fma
// chains from 0, add.f32 of the slices from 0, mul / selp / sub / ex2 a head, l = fma(l, fo, lt fc), acc *= fo, acc = fma(e, v, acc)),
// so the parts are the same bits (bench/mb_qsa2.cu: one tier, two tiers through kt, staged segments whole and gathered, G 1-4).
// 16 KB of shared memory and <= 255 registers (sm_60: 252, no spills): four blocks an SM
__global__ void __launch_bounds__(64, 4) k_pf_qsa2(const float* __restrict__ qkv, const __half* __restrict__ K, const __half* __restrict__ V,
                                                   const int* __restrict__ pl, const int* __restrict__ pln, int plstride, float scale,
                                                   float* __restrict__ part, KvTier kt = KvTier{}, int seg0 = 0, int seg1 = 1 << 20,
                                                   const __half* __restrict__ Ks = nullptr, const __half* __restrict__ Vs = nullptr,
                                                   const int* __restrict__ smap = nullptr) {
    const int t = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int n = pln[t], G = gridDim.x, g = blockIdx.x;
    const int* plist = pl + (size_t) t * plstride;
    float* pp = part + ((size_t) t * G + g) * 8 * 258;
    __shared__ float4 buf[8][64];   // a step's 8 rows of K or V as f32
    __shared__ float4 P[32][16];    // the tile's slice sums, then e and fo
    const int ds = tid & 7, kp = (tid >> 3) & 3;
    float4 qr[4][8];   // q of heads 4 w + h, dims 32 ds + 4 i ..
    {
        const float* qt = qkv + (size_t) t * 4608 + 32 * ds;
#pragma unroll
        for (int h = 0; h < 4; ++h)
#pragma unroll
            for (int i = 0; i < 8; ++i) qr[h][i] = *(const float4*) (qt + (4 * w + h) * 512 + 4 * i);
    }
    float acc[8][4], m[4], l[4];   // acc: dims 4 tid .. of head h; m, l: heads 4 w .. (the warp's lanes alike)
    if (seg0 == 0) {
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[h][c] = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) m[h] = -INFINITY, l[h] = 0.f;
    } else {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float2 a0 = *(const float2*) (pp + h * 258 + 2 + 4 * tid), a1 = *(const float2*) (pp + h * 258 + 4 + 4 * tid);
            acc[h][0] = a0.x, acc[h][1] = a0.y, acc[h][2] = a1.x, acc[h][3] = a1.y;
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) m[h] = pp[(4 * w + h) * 258], l[h] = pp[(4 * w + h) * 258 + 1];
    }
    // this block's tiles in k_pf_qsa's order (as k_pf_qsap walks them): segment s, its entries [a, b), its tiles from tb, the tile
    int s = 0, a = 0, b = 0, tb = 0, nt = 0, tile = 0;
    auto seg_end = [&](int s_) {   // the first entry at or past segment s_'s end
        int lo = a, hi = n;
        const int lim = (s_ + 1) * QSA_SEG;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (plist[mid] < lim) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    };
    auto settle = [&]() {   // to the first tile of this block at or after the current state's segment (false: none left)
        for (;;) {
            if (s >= seg1 || a >= n) return false;
            if (s >= seg0 && tile < tb + nt) return true;
            tb += nt, a = b, ++s;
            if (s >= seg1 || a >= n) return false;
            b = seg_end(s), nt = (b - a + 31) / 32;
            tile = tb + ((g - tb % G) % G + G) % G;
        }
    };
    b = seg_end(0), nt = (b - a + 31) / 32, tile = ((g % G) + G) % G;
    // a tile's rows: lane's entry j0 + lane resolved once a tile, a phase ahead (>= 0: a row of the card's K / V, or of the staging
    // with Ks; < 0: ~position in host memory); past the tile's end the segment's first position's row, as k_pf_qsa
    auto rows = [&](int j0, int jn, int sg) {
        const int pos = lane < jn ? plist[j0 + lane] : sg * QSA_SEG;
        Q4E_ASSERT(!Ks || (pos >= sg * QSA_SEG && pos < (sg + 1) * QSA_SEG), "q4e chk: k_pf_qsa2 token %d entry %d of %d position %d segment %d\n",
                   t, j0 + lane, n, pos, sg);
        Q4E_ASSERT(pos >= 0 && pos < (1 << 21), "q4e chk: k_pf_qsa2 position %d\n", pos);
        if (Ks) return (int) seg_row(smap, pos, sg);
        if (!kt.bt) return pos;
        const int sl = kt.bt[pos >> 2];
        return sl >= 0 ? sl * 4 + (pos & 3) : ~pos;
    };
    // a step's rows of K (v false) or V: tile entries 8 k + 4 w + r (r < 4) of the tile whose rows rr has
    uint4 raw[4];
    auto load = [&](int rr, int k, bool v) {
        const __half* stg = v ? Vs : Ks;
        const __half *cd = v ? V : K, *hs = v ? kt.Vh : kt.Kh;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int x = __shfl_sync(0xffffffffu, rr, 8 * k + 4 * w + r);
            const __half* rp = (stg ? stg : x >= 0 ? cd : hs) + (size_t) (x >= 0 ? x : ~x) * 256;
            raw[r] = *(const uint4*) (rp + 8 * lane);
        }
    };
    // a quarter turn (23 Dec): a 128-bit load puts .x .. .w in register banks 0 .. 3, so q's and a key's value of one dim would share a
    // bank (Pascal: a cycle more a product). buf holds dims 4 i + 1, 2, 3, 0 in .x .. .w
    auto turn = [](const float4& v) { return make_float4(v.y, v.z, v.w, v.x); };
    auto store = [&]() {   // lane: dims 8 lane .. 8 lane + 7 = slice lane / 4, its float4s 2 (lane & 3) and + 1
        const int d0 = lane >> 2, i0 = 2 * (lane & 3);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            buf[4 * w + r][8 * d0 + ((i0 + d0) & 7)] = turn(h4f(make_uint2(raw[r].x, raw[r].y)));
            buf[4 * w + r][8 * d0 + ((i0 + 1 + d0) & 7)] = turn(h4f(make_uint2(raw[r].z, raw[r].w)));
        }
    };
    const int vq = 8 * (tid >> 3) + (((tid & 7) + (tid >> 3)) & 7);   // dims 4 tid .. 4 tid + 3 in a row of buf
    bool have = settle();
    int cjn = 0, rc = 0;   // the tile: its entries' count, its rows
    if (have) {
        const int cj0 = a + (tile - tb) * 32;
        cjn = min(32, b - cj0), rc = rows(cj0, cjn, s);
        load(rc, 0, false);
    }
    while (have) {
        const int nst = (cjn + 7) >> 3;   // the tile's steps of K (and of V)
        for (int k = 0; k < nst; ++k) {   // scores: keys 8 k + 2 kp + e (e < 2) of heads 4 w .., slice ds
            __syncthreads();   // the last step's rows are read
            store();
            __syncthreads();
            load(rc, k + 1 < nst ? k + 1 : 0, k + 1 == nst);   // the next step's: K, after the last V's first
            float sc[2][4];
#pragma unroll
            for (int e = 0; e < 2; ++e)
#pragma unroll
                for (int h = 0; h < 4; ++h) sc[e][h] = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 k0 = buf[2 * kp][8 * ds + ((i + ds) & 7)], k1 = buf[2 * kp + 1][8 * ds + ((i + ds) & 7)];
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float4 q4 = qr[h][i];
                    sc[0][h] += q4.x * k0.w;
                    sc[0][h] += q4.y * k0.x;
                    sc[0][h] += q4.z * k0.y;
                    sc[0][h] += q4.w * k0.z;
                    sc[1][h] += q4.x * k1.w;
                    sc[1][h] += q4.y * k1.x;
                    sc[1][h] += q4.z * k1.y;
                    sc[1][h] += q4.w * k1.z;
                }
            }
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int key = 8 * k + 2 * kp + e;
                P[key][(2 * ds + (w ^ (ds >> 2))) ^ (key & 7)] = make_float4(sc[e][0], sc[e][1], sc[e][2], sc[e][3]);
            }
        }
        // the next tile and its rows (read while this one's softmax and sums are made)
        tile += G;
        const bool more = settle();
        int njn = cjn, rn = rc;
        if (more) {
            const int nj0 = a + (tile - tb) * 32;
            njn = min(32, b - nj0), rn = rows(nj0, njn, s);
        }
        __syncthreads();   // the tile's slice sums
        {
            const int jn = cjn;
            float sv[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int s8 = 0; s8 < 8; ++s8) {
                const float4 p = P[lane][(2 * s8 + (w ^ (s8 >> 2))) ^ (lane & 7)];
                sv[0] += p.x, sv[1] += p.y, sv[2] += p.z, sv[3] += p.w;
            }
            float ef[4], fof[4];
#pragma unroll
            for (int h = 0; h < 4; ++h) {   // k_pf_qsa's softmax of head 4 w + h
                const float sh = lane < jn ? sv[h] * scale : -INFINITY;
                float mt = sh;
#pragma unroll
                for (int o = 16; o; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
                const float ev = lane < jn ? __expf(sh - mt) : 0.f;
                float lt = ev;
#pragma unroll
                for (int o = 16; o; o >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, o);
                const float nm = fmaxf(m[h], mt), fo = __expf(m[h] - nm), fc = __expf(mt - nm);
                l[h] = __fmaf_rn(l[h], fo, __fmul_rn(lt, fc));   // k_pf_qsa's l * fo + lt * fc as nvcc contracts it there
                m[h] = nm;
                ef[h] = ev * fc;
                fof[h] = fo;
            }
            P[lane][w ^ (lane & 7)] = make_float4(ef[0], ef[1], ef[2], ef[3]);
            if (lane == 0) P[0][2 + w] = make_float4(fof[0], fof[1], fof[2], fof[3]);
        }
        for (int k = 0; k < nst; ++k) {   // sums: keys 8 k + j (j < 8) of the tile, in order
            __syncthreads();   // the last step's rows are read (and the softmax's e and fo written)
            store();
            __syncthreads();
            const bool last = k + 1 == nst;
            load(last ? rn : rc, last ? 0 : k + 1, !last);   // the next step's: V, after the last the next tile's first K (or rows read)
            if (k == 0) {
                const float4 f0 = P[0][2], f1 = P[0][3];
                const float f[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
#pragma unroll
                for (int h = 0; h < 8; ++h)
#pragma unroll
                    for (int c = 0; c < 4; ++c) acc[h][c] *= f[h];
            }
            auto add = [&](int j) {
                const int key = 8 * k + j;
                const float4 v = buf[j][vq], e0 = P[key][j], e1 = P[key][1 ^ j];
                const float e[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    acc[h][0] += e[h] * v.w;
                    acc[h][1] += e[h] * v.x;
                    acc[h][2] += e[h] * v.y;
                    acc[h][3] += e[h] * v.z;
                }
            };
            if (8 * k + 8 <= cjn) {
#pragma unroll
                for (int j = 0; j < 8; ++j) add(j);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (8 * k + j < cjn) add(j);
            }
        }
        cjn = njn, rc = rn, have = more;
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        *(float2*) (pp + h * 258 + 2 + 4 * tid) = make_float2(acc[h][0], acc[h][1]);
        *(float2*) (pp + h * 258 + 4 + 4 * tid) = make_float2(acc[h][2], acc[h][3]);
    }
    if (lane == 0)
#pragma unroll
        for (int h = 0; h < 4; ++h) pp[(4 * w + h) * 258] = m[h], pp[(4 * w + h) * 258 + 1] = l[h];
}
// Q4E_PF_TIMING's coverage: the blocks of 4 positions any of T tokens' QSA lists hold, as bits (block b: bit b & 31 of word b >> 5)
__global__ void k_pf_cover(const int* __restrict__ pl, const int* __restrict__ pln, int plstride, unsigned* __restrict__ bits) {
    const int t = blockIdx.x, n = pln[t];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int b = pl[(size_t) t * plstride + i] >> 2;
        atomicOr(bits + (b >> 5), 1u << (b & 31));
    }
}
__global__ void k_pf_popc(const unsigned* __restrict__ bits, int n, unsigned long long* __restrict__ out) {
    unsigned long long c = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) c += __popc(bits[i]);
    atomicAdd(out, c);
}
// k_pf_qsa with the V tile in f16 unless Q4E_PF_QSAH=0 (the same sums)
inline bool qsa_vh() {
    static const bool v = [] { const char* e = std::getenv("Q4E_PF_QSAH"); return !(e && std::string(e) == "0"); }();
    return v;
}
inline bool qsa_pf() {   // k_pf_qsap unless Q4E_PF_QSAP=0 (8 Dec: the same bits; 36k read 19.40 -> 19.00 s, 137k 76.5 -> 75.1 s)
    static const bool v = [] { const char* e = std::getenv("Q4E_PF_QSAP"); return !(e && std::string(e) == "0"); }();
    return v;
}
inline bool qsa2_on() {   // k_pf_qsa2 with Q4E_PF_QSA2=1, before Q4E_PF_QSAP (16 Dec: the parts of k_pf_qsa and k_pf_qsap bit for bit; bench/mb_qsa2.cu)
    static const bool v = [] { const char* e = std::getenv("Q4E_PF_QSA2"); return e && std::string(e) == "1"; }();
    return v;
}
template <class... A>
inline void pf_qsa(dim3 grid, cudaStream_t st, A... a) {
    if (qsa2_on()) {
        k_pf_qsa2<<<grid, 64, 0, st>>>(a...);
        return;
    }
    if (qsa_pf()) {
        if (qsa_vh()) k_pf_qsap<true><<<grid, 256, 0, st>>>(a...);
        else k_pf_qsap<false><<<grid, 256, 0, st>>>(a...);
        return;
    }
    if (qsa_vh()) k_pf_qsa<true><<<grid, 256, 0, st>>>(a...);
    else k_pf_qsa<false><<<grid, 256, 0, st>>>(a...);
}
// k_w_attn3's blocks (G a token, every token sparse) added in block order as k_w_attn3c, times sigmoid(gate), to f16 [t][2048]
__global__ void __launch_bounds__(256) k_pf_attn3c(const float* __restrict__ part, int G, const int* __restrict__ pln, const float* __restrict__ qkv,
                                                   __half* __restrict__ out) {
    const int t = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const int S = min(G, (pln[t] + 31) / 32);
    const float* pp = part + (size_t) t * G * 8 * 258 + h * 258;
    float M = -INFINITY;
    for (int b = 0; b < S; ++b) M = fmaxf(M, pp[(size_t) b * 8 * 258]);
    float L = 0.f, o = 0.f;
    for (int b = 0; b < S; ++b) {
        const float mb = pp[(size_t) b * 8 * 258];
        const float f = __expf(mb - M);
        L += pp[(size_t) b * 8 * 258 + 1] * f;
        o += pp[(size_t) b * 8 * 258 + 2 + d] * f;
    }
    const float* qh = qkv + (size_t) t * 4608 + (size_t) h * 512;
    out[(size_t) t * 2048 + h * 256 + d] = __float2half_rn(o / L * sigm(qh[256 + d]));
}

// ---------------------------------------------------------------- the MTP layer's input over a chunk (k_mtp_in, f16 out)
// blocks (HC + 1, T): block s < HC: x[s][t][N..2N) = rms(h[t] stream s) hnorm[s]; block HC: x[s][t][0..N) = rms(e[t]) enorm
__global__ void k_pf_mtp_in(const float* __restrict__ e, const float* __restrict__ h, const float* __restrict__ enorm, const float* __restrict__ hnorm,
                            __half* __restrict__ x, int T, float eps) {
    const int t = blockIdx.y, b = blockIdx.x;
    const float* src = b < HC ? h + (size_t) t * D + b * N : e + (size_t) t * N;
    float sq = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) sq += src[i] * src[i];
    sq = block_sum(sq);
    const float r = rsqrtf(sq / N + eps);
    if (b < HC) {
        __half* o = x + ((size_t) b * T + t) * 2 * N + N;
        for (int i = threadIdx.x; i < N; i += blockDim.x) o[i] = __float2half_rn(src[i] * r * hnorm[b * N + i]);
    } else {
        for (int i = threadIdx.x; i < N; i += blockDim.x) {
            const __half v = __float2half_rn(src[i] * r * enorm[i]);
            for (int c = 0; c < HC; ++c) x[((size_t) c * T + t) * 2 * N + i] = v;
        }
    }
}

// Q4E_PF_EH5 (21 Dec): y[t][s N + i] += e[t][i] for the HC streams s: the next token's part of the MTP layer's input projection
__global__ void k_pf_eh_add(const float* __restrict__ e, float* __restrict__ y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i < D) y[(size_t) t * D + i] += e[(size_t) t * N + (i & (N - 1))];
}

}  // namespace pf
}  // namespace q4e
