// p5000_rows.cuh (2026-12-10): a decode window's routed experts on Quadro P5000 (sm_61), FNX_P5000_ROWS=1.
// p100_moe_rows.cuh's row kernels multiply weights and activations with __hfma2, i.e. in f16: on GP100 FP16 runs at half the f32 rate,
// on GP104 at 1/64 of it, so the same half2 products would make a decode token's expert rows cost tens of times their f32 work. Here
// (the design of the M40 port, m40_moe_rows.cuh on origin/m40-2x, adapted to the split engine's f16 activation rows):
//   - the job's token rows are converted to f32 once, a group's worth at a time, into shared memory, where every lane reads the same
//     address;
//   - the grids stay ggml's bytes (8 or 4 bytes an entry, in shared memory), a byte becomes a float with a byte permute into 2^23 and
//     one add, and a sign is a shift and an xor of the value's bit (no sign tables);
//   - a run's grid products are summed unscaled per token and its scale goes on once (twice for the types with a scale a half run);
//   - a lane owns a row and its TT tokens' sums, so a block is 128 rows of the expert by the job's 1 .. 16 tokens.
// FNX_P5000_DP4A=1 (default off): the table types run on int8 activations with native DP4A instead: each 32-value activation run is
// quantized once to q8 (d in f32) in shared memory by 8 lanes, the run's 8 signed grid words are formed in registers, and each token's
// dot is 8 DP4A (4 MACs an instruction, GP104's full-rate DP4A) times the exact weight scale. Lossy against the f32 activations (the
// f32 row kernel stays the default); the q4x_patch types Q4_K, Q5_K and Q6_KH have no DP4A path and stay on the f32 one.
// Types: the IQ3_S set's gate|up IQ3_XXS and IQ2_S, its down IQ4_NL and Q4_0 (Q2_0 is repacked to Q4_0 at load, tensor_convert.hpp;
// the case stays for engines that read it raw), and the q4x_patch types Q4_K, Q5_K, Q6_KH and IQ4_XS (p5_dq, ggml's dequantize_row_*
// in f32) besides the other table types p100_moe_rows.cuh handles. Any other stays on its kernels.
#pragma once

#include "env.hpp"
#include "p5000_pf_gemm.cuh"

namespace fnx {
namespace {

constexpr int kP5RT = 128;   // threads (rows) a block

// the type's table in shared memory, in 16-byte units: ggml's grids as they are (8 bytes or 4 an entry), IQ4_NL's 16 values as floats
template <int TY> struct P5RTabU { static constexpr int n = 0; };
template <> struct P5RTabU<16> { static constexpr int n = 256 * 8 / 16; };
template <> struct P5RTabU<17> { static constexpr int n = 512 * 8 / 16; };
template <> struct P5RTabU<22> { static constexpr int n = 1024 * 8 / 16; };
template <> struct P5RTabU<18> { static constexpr int n = 256 * 4 / 16; };
template <> struct P5RTabU<21> { static constexpr int n = 512 * 4 / 16; };
template <> struct P5RTabU<20> { static constexpr int n = 4; };
template <> struct P5RTabU<23> { static constexpr int n = 4; };

template <int TY, int NT = kP5RT>
__device__ __forceinline__ void p5r_stage(uint4* tab, const int tid) {
    auto cp = [&](const void* from, int n) {   // 8 bytes a load: ggml's tables are 8-byte aligned, not 16
        for (int i = tid; i < 2 * n; i += NT) reinterpret_cast<uint2*>(tab)[i] = __ldg(reinterpret_cast<const uint2*>(from) + i);
    };
    if constexpr (TY == 16) cp(iq2xxs_grid, P5RTabU<16>::n);
    else if constexpr (TY == 17) cp(iq2xs_grid, P5RTabU<17>::n);
    else if constexpr (TY == 22) cp(iq2s_grid, P5RTabU<22>::n);
    else if constexpr (TY == 18) cp(iq3xxs_grid, P5RTabU<18>::n);
    else if constexpr (TY == 21) cp(iq3s_grid, P5RTabU<21>::n);
    else if constexpr (TY == 20 || TY == 23) {
        if (tid < 16) reinterpret_cast<float*>(tab)[tid] = float(kvalues_iq4nl[tid]);
    }
}

// byte k of w as a float: the byte into the mantissa of 2^23, then 2^23 off (a permute and an add; I2F is quarter rate)
__device__ __forceinline__ float p5r_byte(const uint32_t w, const int k) { return __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7440u | k)) - 8388608.0f; }
// a small integer as a float the same way
__device__ __forceinline__ float p5r_i(const uint32_t u) { return __uint_as_float(0x4B000000u | u) - 8388608.0f; }
// 8 grid bytes (g.x: values 0-3, g.y: 4-7) with value j negative where bit j of s8 is set
__device__ __forceinline__ void p5r_g8(const uint2 g, const uint32_t s8, float (&v)[8]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __uint_as_float(__float_as_uint(p5r_byte(g.x, i)) ^ ((s8 << (31 - i)) & 0x80000000u));
        v[4 + i] = __uint_as_float(__float_as_uint(p5r_byte(g.y, i)) ^ ((s8 << (27 - i)) & 0x80000000u));
    }
}
// ksigns_iq2xs: 7 sign bits and an eighth that makes their count even
__device__ __forceinline__ uint32_t p5r_s7(const uint32_t s7) { return s7 | ((__popc(s7) & 1u) << 7); }

// the staged rows (xs: [token][XS] floats) at value `at` of the chunk times v, into each token's partial sum
template <int TT, int XS>
__device__ __forceinline__ void p5r_mac(const float (&v)[8], const float* xs, const int at, const int n, float (&p)[TT]) {
#pragma unroll
    for (int k = 0; k < TT; ++k) {
        if (k >= n) continue;
        const float4 a = *reinterpret_cast<const float4*>(xs + k * XS + at), b = *reinterpret_cast<const float4*>(xs + k * XS + at + 4);
        float q0 = p[k], q1 = 0.0f;   // two chains: half the dependent adds
        q0 = fmaf(v[0], a.x, q0); q1 = fmaf(v[1], a.y, q1); q0 = fmaf(v[2], a.z, q0); q1 = fmaf(v[3], a.w, q1);
        q0 = fmaf(v[4], b.x, q0); q1 = fmaf(v[5], b.y, q1); q0 = fmaf(v[6], b.z, q0); q1 = fmaf(v[7], b.w, q1);
        p[k] = q0 + q1;
    }
}
template <int TT>
__device__ __forceinline__ void p5r_scale(const float d, float (&p)[TT], float (&s)[TT], const int n) {
#pragma unroll
    for (int k = 0; k < TT; ++k)
        if (k < n) s[k] = fmaf(d, p[k], s[k]), p[k] = 0.0f;
}

// run IB of the group W (its first byte at word 0): ggml's dequantize_row_* in f32, piece by piece of 8 values; xs holds the chunk
template <int TY, int TT, int XS, int IB>
__device__ __forceinline__ void p5r_run(const uint32_t (&W)[kGrW<TY>], const uint4* tab, const float* xs, const int n, float (&s)[TT]) {
    float p[TT];
#pragma unroll
    for (int k = 0; k < TT; ++k) p[k] = 0.0f;
    constexpr int AT = 32 * IB;   // the run's first value in the chunk
    float v[8];
    if constexpr (TY == 16) {   // IQ2_XXS: 4 grid bytes, then 4 x 7 sign bits and the scale's 4
        const uint2* grid = reinterpret_cast<const uint2*>(tab);
        const uint32_t gi = g16<2 + 8 * IB>(W) | (g16<4 + 8 * IB>(W) << 16), aux = g16<6 + 8 * IB>(W) | (g16<8 + 8 * IB>(W) << 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p5r_g8(grid[(gi >> (8 * j)) & 255], p5r_s7((aux >> (7 * j)) & 127), v);
            p5r_mac<TT, XS>(v, xs, AT + 8 * j, n, p);
        }
        p5r_scale<TT>(h2f(uint16_t(g16<0>(W))) * (0.5f + float(aux >> 28)) * 0.25f, p, s, n);
    } else if constexpr (TY == 17) {   // IQ2_XS: 4 x (9-bit grid index, 7 sign bits), a scale nibble a half run
        const uint2* grid = reinterpret_cast<const uint2*>(tab);
        const uint32_t q01 = g16<2 + 8 * IB>(W) | (g16<4 + 8 * IB>(W) << 16), q23 = g16<6 + 8 * IB>(W) | (g16<8 + 8 * IB>(W) << 16);
        const uint32_t sc = g8<66 + IB>(W);
        const float d = h2f(uint16_t(g16<0>(W))) * 0.25f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = ((j < 2 ? q01 : q23) >> (16 * (j & 1))) & 0xffff;
            p5r_g8(grid[q & 511], p5r_s7(q >> 9), v);
            p5r_mac<TT, XS>(v, xs, AT + 8 * j, n, p);
            if (j == 1) p5r_scale<TT>(d * (0.5f + float(sc & 15)), p, s, n);
        }
        p5r_scale<TT>(d * (0.5f + float(sc >> 4)), p, s, n);
    } else if constexpr (TY == 22) {   // IQ2_S: grid low bytes, sign bytes, 2 high bits a piece in qh, a scale nibble a half run
        const uint2* grid = reinterpret_cast<const uint2*>(tab);
        const uint32_t lo = g16<2 + 4 * IB>(W) | (g16<4 + 4 * IB>(W) << 16), sb = g16<34 + 4 * IB>(W) | (g16<36 + 4 * IB>(W) << 16);
        const uint32_t qh = g8<66 + IB>(W), sc = g8<74 + IB>(W);
        const float d = h2f(uint16_t(g16<0>(W))) * 0.25f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p5r_g8(grid[((lo >> (8 * j)) & 255) | ((qh << (8 - 2 * j)) & 0x300u)], (sb >> (8 * j)) & 255, v);
            p5r_mac<TT, XS>(v, xs, AT + 8 * j, n, p);
            if (j == 1) p5r_scale<TT>(d * (0.5f + float(sc & 15)), p, s, n);
        }
        p5r_scale<TT>(d * (0.5f + float(sc >> 4)), p, s, n);
    } else if constexpr (TY == 18) {   // IQ3_XXS: 8 grid bytes (4 values each), then the signs and scale word
        const uint32_t* grid = reinterpret_cast<const uint32_t*>(tab);
        const uint32_t w0 = g16<2 + 8 * IB>(W), w1 = g16<4 + 8 * IB>(W), w2 = g16<6 + 8 * IB>(W), w3 = g16<8 + 8 * IB>(W);
        const uint32_t aux = g16<66 + 4 * IB>(W) | (g16<68 + 4 * IB>(W) << 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wj = j == 0 ? w0 : j == 1 ? w1 : j == 2 ? w2 : w3;
            p5r_g8(make_uint2(grid[wj & 255], grid[wj >> 8]), p5r_s7((aux >> (7 * j)) & 127), v);
            p5r_mac<TT, XS>(v, xs, AT + 8 * j, n, p);
        }
        p5r_scale<TT>(h2f(uint16_t(g16<0>(W))) * (0.5f + float(aux >> 28)) * 0.5f, p, s, n);
    } else if constexpr (TY == 21) {   // IQ3_S: 8 grid bytes and a ninth bit each in qh, sign bytes, a scale nibble a run
        const uint32_t* grid = reinterpret_cast<const uint32_t*>(tab);
        const uint32_t w0 = g16<2 + 8 * IB>(W), w1 = g16<4 + 8 * IB>(W), w2 = g16<6 + 8 * IB>(W), w3 = g16<8 + 8 * IB>(W);
        const uint32_t sb = g16<74 + 4 * IB>(W) | (g16<76 + 4 * IB>(W) << 16), qh = g8<66 + IB>(W);
        const uint32_t sc = (g8<106 + IB / 2>(W) >> (4 * (IB & 1))) & 15;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wj = j == 0 ? w0 : j == 1 ? w1 : j == 2 ? w2 : w3;
            const uint32_t i1 = (wj & 255) | ((qh << (8 - 2 * j)) & 256), i2 = (wj >> 8) | ((qh << (7 - 2 * j)) & 256);
            p5r_g8(make_uint2(grid[i1], grid[i2]), (sb >> (8 * j)) & 255, v);
            p5r_mac<TT, XS>(v, xs, AT + 8 * j, n, p);
        }
        p5r_scale<TT>(h2f(uint16_t(g16<0>(W))) * float(1 + 2 * sc), p, s, n);
    } else if constexpr (TY == 20 || TY == 2) {   // IQ4_NL (kvalues) or Q4_0 (nibble - 8): blocks of 32, value i low nibble of qs[i], 16 + i high
        constexpr int B = 18 * IB;
        const uint32_t q0 = g16<B + 2>(W) | (g16<B + 4>(W) << 16), q1 = g16<B + 6>(W) | (g16<B + 8>(W) << 16);
        const uint32_t q2 = g16<B + 10>(W) | (g16<B + 12>(W) << 16), q3 = g16<B + 14>(W) | (g16<B + 16>(W) << 16);
        const float* kv = reinterpret_cast<const float*>(tab);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t a = j & 1 ? q2 : q0, b = j & 1 ? q3 : q1, sh = j < 2 ? 0 : 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t na = (a >> (8 * i + sh)) & 15, nb = (b >> (8 * i + sh)) & 15;
                if constexpr (TY == 20) v[i] = kv[na], v[4 + i] = kv[nb];
                else v[i] = p5r_i(na) - 8.0f, v[4 + i] = p5r_i(nb) - 8.0f;
            }
            p5r_mac<TT, XS>(v, xs, AT + 8 * j, n, p);
        }
        p5r_scale<TT>(h2f(uint16_t(g16<B>(W))), p, s, n);
    } else if constexpr (TY == 12 || TY == 13 || TY == 46 || TY == 23) {   // q4x_patch.py: decoded to f32 weights, as the prompt path
        float w[32];
        p5_dq<TY, IB>(W, tab, w);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v[8] = {w[8 * j + 0], w[8 * j + 1], w[8 * j + 2], w[8 * j + 3],
                                w[8 * j + 4], w[8 * j + 5], w[8 * j + 6], w[8 * j + 7]};
            p5r_mac<TT, XS>(v, xs, AT + 8 * j, n, p);
        }
        p5r_scale<TT>(1.0f, p, s, n);
    } else {   // Q2_0: blocks of 64, 2 bits a value (code - 1); run IB is half IB & 1 of block IB >> 1
        constexpr int B = 18 * (IB >> 1), H = 8 * (IB & 1);
        const uint32_t ql = g16<B + 2 + H>(W) | (g16<B + 4 + H>(W) << 16), qh = g16<B + 6 + H>(W) | (g16<B + 8 + H>(W) << 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t c = ((j < 2 ? ql : qh) >> (16 * (j & 1))) & 0xffff;
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = p5r_i((c >> (2 * i)) & 3) - 1.0f;
            p5r_mac<TT, XS>(v, xs, AT + 8 * j, n, p);
        }
        p5r_scale<TT>(h2f(uint16_t(g16<B>(W))), p, s, n);
    }
}

template <int TY, int TT, int XS>
__device__ __forceinline__ void p5r_group(const uint32_t (&W)[kGrW<TY>], const uint4* tab, const float* xs, const int n, const int cw, float (&s)[TT]) {
    if constexpr (kRunsGr<TY> == 8) {
        p5r_run<TY, TT, XS, 0>(W, tab, xs, n, s);
        p5r_run<TY, TT, XS, 1>(W, tab, xs, n, s);
        p5r_run<TY, TT, XS, 2>(W, tab, xs, n, s);
        p5r_run<TY, TT, XS, 3>(W, tab, xs, n, s);
        p5r_run<TY, TT, XS, 4>(W, tab, xs, n, s);
        p5r_run<TY, TT, XS, 5>(W, tab, xs, n, s);
        p5r_run<TY, TT, XS, 6>(W, tab, xs, n, s);
        p5r_run<TY, TT, XS, 7>(W, tab, xs, n, s);
    } else {
        p5r_run<TY, TT, XS, 0>(W, tab, xs, n, s);
        if (cw > 32) p5r_run<TY, TT, XS, 1>(W, tab, xs, n, s);   // a partial last chunk of one 32-value block (IQ4_NL, Q4_0)
        if (cw > 64) p5r_run<TY, TT, XS, 2>(W, tab, xs, n, s);
        if (cw > 96) p5r_run<TY, TT, XS, 3>(W, tab, xs, n, s);
    }
}

// ---- FNX_P5000_DP4A: int8 activations and DP4A on the table types
// the type's table in shared memory for the DP4A kernels: the grids as they are, IQ4_NL's 16 values as int8 (16 bytes), not floats
template <int TY, int NT = kP5RT>
__device__ __forceinline__ void p5r_stage_dp(uint4* tab, const int tid) {
    auto cp = [&](const void* from, int n) {
        for (int i = tid; i < 2 * n; i += NT) reinterpret_cast<uint2*>(tab)[i] = __ldg(reinterpret_cast<const uint2*>(from) + i);
    };
    if constexpr (TY == 16) cp(iq2xxs_grid, P5RTabU<16>::n);
    else if constexpr (TY == 22) cp(iq2s_grid, P5RTabU<22>::n);
    else if constexpr (TY == 18) cp(iq3xxs_grid, P5RTabU<18>::n);
    else if constexpr (TY == 21) cp(iq3s_grid, P5RTabU<21>::n);
    else if constexpr (TY == 20 || TY == 23) {
        if (tid < 16) reinterpret_cast<int8_t*>(tab)[tid] = kvalues_iq4nl[tid];
    }
}

// 8 four-bit indices in q4 looked up in a 16-entry int8 table (4 words): x the even indices (low nibbles), y the odd (high nibbles)
__device__ __forceinline__ int2 p5r_tbl16(const uint32_t q4, const uint32_t* const t32) {
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t lo0 = __byte_perm(t32[0], t32[1], q4), hi0 = __byte_perm(t32[2], t32[3], q4);
    const uint32_t lo1 = __byte_perm(t32[0], t32[1], q4 >> 16), hi1 = __byte_perm(t32[2], t32[3], q4 >> 16);
    const uint32_t t0 = __byte_perm(lo0, hi0, sel), t1 = __byte_perm(lo1, hi1, sel >> 16);
    return make_int2(__byte_perm(t0, t1, 0x6420), __byte_perm(t0, t1, 0x7531));
}

// four f16 values a lane, 8 lanes a 32-value run: quantize to int8 words with the run's amax as k_quantize's block_q8_1 (d in f32)
__device__ __forceinline__ void p5r_q8_4(const float2 f0, const float2 f1, const bool active, uint32_t& w, float& d) {
    float amax = active ? fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))) : 0.0f;
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
    d = amax / 127.0f;
    int q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    if (active && amax > 0.0f) {
        const float inv = 1.0f / d;
        q0 = __float2int_rn(f0.x * inv);
        q1 = __float2int_rn(f0.y * inv);
        q2 = __float2int_rn(f1.x * inv);
        q3 = __float2int_rn(f1.y * inv);
    }
    w = (uint32_t(q0) & 255u) | ((uint32_t(q1) & 255u) << 8) | ((uint32_t(q2) & 255u) << 16) | ((uint32_t(q3) & 255u) << 24);
}

// run IB of a group, DP4A: decode the run's 8 signed grid words once, then each token's 8 DP4A against the staged q8 words.
// xb is the chunk's staged words for token 0: [run][8 int8 words], then [RUNS] floats d (RUNS = kRunsGr<TY>), token stride TS words
template <int TY, int TT, int TS, int IB>
__device__ __forceinline__ void p5r_dp_run(const uint32_t (&W)[kGrW<TY>], const uint4* tab, const uint32_t* xb, const int n, float (&s)[TT]) {
    constexpr int RUNS = kRunsGr<TY>;
    uint32_t gw[8];
    float scf = 1.0f, scf0 = 0.0f, scf1 = 0.0f;
    if constexpr (TY == 16) {   // IQ2_XXS
        const uint2* grid = reinterpret_cast<const uint2*>(tab);
        const uint32_t gi = g16<2 + 8 * IB>(W) | (g16<4 + 8 * IB>(W) << 16), aux = g16<6 + 8 * IB>(W) | (g16<8 + 8 * IB>(W) << 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 g = grid[(gi >> (8 * j)) & 255];
            const uint32_t signs = p5r_s7((aux >> (7 * j)) & 127) * 0x01010101u;
            const uint32_t s0 = __vcmpne4(signs & 0x08040201u, 0u), s1 = __vcmpne4(signs & 0x80402010u, 0u);
            gw[2 * j] = __vsub4(g.x ^ s0, s0);
            gw[2 * j + 1] = __vsub4(g.y ^ s1, s1);
        }
        scf = h2f(uint16_t(g16<0>(W))) * (0.5f + float(aux >> 28)) * 0.25f;
    } else if constexpr (TY == 22) {   // IQ2_S
        const uint2* grid = reinterpret_cast<const uint2*>(tab);
        const uint32_t lo = g16<2 + 4 * IB>(W) | (g16<4 + 4 * IB>(W) << 16), sb = g16<34 + 4 * IB>(W) | (g16<36 + 4 * IB>(W) << 16);
        const uint32_t qh = g8<66 + IB>(W), sc = g8<74 + IB>(W);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 g = grid[((lo >> (8 * j)) & 255) | ((qh << (8 - 2 * j)) & 0x300u)];
            const uint32_t b = (sb >> (8 * j)) & 255u;
            const uint32_t s0 = __vcmpne4(((b & 0x03u) << 7) | ((b & 0x0Cu) << 21), 0u);
            const uint32_t s1 = __vcmpne4(((b & 0x30u) << 3) | ((b & 0xC0u) << 17), 0u);
            gw[2 * j] = __vsub4(g.x ^ s0, s0);
            gw[2 * j + 1] = __vsub4(g.y ^ s1, s1);
        }
        const float d = h2f(uint16_t(g16<0>(W))) * 0.25f;
        scf0 = d * (0.5f + float(sc & 15u));
        scf1 = d * (0.5f + float(sc >> 4));
    } else if constexpr (TY == 18) {   // IQ3_XXS
        const uint32_t* grid = reinterpret_cast<const uint32_t*>(tab);
        const uint32_t w0 = g16<2 + 8 * IB>(W), w1 = g16<4 + 8 * IB>(W), w2 = g16<6 + 8 * IB>(W), w3 = g16<8 + 8 * IB>(W);
        const uint32_t aux = g16<66 + 4 * IB>(W) | (g16<68 + 4 * IB>(W) << 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wj = j == 0 ? w0 : j == 1 ? w1 : j == 2 ? w2 : w3;
            const uint2 g = make_uint2(grid[wj & 255], grid[wj >> 8]);
            const uint32_t signs = p5r_s7((aux >> (7 * j)) & 127) * 0x01010101u;
            const uint32_t s0 = __vcmpne4(signs & 0x08040201u, 0u), s1 = __vcmpne4(signs & 0x80402010u, 0u);
            gw[2 * j] = __vsub4(g.x ^ s0, s0);
            gw[2 * j + 1] = __vsub4(g.y ^ s1, s1);
        }
        scf = h2f(uint16_t(g16<0>(W))) * (0.5f + float(aux >> 28)) * 0.5f;
    } else if constexpr (TY == 21) {   // IQ3_S
        const uint32_t* grid = reinterpret_cast<const uint32_t*>(tab);
        const uint32_t w0 = g16<2 + 8 * IB>(W), w1 = g16<4 + 8 * IB>(W), w2 = g16<6 + 8 * IB>(W), w3 = g16<8 + 8 * IB>(W);
        const uint32_t sb = g16<74 + 4 * IB>(W) | (g16<76 + 4 * IB>(W) << 16), qh = g8<66 + IB>(W);
        const uint32_t sc = (g8<106 + IB / 2>(W) >> (4 * (IB & 1))) & 15u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wj = j == 0 ? w0 : j == 1 ? w1 : j == 2 ? w2 : w3;
            const uint32_t i1 = (wj & 255) | ((qh << (8 - 2 * j)) & 256), i2 = (wj >> 8) | ((qh << (7 - 2 * j)) & 256);
            const uint2 g = make_uint2(grid[i1], grid[i2]);
            const uint32_t b = (sb >> (8 * j)) & 255u;
            const uint32_t s0 = __vcmpne4(((b & 0x03u) << 7) | ((b & 0x0Cu) << 21), 0u);
            const uint32_t s1 = __vcmpne4(((b & 0x30u) << 3) | ((b & 0xC0u) << 17), 0u);
            gw[2 * j] = __vsub4(g.x ^ s0, s0);
            gw[2 * j + 1] = __vsub4(g.y ^ s1, s1);
        }
        scf = h2f(uint16_t(g16<0>(W))) * float(1 + 2 * int(sc));
    } else if constexpr (TY == 20) {   // IQ4_NL
        constexpr int B = 18 * IB;
        const uint32_t q0 = g16<B + 2>(W) | (g16<B + 4>(W) << 16), q1 = g16<B + 6>(W) | (g16<B + 8>(W) << 16);
        const uint32_t q2 = g16<B + 10>(W) | (g16<B + 12>(W) << 16), q3 = g16<B + 14>(W) | (g16<B + 16>(W) << 16);
        const uint32_t* const t32 = reinterpret_cast<const uint32_t*>(tab);
        const int2 v0 = p5r_tbl16(q0, t32), v1 = p5r_tbl16(q1, t32), v2 = p5r_tbl16(q2, t32), v3 = p5r_tbl16(q3, t32);
        gw[0] = uint32_t(v0.x); gw[4] = uint32_t(v0.y);
        gw[1] = uint32_t(v1.x); gw[5] = uint32_t(v1.y);
        gw[2] = uint32_t(v2.x); gw[6] = uint32_t(v2.y);
        gw[3] = uint32_t(v3.x); gw[7] = uint32_t(v3.y);
        scf = h2f(uint16_t(g16<B>(W)));
    } else if constexpr (TY == 23) {   // IQ4_XS
        const uint32_t ls = ((g8<4 + IB / 2>(W) >> (4 * (IB & 1))) & 0xFu) | (((g16<2>(W) >> (2 * IB)) & 3u) << 4);
        const uint32_t q0 = g16<8 + 16 * IB>(W) | (g16<10 + 16 * IB>(W) << 16), q1 = g16<12 + 16 * IB>(W) | (g16<14 + 16 * IB>(W) << 16);
        const uint32_t q2 = g16<16 + 16 * IB>(W) | (g16<18 + 16 * IB>(W) << 16), q3 = g16<20 + 16 * IB>(W) | (g16<22 + 16 * IB>(W) << 16);
        const uint32_t* const t32 = reinterpret_cast<const uint32_t*>(tab);
        const int2 v0 = p5r_tbl16(q0, t32), v1 = p5r_tbl16(q1, t32), v2 = p5r_tbl16(q2, t32), v3 = p5r_tbl16(q3, t32);
        gw[0] = uint32_t(v0.x); gw[4] = uint32_t(v0.y);
        gw[1] = uint32_t(v1.x); gw[5] = uint32_t(v1.y);
        gw[2] = uint32_t(v2.x); gw[6] = uint32_t(v2.y);
        gw[3] = uint32_t(v3.x); gw[7] = uint32_t(v3.y);
        scf = h2f(uint16_t(g16<0>(W))) * float(int(ls) - 32);
    } else if constexpr (TY == 2) {   // Q4_0: nibble - 8
        constexpr int B = 18 * IB;
        const uint32_t q0 = g16<B + 2>(W) | (g16<B + 4>(W) << 16), q1 = g16<B + 6>(W) | (g16<B + 8>(W) << 16);
        const uint32_t q2 = g16<B + 10>(W) | (g16<B + 12>(W) << 16), q3 = g16<B + 14>(W) | (g16<B + 16>(W) << 16);
        const uint32_t q[4] = {q0, q1, q2, q3};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            gw[i] = __vsub4(q[i] & 0x0F0F0F0Fu, 0x08080808u);
            gw[4 + i] = __vsub4((q[i] >> 4) & 0x0F0F0F0Fu, 0x08080808u);
        }
        scf = h2f(uint16_t(g16<B>(W)));
    } else {   // TY == 42, Q2_0: code - 1
        constexpr int B = 18 * (IB >> 1), H = 8 * (IB & 1);
        const uint32_t ql = g16<B + 2 + H>(W) | (g16<B + 4 + H>(W) << 16), qh = g16<B + 6 + H>(W) | (g16<B + 8 + H>(W) << 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = ((j < 2 ? ql : qh) >> (16 * (j & 1))) & 0xffffu;
            const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, q), qo = __byte_perm(0x020100FFu, 0x020100FFu, q >> 2);
            gw[2 * j] = __byte_perm(qe, qo, 0x5140);
            gw[2 * j + 1] = __byte_perm(qe, qo, 0x7362);
        }
        scf = h2f(uint16_t(g16<B>(W)));
    }
    const uint32_t* const xd = xb + RUNS * 8 + IB;
#pragma unroll
    for (int k = 0; k < TT; ++k) {
        if (k >= n) continue;
        const uint32_t* const xp = xb + k * TS + IB * 8;
        const uint4 a0 = *reinterpret_cast<const uint4*>(xp), a1 = *reinterpret_cast<const uint4*>(xp + 4);
        const float dx = __uint_as_float(xd[k * TS]);
        if constexpr (TY == 22) {
            int s0 = 0, s1 = 0;
            s0 = fnx_dp4a_vmad(int(gw[0]), int(a0.x), s0);
            s0 = fnx_dp4a_vmad(int(gw[1]), int(a0.y), s0);
            s0 = fnx_dp4a_vmad(int(gw[2]), int(a0.z), s0);
            s0 = fnx_dp4a_vmad(int(gw[3]), int(a0.w), s0);
            s1 = fnx_dp4a_vmad(int(gw[4]), int(a1.x), s1);
            s1 = fnx_dp4a_vmad(int(gw[5]), int(a1.y), s1);
            s1 = fnx_dp4a_vmad(int(gw[6]), int(a1.z), s1);
            s1 = fnx_dp4a_vmad(int(gw[7]), int(a1.w), s1);
            s[k] = fmaf(scf0 * dx, float(s0), s[k]);
            s[k] = fmaf(scf1 * dx, float(s1), s[k]);
        } else {
            int sumi = 0;
            sumi = fnx_dp4a_vmad(int(gw[0]), int(a0.x), sumi);
            sumi = fnx_dp4a_vmad(int(gw[1]), int(a0.y), sumi);
            sumi = fnx_dp4a_vmad(int(gw[2]), int(a0.z), sumi);
            sumi = fnx_dp4a_vmad(int(gw[3]), int(a0.w), sumi);
            sumi = fnx_dp4a_vmad(int(gw[4]), int(a1.x), sumi);
            sumi = fnx_dp4a_vmad(int(gw[5]), int(a1.y), sumi);
            sumi = fnx_dp4a_vmad(int(gw[6]), int(a1.z), sumi);
            sumi = fnx_dp4a_vmad(int(gw[7]), int(a1.w), sumi);
            s[k] = fmaf(scf * dx, float(sumi), s[k]);
        }
    }
}

template <int TY, int TT, int TS>
__device__ __forceinline__ void p5r_dp_group(const uint32_t (&W)[kGrW<TY>], const uint4* tab, const uint32_t* xb, const int nr, const int n, float (&s)[TT]) {
    p5r_dp_run<TY, TT, TS, 0>(W, tab, xb, n, s);
    if (nr > 1) p5r_dp_run<TY, TT, TS, 1>(W, tab, xb, n, s);
    if (nr > 2) p5r_dp_run<TY, TT, TS, 2>(W, tab, xb, n, s);
    if (nr > 3) p5r_dp_run<TY, TT, TS, 3>(W, tab, xb, n, s);
    if constexpr (kRunsGr<TY> == 8) {
        if (nr > 4) p5r_dp_run<TY, TT, TS, 4>(W, tab, xb, n, s);
        if (nr > 5) p5r_dp_run<TY, TT, TS, 5>(W, tab, xb, n, s);
        if (nr > 6) p5r_dp_run<TY, TT, TS, 6>(W, tab, xb, n, s);
        if (nr > 7) p5r_dp_run<TY, TT, TS, 7>(W, tab, xb, n, s);
    }
}

// a row a lane, kP5RT rows a block, the job's tokens as q8_1-style runs staged in shared memory: a token's chunk is RUNS runs of
// 8 int8 words (each run 16-byte aligned) followed by RUNS f32 scales; all lanes read the same address
template <int TY, int TT>
__global__ void __launch_bounds__(kP5RT) k_p5r_rows_dp(RowArgs a) {
    constexpr int RUNS = kRunsGr<TY>, GB = kGrBytes<TY>, CH = 32 * RUNS, TS = RUNS * 9;
    __shared__ __align__(16) uint32_t xq[TT * TS];
    __shared__ int ys[TT];
    extern __shared__ uint4 tab[];
    const int tid = int(threadIdx.x), ji = int(blockIdx.y);
    if (ji >= *a.njobs) return;
    const Job* const J = a.jobs + ji;
    int we_i = __ldg(&J->w);
    if (a.phase == 1 && we_i < 0) return;
    if (a.phase == 2) {
        if (we_i >= 0) return;
        we_i = ~we_i;
        if (we_i >= JOB_CPU) return;   // FNX_CPU_SHARE: an expert on the CPU's list
        if (a.wdone && tid == 0) {   // split 2: this expert's part, by its place in the list (the __syncthreads below holds the block)
            const int n = min(a.wlist[0], MAXT * TOPK), g = a.wlayer * NEXP + we_i;
            int k = 0;
            while (k < n && a.wlist[1 + k] != g) ++k;
            const unsigned want = *(volatile const unsigned*) a.wwant;
            if (k < n && want) {
                const long long t0 = clock64();
                while ((int) (*(volatile const unsigned*) &a.wdone[k] - want) < 0)
                    if (clock64() - t0 > 4000000000LL) {
                        atomicOr(a.werr, 1u);
                        break;
                    }
                __threadfence();
            }
        }
    }
    p5r_stage_dp<TY>(tab, tid);
    const int n = min(TT, __ldg(&J->n));
    if (tid < n) ys[tid] = __ldg(&J->y[tid]);
    const int row = int(blockIdx.x) * kP5RT + tid, N = a.N, K = a.K;
    const char* base = a.ep ? a.ep[we_i] : a.wa + size_t(we_i) * a.sa;
    const uint8_t* rowp = reinterpret_cast<const uint8_t*>(base) + size_t(row < N ? row : 0) * a.row_bytes;
    float s[TT];
#pragma unroll
    for (int k = 0; k < TT; ++k) s[k] = 0.0f;
    const int nch = (K + CH - 1) / CH;
    for (int ch = 0; ch < nch; ++ch) {
        const int c0 = ch * CH, cw = min(CH, K - c0), nr = cw / 32, nrun = n * nr;
        __syncthreads();   // the last chunk's rows are done with (the first time: the table and ys are in place)
        for (int rb = 0; rb < nrun; rb += kP5RT / 8) {
            const int rid = rb + (tid >> 3), lane8 = tid & 7;
            const bool active = rid < nrun;
            const int k = active ? rid / nr : 0, r = active ? rid - k * nr : 0;
            uint2 v = make_uint2(0u, 0u);
            if (active) {
                const uint2* const rp = reinterpret_cast<const uint2*>(a.X + size_t(ys[k]) * a.ldx_u);
                v = __ldg(rp + 8 * (c0 / 32 + r) + lane8);
            }
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            uint32_t w; float d;
            p5r_q8_4(f0, f1, active, w, d);
            if (active) {
                uint32_t* const dst = xq + k * TS;
                dst[r * 8 + lane8] = w;
                if (lane8 == 0) dst[RUNS * 8 + r] = __float_as_uint(d);
            }
        }
        __syncthreads();
        if (row < N) {
            uint32_t W[kGrW<TY>];
            group_load<TY>(rowp + ch * GB, int(a.row_bytes) - ch * GB, W, a.ldcg != 0);
            p5r_dp_group<TY, TT, TS>(W, tab, xq, nr, n, s);
        }
    }
    if (row < N) {
#pragma unroll
        for (int k = 0; k < TT; ++k)
            if (k < n) a.Y[size_t(__ldg(&J->out[k])) * N + row] = s[k];
    }
}

// a row a lane, kP5RT rows a block; the K columns a group (one IQ super-block, or 4 IQ4_NL / Q4_0 blocks, or 2 Q2_0 blocks) at a time:
// the job's f16 rows for those columns become f32 in shared memory first, then each lane loads its row's group and runs it
template <int TY, int TT>
__global__ void __launch_bounds__(kP5RT) k_p5r_rows(RowArgs a) {
    constexpr int RUNS = kRunsGr<TY>, GB = kGrBytes<TY>, CH = 32 * RUNS, XS = CH;
    __shared__ __align__(16) float xs[TT * XS];
    __shared__ int ys[TT];
    extern __shared__ uint4 tab[];
    const int tid = int(threadIdx.x), ji = int(blockIdx.y);
    if (ji >= *a.njobs) return;
    const Job* const J = a.jobs + ji;
    int we_i = __ldg(&J->w);
    if (a.phase == 1 && we_i < 0) return;
    if (a.phase == 2) {
        if (we_i >= 0) return;
        we_i = ~we_i;
        if (we_i >= JOB_CPU) return;   // FNX_CPU_SHARE: an expert on the CPU's list
        if (a.wdone && tid == 0) {   // split 2: this expert's part, by its place in the list (the __syncthreads below holds the block)
            const int n = min(a.wlist[0], MAXT * TOPK), g = a.wlayer * NEXP + we_i;
            int k = 0;
            while (k < n && a.wlist[1 + k] != g) ++k;
            const unsigned want = *(volatile const unsigned*) a.wwant;
            if (k < n && want) {
                const long long t0 = clock64();
                while ((int) (*(volatile const unsigned*) &a.wdone[k] - want) < 0)
                    if (clock64() - t0 > 4000000000LL) {
                        atomicOr(a.werr, 1u);
                        break;
                    }
                __threadfence();
            }
        }
    }
    p5r_stage<TY>(tab, tid);
    const int n = min(TT, __ldg(&J->n));
    if (tid < n) ys[tid] = __ldg(&J->y[tid]);
    const int row = int(blockIdx.x) * kP5RT + tid, N = a.N, K = a.K;
    const char* base = a.ep ? a.ep[we_i] : a.wa + size_t(we_i) * a.sa;
    const uint8_t* rowp = reinterpret_cast<const uint8_t*>(base) + size_t(row < N ? row : 0) * a.row_bytes;
    float s[TT];
#pragma unroll
    for (int k = 0; k < TT; ++k) s[k] = 0.0f;
    const int nch = (K + CH - 1) / CH;
    for (int ch = 0; ch < nch; ++ch) {
        const int c0 = ch * CH, cw = min(CH, K - c0);
        __syncthreads();   // the last chunk's rows are done with (the first time: the table and ys are in place)
        for (int i = tid; i < n * (cw / 8); i += kP5RT) {
            const int k = i / (cw / 8), c = i % (cw / 8);
            const uint4 v = __ldg(a.X + size_t(ys[k]) * a.ldx_u + (size_t) (c0 / 8 + c));
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z)), f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
            float* const d = xs + k * XS + 8 * c;
            *reinterpret_cast<float4*>(d) = make_float4(f0.x, f0.y, f1.x, f1.y);
            *reinterpret_cast<float4*>(d + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
        __syncthreads();
        if (row < N) {
            uint32_t W[kGrW<TY>];
            group_load<TY>(rowp + ch * GB, int(a.row_bytes) - ch * GB, W, a.ldcg != 0);
            p5r_group<TY, TT, XS>(W, tab, xs, n, cw, s);
        }
    }
    if (row < N) {
#pragma unroll
        for (int k = 0; k < TT; ++k)
            if (k < n) a.Y[size_t(__ldg(&J->out[k])) * N + row] = s[k];
    }
}

// FNX_P5000_LPR=5 or 10 (1: off): gate|up of a small window (T <= 4; 10 lanes only to T = 1, for shared memory) with L lanes a row,
// lane l the row's chunks l, l + L, ...: a row a lane gives 640 rows 5 blocks, and at T = 1 the card runs 5 warps an SM and waits on
// its loads. A block is kP5LR rows; the rows' chunks of a round sit CH + 4 floats apart (the lanes' float4 reads in different banks).
// The lanes' sums meet in shared memory and lane 0 adds them in lane order, so a row's sum does not change from run to run.
constexpr int kP5LR = 32;
inline int p5r_lpr(int T, int K, int CH) {
    static const int lpr = (int) env_int("FNX_P5000_LPR", 5);
    if (lpr <= 1 || T > 4 || K % CH) return 1;
    if (lpr >= 10 && T <= 1 && (K / CH) % 10 == 0) return 10;
    return (K / CH) % 5 == 0 ? 5 : 1;
}

template <int TY, int TT, int L>
__global__ void __launch_bounds__(kP5LR * L) k_p5r_rows_l(RowArgs a) {
    constexpr int RUNS = kRunsGr<TY>, GB = kGrBytes<TY>, CH = 32 * RUNS, CS = CH + 4, XS = L * CS, NT = kP5LR * L;
    __shared__ __align__(16) float xs[TT * XS];
    __shared__ float red[kP5LR * L * TT];
    __shared__ int ys[TT];
    extern __shared__ uint4 tab[];
    const int tid = int(threadIdx.x), ji = int(blockIdx.y), r = tid / L, l = tid - r * L;
    if (ji >= *a.njobs) return;
    const Job* const J = a.jobs + ji;
    int we_i = __ldg(&J->w);
    if (a.phase == 1 && we_i < 0) return;
    if (a.phase == 2) {
        if (we_i >= 0) return;
        we_i = ~we_i;
        if (we_i >= JOB_CPU) return;   // FNX_CPU_SHARE: an expert on the CPU's list
        if (a.wdone && tid == 0) {   // split 2: this expert's part, by its place in the list (the __syncthreads below holds the block)
            const int n = min(a.wlist[0], MAXT * TOPK), g = a.wlayer * NEXP + we_i;
            int k = 0;
            while (k < n && a.wlist[1 + k] != g) ++k;
            const unsigned want = *(volatile const unsigned*) a.wwant;
            if (k < n && want) {
                const long long t0 = clock64();
                while ((int) (*(volatile const unsigned*) &a.wdone[k] - want) < 0)
                    if (clock64() - t0 > 4000000000LL) {
                        atomicOr(a.werr, 1u);
                        break;
                    }
                __threadfence();
            }
        }
    }
    p5r_stage<TY, NT>(tab, tid);
    const int n = min(TT, __ldg(&J->n));
    if (tid < n) ys[tid] = __ldg(&J->y[tid]);
    const int row = int(blockIdx.x) * kP5LR + r, N = a.N, K = a.K, nch = K / CH;
    const char* base = a.ep ? a.ep[we_i] : a.wa + size_t(we_i) * a.sa;
    const uint8_t* rowp = reinterpret_cast<const uint8_t*>(base) + size_t(row < N ? row : 0) * a.row_bytes;
    float s[TT];
#pragma unroll
    for (int k = 0; k < TT; ++k) s[k] = 0.0f;
    for (int c0 = 0; c0 < nch; c0 += L) {   // a round: chunks c0 .. c0 + L - 1, lane l's the chunk c0 + l
        const int nc = min(L, nch - c0), per = nc * (CH / 8);
        __syncthreads();   // the last round's rows are done with (the first time: the table and ys are in place)
        for (int i = tid; i < n * per; i += NT) {
            const int k = i / per, ci = (i % per) / (CH / 8), c = i % (CH / 8);
            const uint4 v = __ldg(a.X + size_t(ys[k]) * a.ldx_u + (size_t) ((c0 + ci) * (CH / 8) + c));
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z)), f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
            float* const d = xs + k * XS + ci * CS + 8 * c;
            *reinterpret_cast<float4*>(d) = make_float4(f0.x, f0.y, f1.x, f1.y);
            *reinterpret_cast<float4*>(d + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
        __syncthreads();
        if (row < N && l < nc) {
            uint32_t W[kGrW<TY>];
            group_load<TY>(rowp + (c0 + l) * GB, int(a.row_bytes) - (c0 + l) * GB, W, a.ldcg != 0);
            p5r_group<TY, TT, XS>(W, tab, xs + l * CS, n, CH, s);
        }
    }
#pragma unroll
    for (int k = 0; k < TT; ++k) red[(r * L + l) * TT + k] = s[k];
    __syncthreads();
    if (l == 0 && row < N) {
#pragma unroll
        for (int k = 0; k < TT; ++k) {
            if (k >= n) continue;
            float t = red[r * L * TT + k];
#pragma unroll
            for (int j = 1; j < L; ++j) t += red[(r * L + j) * TT + k];
            a.Y[size_t(__ldg(&J->out[k])) * N + row] = t;
        }
    }
}

// the DP4A form of k_p5r_rows_l: each lane's chunk is RUNS runs of 8 int8 words then RUNS f32 scales, padded to CSq words so the
// L lanes' uint4 loads hit distinct banks (CSq % 32: 12 for RUNS 8, 4 for RUNS 4; L <= 5 has no conflict, L = 10 two-way on two lanes)
template <int TY, int TT, int L>
__global__ void __launch_bounds__(kP5LR * L) k_p5r_rows_l_dp(RowArgs a) {
    constexpr int RUNS = kRunsGr<TY>, GB = kGrBytes<TY>, CH = 32 * RUNS, NT = kP5LR * L;
    constexpr int CSq = RUNS == 8 ? 76 : 36, TS = L * CSq;
    __shared__ __align__(16) uint32_t xq[TT * TS];
    __shared__ float red[kP5LR * L * TT];
    __shared__ int ys[TT];
    extern __shared__ uint4 tab[];
    const int tid = int(threadIdx.x), ji = int(blockIdx.y), r = tid / L, l = tid - r * L;
    if (ji >= *a.njobs) return;
    const Job* const J = a.jobs + ji;
    int we_i = __ldg(&J->w);
    if (a.phase == 1 && we_i < 0) return;
    if (a.phase == 2) {
        if (we_i >= 0) return;
        we_i = ~we_i;
        if (we_i >= JOB_CPU) return;   // FNX_CPU_SHARE: an expert on the CPU's list
        if (a.wdone && tid == 0) {   // split 2: this expert's part, by its place in the list (the __syncthreads below holds the block)
            const int n = min(a.wlist[0], MAXT * TOPK), g = a.wlayer * NEXP + we_i;
            int k = 0;
            while (k < n && a.wlist[1 + k] != g) ++k;
            const unsigned want = *(volatile const unsigned*) a.wwant;
            if (k < n && want) {
                const long long t0 = clock64();
                while ((int) (*(volatile const unsigned*) &a.wdone[k] - want) < 0)
                    if (clock64() - t0 > 4000000000LL) {
                        atomicOr(a.werr, 1u);
                        break;
                    }
                __threadfence();
            }
        }
    }
    p5r_stage_dp<TY, NT>(tab, tid);
    const int n = min(TT, __ldg(&J->n));
    if (tid < n) ys[tid] = __ldg(&J->y[tid]);
    const int row = int(blockIdx.x) * kP5LR + r, N = a.N, K = a.K, nch = K / CH;
    const char* base = a.ep ? a.ep[we_i] : a.wa + size_t(we_i) * a.sa;
    const uint8_t* rowp = reinterpret_cast<const uint8_t*>(base) + size_t(row < N ? row : 0) * a.row_bytes;
    float s[TT];
#pragma unroll
    for (int k = 0; k < TT; ++k) s[k] = 0.0f;
    for (int c0 = 0; c0 < nch; c0 += L) {   // a round: chunks c0 .. c0 + L - 1, lane l's the chunk c0 + l
        const int nc = min(L, nch - c0), nrun = n * nc * RUNS;
        __syncthreads();   // the last round's rows are done with (the first time: the table and ys are in place)
        for (int rb = 0; rb < nrun; rb += NT / 8) {
            const int rid = rb + (tid >> 3), lane8 = tid & 7;
            const bool active = rid < nrun;
            int k = 0, ci = 0, rr = 0;
            if (active) {
                k = rid / (nc * RUNS);
                const int rem = rid - k * (nc * RUNS);
                ci = rem / RUNS;
                rr = rem - ci * RUNS;
            }
            uint2 v = make_uint2(0u, 0u);
            if (active) {
                const uint2* const rp = reinterpret_cast<const uint2*>(a.X + size_t(ys[k]) * a.ldx_u);
                v = __ldg(rp + 8 * ((c0 + ci) * RUNS + rr) + lane8);
            }
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            uint32_t w; float d;
            p5r_q8_4(f0, f1, active, w, d);
            if (active) {
                uint32_t* const dst = xq + k * TS + ci * CSq;
                dst[rr * 8 + lane8] = w;
                if (lane8 == 0) dst[RUNS * 8 + rr] = __float_as_uint(d);
            }
        }
        __syncthreads();
        if (row < N && l < nc) {
            uint32_t W[kGrW<TY>];
            group_load<TY>(rowp + (c0 + l) * GB, int(a.row_bytes) - (c0 + l) * GB, W, a.ldcg != 0);
            p5r_dp_group<TY, TT, TS>(W, tab, xq + l * CSq, RUNS, n, s);
        }
    }
#pragma unroll
    for (int k = 0; k < TT; ++k) red[(r * L + l) * TT + k] = s[k];
    __syncthreads();
    if (l == 0 && row < N) {
#pragma unroll
        for (int k = 0; k < TT; ++k) {
            if (k >= n) continue;
            float t = red[r * L * TT + k];
#pragma unroll
            for (int j = 1; j < L; ++j) t += red[(r * L + j) * TT + k];
            a.Y[size_t(__ldg(&J->out[k])) * N + row] = t;
        }
    }
}

template <int TY>
void p5r_launch_f32(const RowArgs& a, int T, int njobs_cap, cudaStream_t s) {
    constexpr size_t smem = size_t(P5RTabU<TY>::n) * 16;
    constexpr int RUNS = kRunsGr<TY>;
    if constexpr (RUNS == 8) {
        const int lpr = p5r_lpr(T, a.K, 32 * RUNS);
        if (lpr > 1) {
            const dim3 g((a.N + kP5LR - 1) / kP5LR, njobs_cap);
            if (lpr == 10) k_p5r_rows_l<TY, 1, 10><<<g, kP5LR * 10, smem, s>>>(a);
            else if (T <= 1) k_p5r_rows_l<TY, 1, 5><<<g, kP5LR * 5, smem, s>>>(a);
            else if (T == 2) k_p5r_rows_l<TY, 2, 5><<<g, kP5LR * 5, smem, s>>>(a);
            else if (T == 3) k_p5r_rows_l<TY, 3, 5><<<g, kP5LR * 5, smem, s>>>(a);
            else k_p5r_rows_l<TY, 4, 5><<<g, kP5LR * 5, smem, s>>>(a);
            return;
        }
    }
    const dim3 grid((a.N + kP5RT - 1) / kP5RT, njobs_cap);
    if (T <= 1) k_p5r_rows<TY, 1><<<grid, kP5RT, smem, s>>>(a);
    else if (T == 2) k_p5r_rows<TY, 2><<<grid, kP5RT, smem, s>>>(a);
    else if (T == 3) k_p5r_rows<TY, 3><<<grid, kP5RT, smem, s>>>(a);
    else if (T == 4) k_p5r_rows<TY, 4><<<grid, kP5RT, smem, s>>>(a);
    else if (T <= 6) k_p5r_rows<TY, 6><<<grid, kP5RT, smem, s>>>(a);
    else if (T <= 8) k_p5r_rows<TY, 8><<<grid, kP5RT, smem, s>>>(a);
    else if (T <= 12) k_p5r_rows<TY, 12><<<grid, kP5RT, smem, s>>>(a);
    else k_p5r_rows<TY, 16><<<grid, kP5RT, smem, s>>>(a);
}

template <int TY>
void p5r_launch_dp(const RowArgs& a, int T, int njobs_cap, cudaStream_t s) {
    constexpr size_t smem = size_t(P5RTabU<TY>::n) * 16;
    constexpr int RUNS = kRunsGr<TY>;
    if constexpr (RUNS == 8) {
        const int lpr = p5r_lpr(T, a.K, 32 * RUNS);
        if (lpr > 1) {
            const dim3 g((a.N + kP5LR - 1) / kP5LR, njobs_cap);
            if (lpr == 10) k_p5r_rows_l_dp<TY, 1, 10><<<g, kP5LR * 10, smem, s>>>(a);
            else if (T <= 1) k_p5r_rows_l_dp<TY, 1, 5><<<g, kP5LR * 5, smem, s>>>(a);
            else if (T == 2) k_p5r_rows_l_dp<TY, 2, 5><<<g, kP5LR * 5, smem, s>>>(a);
            else if (T == 3) k_p5r_rows_l_dp<TY, 3, 5><<<g, kP5LR * 5, smem, s>>>(a);
            else k_p5r_rows_l_dp<TY, 4, 5><<<g, kP5LR * 5, smem, s>>>(a);
            return;
        }
    }
    const dim3 grid((a.N + kP5RT - 1) / kP5RT, njobs_cap);
    if (T <= 1) k_p5r_rows_dp<TY, 1><<<grid, kP5RT, smem, s>>>(a);
    else if (T == 2) k_p5r_rows_dp<TY, 2><<<grid, kP5RT, smem, s>>>(a);
    else if (T == 3) k_p5r_rows_dp<TY, 3><<<grid, kP5RT, smem, s>>>(a);
    else if (T == 4) k_p5r_rows_dp<TY, 4><<<grid, kP5RT, smem, s>>>(a);
    else if (T <= 6) k_p5r_rows_dp<TY, 6><<<grid, kP5RT, smem, s>>>(a);
    else if (T <= 8) k_p5r_rows_dp<TY, 8><<<grid, kP5RT, smem, s>>>(a);
    else if (T <= 12) k_p5r_rows_dp<TY, 12><<<grid, kP5RT, smem, s>>>(a);
    else k_p5r_rows_dp<TY, 16><<<grid, kP5RT, smem, s>>>(a);
}

// FNX_P5000_DP4A=1: the table types' rows on int8 activations with DP4A (default off: lossy against the f32 activations)
inline bool p5000_dp4a_on() {
    static const bool on = [] {
        const char* e = std::getenv("FNX_P5000_DP4A");
        return e ? std::atoi(e) != 0 : false;
    }();
    return on;
}

template <int TY>
void p5r_launch(const RowArgs& a, int T, int njobs_cap, cudaStream_t s) {
    constexpr bool dpok = TY == 16 || TY == 22 || TY == 18 || TY == 21 || TY == 20 || TY == 2 || TY == 42 || TY == 23;
    if constexpr (dpok) {
        if (p5000_dp4a_on()) {
            p5r_launch_dp<TY>(a, T, njobs_cap, s);
            return;
        }
    }
    p5r_launch_f32<TY>(a, T, njobs_cap, s);
}

}  // namespace

// FNX_P5000_ROWS=1: the P5000's f32 row kernel (unset: on for sm_61, off from sm_70 where f16 is the faster path)
bool p5000_rows_on() {
    static const bool on = [] {
        const char* e = std::getenv("FNX_P5000_ROWS");
        return e ? std::atoi(e) != 0 : FNX_ARCH < 70;
    }();
    return on;
}
// the rows of A's type on k_p5r_rows; false: not handled, p100_moe_rows' f16 kernels run
bool p5000_moe_rows_launch(const DW& A, const RowArgs& a, int T, int njobs_cap, cudaStream_t s) {
    switch (A.type) {
        case T_IQ3_XXS: p5r_launch<18>(a, T, njobs_cap, s); break;
        case T_IQ3_S: p5r_launch<21>(a, T, njobs_cap, s); break;
        case T_IQ2_S: p5r_launch<22>(a, T, njobs_cap, s); break;
        case T_IQ4_NL: p5r_launch<20>(a, T, njobs_cap, s); break;
        case T_Q4_0: p5r_launch<2>(a, T, njobs_cap, s); break;
        case T_Q2_0: p5r_launch<42>(a, T, njobs_cap, s); break;
        case T_IQ2_XXS: p5r_launch<16>(a, T, njobs_cap, s); break;
        case T_Q4_K: p5r_launch<12>(a, T, njobs_cap, s); break;   // q4x_patch.py
        case T_Q5_K: p5r_launch<13>(a, T, njobs_cap, s); break;
        case T_Q6_KH: p5r_launch<46>(a, T, njobs_cap, s); break;   // Qwen4-35B (Q6_K half blocks)
        case T_IQ4_XS: p5r_launch<23>(a, T, njobs_cap, s); break;
        default:
            p5000_log_unsupported<1>("rows", A.type);
            return false;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("p5000 moe rows: ") + cudaGetErrorString(e));
    return true;
}

}  // namespace fnx
