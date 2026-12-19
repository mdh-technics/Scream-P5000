// p5000_dense.cuh (2026-12-21): the prompt path's dense Q8_0 products on Quadro P5000 (sm_61).
// GP104's FP16 runs at 1/64 of FP32, so prefill.cu runs the dense products in f32 on sm_61.  The old path expanded a
// whole slice of the Q8_0 weights to f32 (k_q8s_f32: 4x the weight bytes written and read again) and converted the f16
// activations to f32, then called cuBLAS SGEMM.  Here a block decodes a TM-row x 32-value step of the Q8_0 weights
// straight into a f32 shared tile (scale times int8 value, exact in f32) and multiplies it against BN token rows of the
// activations (f16 or f32 read directly).  Sums are in f32 in ascending k order (rounding-level equal to the SGEMM path,
// not its bits); there is no activation quantization.  Shared tiles are float4 chunks XOR-swizzled by k>>2 so both the
// transposed fill and the compute loads are bank-conflict free.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "env.hpp"

namespace fnx {
namespace p5d {

constexpr int kTileK = 32;

// 4 values of XT (f32 or f16) at p as floats
template <typename XT> __device__ __forceinline__ float4 ld4(const XT* p);
template <> __device__ __forceinline__ float4 ld4<float>(const float* p) { return *reinterpret_cast<const float4*>(p); }
template <> __device__ __forceinline__ float4 ld4<__half>(const __half* p) {
    const __half2* h = reinterpret_cast<const __half2*>(p);
    const float2 a = __half22float2(h[0]), b = __half22float2(h[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

// out[t * ldo + row] = sum_k W[row][k] * X[t][k], W split Q8_0 [rows][cols], X [C][cols]
// TM rows per block, BN tokens per block, NT threads; each thread holds (TM >= 128 ? 8 : 4) rows and BN / TY tokens.
template <typename XT, int TM, int BN, int MINB, int NT = 256>
__global__ void __launch_bounds__(NT, MINB)
k_q8s_gemm32(const int8_t* __restrict__ q, const uint16_t* __restrict__ d, int rows, int cols, const XT* __restrict__ x,
             int C, float* __restrict__ out, int ldo) {
    constexpr int ROWS = TM >= 128 ? 8 : 4;
    constexpr int TX = TM / ROWS;           // threads along rows (one 4-row chunk per 4 rows a thread)
    constexpr int TY = NT / TX;             // threads along tokens
    constexpr int TOK = BN / TY;            // tokens a thread
    constexpr int NCHUNK = BN / 4;          // token chunks of 4 in Bs
    constexpr int ACH = TM / 4;             // row chunks of 4 in As
    constexpr int NRG = NT / 8;             // fill row-groups (rg = tid >> 3)
    static_assert(TOK >= 1 && BN == TOK * TY && BN % 4 == 0, "BN must divide into whole token chunks");
    static_assert(TX <= 32 && TY <= 32 && NRG <= 32, "thread layout");
    const int tid = threadIdx.x, tx = tid % TX, ty = tid / TX;
    const int r0 = blockIdx.x * TM, t0 = blockIdx.y * BN;
    const int nb = cols >> 5;

    __shared__ float4 As[kTileK][ACH];
    __shared__ float4 Bs[kTileK][NCHUNK];

    float acc[ROWS][TOK];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int t = 0; t < TOK; ++t) acc[r][t] = 0.0f;

    for (int k0 = 0; k0 < cols; k0 += kTileK) {
        const int kb = k0 >> 5;
        const int rg = tid >> 3, kg = tid & 7, kbase = kg * 4;
        // weights: this thread's row chunks of 4 rows and 4 k values, global loads 32 bytes a row
        for (int c = rg; c < ACH; c += NRG) {
            uint32_t w[4];
            float sc[4];
            const int row = r0 + c * 4;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int grow = row + r;
                if (grow < rows) {
                    w[r] = __ldg(reinterpret_cast<const uint32_t*>(q + (size_t) grow * cols + k0 + kbase));
                    sc[r] = __half2float(__ushort_as_half(__ldg(d + (size_t) grow * nb + kb)));
                } else {
                    w[r] = 0;
                    sc[r] = 0.0f;
                }
            }
            const int phys = c ^ (kg & (ACH - 1));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                As[kbase + j][phys] = make_float4((float) (int8_t) (w[0] >> (8 * j)) * sc[0], (float) (int8_t) (w[1] >> (8 * j)) * sc[1],
                                                  (float) (int8_t) (w[2] >> (8 * j)) * sc[2], (float) (int8_t) (w[3] >> (8 * j)) * sc[3]);
            }
        }
        // activations: the same row-group index is the token chunk
        for (int c = rg; c < NCHUNK; c += NRG) {
            const int tbase = t0 + c * 4;
            float4 xv[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int token = tbase + r;
                if (token < C) xv[r] = ld4<XT>(x + (size_t) token * cols + k0 + kbase);
                else xv[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            const int phys = c ^ (kg & (NCHUNK - 1));
            const float* v0 = reinterpret_cast<const float*>(&xv[0]);
            const float* v1 = reinterpret_cast<const float*>(&xv[1]);
            const float* v2 = reinterpret_cast<const float*>(&xv[2]);
            const float* v3 = reinterpret_cast<const float*>(&xv[3]);
#pragma unroll
            for (int j = 0; j < 4; ++j) Bs[kbase + j][phys] = make_float4(v0[j], v1[j], v2[j], v3[j]);
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < kTileK; ++k) {
            const int sw = (k >> 2) & 7;
            const int swa = sw & (ACH - 1);
            const float4 a0 = As[k][tx ^ swa];
            const float4 a1 = ROWS == 8 ? As[k][(tx + TX) ^ swa] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float a[ROWS];
            a[0] = a0.x; a[1] = a0.y; a[2] = a0.z; a[3] = a0.w;
            if constexpr (ROWS == 8) { a[4] = a1.x; a[5] = a1.y; a[6] = a1.z; a[7] = a1.w; }
            float b[TOK];
            const int swb = sw & (NCHUNK - 1);
            if constexpr (TOK >= 4) {
#pragma unroll
                for (int i = 0; i < TOK / 4; ++i) {
                    const float4 bv = Bs[k][(ty * (TOK / 4) + i) ^ swb];
                    b[4 * i + 0] = bv.x; b[4 * i + 1] = bv.y; b[4 * i + 2] = bv.z; b[4 * i + 3] = bv.w;
                }
            } else if constexpr (TOK == 2) {
                const float4 bv = Bs[k][(ty >> 1) ^ swb];
                if (ty & 1) { b[0] = bv.z; b[1] = bv.w; }
                else { b[0] = bv.x; b[1] = bv.y; }
            } else {
                const float4 bv = Bs[k][(ty >> 2) ^ swb];
                const float* bp = reinterpret_cast<const float*>(&bv);
                b[0] = bp[ty & 3];
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
#pragma unroll
                for (int t = 0; t < TOK; ++t) acc[r][t] = fmaf(a[r], b[t], acc[r][t]);
        }
        __syncthreads();
    }

    // epilogue: rows are in 4-row chunks, stored as float4 when the row tile is complete
#pragma unroll
    for (int t = 0; t < TOK; ++t) {
        const int token = t0 + ty * TOK + t;
        if (token >= C) continue;
#pragma unroll
        for (int ch = 0; ch < ROWS / 4; ++ch) {
            const int grow = r0 + (tx + ch * TX) * 4;
            float* dst = out + (size_t) token * ldo + grow;
            if (grow + 4 <= rows && ((uintptr_t) dst & 15) == 0) {
                *reinterpret_cast<float4*>(dst) =
                    make_float4(acc[4 * ch + 0][t], acc[4 * ch + 1][t], acc[4 * ch + 2][t], acc[4 * ch + 3][t]);
            } else {
                for (int r = 0; r < 4 && grow + r < rows; ++r) out[(size_t) token * ldo + grow + r] = acc[4 * ch + r][t];
            }
        }
    }
}

template <typename XT, int TM, int BN, int MINB, int NT = 256>
inline void launch_dense(const int8_t* q, const uint16_t* d, int rows, int cols, const XT* x, int C, float* out, int ldo,
                         cudaStream_t s) {
    const dim3 grid((unsigned) ((rows + TM - 1) / TM), (unsigned) ((C + BN - 1) / BN));
    k_q8s_gemm32<XT, TM, BN, MINB, NT><<<grid, NT, 0, s>>>(q, d, rows, cols, x, C, out, ldo);
}

// pick a (TM, BN) tile, or return false to leave the product to the old expand + cuBLAS path (call only when dense_on()):
// the old path's cuBLAS SGEMM is slow from 64 tokens on (its kernel choice) and fast below; its fixed weight expansion
// is cheap for short columns once C is large, and for small matrices the direct kernel's grid is too small to hide the
// shared-tile latency.  Measured on the P5000 against the production shapes (dense_bench7..10): 64x256 for tall or
// few-row matrices at many tokens (reuses the weight tile over 256 tokens), 128x128 when its grid fills the 20 SMs,
// 64x128 for fewer rows (3 blocks/SM) and up to 128 tokens.
template <typename XT>
inline bool dense_gemm32(const int8_t* q, const uint16_t* d, int rows, int cols, const XT* x, int C, float* out, int ldo,
                         cudaStream_t s) {
    if (cols <= 0 || cols % kTileK != 0 || rows <= 0 || C < 64) return false;
    auto blocks = [&](int tm, int bn) { return (long) ((rows + tm - 1) / tm) * ((C + bn - 1) / bn); };
    if (cols <= 512 && C >= 512) return false;
    if (rows < 1024 && cols <= 4096) return false;
    if (C >= 1024 && blocks(64, 256) >= 40 && (rows >= 4096 || rows < 1024)) {
        launch_dense<XT, 64, 256, 2>(q, d, rows, cols, x, C, out, ldo, s);
        return true;
    }
    if (rows < 4096 && C <= 128 && blocks(64, 128) >= 40) {
        launch_dense<XT, 64, 128, 3>(q, d, rows, cols, x, C, out, ldo, s);
        return true;
    }
    if (blocks(128, 128) >= 40) {
        launch_dense<XT, 128, 128, 2>(q, d, rows, cols, x, C, out, ldo, s);
        return true;
    }
    if (blocks(64, 128) >= 40) {
        launch_dense<XT, 64, 128, 3>(q, d, rows, cols, x, C, out, ldo, s);
        return true;
    }
    if (blocks(64, 256) >= 40) {
        launch_dense<XT, 64, 256, 2>(q, d, rows, cols, x, C, out, ldo, s);
        return true;
    }
    return false;
}

// FNX_P5000_DENSE=1: the sm_61 dense prompt products through the direct Q8_0 f32 tile kernel (unset: on for sm_61)
inline bool dense_on() {
    static const bool on = env_int("FNX_P5000_DENSE", 1) != 0;
    return on;
}

}  // namespace p5d
}  // namespace fnx
