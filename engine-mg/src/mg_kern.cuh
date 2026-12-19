// mg_kern.cuh: engine-mg's constants and kernels (Muse Glimmer 1.5 on two P100), split out of mg.cu on 20 Dec 2026 so that
// tools/mvbench.cu can time the mat-vec kernels alone.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// The build's SM (build.sh --p5000: -DMG_ARCH=61, 60 otherwise). GP104's (Quadro P5000) FP16 arithmetic runs at 1/64 of its
// f32 rate: on sm_61 the default paths are f32 (k_mv2 DT 1, k_gemm32, attention without k_fa). The sm_60 build's kernels and
// defaults are unchanged; the f16 paths stay available for comparison through MG_DOT=2, MG_FA=1 and MG_PF_F16=1.
#ifndef MG_ARCH
#define MG_ARCH 60
#endif
#ifndef MG_F32
#define MG_F32 (MG_ARCH >= 61)
#endif

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CK(x)                                                                                                       \
    do {                                                                                                            \
        cudaError_t e_ = (x);                                                                                       \
        if (e_ != cudaSuccess) {                                                                                    \
            std::fprintf(stderr, "mg: CUDA %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x);     \
            std::exit(2);                                                                                           \
        }                                                                                                           \
    } while (0)

namespace mg {

constexpr int NC = 2, N = 6656, NL = 52, NH = 32, NKV = 2, HD = 128, FF = 19968, VOCAB = 202048;
constexpr int QHC = NH / NC, QC = QHC * HD, FFC = FF / NC, VH = VOCAB / NC;
constexpr int QK = 256, QB = 144;                  // Q4_K: 256 values, 144 bytes
constexpr int NBN = N / QK, NBO = QC / QK, NBD = FFC / QK;   // blocks a row: 26 (input N), 8 (Wo's input on a card), 39 (Wdown's)

constexpr float EPS = 1e-5f, EPS_POST = 1e-8f;

static const char* env(const char* k) {
    const char* v = std::getenv(k);
    return v && *v ? v : nullptr;
}
static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ------------------------------------------------------------------ kernels
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[w] = v;
    __syncthreads();
    if (w == 0) {
        v = lane < (int) (blockDim.x >> 5) ? red[lane] : 0.f;
        v = warp_sum(v);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float r = red[0];
    __syncthreads();
    return r;
}
// y = x * rsqrt(mean(x^2) + eps) * (w or 1); one block of 1024
__global__ void __launch_bounds__(1024) k_rms(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n, float eps) {
    __shared__ float red[32];
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
    const float sc = rsqrtf(block_sum(ss, red) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * sc * (w ? w[i] : 1.f);
}
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63, m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}
// ---- phase 2 (20 Dec): the faster mat-vec, as q4e's k_mv_k2: x staged in shared memory with one pad float after every 64 (the 32 lanes
// of a warp, 8 superblocks x 4 quarters, read 32 different banks), the 32-value sums of x made once a block, 16-byte weight loads,
// rpw rows a warp. STG 1: the staged vector is silu(x[i]) * x[n + i] (the FFN's gate|up output, for Wdown).
__device__ __forceinline__ float4 u8x4(uint32_t u) {   // 4 unsigned bytes as floats (magic 2^23)
    const float b = 8388608.f;
    return make_float4(__int_as_float(__byte_perm(u, 0x4B000000u, 0x7650)) - b, __int_as_float(__byte_perm(u, 0x4B000000u, 0x7651)) - b,
                       __int_as_float(__byte_perm(u, 0x4B000000u, 0x7652)) - b, __int_as_float(__byte_perm(u, 0x4B000000u, 0x7653)) - b);
}
// the scales and mins of sub-blocks 2q and 2q + 1 from a Q4_K superblock's first 16 bytes, in registers only (scale_min_k4 on the bytes
// of a register uint4 put it on the stack: a local store and loads every superblock, 20 Dec): bytes 0..3 of the 6-bit sets
//   j < 4: scale = s[j] & 63, min = s[j + 4] & 63; j >= 4: scale = (s[j + 4] & 15) | (s[j - 4] >> 6) << 4, min = (s[j + 4] >> 4) | (s[j] >> 6) << 4
__device__ __forceinline__ void q4k_scales(const uint4& hd, int q, int& sc0, int& m0, int& sc1, int& m1) {
    const uint32_t s0 = hd.y, s1 = hd.z, s2 = hd.w;   // scales[0..3], [4..7], [8..11]
    const uint32_t sc = q < 2 ? (s0 & 0x3F3F3F3Fu) : ((s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u));
    const uint32_t mn = q < 2 ? (s1 & 0x3F3F3F3Fu) : (((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u));
    const int sh = 16 * (q & 1);
    sc0 = (sc >> sh) & 0xFF, sc1 = (sc >> (sh + 8)) & 0xFF;
    m0 = (mn >> sh) & 0xFF, m1 = (mn >> (sh + 8)) & 0xFF;
}
// quarter q of the Q4_K superblock b; xc: its 4 padded chunks (xc + 65 c), ss: its 8 sub-block sums
__device__ __forceinline__ float dot_q4k(const uint8_t* __restrict__ b, int q, const float* xc, const float* ss) {
    const uint4 hd = __ldg((const uint4*) b);
    int sc0, m0, sc1, m1;
    q4k_scales(hd, q, sc0, m0, sc1, m1);
    __half_raw r0, r1;
    r0.x = (unsigned short) (hd.x & 0xFFFF);
    r1.x = (unsigned short) (hd.x >> 16);
    const float d = __half2float(__half(r0)), dm = __half2float(__half(r1));
    uint32_t w[8];
    *(uint4*) &w[0] = __ldg((const uint4*) (b + 16 + 32 * q));
    *(uint4*) &w[4] = __ldg((const uint4*) (b + 32 + 32 * q));
    const float* x0 = xc + 65 * q;
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
        const float4 fl = u8x4(w[wi] & 0x0F0F0F0Fu), fh = u8x4((w[wi] >> 4) & 0x0F0F0F0Fu);
        const float lv[4] = {fl.x, fl.y, fl.z, fl.w}, hv[4] = {fh.x, fh.y, fh.z, fh.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            a0 = fmaf(lv[j], x0[4 * wi + j], a0);
            a1 = fmaf(hv[j], x0[32 + 4 * wi + j], a1);
        }
    }
    return d * (sc0 * a0 + sc1 * a1) - dm * (m0 * ss[2 * q] + m1 * ss[2 * q + 1]);
}
// DT 1 (20 Dec, round 2): a nibble byte (w & 0x0F0F0F0F, or >> 4) becomes the float 128 + q with ONE byte_perm (the byte to bits 16..23,
// q < 16 so bit 23 stays 0, 0x43 above, zeros below: 0x43 q 00 00); sum (128 + q) x by FMA, 128 sum(x) off at the end. No subtraction a
// value; x padded by 4 floats after every 64 and read as float4 (xc + 68 c). Close to DT 0, not identical (another rounding order).
__device__ __forceinline__ float q128(uint32_t v, uint32_t sel) { return __int_as_float(__byte_perm(v, 0x43u, sel)); }
__device__ __forceinline__ float dot_q4k5(const uint8_t* __restrict__ b, int q, const float* xc, const float* ss) {
    const uint4 hd = __ldg((const uint4*) b);
    int sc0, m0, sc1, m1;
    q4k_scales(hd, q, sc0, m0, sc1, m1);
    __half_raw r0, r1;
    r0.x = (unsigned short) (hd.x & 0xFFFF);
    r1.x = (unsigned short) (hd.x >> 16);
    const float d = __half2float(__half(r0)), dm = __half2float(__half(r1));
    uint32_t w[8];
    *(uint4*) &w[0] = __ldg((const uint4*) (b + 16 + 32 * q));
    *(uint4*) &w[4] = __ldg((const uint4*) (b + 32 + 32 * q));
    const float* x0 = xc + 68 * q;
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
        const uint32_t lo = w[wi] & 0x0F0F0F0Fu, hi = (w[wi] >> 4) & 0x0F0F0F0Fu;
        const float4 xl = *(const float4*) (x0 + 4 * wi), xh = *(const float4*) (x0 + 32 + 4 * wi);
        a0 = fmaf(q128(lo, 0x4055u), xl.x, a0);
        a0 = fmaf(q128(lo, 0x4155u), xl.y, a0);
        a0 = fmaf(q128(lo, 0x4255u), xl.z, a0);
        a0 = fmaf(q128(lo, 0x4355u), xl.w, a0);
        a1 = fmaf(q128(hi, 0x4055u), xh.x, a1);
        a1 = fmaf(q128(hi, 0x4155u), xh.y, a1);
        a1 = fmaf(q128(hi, 0x4255u), xh.z, a1);
        a1 = fmaf(q128(hi, 0x4355u), xh.w, a1);
    }
    const float s0 = ss[2 * q], s1 = ss[2 * q + 1];
    a0 = fmaf(-128.f, s0, a0);
    a1 = fmaf(-128.f, s1, a1);
    return d * (sc0 * a0 + sc1 * a1) - dm * (m0 * s0 + m1 * s1);
}
// shared memory a k_mv2 block takes: nb superblocks x (4 padded chunks + 8 sums)
__host__ __device__ constexpr int mv_pad(int dt) { return dt ? 68 : 65; }
inline size_t mv_smem(int nb, int dt) { return (size_t) nb * (4 * mv_pad(dt) + 8) * 4; }
// send (round 2): the rows also go straight to the other card's inbox as exchange words (count kk + 1): the exchange's sending moves
// here, spread over the whole grid and overlapped with the product (k_join's sent = 1 then only waits)
template <int WPB, int STG, int DT>
__global__ void __launch_bounds__(WPB * 32) k_mv2(const uint8_t* __restrict__ W, int nrows, int nb, const float* __restrict__ x,
                                                  float* __restrict__ y, int rpw, unsigned long long* __restrict__ send, unsigned kk) {
    constexpr int PAD = mv_pad(DT);
    extern __shared__ float sm[];
    float* xs = sm;                    // nb x 4 chunks of PAD
    float* ss = sm + nb * 4 * PAD;     // nb x 8 sums
    const int n = nb * QK;
    for (int j = threadIdx.x; j < n / 4; j += blockDim.x) {
        float4 v;
        if (STG == 0) {
            v = __ldg((const float4*) x + j);
        } else {
            const float4 g = __ldg((const float4*) x + j), u = __ldg((const float4*) (x + n) + j);
            v = make_float4(g.x / (1.f + expf(-g.x)) * u.x, g.y / (1.f + expf(-g.y)) * u.y, g.z / (1.f + expf(-g.z)) * u.z,
                            g.w / (1.f + expf(-g.w)) * u.w);
        }
        const int i = 4 * j, o = i + (PAD - 64) * (i >> 6);
        if (DT) *(float4*) (xs + o) = v;
        else xs[o] = v.x, xs[o + 1] = v.y, xs[o + 2] = v.z, xs[o + 3] = v.w;
    }
    __syncthreads();
    for (int s = threadIdx.x; s < nb * 8; s += blockDim.x) {
        const float* p = xs + PAD * (s >> 1) + 32 * (s & 1);
        float a = 0.f;
#pragma unroll 8
        for (int l = 0; l < 32; ++l) a += p[l];
        ss[s] = a;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3;
    for (int rr = 0; rr < rpw; ++rr) {
        const int r = (blockIdx.x * rpw + rr) * WPB + warp;
        if (r >= nrows) return;
        const uint8_t* row = W + (size_t) r * nb * QB;
        float a = 0.f;
        for (int b = lane >> 2; b < nb; b += 8) {
            if (DT) a += dot_q4k5(row + (size_t) b * QB, q, xs + 4 * PAD * b, ss + 8 * b);
            else a += dot_q4k(row + (size_t) b * QB, q, xs + 4 * PAD * b, ss + 8 * b);
        }
        a = warp_sum(a);
        if (lane == 0) {
            y[r] = a;
            if (send) send[r] = ((unsigned long long) (kk + 1) << 32) | __float_as_uint(a);
        }
    }
}
// ---- DT 2 (20 Dec, round 3, f16): products in HFMA2. A nibble pair masked out of a qs word
// (w & 0x000F000F, >> 8, >> 4, >> 12) IS a half2 of subnormals q 2^-24 (exact): no permute, no subtraction. x is scaled by 2^S
// (S = 14 - the exponent of max |x| over the vector, so |x 2^S| < 2^14), rounded to f16 and staged in the pairs the masks give
// ((x0, x2), (x1, x3) of every 4, low and high nibbles: one uint4 a word), chunks 144 bytes apart (no bank clashes). An f16 sum
// keeps 8 products; the sums go to f32 and are scaled back by 2^(24 - S); the mins' sums of x stay f32. Not bit for bit the f32
// dots: f16 rounding of x (2^-11) and of 8-product sums.
__device__ __forceinline__ half2 as_h2(uint32_t u) {
    half2 h;
    memcpy(&h, &u, 4);
    return h;
}
__device__ __forceinline__ uint32_t pk_h2(float a, float b) {
    const half2 h = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}
__device__ __forceinline__ float dot_q4k16(const uint8_t* __restrict__ b, int q, const uint4* xc, const float* ss, float unsc) {
    const uint4 hd = __ldg((const uint4*) b);
    int sc0, m0, sc1, m1;
    q4k_scales(hd, q, sc0, m0, sc1, m1);
    __half_raw r0, r1;
    r0.x = (unsigned short) (hd.x & 0xFFFF);
    r1.x = (unsigned short) (hd.x >> 16);
    const float d = __half2float(__half(r0)), dm = __half2float(__half(r1));
    uint32_t w[8];
    *(uint4*) &w[0] = __ldg((const uint4*) (b + 16 + 32 * q));
    *(uint4*) &w[4] = __ldg((const uint4*) (b + 32 + 32 * q));
    half2 a0 = as_h2(0u), a0b = as_h2(0u), a1 = as_h2(0u), a1b = as_h2(0u);
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
        const uint4 xv = xc[wi];
        const uint32_t v = w[wi];
        a0 = __hfma2(as_h2(v & 0x000F000Fu), as_h2(xv.x), a0);
        a0b = __hfma2(as_h2((v >> 8) & 0x000F000Fu), as_h2(xv.y), a0b);
        a1 = __hfma2(as_h2((v >> 4) & 0x000F000Fu), as_h2(xv.z), a1);
        a1b = __hfma2(as_h2((v >> 12) & 0x000F000Fu), as_h2(xv.w), a1b);
    }
    const float2 f0 = __half22float2(__hadd2(a0, a0b)), f1 = __half22float2(__hadd2(a1, a1b));
    const float A0 = (f0.x + f0.y) * unsc, A1 = (f1.x + f1.y) * unsc;
    return d * (sc0 * A0 + sc1 * A1) - dm * (m0 * ss[2 * q] + m1 * ss[2 * q + 1]);
}
inline size_t mv16_smem(int nb) { return (size_t) nb * (4 * 144 + 8 * 4); }
template <int WPB, int STG>
__global__ void __launch_bounds__(WPB * 32) k_mv16(const uint8_t* __restrict__ W, int nrows, int nb, const float* __restrict__ x,
                                                   float* __restrict__ y, int rpw) {
    constexpr int NT = WPB * 32, MAXU = (NBD * 32 + NT - 1) / NT;   // units of 8 values (4 low + 4 high nibbles) a thread
    extern __shared__ __align__(16) unsigned char smb[];
    uint4* xh = (uint4*) smb;                                   // chunk c, word wi at xh[9 c + wi]
    float* ss = (float*) (smb + (size_t) nb * 4 * 144);
    __shared__ float red[32];
    const int n = nb * QK, nu = nb * 32, tid = threadIdx.x;
    float4 lo[MAXU], hi[MAXU];
    float mx = 0.f;
#pragma unroll
    for (int k = 0; k < MAXU; ++k) {
        const int u = tid + k * NT;
        lo[k] = hi[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (u < nu) {
            const int base = 64 * (u >> 3) + 4 * (u & 7);
            auto ld = [&](int i) {
                float4 v = __ldg((const float4*) (x + i));
                if (STG) {
                    const float4 g = v, uu = __ldg((const float4*) (x + n + i));
                    v = make_float4(g.x / (1.f + expf(-g.x)) * uu.x, g.y / (1.f + expf(-g.y)) * uu.y, g.z / (1.f + expf(-g.z)) * uu.z,
                                    g.w / (1.f + expf(-g.w)) * uu.w);
                }
                return v;
            };
            lo[k] = ld(base), hi[k] = ld(base + 32);
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(lo[k].x), fabsf(lo[k].y)), fmaxf(fabsf(lo[k].z), fabsf(lo[k].w))));
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(hi[k].x), fabsf(hi[k].y)), fmaxf(fabsf(hi[k].z), fabsf(hi[k].w))));
        }
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float m = tid < WPB ? red[tid] : 0.f;
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (tid == 0) red[0] = m;
    }
    __syncthreads();
    int e = 0;
    if (red[0] > 0.f) frexpf(red[0], &e);
    const int S = red[0] > 0.f ? 14 - e : 0;
    const float sc = ldexpf(1.f, S), unsc = ldexpf(1.f, 24 - S);
#pragma unroll
    for (int k = 0; k < MAXU; ++k) {
        const int u = tid + k * NT;
        float sl = lo[k].x + lo[k].y + lo[k].z + lo[k].w, sh = hi[k].x + hi[k].y + hi[k].z + hi[k].w;
        for (int o = 1; o < 8; o <<= 1) {   // the 8 words of a 32-value half sit in 8 neighbouring lanes
            sl += __shfl_xor_sync(0xffffffffu, sl, o);
            sh += __shfl_xor_sync(0xffffffffu, sh, o);
        }
        if (u < nu) {
            const int c = u >> 3, wi = u & 7;
            if (wi == 0) ss[2 * c] = sl, ss[2 * c + 1] = sh;
            xh[9 * c + wi] = make_uint4(pk_h2(lo[k].x * sc, lo[k].z * sc), pk_h2(lo[k].y * sc, lo[k].w * sc), pk_h2(hi[k].x * sc, hi[k].z * sc),
                                        pk_h2(hi[k].y * sc, hi[k].w * sc));
        }
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31, q = lane & 3;
    for (int rr = 0; rr < rpw; ++rr) {
        const int r = (blockIdx.x * rpw + rr) * WPB + warp;
        if (r >= nrows) return;
        const uint8_t* row = W + (size_t) r * nb * QB;
        float a = 0.f;
        for (int b = lane >> 2; b < nb; b += 8) a += dot_q4k16(row + (size_t) b * QB, q, xh + 9 * (4 * b + q), ss + 8 * b, unsc);
        a = warp_sum(a);
        if (lane == 0) y[r] = a;
    }
}
// ---- T tokens at once (20 Dec, phase 3): the chunk's tokens are pos0 .. pos0 + T - 1, their rows t * stride in every buffer.
// K and V rows sit at pos % cap: cap = the context on the global layers, window + the largest chunk on the window layers (a ring:
// a chunk's own rows never overwrite a row one of its tokens still sees).
// q-norm and k-norm per head (eps 1e-5), RoPE (llama.cpp NORM: theta = pos * base^(-i/64) by repeated products) on the window
// layers, then the card's K and V row (f16). Grid (QHC + 1, T) blocks of 128 (the last of a token: its K head); qkvg: a token's
// q | k | v | gate, stride floats apart
__global__ void __launch_bounds__(128) k_qk(float* __restrict__ qkvg, int stride, const float* __restrict__ qw, const float* __restrict__ kw,
                                            int pos0, int rope, float base, __half* __restrict__ Kc, __half* __restrict__ Vc, int cap,
                                            const int* __restrict__ dtok, int h0 = 0) {   // dtok (graphs): pos0 = dtok[0] on the card; h0: the first head (QHC: only K and V)
    __shared__ float red[32], sv[HD];
    if (dtok) pos0 = dtok[0];
    const int h = blockIdx.x + h0, t = threadIdx.x, pos = pos0 + blockIdx.y;
    float* row = qkvg + (size_t) blockIdx.y * stride;
    float* x = h < QHC ? row + h * HD : row + QC;
    const float* w = h < QHC ? qw : kw;
    float val = x[t];
    const float sc = rsqrtf(block_sum(val * val, red) / HD + EPS);
    val = val * sc * w[t];
    if (rope) {
        sv[t] = val;
        __syncthreads();
        const float theta_scale = powf(base, -2.0f / HD);
        float theta = (float) pos;
        for (int i = 0; i < (t >> 1); ++i) theta *= theta_scale;
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = sv[t & ~1], x1 = sv[t | 1];
        val = (t & 1) ? x0 * sn + x1 * cs : x0 * cs - x1 * sn;
    }
    x[t] = val;
    if (h == QHC) {
        const size_t r = (size_t) (pos % cap) * HD + t;
        Kc[r] = __float2half(val);
        Vc[r] = __float2half(row[QC + HD + t]);
    }
}
// Attention, split over positions (flash decoding). A block: TQ consecutive tokens (t0 ..) x the card's 16 heads (one KV head: GQA),
// split z of their positions, in tiles of 128 positions with an online softmax. A token at pos sees lo .. pos, lo = pos - window + 1
// (window > 0) or 0. Scores: thread i takes position i of the tile, its K row once for all TQ x 16 queries; values: thread d takes
// dimension d. Writes per (token, split, head): m, l, acc[128] at part + ((t S + z) 16 + h) 130.
constexpr int AT = 128, APART = 2 + HD;
// HG (20 Dec evening): the card's 16 heads in HG groups of HPB = 16 / HG, a group a block (blockIdx.z): each query's scores, softmax
// and value sums are the same operations in the same order as with all 16 in one block (only which block runs them changes), so
// the same bits; one token's attention then runs on S * HG blocks instead of S (S is 1 up to 128 positions)
template <int TQ, int HG = 1>
__global__ void __launch_bounds__(AT) k_attn_part(const float* __restrict__ qkvg, int stride, int T, const __half* __restrict__ Kc,
                                                  const __half* __restrict__ Vc, int cap, int pos0, int window, int S, float scale,
                                                  float* __restrict__ part, const int* __restrict__ dtok) {
    constexpr int HPB = QHC / HG, NQ = TQ * HPB, ES = NQ + 4;
    static_assert(QHC % HG == 0 && NQ % 4 == 0, "whole head groups, queries in fours");
    __shared__ __align__(16) float qs[NQ * HD];   // [query j = tq * HPB + hh][d]
    __shared__ __align__(16) float es[AT * ES];   // [position][query], rows of NQ + 4
    __shared__ float ms[NQ], ls[NQ], cs[NQ];
    if (dtok) pos0 = dtok[0];
    const int tid = threadIdx.x, t0 = blockIdx.y * TQ, z = blockIdx.x, h0 = blockIdx.z * HPB;
    const int nq = min(TQ, T - t0);
    // the block's positions: the union of its tokens' ranges, split z of S
    const int posa = pos0 + t0, posb = pos0 + t0 + nq - 1;
    const int lo = window > 0 ? max(0, posa - window + 1) : 0, span = posb - lo + 1;
    const int chunk = ((span + S - 1) / S + AT - 1) / AT * AT;
    const int p0 = lo + z * chunk, p1 = min(posb, p0 + chunk - 1);
    if (p0 > p1) {   // an empty split: m = -inf, l = 0 (the join skips it) and nothing staged
        if (tid < NQ && tid / HPB < nq) {
            float* o = part + ((size_t) ((t0 + tid / HPB) * S + z) * QHC + h0 + tid % HPB) * APART;
            o[0] = -INFINITY, o[1] = 0.f;
        }
        return;
    }
    for (int i = tid; i < NQ * HD; i += AT) {
        const int j = i / HD, d = i % HD, tq = j / HPB, h = h0 + j % HPB;
        qs[i] = tq < nq ? qkvg[(size_t) (t0 + tq) * stride + h * HD + d] * scale : 0.f;
    }
    if (tid < NQ) ms[tid] = -INFINITY, ls[tid] = 0.f;
    float acc[NQ];
#pragma unroll
    for (int j = 0; j < NQ; ++j) acc[j] = 0.f;
    __syncthreads();
    for (int tb = p0; tb <= p1; tb += AT) {
        // scores of position tb + tid
        {
            const int p = tb + tid;
            float s[NQ];
#pragma unroll
            for (int j = 0; j < NQ; ++j) s[j] = 0.f;
            if (p <= p1) {
                const uint4* kr = (const uint4*) (Kc + (size_t) (p % cap) * HD);
#pragma unroll 2
                for (int c8 = 0; c8 < HD / 8; ++c8) {
                    const uint4 kv = __ldg(kr + c8);
                    const __half2* k2 = (const __half2*) &kv;
                    float kf[8];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const float2 f = __half22float2(k2[u]);
                        kf[2 * u] = f.x, kf[2 * u + 1] = f.y;
                    }
#pragma unroll
                    for (int j = 0; j < NQ; ++j) {
                        const float4 qa = *(const float4*) (qs + j * HD + 8 * c8), qb = *(const float4*) (qs + j * HD + 8 * c8 + 4);
                        s[j] = fmaf(qa.x, kf[0], fmaf(qa.y, kf[1], fmaf(qa.z, kf[2], fmaf(qa.w, kf[3], s[j]))));
                        s[j] = fmaf(qb.x, kf[4], fmaf(qb.y, kf[5], fmaf(qb.z, kf[6], fmaf(qb.w, kf[7], s[j]))));
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NQ; j += 4) {
                float v4[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int tq = (j + u) / HPB, pt = pos0 + t0 + tq;
                    const bool ok = p <= p1 && tq < nq && p <= pt && (window <= 0 || p > pt - window);
                    v4[u] = ok ? s[j + u] : -INFINITY;
                }
                *(float4*) (es + tid * ES + j) = make_float4(v4[0], v4[1], v4[2], v4[3]);   // 16-byte stores, ES = NQ + 4: no bank clashes
            }
        }
        __syncthreads();
        // the online softmax: a warp per query in turn (4 warps)
        for (int j = tid >> 5; j < NQ; j += AT / 32) {
            const int lane = tid & 31;
            float mx = -INFINITY;
            for (int i = lane; i < AT; i += 32) mx = fmaxf(mx, es[i * ES + j]);
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float mo = ms[j], mn = fmaxf(mo, mx);
            float sum = 0.f;
            for (int i = lane; i < AT; i += 32) {
                const float v = es[i * ES + j];
                const float e = mn == -INFINITY ? 0.f : expf(v - mn);
                es[i * ES + j] = e;
                sum += e;
            }
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (lane == 0) {
                const float c = mo == -INFINITY ? 0.f : expf(mo - mn);
                cs[j] = c;
                ls[j] = ls[j] * c + sum;
                ms[j] = mn;
            }
        }
        __syncthreads();
        // values: dimension tid
        {
#pragma unroll
            for (int j = 0; j < NQ; ++j) acc[j] *= cs[j];
            const int np = min(AT, p1 - tb + 1);
            for (int i = 0; i < np; ++i) {
                const float v = __half2float(Vc[(size_t) ((tb + i) % cap) * HD + tid]);
#pragma unroll
                for (int j = 0; j < NQ; j += 4) {
                    const float4 e = *(const float4*) (es + i * ES + j);
                    acc[j] = fmaf(e.x, v, acc[j]);
                    acc[j + 1] = fmaf(e.y, v, acc[j + 1]);
                    acc[j + 2] = fmaf(e.z, v, acc[j + 2]);
                    acc[j + 3] = fmaf(e.w, v, acc[j + 3]);
                }
            }
        }
        __syncthreads();
    }
    for (int j = 0; j < NQ; ++j) {
        const int tq = j / HPB, h = h0 + j % HPB;
        if (tq >= nq) break;
        float* o = part + ((size_t) ((t0 + tq) * S + z) * QHC + h) * APART;
        if (tid == 0) o[0] = ms[j], o[1] = ls[j];
        o[2 + tid] = acc[j];
    }
}
// k_fa (20 Dec, reading): causal attention of a chunk, FlashAttention style in f16 products.
// A block: 4 tokens x the card's 16 heads = 64 query rows (one KV head: GQA), over positions in tiles of 32 with an online softmax
// (f32). Q K^T and P V are HFMA2 products: dot partials kept in f16 for 64 dims, P V partials for the 32 positions of a tile, then
// f32. Thread (rg = tid / 8, cg = tid % 8): rows 4 rg .. 4 rg + 3 (one token), score columns cg + 8 j, output dims 8 cg .. 8 cg + 7 and
// 64 + 8 cg .. 64 + 8 cg + 7. The next tile's K or V rows are loaded into registers while the current one is used. Writes o16 (f16)
// with the sigmoid gate, as k_attn_comb does. Grid ceil(T / 4) blocks of 128
constexpr int FQ = 64, FP = 32, FT = 128, QSTR = 68, KSTR = 68, PSTR = 68;   // strides in 32-bit words (Q, KV) and halves (P)
__device__ __forceinline__ uint32_t h2_bits(float a, float b) {
    const half2 h = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}
__global__ void __launch_bounds__(FT) k_fa(const float* __restrict__ qkvg, int stride, int T, const __half* __restrict__ Kc,
                                           const __half* __restrict__ Vc, int cap, int pos0, int window, float scale,
                                           __half* __restrict__ o16) {
    __shared__ __align__(16) uint32_t Qs[FQ * QSTR];
    __shared__ __align__(16) uint32_t KV[FP * KSTR];
    __shared__ __align__(16) __half Ps[FP * PSTR];   // [position][row]
    const int tid = threadIdx.x, rg = tid >> 3, cg = tid & 7;
    const int t0 = blockIdx.x * 4, nq = min(4, T - t0);
    for (int i = tid; i < FQ * 64; i += FT) {   // Q (scaled) as f16 pairs
        const int r = i >> 6, dp = i & 63, tq = r >> 4, h = r & 15;
        float a = 0.f, b = 0.f;
        if (tq < nq) {
            const float* q = qkvg + (size_t) (t0 + tq) * stride + h * HD + 2 * dp;
            a = q[0] * scale, b = q[1] * scale;
        }
        Qs[r * QSTR + dp] = h2_bits(a, b);
    }
    const int tq = rg >> 2, pt = pos0 + t0 + tq;   // this thread's token and its position
    const bool rowok = tq < nq;
    const int lo_t = window > 0 ? max(0, pt - window + 1) : 0;
    const int posb = pos0 + t0 + nq - 1, lo = window > 0 ? max(0, pos0 + t0 - window + 1) : 0;
    float O[4][16], m[4], l[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        m[i] = -INFINITY, l[i] = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) O[i][k] = 0.f;
    }
    uint4 pre[4];
    auto fetch = [&](const __half* src, int tb, bool zero_past) {   // a tile's 32 rows x 16 uint4: 4 a thread
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = tid + FT * j, row = u >> 4, c16 = u & 15, p = tb + row;
            pre[j] = (zero_past && p > posb) ? make_uint4(0u, 0u, 0u, 0u)
                                             : __ldg((const uint4*) (src + (size_t) (p % cap) * HD) + c16);
        }
    };
    // turn (K, 22 Dec): components y z w x, so that the two halves of a product, both from 16-byte loads (component = register bank), sit in
    // different banks: 63 % of the HFMA2 had a bank conflict. The same products in the same order
    auto store = [&](bool turn) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = tid + FT * j, row = u >> 4, c16 = u & 15;
            const uint4 v = pre[j];
            *(uint4*) &KV[row * KSTR + 4 * c16] = turn ? make_uint4(v.y, v.z, v.w, v.x) : v;
        }
    };
    if (lo <= posb) fetch(Kc, lo, false);
    for (int tb = lo; tb <= posb; tb += FP) {
        __syncthreads();   // the last tile's P V is done with KV (and Q is staged)
        store(true);
        __syncthreads();
        fetch(Vc, tb, true);   // V rows in flight during the scores
        float s[4][4];
        {
            half2 ha[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) s[i][j] = 0.f, ha[i][j] = __float2half2_rn(0.f);
#pragma unroll 4
            for (int d8 = 0; d8 < 16; ++d8) {
                uint4 qv[4], kv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) qv[i] = *(const uint4*) &Qs[(4 * rg + i) * QSTR + 4 * d8];
#pragma unroll
                for (int j = 0; j < 4; ++j) kv[j] = *(const uint4*) &KV[(cg + 8 * j) * KSTR + 4 * d8];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        half2 a = ha[i][j];
                        a = __hfma2(as_h2(qv[i].x), as_h2(kv[j].w), a);
                        a = __hfma2(as_h2(qv[i].y), as_h2(kv[j].x), a);
                        a = __hfma2(as_h2(qv[i].z), as_h2(kv[j].y), a);
                        a = __hfma2(as_h2(qv[i].w), as_h2(kv[j].z), a);
                        ha[i][j] = a;
                    }
                if ((d8 & 7) == 7) {   // every 64 dims to f32
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 f = __half22float2(ha[i][j]);
                            s[i][j] += f.x + f.y;
                            ha[i][j] = __float2half2_rn(0.f);
                        }
                }
            }
        }
        // the online softmax: a row's 32 columns sit in the 8 lanes cg = 0..7 of its row group
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = tb + cg + 8 * j;
                const bool ok = rowok && p <= posb && p <= pt && p >= lo_t;
                s[i][j] = ok ? s[i][j] : -INFINITY;
                mx = fmaxf(mx, s[i][j]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            const float mn = fmaxf(m[i], mx);
            const float corr = m[i] == -INFINITY ? 0.f : expf(m[i] - mn);
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = mn == -INFINITY ? 0.f : expf(s[i][j] - mn);
                s[i][j] = e;
                sum += e;
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            sum += __shfl_xor_sync(0xffffffffu, sum, 4);
            l[i] = l[i] * corr + sum;
            m[i] = mn;
#pragma unroll
            for (int k = 0; k < 16; ++k) O[i][k] *= corr;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {   // P as [position][row]: the 4 rows of this thread in one 8-byte store
            const uint2 w = make_uint2(h2_bits(s[0][j], s[1][j]), h2_bits(s[2][j], s[3][j]));
            *(uint2*) &Ps[(cg + 8 * j) * PSTR + 4 * rg] = w;
        }
        __syncthreads();   // the scores are done with K; P is visible
        store(false);      // V
        __syncthreads();
        if (tb + FP <= posb) fetch(Kc, tb + FP, false);   // the next K rows in flight during P V
        {
            half2 pa[4][8];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int k = 0; k < 8; ++k) pa[i][k] = __float2half2_rn(0.f);
#pragma unroll 4
            for (int p = 0; p < FP; ++p) {
                const uint2 pw = *(const uint2*) &Ps[p * PSTR + 4 * rg];
                const uint4 v0 = *(const uint4*) &KV[p * KSTR + 4 * cg], v1 = *(const uint4*) &KV[p * KSTR + 32 + 4 * cg];
                const half2 p01 = as_h2(pw.x), p23 = as_h2(pw.y);
                const half2 pr[4] = {__low2half2(p01), __high2half2(p01), __low2half2(p23), __high2half2(p23)};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    pa[i][0] = __hfma2(pr[i], as_h2(v0.x), pa[i][0]);
                    pa[i][1] = __hfma2(pr[i], as_h2(v0.y), pa[i][1]);
                    pa[i][2] = __hfma2(pr[i], as_h2(v0.z), pa[i][2]);
                    pa[i][3] = __hfma2(pr[i], as_h2(v0.w), pa[i][3]);
                    pa[i][4] = __hfma2(pr[i], as_h2(v1.x), pa[i][4]);
                    pa[i][5] = __hfma2(pr[i], as_h2(v1.y), pa[i][5]);
                    pa[i][6] = __hfma2(pr[i], as_h2(v1.z), pa[i][6]);
                    pa[i][7] = __hfma2(pr[i], as_h2(v1.w), pa[i][7]);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float2 f = __half22float2(pa[i][k]);
                    O[i][2 * k] += f.x, O[i][2 * k + 1] += f.y;
                }
        }
    }
    if (!rowok) return;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int h = (4 * rg + i) & 15;
        const float inv = 1.f / l[i];
        const float* g = qkvg + (size_t) (t0 + tq) * stride + QC + 2 * HD + h * HD;
        __half* o = o16 + (size_t) (t0 + tq) * QC + h * HD;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int d = k < 4 ? 8 * cg + 2 * k : 64 + 8 * cg + 2 * (k - 4);
            const float a = O[i][2 * k] * inv / (1.f + expf(-g[d])), b = O[i][2 * k + 1] * inv / (1.f + expf(-g[d + 1]));
            *(uint32_t*) (o + d) = h2_bits(a, b);
        }
    }
}
// the splits joined, times sigmoid(gate): o[t][h][d] (f32) and/or o16 (f16). Grid (T, 16) blocks of 128. The splits' m and l are
// loaded in parallel into shared memory first (S <= 128; a loop of S dependent loads cost ~1 ms a token at S = 112, 20 Dec); the
// same sums in the same order as before
__global__ void __launch_bounds__(HD) k_attn_comb(const float* __restrict__ part, int S, const float* __restrict__ qkvg, int stride,
                                                  float* __restrict__ o, __half* __restrict__ o16) {
    __shared__ float sm_[HD], sl_[HD];
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* pp = part + ((size_t) t * S * QHC + h) * APART;
    if (d < S) sm_[d] = pp[(size_t) d * QHC * APART], sl_[d] = pp[(size_t) d * QHC * APART + 1];
    __syncthreads();
    float M = -INFINITY;
    for (int z = 0; z < S; ++z) M = fmaxf(M, sm_[z]);
    float l = 0.f, a = 0.f;
    for (int z = 0; z < S; ++z) {
        if (sl_[z] == 0.f) continue;
        const float w = expf(sm_[z] - M);
        l = fmaf(w, sl_[z], l);
        a = fmaf(w, pp[(size_t) z * QHC * APART + 2 + d], a);
    }
    a /= l;
    if (qkvg) {   // (null: no gate, the drafter)
        const float g = qkvg[(size_t) t * stride + QC + 2 * HD + h * HD + d];
        a *= 1.f / (1.f + expf(-g));
    }
    const size_t i = (size_t) t * QC + h * HD + d;
    if (o) o[i] = a;
    if (o16) o16[i] = __float2half(a);
}
// the exchange: card c writes its T x N partials to the other card's inbox (slot k % 2, count k + 1 in the high bits), waits for
// the other's, adds card 0's and card 1's (the same order on both cards), x += rms(sum, 1e-8) * pw, then the next norm
// xa = rms(x) * wn as k_rms makes it (f32 to xa and/or f16 to xa16). k comes from the host: both cards count their exchanges alike.
// Grid T blocks of 1024
constexpr int XSLOTS = 2;
struct Xch {
    unsigned long long* send;          // the other card's inbox
    const unsigned long long* recv;    // this card's inbox
    size_t slot;                       // words a slot (the largest chunk x N)
};
__device__ __forceinline__ float x_wait(const volatile unsigned long long* o, size_t i, unsigned k) {
    unsigned long long w = o[i];
    if ((unsigned) (w >> 32) != k + 1) {
        const long long t0 = clock64();
        do {
            w = o[i];
            if (clock64() - t0 > 30000000000LL) {
                printf("mg: exchange %u waits too long\n", k);
                __trap();
            }
        } while ((unsigned) (w >> 32) != k + 1);
    }
    return __uint_as_float((unsigned) w);
}
__global__ void __launch_bounds__(1024) k_join(const float* __restrict__ part, Xch X, unsigned k, int c, float* __restrict__ x,
                                               const float* __restrict__ pw, const float* __restrict__ wn, float* __restrict__ xa,
                                               __half* __restrict__ xa16, int sent, const int* __restrict__ dtok, unsigned off, int nseg = 1, size_t ss = 0) {
    // nseg: the partials come in column parts (k_lr), ss floats apart: added first, in order
    auto pt = [&](size_t i) {
        float a = part[i];
        for (int s = 1; s < nseg; ++s) a += part[(size_t) s * ss + i];
        return a;
    };
    // sent: the producer already sent the partials; dtok (graphs): k = dtok[1] + off
    __shared__ float red[32];
    if (dtok) k = (unsigned) dtok[1] + off;
    const int t = blockIdx.x;
    const size_t base = (size_t) (k % XSLOTS) * X.slot + (size_t) t * N, row = (size_t) t * N;
    constexpr int PT = (N + 1023) / 1024;
    for (int j = 0; j < PT && !sent; ++j) {
        const int i = threadIdx.x + 1024 * j;
        if (i < N) X.send[base + i] = ((unsigned long long) (k + 1) << 32) | __float_as_uint(pt(row + i));
    }
    float s[PT], sq = 0.f;
#pragma unroll
    for (int j = 0; j < PT; ++j) {
        const int i = threadIdx.x + 1024 * j;
        s[j] = 0.f;
        if (i < N) {
            const float o = x_wait(X.recv, base + i, k), m = pt(row + i);
            s[j] = c == 0 ? m + o : o + m;
            sq = fmaf(s[j], s[j], sq);
        }
    }
    const float sc = rsqrtf(block_sum(sq, red) / N + EPS_POST);
    float ss2 = 0.f;
#pragma unroll
    for (int j = 0; j < PT; ++j) {
        const int i = threadIdx.x + 1024 * j;
        if (i < N) {
            s[j] = x[row + i] + s[j] * sc * pw[i];
            x[row + i] = s[j];
            ss2 = fmaf(s[j], s[j], ss2);
        }
    }
    const float sc2 = rsqrtf(block_sum(ss2, red) / N + EPS);
#pragma unroll
    for (int j = 0; j < PT; ++j) {
        const int i = threadIdx.x + 1024 * j;
        if (i < N) {
            const float v = s[j] * sc2 * wn[i];
            if (xa) xa[row + i] = v;
            if (xa16) xa16[row + i] = __float2half(v);
        }
    }
}
// k_join_dma (20 Dec, reading): the same sums as k_join, but the other card's partials (f32, no counts) are already in this card's
// own memory: a copy engine moved them (cudaMemcpyPeerAsync) and the stream waited on the other card's event. Grid T blocks of 1024
__global__ void __launch_bounds__(1024) k_join_dma(const float* __restrict__ part, const float* __restrict__ other, int c, float* __restrict__ x,
                                                   const float* __restrict__ pw, const float* __restrict__ wn, float* __restrict__ xa,
                                                   __half* __restrict__ xa16) {
    __shared__ float red[32];
    const size_t row = (size_t) blockIdx.x * N;
    constexpr int PT = (N + 1023) / 1024;
    float s[PT], ss = 0.f;
#pragma unroll
    for (int j = 0; j < PT; ++j) {
        const int i = threadIdx.x + 1024 * j;
        s[j] = 0.f;
        if (i < N) {
            const float o = other[row + i], m = part[row + i];
            s[j] = c == 0 ? m + o : o + m;
            ss = fmaf(s[j], s[j], ss);
        }
    }
    const float sc = rsqrtf(block_sum(ss, red) / N + EPS_POST);
    float ss2 = 0.f;
#pragma unroll
    for (int j = 0; j < PT; ++j) {
        const int i = threadIdx.x + 1024 * j;
        if (i < N) {
            s[j] = x[row + i] + s[j] * sc * pw[i];
            x[row + i] = s[j];
            ss2 = fmaf(s[j], s[j], ss2);
        }
    }
    const float sc2 = rsqrtf(block_sum(ss2, red) / N + EPS);
#pragma unroll
    for (int j = 0; j < PT; ++j) {
        const int i = threadIdx.x + 1024 * j;
        if (i < N) {
            const float v = s[j] * sc2 * wn[i];
            if (xa) xa[row + i] = v;
            if (xa16) xa16[row + i] = __float2half(v);
        }
    }
}
// rms over each of T rows of n (grid T blocks of 1024): y = x * rsqrt(mean(x^2) + eps) * (w or 1), f32 to y and/or f16 to y16
__global__ void __launch_bounds__(1024) k_rms_t(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                                                __half* __restrict__ y16, int n, float eps) {
    __shared__ float red[32];
    const size_t row = (size_t) blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss = fmaf(x[row + i], x[row + i], ss);
    const float sc = rsqrtf(block_sum(ss, red) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = x[row + i] * sc * (w ? w[i] : 1.f);
        if (y) y[row + i] = v;
        if (y16) y16[row + i] = __float2half(v);
    }
}
// h16[t][i] = silu(g) * u (gu: a token's gate | up, 2 FFC floats), as k_mv2's STG 1 makes it
__global__ void k_swiglu16(const float* __restrict__ gu, __half* __restrict__ h16, int T) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * FFC) return;
    const size_t t = i / FFC, j = i % FFC;
    const float g = gu[t * 2 * FFC + j], u = gu[t * 2 * FFC + FFC + j];
    h16[i] = __float2half(g / (1.f + expf(-g)) * u);
}
__global__ void k_probe(unsigned long long* p, int n, unsigned long long seed) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = seed + (unsigned long long) i * 2654435761ull;
}
// logits: cap tanh(l * scale / cap)
__global__ void k_softcap(float* __restrict__ l, int n, float scale, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) l[i] = cap > 0.f ? cap * tanhf(l[i] * scale / cap) : l[i] * scale;
}
// the largest of n logits and its index (base + i) as two floats; one block of 1024
__global__ void __launch_bounds__(1024) k_argmax(const float* __restrict__ l, int n, int base, float* __restrict__ out) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    float v = -INFINITY;
    int idx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (l[i] > v) v = l[i], idx = i;
    for (int o = 16; o; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
        if (v2 > v || (v2 == v && i2 < idx)) v = v2, idx = i2;
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) bv[w] = v, bi[w] = idx;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int) (blockDim.x >> 5); ++i)
            if (bv[i] > v || (bv[i] == v && bi[i] < idx)) v = bv[i], idx = bi[i];
        out[0] = v;
        out[1] = __int_as_float(base + idx);
    }
}

}  // namespace mg
