// mg_p5000.cuh (29 Dec 2026): Quadro P5000 (sm_61) only paths for engine-mg. GP104 runs FP16 arithmetic at 1/64 of its f32 rate,
// so the window product, window attention and drafter mat-vecs below use f32 throughout. The Q4_K weights keep the IL32 layout and
// the column parts, the prepared vectors are raw f32 in [t][nb][QK] plus the raw 32-value sums in the existing ssn buffer.
// All arithmetic orders are fixed (independent of the window size, tile shape and staged superblocks), so a token gets the same
// bits alone and in a window. Everything here is behind MG_P5000 and never compiled into the sm_60 build.
#pragma once
#if MG_P5000

#include "mg_df2.cuh"
#include "mg_wattn.cuh"

namespace mg {

// ---- f32 window product (k_lr's interface and IL32 weights)
// one unit (lo: base .. base + 3, hi: base + 32 ..) of token t's vector: raw f32 values and raw 32-value sums
__device__ __forceinline__ void lr_store5(LrX P, int t, int nb, int u, bool on, float4 lo, float4 hi) {
    float sl = lo.x + lo.y + lo.z + lo.w, sh = hi.x + hi.y + hi.z + hi.w;
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) {
        sl += __shfl_xor_sync(0xffffffffu, sl, o);
        sh += __shfl_xor_sync(0xffffffffu, sh, o);
    }
    if (!on) return;
    const int base = 64 * (u >> 3) + 4 * (u & 7);
    float* x = P.xf + (size_t) t * nb * QK;
    *(float4*) (x + base) = lo;
    *(float4*) (x + base + 32) = hi;
    if ((u & 7) == 0) *(float2*) (P.ssn + (size_t) t * nb * 8 + 2 * (u >> 3)) = make_float2(sl, sh);
}
// k_lrprep's work for the f32 vectors: STG 1 silu(gate) * up, NSEG column parts of x0 ss floats apart
template <int STG, int NBX = NBD, int NSEG = 1>
__global__ void __launch_bounds__(1024) k_lrprep5(const float* __restrict__ x0, int stride, int nb, LrX P, size_t ss = 0) {
    constexpr int NT = 1024, MAXU = (NBX * 32 + NT - 1) / NT;
    const int n = nb * QK, nu = nb * 32, tid = threadIdx.x, t = blockIdx.x;
    const float* x = x0 + (size_t) t * stride;
#pragma unroll
    for (int k = 0; k < MAXU; ++k) {
        const int u = tid + k * NT;
        float4 lo = make_float4(0.f, 0.f, 0.f, 0.f), hi = lo;
        int base = 0;
        if (u < nu) {
            base = 64 * (u >> 3) + 4 * (u & 7);
            auto rd = [&](int i) {
                float4 p[NSEG];
#pragma unroll
                for (int s = 0; s < NSEG; ++s) p[s] = __ldg((const float4*) (x + (size_t) s * ss + i));
#pragma unroll
                for (int s = 1; s < NSEG; ++s) p[0] = f4add(p[0], p[s]);
                return p[0];
            };
            auto ld = [&](int i) {
                float4 v = rd(i);
                if (STG) {
                    const float4 g = v, uu = rd(n + i);
                    v = make_float4(g.x / (1.f + expf(-g.x)) * uu.x, g.y / (1.f + expf(-g.y)) * uu.y,
                                    g.z / (1.f + expf(-g.z)) * uu.z, g.w / (1.f + expf(-g.w)) * uu.w);
                }
                return v;
            };
            lo = ld(base), hi = ld(base + 32);
        }
        float sl = lo.x + lo.y + lo.z + lo.w, sh = hi.x + hi.y + hi.z + hi.w;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            sl += __shfl_xor_sync(0xffffffffu, sl, o);
            sh += __shfl_xor_sync(0xffffffffu, sh, o);
        }
        if (u < nu) {
            float* xp = P.xf + (size_t) t * nb * QK;
            *(float4*) (xp + base) = lo;
            *(float4*) (xp + base + 32) = hi;
            if ((u & 7) == 0) *(float2*) (P.ssn + (size_t) t * nb * 8 + 2 * (u >> 3)) = make_float2(sl, sh);
        }
    }
}
// f32 product: same grid and segments as k_lr; s[r][t] accumulates the quarters and superblocks in a fixed order
template <int TT, int RL, int WPB, int TS>
__global__ void __launch_bounds__(WPB * 32) k_lr5(const uint4* __restrict__ W, int nrows, int nb, const float* __restrict__ xf,
                                                 const float* __restrict__ ssn, float* __restrict__ y, int ldy, size_t segstride) {
    constexpr int NT = WPB * 32;
    constexpr int TS5 = (TS * TT <= 40) ? TS : 40 / TT;   // f32 x: 1 KB a superblock a token, keep static shared under 48 KB
    __shared__ __align__(16) float xs[TS5 * TT * QK];
    __shared__ __align__(16) float2 s2[TS5 * TT * 4];
    const int tid = threadIdx.x, lane = tid & 31, g0 = (blockIdx.x * WPB + (tid >> 5)) * RL, ng = nrows >> 5;
    const int seg = blockIdx.y, SEG = gridDim.y, bb = (nb * seg) / SEG, be = (nb * (seg + 1)) / SEG;
    float s[RL][TT];
#pragma unroll
    for (int r = 0; r < RL; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t) s[r][t] = 0.f;
    const bool live = g0 < ng;
    for (int bt = bb; bt < be; bt += TS5) {
        const int nt = min(TS5, be - bt);
        __syncthreads();
        for (int i = tid; i < nt * TT * 64; i += NT) {
            const int idx4 = i & 63, t = (i >> 6) % TT, ib = i / (64 * TT);
            const float4* src = (const float4*) xf + (((size_t) t * nb + bt + ib) * QK) / 4 + idx4;
            ((float4*) xs)[(ib * TT + t) * 64 + idx4] = __ldg(src);
        }
        for (int i = tid; i < nt * TT * 4; i += NT) {
            const int q = i & 3, t = (i >> 2) % TT, ib = i / (4 * TT);
            s2[(ib * TT + t) * 4 + q] = __ldg((const float2*) ssn + ((size_t) t * nb + bt + ib) * 4 + q);
        }
        __syncthreads();
        if (!live) continue;
        for (int ib = 0; ib < nt; ++ib) {
            const int b = bt + ib;
            uint4 hd[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) hd[r] = __ldg(il32(W, nb, min(g0 + r, ng - 1), b, 0, lane));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t w[RL][8];
#pragma unroll
                for (int r = 0; r < RL; ++r) {
                    const uint4* p = il32(W, nb, min(g0 + r, ng - 1), b, 1 + 2 * q, lane);
                    *(uint4*) &w[r][0] = __ldg(p);
                    *(uint4*) &w[r][4] = __ldg(p + 32);
                }
#pragma unroll
                for (int r = 0; r < RL; ++r) {
                    float a0[TT], a1[TT];
#pragma unroll
                    for (int t = 0; t < TT; ++t) a0[t] = 0.f, a1[t] = 0.f;
#pragma unroll
                    for (int wi = 0; wi < 8; ++wi) {
                        const uint32_t v = w[r][wi];
                        const uint32_t vl = v & 0x0F0F0F0Fu, vh = (v >> 4) & 0x0F0F0F0Fu;
#pragma unroll
                        for (int t = 0; t < TT; ++t) {
                            const float* xq = xs + (ib * TT + t) * QK + q * 64;
                            const float4 xl = *(const float4*) (xq + 4 * wi);
                            const float4 xh = *(const float4*) (xq + 32 + 4 * wi);
                            float v0 = a0[t], v1 = a1[t];
                            v0 = fmaf(q128(vl, 0x4055u), xl.x, v0), v0 = fmaf(q128(vl, 0x4155u), xl.y, v0);
                            v0 = fmaf(q128(vl, 0x4255u), xl.z, v0), v0 = fmaf(q128(vl, 0x4355u), xl.w, v0);
                            v1 = fmaf(q128(vh, 0x4055u), xh.x, v1), v1 = fmaf(q128(vh, 0x4155u), xh.y, v1);
                            v1 = fmaf(q128(vh, 0x4255u), xh.z, v1), v1 = fmaf(q128(vh, 0x4355u), xh.w, v1);
                            a0[t] = v0, a1[t] = v1;
                        }
                    }
                    int sc0, m0, sc1, m1;
                    q4k_scales(hd[r], q, sc0, m0, sc1, m1);
                    const float2 df = __half22float2(as_h2(hd[r].x));
                    const float D0 = df.x * (float) sc0, D1 = df.x * (float) sc1;
                    // q128 sums (128 + q) x; 128 sum(x) moves into the min term (one rounding order, independent of T/tile)
                    const float E0 = -df.y * (float) m0 - 128.f * D0, E1 = -df.y * (float) m1 - 128.f * D1;
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        const float2 sv = s2[(ib * TT + t) * 4 + q];
                        float a = s[r][t];
                        a = fmaf(D0, a0[t], a);
                        a = fmaf(D1, a1[t], a);
                        a = fmaf(E0, sv.x, a);
                        a = fmaf(E1, sv.y, a);
                        s[r][t] = a;
                    }
                }
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (int r = 0; r < RL; ++r) {
        const int row = (g0 + r) * 32 + lane;
        if (g0 + r < ng)
#pragma unroll
            for (int t = 0; t < TT; ++t) y[seg * segstride + (size_t) t * ldy + row] = s[r][t];
    }
}
// the window's residual join, writing the next f32 vector (k_joinp's work)
template <int W, int NSEG>
__global__ void __launch_bounds__(1024) k_joinp5(const float* __restrict__ part, size_t ss, XchF X, Xch XW, unsigned k, int c,
                                                 float* __restrict__ x, const float* __restrict__ pw, const float* __restrict__ wn, LrX P) {
    constexpr int J = XM<W>::P;
    __shared__ float red[32];
    __shared__ __align__(16) float sx[N];
    const int t = blockIdx.x, u = threadIdx.x;
    const size_t row = (size_t) t * N, slot = W == 1 ? (size_t) (k % XSLOTS) * XW.slot + row : (size_t) (k % XSLOTS) * WMAXB * N + row;
    float v[J][W], sq = 0.f, p[NSEG][J][W];
    if (W == 2) {
#pragma unroll
        for (int s = 0; s < NSEG; ++s)
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const int i = W * (u + 1024 * j);
                const float2 a = i < N ? __ldg((const float2*) (part + (size_t) s * ss + row + i)) : make_float2(0.f, 0.f);
                p[s][j][0] = a.x, p[s][j][W - 1] = a.y;
            }
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
#pragma unroll
        for (int w = 0; w < W; ++w) v[j][w] = 0.f;
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = W == 2 ? p[0][j][w] : part[row + i + w];
#pragma unroll
            for (int s = 1; s < NSEG; ++s) v[j][w] += W == 2 ? p[s][j][w] : part[(size_t) s * ss + row + i + w];
        }
        x_send<W>(X.send, XW.send, slot + i, v[j], k);
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
        float o[W];
        x_recv<W>(X.recv, XW.recv, slot + i, o, k);
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = c == 0 ? v[j][w] + o[w] : o[w] + v[j][w];
            sq = fmaf(v[j][w], v[j][w], sq);
        }
    }
    const float sc = rsqrtf(block_sum(sq, red) / N + EPS_POST);
    sq = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = x[row + i + w] + v[j][w] * sc * pw[i + w];
            sq = fmaf(v[j][w], v[j][w], sq);
        }
#pragma unroll
        for (int w = 0; w < W; ++w) x[row + i + w] = v[j][w];
    }
    const float sc2 = rsqrtf(block_sum(sq, red) / N + EPS);
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) sx[i + w] = v[j][w] * sc2 * wn[i + w];
    }
    __syncthreads();
    const bool on = u < N / 8;
    const int base = 64 * (u >> 3) + 4 * (u & 7);
    float4 lo = make_float4(0.f, 0.f, 0.f, 0.f), hi = lo;
    if (on) lo = *(const float4*) (sx + base), hi = *(const float4*) (sx + base + 32);
    lr_store5(P, t, NBN, u, on, lo, hi);
}

// ---- f32 window attention (k_wattn's interface and fixed tile/part order)
template <int TT, int HPB, bool DR = false>
__global__ void __launch_bounds__(WT) k_wattn5(const float* __restrict__ qkvg, int stride, int t0, int T, const __half* __restrict__ Kc,
                                               const __half* __restrict__ Vc, int cap, int pos0, int window, int zb, int G, int S, float scale,
                                               float* __restrict__ part, int floor0 = 0) {
    constexpr int NQ = TT * HPB;
    static_assert(NQ % 4 == 0 && NQ <= 16 && (NQ & (NQ - 1)) == 0, "queries: 4, 8 or 16");
    __shared__ __align__(16) float qs[NQ * HD];
    __shared__ __align__(16) float ps[NQ * WT];
    __shared__ __align__(16) float ws[4 * NQ];
    __shared__ __align__(8) float2 ac[NQ * 64];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, h0 = blockIdx.y * HPB, z = blockIdx.x;
    const int first = pos0 + t0, last = first + T - 1;
    constexpr int KR = DR ? 4 * HD : HD;
    if (DR) Kc += (h0 >> 2) * HD, Vc += (h0 >> 2) * HD;
    const int pa = (zb + z) * G * WT, lo = max(pa, max(floor0, window > 0 ? first - window + 1 : 0)), hi = min(last, pa + G * WT - 1);
    float m[NQ], l[NQ];
#pragma unroll
    for (int j = 0; j < NQ; ++j) m[j] = -INFINITY, l[j] = 0.f;
    float2 acc[NQ];
#pragma unroll
    for (int j = 0; j < NQ; ++j) acc[j] = make_float2(0.f, 0.f);
    if (lo <= hi) {
        for (int i = tid; i < NQ * HD; i += WT) {
            const int j = i / HD, d = i % HD, t = j / HPB, h = h0 + j % HPB;
            float v = 0.f;
            if (t < T) v = qkvg[(size_t) (t0 + t) * stride + h * HD + d] * scale;
            qs[i] = v;
        }
        __syncthreads();
        for (int tb = lo / WT * WT; tb <= hi; tb += WT) {
            const int p = tb + tid;
            const bool on = p >= lo && p <= hi;
            float s[NQ];
#pragma unroll
            for (int j = 0; j < NQ; ++j) s[j] = 0.f;
            if (on) {
                const uint4* kr = (const uint4*) (Kc + (size_t) (p % cap) * KR);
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
                        s[j] = fmaf(qa.x, kf[0], s[j]);
                        s[j] = fmaf(qa.y, kf[1], s[j]);
                        s[j] = fmaf(qa.z, kf[2], s[j]);
                        s[j] = fmaf(qa.w, kf[3], s[j]);
                        s[j] = fmaf(qb.x, kf[4], s[j]);
                        s[j] = fmaf(qb.y, kf[5], s[j]);
                        s[j] = fmaf(qb.z, kf[6], s[j]);
                        s[j] = fmaf(qb.w, kf[7], s[j]);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NQ; ++j) {
                const int pt = first + j / HPB;
                if (!(on && j / HPB < T && (DR || p <= pt) && (window <= 0 || p > pt - window))) s[j] = -INFINITY;
            }
            float mn[NQ];
            {
                const float r = warp_max_many<NQ>(s, lane);
                if ((lane & (32 / NQ - 1)) == 0) ws[warp * NQ + many_index<NQ>(lane)] = r;
                __syncthreads();
#pragma unroll
                for (int j = 0; j < NQ; j += 4) {
                    float4 a = *(const float4*) (ws + j);
#pragma unroll
                    for (int w = 1; w < 4; ++w) {
                        const float4 b = *(const float4*) (ws + w * NQ + j);
                        a = make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w));
                    }
                    mn[j] = fmaxf(m[j], a.x), mn[j + 1] = fmaxf(m[j + 1], a.y), mn[j + 2] = fmaxf(m[j + 2], a.z), mn[j + 3] = fmaxf(m[j + 3], a.w);
                }
            }
#pragma unroll
            for (int j = 0; j < NQ; ++j) s[j] = s[j] == -INFINITY ? 0.f : expf(s[j] - mn[j]);
            __syncthreads();
            {
                const float r = warp_sum_many<NQ>(s, lane);
                if ((lane & (32 / NQ - 1)) == 0) ws[warp * NQ + many_index<NQ>(lane)] = r;
            }
#pragma unroll
            for (int j = 0; j < NQ; ++j) ps[j * WT + tid] = s[j];
            __syncthreads();
#pragma unroll
            for (int j = 0; j < NQ; j += 4) {
                float4 a = *(const float4*) (ws + j);
#pragma unroll
                for (int w = 1; w < 4; ++w) a = f4add(a, *(const float4*) (ws + w * NQ + j));
                const float sm[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float c = m[j + u] == -INFINITY ? 0.f : expf(m[j + u] - mn[j + u]);
                    l[j + u] = l[j + u] * c + sm[u];
                    m[j + u] = mn[j + u];
                    acc[j + u].x *= c, acc[j + u].y *= c;
                }
            }
            const int d = 2 * (tid & 63), i0 = (tid >> 6) * 64;
#pragma unroll 8
            for (int i = 0; i < 64; ++i) {
                const int ip = i0 + i, pp = tb + ip;
                float2 v = make_float2(0.f, 0.f);
                if (pp >= lo && pp <= hi) v = __half22float2(*(const __half2*) (Vc + (size_t) (pp % cap) * KR + d));
#pragma unroll
                for (int j = 0; j < NQ; ++j) {
                    const float wv = ps[j * WT + ip];
                    acc[j].x = fmaf(wv, v.x, acc[j].x);
                    acc[j].y = fmaf(wv, v.y, acc[j].y);
                }
            }
            __syncthreads();
        }
    }
    if (tid >= 64)
#pragma unroll
        for (int j = 0; j < NQ; ++j) ac[j * 64 + (tid & 63)] = acc[j];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        const int t = j / HPB;
        if (t >= T) break;
        float* o = part + ((size_t) ((t0 + t) * S + z) * QHC + h0 + j % HPB) * APART;
        if (tid == 0) *(float2*) o = make_float2(m[j], l[j]);
        if (tid < 64) {
            const float2 b = ac[j * 64 + tid];
            *(float2*) (o + 2 + 2 * tid) = make_float2(acc[j].x + b.x, acc[j].y + b.y);
        }
    }
}

// ---- f32 drafter mat-vec (f16 IL32 weights, converted on load; fixed order over pieces and columns)
template <int TT>
__global__ void __launch_bounds__(32) k_d2_hmv5(const uint4* __restrict__ W, int rows, const float* __restrict__ x, float* __restrict__ y) {
    constexpr int NC8 = N / 8 / D2SEG;
    __shared__ __align__(16) float xs[NC8 * TT * 8];
    const int lane = threadIdx.x, g = blockIdx.x, seg = blockIdx.y;
    for (int i = lane; i < NC8 * TT; i += 32) {
        const int t = i % TT, pl = i / TT, c = (seg * NC8 + pl) * 8;
        const float4 a = __ldg((const float4*) (x + (size_t) t * N + c)), b = __ldg((const float4*) (x + (size_t) t * N + c + 4));
        float* dst = xs + (pl * TT + t) * 8;
        *(float4*) dst = a, *(float4*) (dst + 4) = b;
    }
    __syncthreads();
    float s[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) s[t] = 0.f;
    const uint4* w0 = W + ((size_t) g * (N / 8) + seg * NC8) * 32 + lane;
    for (int k = 0; k < NC8; k += 8) {
        uint4 w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = __ldg(w0 + (k + j) * 32);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const __half2* h2 = (const __half2*) &w[j];
            float wf[8];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 f = __half22float2(h2[u]);
                wf[2 * u] = f.x, wf[2 * u + 1] = f.y;
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float* xv = xs + ((k + j) * TT + t) * 8;
#pragma unroll
                for (int d = 0; d < 8; ++d) s[t] = fmaf(wf[d], xv[d], s[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) y[((size_t) seg * TT + t) * rows + g * 32 + lane] = s[t];
}
// the drafter's input side convolution, writing the next f32 vector
__global__ void __launch_bounds__(1024) k_d2_convp5(const float* __restrict__ y, const float* __restrict__ dp, int R, const float* __restrict__ b,
                                                    float* __restrict__ d, LrX P) {
    __shared__ float ds[D2DYN];
    const int t = blockIdx.x, u = threadIdx.x, base = 64 * (u >> 3) + 4 * (u & 7);
    const bool on = u < N / 8;
    for (int i = u; i < D2DYN; i += 1024) {
        float a = dp[(size_t) t * D2DYN + i];
#pragma unroll
        for (int s = 1; s < D2SEG; ++s) a += dp[((size_t) s * R + t) * D2DYN + i];
        ds[i] = a;
        d[(size_t) t * D2DYN + i] = a;
    }
    __syncthreads();
    float4 v[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = base + 32 * j;
        v[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (!on) continue;
        const float d0 = ds[i / D2G], d1 = ds[D2NG + i / D2G];
        const float4 b0 = __ldg((const float4*) (b + i));
        v[j] = f4mul(*(const float4*) (y + (size_t) t * N + i), make_float4(b0.x + d0, b0.y + d0, b0.z + d0, b0.w + d0));
        if (t > 0) {
            const float4 b1 = __ldg((const float4*) (b + N + i));
            v[j] = f4add(v[j], f4mul(*(const float4*) (y + (size_t) (t - 1) * N + i),
                                     make_float4(b1.x + d1, b1.y + d1, b1.z + d1, b1.w + d1)));
        }
    }
    lr_store5(P, t, NBN, u, on, v[0], v[1]);
}

}  // namespace mg
#endif  // MG_P5000
