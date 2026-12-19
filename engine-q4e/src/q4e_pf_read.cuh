// q4e_pf_read.cuh: reading a prompt in chunks on both cards (4 Dec 2026), the kernels of q4e_pf.cuh around Engine's cards.
//
// Engine::pf (when Q4E_PF is not 0) reads a prompt but its last token in chunks of Q4E_PF_CHUNK tokens (2048), each as two
// halves; the last token then goes through a window as before (its logits, the MTP layer's first draft). A chunk leaves the
// same states the windows leave: K / V at their positions, QSA's raw and pooled keys, the GDN states and conv states, PLE's
// history and Engine::hist, so window() goes on from there; with the drafter, the MTP layer's K / V and QSA keys of the pairs
// (token at p + 1, h of p) over the chunk too. Tokens at QSA_LONG and after attend to QSA's selection (k_idx_sel's rules).
//
// A half's partial sums go to the other card over the bus (cudaMemcpyPeerAsync on each card's exchange stream) and are added in
// card order there; meanwhile the compute stream goes on with the other half. Per layer, on each compute stream: [take A] mix A,
// [take B] mix B, [take A] MoE A, [take B] MoE B. Half B's token mixer runs after half A's (the GDN states, the KV cache and PLE's
// history go on from A).
#pragma once
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <type_traits>
#ifdef Q4E_PF_CUBLAS
#ifndef Q4E_TITAN
#error "Q4E_PF_CUBLAS is for the f32 prompt path only (Q4E_TITAN: sm_52, sm_61 Titan Xp, sm_35); build with CUBLAS=1 and one of those ARCH"
#endif
#include <cublas_v2.h>
#include <map>
#endif

#include "q4e_pf.cuh"
#if !Q4E_F32 && !defined(Q4E_TITAN)   // the P100's f16 prompt path
#include "q4e_g3.cuh"
#define Q4E_G3 1
#endif

namespace q4e {
namespace pf {

// ---------------------------------------------------------------- Q4E_READ_POWER (16 Dec 2026)
// Q4E_READ_POWER=W[:MIN]: while a prompt read of MIN or more tokens (default 8192) runs, the cards' power limit is W watts. At 125 W
// a P100 reading runs at ~1,122 MHz (power-bound) against 1,328 at 185 W: the 36k read took 1,724 -> 2,000 tok/s (7 Dec), the same
// bits. Writing is bound by memory and gains little, so the limit goes back 2 s after the last long read ends (several reads in a
// row keep it up). The limit before is read with nvidia-smi when a raised stretch begins (Q4E_READ_POWER_BASE, default 125, if it
// gives nothing); a limit already at W or above is left alone. The command is
// Q4E_READ_POWER_CMD W (default "sudo -n nvidia-smi -pl": password-less sudo, every NVIDIA card of the machine), run on a worker
// thread, so a read never waits for it. Off without Q4E_READ_POWER.
struct ReadPower {
    int w = 0, min_tok = 8192, base_def = 125;
    std::string cmd = "sudo -n nvidia-smi -pl";
    std::mutex mu;
    std::condition_variable cv;
    int active = 0, applied = 0, base = 0;
    std::chrono::steady_clock::time_point last_end{};
    bool stop = false;
    std::thread th;
    static ReadPower& get() {
        static ReadPower p;
        return p;
    }
    ReadPower() {
        const char* e = std::getenv("Q4E_READ_POWER");
        if (!e || !*e) return;
        w = std::atoi(e);
        if (const char* c = std::strchr(e, ':')) min_tok = std::max(1, std::atoi(c + 1));
        if (const char* b = std::getenv("Q4E_READ_POWER_BASE")) base_def = std::atoi(b);
        if (const char* c = std::getenv("Q4E_READ_POWER_CMD")) cmd = c;
        if (w <= 0) return;
        std::fprintf(stderr, "q4e: Q4E_READ_POWER: %d W while reading %d+ tokens (%s)\n", w, min_tok, cmd.c_str());
        th = std::thread([this] { loop(); });
    }
    ~ReadPower() {
        if (!th.joinable()) return;
        {
            std::lock_guard<std::mutex> g(mu);
            stop = true, active = 0;
        }
        cv.notify_all();
        th.join();
    }
    // the limit before a raised stretch is kept in a file while the stretch lasts: an engine killed mid-read leaves it for the next
    // start, which sets that limit again
    static std::string mark_path() { return "/dev/shm/q4e-read-power-" + std::to_string(getuid()); }
    void at_start() {
        if (w <= 0) return;
        FILE* f = std::fopen(mark_path().c_str(), "r");
        if (!f) return;
        int b = 0;
        if (std::fscanf(f, "%d", &b) != 1) b = 0;
        std::fclose(f);
        std::remove(mark_path().c_str());
        if (b > 0) {
            std::fprintf(stderr, "q4e: Q4E_READ_POWER: an engine stopped while reading left the limit raised; ");
            apply(b);
        }
    }
    static int limit_now() {
        FILE* f = popen("nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits 2>/dev/null", "r");
        if (!f) return 0;
        char buf[64] = {};
        const bool ok = std::fgets(buf, sizeof buf, f) != nullptr;
        pclose(f);
        return ok ? (int) std::lround(std::atof(buf)) : 0;
    }
    // keep > 0: raising, the limit to go back to written to the mark file first; 0: going back, the mark removed after
    void apply(int watts, int keep = 0) {
        if (keep > 0)
            if (FILE* f = std::fopen(mark_path().c_str(), "w")) std::fprintf(f, "%d\n", keep), std::fclose(f);
        const std::string c = cmd + " " + std::to_string(watts) + " > /dev/null 2>&1";
        const int rc = std::system(c.c_str());
        if (keep <= 0) std::remove(mark_path().c_str());
        std::fprintf(stderr, "q4e: power limit %d W%s\n", watts, rc == 0 ? "" : " (the command failed)");
    }
    void loop() {
        std::unique_lock<std::mutex> g(mu);
        while (true) {
            const bool want = active > 0 || std::chrono::steady_clock::now() - last_end < std::chrono::seconds(2);
            if (stop && applied == 1 && base) {   // the engine ends: back to the limit before
                const int b = base;
                applied = 0;
                g.unlock();
                apply(b);
                g.lock();
            }
            if (stop) return;
            if (want && !applied) {
                g.unlock();
                int now = limit_now();
                g.lock();
                if (now <= 0) now = base_def;   // nvidia-smi gave nothing: the default limit to go back to
                base = now;
                applied = now < w ? 1 : -1;   // -1: the limit is at W or higher already, left alone
                if (applied == 1) {
                    const int b = base;
                    g.unlock();
                    apply(w, b);
                    g.lock();
                }
            } else if (!want && applied) {
                const int b = applied == 1 ? base : 0;
                applied = 0;
                if (b) {
                    g.unlock();
                    apply(b);
                    g.lock();
                    continue;   // a read that began while the command ran has notified nobody: look again before the wait (23 Dec)
                }
            }
            if (active > 0 || !applied) cv.wait(g);
            else cv.wait_for(g, std::chrono::milliseconds(500));
        }
    }
    struct Hold {   // a read's stretch: raised while any hold of a long read is alive
        bool on = false;
        explicit Hold(int n) {
            ReadPower& p = get();
            if (p.w <= 0 || n < p.min_tok) return;
            on = true;
            {
                std::lock_guard<std::mutex> g(p.mu);
                ++p.active;
            }
            p.cv.notify_all();
        }
        ~Hold() {
            if (!on) return;
            ReadPower& p = get();
            {
                std::lock_guard<std::mutex> g(p.mu);
                --p.active;
                p.last_end = std::chrono::steady_clock::now();
            }
            p.cv.notify_all();
        }
    };
};

inline int g_cfg = 2, g_fold = 0, g_mbt = 32, g_qg = 8;   // dense tiles, f16 fold, expert tile slots, QSA attention blocks a token
inline int g_qk = 2;   // k_pf_qsa's blocks a token (Q4E_PF_QK)
// two tiers (6 Dec): the chunk queued now is read while the cache is the identity (KvTier::idn): its attention reads the card's rows as
// in one tier (no staging from host memory); the claims and attn_prep keep the tiers (rows written through to host memory)
inline bool g_kid = false;
inline float g_hscale = 1.f;
inline int cdiv(int a, int b) { return (a + b - 1) / b; }

template <class T>
T* dmal(size_t n, const char* who = __builtin_FUNCTION()) {
    T* p;
    dev_malloc((void**) &p, (n ? n : 1) * sizeof(T), who);
    CK(cudaMemset(p, 0, (n ? n : 1) * sizeof(T)));
    return p;
}

#if Q4E_F32
// Q4E_PF_DP4A=1: the sm_61 prompt-path products with int8 activations (q8 per 32 values) and native DP4A instead of f32
// activations and FMAs (lossy; default off).  =2: only the expert products (MoeGU/MoeDown), Dense8/HcUp stay f32.  Only the
// 32-token-tile shapes (all the P5000 production shapes except the 64-slot expert tile) have a DP4A kernel; others stay f32.
inline int pf_dp4a_mode() {
    static const int v = [] { const char* e = std::getenv("Q4E_PF_DP4A"); return e ? std::atoi(e) : 0; }();
    return v;
}
#endif
template <class P, int NT, int RG, int RL, int TL>
void run_gemm(const P& p, dim3 g, cudaStream_t st) {
#if Q4E_F32
    constexpr int BT = (NT / RG) * TL;
    if constexpr (BT == 32) {
        const int dm = pf_dp4a_mode();
        constexpr bool dense_prod = std::is_same<P, Dense8>::value || std::is_same<P, HcUp>::value;
        if (dm && (dm != 2 || !dense_prod)) {
            k_gemm32_dp4a<P, NT, RG, RL, TL><<<g, NT, 0, st>>>(p);
            return;
        }
    }
    k_gemm32<P, NT, RG, RL, TL><<<g, NT, 0, st>>>(p);   // f32 (GP104's FP16 is 1/64 of its f32)
#else
#ifdef Q4E_TITAN
    if constexpr ((RG * RL + (NT / RG) * TL) * 256 <= 49152) {   // the f32 product (Q4E_PF32=0: the f16 one)
        if (titan_pf32()) {
            k_gemm32<P, NT, RG, RL, TL><<<g, NT, 0, st>>>(p);
            return;
        }
    }
#endif
    if (g_fold == 1) k_gemm<P, NT, RG, RL, TL, 1><<<g, NT, 0, st>>>(p);
    else if (g_fold == 2) k_gemm<P, NT, RG, RL, TL, 2><<<g, NT, 0, st>>>(p);
    else k_gemm<P, NT, RG, RL, TL, 0><<<g, NT, 0, st>>>(p);
#endif
}
#ifdef Q4E_G3
// ---------------------------------------------------------------- Q4E_PF_G3 (23 Dec 2026): the products through k_gemm3 (q4e_g3.cuh)
// Bits: 1 the Q8_0 matrices, 2 the mixers' up, 4 the experts (tiles of 128 x 32 as before: 256 x 64 with a rest of 128 x 32 was +3-11 %
// in bench/mb_g3.cu and nothing in the engine); 0: k_gemm. Tiles of 128 x 128 (P100 at 125 W: 6176 x 2048 +24 %,
// 2048 x 2048 +12 %) where they are three or more for each of the 56 SMs, else 64 x 64 (+4-7 %; 64 big tiles leave SMs idle).
// Only matrices the short decoders fit (g3_fit). The f16 sums go to f32 every 64 columns (every 128: 1 % faster, farther from the sums). A sum's bits do not depend on the tile
inline int g_g3 = 7;
template <class P, class F, int NT, int RG, int RL, int TL>
void run_g3(const P& p, dim3 g, cudaStream_t st) {
    k_gemm3<P, F, NT, RG, RL, TL, 1><<<g, NT, 0, st>>>(p);
}
// T tokens as tiles of 128 and a rest of up to 64 in one of 64: f(first token, tokens, 128 or 64)
template <class Fn>
void g3_split(int T, Fn&& f) {
    const int r = T % 128, big = r > 0 && r <= 64 ? T - r : T;
    if (big > 0) f(0, big, 128);
    if (big < T) f(big, T - big, 64);
}
template <class F>
void dense8_g3f(const Dense8& p, int splits, cudaStream_t st) {
    if ((p.M / 128) * (p.T / 128) * splits < 3 * 56) {
        run_g3<Dense8, F, 128, 8, 8, 4>(p, dim3(cdiv(p.M, 64), cdiv(p.T, 64), splits), st);
        return;
    }
    g3_split(p.M, [&](int r0, int m, int bm) {
        g3_split(p.T, [&](int t0, int t, int bt) {
            Dense8 q = p;
            q.q += (size_t) r0 * p.ldw, q.d += (size_t) r0 * (p.ldw / 32), q.M = m;
            q.X += (size_t) t0 * p.ldx, q.T = t;
            q.Y += (size_t) t0 * p.ldy + r0;
            if (q.gs) q.gs += (size_t) t0 * p.gstride;
            if (bm == 128 && bt == 128) run_g3<Dense8, F, 256, 16, 8, 8>(q, dim3(cdiv(m, 128), cdiv(t, 128), splits), st);
            else run_g3<Dense8, F, 128, 8, 8, 4>(q, dim3(cdiv(m, 64), cdiv(t, 64), splits), st);
        });
    });
}
// true: launched
inline bool dense8_g3(const Mat& m, const Dense8& p, int splits, cudaStream_t st) {
    if (!(g_g3 & 1) || !g3_fit(m.q8) || ((uintptr_t) p.d & 3) || ((uintptr_t) p.q & 15) || ((uintptr_t) p.X & 15)) return false;
    if (p.K == 2048 && p.ldw == 2048 && p.ldx == 2048) dense8_g3f<G3Dense<2048, 2048, 2048>>(p, splits, st);
    else if (p.K == 2048 && p.ldw == 8192 && p.ldx == 8192) dense8_g3f<G3Dense<2048, 8192, 8192>>(p, splits, st);
    else if (p.K == 256 && p.ldw == 256 && p.ldx == 256) dense8_g3f<G3Dense<256, 256, 256>>(p, splits, st);
    else return false;
    return true;
}
inline bool hcup_g3(const Mat& m, const HcUp& p, cudaStream_t st) {
    if (!(g_g3 & 2) || !g3_fit(m.q8)) return false;
    run_g3<HcUp, G3Dense<256, 256, 256>, 128, 8, 8, 4>(p, dim3(D / 64, cdiv(p.T, 64)), st);
    return true;
}
template <int TY> constexpr bool g3_ty() { return TY == T_Q4_K || TY == T_Q5_K || TY == T_Q6_K || TY == T_Q6_KX; }
#endif
#ifdef Q4E_PF_CUBLAS
// ---------------------------------------------------------------- Q4E_PF_CUBLAS (22 Dec 2026, plutext, #64): the f32 read's dense products as cuBLAS
// Built only with CUBLAS=1 (build.sh: -DQ4E_PF_CUBLAS, links cuBLAS) and only for the Q4E_TITAN f32 prompt path; then on with
// Q4E_PF_CUBLAS=1 at run time. dense8() products in one split from column 0 with 64 or more tokens go through cublasSgemm instead of k_gemm32:
// the Q8_0 rows made f32 in a scratch buffer (the last matrix kept, ~190 MiB a card in all), x made f32, Y = scale W X (+ Y), then
// the token gate. Experts, the mixers, attention and shorter products stay on k_gemm32. On two Tesla M40 (sm_52), where k_gemm32
// runs at ~45 % of the f32 peak against SGEMM's ~77 %, a 126k read took 167.5 -> 148.7 s. NOT the same bits: the sums are added in
// another order (rms 2-5e-7 a product); greedy text parts after 22-31 tokens, the first token's KL 0.003-0.01 with the same top token.
// Untested: a checkpoint re-read with an odd tail length against a straight read (cuBLAS may pick another kernel per shape).
inline int cublas_mode() {   // 1: on; 2: both ways at each call, the differences on stderr (the first 60 calls), k_gemm32's result kept
    static const int v = [] {
        const char* e = std::getenv("Q4E_PF_CUBLAS");
        const int x = e ? std::atoi(e) : 0;
        if (x) std::fprintf(stderr, "q4e-pf: Q4E_PF_CUBLAS=%d: the read's one-split dense products through cuBLAS SGEMM (not the same bits as k_gemm32)\n", x);
        return x;
    }();
    return v;
}
inline bool cublas_on() { return cublas_mode() == 1; }
// 8 f16 -> 8 f32 a thread
__global__ void k_cb_h2f(const __half* __restrict__ x, float* __restrict__ y, size_t n8) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n8) return;
    const uint4 v = __ldg((const uint4*) x + i);
    const float2 a = __half22float2(u2h(v.x)), b = __half22float2(u2h(v.y)), c = __half22float2(u2h(v.z)), d = __half22float2(u2h(v.w));
    ((float4*) y)[2 * i] = make_float4(a.x, a.y, b.x, b.y);
    ((float4*) y)[2 * i + 1] = make_float4(c.x, c.y, d.x, d.y);
}
// a Q8_0 block of 32 (Mat.q8 / Mat.q8d) -> 32 f32 a thread
__global__ void k_cb_q8f(const int8_t* __restrict__ q, const __half* __restrict__ d, float* __restrict__ w, size_t nb) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= nb) return;
    const float s = __half2float(d[i]);
    const uint4 a = __ldg((const uint4*) q + 2 * i), b = __ldg((const uint4*) q + 2 * i + 1);
    const uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int k = 0; k < 8; ++k)
        ((float4*) w)[8 * i + k] = make_float4(s * (float) (int8_t) (v[k] & 0xFF), s * (float) (int8_t) ((v[k] >> 8) & 0xFF),
                                               s * (float) (int8_t) ((v[k] >> 16) & 0xFF), s * (float) (int8_t) (v[k] >> 24));
}
// Y[t][r] *= sigmoid(gs[t gstride]), r < M: blocks (ceil(M / 256), T)
__global__ void k_cb_gate(float* __restrict__ Y, int ldy, int M, const float* __restrict__ gs, int gstride) {
    const int t = blockIdx.y, r = blockIdx.x * 256 + threadIdx.x;
    if (r < M) Y[(size_t) t * ldy + r] *= sigm(gs[(size_t) t * gstride]);
}
struct CbCard {
    cublasHandle_t h = nullptr;
    float *W = nullptr, *X = nullptr;
    size_t wn = 0, xn = 0;
    const int8_t* last = nullptr;   // the matrix in W
    int lastM = 0;
};
inline CbCard& cb_card(cudaStream_t st) {   // one a stream; std::map keeps the references
    static std::map<cudaStream_t, CbCard> m;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    return m[st];
}
// false: not taken (the caller goes on with k_gemm32)
inline bool dense8_cublas(const Mat& m, int M, int K, const __half* X, int ldx, int T, float* Y, int ldy, float scale, int acc, const float* gs,
                          int gstride, cudaStream_t st) {
    if (m.ncols != K || ldx != K || (K & 31) || ldy < M || T < 64) return false;
    CbCard& c = cb_card(st);
    if (!c.h) {
        if (cublasCreate(&c.h) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("q4e-pf: cublasCreate");
        cublasSetStream(c.h, st);
    }
    const size_t wn = (size_t) M * K, xn = (size_t) T * K;
    if (wn > c.wn) {
        if (c.W) { CK(cudaStreamSynchronize(st)); CK(cudaFree(c.W)); }
        const size_t n = std::max(wn, (size_t) 6176 * 2048);
        CK(cudaMalloc(&c.W, n * 4));
        c.wn = n, c.last = nullptr;
    }
    if (xn > c.xn) {
        if (c.X) { CK(cudaStreamSynchronize(st)); CK(cudaFree(c.X)); }
        CK(cudaMalloc(&c.X, xn * 4));
        c.xn = xn;
    }
    if (c.last != m.q8 || c.lastM < M) {
        k_cb_q8f<<<(unsigned) cdiv((int) (wn / 32), 256), 256, 0, st>>>(m.q8, m.q8d, c.W, wn / 32);
        c.last = m.q8, c.lastM = M;
    }
    k_cb_h2f<<<(unsigned) cdiv((int) (xn / 8), 256), 256, 0, st>>>(X, c.X, xn / 8);
    const float alpha = scale, beta = acc ? 1.f : 0.f;
    // W is [M][K] by rows = K x M by columns: op(A) = A^T; X [T][K] = K x T; Y [T][ldy] = ldy x T
    if (cublasSgemm(c.h, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &alpha, c.W, K, c.X, K, &beta, Y, ldy) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("q4e-pf: cublasSgemm");
    if (gs) {
        if (acc) throw std::runtime_error("q4e-pf: cuBLAS path with a gate and acc");
        k_cb_gate<<<dim3(cdiv(M, 256), T), 256, 0, st>>>(Y, ldy, M, gs, gstride);
    }
    return true;
}
#endif
// Y (+)= g scale W . X for Q8_0 rows 0..M-1 of m (rows ldw = m.ncols long), splits of K columns
inline void dense8(const Mat& m, int M, int K, int splits, const __half* X, int ldx, int T, float* Y, int ldy, size_t ysplit, float scale, int acc,
                   const float* gs, int gstride, cudaStream_t st, int cfg = -1, int col0 = 0) {   // col0: K columns from there on
    if (!m.q8) throw std::runtime_error("q4e-pf: a dense product needs Q8_0");
#ifdef Q4E_PF_CUBLAS
    if (splits == 1 && col0 == 0 && cublas_on() && dense8_cublas(m, M, K, X, ldx, T, Y, ldy, scale, acc, gs, gstride, st)) return;
    static int g_cb_checks = 0;
    std::vector<float> y0, y1;
    const size_t yn = (size_t) (T - 1) * ldy + M;
    const bool chk = splits == 1 && col0 == 0 && cublas_mode() == 2 && g_cb_checks < 60;
    if (chk) {
        y0.resize(yn), y1.resize(yn);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(y0.data(), Y, yn * 4, cudaMemcpyDeviceToHost));
        if (!dense8_cublas(m, M, K, X, ldx, T, Y, ldy, scale, acc, gs, gstride, st)) y1.clear();
        else {
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(y1.data(), Y, yn * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(Y, y0.data(), yn * 4, cudaMemcpyHostToDevice));
        }
    }
    struct Chk {
        std::function<void()> f;
        ~Chk() { if (f) f(); }
    } chk_;
    if (chk && !y1.empty()) chk_.f = [&] {
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(y0.data(), Y, yn * 4, cudaMemcpyDeviceToHost));
        double mx = 0, md = 0, sd = 0, sa = 0;
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < M; ++r) {
                const double a = y0[(size_t) t * ldy + r], b = y1[(size_t) t * ldy + r], d = std::fabs(a - b);
                mx = std::max(mx, std::fabs(a)), md = std::max(md, d), sd += d * d, sa += a * a;
            }
        std::fprintf(stderr, "q4e-pf cublas check %d: M %d K %d T %d acc %d gate %d: max |y| %.4g, max |diff| %.4g, rms diff / rms y %.3g\n", g_cb_checks++, M, K, T,
                     acc, gs ? 1 : 0, mx, md, std::sqrt(sd / std::max(sa, 1e-30)));
    };
#endif
    const Dense8 p{m.q8 + col0, m.q8d + col0 / 32, M, K, m.ncols, X, ldx, T, Y, ldy, ysplit, scale, acc, gs, gstride};
    cfg = cfg < 0 ? g_cfg : cfg;
#ifdef Q4E_G3
    if (dense8_g3(m, p, splits, st)) return;
#endif
#if Q4E_F32
    (void) cfg;   // the f32 build's one dense tile: 256 threads, 128 rows x 32 tokens
    run_gemm<Dense8, 256, 32, 4, 4>(p, dim3(cdiv(M, 128), cdiv(T, 32), splits), st);
#else
    if (cfg == 1) run_gemm<Dense8, 128, 16, 8, 8>(p, dim3(cdiv(M, 128), cdiv(T, 64), splits), st);
    else if (cfg == 2) run_gemm<Dense8, 128, 8, 8, 4>(p, dim3(cdiv(M, 64), cdiv(T, 64), splits), st);
    else run_gemm<Dense8, 256, 16, 8, 4>(p, dim3(cdiv(M, 128), cdiv(T, 64), splits), st);
#endif
}
template <class F>
void kq_dispatch(int type, F&& f) {
    switch (type) {
        case T_Q4_K: f(std::integral_constant<int, T_Q4_K>{}); break;
        case T_Q5_K: f(std::integral_constant<int, T_Q5_K>{}); break;
        case T_Q6_K: f(std::integral_constant<int, T_Q6_K>{}); break;
        case T_Q6_KX: f(std::integral_constant<int, T_Q6_KX>{}); break;   // the experts' Q6_K without the pad
        case T_IQ3_S: f(std::integral_constant<int, T_IQ3_S>{}); break;   // UD-Q3_K_XL's gate/up experts
        case T_IQ4_XS: f(std::integral_constant<int, T_IQ4_XS>{}); break;
        default: throw std::runtime_error("q4e-pf: experts of type " + std::to_string(type));
    }
}

// the read's QSA attention: K straight into registers (k_pf_qsa) unless Q4E_PF_KQ=0 (k_w_attn3)
inline bool kq_on() {
    static const bool v = [] { const char* e = std::getenv("Q4E_PF_KQ"); return !(e && std::string(e) == "0"); }();
    return v;
}
// buffers carved from one allocation (base nullptr: only the size is counted), each on 256 bytes
struct Carve {
    char* base = nullptr;
    size_t used = 0;
    template <class U>
    U* get(size_t n) {
        U* p = (U*) (base + used);
        used += (n * sizeof(U) + 255) / 256 * 256;
        return p;
    }
};
// ---------------------------------------------------------------- a card's buffers for a half chunk
// two tiers: the K/V of QSA_SEG positions staged from host memory for the read's attention, two buffers and a copy stream a card
struct Stage {
    __half *K[2] = {}, *V[2] = {};
    cudaStream_t cs{};
    cudaEvent_t freed{}, ready[2] = {};
    int *map[2] = {}, *list[2] = {}, *cnt = nullptr;   // Q4E_PF_GATHER: [buffer] the gathered blocks' places and list, their counts
    unsigned* need = nullptr;                          // the blocks the halves' lists hold, as bits
};
// Q4E_PF_GATHER=1: the joint pass stages only the blocks the lists hold (k_seg_gather from host memory) instead of whole segments
inline bool gather_on() {
    static const bool v = [] { const char* e = std::getenv("Q4E_PF_GATHER"); return e && std::string(e) == "1"; }();
    return v;
}
constexpr int SELQ = 256;   // k_sel_*'s tokens a part in the read
struct Bufs {
    Stage* stg = nullptr;   // its card's (two tiers)
    SelBuf selb;            // QSA's selection over many blocks a token (contexts of 512k and more)
    int TM = 0, scs = 0, qb = 0;   // qb: QSA's tokens a part (their block scores, qb x scs floats, ~72 MB at most: 768k context)
    cudaStream_t st{};
    int* di = nullptr;   // T, pos0, the QSA tokens' count and first position, pos0 + 1 (the window kernels' pT / ppos)
    int *dT = nullptr, *dpos = nullptr, *dTq = nullptr, *dposq = nullptr, *dposm = nullptr;
    int* hi = nullptr;   // their page-locked staging: two sets of 8 (Reader's chunks alternate)
    float *emb, *pemb, *res, *sqp, *rs, *lip, *li, *mixed, *part, *recv, *full;
    __half *xn, *lo, *mixed_h;
    float *qkvz, *cy, *go_raw;
    float2* gb;
    __half* go;
    float* qkv;
    __half* att;
    float *ik, *iqr, *iq, *isc, *apart;   // QSA: the indexer's keys, its q (raw, roped), a part's scores [t][scs], the attention's parts
    int *pl, *pln;
    float *rlog, *wsel, *ye, *shgu, *ysh;
    int *sel, *cnt, *off, *list, *ntiles;
    int4* tiles;
    __half *h, *shh;
    static constexpr int PS = 128;   // PLE's sub-chunks
    float *pk, *pkn, *pqn, *pv, *pg, *pgn;
    float *memb = nullptr, *mres = nullptr, *msqp = nullptr;   // the MTP layer's pairs: the next tokens' embeddings, its residual
    __half* mx = nullptr;
    float *mrs = nullptr, *mlip = nullptr, *mqkv = nullptr, *mik = nullptr;   // the MTP phase's own rs, lip, qkv, ik, xn, lo
    __half *mxn = nullptr, *mlo = nullptr;
    void alloc(int tm, cudaStream_t s, bool mtp) { alloc_card(this, 1, tm, s, mtp); }
    // a card's nh halves of up to tm tokens, all on its main stream s
    static void alloc_card(Bufs* b, int nh, int tm, cudaStream_t s, bool mtp) {
        for (int h = 0; h < nh; ++h) {
            Bufs& x = b[h];
            x.TM = tm;
            x.st = s;
            x.scs = MAXPOS / 4;
            x.di = dmal<int>(8);
            x.dT = x.di, x.dpos = x.di + 1, x.dTq = x.di + 2, x.dposq = x.di + 3, x.dposm = x.di + 4;
            CK(cudaHostAlloc(&x.hi, 16 * 4, cudaHostAllocPortable));
            x.cnt = dmal<int>(NEXP), x.off = dmal<int>(NEXP), x.ntiles = dmal<int>(1);
        }
        Carve n;
        lay(n, b, nh, tm, mtp);
        Carve c{dmal<char>(n.used + (2u << 20))};   // k_gemm3 reads token rows up to a whole tile (their sums are not written)
        lay(c, b, nh, tm, mtp);
    }
    // the bytes of a card's two halves of tm tokens (all but a few small ones: make_reader's choice of the chunk)
    static size_t card_bytes(int tm, bool mtp) {
        Bufs b[2];
        Carve n;
        b[0].scs = b[1].scs = MAXPOS / 4;
        lay(n, b, 2, tm, mtp);
        return n.used;
    }
    // The halves' buffers carved from cv (one allocation: Carve with a base; or only counted). 21 Dec: one pool of scratch a card
    // instead of one a half (0.26 -> 0.14 MB a token of a chunk, and the selection's ~75 MB once): 4096-token chunks take less than
    // 2048-token ones took. Every kernel that touches the pool runs on the card's main stream, or on a side stream the main one
    // waits for before the phase ends (the GDN recurrence, the selection lists' copy), and a layer goes: the mixers | GDN or
    // attention of BOTH halves | the mixers | MoE, half after half. So in the pool:
    //   g(h), a(h)  GDN's and the attention's scratch: the halves side by side (both live at once: the side streams, the joint pass)
    //   s           the selection's scores and lists' making: once, after the a(h) (a half's selection starts and ends in attn_pre)
    //   x           a mixer's xn, rs, lip, lo and PLE's scratch: past g(0) / a(0), which are live while half 1's mixer runs
    //   m           the MoE's: once, over everything (a half's MoE ends before the other's begins)
    //   t           the MTP layer's (after the last layer), with its own mixer scratch, qkv and keys; emb (the chunk's start)
    // recv = full: the exchange adds the other card's sums into them in place (the same additions). The same bits as apart
    static void lay(Carve& cv, Bufs* b, int nh, int tm, bool mtp) {
        const size_t T = tm;
        const int scs = b[0].scs;
        const int qb = (int) std::min<size_t>(T, std::max<size_t>(64, ((size_t) 72 << 20) / ((size_t) scs * 4) / 64 * 64));
        for (int h = 0; h < nh; ++h) {   // what lives across a layer's phases
            Bufs& x = b[h];
            x.qb = qb;
            x.pemb = cv.get<float>(T * N); x.res = cv.get<float>(T * D); x.sqp = cv.get<float>(T * 32); x.li = cv.get<float>(T * (LR + HC));
            x.mixed = cv.get<float>(T * N); x.part = cv.get<float>(T * N); x.full = cv.get<float>(T * N); x.mixed_h = cv.get<__half>(T * N);
            x.recv = x.full;
        }
        auto phase_g = [&](Carve& c, Bufs& x) {
            x.qkvz = c.get<float>(T * 6176); x.cy = c.get<float>(T * 4096); x.go_raw = c.get<float>(T * 2048); x.gb = c.get<float2>(T * 16);
            x.go = c.get<__half>(T * 2048);
        };
        auto phase_a = [&](Carve& c, Bufs& x) {
            x.qkv = c.get<float>(T * 4608); x.att = c.get<__half>(T * 2048);
            x.ik = c.get<float>(T * IDX_D); x.iqr = c.get<float>(T * IDX_H * IDX_D); x.iq = c.get<float>(T * IDX_H * IDX_D);
            x.apart = c.get<float>(T * (kq_on() ? std::min(g_qg, g_qk) : g_qg) * 8 * 258);   // the blocks a token the attention uses
            x.pl = c.get<int>(T * QSA_PL); x.pln = c.get<int>(T);
        };
        auto phase_s = [&](Carve& c, Bufs& x) {
            x.isc = c.get<float>((size_t) qb * scs);
            x.selb = SelBuf{};
            if (scs >= 131072) {   // 512k and more (at 128k one block a token over 512-token parts was faster): SELQ tokens a part
                x.selb.h = c.get<int>((size_t) SELQ * SEL_BINS); x.selb.cnt = c.get<int>((size_t) SELQ * 4); x.selb.gt = c.get<int>((size_t) SELQ * QSA_TOP);
                x.selb.cand = c.get<int2>((size_t) SELQ * SEL_CAP);
                x.selb.gm = c.get<float>((size_t) SELQ * (scs / SEL_G + 4));
            }
        };
        auto phase_m = [&](Carve& c, Bufs& x) {
            x.rlog = c.get<float>(T * (NEXP + 1)); x.wsel = c.get<float>(T * 8); x.ye = c.get<float>(T * 8 * N); x.shgu = c.get<float>(T * 2 * FFH);
#ifdef Q4E_TITAN
            x.ysh = c.get<float>(T * N); x.sel = c.get<int>(T * 8); x.list = c.get<int>(T * 8); x.tiles = c.get<int4>(T + NEXP);   /* tiles down to 8 slots */
#else
            x.ysh = c.get<float>(T * N); x.sel = c.get<int>(T * 8); x.list = c.get<int>(T * 8); x.tiles = c.get<int4>(T * 8 / 16 + NEXP);
#endif
            x.h = c.get<__half>(T * 8 * FFH); x.shh = c.get<__half>(T * FFH);
        };
        auto phase_x = [&](Carve& c, Bufs& x) {
            x.xn = c.get<__half>(T * D); x.rs = c.get<float>(T * HC); x.lip = c.get<float>(4 * T * LR); x.lo = c.get<__half>(T * LR);
        };
        auto phase_p = [&](Carve& c, Bufs& x) {   // (PLE ends before its half's mixer starts)
            x.pk = c.get<float>((size_t) PS * D); x.pkn = c.get<float>((size_t) PS * D); x.pqn = c.get<float>((size_t) PS * D);
            x.pv = c.get<float>((size_t) PS * N); x.pg = c.get<float>((size_t) PS * D); x.pgn = c.get<float>((size_t) PS * D);
        };
        auto phase_t = [&](Carve& c, Bufs& x) {
            if (!mtp) return;
            x.memb = c.get<float>(T * N); x.mres = c.get<float>(T * D); x.msqp = c.get<float>(T * 32); x.mx = c.get<__half>(T * HC * 2 * N);
            x.mxn = c.get<__half>(T * D); x.mrs = c.get<float>(T * HC); x.mlip = c.get<float>(4 * T * LR); x.mlo = c.get<__half>(T * LR);
            x.mqkv = c.get<float>(T * 4608); x.mik = c.get<float>(T * IDX_D);
        };
        Bufs d = b[0];   // the sizes first (no base), then the carving
        Carve g, a, sc, m, x, pl, t;
        phase_g(g, d), phase_a(a, d), phase_s(sc, d), phase_m(m, d), phase_x(x, d), phase_p(pl, d), phase_t(t, d);
        const size_t ga = std::max(g.used, a.used);
        const size_t pool = std::max({nh * g.used, nh * a.used + sc.used, m.used, ga + std::max(x.used, pl.used), t.used, T * N * 4});
        char* p = cv.get<char>(pool);
        for (int h = 0; h < nh; ++h) {
            Carve cg{p + h * g.used}, ca{p + h * a.used}, cs{p + nh * a.used}, cm{p}, cx{p + ga}, cp{p + ga}, ct{p};
            phase_g(cg, b[h]), phase_a(ca, b[h]), phase_s(cs, b[h]), phase_m(cm, b[h]), phase_x(cx, b[h]), phase_p(cp, b[h]), phase_t(ct, b[h]);
            b[h].emb = (float*) p;
        }
    }
    // the tokens at QSA_LONG and after attend to QSA's selection: the first of them in the half
    static int dense_tokens(int T, int pos0) { return std::max(0, std::min(T, QSA_LONG - pos0)); }
    // the half's size and positions on the card (the window kernels read them there), from staging set s (free: Reader::chunk)
    void set_chunk(int T, int pos0, int s) {
        const int td = dense_tokens(T, pos0);
        int* v = hi + 8 * s;
        v[0] = T, v[1] = pos0, v[2] = T - td, v[3] = pos0 + td, v[4] = pos0 + 1;
        CK(cudaMemcpyAsync(di, v, 5 * 4, cudaMemcpyHostToDevice, st));
    }
};

// Q4E_PF_TIMING=1: the attention's own pieces among card 0's (Reader::mark, set while a Reader times)
inline std::function<void(const char*)> g_mark;
inline cudaStream_t g_mark_st = nullptr;
inline void amark(const Bufs& b, const char* name) {
    if (g_mark && b.st == g_mark_st) g_mark(name);
}
// k_pf_sgemm over F32 or BF16 rows (I1, 7 Dec: the indexer's and PLE's BF16 weights are no longer kept as F32 too)
inline void sgemm(const Mat& m, int M, int K, const float* X, int ldx, int T, float* Y, int ldy, cudaStream_t st) {
    const dim3 g(cdiv(M, 64), cdiv(T, 64));
    if (m.type == T_BF16) k_pf_sgemm<uint16_t><<<g, 256, 0, st>>>((const uint16_t*) m.d, M, K, X, ldx, T, Y, ldy);
    else k_pf_sgemm<<<g, 256, 0, st>>>((const float*) m.d, M, K, X, ldx, T, Y, ldy);
}

// ---------------------------------------------------------------- a layer over a half chunk on one card
struct Chunk {
    // a hyper-connection mixer: res -> xn (f16), li (lo rows f16 + inject f32), mixed (f32 and f16)
    // (xn_done: take made xn and rs already, k_pf_cxn)
    static void hc(Bufs& b, const float* norm, const Mat& di, const Mat& up, int T, bool xn_done = false) {
        if (!xn_done) k_pf_xn<<<dim3(D / 256, T), 256, 0, b.st>>>(b.res, norm, b.sqp, b.xn, b.rs, EPS);
        dense8(di, LR, N, HC, b.xn, D, T, b.lip, LR, (size_t) T * LR, 1.f / HC, 0, nullptr, 0, b.st, 2);
        k_pf_inject<<<cdiv(T, 2), 256, 0, b.st>>>(di.q8, di.q8d, b.res, norm, b.rs, b.li, T);
        k_pf_lo<<<T, LR, 0, b.st>>>(b.lip, (size_t) T * LR, b.li, b.lo);
        const HcUp p{up.q8, up.q8d, b.lo, T, LR, b.res, b.rs, norm, b.mixed, b.mixed_h};
        // P100: tiles of 64 x 64 (5 Dec, 2,048 tokens: 1.259 ms against 1.353 with 128 x 64; the same sums); P5000: 256 threads,
        // 128 x 32 f32
#if Q4E_F32
        run_gemm<HcUp, 256, 32, 4, 4>(p, dim3(D / 128, cdiv(T, 32)), b.st);
#else
#ifdef Q4E_G3
        if (hcup_g3(up, p, b.st)) return;
#endif
        run_gemm<HcUp, 128, 8, 8, 4>(p, dim3(D / 64, cdiv(T, 64)), b.st);
#endif
    }
    static void ple(Bufs& b, const Layer& L, int T) {
        for (int s0 = 0; s0 < T; s0 += Bufs::PS) {
            const int n = std::min(Bufs::PS, T - s0);
            sgemm(L.ple_key_f.d ? L.ple_key_f : L.ple_key, D, N, b.pemb + (size_t) s0 * N, N, n, b.pk, D, b.st);
            sgemm(L.ple_value_f.d ? L.ple_value_f : L.ple_value, N, N, b.pemb + (size_t) s0 * N, N, n, b.pv, N, b.st);
            k_w_rms<<<dim3(HC, n), 256, 0, b.st>>>(b.pk, L.ple_nk, b.pkn, EPS, b.dT);
            k_w_rms<<<dim3(HC, n), 256, 0, b.st>>>(b.res + (size_t) s0 * D, L.ple_nq, b.pqn, EPS, b.dT);
            k_w_ple_gate<<<dim3(HC, n), 256, 0, b.st>>>(b.pkn, b.pqn, b.pv, b.pg, b.dT);
            k_w_rms<<<dim3(HC, n), 256, 0, b.st>>>(b.pg, L.ple_nc, b.pgn, EPS, b.dT);
            k_pf_ple_conv<<<dim3(D / 256, n), 256, 0, b.st>>>(b.pgn, L.ple_conv, L.ple_hist, b.pg, b.res + (size_t) s0 * D);
            k_pf_ple_hist<<<D / 256, 256, 0, b.st>>>(b.pgn, L.ple_hist, n);
        }
        k_w_part<<<dim3(D / 256, T), 256, 0, b.st>>>(b.res, b.sqp, b.dT);
    }
    // a GDN sublayer in three parts: the recurrence's inputs (gdn_a), the recurrence (k_pf_gdn_core4 on st), its output's norm
    // and projection (gdn_c)
    static void gdn_a(Bufs& b, const Layer& L, int T) {
        dense8(L.qkvzba, 6176, N, 1, b.mixed_h, N, T, b.qkvz, 6176, 0, 1.f, 0, nullptr, 0, b.st);
        k_pf_gdn_conv<<<dim3(32, T), 128, 0, b.st>>>(b.qkvz, 6176, L.conv_w, L.conv_st, b.cy, EPS);
        k_pf_gdn_conv_state<<<16, 256, 0, b.st>>>(b.qkvz, 6176, L.conv_st, T);
        k_pf_gdn_gb<<<cdiv(T * 16, 256), 256, 0, b.st>>>(b.qkvz, 6176, L.dt_bias, L.ssm_a, b.gb, T);
    }
    static void gdn_c(Bufs& b, const Layer& L, int T) {
        k_pf_gdn_norm<<<dim3(16, T), 128, 0, b.st>>>(b.go_raw, b.qkvz, 6176, L.ssm_norm, b.go, EPS);
        dense8(L.ssm_out, N, 2048, 1, b.go, 2048, T, b.part, N, 0, 1.f, 0, nullptr, 0, b.st);
    }
    static void gdn(Bufs& b, const Layer& L, int T) {
        gdn_a(b, L, T);
        k_pf_gdn_core4<<<64, 128, 0, b.st>>>(L.S, b.cy, b.gb, b.go_raw, T);
        gdn_c(b, L, T);
    }
    // QSA's keys for every token (k_idx_kp: raw f16 keys, a completed block's pooled key) from mixed (f32), at *ppos
    static void idx_keys(Bufs& b, const Layer& L, int T, const int* ppos) {
        sgemm(L.idx_k, IDX_D, N, b.mixed, N, T, b.ik, IDX_D, b.st);
        k_idx_kp<<<T, IDX_D, 0, b.st>>>(b.ik, L.idx_kn, ppos, ROPE_BASE, EPS, L.Kraw, L.Kpool, b.dT);
    }
    // the tokens before QSA_LONG: causal over the cache and the chunk (k_pf_attn); from QSA_LONG on: the indexer's q, the block
    // scores, the selection (k_idx_sel's rules) and k_w_attn3 over the selected positions
    // select: the indexer's query, the block scores and the selection too (false: the other card makes them, attn_qsa gets them)
    static void attn_pre(Bufs& b, const Layer& L, int T, int pos0, bool select = true) {
        dense8(L.wqkv, 4608, N, 1, b.mixed_h, N, T, b.qkv, 4608, 0, 1.f, 0, nullptr, 0, b.st);
        if (L.kt.bt) k_kv_claim<<<1, 32, 0, b.st>>>(L.Kc, L.Vc, L.kt, b.dpos, b.dT);   // two tiers: the half's blocks get slots
        k_w_attn_prep<<<dim3(9, T), 256, 0, b.st>>>(b.qkv, L.q_norm, L.k_norm, L.Kc, L.Vc, b.dpos, ROPE_BASE, EPS, b.dT, L.kt);
        const bool qsa = L.idx_k.d != nullptr;
        if (qsa) idx_keys(b, L, T, b.dpos);
        const int td = qsa ? Bufs::dense_tokens(T, pos0) : T;
        if (td > 0) k_pf_attn<<<cdiv(td, 4), 256, 0, b.st>>>(b.qkv, L.Kc, L.Vc, pos0, td, 1.f / 16.f, b.att, g_kid ? KvTier{} : L.kt);
        amark(b, "attn: qkv, keys");
        if (td < T && select) {
            const int Tq = T - td, r0 = pos0 + td;
            sgemm(L.idx_q, IDX_H * IDX_D, N, b.mixed + (size_t) td * N, N, Tq, b.iqr, IDX_H * IDX_D, b.st);
            k_idx_prep<<<dim3(IDX_H, Tq), IDX_D, 0, b.st>>>(b.iqr, L.idx_qn, b.dposq, ROPE_BASE, EPS, b.iq, b.dTq);
            // the block scores and the selection in parts: rows as long as the half's last token sees (not MAXPOS / 4), as many tokens
            // a part as the buffer holds (5 Dec: at MAXPOS 768k a 30k read went in parts of 64), at most SELQ where k_sel_* select
            const int nvl = (r0 + Tq) >> 2, ss = std::min(b.scs, (nvl + 63) / 64 * 64);
            int qd = (int) std::min<size_t>(Tq, (size_t) b.qb * b.scs / ss);
            if (b.selb.h && nvl >= SEL_DEEP) qd = std::min(qd, SELQ);
            // whole tiles of 64 tokens for k_pf_idx_score (5 Dec: at 640k a part of 78 tokens left its second tile 78 % idle; each
            // score is the same product whatever the part); Q4E_PF_QD64=0: as it was
            static const bool qd64 = [] { const char* e = std::getenv("Q4E_PF_QD64"); return !(e && std::string(e) == "0"); }();
            if (qd64 && qd > 64 && qd < Tq) qd = qd / 64 * 64;
            // the deep selection from k_sel_bound: the score kernel writes its group maxima (row stride ss / SEL_G)
            const bool deep = b.selb.h && nvl >= SEL_DEEP, bnd = deep && bound_on();
            float* gm = bnd ? b.selb.gm : nullptr;
            const int gms = ss / SEL_G;
            for (int t0 = 0; t0 < Tq; t0 += qd) {
                const int tn = std::min(qd, Tq - t0);
                if (sc8_on())
                    k_pf_idx_score<8><<<dim3(cdiv((r0 + t0 + tn) / 4, 128), cdiv(tn, 64)), 256, 0, b.st>>>(b.iq + (size_t) t0 * IDX_H * IDX_D, L.Kpool,
                                                                                                           r0 + t0, tn, b.isc, ss, gm, gms);
                else
                    k_pf_idx_score<4><<<dim3(cdiv((r0 + t0 + tn) / 4, 64), cdiv(tn, 64)), 256, 0, b.st>>>(b.iq + (size_t) t0 * IDX_H * IDX_D, L.Kpool,
                                                                                                          r0 + t0, tn, b.isc, ss, gm, gms);
                amark(b, "attn: index scores");
                if (deep) {   // over many blocks a token (k_sel_*, the same selection; counts cleared: the pool is shared)
                    if (bnd) k_sel_bound<<<tn, 1024, 0, b.st>>>(b.isc, ss, gm, gms, b.dposq, b.dTq, b.selb, t0);
                    else {
                        CK(cudaMemsetAsync(b.selb.h, 0, (size_t) tn * SEL_BINS * 4, b.st));
                        CK(cudaMemsetAsync(b.selb.cnt, 0, (size_t) tn * 16, b.st));
                        k_sel_hist<<<dim3(SEL_NB, tn), 256, 0, b.st>>>(b.isc, ss, b.dposq, b.dTq, b.selb, t0);
                        k_sel_cand<<<dim3(SEL_NB, tn), 256, 0, b.st>>>(b.isc, ss, b.dposq, b.dTq, b.selb, t0);
                    }
                    k_sel_fin<<<tn, 1024, 0, b.st>>>(b.isc, ss, b.dposq, b.pl + (size_t) t0 * QSA_PL, b.pln + t0, b.dTq, b.selb, t0);
                    idx_sel1(tn, b.st, b.isc, ss, b.dposq, b.pl + (size_t) t0 * QSA_PL, b.pln + t0, b.dTq, t0, SEL_DEEP, nvl);
                } else {   // k_idx_sel, with Q4E_SELR=1 k_idx_selr (the same lists)
                    idx_sel1(tn, b.st, b.isc, ss, b.dposq, b.pl + (size_t) t0 * QSA_PL, b.pln + t0, b.dTq, t0, 0, nvl);
                }
                amark(b, "attn: selection");
            }
        }
    }
    // the QSA tokens of a half: their first row (the tokens before are dense) and count
    static int qsa_first(const Layer& L, int T, int pos0) { return L.idx_k.d ? Bufs::dense_tokens(T, pos0) : T; }
    // two tiers: segment s's K/V (QSA_SEG positions, up to pend) into stage buffer s & 1 after the stream so far (the rows the
    // stream wrote to host memory, the buffer's last reader)
    static void stage_copy(Stage& sg, const Layer& L, int s, int pend, cudaStream_t st) { stage_rows(sg, L, s, s * QSA_SEG, pend, st); }
    // rows [r0, min(r1, the segment's end)) of segment s, at their places in its buffer (the earlier rows of a segment can be staged
    // before the rows a chunk writes)
    static void stage_rows(Stage& sg, const Layer& L, int s, int r0, int r1, cudaStream_t st) {
        r1 = std::min(r1, (s + 1) * QSA_SEG);
        if (r1 <= r0) return;
        const size_t off = (size_t) (r0 - s * QSA_SEG) * 256;
        CK(cudaEventRecord(sg.freed, st));
        CK(cudaStreamWaitEvent(sg.cs, sg.freed, 0));
        CK(cudaMemcpyAsync(sg.K[s & 1] + off, L.kt.Kh + (size_t) r0 * 256, (size_t) (r1 - r0) * 512, cudaMemcpyHostToDevice, sg.cs));
        CK(cudaMemcpyAsync(sg.V[s & 1] + off, L.kt.Vh + (size_t) r0 * 256, (size_t) (r1 - r0) * 512, cudaMemcpyHostToDevice, sg.cs));
        CK(cudaEventRecord(sg.ready[s & 1], sg.cs));
    }
    // QSA's attention of nb halves of one card (one stream) after their attn_pre: with two tiers each segment is staged once for all
    // of them (5 Dec: the two halves of a chunk had each copied every position; each half's launches are the same as alone, so are
    // its sums). pre: segments 0 and 1 hold their rows before this position already (staged before the halves' attn_pre)
    static void attn_qsa(Bufs* const* bs, const int* Ts, const int* p0s, int nb, const Layer& L, int pre = 0) {
        const bool kq = kq_on();
        const int G = kq ? std::min(g_qg, g_qk) : g_qg;
        Bufs& b0 = *bs[0];
        if (kq && L.kt.bt && !g_kid && b0.stg) {   // two tiers: segment s copied while segment s - 1 is read (the same sums as one launch)
            Stage& sg = *b0.stg;
            int pend = 0;
            for (int i = 0; i < nb; ++i)
                if (qsa_first(L, Ts[i], p0s[i]) < Ts[i]) pend = std::max(pend, p0s[i] + Ts[i]);
            if (pend > 0) {
                const int nseg = cdiv(pend, QSA_SEG);
                const bool ga = sg.need != nullptr;   // gather the listed blocks (segments before pre: copied whole already)
                if (ga) {
                    CK(cudaMemsetAsync(sg.need, 0, (size_t) nseg * (QSA_SEG / 128) * 4, b0.st));
                    for (int i = 0; i < nb; ++i) {
                        const int td = qsa_first(L, Ts[i], p0s[i]), Tq = Ts[i] - td;
                        if (Tq > 0) k_pf_cover<<<Tq, 256, 0, b0.st>>>(bs[i]->pl, bs[i]->pln, QSA_PL, sg.need);
                    }
                }
                auto stage = [&](int s) {
                    if (!ga) return stage_copy(sg, L, s, pend, b0.st);
                    CK(cudaEventRecord(sg.freed, b0.st));
                    CK(cudaStreamWaitEvent(sg.cs, sg.freed, 0));
#ifdef Q4E_TITAN
                    k_seg_list<<<1, QSA_SEG / 64, 0, sg.cs>>>(sg.need, s, sg.map[s & 1], sg.list[s & 1], sg.cnt + (s & 1));
#else
                    k_seg_list<<<1, 1024, 0, sg.cs>>>(sg.need, s, sg.map[s & 1], sg.list[s & 1], sg.cnt + (s & 1));
#endif
                    k_seg_gather<<<64, 256, 0, sg.cs>>>(L.kt.Kh, L.kt.Vh, sg.list[s & 1], sg.cnt + (s & 1), sg.K[s & 1], sg.V[s & 1]);
                    CK(cudaEventRecord(sg.ready[s & 1], sg.cs));
                };
                for (int s = 0; s < std::min(2, nseg); ++s) {   // the rows past pre (all of them without it)
                    if (pre > s * QSA_SEG) stage_rows(sg, L, s, std::max(pre, s * QSA_SEG), pend, b0.st);
                    else stage(s);
                }
                for (int s = 0; s < nseg; ++s) {
                    if (s + 1 < nseg && s + 1 >= 2) stage(s + 1);
                    CK(cudaStreamWaitEvent(b0.st, sg.ready[s & 1], 0));
                    const int* smap = ga && !(s < 2 && pre > s * QSA_SEG) ? sg.map[s & 1] : nullptr;
                    for (int i = 0; i < nb; ++i) {
                        Bufs& b = *bs[i];
                        const int td = qsa_first(L, Ts[i], p0s[i]), Tq = Ts[i] - td;
                        if (Tq > 0 && s * QSA_SEG < p0s[i] + Ts[i])
                            pf_qsa(dim3(G, Tq), b.st, b.qkv + (size_t) td * 4608, L.Kc, L.Vc, b.pl, b.pln, QSA_PL, 1.f / 16.f, b.apart,
                                                                    L.kt, s, s + 1, sg.K[s & 1], sg.V[s & 1], smap);
                    }
                }
            }
        } else {
            for (int i = 0; i < nb; ++i) {
                Bufs& b = *bs[i];
                const int td = qsa_first(L, Ts[i], p0s[i]), Tq = Ts[i] - td;
                if (Tq <= 0) continue;
                const float* q = b.qkv + (size_t) td * 4608;
                // K straight into registers, all 8 heads a thread (k_pf_qsa, 5 Dec: 9.8 against 14.1 us a token a layer at ~36k, other
                // sums than the windows'; Q4E_PF_KQ=0: k_w_attn3, G = Q4E_PF_QG blocks a token)
                const KvTier rk = g_kid ? KvTier{} : L.kt;
                if (kq) pf_qsa(dim3(G, Tq), b.st, q, L.Kc, L.Vc, b.pl, b.pln, QSA_PL, 1.f / 16.f, b.apart, rk);
                else w_attn3(dim3(G, Tq), b.st, q, L.Kc, L.Vc, b.dposq, b.pl, b.pln, QSA_PL, 1.f / 16.f, b.apart, b.dTq, rk);
            }
        }
        amark(b0, "attn: qsa (+ copies)");
    }
    static void attn_post(Bufs& b, const Layer& L, int T, int pos0) {
        const int td = qsa_first(L, T, pos0), Tq = T - td;
        if (Tq > 0) {
            const int G = kq_on() ? std::min(g_qg, g_qk) : g_qg;
            k_pf_attn3c<<<dim3(8, Tq), 256, 0, b.st>>>(b.apart, G, b.pln, b.qkv + (size_t) td * 4608, b.att + (size_t) td * 2048);
        }
        dense8(L.wo, N, 2048, 1, b.att, 2048, T, b.part, N, 0, 1.f, 0, nullptr, 0, b.st);
    }
    static void attn(Bufs& b, const Layer& L, int T, int pos0) {
        attn_pre(b, L, T, pos0);
        Bufs* bs[1] = {&b};
        attn_qsa(bs, &T, &pos0, 1, L);
        attn_post(b, L, T, pos0);
    }
    // the router, the grouping, the experts and the shared expert: part = the MoE's partial sum (mixed already there)
    static void route(Bufs& b, const Layer& L, int T) {
        k_pf_sgemm<<<dim3(cdiv(NEXP + 1, 64), cdiv(T, 64)), 256, 0, b.st>>>((const float*) L.router.d, NEXP + 1, N, b.mixed, N, T, b.rlog, NEXP + 1);
        k_route3<<<T, 32, 0, b.st>>>(b.rlog, NEXP + 1, b.sel, b.wsel);
    }
    static void group(Bufs& b, int T) {
        k_pf_moe_count<<<NEXP, 256, 0, b.st>>>(b.sel, 8 * T, b.cnt);
        k_pf_moe_scan<<<1, NEXP, 0, b.st>>>(b.cnt, b.off, b.tiles, b.ntiles, g_mbt);
        k_pf_moe_list<<<NEXP, 256, 0, b.st>>>(b.sel, 8 * T, b.off, b.list);
    }
    // Q4E_PF_TSKIP (6 Dec): in an expert's tile the token groups with no slot leave the products out (the same written values).
    // Off by default on P100/M40 (Q4E_PF_TSKIP=1 turns it on); the P5000 f32 tiles are built for it: on by default for the
    // 256-thread shapes (Q4E_PF_TSKIP=0 turns it off), off for the 128-thread shapes unless =1. Half a chunk's 8 T slots over 256
    // experts make about as many last tiles as full ones (T 1,024: 32 slots an expert), and each cost a whole tile. Whole warps
    // drop out: 8 slots a warp in tiles of 32, 4 in tiles of 16, 16 in tiles of 64
    static int tskip() {
        static const int v = [] { const char* e = std::getenv("Q4E_PF_TSKIP"); return e && std::atoi(e) == 1 ? 1 : 0; }();
        return v;
    }
#if Q4E_F32
    static int tskip32() {
        static const int v = [] { const char* e = std::getenv("Q4E_PF_TSKIP"); return e ? (std::atoi(e) != 0 ? 1 : 0) : -1; }();
        return v;
    }
    // gate|up: up to this chunk length the sparse 32-slot tiles win with the 256-thread shape (128 rows x 32 slots, 16 sums a
    // thread; T 512: 22 % faster, T 768: 7 % faster, T 1,024: 3 % slower, T 2,048: 13 % slower against 128 threads x 32 sums);
    // longer chunks keep 128 threads x 32 sums
    static constexpr int gu256_maxt = 768;
#endif
    // tiles of g_mbt slots: 32 (P5000: 256 threads, 128 weight rows x 32 slots; P100/M40: 128 threads), 16 (128 threads, 256 rows
    // x 16 slots) or 64 (128 threads, 64 rows x 64 slots)
    static void gu(Bufs& b, const Layer& L, int T) {
#if Q4E_F32
        const int ts = tskip32();
        const bool gu256 = g_mbt != 64 && T <= gu256_maxt;
        const MoeTiles mt{b.list, b.tiles, b.ntiles, ts >= 0 ? ts : (gu256 ? 1 : 0)};
#else
        const MoeTiles mt{b.list, b.tiles, b.ntiles, tskip()};
#endif
        const int maxt = 8 * T / g_mbt + NEXP;
        kq_dispatch(L.gu_type, [&](auto ty) {
            constexpr int TY = decltype(ty)::value;
            const MoeGU<TY> p{L.gate_e, L.up_e, L.gu_rb, L.gu_eb, mt, b.mixed_h, N, b.h, g_hscale};
#if Q4E_F32
            if (g_mbt == 64) run_gemm<MoeGU<TY>, 128, 8, 8, 4>(p, dim3(maxt, 2 * FFH / 64), b.st);   // 64 rows x 64 slots
            else if (gu256) run_gemm<MoeGU<TY>, 256, 16, 8, 2>(p, dim3(maxt, FFH / 64), b.st);   // 256 threads, 128 rows x 32 slots
            else run_gemm<MoeGU<TY>, 128, 16, 8, 4>(p, dim3(maxt, FFH / 64), b.st);   // 128 rows x 32 slots (g_mbt 16 is clamped to 32)
#else
#ifdef Q4E_TITAN
            const int tsh = titan_pf32() ? titan_moe_shape() : 0;   // Q4E_PF32_MOE
            if (tsh == 1) k_gemm32<MoeGU<TY>, 128, 16, 8, 2><<<dim3(maxt, FFH / 64), 128, 0, b.st>>>(p);
            else if (tsh == 2) k_gemm32<MoeGU<TY>, 64, 8, 8, 2><<<dim3(maxt, FFH / 32), 64, 0, b.st>>>(p);
            else if (tsh == 3) k_gemm32<MoeGU<TY>, 64, 8, 8, 1><<<dim3(maxt, FFH / 32), 64, 0, b.st>>>(p);
            else if (g_mbt == 16) run_gemm<MoeGU<TY>, 128, 32, 8, 4>(p, dim3(maxt, FFH / 128), b.st);
#else
#ifdef Q4E_G3
            if constexpr (g3_ty<TY>())
                if ((g_g3 & 4) && g_mbt == 32 && g3_fit(L.gate_e)) return run_g3<MoeGU<TY>, G3Exp<TY, true>, 128, 16, 8, 4>(p, dim3(maxt, FFH / 64), b.st);
#endif
            if (g_mbt == 16) run_gemm<MoeGU<TY>, 128, 32, 8, 4>(p, dim3(maxt, FFH / 128), b.st);
#endif
            else if (g_mbt == 64) run_gemm<MoeGU<TY>, 128, 8, 8, 4>(p, dim3(maxt, 2 * FFH / 64), b.st);   // 64 rows x 64 slots
            else run_gemm<MoeGU<TY>, 128, 16, 8, 4>(p, dim3(maxt, FFH / 64), b.st);
#endif
        });
    }
    static void down(Bufs& b, const Layer& L, int T) {
#if Q4E_F32
        const int ts = tskip32();
        const bool down256 = g_mbt != 64;
        const MoeTiles mt{b.list, b.tiles, b.ntiles, ts >= 0 ? ts : (down256 ? 1 : 0)};
#else
        const MoeTiles mt{b.list, b.tiles, b.ntiles, tskip()};
#endif
        const int maxt = 8 * T / g_mbt + NEXP;
        kq_dispatch(L.d_type, [&](auto ty) {
            constexpr int TY = decltype(ty)::value;
            const MoeDown<TY> p{L.down_e, L.d_rb, L.d_eb, mt, b.h, b.wsel, b.ye, 1.f / g_hscale, FFH};
#if Q4E_F32
            if (g_mbt == 64) run_gemm<MoeDown<TY>, 128, 8, 8, 4>(p, dim3(maxt, N / 64), b.st);
            else run_gemm<MoeDown<TY>, 256, 32, 4, 4>(p, dim3(maxt, N / 128), b.st);   // 256 threads, 128 rows x 32 slots
#else
#ifdef Q4E_TITAN
            const int tsh = titan_pf32() ? titan_moe_shape() : 0;   // Q4E_PF32_MOE
            if (tsh == 1) k_gemm32<MoeDown<TY>, 128, 16, 8, 2><<<dim3(maxt, N / 128), 128, 0, b.st>>>(p);
            else if (tsh == 2) k_gemm32<MoeDown<TY>, 64, 8, 8, 2><<<dim3(maxt, N / 64), 64, 0, b.st>>>(p);
            else if (tsh == 3) k_gemm32<MoeDown<TY>, 64, 8, 8, 1><<<dim3(maxt, N / 64), 64, 0, b.st>>>(p);
            else if (g_mbt == 16) run_gemm<MoeDown<TY>, 128, 32, 8, 4>(p, dim3(maxt, N / 256), b.st);
#else
#ifdef Q4E_G3
            if constexpr (g3_ty<TY>())
                if ((g_g3 & 4) && g_mbt == 32 && g3_fit(L.down_e)) return run_g3<MoeDown<TY>, G3Exp<TY, false>, 128, 16, 8, 4>(p, dim3(maxt, N / 128), b.st);
#endif
            if (g_mbt == 16) run_gemm<MoeDown<TY>, 128, 32, 8, 4>(p, dim3(maxt, N / 256), b.st);
#endif
            else if (g_mbt == 64) run_gemm<MoeDown<TY>, 128, 8, 8, 4>(p, dim3(maxt, N / 64), b.st);
            else run_gemm<MoeDown<TY>, 128, 16, 8, 4>(p, dim3(maxt, N / 128), b.st);
#endif
        });
    }
    static void experts(Bufs& b, const Layer& L, int T) {
        gu(b, L, T);
        down(b, L, T);
    }
    static void shared(Bufs& b, const Layer& L, int T) {
        dense8(L.sh_gu, 2 * FFH, N, 1, b.mixed_h, N, T, b.shgu, 2 * FFH, 0, 1.f, 0, nullptr, 0, b.st);
        k_pf_swiglu<<<T, FFH, 0, b.st>>>(b.shgu, b.shh);
        dense8(L.sh_down, N, FFH, 1, b.shh, FFH, T, b.ysh, N, 0, 1.f, 0, b.rlog + NEXP, NEXP + 1, b.st);
    }
    static void moe(Bufs& b, const Layer& L, int T) {
        route(b, L, T);
        group(b, T);
        experts(b, L, T);
        shared(b, L, T);
        k_pf_moe_sum<<<dim3(N / 256, T), 256, 0, b.st>>>(b.ye, b.ysh, b.part);
    }
    // the MTP layer's cache at positions pos0 + 1 .. pos0 + T from the pairs (memb[t]: the token at pos0 + 1 + t, res[t]: the
    // main model's last residual at pos0 + t): its input projection, its attention mixer, wqkv's k and v rows (this card's KV
    // head) into K / V, QSA's keys. Its attention, its MoE and its draft are left out: only the cache carries on
    static void mtp_kv(Bufs& b, const Card& kc, int T) {
        const Layer& L = kc.mtp;
        k_pf_mtp_in<<<dim3(HC + 1, T), 256, 0, b.st>>>(b.memb, b.res, kc.enorm, kc.hnorm, b.mx, T, EPS);
        // the projection's input is [the next token | stream s's h]: the token's half is the same for the four streams, so its
        // product is made once and added (21 Dec: 5 products of N x N instead of 4 of N x 2 N; the draft layer's cache only, whose
        // sums' last bits move; the replies do not). Q4E_PF_EH5=0: as before
        static const bool eh5 = [] { const char* e = std::getenv("Q4E_PF_EH5"); return !(e && std::string(e) == "0"); }();
        for (int s = 0; s < HC; ++s) {
            const __half* xs = b.mx + (size_t) s * T * 2 * N;
            if (eh5) dense8(kc.eh, N, N, 1, xs + N, 2 * N, T, b.mres + s * N, D, 0, 1.f, 0, nullptr, 0, b.st, -1, N);
            else dense8(kc.eh, N, 2 * N, 1, xs, 2 * N, T, b.mres + s * N, D, 0, 1.f, 0, nullptr, 0, b.st);
        }
        if (eh5) {
            dense8(kc.eh, N, N, 1, b.mx, 2 * N, T, b.mqkv, N, 0, 1.f, 0, nullptr, 0, b.st);
            k_pf_eh_add<<<dim3(D / 256, T), 256, 0, b.st>>>(b.mqkv, b.mres);
        }
        k_w_part<<<dim3(D / 256, T), 256, 0, b.st>>>(b.mres, b.msqp, b.dT);
        Bufs m = b;   // (its own scratch beside its residual: the pool's mixer and attention parts lie under it)
        m.res = b.mres, m.sqp = b.msqp;
        m.xn = b.mxn, m.rs = b.mrs, m.lip = b.mlip, m.lo = b.mlo, m.qkv = b.mqkv, m.ik = b.mik;
        hc(m, L.hca_norm, L.hca_di, L.hca_up, T);
        Mat kv = L.wqkv;   // rows 4096..4607: k | v
        kv.q8 += (size_t) 4096 * N;
        kv.q8d += (size_t) 4096 * (N / 32);
        kv.nrows = 512;
        dense8(kv, 512, N, 1, m.mixed_h, N, T, m.qkv + 4096, 4608, 0, 1.f, 0, nullptr, 0, m.st);
        if (L.kt.bt) k_kv_claim<<<1, 32, 0, b.st>>>(L.Kc, L.Vc, L.kt, b.dposm, b.dT);
        k_w_attn_prep<<<dim3(9, T), 256, 0, m.st>>>(m.qkv, L.q_norm, L.k_norm, L.Kc, L.Vc, b.dposm, ROPE_BASE, EPS, b.dT, L.kt);   // (q rows: unused)
        if (L.idx_k.d) idx_keys(m, L, T, b.dposm);
    }
};

// ---------------------------------------------------------------- both cards: the whole model over chunks
struct Reader {
    Engine& en;
    int TM = 2048;             // a chunk's tokens
    bool mtp = false;          // the MTP layer's cache over the pairs too
    Bufs b[2][2];              // [card][half]
    Stage stage[2];            // [card] (two tiers)
    cudaStream_t xs[2];        // each card's exchange stream
    cudaEvent_t P[2][2], X[2][2];
    cudaEvent_t M[2][2], G[2][2];      // Q4E_PF_HCSPLIT: a card's own rows of mixed made, the other card's rows copied to it
    cudaStream_t gs[2] = {nullptr, nullptr};   // Q4E_PF_GDNSIDE: each card's stream for the GDN recurrence
    cudaEvent_t GA[2][2], GB[2][2];            // a half's recurrence inputs made (main stream), its recurrence done (gs)
    int ple_last = -1;                // the last layer with PLE (it reads every row of the residual)
    cudaEvent_t SD[2], SC[2], SR[2];   // [half]: its selection made (on the card that made it), copied to the other card, the other
                                       // card's stream past its last use of the lists' memory (the phases share a pool)
    // page-locked staging of a chunk's rows, two sets: chunk k fills set k % 2 once the copies of chunk k - 2 are done (cp)
    float *h_emb[2], *h_pemb[2], *h_memb[2];
    cudaEvent_t cp[2][2], fin[2][2];   // [set][card]: the chunk's copies queued before it, the chunk's end
    bool cp_on[2] = {false, false};
    int nchunk = 0;
    std::vector<std::pair<std::string, double>> prof;   // card 0's pieces (timing)
    unsigned* cov_bits = nullptr;            // timing: card 0's coverage bits of a layer (MAXPOS / 128 words)
    unsigned long long* cov_n = nullptr;     // the blocks covered, summed over the read's joint layers
    double cov_vis = 0;                      // the blocks visible, summed alike
    bool timing = false;
    bool kid = false;   // two tiers: the cache the identity for this read so far (g_kid)
    std::vector<std::pair<std::string, cudaEvent_t>> marks;
    Reader(Engine& e, int tm, bool with_mtp) : en(e), TM(tm), mtp(with_mtp) {
        ReadPower::get().at_start();   // Q4E_READ_POWER: a limit left at W by an engine that was killed mid-read goes back
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            Bufs::alloc_card(b[c], 2, (TM + 1) / 2 + 4, en.k[c].st, mtp);
            for (int h = 0; h < 2; ++h) {
                CK(cudaEventCreateWithFlags(&P[c][h], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&X[c][h], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&M[c][h], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&G[c][h], cudaEventDisableTiming));
                if (c == h) CK(cudaEventCreateWithFlags(&SD[h], cudaEventDisableTiming));   // card h makes half h's selection
                else {   // the other card copies it
                    CK(cudaEventCreateWithFlags(&SC[h], cudaEventDisableTiming));
                    CK(cudaEventCreateWithFlags(&SR[h], cudaEventDisableTiming));
                }
                CK(cudaEventCreateWithFlags(&cp[h][c], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&fin[h][c], cudaEventDisableTiming));
            }
            CK(cudaStreamCreateWithFlags(&xs[c], cudaStreamNonBlocking));
            if (gdnside()) {
                for (int h = 0; h < 2; ++h) {
                    CK(cudaEventCreateWithFlags(&GA[c][h], cudaEventDisableTiming));
                    CK(cudaEventCreateWithFlags(&GB[c][h], cudaEventDisableTiming));
                }
                if (gdnside() == 2) {   // the recurrence's blocks before the main stream's waiting ones
                    int least = 0, greatest = 0;
                    CK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
                    CK(cudaStreamCreateWithPriority(&gs[c], cudaStreamNonBlocking, greatest));
                } else
                    CK(cudaStreamCreateWithFlags(&gs[c], cudaStreamNonBlocking));
            }
            if (en.kv_tier) {   // two tiers: the attention's segments staged from host memory (2 x 64 MB)
                Stage& sg = stage[c];
                for (int i = 0; i < 2; ++i) {
                    sg.K[i] = halloc((size_t) QSA_SEG * 256);
                    sg.V[i] = halloc((size_t) QSA_SEG * 256);
                    CK(cudaEventCreateWithFlags(&sg.ready[i], cudaEventDisableTiming));
                }
                CK(cudaEventCreateWithFlags(&sg.freed, cudaEventDisableTiming));
                CK(cudaStreamCreateWithFlags(&sg.cs, cudaStreamNonBlocking));
                if (gather_on()) {
                    for (int i = 0; i < 2; ++i) sg.map[i] = dmal<int>(QSA_SEG / 4), sg.list[i] = dmal<int>(QSA_SEG / 4);
                    sg.cnt = dmal<int>(2);
                    sg.need = dmal<unsigned>((size_t) cdiv(MAXPOS, QSA_SEG) * (QSA_SEG / 128));
                }
                b[c][0].stg = b[c][1].stg = &sg;
            }
            // without peer access (cards that cannot reach each other) cudaMemcpyPeerAsync goes through host memory: slower, the same bits.
            // Only where the engine's exchange runs card to card: Q4E_XCHG=host, or a failed p2p_probe (cards that report peer
            // access but deliver zeros), leaves it off so these copies take the host path too.
            if (en.p2p) {
                const cudaError_t pe = cudaDeviceEnablePeerAccess(en.k[1 - c].dev, 0);
                if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled && pe != cudaErrorPeerAccessUnsupported)
                    throw std::runtime_error("q4e-pf: peer access");
                cudaGetLastError();
            }
        }
        for (int il = 0; il < NL; ++il)
            if (en.k[0].L[il].ple) ple_last = il;
        for (int s = 0; s < 2; ++s) {
            CK(cudaHostAlloc(&h_emb[s], (size_t) TM * N * 4, cudaHostAllocPortable));
            CK(cudaHostAlloc(&h_pemb[s], (size_t) TM * N * 4, cudaHostAllocPortable));
            CK(cudaHostAlloc(&h_memb[s], (size_t) TM * N * 4, cudaHostAllocPortable));
        }
    }
    void mark(const char* name) {
        if (!timing) return;
        CK(cudaSetDevice(en.k[0].dev));
        cudaEvent_t e;
        CK(cudaEventCreate(&e));
        CK(cudaEventRecord(e, en.k[0].st));
        marks.push_back({name, e});
    }
    void collect() {
        if (marks.size() < 2) return;
        CK(cudaEventSynchronize(marks.back().second));
        for (size_t i = 1; i < marks.size(); ++i) {
            float ms;
            CK(cudaEventElapsedTime(&ms, marks[i - 1].second, marks[i].second));
            auto it = std::find_if(prof.begin(), prof.end(), [&](auto& x) { return x.first == marks[i].first; });
            if (it == prof.end()) prof.push_back({marks[i].first, ms});
            else it->second += ms;
        }
        for (auto& m : marks) CK(cudaEventDestroy(m.second));
        marks.clear();
    }
    // half h's partial sums are queued on both compute streams: each card's exchange stream pulls the other's and adds them
    void send(int h, int T) {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaEventRecord(P[c][h], en.k[c].st));
        }
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaStreamWaitEvent(xs[c], P[c][h], 0));
            CK(cudaStreamWaitEvent(xs[c], P[1 - c][h], 0));
            CK(cudaMemcpyPeerAsync(b[c][h].recv, en.k[c].dev, b[1 - c][h].part, en.k[1 - c].dev, (size_t) T * N * 4, xs[c]));
            k_pf_add<<<128, 256, 0, xs[c]>>>(b[c][h].part, b[c][h].recv, b[c][h].full, c, (size_t) T * N);
            CK(cudaEventRecord(X[c][h], xs[c]));
        }
    }
    // Q4E_PF_CXN=0: k_w_combine and k_pf_xn apart
    static bool cxn_on() {
        static const bool v = [] { const char* e = std::getenv("Q4E_PF_CXN"); return !(e && std::string(e) == "0"); }();
        return v;
    }
    // half h's residual takes the sum (both cards' exchanges of h done: the other card has this card's part too); with the next
    // mixer's norm on each card (mixer: Layer's member, the mixer right after this) k_pf_cxn makes its xn and rs too (Chunk::hc's
    // xn_done; 5 Dec, the same bits)
    void take(int h, int T, int il = -1, float* Layer::*mixer = nullptr) {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaStreamWaitEvent(en.k[c].st, X[c][h], 0));
            CK(cudaStreamWaitEvent(en.k[c].st, X[1 - c][h], 0));
            Bufs& bb = b[c][h];
            if (mixer && cxn_on())
                k_pf_cxn<<<dim3(HC, T), 256, 0, en.k[c].st>>>(bb.res, bb.full, bb.li, bb.sqp, en.k[c].L[il].*mixer, bb.xn, bb.rs, EPS);
            else
                k_w_combine<<<dim3(D / 256, T), 256, 0, en.k[c].st>>>(bb.res, bb.full, bb.li, bb.sqp, bb.dT);
        }
        mark("combine (waits)");
    }
    // Q4E_PF_HCSPLIT=1 / 2 (6 Dec; off without it): a card runs the mixers over its own rows of a half alone (card 0 the first
    // T / 2 tokens, card 1 the rest) and copies the other rows of mixed from the other card; the exchange then brings the sums of
    // its own rows only (the same bytes over the link: half the partial sums, half of mixed). The mixers' kernels work a token at
    // a time, so the bits stay. From the PLE layer's MoE on (PLE reads every row of the residual on both cards); a chunk in one
    // piece (under 128 tokens) goes as before. 1: both halves' mixers, then both halves' layers (a half's copy runs under the
    // other half's mixer); 2: half after half
    static int hcsplit() {
        static const int v = [] {
            const char* e = std::getenv("Q4E_PF_HCSPLIT");
            const int x = e ? std::atoi(e) : 0;
            return x == 1 || x == 2 ? x : 0;
        }();
        return v;
    }
    // Q4E_PF_GDNSIDE=1 / 2 (7 Dec; off without it; the same bits): a GDN layer's recurrence (k_pf_gdn_core4: 64 blocks of 128
    // threads walk the half's tokens one after the other, the rest of the card idle) on a stream of its own. The main stream goes
    // on to the other half's mixer and recurrence inputs, then makes each half's norm, output projection and exchange once that
    // half's recurrence is done. The state S and the conv state pass from the first half to the second as before (each on one
    // stream, in order). 2: that stream with the card's greatest priority. Chunks in two halves only
    static int gdnside() {
        static const int v = [] {
            const char* e = std::getenv("Q4E_PF_GDNSIDE");
            const int x = e ? std::atoi(e) : 0;
            return x == 1 || x == 2 ? x : 0;
        }();
        return v;
    }
    // half h on card c (the current device): the recurrence's inputs on the main stream, the recurrence after them on gs
    void gdn_head(int c, int h, const Layer& L, int T) {
        Bufs& bb = b[c][h];
        Chunk::gdn_a(bb, L, T);
        CK(cudaEventRecord(GA[c][h], bb.st));
        CK(cudaStreamWaitEvent(gs[c], GA[c][h], 0));
        k_pf_gdn_core4<<<64, 128, 0, gs[c]>>>(L.S, bb.cy, bb.gb, bb.go_raw, T);
        CK(cudaEventRecord(GB[c][h], gs[c]));
    }
    // each half's norm and output projection once its recurrence is done, then its exchange (own: the cards' own rows)
    void gdn_tail(int nh, const int* hlen, int il, bool own) {
        for (int h = 0; h < nh; ++h) {
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(en.k[c].dev));
                Bufs& bb = b[c][h];
                CK(cudaStreamWaitEvent(bb.st, GB[c][h], 0));
                Chunk::gdn_c(bb, en.k[c].L[il], hlen[h]);
                if (c == 0) mark("gdn: norm, out (waits)");
            }
            own ? send_own(h, hlen[h]) : send(h, hlen[h]);
        }
    }
    static int own0(int c, int T) { return c ? T / 2 : 0; }
    static int ownn(int c, int T) { return c ? T - T / 2 : T / 2; }
    // a half's rows r0.. as buffers of their own (lip is scratch: from its start)
    static Bufs rows(const Bufs& b, int r0) {
        Bufs v = b;
        v.res += (size_t) r0 * D, v.sqp += (size_t) r0 * 32, v.rs += (size_t) r0 * HC, v.li += (size_t) r0 * (LR + HC);
        v.xn += (size_t) r0 * D, v.lo += (size_t) r0 * LR, v.mixed += (size_t) r0 * N, v.mixed_h += (size_t) r0 * N;
        v.full += (size_t) r0 * N;
        return v;
    }
    // send for the cards' own rows: a card pulls the other's partial sums of its rows and adds them (card 0's + card 1's, as send)
    void send_own(int h, int T) {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaEventRecord(P[c][h], en.k[c].st));
        }
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            const size_t o = (size_t) own0(c, T) * N, n = (size_t) ownn(c, T) * N;
            CK(cudaStreamWaitEvent(xs[c], P[c][h], 0));
            CK(cudaStreamWaitEvent(xs[c], P[1 - c][h], 0));
            CK(cudaMemcpyPeerAsync(b[c][h].recv + o, en.k[c].dev, b[1 - c][h].part + o, en.k[1 - c].dev, n * 4, xs[c]));
            k_pf_add<<<128, 256, 0, xs[c]>>>(b[c][h].part + o, b[c][h].recv + o, b[c][h].full + o, c, n);
            CK(cudaEventRecord(X[c][h], xs[c]));
        }
    }
    // take for the cards' own rows (both cards' exchanges of h done: the other card has its rows of this card's part and, a
    // sublayer on, of its mixed: the copies run on the exchange stream before the exchange)
    void take_own(int h, int T, int il = -1, float* Layer::*mixer = nullptr) {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaStreamWaitEvent(en.k[c].st, X[c][h], 0));
            CK(cudaStreamWaitEvent(en.k[c].st, X[1 - c][h], 0));
            const Bufs v = rows(b[c][h], own0(c, T));
            const int n = ownn(c, T);
            if (mixer && cxn_on())
                k_pf_cxn<<<dim3(HC, n), 256, 0, en.k[c].st>>>(v.res, v.full, v.li, v.sqp, en.k[c].L[il].*mixer, v.xn, v.rs, EPS);
            else
                k_w_combine<<<dim3(D / 256, n), 256, 0, en.k[c].st>>>(v.res, v.full, v.li, v.sqp, v.dT);
        }
        mark("combine (waits)");
    }
    // a mixer (Layer's members) over each card's own rows of half h, then the other card's rows of mixed: f32 copied, f16 made
    // from it as HcUp makes it. G: the half's mixed whole on the card
    void mix_own(int h, int T, int il, float* Layer::*norm, Mat Layer::*di, Mat Layer::*up, bool xn_done) {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            const Layer& L = en.k[c].L[il];
            Bufs v = rows(b[c][h], own0(c, T));
            Chunk::hc(v, L.*norm, L.*di, L.*up, ownn(c, T), xn_done);
            if (c == 0) mark("hc");
            CK(cudaEventRecord(M[c][h], en.k[c].st));
        }
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            const size_t o = (size_t) own0(1 - c, T) * N, n = (size_t) ownn(1 - c, T) * N;
            CK(cudaStreamWaitEvent(xs[c], M[c][h], 0));   // (its own stream past the last layer's reads of these rows)
            CK(cudaStreamWaitEvent(xs[c], M[1 - c][h], 0));
            CK(cudaMemcpyPeerAsync(b[c][h].mixed + o, en.k[c].dev, b[1 - c][h].mixed + o, en.k[1 - c].dev, n * 4, xs[c]));
            k_pf_f16<<<128, 256, 0, xs[c]>>>(b[c][h].mixed + o, b[c][h].mixed_h + o, n);
            CK(cudaEventRecord(G[c][h], xs[c]));
        }
    }
    // the chunk's end with the MTP layer's cache: its pairs read every row of the last residual, so each card copies the other's
    // rows; both streams wait for both copies (the next chunk writes the residual)
    void res_own(int h, int T) {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaEventRecord(M[c][h], en.k[c].st));
        }
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            const size_t o = (size_t) own0(1 - c, T) * D, n = (size_t) ownn(1 - c, T) * D;
            CK(cudaStreamWaitEvent(xs[c], M[c][h], 0));
            CK(cudaStreamWaitEvent(xs[c], M[1 - c][h], 0));
            CK(cudaMemcpyPeerAsync(b[c][h].res + o, en.k[c].dev, b[1 - c][h].res + o, en.k[1 - c].dev, n * 4, xs[c]));
            CK(cudaEventRecord(G[c][h], xs[c]));
        }
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaStreamWaitEvent(en.k[c].st, G[0][h], 0));
            CK(cudaStreamWaitEvent(en.k[c].st, G[1][h], 0));
        }
        mark("residual (waits)");
    }
    // Q4E_DFLASH2: half h's mixed rows (whole on card c now) of a layer the drafter reads, those from position d2_from on, through
    // fc's block for the layer into the drafter's sums (q4e_d2.hpp; k_gemm, as the read's other products)
    int d2_from = 0;
    void d2_tap(int c, int h, int il, int T, int p0) {
        const int k = en.d2 ? en.d2->tap_of(il) : -1, r0 = std::max(0, d2_from - p0), n = T - r0;
        if (k < 0 || n <= 0) return;
        D2Card& d = en.d2->card(c);
        Mat m;
        m.q8 = d.fck[k].q, m.q8d = (__half*) d.fck[k].d, m.nrows = N, m.ncols = N;
        dense8(m, N, N, 1, b[c][h].mixed_h + (size_t) r0 * N, N, n, d.pcx + (size_t) (p0 + r0 - d2_from) * N, N, 0, 1.f, k > 0, nullptr, 0, b[c][h].st);
    }
    int hlen[2] = {0, 0};
    // with the joint attention card h makes half h's QSA selection alone and copies it to the other card (Q4E_PF_SPLITSEL=0: both
    // cards make both, as Strata's engine does; the same scores and lists either way, so the same bits)
    static bool split_sel() {
        static const bool v = [] { const char* e = std::getenv("Q4E_PF_SPLITSEL"); return !(e && std::string(e) == "0"); }();
        return v;
    }
    // half h's selection lists (pl: QSA_PL entries a QSA token, pln: their counts) from card h to card 1 - h, on that card's exchange
    // stream; its compute stream waits for them
    void share_sel(const Layer& L, const int* ps) {
        int Tq[2];
        for (int h = 0; h < 2; ++h) Tq[h] = hlen[h] - Chunk::qsa_first(L, hlen[h], ps[h]);
        for (int h = 0; h < 2; ++h) {   // every event first: neither card's waits hold up the other half's copy
            if (Tq[h] <= 0) continue;
            CK(cudaSetDevice(en.k[h].dev));
            CK(cudaEventRecord(SD[h], en.k[h].st));
            CK(cudaSetDevice(en.k[1 - h].dev));
            CK(cudaEventRecord(SR[h], en.k[1 - h].st));
        }
        for (int h = 0; h < 2; ++h) {
            if (Tq[h] <= 0) continue;
            const int d = 1 - h;
            CK(cudaSetDevice(en.k[d].dev));
            CK(cudaStreamWaitEvent(xs[d], SR[h], 0));
            CK(cudaStreamWaitEvent(xs[d], SD[h], 0));
            CK(cudaMemcpyPeerAsync(b[d][h].pl, en.k[d].dev, b[h][h].pl, en.k[h].dev, (size_t) Tq[h] * QSA_PL * 4, xs[d]));
            CK(cudaMemcpyPeerAsync(b[d][h].pln, en.k[d].dev, b[h][h].pln, en.k[h].dev, (size_t) Tq[h] * 4, xs[d]));
            CK(cudaEventRecord(SC[h], xs[d]));
            CK(cudaStreamWaitEvent(en.k[d].st, SC[h], 0));
        }
    }
    // timing: the blocks both halves' lists hold on card 0 (what staging only the picked blocks would copy), against the visible ones
    void cover(const Layer& L, const int* ps) {
        CK(cudaSetDevice(en.k[0].dev));
        const int nw = MAXPOS / 128;
        if (!cov_bits) {
            cov_bits = dmal<unsigned>(nw);
            cov_n = dmal<unsigned long long>(1);
            CK(cudaMemset(cov_n, 0, 8));
        }
        CK(cudaMemsetAsync(cov_bits, 0, (size_t) nw * 4, en.k[0].st));
        for (int h = 0; h < 2; ++h) {
            const int td = Chunk::qsa_first(L, hlen[h], ps[h]), Tq = hlen[h] - td;
            if (Tq > 0) k_pf_cover<<<Tq, 256, 0, en.k[0].st>>>(b[0][h].pl, b[0][h].pln, QSA_PL, cov_bits);
        }
        k_pf_popc<<<64, 256, 0, en.k[0].st>>>(cov_bits, nw, cov_n);
        cov_vis += (ps[1] + hlen[1]) / 4.0;
    }
    // the joint attention for chunks that end at this position or later (Q4E_PF_JOINT; default 4096; 0: off). 5 Dec, 137k read
    // at 768k: 106.4 s without, 106.2 joint alone, 100.6 joint with the selection split between the cards
    static int joint_from() {
        static const int v = [] {
            const char* e = std::getenv("Q4E_PF_JOINT");
            const int x = e ? std::atoi(e) : 4096;
            return x > 0 ? x : INT32_MAX;
        }();
        return v;
    }
    // tokens toks[0..T) at positions pos0.. (with mtp: toks[T] is the next token); its end recorded in fin[set]
    void chunk(const int* toks, int T, int pos0) {
        const int s = nchunk++ & 1;
        if (cp_on[s])
            for (int c = 0; c < 2; ++c) CK(cudaEventSynchronize(cp[s][c]));
        kid = kid && pos0 + T + 1 <= en.kv_cache;   // (the MTP layer's rows one further; a chunk past the cache ends the identity)
        g_kid = kid;
        for (int t = 0; t < T; ++t) {
            en.emb_row(toks[t], pos0 + t, h_emb[s] + (size_t) t * N);
            en.ple_rows(toks[t], h_pemb[s] + (size_t) t * N);
            en.hist.push_back(toks[t]);
            if (mtp) en.emb_row(toks[t + 1], pos0 + t + 1, h_memb[s] + (size_t) t * N);
        }
        const int nh = T >= 128 ? 2 : 1;   // short chunks in one piece: their exchanges are small, the halves' launches are not
        hlen[0] = nh == 2 ? (T / 2 + 3) / 4 * 4 : T;
        hlen[1] = T - hlen[0];
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            for (int h = 0, t0 = 0; h < nh; t0 += hlen[h], ++h) {
                Bufs& bb = b[c][h];
                bb.set_chunk(hlen[h], pos0 + t0, s);
                CK(cudaMemcpyAsync(bb.emb, h_emb[s] + (size_t) t0 * N, (size_t) hlen[h] * N * 4, cudaMemcpyHostToDevice, bb.st));
                CK(cudaMemcpyAsync(bb.pemb, h_pemb[s] + (size_t) t0 * N, (size_t) hlen[h] * N * 4, cudaMemcpyHostToDevice, bb.st));
                k_w_init<<<dim3(D / 256, hlen[h]), 256, 0, bb.st>>>(bb.emb, bb.res, bb.sqp, bb.dT);
            }
            CK(cudaEventRecord(cp[s][c], en.k[c].st));
        }
        cp_on[s] = true;
        mark("start");
        // two tiers, deep: an attention layer's two halves read QSA's staged segments together (joint_from(): Q4E_PF_JOINT, positions);
        // with the cache the identity (kid) they read the card's rows, the selection still split between the cards (6 Dec: without
        // the joint pass the 36k read had been 2.7 % slower)
        const bool joint = nh == 2 && en.kv_tier && kq_on() && pos0 + T >= joint_from();
        const int hs = nh == 2 ? hcsplit() : 0;   // Q4E_PF_HCSPLIT: 1 the halves' mixers first, 2 half after half
        const bool gside = nh == 2 && gdnside();   // Q4E_PF_GDNSIDE: the GDN recurrences on the side streams
        for (int il = 0; il < NL; ++il) {
            const bool ja = joint && en.k[0].L[il].attn;
            // the mixers over the cards' own rows: the attention's after the last PLE layer, the MoE's from that layer on (sf: this
            // layer's exchanges bring the own rows only, the takes after them want no more)
            const bool sa = hs && il > ple_last, sf = hs && il >= ple_last;
            const bool gsd = gside && !en.k[0].L[il].attn;
            // segments 0 and 1's rows before the chunk are the earlier chunks': staged while the halves get ready (5 Dec: at a
            // shallow depth the whole segment had been copied while the attention waited)
            const int pre = ja && !kid ? pos0 : 0;
            if (pre > 0)
                for (int c = 0; c < 2; ++c) {
                    CK(cudaSetDevice(en.k[c].dev));
                    for (int s = 0; s < 2; ++s) Chunk::stage_rows(stage[c], en.k[c].L[il], s, s * QSA_SEG, pre, en.k[c].st);
                }
            if (sa) {
                const bool fx = il > 0 && cxn_on();
                auto mix = [&](int h) {
                    if (il > 0) take_own(h, hlen[h], fx ? il : -1, fx ? &Layer::hca_norm : nullptr);
                    mix_own(h, hlen[h], il, &Layer::hca_norm, &Layer::hca_di, &Layer::hca_up, fx);
                };
                auto body = [&](int h, int t0) {
                    for (int c = 0; c < 2; ++c) {
                        CK(cudaSetDevice(en.k[c].dev));
                        const Layer& L = en.k[c].L[il];
                        Bufs& bb = b[c][h];
                        CK(cudaStreamWaitEvent(bb.st, G[c][h], 0));
                        if (c == 0) mark("mixed (waits)");
                        d2_tap(c, h, il, hlen[h], pos0 + t0);
                        if (ja) Chunk::attn_pre(bb, L, hlen[h], pos0 + t0, !split_sel() || c == h);
                        else if (L.attn) Chunk::attn(bb, L, hlen[h], pos0 + t0);
                        else if (gsd) gdn_head(c, h, L, hlen[h]);
                        else Chunk::gdn(bb, L, hlen[h]);
                        if (c == 0) mark(L.attn ? "attention" : "gdn");
                    }
                    if (!ja && !gsd) send_own(h, hlen[h]);
                };
                if (hs == 1) {
                    for (int h = 0; h < nh; ++h) mix(h);
                    for (int h = 0, t0 = 0; h < nh; t0 += hlen[h], ++h) body(h, t0);
                } else
                    for (int h = 0, t0 = 0; h < nh; t0 += hlen[h], ++h) mix(h), body(h, t0);
            } else
            for (int h = 0, t0 = 0; h < nh; t0 += hlen[h], ++h) {
                const bool fx = il > 0 && !en.k[0].L[il].ple && cxn_on();   // take makes the mixer's xn (no PLE between)
                if (il > 0) take(h, hlen[h], fx ? il : -1, fx ? &Layer::hca_norm : nullptr);
                for (int c = 0; c < 2; ++c) {
                    CK(cudaSetDevice(en.k[c].dev));
                    const Layer& L = en.k[c].L[il];
                    Bufs& bb = b[c][h];
                    if (L.ple) {
                        Chunk::ple(bb, L, hlen[h]);
                        if (c == 0) mark("ple");
                    }
                    Chunk::hc(bb, L.hca_norm, L.hca_di, L.hca_up, hlen[h], fx);
                    if (c == 0) mark("hc");
                    d2_tap(c, h, il, hlen[h], pos0 + t0);
                    if (ja) Chunk::attn_pre(bb, L, hlen[h], pos0 + t0, !split_sel() || c == h);
                    else if (L.attn) Chunk::attn(bb, L, hlen[h], pos0 + t0);
                    else if (gsd) gdn_head(c, h, L, hlen[h]);
                    else Chunk::gdn(bb, L, hlen[h]);
                    if (c == 0) mark(L.attn ? "attention" : "gdn");
                }
                if (!ja && !gsd) sf ? send_own(h, hlen[h]) : send(h, hlen[h]);
            }
            if (gsd) gdn_tail(nh, hlen, il, sf);   // after either path: the halves' ends once their recurrences are done
            if (ja) {   // both halves' QSA over the staged segments, then each half's output and exchange as before
                const int ps[2] = {pos0, pos0 + hlen[0]};
                if (split_sel()) share_sel(en.k[0].L[il], ps);
                for (int c = 0; c < 2; ++c) {
                    CK(cudaSetDevice(en.k[c].dev));
                    Bufs* bs[2] = {&b[c][0], &b[c][1]};
                    Chunk::attn_qsa(bs, hlen, ps, 2, en.k[c].L[il], pre);
                }
                if (timing) cover(en.k[0].L[il], ps);
                for (int h = 0; h < nh; ++h) {
                    for (int c = 0; c < 2; ++c) {
                        CK(cudaSetDevice(en.k[c].dev));
                        Chunk::attn_post(b[c][h], en.k[c].L[il], hlen[h], ps[h]);
                    }
                    sf ? send_own(h, hlen[h]) : send(h, hlen[h]);
                }
                mark("attention");
            }
            if (sf) {
                auto mix = [&](int h) {
                    take_own(h, hlen[h], il, &Layer::hcf_norm);
                    mix_own(h, hlen[h], il, &Layer::hcf_norm, &Layer::hcf_di, &Layer::hcf_up, cxn_on());
                };
                auto body = [&](int h) {
                    for (int c = 0; c < 2; ++c) {
                        CK(cudaSetDevice(en.k[c].dev));
                        const Layer& L = en.k[c].L[il];
                        Bufs& bb = b[c][h];
                        CK(cudaStreamWaitEvent(bb.st, G[c][h], 0));
                        if (c == 0) mark("mixed (waits)");
                        Chunk::route(bb, L, hlen[h]);
                        Chunk::group(bb, hlen[h]);
                        if (c == 0) mark("route + group");
                        Chunk::experts(bb, L, hlen[h]);
                        if (c == 0) mark("experts");
                        Chunk::shared(bb, L, hlen[h]);
                        k_pf_moe_sum<<<dim3(N / 256, hlen[h]), 256, 0, bb.st>>>(bb.ye, bb.ysh, bb.part);
                        if (c == 0) mark("shared + sum");
                    }
                    send_own(h, hlen[h]);
                };
                if (hs == 1) {
                    for (int h = 0; h < nh; ++h) mix(h);
                    for (int h = 0; h < nh; ++h) body(h);
                } else
                    for (int h = 0; h < nh; ++h) mix(h), body(h);
            } else
            for (int h = 0; h < nh; ++h) {
                take(h, hlen[h], il, &Layer::hcf_norm);
                for (int c = 0; c < 2; ++c) {
                    CK(cudaSetDevice(en.k[c].dev));
                    const Layer& L = en.k[c].L[il];
                    Bufs& bb = b[c][h];
                    Chunk::hc(bb, L.hcf_norm, L.hcf_di, L.hcf_up, hlen[h], cxn_on());
                    if (c == 0) mark("hc");
                    Chunk::route(bb, L, hlen[h]);
                    Chunk::group(bb, hlen[h]);
                    if (c == 0) mark("route + group");
                    Chunk::experts(bb, L, hlen[h]);
                    if (c == 0) mark("experts");
                    Chunk::shared(bb, L, hlen[h]);
                    k_pf_moe_sum<<<dim3(N / 256, hlen[h]), 256, 0, bb.st>>>(bb.ye, bb.ysh, bb.part);
                    if (c == 0) mark("shared + sum");
                }
                send(h, hlen[h]);
            }
        }
        for (int h = 0; h < nh; ++h) {
            if (!hs) take(h, hlen[h]);
            else {
                take_own(h, hlen[h]);
                if (mtp) res_own(h, hlen[h]);
            }
        }
        if (mtp) {
            for (int h = 0, t0 = 0; h < nh; t0 += hlen[h], ++h)
                for (int c = 0; c < 2; ++c) {
                    CK(cudaSetDevice(en.k[c].dev));
                    Bufs& bb = b[c][h];   // (memb lies in the pool: copied when its phase starts)
                    CK(cudaMemcpyAsync(bb.memb, h_memb[s] + (size_t) t0 * N, (size_t) hlen[h] * N * 4, cudaMemcpyHostToDevice, bb.st));
                    Chunk::mtp_kv(bb, en.k[c], hlen[h]);
                    if (c == 0) mark("mtp cache");
                }
            for (int c = 0; c < 2; ++c) {   // set s's rows are free only now
                CK(cudaSetDevice(en.k[c].dev));
                CK(cudaEventRecord(cp[s][c], en.k[c].st));
            }
        }
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaEventRecord(fin[s][c], en.k[c].st));
        }
    }
    // ids[0..n) at positions pos0.. (Engine::hist must hold pos0 tokens; with mtp ids[n] must exist). done(k): k tokens read so
    // far, called once a chunk is done (the next one queued by then); false stops after the chunks queued. Returns false then
    bool read(const int* ids, int n, int pos0, const std::function<bool(int)>& done = {}) {
        if ((int) en.hist.size() != pos0) throw std::runtime_error("q4e-pf: the prompt does not start at the conversation's end");
        if (pos0 + n + 1 > MAXPOS) throw std::runtime_error("q4e-pf: past the KV's positions");
        ReadPower::Hold power_hold(n);   // Q4E_READ_POWER: the higher limit while a long read runs
        // the read's attention over the identity's rows only with Q4E_PF_KID=1 (6 Dec: QSA's attention at 36k took 86.2 us a token
        // that way against 75.2 over the staged segments); the windows read them either way
        static const bool kid_on = [] { const char* e = std::getenv("Q4E_PF_KID"); return e && std::string(e) == "1"; }();
        kid = kid_on && en.kv_ident();
        struct Timed {   // Q4E_PF_TIMING=1: card 0's pieces of this read on stderr (a sync a chunk: a little slower)
            Reader& r;
            int n, pos0;
            std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
            ~Timed() {
                if (!r.timing) return;
                g_mark = nullptr;
                double tot = 0;
                for (auto& p : r.prof) tot += p.second;
                std::fprintf(stderr, "q4e: read %d tokens at %d in %.2f s, card 0 (ms, us a token, %%):", n, pos0,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                for (auto& p : r.prof) std::fprintf(stderr, " | %s %.0f %.1f %.1f", p.first.c_str(), p.second, 1e3 * p.second / n, 100 * p.second / tot);
                if (r.cov_n && r.cov_vis > 0) {
                    unsigned long long cn = 0;
                    CK(cudaMemcpy(&cn, r.cov_n, 8, cudaMemcpyDeviceToHost));
                    std::fprintf(stderr, " | picked blocks %.1f %% of the visible", 100.0 * cn / r.cov_vis);
                    CK(cudaMemset(r.cov_n, 0, 8));
                    r.cov_vis = 0;
                }
                std::fputc('\n', stderr);
            }
        } timed{*this, n, pos0};
        if (timing) {
            prof.clear();
            g_mark = [this](const char* name) { mark(name); };
            g_mark_st = en.k[0].st;
        }
        d2_from = std::max(pos0, pos0 + n - D2WIN);
        int prev = -1, ps = 0;   // the chunk before: its end (tokens), its set
        for (int i = 0; i < n;) {
            const int T = std::min(TM, n - i), s = nchunk & 1;
            chunk(ids + i, T, pos0 + i);
            const int ce = Engine::ckp_every();   // a host checkpoint at the chunk that crosses a multiple of ce positions
            if (ce > 0 && (pos0 + i + T) / ce > (pos0 + i) / ce) en.save_hckpt();
            collect();
            i += T;
            if (prev >= 0) {
                for (int c = 0; c < 2; ++c) CK(cudaEventSynchronize(fin[ps][c]));
                if (done && !done(prev)) {
                    en.sync();
                    return false;
                }
            }
            prev = i, ps = s;
        }
        if (en.d2) en.d2->prompt(d2_from, en.hist);
        en.sync();
        if (done) done(n);
        return true;
    }
};

// Q4E_PF=0: no chunks (the windows read every prompt); Q4E_PF_MIN: the fewest tokens before the last one that go in chunks;
// Q4E_PF_CHUNK: a chunk's tokens; without it the largest of 4096 / 3072 / 2048 that leaves Q4E_PF_KEEP_MIB (400) free on both
// cards (5 Dec, 36k read: 1,507 / 1,585 / 1,618 tok/s at 2048 / 3072 / 4096); slots: 2048, the memory goes to the slots
inline Reader* make_reader(Engine& en, bool mtp, bool slots = false) {
    const char* v = std::getenv("Q4E_PF");
    if (v && std::string(v) == "0") return nullptr;
    if (const char* e = std::getenv("Q4E_PF_QG")) g_qg = std::max(1, std::atoi(e));
    if (const char* e = std::getenv("Q4E_PF_QK")) g_qk = std::max(1, std::atoi(e));
#ifdef Q4E_TITAN
    if (const char* e = std::getenv("Q4E_PF_CFG")) g_cfg = std::max(1, std::min(3, std::atoi(e)));   // the dense tile shape
#endif
#ifdef Q4E_G3
    if (const char* e = std::getenv("Q4E_PF_G3")) g_g3 = std::atoi(e) & 7;
#endif
    if (const char* e = std::getenv("Q4E_PF_MBT")) g_mbt = std::atoi(e) == 16 || std::atoi(e) == 64 ? std::atoi(e) : 32;   // expert tile slots
#ifdef Q4E_TITAN
    if (titan_pf32() && titan_moe_shape()) g_mbt = titan_moe_shape() == 3 ? 8 : 16;   // the f32 tiles' slots
#endif
#if Q4E_F32
    if (g_mbt == 16) {   // 256 f32 rows x 16 slots would take 69 KB of shared memory (48 KB a block at most)
        g_mbt = 32;
        std::fprintf(stderr, "q4e: Q4E_PF_MBT=16 on sm_61: expert tiles of 32 slots (f32 shared memory)\n");
    }
#endif
    size_t fr = SIZE_MAX, f0 = 0, t0 = 0;
    for (auto& kc : en.k) {
        CK(cudaSetDevice(kc.dev));
        CK(cudaMemGetInfo(&f0, &t0));
        fr = std::min(fr, f0);
    }
    const char* cv = std::getenv("Q4E_PF_CHUNK");
    // 256 .. 8192: a chunk under 128 tokens goes as one piece, larger than a half's buffers of a chunk under 245; k_kv_claim's lists
    // hold a half of 8192's blocks (6 Dec: no bounds before)
    int tm = cv ? std::min(8192, std::max(256, std::atoi(cv))) : 2048;
    if (!cv && !slots) {
        const size_t keep = (size_t) (std::getenv("Q4E_PF_KEEP_MIB") ? std::atoi(std::getenv("Q4E_PF_KEEP_MIB")) : 400) << 20;
        for (int c : {4096, 3072})
            if (Bufs::card_bytes((c + 1) / 2 + 4, mtp) + keep < fr) { tm = c; break; }
    }
    const char* mv = std::getenv("Q4E_PF_MIN");
    en.pf_min = mv ? std::max(1, std::atoi(mv)) : 32;
    CK(cudaSetDevice(en.k[0].dev));
    CK(cudaMemGetInfo(&f0, &t0));
    Reader* r = new Reader(en, tm, mtp);
    if (const char* e = std::getenv("Q4E_PF_TIMING")) r->timing = std::string(e) == "1";
    size_t f1 = 0;
    CK(cudaSetDevice(en.k[0].dev));
    CK(cudaMemGetInfo(&f1, &t0));
    std::fprintf(stderr, "q4e: prompts of %d+ tokens in chunks of %d%s (%.2f GB a card, %.2f GB left)%s\n", en.pf_min + 1, tm,
                 cv ? "" : slots ? " (the slots take the memory)" : " (by the free memory)", (f0 - f1) / 1e9, f1 / 1e9, mtp ? ", the MTP layer's cache too" : "");
    if (Reader::hcsplit())
        std::fprintf(stderr, "q4e: Q4E_PF_HCSPLIT=%d: the read's mixers over each card's own rows (after PLE layer %d)\n", Reader::hcsplit(), r->ple_last);
    return r;
}

}  // namespace pf
}  // namespace q4e
