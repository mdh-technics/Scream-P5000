// m5n_p5000.cuh (29 Dec 2026): the Quadro P5000 (sm_61) decode dispatch of engine-m5n. Included only when M5N_P5000
// (build.sh --p5000); nothing here is compiled into the sm_60 / P100 build.
#pragma once
#include "m5n_win.cuh"

namespace m5n {
namespace p5000 {

#if M5N_P5000
// Dense Q8_0 mat-vecs (M5N_MVS=7): the per-shape winners of bench/mb_mvg5.cu on sm_61, the same bits as k_mv3q / k_mvTs.
// P5000 has 20 SMs, so the k_mvTg grids are 20 or 40 blocks instead of the P100's 56 * mv_grid; a token's matrices stay on
// k_mvTs<1,2> (head included: 1.615 ms vs 1.65-1.76 ms on k_mvTg). Windows of 2-4 tokens use k_mvTg where its grid fills the
// 20 SMs (window T=4: 22.0 vs 23.8 ms on k_mvTs<4,2>), and the output head (131072 rows) stays on k_mvTs for T=2-4.
template <int T>
inline bool mvs(const int8_t* q, const uint16_t* s, int cols, int rows, const float* x, int ldx, float* y, int ldy, int act, int acc,
                cudaStream_t st) {
    const size_t sh = (size_t) 4 * T * cols;
    if (sh > 49152) return false;
    auto g = [&](int r, int b) { return (rows + b / 32 * r - 1) / (b / 32 * r); };
    if (T == 1) {
        k_mvTs<1, 2><<<g(2, 512), 512, sh, st>>>(q, s, cols, rows, x, ldx, y, ldy, act, acc);
    } else if (T == 2) {
        if (rows > 32768 || rows < 1024)
            k_mvTs<2, 2><<<g(2, 512), 512, sh, st>>>(q, s, cols, rows, x, ldx, y, ldy, act, acc);
        else if (rows <= 2048 || cols <= 1024)
            k_mvTg<2, 2><<<40, 512, sh, st>>>(q, s, cols, rows, x, ldx, y, ldy, act, acc);
        else
            k_mvTg<2, 2><<<20, 512, sh, st>>>(q, s, cols, rows, x, ldx, y, ldy, act, acc);
    } else if (T == 3) {
        if (rows > 32768 || rows < 1024 || cols <= 1024)
            k_mvTs<3, 2><<<g(2, 512), 512, sh, st>>>(q, s, cols, rows, x, ldx, y, ldy, act, acc);
        else
            k_mvTg<3, 1><<<40, 512, sh, st>>>(q, s, cols, rows, x, ldx, y, ldy, act, acc);
    } else {
        if (rows > 32768)
            k_mvTs<4, 4><<<g(4, 256), 256, sh, st>>>(q, s, cols, rows, x, ldx, y, ldy, act, acc);
        else
            k_mvTg<4, 2><<<20, 512, sh, st>>>(q, s, cols, rows, x, ldx, y, ldy, act, acc);
    }
    return true;
}
#endif

}   // namespace p5000
}   // namespace m5n
