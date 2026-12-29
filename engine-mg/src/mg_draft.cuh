// mg_draft.cuh (21 Dec 2026): the host side of Glimmer's DFlash 2 drafter (kernels: mg_df2.cuh), included by mg.cu inside namespace mg after
// Engine. A round: the target's window leaves its features (Card::wfeat); the committed rows go into the drafter's context at the next
// draft (or before a window that has no room behind them: without drafts, eight tokens at a time); the block of R rows; the cards' top-16; the walk
// over the selector's lattice here.
#pragma once

struct Drafter {
    Model& M;
    Engine& E;
    q4e::GgufMin g;
    struct Lay {
        Mat qkv, kv, o, gu, fd;
        uint4 *pa = nullptr, *pf = nullptr;                          // the convolutions' projections (f16, 1664 x N, IL32)
        float *an, *fn, *qn, *kn, *ab, *fb;
        __half *K, *V;                                               // [D2RING][D2KV][HD]
    };
    struct Dev {
        Lay L[D2L];
        Mat fc;
        uint4* sel = nullptr;                                        // selector_hidden, card 0
        float *encn, *outn, *maskrow;
        LrX lx{};                                                    // fc's prepared vectors
        float *x, *xn, *cx, *dyn, *dynp, *qkv, *ap, *o, *gu, *logits, *half, *kvb, *tv1, *tv, *gate, *gatep;
        int *ti1, *ti;
        __half* ff;                                                  // a read chunk's piece
    } D[NC];
    int R = env("MG_D2_ROWS") ? std::atoi(env("MG_D2_ROWS")) : 0;     // the block's rows (a guess less); 0: 4 or 8 as the text goes (rows())
    bool own_rows = false;
    float qmin = env("MG_D2_QMIN") ? (float) std::atof(env("MG_D2_QMIN")) : 0.f;   // > 0: drafts up to the first with q under it (no plan)
    bool all = false;                                                 // every draft (the judge)
    // the plan: n drafts so that (tokens expected) x (what a token costs) - (the window's time) is largest. The chance of a draft from
    // its q (measured on 7,719 places of 20 replies, 22 Dec), a window's time per size and a token's time as running means of this process
#if MG_P5000
    // P5000: f32 k_lr5 windows (mg_p5000.cuh); 37.5 ms a one-token window, ~33 ms a token with drafts (tools/lrbench5.cu + engine runs)
    double tw[WMAX + 1] = {0, 37.5, 38.5, 42.0, 45.0, 56.0, 68.0, 87.0, 105.0}, tok_ms = 32.7;
#else
    double tw[WMAX + 1] = {0, 19.3, 21.1, 23.5, 27.1, 30.7, 33.5, 36, 38.5}, tok_ms = 11.0;
#endif
    void window_time(int n, double s) {
        const double ms = s * 1e3;
        if (ms < 4 * tw[n]) {   // the sizes not seen move along a little (a deeper conversation: all of them take longer)
            const double d = ms - tw[n];
            for (int i = 1; i <= WMAX; ++i) tw[i] += (i == n ? 0.05 : 0.02) * d;
        }
        last_w = ms, last_n = n;
    }
    double last_w = 0, last_d = 0;
    int last_n = 1;
    void round_done(int produced) {   // tokens a round gave
        const double a = 0.02;
        r_ms += a * (last_w + last_d - r_ms), r_tok += a * (produced - r_tok);
        tok_ms = r_ms / r_tok;
        learn(produced - 1), rows(produced), pays(produced);
        last_d = 0;
    }
    // drafts only where they pay (22 Dec): where few of them stand (free prose), a token a window is quicker than the drafter's block and a wider
    // window. A reply's decaying sums (32 rounds) of time and tokens against a one-token window's time: when drafts are 4 % slower, none for
    // `hold` tokens, then another try, each next pause twice as long. The replies are the same either way. MG_D2_HOLD=0: drafts always
    int off_hold = env("MG_D2_HOLD") ? std::atoi(env("MG_D2_HOLD")) : 48, off = 0, hold = 0, tried = 0;
    double p_ms = 0, p_tok = 0;
    void try_drafts() { tried = 0, p_ms = 4 * tw[1], p_tok = 5; }
    void new_reply() {
        off = 0, hold = off_hold, f_exp = f_got = 0;
        try_drafts();
    }
    void pays(int produced) {
        if (off_hold <= 0) return;
        if (off > 0) {
            off = std::max(0, off - produced);
            return;
        }
        if (last_d <= 0) return;   // (no room for drafts this round)
        p_ms += last_w + last_d - p_ms / 32, p_tok += produced - p_tok / 32;
        if (p_ms > 1.04 * p_tok * tw[1]) {
            off = hold, hold = std::min(2 * hold, 256);
            try_drafts();
        } else if (++tried >= 64) hold = off_hold;
    }
    // the next block's rows (22 Dec): the first guesses of a block of 4 are as good as those of 8 (accepted 1.23 of 3 against 1.24 on 5,004 places)
    // and it takes 4.0 ms, not 5.9. 8 after a block of 4 whose guesses were all offered and all stood, as long as 4 or more pay
    int last_nd = 0;
    double last_cum = 0;   // the chance that the whole block stood
    void rows(int produced) {
        if (!own_rows || last_d <= 0) return;
        R = (R == 4 && last_nd == 3 && (produced == 4 || last_cum > 0.5)) || (R == WMAX && last_nd >= 4) ? WMAX : 4;
    }
    // this reply's own rate (22 Dec): the table's chances of failing, times failures seen / expected in this reply (decaying sums, 6 expected ones
    // to begin with). Code the drafter knows by heart gets more drafts than the table alone would give it, free prose fewer
    double f_exp = 0, f_got = 0;
    double stands(float q) const { return 1 - std::min(1.0, (1 - chance(q)) * std::max(0.625, std::min(1.6, (f_got + 6) / (f_exp + 6)))); }
    void learn(int stood) {
        if (last_d <= 0) return;
        f_exp *= 0.99, f_got *= 0.99;
        for (int i = 0; i < std::min(last_nd, stood + 1); ++i) f_exp += 1 - chance(lastq[(size_t) i]), f_got += i >= stood;
    }
#if MG_P5000
    double r_ms = 49.0, r_tok = 1.5;
#else
    double r_ms = 33, r_tok = 3;
#endif
    static float chance(float q) {   // how often a draft of confidence q stood when all before it did
        static const float x[] = {0.f, 0.17f, 0.256f, 0.352f, 0.451f, 0.549f, 0.649f, 0.752f, 0.842f, 0.912f, 0.956f, 0.982f, 0.995f, 1.f};
        static const float y[] = {0.f, 0.055f, 0.10f, 0.21f, 0.315f, 0.393f, 0.463f, 0.549f, 0.656f, 0.736f, 0.798f, 0.866f, 0.936f, 0.995f};
        int i = 1;
        while (i < 13 && q > x[i]) ++i;
        return y[i - 1] + (y[i] - y[i - 1]) * std::min(1.f, (q - x[i - 1]) / (x[i] - x[i - 1]));
    }
    int inj_lo = 0, inj_hi = 0, top = 0;                             // the context's rows [inj_lo, inj_hi); top: one past the last ring row written
    int pend = 0;                                                    // committed rows (at inj_hi .., features in wfeat[0, pend)) not in the context yet
    int inj = 0;                                                     // of them, what the running window puts into the context first
    float *hx = nullptr, *htv[NC] = {}, *hgate = nullptr;
    int* hti[NC] = {};
    std::vector<uint16_t> A, B;                                      // the selector's codebooks (BF16), in RAM
    double t_draft = 0;
    long rounds = 0, offered = 0;
    bool warned = false;
    std::vector<float> lastq;

    static float bf(uint16_t b) {
        const uint32_t u = (uint32_t) b << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    // rows x N BF16 (a multiple of 32 rows) as f16 in IL32 (8 weights a lane)
    uint4* up_h(Card& K, const q4e::GTensor& t) {
        const int rows = (int) t.ne[1], cols = (int) t.ne[0];
        if (t.type != q4e::G_BF16 || cols != N || rows % 32) throw std::runtime_error("mg: drafter: " + t.name);
        const uint16_t* s = (const uint16_t*) t.data;
        std::vector<__half> h((size_t) rows * cols);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) h[((size_t) (r / 32) * cols * 32) + (size_t) (c / 8) * 256 + (r % 32) * 8 + c % 8] = __float2half(bf(s[(size_t) r * cols + c]));
        uint4* p = (uint4*) dalloc(K, h.size() * 2);
        CK(cudaMemcpy(p, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
        return p;
    }
    void load(int c) {
        Card& K = M.cards[c];
        Dev& d = D[c];
        CK(cudaSetDevice(c));
        const size_t v0 = K.vram;
        const int kv = D2KV * HD;
        for (int il = 0; il < D2L; ++il) {
            Lay& L = d.L[il];
            auto t = [&](const char* n) -> const q4e::GTensor& { return g.t("blk." + std::to_string(il) + "." + n); };
            L.qkv = up_cat(K, {{&t("attn_q.weight"), (int64_t) QC * c, QC}, {&t("attn_k.weight"), (int64_t) kv * c, kv}, {&t("attn_v.weight"), (int64_t) kv * c, kv}});
            L.kv = L.qkv, L.kv.rows = 2 * kv, L.kv.d = L.qkv.d + (size_t) QC * L.qkv.nb * QB;   // IL32: whole groups of 32 rows follow each other
            L.o = up_cols(K, t("attn_output.weight"), NBO * c, NBO);
            L.gu = up_cat(K, {{&t("ffn_gate.weight"), (int64_t) FFC * c, FFC}, {&t("ffn_up.weight"), (int64_t) FFC * c, FFC}});
            L.fd = up_cols(K, t("ffn_down.weight"), NBD * c, NBD);
            L.pa = up_h(K, t("attn_conv_proj.weight")), L.pf = up_h(K, t("ffn_conv_proj.weight"));
            L.an = up_f32(K, t("attn_norm.weight")), L.fn = up_f32(K, t("ffn_norm.weight"));
            L.qn = up_f32(K, t("attn_q_norm.weight")), L.kn = up_f32(K, t("attn_k_norm.weight"));
            L.ab = up_f32(K, t("attn_conv_base")), L.fb = up_f32(K, t("ffn_conv_base"));
            L.K = halloc(K, (size_t) D2RING * kv), L.V = halloc(K, (size_t) D2RING * kv);
        }
        d.fc = up_rows(K, g.t("fc.weight"), (int64_t) N / 2 * c, N / 2);
        if (c == 0) d.sel = up_h(K, g.t("selector_hidden.weight"));
        d.encn = up_f32(K, g.t("enc.output_norm.weight")), d.outn = up_f32(K, g.t("output_norm.weight"));
        d.maskrow = falloc(K, N);
        std::vector<float> m(N);
        deq_q4k_row(M.embd + (size_t) D2MASK * NBN * QB, NBN, m.data());
        CK(cudaMemcpy(d.maskrow, m.data(), N * 4, cudaMemcpyHostToDevice));
        d.lx.xh = (uint4*) dalloc(K, (size_t) WMAX * d.fc.nb * 32 * 16), d.lx.ssn = falloc(K, (size_t) WMAX * d.fc.nb * 8), d.lx.un = falloc(K, WMAX);
#if MG_P5000
        d.lx.xf = falloc(K, (size_t) WMAX * d.fc.nb * QK);
#endif
        const size_t P = PIECE, W = WMAX;
        d.x = falloc(K, P * N), d.xn = falloc(K, P * N), d.cx = falloc(K, W * N), d.dyn = falloc(K, W * D2DYN), d.dynp = falloc(K, W * D2DYN * D2SEG);
        d.qkv = falloc(K, 6 * W * D2QKV), d.o = falloc(K, W * QC), d.gu = falloc(K, 6 * W * 2 * FFC), d.logits = falloc(K, W * VH);
        d.ap = falloc(K, W * D2H * (D2WIN / WT + 3) * APART), d.half = falloc(K, P * N / 2), d.kvb = falloc(K, P * 2 * kv);
        d.tv1 = falloc(K, W * D2TS * D2K), d.tv = falloc(K, W * D2K), d.gate = falloc(K, W * D2R), d.gatep = falloc(K, W * D2R * D2SEG);
        d.ti1 = (int*) falloc(K, W * D2TS * D2K), d.ti = (int*) falloc(K, W * D2K);
        K.wfeat = falloc(K, W * D2FC), K.rfeat = halloc(K, (size_t) M.tmax * D2FC);
        CK(cudaHostAlloc((void**) &htv[c], W * D2K * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc((void**) &hti[c], W * D2K * 4, cudaHostAllocPortable));
        std::fprintf(stderr, "mg: drafter: card %d: %.2f GiB\n", c, (K.vram - v0) / 1073741824.0);
    }
    static constexpr int PIECE = 256;   // rows of a read chunk's features at a time
    Drafter(Model& m, Engine& e, const std::string& path) : M(m), E(e), g(path) {
        if (!g_il) throw std::runtime_error("mg: the drafter needs MG_LR=1");
        if (g.i("dflash.embedding_length") != N || g.i("dflash.block_count") != D2L || g.i("dflash.selector_rank") != D2R)
            throw std::runtime_error("mg: " + path + " is not Muse Glimmer 1.5's DFlash 2 drafter");
        auto book = [&](const char* n) {
            const auto& t = g.t(n);
            if (t.type != q4e::G_BF16 || t.ne[0] != D2R || t.ne[1] != VOCAB) throw std::runtime_error(std::string("mg: drafter: ") + n);
            const uint16_t* p = (const uint16_t*) t.data;
            return std::vector<uint16_t>(p, p + (size_t) D2R * VOCAB);
        };
        A = book("selector_predecessor.weight"), B = book("selector_successor.weight");
        CK(cudaHostAlloc((void**) &hx, N * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc((void**) &hgate, (size_t) WMAX * D2R * 4, cudaHostAllocPortable));
        std::thread t1([&]() { load(1); });
        load(0);
        t1.join();
        own_rows = R <= 0;
        R = own_rows ? 4 : std::max(2, std::min(R, WMAX));
        E.before_window = [this](int c) {
            if (inj > 0) inject_window(c, inj_hi, inj);
        };
    }
    // ---- the context
    void kv_of(Card& K, Dev& d, int pos0, int n) {   // d.xn: n rows (window: k_lr; a read's piece: the f16 products from K.xa16)
        const bool win = n <= WMAX;
        for (int il = 0; il < D2L; ++il) {
            Lay& L = d.L[il];
            if (win) E.lr<0>(K, Engine::D2KVK, L.kv, d.xn, N, n, d.kvb, 2 * D2KV * HD);
            else gemm_q4k(L.kv.d, L.kv.rows, L.kv.nb, K.xa16, n, d.kvb, 2 * D2KV * HD, K.st);
            if (win) k_d2_heads<SG_D2KV><<<dim3(D2KV, n), HD, 0, K.st>>>(d.kvb, 2 * D2KV * HD, 0, L.qn, L.kn, pos0, THETA, L.K, L.V, (size_t) n * 2 * D2KV * HD);
            else k_d2_heads<1><<<dim3(D2KV, n), HD, 0, K.st>>>(d.kvb, 2 * D2KV * HD, 0, L.qn, L.kn, pos0, THETA, L.K, L.V);
        }
    }
    static constexpr float THETA = 500000.f;
    template <int NSEG>
    void joinp(Card& K, int T, const float* dy, const float* b, float* x, const float* wn, float* xn) {
        const size_t ss = (size_t) T * N;
        const unsigned k = K.jk++;
        if (E.xw == 4) k_d2_joinp<4, NSEG><<<T, 1024, 0, K.st>>>(K.part, ss, K.XF, K.X, k, K.c, dy, b, x, wn, xn);
        else if (E.xw == 2) k_d2_joinp<2, NSEG><<<T, 1024, 0, K.st>>>(K.part, ss, K.XF, K.X, k, K.c, dy, b, x, wn, xn);
        else k_d2_joinp<1, NSEG><<<T, 1024, 0, K.st>>>(K.part, ss, K.XF, K.X, k, K.c, dy, b, x, wn, xn);
    }
    void inject_window(int c, int pos0, int n) {
        Card& K = M.cards[c];
        Dev& d = D[c];
#if MG_P5000
        k_lrprep5<0, D2FC / QK><<<n, 1024, 0, K.st>>>(K.wfeat, D2FC, d.fc.nb, d.lx);
#else
        k_lrprep<0, D2FC / QK><<<n, 1024, 0, K.st>>>(K.wfeat, D2FC, d.fc.nb, d.lx);
#endif
        E.lr_T(K, Engine::D2FCK, d.fc, d.lx, n, d.half, N / 2);
        k_d2_half<<<cdiv(n * N, 256), 256, 0, K.st>>>(d.half, n, c, K.part, E.seg[Engine::D2FCK], (size_t) n * (N / 2));
        joinp<1>(K, n, nullptr, nullptr, d.x, d.encn, d.xn);
        kv_of(K, d, pos0, n);
    }
    // the last read chunk's rows [r0, T) (features in K.rfeat), the chunk at pos0
    void inject_chunk(int c, int pos0, int r0, int T) {
        Card& K = M.cards[c];
        Dev& d = D[c];
        CK(cudaSetDevice(c));
        for (int a = r0; a < T; a += PIECE) {
            const int n = std::min(PIECE, T - a);
            gemm_q4k(d.fc.d, d.fc.rows, d.fc.nb, K.rfeat + (size_t) a * D2FC, n, d.half, N / 2, K.st);
            k_d2_half<<<cdiv(n * N, 256), 256, 0, K.st>>>(d.half, n, c, K.part);
            k_d2_join<<<n, 1024, 0, K.st>>>(K.part, K.X, K.jk++, c, nullptr, nullptr, d.x, d.encn, d.xn);
            k_rms_t<<<n, 1024, 0, K.st>>>(d.x, d.encn, nullptr, K.xa16, N, EPS);
            kv_of(K, d, pos0 + a, n);
        }
        CK(cudaStreamSynchronize(K.st));
    }
    void injected(int a, int b) {   // rows [a, b) are now in the context
        if (a != inj_hi) inj_lo = a;
        inj_hi = b, top = std::max(top, b);
        inj_lo = std::max(inj_lo, top - D2RING);
    }
    // a read chunk of T tokens at pos0, the read ends at end: only what a later draft can see
    void after_chunk(int pos0, int T, int end) {
        flush();
        const int from = std::max(pos0, end - D2RING + 2 * WMAX), r0 = from - pos0;
        if (r0 >= T) return;
        g_pool.both([&](int c) { inject_chunk(c, pos0, r0, T); });
        injected(from, pos0 + T);
    }
    void before(int pos0, int T) {   // a window of T tokens at pos0: its features go behind the waiting rows; when they do not fit, those go into the context first
        inj = pend + T > WMAX || inj_hi + pend != pos0 ? pend : 0;
        E.wfrow = pend - inj;
    }
    void after() {   // the window is through
        if (inj > 0) done_pend();
        inj = 0;
    }
    void wrote(int pos0, int n) {   // the first n rows of the window at pos0 stay
        if (inj_hi + pend != pos0) inj_lo = inj_hi = pos0;   // (then none waits)
        pend += n;
    }
    void committed(int pos0, int n) {
        round_done(n);
        wrote(pos0, n);
    }
    void rewound(int p) {
        flush();
        if (p < inj_hi) inj_hi = p;
        if (inj_lo > inj_hi) inj_lo = inj_hi;
        if (p == 0) inj_lo = inj_hi = top = 0;
    }
    void flush() {
        if (pend <= 0) return;
        g_pool.both([&](int c) {
            CK(cudaSetDevice(c));
            inject_window(c, inj_hi, pend);
            CK(cudaStreamSynchronize(M.cards[c].st));
        });
        done_pend();
    }
    void done_pend() {
        if (pend > 0) injected(inj_hi, inj_hi + pend);
        pend = 0;
    }
    // ---- the block of R rows at P (the anchor's embedding in hx)
    template <class F> static void hmvT(int T, F f) {
        switch (T) {
            case 1: f(std::integral_constant<int, 1>()); break;
            case 2: f(std::integral_constant<int, 2>()); break;
            case 3: f(std::integral_constant<int, 3>()); break;
            case 4: f(std::integral_constant<int, 4>()); break;
            case 5: f(std::integral_constant<int, 5>()); break;
            case 6: f(std::integral_constant<int, 6>()); break;
            case 7: f(std::integral_constant<int, 7>()); break;
            default: f(std::integral_constant<int, 8>()); break;
        }
    }
    void hmvp(Card& K, const uint4* W, int rows, const float* x, int T, float* p) {   // p: D2SEG column parts
#if MG_P5000
        hmvT(T, [&](auto n) { k_d2_hmv5<decltype(n)::value><<<dim3(rows / 32, D2SEG), 32, 0, K.st>>>(W, rows, x, p); });
#else
        hmvT(T, [&](auto n) { k_d2_hmv<decltype(n)::value><<<dim3(rows / 32, D2SEG), 32, 0, K.st>>>(W, rows, x, p); });
#endif
    }
    void hmv(Card& K, const uint4* W, int rows, const float* x, int T, float* p, float* y) {
        hmvp(K, W, rows, x, T, p);
        k_d2_seg<<<cdiv(rows * T, 256), 256, 0, K.st>>>(p, rows, T, y);
    }
    void block(int c, int P) {
        Card& K = M.cards[c];
        Dev& d = D[c];
        CK(cudaMemcpyAsync(d.x, hx, N * 4, cudaMemcpyHostToDevice, K.st));
        k_d2_mask<<<cdiv((R - 1) * N, 256), 256, 0, K.st>>>(d.maskrow, R, d.x);
        const int lo = std::max({P - (D2WIN - 1), inj_lo, 0}), zb = lo / WT, S = (P + R - 1) / WT - zb + 1;
        const dim3 ag(S, 8);
        const float scale = 1.f / sqrtf((float) HD);
        k_rms_t<<<R, 1024, 0, K.st>>>(d.x, d.L[0].an, d.xn, nullptr, N, EPS);
        for (int il = 0; il < D2L; ++il) {
            Lay& L = d.L[il];
            hmvp(K, L.pa, D2DYN, d.xn, R, d.dynp);
#if MG_P5000
            k_d2_convp5<<<R, 1024, 0, K.st>>>(d.xn, d.dynp, R, L.ab, d.dyn, K.lx);
#else
            k_d2_convp<<<R, 1024, 0, K.st>>>(d.xn, d.dynp, R, L.ab, d.dyn, K.lx);
#endif
            E.lr_T(K, Engine::QKV, L.qkv, K.lx, R, d.qkv, D2QKV);
            k_d2_heads<SG_QKV><<<dim3(D2H + D2KV, R), HD, 0, K.st>>>(d.qkv, D2QKV, D2H, L.qn, L.kn, P, THETA, L.K, L.V, (size_t) R * D2QKV);
#if MG_P5000
            if (R > 4) k_wattn5<8, 2, true><<<ag, WT, 0, K.st>>>(d.qkv, D2QKV, 0, R, L.K, L.V, D2RING, P, D2WIN, zb, 1, S, scale, d.ap, inj_lo);
            else k_wattn5<4, 2, true><<<ag, WT, 0, K.st>>>(d.qkv, D2QKV, 0, R, L.K, L.V, D2RING, P, D2WIN, zb, 1, S, scale, d.ap, inj_lo);
#else
            if (R > 4) k_wattn<8, 2, true><<<ag, WT, 0, K.st>>>(d.qkv, D2QKV, 0, R, L.K, L.V, D2RING, P, D2WIN, zb, 1, S, scale, d.ap, inj_lo);
            else k_wattn<4, 2, true><<<ag, WT, 0, K.st>>>(d.qkv, D2QKV, 0, R, L.K, L.V, D2RING, P, D2WIN, zb, 1, S, scale, d.ap, inj_lo);
#endif
            k_attn_comb<<<dim3(R, D2H), HD, 0, K.st>>>(d.ap, S, nullptr, 0, d.o, nullptr);
            E.lr<0>(K, Engine::WO, L.o, d.o, QC, R, K.part, N);
            joinp<SG_O>(K, R, d.dyn, L.ab + 2 * N, d.x, L.fn, d.xn);
            hmvp(K, L.pf, D2DYN, d.xn, R, d.dynp);
#if MG_P5000
            k_d2_convp5<<<R, 1024, 0, K.st>>>(d.xn, d.dynp, R, L.fb, d.dyn, K.lx);
#else
            k_d2_convp<<<R, 1024, 0, K.st>>>(d.xn, d.dynp, R, L.fb, d.dyn, K.lx);
#endif
            E.lr_T(K, Engine::GU, L.gu, K.lx, R, d.gu, 2 * FFC);
            E.lr<1>(K, Engine::WD, L.fd, d.gu, 2 * FFC, R, K.part, N);
            joinp<SG_D>(K, R, d.dyn, L.fb + 2 * N, d.x, il + 1 < D2L ? d.L[il + 1].an : d.outn, d.xn);
        }
        const float* hid = d.xn + N;
        const int n = R - 1, span = cdiv(VH, D2TS);
        E.lr<0>(K, Engine::HEAD, K.out, hid, N, n, d.logits, VH);
        k_d2_top16<<<dim3(n, D2TS), 128, 0, K.st>>>(d.logits, nullptr, VH, VH, span, c * VH, d.tv1, d.ti1);
        k_d2_top16<<<dim3(n, 1), 128, 0, K.st>>>(d.tv1, d.ti1, D2TS * D2K, D2TS * D2K, D2TS * D2K, 0, d.tv, d.ti);
        CK(cudaMemcpyAsync(htv[c], d.tv, (size_t) n * D2K * 4, cudaMemcpyDeviceToHost, K.st));
        CK(cudaMemcpyAsync(hti[c], d.ti, (size_t) n * D2K * 4, cudaMemcpyDeviceToHost, K.st));
        if (c == 0) {
            hmv(K, d.sel, D2R, hid, n, d.gatep, d.gate);
            CK(cudaMemcpyAsync(hgate, d.gate, (size_t) n * D2R * 4, cudaMemcpyDeviceToHost, K.st));
        }
    }
    // up to k drafts after the anchor (the pending token at P)
    int draft(int anchor, int P, int k, int* out) {
        if (k <= 0 || P + R > M.ctx || inj_hi + pend != P || (off > 0 && !all)) return 0;
        const double t0 = now_s();
        k = std::min(k, R - 1);
        deq_q4k_row(M.embd + (size_t) anchor * NBN * QB, NBN, hx);
        const int p0 = inj_hi, n = pend;
        if (n > 0) done_pend();
        g_pool.both([&](int c) {
            CK(cudaSetDevice(c));
            if (n > 0) inject_window(c, p0, n);
            block(c, P);
            CK(cudaStreamSynchronize(M.cards[c].st));
        });
        top = std::max(top, P + R);
        int prev = anchor, nd = 0;
        lastq.clear();
        for (int e = 0; e < k; ++e) {
            float u[D2K], s[D2K], ag[D2R];
            int id[D2K];
            const float *v0 = htv[0] + e * D2K, *v1 = htv[1] + e * D2K;
            const int *i0 = hti[0] + e * D2K, *i1 = hti[1] + e * D2K;
            for (int j = 0, a = 0, b = 0; j < D2K; ++j) {
                const bool first = b >= D2K || (a < D2K && v0[a] >= v1[b]);
                u[j] = first ? v0[a] : v1[b];
                id[j] = first ? i0[a++] : i1[b++];
            }
            const uint16_t* ar = A.data() + (size_t) prev * D2R;
            for (int r = 0; r < D2R; ++r) ag[r] = bf(ar[r]) * hgate[(size_t) e * D2R + r];
            int best = 0;
            if (id[0] < 0 || id[D2K - 1] < 0 || !(u[0] == u[0])) {   // logits that are no numbers: no drafts, the window goes on alone
                if (!warned) std::fprintf(stderr, "mg: the drafter gave no valid logits at position %d\n", P), warned = true;
                break;
            }
            for (int j = 0; j < D2K; ++j) {
                const uint16_t* br = B.data() + (size_t) id[j] * D2R;
                float a = 0.f;
                for (int r = 0; r < D2R; ++r) a += ag[r] * bf(br[r]);
                s[j] = u[j] + a;
                if (s[j] > s[best]) best = j;
            }
            float tot = 0.f;
            for (int j = 0; j < D2K; ++j) tot += expf(s[j] - s[best]);
            const float q = 1.f / tot;
            if (!all && q < qmin) break;
            lastq.push_back(q);
            prev = id[best];
            out[nd++] = prev;
        }
        if (!all && qmin <= 0.f) {
            double exp = 1, best = tok_ms - tw[1];
            int bn = 0;
            last_cum = 1;
            for (int i = 0; i < nd; ++i) {
                last_cum *= stands(lastq[(size_t) i]), exp += last_cum;
                const double v = exp * tok_ms - tw[i + 2];
                if (v > best) best = v, bn = i + 1;
            }
            nd = bn;
        }
        last_d = (now_s() - t0) * 1e3, last_nd = nd;
        t_draft += now_s() - t0;
        ++rounds, offered += nd;
        return nd;
    }
};
