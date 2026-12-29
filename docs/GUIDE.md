# Scream P100: the full guide

[← back to the README](../README.md) · Everything about the port in one place: numbers, each model, install by hand, switches, other machines, limits.

This guide is about `strata-split-2`, our P100 port of **[Strata](https://github.com/Niko1221/Strata)**'s split engine and the one this
project started with. The engines we wrote later have guides of their own: **q4e**, Qwen4-35B-A3B's
default engine (one chat at a time or four at once), [Q4E.md](Q4E.md); `ink2` for Inkling 2 Mini, [INKLING2.md](INKLING2.md);
`mg` for Muse Glimmer 1.5, [engine-mg/README.md](../engine-mg/README.md); `m5n` for Mistral 5 Nano,
[engine-m5n/README.md](../engine-m5n/README.md); `ds4` for DeepSeek V4 Flash and V4.1 Flash, a test build,
[engine-ds4/README.md](../engine-ds4/README.md); and, new since 24 Dec 2026, `hy41` for Tencent's Hy4.1 flash, a test build,
[engine-hy41/README.md](../engine-hy41/README.md).

![Flash-Next 125B on two Tesla P100, on strata-split-2: 67 tok/s writing with IQ3_S, 111 to 116 on code edits, 1,012 reading a 39k prompt; UD-Q4_K_XL at 56 and 958, Edge0-145B at 55 and 691](flashnext-1225.jpg)

## Qwen3.8-Flash-Next on two Tesla P100

This is a port of Strata's all-cards split engine (`strata-split-2`) to the NVIDIA Tesla P100 (Pascal, sm_60). It runs
**Qwen3.8-Flash-Next** on **two P100 16 GB** cards with MTP drafting and pictures, from either of two GGUF files, and
since 15 Nov 2026 **Edge0-145B**, Flash-Next with its experts in a latent space. On our server (two P100 16 GB, **each on
its own PCIe 3.0 x16 link**; with x8 or Gen2 links expect less, see "Other machines"), with this repository's
benchmark (see "Our numbers"; the UD-Q4_K_XL rows are our own test chain with 18 Nov's switch and settings):

| Model file and profile | Context | RAM | Fresh writing | Edits (py / md) | Reading 38,862 tokens |
|---|---:|---|---:|---:|---:|
| ISTA-DASLab's GSQ-RCO **IQ3_S** (`setup.sh DATA`) | 524,288 | 96 GB | 66.5 tok/s | 110.7 / 115.8 | 1,012 tok/s |
| the same in the **64 GB mode** (`setup.sh DATA --ram 64`) | 262,144 | 64 GB | 63.8 | 93.6 / 99.2 | 807 |
| Unsloth's **UD-Q4_K_XL** (`setup.sh DATA --model q4_k_xl`) ² | 524,288 | 96 GB | 52.3 | 60.2 / 63.6 | 963 ³ |
| the same in its **64 GB mode** (`--model q4_k_xl --ram 64`) ² | 524,288 | 64 GB | 37.6 | 38.9 / 42.8 | 429 ³ |
| UD-Q4_K_XL with the **Coder**'s experts, λ 0 (`--model q4_k_xl --coder`) ⁴ | 524,288 | 96 GB | 59.3 | 100.6 / 91.8 | 802 ³ |
| the same in the **32 GB mode** (`--model q4_k_xl --coder --ram 32`) ⁴ | 524,288 | 32 GB | 50.1 | 73.6 / 63.4 | 987 ³ |
| Edge0's **Edge0-145B NVFP4** (`setup.sh DATA --model edge0`) | 524,288 | 96 GB | 55.0 | 96.6 / 98.9 | 691 |
| ⚠️ the **fast UD-Q4_K_XL**, lossy (`--model q4_k_xl --fast`) ² | 524,288 | 96 GB | 73.9 | 125.1 / 126.4 | 1,007 ³ |
| ⚠️ the same in the **32 GB mode** (`--model q4_k_xl --fast --ram 32`) ² | 524,288 | 32 GB | 67.1 | 118.5 / 120.2 | 754 ³ |

² Our own test chain on 18-19 Nov, not this benchmark (see "Fast UD-Q4_K_XL", "32 GB of RAM" and "UD-Q4_K_XL on 64 GB",
whose read waits for our disk); the two lossy profiles word answers differently from the exact one. The benchmark's UD-Q4_K_XL run of 16 Nov, before 18 Nov's switch:
50.9, 62.5 / 63.7 and 795. ³ 36,424 tokens on a freshly loaded engine; the benchmark empties the page cache first and
its read waits for the disk, our chain does not (see "Unsloth's UD-Q4_K_XL"). ⁴ Our own test chain on 21 Nov, both in
the same window: the Coder is a different, smaller model than the full one (see "Coder"); its 32 GB mode answers as
it does with 96 GB, bit for bit (see "32 GB of RAM").

> **Built for these files, on Tesla P100 cards.** Files with other expert types (Q6_K, Q3_K, Q2_K, ...) do not use
> this port's P100 kernels and run slower than Strata itself, or not at all (see "Known limitations"). On other cards,
> or with other files, use [Strata](https://github.com/Niko1221/Strata). IQ3_S is the faster of the two Flash-Next files:
> UD-Q4_K_XL is the larger quantization (72 GiB of experts against 49), so fewer of its experts fit on the cards, edits
> wait for PCIe, and 96 GB of RAM is tight for it (see "Unsloth's UD-Q4_K_XL"). Edge0-145B is a different model: it writes
> faster than UD-Q4_K_XL and slower than IQ3_S, and reads prompts slower than both; its authors report it a little better
> at agentic coding, and in our tests it is clearly weaker in a smaller language (see "Edge0-145B").

**Coder** (`setup.sh DATA --coder`, either file): the router picks only from the half of the experts that ISTA-DASLab's
Coder release keeps. On our server fresh writing and code edits ran 9-11 % faster on IQ3_S, and code edits 43 % faster
on UD-Q4_K_XL. But it is a different, smaller model: it is worse outside code, and in our tests it ignored an
instruction given in another language (see "Coder"). With UD-Q4_K_XL it also runs on **32 GB of RAM**, with the same answers as
with 96 GB (`--model q4_k_xl --coder --ram 32`, see "32 GB of RAM").

The engine is one executable. [Strata](https://github.com/Niko1221/Strata)'s Python server (v0.2.9) drives it and gives
you the OpenAI-compatible API, the tokenizer and the chat template. This repository holds the engine's sources
as our Edge0 production build was built from them (`e56c3f60` since 17 Nov 2026, with prompt-path jobs of 96 rows as
`build.sh` builds them; `f6088fde` with 64 rows before): our Coder build (`40ef6d53`, our UD-Q4_K_XL production engine
of 13 Nov plus the Coder switch, which when off gives our IQ3_S production engine's bits) plus Edge0's latent experts,
which when off give our UD-Q4_K_XL production engine's bits (see "Our numbers"). The one difference from those sources,
since 18 Nov 2026, is a switch, `FNX_MTP_NORM_STREAMS`, which only the UD-Q4_K_XL profiles set: our UD-Q4_K_XL
production engine since that day (`f28228d1`) is the sources of the one before it (`6ccc87af`) with the same change, not
these sources. Unset, the engine makes the same calls as before (see "Unsloth's UD-Q4_K_XL" and "Known limitations").
The low-RAM modes of 19 Nov 2026 (see "32 GB of RAM" and "UD-Q4_K_XL on 64 GB") have an engine of their own: `bash
build.sh --32g` builds `build-32g/split/strata-split-2` from a copy of these sources with `engine-32g/`'s four patches
applied (our build of them, `3d1c17ba`, is what we measured), so these sources and the engine every other profile runs
are not touched by it.
The repository also has the build, run configs for each model, and the benchmark we measure with. The models are not
included: you download them yourself (see "Prepare the model files").

- What is ours and what is Strata's: [NOTICE.md](../NOTICE.md), file by file in [docs/PROVENANCE.md](PROVENANCE.md),
  every change in [docs/upstream-v0.2.10.diff](upstream-v0.2.10.diff).
- Engine switches: [docs/SWITCHES.md](SWITCHES.md). How the port came about: [docs/HISTORY.md](HISTORY.md).

### Two Quadro P5000 16 GB

The same sources also build for **two Quadro P5000 16 GB** (Pascal GP104, sm_61). The cards have the P100's 16 GB and its
integer dot products — DP4A is a hardware instruction on sm_61, which the `hc` read and the attention kernels' int8 dots
take — but 20 SMs in place of 56, 288 GB/s in place of 732, and **FP16 arithmetic at 1/64 of FP32** instead of twice it.
The P100 kernels that multiply f16 tiles and f16 rows are therefore the wrong tool for the prompt path and for decode, and
those two paths change:

```bash
CUDA=/path/to/cuda-12.4 bash build.sh --p5000   # build-p5000/split/strata-split-2
bash setup.sh DATA --p5000 --gpu 0,1            # the IQ3_S model, the default 96 GB mode only
bash run.sh DATA
```

`setup.sh --p5000` is the IQ3_S file in the default 96 GB mode (no `--ram`, `--coder`, `--fast`, `--cpu-experts` or
`--pictures-gpu`), and the build is sm_61 only: it does not run on P100 (sm_60) or M40 (sm_52) cards, and those builds
do not run on P5000s. `CUDA=` needs a CUDA 12.x toolkit: 12.0 does not compile this engine, and `scripts/toolchain.sh`
picks the host compiler to match (12.0–12.3 g++-12, 12.4–12.7 g++-13, 12.8+ g++-14; `HOSTCXX` overrides).

- **Prompt-path experts.** `engine/src/p5000_pf_gemm.cuh` (new; `FNX_P5000_PF` on by default in an sm_61 build) replaces
  the f16 tiles of `k_gemm4_job` with an f32 tile GEMM, the design of the M40 port (`m40_pf_gemm.cuh` on `origin/m40-2x`):
  a block is 128 rows of the expert by 96, 48 or 16 tokens of a job, each thread decodes its row's 32-value run straight
  to f32 (the scale times the grid value is exact in f32) and the token values go to f32 once per block in shared memory;
  the sums are f32 FMAs in k order, so the same result from run to run. It handles IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL,
  IQ4_XS, Q4_0, Q2_0, Q4_K, Q5_K and Q6_KH half blocks; an expert of any other type stays on the P100's f16 kernel, silently
  unless `FNX_P5000_LOG=1` (which says each path and type once). The weights are not rounded to f16 first like the P100's,
  and f32 sums round differently from f16 ones: a P5000 answer is the P100 release's at rounding level — the bar the M40
  build was held to (see "Exact and lossy") — not bit for bit. `FNX_P5000_PF=0` (separate from `FNX_P5000_ROWS`) puts
  the f16 expert kernel back, much slower here; the dense prompt products stay f32 on sm_61 either way.
- **Decode-path experts.** `engine/src/p5000_rows.cuh` (new; `FNX_P5000_ROWS` on by default in an sm_61 build) is the
  decode counterpart, a port of the M40's `m40_moe_rows.cuh` adapted to this engine's f16 activation rows: a lane owns a
  row of the expert and the job's tokens, the rows are converted to f32 once into shared memory a group at a time, and
  each weight run is decoded straight to f32 (the grids' bytes and a scale, as ggml's `dequantize_row_*`). It handles the
  same types as the prompt path; Q4_K, Q5_K, Q6_KH and IQ4_XS decode their weights to f32 per value, the other types
  multiply the grid's small integers in f32 and apply the run's scale once, and any other type stays on the P100's f16
  row kernel (silently unless `FNX_P5000_LOG=1`). A token costs f32 FMAs instead of half2 ones and the weights are not
  rounded to f16, so its rounding differs from the f16 path: not bit-exact (`FNX_P5000_PF=0 FNX_P5000_ROWS=0` is the f16
  reference path, still f32 in the dense prompt products). `FNX_P5000_ROWS=0` (separate from `FNX_P5000_PF`) puts the
  P100's f16 row kernel back (much slower here). The gate|up and down rows of a window spread lanes over a row's
  chunks (`FNX_P5000_LPR`, default 5; 1 off): a row a lane would give 640 rows five blocks, too few warps to hide the
  loads. A row whose chunks do not divide by 5 but do divide by 8, 4 or 2 — Qwen4-35B-A3B's gate|up rows, 2,048 values,
  eight chunks of 256, and a card's down row, 256 values, two chunks of 128 — takes that many lanes instead of one,
  one chunk a lane, and lane 0 adds the parts in chunk order. Each lane rounds its own chunk before the add, so a split
  row's sum is not the single-lane kernel's bit for bit, and at temperature 0 the text can differ from one load to the
  next: the draft length comes from measured round times (`FNX_DRAFT_COST_LIVE`, on by default), so the window sizes a
  load runs are not the next load's. The window's shared memory caps the lane count (a GP100/GP102
  block gets 48 KB): an eight-token window runs 4 lanes, a 12- or 16-token one falls back to the single-lane kernel,
  and a two-chunk row splits only up to eight rows.
- **Opt-in DP4A decode experts (`FNX_P5000_DP4A=1|2`, default 0).** The decode row kernel's table types (IQ2_XXS, IQ2_S,
  IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q4_0, Q2_0) quantize each lane's 16 activations to int8 with an f32 scale and use native
  sm_61 DP4A (4 byte products an instruction); Q4_K, Q5_K and Q6_KH stay on the f32 row kernel at `=1`. `=2` adds Q4_K,
  Q5_K and Q6_KH to the DP4A row kernel (IQ2_S is already in the table list). It is lossy
  against the f32 activations (`FNX_P5000_ROWS` default stays exact f32). `=1` on the IQ3_S profile: fresh 49.4 tok/s
  against 45.5 (+8.6 %), edit py 71.0 against 56.9 (+24.8 %), edit md 72.45 against 58.8 (+23.2 %), long read within noise,
  writing after it 45.1 against 42.5. A standalone check over all eight table types (T = 1..16, partial groups, L = 5 and
  10) gives the f32 row kernel's bits with exact-q activations (IQ4_XS within 1.6e-7) and at most 0.86 % relative error
  with random activations; on eight greedy 48-token answers the text is the same on six, differs only in the last token
  at the length cap on one, and changes one word after five tokens on the other. `=2` standalone check on Q4_K/Q5_K/Q6_KH:
  relative rms 3.4e-3-4.8e-3, T=4 rows 1.41-2.79x and T=1 rows 1.28-1.87x faster than f32; mode 1 leaves those types on
  f32 with 0 error, and unset/0 is the exact f32 path.
- **Opt-in DP4A prompt experts (`FNX_P5000_PF_DP4A=1|2`, default 0).** A separate switch for the prompt path
  (`engine/src/p5000_pf_gemm.cuh`): at `=1`, IQ2_XXS, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q4_0 and Q2_0 stage the tokens'
  32-value runs as q8 words and dot them against the row's 8 signed grid words with native DP4A; IQ2_S (two half-run
  scales) and Q4_K/Q5_K/Q6_KH stay on the f32 prompt kernel. `=2` also routes IQ2_S, Q4_K, Q5_K and Q6_KH through DP4A.
  It is lossy against the f32 activations. `=1` on the IQ3_S profile rises the long read from 462.3 to 501.4 tok/s
  (+8.4 %); fresh writing and edits are unchanged within noise. First-token logits agree with the f32 build on six of
  eight test prompts, and on the other two give KL 5.4e-4 and 1.1e-3 with the same argmax in 8 of 8; greedy 48-token
  answers are the same text on 7 of 8. `=2` standalone check with 8 concurrent prompt jobs on the realistic 640 x 2560
  and 1280 x 640 shapes: relative rms 3.6e-3-4.0e-3, speed-up 1.10/1.07x (IQ2_S), 1.17/1.14x (Q4_K), 1.18/1.15x (Q5_K)
  and 1.13/1.11x (Q6_KH) over f32; mode 1 leaves those four types on f32 with 0 error. The two DP4A switches are
  independent.
- **Opt-in DP4A dense prompt products (`FNX_P5000_DENSE_DP4A=1`, default off).** The sm_61 dense Q8_0 prompt products
  (`engine/src/p5000_dense.cuh`, the shared expert, the dense layers and the routing/hc matrices) can quantize the
  activations once per call to int8 (f32 scale per 32 values, padded rows zeroed in the prefill workspace) and run the
  native DP4A tile kernel (`k_q8s_dp4a`, 64 x 256 tiles or 64 x 128 for short chunks). It is **lossy** against the exact
  f32 dense path, which stays the default; when the workspace capacity is too small the call falls back to the f32 tile
  kernel. Standalone checks give relative rms 3.7e-3-3.8e-3 (1.7e-7 with exact-q activations), and the kernel alone
  reaches 16 TMAC/s (32 TOPS) against 8 TFLOP/s f32. On the IQ3_S model, a 10,509-token read rises from 511.4 to 676.5
  tok/s (+32 %); a short prompt is unchanged (1,277.3 against 1,274.8 ms), generation 38.5 against 41.4 tok/s (within
  variance), and VRAM use is unchanged. `FNX_P5000_DENSE=0` still selects the expand + SGEMM path. The `FNX_P5000_*`
  switches follow the port's naming: they are compiled into every sm_61 build (the target of `--p5000`), not selected by
  card model, so `FNX_P5000_DENSE` is on in any `FNX_ARCH == 61` build (GP102/GP104 cards share the f32-only rate).
- **Everything else stays the P100's kernels.** The attention (prompt, and decode with the profile's `FNX_P100_ATTN_DEC=1`)
  and the dense matrices run the f32/int8 P100 kernels on any sm < 70 build. The sm_60 kernels and the P100 build's bits
  are unchanged: `--p5000` adds sm_61 paths instead of editing the sm_60 ones.
- **The prompt path's dense products are f32.** The P100 profile sets `FNX_PF_F16ACC=1`, which makes cuBLAS run the
  dense prompts' GEMMs with `CUBLAS_COMPUTE_16F`; on GP104 half2 is 1/64 of f32, and that alone took a 1,361-token read
  to 57.8 s (25 tok/s). The sm_61 engine ignores the switch (it logs that it did) and runs the dense products in f32:
  by default a direct Q8_0 tile kernel (`engine/src/p5000_dense.cuh`) decodes the weights straight into f32 shared tiles
  and multiplies against the f16/f32 activations, with per-call fallback to dequantizing slices of the weights and
  calling cuBLAS SGEMM (`pf_sgemm32`). `FNX_P5000_DENSE=0` puts the expand + SGEMM path back. The tile sums are in f32
  in ascending k order, so the result is rounding-level equal to the old path, not bit-identical; on the IQ3_S model the
  long read rises from 463.4 to 484.3 tok/s (+4.5 %) with fresh and edits within noise. `profile/fill_profile.py
  --p5000` writes `FNX_PF_F16ACC=0` so the profile says what runs.
- **`--lookup 3` and `FNX_READ_WINDOWS=32`** (P100: 15 and 144). As on the M40, whose cards have the same f16 arithmetic,
  a verify window over four rows costs more per token than it pays: the f32 row kernels' fast form is the five-lanes-a-row
  gate|up for up to 4 rows, and `--lookup 3` keeps lookup windows at four rows. Edits with 15: 39.5 / 38.8 tok/s; with 3:
  58.9 / 60.9. (On two P40s with Qwen4-35B-A3B it is the other way round: 15 and 144 wrote 95.6 tok/s against 93.0,
  [#62](https://github.com/Megla123/Scream-P100/issues/62).) `FNX_READ_WINDOWS=32` sends prompts over 32 rows through the
  prompt path, whose f32 GEMMs are several times faster per token than the row kernels. `setup.sh --p5000` writes both; the other builds keep the P100's values.

**mdh-technics's numbers** (measured by mdh-technics on two Quadro P5000 16 GB, 96 GB of RAM; this folder's sources, one
freshly loaded engine, `bench/bench.py` through Strata v0.2.9's server at `FNX_ROUTE_PRIOR=0`; the P100 columns are
"Our numbers" below, same tests):

| Test | 2 x P5000 | 2 x P100 |
|---|---:|---:|
| Fresh writing: 12 new prompts, 300 tokens each (tok/s) | 46.9 | 66.5 |
| Edit: `tools/collect_profile_traces.py`, 1,197 tokens (tok/s) | 58.9 | 110.7 |
| Edit: 5,000 characters of `docs/SECOND_GPU.md`, 1,228 tokens (tok/s) | 60.9 | 115.8 |
| Cold read of 38,862 tokens (tok/s) | 487.5 | 1,012 |
| Writing right after that read (tok/s) | 44.4 | 61.5 |
| New messages: 2,029 / 3,586 / 5,259 / 7,142 / 11,081 / 14,212 / 20,243 tokens (tok/s) | 416 / 450 / 453 / 428 / 467 / 457 / 460 | 729 / 854 / 900 / 842 / 1,000 / 927 / 961 |
| Load, until the server reports loaded | 481 s (29 GiB of experts read into RAM) | 308 s |

The P5000 build is not the P100 build's bits: its f32 paths round differently from the f16 ones. Four prompts were run
through both this engine and the same engine with the f16 expert kernels forced on (`FNX_P5000_ROWS=0 FNX_P5000_PF=0`):
two completions were byte for byte the same, and the other two differed only in the reasoning's wording and ended with
the same final answer; a wider 12-prompt set agreed on the first 16 tokens in all 12. That is the M40 build's bar (see
"Exact and lossy"): the same tokens at rounding level, not the same bits. Even `FNX_P5000_PF=0 FNX_P5000_ROWS=0` is not
the P100 release's bits, because the dense prompt products stay f32 on sm_61 (`FNX_PF_F16ACC` is ignored).

Both switches are worth leaving on, and each acts on its own path. On the IQ3_S model (101-token prompt, 64 generated,
`FNX_P5000_LOG=1`): both on took 1,582 ms for the prompt and 1,450 ms for the decode (44.1 tok/s); with
`FNX_P5000_PF=0` the decode stayed at 1,512 ms but the prompt took 9,802 ms; with `FNX_P5000_ROWS=0` the prompt stayed
at 1,726 ms but the decode took 3,497 ms (18.3 tok/s); both off took 9,273 ms and 3,251 ms. On Qwen4-35B-A3B's
geometry (71-token prompt, 64 generated) its Q4_K, Q5_K and Q6_KH experts ran on the same kernels with no fallback log:
842 ms prompt (84.3 tok/s) and 803 ms decode (79.7 tok/s). The four added types cost the IQ3_S path nothing measurable:
old HEAD against this tree's `p5000_rows.cuh` on Qwen4's two per-card geometries (N=256, K=2048 and N=2048, K=256;
64 experts; T=1..16), six alternating runs each, per-case medians differed from −0.87 % to +0.06 % (largest 0.87 %,
within the 2 % limit).

The cards' 288 GB/s in place of 732 and 20 SMs in place of 56 explain most of the distance (the long read is at 2.1x the
P100's time for 2.5x less bandwidth). The two rewritten paths add no further penalty: the profile's `gu`/`down` (the
routed experts) take about 29 ms of a four-row edit window's 60 ms, and the f32 prompt GEMMs keep a full prompt read
within 2.1x of the P100's.

The other engines have P5000 builds and guides of their own: `q4e` ([Q4E.md](Q4E.md#two-quadro-p5000-16-gb)), `ink2`
([INKLING2-P5000.md](INKLING2-P5000.md)), `mg` ([engine-mg/README.md](../engine-mg/README.md#quadro-p5000-16-gb-sm_61))
and `m5n` ([engine-m5n/README.md](../engine-m5n/README.md#quadro-p5000-16-gb-sm_61)), each built with its own `--p5000`.
Full-model P5000 checks (22 Dec 2026): `mg` KL 0.00093 on 18 tokens and 0.00017 on the last 64 of 3,635 (64/64 top-1),
23-26 tok/s writing and 112-130 tok/s reading 3,635 tokens; `m5n` KL 0.00027-0.00268 (151/152 code, 62/64 at 4,198
tokens), 57.2 tok/s writing and 588 tok/s reading 4,198 tokens in chunks of 2,048. With the 29 Dec P5000 paths
(`mg`: f32 `k_lr5` with q128 and the f32 window/drafter kernels; `m5n`: `M5N_MVS=7`, `M5N_RPW_UP=4`): `mg` writes 27.6
tok/s without the drafter and 32.0 with it after the 18-token prompt, 51.3 tok/s with the drafter after 3,635 tokens
(read ~136 tok/s), bit-identical to `MG_LR=0 MG_WATTN=0`; `m5n` writes 72.0-73.5 tok/s warm one token at a time
(62.2 cold), 77.3 / 69.0 / 62.3 tok/s with MTP T=2/3/4, and reads 4,198 tokens at 670-676 tok/s and 33,584 at 694-708
tok/s, with logits and tokens `cmp`-identical to the old defaults. The opt-in DP4A prompt paths of `q4e`, `mg`, `m5n`
and `ink2` are in [SWITCHES.md](SWITCHES.md#other-engines-p5000-switches) and the engines' guides; all default off and
are lossy.

`ds4` ([engine-ds4/README.md](../engine-ds4/README.md)) and `hy41` ([engine-hy41/README.md](../engine-hy41/README.md))
now also have `--p5000` builds: `engine-ds4/build.sh --p5000` (`MODEL=v41` for V4.1) and `engine-hy41/build.sh --p5000`
build sm_61 with `DS4_P5000=1` / `HY41_P5000=1` into `build-p5000/`, leaving the sm_60 defaults and bits unchanged. Both
ports widen FP16 weights/activations to f32 shared tiles and accumulate in f32, with no DP4A or activation-quantization
switch; `hy41 --p5000` skips the sm_60 sassfix step and compiles its CPU experts for AVX2/FMA/F16C (AVX2 fallback for
hosts without AVX-512; the sm_60 build still requires AVX-512). Real-model checks (26 Dec 2026): `ds4` V4 Flash
(`UD-Q2_K_XL`) read 512 tokens in 2.75 s (186.3 tok/s) against 72.94 s (7.0 tok/s) on sm_60 (~26x), wrote 21.6 tok/s
(23.3 with MTP) against 9.3, same 16 generated ids and same next token on the 13- and 512-token prompts, logits KL mean
3.55e-3 with top-1 12/13; `hy41` (official INT4 shards + Engram GGUF) read 512 tokens in 1.79 s (285.5 tok/s) against
62.1 s (8.2 tok/s) on sm_60 (~35x), wrote 31.6 tok/s with drafts against 4.4, identical 16 ids and draft acceptance,
logits KL mean 3.56e-3 with top-1 13/14. `ds4` tiny synthetic models match the sm_60 build's top-1 at 16/16 positions
(V4 logits KL mean 1.8e-6, V4.1 9.1e-7; the real V4.1 files are not present in `models/ds41` yet). This host's page-lock
limit is 200 GiB (`ulimit -Sl`/`-Hl`), enough for one model at a time (`ds4`'s ~115 GB or `hy41`'s 77 GB), not both
together. See the READMEs for the kernel benches and details.


## Our numbers

> All numbers in this guide come from one machine: **two Tesla P100 16 GB, each on its own PCIe 3.0 x16 link** (11.9-12.3
> GB/s from RAM to each card), one card on each CPU (see "The machine" below). With x8 links or PCIe Gen2, expect slower
> reading and somewhat slower writing (see "Other machines").

### This release, with the benchmark

[bench/bench.py](../bench/bench.py) through Strata v0.2.9's server, on this folder's sources as they were before 18 Nov's
switch, built with prompt-path jobs of 96 rows (`e56c3f60`; `build.sh`'s default, see "Build"). The IQ3_S columns ran on
17 Nov 2026 (09:24-09:44) with the profiles as they are now in `profile/`, the UD-Q4_K_XL columns on 16 Nov
(19:30-19:50) with its profiles as they were until 18 Nov (`FNX_EXPERT_RAM_GIB=52.5`, `FNX_EXPERT_DYN_GIB=18`,
`FNX_MTP_NORM_STREAMS` unset). The benchmark has not been run with 18 Nov's UD-Q4_K_XL settings; our rounds with them
are in "Unsloth's UD-Q4_K_XL". That build gives the bits of our production engines for IQ3_S (`36409ddc`) and, until
18 Nov, UD-Q4_K_XL (`6ccc87af`, both below) and is our production engine for Edge0-145B. Each profile was written by
`profile/fill_profile.py` at `FNX_ROUTE_PRIOR=0` (exact, see "Exact and lossy") and run once, on a freshly loaded
engine. Writing is at temperature 0 unless marked. These are the benchmark's own inputs, so your run compares with them
directly (it prints them beside yours). Edge0-145B's run, on 17 Nov, is in "Edge0-145B".

| Test | IQ3_S, 512k | IQ3_S, 64 GB mode, 256k | UD-Q4_K_XL, 512k | UD-Q4_K_XL, 256k |
|---|---:|---:|---:|---:|
| Fresh writing: 12 new prompts, 300 tokens each (tok/s) | **66.5** | **63.8** | **50.9** | **50.9** |
| Edit: the model repeats Strata's `tools/collect_profile_traces.py` with a variable renamed (1,197 tokens) | **110.7** | **93.6** | **62.5** | **63.4** |
| Edit: the model repeats 5,000 characters of Strata's `docs/SECOND_GPU.md` with a word replaced (1,228 tokens) | **115.8** | **99.2** | **63.7** | **65.0** |
| Cold read of 38,862 tokens | **1,012** | **807** | **795** | 929 (not cold, see below) |
| Writing right after that read | 61.5 | 57.4 | 49.2 | 48.5 |
| New messages on a running conversation: 2,029 / 3,586 / 5,259 / 7,142 / 11,081 / 14,212 / 20,243 tokens | 729 / 854 / 900 / 842 / 1,000 / 927 / 961 | 628 / 741 / 795 / 736 / 898 / 825 / 862 | 537 / 716 / 767 / 722 / 877 / 779 / 840 | 605 / 808 / 856 / 807 / 969 / 869 / 930 |
| Picture (96 x 96 PNG, encoder on the CPU): time to the answer; writing after it (sampled) | 5.1 s; 52.9 | off | 6.5 s; 46.8 | 3.0 s; 47.0 |
| Load, until the server reports loaded | 308 s | 244 s | 209 s | 201 s |

- **This release's sources with Edge0** (`f6088fde`; before 18 Nov's switch), with `FNX_LATENT` unset, against our
  UD-Q4_K_XL production engine (`c213636c`) on the UD-Q4_K_XL 512k profile at `FNX_ROUTE_PRIOR=0`, in a test window on
  15 Nov (round `izdaja1`): the same first-token logits in 18 of 18 requests (KL 0) and the same speeds (fresh 52.5
  against 51.0, edits 61.9 / 63.7 against 62.0 / 64.0 tok/s). The IQ3_S file could not be compared that day (its first
  shard was not on our server).
- **The same bits as our production.** On 13 Nov the engine that this repository's `build.sh` then built on our server
  (`f85a4aba`, 64-row jobs) ran the IQ3_S columns without pictures: fresh 66.6, edits 111.0 / 116.0, a cold read 954,
  medium reads 700 / 815 / 853 / 803 / 941 / 876 / 904; in the 64 GB mode 63.3, 93.6 / 101.9, 768 and 613 / 717 / 759 /
  710 / 850 / 783 / 817. Our IQ3_S production engine of then (`bf9c7f1f`) with the same profile gave the same
  first-token logits in 27 of 27 requests and the same speeds (66.9, 111.0 / 116.0, 953). The 64 GB mode gave the IQ3_S
  profile's logits in 27 of 27 (for that comparison with the same YaRN setting as the 512k profile; speed does not depend
  on it). The IQ3_S 512k run of 17 Nov above gave 13 Nov's logits bit for bit in 27 of 27 requests; the 64 GB run of
  17 Nov was not compared again. Our IQ3_S production engine since 17 Nov (`36409ddc`: `bf9c7f1f`'s sources with 96-row
  jobs) gave `bf9c7f1f`'s logits in 27 of 27 requests (KL 0; round `n17s1` in "Our rounds"). The picture's first answer
  in the 17 Nov run (5.1 s) was that morning's first with pictures on this file; in our rounds it takes 2.6-2.7 s.
  In 13 Nov's morning window that build with the UD-Q4_K_XL profile of then and our production engine for it
  (`c213636c`) gave the same logits in 29 of 29 requests, the picture's included. This folder's sources since then
  (`40ef6d53`, `c213636c` plus `FNX_EXPERT_MASK`) with the switch unset gave our IQ3_S production engine's logits in 27 of
  27 requests (KL 0) and its speeds (our test chain: fresh 66.96 against 66.86, a 36k read 943.9 against 942.5).
  On 16 Nov the UD-Q4_K_XL runs above gave the first-token logits of 13 Nov's runs on `c213636c` in 29 of 29 requests
  each (512k and 256k). Our production engine for UD-Q4_K_XL since that day (`6ccc87af`: `c213636c`'s sources with
  96-row jobs) gave the 512k run's logits in 29 of 29 and its speeds (fresh 50.7, edits 62.7 / 63.8, a cold read 786,
  medium reads 541 / 722 / 771 / 727 / 878 / 779 / 843, the picture 3.0 s; 45.8). Since 18 Nov it is `f28228d1`
  (`6ccc87af`'s sources with `FNX_MTP_NORM_STREAMS`), which with 18 Nov's settings gave `6ccc87af`'s first tokens in 81
  of 81, 17 of 17 and 7 of 7 requests of our rounds (KL 0; see "Unsloth's UD-Q4_K_XL").
- **The 64 GB mode** ran in a memory cgroup of 58 GiB on our 96 GB server (see "64 GB of RAM").
- **UD-Q4_K_XL:** 10 GiB of RAM stayed available at the lowest in both runs. While the 512k profile loaded, 1.3 GiB went
  to the swap file (more than 20 GiB were available at the time) and swap use stayed there until the engine exited; the
  256k run added none. The 256k profile ran right after the 512k one, so most of the lookup table was still in the page
  cache: its "cold" read is warm (the 512k profile's 795 is the cold one). The picture's first answer took 6.5 s in the
  512k run, the first of that window, and 3.0 s in the three runs after it. On 13 Nov, on the 64-row build with
  `FNX_PF_JOBV=7` and the 2-bit draft experts, the cold read was 765 and the warm one 901, the medium reads 540 / 681 /
  721 / 687 / 813 / 732 / 781 (512k) and 603 / 755 / 793 / 752 / 887 / 805 / 853 (256k), fresh writing 50.3 / 51.1,
  edits 62.6 / 63.5 and 63.0 / 63.7, writing after the picture 42.6 / 43.2. The run of 13 Nov's morning with the
  UD-Q4_K_XL profile of then (256k, `FNX_EXPERT_DYN_GIB=14`, six guessed experts a row in the next-layer copies) gave
  fresh 41.4, edits 45.3 / 43.9, a cold read 726, and ran short of RAM (4-7 GiB available, the swap file full, the
  picture's first answer 48.4 s). See "Unsloth's UD-Q4_K_XL".

### Our rounds

The rounds named (`splitNN`, `q4kN`) are in our measurement logs, which are not part of this release (they are
mixed with our private setup); the numbers and findings in this guide and the rest of `docs/` are taken from them.
They ran our own chain of tests (the benchmark's fresh prompts and Markdown edit, other texts for the reads and the
Python edit), IQ3_S at `FNX_ROUTE_PRIOR=0`:

| Test | Result | Measured in |
|---|---|---|
| Fresh writing: 12 new prompts, 300 tokens each | **66.7-67.2** tok/s | rounds `split69`, `split71`, `split72`, `split74` |
| Edit: the model repeats a 5,000-character Markdown text with one word replaced (1,228 tokens) | **114.7-116.2** tok/s | the same rounds |
| Edit: the model repeats a 4.6 KB Python file with a variable renamed (1,388 tokens) | **108.5-109.1** tok/s | the same rounds (private input file; the benchmark uses a public one) |
| Cold read of 36,424 tokens | **961** tok/s | `split74`, `split75` (with `FNX_PF_SP`; 920-924 without) |
| Writing right after that read | 56-60 tok/s | `split69`-`split73` |
| New messages on a running conversation: 1,719 / 3,460 / 4,582 / 7,181 / 10,795 / 13,840 / 20,787 tokens | 656 / 808 / 839 / 807 / 946 / 900 / 917 tok/s | `split75` |
| A read deep in a conversation: 58,555 tokens | 941 tok/s | `split75` |
| Picture (96 x 96 PNG, encoder on the CPU): time to the answer | 2.6-2.7 s | `split69` |
| Writing after the picture (sampled) | 52.4-52.6 tok/s | `split69` |
| Load, until the server reports loaded | 305-335 s | `split69`-`split75` |

- **Deep contexts**, measured on an older build (`c16e3b6d`, 11 Nov): reading 0 → 134k tokens 835 tok/s,
  131k → 281k 800 tok/s, 279k → 505k 725 tok/s. Later builds only made reading faster.
- **With `FNX_ROUTE_PRIOR=0.15`** (our production setting, lossy) on the build of 11 Nov (`b1438fe1`, `split67`):
  fresh 68.3, edit py 113.1, md 117.5 tok/s, against 66.6, 105.3 and 111.5 at 0 in the same round.
- **Prompt-path jobs of 96 rows** (since 17 Nov 2026; the table above is from 64-row builds). Round `n17s1`, the same
  chain at `FNX_ROUTE_PRIOR=0`, our production engine of then (`bf9c7f1f`) against its sources with 96-row jobs
  (`36409ddc`, our production engine since): the cold 36k read 954.8 → 1005.0 tok/s (+5.3 %), the reads on a running
  conversation 660 / 810 / 840 / 806 / 950 / 901 / 923 → 669 / 839 / 867 / 830 / 995 / 940 / 965, writing the same
  (fresh 67.3 and 67.1, edits 108.9 / 115.7 in both), the same first-token logits in 27 of 27 requests (KL 0). Kernel
  mode 6, which UD-Q4_K_XL takes, read at 1003.1, so IQ3_S keeps `FNX_PF_JOBV=7`. At our production's
  `FNX_ROUTE_PRIOR=0.15` (round `n17s2`) the read went 955.8 → 1004.8, with fresh writing at 69.6 and 70.2.
- Two requests at once (`--batch 2`, an older build): about 32 tok/s each, 63 together, so no gain over one.

### The machine

| | |
|---|---|
| Server | HPE ProLiant DL380 Gen10 |
| CPUs | 2 x Intel Xeon Bronze 3106 (8 cores, 1.7 GHz, no Hyper-Threading), 2 NUMA nodes |
| RAM | 96 GB DDR4 RDIMM (6 x 16 GB, 3 channels per CPU); Linux sees 91.8 GiB |
| GPUs | 2 x Tesla P100-PCIE-16GB, one on each CPU, each in a PCIe Gen3 x16 slot; power limit 185 W (default 250 W) |
| Host to card | 11.9 GB/s per card, the same from either CPU's memory |
| OS | Ubuntu 26.04.1 LTS, kernel 7.0.0-38, kernel parameter `iommu=pt`, transparent huge pages `madvise` |
| Driver, toolkit | NVIDIA 580.178.04; CUDA 12.4.131 (Ubuntu's package), host compiler g++ 13, CMake 4.2.3 |
| Server side | Strata v0.2.9's `serve/` on Python 3.14.4 |

Our server runs Strata v0.2.9 with two local changes that are not on the speed path: a `/slots` endpoint for our own app,
and tool-call parsing fixes backported from Strata 0.2.12. Plain v0.2.9 is what you need.

## 64 GB of RAM

This section is the IQ3_S's 64 GB mode. The UD-Q4_K_XL has one of its own, on another engine and at the full 512k:
see "UD-Q4_K_XL on 64 GB".

The default profile holds 82-85 GiB once loaded: a pinned RAM copy of every expert (48.8 GiB) and the 26.8 GiB lookup
table (`per_layer_token_embd`, the second shard) copied into RAM. `setup.sh --ram 64` (or `fill_profile.py --ram 64`)
writes a profile for a machine with 64 GB from the IQ3_S file:

- `FNX_PLE_RAM=0`: the lookup table is read from its file through the page cache, as Strata's own engine does; each
  decode window or prompt chunk asks for its rows' pages at once.
- `FNX_EXPERT_DYN_GIB=13`: of the experts in VRAM only the coldest 13 GiB keep a RAM copy and take part in the expert
  cache; the other 6.8 GiB stay in VRAM for good, with no copy. RAM then holds 42.0 GiB of experts instead of 48.8.
- `--max-context 262144` (the trained length, no YaRN) and a 2,000 MiB conversation cache. At 524,288 positions the
  K/V pool needs nearly every expert slot to be one it can borrow, so there is nothing to keep in VRAM for good; the load
  says so and stops if the two do not fit together.

We have no 64 GB machine. We ran the profile on our 96 GB server inside a memory cgroup of 58 GiB without swap
(`systemd-run --user --scope -p MemoryMax=58G -p MemorySwapMax=0`), which counts the pinned copies, the engine's own
memory and the page cache, after dropping the lookup table's file from the page cache (as after a reboot):

- **The load** peaked at the cgroup's 58 GiB without an out-of-memory kill: 55.6 GiB that cannot be dropped (42.0 GiB of
  pinned experts and 13.6 GiB the load needs for a while), the rest page cache.
- **Once loaded** the engine holds 45-46.5 GiB (43.4 GiB pinned, 1.5-3 GiB of its own); the page cache took about 3 GB of
  the lookup table by the end of the benchmark.
- **Speed** against the 512k profile on 96 GB (table under "Our numbers"): fresh writing −4 %, edits −15 % and −14 %, a
  cold 38k read −20 %, the reads on a running conversation −10 to −14 %, writing after a long read −7 %. The answers
  are the same: first-token logits identical in 27 of 27 requests (compared on 13 Nov, on the 64-row build). The lookup
  table had been dropped from the page cache before the run (as after a reboot), so these are figures of a cold start.
- On a real 64 GB machine Linux sees about 62 GiB. Leave little else running: the load's 55.6 GiB must fit beside the
  system, and what is left is page cache for the lookup table.

## Unsloth's UD-Q4_K_XL

[unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF), folder `UD-Q4_K_XL`, four
parts, 111.3 GB. Its routed experts are Q4_K for gate|up (layer 2 Q5_K) and Q5_1 for down (layers 2, 4, 30, 46 and 47
Q8_0): 71.7 GiB in all, against IQ3_S's 48.8. This release has P100 kernels for those four types, for writing (the row
kernel) and for reading prompts (the job kernels), made like the IQ3_S ones: the values become FP16 exactly, then the
block's scales apply. `setup.sh --model q4_k_xl` downloads it with ISTA-DASLab's picture projector and writes
`profile/flash-next-q4_k_xl-512k.template.json` (524,288 positions with YaRN x2, as the IQ3_S profile;
`profile/flash-next-q4_k_xl-256k.template.json` is the same at 262,144 without YaRN, through `fill_profile.py --template`);
[docs/SWITCHES.md](SWITCHES.md#the-ud-q4_k_xl-profiles) lists what differs from the IQ3_S profile and why.

- **96 GB of RAM** at least. The profiles use the 64 GB mode's switches to fit at all: with every expert pinned (73 GiB),
  9 GiB of page cache were left for the 28.8 GB lookup table and a 36k read ran at 146 tok/s. With the table read
  through the page cache and only the experts the cards may give up kept in RAM (`FNX_EXPERT_DYN_GIB=18.430`; 18 until
  18 Nov and in the benchmark runs; 20.16 since 30 Nov, [below](#faster-writing-for-ud-q4_k_xl-30-nov)), RAM holds 70.5 GiB of experts and 10 GiB stayed available at the lowest in the
  benchmark runs. The first long read after a load waits for the disk (795 tok/s at 38,862 tokens); later ones find more
  of the table in the page cache (about 930).
- **Q4_0 draft experts** (`FNX_MTP_EXPERTS=q4_0`, since 13 Nov 2026): the MTP draft layer's experts made from Qwen's BF16
  tensors with `scripts/mtp_q4.py` instead of Strata's 2-bit ones, in the same VRAM. The model checks every drafted token,
  so the answers stay the same token for token; more drafts are accepted, and fresh writing ran 10 % faster (our round
  `mtp3` at `FNX_ROUTE_PRIOR=0`: 46.99 -> 51.84 tok/s; edits, drafted mostly by prompt lookup, equal). With IQ3_S, whose
  distribution sits further from the BF16 model the draft now follows, the gain was about 1 %, so its profile keeps the
  2-bit file. `setup.sh` makes the file. The benchmark above ran with it; its twelve fresh prompts gained less than our
  round's (50.3 tok/s on 13 Nov with the 2-bit file, 50.9 on 16 Nov: fewer rounds, but longer ones).
- **Prompt-path jobs of 96 rows and kernel mode 6** (`build.sh`'s default, `FNX_PF_JOBV=6`; since 16 Nov 2026). The
  P100 job kernels work on two tiles of 48 rows, so a 96-row job fills them and a 64-row one leaves a third empty. A 36k
  read in our test chain, the lookup table in the page cache (round `n16p1`, `FNX_ROUTE_PRIOR=0`): 736.0 tok/s with 64
  rows and mode 7 (our production until then), 864.3 with 96 rows, 976.4 with 96 rows and mode 6 (+32.7 %); medium reads
  +7-20 %, writing unchanged, the same first-token logits in 27 of 27 requests (KL 0). The benchmark's long read is the
  first after a load and waits for the disk, so it shows less (765 → 795); its medium reads from 3.6k tokens gained 5-8 %
  at 512k and 7-9 % at 256k. The profiles' mode 6 on a 64-row build (`PF_JOB=64`; our production engine of 13 Nov, the
  512k profile): a cold read 761 and medium reads 545 / 699 / 749 / 702 / 841 / 745 / 808, between 13 Nov's and the
  96-row build's, the same logits in 29 of 29 requests. The other two models gain less from 96 rows (17 Nov, the same
  36k read): IQ3_S 5.3 % and keeps mode 7 (see "Our rounds"), Edge0-145B 3.2 % with mode 6 (see "Edge0-145B").
- **The draft layer's source normalised per stream** (`FNX_MTP_NORM_STREAMS=1`, a new switch, off unless set; since
  18 Nov 2026). The RMS norm of the MTP draft layer's source (`pre_fc_norm_hidden`, 4 x 2560 weights) takes each of a
  row's four hyper-connection streams on its own, as the hyper-connection norms do, instead of the four as one vector
  of 10,240 values; the tensors do not say which it is. Only the drafts change, and the model checks every drafted
  token, so the answers stay the same. Alone, against our production engine of then (`6ccc87af`; round `n17v1` on
  17 Nov, three loads of each, the 512k profile): fresh writing 50.82 → 52.79 tok/s (+3.9 %; 71.9 → 74.3 % of the
  drafted tokens accepted, 2.46 → 2.64 tokens a round), writing after a 36k read 44.67 → 47.97 (+7.4 %), edits 61.82 →
  60.50 (py, −2.1 %) and 63.81 → 63.32 (md, −0.8 %); the same first tokens in 77 of 77 requests (KL 0). A round takes
  longer with it (the cards' time in fresh writing 41.0 → 42.7 ms) and gives more tokens; edits, drafted mostly by
  prompt lookup, get no more of them (95.8 and 95.5 % accepted). Unset or 0, the engine makes the same call as before.
  With IQ3_S and Edge0-145B it was not measured, and their profiles leave it unset. The idea is from the Colibri
  engine's notes (see "Credits and license").
- **Fewer K/V pages of the pool's own, more expert slots** (`FNX_EXPERT_RAM_GIB=52.071` and `FNX_EXPERT_DYN_GIB=18.430`,
  before 52.5 and 18; settings only, since 18 Nov 2026). The K/V pool keeps 153 pages of its own (29,376 positions)
  instead of 305 (58,560), and the VRAM that frees is 150 expert slots more a card: 5,495 slots of 1.46 MiB (7.9 GiB;
  before 5,345 and 7.6), which the prompt path's buffers borrow while it reads and the pool as the context grows, up to
  2,976 pages (571,392 positions). 17,885 experts instead of 18,035 are in RAM only; RAM still holds 70.5 GiB of
  experts. Alone, on top of the switch above (round `n17k1`, two loads of each): the cards' time for a round of fresh
  writing 42.42 / 42.44 → 41.73 / 41.91 ms (−1.4 %), for a token of an edit 15.77 / 15.72 → 15.46 / 15.51 ms (−1.7 %),
  the same first tokens in 39 of 39 requests (KL 0). 290 slots more (51.671 and 18.830) were faster still (−2.1 % and
  −3.6 %), but at load they left a card only 15-17 MiB above the least the load needs; 150 leave about 220 MiB. A card
  with less to spare (another process on it, for example) stops the load with `FNX_EXPERT_DYN_GIB: VRAM short by …`.
  The price: the pool borrows expert slots from 29.4k positions on, before from 58.5k, and while it does, a conversation
  left idle for 2 minutes is parked to RAM and restored at its next turn (`IDLE_PARK` in `engine/tools/sfnx.cpp`).
- **Both together, against our production before them** (`6ccc87af` with 52.5 and 18; rounds `n18s1`, `n18g1` and
  `n18r1` in the night to 18 Nov, the 512k profile, the same prompts, old and new in the same test window). Fresh
  writing 51.75 → 53.45 tok/s (+3.3 %); edits 61.6-61.9 → 61.7-61.9 (py) and 63.7-64.0 → 64.4-65.1 (md, +1.6 %); writing
  after a 36k read 43.1 → 45.9. Deep reads and the writing after them (`n18g1`): 36k tokens 796.5 / 45.7 → 807.1 / 47.5
  tok/s, 134k 856.8 / 44.4 → 880.3 / 47.7, 284k 801.2 / 41.8 → 826.9 / 42.4, 501k 751.2 / 33.7 → 762.7 / 35.1.
  **Writing at a depth of 58.5k is slower:** 49.2 → 47.1 and 51.8 → 50.9 tok/s (two code tasks, −4.3 % and −1.7 %).
  Which change that is we did not measure: the switch alone made edits 0.8-2.1 % slower, and the pool now borrows
  expert slots from 29.4k positions on (before from 58.5k), though writing after the reads of 36k to 501k tokens above,
  all past 29.4k, was faster. Reading is equal once the lookup table's rows are in the page cache (`n18r1`, loads old,
  new, old, new: a 20,787-token prompt read at 938 / 810 / 939 / 940 tok/s the first time and at 939 / 942 / 940 / 940
  the second). A first read 10-20 % slower after a load is a cold page cache for the 28.8 GB lookup table's rows, not a
  setting. The same first tokens in 81 of 81, 17 of 17 and 7 of 7 requests (KL 0), the same texts at temperature 0 in
  6 of 6, no errors. The 256k profile has the same three values, as our production does; the rounds ran on the 512k
  one. These are our rounds, not `bench/bench.py`: its numbers in "Our numbers" are of 16 Nov.
- **To get them** on a machine with the previous release: stop the server (never build beside a loaded engine), update
  this folder (`git pull`) and run `bash build.sh` again: the switch is new engine code, and an engine built from earlier
  sources ignores `FNX_MTP_NORM_STREAMS` without a word. `setup.sh` keeps an existing `DATA/profile.json`, so in each
  UD-Q4_K_XL run config set `"FNX_EXPERT_RAM_GIB": "52.071"` and `"FNX_EXPERT_DYN_GIB": "18.430"` and add
  `"FNX_MTP_NORM_STREAMS": "1"` to its `env`, or delete the file and run `setup.sh` again with the options you gave it
  before. At the next load the engine's log has `sfnx: the draft layer's source normalised per stream` and, on ours,
  `the K/V pool's own 153 pages (29376 positions)` (the count follows the VRAM free on your cards). The IQ3_S and
  Edge0-145B profiles have not changed.
- **To go back,** in the written JSON: `FNX_EXPERT_RAM_GIB=52.5` and `FNX_EXPERT_DYN_GIB=18` undo the second;
  `FNX_MTP_NORM_STREAMS=0`, or the line removed, undoes the first.
- **What the RAM copies are for.** Of the 71.7 GiB of experts 52.1 GiB live only in RAM; the cards hold the rest. Those
  keep a RAM copy when the prompt path (its staging buffers) or the K/V pool (as the context grows past its own pages)
  may borrow their slots, and when they are dynamic: the cards' expert cache then follows the work. With 5.2 GiB fixed on
  the cards by a general route profile instead (`FNX_EXPERT_DYN_GIB=14` beside `FNX_EXPERT_RAM_GIB=52.5`, 4 GiB less RAM,
  256k only) edits ran 12-14 % slower.
- **Next-layer copies of 2 guessed experts a row** (`FNX_PREFETCH_WANT=2`, IQ3_S 6): every guessed copy competes with a
  window's own missing experts for PCIe. In our rounds at 512k (`q4k5`, `q4k7`) edits went from 67.4-70.3 tok/s at 6 a
  row to 77.4-84.3 at 2 (9 a row: 54-57; none: 72.2-78.1); fresh writing stayed at 55.8-57.5.
- **Slower than IQ3_S**, most of all in edits. In our rounds (our own test chain, with our production's
  `FNX_ROUTE_PRIOR=0.15`) UD-Q4_K_XL at 512k ran fresh writing at 56.9 tok/s against IQ3_S's 69.3 (82 %), edits at
  77.4-84.3 against 115.0-122.9 (68 %), a cold 36k read at 819 against 946 (87 %). On the cards are 27 % of its experts
  (IQ3_S 41 %), and each missing one is 1.33 times bigger: an edit's prompt-lookup windows of up to 16 rows touch about
  100 different experts a layer and wait for the PCIe copies (an edit's round 151 ms against IQ3_S's 99). Shorter lookup
  drafts (`--lookup` 5, 7, 10), NUMA placement of the RAM copies and half-size staging buffers did not help. Those
  reads were on the 64-row build with mode 7; with 96 rows and mode 6 the chain's 36k read at `FNX_ROUTE_PRIOR=0` is 976
  tok/s, against IQ3_S's 1,005 with 96 rows (955 with 64).
- **Deep contexts** (round `q4k4` on 13 Nov, the 64-row build, 512k): reads to 134k / 284k / 501k tokens ran at 809 /
  765 / 737 tok/s and writing there at 49.3 / 48.0 / 38.4 tok/s, close to IQ3_S's (835 / 800 / 725, writing about 53 /
  50 / 37). This release's deep reads (round `n18g1`) are under "Both together" above.
- **Pictures** work with the same projector; the encoder reads the vocabulary from the first part.
- **The same bits as our production:** see "Our numbers". The kernels compute in FP16 like the IQ3_S ones, so against
  other engines the answers are close, not identical.

## Faster writing for UD-Q4_K_XL (30 Nov)

Since 30 Nov 2026 the two UD-Q4_K_XL templates (512k and 256k) set three things the build before did not have. All
three only change where experts sit and how a kernel reads its data, so the answers are the same bits:

- **`FNX_CLOCK_K=3`**, the expert cache's CLOCK with a count. Each slot counts its uses up to 3, and the hand that
  looks for a free slot takes one off each slot it passes. An expert used in many windows survives a few passes of the
  hand instead of one.
- **`FNX_EXPERT_DYN_GIB=20.16` beside `FNX_EXPERT_RAM_GIB=51.571`** (18.430 and 52.071 before): every expert on the
  cards takes part in the cache, none stays there for good. That is 603 slots more a card for the cache. The price is
  1.2 GiB more page-locked RAM for their copies.
- **`FNX_QSA_STAGE=1`**: in windows of up to 4 rows the attention selection's scores come from a kernel that stages the
  blocks' keys in shared memory and reads each once for all the window's rows, with the same sums in the same order.
  Its cost grows with the context, so it helps deep in a chat.

The two cache changes came from a replay of our production's decode trace through a copy of the cache's logic. The
copy counts the engine's own copies to 0.01 a layer-window. In it, K 3 made 5.5 % fewer copies than plain CLOCK (LRU
4.9 %), and 10 % more slots made about 12 % fewer.

The final round was `fnkoncna` on 30 Nov, at 185 W a card. It used the 512k profile with a 10,000 MiB conversation
cache. The new build (K) and the one before (P) ran in turn, K P K P, each on a fresh load, and the numbers are the
mean of the two runs:

| Test | Before (P) | After (K) | Change |
|---|---:|---:|---:|
| Code edit (Python, 1,388 tokens, 3 runs each) | 61.5 | **67.6** | +9.9 % |
| Text edit (Markdown, 1,228 tokens) | 64.6 | **71.5** | +10.6 % |
| Writing 700 tokens after a 39k read | 50.8 | **52.9** | +4.1 % |
| ... after 134k | 45.8 | **48.9** | +6.8 % |
| ... after 284k | 41.8 | **45.1** | +8.0 % |
| ... after 510k | 34.2 | **37.9** | +10.8 % |
| Fresh writing | 54.7 | 55.5 | +1.4 % |
| Reading 36k / 510k tokens (tok/s) | 963 / 806 | 958 / 803 | the same |

- **Same answers:** the first-token logits of 23 requests were the same (KL 0) in all four runs.
- **Fresh writing** varies from prompt to prompt: the two pairs gave −2.3 % (K's first run was the round's first
  load) and +5.0 %. At 125 W the same settings gave +4.5–6 %.
- **Edits** were steady to ±0.3 tok/s within a side.
- **RAM:** the least available RAM at 510k was 11.2–12.1 GiB with K and 12.5 GiB with P.
- **QSA_STAGE on its own** (card 0, `FNX_PROF=1`): the selection's time a window at 134k / 284k / 505k tokens fell from
  1.63 / 2.60 / 4.28 to 1.38 / 2.03 / 3.05 ms.

Our production has run these three changes since 30 Nov, on the engine of 18 Nov (`f28228d1` -> `ab1fe1e2`). A
`build.sh` build of this repository with them gave the same first-token logits as that engine (KL 0).

**Turning it off.** Remove `FNX_CLOCK_K` and `FNX_QSA_STAGE` from the profile and set 18.430 and 52.071 back; the engine
then does what it did before, decision for decision. `fill_profile.py` writes the old settings for every mode that was
not measured with the new ones: the 64 GB and 32 GB modes, the Coder mask, the fast profile, `--cpu-experts`,
`--pictures-gpu` and any `--route-prior` above 0. With λ above 0, which experts sit on the cards also changes which
experts are picked.

**Tried and left out:**
- **DFlash 2 drafts for UD-Q4_K_XL.** Every drafted row brings its own missing experts. Our measured cost of a window of
  1-5 rows (25.5 / 34.8 / 43.6 / 53.5 / 73.2 ms) caps even a perfect drafter at about 72 tok/s at 4 rows, so it cannot
  beat the MTP layer here.
- **`FNX_NUMA_RING`**, each card's exchange buffers on its own CPU's memory: no measurable gain (docs/SWITCHES.md).
- **Refilling a read's lent slots** (`FNX_PF_REFILL`): 0.2 % fewer copies.

### Keoian's learned stop rule, on by default (30 Nov, later)

Keoian's `FNX_DRAFT_STOP_ISO` (#13, [The learned stop rule](#the-learned-stop-rule-fnx_draft_stop_iso)) is on in the two
UD-Q4_K_XL templates too now, with its own tables (`engine/data/stop_iso_flash_next_ud_q4_k_xl.txt`, unchanged). The
code has been in `engine/` since #13; only the templates name the file. On the engine with the three changes above,
the rule decides the MTP chain's length draft by draft, where the length planner decides before drafting.

Measured on our two P100 at 125 W a card, 512k profile, 10,000 MiB conversation cache. With the rule (C) and without
it (P), in turn C P C P, each on a fresh load; the numbers are the means of the two pairs:

| Test | Without (P) | With (C) | Change |
|---|---:|---:|---:|
| Fresh writing | 56.0 | **57.4** | +2.5 % |
| Code edit (Python) | 67.9 | **68.9** | +1.5 % |
| Text edit (Markdown) | 71.8 | 71.95 | the same |
| Koda's sampling (1.0 / 0.95 / 20) | 55.2 | **57.2** | +3.6 % |
| Klepet's sampling (0.3-0.6 / 0.9 / 20) | 55.5 | **57.2** | +3.1 % |
| Writing 700 tokens after a 39k read | 51.65 | **53.55** | +3.7 % |
| ... after 134k | 48.25 | **50.9** | +5.5 % |
| ... after 284k | 44.45 | **47.4** | +6.6 % |
| ... after 510k | 37.4 | **39.0** | +4.3 % |

- **Same answers:** the first-token logits of 45 requests were the same in all four runs (KL 0). The greedy answers
  (6 of 6) and the edits were the same to the character.
- **Sampled answers** differ from the planner's: the chain's length decides how many random numbers each round draws.
  The distribution is the model's either way. With the rule, a fixed seed gives the same answer from one load to the
  next (9 of 9); the planner's lengths follow measured times, so its sampled answers do not repeat.
- **The pairs differed:** the first pair was about even, the second gained 5-9 % in fresh, sampled and deep writing.
- **Reading** is not affected by the rule. It moved between 750 and 845 tok/s with the page cache's state.

**Turning it off.** Remove `FNX_DRAFT_STOP_ISO` from the profile. `fill_profile.py` leaves it out wherever it was not
measured: the 64 GB and 32 GB modes, the Coder mask, the fast profile, `--cpu-experts`, `--pictures-gpu`, any
`--route-prior` above 0, and another `--draft-vocab` (the tables were fit with `draft_vocab_sl.bin`).

### Short reads copy only the experts they pick (2 Dec)

Since 2 Dec 2026 the two UD-Q4_K_XL templates also set **`FNX_PF_STAGE_USED=768`**. It changes how a short read gets
its experts onto the cards, and nothing that is computed.

A read of `FNX_PF_STAGE_ROWS` (256) tokens or more stages its experts. Before a layer runs, the engine copies all of
that layer's experts that are not in a VRAM slot into a stage buffer on each card, one layer ahead of the work. For a
whole pass that is about 27 GiB a card. A short read needs only a part of them, because each of its tokens picks just
a few experts a layer.

With the switch, a read that is one chunk of fewer than 768 tokens does each layer in two steps:
1. The layer's router runs, and the count of picks per expert goes to the host.
2. Only the experts that were picked are copied in, to the same places in the stage buffer as before.

The expert kernels then read the same bytes from the same places, so the output is the same bits. The price is that a
layer's copy can no longer start a layer ahead: it waits for the layer's router. Below about 700 tokens the smaller
copy wins. From 768 tokens on, nearly every expert is picked and the full copy, which overlaps the layer before, is
faster, so reads of 768 tokens and more stage as before.

Short reads are most of a conversation: the next turn of a chat, a tool's result in an agent's loop, a short question.
Measured on our two P100 at 125 W a card, the 512k profile with 30 Nov's settings, the build before (`2ac39cf3`) and
the same build with this change, each with the switch on for every read. Milliseconds to read, the mean of 3 reads:

| New tokens | Context before | Before | With the switch | Speed |
|---:|---:|---:|---:|---:|
| 404 | 0 | 2,905 | **2,411** | +20.5 % |
| 512 | 0 | 2,787 | **2,463** | +13.2 % |
| 576 | 0 | 2,800 | **2,575** | +8.7 % |
| 640 | 0 | 2,809 | **2,640** | +6.4 % |
| 704 | 0 | 2,839 | 2,820 | +0.7 % |
| 768 | 0 | 2,839 | 2,920 | −2.8 % |
| 404 | 16,384 | 2,890 | **2,375** | +21.7 % |
| 512 | 16,384 | 2,847 | **2,734** | +4.1 % |
| 640 | 16,384 | 2,877 | **2,794** | +2.9 % |

The first tokens and the first-token logits of all 31 reads were the same with and without it. Hence the bound 768.

Writing, against the build before with the same settings, in turn P K P K at 125 W a card, each on a fresh load:

| Test | Before (P) | With the switch (K) | Change |
|---|---:|---:|---:|
| Fresh writing | 55.87 | 56.38 | +0.9 % |
| Code edit (Python) | 68.43 | 69.42 | +1.4 % |
| Text edit (Markdown) | 71.57 | 71.77 | +0.3 % |
| Koda's sampling | 56.44 | 56.64 | +0.3 % |
| Klepet's sampling | 56.21 | 56.33 | +0.2 % |
| Writing after a 36k read | 47.90 | 47.90 | the same |

- **Same answers:** the first-token logits of 42 requests were the same in every run (KL 0). The greedy answers (6 of
  6) were the same, and with a fixed seed so were the sampled ones (9 of 9).
- **Writing** is the same within the noise (+0.5 % on the geometric mean). The gain is the time to the first token of a
  short read.

Our production has run it since 1 Dec, 22:04 CET (`85cb5642`: `2ac39cf3`'s sources with this change in `prefill.cu`).
In this repository's `prefill.cu` the same passes over the cards also serve Edge0's latent layers (`FNX_LAT_SPLIT`).
The switch adds its second step as one more pass there, and it stays off with `FNX_LATENT`.

**Turning it off.** Remove `FNX_PF_STAGE_USED` from the profile, or set it to 0. The engine then stages as before, copy
for copy. `fill_profile.py` leaves it out wherever it was not measured: the 64 GB and 32 GB modes, the Coder mask, the
fast profile, `--cpu-experts`, `--pictures-gpu` and any `--route-prior` above 0.

**Looked at and left out:**
- **A better guess of the next layer's experts while writing.** The engine already copies in two guesses a row for layer
  l + 1, taken from layer l's input to layer l + 1's router. That gives code edits +5-6 % against no guesses. We
  replayed a real trace through a copy of the cache, which matches the engine's own count to 0.002 copies a layer-window.
  A different order of guesses was no better at the same number of copies, and about +1 % at best with 54 % more
  copies. Even a perfect guess would give about +1.7 % at the same number of copies.
- **Lossless compression of the experts in VRAM:** their bytes shrink by about 5 % at most, and decoding them on the
  P100 costs more than the copies it saves.

## Coder

[ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF)
(Apache-2.0) removes half of the routed experts, 256 of 512 in each layer. RCO chose them for code, agentic tool use and
pictures, and the model card says abilities outside that set degrade. We do not use their file. Its allocation list
names the experts it keeps by their index in the full model ("the mask can be reapplied to the original weights").
`FNX_EXPERT_MASK` applies that list to the full IQ3_S or UD-Q4_K_XL weights: the router never picks a dropped expert,
and the ten picks are weighted among themselves as in the pruned model. So this is the Coder's choice of experts with
your file's weights, not ISTA-DASLab's Coder file.

- **Turn it on:** `bash setup.sh /data/flash-next-coder --models /data/flash-next/models --coder` writes a Coder profile
  into its own folder, sharing the model files. `setup.sh` keeps an existing `profile.json`, hence the new folder. By
  hand: `fill_profile.py --coder`, or add `"FNX_EXPERT_MASK": "<this repository>/engine/data/coder_mask.txt"` to a
  profile's `env`.
- **The list:** `engine/data/coder_mask.txt`, one line a layer. `python3 scripts/coder_mask.py ALLOCATION.txt OUT.txt`
  makes it from their
  `tensor-allocation/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.rco-allocation.txt` (revision
  `bba88856f8c3c0c9e40e45f82d05e228b814ac43`), byte for byte.
- **Why it is faster:** each token's ten experts come from 256 a layer instead of 512, so more of them are on the cards
  already. The dropped experts go to RAM first, which leaves the cards' slots to the kept ones. With the templates' RAM
  settings RAM use does not change (every expert is still loaded), so it needs 96 GB like the full profile. With the
  IQ3_S's 64 GB mode it has not been tried.
- **On 32 GB of RAM** (UD-Q4_K_XL only, since 21 Nov 2026): `setup.sh DATA --models ... --model q4_k_xl --coder --ram 32`
  runs this profile on the low-RAM engine, which pins no expert in RAM and never reads a dropped one. Its answers are
  this profile's with 96 GB, bit for bit (the same first-token logits in 150 of 150 requests, KL 0). See "32 GB of RAM".
- **A Q4 Coder file?** ISTA-DASLab publish their Coder as IQ1_M only (29.6 GB, plus the 28.8 GB lookup table shard). On
  21 Nov 2026 we found no UD-Q4_K_XL or other Q4 file cut to the Coder's experts on Hugging Face. The nearest is a
  UD-Q3_K_XL cut to them: Davidmg0815's `Qwen3.8-Flash-Next-UD-Q3_K_XL-256exp-MTP-GGUF`, 32.4 GB plus the same shard,
  with its router converted from F32 to BF16. Our engine loads 512 experts a layer, so it does not load a cut file. The
  mask picks the same experts from Unsloth's own bytes and keeps the router as Unsloth left it. A cut UD-Q4_K_XL would
  only save disk and download: about 73 GB instead of 112 GB. In RAM the 32 GB mode holds only the kept experts anyway.

**Speed.** Our own test chain (the benchmark's fresh prompts and Markdown edit, other texts for the reads and the Python
edit, see "Our rounds"), not `bench/bench.py`. It ran at our production's `FNX_ROUTE_PRIOR=0.15`, full and Coder in the
same test window on 13 Nov 2026, each once on a freshly loaded engine, tok/s:

| Test | IQ3_S | IQ3_S, Coder | UD-Q4_K_XL, 512k | UD-Q4_K_XL, 512k, Coder (two runs) |
|---|---:|---:|---:|---:|
| Fresh writing: 12 new prompts, 300 tokens each | 68.8 | **75.2** (+9 %) | 55.3 | **60.9-61.6** (+10-11 %) |
| Edit: a 4.6 KB Python file with a variable renamed (1,388 tokens) | 116.7-118.8 | **130.2-131.2** (+11 %) | 77.5-77.6 | **110.2-112.6** (+43 %) |
| Edit: a 5,000-character Markdown text with a word replaced (1,228 tokens) | 121.5-122.5 | 133.0-133.9, did not edit | 79.4-83.2 | 102.6-108.5, did not edit |
| Cold read of 36,424 tokens | 943 | **979** (+4 %) | 695 | 751-886 |
| New messages on a running conversation, 1,719 to 20,787 tokens | 665-941 | 738-980 | 459-781 | 571-906 |
| Picture, asked in another language: the answer, time to it | "red and blue" in that language, 3.4 s | "red, blue", 2.9 s | not run | "red, blue", 3.2 s |

With `FNX_EXPERT_RAM_GIB=26` instead of 29 (more of the kept experts on the cards) IQ3_S Coder was not faster (fresh
73.6). UD-Q4_K_XL's reads vary between runs because its RAM is tight (see "Unsloth's UD-Q4_K_XL").

**At λ 0**, the exact routing that `setup.sh --coder` writes, the UD-Q4_K_XL Coder at 512k on 21 Nov 2026 (our test chain,
a freshly loaded engine): fresh writing 59.3 tok/s, the Python edit 100.0-100.9, the Markdown edit 91.1-92.2 (2 of its 5
replacements made), a cold read of 36,424 tokens 802 and writing right after it 61.8, writing code with reasoning 73.6
and edits through an `edit` tool 69.2 (the exact full UD-Q4_K_XL: 50.8 and 44.4; the fast profile: 85.6 and 88.0; both
18-19 Nov). On our code, edit and English tasks (see "Fast UD-Q4_K_XL") it passed 45 of 45 functions, 26 of 26 edits and
16 of 16 English questions.

**What it does to the answers.** It is lossy by design, far more than `FNX_ROUTE_PRIOR` (see "Exact and lossy"):

- **First token:** against the full IQ3_S model, both at 0.15, the first-token logits of our 29 test requests gave KL
  2.2 on average, median 0.15, and the same first token in 23 of 29. UD-Q4_K_XL Coder against full IQ3_S: the same
  first token in 22-23 of 27-29. For scale, in the same windows: full UD-Q4_K_XL (at 0.15) against full IQ3_S (at 0)
  gave KL 0.041 (26 of 27), and our IQ3_S production engine against this build without the mask, both at 0.15,
  KL 0.0034 (29 of 29; at 0 the two give KL 0).
- **The Python edit** (rename a variable): the same text as the full model's, on both files.
- **The Markdown edit,** asked in another language to replace a word in a Markdown text: the full model replaced every
  occurrence, and the Coder returned the text without a single replacement on both files. So its speed in that row is
  the speed of copying the text.
- **The picture question,** asked in another language: the full model answered in that language, the Coder correctly but in English.
- **Code benchmarks:** we have not run any. ISTA-DASLab's card gives, for their own file, SWE-bench Verified 79.20
  (82.80 at BF16) and LiveCodeBench v6 87.43 (the same as BF16). Those are not numbers for the masked IQ3_S or UD-Q4_K_XL.

Use it for code. For general use, and for instructions in languages other than English, keep the full model. We have
not checked it on English prose.

## Fast UD-Q4_K_XL

> ⚠️ **Lossy on purpose.** This profile trades exactness for speed. Its answers are **worded differently** from the exact
> UD-Q4_K_XL profile: the first token differs in about a quarter of our prompts, and the same prompt at temperature 0
> can give a different text from one load to the next. In our tests the *content* held up: code that passes the same
> hidden tests, the same edits, the same English answers (numbers below). That is a test of 87 tasks, not a guarantee.
> It also **may ignore instructions in languages other than English** (in one of them it skipped a word replacement and a
> bug fix it did in English) and answers pictures in English. Use it for code and English. For anything else, or when
> you need the same answer every time, use the exact profile.

The same model file (Unsloth's UD-Q4_K_XL) and the same engine as the exact profile, with every speed lever we have,
including the lossy ones, chosen so that coding does not suffer. Three switches on top of the exact UD-Q4_K_XL 512k
profile:

| Switch | Value | What it does |
|---|---|---|
| `FNX_EXPERT_MASK` | `engine/data/coder_mask.txt` | only the 256 experts a layer that ISTA-DASLab's Coder keeps (see "Coder"): more of them fit on the cards, fewer wait for PCIe. The biggest lever |
| `FNX_ROUTE_PRIOR` | 1.0 | past each token's top 2 experts the router prefers experts already on the cards. Higher was no faster: at 2.0 it wrote at the same speed |
| `FNX_ONEHOP` | 2 | the two cards' halves summed in one pass (rounding only, about 1 %) |

- **Turn it on:** `bash setup.sh /data/flash-next-q4-fast --models /data/flash-next-q4/models --model q4_k_xl --fast`
  (its own folder, sharing the model files), or `fill_profile.py --model q4_k_xl --fast`. Only with UD-Q4_K_XL: we have
  not measured these settings on IQ3_S or Edge0-145B.
- **The engine is the same build** as for every other profile. Nothing to rebuild.

**Speed.** Our own test chain, not `bench/bench.py`: the exact profile and the fast one in the same test window on 18-19
Nov 2026, each on a freshly loaded engine, 512k, tok/s:

| Test | UD-Q4_K_XL, exact | **Fast UD-Q4_K_XL** | |
|---|---:|---:|---:|
| Fresh writing: 12 new prompts, 300 tokens each | 52.3 | **73.9** | +41 % |
| Edit: a 4.6 KB Python file with a variable renamed (1,388 tokens) | 60.2 | **125.1** | ×2.1 |
| Edit: a 5,000-character Markdown text with a word replaced | 63.6 | 126.4 | ×2.0, but see below |
| Cold read of 36,424 tokens | 963 | **1,007** | +5 % |
| Writing right after that read | 47.8 | 65.4 | +37 % |
| Writing code with reasoning (45 tasks, below) | 50.8 | **85.6** | +69 % |
| Edits through an `edit` tool, as a coding agent works (26 tasks) | 44.4 | **88.0** | +98 % |
| Rewriting a whole 127-161 line file with one change | 46.7 | **107.1** | ×2.3 |

Because the routing depends on what the cards hold, the fast profile's speed varies between loads by a few percent:
three more loads of the same profile gave fresh writing 71.5, 71.5 and (256k) 74.5, Python edits 125.0-125.5, writing
code 86.1-89.4, and a deep conversation (58,555 tokens read, then code written) 68.0 / 75.2 tok/s against the exact
profile's 49.7 / 52.2. The 256k profile (`--template profile/flash-next-q4_k_xl-256k.template.json` with `--fast`) ran
as fast as the 512k one.

**Quality.** Our own tasks, written for this test so no model saw them in training (`bench/coding/`, run it yourself
against any OpenAI-style endpoint), reasoning effort low, temperature 0:

- **45 functions** with hidden tests (41 in English): parsers, dynamic programming, graphs, caches, text formatting with
  exact specs.
- **26 edits:** 11 in a coding agent's way (the file comes as a `read` tool result, the model must call `edit` with an
  `oldString` copied exactly, a wrong one is refused as OpenCode does), 4 whole-file rewrites of 127-161 lines with
  tests for every function in the file, and 11 English twins of the tasks asked in another language.
- **16 English questions** with one checkable answer (arithmetic, logic, facts) and 4 open English prompts read by hand.

| | Exact | Fast, λ 1.0: four loads (the last one 256k) | All 11 runs with the mask (λ 0.15-2.0, some with CPU experts) |
|---|---:|---:|---|
| Functions, English (41) | 40 | 41, 41, 39, 41 | 39-41, on average 40.4; a different task missed each time |
| Edits, English (15) | 15 | 15, 15, 15, 15 | 15 every run; no `oldString` ever refused |
| English questions (16) | 16 | 16, 16, 16, 16 | 16 every run |
| Functions and edits asked in another language (15) | 15 | 15, 15, 15, 15 | 14-15 |
| Markdown edit asked in another language (5 replacements) | 5 | 0, 2, 2, 5 | 0-5 |
| A picture (red and blue), asked in another language | answered in that language | "red, blue" (English) | |

The exact profile misses one function too (an expression evaluator). In one load the fast profile missed two (a
variable it forgot to declare `nonlocal` in a sliding median, and an IBAN with hyphens it should have rejected but
crashed on), both of which the exact profile got right; in the other three it missed none. Over this many tasks we see no
loss, but we cannot rule out a small one. The first-token KL against the exact profile is about 2 (the same first token
in 46-47 of 64 prompts): the mask makes it a different model, and λ adds little on top (λ 0.15 alone, without the mask:
KL 0.024, 59 of 64, and only +10 % fresh, +29 % edits).

**What did not help.** Computing the missing experts on the CPU (`FNX_CPU_EXPERTS`, a patch we did not publish) made
every test 1-2 % slower and writing after a long read 21 % slower on our Xeon Bronze 3106; with the mask and λ almost
every expert a token needs is on the cards already. (That was the experiment now on branch `cpu-experts`. The switch as it
is in this release is another implementation: see "Missing experts on the CPU", which has this profile's numbers with
it from another machine.) λ above 1.0 was no faster.

## 32 GB of RAM

> Two profiles run on a machine with **32 GB of RAM**. Both use UD-Q4_K_XL with the Coder's experts (see "Coder") and
> an engine of their own. Build it, then write one of the two profiles (keep the model files on an SSD):
>
> ```bash
> bash build.sh --32g
> bash setup.sh /data/flash-next-q4-coder-32 --models /data/flash-next-q4/models --model q4_k_xl --coder --ram 32   # Coder
> bash setup.sh /data/flash-next-q4-32 --models /data/flash-next-q4/models --model q4_k_xl --fast --ram 32          # ⚠️ fast
> ```
>
> - **Coder, 32 GB** (`--coder`, since 21 Nov 2026): the Coder profile with exact routing (λ 0). It answers as the
>   Coder does with 96 GB, bit for bit. It is still the Coder, a different model from the full one: worse outside code,
>   and it may ignore instructions in other languages than English (see "Coder").
> - ⚠️ **Fast, 32 GB** (`--fast`, since 19 Nov 2026): the fast UD-Q4_K_XL of the section above, lossy in the same way
>   (λ 1.0 and `FNX_ONEHOP=2` on top of the mask). On 32 GB it writes fresh text 1.4x and edits code 1.7-1.9x as fast
>   as the Coder profile.

`build.sh --32g` copies `engine/` to `build-32g/engine-32g`, applies `engine-32g/`'s four patches (`ssd_patch.py`,
`ssd3_patch.py`, `ssd3f_patch.py`, `ssd3g_patch.py`) to the copy and builds it into `build-32g`; `engine/` and `build/`
stay as they are, so no other profile changes. The two profiles (`setup.sh --ram 32`, or `fill_profile.py --model q4_k_xl
--coder --ram 32` and `--fast --ram 32`) name that engine. The exact UD-Q4_K_XL's 64 GB mode runs the same engine
("UD-Q4_K_XL on 64 GB").

Every other profile pins a RAM copy of each expert the cards do not hold (the Coder and the fast UD-Q4_K_XL with 96 GB:
70.5 GiB). The 32 GB mode pins none of them. The model files become the third tier, after VRAM and RAM:

- `FNX_SSD_EXPERTS=1`: an expert's RAM copy is its bytes in the model's files, read when a card needs it. At the load the
  cards' expert slots are filled from the files.
- `FNX_SSD_RAM_GIB=9.5`: a RAM tier of at most 9.5 GiB a card of page-locked slots, in classes by an expert's size,
  sized at the load by need: each class gets slots for the experts of its size the cards do not hold, and 64 more. With
  the Coder mask that is 5,730 experts a card, 8.5 GiB (17.1 GiB over both cards). It is filled at the load with the
  hottest experts the cards do not hold (by the route profile), and it is exclusive with the cards: before a card slot
  is written, the expert it held is copied down into the tier (on the copy engine of that direction, beside the copies
  up; gate|up parts first, so an expert's gate|up part waits only for its slot's gate|up part to come down), and an
  expert copied up from the tier leaves it. Before a prompt read lends expert slots to the prompt path, and when the
  K/V pool borrows slots in a long conversation, their experts go down into the tier too. What neither holds is read
  from the files: while writing by four readers beside each card's copier (`FNX_SSD_COPIERS`), while reading a prompt
  two layers ahead (`FNX_SSD_AHEAD`) into a small page-locked ring.
- `FNX_PF_TAIL_MIB=2700` instead of 4096: with the mask the prompt path used about 2.6 GiB of the 3.8 it borrowed, and
  every slot it does not borrow keeps an expert on the card while a prompt is read.
- `--conversation-cache-mib 1500` instead of 4000 (RAM for parked conversations), and no `FNX_EXPERT_DYN_GIB`: with no
  RAM copies it has nothing left to save.

With the Coder mask 35.9 GiB of experts can ever be picked. The cards hold 19.7 GiB of them and the RAM tier the other
17.1 GiB, so every expert a token needs is in VRAM or in RAM: while writing, the tier served all but a few of the misses
in our runs (100 %, rounded). A prompt read still takes about 3.5 GiB a pass from the files, the experts its borrowed
slots pushed out of the full tier. λ changes how often a card misses, not where a miss is served from. At λ 0 the Coder
profile misses more often than the fast one, and each miss here moves two experts across PCIe: the one coming up from
the tier, and the one its slot held, going down into it. So the Coder profile loses more against 96 GB than the fast one.

**Speed.** We have no 32 GB machine. We ran the profiles on our 96 GB server in a memory cgroup of 28 GiB without swap
(`systemd-run --user --scope -p MemoryMax=28G -p MemorySwapMax=0`), which counts the page-locked RAM, the engine's own
memory and the page cache, so that the system and the picture encoder of a real 32 GB machine still have room. The model
files are on the server's SAS SSD array (0.5-1 GB/s here). Our own test chain on 21 Nov 2026, the three in one test
window, each on a freshly loaded engine, 512k, tok/s:

| Test | Coder, 96 GB | **Coder, 32 GB** | ⚠️ Fast, 32 GB |
|---|---:|---:|---:|
| Fresh writing: 12 new prompts, 300 tokens each | 59.3 | **50.1** | 68.9 |
| Edit: the Python file (1,388 tokens), three runs | 100.0 / 100.8 / 100.9 | **70.2 / 75.3 / 75.4** | 114.2 / 124.0 / 124.5 |
| Edit: the Markdown text, asked in another language, three runs | 91.1 / 92.2 / 92.2 | 57.0 / 66.5 / 66.6 | 115.5 / 125.6 / 125.3 |
| Cold read of 36,424 tokens | 802 | **987** | 987 |
| Writing right after that read | 61.8 | 41.8 | 51.3 |
| Reads of 6,000 / 12,000 / 18,000 / 24,000 characters (s) | 3.13 / 5.17 / 6.31 / 10.11 | 8.86 / 5.28 / 6.72 / 8.96 | 3.58 / 4.37 / 5.38 / 8.72 |
| Reads of 36,000 / 48,000 / 72,000 characters (tok/s) | 890 / 842 / 864 | 997 / 883 / 957 | 1,005 / 949 / 925 |
| Writing code with reasoning (the 45 functions) | 73.6 | **54.0** | 78.8 |
| Edits through an `edit` tool, as a coding agent works (26) | 69.2 | **42.4** | 81.3 |
| The load (s) | 215 | 315 | 300 |

- **What λ 1.0 and `FNX_ONEHOP=2` buy on 32 GB** (the fast column against the Coder's): fresh writing ×1.38, code
  edits ×1.65-1.88 (third runs), writing code ×1.46, edits through the `edit` tool ×1.92, writing right after the long
  read ×1.23, and a new 6,000-character prompt right after that read in 3.6 s instead of 8.9 s. The long reads cost the
  same in both. Against its own speed with 96 GB, the Coder profile on 32 GB keeps 85 % in fresh writing, 75 % in code
  edits, 73 % writing code and 61 % in the `edit` tool's edits.
- **Answers, Coder:** the first-token logits of all 150 requests were the Coder's with 96 GB, bit for bit (KL 0, the
  largest difference 0.000), and every answer was the same to the character: 45 of 45 functions with hidden tests (41
  of 41 in English), 26 of 26 edits (15 of 15 in English, no `oldString` refused), 16 of 16 English questions, and the
  Markdown edit asked in another language with 2 of its 5 replacements, as with 96 GB. Where an expert's bytes come from does
  not change what is computed, and at λ 0 the routing does not depend on what the cards hold.
- **Answers, fast (same window):** 44 of 45 functions (it failed a rotation task that the Coder profile passed), 26 of
  26 edits, 16 of 16 English questions. Against the Coder with 96 GB the first token was the same in 58 of the first 64
  requests (KL 0.43 on average, median 0.012).
- **Reads vary between windows:** here the 36k read ran at 987 on 32 GB against 802 with 96 GB; on 19 Nov it was the
  other way round (754 against 909, below). We have not found why. UD-Q4_K_XL's reads depend on what the page cache
  holds (see "Unsloth's UD-Q4_K_XL").

**The fast profile's first runs** (19 Nov 2026), against the fast profile with every expert pinned (96 GB), on the
engine as it is now (the evening's) and on its first build of the afternoon, whose tier took 9.5 GiB a card whatever it
needed, kept the K/V pool's borrowed slots' experts nowhere and copied each expert down whole:

| Test | Fast, 96 GB | **Fast, 32 GB mode** | its first build |
|---|---:|---:|---:|
| Fresh writing: 12 new prompts, 300 tokens each | 69.9 | **67.1** | 68.2 |
| Edit: the Python file (1,388 tokens), three runs | 125.4 | 107.0 / 124.1 / 124.3 | 116.5 / 123.0 / 124.4 |
| Edit: the Markdown text, three runs | 123.8 | 110.9 / 124.3 / 125.3 | 118.7 / 121.3 / 125.2 |
| Cold read of 36,424 tokens | 909 | 754 | 770 |
| Writing right after that read | 72.9 | 63.6 | 56.9 |
| Reads of 6,000 / 12,000 / 18,000 / 24,000 characters (s) | 2.95 / 5.07 / 6.07 / 10.15 | 5.26 / 5.44 / 6.51 / 10.83 | 3.44 / 5.30 / 6.49 / 10.39 |
| Reads of 36,000 / 48,000 / 72,000 characters (tok/s) | 908 / 845 / 867 | 843 / 777 / 789 | 850 / 720 / 747 |
| Writing code with reasoning (the 45 functions) | 85.6 ¹ | 79.7 | 80.5 |

¹ The fast profile's first load on 18-19 Nov ("Fast UD-Q4_K_XL").

- **Answers (fast, 19 Nov):** the 45 functions with hidden tests all passed (41 of 41 in English), the 16 English
  questions all right, on both builds. Where an expert's bytes come from does not change what is computed, but with
  λ 1.0 the routing depends on what the cards hold, so as with the fast profile on 96 GB the answers vary a little
  between loads: against the fast profile with pinned copies the first token was the same in 27 of 27 prompts (KL
  0.010-0.016, an earlier build of this mode).
- **RAM, both profiles:** at most 19.6 GiB page-locked (the 17.1 GiB tier, the 0.8 GiB prompt ring, the engine's own
  pinned buffers; the fast profile's first build 21.7), at most 22.5 GiB with the engine's own memory (21 Nov, both
  profiles; the top while loading), and the lookup table's pages in the page cache, which Linux gives back when it needs
  them (the engine had up to 5 GiB of them mapped: VmRSS at most 27.3 GiB). The picture encoder (`strata-vision`, a
  process of its own) adds about 1.2 GB.
- **The load** took 300-315 s: 25 s of it filling the RAM tier from cold files.
- **The disk matters.** Every load fills the cards' slots and the RAM tier from the files (about 35 GiB of experts), and
  each prompt pass reads a few GiB. An NVMe SSD will do better than our SAS array; a hard disk or a network share will
  be slow.
- **With less free RAM** lower the tier (`fill_profile.py --ssd-ram-gib 8`, or `FNX_SSD_RAM_GIB` in `profile.json`): more
  misses then come from the files. An earlier build of this mode, whose tier gave up held experts while it still had
  empty slots and so held only about half of what it could, wrote fresh text at 34-40 tok/s and read 6,000 characters in
  14-17 s: roughly what a tier too small for the work costs.
- **Long contexts:** the K/V pool borrows expert slots as a conversation grows past 29,376 positions. Their experts go
  down into the tier first (a full tier gives up its coldest for them), and slots the pool gives back are filled from it.
- **Only with the Coder's experts.** The switches also work without the mask, and at λ 0 the answers would stay exact,
  but the full UD-Q4_K_XL has 52 GiB of experts the cards do not hold against a tier of 19 GiB at most. In the same
  28 GiB cgroup it wrote fresh text at 5-9 tok/s (our exact UD-Q4_K_XL with every expert pinned: 53.3 in the same
  session), with the tier serving 74-83 % of the misses and the rest read from the files, and we stopped the run. That
  is why `--ram 32` needs `--coder` or `--fast`. With 64 GB the full model has an exact mode of its own: see
  "UD-Q4_K_XL on 64 GB".

## UD-Q4_K_XL on 64 GB

> The **exact** UD-Q4_K_XL (λ 0: the same answers as with 96 GB) on a machine with **64 GB of RAM**, at the full 524,288
> positions. It runs the 32 GB mode's low-RAM engine; build it, then write the profile (keep the model files on an SSD:
> the faster it is, the faster every new prompt is read):
>
> ```bash
> bash build.sh --32g
> bash setup.sh /data/flash-next-q4-64 --models /data/flash-next-q4/models --model q4_k_xl --ram 64
> ```

The 96 GB profile pins a RAM copy of every expert: 52.1 GiB of the experts the cards do not hold, and 18.4 GiB of those
in the slots the K/V pool may borrow. This mode pins none of them and keeps the profile's other settings (λ 0, YaRN to
524,288); `setup.sh --ram 64` with `--model q4_k_xl` (or `fill_profile.py --model q4_k_xl --ram 64`) sets:

- `FNX_SSD_EXPERTS=1` and `FNX_SSD_RAM_GIB=25`: of the 17,885 experts a card does not hold (26.0 GiB a card) the RAM
  tier takes 94.8 %, the hottest by the route profile; the coldest come from the model's files when a card needs them.
  The tier works as in the 32 GB mode (sized by need, exclusive with the cards, the K/V pool's and the prompt path's
  borrowed slots' experts kept in it); here 25 GiB does not hold every expert, so all of its classes are scaled down alike.
- `FNX_SSD_AHEAD=1`: a prompt pass reads the experts that are in neither tier one layer ahead, into a ring of two.
- `--conversation-cache-mib 1000` (RAM for parked conversations), and no `FNX_EXPERT_DYN_GIB`.

We have no 64 GB machine: as for the IQ3_S's 64 GB mode, we ran it on our 96 GB server in a memory cgroup of 58 GiB
without swap, with the model files on the server's SAS array (about 0.5 GB/s for these reads). Our own test chain on
19 Nov 2026, tok/s, against the 96 GB profile in the same session:

| Test | Exact, 96 GB | **Exact, 64 GB mode** |
|---|---:|---:|
| Fresh writing: 12 new prompts, 300 tokens each | 53.3 | **37.6** |
| Edit: the Python file (1,388 tokens), three runs | 63.2 / 61.9 / 61.8 | 30.6 ¹ / 43.0 / 43.1 |
| Edit: the Markdown text, three runs | 64.4 / 65.0 / 65.1 | 35.0 ¹ / 46.5 / 46.8 |
| Cold read of 36,424 tokens | 776 | 429 |
| Writing right after that read (200 tokens) | 49.0 | 15.4 |
| Reads of 6,000 / 12,000 / 18,000 / 24,000 characters (s) | 4.0 / 5.5 / 6.8 / 10.9 | 23.6 / 23.7 / 24.2 / 46.4 ² |
| Reads of 36,000 / 48,000 / 72,000 characters (s) | 13.1 / 17.6 / 25.7 | 26.3 / 49.0 / 53.3 ² |

¹ The first run of each edit reads its prompt: one pass from the files. ² On the build before the copies down went in
two parts (reading does not use them; that build wrote 3-10 % slower).

Deep in the 512k context (`globoko_prof`: the same text read to about 39k, 134k, 284k and 510k tokens, each read
reusing the one before, then 700 tokens written), against our 96 GB production's deep reads of 18 Nov (`n18g1`, which
writes 120 tokens after each):

| Depth | Read (tok/s), 96 GB | **64 GB mode** | Writing there, 96 GB | **64 GB mode** |
|---|---:|---:|---:|---:|
| 39k | – | 538 | – | 28.6 |
| 134k | 880 | 535 | 47.7 | 31.9 |
| 284k | 827 | 396 | 42.4 | 29.5 |
| 501k / 510k | 763 | 368 | 35.1 | 23.5 |

- **Answers:** the first-token logits were those of the 96 GB profile, bit for bit, in 19 of 19 and 27 of 27 requests
  (KL 0) in our two rounds. Where an expert's bytes come from does not change what is computed.
- **Writing** runs at about 70 % of the 96 GB profile's (fresh text 71 %, edits 69-72 %). The cards hold as many experts
  as with 96 GB, so they miss as often, and each miss now moves two experts across PCIe: the one coming up from the tier
  and the one its slot held, going down into it.
- **Reading is bound by the disk.** A prompt pass (any new prompt longer than 144 tokens, and each 16,384 tokens of a
  long one) reads about 13.5 GB from the files (18 GB deep in a long context, where the K/V pool has borrowed slots):
  the experts in neither tier, and those the prompt path's borrowed slots pushed out of the full tier. That is about
  23 s on our array. An NVMe SSD at 3 GB/s would need about 5 s a pass.
- **Writing right after a long read** starts slowly: the pass pushed experts out of the tier, and the first few hundred
  tokens read them back from the files (after the 39k read, 4.5 GB over its 700 tokens). Over 700 tokens it averaged
  28.6 tok/s, over the first 200 after the 36k read 15.4.
- **512k works:** at 284k tokens the K/V pool had borrowed 1,198 expert slots a card; their experts went into the tier,
  and slots the pool gave back were filled from it (43 of 44 and 45 of 45 in our run, the rest from the files).
- **RAM:** at most 55.5 GiB in the tests above (52.4 GiB page-locked: the 50 GiB tier, the prompt ring of about 0.4 GiB
  a card and the engine's own buffers; up to 4 GiB of the engine's own), 56.9 GiB in the deep reads (the ring grows with
  the passes), the rest page cache; about as much as the IQ3_S's 64 GB mode (55.6 at its load). A real 64 GB machine
  shows Linux about 62 GiB, so leave little else running.
- **A bigger tier** (`fill_profile.py --ssd-ram-gib 26`, 98.6 % of the experts) read 15-20 % faster (a 36k read 487, 6,000
  characters 19.1 s) and wrote 3.7 % faster, but took up to 57.3 GiB, and the deep reads add about 1.4 GiB to that (we
  did not run them with it): only for a machine that runs nothing else, and not for the deepest contexts.
- **The load** takes about 460 s on our array: it fills the cards' slots and the tier, 35.9 GiB of experts, from the files.

## Edge0-145B

[Edge0/Edge0-145B-NVFP4](https://huggingface.co/Edge0/Edge0-145B-NVFP4) (revision `cf9b3679`, the Edge0 Community Model
License 1.0) is Qwen3.8-Flash-Next with its routed experts moved into a latent space. In each layer D maps a token's 2,560
values into 8 groups of 1,792; each of the 512 experts belongs to one group and works there (gate|up 640 x 1792, down
1792 x 640, in NVFP4); their outputs are summed per group, and U takes the sum back to 2,560. The router, the dense layers,
the lookup table and the MTP draft layer are Flash-Next's byte for byte (we compared them), so the same tokenizer, draft
layer and picture projector work with it. 145B parameters, 6.6B active. Its authors report it a little better than
Flash-Next at agentic coding and about equal at reasoning (below); we have not measured that.

`setup.sh DATA --model edge0` downloads its four files into `DATA/models/edge0-145b/` (57.3 GB: the skeleton GGUF with the
dense layers and the tokenizer, 6.0 GB; `experts.bin`, 47.6 GB; `latent_dense_q8.bin` with D and U, 3.7 GB; `labels.bin`)
and the IQ3_S's second shard (28.8 GB), which holds the lookup table. Give `--models` the IQ3_S's folder to share that
shard. The engine maps Edge0's files as they are (`FNX_LATENT`); nothing is converted. The profile is
`profile/flash-next-edge0-512k.template.json` (524,288 positions with YaRN x2, as the IQ3_S profile);
[docs/SWITCHES.md](SWITCHES.md#the-edge0-145b-profile) lists what differs.

**Speed,** tok/s. The first column is `bench/bench.py` as in "Our numbers" (17 Nov 2026 in a test window, 07:16-07:25,
a freshly loaded engine, the profile written by `profile/fill_profile.py`), on this folder's sources of then built with
prompt-path jobs of 96 rows (`e56c3f60`; see "Build"), our Edge0 production engine since that day. The others are our own
test chain (see "Our rounds"), round `n17e2` of the same morning: that engine, and our production until then (`f6088fde`,
64 rows, `FNX_PF_JOBV=7`). All at `FNX_ROUTE_PRIOR=0`:

| Test | bench.py | Round `n17e2`: 96 rows, mode 6 | Round `n17e2`: 64 rows, mode 7 |
|---|---:|---:|---:|
| Fresh writing: 12 new prompts, 300 tokens each | **55.0** | 55.15 | 54.81 |
| Edit, Python (the benchmark's file; in our rounds our 4.6 KB file, 1,388 tokens) | **96.6** | 94.5 | 94.5 |
| Edit, Markdown (1,228 tokens) | **98.9** | 98.9 | 98.5 |
| Cold read (bench.py 38,862 tokens, our rounds 36,424) | **691** | 689.3 | 668.1 |
| Writing right after that read | 57.1 | 49.7 | 49.0 |
| New messages on a running conversation (bench.py 2,029-20,243 tokens, our rounds 1,719-20,787) | 535 / 612 / 637 / 607 / 686 / 647 / 669 | 497 / 608 / 616 / 603 / 684 / 659 / 670 | 481 / 588 / 601 / 586 / 664 / 639 / 650 |
| Picture (96 x 96 PNG): time to the answer; writing after it | "Rdeča in modra", 5.1 s; 43.3 | "Rdeča in modra", 1.9 s; 42.0 (round `edge0v`, 15 Nov) | |
| Load, until the server reports loaded | 215 s | 220 s | 225 s (round `n17e3`) |

- **Prompt-path jobs of 96 rows and kernel mode 6** (`build.sh`'s default, `FNX_PF_JOBV=6`; since 17 Nov 2026), as
  for UD-Q4_K_XL. In round `n17e2` the 36k read went from 668.1 tok/s (64 rows, mode 7) to 686.1 (96 rows) and 689.3
  (mode 6; +3.2 %), medium reads +2.5-3.4 %, writing unchanged, the same first-token logits in 27 of 27 requests (KL 0).
  It gains less than UD-Q4_K_XL: its prompt path also computes D and U, which the size of the jobs does not touch. The benchmark on
  15 Nov, on the 64-row build with mode 7: fresh 55.1, edits 96.6 / 99.1, a cold read 669, medium reads 519 / 592 / 615 /
  587 / 666 / 627 / 650, the picture 5.1 s; 46.3, load 210 s.

- **Experts on the cards** are what counts, as for UD-Q4_K_XL. With D and U whole on both cards and
  `FNX_EXPERT_RAM_GIB=36`, 4,603 experts were on the cards: fresh 44.9, edits 56.3 / 56.5, a 36k read 575. At 31.5,
  7,099: 50.7, 81.0 / 83.9 and 577. With D and U split by group across the cards (`FNX_LAT_SPLIT=1`, 1.74 GiB a card
  less) and 28, 9,041: 54.9, 94.5 / 98.4 and 658. Below 28 the engine moves experts back to RAM itself (at 26.5: 9,017).
- **Why it is slower than IQ3_S** (in the benchmark 17 % in fresh writing, 13-15 % in edits, 32 % in reading): D and U are
  dense, 73 million multiply-adds a token and layer, more than its ten experts. Each card computes half of them and reads half of their 3.7 GB at every
  step, and a layer has two exchanges more than Flash-Next's.
- **What the engine adds** (`history/patches/edge0_patch*.py`): an NVFP4 type in the P100 kernels for writing and for
  prompts (64-value blocks, four UE4M3 scales, the E2M1 values exact in FP16; the scales are divided by 16 so that FP16
  sums cannot overflow, and the experts' tail scales take it back); the latent branch in writing and in both prompt
  variants; D and U by group across the cards.
- **Checked:** a layer recomputed in NumPy in FP64 from the engine's own inputs (`FNX_LAT_DUMP`) matched with cosine
  0.99992 and a relative error of 1.3 % (FP16 rows and sums); 53-79 % of the draft layer's drafts are accepted in fresh
  writing and 95 % in edits, so the model's outputs are what Flash-Next's draft layer expects. With `FNX_LATENT` unset
  these sources gave our UD-Q4_K_XL production engine's first-token logits in 18 of 18 requests (KL 0, round `izdaja1`)
  and its speeds.
- **In a smaller language it is weaker than Flash-Next.** Of 30 short questions in one (other prompts than the benchmark's),
  14-18 were answered in a neighbouring language, or with Chinese words in between, against 5 for
  Flash-Next IQ3_S. The same with the prompt path in FP32 (`FNX_LAT_F32=1`), so it is the model, not the port. Longer
  answers in it mix in foreign words. We have not checked its English apart.
- **Pictures** work with ISTA-DASLab's projector: our picture question was answered right.
- **RAM:** 96 GB. It keeps 28 GiB of experts and the 26.8 GiB lookup table in RAM, about 80 GiB once loaded (10-13 GiB
  were available on ours).
- **Its authors' numbers** (Edge0's model card, not ours), Edge0-145B against Qwen3.8-Flash-Next: DeepSWE 1.1 64.6 / 58.7,
  Terminal-Bench 2.1 86.5 / 83.3, HLE 35.4 / 35.9, GPQA Diamond 90.4 / 91.7, IFBench 80.6 / 81.3, AA-LCR 79.3 / 79.1.

## Requirements

- **Linux, x86-64.**
- **Two Tesla P100 16 GB (PCIe).** The engine is built for exactly two cards of compute capability 6.0 and refuses
  others. It never uses peer-to-peer access or NVLink: the cards exchange their sums through pinned host memory.
- **PCIe Gen3 x16 for each card.** Experts that are not in VRAM are copied from RAM while it runs (see "Other machines").
- **96 GB of RAM**, or **64 GB** with the IQ3_S's 64 GB mode (see "64 GB of RAM"). The default profile keeps a
  pinned RAM copy of every expert (about 47 GiB) and the model's 26.8 GiB lookup table (the second shard) in RAM. Once
  loaded it holds 82-85 GiB of the 91.8 GiB Linux sees on our server; during the load it needs 8.4 GiB more, freed at
  the end. UD-Q4_K_XL and Edge0-145B need 96 GB too (see "Unsloth's UD-Q4_K_XL" and "Edge0-145B"), except the
  UD-Q4_K_XL's **64 GB mode** (exact, the model files on an SSD; see "UD-Q4_K_XL on 64 GB") and the **32 GB mode**
  of UD-Q4_K_XL with the Coder's experts, exact (the Coder's answers) or fast (lossy), the model files on an SSD (see
  "32 GB of RAM").
- **Disk:** 83.6 GB for the IQ3_S shards (UD-Q4_K_XL: 111.3 GB; Edge0-145B: 57.3 GB plus the IQ3_S's 28.8 GB second shard), 0.9 GB for the picture projector, 0.8 GB for the MTP
  draft layer (another 6 GB while you prepare it). The IQ3_S load reads 48 GB from disk: about 100 s of the 5 minutes
  on ours (0.5 GB/s).
- **CUDA 12.x** (CUDA 13 dropped sm_60) with a host compiler it accepts (CUDA 12.4: gcc 13 at most), CMake 3.22 or newer,
  git, and a driver that supports both CUDA 12 and Pascal.
- **Python 3.10 or newer** for Strata's server and tools.
- **`iommu=pt`** (or the IOMMU off) on Intel boards with VT-d: with translation on, our host-to-card copies ran at
  7.6-8 GB/s instead of about 12.

## Install

Three commands, after the requirements above. `/data/flash-next` is any folder with about 95 GB free; everything but the
engine goes there.

```bash
git clone https://github.com/Megla123/Scream-P100.git && cd Scream-P100
bash build.sh                          # the engine: build/split/strata-split-2, about 20 minutes
bash setup.sh /data/flash-next         # Strata v0.2.9, the model (85 GB download), tokenizer, MTP layer, pictures, run config
bash run.sh /data/flash-next           # the server on http://127.0.0.1:8080/v1, loaded after about 5 minutes
```

- `bash setup.sh /data/flash-next --ram 64` writes the 64 GB mode's profile; `bash setup.sh /data/flash-next-q4 --model q4_k_xl`
  downloads and sets up Unsloth's UD-Q4_K_XL instead of the IQ3_S file (112 GB), `bash setup.sh /data/edge0 --model edge0`
  Edge0-145B (87 GB, of which the IQ3_S's second shard is 28.8 GB; `--models` the IQ3_S's folder shares it). One `DATA` folder holds one profile, so
  give each model its own folder, or `--models` the same model folder to share the downloads. `--coder` (with either
  file) writes a Coder profile (see "Coder").
- `bash setup.sh /data/flash-next --check` only reports what is there and what is still to do.
- `setup.sh` skips every step whose result is already there, so after an interruption you run it again; downloads
  resume. `--models DIR` uses model files you already have (they are checked against SHA-256), `--no-pictures` leaves
  out the picture encoder and its 0.9 GB projector, `--route-prior 0.15` writes our production setting (lossy, see
  "Exact and lossy"). It finds the two P100 with `nvidia-smi` and names them in the run config.
- `bash run.sh /data/flash-next --port 8080 --host 127.0.0.1` checks the engine's libraries, free RAM and the cards
  before it starts the server. Stop it with Ctrl+C and check with `nvidia-smi` that the cards are free.
- With the server running, `python3 bench/bench.py --strata-dir /data/flash-next/strata-v0.2.9 --wait` measures it
  (see "Benchmark and compare").

The sections below say what each script does and how to do the same by hand. They use these names:

```bash
P100=$HOME/Scream-P100                 # this repository
DATA=/data/flash-next                  # the folder setup.sh fills
STRATA=$DATA/strata-v0.2.9             # Strata's server and tools, at v0.2.9
MODELS=$DATA/models                    # the downloaded model files
PREP=$DATA/prep                        # the files made from them (tokenizer, MTP draft layer)
```

## Build

```bash
cd "$P100" && bash build.sh            # nvcc from PATH; or: CUDA=/usr/local/cuda-12.4 JOBS=8 bash build.sh
cd "$P100" && PF_JOB=64 bash build.sh  # the default until 17 Nov 2026: prompt-path jobs of 64 rows (the same bits, long prompts read slower)
```

`build.sh`:

1. fetches llama.cpp at `3cf03257f219afbe7334045ff7c6a06ac68c627d`, the commit Strata v0.2.9 and v0.2.10 both pin, into
   `third_party/llama.cpp` (only its ggml-cuda headers are used; ggml itself is not built);
2. regenerates `engine/src/iq3s_x.cuh` from that checkout and stops if it differs from the shipped one;
3. configures and builds `build/split/strata-split-2`, with production's settings: Release, `sm_60`, 2 cards,
   `-DSTRATA_SPLIT_PF_JOB=96`, `--use_fast_math --expt-relaxed-constexpr`, and `engine/p100_compat.h` force-included in
   every CUDA source. Prompt-path jobs of 96 rows are our production for UD-Q4_K_XL since 16 Nov 2026 and for IQ3_S and
   Edge0-145B since 17 Nov: against 64 rows the same bits, and a 36k read 32.7 % (with kernel mode 6), 5.3 % and 3.2 %
   faster. `PF_JOB=64` sets `-DSTRATA_SPLIT_PF_JOB=64`, the earlier build (the CMake option's own default). Either
   binary runs every model;
4. refuses a binary that can call a CUDA peer-access function, and warns if `ldd` cannot find the CUDA libraries.

It stops early, with a message, if the toolkit is not CUDA 12 or the host compiler is newer than that toolkit accepts
(set `HOSTCXX=g++-13`). A full build took 17.5 minutes on our two Xeon Bronze 3106 (`kernels_p2.cu` alone most of it).
Each compile job takes 1-2 GB of RAM. Do not build on the machine while the engine is loaded: it pins most of the RAM,
and a build beside it once hung our server.

The rebuilt binary will not be byte-identical to ours, because the source path is compiled in (the default location of
`engine/data/`). [docs/PROVENANCE.md](PROVENANCE.md) lists the SHA-256 of every source file, and the copies here
match them: our Edge0 production engine's sources (`e56c3f60`) with 18 Nov's switch in four files, which we compiled on
17 Nov as `a7717235` but have not run in a round or in the benchmark (see "Known limitations").

## Prepare the model files (what setup.sh does)

Strata v0.2.9 is the server, and its tools prepare the files. `setup.sh` clones it into `$STRATA`; by hand:

```bash
git clone https://github.com/Niko1221/Strata.git "$STRATA"
cd "$STRATA" && git checkout v0.2.9          # commit c62d5e3a15b40ea51c96aae9e8d36928965f53ab
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export STRATA_GGUF_PY=$P100/third_party/llama.cpp/gguf-py     # llama.cpp's gguf-py, fetched by build.sh
```

The commands in this section are Strata's tools as their own help describes them in v0.2.9. Our files were made in
October with an older Strata; we have not run these commands from v0.2.9 ourselves. Run them from `$STRATA`.

**The model.** From [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF),
revision `ed59f92082b1e93c0e96d60a8b11aab089b52f09` (the one Strata pins), into `$MODELS`:

| File | Bytes | SHA-256 |
|---|---:|---|
| `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | 54,817,524,224 | `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3` |
| `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` | 28,800,138,432 | `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113` |
| `mmproj-Qwen3.8-Flash-Next-BF16.gguf` (pictures only) | 907,543,008 | `b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0` |

**Or UD-Q4_K_XL** (`setup.sh --model q4_k_xl`), from [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF),
folder `UD-Q4_K_XL`, revision `084c631ac221016019d6e0a863afe92d90edd3b0`, with the same projector from ISTA-DASLab:

| File | Bytes | SHA-256 |
|---|---:|---|
| `Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf` | 10,946,618 | `acc44040f74d0e55fb89c3967056cce5dbda1bcc52e909c3ba6fc72b5e9c0858` |
| `Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf` | 49,720,539,552 | `45792ae869072d8229384c51c7c73dd959e191505252b41dd71852d9746f5ce4` |
| `Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf` | 32,803,030,176 | `8c76e79d444b16a663d9c8db54e585ed3b1da13eebd2619c37b0c355da803c82` |
| `Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf` | 28,800,138,432 | `5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36` |

The fourth part is the same lookup table as IQ3_S's second shard: the two files differ only in two header bytes (the
part's number and count). The tokenizer folder made from the first part is byte-identical to the one made from the IQ3_S
file.

`setup.sh` downloads them with `curl` (resumable; set `HF_TOKEN` if Hugging Face asks for one) and checks them against
the tables. By hand, for example with the Hugging Face CLI, one file at a time, then `sha256sum`:

```bash
hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
    --revision ed59f92082b1e93c0e96d60a8b11aab089b52f09 --local-dir "$MODELS"
mv "$MODELS"/IQ3_S/*.gguf "$MODELS"/   # the IQ3_S shards sit in an IQ3_S folder of that repository
```

**The tokenizer folder** (vocabulary, merges and chat template, taken from the GGUF's metadata):

```bash
.venv/bin/python tools/strata_tokenizer.py --gguf "$MODELS"/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --out "$PREP"
# writes $PREP/tokenizer/
```

**The MTP draft layer.** The GGUF has no MTP head. Strata's tools read its 31 tensors (5.2 GB) from Qwen's BF16
checkpoint with HTTP range requests (at a pinned revision, checked against SHA-256), pack them and write the engine's
runtime files:

```bash
.venv/bin/python tools/mtp_fetch.py inventory --out "$PREP"/mtp-bf16
.venv/bin/python tools/mtp_fetch.py fetch --out "$PREP"/mtp-bf16
.venv/bin/python tools/mtp_fetch.py verify --out "$PREP"/mtp-bf16
.venv/bin/python tools/mtp_pack.py --src "$PREP"/mtp-bf16 --experts q2_0 --out "$PREP"/mtp-q2_0.gguf
.venv/bin/python tools/mtp_rt.py --gguf "$PREP"/mtp-q2_0.gguf --out "$PREP"/mtp-rt
# $PREP/mtp-rt holds dense.bin, dense.txt and experts.bin (Strata's 2-bit draft experts)
.venv/bin/python ../scripts/mtp_q4.py "$PREP"/mtp-bf16 "$PREP"/mtp-rt/experts-q4_0.bin
# the draft experts as Q4_0 from the BF16 tensors (1.4 GB), for FNX_MTP_EXPERTS=q4_0 (the UD-Q4_K_XL profiles);
# $PREP/mtp-bf16 and mtp-q2_0.gguf can go afterwards
```

The SHA-256 of our MTP and tokenizer files are in [docs/HISTORY.md](HISTORY.md#our-prepared-files), to compare.

**The draft vocabulary.** The draft layer may only propose tokens from a subset. `engine/data/draft_vocab_sl.bin` is
the one we run and measured with: sFNX's English and code subset (`draft_vocab_en.bin`, 40,525 tokens) plus 8,621
Slovenian word pieces, 49,146 in all. For English only, `fill_profile.py --draft-vocab "$P100"/engine/data/draft_vocab_en.bin`
takes sFNX's subset; for another language build one with Strata's `tools/draft_vocab.py --corpus` (see its help). The
choice changes speed, never the answers: every drafted token is checked by the full model.

**The picture encoder** (optional). Strata's `strata-vision`, built from the v0.2.9 checkout against the same llama.cpp:

```bash
CC=gcc-13 CXX=g++-13 CUDAHOSTCXX=g++-13 cmake -S tools/vision -B build-vision -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_DIR="$P100"/third_party/llama.cpp -DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DCMAKE_CUDA_HOST_COMPILER=g++-13
cmake --build build-vision --target strata-vision -j 6        # $STRATA/build-vision/bin/strata-vision
```

These are the settings our encoder was built with. The profile runs it on the CPU (`"gpu": false`), so the cards' memory
stays with the model.

## Run (what run.sh does)

`setup.sh` writes the run config to `$DATA/profile.json` with `profile/fill_profile.py` and keeps it on later runs, so
you can edit it. By hand, the script checks that every file it names exists:

```bash
cd "$P100"
python3 profile/fill_profile.py --models "$MODELS" --mtp "$PREP"/mtp-rt --tokenizer "$PREP"/tokenizer \
    --vision-exe "$STRATA"/build-vision/bin/strata-vision --logs "$DATA"/logs --out "$DATA"/profile.json
# without --vision-exe: no pictures; --route-prior 0.15: our production setting (lossy); --gpu 2,3 if the P100 are
# not cards 0 and 1; --exe if you built elsewhere than build/; --draft-vocab for another draft vocabulary;
# --ram 64: the 64 GB mode; --model q4_k_xl: UD-Q4_K_XL (profile/flash-next-q4_k_xl-512k.template.json; its 256k one
# with --template profile/flash-next-q4_k_xl-256k.template.json); --model edge0: Edge0-145B (its four files in
# "$MODELS"/edge0-145b, the IQ3_S's second shard in "$MODELS"); --coder: only the Coder's experts (lossy)
```

`run.sh` then starts Strata's server with it from the v0.2.9 checkout, which by hand is:

```bash
cd "$STRATA"
.venv/bin/python serve/server.py --engine strata --config "$DATA"/profile.json --port 8080 --host 127.0.0.1
```

`LD_LIBRARY_PATH` must lead to the CUDA 12 libraries the engine was built against (ours is unset: Ubuntu's package puts
them in `/usr/lib/x86_64-linux-gnu`). The engine logs to the config's `"log"`. `GET /health` answers `"loaded": true`
after about 5 minutes; then the API is at `http://127.0.0.1:8080/v1`.

**What the profile sets** (every switch in [docs/SWITCHES.md](SWITCHES.md)):

| Key or argument | Value | Meaning |
|---|---|---|
| `"gpu"` | `"0,1"` | the two P100 as `nvidia-smi` numbers them (`setup.sh` finds them) |
| `--native` | shard 1 | the model; shard 2 is found beside it |
| `--mtp`, `--draft-vocab` | the MTP folder, `draft_vocab_sl.bin` | the draft layer and the tokens it may propose |
| `--max-context` | 524288 | with `FNX_ROPE_SCALE=2 FNX_YARN_ORIG_CTX=262144` (YaRN x2); longer requests get HTTP 400 |
| `--rope-scaling none` | optional | keep native RoPE frequencies without interpolation. Remove `--rope-scale`, `FNX_ROPE_SCALE` and `FNX_YARN_ORIG_CTX` first. The engine warns above the original trained length and still checks the model's rotary type and unsupported keys |
| `--spec`, `--lookup` | 4, 15 | MTP draft depth; prompt-lookup drafts of up to 15 tokens (edits) |
| `--conversation-cache-mib` | 4000 | parked conversations in RAM, so returning to one does not read it again |
| `--batch` | 1 | one request at a time |
| `--vision` | | pictures through the encoder |

The `env` block holds 38 `FNX_*` switches. The ones that matter most for speed: `FNX_EXPERT_RAM_GIB=29.0` (how much of
the experts stays in RAM only), `FNX_P100_DMA=1` with `FNX_DMA_SPLIT=2` and `FNX_PREFETCH=1` (copying missing experts),
`FNX_PF_JOBV=7`, `FNX_PF_STAGE_ALL=1`, `FNX_PF_SP=1` and `FNX_PF_F16ACC=1` (reading), `FNX_P100_ATTN_DEC=1` (attention
while writing). The UD-Q4_K_XL profiles differ in ten of them ([docs/SWITCHES.md](SWITCHES.md#the-ud-q4_k_xl-profiles)).
To stay within the trained 262,144 positions, edit the written JSON: `--max-context 262144`, and remove `FNX_ROPE_SCALE`
and `FNX_YARN_ORIG_CTX`.

## Pictures on a card, only while they come

By default the picture encoder runs on the CPU. `setup.sh ... --pictures-gpu` (or `fill_profile.py --pictures-gpu`)
puts it on the first of the engine's two cards instead (card 0, or the first of `--gpu A,B`), but only while pictures come: Strata's server starts the encoder with the first picture and
stops it 120 s after the last one. While it runs, each card lends about 1.4-1.5 GiB of its coldest expert slots to the
driver for it; when it stops, the slots come back and are filled again, hottest first. Text requests keep working
throughout, and without a picture nothing is lent.

It is the same encoder binary `setup.sh` builds (a CUDA build the default profile runs on the CPU). The profile keys, if
you edit an existing `profile.json` by hand:

```json
"vram_elastic": true,
"vision": { ..., "gpu": true, "cuda_device": 0, "elastic": true, "elastic_mib": 1623, "elastic_idle_s": 120 }
```

`"vram_elastic": true` makes Strata's server start the engine with `--vram-elastic`. `cuda_device` is the first card of
the profile's `"gpu"`, numbered as nvidia-smi numbers it (`fill_profile.py` writes it so). `elastic_mib` is what every card
keeps free while the encoder runs: its peak of 1,367 MiB with ISTA-DASLab's BF16 projector at the profile's 1,024
picture tokens, plus 256. With `"max_tokens": 3600` (finer pictures) the encoder peaks at 1,719 MiB: set `elastic_mib`
to 1975. On the Q4 below that read the 4K report in 22.1-22.4 s with every item and circle right (12/12, 3/3), as long as
the CPU encoder takes at 1,024 tokens; the encoder then starts in 9.7-11.6 s and each card lends 1,453 slots (1,888 MiB).

**How it works.** With `--vram-elastic` (`FNX_VRAM_ELASTIC=1`) each card's arena allocation (the K/V pool's own pages,
then the arena pool's slots) comes from CUDA's virtual memory API in 32 MiB chunks instead of one `cudaMalloc`, at the
same addresses. When the server sends `VRAM <mib>` between requests, the engine lends the K/V pool's next pages from the
coldest slots exactly as a long context does (the slots' experts are read from RAM, CLOCK skips the slots), keeps those
pages out of the K/V pool and unmaps their chunks, so the driver has the memory for the encoder process. `VRAM 0` maps
the chunks again, zeroes them and gives the slots back (`arena_refill`). Each expert is split across both cards, so both
cards lend the same slots; the encoder uses the first card's. The switches are in [SWITCHES.md](SWITCHES.md#pictures-on-a-card---vram-elastic).

**Measured** (21 Nov 2026, our server: two Tesla P100 16 GB at a 150 W cap, card 0 at PCIe 3.0 x8, 2 x Xeon E5-2696 v3;
ISTA-DASLab's BF16 projector at 1,024 picture tokens; Strata v0.2.9's server). Two models: ISTA-DASLab's IQ3_S with the
profile `fill_profile.py` writes (the 512k template; the only change: the draft layer's experts as Q4_0, `FNX_MTP_EXPERTS=q4_0`,
which changes speed only), and bitlamas' Q4_K_XL-IQ4NL (another Q4 build of Flash-Next, 63.5 GiB of experts) with our tuned
UD-Q4_K_XL settings at 262,144 positions. Each arm a fresh load, three sequences of: text, a 1024x768 chart, text, a 4K
report, text, a 17K-token read (every picture a new file, so the server's encode cache never answers):

| | IQ3_S, encoder on the CPU | IQ3_S, `--pictures-gpu` | Q4, encoder on the CPU | Q4, `--pictures-gpu` |
|---|---:|---:|---:|---:|
| the chart: time to the answer (with the encoder's start, the first picture after an idle stop) | 14.0-14.2 s | 10.5-12.4 s | 16.6-16.7 s | 13.4-15.3 s |
| the 4K report: time to the answer | 19.3-19.5 s | 10.1 s | 22.3-22.5 s | 13.3-13.5 s |
| answers (chart days; report items, circles) | 5/5; 11/12, 0/3 | 5/5; 11/12, 0/3 | 5/5; 11-12/12, 3/3 | 5/5; 11/12, 2-3/3 |
| writing while the encoder runs | 57.5-57.9 tok/s | 53.8-55.2 | 50.4-52.5 | 46.6-48.0 |
| writing after it stopped | | 58.5-59.1 | | 51.4-52.7 |
| a 17K-token read with the encoder up | 834-918 tok/s | 825-957 | 733-841 | 719-877 |
| slots lent while it runs | 0 | 1,536 of 9,977 | 0 | 1,186 of 7,778 |
| lend / give back | | 104 ms / 455 ms | | 114-122 ms / 459-480 ms |

Kept on card 0 for good instead (Strata v0.2.9's server does that when a profile asks for an elastic encoder without
`"vram_elastic"`; upstream main, Q4): the chart in 10.1 s and the report in 13.0-13.1 s (no start), but 1,087 more of the
coldest experts in RAM from the load on (the engine moved them, VRAM was short), card 1 left with 1,535 MiB it does not use
(each expert is split across both cards), and writing at 47.0-48.1 tok/s all the time.

The encoder alone: 0.75 s for the chart and 1.2 s for the 4K report on card 0 (3,600 picture tokens: 8.6 s), against 7.6-7.9
s and 11.2-11.3 s on the CPU; it starts in 2.6-4.6 s.

**Exact.** Without a picture, the engine with `--vram-elastic` gives the same bits as upstream main: the first-token logits of
every benchmark request and eight greedy answers byte-identical (Q4: three rounds of 35 requests, and without the flag 26
of 26; IQ3_S: 35 of 35), also with `FNX_VRAM_CHURN=600`, which lends and gives back before every window (Q4: 686 times, IQ3_S:
658 times; every answer and logit byte-identical). Its speed: within the build before's spread in every benchmark test
(Q4, three rounds each: fresh 48.3 against 47.5 tok/s without each run's first prompt, edits 53.9 / 54.9 equal, the
38,862-token read 888.6 against 884.9, the follow-up reads +0.0 to +0.5 %; IQ3_S one round: 60.1 / 60.4, 77.15 / 77.1,
933 / 935); the cards and the CPUs drew the same power in every test (Q4). Pictures: the encoder on a card writes slightly different picture rows than on the CPU
(per-token cosine 0.9995 on the chart, 0.994 on the 4K report), so a picture's answer can differ: above, the scores
moved by at most one report item or one circle count between the two encoders, about as much as between repeats of the
same one.

**Limits.**
- The first picture after an idle stop waits for the encoder to start (2.6-4.6 s, in the times above); later ones do not.
- While the encoder runs, writing is about 7-9 % slower (fewer experts on the cards), and the K/V pool reaches fewer
  positions: with IQ3_S's 512k profile 333,120 instead of 524,544 (at 262,144 positions, 542,016 stay). A conversation
  already holding more than that when a picture comes: the engine refuses the VRAM command and the server starts the
  encoder anyway, which may not fit.
- A conversation that grows past that while the encoder is up is refused where the pool now ends, as it would be at
  the pool's normal end: a prompt that does not fit is answered `ERR GEN: the K/V pool is full: the request needs N more
  pages, M are free` and the lane keeps what it had read; a reply that outgrows the pool while it decodes ends with
  `the K/V pool is full with one lane decoding`. The held pages come back with the encoder's idle stop
  (`elastic_idle_s`) or the server's next `VRAM 0`; the same request fits after that. The conversation is not damaged,
  but nothing gives the pages back earlier. (With UD-Q4_K_XL's 512k profile the pool ends near 380k positions while
  lent instead of 571k, the maintainers' run.) Read from the code (`ensure_pages_of`, sfnx's admission), not run.
- A Stop while the encoder starts (the first picture) holds the next request until the start is done (5.7 s in our test);
  Stops after it, and the follow-ups that read the stopped picture, behave as with the CPU encoder.
- Strata v0.2.9's server prints "on a layer split the expert cache cannot make room for the image encoder (the engine
  turns --vram-elastic off)" at start: it counts this engine's two cards as a layer split. The engine splits every layer
  instead and makes the room, as the next lines of the log show.
- `--batch` above 1: the engine answers `VRAM` only between requests; while slots decode it refuses, and the server then
  starts the encoder anyway (it may not fit). Not run.
- Measured with the 96 GB mode only; `setup.sh` refuses `--pictures-gpu` with `--ram 64` or `--ram 32`. Not built on HIP
  (the flag refuses there). Not run with Unsloth's UD-Q4_K_XL or Edge0's own files.
- Measured on two P100 (cards 0 and 1). With more (`--gpu A,B`, or `setup.sh`'s pair from two CPUs) the encoder goes on
  the first card of the pair; not run on such a machine.

## Missing experts on the CPU

A Q4 file's routed experts do not fit two 16 GB cards: with UD-Q4_K_XL about a quarter of them is in VRAM, with a
tighter Q4 about a third. When a decode window picks an expert that is not, the engine copies it from RAM into a slot
and computes it in a second phase (`FNX_P100_DMA`). On the server this was measured on (below) that copy is most of a window's time: 9 of 37 ms at
2 rows, 170 of 281 ms at 16 rows (a code edit), and it is bound by the card's PCIe link.

`FNX_CPU_EXPERTS=1` (`setup.sh --model q4_k_xl --cpu-experts`, or `fill_profile.py --cpu-experts`, or the line in an
existing profile's `"env"`) computes those experts on the CPU instead, from the RAM copies the engine already keeps,
while the cards compute the ones they hold. Nothing is copied for them and the window has one phase.

```json
"env": { ..., "FNX_CPU_EXPERTS": "1" }
```

**Whom it is for.** A machine where the experts that are not in VRAM reach a card slowly and the CPUs can compute them
sooner: a card on a link of x8 or x4 (or an old PCIe generation, or a shared switch), next to CPUs with AVX2 and cores to
spare. On the server it was measured on (below) card 0 runs at Gen3 x8 and each card hangs from an 18-core CPU with four
DDR3-1600 channels: `check.py` measures 6.2 GB/s to that card and 12.4 GB/s to the other, a missing
expert cost a window 0.1 to 0.2 ms (its copy to both cards and the second phase), and a CPU now computes its half in
about 0.05 ms beside the card's own work. The switch does not make the link or the memory faster: it trades the link for
the CPU's cores and memory bandwidth, and that becomes the limit (in a 16-row window the cards wait 25 of 127 ms for the
CPU). With both cards at x16 a copy takes about half as long, so expect less; with few or slow cores it can turn into a
loss (the earlier experiment on branch `cpu-experts`, another implementation with 6 threads a card at 1.7 GHz, lost
4-18 % of fresh writing). Neither is measured with this code. [`tune/check.py`](../tune/README.md) names the case when a
machine looks like it, and `tune/tune.py --allow-cpu-experts` measures it there (on that server: kept, at fresh +38 %
and edits +145 % and +159 % in its final run on UD-Q4_K_XL).

**Bit for bit (`FNX_CPU_EXACT=1`).** The CPU's fp32 sums are close to the cards' but not the same bits, and which
experts are in VRAM at a window depends on timing, so runs with the CPU path differ from runs without it, and from each
other. `FNX_CPU_EXACT=1` beside the switch makes the CPU compute with the card's own arithmetic, and
`FNX_CPU_SHARE=A,B` shares a window's missing experts between the copy engine and the CPU: the answers are then the
cards-only profile's byte for byte, at 56 tok/s on fresh text and 101-106 on the edits with bitlamas' file (47.6 and
54-55 without the CPU path, 60 and 110-118 with the fp32 path) on the server below. It has a section of its own:
[The exact CPU path](#the-exact-cpu-path).

It is off by default, and with it off the engine gives the same bits as before (below). It needs the copy engine's
path (`FNX_P100_DMA=1`, the P100 row kernels: the profiles have both), a CPU with AVX2, FMA and F16C, every routed
expert's copy in RAM (the 96 GB mode: not `--ram 64` with UD-Q4_K_XL, not `--ram 32`), and expert types its decoders
know: Q4_K and Q5_K gate|up with IQ4_NL, Q5_1 or Q8_0 down have AVX2 kernels (UD-Q4_K_XL's types, and bitlamas'
Q4_K_XL-IQ4NL's); Q6_K, Q5_0 and Q4_0 decode more slowly. IQ3_S and Edge0's experts have none: the engine says so at the
load and runs as without the switch.

**How it works.** The router's last block plans a window's slots; with the switch it lists the layer's misses instead of
giving them slots, numbers the list and marks their jobs, so the row kernels' first phase skips them. A small kernel on
the card's third stream writes the window's FFN input rows (fp16, what the row kernels read too), the picks and the list
to a mailbox in mapped host memory. Each card has a host thread that spins on that mailbox and a pool of worker threads
pinned to the cores of the socket the card hangs from. For each listed expert and each token that picked it, the pool
computes this card's half: `h = silu(gate . x) * (up . x)` over the card's 320 rows, then `down . h` for the 2,560
output values, straight from the file's blocks, with fp32 sums. The rows go back with one copy and a word written into
VRAM behind it (as the copier's lists do); a kernel waits for that word after the card's own experts are done and puts
the rows where the second phase would have. The cards' sums and everything after are as before.

Each card's RAM copy of its half of the experts then has to be on that socket's memory: the switch turns
`FNX_NUMA_EXPERTS` on. There that halves the CPU's time for a list (374 against 691 µs in an early build); the
socket's memory bandwidth is the bound, about 46 µs for an expert's half of 1.38 MB in the engine.

No expert takes a slot at the plan any more, so the cache no longer follows the text by itself. The next layer's guessed
experts are still copied ahead while the attention half runs (`FNX_PREFETCH`, 2 a row in the profiles), and that keeps
the misses low: 3.8 a layer in a 2-row window and 25 in a 16-row one, against 2.0 and 18 when every miss was copied in,
and 7.6 and 49 with the prefetch off (writing then loses a third: keep it on). More guesses a row lost again (4: edits
−3 %, 6: −16 %), because the layer waits for those copies.

The prompt path, the draft layer and the placement at the load are untouched. The switches are in
[SWITCHES.md](SWITCHES.md#missing-experts-on-the-cpu-fnx_cpu_experts).

**Measured** (22 Nov 2026, our server: two Tesla P100 16 GB at a 150 W cap, card 0 at PCIe 3.0 x8, a card on each of
2 x Xeon E5-2696 v3, 125 GiB of RAM; Strata v0.2.9's server). The model is bitlamas' Q4_K_XL-IQ4NL (Q4_K gate|up, one
layer Q5_K, IQ4_NL down; 63.5 GiB of experts, 7,778 of 24,576 in VRAM) with our tuned UD-Q4_K_XL settings at 262,144
positions. Three arms: the build before (`--vram-elastic`'s), this build with the switch off, this build with
`FNX_CPU_EXPERTS=1`. Three rounds in a Latin square, every run a fresh load, `bench/bench.py`:

| tok/s, mean of three rounds (min-max) | the build before | this build, switch off | `FNX_CPU_EXPERTS=1` | |
|---|---:|---:|---:|---:|
| fresh writing | 47.5 (47.5-47.5) | 47.6 (47.5-47.8) | 59.6 (59.0-60.1) | +26 % |
| edit py | 53.8 (53.5-53.9) | 53.8 (53.8-53.9) | 111.2 (110.0-112.8) | +107 % |
| edit md | 53.9 (51.9-54.9) | 54.8 (54.8-54.9) | 119.0 (118.3-119.7) | +121 % |
| a new 38,862-token prompt: reading | 887 (884-889) | 887 (886-888) | 886 (885-887) | −0.1 % |
| writing after it | 42.2 (41.7-42.5) | 42.5 (42.1-42.8) | 50.1 (46.9-54.1) | +19 % |
| follow-up reads of 2.0K to 20.2K tokens | 332-815 | 332-816 | 332-812 | −0.5 to +0.4 % |
| HumanEval, 164 problems: passed | 158 | | 156 | McNemar p = 0.62 |
| HumanEval: median writing | 43.0 | | 90.0 | +109 % |

Where a window's time goes (`FNX_PROF=1`, one run each of this build, ms a window; 48 routed layers a window):

| rows in the window | switch off: window / its routed experts | on: window / the cards' own experts / the wait for the CPU's rows | the CPU's list a layer: experts, µs |
|---:|---:|---:|---:|
| 1 | 23.3 / 9.2 | 22.7 / 4.3 / 4.4 | 2.6, 153 |
| 2 | 35.7 / 17.0 | 29.9 / 7.4 / 4.6 | 3.8, 187 |
| 3 | 45.9 / 26.2 | 34.4 / 9.6 / 5.8 | 5.1, 241 |
| 4 | 60.5 / 38.3 | 41.1 / 11.7 / 8.0 | 7.1, 320 |
| 8 | 133.1 / 97.9 | 68.2 / 21.5 / 13.4 | 14.0, 590 |
| 16 | 282.4 / 219.9 | 126.8 / 42.0 / 25.3 | 24.8, 1,145 |

A window of one row is as fast with the switch as without, wider ones are faster, so `FNX_CPU_MIN_T` stays at 1. In
the wide windows the cards wait for the CPU (25 of 127 ms at 16 rows): a faster CPU or more memory channels would give
more, a slower one less.

**The switch off is the build before.** In every round the first-token logits of all 27 benchmark requests are
byte-identical to the build before's, with `FNX_VRAM_CHURN=600` too (682 lends and give-backs: eight greedy answers and
their logits identical), and the speeds are within its spread.

**Accuracy.** Against llama.cpp on the CPU (the decode path, teacher-forced, 5 x 999 positions of Strata's quality
texts; top-1 agreement, KL, PPL; llama.cpp's own PPL is 4.017):

| | top-1 agreement | KL | PPL | positions where only one of the two agrees (off / on), sign test |
|---|---:|---:|---:|---|
| switch off (windows of 16, 4 or 2 rows: the same table, byte for byte) | 94.39 % | 0.0320 | 4.021 | |
| on, windows of 16 rows | 94.29 % | 0.0326 | 4.029 | 132 / 127, p = 0.80 |
| on, windows of 4 rows | 94.03 % | 0.0349 | 3.982 | 135 / 117, p = 0.28 |
| on, windows of 2 rows | 94.23 % | 0.0276 | 4.010 | 121 / 113, p = 0.65 |

No run is told apart from the switch off: the 95 % intervals of the paired differences in KL and in the target's
log-probability include zero in all three, and KL and PPL move both ways. Top-1 agreement is 0.1 to 0.4 points lower
in each, and an earlier build of the day with the same arithmetic gave 93.67 % / 0.0339 / 4.039 at 16 rows (151 / 115,
p = 0.03): runs with the switch on differ from each other (below), so read it as "no loss shown", not as "equal". For
scale, two card-only builds of ours that differ in one kernel's rounding are KL 0.035 apart on this yardstick. Per
expert the CPU's rows are within 7e-7 of the double-precision result from gguf-py's own dequantizer
(`engine/tools/cpu_experts_real.py`); the cards' own rows differ from the CPU's by up to 0.008 at values up to 15.

The same on Unsloth's UD-Q4_K_XL over twelve times the positions (61 segments of 1,000 tokens: the five above, then
code, docs, English and 20 other languages cut from text on the machine; llama.cpp on the CPU made the reference for
this file; the 256k profile, because the 512k one scales the positions and the reference does not; windows of 16 rows):

| 60,939 positions | top-1 agreement | KL | PPL | only one of the two agrees (off / on), sign test |
|---|---:|---:|---:|---|
| switch off | 96.84 % | 0.0212 | 1.989 | |
| on, first run | 96.78 % | 0.0207 | 1.989 | 855 / 817, p = 0.37 |
| on, second and third run (byte-identical to each other) | 96.81 % | 0.0207 | 1.987 | 838 / 819, p = 0.66 |

The three runs together are 0.04 points under the switch off, with a 95 % interval of −0.16 to +0.08 (a bootstrap over
the segments); KL is lower with the switch on by 0.0005 (−0.0013 to +0.0003); 24 of the 61 segments agree more often
with it on, 29 less often, 8 equally (p = 0.58). So the gap of the small set shrinks to a twentieth of a point on the
large one, no test separates it, and a loss above about 0.2 points of top-1 is excluded at 95 %.

HumanEval (164 problems, thinking off, temperature 0) does not separate the switch from the card-only build. On our
file, eight full runs: the build before 158; the build before with one rounding-only switch changed (`FNX_ONEHOP=1`,
`FNX_P100_ATTN_DEC=0`, `FNX_PF_F16ACC=0`) 157, 156, 156; the switch on 156, 157, 155, 158 (means 156.75 and 156.5; a
permutation test gives p = 1.0). On UD-Q4_K_XL: 158 and 158 (`FNX_ONEHOP=2`) against 156 and 156. Two of the card-only
controls lose exactly the problems the switch's first run lost. Over the twelve runs 161 of the 164 problems pass at
least once and three fail every time, so a count of 158 is one draw from a scatter of two or three problems that any
change of rounding moves.

Where the answers part ways (`diverge.py` in our records: 16 places over six problems, each scored by llama.cpp, the
cards, two card-only rounding variants and the switch twice): every one is a fork between the two leading candidates,
under llama.cpp too. There the switch's log-odds are nearer llama.cpp's (RMS distance 0.15-0.18) than the cards' (0.26)
or the card-only variants' (0.27-0.28); over all 8,505 positions its shift against the cards is what one rounding
switch gives (0.106 against 0.087-0.107). So it claims no gain in passed problems and concedes no loss: the counts
carry neither.

**Pictures** with `--vram-elastic` (the profile of "Pictures on a card", two sequences an arm): the chart in 12.2-12.5 s
against 13.2-15.1 s (5/5 both), the 4K report in 11.7-11.8 s against 13.1-13.2 s (11/12 items both, 2-3 of 3 circles
against 2), writing while the encoder runs 52.0-56.3 tok/s against 46.9-48.0 and 55.5-55.9 against 50.8-52.3 after its
idle stop, a 17K-token read with the encoder up 728-863 tok/s against 724-832. The lent slots' experts (1,207 a card)
are computed on the CPU while the encoder runs. With `FNX_VRAM_CHURN=600` and the switch on: 673 lends and give-backs,
eight proper answers, no wait timed out.

**Power.** A whole benchmark run (fresh, edits, the long read, the follow-ups) drew 324 W for 293 s with the switch on
(cards 109 + 113 W, CPU packages 48 + 55 W) against 254 W for 392 s (94 + 98, 26-36 each): 95 kJ against 100 kJ. In
writing alone the CPUs add about 80 W (two packages) and the cards 20 W each; no sample at the 150 W cap in writing,
at most 71 C.

**Unsloth's UD-Q4_K_XL with this repository's profile** (`fill_profile.py --model q4_k_xl`, 512k, no pictures; Q5_1 down
blocks, 71.7 GiB of experts, so fewer of them fit the cards). Three runs an arm, mean (min-max):

| tok/s | the build before | this build, switch off | `FNX_CPU_EXPERTS=1` | |
|---|---:|---:|---:|---:|
| fresh writing | 37.5 (37.3-37.7) | 36.4 (33.8-37.8) | 52.8 (52.2-53.6) | +41 % |
| edit py | 37.5 (37.5-37.5) | 37.1 (36.5-37.5) | 93.4 (93.2-93.6) | +149 % |
| edit md | 37.6 (37.5-37.8) | 37.6 (37.2-38.0) | 100.2 (99.8-101.0) | +166 % |
| a new 38,862-token prompt: reading | 856 (770-900) | 851 (754-900) | 896 (895-897) | |
| writing after it | 34.1 (33.4-34.5) | 34.0 (32.8-34.6) | 40.5 (39.8-41.2) | +19 % |

The window's first two runs (one of each switch-off arm) were slower than every later run: reads 770 and 754 tok/s
against 895-900, fresh writing 33.8 in one. From the second round on the two switch-off arms are equal (37.6 / 37.5 /
37.6 against 37.7 / 37.4 / 37.9, both reading at 899), so the reads say nothing about the switch here. Switch off: all
27 first-token logits byte-identical to the build before in each run. Switch on: the same first token in 27 of 27 in
each run, KL 0.0021-0.0045 mean, 0.055 at most. Check mode: 2.16 million CPU rows within 0.02 of the cards' own at
values up to 16. A 2-row window's list (4.5 experts) takes the CPU 256 µs, a 16-row one (29 experts) 1.6-1.7 ms.

**Not bit for bit, and not repeatable.** A CPU-computed expert is the same arithmetic in fp32 where the cards' row
kernels sum in fp16, so its rows differ from the cards' in the last bits (`FNX_CPU_CHECK=1` runs both and compares: 1.56
million rows within 0.008 at values up to 15). Which experts are in VRAM at a given window therefore matters for those
bits, and with the prefetch that differs from run to run (a layer waits for its prefetched copies, so it is not a race
over a copy; which experts the prefetch has put on the cards is what differs). Two runs of
the same requests with the switch on are not bit for bit the same: of the 27 benchmark requests' first-token logits 1
is identical between two runs (on either file), the top token is the same in all, KL against the build before 0.0007 to
0.0045; eight greedy answers share their first 100-600 characters with the build before's and then go their own way.

Without the prefetch it repeats: with `FNX_CPU_EXPERTS=1` and `FNX_PREFETCH=0` two fresh loads on UD-Q4_K_XL gave
byte-identical first-token logits in 18 of 18 requests (the plan gives no miss a slot, so nothing else moves an expert
in decode). That mode costs most of the gain: fresh writing 34.5-36.1 tok/s (37.5 with the switch off, 52.8 with the
prefetch), edits 53-55 (37.5 off, 93-100 with it). A prefetch whose copies become visible to the plan at a fixed point
would give both; it is not written. With the switch off the engine is as repeatable as before.

**Limits.**
- It uses the CPU: 16 threads a card by default (`FNX_CPU_THREADS`), spinning while a request decodes (they sleep between requests).
- Other work on those cores slows it: a window waits for its slowest chunk. On that server the network card's interrupts
  land on one of the pool's cores, and a large download beside the engine showed in the timings.
- Measured on two P100 with a CPU each. Two cards on one socket share its cores (the engine splits them); not run.
- A control vector (`FNX_CVEC`) works with it: with Strata's experimental-speed-projection vector (`project`, layers 4 to
  44) the CPU's rows are within 0.0125 of the cards' own over 1.5 million rows, fresh writing is 58.7 tok/s against 47.3
  and edits 108.9 / 118.5 against 54.0 / 53.8, and pictures on demand work. The first token is the same in 18 of 18
  requests, but the two paths are further apart with the vector than without (KL 0.008 against 0.001): the projected
  state reacts more to the last bits.
- With the lossy fast profile (`--fast`) it gains little, as nearly every expert a token needs is on the cards already:
  fresh writing 73.0 against 72.0 tok/s, edits 124.6 / 128.3 against 117.4 / 123.9, writing after a long read 73.3
  against 62.0 (one run an arm). With a route prior the picks depend on what is in the slots, which the switch changes,
  so there the two paths differ by more than rounding (first token the same in 27 of 27, KL 0.020).
- `--batch 2` works with it: two requests at a time wrote 43-53 tok/s together against 27-29 without the switch (16
  replies an arm, none failed). That profile's tight settings leave no VRAM for a second slot's graphs, with or without the
  switch: both arms ran with `FNX_ARENA_RESERVE_MIB=1536`.
- Not for `FNX_SSD_EXPERTS` (the low-RAM engine: its experts' copies are not all in RAM), `FNX_LATENT` (Edge0) or types
  without a decoder; the switch says why and stays off. Not built on HIP (this repository builds for CUDA only); the new code uses the driver calls `p100_dma.cuh` uses.

## The exact CPU path

`FNX_CPU_EXPERTS=1` ([above](#missing-experts-on-the-cpu)) is fast, but the CPU's fp32 sums are not the cards' bits and
a run with it differs from a run without it, and from the next run with it. `FNX_CPU_EXACT=1` beside it makes the CPU do
the card's own arithmetic. The engine's answers are then the same profile's without any CPU switch, byte for byte: the
same logits and the same text, whatever is in VRAM at a window and however the threads are timed. It is for the same
machines (a card that receives its experts slowly, CPUs with cores to spare) when the bits matter: a profile that has
to stay comparable with the cards-only one, or with somebody else's results.

```json
"env": { "FNX_CPU_EXPERTS": "1", "FNX_CPU_EXACT": "1", "FNX_CPU_SHARE": "70,75", "FNX_CPU_THREADS": "32" }
```

Those two numbers and the thread count are our server's. For another machine,
`python3 tune/tune.py --data DATA --only cpu_exact` measures them and writes the profile (about 2.5 hours;
[tune/README.md](../tune/README.md)); it needs no option, because the answers do not change, and it writes the profile
only after a run that compares every row the CPU computed with the card's own.

**Measured** on the server of the section above (two Tesla P100 16 GB at a 150 W cap, card 0 on PCIe 3.0 x8, one card
at each of 2 x Xeon E5-2696 v3), 24 Nov 2026, three rounds, every run a fresh load, `bench/bench.py`, tok/s:

| tok/s | cards only | `FNX_CPU_EXPERTS=1` | with `FNX_CPU_EXACT=1` and the share | exact against cards only |
|---|---:|---:|---:|---:|
| **File A** (bitlamas' Q4_K_XL-IQ4NL): fresh writing | 47.6 | 59.7 | 56.2 | +18 % |
| edit py | 53.9 | 110.1 | 101.0 | +87 % |
| edit md | 54.9 | 117.5 | 105.6 | +92 % |
| writing after a 38,862-token read | 41.9 | 47.2 | 45.1 | +8 % |
| **File B** (Unsloth's UD-Q4_K_XL): fresh writing | 36.8 | 52.3 | 50.9 | +38 % |
| edit py | 37.5 | 92.8 | 82.0 | +118 % |
| edit md | 37.5 | 97.4 | 84.0 | +124 % |
| writing after a 38,862-token read | 34.1 | 44.2 | 42.5 | +25 % |

Means of three rounds. The cards-only column is the engine before the CPU path (this one with no CPU switch gives its
logits and its speeds), the fp32 column `FNX_CPU_EXPERTS=1` alone. On bitlamas' file two of the three cards-only runs
had requests stalled on the host, and its fresh-writing number is the undisturbed run's
([HANDOFF-FNX_CPU_EXACT.md](HANDOFF-FNX_CPU_EXACT.md) has every run). The exact path gives up 6-10 % against the fp32
one on bitlamas' file and 3-14 % on UD-Q4_K_XL, and gives the cards' bits for it. Reading a prompt does not use
either path.

**How the bits are kept.** The CPU rounds each weight to fp16 as the card decodes it (Q4_K/Q5_K: fp16(q * fp16(d sc) +
fp16(-dmin m)), one rounding), sums each 32-value run in the card's two fp16 FMA chains (the even values, the odd ones,
16 steps each from +0), adds the run into fp32 as s + (lo + hi), and adds a gate|up row's lanes in the order of the
warp's shuffle. An fp16 FMA is done in fp32 registers: a product of two fp16 values is exact in fp32; with the rounding
mode set toward zero one FMA gives the truncated sum and a second one says whether anything was cut off; the last bit
is set if so (the sum rounded to odd), and the conversion to fp16 rounds that to nearest. That is the correctly rounded
fp16 result, which is what the card's HFMA2 gives. The SwiGLU between gate|up and down cannot be done on a CPU (the
card's `__expf` and division under `--use_fast_math` are approximations of its own), so the card does it: it fetches the
CPU's gate|up sums from mapped host memory, computes h with the expression it uses for its own experts and posts it
back, each way with a sum the other side checks, and the CPU computes down from it.
[HANDOFF-FNX_CPU_EXACT.md](HANDOFF-FNX_CPU_EXACT.md) has the argument, the tests and what was tried.

**The share.** The exact sums cost the CPU about twice the fp32 ones (111 against 50 us an expert in a 16-row window
here), so it does not pay to give the CPU every missing expert. `FNX_CPU_SHARE=A,B` shares them: the planner gives a
part of the layer's missing experts slots, as without the CPU path, and lists the others for the CPU; the copies, the
cards' second phase for the copied ones and the CPU's list then run at the same time. The CPU gets the experts that
the fewest rows use (a copy costs the same however many rows use the expert, the CPU's work grows with them): A per
cent of the missing ones in a window of 1 row, B per cent in one of 16, a line between. The copied experts stay in
VRAM, so the cache keeps following the text. Every pair of numbers gives the same bits; they change only the speed.
Without `FNX_CPU_SHARE` the CPU takes every missing expert, which was slower than no CPU path at all on fresh text here
(37.9 tok/s against 47.6, one run of an earlier build of these kernels). `FNX_CPU_THREADS` above the cores of a card's
CPU puts the extra threads on the cores' second hyperthreads; 32 was worth 4-7 % on the edits here, together with the
larger 16-row share.

**Checking it on your machine.** `FNX_CPU_CHECK=1` beside the switches makes the copy engine and the cards compute
every window as without the path and compares each row the CPU computed with the card's own; the log's report counts
the values that are not bit for bit (`0 values`), by stage. `tune.py` runs this for the profile it writes. The two test
programs (`split_cpu_exact_test`, and `split_cpu_exact_gpu_test 0` and `1` with the cards free; build with
`-DSTRATA_BUILD_TESTS=ON`) check the CPU's step against an integer oracle and the card's operations and kernels against
the CPU's. Here: `FNX_CPU_CHECK=1` found 0 values that are not the card's bits in 3.2 million rows a card on bitlamas'
file and 3.3 million on UD-Q4_K_XL; `bench.py`'s 27 first-token logits were the cards-only run's byte for byte in each
of three rounds on each file; HumanEval's 164 greedy answers were the cards-only run's, text for text, on both, and so
were eight greedy answers under `FNX_VRAM_CHURN=600` and the picture sequence with `--vram-elastic`; the check with a
control vector (`FNX_CVEC`) found 0 values on both; and the decode-path yardstick's file was the cards-only run's on
both.

**Limits.** What `FNX_CPU_EXPERTS` needs (above), and gate|up Q4_K or Q5_K with down IQ4_NL, Q5_1 or Q8_0
(UD-Q4_K_XL's types and bitlamas' Q4_K_XL-IQ4NL's), `FNX_ROW_G` 1, 2, 4 or 8 and `FNX_ROWS_G2` unset, as the profiles
have them; otherwise the engine says why at the load and keeps the fp32 path. Slower than the fp32 path. And it pays
only on a machine like the one above: on the maintainer's (both cards on x16, 2 x Xeon Bronze 3106 with 8 cores a
socket at 1.7 GHz; their measurement of 24 Nov 2026) it gives the cards' bits too (`FNX_CPU_CHECK=1` 0 values, the
logits byte for byte) and is slower than the cards alone at every share tried: 41.9 tok/s of fresh text with
`FNX_CPU_SHARE=25,40`, 37.3 with `40,40` and 28.9 with `60,60` against 51.8-54.8. `tune.py` keeps the path only where
it gains, so there it leaves the profile as it was. A machine with both cards on x16 and fast CPUs is not measured.

## The learned stop rule (FNX_DRAFT_STOP_ISO)

The MTP chain's length is decided before drafting: the planner picks 1 to K drafts from how often each chain position
was accepted lately and what a round costs, and `FNX_DRAFT_MIN_P` stops after a draft whose distribution was unsure.
`FNX_DRAFT_STOP_ISO=<tables file>` (off unless set) decides draft by draft instead, as Keoian's learned stop rule does in
their Qwen3.8-27B llama.cpp branch (`LLAMA_SPEC_STOP_ISO`): draft d is kept while

    S(d) = iso_q(q_1) * ... * iso_q(q_(d-1)) * iso_p1(p1_d)  >=  theta

where q_i is the probability of the token drawn at step i, p1_d the top probability of step d's distribution, and iso_q
and iso_p1 are isotonic fits of how often the model accepts a draft (min(1, p/q) when sampling, the argmax test at
temperature 0), made offline from a trace. The first draft below theta ends the chain and is not checked. A file holds
sets of tables, each with its theta and the sampling it serves: a temperature range and, where given, top-p, top-k and
presence-penalty ranges (`set instruct theta 0.45 temp 0.6 0.8 top_p 0.7 0.9 presence 1 2`). A request gets the first set
whose ranges hold its sampling; a request that no set covers keeps the planner.

**Exact.** The decision about draft d reads step d's distribution and the drafts before d, never d itself, so the chain's
length is a stopping time and the p/q verify keeps the model's distribution (`split_stop_iso_test` checks this by Monte
Carlo, and that a rule reading the drawn token's own q is biased). On our cards at temperature 0, card-only, the answers
of 24 prompts were the same to the character with the rule on, off, and with full chains.

**Tables** (`engine/data/`; add `"FNX_DRAFT_STOP_ISO": "<release>/engine/data/<file>"` to the profile's `"env"`):

| file | profile | thinking / chat / greedy theta | how |
|---|---|---|---|
| `stop_iso_flash_next_iq3s.txt` | IQ3_S 512k (the 2-bit draft layer) | 0.425 / 0.375 / 0.5 | written by `tune.py --only draft` on our machine |
| `stop_iso_flash_next_ud_q4_k_xl.txt` | UD-Q4_K_XL 512k (the q4_0 draft layer, no CPU path) | 0.6 / 0.55 / 0.6 | fit on 19,072 traced rounds at six samplings |
| `stop_iso_flash_next_q4.txt` | bitlamas' Q4_K_XL-IQ4NL with `FNX_CPU_EXPERTS=1` and the English draft vocabulary | 0.45 / 0.525 / 0.375 | our own served setup |

All three use the profile's draft vocabulary (the first two `draft_vocab_sl.bin`) and K = 4. They are specific to the model, the
draft layer and the vocabulary, and theta is specific to the machine (a profile that copies its missing experts in pays
about 16 ms a row here and wants a high theta). Make your own with the tuner (one load traces, the next measures; see
[tune/README.md](../tune/README.md)):

```bash
python3 tune/tune.py --data /data/flash-next --only draft    # writes DATA/stop_iso.txt and a profile that names it, if it wins
```

or by hand, from your own requests:

```bash
FNX_DRAFT_TRACE=/tmp/trace.txt FNX_DRAFT_ADAPT=0 FNX_DRAFT_MIN_P=0 ./run.sh ...   # full chains, then your usual requests
python3 tune/stop_iso_fit.py /tmp/trace.txt --cost auto \
    --set thinking:0.95:1.05 --set chat:0.001:1e9 --set greedy:0:0 --out my.stop_iso
```

(`--cost auto` prices the rounds from the trace's own times; `--set name:lo:hi,top_p=lo:hi,presence=lo:hi` adds ranges.)

**Do top-p and presence need their own tables?** Not on our trace of UD-Q4_K_XL at six samplings (the card's thinking
1.0 / 0.95 / 20 and instruct 0.7 / 0.8 / 20 / presence 1.5, greedy, and 0.7 / 0.95 / presence 0, 1.0 / 0.95 / presence 1.5,
0.6 / 0.95): each sampling's own tables beat those of the set it falls in by at most 0.2 % (simulated on held-out
requests). So the files keep three sets.

**Same bits** (IQ3_S 512k, temperature 0): the first-token logits of 42 requests (bench.py fresh and edit, 24 other prompts)
were a build of main's bit for bit with the switch off, and with it on; the answers of the 24 were the same to the
character in both. On bitlamas' file, card-only: the answers of 24 prompts were the same with the rule on, off and with
full chains.

**Measured** (2 x P100 at 150 W; three rounds a profile, every run a fresh load; tok/s mean (min-max); bench.py's tests
and 24 other prompts, 12 English chat and 12 HumanEval tasks, none of them in any fit; "thinking" and "instruct" are the
model card's two settings, instruct with thinking off):

| test | IQ3_S 512k: planner | FNX_DRAFT_STOP_ISO | | UD-Q4_K_XL 512k: planner | FNX_DRAFT_STOP_ISO | |
|---|---:|---:|---:|---:|---:|---:|
| bench.py fresh (temperature 0) | 59.4 (59.2-59.5) | 62.1 (62.0-62.2) | +4.6 % | 39.2 (38.8-39.7) | 39.7 (39.7-39.8) | +1.5 % |
| edit py | 77.6 (77.5-77.7) | 76.8 (76.8-76.8) | -1.0 % | 37.5 (37.5-37.5) | 37.4 (37.0-37.7) | -0.2 % |
| edit md | 80.5 (80.0-80.7) | 80.6 (80.1-81.0) | +0.2 % | 37.6 (37.5-37.6) | 37.9 (37.7-38.0) | +0.8 % |
| reading 38,862 tokens | 940 | 940 | equal | 826 (771-902) | 783 (710-863) | (two load states) |
| writing after it | 52.5 (52.0-53.0) | 56.7 (56.6-56.9) | +7.9 % | 36.9 (36.4-37.3) | 37.8 (37.6-38.0) | +2.6 % |
| 24 prompts, temperature 0 | 57.6 (57.5-57.6) | 59.8 (59.8-59.9) | +3.9 % | 34.8 (34.4-35.2) | 34.8 (34.7-35.1) | 0.0 % |
| the same, thinking | 56.3 (56.3-56.4) | 57.7 (57.5-57.9) | +2.4 % | 33.5 (33.4-33.7) | 33.5 (33.4-33.8) | +0.1 % |
| the same, instruct | 57.9 (57.7-58.0) | 59.4 (59.3-59.6) | +2.6 % | 34.1 (33.8-34.6) | 33.7 (33.6-33.9) | -1.1 % |

On IQ3_S the rule wins wherever the MTP chain writes and loses 1 % in the .py edit (drafted mostly by prompt lookup). On
UD-Q4_K_XL, whose rows cost twice as much here, the planner is already as good: only bench.py's fresh and writing after
the long read move. The tuner's run on IQ3_S (two baselines, the trace, the candidate, a final run; 51 minutes) kept it:
fresh +4.5 %, writing after the long read +8.4 %, edits -0.7 / +0.3 %, logits the baseline's. On bitlamas' file with
`FNX_CPU_EXPERTS=1` (our own served setup, English prompts outside the fit): temperature 0 +2.6 %, thinking +2.4 %,
0.7 / 0.8 +0.5 %, edits +2.3 / -1.4 %. One run with theta 0.3 for every set came within 1-2 % of the fitted thetas there
(the optimum is flat). Not measured: other machines, Edge0-145B, the 64 GB and 32 GB modes, `--batch` above 1 (the
batch decoder keeps its own drafting).

## Benchmark and compare

With the server running:

```bash
cd "$P100"
python3 bench/bench.py --strata-dir "$STRATA" --url http://127.0.0.1:8080 --wait --out results.json
python3 bench/bench.py --strata-dir "$STRATA" --tests fresh,edit,long,medium,image --out results.json   # with a picture
```

It runs our tests (fresh writing, two edits, a long read, medium reads, optionally a picture), 10-12 minutes on our
machine, and prints your numbers beside our runs of the same benchmark ("Our numbers"): IQ3_S's or
UD-Q4_K_XL's by the model the server reports, the 64 GB mode's with `--ours iq3_s_64gb`. Some prompts are not in English,
as in our runs. The texts are read from the Strata v0.2.9 checkout, so every run reads the same ones. Before you compare:

- **Start the engine fresh and run the benchmark once.** The expert cache learns what it reads, so a second run on the same
  engine is faster.
- Ours are one run each. Our rounds differed by up to 2 % between runs of the same build (long read 903-918), more right
  after a change of settings. All of ours ran on the 96-row build (`build.sh`'s default): IQ3_S's and Edge0-145B's on
  17 Nov with the profiles as they are now, UD-Q4_K_XL's on 16 Nov (`--ours q4_k_xl` is the 512k one, `q4_k_xl_256k` the
  256k one; its long read was not cold). UD-Q4_K_XL's are from before 18 Nov's switch and settings, and the benchmark
  has not been run with those: in our rounds fresh writing was 3.3 % faster with them, edits equal (py) or 1.6 % faster
  (md), writing after a 36k read 3.9-6.5 % faster, reading equal once the lookup table is in the page cache, and writing
  at a depth of 58.5k, which the benchmark does not test, 1.7-4.3 % slower (see "Unsloth's UD-Q4_K_XL"). The IQ3_S
  picture's first answer (5.1 s) came in that morning's first run with pictures on this file; in our rounds it takes
  2.6-2.7 s. On a 64-row build (`PF_JOB=64`) long prompts read slower, UD-Q4_K_XL's most (see "Unsloth's UD-Q4_K_XL").
- Keep `FNX_PROF=0` and nothing else on the cards. Our cards ran at 1,328 MHz under load; the clock follows recent load,
  so short tests can differ by 4-5 %.
- **Compare writing at temperature 0.** The fresh prompts run at temperature 0 with reasoning "low". Sampled writing takes
  fewer of the draft layer's tokens: our only sampled number, the answer after the picture (temperature 0.7, top-p 0.8,
  top-k 20), writes 52.4-52.9 tok/s where the fresh prompts give 66.5.
- **Other benchmarks** (llama-benchy and the like), as a user found them on Strata's server: it sends a first SSE chunk
  with only the role before it reads the prompt, so a prompt speed taken from the first chunk is meaningless; take the
  time to the first token with text, or `bench/bench.py`. And `DATA/prep/tokenizer` is Strata's own minimal folder, which
  `transformers` does not load: give such a tool a tokenizer of its own (the user dumped one from the GGUF's header).

## Exact and lossy

Every change in this port was checked against the build before it: at temperature 0 the first-token logits gave KL 0
(we dump them with `FNX_DUMP_FIRST_LOGITS`) and the answers were the same to the character. "Exact" in this repository
means that: the same bits as our previous build.

- **`FNX_ROUTE_PRIOR`** is the one lossy switch. Above 0, past each token's top 2 experts the router prefers experts that
  are already in VRAM. At 0.15 the first-token KL was 0.0095 and a wider check (8 edits, 10 programs, 10 calculations,
  5 JSON tasks, 3 hidden-data tasks, 6 answers in another language) came out the same as at 0. The same prompt at temperature 0 no
  longer always gives the same text, because the routing depends on what the cache holds. At 0.3 a long Markdown edit
  made only 2 of 6 replacements, so we stopped at 0.15. The template defaults to 0.
- **`FNX_EXPERT_MASK`** (`--coder`) makes it a different model on purpose, with half of the experts (see "Coder").
  Unset, it changes nothing. Its 32 GB mode (`--model q4_k_xl --coder --ram 32`) gives its answers of 96 GB, bit for
  bit (see "32 GB of RAM").
- **The fast UD-Q4_K_XL profile** (`--fast`) puts the mask, λ 1.0 and `FNX_ONEHOP=2` together for speed. Its answers are
  worded differently from the exact profile's and are not repeatable at temperature 0; on our code, edit and English
  tasks it did as well (see "Fast UD-Q4_K_XL" for the numbers and the warning).
- **Against other engines** the answers are close, not identical: the P100 kernels compute in FP16 where Strata's use
  other arithmetic (`FNX_PF_F16ACC`, the HFMA2 expert kernels). Against our earlier engine on the same cards (Strata
  0.2.9's layer-split engine with our P100 kernels) the first token matched in 21 of 21 requests. The YaRN setting
  changes the position encoding at every length (see "Run" to turn it off).
- The models are quantizations, not the full model: ISTA-DASLab's IQ3_S (Strata's `docs/QUANTS.md` has its numbers) and
  Unsloth's UD-Q4_K_XL. We have not compared their answers' quality.

## Other machines

We have one machine. The points below are what the design implies, with the measurements on our machine they rest on;
none of them was measured on another machine.

- **One CPU instead of two:** should work the same. The engine needs no peer access; it pins each card's host thread to
  the CPU the card hangs from (from `/sys`), which on one CPU is simply that CPU. On our server each card reads both
  CPUs' memory at the same 11.9 GB/s.
- **x8/x8 slots (or a x16 slot wired x8), PCIe Gen3:** about 6 GB/s per card instead of 12. About 60 % of the experts
  live only in RAM, so traffic over PCIe is part of the work: missing experts are copied in for each decode window, and a
  long read stages every missing expert of each layer (up to 568 MiB a layer) for each chunk. Expect reading to slow
  down clearly and writing to slow down less (fewer copies per token). Gen2 x16 is like Gen3 x8.
- **More RAM** does not make IQ3_S faster; the cards' PCIe links are the limit. With UD-Q4_K_XL, about 128 GB would keep
  its lookup table in RAM, so the first long read after a load would run like the later ones; writing would stay the same. With **64 GB** use the 64 GB mode (see
  "64 GB of RAM"); less than that does not load.
- **Power limit:** at 250 W instead of our 185 W, long reads were at most 1-1.5 % faster on our cards.
- **P100 SXM2:** the same chip and should run; NVLink is not used. Not tried.
- **Volta and newer cards** (sm_70 and up): the P100 kernels are used only below sm_70, so a build for those cards is
  Strata v0.2.10's split engine with a profile tuned for 16 GB P100s, older than current Strata. Use Strata there.
- **Other Pascal cards** (P40, GTX 10x0, sm_61): not supported. The engine refuses an architecture it was not built for,
  and its kernels are built on FP16 arithmetic, which those chips run at a small fraction of the P100's rate.
- **More than two P100** (measured on a user's machine): the engine runs on two of them; pick two from different CPUs,
  or at least behind different PCIe switches. Two cards behind one switch share its link to memory, and the engine
  copies to both at once. A user's machine has four P100, two behind each CPU's switch (2x Xeon E5-2680).
  - Writing: about 45 tok/s on the two cards behind one switch, about 58 with one card per CPU (their prompts at
    temperature 0.7, four loads each).
  - Reading: the same on both pairs.

  `nvidia-smi topo -m` shows the layout: `SYS` between two cards means two CPUs, `PIX` or `PXB` one switch. With more
  than two P100, `setup.sh` picks a pair from two CPUs with the least VRAM in use by itself (`--gpu A,B` chooses), and
  `tune/check.py --gpu A,B` looks at a given pair.
- **q4e in a virtual machine, x16 + x8, DDR3** (measured on a user's machine, #55, 11 Dec): a Dell R720 with two Xeon
  E5-2690 v2 (Ivy Bridge-EP, no AVX2), 128 GB DDR3, two P100-PCIE-16GB on x16 and x8 links passed through to a Proxmox
  guest (no `iommu=pt` in the guest, one NUMA node as it sees it), 225 W a card. q4e `01c0535` in the four-chat profile
  with `Q4E_XCHG=host`, `bench.py` against our one-chat reference at 125 W:

  | | that machine | ours | |
  |---|---:|---:|---:|
  | fresh (12 prompts) | 141.4 tok/s | 152.7 | −7 % |
  | edits (py / md) | 308.2 / 320.7 | 291.2 / 303.0 | +6 % |
  | a 38,844-token read | 1,887.9 | 1,730.9 | +9 % |
  | writing after it | 113.3 | 127.3 | −11 % |

  Reading stayed flat with the conversation's size (1,706-1,841 tok/s up to 72k characters). The slower writing may be
  the four-chat profile or the guest's copies through the host's IOMMU; it was not measured apart.
- **An X99 board, one Xeon E5-2690 v4, no P2P** (measured on a user's machine, #77, 21 Dec): 128 GB DDR4, two P100-PCIE-16GB on
  x16 each at 175 W, driver 575, CUDA 12.8. `bench.py`, against our reference runs at 125 W (q4e) and 185 W (IQ3_S):

  | | q4e, UD-Q4_K_XL | ours | Flash-Next IQ3_S | ours |
  |---|---:|---:|---:|---:|
  | fresh (12 prompts) | 155.4 tok/s | 152.7 | 66.7 | 66.5 |
  | edits (py / md) | 320.4 / 339.5 | 291.2 / 303.0 | 110.0 / 115.2 | 110.7 / 115.8 |
  | the long read (38.8k tokens) | 2,039 | 1,731 | 1,018.5 | 1,012 |
  | writing after it | 127.6 | 127.3 | 64.3 | 61.5 |

  Inkling 2 Mini wrote 77-99 tok/s and read 680-920, Muse Glimmer 1.5 45-48 and 330-410, Mistral 5 Nano 58-61 and 200-300 (our
  70-72 and ~670 that day): without P2P, Nano's reading loses most.
- **An AM4 desktop board (X370, Ryzen 5 2600), both cards on x8** (measured on a user's machine, #86, 22-23 Dec): 64 GB DDR4, two
  P100-PCIE-16GB at 140 W, driver 580. q4e `6b94698` in the one-chat profile, `bench.py`: 150.1 tok/s fresh, edits 303 / 319, the
  38.8k-token read at 1,877, writing after it 134.6. The new read of 23 Dec is worth 4-5 % there (7-10 % on our x16 links).
  Muse Glimmer 1.5 with its drafter: 70 tok/s on a story and 106 on code (53 without drafts), reading 3k / 12k / 25k tokens at
  435 / 430 / 413. A 220k-token read ran at 187 tok/s with one card at 79 °C, probably slowed down by heat: watch both cards'
  temperature on long prompts. For comparison, two P100 without P2P on another user's machine (Neon-Pumpkin, #86, 24 Dec, `c97ef29`,
  `-c 1048576`, up to 210 W a card, 66 °C, the clocks at 1,328 MHz all the time) read 3.7k / 32.8k / 220k tokens at 468 / 456 / 302: so much
  of the slowdown is the depth itself.
- **Three or four cards in one engine:** Strata's code has them; this port runs on two. A four-card
  build is an opt-in proof of concept (`build.sh --4x`, [POC-4X.md](POC-4X.md)).
- **An older processor** (no AVX2, e.g. Sandy Bridge or Ivy Bridge Xeons): the engine and Strata's server need none, but
  Strata's picture encoder is built for an AVX2 baseline by default; on Sandy Bridge-EP NVIDIA's driver also runs the
  cards at PCIe Gen2 unless told otherwise. `tune/check.py` checks both (next section).

## Tuning for your machine (tune/)

Two tools, described in [tune/README.md](../tune/README.md):

```bash
python3 tune/check.py --data /data/flash-next --out report.md   # about a minute, no model loaded
python3 tune/tune.py --data /data/flash-next --screen           # 2-3 hours, one load per candidate
```

- **`check.py`** reads the cards, each card's PCIe path up to the CPU, the processor, RAM, NUMA, the IOMMU and the disk
  with the model; measures host-to-card copies from pinned memory and the disk; picks the profile for your RAM and names
  what limits your machine against ours, with advice. Each piece of advice says whether it rests on a measurement on our
  machine or is only what the design implies. The report is written to paste into a GitHub issue. Run it with the cards
  free; the copy test skips a card that is in use.
- **`tune.py`** measures the switches that give the same bits (`FNX_PREFETCH_WANT`, `FNX_PREFETCH_MIN_T`,
  `FNX_DMA_SPLIT`, `FNX_EXPERT_RAM_GIB`, `FNX_EXPERT_DYN_GIB`, `FNX_PLE_RAM`, `--conversation-cache-mib`; the staging
  buffers on request) on your machine, each candidate on a freshly loaded engine with a shortened benchmark, and keeps a
  change only when it wins by more than the noise it measured between two baseline runs and a final run confirms it. It
  checks the RAM before each load, stops when the machine keeps swapping, compares every arm's first-token logits with
  your starting profile's, and writes `DATA/profile.tuned.json`. `FNX_ROUTE_PRIOR` is tried only with `--allow-lossy`;
  `--coder`'s expert mask is never changed.
  `FNX_CPU_EXPERTS=1` (see "Missing experts on the CPU") is tried only with `--allow-cpu-experts`: `check.py` names the
  machines it is for (a card on a link of x8 or x4, or otherwise slow to copy to, and CPUs with AVX2 and cores to spare),
  and it is not bit-exact, so nothing tries or writes it unasked. With `FNX_CPU_EXACT=1` and `FNX_CPU_SHARE` beside it the
  path gives the cards' bits, and the group `cpu_exact` measures that one without an option
  ([The exact CPU path](#the-exact-cpu-path)): on our server it kept it on both files.
- **On our machine** (13 Nov 2026, a test window, the IQ3_S 512k profile at `FNX_ROUTE_PRIOR=0`, engine `c213636c`):
  `check.py` measured 12.3 GB/s to each card, the same from the other CPU's memory and with both cards at once, Gen3 x16
  while copying, and found no bottleneck. `tune.py --screen --only prefetch,dma` took 7 loads (about 70 minutes): the
  two baselines gave fresh 66.7-67.0, edits 111.0 / 115.9-116.1 and a 38,862-token read at 961-962 tok/s (noise 0.5 % or
  less, writing after the long read 2.1 %); 2, 3 or 4 guessed next-layer copies a row were within 1 % of the profile's
  6 (9: −5 %), prefetch off, `FNX_PREFETCH_MIN_T=2` and `FNX_DMA_SPLIT=1` were in the noise, `FNX_DMA_SPLIT=0` cost 4 %
  in edits. It kept the profile as it is, and every arm's first-token logits were the baseline's bit for bit (19 of 19).
  It has not run on another machine yet; results from other machines are welcome as issues.

## Known limitations

- **Only these files.** The port's P100 expert kernels cover the expert types IQ3_S, IQ3_XXS, IQ2_S, IQ4_XS, IQ4_NL,
  Q4_0, IQ2_XXS and IQ1_M, since 13 Nov Q4_K, Q5_K, Q5_1 and Q8_0 (UD-Q4_K_XL's), and since 15 Nov NVFP4 for Edge0's
  latent experts (in Edge0's own file layout only, through `FNX_LATENT`; Edge0's Q3_K build is not supported). Files with other expert
  types (Q6_K, Q3_K, Q2_K, ...) get none of them: writing falls back to Strata's original kernels, and reading a prompt
  stops with `p100 moe: expert type N not handled` (with `FNX_PF_MOE_Q8=1` it reads through the writing kernels,
  slowly). On the first release, which had no Q4_K kernels, a tester ran UD-Q4_K_XL beside current Strata on the same
  machine and the port was slower on every test; on IQ3_S the tester got the same results as ours. Of ISTA's other
  files, IQ2_XS ran on an earlier build of this port (7-8 Nov, about 65 tok/s fresh) but not on this one; Q2_0 and
  IQ3_XXS have not been run. Unsloth's other files have not been run.
- Two P100 16 GB and Linux only.
- One request at a time is what we tuned for (`--batch 1`).
- **Pictures on a card** (`--pictures-gpu`): see its section for what was measured and its limits.
- The engine refuses `logprobs`.
- Loading takes about 5 minutes; the first answers after a load are slower while the expert cache settles.
- With a long context and the 4 GB conversation cache, RAM is tight: our server has 6-9 GiB free once loaded. A parked
  conversation takes about 21 KB a token; bigger ones are read again instead of restored.
- The sources' comments refer to our test tools (`mikro/...`), measurement rounds (`splitNN`), ideas by number and our own
  apps; those are not part of this release. A few `FNX_PROF` log lines are not in English. We kept the files exactly as
  they run.
- `history/patches/` holds the last patch scripts we applied, with our build machine's paths. They are a record: their
  changes are already in `engine/`.
- **Edge0-145B:** in a smaller language it is clearly weaker than Flash-Next (see "Edge0-145B"); it runs at 524,288 positions
  only with D and U split across the cards (`FNX_LAT_SPLIT=1`). Its sources were built in our development build
  directory, not with this folder's `build.sh`; `setup.sh --model edge0 --check`, `fill_profile.py`, `run.sh` and
  `bench/bench.py` ran on our server against the real files (linked, not downloaded). Its coding and reasoning numbers
  are its authors', not ours.
- **Coder:** worse than the full model outside code, and in our tests it ignored an instruction given in another language and
  answered a question asked in it in English (see "Coder"). It has not been run with the IQ3_S's 64 GB mode or through
  `bench/bench.py`; with UD-Q4_K_XL on 32 GB see the next point.
- **The 32 GB mode** was measured in a 28 GiB memory cgroup on our 96 GB server, with the model files on its SAS SSD
  array, not on a real 32 GB machine or an NVMe drive, with the fast UD-Q4_K_XL (19 and 21 Nov) and the Coder (21 Nov),
  not through `bench/bench.py`, and not deep into the 512k context (the K/V pool's borrowed slots were measured with the
  64 GB mode, on the same engine). `bash build.sh --32g` built its engine on our server from this folder (the patched
  sources equal to the ones we measured, file for file). For the Coder profile, `setup.sh --check` and
  `fill_profile.py --model q4_k_xl --coder --ram 32` ran on our server against our model files (not downloaded again):
  the profile it wrote had the settings we measured. `setup.sh --ram 32` has not been run against the real downloads.
- **The UD-Q4_K_XL's 64 GB mode** likewise: measured in a 58 GiB memory cgroup on our 96 GB server, the files on the
  same SAS array (an NVMe drive should read prompts several times faster; not measured), with our own test chain, not
  `bench/bench.py`. Its engine's patched sources equal those of the build we measured (`3d1c17ba`), file for file;
  the profile `fill_profile.py --model q4_k_xl --ram 64` wrote on our server matched the settings we measured, but
  `setup.sh --ram 64` has not been run against the real downloads.
- This folder's `build.sh` built the engine on our server (17.5 minutes with `JOBS=12`, llama.cpp from our Strata v0.2.9
  build tree at the pinned commit), and that engine gave our production engines' bits ("Our numbers"); the profile
  writer and the benchmark ran there as they are. The Coder change came after that: its sources (`maska_patch.py`
  applied to the ones `build.sh` built) were built in the build directory `c213636c` came from, not yet with `build.sh`. `setup.sh` and `run.sh` were run against stand-ins (a fake Strata
  checkout and tools, small model files), not yet against the real downloads.
- **The 96-row build** (`build.sh`'s default since 17 Nov): on 16 Nov `PF_JOB=96 JOBS=12 bash build.sh` built this folder's
  engine of then on our server in 17 minutes (llama.cpp from our Strata v0.2.9 build tree at the pinned commit). The file
  (`a1e9ac07`) is not the same as `e56c3f60`, which came from another build directory, but on the 512k profile it gave
  `e56c3f60`'s first-token logits in 29 of 29 requests of the benchmark and its speeds (fresh 50.4, edits 62.7 / 64.0, a
  cold read 794, medium reads 536 / 721 / 770 / 721 / 876 / 780 / 840, the picture 3.1 s; 44.3). It was run with UD-Q4_K_XL
  only; IQ3_S's and Edge0-145B's numbers are `e56c3f60`'s. `build.sh` has not been run again since 96 became its default
  (the same option, now without `PF_JOB=96`).
- **18 Nov's switch** (`FNX_MTP_NORM_STREAMS`): `build.sh` has not been run on these sources. The same files were
  compiled on our server on 17 Nov with 96-row jobs (`a7717235`), not with this folder's `build.sh`, and that binary
  has not run in a round or in the benchmark. What ran, and is our UD-Q4_K_XL production engine, is `f28228d1`: that
  engine's sources of before (`6ccc87af`'s) with the same patch, 96 rows. Unset, the code makes the calls it made
  before; we did not run this folder's binary against `e56c3f60` to check it. The switch was not measured with IQ3_S
  or Edge0-145B, the benchmark has not been run with 18 Nov's UD-Q4_K_XL settings, and our rounds with them ran on the
  512k profile only.

## Credits and license

- **Strata** by Niko1221 and the Strata contributors (MIT): where this project started: the engine `strata-split-2` is built from, its
  server (which also runs q4e), its tools, picture encoder and line protocol. Thank you.
- **sFNX** by John Fink (MIT, https://github.com/johnfink8/sfnx): the split-every-layer engine Strata ported.
- **ggml / llama.cpp** by the ggml authors (MIT): the GPU block formats and dot products; `engine/src/iq3s_x.cuh` is made
  from its `vecdotq.cuh`.
- **ISTA-DASLab** for the GSQ-RCO model files and the Coder release's list of kept experts (Apache-2.0, see
  [third_party/ista-daslab/](../third_party/ista-daslab/)), **Unsloth** for the UD-Q4_K_XL file, **Qwen** for Qwen3.8-Flash-Next, **Edge0** for Edge0-145B (the
  Edge0 Community Model License 1.0; its files are not included here).
- Ideas taken from others: the 16-bit `dp4a` form (`fnx_dp4a_xmad` in `p100_compat.h`) from KaneQuah/Kmic-68's llama.cpp
  fork (commit `99eb48176d`); the copy-engine thread for missing experts (`FNX_P100_DMA`) from DeepInfer; the register
  constraint in `fnx_dp4a_vmad` from Strata PR #4274; the expert pool floor from Strata 0.2.12 (commit `20885f7a`);
  `FNX_PF_TAIL_MIB=4096` for UD-Q4_K_XL from a tester's recipe for that file; the
  draft layer's source normalised per stream (`FNX_MTP_NORM_STREAMS`) from the notes of the Colibri engine
  (JustVugg/colibri, Apache-2.0: its `docs/qwen38.md`, `Q38_MTP_WIRING=b`), the idea only, none of its code.

MIT, the same license as Strata: see [LICENSE](../LICENSE) and [NOTICE.md](../NOTICE.md). The licenses of sFNX and ggml, and of
the Coder's expert list (Apache-2.0), are in [third_party/](../third_party/).
