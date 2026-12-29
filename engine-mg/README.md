# engine-mg: Muse Glimmer 1.5 30B on two Tesla P100 (and Quadro P5000)

Our own CUDA engine for Meta's Muse Glimmer 1.5 on two P100 16 GB cards (sm_60), written from scratch on 20 Dec 2026.
`--p5000` builds the same sources for two **Quadro P5000 16 GB** (sm_61): see [Quadro P5000](#quadro-p5000-16-gb-sm_61);
the P100 build and its bits are unchanged.

- The model is a dense 30B in the `muse-glimmer` GGUF, with INT4 weights stored losslessly as Q4_K.
- The math follows llama.cpp's `src/models/muse-glimmer.cpp`.
- Meta's DFlash 2 drafter for the model runs on the cards too. A reply is the same with it and without it, only faster.
- It comes with an OpenAI-compatible server that keeps conversations and reads only what a new turn adds. It talks to the engine over
  [Strata](https://github.com/Niko1221/Strata)'s line protocol, and the speed graphs on its monitor page come from Strata too.

## Speed (22 Dec 2026)

| | 125 W (the cards' own limit here) | 185 W (reading: opt-in `MG_READ_POWER`) | 20 Dec, 125 / 185 W |
|---|---|---|---|
| writing with the DFlash 2 drafter, average of 20 prompts | **88 tok/s** (code up to 130) | 94 tok/s ¹ | |
| the same, 16 new prompts written after the tuning: code, reasoning, prose | **84 tok/s** (54-116) | | |
| writing without a drafter | **52 tok/s** | | 48 / 49.3 |
| rewriting a Python file (a function renamed, an argument added), through the server | **162 tok/s** | | |
| reading 3,635 tokens (chunks of 1024) | **433 tok/s** | | 349 / 399 |
| reading 32,715 tokens | **401 tok/s** | | 325 / 372 |
| through the server: reading 4,043 / 30,543 tokens | | **486** / 455 tok/s | |
| a turn that adds 175 tokens, reading | 0.53 s | | 0.79 s |
| a turn that adds 40 tokens, reading | 0.19 s | | 0.35 s |
| the next question after a long reasoned answer (16.5k-token chat) | 0.3-1.3 s of reading | | 43 s |
| through the server: a 98,394-token document | | 405 tok/s, then 63-68 tok/s writing at that depth | |

¹ With both cards set to 185 W by hand. `MG_READ_POWER` raises the limit only while a long prompt is read.

- **Context:** the full 1,048,576 tokens fit, with the drafter too (15.7 GB a card in all, f16 K/V). The 39 sliding-window layers
  keep a ring of window + chunk rows; only the 13 global layers keep every position.
- **Reading is close to the card's limit.** A dense 30B costs ~25 GFLOP a card a token, so the f16 peak of two P100s caps reading at
  ~740 tok/s even at 100 % efficiency. At 125 W the power limit holds the clock down as well (~1,100 MHz).
- **Correctness** against llama.cpp on the CPU (`ref_dump`, Q8_K activations), `tools/compare.py`:

  | Test | KL mean | Same top-1 |
  |---|---|---|
  | 18 tokens | 0.0009 | 18/18 |
  | 24 tokens | 0.003 | 23/24 (one near tie) |
  | last 64 of 3,635 tokens, read in chunks | 0.00129 | 63/64 |
  | the same, one token at a time (writing's kernels) | 0.00132 | |

  The 3,635-token row is from the current build, the others from the builds before the evening of 22 Dec.

- **The evening's reading kernels** (`k_gemm3`, `k_fa2`: +5 %, 414-423 -> 433-440 tok/s on 3,635 tokens, 379 -> 401 on 32,715) against the ones
  before them (`MG_PF3=0 MG_FA=1`):
  - not the same bits: a sum's two f16 halves are added in f16 before they go to f32, and the columns are added in another order;
  - on 57,344 positions of seven texts (prose and code) the text's own next token is as likely as before (mean change +0.00002 nats, a text at
    most 0.00014), and the top token is the same on 99.8 %; the KL against llama.cpp is 0.00129 on the last 64 of 3,635 tokens (0.00128);
  - eight prompts that leave 2 to 107 tokens over a tile get the same next token, and the same bits whichever tile takes the rest.
- **The 22 Dec daytime build against the 20 Dec one:**
  - reading gives the same bits: the last 64 rows of logits and the drafter's five layer inputs on three texts (`cmp`);
  - writing uses other kernels (`k_lr`, `k_wattn`), so its last bits differ; the KL against llama.cpp is the same (0.0013);
  - with drafts and without them, 20 of 20 greedy replies are the same tokens (28 of 28 others the same as the first drafter build's),
    and a token's logits are the same in a window of 1, 2, 3, 5 or 8 at depths of 300, 2,200 and 5,000 tokens.
- **Pictures (22 Dec 2026, live-verified):** `--mmproj` encodes images on the CPU by llama.cpp's mtmd (`serve/mg_vis`, Glimmer's 50-layer projector) and the engine reads the rows as `GENI`; `MG_VIS_MAX_TOKENS` (1024) caps a picture's rows, at about 112 ms a row on 14 cores. A 1600×900 photo and a 64×64 PNG both answered correctly through the live server, with the second turn reusing the cached image prefix. `--vis-gpu` (or `MG_VIS_GPU`) encodes on a third GPU (CUDA device 2) instead, with `mg_vis-gpu` built from a separate CUDA sm_60 llama.cpp (`build/llama-cuda60/`, CPU build untouched, `GGML_CUDA_FORCE_CUBLAS=ON` so cuBLAS computes in F32: Pascal's fp16 path overflows this projector's q8_0 down-projection): the 1008-row photo takes ~3.7 s instead of ~113 s and about 2.2 GiB on that card alone; CPU stays the default. JPEGs are re-encoded as PNG first (`_as_stb_friendly`): stb_image rejects some progressive JPEGs and mtmd's ffmpeg fallback then drops the still. Pillow is used for the re-encode; without it JPEGs pass through unchanged and some progressive JPEGs may fail. The llama.cpp build must be `b4db4ebf8` or newer (the Glimmer projector arrived in ggml-org/llama.cpp#35153; engine-m5n's `b8cf501a3` is too old and stops with `unknown projector type: muse-glimmer-1.5`); `7e9975545` tested. On our two P100s at 125 W, with 14 CPU threads: 384 rows in 37 s, 1,008 rows in 99 s, and a second question about the same picture in 2.4 s.

## Layout on the cards

- Card c holds:
  - query heads 16c..16c+15 and KV head c (one GQA group each), and the gate rows of its heads;
  - the input columns of Wo for its heads;
  - half of the FFN's hidden width (gate | up rows, Wdown's columns);
  - half of the vocabulary;
  - half of the drafter, split the same way (1.0 GiB).
- After Wo and after Wdown the partials meet. Both cards add card 0's and card 1's in the same order, so both keep the same hidden
  state bit for bit.
  - Writing: the floats go card to card over P2P as they are, two to an 8-byte store (`k_joinp`, which also makes the next RMS norm).
    A slot that has not arrived yet holds a NaN pattern no product can give, and the reader puts it back.
  - Reading: a copy engine moves the f32 partials (`k_join_dma`). A chunk runs as two halves of 512 tokens on two streams
    (`MG_HALVES`): while one half's partials cross, the other half computes.

## The drafter (DFlash 2)

`--drafter dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (the server's option too, or `MG_DRAFTER`) loads Meta's drafter from the
model's own GGUF repository. It has 5 layers of the model's width, and drafts a block of tokens at once.

- **A round:** the block runs on both cards, the host walks the selector's lattice over the 16 best tokens of each position, and the
  model checks the drafts in one window of up to 8 tokens. The tokens that stand are the ones the model would have written.
- **How many drafts:** chosen each round from the drafter's own confidence and the measured time of a window of 1..8 tokens, so a hard
  passage costs little. How often a draft of a given confidence stands was measured on 7,719 positions of 20 replies, and the engine
  corrects that table by what it sees in the running reply: code the drafter knows well gets more drafts, free prose fewer.
- **Blocks of 4 or 8 (`MG_D2_ROWS`):** the first three guesses of a block of 4 are as good as those of a block of 8 (1.23 stand against
  1.24, on 5,004 positions), and the block takes 4.0 ms instead of 5.9. A round uses 4 rows, and 8 after a block of 4 whose guesses all
  stood or were likely to, for as long as four or more drafts pay.
- **Pauses (`MG_D2_HOLD`):** in free prose the model may reject most drafts, and then the drafter costs more than it saves. When the last
  ~32 rounds of a reply were 4 % slower than writing one token at a time, the drafts stop for 48 tokens and are tried again; each further
  pause is twice as long, up to 256 tokens. The features of up to 8 tokens go into the drafter's context at once, so a paused reply runs
  as fast as one without the drafter.
- **What it gives:** 1.7 drafts stand of 2.6 offered, 2.7 tokens a round. Of a full block of 7, 2.97 stand (674 positions), the same number our
  PyTorch copy of the drafter gets on the CPU (`tools/df2/`).
- **A sampled reply** is drawn from the model's own logits with the same random numbers, with drafts or without.

## Kernels (`src/`)

### `mg_kern.cuh`

- **`k_mv16`**: the one-token mat-vec of the 20 Dec build (DT 2, the default on sm_60; on sm_61 the f32 `k_mv2` DT 1 tiles
  are the default). `MG_LR=0` brings it back; `k_lr` below took its place.
  - The products are f16 (HFMA2). A nibble pair masked out of a qs word (`w & 0x000F000F`, `>> 8`, `>> 4`, `>> 12`) is already a
    half2 of subnormals q 2^-24, exactly, so there is no permute and no subtraction.
  - x is scaled by 2^S (|x 2^S| < 2^14), rounded to f16, and staged in the pairs the masks give. An f16 sum keeps 8 products
    before it goes to f32 and is scaled back by 2^(24 - S).
  - In mvbench it runs close to the memory bound (gu 499 GB/s, head 494).
  - KL against llama.cpp: 0.00092 on 18 tokens, 0.00305 on 24, 0.00133 3.6k deep. The f32 dots give 0.00090, 0.00304 and 0.0013,
    and both write the same tokens.
- **`k_mv2`**: the f32 mat-vec (`MG_DOT=0|1`).
  - x is staged in shared memory with a pad after every 64 values, and the 32-value sums of x are made once a block.
  - The Q4_K scales are unpacked in registers. Unpacking them from the bytes of a register uint4 put that uint4 on the stack,
    which cost 20-25 %.
  - DT 1 puts the nibble byte under 0x43 with one byte_perm (128 + q), sums (128 + q) x, and takes 128 sum(x) off at the end.
- **`k_qk`**: the q/k norms, RoPE (on the window layers only), and the K/V rows.
- **`k_attn_part` / `k_attn_comb`**: split attention for writing, with an online softmax (`k_wattn` below took the first one's place). Splits are 128 positions, and the card's
  16 query heads run in 4 groups of 4, a group a block (a split's K rows are read once a group). Below ~14k positions a token has
  only a few splits, so the groups put 4x the blocks to work; each query's operations and their order stay the same.
- **`k_fa`**: causal attention for reading, FlashAttention style in HFMA2 (on sm_61 the f32 `k_attn_part<2>` + `k_attn_comb`
  path is the default, `MG_FA=1` selects `k_fa` for comparison; `k_fa2` below is the default on sm_60).
  - A block takes 4 tokens x 16 heads = 64 query rows (one KV head: GQA) over tiles of 32 positions, with the online softmax in f32.
  - The next tile's K / V rows load while the current tile is used.
  - The two 16-byte loads that are multiplied with each other are kept a quarter turn apart, so their registers lie in different
    banks (see "Register banks").
  - KL 0.00128. A 32.7k-token read went from 228 to 285 tok/s.
- **`k_fa2`** (`mg_fa2.cuh`, the default): `k_fa` with fewer instructions around the products.
  - The ring's division is a running remainder, a tile that lies wholly inside every token's reach skips the masks, and the sums are only
    rescaled when a row finds a new largest score.
  - On the global layers a block takes 16 tokens x 4 heads, so a warp's 16 rows belong to one head.
  - Alone it is 6-17 % faster; in the engine the gain is within the noise (0-0.3 % at 32.7k).
- **`k_join`**, **`k_join_dma`**: the exchanges.
  - `MG_XSPLIT=4` runs the product that makes the partials in 4 parts of the chunk's tokens. Each part's copy overlaps the next
    part's product, with the same bits.

### `mg_pf.cuh`

engine-q4e's `k_gemm` for a dense Q4_K problem, and its f32 counterpart `k_gemm32` for sm_61. On sm_60, since the evening of 22 Dec
`k_gemm3` (next section) runs in its place; `MG_PF3=0` brings it back.

- On sm_60, weights are decoded to f16 and multiplied with HFMA2; the sums fold into f32 every 64 columns.
- The default sm_60 tile is 256 threads, 128 rows x 128 tokens, 8 x 8 outputs a lane. It was +4 % over q4e's tile, with the same bits
  (every output is the same sum in the same order).
- On sm_61 (`MG_F32`), `k_gemm32` decodes Q4_K weights to f32 and stages the f16 tokens as f32 once a k-step, then sums
  with f32 FFMA. The default tile on the P5000 is 64 rows x 64 tokens (128 threads, 34.8 KB shared, two blocks an SM;
  bit-identical sums to the other tiles); `MG_GEMM=0` is 128 x 32 (256 threads, 43.5 KB) and `MG_GEMM=1` is 64 x 32
  (26.1 KB). `MG_PF_F16=1` selects the f16 `k_gemm` for comparison.
- What a chunk leaves over (up to 64 tokens) runs in tiles of its own size instead of a whole 128-token tile (`MG_REST`).
- The last layer computes only K and V for the tokens whose logits nobody needs (`MG_LASTKV`).
- A read of up to 16 tokens goes through the writing windows instead (`MG_SHORT`).

### `mg_pf3.cuh`

**`k_gemm3`**: the same tiles and products as `k_gemm`, with fewer instructions around them. The cards are busy all through a read, and 70 %
of that time is this product, so what counts is the share of issue slots that are multiply-adds.

- **The row length is a template parameter.** A thread's tokens lie at constant distances and its weights' pointer moves by a constant, so the
  loads of a step of 64 columns take ~15 integer instructions instead of ~70.
- **One `HADD2.F32` a fold.** A sum's two f16 halves are added and converted by one instruction, every 64 columns.
- **Eight addresses in xor order.** Column group c of a row lies at c ^ (row & 7) in shared memory, so a thread finds the eight groups of
  its products with one xor each, without bank conflicts.
- **A shorter decoder.** A nibble left in the upper half of its byte is the f16 subnormal v 2^-20, so it goes into the multiply-add as it is,
  and the scale carries 2^20. That overflows when d x scale reaches 0.0624. Two blocks of the model do (0.0637, in layer 2's Wdown): the
  scales are checked at load, and a matrix with such a block keeps the plain decoder. Both decoders give the same bits.
- **Result:** a layer's products take 21.75 ms instead of 23.02, and the best shape reaches 77 % of the f16 peak (72 % before).
- **Tried without a gain:** skipping tiles whose attention weights are all zero (0.3 % of them are), a partly unrolled loop (2-4 % slower), and
  another order of the loops.

A warning for whoever changes the layout: a text whose length is a multiple of 128 never runs the smaller tiles that take a chunk's last 1-64
tokens. An early version staged them in the wrong order, and speed and quality on 8,192-token texts looked fine.

### `mg_lr.cuh`

Writing's product for 1 to 8 tokens at once, and the weights' layout.

- **IL32:** the Q4_K rows lie in groups of 32, interleaved by 16 bytes, so every load of a warp is one run of 512 bytes. The values
  are the same. Reading's `k_gemm` uses the same layout: +6 % at 3.6k, the same bits.
- **A lane is a row (`k_lr`).** `k_mv16` split a row's columns over a warp: every lane read its own x and the row ended in a warp
  reduction. Here all 32 lanes use the same x (one broadcast load) and nothing is reduced.
- **Tokens share the weights.** The masks of a weight word serve every token of the window. All products of a window take 14.0 ms
  for 1 token, 15.0 for 2, 19.8 for 4 and 28.2 for 8 (`k_mv16`: 15.9 for one).
- **Column parts.** A row's columns are cut into 4-6 parts, a block each, or there would be too few blocks for the P100's 56 SMs. The
  parts are added in a fixed order, so a token's bits depend on neither the window nor the tile.

### `mg_wattn.cuh`

A window's attention: a block takes all of the window's tokens x its heads over tiles of 128 positions, with f16 products as in
`k_fa`. The tiles lie at absolute positions, so a token's bits do not depend on its window. It is why writing 98k tokens deep still
runs at 63-68 tok/s.

### `mg_df2.cuh`, `mg_draft.cuh`

The drafter's kernels, and the host side of a round.

### `mg_park.cuh`

- **Snapshots:** the window layers' rings as they were after each of the last 3 prompts (`MG_SNAPS`). A chat's next prompt leaves the
  last answer's reasoning out, so the engine has to go back to the end of the prompt before it. When the answer was longer than the
  ring's spare rows (1,024), the whole conversation had to be read again. Now it goes back to the snapshot in ~10 ms.
- **Parked conversations:** a whole conversation moves to page-locked RAM while another one uses the cards (`MG_PARK_MIB`, 8 GiB,
  13 KB a token). Coming back to a 4k-token chat takes 0.03 s instead of 11.
- **What the rings still hold** is counted from the last row written, not from the conversation's length. The 20 Dec build used the
  length: a chat that went back twice within 1,024 tokens (say, a new answer, stopped, and then an earlier message edited) could go on
  from window rows that had been overwritten. `tools/test_back.py` compares seven such replies with a whole new read.

### `mg.cu`

Loading, the exchange, the engine, the command line, and the serving side (`MgServe`, q4e's line protocol from
`q4e_serve.hpp`).

### Register banks (`tools/sassfix.py`)

The P100 reads register r from bank r % 4, and an instruction with two sources in one bank takes a cycle more. ptxas (CUDA 12.4) does
not avoid that: 36 % of the f16 multiply-adds of `k_gemm` had such a conflict. `build.sh` runs `tools/sassfix.py` between ptxas
and fatbinary for reading's kernels (`k_gemm3`, `k_fa2` and the two before them). In `k_gemm3`'s main tile 590 conflicts become 111.

- It only gives other register numbers to running sums. The instructions, their order and their control codes stay.
- Every plan is proved symbolically before it is written, and the patched code is disassembled again and compared. A kernel whose
  plan cannot be proved stays as ptxas made it.
- In `k_gemm` and `k_fa` 1,486 conflicts became 334, and reading at 185 W got 4 % faster (at 125 W the power limit takes most of that back). The logits and
  40 replies of 400 tokens (20 prompts, with and without drafts) are the same as in a build without it.
- `MG_SASSFIX=0 ./build.sh` leaves it out. The first build takes a few minutes longer; the plans are kept in `~/.cache/sassfix`.
  With the 22 Dec evening kernels a first build took 13 minutes on our PC, most of it in nvcc.
- A warning for whoever wants to reuse the idea: memory, conversion and special-function instructions read their registers late. An
  early version of the tool did not know that, and its builds gave results that changed from run to run, while short tests passed.
- **Builds from before 26 December 2026:** please rebuild. `HFMA2` and `HADD2` read their registers late as well when they carry a barrier, and the tool
  did not wait for it, so a new value could overwrite a source still to be read. SentientSun found it by reading the code
  ([issue 103](https://github.com/Megla123/Scream-P100/issues/103)) and sent the repair and a second, independent check of the finished
  registers (`tools/sassfix_hazards.py`). We had never seen a wrong answer from it, but there was no guarantee. The repair costs some of the gain: over this
  engine's 28 kernels 13,559 conflicts now become 3,484 (2,834 before).
- **`tools/sassperm.py`** (28 December 2026, used by `m5n` so far) runs behind it for kernels whose 128 registers are all taken: a one-to-one renumbering of the
  whole kernel, so every value keeps a register of its own and every order, barrier and stall means what it meant. It also sets operand cache flags (`.reuse`) that
  ptxas leaves out ([what it brought](../engine-m5n/README.md#how-it-works)).

## Serving (`serve/`)

`mg_server.py` is an OpenAI-compatible server. It also answers what a llama-server client asks: `/health`, `/props`, `/slots`,
`/tokenize`, `/apply-template`, `/metrics`, `/v1/models`, and `/v1/chat/completions` (with and without streaming).

- **Template:** the GGUF's own Jinja chat template (`<|start|>ROLE<|message|>...<|eot|>`), with reasoning strength low / medium /
  high / xhigh. The default is `MG_EFFORT=high`; the template's own default is xhigh.
- **Reply:**
  - `to=self` messages stream as `reasoning_content`;
  - `to=commentary` and `to=user` messages stream as `content`;
  - any other recipient is a tool call: an `<atem:function_calls>` block, its parameters typed by the tool's schema.
- **Sampling:** the GGUF's defaults (temperature 1.0, top_p 0.95, top_k 64) unless the request sets its own.
- **Conversations:** a new prompt goes on from the longest prefix it shares with the last one, from a snapshot when the window layers'
  ring no longer holds that point, or from a parked conversation in RAM.
- **Drafter:** `--drafter GGUF` (or `MG_DRAFTER`). The engine runs without it too.
- **Tokenizer:** engine-m5n's `m5n_tok` (llama.cpp's tokenizer).
- **Power:** the cards' limits stay as you set them. `MG_READ_POWER=185:1024` (opt-in) raises them to 185 W while a read of
  1024+ tokens runs (needs password-less `sudo -n nvidia-smi -pl`).
- **Monitor:** `/` and `/monitor` serve a dark mini page (Model state, Speed graphs, Context fill, Disk read per whole disk
  from `/proc/diskstats`), fed by `/monitor/data` every 1 s; `--no-webui` turns it all off (page, feed and sampler). The page is `serve/monitor.html`, re-read
  when its mtime changes, so editing it needs no restart.
- `make_mg_server.py` shows how `mg_server.py` was made from engine-m5n's `m5n_server.py` of commit `20cfdb11`: the template, the reply's
  parser and the defaults change; the rest is the same. `m5n_server.py` has gone its own way since then and the script no longer runs on
  it, so change `mg_server.py` directly.

```
serve/run_server.sh --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --drafter dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --alias muse-glimmer-1.5 --host 127.0.0.1 --port 8080 -c 262144
python3 serve/test_chat.py http://127.0.0.1:8080      # a question, a stream, the next turn, a tool call
python3 serve/test_long.py http://127.0.0.1:8080 DOC  # a document and a question on it
```

Pictures need the model's mmproj and `mg_vis`, built against llama.cpp `b4db4ebf8` or newer:

```
MG_VIS_LLAMA=/path/to/llama.cpp serve/build_mg_vis.sh        # a llama.cpp built with shared libraries in build/bin
serve/run_server.sh ... --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf
```

Through the server:

- six replies of 400 tokens, greedy and sampled: 76-110 tok/s with the drafter, 53-54 without it, the same text (125 W);
- a 98,394-token document with two hidden facts: both found; asked again, the answer came in 3.5 s;
- the tool call came back as `get_weather {"city": "Ljubljana", "days": 3}`, with `days` typed as an integer.

## Quadro P5000 16 GB (sm_61)

```bash
bash engine-mg/build.sh --p5000          # -> engine-mg/build-p5000/mg (-arch=sm_61 -DMG_ARCH=61 -DMG_P5000=1)
```

The sm_61 build sets `MG_ARCH=61` (`MG_F32=1`) and defines `MG_P5000=1` (`MG_P5000` defaults to 0 in `mg_kern.cuh`, so
other builds are unchanged); all P5000 code is behind `#if MG_F32` / `#if MG_P5000`, and the sm_60 build's kernels,
defaults and bits are unchanged. GP104 runs FP16 arithmetic at 1/64 of f32, so the sm_61 defaults are f32:

- **Decode (mat-vec):** `k_mv2` with the f32 dot DT 1 and the f32 tile defaults `16,2 / 8,4 / 32,4 / 32,4 / 32,8`
  (`MG_MV_*` still override). `MG_DOT=2` selects the f16 `k_mv16` for comparison (slow on GP104).
- **Window product and drafter (`k_lr5`, `mg_p5000.cuh`):** under `#if MG_P5000`, the window product of Q4_K weights
  runs the f32 `k_lr5` kernel with the IL32 weight layout and the column segments; `k_lrprep5` writes raw f32 vectors
  into `P.xf` (`[T][nb][QK]`) and the raw 32-value sums into `P.ssn`. The nibble decoder is `q128` (`128+q`, the
  `-128*sum(x)` folded into the min term of each 16-value block), and every sum has a fixed order independent of the
  window size T, tile shape and superblock staging (a token gets the same bits alone and in a window; the q128 error
  against f32 `k_mv2` is rel 5.4e-7, max 1.19e-6 before q128, slightly lower after it). All kinds and T use one tile
  `{rl=1, wpb=8, ts=8}`; the window's residual join, f32 attention and the drafter's mat-vecs/convolution use
  `k_joinp5`, `k_wattn5`, `k_d2_hmv5` and `k_d2_convp5`, and the drafter plans with P5000 window/token timings
  (`tw`, `tok_ms`, `r_ms`, `r_tok`). `MG_LR=0` / `MG_WATTN=0` remain the comparison fallback.
- **Reading attention:** the f32 `k_attn_part<2>` + `k_attn_comb` path is the default (`MG_FA=0`); `MG_FA=1` selects the
  f16 `k_fa` for comparison.
- **Prompt product:** `k_gemm32` (`mg_pf.cuh`, from q4e's f32 prompt kernel): Q4_K weights decoded to f32 and f16 tokens
  staged to f32 once a k-step, sums in f32 FFMA. Default tile 64 x 64 (`NT=128, RG=8, RL=8, TL=4`, 34.8 KB shared,
  two blocks an SM); `MG_GEMM=0` is 128 x 32 (`NT=256, RG=16, RL=8, TL=2`, 43.5 KB) and `MG_GEMM=1` is 64 x 32
  (26.1 KB). `MG_PF_F16=1` runs the P100's f16 `k_gemm` for comparison (slow on GP104). The f32 path is rounding-level
  equal to the f16 path, not bit-exact.
- **Opt-in DP4A prompt product (`MG_PF_DP4A=1`, default off, lossy):** `k_gemm32_dp4a` (`mg_pf.cuh`, under
  `#if MG_P5000`) quantizes the activations once a tile to int8 with an f32 scale per 32 values and sum, decodes Q4_K
  weights to packed int8 with their per-16 scales and offsets, accumulates each 16-value half with native sm_61
  `__dp4a` in int32, and folds into f32; the default f32 `k_gemm32` path is untouched. It only runs when `MG_PF_HALF=0`
  (`MG_PF_HALF` still takes precedence). Standalone checks: relative rms 3.59e-3-4.18e-3, the same error across the
  64 x 32 / 64 x 64 / 128 x 32 tiles including odd M/T; M=19,968, K=6,656, T=1,024: 64.22 ms f32 against 53.53 ms DP4A
  (~1.2x). The default `--p5000` build keeps `MG_SASSFIX=1`: it patches 28 kernels (`k_fa`, `k_fa2`, `k_gemm3`,
  `k_gemm<DenseKT<true>>`; bank conflicts 13,829 → 3,252); `k_gemm32`/`k_gemm32_dp4a` have no HFMA2 loops and need no
  patching, and the sm_60 tool/default is unchanged.

The build is sm_61 only: it does not run on P100 (sm_60) cards, and the P100 build does not run on P5000s. Both builds
compile (`sm_60` and `sm_61`). `k_gemm32` (all three tiles, M=300, T=37) was checked against a CPU f64 Q4_K
dequantization: max abs 2.6e-3 on sums of magnitude ~100 (f32 rounding); `k_mv2` DT 1 against DT 0 in `mvbench`:
relative rms 1.8e-6-3.8e-6.

**Full-model checks (29 Dec 2026, two Quadro P5000 16 GB, 180 W a card).** With the f32 `k_lr5` path (`mg_p5000.cuh`):

- Correctness: the 18-token prompt's 20 tokens are bit-identical to `MG_LR=0 MG_WATTN=0`; window sizes
  `--win 1/2/3/4/8` give bit-identical logits; the chunk and window paths differ only by rounding, same top-1; the
  `k_lr5` multi-config test over 80 T x tile combinations is bit-identical. The sm_60 build's SASS differs from the
  previous commit only in the `identifier` path lines (no instruction differences).
- Writing: 20 tokens after the 18-token prompt: **27.64 tok/s** (27.4 -> 31.95 tok/s with the drafter, 1.58 tokens a
  round, 0.58 accepted). After the 3,635-token prompt (read 26.7 / 26.9 s = ~136 tok/s): **51.3 tok/s** with the
  drafter (4.75 tokens a round, 3.75 accepted) against 26.8 tok/s without; window T=1 37.3 ms, T=2 41.2 ms, T=4
  51.5 ms, T=8 110.1 ms (draft 14.4 ms).
- The earlier 22 Dec check against llama.cpp on the CPU (`muse-glimmer`, Q8_K activations, `tools/compare.py`) gave KL
  0.00093 / 17/18 top-1 on 18 tokens and KL 0.00017 / 64/64 on the last 64 of 3,635 tokens; reading 3,635 tokens in
  chunks of 1,024 was 27.9-32.4 s (112-130 tok/s); `MG_GEMM=2` gave bit-identical logits to `MG_GEMM=0` at 3,635
  tokens; `--chunk 1` wrote the same 32 tokens as chunks of 1,024.
- Opt-in paths on the full model: `MG_PF_F16=1` 1.8 tok/s for the 18-token prompt (f16 HFMA2 on GP104), `MG_DOT=2`
  3.0 tok/s writing, `MG_FA=1` works; all three give the same KL 0.00093 and tokens as the defaults.

## Build and test

```
./build.sh [OUT]          # nvcc sm_60 -> mg (links cuBLAS); refuses under 30 GiB free RAM, stops nvcc under 20 GiB
./build.sh --p5000 [OUT]  # nvcc sm_61 -> build-p5000/mg (MG_ARCH=61, MG_P5000=1)
./mg --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --tokens prompt.bin [--gen N] [--chunk 1024] [--ctx N] [--dump DIR] [--last N]
VOCAB=202048 python3 tools/compare.py REF_DIR DUMP_DIR 0
./mg --model ... --tokens prompt.bin --gen 300 --drafter DFLASH.gguf   # the same reply without and with drafts, and the speed of both
```

- `--tokens` takes int32 token ids. llama.cpp's `ref_dump` (`engine-m5n/ref/`) writes them, along with the reference logits.
- `--chunk 1` reads one token at a time.
- `--modes "0:1 4:3"` reads every file of `--tokens A,B,...` once for each pair `MG_PF3:MG_FA` (`--rounds R`: R times in turn) and prints the
  time, the next token and a check sum of the logits. With `--nll DIR` it writes how likely each of the text's own next tokens was;
  `../engine-m5n/tools/nll.py DIR 2 NAMES` compares the two.
- `--win W --wfrom P` reads in windows of W tokens from position P on (with `--dump`: do the logits depend on the window?).

### Switches (environment variables)

| Switch | Default | What it does |
|---|---|---|
| `MG_MV_QKVG`, `MG_MV_O`, `MG_MV_GU`, `MG_MV_D`, `MG_MV_HEAD=warps,rows,dot` | sm_60: 8,4,2 / 16,4,2 / 32,4,2 / 16,4,2 / 8,4,2; sm_61: 16,2,1 / 8,4,1 / 32,4,1 / 32,4,1 / 32,8,1 | the mat-vec tiles and dot |
| `MG_DOT=0\|1\|2` | per matrix (sm_60: 2; sm_61: 1) | one dot for all. `MG_DOT=1` (f32) is 40.7 tok/s with the f16 tiles on sm_60; the best f32 tiles (16,2 / 8,4 / 32,4 / 32,4 / 32,8) give 42.75 and are the sm_61 defaults. `MG_DOT=2` (f16) is slow on GP104 |
| `MG_PF_F16` | 0 (sm_61 only) | 1: the P100's f16 prompt `k_gemm` instead of the f32 `k_gemm32` (slow on GP104, comparison only) |
| `MG_PF_DP4A` | 0 (off) | engine-mg P5000 build (`MG_P5000`): the Q4_K prompt products (`k_gemm32_dp4a`) on int8 activations + native DP4A instead of `k_gemm32`; only when `MG_PF_HALF=0`. **Lossy**: relative rms 3.59e-3-4.18e-3; standalone 19,968 x 6,656 x 1,024: 64.22 ms f32 vs 53.53 ms DP4A (~1.2x) |
| `MG_DRAFTER` (server), `--drafter` | none | Meta's DFlash 2 drafter: 52 -> 88 tok/s, the same replies |
| `MG_D2_ROWS` | 0 | the drafter's block. 0: 4 or 8 rows as the text goes; 2-8: always this many (the last token and one draft less) |
| `MG_D2_HOLD` | 48 | tokens of the first pause when drafts do not pay (0: drafts always). The replies are the same |
| `MG_D2_QMIN` | 0 | 0: the planned number of drafts; above 0: drafts up to the first one with a confidence under it |
| `MG_LR` | 1 | the interleaved rows and `k_lr` (P5000 build: the f32 `k_lr5` in `mg_p5000.cuh`). 0: the 20 Dec kernels (ggml's row order, one token at a time, no drafter, no snapshots) |
| `MG_WATTN` | 1 | the windows' f16 attention (P5000 build: f32 `k_wattn5`); 0: `k_attn_part` |
| `MG_XW` | 2 | floats a store of the windows' exchange (1: a count and a float) |
| `MG_HALVES` | 1 | reading: a chunk in two halves on two streams, the same bits, +5 % |
| `MG_PF3` | 4 | reading's product (sm_60; with `MG_PF_F16=1` on sm_61): 4 `k_gemm3`, 3 the same with the plain decoder everywhere, 0 `k_gemm` |
| `MG_FA` | sm_60: 3; sm_61: 0 | reading's attention: 3 `k_fa2`, 2 the same without the one-head blocks, 1 `k_fa`, 0 the f32 kernels (`k_attn_part<2>` + `k_attn_comb`, the sm_61 default) |
| `MG_LASTKV`, `MG_REST` | 1, 1 | reading: only K and V in the last layer where no logits are needed; small tiles for a chunk's rest. The same bits |
| `MG_SHORT` | 16 | a read of up to this many tokens goes through windows |
| `MG_SNAPS` | 3 | snapshots a conversation keeps (0: none) |
| `MG_PARK_MIB` | 8192 | page-locked RAM for parked conversations, by default at most a quarter of the free RAM (0: none) |
| `MG_CHUNK` / `--chunk` | 1024 | tokens read in one chunk |
| `MG_AHG` | 4 | writing's attention: the card's 16 query heads in 4 groups of blocks (2, 1: fewer). Each query's operations stay the same, so the same bits; +3.4 % short, +2.6 % at 3.6k |
| `MG_POOL`, `MG_EMB_RAM` | 1, 1 | card 1 on one thread for the whole run instead of a new thread a token (+0.6 %); the token table copied out of the model file's mapping at load (no page faults between tokens) |
| `MG_GEMM=0..5` | sm_60: 4; sm_61: 2 | tile shapes for reading (0-3 are q4e's). On sm_61 with the f32 path: 0 = 128 x 32, 1 = 64 x 32, 2 = 64 x 64 (default); on sm_60 (or with `MG_PF_F16=1`) the old 0..5 shapes |
| `MG_READ_POWER` | off | `185:1024`: 185 W while a read of 1024+ tokens runs (above) |

Tried and left off:

| Switch | What it does | Result |
|---|---|---|
| `MG_FOLD` (with `MG_PF3=0`) | the f16 -> f32 folds of `k_gemm` | +1.5 %, not the same bits |
| `MG_PF_HALF=1` (with `MG_LR=0`) | reading's f16 sums over a whole row | +5.5 % at 3.6k, but 8 times the product's error (1.1e-3 -> 8.4e-3) and KL 0.00128 -> 0.00164 |
| `MG_PF_HALF=2\|3` | cuBLAS HGEMM for the large matrices / for all | 0.5-3 % slower: `k_gemm` is f16 already |
| `MG_SEND=1` | the producers send their rows to the other card themselves | slower |
| `MG_GRAPH=1` | one token as a CUDA graph | the same bits, no gain |
| `-DMG_SWZ=1` | another shared-memory swizzle | the same bits, 277 vs 347 tok/s |

Other switches:

- `MG_MV_QKVG`, `MG_MV_O`, `MG_MV_GU`, `MG_MV_D`, `MG_MV_HEAD=warps,rows,dot` and `MG_DOT=0|1|2`: the tiles and the dot of the 20 Dec
  mat-vecs (with `MG_LR=0`). `MG_DOT=1` (f32) was 40.7-42.75 tok/s against 48.
- `MG_LR_GU_4=2,4,4` (matrix, tokens = rows a lane, warps, superblocks staged): another `k_lr` tile. Build with `-DMG_LR_ALL` for all of them.
- `MG_LOG_TOKS=FILE`: every conversation's token ids, for the drafter's offline judge (`tools/df2/`).
- `MG_XDMA=0`: reading's exchange by `k_join` instead of the copy engine.
- `MG_XCHG=host`: the exchange through mapped host memory.

### Benchmarks (`tools/`)

- **`tools/gemmbench.cu`** times the reading product alone (1024 tokens, 125 W, ~1,170 MHz), in TFLOPS:

  | Variant | TFLOPS |
  |---|---|
  | `k_gemm` | 10.3-10.8 |
  | the same loop without Q4_K decoding and without f32 folds | 11.0-11.2 |
  | cuBLAS HGEMM, all f16 (qkvg / gu / down) | 7.7 / 11.0 / 11.55 |
  | cuBLAS with f32 accumulation | 5.0-6.5 |

- **`tools/mvbench.cu`** times the mat-vec kernels alone. At 125 W the P100 drops to ~860-1000 MHz under the mat-vec (power cap).
  Tune the tiles in the engine, though: alone, the kernels favoured smaller blocks than a whole token does.
- **`tools/test_back.py ENGINE MODEL TOKENS [DRAFTER]`** checks the conversation's bookkeeping: prompts that go back by any number of tokens, are
  stopped halfway or come back from RAM must get the reply of a whole new read.
- **`tools/lrbench.cu`**: `k_lr` for 1..8 tokens against `k_mv16`: time, distance from the f32 product, and that a token's bits do not
  depend on the window.
- **`tools/gemm2bench.cu`**: reading's products on the real matrices, with two more tile designs (`src/mg_pf2.cuh`) that were not faster.
- **`tools/p2pbench.cu`**, **`tools/joinbench.cu`**: the exchange of 1-8 rows between the cards inside a kernel. A `float2` store to the other
  card is split into 4-byte stores by the compiler; one `unsigned long long` store took 8 rows from 465 to 51 us.
- **`tools/df2/`**: the drafter in PyTorch on the CPU (`df2_mg_torch.py`), judged on the engine's own replies (`collect_replies.py`).
  `plan_sim.py` walks a rule for the number of drafts, the block and the pauses through logged replies without the cards: it
  predicted +4 % and +8 % for the rules above on two sets of prompts, and the cards gave +3 % and +6 % (+4 % on 16 new ones).

## Credits

- The model's graph comes from llama.cpp.
- `k_gemm` and the Q4_K f16 decoder come from engine-q4e (`q4e_pf.cuh`), as does the serving protocol (`q4e_serve.*`).
- The drafter is Meta's DFlash 2; its math follows llama.cpp's `dflash.cpp` and `dflash2.cpp`, and its attention and top-16 come from our
  engine-inkling2.
- The split-card exchange, the server and the tokenizer come from engine-m5n; the GGUF reader comes from engine-q4e.
- Pictures (`serve/mg_vis.cpp`, `--mmproj`) are Neon-Pumpkin's work (#85), on llama.cpp's mtmd, and so is the monitor page (`serve/monitor.html`, #89).
