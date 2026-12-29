# engine-m5n — Mistral 5 Nano on two Tesla P100 (and Quadro P5000)

Our own engine for Mistral AI's **Mistral 5 Nano** preview (`NemoChonk-Nano-95B-A7B-Preview`: 95.2B parameters, 6.7B active,
512 experts a MoE layer in MXFP4, gated-delta-product and MQA layers, three hyper-connection streams, a multi-token-prediction
head), written from scratch for two Tesla P100 16 GB (sm_60). The model's math follows llama.cpp's `src/models/nemochonk.cpp`, written
from its description. Our server talks to the engine over [Strata](https://github.com/Niko1221/Strata)'s line protocol.

## Speed (28 Dec 2026, two P100 at 125 W)

| | FP16, the default | `M5N_PF_HALF=0` ([FP32](#reading-in-fp16-the-default-or-fp32-a-switch)) |
|---|---:|---:|
| 📖 Reading 4,198 tokens | **1,160 tok/s** | **810 tok/s** |
| 📖 Reading 33,577 tokens | **1,700 tok/s** (1,540 before) | **990 tok/s** |
| 📖 A next turn of 1,046 tokens after 30,000 (server, 23 Dec) | **836 tok/s** (649 the day before) | |
| ⚡ Short next turns, as agents send them: the first token after 17 / 50 / 100 / 300 new tokens (server, conversations of 4,000 tokens) | **69 / 109 / 171 / 382 ms** (164 / 221 / 319 / 464 with the build before) | |
| 📖 A 223,936-token document (server) | **157 s · 1,422 tok/s** (163 s before) | **250 s · 897 tok/s** |
| 📖 A 465,811-token document (server) | **6.3 min · 1,238 tok/s** (6.8 min before) | **9.4 min · 813 tok/s** (459,080 tokens, 22 Dec) |
| 📖 A 733,780-token document (server, `-c 768k`, the build of 24 Dec) | **12 min · 1,007 tok/s** | |
| 📖 A 1,037,421-token document (server, `-c 1m`, the build of 24 Dec) | **19.6 min · 883 tok/s** | |
| ✍️ Writing new code (server, the MTP head's drafts; [prose and the rest](#how-it-works)) | **138 tok/s** (110 without the head) | the same |
| ✍️ One token at a time, code (test program) | **104 tok/s** | the same |
| ✍️ The same, 14 short tasks through the engine's serving mode (code, prose, reasoning, tools), `-c 768k` (24 Dec) | **109 tok/s** | the same |
| ✏️ A Python file edited (server, drafts from the conversation and the head) | **164 tok/s** (156 without the head) | |
| ✍️ Three replies in a row after 223,936 / 465,811 tokens ([how measured](#context-sizes)) | **107 / 100 tok/s** (91 / 85 before) | the same |
| ✍️ The same after 733,780 / 1,037,421 tokens, without the head (24 Dec) | **79 / 75 tok/s** | the same |
| ✍️ Five turns of a conversation after 29,127 tokens, without the head (24 Dec) | **99 tok/s** | the same |

All reads start from empty expert slots, in chunks of 4,096 tokens, layer by layer in groups of up to 6 chunks. Nothing here raises a
power limit: the reading got faster by doing less work ([how](#how-it-works)). All of it
with ggml-org's current upload (Q8_0 dense weights) and the host CPU at its full clock ([why it matters](#host-cpu-clock)).

## Status

| | |
|---|---|
| Output | the same as llama.cpp within float error. With the current upload (Q8_0 dense weights, see [the model](#requirements)) prompt logits mean KL 0.0003–0.0022 against llama.cpp on the same file with either [read](#reading-in-fp16-the-default-or-fp32-a-switch) (FP16 or FP32), the same top-1 on 151/152 (code), 40/41 (short prose in another language, not one of the prompts in `tools/prompts`) and 62/64 positions (a 4,198-token document; 64/64 with the FP16 read of 28 Dec); llama.cpp itself moves that much between the two uploads (its CPU path rounds the activations to 8 bits against Q8_0 weights, `m5n` keeps them in f32), and against llama.cpp on the BF16 upload `m5n` on the Q8_0 one is the closer of the two (top-1 20/20, 39/41, 152/152 against llama.cpp's own 18/20, 38/41, 151/152). With revision `5b23cec` (BF16): KL 0.0001–0.0016, top-1 152/152, 40/41, 62/64 |
| Writing | with drafts from the conversation and from the model's MTP head, checked in windows: every reply is the one it writes a token at a time. ggml-org's current upload keeps its dense weights in Q8_0 and `m5n` reads them as stored (revision `5b23cec` with BF16 dense weights writes about a fifth slower). Sampled replies (temperature 0.7) are as fast as greedy ones: the pick comes from the cards' top-k, the same tokens |
| Reading | in chunks of 4,096 tokens (2,048 before 22 Dec afternoon), layer by layer, in FP16 with short sums unless `M5N_PF_HALF=0` (FP32); a conversation's next turn reads only its new tokens |
| Context | **up to 1M** (1,048,576 positions, the model's own limit) with `-c` (128k by default; see [Context sizes](#context-sizes)). The context takes memory only as the conversation grows ([how](#how-it-works)): a short conversation has 54 % of the experts in VRAM whatever `-c` says, a full 128k leaves 48 %. Past 128k the K/V rows move to RAM, so 512k still leaves 48 %, 768k 46 % and 1M 43 %. In all the long documents above the model found two facts hidden at 5 % and 60 % of the text |
| Pictures | with the model's mmproj, **encoded on the cards** since 24 Dec: 1,034 rows (the default limit is 1,024 merged patches) in **1.9 s**, 90 s on 14 CPU threads before; then read like text. A later turn with the same picture reuses it ([how](#how-it-works)) |
| Conversations | one is answered at a time; **the others wait in RAM** and go on where they stopped: 26k tokens are back in 0.1 s, 224k in 0.6 s (a 165 s read before), every reply the same to the last character ([how](#how-it-works)) |
| Not yet | several conversations answered at once |

## How it works

- **Every layer on both cards.** GDP heads 12 / 12, MQA query heads 8 / 8 (the single K/V head and the indexer on both), every
  FFN's hidden width halved (dense, shared expert, experts), `latent_up` split by its input, the output vocabulary halved.
  Partial sums meet in 8-byte words (a count and the float) written card to card over P2P (probed at start; mapped host memory
  otherwise): both cards add card 0's + card 1's, so both hold the same bits.
- **Experts that do not fit.** 48 GB of experts: each card keeps its half of every expert in page-locked RAM on its own NUMA node
  and 54 % of them in VRAM slots under one LRU, fewer once the context is long (both cards take the same decisions from the same picks). The router reads the
  block's input before the mixer (the model's shortcut), so a missing half is on its way while the mixer runs; the router, the
  latent down projection and the routed experts run on a second stream beside the mixer, the resident halves at once.
- **Attention at depth.** The scores of all 8 query heads of a key in one warp over many blocks, the V sum only over the indexer's
  2,048 positions in order, and the indexer's top-2,048 by a multi-block radix select past 8k: the same bits as one block a
  head, and writing after 33k tokens twice as fast (21 -> 43 tok/s).
- **The indexer on long prompts.** Each new token's indexer scores every earlier position (4 heads of 128), so long reads grow
  with the square of the length. A thread takes a key (its 128 values in registers) and does a warp's arithmetic alone in the
  same order: each lane's four products, then `warp_sum`'s xor tree, the lanes taken in bit-reversed order on a stack of five
  partial sums. No shuffles, the same bits, 3.5x faster. The top-2,048 comes from one pass instead of five: a sample of 2,048
  scores gives a lower bound, the keys above it (and the first 2,048 equal to it) are collected in position order, and the old
  radix select runs on those few thousand (all keys when the sample misleads): the same lists, 5-6x faster. Each card lists
  half of a chunk's tokens and copies them to the other. A 459,080-token document: 27.6 -> 12.9 min.
- **Writing deep in the context.** A written token's attention scored every position (writing -inf for those the indexer left
  out), and its softmax went over all of them three times in 8 blocks: ~2.9 ms a layer at 460k. Now the indexer's flags become a
  list of its 2,048 positions (`k_flag_cnt`, `k_flag_list`), only those keys are scored (`k_attn_scl`), each head's weights and
  sum are taken over the list (`k_attn_el`: thread t still adds the positions p % 256 == t in ascending order, the others added
  zeros), and the V rows go through shared memory in tiles once for all 8 heads (`k_attn_vx`, each head's chain in list order).
  The same bits (all 64 written tokens' logits compared after a 131,072-token prompt); a layer at 460k 3.6 -> 0.44 ms.
- **Q8_0 dense weights as stored** (21 Dec evening). Writing one token reads every dense matrix once: on a card ~2.4B weights a
  token, more than half of a token's time in BF16. The current upload has them in Q8_0 (blocks of 32 int8 and an f16 scale), and
  `m5n` keeps them so on the cards (int8 rows and the scales in two arrays: 2.34 instead of 4.24 GiB a card, so 54 instead of
  46 % of the experts fit in VRAM at an 8k context). A weight is built from its byte in one exact `fmaf`: byte u = q + 128 in bits
  8..15 of 2^23 gives b = 2^23 + 256u, and fmaf(b, d / 256, -(2^15 + 128) d) is q·d before its single rounding (both constants are
  exact, and q·d is a float), the value llama.cpp dequantizes. A lane takes 16 columns a chunk (one 16-byte load), 4 rows a warp
  share each x load; the kernels (`k_mv3q`, `k_mvTq` for windows, `k_q8_f32` for chunked reading) are checked bit for bit against
  a host emulation of their order (`bench/mb_q8.cu`, every dense shape). The dense mat-vecs 1.5x faster, writing code 70–72 ->
  90 tok/s on the same file, the activations kept in f32 (llama.cpp's CPU path rounds them to 8 bits).
- **x in shared memory for the dense products** (`k_mvTs`, 22 Dec). The Q8_0 mat-vecs read their input vector through the L1
  cache once a row. Now a block copies it into its shared memory first and all its rows read it there; which layout is fastest
  depends on the matrix, so each shape takes its own from a table measured with `bench/mb_mvs.cu` (`M5N_MVS=5`). A token's dense
  products 6.5 -> 5.8 ms a card, a window's 10.1 -> 7.0 (2 tokens), 13.0 -> 8.2 (3) and 16.3 -> 9.0 ms (4): the same bits.
- **MXFP4 without a table.** A nibble goes straight to f32 bits (magnitude into exponent/mantissa, the sign to bit 31) against x
  scaled by 2^100, so every product is exact and every sum is the table version's times a power of two: the same bits, no
  conversion instruction. All sums are f32 in a fixed order (a warp a row, then one shuffle tree). Pascal shifts at half its
  arithmetic rate and a nibble needed two shifts; since 22 Dec one shift and two bit selects move all signs of a word next to where
  their magnitudes need them, about one shift a nibble (`nib8_f32`): ten experts' UP 42.8 -> 36.9 us and DOWN 42.6 -> 33.8, the
  same bits (`bench/mb_up.cu`).
- **The experts in VRAM do not wait for the host** (`M5N_MIRROR`, 22 Dec). The host decides the expert cache, so a MoE block used
  to stop after its router: the picks went to the host, the host looked them up and launched the experts. Now the host keeps every
  expert's VRAM slot in a table the card can read. The router's last kernel looks up its own ten picks and the ones in VRAM run at
  once, inside the same CUDA graph; the host only copies and launches the missing ones, and updates the table before the next
  block. The host stays the only one that decides, so both cards agree, and the bits are the same.
- **Prompts in chunks.** Dense matrices through cuBLAS SGEMM (BF16 or Q8_0 widened to f32 exactly), the experts as an MXFP4 GEMM layer by layer
  (32 sums a thread) with the halves not in VRAM copied over PCIe, GDP's recurrence and attention token by token in the
  one-token path's arithmetic (2 query heads a block share each K/V row; the indexer reads each key row once for 8 queries). The same KL against llama.cpp as reading one token at a time; the last chunk leaves its experts in the VRAM slots.
- **The exchange under the GEMM** (`M5N_XS`, 21 Dec). The cards meet two or three times a block of a chunk: each copies its
  partial sums (2,048 x 3,072 floats, 25 MB) to the other over P2P, and that copy held the compute stream 4.5 s of a 48 s read
  of 33,577 tokens. Now the last GEMM before an exchange runs in two halves of 1,024 tokens, the first half copied while the
  second computes (in MoE blocks the shared expert's down GEMM goes last: latent_up first, then += shared down, one float
  addition either way). cuBLAS takes the same kernel for 1,024 tokens as for 2,048, so the logits stay the same (checked at
  4k and 33k); smaller slices change them and are not used. Cold, 125 W: 4,198 tokens 670 -> 723 tok/s, 33,577 700 -> 718.
- **GDP's recurrence in shorter chains** (`k_gdp_core_T3`, 22 Dec). A chunk's gated-delta-product steps run token after token, so
  their speed is the length of one step. The same f32 sums now run in four chains side by side, about 2x faster. The last bits move
  as with any other order of a sum (KL against llama.cpp as before); `M5N_GDP2=1` gives the earlier bits.
- **Prompts layer by layer** (`M5N_LM`, 20 Dec). A chunk of 2,048 tokens or more picks nearly every expert of a layer, so reading
  chunk after chunk copied ~70 % of all expert halves over PCIe again for every chunk. Now a group of up to 6 chunks (4 before 22 Dec) goes
  through block l chunk by chunk before block l + 1: a block's missing halves are copied once a group, into the VRAM slots,
  and the group's other chunks find them there. Each chunk keeps its HC streams and next reads (5 rows of 3,072 floats a token)
  between blocks in slots borrowed from the end of the expert pool for the group, given back empty afterwards. As soon as the
  first chunk has run block l, block l + 1's picks for it are known (the router reads the block's input before the mixer), so
  those halves are copied on their own stream while the group's other chunks still run block l (`M5N_LM_PF`). Snapshots for
  prefix reuse that fall inside a group are written block by block as their chunk passes. The same kernels on the same rows
  in the same order: the same bits as chunk by chunk (checked with `cmp` on the logits and written tokens at 4k and 33k, and
  through the server: the same answers). The last two groups share what is left evenly (`M5N_LM_EVEN`): a prompt's last 800
  tokens used to be a group of their own and spent more than half of their 1.8 s waiting for experts.
- **The exchange behind the next chunk** (`M5N_LM_PIPE`, 22 Dec). In each block a chunk has two or three points where a card needs
  the other card's sums, and both cards used to stop there until the copy had crossed (1.9 s of a 32 s fast read). In groups of 4 chunks
  or more a block's work is now cut into four stages at those points, and the stages of neighbouring chunks alternate: while one
  chunk's sums cross, the next chunk's mixer or experts run. The same kernels on the same rows, every recurrent state in its order:
  the same bits. Cold, 33,577 tokens: 744 -> 774 tok/s, with the FP16 read of that day 1,109 -> 1,160. Groups of 3 lose more than they hide.
- **Less work a token when reading** (22 Dec, afternoon). At 125 W a P100 reading a prompt sits at its power limit, so filling its
  idle gaps gains nothing (we tried: the experts beside the mixer, the same time) and only fewer operations help:
  - *The experts' zeros* (`M5N_PF_ZERO`, `k_moe_dn0`, `k_moe_dnh0`). relu² leaves 86 % of an expert's hidden units exactly 0. The DOWN
    product now skips a hidden unit when all four picks of a warp have it at 0 (70 % of them), and adding 0·w never changed a sum: the
    same bits, 1.6x faster (FP16 1.35x).
  - *Attention as tiled products* (`M5N_ATTNT=5`, `k_attn5_*`). Every token attends over its own list of 2,048 positions, so the
    scores were taken key by key with a shuffle tree each. Now a tile is one token's 8 heads by 256 keys: 16 dimensions at a time are
    widened into shared memory and every lane keeps 8 x 4 sums in registers. 36 -> 9.3 ms a chunk of 2,048, in FP32, twice as fast as the
    FP16 kernel was, so the FP16 read uses it too.
  - *The indexer the same way* (`M5N_IDX2=3`, `k_idx_score_T5`): 8 queries x 4 heads by 256 keys a tile, 1.6x faster at 230k.
  - *GDP's rows without bank conflicts* (`k_gdp_core_T3`): a row's 128 values lie in shared memory so that a warp's 16-byte reads touch every
    bank once, 1.5x; its short convolution computes a chunk's tokens side by side (`k_gdp_conv_P`), 3.8x. Both the same bits.
  - *The last block* only computes the rows whose logits are wanted (`M5N_LM_TAIL`), the same bits.
  - *Chunks of 4,096*: an expert's picks fill its tiles of 32 to 82 % instead of 70 %, and a group's missing experts serve twice the tokens.

  Attention, indexer and chunk size sum the same f32 products in another order, so other last bits, as between any two chunk sizes. Over seven
  real texts (57,337 positions) the text's own next token is predicted exactly as well as before: +0.000003 ± 0.00003 nats, the same top token
  at 99.9 %. `M5N_ATTNT=2 M5N_IDX2=2 M5N_CHUNK=2048` gives the earlier bits. Cold, 33,577 tokens: 768 -> 980 tok/s, the FP16 read of that day 1,156 -> 1,440.
- **The read's buffers belong to the experts while the model writes** (`M5N_PF_POOL`, 22 Dec, afternoon). A chunk of 4,096 tokens needs 1.4 GiB of
  buffers a card, which used to lie there unused during writing. Now a read borrows the last expert slots for them, as many as its chunks need (a
  short next turn takes a few), and gives them back at its end. Writing has 510 more expert halves a card in VRAM than this morning, although
  the chunks doubled: code 94 -> 96 tok/s (1,024 tokens, both builds in turn on the same prompt), the same bits, reading as fast as before.
- **FP16 with short sums** (`M5N_HG`, `k_hgc`, 22 Dec, late evening). What the FP16 read loses, it loses in the sums: cuBLAS's Hgemm adds the products of thousands
  of columns in one FP16 chain, and every addition rounds at the size of the whole sum (0.8-1.4 % error on a chunk's big products). Our kernel restarts the chain every
  128 columns and adds the parts up at the end: **0.12 %**, 7-11x less, for 10 % more time than Hgemm (22.0 against 20.0 ms for 9,264 x 3,072 by 4,096 tokens; Sgemm: 35.4).
  A tile is 128 tokens by 128 rows, the Q8_0 weights are decoded in the tile (`bench/mb_hgc.cu`). Adding the parts up in FP32 instead
  (`M5N_HG=3`) is no closer to the FP32 read, and no single matrix stands out: with all of them in FP32 except the half sums the cards exchange, the top token still is the same at 99.5 %.
  - *The experts skip single zeros* (`M5N_DNR`, `k_moe_dnr`). `HFMA2` needs its two products paired. The pair used to be two neighbouring hidden units, and both had to be 0 for all
    four picks of a warp to be skipped (29 %). Paired by two output rows instead, every single unit counts (54 %): 3.6 -> 3.1 ms, and the sums are cut every 512 columns, so the error drops too.
  - *UP in tiles of 64 picks* (`M5N_UP64`): a decoded weight serves twice the picks, the same bits.
  - *The router's and the latents' products split between the cards* (`M5N_RSPLIT`), half the tokens each.
  - *In both reads, the same bits:* a group's first picks are computed once instead of twice (`M5N_RT_KEEP`), neighbouring expert halves cross PCIe in one copy (`M5N_RUN_COPY`), and
    the indexer's lists are taken for 112 queries at a time so that every SM has work (`M5N_NQ`).

  Cold, 33,577 tokens at 125 W: 1,440 -> **1,490 tok/s**, with half the deviation from FP32.
- **The FP16 product without register bank conflicts** (23 Dec, the same bits). A P100 reads an instruction's operands from four register banks, and two operands in one bank cost a cycle.
  In `k_hgc` a quarter of the `HFMA2` lost one, whatever the compiler did, because a lane's rows and tokens met in the same bank. `k_hg3` (`M5N_HG3`) stages both matrices the other way
  round, the weights a quarter turn on, so that a product's operands never share a bank, and its Q8_0 decoder is a single `HFMA2`. `engine-mg/tools/sassfix.py` then renames the registers of the
  running sums behind ptxas (the build runs it by itself: 5,103 -> 2,489 conflicts in the read's kernels). The columns are added in the order they always had.
  Cold, 33,577 tokens at 125 W: 1,495 -> **1,540 tok/s**. Shorter prompts gain nothing we can measure (4,198 tokens: 1,100).
- **The experts along lists** (`M5N_LISTS`, `m5n_pf4.cuh`, 28 Dec). `k_moe_dnr` takes four picks a warp and skips a hidden unit that is 0 in all four, so it still
  multiplied 46 % of the units where one pick has 14 % of them on. Now UP's kernels write every pick's units as a list (the value and its place in 4 bytes, the prefix sums inside a warp), and
  a warp of DOWN walks along one pick's list alone: three times fewer products. Up to 64 picks a tile share the decoded weights, and a lane's two entries at a time hide the
  latency of `HFMA2`. A nibble's weight comes without a table: its bits are an FP16 number, one `HMUL2` with the scale. A chunk's DOWN 10.7 -> **7.5 ms**, UP 12.2 -> 12.8
  (`bench/mb_lists.cu`). The sums still restart every 512 units, but a list's units come in their own order, so the last bits differ. Over seven real texts the loss against the FP32 read is what it was: 0.0000 ± 0.0002 nats ([the table](#reading-in-fp16-the-default-or-fp32-a-switch)).
- **The cards wait less for each other** (28 Dec, the same bits). A trace of a 33k read showed 1.2 and 1.7 s of 21 without a kernel on the two cards:
  - `M5N_PICKS_AHEAD`: a chunk step's router and latents run two steps early, where a card used to wait for the other one's sums;
  - `M5N_HTILE`: the products before an exchange go in slices of 896 tokens, whole rounds of the 56 SMs, so the first copy starts after a fifth of the product instead of half;
  - `M5N_OWN_FIRST`: attention begins with the tokens whose lists this card made while the other half's lists cross;
  - `M5N_PF_PARTS`: the next block's experts (up to 800 MB) are copied in parts. In one piece they held up the few halves the current step still lacked, 12-27 ms at a time;
  - `M5N_ROWSV`: rows to FP16 eight values a thread, the shared expert's relu² on the way.
- **Fewer register reads** (`engine-mg/tools/sassperm.py`, 28 Dec, the same bits). Behind `sassfix.py` the build now runs a second tool over the read's FP16 products. `k_moe_up64` fills its 128 registers, so
  no free one was left to rename a sum to; a one-to-one renumbering of the whole kernel needs none (400 -> 128 bank conflicts). And ptxas leaves out the operand cache's
  `.reuse` flag at about every seventh product, where it hints a change of warp: the tool sets it where the next product takes the same register in the same slot (211 more in `k_hg3`,
  whose products got 1-2 % faster: at a power limit, a register read saved is clock won). Every instruction is disassembled again and compared, and `sassfix_hazards.py` finds no fault in the 16 changed kernels.

  Together with the GDP steps 8 tokens at a time (`M5N_GDPB`, now on in the FP16 read), cold, 33,577 tokens at 125 W: 1,540 -> **1,700 tok/s**.
- **An expert's zeros when writing** (22 Dec, evening). relu² leaves only ~14 % of an expert's hidden units above 0, and a unit that is 0 adds nothing to its
  DOWN product. By rows, as the GGUF has them, a P100 still had to read every weight. Now the DOWN halves lie by columns in RAM and in VRAM (`M5N_DNCOL`,
  `k_exp_dnc`; the same bytes, turned at load): a warp's ballot finds the units above 0 and only their columns are read and multiplied, each
  lane's sums in the order they always had. 33.6 -> 17.1 µs for a token's 10 experts, **the same bits** (`bench/mb_dnc.cu`; still 28.5 against 34.3 µs with 30 % of the units above 0).
- **A missing expert's DOWN straight from RAM** (`M5N_DN_DIRECT`, 22 Dec, evening). About 10 of a token's 280 experts are not in VRAM. The layer used to wait
  until both of an expert's products had crossed PCIe (1.7 MB). Now only UP is waited for; DOWN reads its few nonzero columns directly from the page-locked
  RAM, and the whole of it goes to its slot afterwards, while the next layers run. The same bits. Both changes together: code
  94.9 -> 98.3 (columns) -> 100.9 tok/s (direct), 1,024 tokens at 125 W, ten runs in turn on the same prompt, the tokens the same every time.
- **Writing, 23 Dec** (the same bits). Two waits less in a token: a MoE block's latent down projection runs beside its router on a stream of its own instead of behind it
  (`M5N_LDPAR`), and GDP's step loads its state four floats an instruction straight into registers (`M5N_GDP4`, `k_gdp_core4`; one float at a time before, 32 cache lines a warp each).
  Code, 1,024 tokens at 125 W, the two builds in turn: 96 -> **104 tok/s** (that day; the evening before the old one wrote 101), the tokens the same every time.
- **After a read, the experts that are used most stay in VRAM** (`M5N_RKEEP`, 23 Dec, the same bits). A chunk of a few thousand tokens uses nearly every expert of a block, so
  under the LRU a read left all the halves of the last ~11 MoE blocks in the slots and none of the first 17's: the first tokens written, and the next turn's read, copied them all over PCIe again.
  Now a block's halves are ranked by how often the block's last chunk picked them, and every block keeps its most used ones. After 33,577 tokens the first 64 tokens hit
  89.5 % instead of 82.8 % and are written at 70 instead of 55 tok/s (77 with the day's other changes); a next turn of 1,046 tokens is read at 836 instead of 647.
- **The context takes memory as the conversation grows** (`M5N_KVGROW`, 23 Dec, night, the same bits). A position's K/V rows and indexer keys take 10 KB on each card, and
  the whole `-c` used to be set aside at load: a short chat in a 512k server ran with 31 % of the experts in VRAM. Now the rows' addresses lie inside the expert slots.
  A slot holds experts until the conversation reaches the rows under it. Then the coldest experts are dropped, and a slot with warmer ones hands them to a slot that lost
  cold ones (a copy within the card: 1,089 halves in 25 ms before a 224k document). A shorter conversation gives the slots back. The addresses never change, so the kernels and the captured graphs are the ones from before.
  14 short tasks at `-c 768k` against the build before at `-c 256k`, 512 tokens each (two runs of the old build, four of the new, 125 W): 96 -> **105 tok/s** on average, the tokens the same (also with the rows growing 256 positions at a time).
- **Writing deep in a long conversation** (23 Dec, night, the same bits). A written token's attention uses 2,048 rows of the conversation, picked by the indexer. Three things made it slower as the conversation
  grew, and each is now a part of its own:
  - *The K/V rows took the experts' place* (`M5N_KVRAM`): 8 of a position's 10 KB on each card, 5.6 GB at 734k. Past 128k they now live in page-locked RAM, one copy for both cards, and each card keeps the
    last 32,768 rows an attention block used in a ring cache: 300 tokens written after 224k name only 22,000-52,000 different positions a block. A kernel turns the indexer's list into ring slots and lists the
    rows that are missing, another copies those over PCIe. Only the indexer's keys (2 KB a position) stay on the cards for the whole conversation. At 734k 46 % of the experts are in VRAM instead of 22 %. A
    prompt is read with one block's rows at a time in borrowed memory, which costs a long read about 1 %. It takes 8 KB of RAM a position (6.4 GB at `-c 768k`, 8.6 GB at `1m`); with too little free RAM the
    rows stay on the cards and the server says so.
  - *The indexer scores every position* (`M5N_IDXS`): past 128k each card scores half of them and picks its 2,048 best, the two lists cross over P2P, and one block takes the best of both, ties to the earlier
    position: the list both cards used to make alone.
  - *Small kernels on a card made for big ones* (`M5N_ATT3`, from 2,048 positions on, so most conversations gain): the 2,048 best of up to 16,384 scores in one block of 1,024 threads by radix digits instead of bit by
    bit (4k scores: 85 -> 11 µs; past 16k a sample of the scores finds the threshold, 800k scores: 94 -> 59 µs), the attention's weights by several blocks (32 -> 9 µs), its V sum with the next rows on their way
    while the last ones are added up (45 -> 34 µs), and a token's new rows stored by one kernel instead of three (9.7 -> 3.5 µs).
  Three replies in a row, the build before and this one: 82 -> **91 tok/s** after 224k tokens, 70 -> **85** after 466k, 52 -> **79** after 734k; every text the same to the last character.
  `bench/mb_kv.cu` and `bench/mb_at.cu` check the bits and time the kernels on one card.
- **Other conversations wait in RAM** (`M5N_PARK_MIB`, 24 Dec, the same bits; `src/m5n_park.cuh`). The engine holds one conversation. A request of another one (a second chat, an agent's
  helper, a title for the chat) used to push it out, and its next turn read everything again. Now, when a prompt leaves the conversation before the end of its last prompt, its K/V rows and
  indexer keys (10 KB a position) and up to five snapshots of the recurrent states (32 MB each) go to RAM first, and a prompt that goes on from a waiting conversation gets it back before
  it is read. A normal next turn moves nothing; a conversation parked before adds only its new rows; branches of one share the pieces of 4,096 positions before the fork.
  - The budget is 8 GB (about 750k tokens in all), and parking leaves 6 GB of the machine's RAM free. When it is full, first an older form of the same conversation goes, then the one not used for the longest time;
    that one is read again on its next turn, as before.
  - Three conversations of 10-27k tokens in turns, a branch and a short question in between, against the same ones one after the other: all 11 replies the same to the last character, with the K/V rows on the
    cards and in RAM. A 224k one goes to RAM in 0.9 s the first time and comes back in 0.6 s.
  - The RAM is plain memory; the copies pass through two page-locked buffers of 40 MB. Page-locking the pool itself took ~80 ms for every 40 MB beside the 48 GB of page-locked experts (4.7 s for the 224k conversation).
- **Short next turns** (`M5N_SHORT`, 27 Dec, the same bits; `src/m5n_short.cuh`). Between two steps of an agent only a few dozen tokens are new, and the reader was built for thousands: 17 tokens took 164 ms, as long
  as writing 17. For chunks of up to 1,024 tokens:
  - *Dense products in small tiles* (`k_hgs`, `bench/mb_short.cu`). `k_hg3` takes 128 tokens x 128 rows a block and runs as long with 17 tokens as with 128. A block of `k_hgs` takes 32 tokens x 64 rows, and each of its 8 warps
    another part of the columns. The FP16 sums started anew every 128 columns anyway, so the parts can run side by side, and they are added in the old order. Each shape takes the faster of the two kernels.
  - *Experts with one to eight picks* (`k_up_few`, `k_dn_few`, `bench/mb_few.cu`). A short turn uses a few hundred halves of a block, most of them for one or two picks, and in the first blocks 100-150 of them are not in VRAM.
    A missing half now brings only its UP. Its DOWN runs from RAM, only the columns with a hidden unit above 0 (14 % of them for one pick), and follows into the slot when the bus is free.
  - *One ranking for all expert slots* (`M5N_RANK`, `src/m5n_rank.h`). The first MoE blocks spread their picks over most of their 512 experts and the later ones lean on a few, yet every block kept an equal share of the slots.
    Now a half stays by how often a token uses it (half-life 1,024 tokens), whatever its block. Short turns are read 4 % faster with it than without, and the first 20 tokens written behind them come at 105 instead of 99 tok/s.
  - *Under 16 tokens* a turn is read in windows of 4, like drafts (`M5N_RWIN`): 9 tokens in 42 instead of 74 ms.

  In a conversation of 134,000 tokens, its K/V rows in RAM, 17 / 54 / 94 / 295 new tokens take 83 / 154 / 225 / 440 ms.
- **Snapshots where prompts fork** (`M5N_SNAP2`, `M5N_SNAP_RING`, 27 Dec). GDP's recurrent states can only go back to a snapshot, and those stood at multiples of 4,096 tokens and at the prompts' ends: a prompt that left the
  conversation in between read up to 4,095 known tokens again. A chunk now stops after any token for one: where earlier prompts forked, behind the first `[INST]`, one token before a prompt's end, and every 16 tokens along the reply.
  The 12 that save the most stay. With the lengths and common starts of 9,103 real requests, replayed without cards, 83 % fewer known tokens are read again. A prompt that goes on from another place is cut into other chunks, and
  its last bits differ as they do with any other cut; the same cut gives the same bits.
- **Only new text is tokenized** (`M5N_TOK_CACHE_MIB`, 27 Dec). `m5n_tok` cuts a prompt at the special tokens and at line breaks that the splitter never reaches across, and keeps the ids of every piece. At its start it checks that this
  holds for the loaded vocabulary, and tokenizes whole texts if it does not. A 6,000-token prompt of a running conversation: 31-43 -> 4-10 ms.
- **Verify windows.** Up to 4 tokens through the trunk at once with the one-token path's bits (tested: the same tokens and
  logits). Since 22 Dec a window of 2, 3 or 4 tokens costs 1.5, 1.95 and 2.2 single tokens' time (4 tokens: 3 before): the dense
  products above, the experts with one or two of the window's tokens a tile and x in registers (`k_exp_up_W`, `k_exp_down_W`), the
  window captured as CUDA graphs, and its experts on the second stream, the resident ones while the missing ones are still being
  copied. Since 23 Dec (the same bits) a window's picks that are in VRAM run
  inside its graph behind the router, as one token's do (`M5N_WMIR`, `k_router3_T`, `k_exp_up_M`, `k_exp_dnc_M`), its missing experts read their DOWN straight from RAM (`M5N_WDIR`), and
  the GDP step and the router's product are the new ones: windows of 2 / 3 / 4 tokens 15.1 / 18.4 / 21.2 -> **12.7 / 15.9 / 18.7 ms** (a single token: 9.6). With every draft accepted,
  code writes **214 tok/s** in windows of 4 and 157 in windows of 2.
- **Drafts from the conversation** (`M5N_LOOKUP`, 3 in `run_server.sh`). When the last tokens already occurred in the conversation, what followed them
  there is offered as a draft and checked in a window: the reply is the same as without. The engine measures while it writes what a
  window of 1 to 4 tokens costs and how often drafts stand after a match of a given length, and offers only as many as give the
  most tokens a second, often none. Through the server at 125 W (22 Dec): a Python file rewritten with docstrings (the whole reply,
  reasoning and file, 3,404 tokens) 86 -> 107 tok/s, a question about quoting a document 85 -> 90, a story 95.5 -> 99, new code 91 -> 91.5, the
  same text with and without drafts to the last character in all four (afternoon build, prompts read in FP16; the evening's build writes the same replies at 108, 95, 100 and 93; 23 Dec's, whose windows cost less, writes the file at 115, still the same text).
  With the prompt read in FP32 the model words these replies differently and reasons longer: 98, 101, 98 and 96, each the same text as the build before, which wrote them at 96, 95, 93 and 90. Sampled replies (temperature 0.7) copy less exactly and gain less: 81 -> 83 and 74 -> 82, the same
  tokens for the same seed.
- **The model's MTP head** (`M5N_MTP=1`, on in `run_server.sh` since 27 Dec) drafts in the same windows, also exactly. Until then a draft
  had to be offered blind and the head cost more than it brought (from +7 % to -30 %). Three things changed that. The head says how sure it is of each draft
  (`M5N_MTP_SURE`: the probability of its pick, corrected by how its last drafts fared, with constants fitted by `tools/fit_sure.py`), and
  a draft goes into the window only when the tokens it promises are worth the milliseconds measured for the longer window; the head rests while its drafts keep falling.
  Its short memory starts with the prompt's last 64 tokens instead of empty (`M5N_MTP_TAIL`, a tenth of a millisecond for four of them): on five texts 1 to 5 % more. And
  the read's buffers lie in the expert slots with the head too, which gives ~1,000 slots back. Through the server at 125 W, the same build
  without and with the head: new code 110-112 -> 124-128 tok/s, prose 102-111 -> 106-116, a file edited 156 -> 158, a text in another language 112 -> 113; every reply the same to the last character.
  Sampled at temperature 0.7, with and without reasoning, 16 replies: +8 % on average (arithmetic 11-27 %, code 3-13 %, prose 0-5 %, another language -2 to +2 %), the same text for the same seed in all 16.
- **The head drafts from the common tokens** (`M5N_MTP_TOKENS`, 28 Dec). Three quarters of a draft's cost was the output matrix, 262,144 rows for one pick. A draft
  does not have to come from all of them, for every one is verified. `serve/mtp_tokens.bin` names 65,536 tokens, counted by `tools/mtp_tokens.py` in encyclopedia articles,
  questions and answers about programming, and Python and C++ sources; they cover 97 to 100 % of the tokens of replies that were not counted, and the head reads only their
  rows (100 MB more a card). And of the rows folded into the head's memory only the last goes through its attention and experts. Two drafts: 2.5 -> 1.24 ms, and as many of them stand. Through the
  server at 125 W, the whole vocabulary -> the common tokens: new code 124-128 -> 134-135 tok/s, prose 102-116 -> 106-122, another language 113 -> 118-119, a file edited 159 -> 163; sampled with and without
  reasoning +6.4 % on average over 16 replies (3.6 to 9.8 %). Every reply the same to the last character. If you write mostly in a language that is not in the list, count your own texts.
- **Four waits between the windows are gone** (28 Dec, found in a trace of a reply through the server). A draft had the table of expert slots built again before every window; it is
  kept up to date now. A draft waited for the experts it did not find in VRAM; now it does without them (`M5N_MTP_HIT`) and up to three are fetched behind its back for later drafts. The candidates of a
  sampled token were sorted row by row with a wait each; now all the window's rows are sorted behind its last kernel (`M5N_TOPW`). And after a draft that fell the states went back in 64 copies a card, one card after the
  other; now it is one kernel that nobody waits for (`M5N_KEEP1`). Together +4.5 % (2.0 to 7.2 % over the same 16 sampled replies), the same replies. `M5N_TAB_CHECK=2` compares every slot with the RAM before every prompt and
  the slot table before every window, `M5N_ROWS_LOG` writes a hash of every kept row of logits: that is how the four were checked.
- **The night of 28 Dec in one table** (server, 125 W, tok/s; without the head -> with everything above; every reply the same to the last character):

  | | greedy, two rounds | sampled at 0.7, two seeds |
  |---|---|---|
  | new code | 110 / 112 -> **138 / 140** | 109 / 109 -> 129 / 138 |
  | prose | 102 / 111 -> **111 / 127** | 97 / 108 -> 122 / 127 |
  | another language | 112 / 112 -> **122 / 124** | 109 / 110 -> 118 / 119 |
  | a file edited | 157 / 155 -> **164 / 163** | |
  | arithmetic, step by step | | 111 / 115 -> **159 / 162** |

  All 16 sampled replies, half of them with reasoning: +20 % on average. After a document of 108,000 tokens: a summary 84 -> 98, code 89 -> 99, a quote 128 -> 131.
- **Sampled picks from the cards** (21 Dec). A sampled token's draw needs only the 64 highest logits (top-k / top-p / min-p over
  them, as Strata's sampler), but every token copied the whole 262,144-logit row to the host and searched it there. Now each card
  sorts its half's highest logits (`k_top_keys`: 64-bit keys, value bits made ordered and the lower id first, a bitonic sort
  of 2,048 a block, level after level) and the host merges the two lists. The ids a request moves (logit_bias, penalties) get
  their own raw values; with 64 + that many from the cards, every token outside the list ranks below at least 64 unmoved ones,
  so the draw is the same token as from the whole row (seeded replies checked word for word). Sampled writing (temperature
  0.7) 6–14 % faster, now as fast as greedy (`Q4E_PICK_TOP=0`: the whole row as before).
- **Serving.** `m5n --serve` speaks the line protocol of our `engine-q4e` (`src/q4e_serve.cpp`, from `engine-q4e`; since 21 Dec with the picker's card path above): one
  conversation, prefix reuse through snapshots of the recurrent states. `serve/m5n_server.py` is an OpenAI-compatible server in
  front of it: the GGUF's own Jinja chat template, llama.cpp's tokenizer as a resident process (`serve/m5n_tok.cpp`),
  `[THINK]` as `reasoning_content`, `[TOOL_CALLS]name[ARGS]{...}` as tool calls, and llama-server's `/health`, `/props`,
  `/slots`, `/tokenize`, `/apply-template`.
- **Pictures** (`--mmproj`; on the cards since 24 Dec, `src/m5n_vit.cuh`). `data:` URL pictures in the messages go to `serve/m5n_vis`, which scales and normalizes them as llama.cpp's mtmd does. The engine
  runs the model's Pixtral-style encoder over them (30 blocks of width 2,048): a picture becomes its encoder rows (each row of the grid, then an `[IMG_BREAK]` row) and `[IMG_END]`. The server puts a
  run of `[IMG]` tokens in its place and sends the rows with q4e's GENI request; the engine reads a picture cell's row as that position's input vector. Each picture is encoded once (cached by its
  hash, and `img_keys` let a later turn's prefix match it).
  - The encoder's weights (1.83 GB) stay in page-locked RAM from the first picture on, not in VRAM. A block at a time crosses PCIe while the block before it computes; the work lies in expert slots borrowed for
    the picture (~0.5 GB a card). Each card takes half of the grid's rows and gives the other its K and V rows in every block.
  - 431 rows (644×504) take 0.7 s, 1,034 rows 1.9 s. The first picture also loads the weights (8 s here). On the CPU (14 threads) it was 26 and 88-101 s.
  - The arithmetic is FP32. mtmd's CPU path rounds the activations to 8 bits for the Q8_0 weights, which moves a row by 2 % (median) from mtmd with the same weights in F32; the cards' rows are 0.08 % off, as far as
    mtmd's own two attention paths are from each other. Asked for 23 values in two infographics and a newspaper page, the model got 23 right with the cards' rows and 23 with the CPU's.
  - `--vis-on cpu` (or `M5N_VIS_ON=cpu`) encodes on the CPU as before. The server also does that by itself when the cards cannot (no VRAM or RAM to spare, a grid of a single row).
  - `--vis-max-tokens` (1,024) scales big pictures down.

## Reading in FP16 (the default) or FP32 (a switch)

A P100 computes FP16 at twice its FP32 rate. Since 22 Dec (late evening) prompts are read that way by default: the dense products and the routed experts of a chunk in FP16
with short sums ([how](#how-it-works)), everything where a rounding could flip a decision in FP32 (the router, the attention, the indexer, GDP's recurrence). Writing is the
same either way. The FP32 read is one variable away, 1.5x slower, and gives the bits it always gave:

```bash
M5N_PF_HALF=0 PY=python3 bash engine-m5n/serve/run_server.sh --model ...     # read in FP32
```

An engine built for other cards (`ARCH=sm_61`) reads in FP32 by default: `run_server.sh` sets `M5N_PF_HALF=auto`, which is FP16 on an sm_60
build only. The engine's log says which one it took (`chunks of 4096 tokens, read in FP32`). An `m5n` built before 23 Dec does not know `auto` and
reads in FP32: rebuild it after a pull.

**What FP16 costs: nothing we can measure.** Seven real texts of 8,192 tokens, each read both ways. At every position we compared how well the read predicts the text's own
next token (its negative log likelihood, NLL; lower is better; `M5N_NLL=1` and `tools/nll.py` repeat it on your texts):

| Text | Positions | Change against FP32 | Same top token | the earlier FP16 read |
|---|---:|---:|---:|---:|
| English (3 texts) | 24,573 | +0.0001 ± 0.0002 | 99.2 % | +0.0004 ± 0.0004, 98.2 % |
| Another language (3 texts) | 24,573 | -0.0001 ± 0.0003 | 99.1 % | +0.0007 ± 0.0004, 98.4 % |
| C++ code (1 text) | 8,191 | +0.0001 ± 0.0005 | 99.3 % | +0.0011 ± 0.0009, 98.7 % |
| **All** | 57,337 | **0.0000 ± 0.0002** | 99.2 % | +0.0006 ± 0.0003, 98.3 % |

± is one standard error of the mean. That is the average; it is not the same to the bit. A single position moves by 0.015 nats, half of what it did with cuBLAS's long FP16
sums, and FP32 itself moves by 0.0004-0.004 when only the order of some of its sums changes.

**Hidden passwords.** 240 sentences of one pattern ("the password of the Perth office is \"falcon tulip\"") spread over a real document, then all 240 asked for in another order;
a password counts when the model puts every token of it first:

| Document | FP32 | FP16 |
|---|---:|---:|
| 103,779 tokens | 236 of 240 | 236 of 240 |
| 105,158 tokens | 236 of 240 | 236 of 240 |
| 231,417 tokens | 235 of 240 | 234 of 240 |
| 234,906 tokens | 232 of 240 | 233 of 240 |
| **All** | **939 of 960** | **939 of 960** |

Neither finds them all: asked for 240 passwords at once, this model confuses a few, and mostly the same ones both ways. The negative log probability of the right password moves by +0.005 ± 0.003, -0.003 ± 0.003, +0.005 ± 0.005 and -0.005 ± 0.007 nats.
Near ties do flip: one password only FP32 found, another only FP16.

**And one question at a time** (the FP16 read of 22 Dec), through the server with room to finish the reasoning: two documents of ~225,000 tokens with 40 and 80 hidden words. **All 120 found, as in FP32.**
That is the test the earlier FP16 read failed: it read "falcon" as "fallon"; this one reads it right. The 80 asked again in other words: 80 of 80 both ways. The room matters: with replies cut at 500 tokens,
3 of the 80 ended while the model was still listing every password it had seen (none in FP32); the same three are right with 2,500.

**When to read in FP32:** when a reply has to be the same to the bit as an earlier one, or when you compare with llama.cpp. Single words of a long greedy reply can differ
between the two, because somewhere two tokens are nearly tied.

The first FP16 read of 21-22 Dec (cuBLAS Hgemm, `M5N_HG=0 M5N_DNR=0`) deviated twice as much and was an opt-in switch. With it a judge compared 33 pairs of whole answers without
knowing which was which: 23 equal, FP32 better in 7, FP16 in 3, within chance (sign test p = 0.34). We have not repeated that comparison with the present read. Its other
numbers are in [docs/HISTORY.md](../docs/HISTORY.md#older-news).

## Requirements

- Two Tesla P100 16 GB (or two Quadro P5000 16 GB with `--p5000`, see below), CUDA 12 (nvcc + cuBLAS), g++-13 (or `CXX=...`), about **52 GB of free RAM** for the pinned experts
  (2 × 24.8 GB with the MTP head's) besides the model file's page cache. Our machine has 99 GiB. Conversations that wait take up to 8 GB more, as long as 6 GB stay free
  (`M5N_PARK_MIB=0`: none), pictures 1.8 GB from the first one on.
- The model: ggml-org's `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` from `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` on
  Hugging Face, under the Mistral 5 Ecosystem Open-Weight License. For pictures also
  `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (1.83 GB, the same repository). Which upload:
  - **The current upload** (revision `f3fb9c7`, since 19 Dec, 53.4 GB) keeps the dense weights in **Q8_0** and has the MTP head
    in its own `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (3.5 GB). The experts are the same bytes as before. **We
    recommend it since 21 Dec evening:** `m5n` reads its Q8_0 weights as stored, which halves the dense bytes a token (writing
    code 90 tok/s instead of 70–72, see [How it works](#how-it-works)). Its logits are within KL 0.00001 (median) of the same
    file with the weights rounded to BF16, and the written tokens the same. Put the `mtp-` file beside the model to have the MTP
    head (the server runs without it anyway).

    ```bash
    hf download ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
        mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --local-dir /data
    ```

  - **Revision `5b23cec`** (18 Dec, 59.9 GB: BF16 dense weights, the MTP head inside) still works, with the BF16 kernels as
    before (70–72 tok/s writing); the numbers before 21 Dec evening were measured on it (add
    `--revision 5b23cecc099385045e5a93341377e3996b42a536` to the line above, without the `mtp-` file).
- For the server and the checks: a llama.cpp that knows NemoChonk (`b8cf501a3` or newer) built as a library, and Python 3 with
  llama.cpp's `gguf-py`, `jinja2` and `numpy`.

## Quadro P5000 16 GB (sm_61)

```bash
bash engine-m5n/build.sh --p5000               # -> engine-m5n/build-p5000/m5n (-arch=sm_61 -DM5N_ARCH=61 -DM5N_P5000=1)
```

The same sources build for two **Quadro P5000 16 GB** (Pascal GP104, sm_61) into `build-p5000/m5n` (cuBLAS linked). The
build defines `M5N_P5000=1` (`M5N_P5000` defaults to 0 in `m5n_kern.cuh`, so the sm_60 build and its defaults are
unchanged). The existing m5n kernels already compute in f32 throughout: BF16, Q8_0 and MXFP4 weights are widened/decoded
to f32, attention, GDP and the indexer keep their f16 K/V storage and convert to f32, and the dense prompt GEMMs use
`cublasSgemm` (f32); there is no f16-arithmetic kernel or HFMA2 path to replace. All existing switches above apply
unchanged, except the P5000-tuned decode defaults below; the opt-in P5000 DP4A path is below too. The build is sm_61
only and does not mix with the P100 build.

**P5000 decode defaults (29 Dec 2026).** Under `#if M5N_P5000`, `M5N_MVS=7` (the per-shape dispatch in
`src/m5n_p5000.cuh`) and `M5N_RPW_UP=4` (the experts' UP kernel `k_exp_up2<2,4>`):

- Dense Q8_0 mat-vecs (`M5N_MVS=7`): a token's matrices stay on `k_mvTs<1,2>` (the output head included: 1.615 ms
  against 1.65–1.76 ms on `k_mvTg`); windows of 2–4 tokens use `k_mvTg` on grids of 20 or 40 blocks that fill the
  P5000's 20 SMs instead of the P100's 56-SM grid, and the 131,072-row head stays on `k_mvTs` (`k_mvTs<4,4>` for T=4:
  1.670 against 1.723 ms). `bench/mb_mvg5.cu` (sm_61) checks the same bits and measures every shape T=1..4.
- The experts' UP runs 4 rows a warp (`M5N_RPW_UP=4`) instead of 8; the same bits.
- Measured on two P5000 16 GB at 180 W (current MXFP4 upload with Q8_0 dense weights, 8k context, 128 tokens from
  `one.bin`): one token at a time, warm 100 % expert hits, **72.0–73.5 tok/s** against **68.5–68.7** with the old
  defaults (+5.3 %); first cold run 62.2 against 60.0 (+3.7 %). MTP head windows (`M5N_MTP_K=1/2/3`,
  `M5N_MTP_TOKENS=serve/mtp_tokens.bin`, 96–128 tokens): T=2 **77.3** against 75.1 tok/s, T=3 **69.0** against 65.1,
  T=4 **62.3** against 57.8 (+7.9 %). 4,198-token chunked prompt (chunks of 2,048) then 64 tokens: **64.2** against
  61.9 tok/s; 33,584 tokens read at 694–708 tok/s (the chunk prompt path is unchanged).
- Correctness: logits and written tokens are `cmp`-identical between old and new defaults for T=1, MTP T=2/3/4 and the
  4,198/33,584-token chunked prompts. `M5N_GRAPHS=0` costs ~2.4 % (71.45 against 73.2 tok/s), `M5N_MIRROR=0` is within
  noise (73.3 against 72.0–73.2). The sm_60 build is byte-identical to the commit before these changes
  (`cuobjdump -sass` diff 0 lines).
- The test program's `M5N_MTP_K=1/2/3` turns on fixed MTP drafts for windows of 2/3/4 (`mtpk` is 0 by default); the
  server enables the adaptive head with `M5N_MTP=1` (set in `serve/run_server.sh`) and `M5N_MTP_TOKENS`.

**Opt-in DP4A prompt products (`M5N_PF_DP4A=1`, default off, lossy).** Under `#if M5N_P5000`, the chunk's dense Q8_0
GEMMs run `k_m5n_q8_quant` + `k_m5n_q8_dp4a` and the MXFP4 experts run `k_m5n_moe_dp4a` (UP and DOWN, column or row
layout). The dense path quantizes the activations once per call into `P.w32` (`q8 [Cpad][cols]` + f32 scales, padded rows
zeroed, capacity checked with fallback to f32), supports arbitrary `ldx`/`ldy`, `beta` and slices, and reuses the
pre-quantized rows for `gemm_xchg`/`send_gemm`; the expert path decodes the weight nibbles to shared int8 and quantizes
each pick's 32 activations, folding the int32 `__dp4a` dot with `wss[row] * xss[pick]` in f32. It runs only when
`M5N_PF_HALF=0` and `M5N_PF_GEMM=2`; `router16`/`iqb` (`fp32=true`) stay exact f32 and `gemm_f32` is unchanged. Standalone
checks: dense rms_rel ~3.75e-3 (odd 100 x 96 case 1.05e-2), MoE UP/DOWN (DNCOL and rows, odd picks) ~3.7e-3-4.3e-3;
ptxas: 64 x 128 tile 123 regs/0 spills, 64 x 256 tile 128 regs/16 B spill, MoE 103-109 regs/0 spills. Real engine
(`M5N_PF_HALF=0 M5N_PF_DP4A=1` against the f32 baseline): long prompts 4,212 / 4,313 / 8,611 tokens **+3.2 % / +7.7 % /
+5.6 %** (680.2→702.0, 656.1→706.8, 696.1→735.0 tok/s); short prompts mixed/noisy (e.g. 62.4→59.8, 157.7→119.3,
250.4→240.3 tok/s); decode `pred_tok_s` unchanged within noise; `a_en`/`b_prose`/`d_long` text identical, while
`c_code`/`d_long_x2`/`d_long_x4` reasoning text differs (the expected loss of an opt-in DP4A path; exact f32 stays the
default). These speedups were measured on the 22 Dec build; a 29 Dec smoke run of the same switches on the current build
(`M5N_CHUNK=2048`, 4,198 tokens) gave 585.7 tok/s against 625.8 for the f32 default, so the path remains opt-in and off.

**Full-model check (29 Dec 2026, two Quadro P5000 16 GB, 180 W a card, current MXFP4 upload).**

- Reading `c_code` (152 tokens, one at a time): 2.23 s = 68.1 tok/s; writing 64 tokens: 71.33 tok/s warm (65.81 cold
  on the first run). `d_long` (4,198 tokens, chunks of 2,048, 64 tokens): prompt 6.2–6.3 s = 670–676 tok/s, writing
  64.2 tok/s warm (53.1 cold). 33,584 tokens in chunks of 2,048: 47.4–48.4 s = 694–708 tok/s.
- MTP head drafts (`M5N_MTP_K=1/2/3`, `M5N_MTP_TOKENS=serve/mtp_tokens.bin`): T=2 77.3 tok/s (1.37 tokens a round),
  T=3 69.0 (1.46), T=4 62.3 (1.56); windows 16.6 / 19.2 / 21.9 ms a round.
- All logits and written tokens are `cmp`-identical to the old defaults (`M5N_MVS=6 M5N_RPW_UP=8`) in every mode above.
- Load 33 s; 55.1 % / 52.7 % of the expert halves in VRAM slots at an 8k context (cards 0 / 1).

Earlier 22 Dec check against llama.cpp on the CPU (f32 build before the P5000 decode defaults; Q8_0 upload revision
`f3fb9c7`):

| Prompt | Tokens | KL mean | Same top-1 | Top-5 overlap |
|---|---:|---:|---:|---:|
| `a_en` | 20 | 0.00095 | 18/20 | 4.90 |
| `b_prose` | 36 | 0.00077 | 35/36 | 4.94 |
| `c_code` | 152 | 0.00027 | 151/152 | 4.89 |
| `d_long` (one at a time) | 4,198 (last 64) | 0.00268 | 62/64 | 4.80 |
| `d_long` (chunks of 2,048) | 4,198 (last 64) | 0.00256 | 61/64 | 4.80 |

- Layer streams (`a_en`): cosine ≥ 0.988 on every block, final block 0.996-0.999.
- Reading `d_long` (4,198 tokens, chunks of 2,048, layer-major groups of 4, cold from empty slots): **588.4 tok/s**
  (7.13 s); chunk by chunk (`M5N_LM=1`): 481.7 tok/s (8.71 s); one token at a time: 57.2 tok/s (73.35 s). `M5N_LM=1`
  and the default groups give bit-identical logits (`cmp`) on the last 64 positions.
- Writing: 57.15 tok/s on code (128 tokens after the 152-token prompt); 52.35 tok/s after the 4,198-token prompt.

## Build

```bash
bash engine-m5n/build.sh                       # -> engine-m5n/m5n (~1 minute; waits while free RAM is low)
bash engine-m5n/build.sh --p5000               # -> engine-m5n/build-p5000/m5n (sm_61, M5N_P5000=1)
ARCH=sm_61 bash engine-m5n/build.sh            # Titan Xp and other GP102 / GP104 cards ("Other cards" below)
L=/path/to/llama.cpp
g++ -O2 -std=c++17 -pthread -I$L/include -I$L/ggml/include -o engine-m5n/serve/m5n_tok engine-m5n/serve/m5n_tok.cpp \
    -L$L/build/bin -lllama -Wl,-rpath,$L/build/bin
g++ -O2 -std=c++17 -I$L/include -I$L/ggml/include -I$L/tools/mtmd -o engine-m5n/serve/m5n_vis engine-m5n/serve/m5n_vis.cpp \
    -L$L/build/bin -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin   # pictures (a CPU build of llama.cpp is enough)
g++ -O2 -std=c++17 -I$L/include -I$L/ggml/include -o engine-m5n/ref/ref_dump engine-m5n/ref/ref_dump.cpp \
    -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin
```

### Other cards

We build and test on the P100 (sm_60) only. Three reports from other machines:

- **Two Titan Xp 12 GB** (sm_61; dexmac221, [#81](https://github.com/Megla123/Scream-P100/issues/81)): `ARCH=sm_61 bash engine-m5n/build.sh`,
  which also makes FP32 the default read. (A GP102 or GP104 runs FP16 at 1/64 of its FP32 rate: on these cards the default sm_60 build,
  reading in FP16, takes a 2,355-token prompt at 42 tok/s, the sm_61 one at 866.) `main` at `7c2e429` with `-c 65536` and `M5N_EMB_RAM=0`,
  180 W a card, PCIe 3.0 x16 with P2P and 64 GB of RAM (47 GB in use): **79.6 tok/s** writing (median of six 400-token replies, wall
  clock; 70.8 at `90f961a`), 70.7 after a 2,355-token prompt, **1,137 tok/s** reading a 14,197-token prompt (903 at `90f961a`). About
  33 % of the experts fit on each card. Against llama.cpp's logits on the same file (its CPU path, on a Xeon without AVX2): mean KL
  0.0003–0.0024, the same top-1 on 20/20, 36/36 (short prose), 152/152 (code) and 60/64 positions (the 4,198-token document; in the
  other four llama.cpp's logits of the two candidates are within 0.14). 24 of 24 on a small coding test at `90f961a`, not repeated since.
- **Two Tesla P40 24 GB** (sm_61; spamferkel, [#81](https://github.com/Megla123/Scream-P100/issues/81)): `main` at `0ee4cf9`, a Xeon E5-2697 v4, 188 GB of RAM (50 GiB in use), no P2P,
  the cards at 200 W: **70.6 tok/s** writing 512 tokens, 69 after a 14,493-token prompt, **1,178 tok/s** reading it (`-c 128k`; `-c 256k` the same). 72 to 83 % of the
  expert halves are in VRAM. The FP16 read is no use there (37 tok/s against 1,046), and the build chooses FP32 by itself.
- **Two P100 without P2P** (Dell R740; propane865, [#78](https://github.com/Megla123/Scream-P100/pull/78)): the engine finds that a test store between
  the cards does not arrive and exchanges through mapped host memory. A 4,198-token prompt read in chunks at 773 tok/s, and
  its 128 greedy tokens were the same as with the prompt read one token at a time (83 tok/s).

## Run

```bash
# an OpenAI-compatible server on :8080 (loads in ~2 minutes); -c up to 1m (see "Context sizes" below)
PY=python3 bash engine-m5n/serve/run_server.sh --model /data/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
    --alias mistral5-nano --host 127.0.0.1 --port 8080 -c 128k \
    --mmproj /data/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf      # (optional: pictures)
python3 engine-m5n/serve/test_picture.py 8080 picture.jpg               # a picture, then the next turn
python3 engine-m5n/serve/test_turns.py 8080 text.txt one.json one        # three conversations one after the other,
python3 engine-m5n/serve/test_turns.py 8080 text.txt mix.json turns one.json   # then in turns: the same replies?
# the test program: token ids (int32) in, greedy tokens out
engine-m5n/m5n --model NANO.gguf --tokens prompt.bin --gen 64 [--dump DIR] [--ctx 8192]
```

### Context sizes

`-c` takes a count of positions from 8,192 to 1,048,576, or `128k` (the default), `256k`, `512k`, `768k`, `1m`. It is a limit, not a price for the cards: the context takes its memory
(up to 128k 10 KB a position on each card, from the expert slots; past it 2 KB, and 8 KB of RAM) only as the conversation grows, so a short conversation is as fast at `-c 1m` as at `-c 128k`.
The RAM for the rows is set aside at load when `-c` is above 128k: 2.1 GB at `256k`, 4.3 at `512k`, 6.4 at `768k`, 8.6 at `1m`. What a long conversation costs depends on its own length.
Measured at 125 W with the current upload (Q8_0 dense weights):

| The conversation's length | Experts in VRAM | Measured |
|---|---|---|
| up to 4k | 53 % | ~138 tok/s new code through the server; one token at a time ~104 (test program) |
| 33k | 52 % | 33,577 tokens read at 1,700 tok/s (test program; 990 in FP32) |
| 224k | 50 % (44) | a 223,936-token document read in 157 s (1,422 tok/s; 250 s in FP32), then **107 tok/s** writing (82) |
| 466k | 48 % (34) | a 465,811-token document read in 6.3 min (1,238 tok/s; 459,080 tokens in 9.4 min in FP32), then **100 tok/s** (70) |
| 734k | 46 % (22) | a 733,780-token document read in 12 min (1,007 tok/s), then **79 tok/s** (52) |
| 1M | 43 % | a 1,037,421-token document read in 19.6 min (883 tok/s), then 75 tok/s |

224k and 466k with the build of 28 Dec, 734k and 1M with the one of 24 Dec (without the MTP head's drafts). In brackets the build of 23 Dec, evening, whose K/V rows stayed on the cards. Writing: three replies in a row about the document (two of its facts, both quoted, a summary; up to 700 tokens each), all their
tokens over all their time.

All these documents had two facts hidden at 5 % and 60 % of the text; the model found both every time. After the longest one, the next turn of the conversation was read in 0.3 s. On cards with less memory the server says at load which context still
fits. `M5N_KVRAM=0` keeps the K/V rows on the cards (up to 768k then), `M5N_KVGROW=0` also sets the whole context aside at load, as before 23 Dec.

## Checking a change

```bash
bash engine-m5n/tools/test_ref.sh NANO.gguf                 # llama.cpp's reference for tools/prompts/*.txt (CPU)
GEN=64 bash engine-m5n/tools/test_m5n.sh NANO.gguf c_code   # KL, top-1 and the text against the reference
GEN=64 bash engine-m5n/tools/sweep.sh NANO.gguf c_code "old;dec=1"   # one load, several kernel settings, cmp of their logits
```

A change meant to keep the bits shows "the same logits" in `sweep.sh`; one that changes the order of a sum is checked by KL
and top-1 on all four prompts (`d_long` with `LAST=64`).

Reading speed from a cold cache is compared in one process, every run from empty expert slots (separate processes vary by
±10 %: the CPU clock comes up only seconds after the cards start). Layer by layer the test program writes the logits of a
group's last chunk only, so give `LAST`:

```bash
M5N_SWEEP_COLD=1 GEN=4 LAST=4 M5N_CHUNK=2048 bash engine-m5n/tools/sweep.sh NANO.gguf d_long "x;lm=1;lm=4;lm=4,lp=0"
```

To test writing deep in a conversation without reading it every time, `M5N_STATE_SAVE=FILE` keeps the conversation after a prompt of 100,000 tokens or more (10 KB a token), and
`M5N_STATE_LOAD=FILE` starts the server with it; `M5N_LIVE=FILE` reads `NAME=VALUE` lines before every prompt, so two settings can be compared in one load.

## Switches

| Variable | Default | What it does |
|---|---|---|
| `M5N_CHUNK` | 0 (test program), 4096 (`run_server.sh`) | prompts in chunks of this many tokens; 0: one token at a time |
| `M5N_XS` | 2 | reading: the GEMM before each exchange in this many token slices of 1,024 or more, each copied while the next computes (1: one GEMM, then the copy); the same logits |
| `M5N_PF_HALF` | auto (`run_server.sh`: 1 on an sm_60 build, 0 on any other), 0 (test program) | [the prompt read](#reading-in-fp16-the-default-or-fp32-a-switch): 1: a chunk's dense products and experts in FP16 with short sums; 0: FP32. Parts of the FP16 read: `M5N_PF_MOEH` (2; 1: the first half2 expert kernel, 0: FP32), `M5N_PF_ATTNH`, `M5N_PF_IDXH` (1; 0: FP32; only without the tiled attention and indexer) |
| `M5N_PF_DP4A` | 0 (off) | engine-m5n P5000 build (`M5N_P5000`): the chunk's dense Q8_0 GEMMs (`k_m5n_q8_dp4a`) and MXFP4 experts (`k_m5n_moe_dp4a`, UP and DOWN, column or row layout) on int8 activations + native DP4A; only when `M5N_PF_HALF=0` and `M5N_PF_GEMM=2`; `router16`/`iqb` stay f32. **Lossy**: relative rms 3.7e-3-4.3e-3; real-engine long prompts +3.2 % / +7.7 % / +5.6 % (4,212 / 4,313 / 8,611 tokens), short prompts mixed/noisy, decode unchanged; some long-prompt reasoning text differs |
| `M5N_HG`, `M5N_DNR`, `M5N_UP64`, `M5N_RSPLIT` | 2, 1, 1, 1 | the FP16 read: the dense products (2: `k_hgc`, FP16 sums of 128 columns; 3: added up in FP32; 0: cuBLAS Hgemm, one chain); the experts' DOWN by row pairs (0: column pairs); their UP in tiles of 64 picks (0: 32, the same bits); the router's and latents' products split between the cards (2: the FP32 read too, other last bits: cuBLAS takes another kernel for 2,048 tokens or fewer, `bench/mb_pol.cu`; 0: neither) |
| `M5N_HG3`, `M5N_SASSFIX` | 1, 1 | the FP16 read's dense product with its operands in other register banks (0: `k_hgc`); `M5N_SASSFIX=0` is for `build.sh`: without the register renaming behind ptxas (also where there is no `python3`). The same bits; `bench/mb_pf3.cu` |
| `M5N_RKEEP`, `M5N_RKEEP_H` | 1, 512 | the experts a read leaves in VRAM: every block's most used ones (0: the last used, as before); a use this many tokens back counts half (128 to 2,048 made no difference). The same bits |
| `M5N_SHORT`, `M5N_SHORT_MIX`, `M5N_SHORT_GRP`, `M5N_SHORT_FILL` | 7, `600,12`, 8, 4 | short next turns, the FP16 read of up to 1,024 tokens, added up: 1 the dense products through `k_hgs` where it is the faster one; 2 the experts with few picks; 4 the read's buffers push out only the coldest experts (0: as before). The others: how long a block's mixer leaves the bus free (µs, and µs a token), halves a group, DOWNs that follow behind a block. The same bits |
| `M5N_RANK`, `M5N_RANK_SET` | 1, `1024,2.5` | one ranking of the expert halves over all MoE blocks (0: `M5N_RKEEP`'s equal shares); its half-life in tokens, and how much more a half counts whose block is still to come in this read. The same bits |
| `M5N_VRAM_FREE` | 900 | MiB a card that the expert slots leave free (200 or more) |
| `M5N_RWIN`, `M5N_CHUNK_MIN` | 1, 16 | a prompt's last tokens, when fewer than `CHUNK_MIN`, in windows of 4 (0: one at a time). The same bits |
| `M5N_KVGROW`, `M5N_KV_STEP` | 1, 4096 | the context's K/V rows take expert slots as the conversation grows, this many positions at a time (0: all at load, as before); the same bits. Off with `--slots` |
| `M5N_KVRAM`, `M5N_KVRAM_ON`, `M5N_KVRING`, `M5N_KVR_MAX` | 1, 131072, 32768, 256 | past `KVRAM_ON` positions the K/V rows live in RAM, with a ring cache of `KVRING` rows (16384 or more) a block on each card (0: on the cards, as before); next turns of up to `KVR_MAX` tokens are read through the ring, longer ones with a block's rows at a time. The same bits |
| `M5N_IDXS` | 131072 | writing: from this many positions on each card searches half of them (0: both all of them); the same bits |
| `M5N_ATT3` | 2 | writing past 2,048 positions: the kernels of `m5n_att.cuh` (1: without the sampled search past 16k; 0: the ones before). The same bits; `bench/mb_at.cu` |
| `M5N_GDPB` | auto: 1 with the FP16 read, 0 with the FP32 read (it keeps its bits) | the read's GDP steps 8 tokens at a time (`k_gdp_pre`, `k_gdp_core8`): as close to the recurrence in double precision as the default kernel, 2 % faster at 33k, other last bits; `bench/mb_gdp8.cu` |
| `M5N_LISTS` | 1 | the FP16 read: the experts' DOWN along each pick's list of hidden units above 0 (`k_moe_dns`), as exact, other last bits; 0: `k_moe_dnr`, the bits of the builds before 28 Dec |
| `M5N_PICKS_AHEAD`, `M5N_HTILE`, `M5N_OWN_FIRST`, `M5N_PF_PARTS`, `M5N_ROWSV` | 1, 1, 1, 3, 1 | the read's [shorter waits](#how-it-works) (28 Dec); the same bits (0, or 1 part: as before) |
| `M5N_RT_KEEP`, `M5N_RUN_COPY`, `M5N_NQ` | 1, 1, 112 | both reads, the same bits: a group's first picks computed once; neighbouring expert halves in one copy; the indexer's queries a step |
| `M5N_LM`, `M5N_LM_PF`, `M5N_LM_EVEN` | 6, 1, 1 | up to this many chunks a group read layer by layer (1: chunk by chunk, the same bits; 9 reads another 1 % faster, but a stopped read ends only at a group's end); the next block's experts copied while the group's other chunks run (0: off); the last two groups share the rest evenly (0: off) |
| `M5N_LM_PIPE` | 4 | groups of this many chunks or more read in four alternating stages a block, one chunk's exchange behind the next chunk's work (0: off); the same bits |
| `M5N_POOL` | 1 | card 1's work on one thread bound to its NUMA node once (0: a new thread a token, as before; writing 1–9 % slower, the same logits) |
| `M5N_GRAPHS`, `M5N_EMB_RAM` | 1, 1 | the one-token path as CUDA graphs a card between the host's expert decisions and the attentions (+1.9 %; 0: launched one by one); the token table (1.6 GB) copied out of the model file's mapping at load, so a new token's row is no page fault between two tokens (0.69 -> 0.13 ms of idle cards a token; writing 69.5 with jitter -> 70.7 steady) |
| `M5N_READ_POWER` | off (the engine and `run_server.sh` leave the power limits as you set them) | opt-in, e.g. `185:2048`: the cards' power limit while a long prompt is read (`sudo -n nvidia-smi -pl`) |
| `M5N_PF_GEMM` | 2 | the chunk's experts as a GEMM (2: 32 sums a thread; 1: the first version, the same bits); 0: the one-token path's bits |
| `M5N_OVL`, `M5N_MIRROR` | 1, 1 | a MoE block's router, latent down and routed experts on a second stream beside the mixer (they need only the block's input); the picks in VRAM launched inside the graph from the host's slot table (0: the host launches all). The same bits |
| `M5N_ATTN2`, `M5N_TOPK2`, `M5N_GDP2`, `M5N_ATTNT` | 1, 1, 2, 2 | the faster attention and indexer top-k when writing, the chunk's GDP steps (2: four chains, other last bits; 1: one chain, the bits of the first kernel) and attention (2 query heads a block); 0 (or 1 for `M5N_ATTNT`): the first kernels. All but `M5N_GDP2=2` keep the bits |
| `M5N_ATTNL`, `M5N_DIDX` | 2, 1 | writing past 2,048 positions: the attention over the indexer's list only (2: `k_attn_el` + `k_attn_vx`; 1: `k_attn_vl`, one kernel; 0: `k_attn_sc` + `k_attn_v` over every position), the indexer's scores with `k_idx_score_T3` (0: `k_idx_score`). The same bits; `bench/mb_dec.cu` checks and times them on one card |
| `M5N_PF_POOL` | 1 | a read's buffers lie in expert slots borrowed for the read; 0: beside them, always |
| `M5N_DNCOL`, `M5N_DN_DIRECT` | 1, 1 | the experts' DOWN by columns (0: by rows; the kernels kept from before, such as `M5N_WEXP=0`, need the rows and say so); writing: a missing expert's DOWN read from RAM where its hidden units are above 0 (0: after its copy). The same bits |
| `M5N_PF_ZERO`, `M5N_ATTNT` | 1, 5 | reading: the experts' DOWN without relu²'s zeros (the same bits); the attention as tiled products (`k_attn5_*`; 2: `k_attn_T4`, the bits before 22 Dec afternoon) |
| `M5N_GCONV`, `M5N_LM_TAIL` | 1, 1 | reading: GDP's convolution with a chunk's tokens side by side; the last block only for the rows whose logits are wanted. The same bits |
| `M5N_IDX2`, `M5N_TKL`, `M5N_IDXSPLIT` | 3, 2, 8192 | reading: the indexer's scores as tiled products (3, `k_idx_score_T5`; 2: a thread a key, `k_idx_score_T3`, the earlier bits; 1: a warp a key, 0: the first kernel), its top-2,048 from a sample's candidates (`k_topk_list_T2`; 1: four radix passes over all scores), each card listing half of a chunk's tokens from this position on (0: both cards all). The same bits; `bench/mb_idx.cu` checks and times them on one card |
| `M5N_MVS`, `M5N_RTS`, `M5N_DEC` | 6 (P5000 build: 7), 1, 2 | writing and windows: the dense products (6: as 5, on grids that stay, `k_mvTg`, `bench/mb_mvg.cu`; 5: the fastest `k_mvTs` for each shape; 0: `k_mv3q`; P5000 build: 7, the per-shape sm_61 dispatch in `m5n_p5000.cuh`, `bench/mb_mvg5.cu`) and the router's with x in shared memory; the experts' nibbles with about one shift each (1: two). The same bits; `bench/mb_mvs.cu`, `bench/mb_rt.cu`, `bench/mb_up.cu` check and time them on one card |
| `M5N_RPW_UP`, `M5N_RPW_DN` | 8 (P5000 build: 4), 0 | writing and windows: rows a warp of the experts' UP / DOWN kernels (4, 8 or 16; DOWN 0: 4 rows with `M5N_DEC=2`, else 8). The same bits; the P5000 build's 4 for UP is +5.3 % warm against the old defaults |
| `M5N_MV3`, `M5N_ROUTER2` | 1, 1 | writing: matrix x vector with x through L1 (+2.9 %), the router's top-10 merged by one warp (the same picks); 0: the first kernels |
| `Q4E_PICK_TOP` | 1 | a sampled pick from the cards' top-k (`k_top_keys`) instead of the whole logits row on the host: the same token |
| `M5N_LOOKUP`, `M5N_LOOKUP_POLICY` | 0 (3 in `run_server.sh`), 1 | the server: up to this many drafts from the conversation a window (0: none), taken only where the measured cost says they pay (policy 0: always); the same answers |
| `M5N_WEXP`, `M5N_WGRAPH`, `M5N_WOVL` | 1, 1, 1 | windows: the experts through `k_exp_up_W` / `k_exp_down_W`, the window as CUDA graphs, its router and experts on the second stream. The same bits |
| `M5N_WMIR`, `M5N_WDIR` | 1, 1 | windows: the picks in VRAM launched inside the graph (as `M5N_MIRROR` for one token), a missing expert's DOWN read from RAM (as `M5N_DN_DIRECT`). The same bits |
| `M5N_JOIN` | 2 | writing and windows: the halves the cards send each other in 4-byte words that say themselves when they have arrived, the sum in the same launch (`k_join2`, `k_join_lat2`, `bench/mb_join.cu`; 1: 8-byte words, 0: a counter and separate launches). The same bits |
| `M5N_LDPAR`, `M5N_GDP4` | 1, 1 | writing: the latent down projection beside the router; GDP's step with four floats a load. The same bits; `bench/mb_wr3.cu` |
| `M5N_MVTQ_R` | 4 | rows a warp of the windows' Q8_0 mat-vecs with `M5N_MVS=0`, from 1024 rows (2: the first setting) |
| `M5N_Q8`, `M5N_MVQG`, `M5N_MVQ_MID` | 1, 1, 1024 | the Q8_0 upload: dense weights kept Q8_0 on the cards (0: rounded to BF16 at load, the BF16 kernels; 70–72 instead of 90 tok/s); two chunks a lane loaded ahead (2; the same bits, no faster); 4 rows a warp from this many rows, else 2 (from `bench/mb_q8.cu`) |
| `M5N_VIS_THREADS`, `M5N_VIS_MAX_TOKENS` | 14, 1024 | the server's picture encoder: CPU threads, a picture's most rows |
| `M5N_XCHG=host` | P2P | the exchange through mapped host memory, the chunk reader's bigger copies staged through host memory by the driver (33,577 tokens at 764 instead of 775 tok/s): chosen by itself where a test store or copy between the cards does not arrive (an IOMMU in the way, [#78](https://github.com/Megla123/Scream-P100/pull/78)); `fail`: the same, as if the test had failed. The same bits |
| `M5N_SNAPS`, `M5N_SNAP_EVERY` | 12, 4096 | snapshots of the recurrent states for prefix reuse |
| `M5N_SNAP2`, `M5N_SNAP_RING` | 1, 16 | snapshots also where earlier prompts forked, behind the first `[INST]` and one token before a prompt's end (0: only at the multiples and the ends); one every so many tokens of the reply (0: none) |
| `M5N_TOK_CACHE_MIB` | 64 | `m5n_tok` keeps the ids of a text's pieces, up to this much (0: every prompt whole). `M5N_TOK_CHECK=1` (a test): every request both ways |
| `M5N_LOGITS_LOG=FILE`, `M5N_SEL_LOG=FILE` | – | tests: every prompt's last logits; the picks of every chunk |
| `M5N_PARK_MIB`, `M5N_PARK_FREE`, `M5N_PARK_MIN` | 8192, 6144, 1024 | MiB of RAM for the conversations that wait (0: none, as before 24 Dec), the MiB of the machine's RAM parking leaves free, the shortest prompt kept |
| `M5N_VIS_ON`, `M5N_VIS_MAX_TOKENS`, `M5N_VIS_THREADS` | cards, 1024, 14 | where pictures are encoded (`cpu`: by `m5n_vis`), the most merged patches a picture gets, the CPU encoder's threads |
| `M5N_MTP`, `M5N_MTP_ROWS` | head loaded, 1024 | 0: skip the MTP head (saves 1.7 GB RAM and ~40 expert slots a card); the head's own short memory in positions |
| `M5N_MTP_SURE`, `M5N_MTP_TAIL` | 1, 64 | the server: the head's drafts offered by its own certainty (0: by how the last ones fared); so many of the prompt's last tokens in the head's memory (0: it starts with the reply, at most 256). The same replies |
| `M5N_MTP_TOKENS` | `serve/mtp_tokens.bin` | the tokens the head may draft, a bit each (`tools/mtp_tokens.py` makes the file from your own texts); 0: the whole vocabulary. The same replies |
| `M5N_MTP_HIT`, `M5N_TOPW`, `M5N_KEEP1` | 1 | 0: a draft waits for all its experts; a sampled token's candidates row by row; the states back in 64 copies a card. The same replies |
| `M5N_NUMA_STRICT` | 1 | the experts of each card strictly in the RAM of its own processor: a full page cache gives way. 0: Linux may put a part of them on the other processor when the page cache fills the first, and long prompts are read up to 8 % slower, another part after every start |
| `M5N_EFFORT`, `M5N_TEMP`, `M5N_TOP_P` | high, 0.7, 0.95 | the server's defaults when a request sets none |
| `M5N_WIN`, `M5N_DRAFTS`, `M5N_MTP_K`, `M5N_SWEEP`, `M5N_OLD` | – | the test program: verify windows, known drafts, MTP drafts, several runs, phase 1 kernels |
| `M5N_PICK_TRACE=FILE` | – | the test program: card 0 writes each MoE layer's picks (for `tools/sim_cache*.py`) |

Tried and left off (each keeps the bits; measured on 20 Dec, kept for later machines):

| Variable | What it does | Why it is off |
|---|---|---|
| `M5N_PREFETCH=1` | the next MoE block's router on this block's streams, its predicted halves copied in a block ahead | demand misses halved (87.6 → 94.1 % hits), writing the same: the copies do not bound it. Again on 20 Dec evening at full CPU clock: 96.5 % hits, 68.6 against 69.9 tok/s (the extra router work costs more than the misses it saves) |
| `M5N_DEVCACHE=1` | the expert cache decided on the card (`k_cache_pick`, `k_cache_copy` reading the page-locked RAM through the mapping), no host between the router and the experts | 60.7 against 66.3 tok/s: the pick kernel (17 µs a layer) and two more launches lengthen the expert path each MoE block waits for |
| `M5N_DN128=1` | the chunk's DOWN experts with 128-row tiles (twice the blocks) | 648 tok/s either way |
| `M5N_BAL=1`, `M5N_PF_RES=1` | equal chunks; the chunk's resident experts first | slower (the last chunk warms the cache; the copies overlap less) |
| (23 Dec, not in the source) | the last product before an exchange stores its rows into the other card's inbox itself, instead of the join behind it | writing 105 -> 95 tok/s: every 8-byte row crosses PCIe as a packet of its own, while the join's 1,024 threads fill whole 128-byte ones |
| (23 Dec, not in the source) | both products of a missing expert straight from RAM, no copy before it is used | 105.6 -> 101-102 tok/s: UP needs every weight, and reading them through the mapping is slower than the copy |
| `M5N_MVU=8/12/16`, `M5N_MVB=64/128` | writing: the short matrix x vector products unrolled deeper, or in smaller blocks | within the noise (±1 %) |

Cold reads, 125 W, from empty expert slots each run (`M5N_SWEEP_COLD=1`, one process, so the CPU clock is up in every run):

| Prompt | chunk by chunk | groups of 8, no prefetch | groups of 8 with `M5N_LM_PF` | groups of 4 |
|---|---|---|---|---|
| 4,198 tokens, chunks of 2,048 | 551 tok/s | 666 | 717 | (the whole prompt is one group) |
| 4,198 tokens, chunks of 1,024 | 421 | 612 | 634 | |
| 33,577 tokens, chunks of 2,048 | 532 | | 647 | 642 |

On the traces of `M5N_PICK_TRACE`, ARC beats the engine's LRU by 0.1–0.6 points of hit rate and LRU-2 loses; only Belady's
optimum (the future known) would reach 94–96 %.

## Host CPU clock

The host thread of each card waits on its card between kernel launches and at each MoE block's router, so a powersave
governor keeps its core near the floor. On our Xeon Bronze 3106 (1.7 GHz, no turbo) intel_pstate's floor (`min_perf_pct`
47 = 0.8 GHz) gave 58.95 tok/s and the full clock 67.36 (1,024 tokens of code, the same tokens). `tools/cpu_clock_while_busy.py`
raises `min_perf_pct` to 100 while a card works and puts the floor back after 60 s of rest (a systemd unit is in its header);
`performance` as the governor does the same all the time.

## Files

`src/m5n.cu` (loader, both cards, the token / chunk / window paths, serving), `src/m5n_kern.cuh` (one-token kernels),
`src/m5n_pf.cuh` (chunk kernels), `src/m5n_pf4.cuh` (the chunk's experts along lists), `src/m5n_win.cuh` (window and MTP kernels), `src/m5n_park.cuh` and `src/m5n_ram.cuh` (conversations in RAM), `src/m5n_vit.cuh` (the picture encoder), `src/m5n_power.hpp` (read power, from
`engine-q4e`), `src/gguf_min.*` and `src/q4e_serve.*` (from `engine-q4e`), `serve/` (server, tokenizer, picture preparation and CPU encoder `m5n_vis.cpp`, tests; `test_lm.py`: a long document twice, the second going back to a snapshot), `tools/`
(reference, comparison, sweeps; `nll.py`: how well two ways to read predict real texts, the table in [Reading in FP16 or FP32](#reading-in-fp16-the-default-or-fp32-a-switch); `trace_gaps.py` and `trace_tokens.py` read `nvprof --print-gpu-trace --csv` files: a chunk
read's idle gaps, the last tokens' timeline; `trace_timeline.py` and `trace_idle.py` the same for writing: each card's busy
and idle time a token, each kernel's time alone on the card, and the idle gaps by the kernels around them; `sim_cache*.py`
replay a pick trace through cache policies;
`cpu_clock_while_busy.py`), `bench/mb_gemm.cu` (cuBLAS FP32 / FP16 on a chunk's biggest GEMM), `bench/mb_idx.cu` and
`bench/mb_dec.cu` (the indexer and writing's attention at depth), `bench/mb_q8.cu` (the Q8_0 dense kernels: bits against a host
emulation for every dense shape, and their time against BF16), `bench/mb_mvs.cu`, `bench/mb_rt.cu` and `bench/mb_up.cu` (writing's
dense, router and expert kernels: the same bits, their time), `bench/mb_moeh.cu`, `bench/mb_attn.cu` and `bench/mb_gdp.cu` (a chunk's
experts and attention in half2, GDP's steps: error and time), `bench/mb_dnc.cu` (writing since 22 Dec evening: an expert's DOWN by columns), `bench/mb_dn0.cu`, `bench/mb_attn_t5.cu` and `bench/mb_idx_t5.cu` (reading since
22 Dec afternoon: the experts without their zeros, attention and indexer as tiled products), `bench/mb_hgc.cu` and `bench/mb_dnr.cu` (the FP16 read since 22 Dec, late evening:
dense products with short sums, experts by row pairs), `bench/mb_lists.cu` (28 Dec: the experts along lists), `bench/mb_pol.cu` (when cuBLAS changes its kernel with the number of tokens).
