# q4e: our own engine for Qwen4-35B-A3B, one chat at a time or four at once

[← back to the README](../README.md)

> ⚠️ **Measured on one machine only** (two Tesla P100 16 GB). Reports are welcome.

**q4e** is an inference engine we wrote from scratch for **Qwen4-35B-A3B** (Unsloth's UD-Q4_K_XL) on two Tesla P100 16 GB,
and since 8 Dec 2026 the engine `setup.sh` sets up for it. It serves **one conversation at a time, or several at once**: up
to four decode together in one window, each with its own drafts (the model's MTP layer and prompt lookup), and every answer
is the one that conversation gets alone, bit for bit. For one conversation it writes and edits code faster than
`strata-split-2`, reads faster, and writes a little slower right after a long read (below). As a test build it also runs on
two Quadro P5000 16 GB ([below](#two-quadro-p5000-16-gb)).

It holds no Strata code. Strata's server (v0.2.9, taught Qwen4 by `engine-q35/serve_qwen4.py`) runs it over Strata's engine
line protocol, so the OpenAI and Anthropic APIs, tool calls, streaming, reasoning efforts and pictures are the same as with
`strata-split-2`.

**Which config?** `setup.sh` writes both ([One chat or four](#one-chat-or-four)):

- `profile-one.json`: one conversation at a time (others wait their turn). It reads 8 % faster.
- `profile.json`: up to four at once, for a chat app and a coding agent together, a few users or a few agents.

`strata-split-2`'s build for Qwen4-35B-A3B stays in this repository ([docs/QWEN4-35B.md](QWEN4-35B.md),
`setup.sh --engine split`): it writes a little faster right after a long read (129 against 133 tok/s) and at 137k (124 against 116).

![Qwen4-35B-A3B on two Tesla P100, on q4e: 153 tok/s writing, 300 and 312 on code edits, 220 in all for four chats at once, 2,067 reading a 36k prompt at 125 W a card (2,406 with the opt-in 185 W while reading), 768k of context](q4e-1225.jpg)

## Numbers (8 Dec 2026, 125 W a card)

**Since then** the read has become faster: 36k tokens at **2,067 tok/s** with one chat and 1,917 with the four-chat config
([23 Dec](#a-faster-product-for-reading-23-dec-2026)). The tables here are 8 December's, q4e and `strata-split-2` side by side.

Through Strata's server, the 768k configs `setup.sh` writes, temperature 0, started under `numactl --interleave=all` (see
[Two-socket boards](#two-socket-boards)), with Qwen's [MTP update of 7 Dec](#the-mtp-update-of-7-dec); q4e the means of two
runs. `strata-split-2`: its own 768k profile on 7 Dec in the same kind of window, with the update, one run.

**One conversation** (fresh answers of 400 tokens; code edits of a Python and a Markdown file; one 36k prompt read at once and
the answer written right after it):

| | **q4e, one chat** | **q4e, four-chat config** | `strata-split-2` |
|---|---:|---:|---:|
| Fresh writing | **155.7** | **155.7** | 151.5 |
| Code edits (Py / Md) | **299.7 / 312.1** | **299.7 / 312.5** | 272.0 / 281.2 |
| Reading 36k tokens | **1,889** | 1,774 | 1,718 |
| Writing right after it | 129.2 | 129.3 | **133.0** |

Right after the long read the new MTP layer drafts worse than the one before it on q4e (131.5 with the old layer on 7 Dec);
Strata's 134.0 → 133.0. At 185 W a card (7 Dec, the MTP layer before the update) q4e did 147.1 / 306.7 / 321.5 / 1,999 /
130.1 and `strata-split-2` 146.2 / 273.7 / 286.7 / 1,911 / 138.3.

**Long conversations** (a prompt read at that depth, reading / writing tok/s; Strata re-uses 16,384 tokens of its
conversation cache at 137k, q4e reads all of it). q4e: one run of each config. `strata-split-2`: its run of 5 Dec at 125 W with
the MTP layer before the update (the reads do not use it):

| Context | **q4e, one chat** | **q4e, four-chat config** | `strata-split-2` |
|---|---|---|---|
| 30k | **1,884** / 134.8 | 1,767 / **135.1** | 1,736 / 125.6 |
| 137k | **1,822** / 116.2 | 1,702 / 117.6 | 1,632 / **123.6** |
| 266k | **1,655 / 119.9** | 1,540 / 119.7 | 1,437 / 101.1 |
| 529k | **1,415 / 113.8** | 1,261 / 113.2 | 1,200 / 95.4 |
| 748k | **1,198** / 104.9 | 1,023 / **105.3** | 956 / 82.1 |

**Several conversations at once** (the four-chat config; fresh answers and file edits sent all at once; tok/s in all over the
group's wall time, prompt reads included; single runs move by up to 10 % with the order the prompts get read in). q4e: one
run; `strata-split-2 --batch 4`: 6 Dec, the MTP layer before the update:

| Conversations at once | **q4e** | `strata-split-2 --batch 4` |
|---|---:|---:|
| 2, fresh | **169.9** | 167.9 |
| 4, fresh | **220.4** | 197.4 |
| 2, edits | **249.1** | 243.9 |
| 4, edits | **285.4** | 227.2 |
| Same answers as alone | **all** | fresh 0 of 6, edits 4 of 6 |

With Strata's own batching the fresh answers part from the ones they get alone after about 30 tokens: its windows do not
give each row the same sums in every window size. q4e's do. At 185 W a card (7 Dec) q4e did 185.8 / 221.9 fresh and 280.7 /
307.2 edits; Strata 168.3 / 199.2 and 248.9 / 229.6.

### Two agents at once (10 Dec 2026)

An agent harness ([Hermes Agent](https://github.com/NousResearch/hermes-agent)) running two subagents on q4e: each step a
prompt of 10k-40k tokens, sampled (temperature 0.7). Before 10 Dec the second agent's prompt fit no extra slot of 8,192
positions, so it waited until the first one's reply ended; Strata's server gave up after ~2 minutes and the agent got an
empty stream. A sampled conversation in a slot also took no drafts. Through Strata's server, 125 W a card, two prompts of
14,768 and 13,298 tokens, the second sent 15 s after the first, 2,500 tokens each (`e2e` plan `hermes2`):

| | before (8,192 a slot) | after (32,768, 8,192, 8,192) |
|---|---:|---:|
| the second prompt's first token | 28.1 s after it was sent | **8.0 s** |
| both replies done | 71.5 s | **53.6 s** |
| a sampled conversation writing alone in a slot | 88 tok/s (no drafts) | **118-141 tok/s** |
| the two writing together | one at a time | **~160 tok/s** in all |
| greedy answers | | the same, token for token |

- An 8,862-token prompt for an extra slot, read while a 15,492-position conversation wrote in slot 0: **5.5 s** through slot
  0's chunks (that conversation parked meanwhile); the windows take ~3.5 ms a token (~31 s).
- A conversation that filled its slot of 12,288 positions after 3,425 tokens was held 14.7 s, went on in slot 0 when the
  other reply ended, and wrote all 5,000 tokens; another one that filled it changed places with a 4,507-position
  conversation in slot 0 at once.
- Strata's server cuts a reply at its thinking budget and sends it again with the wrap-up text. A conversation that drafts
  can have committed a few tokens more than the server keeps; q4e then goes back to its last checkpoint and reads the
  thinking again (~1-2 s at a cut), as one conversation alone with drafts already did.

### A prompt read again (11 Dec 2026)

Strata's server ends a reply's thinking at its budget (with `max_tokens` set, a share of it) and sends the prompt again
with the thinking so far and a wrap-up. q4e keeps what the new prompt shares with the conversation: all of it when the
cut fell where q4e stood, else it goes back to the checkpoint it took just before the prompt's last token (a hybrid model
cannot go back without one) and reads the thinking again (~1,000 tokens, 0.7 s). Before 11 Dec two cases read the whole
prompt again instead:

- A prompt that came back from the parked ones (the same prompt sent again after another conversation) is read from its
  last token on, and q4e took a checkpoint only when it read more than that one token.
- A conversation in slot 0 that shared the prompt but held no checkpoint there (the last cut's resubmission) was taken
  over the parked prompt, though slot 0 could keep nothing of it.

Now the last token read alone checkpoints when there is none before it, and slot 0's conversation counts only what it
can keep. Through Strata's server, 125 W, a 14,768-token prompt, 1,500 tokens (cut at ~990), the four-chat config:

| | before | after |
|---|---:|---:|
| greedy, the prompt back from the parked ones | 19.2 s (79 tok/s after the first token): 15,774 read again in 9.1 s | **10.8 s (142 tok/s)**: 1,007 in 0.8 s |
| the same, a second time | 19.0 s (80 tok/s) | **10.0 s (152 tok/s)** |
| sampled (0.7), slot 0 holding the last cut's resubmission | 20.4 s, first token after 8.7 s | **12.0 s**, first token after 0.3 s |
| answers (greedy and seeded) | | the same, character for character |

### Two agents' long conversations parked (11 Dec 2026, evening)

Two Hermes agents at once with conversations past 32k (a main agent at 60-100k, a delegated one at 130-150k) both run in
slot 0, turn about: each turn parks the other agent's conversation in host memory and brings its own back. The pool of
parked conversations (`Q4E_PARK_MIB` a card, ~15 KB a token) was first fit, oldest out. A growing conversation parks a
little more each turn than the gap its last turn left, so the pool threw out the other agent's conversation though both
fitted in it together. In ten minutes of production, 7 of the main agent's 9 prompts were read again whole (60-80k
tokens, 35-49 s each), and the delegated agent's 145k once (128k read again, 78 s).

Now, when no gap fits, the pool is compacted if the room is there in all (a memmove a card, a thread each). When it is
not, a parked conversation's older forms go first (one that shares at least 90 % of itself with the conversation parked
now: the turn it goes on from), then the oldest. A prompt parked as read (up to `Q4E_PARK_PROMPT_MAX`) is never an older
form: when a reply does not come back as the model wrote it, the next prompt goes on from that prompt only.

`bench/two_agents.py`: two agents, each a system prompt, one task and a tool that returns the next lines of a source file
(500 and 380 lines a call), the replies sent back as they came (reasoning included), 8 turns each, one at a time, greedy,
`max_tokens` 1500 (agent B's replies reach the thinking budget, so its next prompt goes on from the turn's prompt only, in
every run alike). Through Strata's server, 125 W a card, the four-chat config, the conversations growing to 73k and 55k:

| | before | after |
|---|---:|---:|
| pool 1,600 MiB a card: prompt tokens read again | 434,273 | **275,175** |
| the same: the 16 calls | 333.5 s | **240.9 s** |
| pool 6,000 MiB a card (nothing thrown out that is needed) | | 132,872 tokens, 163.8 s |
| a compaction | | 0.1-0.3 s (1.5 GB a card), 0.8-1.3 s (a full 6 GB) |
| replies (greedy, reasoning too) | | the same, character for character, in every call that kept as much |

Our server runs `Q4E_PARK_MIB=6000` (12 GB of page-locked memory for two cards, ~420k tokens parked); the default stays
4000 for 64 GB machines.

## The MTP update of 7 Dec

On 7 Dec 2026 Qwen updated Qwen4-35B-A3B's MTP (draft) layer and Unsloth uploaded the GGUFs again (revision `400b9113`). In
UD-Q4_K_XL only the draft layer's bytes changed: `blk.40.*`, one run of 594 MB in the first shard, with the same header and
offsets. The model's other weights, and so its answers, are the same: q4e gives the same tokens on 32 of 32 prompts with
either layer; only how many drafts stand changes.

- `setup.sh` downloads that revision. A first shard of the release before it (`85a51187`) is updated in place: `setup.sh`
  downloads the draft layer's 594 MB and checks the whole file's SHA-256 against the new release's (as Unsloth's
  `MTP/graft_mtp.py` does). Stop a server that uses the file first.
- At 125 W a card, one conversation: fresh writing 146.5 → 152.5 (q4e, `--spec 2`; `--spec 3` 150.2) and 144.2 → 151.5
  (`strata-split-2`); code edits +2 % on q4e; right after a 36k read 131.5 → 127.4 on q4e.
- `Q4E_MTP_BLOB=file` reads the draft layer's bytes from a file of the run alone (for trying one layer against the other
  without rewriting the shard).

## How the conversations share a window

- **One window, every conversation's rows.** A window holds up to 16 rows: each conversation's next token and its drafts, one
  conversation after the other. Its layout (which slot, which rows, at which position) is a small table on the cards.
  - The kernels that do not depend on the conversation (the dense products, the HC mixers, the router, the experts, the
    head, the exchanges between the cards) take all the rows at once.
  - The ones that do (PLE's conv, the GDN recurrence, QSA's indexer, the attention, the two tiers of K/V) find each row's
    conversation in the table and do for it what a window of that conversation alone does, in one launch for all of them.
  - A window of four conversations with two rows each costs what a window of eight rows of one conversation costs
    (30.2 against 31.0 ms); graphs are made per row count, not per layout.
- **Exact.** Each row's sums are those of the same row in a window of its conversation alone, so every answer is the one it
  gets alone: checked with 2, 3 and 4 conversations, with MTP drafts, prompt lookup and both, and through the server.
- **Each conversation drafts for itself.**
  - The MTP layer runs over every row of the window right after it (on the cards, no step back to the host), so each
    conversation's first draft for its next window is ready; further drafts are one MTP window of a row per conversation.
  - Prompt lookup drafts from each conversation's own text (long runs in edits).
  - The plan: each further draft's chance to stand (each conversation's record per draft position) against what a row more
    costs the window (measured as it runs), up to the full window. It is made twice, with the MTP layer and its run after the
    window, and with prompt lookup only and no MTP run (with four conversations the MTP layer does not pay); the one with
    more tokens a millisecond is taken.
  - A sampled conversation (temperature above 0, what chat apps and agents send) drafts too (since 10 Dec 2026): its own pick
    a row, each draft standing while the pick is that draft, as one conversation alone does. The same picks in the same order
    as one token a window, so a seeded reply is the same with drafts or without. Before, only greedy conversations drafted in
    the slots.
- **Slots.** Slot 0 holds up to 786,432 positions (its K/V in two tiers: every position in host memory, a cache of blocks on
  the cards). The extra slots hold their K/V on the cards, each its own size (`Q4E_SLOT_CTX`, a list since 10 Dec 2026: on
  16 GB cards the four-chat config has one of 32,768 positions and two of 8,192). A prompt is read in slot 0 by the chunked
  read; the conversation there moves to a free slot first: the smallest that holds it with 2,048 positions to spare
  (`Q4E_SLOT_SPARE`), so the large one stays free for a long conversation. When slot 0's conversation is too long to move,
  the new prompt is read in a free slot by the windows instead (slower, but the others keep writing).
- **A slot that fills** (since 10 Dec 2026; before, its reply ended there with `length`, an agent's step cut short): its
  conversation goes on in slot 0 when slot 0 is free; or, when slot 0's conversation fits the full slot with room to spare,
  the two change places (the full one is parked and brought back into slot 0, slot 0's moves over); else it is held, writing
  nothing, until slot 0 is free (`Q4E_SLOT_FULL=end`: its reply ends, as before).
- **Parked conversations.** A conversation is copied to page-locked host memory (4 GB a card) before anything writes over its
  slot, and so is every prompt as read up to its last token: a prompt sent again, or a conversation's next turn, reads only
  what is new (a 1,443-token prompt sent again: 33 ms).
- A single conversation left alone goes back to the single-conversation path (Strata's server does this), with its full drafts.
- **A long prompt read beside writing conversations** (since 12 Dec 2026, after the 8K pieces of
  [LianHe-BI/dual-mi50-strata-x99](https://github.com/LianHe-BI/dual-mi50-strata-x99)): a prompt read in slot 0's chunks lets the
  conversations writing in the extra slots take windows between its chunks, `Q4E_READ_TURN_MS` (500) after every
  `Q4E_READ_SLICE_MS` (1500) of reading. Before, they waited for the whole read. The read's state is untouched (its chunk in
  flight ends first, its buffers are its own), so every answer is the one it gets without it. A conversation that fills its
  slot meanwhile waits for the read's end (slot 0 is taken). Through Strata's server (125 W, the four-chat config): A writes
  3,500 tokens greedy, B sends a 54,820-token prompt 6 s later, both texts the same in every run:

  | `Q4E_READ_TURN_MS` | 0 (as before) | 500 | 1000 |
  |---|---:|---:|---:|
  | A's longest pause | 32.4 s | 3.3 s | 2.4 s |
  | A's windows during B's read | 0 | 431 | 878 |
  | B's first token | 32.8 s | 44.1 s | 45.3 s |

## Correctness

- **Drafted output equals undrafted output, bit for bit.** Every window size (1 to 16 tokens) has its own kernels and CUDA
  graph, and each token's sums are the same in every window size and in every layout of several conversations.
- **K/V in f16**, as llama.cpp's default cache. First-token KL against llama.cpp on 16 prompts: median 0.00101, mean 0.0230,
  the same first token in 15 of 16 (with f32 K/V: 0.00099 / 0.0225 / 15). With the read of
  [23 Dec](#a-faster-product-for-reading-23-dec-2026): 0.00101 / 0.0322 / 15; the build before it, the same day: 0.00143 / 0.0321 / 15.
  Four long prompts (2.5k-14k) cannot rank the reads, because llama.cpp's own answers move with its settings there. Mean KL against
  llama.cpp with f32 K/V: 0.117 (the build before 0.081, our exact read in windows 0.174); against its default f16: 0.241 (0.269, 0.275).
- **Two tiers give the same bits as one.** A 120k prompt read with a cache of 40,960 positions on the cards and the rest in
  host memory gives the same logits and tokens as with every position on the cards.
- A prompt read by the windows in an extra slot (above) sums in f32 where the chunked read multiplies in f16: its first
  tokens can differ a little from the same prompt read in slot 0.
- No lossy switch: every expert of every token is computed. The windows sum in f32; the chunked read multiplies in f16 and takes its f16
  sums into f32 every 64 columns.

## How it works

- **Both cards on every layer.** Each card holds half of every expert's FF, half of the GDN value heads, one of the two K/V
  heads and half of the vocabulary. Two partial-sum exchanges a layer go card to card (P2P).
- **Windows of 1 to 16 tokens** run as CUDA graphs, with the MTP layer folded in after the head.
- **Prompts are read in chunks** of 2048-4096 tokens, as two halves whose exchanges overlap the other half's work.
- **QSA**, Qwen4's sparse attention: past 2,051 tokens a token attends to the 512 best blocks of 4 positions by the indexer's
  scores, and its own last block. Each card scores and selects for one half of a chunk; the selection reads again only the
  groups of blocks whose best score can be among the 512.
- **Long contexts:** every position's K/V in pinned host memory past what the cards hold, the cards keeping a cache of
  blocks (a clock evicts them), the chunked read streaming K/V in segments, checkpoints of the recurrent state every 65,536
  positions of a read.

## Build and run

Needs CUDA 12.x (CUDA 13 has no sm_60), g++ 13 or older, two P100 16 GB that can reach each other (P2P), and 64 GB of RAM
(the K/V host tier is ~22 GB at 768k, the token tables ~12 GB, the parked conversations 8 GB).

```bash
bash engine-q4e/build.sh                                                # 6-10 minutes: engine-q4e/build/q4e
bash setup.sh /data/qwen4-35b --model qwen4_35b                         # the model (36 GB), Strata v0.2.9's server, two configs
bash run.sh /data/qwen4-35b                                             # four chats at once: OpenAI-compatible API on :8080/v1
bash run.sh /data/qwen4-35b --config /data/qwen4-35b/profile-one.json   # or one chat at a time
```

- `--models /data/qwen4-35b/models` shares the model files with a `strata-split-2` setup.
- `setup.sh` writes `profile.json` from `profile/qwen4-35b-q4e-768k.template.json` (and `profile-one.json`,
  below): 786,432 positions, `--batch 4` with extra slots of 32,768, 8,192 and 8,192 positions (since 10 Dec 2026; 8,192
  each before), the MTP drafter (`--mtp nextn`, its layer is in the GGUF), prompt lookup up to 15 tokens.
- For larger extra slots, give up some of slot 0's cache on the cards: `Q4E_SLOT_CTX` (one size, or a list from slot 1 on;
  the engine says at load how many slots fit, and drops the last ones if they do not).

### One chat or four

`setup.sh --model qwen4_35b` writes two configs. `profile.json` serves four conversations at once; `profile-one.json`
(`profile/qwen4-35b-q4e-768k-one.template.json`, `fill_profile.py --one-chat`) serves one at a time (others wait their turn):
no extra slots, and the memory they took goes to the read's buffers, so prompts are read in chunks of 4,096 instead of 2,048
(`Q4E_PF_CHUNK=4096`, `Q4E_KV_KEEP_TIER_MIB=1870`: slot 0's cache on the cards stays at ~46k positions, 0.19 GB left).

```bash
bash run.sh /data/qwen4-35b --config /data/qwen4-35b/profile-one.json
```

Measured served (8 Dec, 125 W, two runs each, tok/s): reading 36k **1,888 / 1,889** against 1,776 / 1,772 with four slots
(+6 %); fresh writing 155.7 / 155.7 against 155.7 / 155.7, edits 300.0 / 312.2 and 299.5 / 312.0 against 300.2 / 312.5 and
299.2 / 312.6, writing after the 36k read 129.3 / 129.0 against 129.4 / 129.2: the same. On 23 Dec, with the
[faster product](#a-faster-product-for-reading-23-dec-2026), reading 36k ran at **2,067** against 1,917 (+8 %).

### ggml-org's GGUF

Besides Unsloth's UD-Q4_K_XL, the engine loads ggml-org's `Qwen4-35B-A3B-Q4_K_M.gguf`, whose types differ: dense matrices
in Q4_K, Q6_K or BF16 become Q8_0 at load (each part of a fused matrix from its own type, K-quants with the same `k_to_q8`
as the MTP layer's), the PLE table in Q5_0 and the token table in Q4_K are read as they are, and adjacent column ranges are
taken in one piece (its `ssm_out` is Q4_K, in 128-column heads). The MTP layer is a separate file there:
`Q4E_EXTRA_GGUF=/path/to/mtp-Qwen4-35B-A3B-Q4_K_M.gguf` adds the tensors the model lacks and never replaces one. The fold
stays off with a token table other than IQ4_NL. Unsloth's file takes none of these paths (its dense matrices are Q8_0, and
the MTP layer's K-quants go through `k_to_q8` as before), so it loads to the same bytes. Checked on two Titan Xp only, not on
P100 cards.

### Other weights: UD-Q3_K_XL, UD-Q5_K_XL and an abliterated UD-Q4_K_XL

`setup.sh --model qwen4_35b --quant Q` (and `fill_profile.py --quant Q`) picks the weights:

| `--quant` | Weights | Download | Config |
|---|---|---|---|
| `q4_k_xl` (default) | Unsloth's UD-Q4_K_XL | 36 GB | both configs, 786,432 positions |
| `q3_k_xl` | Unsloth's [UD-Q3_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q3_K_XL) | 19 GB (its second shard is UD-Q4_K_XL's) | both configs, 786,432 positions, **more of them on the cards**; the four-chat config reads in chunks of 4096 |
| `q5_k_xl` | Unsloth's [UD-Q5_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q5_K_XL) | 43 GB | one chat, **262,144 positions** on 16 GB cards |
| `abliterated` | SC117's [abliterated UD-Q4_K_XL](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/tree/4506910f25535c114bb2139213518677e6c1335e/UD-Q4_K_XL) | 25 GB (its second shard is Unsloth's) | both configs, as `q4_k_xl` |

**UD-Q3_K_XL** keeps UD-Q4_K_XL's dense matrices, tables, output head and MTP layer, has Q4_K down experts in every layer,
and gate/up experts in IQ3_S (layers 0-23) and IQ4_XS (layers 24-39): 5.4 GB less in all. q4e reads both types in its fast
gate/up kernel and in the prompt read (`engine-q4e/src/q4e_iq.cuh`): IQ3_S superblocks are moved at load from 110 into 112
bytes so a quarter of one comes in aligned loads, the block puts IQ3_S's grid in shared memory, IQ4_XS's 4-bit values go through
ggml's 16-entry table with `__byte_perm`, and the read decodes both straight to f16. A window uses 1 row a warp at T = 1 and 2
above (`Q4E_IQ_RPW`; `Q4E_OFF=iqsmem`: the grid from global memory); every way gives the same bits.

**UD-Q2_K_XL** (Unsloth, first shard 16.2 GB; the second is UD-Q3_K_XL's) adds IQ3_XXS gate/up experts (ggml type 18) and IQ3_S /
IQ4_XS *down* experts to the types above; its other tensors are types q4e already had (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, F32, F16,
BF16). IQ3_XXS rows are repacked at load (`repack_iq3xxs`) into IQ3_S's 112-byte superblocks: the sign indices expanded to sign
bytes, the 4-bit scales into IQ3_S's scale nibbles (ggml's `d (0.5 + sc) 0.5` is IQ3_S's `d (1 + 2 sc)` times 1/4, applied in
f32 by the kernels, because d / 4 would be an f16 subnormal), and bit 0 of the superblock's pad byte marks the type so the
kernels read `iq3xxs_grid` (rows 512-767 of the same table) instead of `iq3s_grid`: every IQ3_S kernel and the read run on it
unchanged, and a model may mix both in one layer. The IQ3_S / IQ4_XS down experts use the generic down kernels. 64k of context
fits on 2x12 GB (`--max-context 65536`; 32k with UD-Q3_K_XL).

Not measured: UD-Q2_K_XL's quality against llama.cpp (no KL run yet). What has been checked is the repack, which reproduces ggml's
IQ3_XXS decoder exactly on 20,000 random superblocks (PR #90 review), and that UD-Q3_K_XL is unchanged: byte-identical replies
before and after on three prompts, within 1.3 % in time.

The room it frees goes to the K/V cache on the cards: at load 5.81 GB stay free a card (UD-Q4_K_XL: 3.01 GB), and slot 0 keeps
270,532 positions on the cards instead of 21,792, so a long conversation reads less from host memory. Measured in one window
(12 Dec 2026, 125 W a card, the four-chat config, both weights):

| | **UD-Q3_K_XL** | UD-Q4_K_XL |
|---|---:|---:|
| Fresh writing | **153.1** | 150.7 |
| Code edits (Py / Md) | 280.7 / 298.0 | **297.2 / 309.7** |
| Reading 36k tokens | 1,709 | **1,734** |
| Writing right after it | **137.1** | 121.6 |
| A window of 1 / 4 / 16 rows (ms) | 8.32 / 15.96 / 47.87 | 8.38 / 15.93 / 47.02 |

Code edits are ~4 % slower: their windows hold up to 16 rows, and each row decodes the IQ experts again. Quality, against
UD-Q5_K_XL as above:

| | English | code |
|---|---|---|
| UD-Q3_K_XL vs UD-Q5_K_XL, mean KL | 0.036 | 0.026 |
| same top token | 89.5 % | 96.0 % |
| perplexity, Q3 / Q4 / Q5 | 5.571 / 5.645 / 5.645 | 2.058 / 2.084 / 2.076 |

Its first tokens match llama.cpp's (the same file on the cards) on 16 of 16 test prompts, greedy agreement median 36 of 64
(UD-Q4_K_XL: 15 of 16, 22); with MTP 2 it gives its undrafted answers (16 of 16); 12 of PR #26's 12 picture requests answered.
With these kernels UD-Q4_K_XL's output stays the same bits (32 of 32 files). Pick it for long conversations, and for cards with
less memory.

Since the evening of 12 Dec, the four-chat config `setup.sh` writes for UD-Q3_K_XL reads in chunks of 4096 as the one-chat config
does (`Q4E_PF_CHUNK=4096`, `Q4E_KV_KEEP_TIER_MIB=2250`): the room is there, and 191,404 positions still stay on the cards. In one
window: a 36k read 1,727 → **1,820** tok/s, writing right after it 137.4 / 137.0, fresh writing 155.2, code edits 282.3 / 299.3.

**UD-Q5_K_XL** has types UD-Q4_K_XL does not: a Q6_K token table, a Q5_1 PLE table, a Q8_0 output head and Q6_K gate/up
experts in 9 layers (and Q6_K down experts in all 41). q4e reads the tables by type and runs the Q8_0 head through the dense
Q8_0 product. Since 12 Dec evening it keeps Q6_K experts without a pad (`T_Q6_KX` in `engine-q4e/src/q4e_fast.cuh`): a gate/up
row holds its superblocks' 208 bytes of values and scales, then their 8 half-float `d`; a down expert holds its 2,048 rows of
208 bytes, then their `d`. Before, every Q6_K superblock was padded from 210 to 224 bytes for 16-byte loads. The sums are the
same (32 of 32 files for UD-Q5_K_XL and UD-Q4_K_XL, whose 24 Q6_K down layers use it too; `Q4E_OFF=q6x` pads as before), the
windows as fast or faster (UD-Q5_K_XL T 1 / 16: 8.37 / 45.46 ms against 8.32 / 46.29; UD-Q4_K_XL 8.41 / 46.52 against
8.41 / 46.99), and UD-Q5_K_XL's weights leave 1.66 GB a card instead of 1.28. Its Q6_K token table also feeds the MTP fold now
(the MTP layer right after a window, no host step; before, only IQ4_NL tables did): served fresh writing 146.4 → 156.5.

The config `setup.sh` writes for it: one conversation of 262,144 positions in two tiers (`Q4E_PF_CHUNK=1024`,
`Q4E_KV_KEEP_TIER_MIB=1000`), 37,712 positions on the cards. 524,288 positions do not fit beside the window graphs (~0.28 GB),
the drafter and the reader; the engine prints where its memory goes at load (`q4e: GB free on the cards after: ...`), and what
is left once the slots' graphs and the parked pool are in too (`q4e serve: ... MB free on the cards when serving`). On cards
with more memory, raise `--max-context` in the written config.

Is it worth it? Not on 16 GB cards. Against UD-Q5_K_XL as the reference (llama.cpp's `llama-perplexity` on the CPU,
`--kl-divergence`, ctx 2,048, ~10k tokens of English prose and ~8k of C++):

| | English | code |
|---|---|---|
| UD-Q4_K_XL vs UD-Q5_K_XL, mean KL | 0.028 | 0.019 |
| same top token | 90.8 % | 96.5 % |
| perplexity, Q4 / Q5 | 5.6455 / 5.6454 | 2.0843 / 2.0759 |

The perplexities are the same within their error (±0.004 of the ratio). At 125 W a card (12 Dec 2026), the 16 test
prompts without drafts: 118.7 tok/s (UD-Q4_K_XL 117.9 in the same window), 159 with MTP 2. Served with the config `setup.sh`
writes (one chat, 262,144 positions, pictures on; 12 Dec evening): fresh writing **156.5** (UD-Q4_K_XL's four-chat config
155.8), code edits **305.3 / 321.2** (299.4 / 312.1), a 36k read 1,495 (chunks of 1024; 1,751), writing right after it 135.2
(127.7). With the earlier config of 24,576 positions, 11 of PR #26's 12 picture requests were answered; the twelfth (a picture
inside a 60k-token prompt) did not fit in 24,576
positions.

**The abliterated UD-Q4_K_XL** changes 78 of 911 tensors (`ssm_out`, `attn_output`, `ffn_down_shexp` and `ffn_down_exps` in
layers 8-33) and nothing else: the same 70 metadata keys and chat template, the same types and shapes, nothing after the
tensors; the MTP layer is Unsloth's updated one. It answers without refusing or adding warnings. Against Unsloth's
UD-Q4_K_XL, mean KL 0.027 (English) and 0.018 (code), about as far as UD-Q4_K_XL is from UD-Q5_K_XL, with the same
perplexity within its error. Speed and memory are UD-Q4_K_XL's
(served with the four-chat config: fresh writing 154.4 against 155.6; code edits 293.5 / 308.3 and a 36k read 1,717 against
297.4 / 309.3 and 1,749 the night before).
Removing refusals also removes safeguards: what it writes is the user's responsibility.

Checked on two P100 (12 Dec 2026, 16 prompts, greedy 64, `Q4E_PF=0`): with these changes UD-Q4_K_XL gives the same bits as
before them (32 of 32 files), UD-Q5_K_XL and the abliterated file the same bits as the builds measured above; with MTP 2 each
gives its undrafted answers (16 of 16). UD-Q5_K_XL's first tokens match llama.cpp's on 16 of 16 prompts (UD-Q4_K_XL: 15).

## Two Quadro P5000 16 GB

> ⚠️ **Test build, a contributor's run**: measured by mdh-technics on two Quadro P5000 16 GB (Pascal GP104, sm_61),
> 96 GB of RAM. The P100 numbers above are the reference; mdh-technics keeps the P5000s for compatibility testing.

The same sources also build for two **Quadro P5000 16 GB**. The cards have the P100's 16 GB, but 20 SMs in place of 56,
288 GB/s in place of 732, and **FP16 arithmetic at 1/64 of FP32**. q4e's windows, attention, GDN and elementwise pieces
are f32 on both cards already (f16 is storage and decode there), so decode and the windows run the P100's kernels
unchanged. Its prompt path multiplied f16 tiles, which GP104 is the wrong card for; `--p5000` selects sm_61 into
`build-p5000/` and gives that path f32 products (`k_gemm32`, `engine-q4e/src/q4e_pf.cuh`):

- **f32 weights and products.** Each 32-value weight run is decoded to f32 (Q8_0, Q4_K, Q5_K, Q6_K, and IQ3_S/IQ4_XS
  directly from their grids by byte permutes, bit-identical to the f32 reference decode), the f16 activations are staged to
  f32 once a tile, and the sums are f32 FMAs. The products are the P100's at rounding level, not bit for bit: the P100
  rounds each product and its f16 sums, the f32 path rounds the product and the sums in f32.
- **Tiles.** A dense block is 128 weight rows by 32 tokens: 43.5 KB of shared memory, two blocks an SM. On sm_61 the f32
  tiles run 256 threads a block: dense, hyper-connection up and expert down `256,32,4,4`; expert gate|up `256,16,8,2` up
  to chunks of 768 slots and `128,16,8,4` above (the sums match the 128-thread shapes). Token-group skipping is on by
  default for the 256-thread tiles (`Q4E_PF_TSKIP=0` turns it off); the k-start of the run loop follows the row block so
  the sums match the 128-thread shapes. `Q4E_PF_MBT=64` keeps its 64 x 64 tile (34.8 KB), and `Q4E_PF_MBT=16` would need
  69 KB, so the sm_61 build clamps it to 32 and says so.
- **Everything else is the P100's.** The graphs, the two-card split and exchange, the chunked reader and the windows are
  the same kernels and the same bits as the P100 build; the P100 build itself is unchanged.

```bash
CUDA=/path/to/cuda-12.4 bash engine-q4e/build.sh --p5000    # build-p5000/q4e
bash setup.sh DATA --model qwen4_35b --engine q4e --p5000   # the 768k profile; pictures on the CPU
bash run.sh DATA
```

Pictures are the P100's CPU encoder: `setup.sh` builds `strata-vision` and downloads the projector unless
`--no-pictures`; on the CPU path the encoder hides the cards before CUDA starts, so the P5000's sm_61 does not matter.
`--pictures-gpu` (the encoder on a card) is not enabled for `--p5000`. mdh-technics checked the CPU path on 15 Dec 2026:
a 64 x 64 red square came back as "Red" with the encoder on the CPU.

The build is sm_61 only: it does not run on P100 (sm_60) cards, and the P100 build does not run on P5000s. `CUDA=` needs a
CUDA 12.x toolkit (12.0 cannot compile q4e's host code with the profiles' compiler; `scripts/toolchain.sh` picks g++-12,
13 or 14 to match). `profile/fill_profile.py --p5000` keeps the q4e profile's arguments and env: q4e's sm_61 path is chosen
at compile time, and the main engine's `FNX_P5000_*` switches and `--lookup 3` do not apply here.

A card that drives a display has about 0.9 GB less free. The 768k profile's 20,480-position cache then does not fit beside the
template's 1500 MiB keep tier, and the engine refuses to start (the cache would fall below the floor its windows need).
`fill_profile.py --p5000` asks `nvidia-smi` for `display_active` and writes `Q4E_KV_KEEP_TIER_MIB=900` when one does; the
chunked reader's buffers and one conversation still fit, so `--batch 4` runs one at a time (Strata's server says so). On a
headless machine the template's 1500 MiB stands and the extra slots fit as the memory allows. mdh-technics's test P5000
desktop uses card 1 (886 MiB), which is why its server reads 40,111 tokens at 637 tok/s in 2048-token chunks with one
slot. A profile written before this check needs `"Q4E_KV_KEEP_TIER_MIB": "900"` added to its `env`, or deleting and
running `setup.sh` again.

`F16=1 bash engine-q4e/build.sh --p5000` builds the P100's f16 prompt kernels and tiles into `build-f16/q4e` instead: on
GP104 they are much slower, but they are the P100 release's bits, and they are the reference the f32 path is checked
against on the same cards.

**Numbers.** On mdh-technics's P5000 server: **81 tok/s** on a 400-token fresh answer (the 16-token continuations after
prompts of 26 to 3,000 tokens ran at 72-84), **696 tok/s** reading 38,862 tokens in 4096-token chunks (55.8 s), and **503**
with 512-token chunks. The P100 does 145 fresh and 1,497 reading the same 38,862. 4096-token chunks are the fastest
mdh-technics measured (2048: 643 tok/s), and the `MBT=32` expert tile beats `MBT=64` on this read (696 against 640). The
f16 comparison build shows why the f32 path is needed: the same 3,000-token prompt takes 85.0 s there, against 4.13 s
with `k_gemm32`. After the 21 Dec f32 tile changes (`256,32,4,4` dense/hc-up/down, `256,16,8,2` gate|up to 768 slots,
token-group skip on for the 256-thread tiles, row-aligned k-starts): `q4e` `pf_bench read --len 8192 --chunk 4096`
**859.2 tok/s** against 720.0 before (+19.3 %); `bench --chunk 2048` 991 tok/s for 40 layers against 806. The layer
checks are unchanged: `val2` bit-identical for Q4_K, Q5_K, Q6_K, Q6_KX, IQ3_S and IQ4_XS; `pf_bench bench` rel within
5e-5-3.5e-4; KL against the f16 reference median 1.3e-3, max 5.9e-3, argmax the same on 4 of 4, greedy 16 tokens the
same in 4 of 4 prompts (the full 38,862-token read was not re-run on the P5000s).

**Opt-in DP4A prompt products (`Q4E_PF_DP4A=1`, off).** The sm_61 build has an optional lossy DP4A path for the 32-token
prompt tiles (`k_gemm32_dp4a`, `engine-q4e/src/q4e_pf.cuh`; the default f32 path is untouched). The activations are
quantized once per 32 values to int8 with an f32 scale and sum (`q8_1`), the weights are decoded to packed int8 words in
shared memory with their per-16 scales (and Q4_K/Q5_K offsets), and each 16-value half is accumulated in int32 with
`__dp4a` and folded in f32; Q8_0, Q4_K, Q5_K, Q6_K/Q6_KX, IQ3_S and IQ4_XS are handled, and all 20 DP4A kernels are
`STACK:0`. `Q4E_PF_DP4A=1` covers Dense8, HcUp, MoeGU and MoeDown; `=2` leaves Dense8 and HcUp on f32 and applies DP4A
to the experts only. With exact-q8 activations every production 32-slot shape and type agrees with the f32 path to
max rel 1.9e-6 (MoeGU Q4_K/IQ4_XS/Q6_KX bit-identical); with random activations a product's relative error is
3.1e-3-4.2e-3. On the P5000s: `pf_bench read --len 8192 --chunk 4096` **1184.6 tok/s** with `=1` against 865.2 f32
(+36.9 %), and **951.2** with `=2`; `bench --chunk 2048` 40 layers **1457 tok/s** against 1033 (+41 %), router top-8
0 of 16384 picks different. The loss is real: `pf_bench bench` layer relative errors rise from 2e-4-3.6e-4 to
0.8-1.3 %; on the four short `pf_bench kl` prompts against the windows, `=1` gives KL median 2.70e-2 / max 7.34e-2
(against 1.29e-3 / 5.86e-3 for f32), argmax the same in 4 of 4, greedy 16 tokens the same in 2 of 4; `=2` gives
median 2.24e-2 / max 5.25e-2, greedy 16 tokens the same in 4 of 4. On the 9 prompts of 26 to 3,000 tokens, `=1` gives
16 of 16 greedy tokens identical to the f32 chunk path in all 9 (the 26-token prompt uses the windows in both builds;
the 8 chunk prompts match 16/16). Both values are off by default; the exact f32 path stays the default.

**Correctness.** The chunk path against the windows on the same inputs, layer by layer: every dense and expert product
agrees to `rel` 5e-5-3.5e-4, and the router's top-8 is the same 4,096 of 4,096. End to end on the 9 prompts (26 to 3,000
tokens): the 26-token prompt (read by the windows in both builds) is bit for bit identical; of the 8 prompts that take the
chunk path, the first token is the same on 7, and 16 greedy tokens match on 5 (15 on a sixth, 5 on a seventh, 0 on the
eighth, where the reference's top two logits are 0.005 apart). KL against the f16 path: median 0.0065, max 0.031. Against
the unchanged window kernels the f32 read is at least as close as the release's own chunk path: median KL 0.0059, max 0.044,
6 of 9 greedy sequences the same, against 0.010 / 0.10 and 5 of 9 for the f16 chunk path. The windows and decode graphs are
the P100's kernels and bits.

## Settings

| Variable | Default (profile) | What |
|---|---|---|
| `--batch N` | 4 | conversations at once (1: one at a time) |
| `--conversation-cache-mib M` | unset (4000 a card) | q4e's conversation cache is the park pool: M above 0 sets its budget a card (the templates pass 0, "leave it alone"; `Q4E_PARK_MIB=0` is how parking is turned off). `Q4E_PARK_MIB` wins when both are set, said once; the INFO line prints the budget in force |
| `Q4E_SLOT_CTX` | 16384 (32768,8192) | positions of each extra slot: one size for all, or a list from slot 1 on (the last for the rest), each a multiple of 256 |
| `Q4E_SLOT_SPARE` | 2048 | positions a conversation moving out of slot 0 (or a prompt read in an extra slot) should find free beyond its own; the smallest such slot is taken |
| `Q4E_SLOT_FULL` | hold | `end`: a conversation that fills its extra slot ends its reply (`length`), as before 10 Dec, instead of going on in slot 0 |
| `Q4E_READ_SLICE_MS` | 1500 | a prompt read in slot 0's chunks lets the writing conversations in the extra slots take windows after this much reading |
| `Q4E_READ_TURN_MS` | 500 | how long they take each time (0: the read runs alone, as before 12 Dec) |
| `Q4E_READ_PARK` | 1 | 0: a prompt for an extra slot (slot 0's conversation too long to move) is always read by the windows, as before 10 Dec, never through slot 0's chunks |
| `Q4E_BATCH_DRAFTS_SAMPLED` | 1 | 0: sampled conversations in the slots take no drafts, as before 10 Dec |
| `Q4E_KV_KEEP_TIER_MIB` | 2000 (1400) | card memory left beside K/V with two tiers (the chunked read's) |
| `Q4E_KV_MIN_CACHE` | 65536 (20480) | the least positions of slot 0's cache on the cards; fewer extra slots if they would make it smaller |
| `Q4E_PARK_MIB` | 4000 | page-locked host memory a card for parked conversations (0: none; ~15 KB a token a card). Full: compacted when the room is there in pieces, else a parked conversation's older forms go first, then the oldest |
| `Q4E_TABLES_RAM` | 1 | PLE's table (~11 GB) copied into the engine's own RAM at load; 0: read from the model file's mapping |
| `Q4E_TABLES_PIN` | 0 (M40: 1) | 1: that copy is page-locked, so the kernel cannot swap it out when RAM runs short ([below](#parked-conversations)); the same bits |
| `Q4E_PARK_MIN` | 256 | shorter conversations are not parked |
| `Q4E_PARK_PROMPT_MAX` | 32768 | prompts of up to this many positions are parked as read |
| `Q4E_PICK_TOP` | 1 | (22 Dec) 0: a sampled or biased pick reads its whole row of logits on the host, as before, instead of the cards' candidates ([below](#sampled-replies-and-a-smaller-reader-22-dec-2026)); the same tokens |
| `Q4E_FIX_DRAFTS` | 1 | (22 Dec) 0: after a sampled token other than the row's greedy one the MTP layer's pair is not read again with it, as before; the same tokens |
| `Q4E_DFLASH2` | none | a DFlash 2 drafter's Q8_0 GGUF beside the MTP layer (P100 build; [below](#sampled-replies-and-a-smaller-reader-22-dec-2026)): not recommended for this engine as it is |
| `Q4E_BATCH_DRAFTS` | 1 | 0: one token a conversation a window, no drafts |
| `Q4E_EXTRA_GGUF` | none | one more GGUF, for the tensors the model lacks (ggml-org's MTP layer, above) |
| `Q4E_BATCH_CHAIN_MS` | 1.5 | the plan's price of an MTP chain step |
| `Q4E_BATCH_PROF` | 0 | 1: each window of several conversations, its plan and ms, on stderr |
| `Q4E_CTX` | `--max-context` | positions of K/V (a multiple of 256) |
| `Q4E_KV_KEEP_MIB` | 1500 | card memory left beside K/V when every position fits on the cards |
| `Q4E_KV_CACHE` | as fits | at most this many positions on the cards (tests) |
| `Q4E_OFF=q6x` | no pad | Q6_K experts padded to 224 bytes a superblock as before 12 Dec (the same bits; default `T_Q6_KX`: no pad, ~0.4 GB a card less in UD-Q5_K_XL) |
| `Q4E_CKP_LOAD=0` | at load | the recurrent states' checkpoint (~33 MB a card) taken at the first prompt read's end, as before 13 Dec (issue #56: on a card the K/V and the slots had filled, that allocation failed) |
| `Q4E_MEMLOG=1` | off | the cards' free memory after a prompt read and after its checkpoint, on stderr |
| `CUDA_MODULE_LOADING` | `EAGER` | q4e sets `EAGER` unless the environment says otherwise: every kernel's code (~40 MB a card) is on the cards before the K/V cache takes what is left, not loaded during the first prompt read |
| `Q4E_CKP_EVERY` | 65536 | positions between host checkpoints of a read |
| `Q4E_PF_CHUNK` | by free memory | the read's chunk (4096 / 3072 / 2048; 2048 with `--batch` above 1) |
| `Q4E_PF_DP4A` | 0 (off) | 1: the sm_61 build's 32-token prompt products (Dense8, HcUp, MoeGU, MoeDown) on int8 activations (q8 per 32) and native DP4A, **lossy** against the f32 path; 2: only MoeGU/MoeDown, Dense8/HcUp stay f32. Read 8192 in 4096-chunks: 865 → 1185 tok/s (`=1`) or 951 (`=2`); `=1` gives KL median 2.7e-2 against the windows on four short prompts, `=2` 2.2e-2; 16 greedy tokens identical to f32 chunks on all 9 long/short test prompts (`=1`). Only the sm_61 build has it |
| `Q4E_DRAFT_MIN_P` | 0.6 | the MTP draft gate |
| `Q4E_XCHG=host` | P2P (checked) | exchanges through pinned host memory (for cards without P2P, e.g. passed through to a VM). Since 11 Dec (#49) the chunked read's copies between the cards take the host path too, and since 13 Dec the MTP layer stays folded into the window there too (the fold's argmax rows go through mapped host memory): the same bits. `Q4E_XCHG=p2p`: card to card even where the check finds it slower than host memory |
| `Q4E_P2P_PROBE=0` | probe | skips both P2P checks: the child process's (below) and the in-process test (#49), where with peer access reported 1 MiB goes each way by copy and by a kernel's stores, and on a mismatch (an IOMMU translating DMA without `iommu=pt` delivers zeros with no CUDA error) the engine exchanges through host memory and says so in the log |
| `Q4E_P2P_CHECK=0` | check | skips only the child process's check (13 Dec). Before the engine touches CUDA it forks a process that turns peer access on, runs the 1 MiB test and a ping-pong between the cards card to card and through mapped host memory, each with a time limit. A CUDA error, a crash, a hang (`Q4E_P2P_TIMEOUT`, 45 s), zeros or stores that never arrive leave the engine on host memory with the reason in the log, instead of ending or hanging the load; P2P that works but takes over 1.25x host memory's round trip and 1 us more goes through host memory too. `Q4E_P2P_FAKE=crash\|hang\|zeros\|slow` acts out a failure (tests). Our two P100: ~2-4 s more at load |

Every switch below keeps every bit: the same tokens and logits as with all of them off. The one exception is `Q4E_PF_G3`, which says so.

The read's switches. The engine leaves each one **off unless its variable is set**; the two shipped configs set them, so a
profile written by hand has to name them itself (`Q4E_PF_HCSPLIT` alone is 9 % of the 36k read; #64, #68):

| Variable | Without it | Both configs | What |
|---|---|---|---|
| `Q4E_PF_HCSPLIT=1` | 0 (off) | 1 | the read's hyper-connection mixers: each card over its own half of a chunk's rows (the 36k read +9 %) |
| `Q4E_PF_TSKIP=1` | 0 (off) | 1 | the read's experts: token groups of a tile that hold no slot leave the products out (+1.5 %). On P5000's f32 256-thread tiles on by default (`Q4E_PF_TSKIP=0` turns it off) |
| `Q4E_PF_GDNSIDE=2` | 0 (off) | 2 | the read's GDN recurrence on a stream of its own, beside the next half's work (+0.6 %) |
| `Q4E_SELR=2` | 0 (off) | 2 | QSA's one-block selection reads a token's scores once (`1`); `2` also selects in three radix passes of 12, 12 and 8 bits into one histogram (`k_idx_selq`: 40 → 23 µs a layer at 36k) |
| `Q4E_PF_QSA2=1` | 0 (`k_pf_qsap`) | 1 | (16 Dec) the read's QSA attention as `k_pf_qsa2`: 64 threads a block, q in registers, whole K / V rows through shared memory as f32, the parts of `k_pf_qsa` bit for bit (P100 at ~36k: 4.78 µs a token against `k_pf_qsap`'s 7.10; the 36k read −2.0 %, 137k −1.7 %) |
| `Q4E_PF_G3=0` | 7 (on) | – | (23 Dec, P100 only) the read's products as before, through `k_gemm`. Bits: 1 the dense Q8_0 matrices, 2 the mixers' up, 4 the experts through `k_gemm3`. Its last bits differ from `k_gemm`'s, the quality does not ([below](#a-faster-product-for-reading-23-dec-2026)) |
| `Q4E_PF_CHUNK=4096` | 4096 / 3072 / 2048 by the free memory, 2048 with extra slots | one-chat config only | the read's chunk. Since 22 Dec a reader of 4096 takes less memory than one of 2048 did ([below](#sampled-replies-and-a-smaller-reader-22-dec-2026)): worth trying with extra slots too |

On by default in the engine since 8 Dec (`Q4E_OFF=name` turns one off; `Q4E_ON=name` turns on the ones not listed here):

| Switch | Since | What |
|---|---|---|
| `scorep` | 7 Dec | QSA's block scores in the windows with the next tile of keys in flight (4.8-6.6x faster kernel; 137k −1.1 ms a window) |
| `kvrows` | 7 Dec | past the cards' K/V cache, the attention reads its rows straight from the fill's list |
| `selfast` | 7 Dec | QSA's deep selection writes its list from a bitmap instead of sorting it (137k −0.14 ms a window) |
| `i1` | 7 Dec | the indexer's q and k as one BF16 projection and one norm / RoPE launch in the long windows; the BF16 weights (the indexer's, PLE's) read in their own type by the chunked read too, so their F32 copies are gone: ~109 MB a card more for the K/V cache (a 36k window −1.8 %, 137k −1.6 %) |
| `a3cs` | 7 Dec | the attention's combine stages its blocks' maxima and sums first (`k_w_attn3c`: 10.9 → 7.3 µs a layer at 36k) |
| `msel`, `mscore` | 8 Dec | the same selection and scores in the windows of several conversations (a 36k conversation's window beside a short one 3.6-4.7 % shorter) |
| `nosync` | 8 Dec | the server's commit does not wait for the cards when it needs nothing back |
| `dwave` | 8 Dec | the experts' down product in one wave from 7 rows on (a window of 8 −1 %) |
| `rbf` | 8 Dec | the router's weights read as the BF16 they are: the GGUF stores them as F32 with every low half 0 (checked at load, else F32), 1 MB a layer instead of 2 (windows of 1 / 2 / 4 rows −0.08 / −0.12 / −0.11 ms) |
| `gq8w` | 8 Dec | the windows' dense Q8 products in blocks of 16 warps from 3 rows on: a window's x left room for one block of 8 warps an SM at 4 rows, too few to hide the loads; a row is still one warp's (windows of 3 / 4 / 5 rows −0.17 / −0.25 / −0.40 ms; with `rbf` fresh writing +1.7 %) |
| `a3p` | 8 Dec | the windows' attention loads its next tile's K / V rows while it sums the current one |

`Q4E_PF_QSAP=0` turns off the read's counterpart of `a3p` (`k_pf_qsap`, on since 8 Dec: the 36k read −2 %, 137k −1.8 %).
`Q4E_PF_QSA2=1` (above, in both configs since 16 Dec) takes the place of both; without it the engine runs `k_pf_qsap` as before.
`bench/mb_qsa2.cu` times the three and checks every part they write (P100 at ~36k: `k_pf_qsa` 7.82, `k_pf_qsap` 7.10,
`k_pf_qsa2` 4.78 µs a token). The thread layout follows `k_qsa_attend_c` in JahadTK's
[Project Neo](https://github.com/JahadTK/Project-Neo) (`attnc.cu`, MIT).
`Q4E_NUMA=1` puts each card's host memory (the K/V tier, the raw keys, the parked conversations) on the card's own NUMA node,
an alternative to `run.sh`'s `numactl --interleave=all` (the same speed on our board).

`Q4E_MTP_BLOB=file` reads the MTP layer's bytes (`blk.40.*`, one run of the first shard) from that file instead of the GGUF: a
way to try Qwen's MTP update of 7 Dec on a first shard of the release before it without rewriting it (`setup.sh` updates the
file itself, see [The MTP update of 7 Dec](#the-mtp-update-of-7-dec)).

`engine-q4e/DEPTH.md` describes where a window's time goes at depth and the switches for the indexer. `engine-q4e/bench/`
has the microbenchmarks that time the new kernels against the old ones and check every word they write (`mb_score.cu`,
`mb_sel.cu`, `mb_a3c.cu`, `mb_a3p.cu`, `mb_qsa2.cu`).

### A higher power limit while reading (16 Dec 2026)

A long prompt read is bound by its products, and at 125 W a P100 runs them at about 1,139 MHz: the limit, not the work, sets the
clock. At 185 W it runs at 1,328 MHz, the card's top, and 250 W gives nothing more. Writing is bound by memory and gains little
from more power. `Q4E_READ_POWER=W[:MIN]` raises the power limit to W watts while a prompt of MIN tokens or more (default 8192)
is read, and puts back the limit it found 2 s after the last long read ends (reads in a row keep it up):

- The limit to go back to is read from `nvidia-smi` (the first card's) when a raised stretch begins; `Q4E_READ_POWER_BASE`
  (default 125) if that gives nothing. A limit already at W or above is left alone.
- The command is `Q4E_READ_POWER_CMD W`, by default `sudo -n nvidia-smi -pl`, which sets every NVIDIA card in the machine
  (`sudo -n nvidia-smi -i 0,1 -pl` for two of them). It runs on a thread of its own, so a read never waits for it. It needs
  sudo without a password for `nvidia-smi`, for example a file `/etc/sudoers.d/nvidia-smi` (made with `visudo -f`) holding
  `youruser ALL=(root) NOPASSWD: /usr/bin/nvidia-smi`. If the command fails, the read goes on at the old limit and the log says
  `(the command failed)`.
- While the limit is up, the limit to go back to is kept in `/dev/shm/q4e-read-power-<uid>`. An engine killed during a read,
  or in the 2 s after it, leaves the cards at W and that file behind; the next start sets the limit in the file again.
- The cards compute the same at any limit: with both switches on, 16 short prompts and a 36k prompt gave the same logits, bit
  for bit, as with both off.
- Off unless the profile's `"env"` has it: `"Q4E_READ_POWER": "185"`. The cards draw up to ~195 W each while they read, so
  the power supply and the cooling must take that.

Through Strata's server, the configs `setup.sh` writes (17 Dec 2026, 36k prompt read at once, tok/s; the cards at 125 W
between reads):

| | Reading 36k | Writing right after it | Fresh writing |
|---|---:|---:|---:|
| Four-chat config | 1,761 | 127.7 | 156.4 |
| Four-chat config, `Q4E_READ_POWER=185` + `Q4E_PF_QSA2=1` | **2,076** | 129.3 | 156.3 |
| One-chat config | 1,857 | 129.6 | 156.3 |
| One-chat config, `Q4E_READ_POWER=185` + `Q4E_PF_QSA2=1` | **2,239** | 131.1 | 156.2 |

On 16 Dec the same read in our own four-chat config (chunks of 2048) went 1,771 → 2,053 tok/s with `Q4E_READ_POWER=185` alone,
2,065 at 250 W, and 2,078 with `Q4E_PF_QSA2=1` as well.

### Two-socket boards

On a board with two CPUs each card hangs off one socket and its memory (here card 0 on node 0, card 1 on node 1). Started
on one node only, the engine's host memory (K/V tier, token tables, parked conversations, the model's page cache) filled
that node while the other stayed free; the kernel then evicted the page cache and swapped, and writing scattered by up to
20 % from run to run. `run.sh` therefore starts the server under `numactl --interleave=all` when the machine has more than
one NUMA node and `numactl` is installed (`SCREAM_NUMA=0`: as before). Install it with `apt install numactl`.

Tests that run on the cards: `Q4E_MULTI=n` with `--prompts` decodes n prompts together and writes their tokens, to compare
with the same prompts alone; `Q4E_MBENCH=5;3,2;2,2,2,2` times windows of those layouts (rows a conversation).

### Sampled replies and a smaller reader (22 Dec 2026)

Three changes that keep every token, and a drafter that did not pay.

**Sampled picks from the cards.** A sampled token (temperature above 0, what chat apps and agents send) or one with a
`logit_bias` used to bring its whole row of 248,320 logits to the host, add the bias there and search it for the 64 best: about
0.8 ms a token. Now one launch a window sorts every row's blocks on the cards, the request's bias added there, and the host
merges the short lists (`src/q4e_top.cuh`). Penalties move the ids they can move on the host, over the same candidates.

**The right draft after a sampled token.** The MTP layer runs right behind a window and drafts what follows each row's greedy
token. When the sampler took another token, a conversation in a batch slot went on without a draft, and a conversation alone
checked drafts that followed the wrong token: slower, never wrong. The layer now reads that pair again with the real token.

**A reader in less memory.** The prompt reader's scratch buffers were live side by side though its phases run one after the
other. They now share one pool a card: 4096-token chunks take 0.72 GB a card with the MTP layer's cache, where 2048-token
chunks took 0.82. Beside extra slots, `Q4E_PF_CHUNK=4096` left room for one slot before; now our three slots stay.

Through Strata's server, 125 W a card, one request at a time, seeded, 500 tokens each (the mean of a coding and a story
prompt), three slots at 768k. All 15 sampled and greedy texts were the same as the engine's before, letter for letter:

| tok/s | before | chunks of 2048 | chunks of 4096 |
|---|---:|---:|---:|
| temperature 0.7, top-p 0.95 | 121.9 | **141.5** | 139.2 |
| the same with top-k 20 and a presence penalty | 119.0 | **138.6** | 136.6 |
| temperature 0.3 with a `logit_bias` of 65,929 ids | 129.1 | **149.6** | 142.8 |
| greedy | 159.9 | 159.3 | 159.3 |
| reading 36,406 tokens | 1,787 | 1,787 | **1,884** |
| greedy, `bench.py`'s fresh prompts | 156.1 | 155.4 | 153.4 |

Short prompts, a 36k and a 137k read give the same logits and tokens bit for bit at every chunk size; pictures, parked
conversations and three facts hidden in a 147,585-token document came back the same.

**DFlash 2, off.** `Q4E_DFLASH2=<gguf>` loads the DFlash 2 drafter beside the MTP layer (`src/q4e_d2.cu`, after Keoian's port
for the split engine, [QWEN4-35B.md](QWEN4-35B.md#a-dflash-2-drafter-beside-the-mtp-layer-fnx_dflash2-off-by-default); the
Q8_0 GGUF named there). Its FFN is split between the cards (233 MB a card) and a block of up to 7 drafts takes ~2.5 ms. The replies
stay the same, but this engine's MTP rounds are already cheap: code at temperature 0 to 0.3 is written 3-4 % faster, everything else
1-3 % slower. It is here for whoever wants to take it further; `Q4E_D2_STATS=1` prints a reply's blocks.

### A faster product for reading (23 Dec 2026)

At 125 W a P100 reads at the speed its power limit allows, so what counts is products a joule. `k_gemm3` (`src/q4e_g3.cuh`,
brought back from [engine-mg](../engine-mg/README.md), where it had come from this engine's `k_gemm`) does the read's f16
products with fewer instructions around them:

- **Short decoders.** A quantized value stays where it is in its byte: read as an f16 it is a tiny number (a subnormal), and
  one fused multiply-add with a larger scale makes the weight. Every matrix is checked against the decoders' range while it
  loads; one that does not fit keeps `k_gemm` (Q3_K and IQ types always do).
- **Bigger tiles for the big matrices.** 128 rows x 128 tokens a block instead of 64 x 64: half the memory reads a product.
  Only where a matrix gives every SM three tiles or more; 64 big tiles on 56 SMs leave the card half idle.
- **Register banks.** `build.sh` runs engine-mg's `tools/sassfix.py` on this kernel after ptxas (the same instructions, other
  register numbers, read back and compared): +2.5 %. `Q4E_SASSFIX=0` builds without it.
- The sparse attention's and the block scores' operands now lie in different register banks: 3 % off that kernel, the same bits.

125 W a card, chunks of 4096, one chat:

| Prompt | Before | **Now** |
|---|---:|---:|
| 3,999 tokens | 1,904 tok/s | **2,105** |
| 8,200 tokens | 1,876 | **2,045** |
| 36,391 tokens | 1,985 | **2,119** |
| 137,446 tokens | 1,864 | **2,040** |
| 36,406 tokens, through the server, three slots at 768k | 1,904 | **2,060** |
| 102,686 tokens, the same | 1,871 | **2,011** |
| 36,406 tokens, `profile-one.json` (before: 17 Dec) | 1,857 | **2,067** |
| 36,406 tokens, `profile.json`, four chats (before: 17 Dec), chunks of 2,048 | 1,761 | **1,917** |

With the opt-in `Q4E_READ_POWER=185` (185 W a card while a prompt of 8,192+ tokens is read, 125 W otherwise), the same bits:

| Prompt | Before | **Now** |
|---|---:|---:|
| 36,406 tokens, through the server, three slots at 768k | 2,252 tok/s | **2,406** |
| 137,446 tokens | 2,204 | **2,365** |

The switch itself had a gap, now closed: a long read that began in the ~0.3 s in which the limit was going back (2.0-2.3 s after
the last long read) ran at the base limit to its end, and an engine told to stop in that moment did not end.

The sums' last bits change, the quality does not. Against the exact read in windows (`Q4E_PF=0`), 64 pieces of 700 tokens: KL
median 0.0013 (before 0.0030), mean 0.0066 (0.0076), the same most likely token in 62 of 64 (63). All 120 codes hidden in two
documents of 103k and 112k tokens came back, as before. Four long prompts (2.5k-14k) against the
same exact read: mean KL 0.046, before 0.082. Chunks of 2048 and 4096 give the same bits at 13 lengths from 33 to 137,446 tokens.
`Q4E_PF_G3=0` gives the old bits.

Writing runs the same code as before. The 12 fresh test replies average 153.0 tok/s (before 155.6): some are worded differently after
the new read, and one that wrote at 184 is now another text at 163. Sampled replies went from 140.4 to 143.6.

## Parked conversations

A conversation the engine is not reading now goes to host memory instead of being read again. Before a prompt read writes
over a slot's conversation, the slot's state is copied to a pool of page-locked RAM — a card's worth
(`Q4E_PARK_MIB`, default 4000 a card, made at the first park: page-locking each one's own took ~125 ms of its ~130) — and
a prompt that starts with all of a parked conversation's tokens brings it back instead of reading it. Conversations
shorter than `Q4E_PARK_MIN` (256) are not parked; prompts of up to `Q4E_PARK_PROMPT_MAX` positions (32768) are parked as
read, at their checkpoint, so the same prompt sent again reads only its last token. When no gap fits, the pool is
compacted if the room is there in all; when it is not, a conversation's older forms go first, then the oldest, whatever
its size (since 11 Dec: "Two agents' long conversations parked" above; before, the pool was first fit, oldest out). What a
conversation costs parked is about 1.8 GB a card per 120k positions, so the default holds roughly two interleaved
conversations' worth.

Three things the knobs do not say:

- **Page-locked, so the budget has a wall below free RAM.** The pool is allocated once and never given back, so raising
  `Q4E_PARK_MIB` trades against every other pinned allocation, not against the page cache. At 24000-30000 a card
  (~48-60 GB pinned on a 125 GB host, with the K/V tier and the token tables beside it) fresh reads over ~90k positions
  then failed outright: `out of memory at cudaMalloc` for the checkpoint a read's last chunk allocates on the cards. Two
  interleaved conversations of ~140k positions each fit in 8000-12000 a card; one conversation's worth fits in the
  default 4000.
- **The pool can push PLE's table into swap** (ggppdk, [#82](https://github.com/Megla123/Scream-P100/issues/82)). The table
  is ~11 GB of ordinary memory unless `Q4E_TABLES_PIN=1`, and a prompt reads random rows of it for every token. On two P100
  with 93 GiB of RAM, `--conversation-cache-mib 8192` (16 GiB page-locked) left 5.8 GB of the table in swap: a 54,051-token
  prompt read at 1,445 tok/s, against 1,719 with 4096 and nothing swapped. Writing looked normal, and nothing was logged. To
  check, look at `VmSwap` in `/proc/<pid>/status` of the running `q4e`. If it is more than a few hundred MB, make the pool
  smaller, or set `Q4E_TABLES_PIN=1` if the RAM holds both.
- **Oldest-first takes the largest first.** A 288k-token conversation, the oldest and the largest in a full pool (63
  entries, 10.5 GB a card), was the first to go — and the next turn read it from scratch, 183 s, although the host had
  tens of GB free (measured before 11 Dec; older forms of the conversation being parked now go before it, but past them
  the oldest still goes first). The pool's size is the main lever: a conversation that must not be thrown out has to
  stay within reach of one of the cards' slots.

### Swapped, not thrown out (17 Dec 2026)

Three Hermes agents with conversations of 330-390k tokens each and a pool of 12000 MiB a card: two parked conversations fit, and
slot 0 holds the third. But slot 0's conversation was parked before the next one came out of the pool, so for that moment the
pool had to hold all three, and each turn's parking threw out the conversation the turn after it needed. In three days of our
server's log that was 420 prompts of up to 368k tokens read again whole: 9.7 hours of reading.

- **The swap:** when parking slot 0's conversation the usual way would throw out another conversation (not an older form of
  it), the parked conversation the prompt goes on from comes in in its place. Its host rows go to the far end of slot 0's host
  arrays first (they hold `--max-context` positions, and the two conversations fit side by side when their positions add up to
  that or fewer), its card parts to plain memory; it leaves the pool, slot 0's conversation is parked in the room that leaves,
  and its rows move to the arrays' start. The same bytes as bringing it back the usual way. `Q4E_PARK_SWAP=0` turns it off.
- **Parks that never cost another conversation:** a prompt parked as read, and a dead branch (slot 0's conversation when the
  next prompt shares 90 % or more of it: a turn cut at the thinking budget and sent again with a wrap-up, a tool call written
  again) throw out only older forms of themselves. Before, the dead branch of one agent threw out the other agent's
  conversation. `Q4E_PARK_PROMPT_EVICT=1`: as before.

`bench/two_agents.py` (two agents, 8 turns each, one at a time, greedy), through Strata's server, 125 W, our four-chat config:

| Pool a card | Prompt tokens read again | The 16 calls | Replies |
|---|---:|---:|---|
| 6000 MiB (nothing thrown out), before | 133,018 | 151.7 s | the reference |
| 6000 MiB, now | 133,018 | 152.1 s | the same, 16 of 16 |
| 1200 MiB, before | 362,964 | 259.2 s | |
| 1200 MiB, now (10 swaps) | **145,585** | **148.3 s** | the same in every call that kept as much |

## Pictures

The profile runs Strata's picture encoder (`strata-vision`, Unsloth's `mmproj-F16.gguf`, on the CPU) as for `strata-split-2`;
`setup.sh --engine q4e` downloads the projector and builds the encoder unless `--no-pictures`. The engine takes `GENI` /
`BGENI` (`--vision`): a picture's rows replace the input vectors of its image-pad tokens, PLE reads its cells as the image token,
and attention and QSA's indexer rotate by the picture's three-part positions (time, height, width: Qwen's interleaved M-RoPE,
sections 11 / 11 / 10). Each conversation slot keeps its pictures' positions, so a conversation with pictures may move between
slots or be parked and come back. Text without pictures runs the same values as before (the same bits).

Checked on 7 Dec 2026 (125 W, the 768k profile): the 12 picture requests of PR #26's test (a receipt, shapes, a chart with and
without reasoning, two pictures in one request, a follow-up question, a 1920 x 1080 screenshot, a tool call from it, a dense
1600 x 900 card, a picture inside 170,000 characters of text) all answered right, as with `strata-split-2`; 6 of the 12 answers
are the same to the character, the others part after a few tokens, as text does between the two engines. Picture requests
sent at the same time as others (moved into a slot while writing, read beside another conversation) answered the same as alone.

## Titan Xp (sm_61, 12 GB cards)

`ARCH=sm_61 bash engine-q4e/build.sh` builds q4e for two Titan Xp 12 GB (GP102) and ggml-org's GGUF
([above](#ggml-orgs-gguf)). That build defines `Q4E_TITAN`, and everything in this section sits behind `#ifdef Q4E_TITAN`:
the default build compiles the same sources as without it (`unifdef -UQ4E_TITAN` on `q4e.cu`, `q4e_pf.cuh` and
`q4e_pf_read.cuh` gives them back byte for byte). Checked on one machine only: an X79 board, Xeon E5-2697 v2 (AVX, no AVX2),
64 GB DDR3, 2 × Titan Xp on PCIe 3.0 x16 (P2P works), driver 580, CUDA 12.9.

- **12 GB instead of 16.** The Q6_K down experts (20 layers of the file it was made with; none of the 40 main layers in
  ggml-org's Q4_K_M as of 22 Dec, [#64](https://github.com/Megla123/Scream-P100/issues/64)) become Q5_K at load, with a port of llama.cpp's
  `quantize_row_q5_K_ref` (MIT): 480 MiB less a card, a largest per-layer error of 1.8-3.9 % of max |w| (`Q4E_KEEP_Q6K=1`
  keeps Q6_K). `Q4E_SNAP_T`: GDN snapshots only for draft windows up to that size; `Q4E_GRAPH_T`: exact graphs only up to
  that size (larger windows run their parts directly since [#75](https://github.com/Megla123/Scream-P100/pull/75)); the
  reader's K/V staging in segments of 16,384 positions (32 MiB instead of 128; `-DQ4E_QSA_SEG` through
  `Q4E_NVFLAGS`); the two-tier K/V threshold follows `Q4E_PF_CHUNK`; `Q4E_NO_MTP_LAYER=1` loads no MTP layer.
- **The prompt read in f32.** GP102 runs FP16 arithmetic at 1/64 of the f32 rate, and the f16 product read prompts at
  40 tokens/s. `k_gemm32` is the same tiled product with the weights decoded to f32 and FFMA, its shared memory in two planes of
  float4 within sm_61's 48 KB: 810-860 tokens/s. `Q4E_PF32=0` goes back to the f16 product, `Q4E_PF32_MOE=1` takes 16-slot
  expert tiles (+3 %), `Q4E_PF_CFG` picks the dense tile shape. First-token KL against reading the same prompts through the
  decode windows (6 prompts): 0.025, the f16 reader's 0.030.

The 64k server on 2 × 12 GB (Strata 0.2.29's server, one chat at a time):

```
Q4E_EXTRA_GGUF=/path/to/mtp-Qwen4-35B-A3B-Q4_K_M.gguf
Q4E_PF=1 Q4E_PF_CHUNK=512 Q4E_PF_TSKIP=1 Q4E_PF32_MOE=1     # 1,024-token chunks do not fit
Q4E_KV_CACHE=6144 Q4E_KV_KEEP_MIB=300 Q4E_KV_KEEP_TIER_MIB=300 Q4E_SNAP_T=5 Q4E_GRAPH_T=4
--native Qwen4-35B-A3B-Q4_K_M.gguf --mtp nextn --draft-vocab draft_vocab_latin.bin --max-context 65536 --spec 3
--conversation-cache-mib 0
```

Measured on 11 Dec 2026 (q4e) and 8-9 Dec (the others), same cards and same GGUF, through Strata 0.2.29's server
(llama-server for llama.cpp), thinking off. Writing: median of six 400-token answers. Energy: CPU package (RAPL) plus both
cards while writing. Reading: a 17,699-token prompt with a word hidden in it, found by every engine. Coding: twelve Python
exercises with unit tests, two rounds, temperature 0.2.

| engine (MTP drafting where it has it) | writing, tokens/s | J/token | reading, tokens/s | coding |
|---|---|---|---|---|
| llama.cpp b12974 | 45.2 | 6.9 | 1,150 | 21/24 |
| llama.cpp b12974, MTP | 53.0 | 6.4 | 912 | 20/24 |
| Strata 0.2.29, MTP | 81.6 | 4.7 | 1,212 | 21/24 |
| **q4e, `ARCH=sm_61`, MTP 3** | **121.8** | **3.2** | 840 | 20/24 |

Limits: no pictures (the 24 GB cards below do take them); prompts read slower than llama.cpp (1,150 tokens/s) and Strata (1,212) on the same cards; Titan Xp
only (a GTX 1080 Ti's 11 GB will most likely not fit); 64k of context (K/V past 6,144 positions in host memory; 128k does not
fit, the MTP layer's K/V stays on the cards); Pascal stops at driver 580 and CUDA 12.9.

## Tesla P40 (sm_61, 24 GB cards)

`ARCH=sm_61 bash engine-q4e/build.sh` runs q4e on two **Tesla P40 24 GB** — GP102, the Titan Xp's die with twice the
memory. The build defines `Q4E_TITAN` exactly as for the Titan Xp, and nothing behind `#ifdef Q4E_TITAN` had to change:
on 24 GB the parts written for 12 GB simply are not needed. Checked on one machine, 15-17 Dec 2026: a Proxmox VM, Xeon
E5-2697 v4, 8 cores, 192 GiB RAM, one NUMA node, the two cards vfio-passthrough, driver 580.196.11, built in
`nvidia/cuda:12.6.1-devel-ubuntu24.04` with gcc 13, cards limited to 200 W. Unsloth's UD-Q4_K_XL, the file the main
profiles use (not ggml-org's GGUF); the engine reports 22,906 MiB usable per card.

- **Nothing is down-quantised.** `Q4E_KEEP_Q6K=1` keeps the Q6_K down experts: 790 MiB more a card than the Titan
  profile, and 3,131 MiB per card are still free with the four-chat config below.
- **The read in 4,096-token chunks** instead of 512. `Q4E_PF32_MOE=1`, `Q4E_PF_TSKIP=1`, `Q4E_PF_HCSPLIT=1` and
  `Q4E_PF_GDNSIDE=2` as in the Titan section; `k_gemm32` is what makes the read fast on GP102. 8,192 is about 1 % more
  than 4,096.
- **`Q4E_PF_QSA2=1` pays here too.** It is in the two shipped configs since 17 Dec, but it is not a code default
  (`q4e_pf.cuh` reads the variable), so a hand-written profile has to name it. Rebuilt against `d1fbd26f` on 17 Dec:
  a 140,043-token read 125.7 s = 1,115 tok/s against 129.5 s = 1,080 with it off, a 36,710-token read 31.64 s =
  1,160 tok/s against 32.70 s with the previous binary — about 3 %, the same direction as upstream's −2.0 % at 36k.
  Decode and every token identical (coding ladder 12/12).
- **`Q4E_READ_POWER` is a no-op on these cards.** The code leaves a limit that is already at or above the requested
  watts alone (`q4e_pf_read.cuh`), and ours are capped at 200 W, so there is nothing to raise. Upstream's gain
  (1,724 -> 2,000 tok/s at 36k on a P100 at 125 W) needs headroom these cards do not have.
- **No K/V cap.** `Q4E_KV_CACHE`, `Q4E_KV_KEEP_MIB` and `Q4E_KV_KEEP_TIER_MIB` are not set: K/V for all 131,072
  positions sits on the cards, and the warm load is 21.5 s rather than 118.9 s.
- **Context is free up to 384k.** 131,072, 262,144 and 393,216 positions measure the same in every probe. 786,432 is
  where it stops fitting: the log then reads `K/V for 786432 positions: in host memory, a cache of 682708 on the
  cards`, only 132 MiB per card is left, and RAM goes from ~112 GiB to ~131 GiB. Writing is unchanged (112.9 against
  113.2), so 768k works — there is just nothing left on the cards for anything else.
- **Pictures work.** `--vision`, `strata-vision` on the CPU, Unsloth's `mmproj-F16.gguf`: four probes (read text off a
  picture, count shapes, read a bar chart, read an invoice) answered right, 6.2-9.7 s for a 640x480 image. So the "no
  pictures" in the Titan limits is the 12 GB build, not the arch — we have no Titan cards to check. The projector has
  to be the one for this model: a projector from another model answers every picture request with `bad embeddings file
  (expected strata-vision records of width 2048)`.
- **P2P is not there, and the engine does not need it.** The cards are passthrough into a VM, so `peer_probe` reports
  "the cards report no peer access" in 0.1 s on its own and the sums go through pinned host memory. Nothing has to be
  set. "Two cards that can reach each other (P2P)" in "Build and run" is not a requirement on a machine like this one.

The four-chat server on 2 x 24 GB (Strata 0.2.32-cuda12, `serve.server --engine strata`, the binary built with
`ARCH=sm_61`: 24,956,040 B, sha256 `036fafe49dab0908873e1e970365b53184677b5af619ec5a9a4bd2c8322f7fdb`, from `d1fbd26f`
on 17 Dec; the 16 Dec build off `64a73ef` is 24,888,600 B, sha256 `fae139c1a0692fe4265b050e498f5b1212b168a34ceae20f54df8324d0e0aee6`,
and behaves the same apart from the read rate above). It is statically
linked against the CUDA runtime — `ldd` shows only libc, libstdc++, libm and libgcc_s — so the container needs the
driver and nothing else):

```
Q4E_KEEP_Q6K=1 Q4E_PF=1 Q4E_PF_CHUNK=4096 Q4E_PF_TSKIP=1 Q4E_PF32_MOE=1 Q4E_PF_HCSPLIT=1
Q4E_PF_GDNSIDE=2 Q4E_SELR=2 Q4E_PF_QSA2=1 Q4E_SLOT_CTX=32768,8192,8192 Q4E_PARK_PROMPT_MAX=131072
--native Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --mtp nextn --draft-vocab draft_vocab_sl.bin
--max-context 393216 --spec 2 --lookup 15 --batch 4 --conversation-cache-mib 16384 --vision
```

That is `profile/qwen4-35b-q4e-p40-384k.template.json`, in the same template form as the others (`setup.sh` has no
`--template` option, so the config is written directly):

```
python3 profile/fill_profile.py --models /data/qwen4-35b/models --model qwen4_35b --engine q4e --mtp nextn \
  --tokenizer /data/qwen4-35b/prep/tokenizer \
  --vision-exe /data/qwen4-35b/strata-v0.2.9/build-vision/bin/strata-vision \
  --template profile/qwen4-35b-q4e-p40-384k.template.json --out /data/qwen4-35b/profile-p40.json
```

Measured 16 Dec 2026, temperature 0, the engine's own numbers from `q4e.log`. The first column is the Titan run block
above on these same cards and the same GGUF:

| | 64k, the Titan caps | 128k, retuned | 384k, four slots, `--spec 2` |
|---|---:|---:|---:|
| warm load | 118.9 s | 21.5 s | 30.7 s |
| free a card when serving | 10,523 MiB | 7,143 MiB | 3,131 MiB |
| K/V | 6,144 positions cached, the rest in host memory | all 131,072 on the cards | all 393,216 on the cards |
| writing, one chat | 101.1 tok/s (`bench.py --tests fresh`) | 113.2 tok/s (the engine's log line, a 1,500-token answer) | **117.9** tok/s, same measure |
| writing, four chats at once | - | - | **151.3** tok/s in all four together |
| reading, a cold 12k prompt | 727 tok/s | 1,133 tok/s | 1,076 tok/s (11.15 s wall) |
| RAM | ~23 GiB | ~23 GiB | ~49.6 GiB |
| energy | - | - | 1.19 J/token (idle 108 W, mean 241.5 W while writing) |

Writing does not fall off with depth (900-token answers): 110.4 tok/s at 1,000 positions, 106.5 at 8,000, 108.8 at
32,000, 104.9 at 131,072, 103.7 at 262,144. `--spec 2` is the better spec here: 117.9 against 113.2 at `--spec 3`
(133.1 against 138.3 at `--spec 4`, wall-clock). The Titan section uses `--spec 3`, so which spec is best depends on
the card. `--batch 2` instead of 4 gives 124.0 with four chats and 3,269 MiB free per card.

Coding, `bench/coding/` run exactly as written (reasoning effort low, temperature 0), 16 Dec 2026: **40 of the 45
functions** (37 of the 41 in English; missed `mediana`, `rotacija`, `tabela`, `slug`, `diff`), **25 of the 26 edits**
(14 of the 15 English; only `sekunde_en` failed; no `oldString` was ever refused), **16 of the 16 English questions**,
the four open prompts clean. 41,303 tokens in the two runs, 115.3 and 162.9 tok/s. These are not comparable to
docs/GUIDE.md's 41/41 and 15/15 — that is `strata-split-2` on P100 cards — but they are the same tasks and the same
runner, and they are the first `bench/coding` numbers we have seen for q4e.

Two things worth knowing before running one for a week:

- `restart: unless-stopped` brings the server back when the engine dies inside the container (serving again in about a
  minute), but not after `docker kill`: exit 137 and the container stays down.
- A prompt longer than `Q4E_PARK_PROMPT_MAX` (32,768 by default) is read again in full on the next turn even when the
  conversation is parked: `prompt 100882 = 0 reused + 100882 read`, 92 s. At 131,072 the next turn reuses 100,032 of
  the 100,033 positions and takes 1.23 s.

## Two Tesla M40 24 GB (sm_52)

`ARCH=sm_52 bash engine-q4e/build.sh` builds q4e for two **Tesla M40 24 GB** (Maxwell, 2015). Maxwell has no f16
arithmetic, so:

- **The prompt is read in f32.** An sm_52 build is always a `Q4E_TITAN` build, as for the Titan Xp, so the prompt's
  products are f32 (`k_gemm32`). The f16 prompt kernels are compiled but never run.
- **`__hfma2` comes from `src/q4e_sm52.cuh`.** CUDA 12.x emulates `__hadd2`, `__hmul2` and `__hsub2` on sm_52 but not
  `__hfma2`. The header adds it the same way: two f32 FMAs, each rounded to f16 once. plutext's report of q4e on two
  M40s used the same shim (#64).
- **Answers are the P100's at rounding level, not bit for bit:** the M40 multiplies in f32 where the P100 rounds f16
  products. Within the M40 build, the MTP drafts, `Q4E_PF_QSA2` and the chunked read keep their bits.
- **CUDA 12.x is required.** CUDA 13 dropped Maxwell.

Two fixes came from the M40:

- **Parking on Maxwell.** Registered host memory (`Q4E_NUMA=1`) has a different address on an M40 card than on the host.
  Parking a conversation copied QSA's raw keys from the card's address, and the engine ended at the second conversation.
  Host code now reaches mapped buffers through their host address. On Pascal the two addresses are the same, and nothing
  changes there.
- **`Q4E_TABLES_PIN=1`** page-locks PLE's 10.7 GB table. On a 30 GB server, the model's 36 GB read at load filled the page
  cache, and the kernel swapped the table out. A 36k read then waited on the swap and took 94-158 s; pinned, it took
  45.1 s, with the same bits.

`profile/qwen4-35b-q4e-m40-512k.template.json` is the config we ran. It fills like the P40 one above
(`fill_profile.py ... --template profile/qwen4-35b-q4e-m40-512k.template.json`):

- UD-Q4_K_XL at 512k, three conversations at once (`--batch 3`, slots of 53,248 and 8,192), every K/V row on the cards,
  `--spec 2`;
- `Q4E_KEEP_Q6K=1`, without which the Titan build lowers the Q6_K down experts to Q5_K for 12 GB cards;
- plutext's read switches: `Q4E_PF_CHUNK=8192`, `Q4E_PF_MBT=64`, `Q4E_PF_HCSPLIT=1`, `Q4E_PF_GDNSIDE=2`, `Q4E_SELR=2`;
- `Q4E_PF_QSA2=1`, which keeps the same bits on the M40;
- `Q4E_NUMA=1` and `Q4E_TABLES_PIN=1`;
- for 30 GB of RAM: a 2,000 MiB parking pool a card, checkpoints every 16,384 positions and no conversation cache;
- no `Q4E_READ_POWER`: the cards stay at their 220 W.

Measured on 17 Dec 2026 on our two-M40 server (Xeon Bronze 3106, 30 GiB RAM, cards at 220 W and 1114 MHz, CUDA 12.4,
driver 580), through Strata v0.2.9's server:

| Test | Result |
|---|---:|
| fresh answer | **89.7 tok/s** (79-98) |
| edits (Python / Markdown) | 173 / 178 tok/s |
| reading a 36.4k prompt | **787 tok/s** |
| writing after it | 79 tok/s |

Other results from the same run:

- Three conversations at once answered correctly, and a picture was described correctly.
- RAM peaked at 21.9 GB and the cards used 22.1 GB each.
- While writing, both cards are busy 96-97 % of the time, so the cards limit writing, not the CPU.

### The read's dense products through cuBLAS (opt-in, not the same bits)

On sm_52 `k_gemm32` runs at ~45 % of the f32 peak, and cuBLAS SGEMM at ~77 % (plutext's microbenchmarks, #64). An f32 build
made with `CUBLAS=1` can send the read's dense products to cuBLAS instead:

```bash
ARCH=sm_52 CUBLAS=1 bash engine-q4e/build.sh   # -DQ4E_PF_CUBLAS, links cuBLAS; refused for builds without Q4E_TITAN
Q4E_PF_CUBLAS=1 ...                            # at run time: on (unset or 0: k_gemm32, the same bits as a build without it)
```

- **What changes:** the `dense8()` products in one split with 64 or more tokens. The Q8_0 rows are made f32 in a scratch
  buffer (kept while the next product uses the same matrix), x is made f32, `cublasSgemm` gives `Y = scale W X (+ Y)`, and a
  small kernel applies the token gate. The experts, the hyper-connection mixers, attention and shorter products stay on
  `k_gemm32`. It costs ~190 MiB a card, and the first read after loading ~0.7 s while cuBLAS starts.
- **Not the same bits.** The sums are added in another order: each product matches `k_gemm32` to f32 rounding (rms relative
  difference 2-5e-7), but greedy text parted after 31 of 32 tokens on a 15k prompt and after 22 on a 62k prompt. The first
  token's KL was 0.003-0.01 with the same top token (q4e's own f16 and f32 paths differ by ~0.005). Run to run it is the same.
- **Untested:** a checkpoint re-read with an odd tail length against a straight read. cuBLAS may pick another kernel for
  another shape; chunks of 4096 and 8192 gave the same output.
- `Q4E_PF_CUBLAS=2` runs both ways for the first 60 products and prints the differences, keeping `k_gemm32`'s result.

plutext's two M40s (2 x Xeon E5-2697 v3, one card a socket, no P2P; ggml-org Q4_K_M at 128k, `--spec 2`, the read switches
above and `Q4E_CKP_EVERY=4096`), through Strata's server, one binary:

| 126k-token docx4j prompt | `k_gemm32` | cuBLAS | cuBLAS + `Q4E_PF_QSA2=1` |
|---|---:|---:|---:|
| first read | 167.5 s (752 tok/s) | 148.7 s (847) | **142.5 s (884)** |
| each follow-up (~3.1k read again) | 4.85 s | 4.44 s | **4.28 s** |
| six planted facts, asked twice | 12/12 | 12/12 | 12/12 |

Standalone, a 15.4k read took 19.48 -> 18.0 s and a 62k read 80.7 -> 71.9 s. Writing is unchanged. On the P100 an f16 cuBLAS
GEMM read only 3.5 % faster at a KL of 0.063, so the P100 build has no such switch.

## Limits

- With the four-chat config on 16 GB cards, the extra slots hold 32,768, 8,192 and 8,192 positions. A short prompt that comes
  while a long conversation is writing in slot 0 is read in a free extra slot (a 12,200-token conversation writing, two short
  questions read in 160 ms each and answered alongside it). Two conversations longer than the large extra slot take turns:
  the second one's prompt, or its reply once its slot is full, waits for the first one's reply to end (Strata's server, taught
  by `setup.sh`, retries for up to ~40 minutes, a try a second). A fifth conversation waits for a free slot.
- One conversation writes a little slower than on `strata-split-2` right after a long read (129 against 133 tok/s) and at
  137k of context (116 against 124); everywhere else it is as fast or faster.
- Two cards only.

## Credits

[Strata](https://github.com/Niko1221/Strata)'s server and engine protocol serve q4e; the split engine of
[sFNX](https://github.com/johnfink8/sfnx) and Strata showed what two cards can do together on one layer. llama.cpp is the
reference q4e is checked against.
