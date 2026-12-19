# Inkling 2 Mini on Quadro P5000 16 GB

`ink2` runs on one or two **Quadro P5000 16 GB** (Pascal GP104, sm_61). The sources are the same as the P100 build; only
the compile target changes (`build.sh --p5000`). One card uses the one-card build, which places the most used experts in
VRAM and the rest in page-locked RAM behind an on-card cache, as on one P100. Two cards use the default two-card build:
the whole model fits in VRAM and both cards work on every layer, as on two P100s.

The same `--p5000` build option covers the main split engine (`bash build.sh --p5000`, `build-p5000/`); its numbers,
switches and f32 paths are in [GUIDE.md](GUIDE.md#two-quadro-p5000-16-gb).

```bash
bash engine-inkling2/build.sh --p5000
bash engine-inkling2/setup.sh /data/inkling2 --no-pictures
INK2_CARDS=1 bash engine-inkling2/run.sh /data/inkling2 57344   # one card, build/ink2_1c
bash engine-inkling2/run.sh /data/inkling2 57344                # two cards, build/ink2_v1
python3 engine-inkling2/tools/bench.py http://127.0.0.1:8080
```

Two P5000s: no `INK2_CARDS`, `build/ink2_v1`; at CTX 57344 each card keeps 7.36 GiB of experts in VRAM and nothing in
RAM. `INK2_LOSSY=1` is wired to the one-card build: `run.sh` exports its requantization only with `INK2_CARDS=1`. The
build is sm_61 only: it does not mix with P100 (sm_60) or M40 (sm_52) builds, and such cards are separate builds.

## Speed

Measured by mdh-technics on Quadro P5000 16 GB cards (driver 580.196.07, CUDA 12.0, `HOST_CXX=g++-12`), temperature 0,
through the API with `tools/bench.py` at CTX 57344, with each run's server started fresh. 57344 is the context the
benchmark's own fixtures need today: the edit prompt is the current 47,019-token `serve/ink2_server.py`, and the read is
the current 53,203-token `docs/GUIDE.md`. The desktop was running, so Xorg and GNOME were using about 0.8 GiB of VRAM; a
headless run leaves that much more for experts. Under load the cards ran at 1733 MHz, peaked at 186 W (their cap is
180 W) and 73 / 86 °C, and kept their PCIe links at Gen3 x16 (they idle at Gen1).

### One card

| | Exact | Lossy (`INK2_LOSSY=1`) |
|---|---:|---:|
| Fresh writing | 30.6 tok/s | 34.0 tok/s |
| The edit | 38.2 tok/s | 45.1 tok/s |
| 53,203-token read / writing after it | 246.3 / 22.6 tok/s | 253.1 / 24.9 tok/s |
| Experts in VRAM / RAM | 8.80 / 5.92 GiB | 8.80 / 4.02 GiB |
| Ready in (engine load) | 22.3 s | 32.2 s |
| VRAM used by the engine | 14.62 GiB | 14.62 GiB |

The engine's 14.62 GiB plus the desktop's ~0.8 GiB made `nvidia-smi` show 16,117 MiB of the card's 16,384 MiB in use. The
lossy build spends ~10 s more at load requantizing the last four layers' experts, keeps the same VRAM, and takes 1.9 GiB of
experts out of RAM.

For comparison, the one-P100 table in [INKLING2.md](INKLING2.md#one-p100-ink2_1c-23-nov) (exact, CTX 40960) has 49.2 tok/s
fresh writing, 78.8 on the edit, and 380 tok/s reading a 34,699-token prompt, 40.0 writing after it; lossy there is 54.3 /
95.0 / 398 / 45.0. The P5000 has 288 GB/s and 20 SMs against the P100's 732 GB/s and 56 SMs, and no fast f16 arithmetic.
Its fresh writing is 62 % of the P100's; the read here is a deeper 53.2k prompt, so compare it with that in mind.

### Two cards

| | Exact |
|---|---:|
| Fresh writing | 53.9 tok/s |
| The edit | 81.7 tok/s |
| 53,203-token read / writing after it | 489.7 / 43.0 tok/s |
| Experts in VRAM | 7.36 + 7.36 GiB, none in RAM |
| Ready in (engine load) | 11.9 s (33.7 s on the first load) |
| VRAM used by the engine | 12.22 GiB a card |

Each card keeps all 128 experts of every layer in VRAM, its half of each expert's width, 7.36 GiB; the 12.22 GiB a card
also holds the drafter, both KV caches, the layers and scratch. The edit ran at 81.5-81.8 tok/s in eight of nine runs
(79.2 once). The read numbers are single cold reads (474 and 490 tok/s). The first bench run right after a load wrote 20 %
slower on the short fresh prompts (42.9) than the two repeats (53.6 and 53.9), while the edit stayed the same. On two
cards `INK2_LOSSY=1` has no effect: `run.sh` sets the requantization only with `INK2_CARDS=1`. Under load both cards
peaked at 186 W and 1733 MHz, one of them at 86 °C.

Against one P5000 the second card nearly doubles the edit and the read (+114 % and +99 %), and gives +76 % on fresh
writing. The whole model fits in VRAM, so no expert crosses PCIe; the gain is smallest on fresh writing.

### Opt-in DP4A dense Q8S GEMVs (`INK2_DP4A=1`, off)

The dense Q8S GEMVs (`k_gemv8_t1w`, `k_gemv8_t1`, `k_gemv8_t1TT`/`k_gemv8_t1T` and the fused `k_gemv8_p1`/`k_gemv8_pT`)
can quantize each lane's 16 activations to int8 with an f32 scale and dot them against the int8 weights with native sm_61
DP4A (`INK2_DP4A=1`; default off, lossy against the f32 activations). The P100's sm_60 build keeps the f32 branch. On the
P5000s these GEMVs are memory-bandwidth bound (`k_gemv8_t1w` microbenchmark: 220 GB/s of 288, 1.02x with DP4A; 128-token
CLI generation 46.0 -> 46.8 tok/s), so the speed-up is small. On four real prompts the last-row KL against the f32 build is
4.1e-4 to 3.5e-3 (median 7.4e-4), argmax the same in 4 of 4, greedy 32 tokens the same in 3 of 4 (the fourth changes a word
after the first token); on a random-token prompt KL reaches 3.5e-2, inside the q8_1 range llama.cpp shows against f32 (0 to
0.04, 0.014 average, [INKLING2.md](INKLING2.md#quality)). Leave off unless a lossy Q8S path is wanted.

## Notes

- **CUDA 12.x is required:** CUDA 13 dropped Pascal (sm_61). The build picks `g++-12` for CUDA 12.0-12.3 automatically;
  set `HOST_CXX` to override it.
- **VRAM:** the P5000's 16 GB is the same budget as the one-card P100. With the desktop using close to 1 GiB, the engine
  places fewer experts in VRAM and reads more over PCIe. Stop the graphical session for the cleanest benchmark, or leave
  it running and let `cudaMemGetInfo` choose.
- **Context:** the one-card defaults (`INK2_1C_CACHE_MB=1536`, `INK2_1C_MARGIN_MB=150`, `INK2_1C_SHARE=1`,
  `INK2_1C_SCRATCH_MB=0`) are the same as on the one-card P100. `INK2_LOSSY=1` requantizes the last four layers' Q8 experts
  to NVFP4, saving about 2 GiB of RAM and changing the output.
- **Two P5000s:** build once with `--p5000`; run without `INK2_CARDS=1`. The whole model stays in VRAM (7.36 GiB of
  experts a card at CTX 57344, none in RAM) and both cards work on every layer, as on two P100s. `run.sh` wires
  `INK2_LOSSY=1` only to the one-card build.
- **Q8S local-memory spills:** the by-value `Segs`/`SegsT` parameters used to put a 100-byte copy in local memory on the
  P5000 build (`STACK:104`); `seg_store`/`seg_storeT` now select their segment with static indices. All `k_gemv8*`
  kernels report `STACK:0` except three register-pressure instantiations (`k_gemv8_t1TT<15,1>`, `k_gemv8_t1TT<4,0>`,
  `k_gemv8_pT<6,0>`) with a single 4-byte spill (`STACK:8`); `cuobjdump -res-usage`. The sums and segment choice are
  unchanged (prompt-6 and DP4A-prompt-15 dumps bit-identical before/after `seg_storeT`).
