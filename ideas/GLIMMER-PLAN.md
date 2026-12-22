# Glimmer 1.5 on one consumer card: the five-hypothesis plan

Ethan's plan (Dec 21, 2026): push Glimmer 1.5 30B (dense) past the memory-speed wall on a single 16-24 GB non-Blackwell card, target 80-140+ tok/s, and find where the time goes before changing kernels.

## What the physics allows

Every check reads all of Glimmer's weights once: about 14.2 GiB at Q4_K_XL. The 7800 XT reads 624 GB/s, and its kernels reached about two thirds of that inside Glimmer on Dec 21. That is about 27 checks a second if every weight sat on the card, and at 3-4.8 tokens kept per check, **80-130 tok/s**. So the target is within physics, but only if the whole model fits on the card with its KV cache and drafter. At 14.2 GiB of weights on a 16 GB card it doesn't quite, which is what H5 is about.

## The hypotheses, checked against the engine's code first

| | Hypothesis | What the code says | What gets measured |
|---|---|---|---|
| H1 | DFlash should condition on the target's hidden features (KV injection) | **Already in place.** llama.cpp's DFlash fuses the target's hidden states and writes them into the drafter's KV cache per layer, from the target's own device buffer. The block size comes from the drafter file, so up to block size - 1 tokens a check. Dec 21, both cards: drafting 4 beat 2-8, and 8 was much worse | Drafting 4 and 8 on the Radeon alone, where checking 9 positions may cost less than on the 1080 Ti |
| H2 | Host work between checks stalls the cards | Not measured before. Patch 0012 (`DUO_GAP_TIMING`) times each decode (waiting until the cards finish) and the gap until the next one starts | The idle gap per step. A test model on a CPU showed 0.4-0.7 ms; at Glimmer's ~45 ms per check that would be about 1-2%, so a rewrite only pays if the gap comes out several ms |
| H3 | Sliding-window layers shouldn't keep the whole context | **Already in place.** Glimmer is 3 sliding-window layers to 1 global (pattern 4, confirmed in llama.cpp's model code). llama.cpp sizes the sliding-window cache at window + batch, never the context, unless `--swa-full` is set, and the engine doesn't set it | KV memory of each layer type at 8K, 16K, 32K and 128K: the sliding-window part should stay flat |
| H4 | Run the drafter on the CPU, at the same time as the check | The drafter's next guess needs the hidden states of the check that just finished, so it can't run during that check; on the CPU it only frees VRAM | Radeon alone with the drafter on the CPU, against the drafter on the Radeon |
| H5 | Mixed precision: fewer bits in the middle FFN layers, full precision where tool calls are fragile | Needs Glimmer's full-precision weights (about 60 GB) and a calibration set to build properly | Not in the baseline: a separate run once the baseline shows how much a smaller model would gain |

## The baseline: `./install.sh glimmer-baseline`

Runs with the engine stopped (it starts it again at the end), about 40-60 minutes:

- both cards with DFlash-2 (today's setup) and without
- the Radeon alone at 32K context: DFlash-2 on, off, drafting 8, and drafting on the CPU
- for each: writing speed with thinking on and on JSON, tokens kept per check, the idle gap, memory per card, the 8-prompt tool-call check, and a real 5-step coding task (read a file, fix two bugs, run the tests) run twice
- KV memory by layer type at 8K to 128K

Results go to `glimmer-baseline-results.md`.

## Baseline results, Dec 21, 2026

| Experiment | GPU | tok/s thinking | tok/s JSON | kept per check | idle gap | VRAM MiB (Radeon / 1080 Ti) | tool calls |
|---|---|---|---|---|---|---|---|
| both cards, DFlash-2 | 7800 XT + 1080 Ti | 45.2 | 49.7 | 3.76 | 0.65 ms (2.4%) | 13718 / 6436 | 8/8 |
| both cards, no drafter | 7800 XT + 1080 Ti | 24.3 | 26.6 | - | 0.46 ms (1.0%) | 12326 / 5575 | 8/8 |
| Radeon alone, DFlash-2 | 7800 XT | 32.2 | 32.2 | 3.79 | 0.62 ms (1.6%) | 16350 | 8/8 |
| Radeon alone, no drafter | 7800 XT | 20.5 | 22.6 | - | 0.58 ms (1.0%) | 14174 | 7/8 |
| Radeon alone, drafting 8 (H1) | 7800 XT | 13.8 | 15.2 | 5.2 | 0.68 ms (0.8%) | 16089 | 8/8 |
| Radeon alone, drafter on CPU (H4) | 7800 XT | 12.8 | 12.3 | 3.69 | 0.58 ms (0.6%) | 14580 | 7/8 |

The 5-step coding task failed in every setup because of a bug in the test, not the model: it ran the tests with `python -I`, which also drops the test's own folder, so `from calc import` failed every time. Fixed Dec 21 (`python -E -s`); each run now keeps a step-by-step trace.

- **H2 is ruled out:** the cards wait at most 2.4% of the time between steps.
- **H3 is confirmed already done:** the sliding-window layers' KV stays at 51.8 MiB from 8K to 128K; only the 13 global layers grow (55 to 884 MiB).
- **H4 is ruled out:** the drafter on the CPU is 2.5x slower than on the Radeon.
- **H1:** drafting 8 keeps 5.2 tokens per check against 3.79, but each check of 9 positions costs so much more that writing is 2.3x slower.
- **Where the time is:** with the drafter, a check of 5 positions takes about 83 ms on both cards, twice the 41 ms of one plain token, though it reads the same weights once. Making a check cost what one token costs would be worth up to about 1.9x, and more with 8 drafted. That is a kernel job, the next step.

## Next: why a check costs twice a token, `./install.sh check-cost`

Drafting 8 means checking 9 positions, and llama.cpp's Vulkan mat-vec kernels, which read each weight once for every position, stop at 8. At 9 the Radeon switches to its tiled matrix kernel, built for long prompts. That cliff fits the drafting-8 result above.

Patch 0014 lets the one-read kernels take up to 16 positions (`DUO_VK_MMV_COLS=16`; off unless set, so nothing changes by default) and lets the kernel test take a model's own weight shapes (`DUO_MMV_SHAPES`). `./install.sh check-cost`:

1. reads every weight shape Glimmer multiplies by from its GGUF
2. checks the wider kernel against the CPU at 1, 5, 8, 9, 12 and 16 positions
3. times the whole model's weights at 1 to 16 positions on each card: llama.cpp's kernels, the wider kernel, and the wider kernel with 1 or 4 q4_K rows per workgroup or q6_K on the integer dot path
4. runs Glimmer on both cards drafting 4 (today), 6, 8, and with the wider kernel 8 and 12: writing speed, kept per check, time per check, tool calls and the coding task

`--kernels-only` stops after step 3. start-glimmer.sh is not changed. Results go to `check-cost-results.md`.

## check-cost results, Dec 21, 2026

Every Glimmer weight (417) multiplied once at n positions, as if one card held the whole model:

| card, kernels | n=1 | n=5 | n=6 | n=8 | n=9 | n=12 | n=16 |
|---|---|---|---|---|---|---|---|
| 7800 XT, llama.cpp's | 23.3 ms | 1.20x | 1.30x | 1.58x | 5.53x | 5.55x | 5.61x |
| 7800 XT, patch 0014 (wide) | | | | | 1.74x | 2.30x | 3.19x |
| 7800 XT, wide, 4 q4_K rows | | 1.20x | 1.31x | 1.63x | 1.78x | 2.31x | 3.20x |
| 1080 Ti, the engine's | 48.2 ms | 1.28x | 1.73x | 2.13x | 2.24x | 2.24x | 2.25x |

Glimmer on both cards, thinking on (kept per check here averages every request of the probe, so compare it only within this table):

| setting | tok/s thinking | tok/s JSON | kept per check | one check | tool calls | coding task |
|---|---|---|---|---|---|---|
| drafting 4 (today) | 46.1 | 48.1 | 2.75 | 59.7 ms | 8/8 | 11.3 s, passed |
| drafting 6 | 38.7 | 38.5 | 3.73 | 96.4 ms | 8/8 | 11.8 s, passed |
| drafting 8 | 19.3 | 17.3 | 3.70 | 191.7 ms | 8/8 | 17.7 s, passed |
| drafting 8, patch 0014 | 36.8 | 36.2 | 3.83 | 104.1 ms | 8/8 | 11.7 s, passed |
| drafting 12, patch 0014 | 33.8 | 30.7 | 3.94 | 116.6 ms | 7/8 | 11.9 s, passed |

- **The Radeon cliff was real:** past 8 positions llama.cpp's Radeon kernels cost 5.5x one position. Patch 0014 cuts that to 1.7-3.2x, matches the CPU on all 36 shapes, and makes drafting 8 1.9x faster. It does not beat drafting 4, so start-glimmer.sh stays as it is (drafting 4 never uses it).
- **At 5 positions the kernels are not the wall:** the weights cost 1.20x (Radeon) and 1.28x (1080 Ti) of one token.
- **The new walls:** DFlash-2 keeps barely more when it drafts more (3.73 at 6, 3.94 at 12). The 1080 Ti jumps from 1.28x at 5 positions to 1.73x at 6, but with its share of the layers the weights explain only about 13 ms of the 37 ms a check grows from drafting 4 to 6 (on paper: 37 ms of weights at 5 positions, 50 ms at 7).
- **Next:** time the pieces of one check (the drafter, the big model, sampling and the rest) at drafting 4, 6 and 8, to find the other 24 ms: `./install.sh check-time`, with patch 0015 splitting the decode timer by context and by tokens per decode.

## check-time results, Dec 21, 2026

| setting | tok/s thinking | big model per check | drafter per check (calls) | between decodes | total per check |
|---|---|---|---|---|---|
| no drafter | 22.5 | 43.7 ms (1 position) | - | 0.7 ms | 44.3 ms |
| drafting 4 (today) | 44.3 | 55.4 ms (5 positions) | 12.1 ms (2) | 0.8 ms | about 68 ms |
| drafting 6 | 39.0 | 74.4 ms (7 positions) | 15.9 ms (2) | 0.8 ms | about 91 ms |
| drafting 8, patch 0014 | 36.5 | 85.7 ms (9 positions) | 17.9 ms (2) | 0.9 ms | about 104 ms |

(The big model's per-check figure here is its decode at the full check size; the table's own "big model" column also averaged in rare short decodes at the start of each reply, which run 100-270 ms each.)

- **Between decodes is not the problem:** under 1 ms per check.
- **From drafting 4 to 6 a check grows about 23 ms:** the weights about 13 ms (on paper, about 9 of it on the 1080 Ti, which jumps from 1.28x at 5 positions to 1.95x at 7), the big model's other work about 6 ms, the drafter about 4 ms.
- **The drafter runs twice per check,** about 6 ms each.
- Drafting 6 keeps about 36% more per check but each check costs about 33% more, so it breaks even. Deeper drafting can only win if the check stops growing so fast.
- **What is left is modest:** a 1080 Ti kernel for 6-8 positions and one drafter call per check instead of two might be worth 10-20% together, a rough estimate. Plain writing is 24 tok/s, the memory-speed wall for these weights, and the drafter already gives about 1.9x on top.

## Next: `./install.sh check-fix`

- **The 1080 Ti at 6-8 positions:** patch 0017 lets each weight type pick its own block shape at each number of positions (`DUO_MMVQ_SHAPE`, Pascal only, off unless set). check-fix times every shape on Glimmer's weights, keeps one only 3% or more ahead of today's, checks it against the CPU, then runs Glimmer drafting 4 and 6 with and without it.
- **The drafter's two calls:** the first takes in the big model's features for the positions just checked, the second drafts the next block. Patch 0015 now times them apart. Merging them into one call means changing how llama.cpp splits a batch (feature rows and tokens together), so it waits until this run shows the first call is worth saving.
- **The drafter's own confidence (from Betelgeuse, Dec 21):** Betelgeuse, an NVIDIA-only (RTX 30-series) llama.cpp fork, gets 5.3-5.7 tokens per check on Glimmer in its own six-turn agent replay on an RTX 3060, against our ~3.8, by letting the drafter propose 7 or 15 tokens by its confidence. Its 150 tok/s figures are short synthetic tasks where 10-16 tokens are kept per check; on that agent replay it reports 45-58 tok/s reasoning, 53-62 total. llama.cpp's `--spec-draft-p-min` cuts a draft at the first token the drafter is less sure of than P; it has been 0 (off) here. check-fix also runs drafting up to 12 with P at 0.3 and 0.6.

## The wide-check hypothesis, Dec 22

A pass reads all 14.2 GB of weights once (about 23 ms on the 7800 XT). On paper the card's math could check about 25 positions in that time, yet today's kernels cost 1.2x at 5 positions, 1.6x at 8 and 3.2x at 16. Why: llama.cpp's mat-vec has a whole workgroup work on the same 4 rows, so for every 4 rows it reads every position's activations again. At 16 positions that re-reading is several times the weights themselves.

Patch 0018 (`DUO_VK_WIDE=2`, off unless set) gives each subgroup its own rows and lets the workgroup's subgroups share one copy of the activations in shared memory, so a workgroup covers 16-32 rows per read of the activations. It matches the CPU for q4_K, q5_K and q6_K at 1-16 positions on 5 workgroup shapes (checked here on a software Vulkan driver, not on the Radeon). `./install.sh check-cost` now times it beside llama.cpp's kernels and patch 0014, then runs Glimmer with the fastest shape at drafting 4, 8 and 12 (12 cut where the drafter is under 0.3 sure), and keeps one only for a 5% win over both runs of today's setup (old script kept as start-glimmer-before-cost.sh).

If a check of 16 positions comes close to the cost of one token, the next step is a tree of DFlash guesses checked in one pass (prior art on data-center GPUs: DDTree, arXiv 2604.12989; CAST, arXiv 2610.00321).

## check-fix results, Dec 21, 2026

- **The 1080 Ti's block shapes:** only Glimmer's q4_K weights run there in this test, and only one shape at one size won (6 positions, 82.7 to 75.5 ms for all q4_K weights). In Glimmer it changed nothing: drafting 4 at 45.8 and 45.4 tok/s, drafting 6 at 40.7 either way. start-glimmer.sh unchanged.
- **The drafter's two calls:** taking in the big model's features costs 1.6 ms a check, drafting 11.0 ms (2.4 and 15.0 ms at drafting 6). Merging the two calls could save at most 1.6 ms, so it is dropped. The drafting call itself, about a sixth of each check, is a target of its own.
- This run predates the confidence-cut runs (`--spec-draft-p-min`), which are now in check-cost.

## check-cost results with patch 0018, Dec 21, 2026 (night)

- **Patch 0018 (shared activations) is slower everywhere:** at 5 positions 1.51-1.79x of one token against llama.cpp's 1.21x, at 16 positions 3.67-8.12x against patch 0014's 3.08x. The theory behind it, that re-reading the activations is what makes wide checks cost, is wrong on the Radeon: its caches serve those re-reads well enough. It stays off (it is only on with `DUO_VK_WIDE`).
- All 216 CPU checks matched, so the numbers are real kernel speeds, not wrong answers.
- **The drafter's confidence cut didn't help:** drafting up to 12 cut under 0.3 sure kept 3.86 per check, against 3.83 for plain drafting 8. DFlash-2 keeps about 3.8 per check however far it drafts.
- Glimmer: drafting 4 45.5 / 45.4 tok/s (today's setup), patch 0014 at 8 39.7, patch 0018 at 4 / 8 / 12 42.5 / 37.2 / 32.0. start-glimmer.sh unchanged.
- **What this means:** the wall is now how many guesses the drafter gets right, not the kernels. Wider checks can only pay if the drafter's extra guesses are right more often. A tree of guesses is the one way to get more right from the same drafter, so the next test measures, from the drafter's own scores in real runs, how many tokens a tree of 8 or 16 guesses would have kept, before building it.

## Next: `./install.sh tree-probe`

Patch 0019 (`DUO_DFLASH_TOPK_LOG`) writes the DFlash-2 drafter's whole guess lattice for every draft: at each position its candidate tokens and, after each candidate, the 4 likeliest next ones. (Dec 22: the first version logged in plain DFlash's code, but Glimmer's drafter is a DFlash-2 model that picks its line through a chain of candidates, so the first run logged nothing.) A tree path's score is the product of its step probabilities, and the analysis also reports the ceiling: tokens kept if every logged branch were checked. tree-probe runs Glimmer drafting 15 ahead on 28 real prompts, the tool-call check and the coding task, rebuilds what the big model actually wrote from the checks, and counts how many tokens a check would have kept with a single line of 4, 6, 8, 12 or 15 guesses, a tree of 4-32 guesses picked best-first by the drafter's probabilities, and a tree that starts from half a line of first choices. The line of 15 has to match what the run's own checks kept, which checks the counting.

### tree-probe result (Dec 21, 11:36 PM, 38 replies, 5,425 checks)

The count checks out: the line of 15 kept 3.44 against the run's own 3.46, and the rebuilt line matched the drafted one 100% of the time. Kept per check: line of 4 2.68, line of 8 3.11, line of 15 3.44; tree of 4 2.77, tree of 8 3.39, tree of 16 3.97, tree of 32 4.28. Checking every branch the drafter logged would keep 5.27 at most. The true next token was among the drafter's 16 first-position candidates 97% of the time.

Verdict: trees don't pay on today's checks. By Dec 21's costs a line of 4 writes about 2.68 tokens per 64 ms (about 42 tok/s) and a tree of 8 about 3.39 per 98 ms (about 35 tok/s). Every extra checked position costs the two cards about 8 ms, while a tree's extra positions add only a few hundredths of a token each. Trees only win if a 16-position check costs close to a 1-position one. Two things set that: the Radeon's mat-vec work grows with positions (int dot per column) and the 1080 Ti (27% of layers, no matrix cores) costs 2.24x at 9+ positions. Even a free check is capped by the drafter: about 5.3 tokens per check.

## Next: `./install.sh check-cm` (patch 0020, Dec 22)

The tree test showed the wall is what each extra checked position costs, not the drafter alone. Today's mat-vec does one dot product per position, so a check's work grows with its positions. Patch 0020 (`DUO_VK_CM=2`) sends q4_K, q5_K and q6_K checks of 2-16 positions to a new kernel on the Radeon's matrix cores (KHR cooperative matrix, 16x16x16, f16 in, f32 sums): each weight is read and unpacked to f16 once, and one matrix multiply covers all 16 positions. Each subgroup of 32 owns 16, 32 or 64 rows (`DUO_VK_CM_ROWS`), 1, 2 or 4 subgroups share a superblock of activations in shared memory (`DUO_VK_CM_SG`). The kernel only runs where the driver offers 16x16x16 f32-sum matrices in waves of 32 (RDNA3 on RADV does); anywhere else the old kernels run.

Checked here: the shader compiles for all three types, the unpacking matches ggml's own q4_K, q5_K and q6_K dequant on random blocks, and with the switch on a device without matrix cores falls back cleanly (12/12 against the CPU on lavapipe). The matrix-core path itself can only be checked on the Radeon, which check-cm does first.

The bet: if 16 positions cost the Radeon close to 1, a 15-guess line (3.44 kept per check against 2.68 at drafting 4) pays even before trees. The 1080 Ti (27% of layers, 2.24x at 9+ positions) stays the limit; check-cm times it beside the Radeon.

### check-cm result (Dec 22, 10:19 AM)

All five workgroup shapes matched the CPU (210/210) with the dispatch proven. The cost is flat in positions as predicted: the q4_K, q5_K and q6_K weights take about 81-87 ms at 2 to 15 positions with the best shape (4x16), against 23.5 ms at 1 position and 24.7-64.3 ms at 2-15 with today's kernels. But the floor is 3.5x a single position, so the kernel loses at every size that matters: Glimmer at drafting 4 fell from 47.3 to 28.4 tok/s, and drafting 8, 12 and 15 with it reached 24.8, 21.9 and 27.0. start-glimmer.sh unchanged. (At 16 positions every shape and today's kernels land at 72-91 ms, which looks like the 16-wide case going down another path; worth a look only if this kernel comes back.)

Why the floor is high: today's 1-position kernel runs near memory speed, so this one is limited by instructions, not memory. It reads weights a byte per lane per load and decodes the scales again for every 64 values, and every unpacked weight goes through shared memory because KHR cooperative matrices can only be loaded from memory.

Why fixing it isn't the next step: even a perfect matrix-core kernel only makes the Radeon's share flat. The rest of a check grows with positions too. The 1080 Ti (27% of layers, no matrix cores) goes from about 13 ms at 1 position to 29 ms at 9-16, the drafter's call from 11.6 ms at drafting 4 to 23.6 ms at drafting 15, and feature ingest from 1.7 to 5.3 ms. With the Radeon's share free, drafting 15 would still cost about 78 ms for 3.78 kept (about 48 tok/s), the same as drafting 4 today. On these two cards longer lines and trees don't pay until the 1080 Ti's share and the drafter also stop growing.

draft-info: the drafter is already q4_0 (1.47 GiB, 5 layers), shares the big model's 202K-token head and has no reduced vocab map. Its call is 11.6 ms of a 61 ms check (19%), far more than reading 1.47 GiB takes, so its cost is in work per position (a 16-position block through the shared head), not its size. That makes draft-tune's draft-vocab and placement rows the ones to watch; the Q3 and Q2 copies can save at most a couple of ms.

### draft-tune result (Dec 22, 10:30 AM)

Nothing won; start-glimmer.sh unchanged (21.77 and 21.74 s estimated turns, 48.0 and 48.2 tok/s thinking, 2.89 kept). The drafter on the 1080 Ti saved 1.5 ms of drafting and 0.8 ms of ingest but kept fewer (2.79) and wrote slower (46.4). Scoring only the first 64K or 32K ids of the shared head saved 2-2.4 ms but kept fell to 2.16 and 2.14: llama.cpp's draft vocab keeps the lowest ids, not the most used tokens, so a reduced vocab only works with a map ranked by how often tokens appear. CUDA graphs tied. So the head is about 2.4 ms of the drafter's 11.5 ms, and the rest is its 5 layers at 16 positions.

Where that leaves Glimmer on these two cards: about 48 tok/s, with each lever left worth single digits. The Radeon now reports 13.7 GiB in use (12.1 with the drafter on the 1080 Ti), so a layer share above 73% may fit now; each tenth of the layers moved off the 1080 Ti should save about 3 ms a check at drafting 4. The larger lever is how many guesses the drafter gets right (2.89 kept now; its lattice allows up to 5.3), which means training it on Hermes' own traffic.

### layer-share result (Dec 22, 10:53 AM)

The Radeon has no room: at 73% the engine's share is 13.8 GiB but the card shows 15.1 GiB in use (the desktop and other programs hold about 1.3 GiB). My note above misread the engine's share as the whole card. At 77% the card reached 15.7 GiB, went past the safe line, and Glimmer slowed from 47.9 to 41.3 tok/s. start-glimmer.sh unchanged at 73%. The only memory left to win is that 1.3 GiB (for example, driving the screen from another card) or a smaller KV cache, which changes the model's numbers.

Where this leaves the hunt on these two cards: kernels, drafter size and placement, draft vocab, CUDA graphs, guess trees, matrix-core checks and the layer split have all been measured, and none beats today's setup (about 48 tok/s thinking, 21.8 s estimated turn). The one lever with real size left is how many of the drafter's guesses are right: 2.89 kept per check now, up to 5.3 in its own lattice.
