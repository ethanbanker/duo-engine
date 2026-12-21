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

The 5-step coding task failed in every setup, today's included, which points at the test rather than the model; it is being checked.

- **H2 is ruled out:** the cards wait at most 2.4% of the time between steps.
- **H3 is confirmed already done:** the sliding-window layers' KV stays at 51.8 MiB from 8K to 128K; only the 13 global layers grow (55 to 884 MiB).
- **H4 is ruled out:** the drafter on the CPU is 2.5x slower than on the Radeon.
- **H1:** drafting 8 keeps 5.2 tokens per check against 3.79, but each check of 9 positions costs so much more that writing is 2.3x slower.
- **Where the time is:** with the drafter, a check of 5 positions takes about 83 ms on both cards, twice the 41 ms of one plain token, though it reads the same weights once. Making a check cost what one token costs would be worth up to about 1.9x, and more with 8 drafted. That is a kernel job, the next step.
