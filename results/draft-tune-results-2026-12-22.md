# Shrinking the drafter's 11 ms

Model: Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf. Drafter: dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf (1.47 GiB on disk, 81 tensors, 5 layers)   dominant weight type: q4_0; own lm head: no (shares the big model head); reduced-vocab d2t map: no
Estimated turn = reading 2,500 new tokens, plus thinking held at 600 tokens, plus a 150-token answer. Kept per check and the drafting time come from patch 0015's timer. The big model verifies every guess, so a cheaper drafter can only lose kept tokens.

| setup | estimated turn | thinking tok/s | kept per check | drafting | feature ingest | big model a check | Radeon MiB |
|---|---|---|---|---|---|---|---|
| start-glimmer.sh as it is | 21.77 s | 48.0 | 2.89 | 11.52 ms | 1.69 ms | 56.33 ms | 13718 |
| whole drafter on the 1080 Ti (CUDA0), main model as now | 22.1 s | 46.4 | 2.79 | 10.07 ms | 0.9 ms | 55.62 ms | 12355 |
| diagnostic: whole drafter on the Radeon at a 57% main share (Dec 20: checks 2.6x slower) | 84.55 s | 10.2 | 2.71 | 13.97 ms | 216.62 ms | 57.57 ms | 11536 |
| drafter scores only the first 65,536 tokens of the shared head | 23.75 s | 42.1 | 2.16 | 9.47 ms | 1.62 ms | 55.98 ms | 13718 |
| drafter scores only the first 32,768 tokens of the shared head | 23.79 s | 41.9 | 2.14 | 9.12 ms | 1.65 ms | 55.85 ms | 13718 |
| CUDA graphs on the 1080 Ti (patch 0013) | 21.79 s | 48.1 | 2.89 | 11.43 ms | 1.71 ms | 56.17 ms | 13718 |
| start-glimmer.sh again, for the noise | 21.74 s | 48.2 | 2.89 | 11.33 ms | 1.69 ms | 56.12 ms | 13718 |

Draft-vocab log line seen in: draft-vocab-64k, draft-vocab-32k

Nothing beat start-glimmer.sh by 2% on the estimated turn and then on full turns, so start-glimmer.sh is unchanged.
