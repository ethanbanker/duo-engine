# The Radeon's matrix-core check (patch 0020)

Model: Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf, its 417 q4_K, q5_K and q6_K weights. Each row is every one of those weights multiplied once at n positions, on one card as if it held them all (ms), and how that compares to one position today. A check of 15 drafted tokens is 16 positions.

| card, kernels | n=1 | n=2 | n=3 | n=4 | n=5 | n=6 | n=7 | n=8 | n=9 | n=10 | n=11 | n=12 | n=13 | n=14 | n=15 | n=16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7800 XT, today | 23.53 (1.00x) | 24.71 (1.05x) | 27.66 (1.18x) | 31.61 (1.34x) | 27.74 (1.18x) | 30.37 (1.29x) | 33.61 (1.43x) | 36.85 (1.57x) | 41.16 (1.75x) | 44.87 (1.91x) | 49.26 (2.09x) | 53.59 (2.28x) | 60.52 (2.57x) | 82.89 (3.52x) | 64.25 (2.73x) | 74.19 (3.15x) |
| 7800 XT, cm-4x32 |  | 84.42 (3.59x) | 85.4 (3.63x) | 85.3 (3.63x) | 85.49 (3.63x) | 85.79 (3.65x) | 86.06 (3.66x) | 86.04 (3.66x) | 86.63 (3.68x) | 86.46 (3.67x) | 87.09 (3.70x) | 86.89 (3.69x) | 87.25 (3.71x) | 87.5 (3.72x) | 87.75 (3.73x) | 74.49 (3.17x) |
| 7800 XT, cm-4x16 |  | 80.42 (3.42x) | 81.05 (3.44x) | 81.3 (3.46x) | 81.92 (3.48x) | 82.13 (3.49x) | 82.19 (3.49x) | 82.29 (3.50x) | 82.58 (3.51x) | 82.46 (3.50x) | 83.77 (3.56x) | 82.76 (3.52x) | 83.05 (3.53x) | 83.17 (3.53x) | 83.38 (3.54x) | 72.51 (3.08x) |
| 7800 XT, cm-2x32 |  | 92.16 (3.92x) | 92.77 (3.94x) | 93.28 (3.96x) | 93.68 (3.98x) | 93.79 (3.99x) | 94.15 (4.00x) | 94.17 (4.00x) | 94.68 (4.02x) | 94.43 (4.01x) | 94.57 (4.02x) | 94.46 (4.01x) | 94.78 (4.03x) | 95.09 (4.04x) | 94.86 (4.03x) | 73.98 (3.14x) |
| 7800 XT, cm-2x64 |  | 112.02 (4.76x) | 114.95 (4.89x) | 112.71 (4.79x) | 114.06 (4.85x) | 112.92 (4.80x) | 113.16 (4.81x) | 113.76 (4.83x) | 113.94 (4.84x) | 114.6 (4.87x) | 115.3 (4.90x) | 114.3 (4.86x) | 116.02 (4.93x) | 114.5 (4.87x) | 114.45 (4.86x) | 91.46 (3.89x) |
| 7800 XT, cm-1x32 |  | 130.71 (5.56x) | 131.65 (5.59x) | 132.43 (5.63x) | 132.22 (5.62x) | 132.36 (5.63x) | 132.64 (5.64x) | 148.01 (6.29x) | 138.46 (5.88x) | 139.01 (5.91x) | 135.06 (5.74x) | 133.44 (5.67x) | 134.84 (5.73x) | 134.72 (5.73x) | 134.91 (5.73x) | 88.47 (3.76x) |
| 1080 Ti, today | 48.15 (1.00x) | 50.14 (1.04x) | 50.79 (1.05x) | 56.92 (1.18x) | 61.69 (1.28x) | 82.87 (1.72x) | 93.58 (1.94x) | 102.35 (2.13x) | 107.34 (2.23x) | 107.3 (2.23x) | 107.61 (2.23x) | 107.75 (2.24x) | 107.81 (2.24x) | 108.05 (2.24x) | 108.02 (2.24x) | 108.01 (2.24x) |

Patch 0020 against the CPU: 210 shape checks match, 0 don't. A shape counts only with patch 0021's dispatch line, a clean exit, and an OK for every shape and width asked for.

## Glimmer, both cards, thinking on

| setting | tok/s (thinking) | tok/s (JSON) | kept per check | one check | tool calls | coding task |
|---|---|---|---|---|---|---|
| drafting 4 (start-glimmer.sh now) | 47.3 | 48.2 | 2.89 | 61.1 ms | 8/8 | 11.5 s, passed |
| drafting 4, patch 0020 (cm-4x16) | 28.4 | 26.4 | 2.74 | 96.5 ms | 7/8 | 17.4 s, passed |
| drafting 8, patch 0020 (cm-4x16) | 24.8 | 26.0 | 3.72 | 150.0 ms | 8/8 | 14.5 s, passed |
| drafting 12, patch 0020 (cm-4x16) | 21.9 | 26.3 | 3.79 | 173.1 ms | 7/8 | 14.2 s, passed |
| drafting 15, patch 0020 (cm-4x16) | 27.0 | 25.2 | 3.78 | 140.0 ms | 7/8 | 12.1 s, passed |
| drafting 4 (start-glimmer.sh) again, for the noise | 43.6 | 47.3 | 2.89 | 66.3 ms | 8/8 | 13.2 s, passed |
- drafting 4 (start-glimmer.sh now): big model 57.13 ms, drafting 11.6 ms, feature ingest 1.72 ms a check
- drafting 4, patch 0020 (cm-4x16): big model 97.35 ms, drafting 11.78 ms, feature ingest 1.76 ms a check
- drafting 8, patch 0020 (cm-4x16): big model 120.5 ms, drafting 16.18 ms, feature ingest 2.32 ms a check
- drafting 12, patch 0020 (cm-4x16): big model 126.93 ms, drafting 22.11 ms, feature ingest 3.26 ms a check
- drafting 15, patch 0020 (cm-4x16): big model 110.96 ms, drafting 23.59 ms, feature ingest 5.27 ms a check
- drafting 4 (start-glimmer.sh) again, for the noise: big model 57.29 ms, drafting 15.16 ms, feature ingest 2.51 ms a check

Nothing beat drafting 4 by 5% on both of its runs (with the matrix-core kernel proven dispatched), so start-glimmer.sh is unchanged.
