# What a drafter check costs

Model: Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf, 417 weights. Each row is every weight multiplied once, at n positions, on one card as if it held the whole model (ms), and how that compares to one position. A check of 4 drafted tokens is 5 positions.

| card, kernels | n=1 | n=2 | n=3 | n=4 | n=5 | n=6 | n=7 | n=8 | n=9 | n=10 | n=11 | n=12 | n=13 | n=14 | n=15 | n=16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7800 XT, stock | 23.29 (1.00x) | 25.11 (1.08x) | 27.62 (1.19x) | 31.92 (1.37x) | 28.01 (1.20x) | 30.39 (1.30x) | 33.67 (1.45x) | 36.75 (1.58x) | 128.73 (5.53x) | 128.59 (5.52x) | 129.34 (5.55x) | 129.26 (5.55x) | 129.57 (5.56x) | 129.74 (5.57x) | 129.99 (5.58x) | 130.55 (5.61x) |
| 7800 XT, wide |  |  |  |  |  |  |  |  | 40.49 (1.74x) | 44.74 (1.92x) | 49.13 (2.11x) | 53.67 (2.30x) | 60.87 (2.61x) | 83.02 (3.56x) | 64.45 (2.77x) | 74.31 (3.19x) |
| 7800 XT, wide-rows1 |  | 24.99 (1.07x) | 27.95 (1.20x) | 32.08 (1.38x) | 37.82 (1.62x) | 42.68 (1.83x) | 48.75 (2.09x) | 54.8 (2.35x) | 59.52 (2.56x) | 64.23 (2.76x) | 70.23 (3.02x) | 80.07 (3.44x) | 87.79 (3.77x) | 92.18 (3.96x) | 95.83 (4.11x) | 101.3 (4.35x) |
| 7800 XT, wide-rows4 |  | 24.55 (1.05x) | 25.16 (1.08x) | 26.92 (1.16x) | 27.89 (1.20x) | 30.51 (1.31x) | 33.59 (1.44x) | 38.03 (1.63x) | 41.46 (1.78x) | 44.34 (1.90x) | 49.51 (2.13x) | 53.73 (2.31x) | 60.83 (2.61x) | 83.19 (3.57x) | 64.57 (2.77x) | 74.44 (3.20x) |
| 7800 XT, wide-q6dot |  | 25.19 (1.08x) | 27.63 (1.19x) | 31.82 (1.37x) | 27.94 (1.20x) | 32.75 (1.41x) | 36.73 (1.58x) | 39.06 (1.68x) | 43.9 (1.88x) | 48.48 (2.08x) | 49.52 (2.13x) | 53.35 (2.29x) | 60.84 (2.61x) | 82.92 (3.56x) | 64.63 (2.78x) | 74.61 (3.20x) |
| 1080 Ti, stock | 48.16 (1.00x) | 50.15 (1.04x) | 50.81 (1.06x) | 57.03 (1.18x) | 61.77 (1.28x) | 83.31 (1.73x) | 93.98 (1.95x) | 102.47 (2.13x) | 107.66 (2.24x) | 107.62 (2.23x) | 107.85 (2.24x) | 107.75 (2.24x) | 108.04 (2.24x) | 108.11 (2.24x) | 108.4 (2.25x) | 108.39 (2.25x) |

Patch 0014 against the CPU: 36 shapes match, 0 don't.

## Glimmer, both cards, thinking on

| setting | tok/s (thinking) | tok/s (JSON) | kept per check | one check | tool calls | coding task |
|---|---|---|---|---|---|---|
| drafting 4 (start-glimmer.sh now) | 46.1 | 48.1 | 2.75 | 59.7 ms | 8/8 | 11.3 s, passed in 4 steps |
| drafting 6 | 38.7 | 38.5 | 3.73 | 96.4 ms | 8/8 | 11.8 s, passed in 4 steps |
| drafting 8, stock kernels | 19.3 | 17.3 | 3.7 | 191.7 ms | 8/8 | 17.7 s, passed in 4 steps |
| drafting 8, patch 0014 on the Radeon | 36.8 | 36.2 | 3.83 | 104.1 ms | 8/8 | 11.7 s, passed in 4 steps |
| drafting 12, patch 0014 on the Radeon | 33.8 | 30.7 | 3.94 | 116.6 ms | 7/8 | 11.9 s, passed in 4 steps |
