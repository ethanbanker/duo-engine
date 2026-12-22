# Where one drafter check's time goes

Model: Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf, both cards, thinking on. Times are per check, averaged over the probe's requests. Between decodes is sampling, the drafting bookkeeping and the server.

| setting | tok/s (thinking) | kept per check | positions checked | big model | drafter (calls) | between decodes | total | one token alone |
|---|---|---|---|---|---|---|---|---|
| no drafter | 22.5 | - | 3.33 | 147.16 ms | 0.0 ms (0.0) | 0.66 ms | 147.82 ms | 43.66 ms |
| drafting 4 (start-glimmer.sh now) | 44.3 | 2.75 | 4.96 | 56.55 ms | 12.07 ms (2.0) | 0.79 ms | 69.41 ms | 92.11 ms |
| drafting 6 | 39.0 | 3.73 | 6.92 | 75.62 ms | 15.89 ms (1.99) | 0.81 ms | 92.32 ms | 71.67 ms |
| drafting 8, patch 0014 on the Radeon | 36.5 | 3.83 | 8.85 | 86.79 ms | 17.87 ms (1.99) | 0.87 ms | 105.53 ms | 87.66 ms |

Big model's decode time by tokens per decode:

- no drafter: 1: 43.66 ms, 2: 270.37 ms, 4: 85.56 ms
- drafting 4 (start-glimmer.sh now): 1: 92.11 ms, 2: 169.76 ms, 3: 117.12 ms, 4: 73.82 ms, 5: 55.35 ms
- drafting 6: 1: 71.67 ms, 2: 239.35 ms, 3: 114.43 ms, 4: 73.68 ms, 5: 117.72 ms, 6: 132.26 ms, 7: 74.35 ms
- drafting 8, patch 0014 on the Radeon: 1: 87.66 ms, 2: 239.5 ms, 3: 113.17 ms, 4: 71.78 ms, 6: 130.01 ms, 7: 142.87 ms, 9: 85.66 ms
