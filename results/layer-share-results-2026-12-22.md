# More of Glimmer's layers on the Radeon

Model: Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf. Only the layer split changes; KV types, the drafter and drafting stay as start-glimmer.sh has them. Estimated turn = reading 2,500 new tokens, thinking held at 600 tokens, a 150-token answer. FULL means the Radeon went past 15360 MiB or into system RAM, so that row can't win and the climb stops there.

| setup | estimated turn | thinking tok/s | kept per check | big model a check | Radeon MiB (in use) | 1080 Ti MiB |
|---|---|---|---|---|---|---|
| start-glimmer.sh as it is | 21.86 s | 47.9 | 2.89 | 56.35 ms | 13804 (15094) | 6780 |
| 77% of the layers on the Radeon, 23% on the 1080 Ti | 27.71 s | 41.3 | 2.76 | 62.28 ms | 14437 (15727) FULL | 6126 |
| start-glimmer.sh again, for the noise | 21.76 s | 48.1 | 2.89 | 56.12 ms | 13780 (15070) | 6780 |

Nothing beat start-glimmer.sh by 2% without filling the Radeon, then again on full turns with no fewer tool calls, so start-glimmer.sh is unchanged.
