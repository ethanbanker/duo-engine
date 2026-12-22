# The 1080 Ti's block shapes for drafter checks

Model: Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf. Each weight type's Glimmer weights on the 1080 Ti at 2-8 positions, llama.cpp's block shape against the fastest other one (ms for all weights of that type).

| type | positions | llama.cpp's | fastest other | kept |
|---|---|---|---|---|
| q4_K | 2 | 47.053 ms | 47.138 ms (shape 14) | no |
| q4_K | 3 | 47.513 ms | 47.599 ms (shape 14) | no |
| q4_K | 4 | 53.659 ms | 53.967 ms (shape 14) | no |
| q4_K | 5 | 58.566 ms | 59.08 ms (shape 14) | no |
| q4_K | 6 | 82.661 ms | 75.513 ms (shape 15) | yes |
| q4_K | 7 | 93.382 ms | 94.215 ms (shape 14) | no |
| q4_K | 8 | 101.526 ms | 102.477 ms (shape 14) | no |

## Glimmer, both cards, thinking on

| setting | tok/s (thinking) | tok/s (JSON) | kept per check | big model per check | drafter: features + drafting | tool calls | coding task |
|---|---|---|---|---|---|---|---|
| start-glimmer.sh (drafting 4) | 45.8 | 48.2 | 2.75 | 52.36 ms (5 positions) | 1.6 + 11.01 ms | 8/8 | 11.0 s, passed |
| drafting 4, the 1080 Ti's new block shapes | 45.4 | 48.2 | 2.75 | 52.61 ms (5 positions) | 1.67 + 11.13 ms | 8/8 | 11.2 s, passed |
| drafting 6 | 40.7 | 40.2 | 3.73 | 68.56 ms (7 positions) | 2.45 + 15.02 ms | 8/8 | 11.6 s, passed |
| drafting 6, the 1080 Ti's new block shapes | 40.7 | 40.5 | 3.73 | 68.46 ms (7 positions) | 2.39 + 14.93 ms | 8/8 | 11.7 s, passed |
| start-glimmer.sh again, for the noise | 45.9 | 48.2 | 2.75 | 52.33 ms (5 positions) | 1.65 + 10.92 ms | 8/8 | 11.1 s, passed |

Nothing beat start-glimmer.sh by 5% on both of its runs, so start-glimmer.sh is unchanged.
