# What a tree of DFlash guesses would keep

Model: Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf, both cards, thinking on, temperature 0. 38 replies, 5425 checks scored. Each check's kept tokens include the big model's own token. The run drafted 15 ahead; its own checks kept 3.46 on average, which the 15-long line below should match. The drafter offers 16 candidates per position; the true next token was among them 97% of the time, and the rebuilt line matched what it drafted 100% of the time. Checking every likely branch it logged would keep 5.27 at most.

| guesses checked | as a single line | as a tree, best guesses first | as a tree, half a line of first choices then the best others |
|---|---|---|---|
| 4 | 2.68 | 2.77 | 2.77 |
| 6 | 2.94 | - | - |
| 8 | 3.11 | 3.39 | 3.39 |
| 12 | 3.33 | - | - |
| 15 | 3.44 | - | - |
| 16 | - | 3.97 | 3.95 |
| 24 | - | 4.16 | 4.11 |
| 32 | - | 4.28 | 4.22 |

For scale, on Dec 21 one check on both cards cost the big model about 43.7 ms at 1 position, 52.4 ms at 5 positions, 68.5 ms at 7 positions, 85.7 ms at 9 positions, plus 11-18 ms for the drafter. A tree only pays if it keeps clearly more than a line of the same size.
