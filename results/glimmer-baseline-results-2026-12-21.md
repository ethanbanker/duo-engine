# Glimmer 1.5 baseline for the five-hypothesis plan

Model: Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf. Thinking on, as the worker runs. tok/s is writing speed with thinking on; kept per check is the drafted tokens kept plus the model's own, per check; idle gap is how long the cards wait between one decode and the next; the 5-step task is a real read, fix and test loop, two runs.

| Experiment | GPU | tok/s (thinking) | tok/s (JSON) | kept per check | idle gap | Radeon / 1080 Ti MiB | tool calls right | coding task |
|---|---|---|---|---|---|---|---|---|
| duo-dflash | both cards, DFlash-2 on (start-glimmer.sh now) | 45.2 | 49.7 | 3.76 | 0.654 ms (2.4%) | 13718 / 6436 | 8/8 | 21.8 s, failed; 23.4 s, failed |
| duo-plain | both cards, no drafter | 24.3 | 26.6 | - | 0.463 ms (1.0%) | 12326 / 5575 | 8/8 | 46.9 s, failed; 47.7 s, failed |
| one-dflash | Radeon alone, 32K context, DFlash-2 on the Radeon | 32.2 | 32.2 | 3.79 | 0.622 ms (1.6%) | 16350 / - | 8/8 | 38.6 s, failed; 38.8 s, failed |
| one-plain | Radeon alone, 32K context, no drafter | 20.5 | 22.6 | - | 0.584 ms (1.0%) | 14174 / - | 7/8 | 66.4 s, failed; 68.4 s, failed |
| one-dflash-n8 | Radeon alone, 32K context, DFlash-2 drafting 8 ahead (H1 block size) | 13.8 | 15.2 | 5.2 | 0.683 ms (0.8%) | 16089 / - | 8/8 | 64.1 s, failed; 81.2 s, failed |
| one-cpudraft | Radeon alone, 32K context, DFlash-2 on the CPU (H4) | 12.8 | 12.3 | 3.69 | 0.577 ms (0.6%) | 14580 / - | 7/8 | 93.2 s, failed; 111.2 s, failed |

## H3: KV memory by layer type, Radeon alone, no drafter

| context | global layers | global KV | sliding-window layers | sliding-window KV |
|---|---|---|---|---|
| 8K | 13 | 55.25 MiB | 39 | 51.8 MiB (2560 cells) |
| 16K | 13 | 110.5 MiB | 39 | 51.8 MiB (2560 cells) |
| 32K | 13 | 221.0 MiB | 39 | 51.8 MiB (2560 cells) |
| 128K | 13 | 884.0 MiB | 39 | 51.8 MiB (2560 cells) |
