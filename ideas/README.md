# New engine ideas, and the tests that prove or kill them

The question: can a better engine, not more GPUs, give a dense 30B model on a 7800 XT + 1080 Ti the kind of jump Basalt gives on NVIDIA cards?

## Where the time goes

Every written token makes the cards read all of Glimmer's weights once, about 14 GB, while the arithmetic sits mostly idle. At the cards' memory speeds that sets a floor of roughly 25 tokens/s per pass, and the DFlash-2 drafter lifts it to 40-65 tok/s by checking about 4 guessed tokens per pass and keeping about 3. Basalt's big numbers come mostly from a mixture-of-experts model reading only about 3B parameters per token, plus NVIDIA-only 4-bit formats; on a dense model the same physics applies to it too.

So there are only two levers, and every idea below pulls one of them:

- **read fewer bytes per pass**, without changing the model, or
- **keep more tokens per pass**.

## The ideas

| # | Idea | Lever | Known before? | Status |
|---|---|---|---|---|
| 1 | **Copy drafting from the agent's own context.** An agent's output repeats its context: file text it read, paths, tool-call JSON, old strings in edits. Draft those by copying, ahead of DFlash-2 | tokens per pass | Yes in research (prompt lookup decoding, SuffixDecoding 2024). llama.cpp has it as `ngram-mod`, off by default and tuned too strict for agents | **Unproven.** Replay on 144 Hermes jobs said 1.67x, but live on Dec 21 it gave no gain (drafts kept fell from 50-88% to 41-72%). The replay rebuilt tool calls from Hermes' parsed JSON, which matched its context more neatly than Glimmer's real text. Worse, with it on, new jobs reused only 16K of their ~24K-token prompt (off: all of it), so leave `copy-draft` off |
| 2 | **Lossless tighter weights.** Entropy-code the 4-bit weights and unpack them in the kernel's idle arithmetic | bytes per pass | Yes (DFloat11, Huff-LLM, ecco), mostly for 16-bit weights | **Dead on paper.** Q4_K values already carry 3.77-3.87 of their 4 bits: at best 4.6-6.1% fewer bytes, before paying to unpack |
| 3 | **Wide checks for free.** A Radeon kernel that checks 16-32 drafted positions with one read of the weights, using RDNA3's matrix instructions. Today llama.cpp's one-pass kernels stop at 8 positions | makes 1 and 4 pay | Yes on NVIDIA (Marlin and similar), and RDNA3 ports exist in HIP/ROCm. Not that I can find in Vulkan for llama.cpp's q4_K | **Untested.** The arithmetic for 32 positions is well under the Radeon's limit, so in theory 32 cost about one pass. Your engine's real cost curve decides |
| 4 | **Draft trees from the context, checked in one wide pass.** Instead of one guess, fill the 32 positions with several copy candidates (every earlier place the last words appeared) plus DFlash-2's second choices, and keep whichever branch the model agrees with | tokens per pass | Yes: SuffixDecoding (2024) builds draft trees from the context for agent traffic and mixes in a learned drafter, in vLLM on NVIDIA. New here only as engineering: llama.cpp, Vulkan, a Radeon and a GeForce together | **Build only if 1 and 3 hold.** The one with a chance at a large jump on these cards |
| 5 | **Pipelining across the two cards.** Start the Radeon on the next check while the 1080 Ti finishes this one, betting that all drafts get kept | overlap | Yes (PipeInfer, PipeSpec) | **Dead on paper.** At most about 1.5x when the bet wins, and with today's drafts it wins about 15-20% of the time: about 1.1x for a lot of complexity |

## Tests run so far (in the cloud, Dec 21)

**Idea 2.** `q4k_sim.py` quantizes weights the way llama.cpp's Q4_K does (same search, same 6-bit scales) for four weight shapes, from plain bell curves to heavy-tailed ones like real LLM weights, and measures what's left to squeeze:

| weights shaped like | 4-bit values, bits used | block bytes saved at best |
|---|---|---|
| normal | 3.87 of 4 | 4.6% |
| Student-t, 6 | 3.83 | 4.9% |
| Student-t, 4 | 3.83 | 4.7% |
| Laplace | 3.77 | 6.1% |

Unpacking an entropy code at 600 GB/s would almost surely cost the Radeon more than the 5% it saves, so the idea loses. `weight_entropy.py` measures the real Glimmer file to confirm (tested on a synthetic Q4_K GGUF: 3.83 bits, 3.9%).

**Idea 1, proxy.** `copy_probe.py` replays saved agent conversations and simulates llama.cpp's copy drafter in front of DFlash-2 token by token. With no real Hermes traffic in the cloud, the proxy was this repo's own 61 commits turned into agent jobs: read each file, then edit it with patch tool calls (old text and new text), with Llama 3's tokenizer:

| copy drafter setting | tool calls | all writing |
|---|---|---|
| llama.cpp's default (match 24, draft 48-64) | 1.31x | 1.30x |
| match 8, draft 4-16 | 1.50x | 1.50x |
| match 8, draft 8-32, with 32-wide checks costing one pass (idea 3) | 1.69x | 1.69x |

The proxy has no thinking text, which is most of a Glimmer worker turn, and it assumes DFlash-2 isn't already guessing the copied tokens, so your traffic can come out lower. That's what the next test is for.

## Tests to run on the desktop

```
./install.sh ideas
```

Read-only, a few minutes. It runs all three and writes `ideas-results.md`:

1. `weight_entropy.py`: idea 2 on the real Glimmer file.
2. `wide_check.py`: idea 3's cost curve, timing the running engine reading 1 to 128 new tokens after a held prompt (waits while Hermes is busy). Writes `widecheck.json`.
3. `copy_probe.py`: idea 1 on Hermes' saved jobs in `~/.hermes`, with exact Glimmer tokens from the engine and the cost curve from step 2. If Hermes runs on the micro PC, run it there:
   ```
   curl -fsSLO https://raw.githubusercontent.com/ethanbanker/duo-engine/main/ideas/copy_probe.py
   python3 copy_probe.py --url http://<desktop address>:8080
   ```

And the live test of idea 1, which needs no new code because llama.cpp already has the copy drafter:

```
./install.sh copy-draft on      # copy drafting in front of DFlash-2 in start-glimmer.sh, restarts the engine
./install.sh live               # watch real Hermes jobs
./install.sh copy-draft off     # back to DFlash-2 alone
```

`copy-draft on --match 8 --max 32 --min 8` takes the setting `copy_probe.py` recommends. The model checks every copied token, so the output is the same either way; only speed can change.

## What decides what gets built

- `copy_probe.py` at 1.3x or more on all writing, or `copy-draft on` faster on live jobs: idea 1 stays on.
- `wide_check.py` showing 32 new tokens cost 1.8x one token or more: there is room for idea 3's kernel, and with idea 1 alive, idea 4 is worth building.
- Below both: the honest answer is that these cards are near what an engine can get from a dense 30B, and the next jump is a mixture-of-experts model like Qwen.
