# Core hypothesis: a giant model only has to be fully awake on the hard tokens

## The problem

A 16 GB card can't hold a giant mixture-of-experts model like DeepSeek Flash, so its experts live in system RAM and cross to the card for every token. That's why Basalt gets about 5 tok/s on a 5060. Drafting ahead doesn't rescue it the way it does for a dense model, because each drafted token calls *different* experts. `pass_economy.py` works the numbers for a giant that writes 5 tok/s on its own, checked against a model on the card that writes 45 tok/s:

| how often the card model agrees with the giant | 85% | 95% | 98% |
|---|---|---|---|
| dense giant (all weights shared by every token) | 13.7 tok/s | 21.1 | 27.2 |
| MoE giant, routing independent token to token | 5.0 | 5.4 | 6.5 |
| MoE giant, half its experts reused by the next token | 6.6 | 8.0 | 9.2 |

## The hypothesis

A MoE layer has an always-on part (attention, shared experts) and routed experts, which are 70-80% of the bytes each token moves. The guess is that **the routed experts matter where the model makes a choice, and barely matter for its memory (KV cache) of the easy tokens in between.**

If that holds, an engine can run like this:

1. The model on the card writes while it is sure.
2. Where it is unsure, the giant catches up on everything since its last turn in **one batch, with routed experts off**. The always-on part is read once for the whole batch.
3. The giant then decides the hard token with **all its experts on**.

The giant's bytes per written token then drop several-fold: about 10-20% of today's, if 5-10% of tokens are hard. The output differs from the giant writing alone only where the card model's easy tokens differ, and the test measures how much.

## What is known, and what is new

- Handing uncertain tokens to a big model and catching it up in one batch: BiLD (2023), R-Stitch (2025). Both run the big model in full.
- SlimWise (2026) does the reverse: all experts while reading the prompt, fewer while writing.
- DraftExpert (2026) and CCAMoE (2026) draft with a cut-down giant (top-1 or cached experts only) and then check every token with all experts: exact output, 1.45x and up to 2.33x on an RTX 4090.
- Never running the routed experts on the easy tokens at all, not even to check them, and accepting the small drift that brings: not found as of Dec 21, 2026. That is the claim to test, and the reason it could go past 2.3x.

## The tests

`./install.sh giant-test` runs all three on the desktop, for two pairs of the same family (so they share a tokenizer):

- `qwen15`: Qwen1.5-MoE-A2.7B (routed + shared experts, like DeepSeek) as the giant, Qwen1.5-0.5B as the card model
- `qwen3`: Qwen3-30B-A3B (128 routed experts, no shared expert) as the giant, Qwen3-1.7B as the card model

For 28 prompts (code, agent tool calls, math, writing) the giant writes an answer, then on that exact text:

1. **Can the card model flag its own mistakes?** How often it writes the giant's next token, and how well its uncertainty ranks the ones it gets wrong (AUROC).
2. **Does the giant still decide the hard tokens the same way?** It reads the text again with routed experts off (or only its top expert) on every token except the 5, 10, 20 or 30% the card model is least sure of, and its choices there are compared with reading everything in full. The control: routed experts off on the hard tokens too.
3. **What it would mean:** how many tokens of the whole answer come out the same as the giant alone, the giant's bytes per token, and a projected speed.

The engine switch is patch 0011 (`llama_duo_set_routed`); the test tool is `tools/duo-giant-test`.

## What decides it

- **Holds:** at some share of hard tokens up to 20%, the giant decides at least 95% of them the same way with routed experts off on the rest, and clearly worse with them off everywhere. Next step: a real engine loop and a task-accuracy test (answers right or wrong, not just token matches).
- **Half holds:** its memory survives, but routed experts don't matter on the hard tokens either. Then try the bigger pair.
- **Fails:** decisions change too often. Next variant: keep the top routed expert on easy tokens. That's a quarter of the routed bytes for top-4 models, an eighth for top-8.

## Result, Dec 21, 2026: the hypothesis fails

Run on the desktop with Qwen3-30B-A3B as the giant and Qwen3-1.7B on the card (28 answers, 7,168 tokens):

| share of tokens hard | giant decides them the same, routed experts off on the rest | same, only its top expert on the rest | small model alone |
|---|---|---|---|
| 5% | 9.3% | 11.3% | 30.5% |
| 10% | 18.7% | 16.3% | 36.7% |
| 20% | 27.9% | 21.0% | 44.0% |
| 30% | 37.7% | 31.9% | 49.9% |

The hypothesis needed 95%. The giant does worse than the small model alone, so its memory of every token depends on its routed experts, the easy ones included, and even its top expert alone isn't enough. The card model also flags only 30% of its own mistakes at a 10% share (AUROC 0.86). This pair has no shared expert, so it is the hardest case for the idea, but a 9-38% result leaves no room for a model with shared experts to reach 95%. Idea closed.
