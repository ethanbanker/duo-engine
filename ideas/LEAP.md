# The generational leap: what Glimmer is capable of on a 7800 XT + 1080 Ti

Written 2026-12-22, overnight, from the repo's own measurements plus public sources on
Basalt, PolyStrata and Betelgeuse (cited inline). Nothing here is a measured result on
this hardware unless it says so. Every hypothesis has a ceiling from arithmetic and a
cheapest experiment that proves or kills it.

## The honest ceiling, first

Today: drafting 4, ~45 tok/s thinking, a check of 5 positions ~68 ms (big model
55.4 ms, drafter 12.1 ms in two calls, gap under 1 ms), kept per check 2.68 on
tree-probe prompts to 3.76 on the baseline probe. Weights alone, all on the Radeon,
would take 23.3 ms a token; at 5 positions 1.20x that, ~28 ms. So the check is not
bandwidth-bound in aggregate — it pays a fast card and a slow card **sequentially**,
because 14.2 GiB of weights plus a ~2.25 GiB drafter footprint plus 256K of KV do not
fit the 16 GB Radeon. That one fact is most of the gap between 45 tok/s and the
90–130 tok/s the arithmetic below allows.

Two bounds frame everything:

- **Kept-per-check bound.** Even checking every branch the drafter logged keeps at
  most 5.27. At today's 68 ms cycle that caps exact-verification decoding at
  ~77 tok/s. A leap needs kept up *and* cycle down together.
- **Marginal-position bound.** Extending a draft by one position pays only if the
  survival probability to that position beats tok/s × cost per extra position.
  Today that is ~39.4 × 8 ms ≈ 0.32, and survival crosses it at depth 4 — which is
  why drafting 4 is optimal today and why wide drafting needs the check to get
  cheaper per position, not just better guesses.

## What Basalt, PolyStrata and Betelgeuse actually do

### Betelgeuse — the only directly comparable Glimmer result

MIT llama.cpp fork, CUDA, validated on an RTX 3060 12 GiB
([repo](https://github.com/Betelgeuse-AI/Betelgeuse),
[Glimmer docs](https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/docs/glimmer-server.md)).
Its agent replay: 53–62 tok/s total, 5.34–5.59 committed per round, with a verify of
76–87 ms — **slower per check than duo-engine's ~68 ms**. The win is kept per check,
and it decomposes into workload mix (source-code tokens at 105–121 tok/s vs reasoning
at 45–58 in the same replay; synthetic code commits 9.6–10.67 a round vs prose at
23.99 tok/s), binary draft length 7 or 15 chosen by cumulative confidence, native
QAT INT4 target weights (`FQ4_G256`, 4.125 bpw, zero requantization;
[HF card](https://huggingface.co/Betelgeuse-AI/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF)),
and mixed-precision drafters (1.11–1.34 GB). Whether the native INT4 target raises
draft–target agreement vs UD-Q4_K_XL is plausible and unverified — no published A/B.
Meta's own docs note the GGUF conversion rounds each group's offset and llama.cpp
substitutes its own activation quantization
([quantization docs](https://dev.meta.ai/docs/muse-glimmer/quantization)).

The mechanism worth stealing is **MT12 lossless packing**: at load, the 417
non-embedding projections are packed from 4.125 bpw to ~3.04 bpw resident, bit-exact
([HF card](https://huggingface.co/Betelgeuse-AI/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF);
author's Pulsar write-up claims 4.125→3.62 bpw overall, not peer-reviewed
([post](https://stylome.io/r/0cc9e18363034dd9))). This does **not** contradict this
repo's killed entropy idea: Q4_K values carry 3.77–3.87 of 4 bits, so Q4_K entropy
coding saves at most ~6%. The native QAT codes with per-256-group fractional offsets
are evidently far from uniform, so ~26% resident-byte reduction is arithmetically
available there and nowhere in the current format. Caveat, from their own numbers:
~10.6 GB of packed projections verified in ~76 ms is ~140 GB/s effective on a
360 GB/s card (~39% of peak). Unpacking in-kernel is expensive; byte savings do not
translate 1:1 into speed. Their ZipVerify verify is nearly flat in width (8 rows
69.18 ms, 16 rows 84.88 ms, 1 row 86.89 ms) — the same wide-check hypothesis as
patch 0020, in CUDA for a compressed format. Residency tricks (split prefill/decode
workspace, pinned host staging, host-backed cold KV) buy capacity, not decode speed.
Batch>1 verification is documented as not numerically identical to batch-1.

Portability: MT12-style packing is format-level and portable in principle to Vulkan +
CUDA, but it is a new weight format plus unpack kernels on both backends, and Pascal
(no tensor cores, already 2.24x at 9+ positions) is the worst place to pay unpack
arithmetic. The bigger prize is residency: at ~11 GiB, Glimmer + drafter + int8 KV
plausibly fits the 7800 XT alone, deleting the split, its sync, and the wide-check
cliff. Planning range if unpack cost behaves: **1.3–1.8x (60–80 tok/s)**, not 2.5x.
Cheapest first test is offline: measure the entropy of the native INT4 codes before
writing any kernel.

### Basalt — Blackwell-only; dense Glimmer numbers obey physics

MIT C++/CUDA Strata fork, sm_120/sm_121 only, no RDNA3/Pascal/Vulkan path
([repo](https://github.com/jesdga95/basalt)). Headline Qwen4-35B-A3B numbers are a
3B-active MoE. Dense Glimmer on an RTX 5090: plain 90 tok/s, DFlash-2 spec-16
conversation 292 / structured 999 / prose 199 tok/s, draft acceptance 22% / 97% / 13%
([Glimmer doc](https://github.com/jesdga95/basalt/blob/main/docs/models/museglimmer.md)).
Implied kept per check ≈ 4.3 / 15.5 / 3.0 — prose and conversation acceptance is the
same regime as here; structured output is where 999 comes from. Plain decode:
14.6 GiB at 90 tok/s ≈ 1,411 GB/s effective, ~79% of a 5090's ~1,792 GB/s. That is
excellent kernel efficiency at the memory wall on a card with 2.9x the 7800 XT's
bandwidth. Scaled to this pair's aggregate bandwidth it suggests perhaps 1.4–1.6x of
kernel-efficiency headroom in the plain path, with the caveat that a two-card split
makes aggregate-bandwidth scaling optimistic.

Mechanisms: decode windows up to 16 rows reading weights once (patch 0020 is the
RDNA3 analog; Pascal has no equivalent), strict copy/series proposals for greedy
requests (narrower than this repo's killed copy-draft, which displaced DFlash on
thinking text and broke prompt reuse — a strict-repeat-only variant is not killed,
but expected gain is small outside boilerplate), NVFP4 W4A4 prefill on FP4 tensor
cores (Blackwell-only, prefill only; decode is A16 even on Basalt — not portable, no
loss), and **STQ-Trellis**: Hadamard-rotated trellis coding quantized directly from
BF16, Glimmer tiers at 3.59/3.09/2.59/2.09 avg bpw, text weights
11.93/10.47/9.00/7.54 GiB. A community pack claims the 3.50 bpw tier has 28% lower
BF16 KLD than NVFP4 in 2.66 GiB less (author-reported, unverified;
[HF](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt)). For
duo-engine this is the mixed-precision idea with two updates: BF16 weights are public,
so it is a download, not a blocker; and trellis coding is the known best
quality-per-bit at 2–3.5 bpw. At 3.09 bpw: 10.47 GiB vs 14.2, up to 1.36x plain
decode if bandwidth-bound and unpack is free, plus single-card residency. Lossy:
quality must be re-validated on tool calls, unlike MT12. Continuous batching
(16 slots, 921 vs 236 tok/s aggregate) matters only if Hermes runs many parallel
workers; it needs the same wide-window kernels.

### PolyStrata — MoE only; the pivot engine, not a dense mechanism

MIT Strata fork; all 14 models are MoE, no dense Glimmer
([repo](https://github.com/simplexai-labs/PolyStrata),
[how it works](https://github.com/simplexai-labs/PolyStrata/blob/main/docs/HOW_IT_WORKS_MODELS.md)).
Mechanism: VRAM holds attention/routers/shared experts/KV plus an adaptive cache of
the hottest routed experts; all experts pinned in RAM; the CPU computes cache-miss
experts concurrently with GPU hits. For dense Glimmer every weight is used every
token — there is no hot subset to cache and no miss stream for the CPU. Portability
is essentially none. Where PolyStrata matters is the model-switch path: if the leap
is "run a 35B-A3B MoE instead of dense 30B", that class already runs on a 7800 XT at
speeds dense Glimmer cannot reach on this hardware, and dense work should be judged
against that alternative.

## Ranked hypotheses

### 1. Cross the Radeon-residency cliff (exact, cheapest test)

**Hypothesis.** Any change that makes the whole working set Radeon-resident cuts the
check from 55.4 ms toward 28–38 ms with zero quality change if done by placement.
Variants in quality-cost order: whole drafter on the 1080 Ti (untested — only the CPU
drafter and all-Radeon drafter were killed; draft gets slower on Pascal, check gets
~20 ms faster, net win if drafting stays under ~28 ms; `draft-tune` probes exactly
this); quantize the embedding harder (1.34B params, resident but barely read;
Q4→Q2 frees ~0.33 GiB) and the head (Q4→Q3 ~0.17 GiB); 3.5–3.8 bpw overall
(12.2–13.2 GiB, fits with drafter + 32K KV).
**Ceiling.** Resident check 28.0 ms (floor) to 37.8 ms (x1.35 overhead): cycle
41–51 ms, **61–75 tok/s at kept 3.1, exact**. 1.35–1.65x for placement alone.
**Kill-test.** One desktop run, no new code beyond the tuners in flight: all layers
on the Radeon, drafter on the 1080 Ti; measure draft ms, check ms, kept, tok/s, and
dump GGUF tensor types/sizes for the embedding/head allocation (`draft-info` does the
drafter half). If the check does not drop below ~45 ms, the sequential-split theory
is wrong and ranks 2–4 lose their residency bonus too.

### 2. Lossless packing of the native INT4 codes (MT12-style, exact)

**Hypothesis.** The QAT INT4 codes pack losslessly to ~3.0–3.6 bpw resident, as
Betelgeuse reports, and RDNA3 unpack cost eats less than the 26% byte saving.
**Ceiling.** Bytes 14.2 → ~11 GiB plus single-card residency: planning range
**60–80 tok/s** (1.3–1.8x), exact output. Stacked with a flat wide check and
Betelgeuse-level kept (5.3, at this repo's own all-branches ceiling of 5.27 on
Hermes-like prompts), arithmetic lands at 90–130 tok/s — but that requires the new
format, new kernels on both backends, and acceptance that may be workload-specific.
**Kill-test.** Offline, before any kernel: download the native INT4 checkpoint,
measure code entropy per projection group. If the saving is under ~15%, dead. If it
holds, prototype unpack for one shape (FFN gate) in the patch-0020 shader family and
time it against q4_K at 5 and 16 positions.

### 3. Lower-bit verifier with sensitivity allocation (2.5–3.1 bpw, quality-gated)

**Hypothesis.** At 3.0 bpw the model is ~10.5 GiB, resident with room to spare, and
imatrix/Hessian-aware allocation (FFN bulk low, attention/head/edge layers
protected) — or STQ trellis from BF16 — passes a pre-registered quality gate that a
naive Q3_K does not. Larger models tolerate low bits better; 27.9B is in the
favourable regime. Requantize from BF16, not from the QAT weights (compounding
error), with calibration on agent-like text. RDNA3 WMMA is FP16/BF16/INT8 with no
native FP8/FP4; at check width 5 compute is ~0.30 TFLOP ≈ 4 ms against ~24 ms of
memory time, so design the format around bytes + unpack cost, not WMMA dtype.
**Ceiling.** 3.0 bpw: check 20.6–27.8 ms, cycle 34–41 ms, **75–91 tok/s**
(65–79 if kept drops to 2.7). 2.5 bpw: **85–101 tok/s**. Mostly residency + bytes:
1.7–2.2x.
**Kill-test.** Quantize BF16 to an IQ3_XS-class mix and one sensitivity mix at
~3.0 bpw; run the tool-call check, coding task, perplexity/KLD vs Q4, and tok/s
Radeon-only. One afternoon, no kernel work. The gate must be pre-registered
(tool calls 8/8, coding pass, Δppl bound) or this becomes quality erosion by inches.
**Why not standard.** It is standard — excluded by this repo's quality rule. The new
claim is only that residency makes the payoff superlinear on this card pair.

### 4. Depth pruning (delete 8–13 of 52 layers, quality-gated)

**Hypothesis.** The lowest Block-Influence middle/late layers are redundant enough
that deleting them keeps agent quality within gate while cutting bytes 15–25% and
crossing residency at Q4 (39 layers = 10.6 GiB). No union-across-positions problem,
no new kernels — a smaller model, same graph. Caveats: prune whole SWA groups of 4
or preserve global layers; DFlash-2 conditions on specific target layers, so kept
may drop or conditioning needs remapping; gated attention + post-norms may make
layers less removable than vanilla pre-norm. Published depth pruning retains
86–92% of benchmark average at ~25% deletion on 7B models, model-dependent.
**Ceiling.** Prune 13: check 21.0–28.4 ms, **74–90 tok/s** at kept 3.1. Prune 8 +
3.0 bpw: 8.9 GiB, **84–101 tok/s**.
**Kill-test.** Layer-ablation perplexity on Hermes transcripts (needs a skip switch,
small patch), rank by Δppl, delete bottom 8/13 jointly, re-measure + tool calls +
kept. If joint Δppl at 8 layers is already large, dead.

### 5. Adaptive draft depth done right (cumulative survival, bang-bang)

**Hypothesis.** The failed p-min cut used the wrong statistic: it cuts at the first
token with per-token p below a threshold, where the correct rule cuts when
cumulative survival Πpᵢ falls below λ ≈ 0.32. DFlash selector scores are marginals,
not conditionals, so calibration is unmeasured. A two-regime mixture fits the
tree-probe survival curve well (10% of checks easy, per-token accept 0.92; 90% hard,
0.64; RMSE 0.015 vs 0.094 for one geometric), but a homogeneous declining-hazard
model fits the same aggregates and predicts zero adaptive gain — aggregates cannot
distinguish them. Depths 5–8 are never optimal at any posterior (the 1080 Ti cliff
at 6–7 positions); the optimal policy is bang-bang {4, 12–15}, or shrinking hard
checks to 2.
**Ceiling.** If regimes are real and persist ≥~20 checks: ~+5% today, ~+10% under a
flat wide check; oracle bound +9–14%. If homogeneous: 0%.
**Kill-test.** Offline, zero GPU, from the existing tree-probe lattice log
(5,425 checks): per-check accepted run length, lag-1 autocorrelation,
P(L≥4 | prev L≥4) vs base 0.22, selector-p calibration by position, and exact replay
of bang-bang and cumulative-survival policies under today's and flat-check cost
curves. Gate: replay ≥4% today or ≥6% under flat costs → build the controller;
else kill adaptive permanently. This is the cheapest decisive experiment in this
document after the residency test.

### 6. Drafter co-design: domain finetune + verification-aware loss

**Hypothesis.** Finetuning DFlash-2 on Hermes traffic (tool JSON, paths, Glimmer's
thinking style) with a loss that optimizes expected accepted length directly
(published +13–21% kept over CE for DFlash; left-to-right loss shaping up to +43.9%
over uniform, less incremental here since DFlash already has position decay) raises
kept at the same cost. This is the only lever that raises the 5.27 ceiling itself.
**Ceiling.** +15% kept: 45.3 tok/s at today's cycle; +20%: 47.3. Combined with
adaptive depth, ~52–55.
**Kill-test first.** Segment the lattice log by content type and measure accept rate
and target entropy per segment; if thinking text dominates and target entropy there
is high, no drafter beats the entropy ceiling. Train a tiny CPU reranker/calibrator
on logged lattice features first — it enables ranks 5 and 7 and costs minutes.
Real finetuning needs hidden-feature capture (sparse anchors, on-policy traces) and
probably a rented GPU day; ROCm PyTorch on the 7800 XT is the painful route.

### 7. Gated copy/schema drafting (fix displacement and cache reuse first)

**Hypothesis.** The live copy-draft failure had three causes, only one about copy
quality: copy drafts displaced DFlash on thinking text, prompt-cache reuse collapsed
24K→16K (extra prefill swamps decode gains), and replay text was neater than raw
output. Copy only on match length ≥12–16 with a unique occurrence, or inside
structurally marked segments; add schema-template drafting for tool-call keys,
punctuation and enum values. Betelgeuse's strict n-gram (12-token match + 15
following, auto-disable after a poor match) measured 1737→1714 ms on one edit, "not
a general speedup claim" — consistent with small, gated gains.
**Ceiling.** If 20% of checks become copy checks kept 6 with no drafter cost:
50.8 tok/s (+29%); 10%: +14%. Cap copy length ~8 at today's per-position cost.
**Kill-test.** Offline replay on raw Hermes transcripts with segment labels; require
gated copy to beat 2.68 kept by ≥1.5x on ≥15% of checks, plus a live cache-reuse
check that must stay at 24K. Else kill.

### 8. Fleet batching for parallel subtasks (breadth before depth)

**Hypothesis.** A second worker's first 5 positions yield 0.54 kept/position vs
0.11 for extending one worker from depth 4 to 8. Position budget should go to
breadth first. The observed two-worker +14% is exactly what a serial 11 ms drafter
predicts; if the drafter batches across workers (block diffusion batches naturally),
B=2 → +26% aggregate, B=4 depth-2 → 69.1 aggregate at 2.3x worse per-worker latency.
Only wins when subtasks are truly parallel; ragged acceptance desync is a real
correctness trap.
**Kill-test.** Measure drafter time batched B=2/4 vs serial. If batched ≤15 ms at
B=4, fleet mode is worth building; if linear, cap at B=2.

### 9. Hot/cold FFN split across the two cards (highest engineering cost)

**Hypothesis.** Attention + head + gate + hot FFN neurons on the Radeon; cold
up/down rows on the 1080 Ti, computed in parallel only for activated neurons. Turns
the sequential layer split into per-layer parallelism.
**Ceiling.** Radeon reads ~64% of bytes (~18.6 ms), Ti cold-active ~7.3 ms hidden
under it: check 20–24 ms, cycle 34–38 ms, **82–91 tok/s** if 50% sparsity quality
holds and masks correlate across the 5 check positions.
**Honest flags.** This is tensor-parallel-shaped (52 FFN syncs a check) and TP was
already killed; if TP died on sync latency this dies too.
**Kill-test.** Offline activation dump: hot-neuron coverage curve, mask union across
5 consecutive positions at 50% sparsity, threshold output error. If union >75% or
coverage is flat, dead on paper. The same dump kills or licenses verifier-side
activation sparsity, which the union math already wounds: at 50% active per position,
independence gives a 97% union and nothing saved; SwiGLU has no exact zeros.

## Killed by arithmetic (do not re-propose)

- **Layer-skip / early-exit as drafter.** Sequential draft tokens at layer fraction
  f cost 4 × 43.7 × f ms; f=0.1 is 17 ms, already worse than DFlash-2's 11 ms block
  draft, before acceptance. Dead.
- **Async pre-drafting.** Hiding the 11 ms draft pays only on full-block acceptance
  (p≈0.15–0.21): +2.5–3.5%. Speculative prefill at agent level is the better async.
- **KV/attention restructuring for decode speed.** KV read is 0.7% / 1.9% / 6.4% of
  weight bytes at 8K / 32K / 128K filled. KV quantization is a memory/split lever
  (`kv-tune`), not a speed feature at agent context. At 256K filled with per-query
  KV re-reads it could dominate a wide check — that is a measurement to make
  (big-model ms vs filled context at 5 vs 16 positions), not a redesign to start.
- **Infinity Cache residency.** 64 MB is 0.45% of weights; infinite bandwidth there
  saves 0.10 ms a check. Dead.
- **Host RAM / PCIe streaming.** PCIe4 x16 ~25 GB/s: streaming 0.5 GB a check is
  20 ms. The 1080 Ti at 484 GB/s is a better cold home than RAM. Dead standalone.
- **lm_head partial verify.** Head is 5.1% of read; perfect elimination saves
  ≤2.8 ms a check. Not generational.
- **MTP/Medusa heads replacing the drafter.** Post-hoc head accuracy ~0.6 vs DFlash;
  wins only if kept ≥2.4 with the 11 ms drafter gone, and each head needs a shared,
  vocab-restricted projection to fit. Rank below finetuning the existing drafter.
- **Tree drafting at today's costs.** Tree-16 (kept 3.97) beats line-4 only if
  marginal position cost falls under ~2.7 ms, and by 20% only under ~1.3 ms. At
  today's ~8 ms it is 24 tok/s. Revisit only with check-cm numbers in hand; any
  freed position budget goes fleet-first (rank 8) before trees.
- **ReLUfication / MoEfication.** Needs billions of finetuning tokens or loses
  downstream accuracy; invalidates the drafter. Dead locally.

## Rust: where it helps and where it does not

Host scheduling is ~0.65 ms of a 68 ms cycle; a Rust host is a correctness win at
~0 tok/s. Where Rust genuinely helps is the policy layer ranks 5, 7 and 8 need —
cumulative-survival cutoff, suffix automaton, fleet position allocation, KV rollback
bookkeeping — exactly the bug-prone C++ where the copy-draft cache bug lived. wgpu
is a no: cooperative matrix there is experimental, WGSL lacks the subgroup/coopmat
control patch 0020 needs via GLSL, Pascal has no matrix cores, and every llama.cpp
Q4_K kernel would be lost. Kernels stay GLSL (RDNA3) and CUDA/DP4A (Pascal); a
credible long-term shape is a Rust policy/scheduler sidecar driving llama.cpp, or a
Rust host via `ash` with the existing SPIR-V kernels. The prototype worth building
first is an offline acceptance/scheduler simulator (parses the lattice log,
implements fixed-depth / cumulative-survival / gated-copy / fleet policies, unit
tests reproducing line-4 2.68, line-15 3.44, tree-16 3.97, ceiling 5.27, two-worker
+14% before any policy result is trusted). In Python extending tree-probe it delivers
most of the decision value tonight; Rust pays only if it becomes the live scheduler.
Note: the VM this was written on has no cargo/rustc, so no Rust was compile-tested
for this document — that limitation is stated, not hidden.

## The order to run things

1. **Residency test** (rank 1) — one desktop run, exact output, decides whether the
   55.4 → ~35 ms check is real. `draft-tune` and `kv-tune` probe its edges.
2. **Offline lattice-log analysis** (ranks 5–7 gates) — calibration, autocorrelation,
   oracle-depth replay, segment accept rates. Zero GPU, kills or confirms three
   hypotheses in one sitting.
3. **Native INT4 entropy** (rank 2 gate) — offline; under ~15% saving kills MT12.
4. **Patch 0020 check-cm** with dispatch proof (patch 0021) — the flat-wide-check
   cost curve every wide-drafting claim depends on, including whether the 1080 Ti's
   2.24x or the non-matvec gap slope (~1.7 ms per extra position, unattributed) is
   the real wall at 9–16 positions.
5. **3.0 bpw sensitivity quant** (rank 3) with a pre-registered quality gate,
   Radeon-only; then **layer ablation** (rank 4). Stack winners: quant × prune ×
   residency arithmetic says **85–100 tok/s** is the plausible landing zone at
   kept ≈3, vs 45 today — if quality gates pass. The honest uncertainty is quality
   and kept-rate under a changed target, not physics.
6. If ranks 1–4 all fail their gates, the dense path caps near 55–65 tok/s and the
   generational leap on this hardware is the MoE pivot (PolyStrata/Strata class on
   the 7800 XT), judged as a model switch, not an engine trick.

Basalt-class tok/s on this hardware, stated plainly: Basalt's dense Glimmer prose
number is 199 tok/s on a card with 2.9x the Radeon's bandwidth and FP4 tensor
cores. Matching its *efficiency* here means ~90–130 tok/s under the stacked
conditions above. Matching its structured-output 999 tok/s is not a hardware
question at all — it is 97% draft acceptance on repetitive text, and no engine
change makes Hermes thinking text accept like JSON scaffolding.
