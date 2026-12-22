# Duo engine

**Run one large language model on two mismatched graphics cards, an AMD Radeon and an older NVIDIA GeForce, in a single llama.cpp process, tuned for AI agents.**

Duo engine is a fork-by-patches of [llama.cpp](https://github.com/ggml-org/llama.cpp) plus a one-step installer and a set of self-tuning benchmarks. It puts each card on its own vendor's backend (the Radeon on Vulkan, the GeForce on CUDA), splits the model between them, and adds kernels and scheduling changes for that pairing. Every change was measured on real hardware and kept only when it made a full agent turn faster.

It was built to serve the local worker model for the Hermes agent, so it is tuned for what agents do: long system prompts, tool calls, thinking before answering, and chats that grow to hundreds of thousands of tokens.

Tested on: AMD Radeon RX 7800 XT (16 GB) + NVIDIA GeForce GTX 1080 Ti (11 GB), Ryzen 9 5900X, Arch Linux, Mesa RADV, CUDA 12.9.

---

## Results

All numbers were measured on the test desktop with the engine's own benchmarks. Each change was compared against the setup before it in the same run.

### Glimmer 1.5 30B (dense): 19% faster agent turns

![Glimmer 1.5 30B worker turn, from 29.0 s to 23.5 s](docs/img/glimmer-turn.svg)

A worker turn is what an agent's subagent does each step: read about 3,000 new tokens of tool output, think, and write an answer or tool call. Thinking is on, as the agent uses it.

### Qwen4-35B-A3B (mixture of experts): over twice the writing speed of the Ollama setup

![Qwen4-35B-A3B writing speed: Ollama about 24 tok/s, llama.cpp by hand 41.3, duo engine 52.6](docs/img/qwen-speed.svg)

![Wait for the first token per agent turn: Ollama 9 to 12 s, duo engine about 2.6 s](docs/img/qwen-first-token.svg)

### Context

| | Before (Ollama) | Duo engine |
|---|---|---|
| Context the agent gets | 32K | 256K by default |
| Largest context that starts | 32K | 1M (Glimmer writes 19.8 tok/s at 1M, 25.6 at 256K) |
| Re-reading the chat each turn | Often, whenever a side request came in | No: up to 8 GB of earlier prompts kept in RAM, with context checkpoints |

### A faster kernel for the GTX 1080 Ti

![1080 Ti q4_K kernel: 247 to 307 GB/s for one token, 165 to 217 GB/s for five](docs/img/kernel-1080ti.svg)

On the Radeon, llama.cpp's Vulkan kernels already read weights at 80 to 85% of the card's memory speed, so the engine leaves them as they are and moves more of the model onto the Radeon instead.

---

## What's different from stock llama.cpp

| Change | What it does | Effect on the test desktop |
|---|---|---|
| Two backends in one process | Builds llama.cpp with Vulkan and CUDA together, so each card runs its own vendor's code | 52.6 vs 41.3 tok/s against a hand-tuned two-card llama.cpp |
| Speculative drafting (DFlash-2) | A small drafter guesses 4 tokens ahead and the big model checks them in one pass | Glimmer keeps about 2.8 tokens per check; Qwen's tool-call JSON 45 to 76 tok/s |
| Uneven layer split | 73% of Glimmer's layers on the Radeon, which reads memory about 1.5x faster per GB than the 1080 Ti | Turn 26.7 to 24.5 s |
| Fast hand-off between cards (patches 0003, 0007) | A copy between a Vulkan card and a CUDA card waits once instead of three times | Part of Qwen's 26.4 to 22.6 s worker turn |
| Engine's own 1080 Ti kernels (patch 0008) | q4_K kernels for Pascal: 16-byte loads, and a multi-token kernel that reads each weight once for all drafted tokens | 1080 Ti 27.1 to 24.6 ms per token; then turn 25.2 to 24.6 s at equal thinking |
| Prompt pieces (pipeline parallelism) | Cuts each prompt into 384-token pieces so both cards read it at the same time | First token 6.3 to 5.65 s |
| Restart points every 2,048 prompt tokens (patch 0010) | Glimmer's sliding-window layers let llama.cpp reuse a held prompt only back to a saved restart point; it now saves one every 2,048 tokens, and `./install.sh live` shows where a new prompt stops matching | A new Hermes job's first read: 35 to 45 s down to 4 to 7 s, once the agent's prompt was made stable up to its tool list |
| Pascal crash fix (patch 0006) | A fused kernel used more registers than the 1080 Ti allows on models wider than 2,048 | Glimmer runs on the 1080 Ti at all |
| Per-layer card choice (patch 0002) | Puts whole layers, with their cache, on a named card | Used by the Qwen tuner |
| Agent-friendly serving | Prompt cache in RAM, context checkpoints, a side model on a spare card for chat titles | The chat is not re-read after a side request |
| Gaming mode | Serves a 9B model from the 1080 Ti alone on the same port, so the Radeon is free for games | 44 tok/s, all 8 tool-call checks right |

Every patch is a small, documented diff in [`patches/`](patches) against a pinned llama.cpp commit. Each one is switched on by an environment variable and keeps llama.cpp's behavior when it's off. The full description of each is in the [reference](docs/REFERENCE.md#the-patch).

### What was tried and didn't help on these cards

The tuners keep a change only when it wins on full agent turns, and several didn't:

- **Tensor parallelism across the two cards:** slower (23 tok/s), because each token needs about 100 hand-offs between the cards.
- **The engine's own Radeon q4_K shader and its kernel settings:** none beat llama.cpp's by more than 2%; the Radeon is close to its memory limit.
- **Two agent workers at once:** two turns finished 14% sooner, but a single turn got 9% slower, because drafting already fills each step.
- **Checking several drafted guesses at once:** wider checks cost the 1080 Ti more than they would gain.
- **Smaller quantizations:** left out on purpose. Every result here is at the model's original UD-Q4_K_XL quality.

---

## Quick start

On a Linux desktop with an AMD card and an NVIDIA card:

```bash
git clone https://github.com/ethanbanker/duo-engine.git
cd duo-engine
./install.sh
```

`install.sh` asks before it installs a package or downloads anything. It builds the patched llama.cpp into `./work`, downloads the model if you don't point it at one, measures the setups that fit your cards, and writes `start-engine.sh` with the fastest. Then:

```bash
./start-engine.sh          # serves an OpenAI-style API on port 8080
```

Point your agent at `http://<desktop-ip>:8080/v1`.

### Run Glimmer 1.5 instead of Qwen4

The full Glimmer setup used on the test desktop, in order. Each step measures on your cards and only keeps what wins:

```bash
./install.sh glimmer-tune      # drafting depth, prompt batch, context; writes start-glimmer.sh
./install.sh glimmer-split     # how many layers go on the Radeon (73% on a 7800 XT + 1080 Ti)
./install.sh kernel-bench      # the 1080 Ti's q4_K kernels
./install.sh prompt-tune       # prompt pieces so both cards read at once
./install.sh checkpoints 2048  # restart points, so new agent jobs reuse their prompt
./install.sh use-glimmer       # makes start-engine.sh (and the systemd service) run it
```

`./install.sh use-qwen` goes back, if the Qwen model is still on disk.

### The tuners

Each one measures on your own cards and only changes a start script when the new setting wins on full agent turns. Each writes a `*-results.md` report.

| Command | What it tunes |
|---|---|
| `./install.sh turns` | Where each part of Qwen goes, and prompt batch sizes |
| `./install.sh dflash` | Speculative drafting for Qwen |
| `./install.sh speed` | Engine switches: hand-offs, expert cache, keep-alive |
| `./install.sh glimmer-tune` | Glimmer: drafting depth, prompt batch, context size |
| `./install.sh glimmer-split` | How Glimmer's layers are shared between the cards |
| `./install.sh kernel-bench` | 1080 Ti q4_K kernels, against the card's memory speed |
| `./install.sh kernel-turns` | The chosen 1080 Ti kernels in full turns |
| `./install.sh radeon-tune` | Radeon q4_K kernel settings |
| `./install.sh prompt-tune` | How prompts are cut up so both cards read at once |
| `./install.sh draft-info` | What the Glimmer drafter file is, from its headers alone (seconds, no GPU) |
| `./install.sh draft-tune` | Shrink the drafter's 11 ms: smaller copies, placement, draft-vocab, CUDA graphs |
| `./install.sh two-workers` | Two agent workers at once against one at a time |
| `./install.sh gaming` | Gaming mode: the small model on the 1080 Ti |

`./install.sh live` prints every request the engine serves while an agent works: how much of the prompt was reused or read again, how long reading and writing took, and which requests waited behind another.

Turns are compared with the model's thinking held at a fixed length, because a different kernel can make the model think a little longer or shorter, and that isn't speed.

---

## New ideas under test

[ideas/README.md](ideas/README.md) lists five ideas for a bigger jump on these cards, which ones are already known, and the test that proves or kills each. `./install.sh ideas` runs the cheap ones (read-only), and `./install.sh copy-draft on` tries copy drafting on live Hermes jobs. [ideas/CORE.md](ideas/CORE.md) was a bigger bet, on running giant mixture-of-experts models from a 16 GB card; `./install.sh giant-test` disproved it on Dec 21. [ideas/GLIMMER-PLAN.md](ideas/GLIMMER-PLAN.md) is the plan for Glimmer on a single card, starting with `./install.sh glimmer-baseline`.

## Using it with Hermes

[`docs/HERMES-SETUP.md`](docs/HERMES-SETUP.md) is written for the Hermes agent to read and act on: start commands for normal and gaming mode, the systemd units, the config keys, rules for the orchestrator and workers, and what makes local turns slow. [`docs/HERMES-TASK-TEST.md`](docs/HERMES-TASK-TEST.md) has Hermes run the same real tasks on two models and compare them.

A live dashboard (`dashboard/server.py`, port 8090) shows both cards, the engine's reading and writing speed, and how many drafted tokens it keeps.

---

## Requirements and limits

- **Linux**, with Mesa's RADV Vulkan driver for the AMD card and an NVIDIA driver that supports CUDA 12. The installer can unpack CUDA 12.9 into `./work` if it's missing.
- **Tested on one machine.** The kernels in patch 0008 target NVIDIA Pascal (GTX 10 series), and the Radeon settings were measured on RDNA 3. Other cards build and run, but the tuners may find different winners, and nothing here was measured on them.
- **One request at a time.** The engine serves one slot; agents should send one local job at a time.
- **The Radeon's memory:** past about 15 GB, the amdgpu driver quietly moves memory into system RAM and everything slows down. The tuners stop before that.

The full guide to every command, option and patch is in [`docs/REFERENCE.md`](docs/REFERENCE.md).

---

## License

MIT, see [LICENSE](LICENSE). The patches apply to llama.cpp, which is MIT-licensed by its authors. Models are downloaded from their publishers under their own licenses.

## Thanks

To the [llama.cpp](https://github.com/ggml-org/llama.cpp) project and its contributors, whose code does almost all of the work, and to the authors of the models and the DFlash-2 drafters the engine runs.
