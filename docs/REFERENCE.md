# Duo engine: full reference

The detailed guide to every command, test and patch. The overview is in the [README](../README.md).

**Qwen4-35B-A3B on a Radeon RX 7800 XT + GeForce GTX 1080 Ti, tuned for the Hermes agent.**

Duo engine is a one-step installer and benchmark around [llama.cpp](https://github.com/ggml-org/llama.cpp). It builds llama.cpp so that both graphics cards work in one process: the Radeon on Vulkan, the 1080 Ti on NVIDIA's CUDA. It then measures four setups on your machine and keeps the fastest. It writes start scripts that serve the model on port 8080, so Hermes can use it as an OpenAI-style endpoint.

The goal is two things Hermes needs from a local model: **faster replies** and **more context before it has to compress**.

---

## Quick start

On the Linux desktop:

```bash
gh repo clone ethanbanker/duo-engine     # or: git clone git@github.com:ethanbanker/duo-engine.git
cd duo-engine
./install.sh
```

`install.sh` asks before it installs a package or downloads anything. Everything it builds or downloads goes into `./work`. When it finishes, you have:

| File | What it's for |
|---|---|
| `results.md` | Speed, prompt speed, Hermes turn times and the largest context, for each setup |
| `start-engine.sh` | Serves the fastest setup on port 8080 |
| `start-gaming.sh` | Serves from the 1080 Ti alone on the same port, so the Radeon is free for a game |
| `hermes-settings.txt` | The context length and compression settings to put in Hermes |
| `work/logs/` | The server log of every run, for when something looks off |

Then run `./start-engine.sh` and point Hermes at `http://<desktop-ip>:8080/v1`.

### Running it unattended (for example, from Hermes)

```bash
DUO_YES=1 ./install.sh
```

`DUO_YES=1` answers yes to every question: package installs (through `sudo`), the CUDA 12.9 download and the model download. Without it, a run with nobody at the keyboard answers no and stops before changing anything.

---

## The problem it solves

Today the model runs under Ollama with Vulkan, 32K of context, and about a third of the model in system RAM. Hermes feels slow to respond and compresses its history too often. Three things are behind that.

### 1. Hermes makes the model re-read the whole chat

Between turns, Hermes sends short side requests, such as a title or a summary. Each one replaces the conversation the server was holding. On the next real turn, the server has to process the entire chat again: the ~15K-token system prompt and every earlier turn.

Qwen4-35B-A3B makes this worse. Three of every four layers are Gated DeltaNet layers, which keep a running state instead of a list of past tokens. That state can't be trimmed back to an earlier point, so the server can only resume from a saved snapshot.

**What Duo engine does:** it turns on llama.cpp's snapshots (`--ctx-checkpoints 32`) and keeps earlier prompts in RAM (`--cache-ram 8192`). After a side request, the next turn picks up where it left off and only processes the new text.

### 2. Parts of the model sit in RAM when they fit on the cards

The two cards have about 26 GiB of memory between them. Unsloth's UD-Q4_K_M file is 35.2 GB, but 11.5 GB of that is an n-gram lookup table that llama.cpp keeps in RAM by itself (no `-ot` needed, and an `-ot` stops `--fit` from placing anything). That leaves about 23.7 GB for the cards. The model has only 10 full-attention layers with 2 KV heads, so 128K of context costs only about 2 GB at q8_0.

**What Duo engine does:** instead of a hand-set split with 8 layers of experts forced into RAM, it lets llama.cpp's `--fit` measure free memory on each card and place layers and experts itself. Whatever can't fit goes to RAM, and nothing more.

### 3. Each card should run its own vendor's code

Vulkan runs on both cards, but NVIDIA's own CUDA code is usually faster on a GeForce. CUDA 13 dropped Pascal cards like the 1080 Ti, so the build uses CUDA 12 with code for the 1080 Ti (`sm_61`). llama.cpp then lists the 1080 Ti once, under CUDA, and the Radeon under Vulkan, and splits the model between them.

**What Duo engine does:** it builds llama.cpp with both Vulkan and CUDA. It also turns on MTP drafting (`--spec-type draft-mtp --spec-draft-n-max 2`), which uses the small draft head that ships inside Unsloth's GGUF to guess the next tokens and check them in one pass. The benchmark also tries 1 draft and no drafting, and keeps whichever decodes fastest.

---

## What the benchmark measures

Four setups are tested, each in a fresh server:

| Setup | What it is |
|---|---|
| `stock` | The command used before: both cards on Vulkan, `--tensor-split 15,10`, `--n-cpu-moe 8`, 128K context |
| `vulkan-fit` | Both cards on Vulkan, `--fit` placement, MTP drafting, Hermes caching |
| `duo` | Radeon on Vulkan + 1080 Ti on CUDA, `--fit`, MTP drafting, Hermes caching |
| `gaming` | 1080 Ti alone on CUDA with a GPU expert cache (`--moe-cache-fit`), MTP drafting |

For each one, the benchmark records:

- **Decode speed:** tokens per second while writing a reply.
- **Prompt speed:** tokens per second while reading a long prompt (about 16K tokens).
- **Hermes replay:** a 10-turn session shaped like Hermes. It has a ~15K-token system prompt, about 3K tokens of tool output per turn, and a side request every two turns. For every turn, it records the time to the first token and how many tokens had to be processed again.
- **Memory per card**, how many pieces the work was split into, and where `--fit` placed everything.

Then it takes the fastest setup and tries 128K, 256K, 512K and 1M of context. `start-engine.sh` uses the largest context that still keeps at least 90% of the 128K speed.

### Compare it with what you run now

The replay test works against any OpenAI-style server, Ollama included:

```bash
python3 engine.py replay --url http://localhost:11434 --model-name <your Ollama model name>
python3 engine.py replay --url http://localhost:8080      # Duo engine, after ./start-engine.sh
```

If the first-token time climbs with every turn, that server is re-reading the whole chat.

---

## Using it with Hermes

**[HERMES-SETUP.md](HERMES-SETUP.md)** is written for the Hermes agent itself: the exact start commands for normal and gaming mode, systemd units that switch between them, the config.yaml keys, an orchestrator rule for SOUL.md, and what slows turns down on a local model. Point Hermes at it.

`hermes-settings.txt` holds the exact values for your run. In short:

- **Base URL:** `http://<desktop-ip>:8080/v1`. A Tailscale name works too.
- **context_length:** the context `start-engine.sh` uses, 131072 or more.
- **Compression:** threshold 0.85, target_ratio 0.35. Hermes compresses at 75% for models under 512K, so a bigger window plus a later threshold means far fewer compressions.

### Faster Hermes turns: `./install.sh turns`

After a full run, this tunes the engine for what Hermes feels most: the wait for each reply.

```bash
./install.sh turns --model /path/to/Qwen4-35B-A3B-...-00001-of-00002.gguf             # at the context results.md chose
./install.sh turns --model /path/to/Qwen4-35B-A3B-...-00001-of-00002.gguf --ctx 262144   # at 256K
```

It takes about 15 minutes and tries:

| Setup | What changes |
|---|---|
| `now` | What `start-engine.sh` runs now, measured again so the comparison is fair |
| `fit` | The engine places everything across both cards, no MTP, prompt read in 1024-token chunks, the RAM part loaded outright |
| `experts-split-ub1024`, `-ub2048` | Every layer's attention and KV cache on the Radeon, and only experts on the 1080 Ti. It starts from an estimate, then adds expert layers to each card while the server still starts, keeping one layer's worth free on the Radeon for the desktop |

Why `experts-split`: Qwen4's sparse attention (it reads only the parts of a long chat that matter) needs Turing or newer on CUDA. With even one attention layer on the 1080 Ti, llama.cpp turns it off for the whole model. Experts are plain matrix work, which the 1080 Ti does well. On the desktop (Dec 18, 128K) it cut the wait for the first token from 4.3-5.6 s to about 2.8 s per turn, but replies were written at 29 tok/s against 43.

Setups are ranked by a whole turn: the wait for the first token plus writing a 150-token reply, since a faster read can come with slower writing. If one is at least 5% faster than `now`, `start-engine.sh` is rewritten, and `start-gaming.sh` gets the same context if gaming mode starts at it. Results go to `turns-results.md`.

### Gaming mode: the 35B or a small model? `./install.sh gaming`

Gaming mode runs on the 1080 Ti alone. The 35B keeps the same brain but slows down; a small model like `qwen3.5:9b` fits the card and stays fast but is weaker at agent work. This compares them at the main engine's context, with thinking off:

```bash
./install.sh gaming --model /path/to/Qwen4-35B-A3B-...-00001-of-00002.gguf --gaming-model qwen3.5:9b
```

`--gaming-model` takes an Ollama name (it reads Ollama's copy) or a `.gguf` path. `gaming-results.md` shows turn time, reply speed and a small agent check: the right tool with the right argument on 8 prompts, one of which needs no tool. It writes `start-gaming-small.sh` and leaves `start-gaming.sh` alone; to switch, point `duo-gaming.service` at the small script.

### Drafting, the idea borrowed from Basalt: `./install.sh dflash`

Basalt, a Blackwell-only engine, gets much of its speed from a small DFlash-2 drafter: it guesses the next few tokens and the big model checks them in one pass. Its FP4 kernels don't carry over to a 7800 XT or a 1080 Ti, but the drafter does, since llama.cpp runs DFlash-2 drafters too. This test adds one to your engine as `start-engine.sh` runs it now:

```bash
./install.sh dflash --model /path/to/Qwen4-35B-A3B-...-00001-of-00002.gguf
```

It finds a Qwen4-35B-A3B DFlash-2 draft on disk, or asks before downloading one (under 1 GB; community conversions of RadixArk's drafter).

What the desktop runs found (Dec 19): the drafters guess well (MTP keeps ~92% of its guesses on JSON and writes it at 83 tok/s instead of 48), but they made prompt reading slower. `./install.sh profile` showed why: with a drafter loaded, the Radeon needs more than its 16 GB (the drafter's weights, its cache and buffers come on top of today's 14.8 GB). The driver doesn't refuse that. It quietly moves the overflow into system RAM, and the Radeon then reads it over PCIe, so even simple steps ran ~17 times slower with DFlash, and MTP's cost grew with the chat.

So the test now:

1. makes an 8-bit (Q8_0) copy of a BF16 drafter with `llama-quantize` (built the first time if it's missing)
2. gives `now`, the 8-bit DFlash-2 drafter on the Radeon, and MTP with 2 and 3 tokens a quick check each: prompt reading speed, prose and JSON writing speed, drafted tokens kept, and how much Radeon memory it takes
3. for every drafter that takes more Radeon memory than `now`, tries it again with enough expert layers moved from the Radeon to RAM to stay at today's size (`-fit` in the results)
4. runs the full Hermes turn test and the tool-call check on `now` and on the best drafting setup

If one is at least 5% faster per turn with the same tool-call score, `start-engine.sh` is rewritten and the old one is kept as `start-engine-before-dflash.sh`. Results go to `dflash-results.md`. Use `--qwen-draft PATH` for a draft file you already have.

### More speed from the current engine: `./install.sh speed`

Run it after `dflash`. It starts from what `start-engine.sh` runs and gives each idea a quick check (prompt reading, prose and JSON writing speed, Radeon and 1080 Ti memory):

- **Vulkan switches**, one at a time (keepalive and the transfer queue; the others were slower twice and are no longer tried)
- **2 drafted tokens a step** instead of 3, and **CPU threads**
- **The Radeon's final word-picking layer:** on the 8-bit integer dot kernels (patch 0005)
- **A lighter drafter:** it scores only the 65,536 or 32,768 most common tokens (patch 0004)
- **Faster hand-offs between the cards:** the engine's hand-off patch (below), one wait per crossing instead of about three
- **Where the time goes:** each card's own work, the hand-offs and the rest, per writing step, with and without the faster hand-off
- **Fewer hand-offs between the cards:** the linear-attention layers wholly on the 1080 Ti (needs the patch below)
- **Basalt's hot experts:** 2, 4 or 6 more expert layers go to RAM, and the Radeon memory they free becomes llama.cpp's MoE expert cache (`--moe-cache-mib`). The cache holds the experts that each layer in RAM uses most, so most of a token's experts still run on the card while the card covers more layers than it could hold whole. The best size is then tried with the CPU working out 25% or 50% of the misses itself. The report shows the cache's hit rate.

Thinking is on in every speed check and in the tool-call check, as the local worker runs it (up to 1024 thinking tokens, the same cap as `duo-engine.service`). The estimated and full turn times add the thinking time, so writing speed counts for more than it did with thinking off.

Then it combines the winners, runs the full Hermes turn test on `now` and on the best setup, and rewrites `start-engine.sh` if that is at least 4% faster per turn with the same tool-call score (the old one is kept as `start-engine-before-speed.sh`). Results go to `speed-results.md`. Runs differ by about 10% from one to the next, so a small win can be noise.

### Glimmer 1.5 as the local worker? `./install.sh glimmer`

Meta's Muse Glimmer 1.5 30B (dense, Apache 2.0, Dec 18, 2026) scores higher than Qwen4-35B-A3B on agent coding benchmarks and, by early reports, finishes tasks in about half the tokens. This test puts it next to your current engine:

```bash
./install.sh glimmer --model /path/to/Qwen4-35B-A3B-...-00001-of-00002.gguf
```

It finds Glimmer and its DFlash-2 draft model on disk, or asks before downloading them (about 17.5 GB together). Then it measures, at 256K unless you pass `--ctx`:

- `qwen-now`: your Qwen engine as `start-engine.sh` runs it now
- `glimmer`: Glimmer 1.5 on both cards
- `glimmer-dflash2`: Glimmer 1.5 with the DFlash-2 drafter (`--spec-type draft-dflash`)
- the largest context Glimmer starts at: 256K, 512K and 1M (skipped with `--quick`)

Each runs with thinking on, the way the local worker runs (up to 1024 thinking tokens; Glimmer at reasoning effort medium). A turn is the time to the first token, plus the thinking on one worker task, plus a 150-token answer, so a model that thinks less gets credit for it. `qwen-now` is whatever `./install.sh speed` (or `dflash`, or `turns`) last put in `start-engine.sh`, and Glimmer gets the engine's fast hand-off too. The test brings the build up to date with the patches first. Each also gets the 8-prompt tool-call check, with thinking on. Results go to `glimmer-results.md`, and the faster Glimmer setup goes to `start-glimmer.sh` on port 8080. `start-engine.sh` stays as it is. Use `--glimmer-model` and `--glimmer-draft` for files you already have.

Speed per turn is only half the question, since Glimmer may need fewer turns. [HERMES-TASK-TEST.md](HERMES-TASK-TEST.md) has Hermes run the same three real tasks on each model and compare whole-task time, tokens and whether the answer was right.

### Faster Glimmer on both cards: `./install.sh glimmer-tune`

A dense model reads all of its weights for every token, so on these cards Glimmer writes about 25 tok/s on its own. The DFlash-2 drafter is what lifts it: it guesses a few tokens ahead and the big model checks them in one pass, which took thinking to about 36 tok/s on Dec 20. `glimmer-tune` tunes around that:

1. where one written token's time goes on each card, against the time its weights take to read at that card's full memory speed (for information)
2. the layer split with DFlash-2, as `start-glimmer.sh` runs it now
3. drafting 2, 4, 5, 6 or 8 tokens at a time instead of 3
4. prompt batches of 512 and 2048
5. full worker turns and the tool-call check for the old setup and the best new one
6. the largest context it starts at: 256K, 384K, 512K, 768K and 1M (skipped with `--quick`), trying a smaller prompt batch when a size doesn't start

```bash
./install.sh glimmer-tune
```

Setups are compared on the time to read 2,500 new tokens, think 600 tokens (what Glimmer thinks on a worker task at medium effort) and write a 150-token answer, since the same model thinks a different amount from one load to the next. Results go to `glimmer-tune-results.md`. If the best setup wins on full turns, it goes to `start-glimmer.sh`, and the old one is kept as `start-glimmer-before-tune.sh`. `start-engine.sh` doesn't change. The report marks any setup where the Radeon's driver may be moving memory to system RAM.

`./install.sh kernel-bench` times llama.cpp's own matrix kernels on each card, for each weight type in the model the last Glimmer test loaded: one token at a time, and five at a time (the big model checking four drafted tokens). It reports how fast each reads its weights against the card's memory speed, so a slow kernel shows up by name. On the 1080 Ti it also tries eight block shapes for the q4_K kernel and the engine's own q4_K kernel (patch 0008), checks each against the CPU, times each from 1 to 8 tokens, and keeps the fastest in `work/duo-kernel.json` if it beats llama.cpp's own by 3% or more. `start-glimmer.sh` and `glimmer-tune` then use it; `start-engine.sh` doesn't change. Results go to `kernel-bench-results.md`. It builds llama.cpp's `test-backend-ops` once, without rebuilding the engine.

`./install.sh radeon-tune` does the same job for the Radeon, which kernel-bench can't time: its 33 MB test matrix fits in the 7800 XT's 64 MB Infinity Cache, so it reads faster than the card's memory. It tries the engine's own q4_K shader for the Radeon (patch 0009) alone, with 4 waves a workgroup, with 2 rows a workgroup and with 32-wide waves, against llama.cpp's own with and without 4 waves a workgroup. (The Dec 20 run ruled out more rows, 32-wide waves and the plain dequant path for llama.cpp's own shader.) Each is first checked against the CPU with llama.cpp's kernel test on the Radeon, then timed inside Glimmer itself (no drafter, timing every part of each written token), with llama.cpp's own run at the start and again at the end to show the noise. Then llama.cpp's own and the engine's own each run once more with llama.cpp's Vulkan timer on every kernel, which shows how fast each of Glimmer's q4_K mat-vecs reads its weights and what else takes the Radeon's time. A setting has to beat llama.cpp's own by 3% and by more than the noise to be kept in `work/duo-kernel.json` and `start-glimmer.sh`. Results go to `radeon-tune-results.md`. Each run loads Glimmer again, about 20 minutes in all.

`./install.sh glimmer-split` starts from what `start-glimmer.sh` runs, drafter and all, and moves Glimmer's layers onto the Radeon a step at a time: 57 (about the share `--fit` picks), 61, 65 and so on up to 81% of the layers, with the drafter over both cards as `start-glimmer.sh` has it (on Dec 20, putting all of the drafter on the Radeon made Glimmer check its drafts about 2.6 times slower at every share). `--fit` shares the layers by each card's free memory, which on Dec 20 left the Radeon about 5 GB free, and the Radeon reads each GB of weights about 1.4 ms per token faster than the 1080 Ti. It stops at the first share where the Radeon is full (above 15 GB in use, or its driver taking system RAM, which slows it down without saying so). The best share then runs full worker turns against `start-glimmer.sh`, and replaces it if it is 2% faster; the old one is kept as `start-glimmer-before-split.sh`. Results go to `glimmer-split-results.md`.

`./install.sh kernel-turns` runs full Glimmer worker turns from `start-glimmer.sh` three times: with the 1080 Ti kernels from before kernel-bench's multi-token kernel (the vector kernel for one token, 2 warps x 4 rows for the drafter's checks), with the ones kernel-bench chose now, and with the ones from before again to show the noise. It keeps the new ones in `start-glimmer.sh` only if their turn is 2% faster and faster by more than the noise, and otherwise puts the old ones back. Results go to `kernel-turns-results.md`. Turns are compared with the thinking held at 600 tokens, because a new kernel adds numbers in another order and the model can then think longer or shorter, which isn't speed (on Dec 20 the new kernels thought 774 tokens against 578 and lost on the raw turn while writing just as fast). `--kernels 15 14` tests given options. `./install.sh kernel-set 15 14` puts a choice straight into `start-glimmer.sh` with no test.

`./install.sh prompt-tune` times the wait for the first token of a Hermes turn (about 3,000 new tokens each turn after an ~15,000-token system prompt), which is about a quarter of a Glimmer worker turn. The two cards only work on a prompt at the same time when llama.cpp cuts one batch into several pieces and hands them down the cards like an assembly line, and with `-b 2048` a 3,000-token turn is two batches, the second a single piece. It tries pieces of 256 to 1024 tokens in batches of 4096 and 8192, checks that the Radeon stays under 15 GB, runs full worker turns for the best against `start-glimmer.sh`, and replaces it on a 2% win (the old one is kept as `start-glimmer-before-prompt.sh`). Results go to `prompt-tune-results.md`. Full turns are compared with the thinking held at 600 tokens, as in kernel-turns.

`./install.sh two-workers` tests two Hermes subagents on Glimmer at the same time. With `start-glimmer.sh` as it is (`-np 1`) the second request waits for the first. With `-np 2 -kvu` both are written in the same steps from one shared 256K context pool, so it takes no more memory, and each weight the cards read serves both workers. It also tries drafting 3 ahead with two workers, which keeps each step at 8 tokens, the most the cards' one-pass kernels take. Each worker request has ~3,000 tokens of its own context and writes exactly 700 tokens, so thinking length doesn't count. If two at once is 15% faster, one worker alone isn't more than 5% slower, the Radeon doesn't fill and the tool check runs, it writes `start-glimmer-two.sh`; `start-glimmer.sh` is never changed. Results go to `two-workers-results.md`.

On Dec 20 the first run showed the 1080 Ti's q4_K kernel at 51% of its memory speed for one token and 34% for five, with the card at full memory clock. Each 1080 Ti kernel needs 54 to 106 registers a thread in llama.cpp's shapes, so few warps fit on each of its units at once, and fewer warps means fewer memory reads in flight. The Radeon's numbers in that test came out above its memory speed: a 33 MB test matrix stays in its 64 MB Infinity Cache, so the test can't judge the Radeon. The per-card timing in `glimmer-tune --timing-only` does.

`--timing-only` runs only step 1 and writes `glimmer-timing-results.md`, in a few minutes.

`--tensor` also tries tensor parallelism (`-sm tensor`, with patch 0007): every layer split across both cards so they read at the same time. On the Dec 20 run it was slower: 20 to 23 tok/s without the drafter, which aborts with it, and slower prompt reading. Each token needs about 100 hand-offs between the cards through system memory, since a Radeon and a GeForce can't copy to each other directly, and those cost more than reading in parallel saves.

### Switching Hermes' model: `./install.sh use-glimmer` and `use-qwen`

`./install.sh use-glimmer` makes `start-engine.sh`, which `duo-engine.service` runs on port 8080, start Glimmer through `start-glimmer.sh`, so later Glimmer tuning carries over. The Qwen script is kept as `start-engine-qwen.sh`, and `./install.sh use-qwen` puts it back. Either one restarts `duo-engine.service` if it's running. Hermes needs no new address: the port and context stay the same. Gaming mode is unchanged.

### Gaming mode

Before you start a game, run:

```bash
./start-gaming.sh
```

It stops the two-card server and serves the model from the 1080 Ti alone, on the same port, so Hermes keeps working without any change. Most experts live in RAM in this mode, so it's slower. When you're done gaming, run `./start-engine.sh` again.

### Optional: a spare card for Hermes' side jobs (a P620 or T1000)

Hermes sends small side requests between your turns, such as chat titles, web page summaries and session search. The main engine answers one request at a time, so each of those waits in line in front of your real reply. A small spare NVIDIA card can take some of them instead, so they run at the same time.

When `nvidia-smi` shows a second NVIDIA card, the installer:

1. adds that card's chip to the CUDA build if it differs from the 1080 Ti's (a P620 is Pascal like the 1080 Ti, so nothing changes; a T1000 adds `sm_75`),
2. pins the main engine to the 1080 Ti on CUDA, so the small card never ends up running the 35B,
3. picks a model the card can hold and downloads it after asking:

   | Card memory | Model | Hermes jobs it takes |
   |---|---|---|
   | 2 GB (Quadro P620) | `unsloth/Qwen3.5-2B-GGUF` Q4_K_M, about 1.3 GB, 8K context | chat titles only |
   | 4 GB (T1000) | `unsloth/Qwen3.5-4B-GGUF` Q4_K_M, about 2.7 GB, 16K context | titles, page summaries, session search |
   | 8 GB | `unsloth/Qwen3.5-4B-GGUF` Q8_0, two 32K slots | titles, page summaries, session search |

4. starts it on the small card with thinking off, measures it, and writes `start-side.sh` and `side-results.md`,
5. adds an `auxiliary:` block to `hermes-settings.txt` that sends those jobs to port 8081.

A 2 GB card only takes titles because it reads long text slowly. A web page would take longer there than on the main engine, even counting the wait. Compression always stays on the main model: it has to read the whole chat, and the 35B writes better summaries.

The gain is small. The side card doesn't make the main model faster or give it more context; it only keeps small jobs from queueing in front of your reply.

If the full test already ran before you plugged the card in, set up just the side model:

```bash
./install.sh side
./start-side.sh
```

Then run `./install.sh` once more, so `start-engine.sh` is pinned to the 1080 Ti. The side model stays loaded in gaming mode too.

The slot's speed doesn't matter for this: a PCIe x1 slot only slows the first load by a few seconds. A full-length card fits an x1 slot that is open at the end. A closed x1 slot needs an x1-to-x16 riser with its own SATA or Molex power plug, and cheap risers can cause PCIe errors.

---

## Dashboard

`dashboard/server.py` serves a status page on port 8090 (open `http://<desktop-ip>:8090` on the LAN). It shows which mode is running, the engine and side-model health, each card's load, memory and temperature, live reading and writing speeds with the share of drafted tokens kept and of prompts reused from the cache, what `start-engine.sh` runs, and the latest results of `turns`, `dflash` and `speed`. Python standard library only.

```bash
cp systemd/duo-dashboard.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now duo-dashboard.service
```

Live speeds need the engine started with `--metrics`; the units in `systemd/` do that.

---

## Options

```bash
./install.sh [options]          # or: python3 engine.py [options]
```

| Option | What it does |
|---|---|
| `--quick` | Shorter benchmark (about 15 minutes after the build). Skips the MTP and context tests |
| `--ollama NAME` | Uses the GGUF that Ollama already downloaded, such as `qwen4:35b-a3b` |
| `--model PATH` | Uses a GGUF you already have (the first file, if it's split) |
| `--quant Q` | Which Unsloth file to download (default `UD-Q4_K_M`) |
| `--ctx N` | Context for the speed tests (default 131072) |
| `--only a,b` | Tests only some setups, such as `--only duo,gaming` |
| `--no-cuda` | Builds Vulkan only. Both cards still work, the 1080 Ti on Vulkan |
| `--work DIR` | Puts the build, models and logs somewhere else, such as a bigger drive |
| `side` | Sets up only the side model on a spare NVIDIA card, such as `./install.sh side` |
| `gaming` | Compares gaming-mode models on the 1080 Ti, such as `./install.sh gaming --model PATH --gaming-model qwen3.5:9b` |
| `dflash` | Tests drafting (an 8-bit DFlash-2 drafter and MTP, with room made on the Radeon) on the Qwen engine as `start-engine.sh` runs it now, such as `./install.sh dflash --model PATH` |
| `rebuild` | Builds the engine again with the repo's current patches, without the benchmark (only what the patches touch) |
| `speed` | After `dflash`: tries Vulkan switches, drafted tokens, batch size, CPU threads, layers on the 1080 Ti and the hot-expert cache on the current engine, combines the winners, into `speed-results.md` |
| `profile` | After `dflash`: times each Radeon GPU step while a prompt is read, with and without each drafter, into `profile-results.md` |
| `glimmer` | Tests Glimmer 1.5, with and without DFlash-2, against the current Qwen engine, such as `./install.sh glimmer --model PATH` |
| `glimmer-tune` | Tunes Glimmer 1.5 on both cards: drafting depth, prompt batch, context. `--tensor` adds tensor parallelism |
| `kernel-bench` | How fast each card's matrix kernels read each of the model's weight types, against the card's memory speed |
| `radeon-tune` | The Radeon's q4_K mat-vec settings (patch 0009), checked against the CPU and timed inside Glimmer |
| `glimmer-split` | Glimmer's layers shared between the cards by hand, more on the Radeon, keeps the fastest in start-glimmer.sh |
| `kernel-turns` | Full Glimmer worker turns with the 1080 Ti kernels kernel-bench chose against the ones before, keeps the faster |
| `live [--since TIME]` | Every request the engine serves, from its journal: tokens reused and read, read time, tokens written and speed, with full re-reads, very long outputs and queued requests flagged |
| `checkpoints N` | Patch 0010: a restart point every N prompt tokens (2048 works well), so a new job whose prompt changes partway through reuses everything before the last restart point ahead of the change. Builds the engine with the patch, edits start-glimmer.sh and restarts it. `checkpoints 0` takes it out |
| `prompt-diff on` / `off` | Has the engine log where each new prompt first differs from the one it holds, and `live` shows those lines. While it's on, the engine's `/slots` page also shows the prompts it holds, so turn it off after |
| `moe-kernels` | Patch 0016: tries the 1080 Ti's 8 mat-vec block shapes for Qwen4-35B-A3B's q8_0, q5_K and q6_K weights, one token at a time, each checked against the CPU and timed on the model's own shapes with llama.cpp's kernel test. Keeps the fastest (3% or more ahead) in work/moe-kernel.json, then runs `moe-time`, which times Qwen4 without them, with them, and without them again. Changes no start script |
| `moe-time` | Where one written token's time goes for Qwen4-35B-A3B on both cards, no drafter: each card's part, the hand-offs, the time outside the model, and each kind of kernel on both cards (the 1080 Ti's through patch 0015), against what each card must read at its memory speed. Patch 0013 (DUO_CUDA_GRAPHS_OLD=1, CUDA graphs on the 1080 Ti) is kept but off: on Dec 21 it changed nothing (7.4 ms per token either way). Uses Qwen4-35B-A3B UD-Q4_K_XL if it is on disk, else asks before downloading it; `--model PATH` times another MoE (Qwen3-30B-A3B: 96.2 tok/s on Dec 21). Stops the engine while it runs and starts it again after. Writes moe-time-results.md |
| `glimmer-baseline` | The baseline for the plan in [ideas/GLIMMER-PLAN.md](../ideas/GLIMMER-PLAN.md): Glimmer on both cards and on the Radeon alone, with DFlash-2 on, off, drafting 8 and on the CPU; writing speed, tokens kept per check, the cards' idle gap between decodes (patch 0012), memory, tool calls, a 5-step coding task, and KV memory by layer type. Writes glimmer-baseline-results.md |
| `check-cost` | What a drafter check costs: every Glimmer weight shape timed at 1-16 positions on each card, with llama.cpp's kernels, patch 0014 (one-read kernel up to 16 positions) and patch 0018 (shared activations, 5 workgroup shapes), each checked against the CPU first; then Glimmer at drafting 4, patch 0014 at 8, and patch 0018's fastest shape at 4, 8 and 12. Switches start-glimmer.sh only for a 5% win over both runs of today's setup (old one kept as start-glimmer-before-cost.sh). `--kernels-only` skips the Glimmer runs. Writes check-cost-results.md |
| `check-time` | Where one drafter check's time goes: Glimmer with no drafter and drafting 4, 6 and 8 (8 with patch 0014), each check split into the big model's decode, the drafter's decodes and the time between decodes, from patch 0015's timer. Writes check-time-results.md |
| `check-fix` | The 1080 Ti's mat-vec block shapes for 2-8 positions per weight type (patch 0017, `DUO_MMVQ_SHAPE`), each timed on Glimmer's own shapes and checked against the CPU, then Glimmer drafting 4 and 6 with and without them, start-glimmer.sh run twice for the noise, and the drafter's two calls per check timed apart (patch 0015). Switches start-glimmer.sh only for a 5% win over both of its runs (old one kept as start-glimmer-before-fix.sh). Writes check-fix-results.md |
| `tree-probe` | Whether a tree of the drafter's guesses would pay: Glimmer drafts 15 ahead on 28 real prompts, the tool-call check and the coding task while patch 0019 logs the DFlash-2 drafter's candidates and its likeliest next steps at every position; then counts the tokens a check keeps with a single line of 4-15 guesses against trees of 4-32. Read-only for start-glimmer.sh. Writes tree-probe-results.md |
| `draft-info` | What the Glimmer drafter file is (quant, layers, hidden, vocab, own head or shared, d2t map, selector), from its GGUF headers alone. Seconds, read-only, no GPU. Writes draft-info-results.md |
| `draft-tune` | Shrink the drafter's ~11 ms drafting call: census, then smaller requantized copies (Q4/Q3/Q2 by dominant type), whole drafter on the 1080 Ti, a diagnostic whole-drafter-on-Radeon run at a 57% main share with memory recorded (Dec 20: checks 2.6x slower), draft-vocab at 64K/32K with the patch 0004 log line as proof it took, and CUDA graphs (patch 0013). A/B/A against start-glimmer.sh; the best replaces it only on a 2% full-turn win at fixed thinking length with no fewer tool calls (old one kept as start-glimmer-before-draft.sh). Writes draft-tune-results.md |
| `check-cm` | Patch 0020, the Radeon's matrix-core check: checks the kernel against the CPU at 5 workgroup shapes (patch 0021: a shape counts only with the kernel's dispatch line in the log, a clean exit, and an OK for every shape and width, since stock kernels also match the CPU; `DUO_VK_CM` alone now also turns on mat-vec routing to 16 positions, and the activation staging no longer puts a whole wave in one shared-memory bank), times every Glimmer q4_K, q5_K and q6_K weight at 1-16 positions against today's kernels on each card, then runs Glimmer drafting 4, 8, 12 and 15 with the shape fastest at those check sizes (5, 9, 13, 16 positions). Weights patch 0020 doesn't cover are reported by type and size, since the kernel table alone overstates the whole-check gain. Switches start-glimmer.sh only on a 5% win over both runs of today's setup, with no fewer tool calls and the coding task passing (old one kept as start-glimmer-before-cm.sh). `--kernels-only` skips the Glimmer runs. Writes check-cm-results.md |
| `layer-share` | More of Glimmer's layers on the Radeon now that it has memory to spare: start-glimmer.sh, then 77%, 81%, 85% and 89% of the layers on the Radeon (stopping at the first share that fills it past 15,360 MiB or into system RAM), then start-glimmer.sh again. KV types, the drafter and drafting stay as they are, so the model's output doesn't change. The best share replaces start-glimmer.sh only on a 2% win on the estimated turn and then on full worker turns with no fewer tool calls (old one kept as start-glimmer-before-share.sh). Writes layer-share-results.md |
| `giant-test` | The core hypothesis test in [ideas/CORE.md](../ideas/CORE.md): downloads a mixture-of-experts giant and a small model of the same family (`--pair qwen15`, `qwen3`, or both by default; asks first), stops the engine while it runs, and measures whether the giant still decides hard tokens the same way when its routed experts were off on the easy ones. Writes giant-test-results.md |
| `ideas` | The three cheap tests of the new engine ideas in [ideas/README.md](../ideas/README.md): how compressible Glimmer's weights are, what checking 1 to 128 tokens at once costs on the running engine, and copy drafting replayed on Hermes' saved jobs. Read-only; writes ideas-results.md |
| `copy-draft on/off` | Puts llama.cpp's copy drafter (ngram-mod) in front of DFlash-2 in start-glimmer.sh and restarts the engine; `--match 8 --max 16 --min 4` by default. `off` puts DFlash-2 back alone |
| `cache-reuse N` | Adds `--cache-reuse N` to start-glimmer.sh and restarts the engine: when a new chat's prompt differs from the one held only in a few places near its start, the matching stretches after the difference are reused instead of read again. `cache-reuse 0` takes it out. It can't help Glimmer 1.5, whose sliding-window layers keep only recent tokens |
| `use-glimmer` | Make start-engine.sh (the engine Hermes uses on port 8080) run Glimmer; the Qwen script is kept as start-engine-qwen.sh |
| `use-qwen` | Make start-engine.sh run Qwen again |
| `kernel-set ONE CHECKS` | Put a 1080 Ti q4_K kernel choice into start-glimmer.sh with no test (e.g. 15 14) |
| `two-workers` | Two Glimmer workers at once (-np 2, shared context) against one at a time; writes start-glimmer-two.sh if it wins |
| `prompt-tune` | How fast Glimmer reads each Hermes turn with different prompt batch sizes, keeps the fastest in start-glimmer.sh |
| `turns` | After a full run: tries placements and batch sizes for the fastest Hermes turns, such as `./install.sh turns --model PATH --ctx 262144` |
| `--no-side` | Skips the side model even when a third card is plugged in |
| `--side-model PATH` | Uses a small GGUF you already have for the side card |
| `--side-quant Q` | Which quant to download for the side card |

If no model is given, the installer looks for a Qwen4-35B-A3B GGUF in `./work/models`, `~/.cache/huggingface`, `~/models` and `~/Downloads`. If it finds none, it offers to download `unsloth/Qwen4-35B-A3B-GGUF` (about 35 GB).

---

## What the installer does, step by step

1. **Build tools and Vulkan.** It checks for git, cmake, a C++ compiler, Python 3, `lspci` and the Vulkan headers and loader. It lists anything missing and asks before installing it with pacman, apt, dnf or zypper.
2. **CUDA 12.** If an NVIDIA driver answers (`nvidia-smi`) and no CUDA 12 toolkit is found, it offers to download NVIDIA's CUDA 12.9 toolkit (about 5 GB) and unpack it into `./work/cuda-12.9`. It installs no driver and changes nothing outside that folder. If your g++ is newer than CUDA accepts, it offers to add `g++-14` next to it.
3. **llama.cpp.** It clones llama.cpp, pins it to commit `e5d71b5` (18 Dec 2026), applies the patches in `patches/`, and builds `llama-server` and `llama-fit-params`. If the CUDA build fails, it falls back to Vulkan only, so you still get a working engine.
4. **Model.** It uses `--model`, `--ollama`, a local copy, or a download, in that order.
5. **Benchmark.** If Ollama is running, it offers to stop it, so Ollama's memory use doesn't skew the numbers. Then it tests each setup, MTP draft lengths and context sizes.
6. **Report and start scripts.**

### The patch

`patches/0002-duo-layer-devices.patch` is the engine's own change to llama.cpp: `DUO_LAYER_DEVICES="CUDA0:21,22,24-26"` puts whole layers, with their KV cache and recurrent state, on a named card. `./install.sh speed` uses it to move the linear-attention layers wholly to the 1080 Ti, so each token crosses between the cards about 18 to 22 times instead of 38, while the full-attention layers stay on the Radeon and keep sparse attention on. After a `git pull`, `./install.sh rebuild` adds it to an existing build in a few minutes.

`patches/0003-duo-fast-handoff.patch` speeds up the hand-offs between the cards. Each token crosses between the Radeon and the 1080 Ti dozens of times, and llama.cpp handled each crossing with about three waits: for the work to finish, for a blocking read, then for a blocking write. With `DUO_FAST_HANDOFF=1` the read is queued behind the card's own work and the write in front of the other card's work, through pinned host memory, so each crossing waits once. `DUO_SPLIT_TIMING=N` prints, every N writing steps, how long each card worked, how long the hand-offs took and the rest, which `./install.sh speed` shows as "Where a writing step's time goes". `./install.sh speed` brings the build up to date with the patches before it starts.

`patches/0004-duo-draft-vocab.patch`: with `DUO_DRAFT_VOCAB=N` the DFlash drafter scores only the first N tokens of the lm head it shares with the big model. In Qwen's vocabulary those are the most common ones. The drafter's final layer is about a quarter of its work at 65,536 of 248,320 tokens. The big model still checks every guess against its full vocabulary, so the output doesn't change. Only guesses of rarer tokens are lost.

`patches/0005-duo-vk-mmvq-q6.patch`: with `DUO_VK_MMVQ_Q6=1` the Radeon runs q6_K weights (on Qwen4 the 248K-row lm head, the biggest single step of each token) on its 8-bit integer dot kernels. llama.cpp turns those off for q6_K except on Intel cards, because q6_K blocks only have 2-byte alignment.

`./install.sh speed` tries both and keeps them only if the full turn test is faster with the same tool-call score.

`patches/0006-duo-cuda-rms-norm-q8-pascal.patch` fixes a crash on the 1080 Ti. llama.cpp fuses each layer's RMS norm with packing its output to 8 bits, and for models with a hidden size over 2,048 (Glimmer 1.5, not Qwen4-35B-A3B) it launched that kernel with 1024 threads. That version needs about 72 registers a thread, and Pascal allows only 64 at 1024 threads, so CUDA stopped with "too many resources requested for launch". The patch uses 512-thread blocks with more values each (55 to 115 registers, within Pascal's 128). The work per row is the same.

`patches/0007-duo-tensor-parallel-fast-copy.patch`: with `DUO_FAST_HANDOFF=1`, a copy between two cards that can't copy to each other directly (the Radeon on Vulkan and the 1080 Ti on CUDA) queues the read behind the source card's work, waits for that card alone, and queues the write in front of the other card's work. llama.cpp's own fallback waits for both cards and then reads and writes while everything waits. Tensor parallelism (`-sm tensor`) adds up the cards' partial results this way about twice per layer, so this is what makes it worth trying across two kinds of card. `DUO_FAST_COPY_FIRST=1` tries it even between cards of one kind, which is how it was checked here: the same output as the layer split.

`patches/0008-duo-cuda-mmvq-q4k-pascal-shapes.patch`: on Pascal cards (the 1080 Ti), `DUO_MMVQ_Q4K_1=c` (one token) and `DUO_MMVQ_Q4K_N=c` (2 to 8 tokens) pick one of eight block shapes for the q4_K mat-vec kernel: 1, 2, 4 or 8 warps with 1 row each, 1, 2 or 4 warps with 2 rows, or 2 warps with 4 rows. 0, or unset, keeps llama.cpp's own. 1 to 8 keep llama.cpp's kernel and change only how many warps and rows each block gets. 9 to 13 are the engine's own q4_K kernel, with 1, 2 or 4 rows a warp (9, 10, 11), or 2 or 4 rows with the token's values first copied into the block's shared memory (12, 13), which falls back to 10 or 11 when they don't fit in 24 KiB: 8 lanes read one block's 128 bytes of quants as one 16-byte load each, so a warp reads 4 blocks in four 128-byte rows, where llama.cpp's has each thread read two 4-byte words 16 bytes apart. It covers one matrix with no expert ids and an F32 result, including the FFN's gate and up in one pass, and leaves every other case to llama.cpp. Its math was checked against ggml's own q4_K dequantization on the CPU (the same to 4 in a million); kernel-bench checks the CUDA version against the CPU on the card itself before timing it. 14 and 15 are the engine's multi-token kernel for 2 to 8 tokens at once (the big model checking drafted tokens), with 4 or 8 rows a warp: each lane loads its part of every token once per block and keeps it in registers for all its rows, and reads each row's scales as one 16-byte header decoded in registers, where the vector kernel reloads the tokens for every row and reads the scales a byte at a time. They also take the FFN's gate and up in one pass on one token. The CPU check in `tools/q4k-vector-check.cpp` covers its math and its scale decoding too. `./install.sh kernel-bench` picks them.

`patches/0009-duo-vk-q4k-matvec-switches.patch`: switches for the q4_K mat-vec on Vulkan. `DUO_VK_Q4K_ROWS1=r` and `DUO_VK_Q4K_ROWSN=r` set the rows each workgroup computes on the integer dot path for one token and for more (1, 2, 4 or 8); `DUO_VK_Q4K_DROWS1=r` the same on the plain dequant path; `DUO_VK_Q4K_SUBGROUP=32` or `64` the wave width, where the card allows it; `DUO_VK_Q4K_WG=1` a workgroup of 4 waves, `0` of one; `DUO_VK_Q4K_MMVQ1=0` sends one-token q4_K mat-vecs to the plain dequant path and `1` to the integer dot path. Unset keeps llama.cpp's own: on a 7800 XT that is the integer dot path, 1 row per workgroup of one 64-wide wave. Each switch prints a `duo vk q4_K` line when the engine starts. `DUO_VK_Q4K_DUO=1` swaps in the engine's own q4_K x 8-bit shader on the integer dot path (`vulkan-shaders/mul_mat_vec_q4k_duo.comp`): 8 threads share each 256-weight block, and each reads its 16 bytes of weights in one 16-byte load and the matching 32 token values in two, where llama.cpp's reads 4-byte words and works out the block's scales again for every 16 weights. It goes through llama.cpp's own sums and fused operations, so it covers the same cases. It matches the CPU on all 300 of llama.cpp's q4_K mat-vec and fused tests on llvmpipe, and gives the same text as llama.cpp's plain dequant path on a small test model. `DUO_VK_INT_DOT_ANY=1` is a test switch that lets a driver without hardware integer dot (llvmpipe) take that path. `./install.sh radeon-tune` picks them.

`patches/0010-duo-server-checkpoint-every.patch`: models with sliding-window attention, like Glimmer 1.5, keep only recent tokens in most layers, so llama-server can reuse a held prompt only up to a saved restart point (a context checkpoint), and it saves those only at the start of user messages. An agent's long system prompt that changes partway through (a time, a path, its memory) then gets read again in full on every new job. With `DUO_CKPT_EVERY=N` the server also saves one every N prompt tokens, so the new prompt is reused up to the last one before the change. It also logs at info level how far a new prompt matches the held one and how much was reused, which `./install.sh live` shows. Checked on a small model with the same attention layout: a 3,605-token prompt changed at token 2,408 reused 2,303 tokens with the patch and 0 without.

`patches/0001-cuda-internal-ops-emmintrin.patch` changes one line. llama.cpp's CUDA code includes `<immintrin.h>`, which fails to compile with CUDA 12.0 to 12.3 and gcc 12 or newer because of its AMX headers. It only needs `_mm_pause`, which comes from `<emmintrin.h>`. Without the patch, the build stops with a compile error on Ubuntu's and Debian's packaged CUDA 12.0.

---

## Requirements

- Linux (Arch/CachyOS, Ubuntu/Debian, Fedora or openSUSE)
- A Radeon with a Mesa Vulkan driver (RADV)
- For CUDA on the 1080 Ti: NVIDIA's 580-series driver. Without it, the installer builds Vulkan only, and the 1080 Ti needs a working Vulkan driver of its own
- About 48 GB of RAM, about 40 GB of disk for the model, and about 10 GB more for the build and CUDA

---

## Troubleshooting

| What you see | What it means |
|---|---|
| A setup shows `failed` in `results.md` | Its log in `work/logs/<setup>.log` has the reason |
| "this model file has no MTP draft head" | Your GGUF has no draft head, so that setup runs without MTP drafting. Unsloth's files include it |
| The `gaming` setup says "no expert cache" | The GPU expert cache didn't start, so the run went on without it |
| Every setup after the first few shows `failed` | Something started the engine again during the test and took the cards' memory, usually a GPU-switch watcher. The tests now stop `gpu-switch.service` (and any llama-server that comes back) after asking, and start nothing again until you do |
| No `CUDA0` in the device list | The NVIDIA driver or the CUDA 12 toolkit wasn't found, so the 1080 Ti is on Vulkan |
| `start-engine.sh` won't start while a game runs | The Radeon is out of memory. Use `start-gaming.sh` |
| "only one NVIDIA card is visible" from `./install.sh side` | `nvidia-smi` doesn't list the spare card. Reseat it, reboot and check `nvidia-smi` |
| The side model picks the wrong card | Set it by hand: `DUO_SIDE_DEVICE=CUDA1 ./install.sh side` (names from `work/build/bin/llama-server --list-devices`) |

---

## What has been tested

These parts were tested in a cloud container with no real graphics card. It used Mesa's software Vulkan device and a small stand-in Qwen4 model with the same layer types:

- The model runs on Vulkan with flash attention and q8_0 KV, including the sparse attention over selected rows at the real 2048-token budget.
- The Vulkan + CUDA build compiles from scratch through `install.sh`'s own build step, with code for the 1080 Ti (`sm_61`), using CUDA 12.0 and the patch.
- The whole benchmark runs end to end: servers, speed tests, Hermes replay, context sweep, report and start scripts.
- The side-model setup with a P620 and a T1000 faked: it finds the small card by size, picks the model for its memory, adds `sm_75` to the build for a T1000, starts the side server, measures it, writes `start-side.sh` and the Hermes `auxiliary:` block, and a full run writes both start scripts. The CUDA build also compiles with `sm_61;sm_75`.
- **Hermes replay, 5 turns with side requests.** With saved prompts off, each turn after a side request re-read the full chat (3,988, then 5,570, then 7,150 tokens). With `--cache-ram` on, every turn read only its ~790 new tokens.

**Measured on the desktop (Dec 18, 2026)**, 7800 XT on Vulkan + 1080 Ti on CUDA 12.9, Qwen4-35B-A3B UD-Q4_K_XL:

| | Duo engine | Hand-written two-card command | 7800 XT alone |
|---|---|---|---|
| Reply speed | 52.6 tok/s | 41.3 tok/s | ~24 tok/s |
| Prompt reading | 1,179 tok/s | | ~300 tok/s |
| Hermes turn (first token) | 4 to 5.5 s | | 9 to 12 s |

It starts at every context up to 1M (45 tok/s at 128K, 40 at 256K, 32 at 512K, 19 at 1M). MTP drafting was slower on this model (49.8 vs 52.6), so the winning setup leaves it off.

After `./install.sh turns --ctx 262144`: about 2.6 s to the first token per Hermes turn at 256K, flat as the chat grows, and 37.8 tok/s replies (experts-split-ub1024).

Gaming mode, 1080 Ti alone at 256K, thinking off: the 35B did 13.4 tok/s and ~10 s to the first token; Qwen3.5-9B did 44.3 tok/s and ~5 s. Both got all 8 tool-call checks right, so `duo-gaming.service` runs the 9B.

Still **not tested on real hardware**:

- The `turns` tuner's fill step and its `fit` setup (first version measured on the desktop; the fill step is new)
- The `gaming` setup's GPU expert cache
- The Qwen3.5 side models on a real P620 or T1000 beyond the first start
- Whether Hermes picks up the `auxiliary:` keys as written. Check with `hermes config show`

`results.md` and `turns-results.md` show the numbers for your own run.

---

## Repo layout

```
install.sh        one-step installer: system packages, CUDA 12, then engine.py
engine.py         build, model lookup, benchmark, Hermes replay, report, start scripts (Python standard library only)
patches/          our changes to llama.cpp (CUDA build fix, per-layer cards, fast hand-offs, drafter vocab, q6_K kernel choice), applied before building
docs/HERMES-SETUP.md  the guide for the Hermes agent: start commands, config keys, orchestrator and worker rules
docs/HERMES-TASK-TEST.md  three real tasks for Hermes to run on Qwen and on Glimmer 1.5
systemd/          user units for normal mode, gaming mode, the side model and the dashboard (the two modes stop each other)
dashboard/        status page on port 8090: modes, cards, live speeds, latest test results
hermes-tune/      settings tuner run after install.sh: finds the fastest 7800 XT + 1080 Ti split for the engine's llama-server, see hermes-tune/README.md
```

Generated files (`work/`, `results.md`, `turns-results.md`, `gaming-results.md`, `glimmer-results.md`, `dflash-results.md`, `profile-results.md`, `speed-results.md`, `side-results.md`, `start-*.sh`, `hermes-settings.txt`) are ignored by git.
