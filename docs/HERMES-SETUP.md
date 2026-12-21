# Hermes setup for the duo engine

A guide written for the Hermes agent to read and act on. Replace `<desktop-ip>` with the desktop's address.

Written when the engine served Qwen4-35B-A3B. `./install.sh use-glimmer` makes the same port serve Glimmer 1.5 30B instead: the address, context and slot rules stay the same, only the model behind them changes.

```text
HERMES SETUP FOR THE DUO ENGINE
================================

For: the Hermes agent on another machine on the network, which uses the desktop (<desktop-ip>,
Arch/KDE) as its local brain. Read all of it before changing anything. Back up
the config and SOUL.md of every profile you change first, and show the user the diff before you restart
the gateway.

What changed: the desktop now runs the duo engine, a llama.cpp build that runs Qwen4-35B-A3B
on both cards at once (7800 XT on Vulkan, 1080 Ti on CUDA 12.9). It replaces Ollama for Hermes.
Measured on the desktop, Dec 18, 2026, at 256K context (start-engine.sh runs experts-split-ub1024):

  - Hermes turns, after the first: ~2.6 s to the first token, flat as the chat grows
    (Ollama setup: 9 to 12 s)
  - replies: 37.8 tok/s (Ollama setup: ~24)
  - context: 256K now; the engine starts at every size up to 1M
  - gaming mode (1080 Ti alone, Radeon free for games): Qwen3.5-9B, 44 tok/s, ~5 s to the first
    token. The 35B on the 1080 Ti alone managed only 13 tok/s and ~10 s, and both got all 8 tool-call
    checks right
  - a small side model on the Quadro P620 (port 8081) writes chat titles

The engine finds the 1080 Ti and P620 through CUDA, so hiding NVIDIA's Vulkan ICD for games
(/usr/share/nvidia-hidden/ plus the pacman hook) does not affect it. Leave that in place.


1. THE SERVERS ON THE DESKTOP
-----------------------------

Repo: ~/duo-engine. The start scripts are made by ./install.sh and ./install.sh turns.
They hold the tuned placement and the context size, so don't add -c to them.

  normal / idle:  ~/duo-engine/start-engine.sh --reasoning-budget 1024        port 8080, both cards
  gaming:         ~/duo-engine/start-gaming-small.sh --reasoning-budget 512   port 8080, 9B on the 1080 Ti
  side model:     ~/duo-engine/start-side.sh                                  port 8081, the P620

  --reasoning-budget N   Qwen thinks before it answers, for at most N tokens. See section 4.

If ./install.sh dflash made start-engine.sh use a drafter, nothing changes for Hermes: same port,
same context, same model name. Replies just come faster.

Both modes serve the same port and the same context, so Hermes needs no change when the mode
switches. In gaming mode the answers come from the 9B, which is weaker at long plans, so leave
big jobs for normal mode or for the sonnet worker. Each script stops whatever already serves its
port before it starts.

Systemd user units are in ~/duo-engine/systemd/. The two modes conflict, so starting
one stops the other:

  mkdir -p ~/.config/systemd/user
  cp ~/duo-engine/systemd/duo-*.service ~/.config/systemd/user/
  systemctl --user daemon-reload
  systemctl --user enable --now duo-engine.service duo-side.service
  sudo loginctl enable-linger $USER       # keeps them running without a desktop login

  switch to gaming:   systemctl --user start duo-gaming.service
  back to normal:     systemctl --user start duo-engine.service
  logs:               journalctl --user -u duo-engine -f

If the units were copied before, copy them again and run daemon-reload: their start commands
changed from -rea off to --reasoning-budget.

Point the existing GPU-switch / idle-mode service at those two switch commands instead of
Ollama. Then stop Ollama for good. Its 9B sat on the 1080 Ti and takes memory the engine needs:

  sudo systemctl disable --now ollama

If port 11435 on the desktop is a router in front of Ollama (choosing the 9B or the 35B), retire
it too. The engine serves port 8080 in both modes.


2. CHANGES TO THE CURRENT HERMES CONFIG
---------------------------------------

The layout this is written for: Claude is the orchestrator with no tools, work goes out by kanban
dispatch to separate worker profiles, and there are three workers: local (Qwen on the desktop),
sonnet and opus. There is no scout. Change only what's listed and keep the rest (the Claude
subscription plugin, deepseek, the fallback chains). Back up each file you change.

a) providers.<name>  (wherever the local worker profile gets its provider)
   - base_url: http://<desktop-ip>:8080/v1     (was :11435)
   - keep api_mode chat_completions and the 300 s stale timeout
   - context length: the -c value in start-engine.sh
     (grep -o -- '-c [0-9]*' ~/duo-engine/start-engine.sh). It's 262144 now, and the
     gaming script uses the same.
   - any model name works: llama-server serves one model whatever name a request uses

b) reasoning level each profile sends
     orchestrator (Claude):  medium
     local worker (Qwen):    medium   (if the profile offers only low and high, pick high; the
                                       engine's budget caps it at 1024 thinking tokens either way)
     sonnet worker:          high
     opus worker:            high
   Never send none or off to the local worker: that turns its thinking off, and its tool use gets
   worse on multi-step jobs.

c) compression, in the local worker profile (and any other profile on the desktop)
     threshold: 0.80        # compress at 80% of the window (gateway hygiene is a net at 85%)
     target_ratio: 0.35     # keep more recent chat after each compression
     protect_last_n: 20
     proactive_prune_tokens: 0   # leave at 0, see section 4

d) how many local jobs run at once
   The engine has one slot. Set the kanban dispatcher (or the local worker profile) so that at
   most one local job runs at a time. Extra local jobs wait in line, and a job that waits too long
   hits the 300 s stale timeout. Sonnet and opus jobs can run beside it.
   Give the local worker max_iterations 60 or so: long local runs fill its context.

e) auxiliary
   - title_generation -> the side model:
       base_url: http://<desktop-ip>:8081/v1
       model: side
       api_key: local
   - Turn off auxiliary tasks that aren't used (voice chat, TTS tags, monitor, profile describer,
     curator if idle). Each one that runs on the desktop takes the engine's only slot, and the
     local worker waits behind it.
   - Keep compression for the local worker on the desktop. The P620 is too small for long text.
   - If auxiliary tasks accept a fallback, add deepseek-flash. Gaming mode keeps port 8080 up, so
     only a powered-off desktop makes them fail.

Then restart the gateway and confirm with: hermes config show


3. RULES FOR THE ORCHESTRATOR AND THE WORKERS
---------------------------------------------

Append to the orchestrator profile's SOUL.md (don't replace what's there). SOUL.md loads once at
session start, as the first part of the system prompt, so it doesn't break the engine's prompt
reuse.

--- begin: orchestrator ---
## How you hand out work

You plan, split the work into kanban tasks, check what comes back, and answer the user. You have no
tools, so every piece of real work goes to a worker.

- local worker (Qwen on the desktop, free): lookups, reading files and logs, summaries,
  routine edits, anything with clear steps. The default.
- sonnet worker: building, hard debugging, multi-step plans, and anything the local worker failed.
- opus worker: only when the user asks for it, or a sonnet worker failed twice.

Rules:
- Send one local task at a time. Wait for its result before you send the next local one.
- If a local task fails or comes back wrong, send it to sonnet with what went wrong. Don't retry it
  on local more than once.
- When the user says they're gaming (the desktop is in gaming mode, a smaller model), keep local tasks
  small: lookups and short summaries. Hold big local jobs or send them to sonnet.
- Write each task so a worker with no history can do it: the goal, exact paths and commands,
  limits, and what to return.
- Ask for a short result (under ~300 words). Large output goes in a file under
  ~/.hermes/cache/scratch/ with the path returned.
- Keep your own replies to the user short and point to files instead of pasting them.
--- end ---

Append to each worker profile's SOUL.md:

--- begin: worker ---
## How you work

- Do the task yourself with your tools. Don't hand it on.
- Return only the result you were asked for, short, plus file paths for anything large.
- If you can't finish, say what stopped you and what you tried, in a few lines.
--- end ---


4. WHAT TAKES TIME ON A LOCAL MODEL
-----------------------------------

One turn is: reading the new part of the chat (~1,000+ tokens per second), thinking (30 to 50
tokens per second), then writing the reply (30 to 50 tokens per second).

- Thinking: the local worker now thinks, because a worker doing multi-step jobs with tools does
  better with it. --reasoning-budget 1024 caps it at about 20 to 30 s per turn at worst; most
  turns use far less. If local jobs feel slow and still come back right, lower it to 512. If they
  come back wrong, raise it to 2048 before you send more to sonnet. Gaming mode caps at 512.
- New input per turn: a 2,500-token tool result costs ~2.5 s just to read. Large outputs go to
  files.
- The start of the chat must stay identical. The engine reuses everything it has already read,
  but only up to the first change. Anything that rewrites earlier messages makes it re-read the
  whole chat (15K to 200K tokens: 15 s to several minutes):
    - each compression (so: a big window, threshold 0.80, target_ratio 0.35)
    - switching model or provider mid-session (a fallback kicking in)
    - changing toolsets mid-session (set them with `hermes tools` before a session)
    - proactive pruning of old tool output (keep proactive_prune_tokens at 0)
- Tool definitions: every enabled toolset sits in the local worker's system prompt. Give it only
  the toolsets it needs.
- Side jobs: titles go to the P620, so they never take the main engine's slot.

The engine keeps up to 8 GB of earlier prompts in RAM (--cache-ram 8192 with context
checkpoints), so an auxiliary task's request doesn't force a full re-read of the worker's chat
afterwards.


5. CHECKS AFTER SETUP
---------------------

  curl -s http://<desktop-ip>:8080/health          {"status":"ok"}
  curl -s http://<desktop-ip>:8080/v1/models       lists the model
  curl -s http://<desktop-ip>:8081/health          side model up
  hermes config show                               the keys from section 2

On the desktop, journalctl --user -u duo-engine -f prints per request "prompt eval time" (tokens
read) and "eval time" (tokens written). If a turn reads far more than its new input, something
earlier in the chat changed (section 4).

To retune after a llama.cpp or model update, on the desktop:
  ./install.sh --model PATH
  ./install.sh turns --model PATH [--ctx 262144]
```
