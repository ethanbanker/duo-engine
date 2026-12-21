# Whole-task test: Glimmer 1.5 against Qwen4 as the local worker

A guide written for the Hermes agent to read and act on. Replace `<desktop-ip>` with the desktop's address.

```text
WHOLE-TASK TEST: GLIMMER 1.5 AGAINST QWEN4 AS THE LOCAL WORKER
===============================================================

For: the Hermes agent. The user wants to know which local model makes the better worker: the one
that finishes real tasks faster, with fewer tokens and correct results. Per-turn speed is in
glimmer-results.md; this test measures whole tasks.

Every task below only reads or writes under ~/.hermes/cache/scratch/task-test/. Don't change
anything else on any machine. Run nothing with sudo.


SETUP
-----

On the desktop, only one engine runs on port 8080 at a time:

  Qwen4:     ~/duo-engine/start-engine.sh --reasoning-budget 1024
  Glimmer:   ~/duo-engine/start-glimmer.sh --reasoning-budget 1024

Start one, wait for curl -s http://<desktop-ip>:8080/health to say ok, run all three tasks on
the local worker profile, then switch to the other and run them again. Run Qwen first.

For each run:
  - start a fresh worker session for each task (no history carried over)
  - same worker profile, same toolsets, same reasoning level (medium) for both models
  - record: wall time from dispatch to result, total tokens for the session (input and output,
    from Hermes' own usage counters for that session), number of tool calls, and whether the
    result is correct by the check listed under the task
  - if a run is still going after 20 minutes, stop it and record "timed out"


THE TASKS
---------

T1. Services (system reading, short)
  "On the desktop, list every systemd unit (system and user) that failed or restarted more
  than once in the last 7 days. For each, give the unit name, how many times, and the cause
  in one line from its journal. Write the result to
  ~/.hermes/cache/scratch/task-test/T1-<model>.md and return a 5-line summary."
  Check: compare with `systemctl --failed` and `journalctl --since -7d` yourself. Correct
  means no failed unit missing and no unit listed that didn't fail or restart.

T2. Code reading (long input)
  "Read ~/duo-engine/engine.py. Explain, in under 250 words, how `./install.sh turns`
  decides which setup start-engine.sh runs: what it measures, how it scores a setup, and what
  must be true before it rewrites the script. Name the functions involved. Write it to
  ~/.hermes/cache/scratch/task-test/T2-<model>.md."
  Check: it must name cmd_turns, turn_test and fill_split. It must say that setups are scored
  by the warm time to the first token plus a 150-token reply, and that the winner has to be at
  least 5% faster than the current setup.

T3. Web research (many tool calls)
  "Find the llama.cpp command-line options for DFlash-2 speculative decoding with Muse Glimmer
  1.5: the flag that turns it on, how the draft model is given, and any option that sets how
  many tokens it drafts. Give each with the source page it came from. Write it to
  ~/.hermes/cache/scratch/task-test/T3-<model>.md."
  Check: it must give --spec-type draft-dflash2, and a way to pass the draft model
  (-md / --spec-draft-model, or the -hf download). Every claim needs a source. An invented
  flag counts as wrong.


REPORT
------

Write ~/.hermes/cache/scratch/task-test/RESULTS.md with one table, and show it to the user:

  | Task | Model | Wall time | Tokens | Tool calls | Correct |

Then one line per task on which model did better and why. Point out where a model used far
more tokens, or where it was fast but wrong. Don't pick a winner on speed alone: a wrong
result that Claude has to send back to Sonnet costs more than a slow right one.
```
