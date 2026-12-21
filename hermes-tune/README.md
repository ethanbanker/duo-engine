# Hermes tune

Finds the fastest settings for Qwen4-35B-A3B on the desktop (RX 7800 XT + GTX 1080 Ti, Linux, Vulkan): how to split the
model across the two cards, how many expert layers stay in RAM, and how much context fits. It builds nothing itself. It
runs the duo engine's llama-server (`../work/build`, from `install.sh`) when it finds one, and otherwise any Vulkan
llama-server on the machine. Then it writes start scripts and the matching Hermes settings.

Order: run the duo engine's `install.sh` first (done if you already have its results.md), then this.

It changes nothing outside this folder unless you say yes (it asks before downloading llama-server and before stopping Ollama).

## Run it

On the Linux desktop:

```
cd duo-engine/hermes-tune
bash run.sh --ollama qwen4:35b-a3b
```

Use the name `ollama list` shows. Or `bash run.sh --model ~/models/Qwen4-35B-A3B-UD-Q4_K_M.gguf` for a GGUF file, or
plain `bash run.sh` to let it look for one. Add `--quick` for a shorter search without the long-prompt check.
If it can't find a Vulkan llama-server, it offers to download llama.cpp's official Linux Vulkan build into `work/`.

If `vulkaninfo --summary` lists only the 7800 XT, your session is probably limiting Vulkan to the AMD driver
(`VK_ICD_FILENAMES` or `VK_DRIVER_FILES`). The tuner and its start scripts clear those two settings for llama-server
only, so games and the desktop keep them. It always picks the biggest NVIDIA card, so a small card like a 2 GB Quadro
is never used.

## What it does

1. **Both cards, 128K context:** llama.cpp's own `--fit` placement (1 GB and 512 MB margins), then a search over
   `--tensor-split` and `--n-cpu-moe` that keeps every card at least 400 MB free (`--headroom`).
2. **Both cards, 96K:** the same, cheaper. 96K only wins if it's at least 15% faster.
3. **Winner extras:** batch size 1024 and 2048 for faster prompt reading, and MTP drafting if the model file has the
   MTP head (Ollama's copies often don't).
4. **Long-prompt check:** one prompt at about 80% of the window, so 128K is proven, not just started.
5. **1080 Ti only (gaming profile):** the same steps on the 1080 Ti alone, with 8 CPU threads to leave cores for the game.

Every setup is scored as one Hermes turn: about 3,000 new tokens in and 300 out, about 14K tokens deep.

## Afterwards

- `results.md`: every setup tried and the two winners.
- `./hermes-llm.sh normal`: starts the both-cards server on port 8080. `./hermes-llm.sh gaming` before you play swaps
  to the 1080 Ti only. `stop`, `status` and `log` do what they say. Both use the same port and model name.
- `hermes-config.yaml`: merge these keys into Hermes's config.yaml on the micro PC, then restart Hermes.
- Ollama stays stopped after the run. `sudo systemctl start ollama` brings it back. Don't run both at once,
  since Ollama holds GPU memory.

Send `results.md` back and I'll read it with you.
