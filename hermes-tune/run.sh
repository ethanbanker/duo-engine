#!/usr/bin/env bash
# One step: finds llama-server and the model, tunes both profiles, writes results.md and the start scripts.
#   ./run.sh                          everything
#   ./run.sh --quick                  shorter search
#   ./run.sh --ollama qwen4:35b-a3b   reuse the model Ollama already downloaded
#   ./run.sh --help                   all options
cd "$(dirname "$0")"
command -v python3 >/dev/null || { echo "python3 is needed (sudo apt install python3, or your distro's package)"; exit 1; }
exec python3 tune.py "$@"
