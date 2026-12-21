#!/usr/bin/env bash
# Duo engine, one step: checks what's missing, asks before installing or downloading anything,
# builds llama.cpp for the 7800 XT (Vulkan) and the 1080 Ti (CUDA 12), then benchmarks and writes start scripts.
#
#   ./install.sh            # full run
#   ./install.sh --quick    # shorter benchmark
#   ./install.sh --ollama qwen4:35b-a3b   # reuse the model Ollama already downloaded
#   DUO_YES=1 ./install.sh  # answer yes to every question (for an unattended run)
#
# Everything lands in ./work next to this file. Nothing outside it changes unless you say yes below.
set -euo pipefail
cd "$(dirname "$0")"
HERE="$PWD"
WORK="$HERE/work"
mkdir -p "$WORK"

say() { printf '%s\n' "$*"; }
ask() {
  if [[ "${DUO_YES:-}" == 1 ]]; then say "$1 -> yes (DUO_YES=1)"; return 0; fi
  local a; read -r -p "$1 [y/N] " a || true; [[ "$a" =~ ^[Yy] ]]
}

[[ "$(uname -s)" == Linux ]] || { say "This installer is for Linux."; exit 1; }

# ---------------------------------------------------------------- build tools and Vulkan
PM=""
for p in pacman apt-get dnf zypper; do command -v "$p" >/dev/null && { PM="$p"; break; }; done

need=()
for t in git cmake make g++ python3 lspci; do command -v "$t" >/dev/null || need+=("$t"); done
[[ -e /usr/include/vulkan/vulkan.h ]] || need+=("vulkan-headers")
ldconfig -p 2>/dev/null | grep -q 'libvulkan.so ' || [[ -e /usr/lib/libvulkan.so || -e /usr/lib/x86_64-linux-gnu/libvulkan.so ]] || need+=("vulkan-loader")

pkgs_for() {
  case "$PM" in
    pacman) echo "git cmake base-devel python pciutils vulkan-headers vulkan-icd-loader vulkan-radeon" ;;
    apt-get) echo "git cmake build-essential python3 pciutils libvulkan-dev mesa-vulkan-drivers" ;;
    dnf) echo "git cmake gcc-c++ make python3 pciutils vulkan-headers vulkan-loader-devel mesa-vulkan-drivers" ;;
    zypper) echo "git cmake gcc-c++ make python3 pciutils vulkan-devel libvulkan1 libvulkan_radeon" ;;
  esac
}
install_pkgs() {
  case "$PM" in
    pacman) sudo pacman -S --needed --noconfirm "$@" ;;
    apt-get) sudo apt-get update && sudo apt-get install -y "$@" ;;
    dnf) sudo dnf install -y "$@" ;;
    zypper) sudo zypper install -y "$@" ;;
  esac
}

if ((${#need[@]})); then
  say "Missing: ${need[*]}"
  if [[ -z "$PM" ]]; then say "Install those with your package manager, then run this again."; exit 1; fi
  say "These packages would be installed with $PM (needs sudo): $(pkgs_for)"
  if ask "Install them now?"; then install_pkgs $(pkgs_for); else say "Stopped. Nothing was changed."; exit 1; fi
fi

# ---------------------------------------------------------------- CUDA 12 for the 1080 Ti
# CUDA 13 dropped Pascal cards like the 1080 Ti, so the build needs a CUDA 12 toolkit.
# Without one the engine still runs both cards, the 1080 Ti just uses Vulkan too.
ARGS=("$@")
args_has() { [[ " ${ARGS[*]+${ARGS[*]}} " == *" $1 "* ]]; }
have_cuda12() {
  for n in "${DUO_NVCC:-}" "$WORK"/cuda-12*/bin/nvcc /usr/local/cuda-12*/bin/nvcc /opt/cuda/bin/nvcc /usr/local/cuda/bin/nvcc "$(command -v nvcc || true)"; do
    [[ -n "$n" && -x "$n" ]] && "$n" --version 2>/dev/null | grep -q 'release 12\.' && return 0
  done
  return 1
}
if ! args_has --no-cuda; then
  if ! command -v nvidia-smi >/dev/null; then
    say ""
    say "No NVIDIA driver found (nvidia-smi). The 1080 Ti needs NVIDIA's 580-series driver for CUDA and for fast Vulkan."
    say "I won't install a driver for you. Building Vulkan only for now."
    ARGS+=("--no-cuda")
  elif ! have_cuda12; then
    say ""
    say "No CUDA 12 toolkit found. It lets the 1080 Ti run NVIDIA's own code instead of Vulkan (CUDA 13 can't build for it)."
    RUN="$WORK/cuda_12.9.1_575.57.08_linux.run"
    URL="https://developer.download.nvidia.com/compute/cuda/12.9.1/local_installers/cuda_12.9.1_575.57.08_linux.run"
    have_run=0; [[ -f "$RUN" ]] && (( $(stat -c %s "$RUN") >= 5800000000 )) && have_run=1
    if (( have_run )); then
      say "The CUDA 12.9 file is already downloaded ($RUN). I can unpack it into $WORK/cuda-12.9."
      q="Unpack CUDA 12.9 into $WORK/cuda-12.9?"
    else
      say "I can download NVIDIA's CUDA 12.9 toolkit (about 5 GB) and unpack it into $WORK/cuda-12.9."
      q="Download CUDA 12.9 into $WORK?"
    fi
    say "This installs no driver and changes nothing outside that folder."
    if ask "$q"; then
      if (( have_run )) || { command -v curl >/dev/null && curl -fL -C - -o "$RUN" "$URL"; }; then
        mkdir -p "$WORK/tmp"
        cuda_unpack() { sh "$RUN" --silent --toolkit --toolkitpath="$WORK/cuda-12.9" --no-man-page --override --tmpdir="$WORK/tmp"; }
        ok=0; cuda_unpack && ok=1
        # NVIDIA's unpacker needs the old libxml2.so.2. Arch moved to a newer libxml2 and ships the old one as libxml2-legacy.
        if (( ! ok )) && ! ldconfig -p 2>/dev/null | grep -q 'libxml2\.so\.2 '; then
          case "$PM" in pacman) xp="libxml2-legacy" ;; *) xp="" ;; esac
          if [[ -n "$xp" ]]; then
            say "NVIDIA's CUDA unpacker needs libxml2.so.2, which your system no longer has. Package $xp adds it next to the new one."
            if ask "Install $xp?"; then install_pkgs "$xp" && cuda_unpack && ok=1; fi
          else
            say "NVIDIA's CUDA unpacker needs libxml2.so.2. Install your distro's libxml2 compatibility package and run this again."
          fi
        fi
        if (( ok )); then
          say "CUDA 12.9 is in $WORK/cuda-12.9"
        else
          say "The CUDA unpack failed. Building Vulkan only."; ARGS+=("--no-cuda")
        fi
      else
        say "The download failed. Building Vulkan only."; ARGS+=("--no-cuda")
      fi
    else
      ARGS+=("--no-cuda")
    fi
  fi
  # CUDA 12.9 accepts gcc up to 14. Newer distros ship gcc 15; an older g++ alongside makes the build cleaner.
  if ! args_has --no-cuda; then
    gv=$(g++ -dumpversion | cut -d. -f1)
    if (( gv > 14 )) && ! command -v g++-14 >/dev/null && ! command -v g++-13 >/dev/null; then
      case "$PM" in pacman) gp="gcc14" ;; apt-get) gp="g++-14" ;; dnf) gp="gcc14-c++" ;; *) gp="" ;; esac
      if [[ -n "$gp" ]]; then
        say "Your g++ is version $gv; CUDA 12 wants 14 or older. Package $gp adds g++-14 next to it."
        if ask "Install $gp?"; then install_pkgs "$gp" || say "Could not install $gp, the build will try anyway."; fi
      fi
    fi
  fi
fi

say ""
exec python3 "$HERE/engine.py" --work "$WORK" ${ARGS[@]+"${ARGS[@]}"}
