#!/usr/bin/env python3
"""Duo engine: Qwen4-35B-A3B on a Radeon RX 7800 XT + GTX 1080 Ti, tuned for Hermes.

    python3 engine.py                    # everything: build, find the model, benchmark, write start scripts + report
    python3 engine.py --quick            # same, shorter benchmark (about 15 minutes after the build)
    python3 engine.py replay --url URL   # Hermes-style multi-turn test against any OpenAI-style server (Ollama too)
    python3 engine.py side               # only set up the small side model on a spare NVIDIA card (a P620 or T1000)
    python3 engine.py --help             # all options

Only the Python standard library is used. Linux only.
"""

from __future__ import annotations

import struct
import hashlib
import argparse
import json
import os
import random
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LLAMA_REPO = os.environ.get("DUO_LLAMA_REPO", "https://github.com/ggml-org/llama.cpp")
LLAMA_COMMIT = "e5d71b5898c758d9eb3f5a1ab464c41848afb9e7"  # upstream master, 18 Dec 2026
PATCHES = ROOT / "patches"
DEFAULT_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
DEFAULT_QUANT = "UD-Q4_K_M"
PORT = 8080
# Settings that limit Vulkan to one vendor's driver (an AMD-only setup for games, for example) would hide the
# NVIDIA cards from llama-server. The engine drops them for itself and its servers; games keep them.
VK_ONLY_VARS = ("VK_ICD_FILENAMES", "VK_DRIVER_FILES")
SIDE_PORT = 8081
SIDE_TASKS_ALL = ("title_generation", "web_extract", "session_search")


# ---------------------------------------------------------------- console

def say(msg=""):
    print(msg, flush=True)


def die(msg):
    say(f"\nERROR: {msg}")
    sys.exit(1)


def ask(q, default=False):
    if os.environ.get("DUO_YES") == "1":
        return True
    if not sys.stdin.isatty():
        say(f"{q} -> no (nobody to answer; set DUO_YES=1 to answer yes)")
        return False
    a = input(f"{q} [{'Y/n' if default else 'y/N'}] ").strip().lower()
    return default if not a else a.startswith("y")


def run(cmd, cwd=None, env=None, capture=False, check=False, log=None):
    say("  $ " + " ".join(shlex.quote(str(c)) for c in cmd))
    if log:  # show the output and keep a copy, so a failed build can be read afterwards
        with open(log, "a") as f:
            f.write("$ " + " ".join(str(c) for c in cmd) + "\n")
            p = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, errors="replace")
            for line in p.stdout:
                sys.stdout.write(line)
                f.write(line)
            p.wait()
        if check and p.returncode != 0:
            die(f"command failed ({p.returncode}): {cmd[0]}, see {log}")
        return p.returncode, ""
    if capture:
        p = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, errors="replace")
    else:
        p = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env)
    if check and p.returncode != 0:
        die(f"command failed ({p.returncode}): {cmd[0]}" + (f"\n{p.stdout[-3000:]}" if capture else ""))
    return p.returncode, (p.stdout if capture else "")


# ---------------------------------------------------------------- system

def detect_system():
    info = {"gpus": [], "ram_gib": None, "cpu": "", "nvidia_driver": None, "nvcc": None}
    if shutil.which("lspci"):
        out = subprocess.run(["lspci"], stdout=subprocess.PIPE, text=True).stdout
        info["gpus"] = [l.split(": ", 1)[-1] for l in out.splitlines() if re.search(r"VGA|Display|3D", l)]
    try:
        info["ram_gib"] = round(int(re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text()).group(1)) / 2**20, 1)
        m = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())
        info["cpu"] = m.group(1).strip() if m else ""
    except OSError:
        pass
    if shutil.which("nvidia-smi"):
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout.strip()
        info["nvidia_driver"] = out or None
    info["nvidia"] = nvidia_cards()
    nvcc = find_nvcc()
    if nvcc:
        info["nvcc"] = f"{nvcc[0]} (CUDA {nvcc[1]})"
    return info


def nvidia_cards():
    """every NVIDIA card nvidia-smi sees: index, name, uuid, MiB, compute capability ('6.1', '7.5' or '')"""
    if not shutil.which("nvidia-smi"):
        return []
    for fields in ("index,name,uuid,memory.total,compute_cap", "index,name,uuid,memory.total"):
        r = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        if r.returncode == 0 and r.stdout.strip():
            cards = []
            for line in r.stdout.strip().splitlines():
                f = [x.strip() for x in line.split(",")]
                cc = f[4] if len(f) > 4 and re.match(r"\d+\.\d+$", f[4]) else ""
                if not cc:  # old drivers have no compute_cap field
                    cc = "6.1" if re.search(r"GTX 10|TITAN X|Quadro P\d{3,4}|P[1-6]000", f[1]) else \
                         "7.5" if re.search(r"T400|T600|T1000|T2000|RTX 20|GTX 16|Quadro RTX|Tesla T4", f[1]) else ""
                try:
                    mib = int(float(f[3]))
                except ValueError:
                    mib = 0
                cards.append({"index": f[0], "name": f[1], "uuid": f[2], "mib": mib, "cc": cc})
            return cards
    return []


def nvidia_roles(cards):
    """(main card, side card): the biggest card runs the 35B; a second, smaller NVIDIA card (the T1000) gets the side model"""
    if not cards:
        return None, None
    order = sorted(cards, key=lambda c: c["mib"], reverse=True)
    return order[0], (order[1] if len(order) > 1 else None)


def cuda_archs(cards):
    """sm_61 for the 1080 Ti always, plus whatever else is plugged in (sm_75 for a T1000)"""
    archs = {"61"}
    for c in cards:
        if c.get("cc"):
            archs.add(c["cc"].replace(".", ""))
    return ";".join(sorted(archs))


def find_nvcc():
    """(path, 'major.minor') of a CUDA 12 nvcc, which still builds for the 1080 Ti (sm_61); CUDA 13 dropped Pascal"""
    cands = [os.environ.get("DUO_NVCC", "")]
    cands += [str(p) for p in sorted((ROOT / "work").glob("cuda-12*/bin/nvcc"), reverse=True)]
    cands += [str(p) for p in sorted(Path("/usr/local").glob("cuda-12*/bin/nvcc"), reverse=True)]
    cands += ["/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc", shutil.which("nvcc") or ""]
    for c in cands:
        if c and Path(c).is_file():
            out = subprocess.run([c, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
            m = re.search(r"release (\d+)\.(\d+)", out)
            if m and m.group(1) == "12":
                return c, f"{m.group(1)}.{m.group(2)}"
    return None


GLIBC_MATH = ("sinpi", "cospi", "rsqrt")  # glibc 2.41+ declares these noexcept; CUDA 12's headers don't, so nvcc stops


def fix_cuda_for_glibc(nvcc_path, mathcalls=("/usr/include/bits/mathcalls.h", "/usr/include/x86_64-linux-gnu/bits/mathcalls.h")):
    """CUDA 12 math headers clash with newer glibc (2.41+), which now declares sinpi, cospi and rsqrt itself.
    Give CUDA's declarations the same noexcept. Only touches the CUDA copy inside work/, only for functions glibc declares."""
    top = Path(nvcc_path).resolve().parent.parent
    if (ROOT / "work").resolve() not in top.parents:
        return  # a system CUDA: leave it alone
    glibc = "".join(Path(m).read_text(errors="replace") for m in mathcalls if Path(m).is_file())
    fns = [f for f in GLIBC_MATH if re.search(r"__MATHCALL\w*\s*\(\s*" + f + r"\s*,", glibc)]
    if not fns:
        return
    macro = ("#ifndef __DUO_GLIBC_NOEXCEPT\n#if defined(__cplusplus)\n#define __DUO_GLIBC_NOEXCEPT noexcept(true)\n"
             "#else\n#define __DUO_GLIBC_NOEXCEPT\n#endif\n#endif\n")
    pats = [re.compile(r"(\b" + ty + r"\s+" + name + r"\((?:const\s+)?" + ty + r"\s+\w+\))(?!\s*__DUO)")
            for f in fns for name, ty in ((f, "double"), (f + "f", "float"))]
    heads = []
    for base in ["targets/*/include/crt", "include/crt"]:
        heads += [h for n in ("math_functions.h", "math_functions.hpp") for h in top.glob(f"{base}/{n}")]
    total = 0
    for h in heads:
        if h.is_symlink() or not h.is_file():
            continue
        lines, n = h.read_text(errors="replace").split("\n"), 0
        for i, line in enumerate(lines):
            if "__device_builtin__" in line or "__func__(" in line:  # CUDA's declarations and its host fallbacks
                for pat in pats:
                    line, k = pat.subn(r"\1 __DUO_GLIBC_NOEXCEPT", line)
                    n += k
                lines[i] = line
        if n:
            h.write_text(macro + "\n".join(lines))
            total += n
    if total:
        say(f"  matched CUDA's {', '.join(fns)} to your newer glibc ({total} lines in its math headers)")


def cuda_host_compiler(cuda_ver):
    """a g++ that this CUDA 12 release accepts, or None to use the default with -allow-unsupported-compiler"""
    minor = int(cuda_ver.split(".")[1])
    max_gcc = 12 if minor <= 3 else 13 if minor <= 7 else 14  # CUDA 12.0-12.3: gcc 12, 12.4-12.7: 13, 12.8+: 14
    for c in [f"g++-{v}" for v in range(max_gcc, 10, -1)] + ["g++"]:
        p = shutil.which(c)
        if not p:
            continue
        out = subprocess.run([p, "-dumpversion"], stdout=subprocess.PIPE, text=True).stdout.strip()
        try:
            if int(out.split(".")[0]) <= max_gcc:
                return p
        except ValueError:
            pass
    return None


def vram_used_mib():
    """VRAM in use per card from the drivers, before we start: {'amd': MiB, 'nvidia': MiB}"""
    out = {}
    for p in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")):
        try:
            out.setdefault("amd", int(p.read_text()) / 2**20)
        except OSError:
            pass
    if shutil.which("nvidia-smi"):
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout.strip()
        if r:
            out["nvidia"] = float(r.splitlines()[0])
    return out


def card_mem(nv_uuid=None):
    """memory in use now, from the drivers: the Radeon's VRAM and GTT (system RAM it has taken over), and one NVIDIA card's"""
    out = {}
    for d in sorted(Path("/sys/class/drm").glob("card*/device")):
        try:
            if (d / "mem_info_vram_used").exists() and "radeon" not in out:
                out["radeon"] = int((d / "mem_info_vram_used").read_text()) / 2**20
                out["radeon_gtt"] = int((d / "mem_info_gtt_used").read_text()) / 2**20 if (d / "mem_info_gtt_used").exists() else 0
        except (OSError, ValueError):
            pass
    if shutil.which("nvidia-smi"):
        r = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout
        for line in r.splitlines():
            u, _, m = line.partition(",")
            if (nv_uuid is None or u.strip() == nv_uuid) and m.strip().isdigit():
                out["nv"] = float(m)
                break
    return out


# ---------------------------------------------------------------- build

def find_bin(build_dir, name):
    p = Path(build_dir) / "bin" / name
    return p if p.is_file() else None


def build(work, jobs, want_cuda=True, archs="61"):
    src, bld = work / "llama.cpp", work / "build"
    for tool in ("git", "cmake"):
        if not shutil.which(tool):
            die(f"{tool} is missing. Run ./install.sh first, it sets these up.")
    if not (src / ".git").is_dir():
        run(["git", "clone", "--filter=blob:none", LLAMA_REPO, src], check=True)
    rc, head = run(["git", "-C", src, "rev-parse", "HEAD"], capture=True)
    if head.strip() != LLAMA_COMMIT:
        run(["git", "-C", src, "fetch", "--filter=blob:none", "origin"], check=True)
        run(["git", "-C", src, "checkout", "--force", LLAMA_COMMIT], check=True)
    run(["git", "-C", src, "checkout", "--", "."])
    # files our patches add (a new shader) stay behind after the checkout: remove them, or the patch can't add them again
    for p in sorted(PATCHES.glob("*.patch")):
        for path in re.findall(r"^--- /dev/null\n\+\+\+ b/(\S+)$", p.read_text(errors="replace"), re.M):
            f = src / path
            if f.is_file() and src.resolve() in f.resolve().parents:
                f.unlink()
    for p in sorted(PATCHES.glob("*.patch")):
        run(["git", "-C", src, "apply", "--whitespace=nowarn", p], check=True)

    nvcc = find_nvcc() if want_cuda else None
    stamp = bld / "duo-config.json"
    cfg = {"commit": LLAMA_COMMIT, "cuda": bool(nvcc),
           "patches": [p.name + ":" + hashlib.sha1(p.read_bytes()).hexdigest()[:12] for p in sorted(PATCHES.glob("*.patch"))]}
    if nvcc and archs != "61":
        cfg["archs"] = archs  # a new kind of card (a T1000 is sm_75) makes this rebuild once; a P620 is sm_61 like the 1080 Ti
    old = None
    try:
        old = json.loads(stamp.read_text())
        if old == cfg and find_bin(bld, "llama-server"):
            say("  build is up to date")
            return bld, cfg
    except (OSError, ValueError):
        pass
    if old and find_bin(bld, "llama-server") and all(old.get(k) == cfg.get(k) for k in ("commit", "cuda", "archs")):
        # only our patches changed: rebuild what they touch, not the whole CUDA build
        say("  engine patches changed: rebuilding only what they touch")
        env = dict(os.environ)
        if nvcc:
            env["PATH"] = str(Path(nvcc[0]).parent) + os.pathsep + env.get("PATH", "")
            libs = cuda_lib_dirs(nvcc[0])
            for k in ("LIBRARY_PATH", "LD_LIBRARY_PATH"):
                if libs:
                    env[k] = ":".join(libs) + (os.pathsep + env[k] if env.get(k) else "")
        log = work / "logs" / "build-patches.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        rc, _ = run(["cmake", "--build", bld, "-j", str(jobs), "--target", "llama-server", "llama-fit-params"], env=env, log=log)
        if rc == 0:
            stamp.write_text(json.dumps(cfg))
            return bld, cfg
        say(f"  the quick rebuild failed (see {log}), so building everything again")

    args = ["cmake", "-S", src, "-B", bld, "-DCMAKE_BUILD_TYPE=Release", "-DGGML_VULKAN=ON", "-DGGML_NATIVE=ON",
            "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF"]
    env = dict(os.environ)
    if nvcc:
        say(f"  CUDA {nvcc[1]} found at {nvcc[0]}: the 1080 Ti gets NVIDIA's own code, the Radeon gets Vulkan")
        fix_cuda_for_glibc(nvcc[0])
        args += ["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={archs}", f"-DCMAKE_CUDA_COMPILER={nvcc[0]}"]
        host = cuda_host_compiler(nvcc[1])
        if host:
            args += [f"-DCMAKE_CUDA_HOST_COMPILER={host}"]
        else:
            args += ["-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler"]
        env["PATH"] = str(Path(nvcc[0]).parent) + os.pathsep + env.get("PATH", "")
        libs = cuda_lib_dirs(nvcc[0])
        if libs:  # a CUDA outside the system paths: tell the linker and the finished programs where libcudart is
            joined = ":".join(libs)
            args += [f"-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,{joined}", f"-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-rpath-link,{joined}",
                     f"-DCMAKE_BUILD_RPATH={';'.join(libs)}"]
            for k in ("LIBRARY_PATH", "LD_LIBRARY_PATH"):
                env[k] = joined + (os.pathsep + env[k] if env.get(k) else "")
    else:
        say("  no CUDA 12 found: building Vulkan only. Both cards still work, the 1080 Ti just runs on Vulkan too.")
    args += shlex.split(os.environ.get("DUO_CMAKE_EXTRA", ""))
    shutil.rmtree(bld, ignore_errors=True)
    log = work / "logs" / ("build-cuda.log" if nvcc else "build.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("")
    rc, _ = run(args, env=env, log=log)
    if rc == 0:
        rc, _ = run(["cmake", "--build", bld, "-j", str(jobs), "--target", "llama-server", "llama-fit-params"], env=env, log=log)
    if rc != 0 and nvcc:
        errs = [l.rstrip() for l in log.read_text(errors="replace").splitlines() if re.search(r"\berror\b", l, re.I)]
        say("\n  The CUDA build failed. The first errors:")
        for l in list(dict.fromkeys(errs))[:12]:
            say("    " + l[:300])
        say(f"  The whole log is in {log}")
        say("  Building Vulkan only instead, so you still get a working engine.")
        return build(work, jobs, want_cuda=False, archs=archs)
    if rc != 0:
        die("the build failed, see the messages above")
    stamp.write_text(json.dumps(cfg))
    return bld, cfg


def cuda_lib_dirs(nvcc_path):
    top = Path(nvcc_path).resolve().parent.parent
    out = []
    for d in [top / "lib64", *sorted(top.glob("targets/*/lib"))]:
        if (d / "libcudart.so").exists() or list(d.glob("libcudart.so.*")):
            r = str(d.resolve())
            if r not in out:
                out.append(r)
    return out


def lib_env(cfg):
    env = {k: v for k, v in os.environ.items() if k not in VK_ONLY_VARS}
    nvcc = find_nvcc()
    if cfg.get("cuda") and nvcc:
        libs = cuda_lib_dirs(nvcc[0]) or [str(Path(nvcc[0]).parent.parent / "lib64")]
        env["LD_LIBRARY_PATH"] = ":".join(libs) + (os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    return env


def list_devices(bin_dir, env):
    rc, out = run([bin_dir / "llama-server", "--list-devices"], env=env, capture=True)
    devs = []
    for line in out.splitlines():
        m = re.match(r"\s*((?:CUDA|Vulkan)\d+): (.+?) \((\d+) MiB, (\d+) MiB free\)", line)
        if m:
            name = m.group(2)
            vendor = "nvidia" if re.search(r"NVIDIA|GeForce|GTX|RTX", name, re.I) else "amd" if re.search(r"AMD|Radeon|RADV", name, re.I) else "other"
            devs.append({"id": m.group(1), "name": name, "total": int(m.group(3)), "free": int(m.group(4)), "vendor": vendor})
    return devs, out


# ---------------------------------------------------------------- model

def hf_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "duo-engine"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def download(repo, path, dest, size):
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = dest.stat().st_size if dest.exists() else 0
    if size and have == size:
        return
    url = f"https://huggingface.co/{repo}/resolve/main/{urllib.parse.quote(path)}"
    headers = {"User-Agent": "duo-engine"}
    if have:
        headers["Range"] = f"bytes={have}-"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r, \
            open(dest, "ab" if have and r.status == 206 else "wb") as f:
        done = have if r.status == 206 else 0
        t0, last = time.time(), 0.0
        while chunk := r.read(8 << 20):
            f.write(chunk)
            done += len(chunk)
            if time.time() - last > 2:
                last = time.time()
                mbps = (done - have) / max(time.time() - t0, 1e-3) / 2**20
                print(f"\r  {dest.name}: {done / 2**30:.1f} / {(size or done) / 2**30:.1f} GiB  ({mbps:.0f} MiB/s)   ", end="", flush=True)
    print()


def ollama_roots():
    """every place Ollama keeps models: OLLAMA_MODELS (yours or the service's), then the usual folders"""
    roots = [os.environ.get("OLLAMA_MODELS", "")]
    if shutil.which("systemctl"):
        env = subprocess.run(["systemctl", "show", "ollama", "-p", "Environment", "--value"], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True).stdout
        roots += re.findall(r"OLLAMA_MODELS=(\S+)", env)
    roots += ["~/.ollama/models", "/usr/share/ollama/.ollama/models", "/var/lib/ollama/models", "/var/lib/ollama/.ollama/models",
              "/var/lib/ollama"]
    out = []
    for r in filter(None, roots):
        p = Path(r).expanduser()
        if p not in out:
            out.append(p)
    return out


def ollama_blob(name):
    """the GGUF file behind an Ollama model name"""
    # 1. ask Ollama itself: its modelfile starts with FROM /path/to/the/blob
    if shutil.which("ollama"):
        try:
            mf = subprocess.run(["ollama", "show", "--modelfile", name], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                text=True, timeout=20).stdout
            for m in re.finditer(r"^FROM\s+(/\S+)", mf, re.M):
                if Path(m.group(1)).name.startswith("sha256") or m.group(1).endswith(".gguf"):
                    return Path(m.group(1))
        except (subprocess.TimeoutExpired, OSError):
            pass
    # 2. read the manifests on disk
    repo, _, tag = name.partition(":")
    tag = tag or "latest"
    if "/" not in repo:
        repo = "registry.ollama.ai/library/" + repo
    elif repo.count("/") == 1:
        repo = "registry.ollama.ai/" + repo
    seen, blocked = [], []
    for root in ollama_roots():
        mdir = root / "manifests"
        try:
            if not mdir.is_dir():
                continue
        except PermissionError:
            blocked.append(str(root))
            continue
        try:
            layers = json.loads((mdir / repo / tag).read_text())["layers"]
            for l in layers:
                if l.get("mediaType") == "application/vnd.ollama.image.model":
                    return root / "blobs" / l["digest"].replace(":", "-")
        except PermissionError:
            blocked.append(str(root))
        except (OSError, ValueError, KeyError):
            pass
        try:
            for f in mdir.rglob("*"):
                if f.is_file():
                    parts = f.relative_to(mdir).parts
                    seen.append(("/".join(parts[2:-1]) if parts[1] == "library" else "/".join(parts[1:-1])) + ":" + parts[-1])
        except (PermissionError, IndexError, ValueError):
            blocked.append(str(root))
    msg = f"no Ollama model '{name}' found."
    if seen:
        msg += " Ollama has: " + ", ".join(sorted(set(seen))[:15]) + "."
    if blocked:
        msg += f" Couldn't read {', '.join(sorted(set(blocked)))} (owned by the ollama user)."
    msg += " Start Ollama so `ollama show` can answer, or pass the file itself with --gaming-model /path/to/file.gguf."
    die(msg)


def find_local_gguf(work, quant):
    pats = [f"*Qwen4-35B-A3B*{quant}*.gguf", "*Qwen4-35B-A3B*.gguf"]
    roots = [work / "models", Path.home() / ".cache" / "huggingface", Path.home() / "models", Path.home() / "Models",
             Path.home() / "Downloads", ROOT.parent / "radeon-moe-cache" / "work" / "models"]
    for pat in pats:
        for r in roots:
            if r.is_dir():
                hits = sorted(p for p in r.rglob(pat) if "mmproj" not in p.name.lower() and not re.search(r"-0000[2-9]-of-", p.name))
                if hits:
                    return hits[0]
    return None


def get_model(args, work, look_local=True):
    if args.ollama:
        p = ollama_blob(args.ollama)
        say(f"  using Ollama's copy of {args.ollama}: {p}")
        return p
    if args.model:
        p = Path(args.model).expanduser()
        if not p.is_file():
            die(f"model not found: {p}")
        return p
    p = find_local_gguf(work, args.quant) if look_local else None
    if p:
        say(f"  found {p}")
        return p
    try:
        tree = hf_json(f"https://huggingface.co/api/models/{args.hf_repo}/tree/main?recursive=1")
    except (urllib.error.URLError, OSError) as e:
        die(f"cannot reach huggingface.co ({e}). Download the GGUF yourself and pass --model PATH")
    files = sorted(t["path"] for t in tree if t.get("type") == "file" and t["path"].endswith(".gguf")
                   and args.quant.lower() in t["path"].lower() and "mmproj" not in t["path"].lower())
    if not files:
        die(f"no {args.quant} GGUF in {args.hf_repo}. Pass --quant or --model PATH")
    sizes = {t["path"]: t.get("size", 0) for t in tree}
    need = sum(sizes.get(f, 0) for f in files)
    dest = work / "models" / args.hf_repo.replace("/", "__")
    dest.mkdir(parents=True, exist_ok=True)
    if need > shutil.disk_usage(dest).free - (2 << 30):
        die(f"not enough disk space in {dest} for {need / 2**30:.1f} GiB. Use --work DIR on a bigger drive, or --model PATH")
    if not ask(f"  Download {args.hf_repo} {args.quant} ({need / 2**30:.1f} GiB) into {dest}?", default=True):
        die("no model. Pass --model PATH or --ollama NAME")
    for f in files:
        download(args.hf_repo, f, dest / f, sizes.get(f, 0))
    return dest / files[0]


# ---------------------------------------------------------------- server

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(url, body, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


class Server:
    def __init__(self, bin_dir, model, argv, env, log_path):
        self.port = free_port()
        self.cmd = [str(bin_dir / "llama-server"), "-m", str(model)] + argv + ["--host", "127.0.0.1", "--port", str(self.port)]
        self.log_path = log_path
        self.env = env
        self.proc = None

    def __enter__(self):
        if shutil.which("pgrep") and set(live_pids("llama-server")) - KEPT_PIDS:
            say("\n  Another llama-server started while the test ran (a service or a watcher started it again). It holds GPU memory.")
            stop_watchers()
            stop_services_of("llama-server")
            left = set(live_pids("llama-server")) - KEPT_PIDS
            if left and ask("  Stop it for the rest of the test?", default=True):
                run(["kill", "-INT"] + sorted(left))
                time.sleep(5)
                still = sorted(set(live_pids("llama-server")) & left)
                if still:
                    run(["kill", "-TERM"] + still)
                    time.sleep(5)
            KEPT_PIDS.update(live_pids("llama-server"))  # what is left, you chose to keep
        say("  $ " + " ".join(shlex.quote(c) for c in self.cmd))
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT, env=self.env, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < 900:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited ({self.proc.returncode}): {log_errors(self.log_path)}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as r:
                    if r.status == 200:
                        self.load_s = time.time() - t0
                        return self
            except (urllib.error.URLError, OSError, ConnectionError):
                pass
            time.sleep(1)
        raise RuntimeError("server did not start in 15 minutes")

    def __exit__(self, *a):
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGINT)
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
        self.log.close()
        time.sleep(3)  # let the drivers hand the memory back

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"


def log_errors(path, n=6):
    """the lines that say why llama-server stopped (errors, out of memory), else the end of the log"""
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return ""
    bad = [l for l in lines if re.search(r"\d E |error|failed|out of memory|OutOfDeviceMemory|exception|abort|what\(\)|terminate", l, re.I)
           and not re.search(r"unused tensor|-- ignoring|ggml_cuda_init: failed to initialize CUDA", l)]
    worst = [l for l in bad if re.search(r"\d E |out of memory|OutOfDeviceMemory|what\(\)|terminate|abort", l, re.I)]
    keep = (worst or bad)[-n:][::-1]  # the last error first: reports cut long messages short
    keep.sort(key=lambda l: not re.search(r"out of memory|OutOfDeviceMemory|failed to allocate|unable to allocate", l, re.I))
    return "\n".join(keep) if keep else tail(path, n)


def tail(path, n=15):
    try:
        return "\n".join(Path(path).read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def log_facts(path):
    txt = Path(path).read_text(errors="replace")
    facts = {}
    m = re.findall(r"graph: nodes = \d+, splits = (\d+)", txt)
    if m:
        facts["graph_splits"] = int(m[-1])
    m = re.findall(r"n_ctx(?:_slot)?\s*=\s*(\d+)", txt)
    if m:
        facts["n_ctx"] = int(m[-1])
    dev = {}
    for kind in ("model", "KV", "RS", "h_nextn", "layer input"):
        for name, mib in re.findall(r"(\w+?) %s buffer size\s*=\s*([\d.]+) MiB" % kind, txt):
            dev[name] = dev.get(name, 0) + float(mib)
    for name, mib in re.findall(r"impl:\s+(\w+) MoE cache size =\s*([\d.]+) MiB", txt):
        dev[name] = dev.get(name, 0) + float(mib)
    comp = {}  # sched_reserve prints the compute buffers again at every re-plan: the same memory, so take the largest
    for name, mib in re.findall(r"(\w+?) compute buffer size\s*=\s*([\d.]+) MiB", txt):
        comp[name] = max(comp.get(name, 0), float(mib))
    for name, mib in comp.items():
        dev[name] = dev.get(name, 0) + mib
    if dev:
        facts["mib_by_buffer"] = {k: round(v) for k, v in dev.items() if v >= 1}
    facts["warnings"] = sorted(set(re.findall(r"W resolve_fused_ops: (.+)", txt)))[:6]
    m = re.findall(r"draft acceptance rate = ([\d.]+)", txt)
    if m:
        facts["mtp_acceptance"] = float(m[-1])
    return facts


# ---------------------------------------------------------------- workloads

WORDS = ("system agent tool call result file path server request response error retry queue worker cache memory token model "
         "context window prompt summary task step plan check status update config value list item record field table query "
         "user message thread branch commit build test deploy log event metric alert schedule job run output input stream "
         "network host port service client key secret policy rule filter match index search report draft note review").split()


def filler(n_words, seed):
    rnd = random.Random(seed)
    out, line = [], []
    for i in range(n_words):
        line.append(rnd.choice(WORDS))
        if len(line) >= rnd.randint(8, 16):
            out.append(" ".join(line).capitalize() + ".")
            line = []
    return " ".join(out + [" ".join(line)])


STORY = ("The lighthouse keeper had kept a logbook for thirty-one years, and in all that time he had never once written down a lie. "
         "So when the ship appeared on the horizon on the first calm morning of October, with no flag, no lights and no one on deck, "
         "he sat at his small wooden table for a long while before he picked up the pen. This is what he finally wrote:")


def decode_speed(url, n_predict, reps=2):
    best = None
    for i in range(reps):
        r = post(url + "/completion", {"prompt": STORY, "n_predict": n_predict, "temperature": 0, "cache_prompt": False,
                                       "ignore_eos": True})
        t = r.get("timings", {})
        tps = t.get("predicted_per_second")
        if tps and (best is None or tps > best["tps"]):
            best = {"tps": round(tps, 1), "n": t.get("predicted_n"), "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted")}
    return best


def prompt_speed(url, n_words):
    r = post(url + "/completion", {"prompt": filler(n_words, 7) + "\n\nSummarize the above in one line:", "n_predict": 8,
                                   "temperature": 0, "cache_prompt": False})
    t = r.get("timings", {})
    return {"tps": round(t.get("prompt_per_second", 0), 1), "n": t.get("prompt_n")}


JSON_TASK = ("List 24 files you would expect in a Linux user's home directory as a JSON array. Each item has the keys "
             "\"path\", \"size_mb\", \"modified\" (YYYY-MM-DD) and \"kind\". Output only the JSON.")


def structured_speed(url, n_predict=400, reps=2):
    """reply speed on JSON, the kind of output tool calls are, where a drafter helps most"""
    best = None
    for i in range(reps):
        r = post(url + "/v1/chat/completions", {"model": "local", "messages": [{"role": "user", "content": JSON_TASK}],
                                                "max_tokens": n_predict, "temperature": 0,
                                                "chat_template_kwargs": {"enable_thinking": False}})
        t = r.get("timings", {})
        tps = t.get("predicted_per_second")
        if tps and (best is None or tps > best["tps"]):
            best = {"tps": round(tps, 1), "n": t.get("predicted_n"), "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted")}
    return best


THINK_BUDGET = 1024  # the worker thinks before it answers; duo-engine.service caps it with --reasoning-budget 1024
WORKER_THINKING = {"thinking_budget_tokens": THINK_BUDGET}
THINK_TASK = ("You are a coding worker. The orchestrator gave you this task: a Python service writes a log line per request "
              "and the disk fills up in two days. The log directory has 14 GB of files named app-YYYY-MM-DD.log. "
              "Plan the fix: which files to keep, how to rotate them from now on, and the exact command to run first. "
              "Then give the plan in five short lines.")


def think_speed(url, budget=THINK_BUDGET, extra=None):
    """writing speed with thinking on, the way the local worker runs: thinking tokens plus the answer"""
    body = {"model": "local", "messages": [{"role": "user", "content": THINK_TASK}],
            "max_tokens": budget + 400, "temperature": 0, "thinking_budget_tokens": budget}
    body.update(extra or {})
    r = post(url + "/v1/chat/completions", body)
    t = r.get("timings", {})
    msg = (r.get("choices") or [{}])[0].get("message") or {}
    tps = t.get("predicted_per_second")
    return {"tps": round(tps, 1) if tps else None, "n": t.get("predicted_n"),
            "thought_chars": len(msg.get("reasoning_content") or ""), "draft_n": t.get("draft_n"),
            "draft_accepted": t.get("draft_n_accepted")}


def replay(url, turns=10, sys_words=11000, turn_words=2200, aux_every=2, n_predict=96, model="local", label="",
           quiet=False, api_key=None):
    """Hermes-style session: a big fixed system prompt, then turns that each add a tool result and a reply.
    Every aux_every turns a short side request (a title or summary call) runs in between, like Hermes does.
    Per turn: seconds to the first token, and (llama-server only) how many prompt tokens had to be processed again."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    system = "You are Hermes, an autonomous agent. Tools and rules follow.\n" + filler(sys_words, 1)
    msgs = [{"role": "system", "content": system}]
    rows = []

    def chat(messages, max_tokens):
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
                "stream_options": {"include_usage": True}}
        req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
        t0 = time.time()
        ttft, text, timings, usage = None, [], None, None
        with urllib.request.urlopen(req, timeout=7200) as r:
            for raw in r:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except ValueError:
                    continue
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    piece = d.get("content") or d.get("reasoning_content") or ""
                    if piece and ttft is None:
                        ttft = time.time() - t0
                    text.append(d.get("content") or "")
                timings = ev.get("timings") or timings
                usage = ev.get("usage") or usage
        return {"ttft": ttft if ttft is not None else time.time() - t0, "total": time.time() - t0, "text": "".join(text),
                "timings": timings, "usage": usage}

    for i in range(turns):
        msgs.append({"role": "user", "content": f"Tool output for step {i + 1}:\n{filler(turn_words, 100 + i)}\n\nWhat is the next step?"})
        r = chat(msgs, n_predict)
        t = r["timings"] or {}
        u = r["usage"] or {}
        row = {"turn": i + 1, "ttft_s": round(r["ttft"], 2), "total_s": round(r["total"], 2),
               "prompt_tokens": u.get("prompt_tokens") or (t.get("prompt_n", 0) + t.get("cache_n", 0)) or None,
               "reprocessed": t.get("prompt_n"), "from_cache": t.get("cache_n"),
               "decode_tps": round(t["predicted_per_second"], 1) if t.get("predicted_per_second") else None}
        rows.append(row)
        if not quiet:
            say(f"    turn {row['turn']:2d}: first token {row['ttft_s']:6.2f} s, prompt {row['prompt_tokens'] or '?'} tokens, "
                f"processed again {row['reprocessed'] if row['reprocessed'] is not None else '?'}")
        msgs.append({"role": "assistant", "content": r["text"].strip() or "Next I will run the check."})
        if aux_every and (i + 1) % aux_every == 0 and i + 1 < turns:
            chat([{"role": "system", "content": "You write short titles."},
                  {"role": "user", "content": "Title for: " + msgs[-2]["content"][:400]}], 16)
    tt = [r["ttft_s"] for r in rows]
    re_ = [r["reprocessed"] for r in rows if r["reprocessed"] is not None]
    return {"label": label, "rows": rows, "ttft_mean": round(sum(tt) / len(tt), 2), "ttft_last": tt[-1],
            "reprocessed_mean": round(sum(re_) / len(re_)) if re_ else None,
            "final_prompt_tokens": rows[-1]["prompt_tokens"]}


# ---------------------------------------------------------------- profiles

def pick_devices(devs):
    """the biggest card of each kind, so a small third card (the T1000) never ends up running the 35B"""
    big = lambda ds: sorted(ds, key=lambda d: d["total"], reverse=True)
    amd = big([d for d in devs if d["vendor"] == "amd"])
    nv_cuda = big([d for d in devs if d["vendor"] == "nvidia" and d["id"].startswith("CUDA")])
    nv_vk = big([d for d in devs if d["vendor"] == "nvidia" and d["id"].startswith("Vulkan")])
    return (amd[0] if amd else None), (nv_cuda[0] if nv_cuda else None), (nv_vk[0] if nv_vk else None)


# No -ot for per_layer_token_embd: llama.cpp already keeps that 11 GB table in RAM (it is an input-layer tensor),
# and any -ot makes --fit give up and put everything else on the first card.
BASE = ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--jinja", "-lv", "4"]
STOCK_OT = ["-ot", "per_layer_token_embd=CPU"]  # only in "stock", which copies the command you ran by hand
HERMES = ["--cache-ram", "8192", "--ctx-checkpoints", "32"]  # 8 GiB of RAM holds Hermes' earlier prompts between side calls


def mtp_args(n):
    return ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(n)] if n else []


def profiles(devs_vk, devs_duo, cuda_built, ctx):
    """name -> (description, argv, env_overrides)"""
    out = {}
    amd_vk, _, nv_vk = pick_devices(devs_vk)
    amd, nv_cuda, _ = pick_devices(devs_duo)
    vk_only = {"CUDA_VISIBLE_DEVICES": "-1"} if cuda_built else {}
    if amd_vk and nv_vk:
        out["stock"] = ("What you'd run today: both cards on Vulkan, the split and the 8 CPU expert layers set by hand",
                        ["--device", f"{amd_vk['id']},{nv_vk['id']}", "-ngl", "999", "--split-mode", "layer", "--tensor-split", "15,10",
                         "--n-cpu-moe", "8", "-c", str(ctx), "-np", "1"] + BASE + STOCK_OT, vk_only)
        out["vulkan-fit"] = ("Both cards on Vulkan, the engine places every layer and expert itself, MTP drafting, Hermes caching",
                             ["--device", f"{amd_vk['id']},{nv_vk['id']}", "-c", str(ctx), "-np", "1", "--fit", "on"] + BASE + HERMES + mtp_args(2),
                             vk_only)
    if amd and nv_cuda:
        out["duo"] = ("Radeon on Vulkan + 1080 Ti on CUDA in one process, engine places everything, MTP drafting, Hermes caching",
                      ["--device", f"{amd['id']},{nv_cuda['id']}", "-c", str(ctx), "-np", "1", "--fit", "on"] + BASE + HERMES + mtp_args(2), {})
    if nv_cuda:
        out["gaming"] = ("1080 Ti alone on CUDA (the Radeon is free for games), experts streamed through a GPU cache, MTP drafting",
                         ["--device", nv_cuda["id"], "-c", str(ctx), "-np", "1", "--fit", "on", "--moe-cache-fit"] + BASE + HERMES + mtp_args(2), {})
    elif nv_vk:
        out["gaming"] = ("1080 Ti alone on Vulkan (the Radeon is free for games), engine places what fits",
                         ["--device", nv_vk["id"], "-c", str(ctx), "-np", "1", "--fit", "on"] + BASE + HERMES + mtp_args(2), vk_only)
    if not out and devs_duo:
        one = amd or devs_duo[0]
        out["single"] = (f"{one['name']} alone, engine places what fits, MTP drafting, Hermes caching",
                         ["--device", one["id"], "-c", str(ctx), "-np", "1", "--fit", "on"] + BASE + HERMES + mtp_args(2), {})
    return out


def set_opt(argv, flag, value):
    argv = list(argv)
    if flag in argv:
        i = argv.index(flag)
        argv[i + 1] = value
    else:
        argv += [flag, value]
    return argv


def drop_opt(argv, flag, n=1):
    argv = list(argv)
    while flag in argv:
        i = argv.index(flag)
        del argv[i:i + 1 + n]
    return argv


# ---------------------------------------------------------------- benchmark

def bench_profile(name, desc, argv, env, bin_dir, model, logs, q):
    say(f"\n  -- {name}: {desc}")
    res = {"name": name, "desc": desc, "argv": argv, "env": {k: v for k, v in env.items() if k in ("CUDA_VISIBLE_DEVICES",)}}
    try:
        with Server(bin_dir, model, argv, env, logs / f"{name}.log") as s:
            res["load_s"] = round(s.load_s)
            res["decode"] = decode_speed(s.url, q["n_predict"], q["reps"])
            say(f"     decode {res['decode']['tps'] if res['decode'] else '?'} tok/s")
            res["prompt"] = prompt_speed(s.url, q["prompt_words"])
            say(f"     prompt {res['prompt']['tps']} tok/s over {res['prompt']['n']} tokens")
            if q["replay"]:
                say("     Hermes replay:")
                res["replay"] = replay(s.url, turns=q["turns"], sys_words=q["sys_words"], turn_words=q["turn_words"],
                                       n_predict=min(96, q["n_predict"]), label=name)
        res.update(log_facts(logs / f"{name}.log"))
        res["ok"] = True
    except Exception as e:  # keep going with the other profiles
        if "--spec-type" in argv and "doesn't contain MTP layers" in Path(logs / f"{name}.log").read_text(errors="replace"):
            say("     this model file has no MTP draft head (some copies, maybe Ollama's, leave it out), trying again without MTP drafting")
            r = bench_profile(name, desc + " (no MTP: not in this model file)",
                              drop_opt(drop_opt(argv, "--spec-type"), "--spec-draft-n-max"), env, bin_dir, model, logs, q)
            r["no_mtp_in_model"] = True
            return r
        if "--moe-cache-fit" in argv:
            say("     trying again without the GPU expert cache")
            return bench_profile(name, desc.replace(", experts streamed through a GPU cache", "") + " (no expert cache: it failed)",
                                 drop_opt(argv, "--moe-cache-fit", 0), env, bin_dir, model, logs, q)
        oom = re.search(r"unable to allocate|out of memory|failed to create.context", str(e), re.I)
        if oom and "--fit" in argv and "--fit-target" not in argv:
            say("     it ran out of graphics memory on load, trying again with 2 GB left free on each card")
            return bench_profile(name, desc + " (2 GB kept free per card)", argv + ["--fit-target", "2048"], env, bin_dir, model, logs, q)
        if oom and "--spec-type" in argv:
            say("     still out of memory, trying again without MTP drafting")
            return bench_profile(name, desc + " (no MTP: out of memory)",
                                 drop_opt(drop_opt(argv, "--spec-type"), "--spec-draft-n-max"), env, bin_dir, model, logs, q)
        res["ok"] = False
        res["error"] = str(e)[-1500:]
        say(f"     FAILED: {str(e)[-600:]}")
        say(f"     log: {logs / (name + '.log')}")
        if re.search(r"allocate|out of memory|create.context", str(e), re.I):
            say("     This is usually another program holding graphics memory. What's on the NVIDIA cards right now:")
            for line in gpu_users():
                say("       " + line)
    return res


def gpu_users():
    """programs holding memory on the NVIDIA cards, by name and pid"""
    if not shutil.which("nvidia-smi"):
        return []
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_name,pid,process_name,used_memory", "--format=csv,noheader"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout
    return [l.strip() for l in out.splitlines() if l.strip()] or ["(nothing listed)"]


def largest_ctx(bin_dir, model, argv, env, logs, name, candidates, n_predict):
    """for each context size: does it start, and how fast does it decode"""
    out = []
    for ctx in candidates:
        a = set_opt(argv, "-c", str(ctx))
        say(f"\n  -- {name} at {ctx // 1024}K context")
        try:
            with Server(bin_dir, model, a, env, logs / f"{name}-ctx{ctx}.log") as s:
                d = decode_speed(s.url, n_predict, 1)
            f = log_facts(logs / f"{name}-ctx{ctx}.log")
            out.append({"ctx": ctx, "ok": True, "tps": d["tps"] if d else None, "mib_by_buffer": f.get("mib_by_buffer")})
            say(f"     starts, decode {d['tps'] if d else '?'} tok/s")
        except Exception as e:
            out.append({"ctx": ctx, "ok": False, "error": str(e)[-400:]})
            say("     does not start")
            break
    return out


def fit_plan(bin_dir, model, argv, env):
    """the placement --fit picks, as llama-fit-params prints it"""
    fp = find_bin(bin_dir.parent, "llama-fit-params")
    if not fp:
        return None
    keep = []
    skip = {"--jinja": 0, "--cache-ram": 1, "--ctx-checkpoints": 1, "--spec-type": 1, "--spec-draft-n-max": 1, "-np": 1,
            "--fit": 1, "--moe-cache-fit": 0, "--chat-template": 1}
    i = 0
    while i < len(argv):
        if argv[i] in skip:
            i += 1 + skip[argv[i]]
            continue
        keep.append(argv[i])
        i += 1
    rc, out = run([fp, "-m", model] + keep, env=env, capture=True)
    lines = [l for l in out.splitlines() if l.startswith("-")]
    return lines[-1] if lines else None


def write_report(path, sysinfo, cfg, devs, results, ctx_table, model, q, best, chosen_ctx=None):
    L = ["# Duo engine results", "", f"Date: {time.strftime('%Y-%m-%d %H:%M')}", f"Model: `{model}`",
         f"llama.cpp {LLAMA_COMMIT[:9]}, CUDA in the build: {'yes' if cfg.get('cuda') else 'no'}", "",
         f"CPU: {sysinfo.get('cpu')}, RAM: {sysinfo.get('ram_gib')} GiB", f"NVIDIA driver: {sysinfo.get('nvidia_driver') or 'none found'}",
         "Devices: " + ", ".join(f"{d['id']} {d['name']} ({d['free']} MiB free)" for d in devs), ""]
    L += ["## Speed", "", "| Profile | Decode tok/s | Prompt tok/s | Hermes first token, avg | last turn | tokens processed again per turn | starts in |",
          "|---|---|---|---|---|---|---|"]
    for r in results:
        if not r.get("ok"):
            L.append(f"| {r['name']} | failed | | | | | |")
            continue
        rp = r.get("replay") or {}
        L.append(f"| {r['name']} | {r['decode']['tps'] if r.get('decode') else '?'} | {r['prompt']['tps']} | "
                 f"{rp.get('ttft_mean', '-')} s | {rp.get('ttft_last', '-')} s | {rp.get('reprocessed_mean', '-')} | {r.get('load_s')} s |")
    L += ["", "Hermes replay: an ~15K-token system prompt, then turns that each add ~3K tokens of tool output, "
          "with a short side request every 2 turns, the way Hermes makes title and summary calls.", ""]
    for r in results:
        L += [f"- **{r['name']}**: {r['desc']}"]
    if ctx_table:
        L += ["", f"## Context on the {best} profile", "", "| Context | Starts | Decode tok/s |", "|---|---|---|"]
        for c in ctx_table:
            L.append(f"| {c['ctx'] // 1024}K | {'yes' if c['ok'] else 'no'} | {c.get('tps') or '-'} |")
        L += ["", f"start-engine.sh uses {chosen_ctx // 1024}K: the largest context that kept at least 90% of the speed."]
    L += ["", "## Details", ""]
    for r in results:
        L += [f"### {r['name']}", "", "```", " ".join(shlex.quote(a) for a in r["argv"]), "```"]
        for k in ("fit_plan", "mib_by_buffer", "graph_splits", "mtp_acceptance", "warnings", "error"):
            if r.get(k):
                L.append(f"- {k}: {r[k]}")
        if r.get("replay"):
            L.append("- replay turns: " + "; ".join(f"{x['turn']}: {x['ttft_s']} s / again {x['reprocessed']}" for x in r["replay"]["rows"]))
        L.append("")
    path.write_text("\n".join(L))


def write_start_scripts(work, bin_dir, model, results, cfg, best_name):
    by = {r["name"]: r for r in results if r.get("ok")}
    ld = ""
    nvcc = find_nvcc()
    if cfg.get("cuda") and nvcc:
        ld = f'export LD_LIBRARY_PATH="{":".join(cuda_lib_dirs(nvcc[0])) or Path(nvcc[0]).parent.parent / "lib64"}:${{LD_LIBRARY_PATH:-}}"\n'
    made = []
    for script, name in (("start-engine.sh", best_name), ("start-gaming.sh", "gaming")):
        r = by.get(name)
        if not r:
            continue
        env = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in r.get("env", {}).items())
        argv = " ".join(shlex.quote(a) for a in drop_opt(r["argv"], "-lv"))
        body = (f"#!/usr/bin/env bash\n# {name}: {r['desc']}\n# Made by engine.py. Hermes points at http://<this-pc>:{PORT}/v1\n"
                f"pkill -f 'llama-server.*--port {PORT}' 2>/dev/null; sleep 2\nunset {' '.join(VK_ONLY_VARS)}  # see all cards, not only AMD\n{ld}{env}"
                f"exec {shlex.quote(str(bin_dir / 'llama-server'))} -m {shlex.quote(str(model))} {argv} --host 0.0.0.0 --port {PORT} \"$@\"\n")
        p = ROOT / script
        p.write_text(body)
        p.chmod(0o755)
        made.append(p)
    return made


# ---------------------------------------------------------------- side model (third NVIDIA card, e.g. a T1000)

def side_plan(mib):
    """what the side card can hold: (HF repo, quant, context, parallel slots, Hermes jobs it takes).
    2 GB (a Quadro P620): Qwen3.5-2B, titles only, because it reads long pages too slowly.
    4 GB (a T1000): Qwen3.5-4B Q4_K_M, one 16K slot. 8 GB: Qwen3.5-4B Q8_0, two 32K slots."""
    if mib < 3000:
        return "unsloth/Qwen3.5-2B-GGUF", "Q4_K_M", 8192, 1, ("title_generation",)
    if mib < 6000:
        return "unsloth/Qwen3.5-4B-GGUF", "Q4_K_M", 16384, 1, SIDE_TASKS_ALL
    return "unsloth/Qwen3.5-4B-GGUF", "Q8_0", 32768, 2, SIDE_TASKS_ALL


def get_side_model(args, work, repo, quant):
    if args.side_model:
        p = Path(args.side_model).expanduser()
        if not p.is_file():
            die(f"side model not found: {p}")
        return p
    roots = [work / "models", Path.home() / ".cache" / "huggingface", Path.home() / "models", Path.home() / "Downloads"]
    for r in roots:
        if r.is_dir():
            name = repo.split("/")[-1].replace("-GGUF", "")
            hits = sorted(x for x in r.rglob(f"*{name}-{quant}.gguf") if "mmproj" not in x.name.lower())
            if hits:
                say(f"  found {hits[0]}")
                return hits[0]
    try:
        tree = hf_json(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=1")
    except (urllib.error.URLError, OSError) as e:
        say(f"  cannot reach huggingface.co ({e}). Download a small GGUF yourself and pass --side-model PATH")
        return None
    files = sorted((t for t in tree if t.get("type") == "file" and t["path"].endswith(f"-{quant}.gguf")
                    and "mmproj" not in t["path"].lower()), key=lambda t: len(t["path"]))
    if not files:
        say(f"  no {quant} file in {repo}. Pass --side-model PATH")
        return None
    f = files[0]
    dest = work / "models" / repo.replace("/", "__") / f["path"]
    if not (dest.exists() and dest.stat().st_size == f.get("size")):
        if not ask(f"  Download the side model {repo} {quant} ({f.get('size', 0) / 2**30:.1f} GiB) into {dest.parent}?", default=True):
            say("  no side model, skipping it")
            return None
        download(repo, f["path"], dest, f.get("size", 0))
    return dest


def side_device(bin_dir, cfg, side):
    """(env overrides, llama.cpp device id) that put the side model on the side card and nothing else"""
    base = lib_env(cfg)
    if os.environ.get("DUO_SIDE_DEVICE"):  # manual pick, e.g. DUO_SIDE_DEVICE=Vulkan2 (see `llama-server --list-devices`)
        return {}, os.environ["DUO_SIDE_DEVICE"]
    if cfg.get("cuda") and side.get("cc"):
        envx = {"CUDA_VISIBLE_DEVICES": side["uuid"]}  # this process sees only the side card on CUDA
        devs, _ = list_devices(bin_dir, dict(base, **envx))
        cuda = [d for d in devs if d["id"].startswith("CUDA")]
        if cuda:
            return envx, cuda[0]["id"]
    envx = {"CUDA_VISIBLE_DEVICES": "-1"} if cfg.get("cuda") else {}
    devs, _ = list_devices(bin_dir, dict(base, **envx))
    nv = sorted((d for d in devs if d["vendor"] == "nvidia" and d["id"].startswith("Vulkan")), key=lambda d: d["total"])
    if len(nv) >= 2:
        return envx, nv[0]["id"]  # no CUDA build: the smallest NVIDIA card on Vulkan
    return None, None


def side_argv(dev, mib):
    _, _, ctx, slots, _ = side_plan(mib)
    return ["--device", dev, "--fit", "on", "-c", str(ctx), "-np", str(slots), "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
            "--jinja", "-rea", "off", "--alias", "side"]


def setup_side(args, work, bin_dir, cfg, sysinfo, logs):
    """set up and test the small model on the side card. Returns a result dict, or None when there is no side card."""
    _, side = nvidia_roles(sysinfo.get("nvidia") or [])
    if not side:
        say("  No second NVIDIA card found, so no side model. (Plug a spare card in, such as a P620 or T1000, and run ./install.sh side to add one.)")
        return None
    say(f"  side card: {side['name']} ({side['mib']} MiB)")
    repo, quant, _, _, tasks = side_plan(side["mib"])
    model = get_side_model(args, work, repo, args.side_quant or quant)
    if not model:
        return {"ok": False, "card": side["name"], "error": "no side model file"}
    envx, dev = side_device(bin_dir, cfg, side)
    if not dev:
        return {"ok": False, "card": side["name"], "error": "llama.cpp did not list the side card"}
    argv = side_argv(dev, side["mib"])
    res = {"card": side["name"], "mib": side["mib"], "model": str(model), "argv": argv, "env": envx, "tasks": list(tasks)}
    try:
        with Server(bin_dir, model, argv, dict(lib_env(cfg), **envx), logs / "side.log") as srv:
            res["load_s"] = round(srv.load_s)
            res["decode"] = decode_speed(srv.url, 128, 1)
            res["prompt"] = prompt_speed(srv.url, 3000)
            t0 = time.time()  # a Hermes-style title request: what the side card is for
            post(srv.url + "/v1/chat/completions", {"model": "side", "max_tokens": 24, "messages": [
                {"role": "system", "content": "Write a short title for this conversation. Reply with the title only."},
                {"role": "user", "content": filler(400, 7)}]})
            res["title_s"] = round(time.time() - t0, 2)
        res.update(log_facts(logs / "side.log"))
        res["ok"] = True
        say(f"     side model: decode {res['decode']['tps'] if res['decode'] else '?'} tok/s, prompt {res['prompt']['tps']} tok/s, "
            f"a title in {res['title_s']} s")
    except Exception as e:
        res["ok"] = False
        res["error"] = str(e)[-1500:]
        say(f"     side model FAILED: {str(e)[-600:]}")
    return res


def write_side_files(work, bin_dir, cfg, side):
    """start-side.sh and side-results.md"""
    lines = ["# Side model on the third card", ""]
    if not side:
        lines.append("No second NVIDIA card was found, so there is no side model.")
    elif not side.get("ok"):
        lines += [f"Card: {side.get('card')}", "", f"It did not start: {side.get('error', '')[-600:]}",
                  "", "The main engine is not affected. Logs: work/logs/side.log"]
    else:
        ld = ""
        nvcc = find_nvcc()
        if cfg.get("cuda") and nvcc:
            ld = f'export LD_LIBRARY_PATH="{":".join(cuda_lib_dirs(nvcc[0])) or Path(nvcc[0]).parent.parent / "lib64"}:${{LD_LIBRARY_PATH:-}}"\n'
        env = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in side["env"].items())
        argv = " ".join(shlex.quote(a) for a in side["argv"])
        body = (f"#!/usr/bin/env bash\n# Side model on the {side['card']} for Hermes: {', '.join(side.get('tasks') or SIDE_TASKS_ALL)}.\n"
                f"# It stays loaded next to the main engine, including while you game. Made by engine.py.\n"
                f"pkill -f 'llama-server.*--port {SIDE_PORT}' 2>/dev/null; sleep 2\nunset {' '.join(VK_ONLY_VARS)}  # see all cards, not only AMD\n{ld}{env}"
                f"exec {shlex.quote(str(bin_dir / 'llama-server'))} -m {shlex.quote(side['model'])} {argv} "
                f"--host 0.0.0.0 --port {SIDE_PORT} \"$@\"\n")
        sp = ROOT / "start-side.sh"
        sp.write_text(body)
        sp.chmod(0o755)
        d, pr = side.get("decode") or {}, side.get("prompt") or {}
        lines += ["| | |", "|---|---|", f"| Card | {side['card']} ({side['mib']} MiB) |", f"| Model | {Path(side['model']).name} |",
                  f"| Writing speed | {d.get('tps', '?')} tok/s |", f"| Reading speed | {pr.get('tps', '?')} tok/s |",
                  f"| One chat title | {side.get('title_s', '?')} s |", f"| Port | {SIDE_PORT} |",
                  f"| Hermes jobs it takes | {', '.join(side.get('tasks') or SIDE_TASKS_ALL)} |", "",
                  "Start it with ./start-side.sh. The main engine never touches this card."]
    (ROOT / "side-results.md").write_text("\n".join(lines) + "\n")


def write_hermes_settings(ctx, side):
    text = ("Hermes settings for this engine (put them in Hermes' config, then restart Hermes)\n"
            "The full guide for Hermes, with the orchestrator rule and the gaming switch, is docs/HERMES-SETUP.md.\n\n"
            f"model base URL: http://<desktop-ip>:{PORT}/v1   (Tailscale name works too)\n"
            f"context_length: {ctx}\n"
            "compression threshold: 0.85\ncompression target_ratio: 0.35\n\n"
            "Gaming: run ./start-gaming.sh before you start a game. It serves the same port from the 1080 Ti alone,\n"
            "so Hermes needs no change. Run ./start-engine.sh again when you're done.\n")
    if side and side.get("ok"):
        aux = "".join(f"  {t}:\n    base_url: \"http://<desktop-ip>:{SIDE_PORT}/v1\"\n    model: \"side\"\n    api_key: \"local\"\n"
                      for t in side.get("tasks") or SIDE_TASKS_ALL)
        few = len(side.get("tasks") or SIDE_TASKS_ALL) < len(SIDE_TASKS_ALL)
        text += (f"\nSide model on the {side['card']} (run ./start-side.sh). Send Hermes' small side jobs there, so they\n"
                 "never wait behind your chat on the main engine. Compression stays on the main model, which writes better\n"
                 "summaries.\n" + ("This card is small, so it only takes chat titles. Page summaries and session search\n"
                                    "stay on the main model, which reads long text far faster.\n" if few else "") +
                 "\n"
                 "In ~/.hermes/config.yaml:\n\nauxiliary:\n" + aux +
                 "\nCheck with `hermes config show` that these keys took. llama-server ignores the api_key.\n")
    (ROOT / "hermes-settings.txt").write_text(text)


STOPPED_UNITS = []  # services stopped for the benchmark, to tell the user how to start them again


def unit_of(pid):
    """('user' or 'system', 'name.service') when a systemd service started this process, else None"""
    try:
        cg = Path(f"/proc/{pid}/cgroup").read_text()
    except OSError:
        return None
    units = re.findall(r"/([^/\n]+\.service)", cg)
    if not units:
        return None
    if "user@" in cg:
        units = [u for u in units if not u.startswith("user@")]
        return ("user", units[-1]) if units else None
    return ("system", units[-1])


def live_pids(name):
    """pids of running processes with this name, leaving out zombies (finished, waiting for their parent, holding nothing)"""
    out = subprocess.run(["ps", "-C", name, "-o", "pid=,stat="], stdout=subprocess.PIPE, text=True).stdout
    return [l.split()[0] for l in out.splitlines() if l.split() and not l.split()[1].startswith("Z")]


def restart_stopped_units():
    """when a command ends, however it ends, start again the services it stopped for the test, so Hermes' engine and the
    game watcher don't stay off (on Dec 19 one stayed down for two days after a test)"""
    if not STOPPED_UNITS or not shutil.which("systemctl"):
        return
    order = [u for u in STOPPED_UNITS if u[1] not in WATCHERS] + [u for u in STOPPED_UNITS if u[1] in WATCHERS]
    for scope, unit in order:
        cmd = (["systemctl", "--user"] if scope == "user" else ["sudo", "-n", "systemctl"]) + ["start", unit]
        rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        print(f"  {'Started' if rc == 0 else 'Could not start'} {unit} again" + ("" if rc == 0 else
              f": run {' '.join(c for c in cmd if c != '-n')}"), flush=True)
    STOPPED_UNITS.clear()


def stop_services_of(name):
    """stop the systemd services that keep restarting a program, so it stays off for the benchmark"""
    pids = live_pids(name)
    found = []
    for pid in pids:
        u = unit_of(pid)
        if u and u not in found and u[1] not in ("ollama.service",):
            found.append(u)
    for scope, unit in found:
        say(f"  {name} here is run by the {scope} service {unit}, which starts it again if it's only killed.")
        if ask(f"  Stop {unit} while the benchmark runs?", default=True):
            run((["systemctl", "--user"] if scope == "user" else ["sudo", "systemctl"]) + ["stop", unit])
            STOPPED_UNITS.append((scope, unit))
    if found:
        time.sleep(3)


KEPT_PIDS = set()  # llama-servers you chose to keep running for the test (for example the side model)
WATCHERS = ("gpu-switch.service", "gpu-switch-duo.service")  # watch for games and start the engine again when idle


def stop_watchers():
    """a service that starts the engine again when no game runs would load it in the middle of the test"""
    if not shutil.which("systemctl"):
        return
    for unit in WATCHERS:
        for scope, cmd in (("user", ["systemctl", "--user"]), ("system", ["systemctl"])):
            if (scope, unit) in STOPPED_UNITS:
                continue
            if subprocess.run(cmd + ["is-active", "--quiet", unit], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
                say(f"  {unit} ({scope}) starts the engine again when no game runs, which would load it during the test.")
                if ask(f"  Stop {unit} while the test runs?", default=True):
                    run((cmd if scope == "user" else ["sudo", "systemctl"]) + ["stop", unit])
                    STOPPED_UNITS.append((scope, unit))


def stop_ollama():
    if not shutil.which("pgrep"):
        return
    stop_watchers()
    if live_pids("llama-server"):
        stop_services_of("llama-server")
    if live_pids("llama-server"):
        say("\n  Another llama-server is running and holds GPU memory, which would skew the test.")
        if ask("  Stop it while the benchmark runs? (your start-*.sh scripts start it again)", default=True):
            run(["pkill", "-x", "llama-server"])
            time.sleep(3)
            if live_pids("llama-server"):  # started by a system service or another user, so a plain pkill can't stop it
                owners = subprocess.run(["ps", "-o", "user=,pid=", "-p", ",".join(live_pids("llama-server"))],
                                        stdout=subprocess.PIPE, text=True).stdout.split()
                say(f"  It belongs to another user or a system service ({' '.join(owners)}), so it needs sudo to stop.")
                if ask("  Stop it with sudo for this run?", default=True):
                    run(["sudo", "pkill", "-x", "llama-server"])
                    time.sleep(3)
                else:
                    say("  Leaving it running. Numbers may be lower than they should be.")
    KEPT_PIDS.update(live_pids("llama-server"))
    if not live_pids("ollama"):
        return
    say("\n  Ollama is running and holds GPU memory, which would skew the test.")
    if not ask("  Stop Ollama while the benchmark runs? (start it again later with: sudo systemctl start ollama)", default=True):
        say("  Leaving Ollama running. Numbers may be lower than they should be.")
        return
    if shutil.which("systemctl") and subprocess.run(["systemctl", "is-active", "--quiet", "ollama"]).returncode == 0:
        run(["sudo", "systemctl", "stop", "ollama"])
    run(["pkill", "-x", "ollama"])
    time.sleep(3)
    stop_services_of("ollama")


def cmd_all(args):
    work = Path(args.work).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    logs = work / "logs"
    logs.mkdir(exist_ok=True)
    q = dict(n_predict=128, reps=1, prompt_words=6000, replay=True, turns=6, sys_words=11000, turn_words=2200) if args.quick else \
        dict(n_predict=256, reps=2, prompt_words=12000, replay=True, turns=10, sys_words=11000, turn_words=2200)
    for k in ("n_predict", "prompt_words", "sys_words", "turn_words"):
        q[k] = max(8, int(q[k] * args.scale))

    say("[1/5] Checking the system")
    sysinfo = detect_system()
    for k, v in sysinfo.items():
        say(f"  {k}: {v}")
    if not sysinfo.get("nvidia_driver"):
        say("  No NVIDIA driver answered (nvidia-smi). The 1080 Ti needs NVIDIA's driver (580 series) for CUDA and for fast Vulkan.")

    say("\n[2/5] Building llama.cpp (Vulkan" + (" + CUDA" if not args.no_cuda else "") + ")")
    if args.bin_dir:  # a build made elsewhere (used for testing)
        bin_dir = Path(args.bin_dir).resolve()
        cfg = {"cuda": (bin_dir / "libggml-cuda.so").exists()}
    else:
        bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
        bin_dir = bld / "bin"
    env_duo = lib_env(cfg)
    main_nv, side_nv = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg.get("cuda") and side_nv:  # keep the T1000 out of the main engine: CUDA sees only the 1080 Ti
        env_duo["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
        say(f"  {side_nv['name']} found: the main engine uses only {main_nv['name']} on CUDA, the {side_nv['name']} gets the side model")
    devs_duo, raw = list_devices(bin_dir, env_duo)
    env_vk = dict(env_duo, CUDA_VISIBLE_DEVICES="-1") if cfg.get("cuda") else env_duo
    devs_vk, _ = list_devices(bin_dir, env_vk) if cfg.get("cuda") else (devs_duo, raw)
    say("  devices: " + "; ".join(f"{d['id']} = {d['name']}" for d in devs_duo))
    if not devs_duo:
        die("no GPU found by llama.cpp. Output:\n" + raw)
    if (sysinfo.get("nvidia") or []) and not any(d["vendor"] == "nvidia" for d in devs_duo):
        vk = {k: v for k, v in os.environ.items() if k.startswith(("VK_", "MESA_VK", "DISABLE_LAYER"))}
        say("  WARNING: nvidia-smi sees your NVIDIA cards but llama.cpp does not, so this run would use the Radeon alone.")
        say("  Vulkan settings still in this shell: " + (", ".join(f"{k}={v}" for k, v in vk.items()) or "none"))
        if not args.no_cuda and not cfg.get("cuda"):
            say("  The CUDA build is missing too. Run again without --no-cuda and say yes to the CUDA 12 download.")
        if os.environ.get("DUO_ALLOW_ONE_CARD") != "1":
            die("stopping so the benchmark doesn't measure one card. Set DUO_ALLOW_ONE_CARD=1 to test the Radeon alone anyway.")

    say("\n[3/5] Finding the model")
    model = get_model(args, work)

    say("\n[4/5] Benchmark")
    stop_ollama()
    users = gpu_users()
    if users and users != ["(nothing listed)"]:
        say("  Still using NVIDIA memory before the test (stop these if they aren't yours to keep):")
        for line in users:
            say("    " + line)
    profs = profiles(devs_vk, devs_duo, cfg.get("cuda"), args.ctx)
    if args.only:
        profs = {k: v for k, v in profs.items() if k in args.only.split(",")}
    results = []
    if args.extra:
        profs = {k: (d, a + shlex.split(args.extra), e) for k, (d, a, e) in profs.items()}
    for name, (desc, argv, envx) in profs.items():
        env = dict(env_duo, **envx)
        r = bench_profile(name, desc, argv, env, bin_dir, model, logs, q)
        if "--fit" in argv and argv[argv.index("--fit") + 1] == "on":
            r["fit_plan"] = fit_plan(bin_dir, model, argv, env)
        results.append(r)

    ok = [r for r in results if r.get("ok") and r["name"] not in ("gaming", "stock") and r.get("decode")]
    best = max(ok, key=lambda r: r["decode"]["tps"])["name"] if ok else None
    ctx_table = []
    if best and not args.quick:
        # MTP draft length: 2 is the Unsloth default; try 1 and none on the winner
        desc, argv, envx = profs[best]
        best_res = next(r for r in results if r["name"] == best)
        if best_res.get("no_mtp_in_model"):
            argv = best_res["argv"]
        for n in (() if best_res.get("no_mtp_in_model") else (1, 0)):
            a = drop_opt(drop_opt(argv, "--spec-type"), "--spec-draft-n-max") + mtp_args(n)
            r = bench_profile(f"{best}-mtp{n}", desc + f" (MTP drafts {n})", a, dict(env_duo, **envx), bin_dir, model, logs,
                              dict(q, replay=False))
            results.append(r)
        cand = [r for r in results if r.get("ok") and r["name"].startswith(best) and r.get("decode")]
        top = max(cand, key=lambda r: r["decode"]["tps"])
        if top["name"] != best:
            say(f"\n  {top['name']} decodes faster than {best}, using its MTP setting")
            top = dict(top, name=best + "*", replay=next(r for r in results if r["name"] == best).get("replay"))
            results.append(top)
            best = top["name"]
        argv_best = next(r for r in results if r["name"] == best)["argv"]
        ctx_table = largest_ctx(bin_dir, model, argv_best, dict(env_duo, **profs[best.rstrip("*")][2]), logs, best.rstrip("*"),
                                [131072, 262144, 524288, 1048576], 128)

    chosen_ctx = args.ctx
    if ctx_table:
        base_tps = next((c["tps"] for c in ctx_table if c["ok"] and c.get("tps")), None)
        for c in ctx_table:  # the largest context that keeps at least 90% of the speed
            if c["ok"] and c.get("tps") and base_tps and c["tps"] >= 0.9 * base_tps:
                chosen_ctx = max(chosen_ctx, c["ctx"])
        for r in results:
            if r["name"] == best:
                r["argv"] = set_opt(r["argv"], "-c", str(chosen_ctx))

    side = None
    if not args.no_side and side_nv:
        say("\n  Side model on the third card")
        side = setup_side(args, work, bin_dir, cfg, sysinfo, logs)

    say("\n[5/5] Writing the report and start scripts")
    report = ROOT / "results.md"
    write_report(report, sysinfo, cfg, devs_duo, results, ctx_table, model, q, best, chosen_ctx)
    if side_nv:
        with open(report, "a") as f:
            f.write(f"\n## Side model\n\n{side_nv['name']}: " + (
                f"{Path(side['model']).name} is ready on port {SIDE_PORT}, details in side-results.md.\n" if side and side.get("ok") else
                "not set up, see side-results.md.\n"))
    (work / "results.json").write_text(json.dumps({"sys": sysinfo, "model": str(model), "results": results, "ctx": ctx_table, "chosen_ctx": chosen_ctx,
                                                   "side": side}, indent=1))
    made = write_start_scripts(work, bin_dir, model, results, cfg, best) if best else []
    if side_nv:
        write_side_files(work, bin_dir, cfg, side)
        if (ROOT / "start-side.sh").exists() and side and side.get("ok"):
            made.append(ROOT / "start-side.sh")
    hermes = ROOT / "hermes-settings.txt"
    write_hermes_settings(chosen_ctx, side)
    say(f"\n  Report: {report}")
    say(f"  Hermes settings: {hermes}")
    for p in made:
        say(f"  Start script: {p}")
    for scope, unit in STOPPED_UNITS:
        say(f"  Stopped for the test: {unit}. It starts again when this command ends.")
    say("\nDone. Send results.md back, or have Hermes read it.")


def cmd_side(args):
    """only the side model: build (adds sm_75 for the T1000 if needed), find or download the small model, test it"""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    sysinfo = detect_system()
    say("  NVIDIA cards: " + "; ".join(f"{c['name']} ({c['mib']} MiB, sm {c['cc'] or '?'})" for c in sysinfo["nvidia"]))
    _, side_nv = nvidia_roles(sysinfo["nvidia"])
    if not side_nv:
        die("only one NVIDIA card is visible to nvidia-smi. Plug in the spare card, reboot, and check `nvidia-smi` lists both")
    if args.bin_dir:
        bin_dir = Path(args.bin_dir).resolve()
        cfg = {"cuda": (bin_dir / "libggml-cuda.so").exists()}
    else:
        bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo["nvidia"]))
        bin_dir = bld / "bin"
    side = setup_side(args, work, bin_dir, cfg, sysinfo, logs)
    write_side_files(work, bin_dir, cfg, side)
    try:
        ctx = json.loads((work / "results.json").read_text()).get("chosen_ctx") or args.ctx
    except (OSError, ValueError):
        ctx = args.ctx
    write_hermes_settings(ctx, side)
    say(f"\n  Side report: {ROOT / 'side-results.md'}")
    if side and side.get("ok"):
        say(f"  Start script: {ROOT / 'start-side.sh'}")
        say(f"  Hermes settings: {ROOT / 'hermes-settings.txt'}")
        say("\n  If start-engine.sh was made before the side card was plugged in, run ./install.sh once more so the main engine")
        say("  is pinned to the 1080 Ti.")


def cmd_replay(args):
    say(f"Hermes replay against {args.url}")
    r = replay(args.url, turns=args.turns, model=args.model_name, label=args.url, api_key=args.api_key)
    say(f"\nfirst token: avg {r['ttft_mean']} s, last turn {r['ttft_last']} s, final prompt {r['final_prompt_tokens']} tokens, "
        f"processed again per turn: {r['reprocessed_mean'] if r['reprocessed_mean'] is not None else 'not reported by this server'}")
    out = ROOT / f"replay-{re.sub(r'[^A-Za-z0-9]+', '_', args.url)}.json"
    out.write_text(json.dumps(r, indent=1))
    say(f"saved {out}")


# ---------------------------------------------------------------- turn-speed tuner (./install.sh turns)

EXPS_RE = r"ffn_(up|down|gate_up|gate)_(ch|)exps"
REPLY_TOKENS = 150  # a typical orchestrator reply or tool call, used to weigh reading speed against writing speed
MiB = 1 << 20


def gguf_tensor_bytes(path):
    """tensor name -> bytes on disk, read from the GGUF headers of every file of a split model (no numpy needed)"""
    p = Path(path)
    m = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", p.name)
    files = sorted(p.parent.glob(f"{m.group(1)}-*-of-{m.group(2)}.gguf")) if m else [p]
    out = {}
    for f in files:
        size = f.stat().st_size
        with open(f, "rb") as fh:
            rd = lambda n: fh.read(n)
            u32 = lambda: struct.unpack("<I", rd(4))[0]
            u64 = lambda: struct.unpack("<Q", rd(8))[0]
            if rd(4) != b"GGUF":
                raise ValueError(f"{f} is not a GGUF file")
            ver = u32()
            if ver < 2:
                raise ValueError("GGUF v1 is not supported")
            n_t, n_kv = u64(), u64()
            fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            def skip_val(t):
                if t in fixed:
                    return rd(fixed[t])
                if t == 8:
                    return rd(u64())
                if t == 9:
                    it, n = u32(), u64()
                    if it in fixed:
                        fh.seek(fixed[it] * n, 1)
                    else:
                        for _ in range(n):
                            skip_val(it)
                    return None
                raise ValueError(f"unknown GGUF value type {t}")
            align = 32
            for _ in range(n_kv):
                key = rd(u64()).decode(errors="replace")
                t = u32()
                v = skip_val(t)
                if key == "general.alignment" and t == 4:
                    align = struct.unpack("<I", v)[0]
                if re.fullmatch(r"[^.]+\.(block_count|nextn_predict_layers|expert_count|expert_used_count)", key) and t == 4:
                    out["@" + key.rsplit(".", 1)[1]] = struct.unpack("<I", v)[0]
            infos = []
            for _ in range(n_t):
                name = rd(u64()).decode(errors="replace")
                nd = u32()
                fh.seek(8 * nd, 1)
                u32()  # type
                infos.append((u64(), name))
            pos = fh.tell()
            start = (pos + align - 1) // align * align
        infos.sort()
        for i, (off, name) in enumerate(infos):
            end = infos[i + 1][0] if i + 1 < len(infos) else size - start
            out[name] = end - off
    # keys starting with @ hold block_count, nextn_predict_layers, expert_count and expert_used_count
    return out


def expert_split_plan(model, vk_free, cu_free, ctx, ub, cut_vk=0, cut_cu=0):
    """Every layer, with its attention and KV cache, on the Radeon; only the experts of the last layers on the 1080 Ti.
    The 1080 Ti (Pascal) can't run Qwen4's sparse attention on CUDA, and one attention layer on it turns sparse
    attention off for the whole model. Experts are plain matrix work, which Pascal does well.
    cut_vk/cut_cu: how many expert layers to move off each card after an out-of-memory start."""
    sizes = gguf_tensor_bytes(model)
    n_main = sizes.get("@block_count", 0) - sizes.get("@nextn_predict_layers", 0)
    exp, other = {}, 0
    for name, b in sizes.items():
        if name.startswith("@"):
            continue
        m = re.match(r"blk\.(\d+)\.", name)
        if m and re.search(EXPS_RE, name):
            exp[int(m.group(1))] = exp.get(int(m.group(1)), 0) + b
        elif m and int(m.group(1)) >= n_main > 0:
            pass  # the MTP draft layer, not loaded without MTP drafting
        elif name.startswith(("per_layer_token_embd", "token_embd")):
            pass  # input tables, kept in RAM by llama.cpp
        else:
            other += b
    layers = sorted(l for l in exp if n_main <= 0 or l < n_main)
    kv = 2300 * MiB * ctx / 131072
    vk_budget = vk_free - 768 * MiB - kv - (900 + 300 * ub / 512) * MiB - other
    cu_budget = cu_free - 768 * MiB - (350 + 150 * ub / 512) * MiB
    on_cu, on_vk = [], []
    for l in reversed(layers):
        if exp[l] <= cu_budget:
            on_cu.append(l)
            cu_budget -= exp[l]
        else:
            break
    on_cu = sorted(on_cu)
    if cut_cu > 0:  # out of memory last time: give the 1080 Ti fewer layers
        on_cu = on_cu[min(cut_cu, len(on_cu)):]
    for l in layers:
        if l in on_cu:
            continue
        if exp[l] <= vk_budget:
            on_vk.append(l)
            vk_budget -= exp[l]
    if cut_vk > 0:
        on_vk = on_vk[:len(on_vk) - min(cut_vk, len(on_vk))]
    on_cpu = [l for l in layers if l not in on_cu and l not in on_vk]
    # a negative cut adds layers beyond the estimate, to fill a card that had room left
    for _ in range(max(0, -cut_cu)):
        if on_cpu:
            on_cu.append(on_cpu.pop())  # the highest RAM layer
    for _ in range(max(0, -cut_vk)):
        if on_cpu:
            on_vk.append(on_cpu.pop(0))  # the lowest RAM layer
    on_cu, on_vk = sorted(on_cu), sorted(on_vk)
    alt = lambda ls: "blk\\.(" + "|".join(map(str, ls)) + ")\\." + EXPS_RE
    ot = ",".join(([f"{alt(on_cu)}=CUDA0"] if on_cu else []) + ([f"{alt(on_cpu)}=CPU"] if on_cpu else []))
    plan = {"cuda": on_cu, "vulkan": on_vk, "cpu": on_cpu,
            "gib": {k: round(sum(exp[l] for l in v) / 2**30, 1) for k, v in (("cuda", on_cu), ("vulkan", on_vk), ("cpu", on_cpu))}}
    return ot, plan


def move_radeon_experts_to_ram(argv, model, n_layers):
    """an experts-split with n_layers fewer expert layers on the Radeon: the highest ones go to RAM, next to the RAM block"""
    if "-ot" not in argv:
        return None, None
    ot = argv[argv.index("-ot") + 1]
    groups = {dev: set(map(int, ids.split("|"))) for ids, dev in re.findall(r"blk\\\.\(([\d|]+)\)\\\.[^=]*=(CUDA0|CPU)", ot)}
    sizes = gguf_tensor_bytes(model)
    n_main = sizes.get("@block_count", 0) - sizes.get("@nextn_predict_layers", 0)
    on_cu, on_cpu = groups.get("CUDA0", set()), groups.get("CPU", set())
    on_vk = [l for l in range(n_main) if l not in on_cu and l not in on_cpu]
    if not on_vk:
        return None, None
    moved = sorted(on_vk)[-min(n_layers, len(on_vk)):]
    on_cpu = sorted(on_cpu | set(moved))
    alt = lambda ls: "blk\\.(" + "|".join(map(str, sorted(ls))) + ")\\." + EXPS_RE
    new_ot = ",".join(([f"{alt(on_cu)}=CUDA0"] if on_cu else []) + [f"{alt(on_cpu)}=CPU"])
    gib = lambda ls: round(sum(b for n, b in sizes.items() if re.match(r"blk\.(%s)\.%s" % ("|".join(map(str, ls)), EXPS_RE), n))
                           / 2**30, 1) if ls else 0
    return set_opt(argv, "-ot", new_ot), {"moved": moved, "gib_ram": gib(on_cpu)}


def full_attention_layers(model):
    """layers with full (QSA) attention, by their tensors; the others are linear-attention layers"""
    sizes = gguf_tensor_bytes(model)
    return {int(m.group(1)) for n in sizes for m in [re.match(r"blk\.(\d+)\.(attn_q\.weight|indexer\.)", n)] if m}


def layers_on_cuda_plan(argv, model, cuda_id, move_full_experts=0):
    """whole linear-attention layers (weights, recurrent state) on the 1080 Ti for the layers whose experts are there now.
    Full-attention layers stay on the Radeon, since Pascal can't run the sparse attention. move_full_experts: how many
    full-attention layers also take their experts back to the Radeon, to make room on the 1080 Ti."""
    if "-ot" not in argv:
        return None, None
    ot = argv[argv.index("-ot") + 1]
    groups = {dev: sorted(map(int, ids.split("|"))) for ids, dev in re.findall(r"blk\\\.\(([\d|]+)\)\\\.[^=]*=(CUDA0|CPU)", ot)}
    on_cu = groups.get("CUDA0", [])
    if not on_cu:
        return None, None
    full = full_attention_layers(model)
    linear = [l for l in on_cu if l not in full]
    full_cu = [l for l in on_cu if l in full]
    back = full_cu[:move_full_experts]
    keep_cu = [l for l in on_cu if l not in back]
    alt = lambda ls: "blk\\.(" + "|".join(map(str, sorted(ls))) + ")\\." + EXPS_RE
    parts = ([f"{alt(keep_cu)}=CUDA0"] if keep_cu else []) + ([f"{alt(groups['CPU'])}=CPU"] if groups.get("CPU") else [])
    hops = 2 + sum(2 if l in back else 4 for l in full_cu)
    return set_opt(argv, "-ot", ",".join(parts)), {"env": {"DUO_LAYER_DEVICES": f"{cuda_id}:" + ",".join(map(str, linear))},
                                                   "linear": linear, "experts_back": back, "hops": hops}


def radeon_expert_mib(model):
    """average MiB of one layer's experts"""
    sizes = gguf_tensor_bytes(model)
    per = {}
    for n, b in sizes.items():
        m = re.match(r"blk\.(\d+)\.", n)
        if m and re.search(EXPS_RE, n):
            per[int(m.group(1))] = per.get(int(m.group(1)), 0) + b
    return (sum(per.values()) / len(per) / MiB) if per else 450


def oom_device(err):
    e = str(err)
    if not re.search(r"out of memory|OutOfDeviceMemory|unable to allocate|failed to allocate|failed to create.context", e, re.I):
        return None
    return "cuda" if re.search(r"CUDA0|cudaMalloc", e) else "vulkan"


def turn_test(name, desc, argv, env, bin_dir, model, logs, turns, scale=1.0, while_up=None):
    say(f"\n  -- {name}: {desc}")
    res = {"name": name, "desc": desc, "argv": argv,
           "env": {k: v for k, v in env.items() if k in ("CUDA_VISIBLE_DEVICES", "DUO_LAYER_DEVICES", "DUO_DRAFT_VOCAB",
                                                         "VK_ADD_DRIVER_FILES") or k in TUNING_ENV or k in KERNEL_ENV}}
    log = logs / f"turns-{name}.log"
    try:
        with Server(bin_dir, model, argv, env, log) as s:
            res["load_s"] = round(s.load_s)
            if while_up:
                res["mem_up"] = while_up()
            res["decode"] = decode_speed(s.url, 128, 1)
            res["replay"] = replay(s.url, turns=turns, sys_words=max(8, int(11000 * scale)), turn_words=max(8, int(2200 * scale)),
                                   n_predict=64, label=name, quiet=True)
        txt = log.read_text(errors="replace")
        res["sparse_attention"] = ("on" if "Flash Attention over K/V rows enabled" in txt else
                                   "off" if "Flash Attention over K/V rows not supported" in txt else "?")
        res.update(log_facts(log))
        m = re.search(r"failed to initialize speculative decoding context: (.*)", txt)
        if m and "--spec-type" in argv:
            raise RuntimeError(f"drafting didn't start, so these would be plain numbers: {m.group(1).strip()}")
        res["ok"] = True
        rp = res["replay"]
        warm = [x["ttft_s"] for x in rp["rows"][1:]] or [rp["ttft_mean"]]
        rp["ttft_warm"] = round(sum(warm) / len(warm), 2)
        tps = (res.get("decode") or {}).get("tps") or 0
        res["turn_s"] = round(rp["ttft_warm"] + (REPLY_TOKENS / tps if tps else 99), 2)
        say(f"     Hermes turns after the first: {rp['ttft_warm']} s to the first token; decode {tps or '?'} tok/s; "
            f"a {REPLY_TOKENS}-token reply done in ~{res['turn_s']} s"
            + (f"; sparse attention {res['sparse_attention']}" if res["sparse_attention"] != "?" else ""))
    except Exception as e:
        res["ok"] = False
        res["error"] = str(e)[-1500:]
        say(f"     FAILED: {str(e)[-300:]}")
    return res


def loads(argv, env, bin_dir, model, logs, name):
    """start the server and stop it again: does this placement fit? Returns None or the out-of-memory card."""
    try:
        with Server(bin_dir, model, argv, env, logs / f"turns-{name}-fit.log"):
            pass
        return None
    except Exception as e:
        return oom_device(str(e)) or "other"


def fill_split(model, amd, nv_cuda, ctx, ub, rest, env, bin_dir, model_path, logs, name):
    """find how many expert layers each card really holds: start from the estimate, back off on out-of-memory,
    then add layers one at a time while the server still starts. One layer stays free on the Radeon for the desktop."""
    cut = {"vulkan": 0, "cuda": 0}

    def argv_for(c):
        ot, plan = expert_split_plan(model, amd["free"] * MiB, nv_cuda["free"] * MiB, ctx, ub, c["vulkan"], c["cuda"])
        a = ["--device", f"{amd['id']},{nv_cuda['id']}", "-ngl", "999", "-ts", "1,0", "-ot", ot] + \
            set_opt(set_opt(set_opt(rest, "-ub", str(ub)), "-b", str(max(2048, ub))), "--load-mode", "none")
        return a, plan

    for _ in range(8):  # back off until it starts
        a, plan = argv_for(cut)
        say(f"     trying experts: 1080 Ti {plan['gib']['cuda']} GiB, Radeon {plan['gib']['vulkan']} GiB, RAM {plan['gib']['cpu']} GiB")
        bad = loads(a, env, bin_dir, model_path, logs, name)
        if bad is None:
            break
        if bad == "other":
            return None, None
        cut[bad] += 1
    else:
        return None, None
    for dev in ("cuda", "vulkan"):  # then fill each card while it still starts
        for _ in range(6):
            trial = dict(cut, **{dev: cut[dev] - 1})
            a, plan = argv_for(trial)
            if not plan["cpu"] or plan == argv_for(cut)[1]:
                break
            say(f"     room left? trying one more layer on the {'1080 Ti' if dev == 'cuda' else 'Radeon'}")
            if loads(a, env, bin_dir, model_path, logs, name) is not None:
                break
            cut = trial
    if cut["vulkan"] < 0:
        cut["vulkan"] += 1  # keep one layer's worth free on the card that drives the desktop
    return argv_for(cut)


def cmd_turns(args):
    """try placements and batch sizes on the winning engine, judged by Hermes' time to first token per turn"""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    rj = work / "results.json"
    if not rj.exists():
        die("run ./install.sh first: the turn tuner starts from its results")
    prev = json.loads(rj.read_text())
    ok = [r for r in prev["results"] if r.get("ok") and r.get("replay")]
    base = min(ok, key=lambda r: r["replay"]["ttft_mean"]) if ok else None
    if not base:
        die("results.json has no working engine with a Hermes replay to start from")
    ctx = args.ctx if "--ctx" in sys.argv else (prev.get("chosen_ctx") or args.ctx)
    sysinfo = detect_system()
    exe = Path(args.bin_dir).resolve() / "llama-server" if args.bin_dir else find_bin(work / "build", "llama-server")
    if not exe or not exe.is_file():
        die("no engine build found: run ./install.sh first")
    bin_dir = exe.parent
    cfg = {"cuda": (bin_dir / "libggml-cuda.so").exists()}
    env = lib_env(cfg)
    main_nv, side_nv = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg["cuda"] and side_nv and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    model = Path(args.model or prev.get("model") or "").expanduser()
    if not args.model and not prev.get("model"):
        die("pass the model again: ./install.sh turns --model /path/to/the/first/file.gguf")
    if not model.is_file():
        die(f"model not found: {model}")
    stop_ollama()
    devs, _ = list_devices(bin_dir, env)
    amd, nv_cuda, _ = pick_devices(devs)
    turns = 6 if args.quick else 8
    base_argv = set_opt(base["argv"], "-c", str(ctx))
    no_mtp = lambda a: drop_opt(drop_opt(a, "--spec-type"), "--spec-draft-n-max")
    results = []
    say(f"\n[turns] context {ctx // 1024}K, starting from {base['name']}")

    # what start-engine.sh runs now, if an earlier turns run changed it
    tr = work / "turns-results.json"
    now_argv = None
    if tr.exists():
        try:
            old = [r for r in json.loads(tr.read_text()) if r.get("ok")]
            if old:
                now_argv = min(old, key=lambda r: r.get("turn_s") or r["replay"]["ttft_mean"])["argv"]
        except (ValueError, KeyError):
            now_argv = None
    if now_argv and "-ot" in now_argv and str(ctx) not in now_argv:
        now_argv = None  # an experts-split sized for another context: it would not fit
    results.append(turn_test("now", "what start-engine.sh runs now, measured again", set_opt(now_argv or base_argv, "-c", str(ctx)),
                             env, bin_dir, model, logs, turns, args.scale))
    results.append(turn_test("fit", "the engine places everything (both cards share the layers), no MTP, chunks of 1024, RAM part loaded outright",
                             set_opt(set_opt(set_opt(no_mtp(base_argv), "-ub", "1024"), "-b", "2048"), "--load-mode", "none"),
                             env, bin_dir, model, logs, turns, args.scale))

    if amd and nv_cuda and cfg["cuda"]:
        rest = no_mtp(drop_opt(drop_opt(drop_opt(drop_opt(drop_opt(drop_opt(drop_opt(drop_opt(
            base_argv, "--device"), "--fit"), "--fit-target"), "-ngl"), "-ts"), "-ot"), "-ub"), "-b"))
        for ub in (1024, 2048):
            name = f"experts-split-ub{ub}"
            say(f"\n  -- {name}: sizing it to your cards")
            argv, plan = fill_split(model, amd, nv_cuda, ctx, ub, rest, env, bin_dir, model, logs, name)
            if not argv:
                results.append({"name": name, "desc": "did not start, see the logs", "argv": [], "ok": False})
                continue
            desc = (f"all attention on the Radeon (sparse attention stays on), no MTP, chunks of {ub}; experts: "
                    f"{plan['gib']['cuda']} GiB on the 1080 Ti, {plan['gib']['vulkan']} GiB on the Radeon, {plan['gib']['cpu']} GiB in RAM")
            r = turn_test(name, desc, argv, env, bin_dir, model, logs, turns, args.scale)
            r["plan"] = plan
            results.append(r)

    good = [r for r in results if r.get("ok")]
    report = ROOT / "turns-results.md"
    L = ["# Hermes turn speed", "", f"Date: {time.strftime('%Y-%m-%d %H:%M')}, context {ctx // 1024}K, {turns} replay turns "
         "(each adds ~3K tokens of tool output, with a title request every 2 turns)", "",
         f"Turn = time to the first token on turns after the first, plus writing a {REPLY_TOKENS}-token reply. "
         "The first turn (reading the whole ~15K system prompt) is in the details.", "",
         "| Setup | Turn | First token | Decode tok/s | Sparse attention | starts in |", "|---|---|---|---|---|---|"]
    for r in results:
        if r.get("ok"):
            L.append(f"| {r['name']} | {r['turn_s']} s | {r['replay']['ttft_warm']} s | "
                     f"{r['decode']['tps'] if r.get('decode') else '?'} | {r.get('sparse_attention', '?')} | {r.get('load_s')} s |")
        else:
            L.append(f"| {r['name']} | failed | | | | |")
    L += [""] + [f"- **{r['name']}**: {r['desc']}" for r in results]
    win = min(good, key=lambda r: r["turn_s"]) if good else None
    now = next((r for r in good if r["name"] == "now"), None)
    if win and (not now or (win is not now and win["turn_s"] <= 0.95 * now["turn_s"])):
        gaming = []
        for g in prev["results"]:
            if g.get("name") == "gaming" and g.get("ok"):
                ga = set_opt(no_mtp(g["argv"]), "-c", str(ctx))
                say(f"\n  checking that gaming mode starts at {ctx // 1024}K")
                if loads(ga, env, bin_dir, model, logs, "gaming") is None:
                    gaming.append(dict(g, argv=ga))
                    L += ["", f"start-gaming.sh uses {ctx // 1024}K too, so Hermes keeps one context size in both modes."]
                else:
                    gaming.append(g)
                    L += ["", f"**Gaming mode didn't start at {ctx // 1024}K**, so start-gaming.sh keeps its old context. "
                          "Set Hermes' context_length to the smaller of the two."]
        write_start_scripts(work, bin_dir, model, [dict(win, name="turns-best")] + gaming, cfg, "turns-best")
        was = f"{now['turn_s']} s -> " if now else ""
        L += ["", f"start-engine.sh now runs **{win['name']}** at {ctx // 1024}K: turn {was}{win['turn_s']} s."]
        say(f"\n  start-engine.sh now runs {win['name']} at {ctx // 1024}K: turn {was}{win['turn_s']} s")
    else:
        L += ["", "start-engine.sh is unchanged: nothing was at least 5% faster per turn."]
        say("\n  start-engine.sh is unchanged: nothing was at least 5% faster per turn")
    L += ["", "## Details", ""]
    for r in results:
        L += [f"### {r['name']}", "", "```", " ".join(r["argv"]), "```"]
        if r.get("plan"):
            L.append(f"- expert layers: 1080 Ti {r['plan']['cuda']}, Radeon {r['plan']['vulkan']}, RAM {r['plan']['cpu']}")
        if r.get("replay"):
            L.append("- turns: " + "; ".join(f"{x['turn']}: {x['ttft_s']} s / again {x['reprocessed']}" for x in r["replay"]["rows"]))
        if r.get("mib_by_buffer"):
            L.append(f"- mib_by_buffer: {r['mib_by_buffer']}")
        if r.get("error"):
            L.append(f"- error: {r['error'][-400:]}")
        L.append("")
    report.write_text("\n".join(L) + "\n")
    (work / "turns-results.json").write_text(json.dumps(results, indent=1))
    for scope, unit in STOPPED_UNITS:
        say(f"  Stopped for the test: {unit}. It starts again when this command ends.")
    say(f"\n  Report: {report}\nDone. Send turns-results.md back.")


# ---------------------------------------------------------------- gaming-mode model choice (./install.sh gaming)

TOOL_DEFS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file from disk",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "search_web", "description": "Search the web",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Run a shell command on this machine",
     "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}},
]
# (prompt, expected tool or None for "answer directly", key, text the argument should contain)
TOOL_CASES = [
    ("What's the weather in Lisbon right now?", "get_weather", "city", "lisbon"),
    ("Show me what's in /etc/hosts.", "read_file", "path", "/etc/hosts"),
    ("Find recent news about the RX 7800 XT price.", "search_web", "query", "7800"),
    ("How much free disk space is left on this machine?", "run_command", "cmd", "df"),
    ("Open /var/log/pacman.log and tell me the last package installed.", "read_file", "path", "/var/log/pacman.log"),
    ("What is 17 times 3? Answer directly.", None, None, None),
    ("List the files in ~/duo-engine.", "run_command", "cmd", "ls"),
    ("Is it raining in Tokyo?", "get_weather", "city", "tokyo"),
]


def tool_call_check(url, extra=None):
    """a small agent check: does the model pick the right tool with the right argument, and skip tools when none is needed"""
    ok, rows = 0, []
    for prompt, tool, key, want in TOOL_CASES:
        body = {"model": "local", "messages": [{"role": "system", "content": "You are an agent. Use a tool when one is needed."},
                                               {"role": "user", "content": prompt}],
                "tools": TOOL_DEFS, "temperature": 0, "max_tokens": 1024}
        body.update(extra if extra is not None else {"chat_template_kwargs": {"enable_thinking": False}})
        if "thinking_budget_tokens" in body:
            body["max_tokens"] = body["thinking_budget_tokens"] + 1024
        try:
            r = post(url + "/v1/chat/completions", body)
            msg = (r.get("choices") or [{}])[0].get("message") or {}
            calls = msg.get("tool_calls") or []
            if tool is None:
                good = not calls
                got = "answered directly" if good else calls[0]["function"]["name"]
            else:
                good, got = False, "no tool call"
                for c in calls:
                    fn = c.get("function") or {}
                    args = json.loads(fn.get("arguments") or "{}")
                    got = f"{fn.get('name')}({args})"
                    if fn.get("name") == tool and want in str(args.get(key, "")).lower():
                        good = True
                        break
        except Exception as e:
            good, got = False, f"error: {str(e)[:80]}"
        ok += good
        rows.append({"prompt": prompt, "ok": bool(good), "got": got[:120]})
    return {"score": ok, "of": len(TOOL_CASES), "rows": rows}


def cmd_gaming(args):
    """compare gaming-mode models on the 1080 Ti alone: the 35B (slower, same brain) against a small model that fits"""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    rj = work / "results.json"
    if not rj.exists():
        die("run ./install.sh first: the gaming test starts from its results")
    prev = json.loads(rj.read_text())
    big = Path(args.model or prev.get("model") or "").expanduser()
    if not big.is_file():
        die("pass the 35B again: ./install.sh gaming --model /path/to/the/first/file.gguf")
    small_name = args.gaming_model or "qwen3.5:9b"
    small = Path(small_name).expanduser() if small_name.endswith(".gguf") else ollama_blob(small_name)
    if not os.access(small, os.R_OK):
        die(f"Ollama's copy is at {small}, but only the ollama user can read it. Copy it out once:\n"
            f"  sudo install -m 644 -o $USER {small} ~/models/{re.sub(r'[^A-Za-z0-9.]+', '-', small_name)}.gguf\n"
            f"then pass --gaming-model ~/models/{re.sub(r'[^A-Za-z0-9.]+', '-', small_name)}.gguf")
    say(f"  small model for gaming mode: {small}")
    exe = Path(args.bin_dir).resolve() / "llama-server" if args.bin_dir else find_bin(work / "build", "llama-server")
    if not exe or not exe.is_file():
        die("no engine build found: run ./install.sh first")
    bin_dir = exe.parent
    cfg = {"cuda": (bin_dir / "libggml-cuda.so").exists()}
    env = lib_env(cfg)
    sysinfo = detect_system()
    main_nv, side_nv = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg["cuda"] and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    # the same context as the main engine, so Hermes keeps one context size in both modes
    ctx = args.ctx if "--ctx" in sys.argv else None
    se = ROOT / "start-engine.sh"
    if not ctx and se.exists():
        m = re.search(r" -c (\d+)", se.read_text())
        ctx = int(m.group(1)) if m else None
    ctx = ctx or prev.get("chosen_ctx") or args.ctx
    stop_ollama()
    devs, _ = list_devices(bin_dir, env)
    _, nv_cuda, nv_vk = pick_devices(devs)
    nv = nv_cuda or nv_vk
    if not nv:
        die("the 1080 Ti isn't visible to the engine")
    no_mtp = lambda a: drop_opt(drop_opt(a, "--spec-type"), "--spec-draft-n-max")
    g = next((r for r in prev["results"] if r.get("name") == "gaming" and r.get("ok")), None)
    big_argv = set_opt(no_mtp(g["argv"]), "-c", str(ctx)) if g else \
        ["--device", nv["id"], "-c", str(ctx), "-np", "1", "--fit", "on"] + BASE + HERMES
    small_argv = ["--device", nv["id"], "-c", str(ctx), "-np", "1", "--fit", "on"] + BASE + HERMES + ["-ub", "1024", "-b", "2048"]
    turns = 6 if args.quick else 8
    say(f"\n[gaming] 1080 Ti alone, context {ctx // 1024}K, thinking off (as in docs/HERMES-SETUP.md)")
    results = []
    for name, model, argv, desc in (("gaming-35b", big, big_argv, "Qwen4-35B-A3B, the same model as normal mode"),
                                    ("gaming-small", small, small_argv, f"{small_name}, small enough to fit the card")):
        argv = set_opt(argv, "-rea", "off")
        r = turn_test(name, desc, argv, env, bin_dir, model, logs, turns, args.scale)
        r["model"] = str(model)
        if r.get("ok"):
            try:
                with Server(bin_dir, model, argv, env, logs / f"{name}-tools.log") as s:
                    r["tools"] = tool_call_check(s.url)
                say(f"     tool calls right: {r['tools']['score']} of {r['tools']['of']}")
            except Exception as e:
                say(f"     tool check failed: {str(e)[-200:]}")
        results.append(r)

    L = ["# Gaming mode: 35B or a small model", "", f"Date: {time.strftime('%Y-%m-%d %H:%M')}, 1080 Ti alone, context {ctx // 1024}K, "
         f"thinking off, {turns} Hermes replay turns.", "",
         f"Turn = time to the first token on turns after the first, plus writing a {REPLY_TOKENS}-token reply. "
         f"Tool calls = right tool with the right argument, out of {len(TOOL_CASES)} agent prompts (one should need no tool).", "",
         "| Model | Turn | First token | Decode tok/s | Tool calls right | starts in |", "|---|---|---|---|---|---|"]
    for r in results:
        if r.get("ok"):
            t = r.get("tools") or {}
            L.append(f"| {r['name']} | {r['turn_s']} s | {r['replay']['ttft_warm']} s | {r['decode']['tps'] if r.get('decode') else '?'} | "
                     f"{t.get('score', '?')} of {t.get('of', '?')} | {r.get('load_s')} s |")
        else:
            L.append(f"| {r['name']} | failed | | | | |")
    L += [""] + [f"- **{r['name']}**: {r['desc']}" for r in results]
    small_r = next((r for r in results if r["name"] == "gaming-small" and r.get("ok")), None)
    if small_r:
        ld = ""
        nvcc = find_nvcc()
        if cfg.get("cuda") and nvcc:
            ld = f'export LD_LIBRARY_PATH="{":".join(cuda_lib_dirs(nvcc[0])) or Path(nvcc[0]).parent.parent / "lib64"}:${{LD_LIBRARY_PATH:-}}"\n'
        envs = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in small_r.get("env", {}).items())
        argv = " ".join(shlex.quote(a) for a in drop_opt(drop_opt(small_r["argv"], "-lv"), "-rea"))
        p = ROOT / "start-gaming-small.sh"
        p.write_text(f"#!/usr/bin/env bash\n# gaming mode with {small_name} on the 1080 Ti alone. Made by engine.py.\n"
                     f"pkill -f 'llama-server.*--port {PORT}' 2>/dev/null; sleep 2\nunset {' '.join(VK_ONLY_VARS)}\n{ld}{envs}"
                     f"exec {shlex.quote(str(bin_dir / 'llama-server'))} -m {shlex.quote(str(small))} {argv} --host 0.0.0.0 --port {PORT} \"$@\"\n")
        p.chmod(0o755)
        L += ["", "start-gaming-small.sh runs the small model in gaming mode, at the same context and port. start-gaming.sh is unchanged. "
              "To use the small one, point duo-gaming.service's ExecStart at start-gaming-small.sh."]
    L += ["", "## Tool-call answers", ""]
    for r in results:
        for row in (r.get("tools") or {}).get("rows", []):
            L.append(f"- {r['name']}: {'right' if row['ok'] else 'WRONG'}: {row['prompt']} -> {row['got']}")
    L += ["", "## Details", ""]
    for r in results:
        L += [f"### {r['name']}", "", "```", " ".join(r.get("argv") or []), "```"]
        if r.get("replay"):
            L.append("- turns: " + "; ".join(f"{x['turn']}: {x['ttft_s']} s / again {x['reprocessed']}" for x in r["replay"]["rows"]))
        if r.get("mib_by_buffer"):
            L.append(f"- mib_by_buffer: {r['mib_by_buffer']}")
        if r.get("error"):
            L.append(f"- error: {r['error'][-400:]}")
        L.append("")
    report = ROOT / "gaming-results.md"
    report.write_text("\n".join(L) + "\n")
    for scope, unit in STOPPED_UNITS:
        say(f"  Stopped for the test: {unit}. It starts again when this command ends.")
    say(f"\n  Report: {report}\nDone. Send gaming-results.md back.")


# ---------------------------------------------------------------- Glimmer 1.5 as the local worker (./install.sh glimmer)

GLIMMER_REPOS = ["unsloth/Muse-Glimmer-1.5-30B-GGUF", "ggml-org/Muse-Glimmer-1.5-30B-GGUF", "meta-models/Muse-Glimmer-1.5-30B-GGUF"]


def hf_pick(repos, want, avoid=("mmproj",), prefer=()):
    """(repo, file entry) of the smallest GGUF whose name matches want, checking repos in order"""
    for repo in repos:
        try:
            tree = hf_json(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=1")
        except (urllib.error.URLError, OSError, ValueError):
            continue
        files = [t for t in tree if t.get("type") == "file" and t["path"].endswith(".gguf")
                 and re.search(want, t["path"], re.I) and not any(a in t["path"].lower() for a in avoid)
                 and not re.search(r"-0000[2-9]-of-", t["path"])]
        for pref in list(prefer) + [""]:
            hits = [t for t in files if re.search(pref, t["path"], re.I)] if pref else files
            if hits:
                return repo, min(hits, key=lambda t: t.get("size") or 0)
    return None, None


def get_glimmer(args, work):
    """the Glimmer 1.5 model and its DFlash-2 draft model: given paths, found on disk, or downloaded after asking"""
    found = {}
    for key, pat in (("model", r"Muse-Glimmer-1\.5.*Q4_K"), ("draft", r"(dflash|assistant).*Glimmer-1\.5|Glimmer-1\.5.*(dflash|assistant)")):
        given = getattr(args, f"glimmer_{key}", None)
        if given:
            p = Path(given).expanduser()
            if not p.is_file():
                die(f"not found: {p}")
            found[key] = p
            continue
        for r in [work / "models", Path.home() / "models", Path.home() / ".cache" / "huggingface", Path.home() / "Downloads"]:
            if r.is_dir():
                hits = sorted(x for x in r.rglob("*.gguf") if re.search(pat, x.name, re.I) and "mmproj" not in x.name.lower()
                              and (key == "draft" or not re.search(r"dflash|assistant", x.name, re.I)))
                if hits:
                    found[key] = hits[0]
                    say(f"  found the Glimmer {key}: {hits[0]}")
                    break
    need = [k for k in ("model", "draft") if k not in found]
    if need:
        plan = {}
        if "model" in need:
            plan["model"] = hf_pick(GLIMMER_REPOS, r"Glimmer-1\.5", avoid=("mmproj", "dflash", "assistant"),
                                    prefer=(r"UD-Q4_K_XL", r"Q4_K_M"))
        if "draft" in need:
            plan["draft"] = hf_pick(["ggml-org/Muse-Glimmer-1.5-30B-GGUF", "meta-models/Muse-Glimmer-1.5-30B-GGUF",
                                     "unsloth/Muse-Glimmer-1.5-30B-GGUF"], r"dflash|assistant", avoid=("mmproj",),
                                    prefer=(r"Q4_0", r"Q4_K", r"Q8_0"))
        missing = [k for k, (repo, f) in plan.items() if not f]
        if missing:
            die("couldn't find the Glimmer 1.5 " + " and ".join(missing) + " on Hugging Face. Download them yourself and pass "
                "--glimmer-model PATH and --glimmer-draft PATH")
        total = sum(f.get("size", 0) for _, f in plan.values()) / 2**30
        lines = "\n".join(f"    {repo}/{f['path']} ({f.get('size', 0) / 2**30:.1f} GiB)" for repo, f in plan.values())
        say(f"\n  To test Glimmer 1.5 I need:\n{lines}")
        if not ask(f"  Download {total:.1f} GiB into {work / 'models'}?", default=True):
            die("no download, nothing to test")
        for k, (repo, f) in plan.items():
            dest = work / "models" / repo.replace("/", "__") / f["path"]
            download(repo, f["path"], dest, f.get("size", 0))
            found[k] = dest
    return found["model"], found["draft"]


def worker_measure(name, desc, argv, model, e, extra, bin_dir, logs, turns, scale, prefix="glimmer"):
    """a worker turn as Hermes runs it, thinking on: first token + thinking + a 150-token answer, and the tool check"""
    t = turn_test(name, desc, argv, e, bin_dir, model, logs, turns, scale)
    if not t.get("ok"):
        return t
    try:
        with Server(bin_dir, model, argv, e, logs / f"{prefix}-{name}-checks.log") as s:
            t["json"] = structured_speed(s.url)
            t["think"] = think_speed(s.url, extra=extra)
            t["tools"] = tool_call_check(s.url, dict(WORKER_THINKING, **(extra or {})))
    except Exception as ex:
        say(f"     checks failed: {str(ex)[-200:]}")
        return t
    p, j = (t.get("decode") or {}).get("tps") or 0, (t.get("json") or {}).get("tps") or 0
    mix = 2 / (1 / p + 1 / j) if p and j else (p or j)
    th = t.get("think") or {}
    t["think_s"] = round(th["n"] / th["tps"], 2) if th.get("n") and th.get("tps") else 0
    t["turn_mix"] = round(t["replay"]["ttft_warm"] + t["think_s"] + (REPLY_TOKENS / mix if mix else 99), 2)
    # the same turn with the thinking held at GLIMMER_THINK_TOKENS: how long the model thinks changes with tiny differences in
    # the math (a new kernel adds in another order), so a speed comparison must not count a longer or shorter think
    t["turn_fixed"] = round(t["replay"]["ttft_warm"] + (GLIMMER_THINK_TOKENS / th["tps"] if th.get("tps") else 99)
                            + (REPLY_TOKENS / mix if mix else 99), 2)
    say(f"     thinking {th.get('tps')} tok/s over {th.get('n')} tokens ({t['think_s']} s); JSON {j} tok/s; "
        f"tool calls right with thinking on: {t['tools']['score']} of {t['tools']['of']}; turn {t['turn_mix']} s, "
        f"{t['turn_fixed']} s at {GLIMMER_THINK_TOKENS} thinking tokens")
    return t


def write_glimmer_start(best, bin_dir, gmodel, cfg):
    """start-glimmer.sh for the chosen Glimmer setup, on the same port as start-engine.sh"""
    ld = ""
    nvcc = find_nvcc()
    if cfg.get("cuda") and nvcc:
        ld = f'export LD_LIBRARY_PATH="{":".join(cuda_lib_dirs(nvcc[0])) or Path(nvcc[0]).parent.parent / "lib64"}:${{LD_LIBRARY_PATH:-}}"\n'
    envs = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in best.get("env", {}).items())
    argv = " ".join(shlex.quote(a) for a in drop_opt(best["argv"], "-lv"))
    p = ROOT / "start-glimmer.sh"
    p.write_text(f"#!/usr/bin/env bash\n# {best['name']}: {best['desc']}. Made by engine.py. Same port as start-engine.sh.\n"
                 f"pkill -f 'llama-server.*--port {PORT}' 2>/dev/null; sleep 2\nunset {' '.join(VK_ONLY_VARS)}\n{ld}{envs}"
                 f"exec {shlex.quote(str(bin_dir / 'llama-server'))} -m {shlex.quote(str(gmodel))} {argv} --host 0.0.0.0 --port {PORT} \"$@\"\n")
    p.chmod(0o755)
    return p


def cmd_glimmer(args):
    """Glimmer 1.5 against the current Qwen engine, as the local worker: speed with and without DFlash-2, context, tool calls"""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    rj = work / "results.json"
    prev = json.loads(rj.read_text()) if rj.exists() else {}
    if not args.bin_dir and find_bin(work / "build", "llama-server"):
        say("\n[glimmer] checking the engine build has the current patches")
        build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(detect_system().get("nvidia") or []))
    exe = Path(args.bin_dir).resolve() / "llama-server" if args.bin_dir else find_bin(work / "build", "llama-server")
    if not exe or not exe.is_file():
        die("no engine build found: run ./install.sh first")
    bin_dir = exe.parent
    cfg = {"cuda": (bin_dir / "libggml-cuda.so").exists()}
    env = lib_env(cfg)
    sysinfo = detect_system()
    main_nv, _ = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg["cuda"] and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    ctx = args.ctx if "--ctx" in sys.argv else 262144
    gmodel, gdraft = get_glimmer(args, work)
    stop_ollama()
    devs, _ = list_devices(bin_dir, env)
    amd, nv_cuda, nv_vk = pick_devices(devs)
    devices = ",".join(d["id"] for d in (amd, nv_cuda or nv_vk) if d)
    if not devices:
        die("no graphics card visible to the engine")
    turns = 6 if args.quick else 8
    say(f"\n[glimmer] Glimmer 1.5 on {devices}, context {ctx // 1024}K, against your current Qwen engine")
    results = []

    def measure(name, desc, argv, model, e, extra):
        return worker_measure(name, desc, argv, model, e, extra, bin_dir, logs, turns, args.scale)

    # the Qwen engine as start-engine.sh runs it now (the speed, dflash or turns winner)
    cur = current_engine(work)
    qmodel = Path(args.model or prev.get("model") or "")
    if cur and qmodel.is_file():
        e = dict(env, **(cur.get("env") or {}))
        results.append(measure("qwen-now", f"Qwen4-35B-A3B as start-engine.sh runs it now ({cur['name']})", cur["argv"], qmodel, e, None))
    else:
        say("  (no tuned Qwen engine or model found to compare against; run ./install.sh turns first, or pass --model)")
    genv = dict(env, DUO_FAST_HANDOFF="1")  # the engine's hand-off patch helps any model split across the cards
    gextra = {"reasoning_effort": "medium"}

    base = ["--device", devices, "-c", str(ctx), "-np", "1", "--fit", "on"] + BASE + HERMES + ["-ub", "1024", "-b", "2048"]
    variants = [("glimmer", "Glimmer 1.5, the engine places it across both cards", base),
                ("glimmer-dflash2", "Glimmer 1.5 with DFlash-2 drafting", base + ["--spec-type", "draft-dflash", "-md", str(gdraft)])]
    on_vulkan = None  # set once the 1080 Ti's CUDA kernels turn out unable to run one of Glimmer's steps

    def vulkan_both():
        """both cards on Vulkan, for a model whose steps Pascal's CUDA kernels can't launch"""
        ev = dict(genv, CUDA_VISIBLE_DEVICES="-1")
        a2, _, n2 = pick_devices(list_devices(bin_dir, ev)[0])
        if a2 and not n2:
            # the NVIDIA Vulkan driver file may be hidden from Vulkan (for games): add it back for this process only
            icds = sorted({str(f) for d in ("/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d", "/usr/share/nvidia-hidden",
                                            str(Path.home() / ".local/share/vulkan/icd.d"))
                           if Path(d).is_dir() for f in Path(d).rglob("*.json") if "nvidia" in f.name.lower()})
            if icds:
                ev["VK_ADD_DRIVER_FILES"] = ":".join(icds)
                a2, _, n2 = pick_devices(list_devices(bin_dir, ev)[0])
        if not n2:
            say("     Vulkan doesn't list the 1080 Ti, so Glimmer can't run on both cards over Vulkan either")
        ids = ",".join(d["id"] for d in (a2, n2) if d)
        return (ids, ev, a2["id"]) if a2 and n2 else None

    for name, desc, argv in variants:
        if on_vulkan:
            argv, name, desc = set_opt(argv, "--device", on_vulkan[0]), name + "-vulkan", desc + ", both cards on Vulkan"
        r = measure(name, desc, argv, gmodel, on_vulkan[1] if on_vulkan else genv, gextra)
        if not on_vulkan and not r.get("ok") and "too many resources requested for launch" in r.get("error", ""):
            # Pascal (the 1080 Ti) has fewer registers per block than the cards these CUDA kernels are tuned for
            on_vulkan = vulkan_both()
            results.append(dict(r, model=str(gmodel)))
            if on_vulkan:
                say(f"     the 1080 Ti's CUDA kernels can't launch one of Glimmer's steps: trying both cards on Vulkan ({on_vulkan[0]})")
                argv, name, desc = set_opt(argv, "--device", on_vulkan[0]), name + "-vulkan", desc + ", both cards on Vulkan"
                r = measure(name, desc, argv, gmodel, on_vulkan[1], gextra)
        genv_now = on_vulkan[1] if on_vulkan else genv
        if not r.get("ok") and oom_device(r.get("error", "")):
            say("     out of memory on load: --fit may not count the draft model, trying again with more room left free")
            argv = set_opt(argv, "--fit-target", "2560")
            r = measure(name, desc + ", 2.5 GB kept free per card", argv, gmodel, genv_now, gextra)
        plain = next((x for x in results if x["name"].startswith("glimmer") and "dflash" not in x["name"] and x.get("ok")), None)
        amd_id = on_vulkan[2] if on_vulkan else (amd["id"] if amd else None)
        if r.get("ok") and plain and amd_id and r is not plain:
            # the driver doesn't refuse a Radeon over its memory, it spills to system RAM: --fit doesn't count the drafter,
            # so keep that much more free on the Radeon and test again
            extra = (r.get("mib_by_buffer") or {}).get(amd_id, 0) - (plain.get("mib_by_buffer") or {}).get(amd_id, 0)
            if extra > 128:
                say(f"     the drafter puts {round(extra)} MiB more on the Radeon than plain Glimmer, so testing again with that much kept free")
                argv = set_opt(argv, "--fit-target", f"{1024 + int(extra)}" + (",1024" if "," in devices else ""))
                r2 = measure(name + "-fit", desc + f", {round(extra)} MiB more kept free on the Radeon for the drafter",
                             argv, gmodel, genv_now, gextra)
                if r2.get("ok"):
                    results.append(dict(r, model=str(gmodel)))
                    r, name = r2, name + "-fit"
        r["model"] = str(gmodel)
        if not r.get("ok") and "draft" in name:
            say("     DFlash-2 didn't start with this build; the plain Glimmer numbers still stand")
        results.append(r)

    good = [r for r in results if r.get("ok") and r["name"].startswith("glimmer")]
    best = min(good, key=lambda r: r.get("turn_mix") or r["turn_s"]) if good else None
    ctx_table = []
    if best and not args.quick:
        ctx_table = largest_ctx(bin_dir, gmodel, best["argv"], on_vulkan[1] if on_vulkan and "-vulkan" in best["name"] else genv, logs, "glimmer", [262144, 524288, 1048576], 128)

    L = ["# Glimmer 1.5 against Qwen4 as the local worker", "", f"Date: {time.strftime('%Y-%m-%d %H:%M')}, {devices}, "
         f"context {ctx // 1024}K, {turns} Hermes replay turns.", "",
         f"Thinking is on, as the local worker runs it (up to {THINK_BUDGET} thinking tokens; Glimmer at reasoning effort medium). "
         f"Turn = time to the first token on turns after the first, plus the thinking on one worker task, plus a {REPLY_TOKENS}-token "
         "answer. So Glimmer's shorter thinking counts here. Over a whole task it may also need fewer turns, which "
         "docs/HERMES-TASK-TEST.md measures.", "",
         "| Setup | Turn | First token | Thinking | Thinking tokens | Thinking tok/s | Prose tok/s | JSON tok/s | Tool calls right | Starts in |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if r.get("ok"):
            d, t, th = r.get("decode") or {}, r.get("tools") or {}, r.get("think") or {}
            L.append(f"| {r['name']} | {r.get('turn_mix', r['turn_s'])} s | {r['replay']['ttft_warm']} s | {r.get('think_s', '?')} s | "
                     f"{th.get('n', '?')} | {th.get('tps', '?')} | {d.get('tps', '?')} | {(r.get('json') or {}).get('tps', '?')} | "
                     f"{t.get('score', '?')} of {t.get('of', '?')} | {r.get('load_s')} s |")
        else:
            L.append(f"| {r['name']} | failed: {' '.join(str(r.get('error', '')).split())[:140].replace('|', '/')} | | | | | | | | |")
    L += [""] + [f"- **{r['name']}**: {r['desc']}" + ("" if r.get("ok") else f" (failed: {str(r.get('error', ''))[-200:]})")
                 for r in results]
    if ctx_table:
        L += ["", "## Largest context for Glimmer", "", "| Context | Starts | Decode tok/s |", "|---|---|---|"]
        L += [f"| {c['ctx'] // 1024}K | {'yes' if c['ok'] else 'no'} | {c.get('tps') or '-'} |" for c in ctx_table]
        L += ["", "Gaming mode's 9B runs at 256K. Hermes keeps one context size while the mode switches, so above 256K "
              "only helps if gaming mode moves to the same size or gets its own profile."]
    if best:
        write_glimmer_start(best, bin_dir, gmodel, cfg)
        L += ["", f"start-glimmer.sh runs **{best['name']}** on port {PORT} at {ctx // 1024}K. start-engine.sh is unchanged, so you "
              "can switch between the two for docs/HERMES-TASK-TEST.md."]
    L += ["", "## Tool-call answers", ""]
    for r in results:
        for row in (r.get("tools") or {}).get("rows", []):
            L.append(f"- {r['name']}: {'right' if row['ok'] else 'WRONG'}: {row['prompt']} -> {row['got']}")
    L += ["", "## Details", ""]
    for r in results:
        L += [f"### {r['name']}", "", "```", " ".join(r.get("argv") or []), "```"]
        if r.get("replay"):
            L.append("- turns: " + "; ".join(f"{x['turn']}: {x['ttft_s']} s / again {x['reprocessed']}" for x in r["replay"]["rows"]))
        if r.get("mib_by_buffer"):
            L.append(f"- mib_by_buffer: {r['mib_by_buffer']}")
        if r.get("error"):
            L.append(f"- error: {r['error'][-600:]}")
        L.append("")
    report = ROOT / "glimmer-results.md"
    report.write_text("\n".join(L) + "\n")
    for scope, unit in STOPPED_UNITS:
        say(f"  Stopped for the test: {unit}. It starts again when this command ends.")
    say(f"\n  Report: {report}\nDone. Send glimmer-results.md back.")


GLIMMER_THINK_TOKENS = 600  # what Glimmer 1.5 thinks on a worker task at medium effort (578 to 615 on Dec 20)
RADEON_SAFE_MIB = 15360  # above this the Radeon's driver may move memory to system RAM without saying so


def cmd_glimmer_tune(args):
    """Glimmer 1.5 on both cards: layers one card after the other against tensor parallelism (both cards on every layer at
    once), the share of each layer on each card, drafting depth, prompt batch size, then the largest context"""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    if not args.bin_dir and find_bin(work / "build", "llama-server"):
        say("\n[glimmer-tune] checking the engine build has the current patches")
        build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(detect_system().get("nvidia") or []))
    exe = Path(args.bin_dir).resolve() / "llama-server" if args.bin_dir else find_bin(work / "build", "llama-server")
    if not exe or not exe.is_file():
        die("no engine build found: run ./install.sh first")
    bin_dir = exe.parent
    cfg = {"cuda": (bin_dir / "libggml-cuda.so").exists()}
    env = lib_env(cfg)
    main_nv, _ = nvidia_roles(detect_system().get("nvidia") or [])
    if cfg["cuda"] and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    ctx = args.ctx if "--ctx" in sys.argv else 262144
    gmodel, gdraft = get_glimmer(args, work)
    stop_ollama()
    amd, nv_cuda, nv_vk = pick_devices(list_devices(bin_dir, env)[0])
    nv = nv_cuda or nv_vk
    if not (amd and nv):
        die("Glimmer tuning needs both cards visible to the engine")
    devices = f"{amd['id']},{nv['id']}"  # the Radeon first: with -sm tensor the first card's backend adds up the partial results
    turns = 6 if args.quick else 8
    genv = dict(env, DUO_FAST_HANDOFF="1", **kernel_env(work))  # patches 0003 and 0007, and 0008's shapes if kernel-bench chose any
    gextra = {"reasoning_effort": "medium"}
    say(f"\n[glimmer-tune] Glimmer 1.5 on {devices}, context {ctx // 1024}K" +
        (f", q4_K block shapes from kernel-bench: {kernel_env(work)}" if kernel_env(work) else ""))

    common = ["--device", devices, "-c", str(ctx), "-np", "1"] + BASE + HERMES + ["-ub", "1024", "-b", "2048"]
    draft = ["--spec-type", "draft-dflash", "-md", str(gdraft)]
    layer = common + ["--fit", "on"]

    def tensor(share):
        # llama.cpp's --fit can't place a tensor split yet, so every layer goes on the cards by the given share
        return common + ["--fit", "off", "-ngl", "999", "-sm", "tensor", "-ts", f"{share},{100 - share}"]

    tdraft = draft + ["-ngld", "999", "-devd", amd["id"]]
    probes = []

    nv_uuid = main_nv["uuid"] if main_nv else None
    idle = card_mem(nv_uuid)  # before any load: the desktop's own use, so each setup's share is what it adds

    def mem_of(r, up):
        """MiB the engine put on each card. A tensor split shows llama.cpp one combined device, so read the drivers"""
        buf = r.get("mib_by_buffer") or {}
        r["radeon_mib"] = round(up["radeon"] - idle.get("radeon", 0)) if "radeon" in up else buf.get(amd["id"])
        r["nv_mib"] = round(up["nv"] - idle.get("nv", 0)) if "nv" in up else buf.get(nv["id"])
        # the Radeon's GTT also holds the engine's own pinned host buffers (Vulkan_Host), which are meant to be there
        gtt = up.get("radeon_gtt", 0) - idle.get("radeon_gtt", 0) - buf.get("Vulkan_Host", 0)
        if gtt > 512 or (up.get("radeon") or 0) > RADEON_SAFE_MIB:
            r["spill_risk"] = True
            say(f"     the Radeon is full ({round(up.get('radeon') or 0)} MiB, {round(gtt)} MiB more in system RAM): "
                "its driver may be moving memory to system RAM, which slows it down")

    def probe(name, desc, argv, e=None):
        r = quick_probe(name, desc, argv, e or genv, bin_dir, gmodel, logs, args.scale, amd["id"], extra=gextra, prefix="gtune",
                        while_up=lambda: card_mem(nv_uuid))
        if r.get("ok"):
            mem_of(r, r.get("mem_up") or {})
            say(f"     memory: Radeon {r['radeon_mib']} MiB, 1080 Ti {r['nv_mib']} MiB")
            # the same model thinks a different number of tokens from one load to the next, so compare setups on the
            # time for the same thinking: Glimmer at medium effort thinks about 600 tokens on a worker task
            pp, th = (r.get("prompt") or {}).get("tps") or 0, (r.get("think") or {}).get("tps") or 0
            pr, js = (r.get("decode") or {}).get("tps") or 0, (r.get("json") or {}).get("tps") or 0
            mix = 2 / (1 / pr + 1 / js) if pr and js else (pr or js)
            r["est_turn"] = round((2500 / pp if pp else 99) + (GLIMMER_THINK_TOKENS / th if th else 99) + (REPLY_TOKENS / mix if mix else 99), 2)
        probes.append(r)
        return r

    say("\n[glimmer-tune] 0. where one written token's time goes, card by card (for information, not compared)")
    # Glimmer reads all of its weights for every token. Each card's time against its weights over its memory speed shows
    # how far its kernels are from what the card allows, so it says which card a faster kernel would pay off on
    tl = quick_probe("timeline", "layers one card after the other, no drafter, timing every part of each writing step",
                     layer, dict(genv, DUO_SPLIT_TIMING="64"), bin_dir, gmodel, logs, args.scale, amd["id"], extra=gextra,
                     prefix="gtune")
    if tl.get("ok"):
        lf = logs / "gtune-timeline.log"
        txt = lf.read_text(errors="replace") if lf.exists() else ""
        tl["weights_mib"] = {d: float(m) for d, m in re.findall(r"load_tensors:\s+(\S+) model buffer size =\s+([\d.]+) MiB", txt)}

    def timing_lines():
        L = []
        if tl.get("ok") and tl.get("timing"):
            bw = {amd["id"]: 624.0, nv["id"]: 484.0}  # GB/s: the 7800 XT's and the 1080 Ti's memory speed
            L += ["", "## Where one written token's time goes", "", "Without the drafter, timing every part (which slows it a little). "
                  "Ideal = the card's weights read once at its full memory speed.", "", "| Part | ms per token | Weights MiB | Ideal ms | Share of ideal |",
                  "|---|---|---|---|---|"]
            for k, v in tl["timing"].items():
                if k.endswith("parts") or k in ("hand-off count", "total"):
                    continue
                w = tl["weights_mib"].get(k)
                ideal = round(w * 2**20 / (bw[k] * 1e9) * 1000, 2) if w and k in bw else None
                L.append(f"| {k} | {v} | {round(w) if w else '-'} | {ideal or '-'} | {f'{round(100 * ideal / v)}%' if ideal and v else '-'} |")
            L.append(f"| total | {tl['timing'].get('total')} | | | |")
        elif not tl.get("ok"):
            L += ["", f"Timing run failed: {' '.join(str(tl.get('error', '')).split())[-200:]}"]
        else:
            L += ["", "No timing lines in the log: the build may predate patch 0003, so run ./install.sh rebuild."]
        return L

    if args.timing_only:
        L = ["# Where one written Glimmer token's time goes", "", f"Date: {time.strftime('%Y-%m-%d %H:%M')}, {devices}, "
             f"context {ctx // 1024}K."] + timing_lines()
        if tl.get("ok"):
            L += ["", f"Writes {(tl.get('decode') or {}).get('tps')} tok/s with the timing on. Ideal is a floor no kernel beats: "
                  "a card far above its ideal is where a faster kernel pays off."]
        report = ROOT / "glimmer-timing-results.md"
        report.write_text("\n".join(L) + "\n")
        say(f"\n  Report: {report}\nDone. Send glimmer-timing-results.md back.")
        return

    base = probe("layer-dflash2", "layers one card after the other, placed by --fit, DFlash-2 (start-glimmer.sh now)", layer + draft)
    # Dec 20 run on the 7800 XT + 1080 Ti: tensor parallel wrote at 20 to 23 tok/s without a drafter (DFlash-2 aborted
    # with it), against 36 for the layer split with DFlash-2. About 100 hand-offs per token through system memory cost
    # more than the two cards reading at once saves, so it only runs with --tensor
    t = {"ok": False} if not args.tensor else probe("tensor-56-dflash2", "tensor parallel, 56% of every layer on the Radeon and 44% on the 1080 Ti, DFlash-2",
              tensor(56) + tdraft)
    tensor_ok, use_draft = t.get("ok"), True
    if not tensor_ok and args.tensor:
        # the drafter reads the big model's hidden states, which a tensor split spreads over both cards: try without it
        tensor_ok, use_draft = probe("tensor-56", "tensor parallel, 56% / 44%, no drafter", tensor(56)).get("ok"), False
    if tensor_ok:
        for share in (50, 62):
            probe(f"tensor-{share}" + ("-dflash2" if use_draft else ""),
                  f"tensor parallel, {share}% of every layer on the Radeon" + (", DFlash-2" if use_draft else ", no drafter"),
                  tensor(share) + (tdraft if use_draft else []))
    elif args.tensor:
        say("     tensor parallel didn't start on these two cards, so the rest tunes the layer split")

    def best_of(rs):
        ok = [r for r in rs if r.get("ok")]
        return min(ok, key=lambda r: r["est_turn"]) if ok else None

    best = best_of(probes)
    if not best:
        die("no Glimmer setup started; the logs are in " + str(logs))
    say(f"\n  best split so far: {best['name']} (estimated turn {best['est_turn']} s)")

    drafting = best_of([r for r in probes if "--spec-type" in r.get("argv", [])])
    if drafting:
        # the drafter is what makes a dense model fast here, so tune it on the best setup that has one
        say(f"\n[glimmer-tune] 2. how many tokens the drafter guesses at a time on {drafting['name']} (now 3)")
        for n in (2, 4, 5, 6, 8):
            probe(f"{drafting['name']}-n{n}", f"{drafting['desc'].replace(' (start-glimmer.sh now)', '')}, drafting {n} tokens at a time",
                  set_opt(drafting["argv"], "--spec-draft-n-max", str(n)))
        best = best_of(probes)

    say("\n[glimmer-tune] 3. prompt batch size (how much of a new prompt each step reads)")
    for ub in (512, 2048):
        a = set_opt(set_opt(best["argv"], "-ub", str(ub)), "-b", str(max(2048, ub)))
        probe(f"{best['name']}-ub{ub}", f"{best['desc'].replace(' (start-glimmer.sh now)', '')}, prompt batch {ub}", a)
    best = best_of(probes)

    say("\n[glimmer-tune] 4. full worker turns: start-glimmer.sh now against the best setup")
    full = []
    if base.get("ok"):
        full.append(worker_measure("layer-dflash2", base["desc"], base["argv"], gmodel, genv, gextra, bin_dir, logs, turns,
                                   args.scale, prefix="gtune"))
    if best is not base:
        full.append(worker_measure(best["name"], best["desc"], best["argv"], gmodel, genv, gextra, bin_dir, logs, turns,
                                   args.scale, prefix="gtune"))
    good = [r for r in full if r.get("ok")]
    win = min(good, key=lambda r: r.get("turn_mix") or r["turn_s"]) if good else None

    ctx_rows = []
    if win and not args.quick:
        say("\n[glimmer-tune] 5. the largest context the winner starts with")
        for c in (262144, 393216, 524288, 786432, 1048576):
            a = set_opt(win["argv"], "-c", str(c))
            row = {"ctx": c, "ok": False}
            for ub in ([None, 512] if "-ub" in a and a[a.index("-ub") + 1] != "512" else [None]):
                a2 = set_opt(a, "-ub", str(ub)) if ub else a
                say(f"\n  -- {win['name']} at {c // 1024}K" + (f", prompt batch {ub} (its working memory grows with the context)" if ub else ""))
                log = logs / f"gtune-ctx{c}{'-ub' + str(ub) if ub else ''}.log"
                try:
                    with Server(bin_dir, gmodel, a2, genv, log) as s:
                        up = card_mem(nv_uuid)
                        d = decode_speed(s.url, 128, 1)
                    row = {"ctx": c, "ok": True, "tps": d["tps"] if d else None, "ub": ub,
                           "mib_by_buffer": log_facts(log).get("mib_by_buffer") or {}}
                    mem_of(row, up)
                    say(f"     starts, writes {row['tps']} tok/s; Radeon {row['radeon_mib']} MiB, 1080 Ti {row['nv_mib']} MiB")
                    break
                except Exception as e:
                    row["error"] = " ".join(str(e).split())[-300:]
                    say(f"     does not start: {row['error'][-160:]}")
            ctx_rows.append(row)
            if not row["ok"]:
                break

    L = ["# Glimmer 1.5 tuning on both cards", "", f"Date: {time.strftime('%Y-%m-%d %H:%M')}, {devices}, context {ctx // 1024}K.", "",
         "Layer split runs each layer on one card, so the cards take turns and every token waits for both in a row. Tensor "
         "parallel splits every layer across both cards, so they read their share of the weights at the same time and add up "
         "the results about twice per layer. For a dense model, which reads all of its weights for every token, that can "
         "matter more than any kernel.", "",
         "## Quick checks", "", "One load each. Estimated turn = reading 2,500 new tokens, plus the thinking on one worker task "
         f"(reasoning effort medium), plus a {REPLY_TOKENS}-token answer.", "",
         "| Setup | Estimated turn | Reads tok/s | Thinking tok/s | Prose tok/s | JSON tok/s | Drafted tokens kept | Radeon MiB | 1080 Ti MiB |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in probes:
        if r.get("ok"):
            j = r.get("json") or {}
            kept = f"{round(100 * j['draft_accepted'] / j['draft_n'])}%" if j.get("draft_n") else "-"
            L.append(f"| {r['name']} | {r['est_turn']} s | {(r.get('prompt') or {}).get('tps')} | {(r.get('think') or {}).get('tps')} | "
                     f"{(r.get('decode') or {}).get('tps')} | {j.get('tps')} | {kept} | {r.get('radeon_mib')}"
                     f"{' (may spill)' if r.get('spill_risk') else ''} | {r.get('nv_mib')} |")
        else:
            L.append(f"| {r['name']} | failed: {' '.join(str(r.get('error', '')).split())[-120:].replace('|', '/')} | | | | | | | |")
    L += [""] + [f"- **{r['name']}**: {r['desc']}" for r in probes]
    L += timing_lines()
    L += ["", "## Full worker turns", "", "| Setup | Turn | First token | Thinking | Thinking tokens | Thinking tok/s | JSON tok/s | Tool calls right |",
          "|---|---|---|---|---|---|---|---|"]
    for r in full:
        if r.get("ok"):
            th, t = r.get("think") or {}, r.get("tools") or {}
            L.append(f"| {r['name']} | {r.get('turn_mix', r['turn_s'])} s | {r['replay']['ttft_warm']} s | {r.get('think_s', '?')} s | "
                     f"{th.get('n', '?')} | {th.get('tps', '?')} | {(r.get('json') or {}).get('tps', '?')} | {t.get('score', '?')} of {t.get('of', '?')} |")
        else:
            L.append(f"| {r['name']} | failed: {' '.join(str(r.get('error', '')).split())[-120:].replace('|', '/')} | | | | | | |")
    if ctx_rows:
        L += ["", f"## Largest context for {win['name']}", "", "| Context | Starts | Writes tok/s | Prompt batch | Radeon MiB | 1080 Ti MiB |",
              "|---|---|---|---|---|---|"]
        for c in ctx_rows:
            L.append(f"| {c['ctx'] // 1024}K | {'yes' if c['ok'] else 'no'} | {c.get('tps') or '-'} | {c.get('ub') or '-'} | "
                     f"{c.get('radeon_mib') or '-'}{' (may spill)' if c.get('spill_risk') else ''} | {c.get('nv_mib') or '-'} |")
        L += ["", "Gaming mode's 9B runs at 256K, and Hermes keeps one context size, so start-glimmer.sh stays at "
              f"{ctx // 1024}K. Pass --ctx to choose another."]
    if win:
        if win["name"] != "layer-dflash2":
            old = ROOT / "start-glimmer.sh"
            if old.exists():
                shutil.copy2(old, ROOT / "start-glimmer-before-tune.sh")
            write_glimmer_start(win, bin_dir, gmodel, cfg)
            L += ["", f"start-glimmer.sh now runs **{win['name']}**. The old one is start-glimmer-before-tune.sh."]
        else:
            L += ["", "start-glimmer.sh is unchanged: nothing beat it on full worker turns."]
    L += ["", "## Details", ""]
    for r in probes + full:
        L += [f"### {r['name']}", "", "```", " ".join(r.get("argv") or []), "```"]
        if r.get("mib_by_buffer"):
            L.append(f"- mib_by_buffer: {r['mib_by_buffer']}")
        if r.get("timing"):
            L.append(f"- per writing step: {r['timing']}")
        if r.get("error"):
            L.append(f"- error: {r['error'][-600:]}")
        L.append("")
    report = ROOT / "glimmer-tune-results.md"
    report.write_text("\n".join(L) + "\n")
    for scope, unit in STOPPED_UNITS:
        say(f"  Stopped for the test: {unit}. It starts again when this command ends.")
    say(f"\n  Report: {report}\nDone. Send glimmer-tune-results.md back.")


# ---------------------------------------------------------------- DFlash-2 drafter for Qwen (./install.sh dflash)

QWEN_DRAFT_REPOS = ["erythropygia/Qwen4-35B-A3B-DFlash2-llamacpp", "dzannotti/Qwen4-35B-A3B-DFlash2-GGUF"]


def get_qwen_draft(args, work):
    """a DFlash-2 draft model for Qwen4-35B-A3B: given, found on disk, or downloaded after asking"""
    if args.qwen_draft:
        p = Path(args.qwen_draft).expanduser()
        if not p.is_file():
            die(f"not found: {p}")
        return p
    for r in [work / "models", Path.home() / "models", Path.home() / ".cache" / "huggingface", Path.home() / "Downloads"]:
        if r.is_dir():
            hits = sorted((x for x in r.rglob("*.gguf") if re.search(r"Qwen4-35B-A3B.*d-?flash", x.name, re.I)),
                          key=lambda x: (not re.search(r"bf16|f16", x.name, re.I), x.name))
            if hits:
                say(f"  found the Qwen DFlash-2 draft: {hits[0]}")
                return hits[0]
    repo, f = hf_pick(QWEN_DRAFT_REPOS, r"d-?flash", prefer=(r"Q8_0", r"BF16", r"F16"))
    if not f:
        die("couldn't find a Qwen4-35B-A3B DFlash-2 draft on Hugging Face. Download one yourself and pass --qwen-draft PATH")
    say(f"\n  To test drafting I need:\n    {repo}/{f['path']} ({f.get('size', 0) / 2**30:.2f} GiB)\n"
        "  It's a community conversion of RadixArk's DFlash-2 drafter for Qwen4-35B-A3B.")
    if not ask(f"  Download it into {work / 'models'}?", default=True):
        die("no download, nothing to test")
    dest = work / "models" / repo.replace("/", "__") / f["path"]
    download(repo, f["path"], dest, f.get("size", 0))
    return dest


def quantize_draft(draft, bin_dir, env, work):
    """an 8-bit (Q8_0) copy of a BF16 or F16 drafter, made with llama-quantize, which is built here if it's missing"""
    if not re.search(r"bf16|f16", draft.name, re.I):
        return None
    out = draft.with_name(re.sub(r"bf16|f16", "Q8_0", draft.name, flags=re.I))
    if out.is_file() and out.stat().st_size > 1e6:
        say(f"  using the 8-bit drafter made earlier: {out.name}")
        return out
    q = bin_dir / "llama-quantize"
    if not q.is_file():
        bld = bin_dir.parent
        say("  building llama-quantize (a few minutes at most, the engine itself is already built)")
        benv = dict(env)
        nvcc = find_nvcc()
        if nvcc:
            benv["PATH"] = str(Path(nvcc[0]).parent) + os.pathsep + benv.get("PATH", "")
        rc, _ = run(["cmake", "--build", str(bld), "-j", str(max(1, (os.cpu_count() or 4) - 2)), "--target", "llama-quantize"],
                    env=benv, log=work / "logs" / "build-quantize.log")
        if rc != 0 or not q.is_file():
            say(f"  couldn't build llama-quantize (see {work / 'logs' / 'build-quantize.log'}), so only the BF16 drafter is tested")
            return None
    say(f"  making an 8-bit copy of the drafter: {out.name}")
    rc, _ = run([str(q), str(draft), str(out), "Q8_0"], env=env, log=work / "logs" / "quantize-draft.log")
    if rc != 0 or not out.is_file():
        say(f"  the 8-bit copy failed (see {work / 'logs' / 'quantize-draft.log'}), so only the BF16 drafter is tested")
        out.unlink(missing_ok=True)
        return None
    return out


def cmd_dflash(args):
    """Basalt's drafter idea on your cards: the Qwen engine as it runs now, against the same engine with a DFlash-2 drafter"""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    rj = work / "results.json"
    prev = json.loads(rj.read_text()) if rj.exists() else {}
    exe = Path(args.bin_dir).resolve() / "llama-server" if args.bin_dir else find_bin(work / "build", "llama-server")
    if not exe or not exe.is_file():
        die("no engine build found: run ./install.sh first")
    bin_dir = exe.parent
    cfg = {"cuda": (bin_dir / "libggml-cuda.so").exists()}
    env = lib_env(cfg)
    sysinfo = detect_system()
    main_nv, side_nv = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg["cuda"] and side_nv and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    tr = work / "turns-results.json"
    try:
        ok = [r for r in json.loads(tr.read_text()) if r.get("ok")] if tr.exists() else []
    except ValueError:
        ok = []
    if not ok:
        die("run ./install.sh turns first: this test starts from what start-engine.sh runs")
    now = min(ok, key=lambda r: r.get("turn_s") or 99)
    model = Path(args.model or prev.get("model") or "").expanduser()
    if not model.is_file():
        die("pass the model: ./install.sh dflash --model /path/to/the/first/file.gguf")
    draft = get_qwen_draft(args, work)
    stop_ollama()
    devs, _ = list_devices(bin_dir, env)
    amd, nv_cuda, nv_vk = pick_devices(devs)
    turns = 6 if args.quick else 8
    now_argv = now["argv"]
    ctx = int(now_argv[now_argv.index("-c") + 1]) if "-c" in now_argv else args.ctx
    say(f"\n[dflash] DFlash-2 drafting on your Qwen engine ({now['name']}, context {ctx // 1024}K)")

    def measure(name, desc, argv):
        r = turn_test(name, desc, argv, env, bin_dir, model, logs, turns, args.scale)
        if not r.get("ok"):
            return r
        try:
            with Server(bin_dir, model, argv, env, logs / f"dflash-{name}-checks.log") as s:
                r["json"] = structured_speed(s.url)
                r["tools"] = tool_call_check(s.url)
        except Exception as e:
            r["ok"] = False
            r["error"] = f"checks failed: {str(e)[-800:]}"
            say(f"     checks failed: {str(e)[-200:]}")
            return r
        p, j = (r.get("decode") or {}).get("tps") or 0, (r.get("json") or {}).get("tps") or 0
        mix = 2 / (1 / p + 1 / j) if p and j else (p or j)
        r["turn_mix"] = round(r["replay"]["ttft_warm"] + (REPLY_TOKENS / mix if mix else 99), 2)
        d = r["json"] or {}
        acc = f", {round(100 * d['draft_accepted'] / d['draft_n'])}% of drafted tokens kept" if d.get("draft_n") else ""
        say(f"     JSON replies {j or '?'} tok/s{acc}; tool calls right: {r['tools']['score']} of {r['tools']['of']}; "
            f"turn (half prose, half JSON) {r['turn_mix']} s")
        return r

    def refit(name, argv):
        """the drafter didn't fit next to the experts: place the experts again with it loaded"""
        if not (amd and nv_cuda and cfg["cuda"] and "-ot" in now_argv):
            return None, None
        say("     out of memory with the drafter loaded: placing the experts again with the drafter counted")
        ub = int(now_argv[now_argv.index("-ub") + 1]) if "-ub" in now_argv else 1024
        rest = drop_opt(drop_opt(drop_opt(drop_opt(drop_opt(drop_opt(drop_opt(drop_opt(
            argv, "--device"), "--fit"), "--fit-target"), "-ngl"), "-ts"), "-ot"), "-ub"), "-b")
        return fill_split(model, amd, nv_cuda, ctx, ub, rest, env, bin_dir, model, logs, name)

    def probe(name, desc, argv):
        """one load: how fast it reads a prompt and writes prose and JSON. Cheap, so every setup gets one"""
        say(f"\n  -- {name}: {desc}")
        r = {"name": name, "desc": desc, "argv": argv}
        log = logs / f"dflash-probe-{name}.log"
        for attempt in (1, 2):
            try:
                with Server(bin_dir, model, r["argv"], env, log) as s:
                    txt = log.read_text(errors="replace")
                    m = re.search(r"failed to initialize speculative decoding context: (.*)", txt)
                    if m and "--spec-type" in r["argv"]:
                        raise RuntimeError(f"drafting didn't start: {m.group(1).strip()}")
                    r["prompt"] = prompt_speed(s.url, max(200, int(1800 * args.scale)))
                    r["decode"] = decode_speed(s.url, 128, 1)
                    r["json"] = structured_speed(s.url, reps=1)
                txt = log.read_text(errors="replace")
                r["sparse_attention"] = ("on" if "Flash Attention over K/V rows enabled" in txt else
                                         "off" if "Flash Attention over K/V rows not supported" in txt else "?")
                r["mib_by_buffer"] = log_facts(log).get("mib_by_buffer", {})
                r["ok"] = True
                break
            except Exception as e:
                r["ok"], r["error"] = False, str(e)[-1500:]
                m = re.search(r"failed to initialize speculative decoding context: (.*)", log.read_text(errors="replace")) \
                    if log.exists() else None
                if m and "drafting didn't start" not in r["error"]:
                    r["error"] = f"drafting didn't start: {m.group(1).strip()}"
                if attempt == 1 and oom_device(r["error"]):
                    argv2, plan = refit(name, r["argv"])
                    if argv2:
                        r["argv"], r["plan"] = argv2, plan
                        r["desc"] = desc + (f"; experts moved to make room: {plan['gib']['cuda']} GiB on the 1080 Ti, "
                                            f"{plan['gib']['vulkan']} GiB on the Radeon, {plan['gib']['cpu']} GiB in RAM")
                        continue
                say(f"     FAILED: {r['error'][-300:]}")
                return r
        p, j = r["decode"]["tps"] if r.get("decode") else 0, r["json"]["tps"] if r.get("json") else 0
        pp = (r.get("prompt") or {}).get("tps") or 0
        mix = 2 / (1 / p + 1 / j) if p and j else (p or j)
        # a typical worker turn: read ~2,500 new tokens, then write 150
        r["est_turn"] = round((2500 / pp if pp else 99) + (REPLY_TOKENS / mix if mix else 99), 2)
        jd = r["json"] or {}
        acc = f", {round(100 * jd['draft_accepted'] / jd['draft_n'])}% of drafted tokens kept" if jd.get("draft_n") else ""
        vk = r["mib_by_buffer"].get(amd["id"]) if amd else None
        say(f"     Radeon memory {vk or '?'} MiB; reads {pp} tok/s; prose {p} tok/s; JSON {j} tok/s{acc}; sparse attention {r['sparse_attention']}; "
            f"estimated turn {r['est_turn']} s")
        return r

    # 1. a drafter in BF16 can land on slow paths (the Radeon has no BF16 matrix cores, and BF16 weights with F16
    #    inputs fall back to the CPU), so make an 8-bit copy, which is also half the size to read per step
    drafts = {"bf16": draft}
    q8 = quantize_draft(draft, bin_dir, env, work)
    if q8:
        drafts = {"q8": q8, "bf16": draft}
    sizes = gguf_tensor_bytes(model)
    has_mtp = sizes.get("@nextn_predict_layers", 0) > 0

    probes = [probe("now", "what start-engine.sh runs now", now_argv)]
    key = "q8" if "q8" in drafts else "bf16"
    spec = lambda dev, n, k=key: ["--spec-type", "draft-dflash", "-md", str(drafts[k]), "-ngld", "999", "-devd", dev,
                                  "--spec-draft-n-max", str(n)]
    plan = []
    if amd:
        plan += [(f"dflash-{key}-radeon-n3", f"DFlash-2 drafter ({key.upper()}) on the Radeon, up to 3 drafted tokens", spec(amd["id"], 3))]
    if has_mtp:
        plan += [("mtp-n2", "Qwen4's own MTP head, up to 2 drafted tokens", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]),
                 ("mtp-n3", "Qwen4's own MTP head, up to 3 drafted tokens", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"])]
    dflash_broken = False
    for name, desc, extra in plan:
        if dflash_broken and name.startswith("dflash"):
            continue
        r = probe(name, desc, now_argv + extra)
        probes.append(r)
        if not r.get("ok") and "drafting didn't start" in r.get("error", "") and name.startswith("dflash"):
            say("     the DFlash-2 drafter doesn't run with this build or this file, so the other drafter setups are skipped")
            dflash_broken = True

    # 1b. the driver doesn't refuse a Radeon that is over its memory: it moves the overflow to system RAM, and every step
    #     then reads it over PCIe. So give each drafter the room it takes, by moving expert layers from the Radeon to RAM
    pbase0 = next((r for r in probes if r["name"] == "now" and r.get("ok")), None)
    vk_now = (pbase0 or {}).get("mib_by_buffer", {}).get(amd["id"]) if amd else None
    layer_mib = radeon_expert_mib(model)
    for r in [r for r in probes if r.get("ok") and r["name"] != "now"]:
        vk = r.get("mib_by_buffer", {}).get(amd["id"]) if amd else None
        if not vk or not vk_now or vk <= vk_now + 128:
            continue
        n = max(1, -(-int(vk - vk_now) // int(layer_mib)))
        argv2, info = move_radeon_experts_to_ram(r["argv"], model, n)
        if not argv2:
            continue
        say(f"\n  {r['name']} puts {round(vk - vk_now)} MiB more on the Radeon than now, so {n} expert layer(s) move to RAM")
        probes.append(probe(r["name"] + "-fit", r["desc"] + f"; {n} expert layer(s) moved from the Radeon to RAM to make room "
                            f"({info['gib_ram']} GiB of experts in RAM)", argv2))

    # 2. the full Hermes turn test for what we run now and the best drafting setup
    results = [measure("now", "what start-engine.sh runs now", now_argv)]
    pbase = next((r for r in probes if r["name"] == "now" and r.get("ok")), None)
    drafting = [r for r in probes if r.get("ok") and r["name"] != "now"]
    if drafting:
        best = min(drafting, key=lambda r: r["est_turn"])
        if pbase and best["est_turn"] > 1.03 * pbase["est_turn"]:
            say(f"\n  no drafting setup is faster in the quick check (best: {best['name']}, {best['est_turn']} s against "
                f"{pbase['est_turn']} s), so the full turn test is skipped")
        else:
            r = measure(best["name"], best["desc"], best["argv"])
            if best.get("plan"):
                r["plan"] = best["plan"]
            results.append(r)

    good = [r for r in results if r.get("ok") and r.get("turn_mix")]
    base = next((r for r in good if r["name"] == "now"), None)
    win = min(good, key=lambda r: r["turn_mix"]) if good else None
    L = ["# Drafting for Qwen4: DFlash-2 (the drafter Basalt uses) and MTP", "",
         f"Date: {time.strftime('%Y-%m-%d %H:%M')}, context {ctx // 1024}K, {turns} Hermes replay turns. Draft: {draft.name}", "",
         f"Turn = time to the first token on turns after the first, plus a {REPLY_TOKENS}-token reply written at the average of the "
         "prose and JSON speeds, since a worker's replies mix thinking and tool calls.", "",
         "| Setup | Turn | First token | Prose tok/s | JSON tok/s | Drafted tokens kept (JSON) | Tool calls right |",
         "|---|---|---|---|---|---|---|"]
    for r in results:
        if r.get("ok") and r.get("turn_mix"):
            d, j, t = r.get("decode") or {}, r.get("json") or {}, r.get("tools") or {}
            acc = f"{round(100 * j['draft_accepted'] / j['draft_n'])}%" if j.get("draft_n") else "-"
            L.append(f"| {r['name']} | {r['turn_mix']} s | {r['replay']['ttft_warm']} s | {d.get('tps', '?')} | {j.get('tps', '?')} | "
                     f"{acc} | {t.get('score', '?')} of {t.get('of', '?')} |")
        else:
            L.append(f"| {r['name']} | failed | | | | | |")
    L += [""] + [f"- **{r['name']}**: {r['desc']}" + ("" if r.get("ok") else f" (failed: {str(r.get('error', ''))[-200:]})")
                 for r in results]
    L += ["", "## Quick check of every setup", "",
          "One load each: prompt reading speed, prose and JSON writing speed. Estimated turn = reading 2,500 new tokens plus "
          f"writing {REPLY_TOKENS}.", "",
          "| Setup | Estimated turn | Reads tok/s | Prose tok/s | JSON tok/s | Drafted tokens kept (JSON) | Radeon MiB |",
          "|---|---|---|---|---|---|---|"]
    for r in probes:
        if r.get("ok"):
            j = r.get("json") or {}
            acc = f"{round(100 * j['draft_accepted'] / j['draft_n'])}%" if j.get("draft_n") else "-"
            vkm = (r.get("mib_by_buffer") or {}).get(amd["id"], "?") if amd else "?"
            L.append(f"| {r['name']} | {r['est_turn']} s | {(r.get('prompt') or {}).get('tps', '?')} | "
                     f"{(r.get('decode') or {}).get('tps', '?')} | {j.get('tps', '?')} | {acc} | {vkm} |")
        else:
            L.append(f"| {r['name']} | failed: {' '.join(str(r.get('error', '')).split())[:160].replace('|', '/')} | | | | | |")
    L += [""] + [f"- **{r['name']}**: {r['desc']}" for r in probes]
    if win and base and win is not base and win["turn_mix"] <= 0.95 * base["turn_mix"] \
            and (win.get("tools") or {}).get("score", 0) >= (base.get("tools") or {}).get("score", 0):
        old = ROOT / "start-engine.sh"
        if old.exists():
            shutil.copy(old, ROOT / "start-engine-before-dflash.sh")
        write_start_scripts(work, bin_dir, model, [dict(win, name="turns-best")], cfg, "turns-best")
        L += ["", f"start-engine.sh now runs **{win['name']}**: turn {base['turn_mix']} s -> {win['turn_mix']} s. "
              "The old script is saved as start-engine-before-dflash.sh."]
        say(f"\n  start-engine.sh now runs {win['name']}: turn {base['turn_mix']} s -> {win['turn_mix']} s "
            "(old one saved as start-engine-before-dflash.sh)")
    else:
        L += ["", "start-engine.sh is unchanged: drafting wasn't at least 5% faster per turn with the same tool-call score."]
        say("\n  start-engine.sh is unchanged: drafting wasn't at least 5% faster per turn")
    L += ["", "## Details", ""]
    for r in results:
        L += [f"### {r['name']}", "", "```", " ".join(r.get("argv") or []), "```"]
        if r.get("replay"):
            L.append("- turns: " + "; ".join(f"{x['turn']}: {x['ttft_s']} s / again {x['reprocessed']}" for x in r["replay"]["rows"]))
        if r.get("mib_by_buffer"):
            L.append(f"- mib_by_buffer: {r['mib_by_buffer']}")
        if r.get("error"):
            L.append(f"- error: {r['error'][-600:]}")
        L.append("")
    report = ROOT / "dflash-results.md"
    report.write_text("\n".join(L) + "\n")
    (work / "dflash-results.json").write_text(json.dumps(results, indent=1))
    (work / "dflash-probes.json").write_text(json.dumps(probes, indent=1))
    for scope, unit in STOPPED_UNITS:
        say(f"  Stopped for the test: {unit}. It starts again when this command ends.")
    say(f"\n  Report: {report}\nDone. Send dflash-results.md back.")


# ---------------------------------------------------------------- where drafting spends its time (./install.sh profile)

PERF_LINE = re.compile(r"^(.+?): (\d+) x ([\d.]+) us = ([\d.]+) us")


def vk_profile(log_text):
    """sum the Vulkan perf logger's per-graph timings, split into prompt graphs (big batches) and decode graphs"""
    out = {"prompt": {}, "decode": {}}
    graphs = {"prompt": 0, "decode": 0}
    for block in log_text.split("Vulkan Timings:")[1:]:
        rows = []
        for line in block.splitlines()[1:]:
            if line.startswith("Total time:") or line.startswith("----"):
                break
            m = PERF_LINE.match(line.strip())
            if m:
                rows.append((m.group(1), int(m.group(2)), float(m.group(4))))
        if not rows:
            continue
        ns = [int(x) for name, _, _ in rows for x in re.findall(r"\bn=(\d+)", name)]
        kind = "prompt" if ns and max(ns) >= 64 else "decode"
        graphs[kind] += 1
        for name, cnt, total in rows:
            short = re.sub(r" (m|n|k|n_expert|batch|K)=\d+", "", name)
            short = re.sub(r"\s*\w*\([^)]*\),?", "", short).strip()
            d = out[kind].setdefault(short, [0, 0.0])
            d[0] += cnt
            d[1] += total
    return out, graphs


def cmd_profile(args):
    """time every GPU step on the Radeon while a prompt is read, for the engine as it runs now and with each drafter"""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    pj = work / "dflash-probes.json"
    if not pj.exists():
        die("run ./install.sh dflash first: this reuses its setups")
    probes = [r for r in json.loads(pj.read_text()) if r.get("ok")]
    want = ["now"] + [n for n in ("dflash-q8-radeon-n3", "dflash-bf16-radeon-n3", "mtp-n2") if any(r["name"] == n for r in probes)]
    setups = [dict(next(r for r in probes if r["name"] == n)) for n in want]
    for r in list(setups):  # the DFlash drafter again, with its features copied through the CPU instead of a Radeon buffer
        if r["name"].startswith("dflash"):
            setups.insert(setups.index(r) + 1, dict(r, name=r["name"] + "-hostcopy", env_extra={"LLAMA_DFLASH_DEV": "0"}))
    rj = work / "results.json"
    prev = json.loads(rj.read_text()) if rj.exists() else {}
    model = Path(args.model or prev.get("model") or "").expanduser()
    if not model.is_file():
        die("pass the model: ./install.sh profile --model /path/to/the/first/file.gguf")
    exe = Path(args.bin_dir).resolve() / "llama-server" if args.bin_dir else find_bin(work / "build", "llama-server")
    if not exe or not exe.is_file():
        die("no engine build found: run ./install.sh first")
    bin_dir = exe.parent
    cfg = {"cuda": (bin_dir / "libggml-cuda.so").exists()}
    env = lib_env(cfg)
    main_nv, side_nv = nvidia_roles(detect_system().get("nvidia") or [])
    if cfg["cuda"] and side_nv and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    env["GGML_VK_PERF_LOGGER"] = "1"
    stop_ollama()
    words = max(200, int(1800 * args.scale))
    say(f"\n[profile] timing each GPU step on the Radeon while a ~{words * 1.1:.0f}-token prompt is read")
    res = []
    for r in setups:
        say(f"\n  -- {r['name']}")
        log = logs / f"profile-{r['name']}.log"
        row = {"name": r["name"]}
        try:
            with Server(bin_dir, model, r["argv"], dict(env, **r.get("env_extra", {})), log) as s:
                post(s.url + "/completion", {"prompt": STORY, "n_predict": 16, "temperature": 0, "cache_prompt": False})  # warm-up
                start = log.stat().st_size
                t0 = time.time()
                q = post(s.url + "/completion", {"prompt": filler(words, 11) + "\n\nSummarize the above in one line:",
                                                 "n_predict": 16, "temperature": 0, "cache_prompt": False})
                row["wall_s"] = round(time.time() - t0, 2)
                t = q.get("timings", {})
                row["prompt_ms"], row["prompt_n"] = round(t.get("prompt_ms", 0)), t.get("prompt_n")
                row["decode_ms_per_tok"] = round(t.get("predicted_ms", 0) / max(1, t.get("predicted_n") or 1), 1)
                time.sleep(1)
            with open(log, errors="replace") as f:
                f.seek(start)
                prof, graphs = vk_profile(f.read())
            row["graphs"] = graphs
            row["vk_prompt_ms"] = round(sum(v[1] for v in prof["prompt"].values()) / 1000)
            row["vk_decode_ms"] = round(sum(v[1] for v in prof["decode"].values()) / 1000)
            row["top_prompt"] = sorted(((k, v[0], round(v[1] / 1000, 1)) for k, v in prof["prompt"].items()), key=lambda x: -x[2])[:15]
            row["top_decode"] = sorted(((k, v[0], round(v[1] / 1000, 1)) for k, v in prof["decode"].items()), key=lambda x: -x[2])[:10]
            row["ok"] = True
            say(f"     prompt {row['prompt_ms']} ms for {row['prompt_n']} tokens, of which Radeon GPU time {row['vk_prompt_ms']} ms; "
                f"first replies {row['decode_ms_per_tok']} ms per token")
        except Exception as e:
            row["ok"], row["error"] = False, str(e)[-600:]
            say(f"     FAILED: {str(e)[-300:]}")
        res.append(row)

    L = ["# Where the prompt time goes, with and without drafting", "",
         f"Date: {time.strftime('%Y-%m-%d %H:%M')}. One ~{words * 1.1:.0f}-token prompt per setup, after a warm-up. "
         "Radeon time is the sum of the GPU steps the Vulkan backend timed; the rest is the 1080 Ti, the CPU and the "
         "copies and waits between them.", "",
         "| Setup | Prompt | Radeon GPU time | Rest | First 16 replies | Prompt graphs |", "|---|---|---|---|---|---|"]
    for r in res:
        if r.get("ok"):
            L.append(f"| {r['name']} | {r['prompt_ms']} ms | {r['vk_prompt_ms']} ms | {r['prompt_ms'] - r['vk_prompt_ms']} ms | "
                     f"{r['decode_ms_per_tok']} ms/token | {r['graphs']['prompt']} |")
        else:
            L.append(f"| {r['name']} | failed | | | | |")
    for r in res:
        if not r.get("ok"):
            continue
        L += ["", f"## {r['name']}: slowest Radeon steps while reading the prompt", "", "| Step | Times run | Total ms |", "|---|---|---|"]
        L += [f"| {k} | {c} | {t} |" for k, c, t in r["top_prompt"]]
        L += ["", f"Decode steps ({r['graphs']['decode']} graphs):", "", "| Step | Times run | Total ms |", "|---|---|---|"]
        L += [f"| {k} | {c} | {t} |" for k, c, t in r["top_decode"]]
    # MTP's turns grew slower as the chat grew, while one prompt costs it little: replay a Hermes chat and log each request
    mtp = next((r for r in probes if r["name"] == "mtp-n2"), None)
    if mtp and not args.quick:
        say("\n  -- mtp-n2 in a Hermes chat: what each turn reads and what the drafter logs")
        log = logs / "profile-mtp-replay.log"
        try:
            with Server(bin_dir, model, mtp["argv"], {k: v for k, v in env.items() if k != "GGML_VK_PERF_LOGGER"}, log) as s:
                rp = replay(s.url, turns=8, sys_words=max(8, int(11000 * args.scale)), turn_words=max(8, int(2200 * args.scale)),
                            n_predict=64, label="mtp", quiet=True)
            txt = log.read_text(errors="replace")
            evals = re.findall(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens", txt)
            notes = [l.split(" I ", 1)[-1].strip()[:200] for l in txt.splitlines()
                     if re.search(r"pos_max|degrade|restor|checkpoint|prompt_load|cache state|re-?process|erased|invalidat", l, re.I)]
            L += ["", "## mtp-n2 in a Hermes chat", "", "Each request in order: the tokens the engine read and how long that took.", "",
                  "| Request | Tokens read | ms | ms per token |", "|---|---|---|---|"]
            L += [f"| {i + 1} | {n} | {round(float(ms))} | {float(ms) / max(1, int(n)):.2f} |" for i, (ms, n) in enumerate(evals)]
            L += ["", "Turns, time to the first token: " + "; ".join(f"{x['turn']}: {x['ttft_s']} s" for x in rp["rows"])]
            L += ["", "Cache and drafter lines in the log (first 60):", "", "```"] + notes[:60] + ["```"]
            say(f"     {len(evals)} requests logged")
        except Exception as e:
            L += ["", f"mtp-n2 chat replay failed: {str(e)[-300:]}"]
            say(f"     FAILED: {str(e)[-300:]}")
    elif not mtp:
        say("  (no working mtp-n2 setup in dflash-probes.json, so the chat replay is skipped)")
    report = ROOT / "profile-results.md"
    report.write_text("\n".join(L) + "\n")
    for scope, unit in STOPPED_UNITS:
        say(f"  Stopped for the test: {unit}. It starts again when this command ends.")
    say(f"\n  Report: {report}\nDone. Send profile-results.md back.")


# ---------------------------------------------------------------- more speed from the current engine (./install.sh speed)

# Vulkan and CUDA switches worth trying on these cards; each is one variable for llama-server
TUNING_ENV = {
    # the engine's own hand-off patch (patches/0003): one wait per crossing between the cards instead of about three
    "DUO_FAST_HANDOFF": "hands each layer's result between the Radeon and the 1080 Ti through pinned memory, with one wait per crossing instead of about three",
    # the engine's own patch 0005: the Radeon's final word-picking layer (q6_K, 248K rows) on the 8-bit integer dot kernels
    "DUO_VK_MMVQ_Q6": "runs the Radeon's final word-picking layer on its 8-bit integer dot kernels instead of the 16-bit-load ones",
    "GGML_VK_KEEPALIVE": "keeps the Radeon busy with a tiny job every second, so its clocks don't drop between hand-offs",
    "GGML_VK_ASYNC_USE_TRANSFER_QUEUE": "copies between the cards on the Radeon's transfer queue, beside the compute work",
}
# tried on Dec 19 and slower in two runs, so no longer probed: GGML_VK_FORCE_STREAM_K, GGML_VK_FORCE_MMVQ,
# GGML_VK_DISABLE_INTEGER_DOT_PRODUCT, GGML_VK_ENABLE_MEMORY_PRIORITY, 4 or 5 drafted tokens, batch sizes 512 and 2048
TIMING_ENV = ("DUO_SPLIT_TIMING",)
TUNING_VALUES = {"GGML_VK_KEEPALIVE": "1"}


def current_engine(work):
    """the setup start-engine.sh runs now: the dflash winner if dflash switched it, else the turns winner"""
    se = ROOT / "start-engine.sh"
    se_txt = se.read_text() if se.exists() else ""
    dj, tr = work / "dflash-results.json", work / "turns-results.json"
    sj = work / "speed-results.json"
    if sj.exists() and (ROOT / "start-engine-before-speed.sh").exists() and se.exists() and sj.stat().st_mtime >= se.stat().st_mtime - 600:
        try:  # ./install.sh speed rewrote start-engine.sh with its winner
            res = [r for r in json.loads(sj.read_text()).get("results", []) if r.get("ok") and r.get("turn_mix")]
            if res:
                w = min(res, key=lambda r: r["turn_mix"])
                if w["name"] != "now":
                    w = dict(w)
                    w.setdefault("env", {}).update(w.get("env_extra") or {})
                    return w
        except (ValueError, KeyError, AttributeError):
            pass
    if "--spec-type" in se_txt and dj.exists():
        d = [r for r in json.loads(dj.read_text()) if r.get("ok") and r.get("turn_mix") and "--spec-type" in r.get("argv", [])]
        if d:
            return min(d, key=lambda r: r["turn_mix"])
    if tr.exists():
        ok = [r for r in json.loads(tr.read_text()) if r.get("ok")]
        if ok:
            return min(ok, key=lambda r: r.get("turn_s") or 99)
    return None


def split_timing(txt):
    """the engine's DUO_SPLIT_TIMING lines: per writing step, each card's own work, the hand-offs and the rest, in ms.
    The first line covers the warm-up, so it is left out when there are more."""
    rows = []
    for line in re.findall(r"duo split timing: \d+ small graphs, per graph:(.*)", txt):
        row = {}
        for name, ms, parts in re.findall(r" (\S+?) ([\d.]+) ms \(([\d.]+) parts\),", line):
            row[name] = float(ms)
            row[name + " parts"] = float(parts)
        m = re.search(r"hand-offs ([\d.]+) ms \(([\d.]+)\), other ([-\d.]+) ms, total ([\d.]+) ms", line)
        if m:
            row.update({"hand-offs": float(m.group(1)), "hand-off count": float(m.group(2)), "other": float(m.group(3)),
                        "total": float(m.group(4))})
            rows.append(row)
    if len(rows) > 1:
        rows = rows[1:]
    if not rows:
        return {}
    keys = {k for r in rows for k in r}
    return {k: round(sum(r.get(k, 0) for r in rows) / len(rows), 2) for k in sorted(keys)}


def moe_cache_stats(txt):
    """llama.cpp's MoE expert cache: its size and the hit rate it prints on exit (small ubatches are the writing steps)"""
    sizes = [float(x) for x in re.findall(r"MoE cache size =\s*([\d.]+) MiB", txt)]
    hits = re.findall(r"llama_moe_cache: ([^:]+): hits = (\d+), misses = (\d+) \((\d+) on the CPU\), hit rate = ([\d.]+)%, uploaded = ([\d.]+) MiB", txt)
    if not sizes and not hits:
        return {}
    out = {"mib": round(sum(sizes))}
    small = [h for h in hits if "<=" in h[0]] or hits
    if small:
        h, m, cpu = sum(int(x[1]) for x in small), sum(int(x[2]) for x in small), sum(int(x[3]) for x in small)
        out.update(hit=round(100 * h / (h + m), 1) if h + m else 0.0, misses_on_cpu=cpu,
                   uploaded_mib=round(sum(float(x[5]) for x in small)))
    if "MoE cache is disabled" in txt or "not cached" in txt:
        out["note"] = "disabled: " + (re.search(r"(no layer has all of its experts.*|MoE cache budget is too small.*)", txt) or [""])[0]
    return out


def quick_probe(name, desc, argv, env, bin_dir, model, logs, scale, vk_id, extra=None, prefix="speed", while_up=None, light=False):
    """one load: prompt reading speed, prose and JSON writing speed, drafted tokens kept, Radeon memory.
    light: only a short prompt and 256 written tokens, for timing the cards' kernels"""
    say(f"\n  -- {name}: {desc}")
    r = {"name": name, "desc": desc, "argv": argv}
    log = logs / f"{prefix}-{name}.log"
    try:
        with Server(bin_dir, model, argv, env, log) as s:
            if while_up:
                r["mem_up"] = while_up()
            m = re.search(r"failed to initialize speculative decoding context: (.*)", log.read_text(errors="replace"))
            if m and "--spec-type" in argv:
                raise RuntimeError(f"drafting didn't start: {m.group(1).strip()}")
            r["prompt"] = prompt_speed(s.url, max(200, int((400 if light else 1800) * scale)))
            r["decode"] = decode_speed(s.url, 256 if light else 128, 1)
            r["json"] = None if light else structured_speed(s.url, reps=1)
            r["think"] = None if light else think_speed(s.url, extra=extra)
        r["mib_by_buffer"] = log_facts(log).get("mib_by_buffer", {})
        txt = log.read_text(errors="replace")
        r["sparse_attention"] = ("on" if "Flash Attention over K/V rows enabled" in txt else
                                 "off" if "Flash Attention over K/V rows not supported" in txt else "?")
        r["fused_off"] = sorted(set(re.findall(r"W resolve_fused_ops: (.+?) not supported", txt)))
        r["moe_cache"] = moe_cache_stats(txt)
        r["timing"] = split_timing(txt)
        r["fast_handoff_used"] = "duo fast hand-off:" in txt or "duo fast copy:" in txt
        r["ok"] = True
    except Exception as e:
        r["ok"], r["error"] = False, str(e)[-1500:]
        say(f"     FAILED: {str(e)[-300:]}")
        return r
    p, j = r["decode"]["tps"] if r.get("decode") else 0, r["json"]["tps"] if r.get("json") else 0
    pp = (r.get("prompt") or {}).get("tps") or 0
    mix = 2 / (1 / p + 1 / j) if p and j else (p or j)
    th = r.get("think") or {}
    think_s = (th["n"] / th["tps"]) if th.get("n") and th.get("tps") else 0
    r["est_turn"] = round((2500 / pp if pp else 99) + think_s + (REPLY_TOKENS / mix if mix else 99), 2)
    jd = r["json"] or {}
    acc = f", {round(100 * jd['draft_accepted'] / jd['draft_n'])}% kept" if jd.get("draft_n") else ""
    off = f"; turned off: {', '.join(r['fused_off'])}" if r["fused_off"] else ""
    mc = r.get("moe_cache") or {}
    if mc.get("hit") is not None:
        off += f"; expert cache {mc.get('mib', '?')} MiB, {mc['hit']}% hits while writing"
    tk = f"; thinking {th.get('tps')} tok/s over {th.get('n')} tokens" if th.get("tps") else ""
    if r.get("timing"):
        tm = r["timing"]
        tk += "; per writing step: " + ", ".join(f"{k} {v} ms" for k, v in tm.items()
                                                  if not k.endswith("parts") and k != "hand-off count")
    js = "not run (timing only)" if light else j
    say(f"     Radeon {r['mib_by_buffer'].get(vk_id, '?')} MiB; reads {pp} tok/s; prose {p}; JSON {js}{acc}{tk}; sparse attention "
        f"{r['sparse_attention']}{off}; estimated turn {r['est_turn']} s")
    return r


def cmd_speed(args):
    """try the switches and sizes that are left on the current engine, one quick check each, then combine the winners"""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    cur = current_engine(work)
    if not cur:
        die("run ./install.sh turns (and ./install.sh dflash) first: this starts from what start-engine.sh runs")
    rj = work / "results.json"
    prev = json.loads(rj.read_text()) if rj.exists() else {}
    model = Path(args.model or prev.get("model") or "").expanduser()
    if not model.is_file():
        die("pass the model: ./install.sh speed --model /path/to/the/first/file.gguf")
    if not args.bin_dir and find_bin(work / "build", "llama-server"):
        # the engine's patches may be newer than the build (after a git pull): bring it up to date first, which only
        # rebuilds what the patches touch, and does nothing when it is already current
        say("\n[speed] checking the engine build has the current patches")
        build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(detect_system().get("nvidia") or []))
    exe = Path(args.bin_dir).resolve() / "llama-server" if args.bin_dir else find_bin(work / "build", "llama-server")
    if not exe or not exe.is_file():
        die("no engine build found: run ./install.sh first")
    bin_dir = exe.parent
    cfg = {"cuda": (bin_dir / "libggml-cuda.so").exists()}
    env = lib_env(cfg)
    main_nv, side_nv = nvidia_roles(detect_system().get("nvidia") or [])
    if cfg["cuda"] and side_nv and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    for k, v in (cur.get("env") or {}).items():
        env[k] = v
    stop_ollama()
    devs, _ = list_devices(bin_dir, env)
    amd, nv_cuda, _ = pick_devices(devs)
    vk_id = amd["id"] if amd else "Vulkan0"
    base = cur["argv"]
    turns = 6 if args.quick else 8
    cores = os.cpu_count() or 8
    physical = max(1, cores // 2) if cores >= 8 else cores
    say(f"\n[speed] starting from {cur['name']}")

    P = lambda name, desc, argv, extra_env=None: dict(quick_probe(name, desc, argv, dict(env, **(extra_env or {})), bin_dir, model,
                                                                  logs, args.scale, vk_id), env_extra=extra_env or {})
    probes = [P("now", "what start-engine.sh runs now", base)]
    b0 = probes[0]
    if not b0.get("ok"):
        die("the current engine didn't start, see the log above")
    vk_now = b0["mib_by_buffer"].get(vk_id, 0)

    # 0. where a writing step's time goes: each card's own work, the hand-offs between them, the rest (for the report, not a candidate)
    timelines = [P("timeline", "now, timing each card's work and each hand-off (adds a wait after each part, so it runs a little slower)",
                   base, {"DUO_SPLIT_TIMING": "32"}),
                 P("timeline-fast-handoff", "the same with the fast hand-off", base, {"DUO_SPLIT_TIMING": "32", "DUO_FAST_HANDOFF": "1"})]
    for t in timelines:
        t["info_only"] = True
    if timelines[1].get("ok") and not timelines[1].get("fast_handoff_used"):
        say("     this build doesn't have the fast hand-off patch yet: run ./install.sh rebuild")

    def fit(r):
        """a setup that takes more Radeon memory than now: move expert layers to RAM until it fits, and check it again"""
        vk = r.get("mib_by_buffer", {}).get(vk_id, 0)
        if not r.get("ok") or vk <= vk_now + 128:
            return r
        n = max(1, -(-int(vk - vk_now) // int(radeon_expert_mib(model))))
        argv2, info = move_radeon_experts_to_ram(r["argv"], model, n)
        if not argv2:
            return r
        return P(r["name"] + "-fit", r["desc"] + f"; {n} more expert layer(s) in RAM to make room", argv2, r.get("env_extra"))

    # 1. switches, one at a time
    for k, why in TUNING_ENV.items():
        probes.append(P(k.replace("GGML_", "").lower(), why, base, {k: TUNING_VALUES.get(k, "1")}))
    # 2. drafted tokens a step
    if "--spec-draft-n-max" in base:
        cur_n = int(base[base.index("--spec-draft-n-max") + 1])
        for n in sorted({2} - {cur_n}):
            probes.append(P(f"draft-n{n}", f"up to {n} drafted tokens a step (now {cur_n})", set_opt(base, "--spec-draft-n-max", str(n))))
    # 2b. the drafter scores only the most common tokens of the shared lm head (patch 0004); the target still checks
    # every guess against its full vocabulary, so only guesses of rarer tokens are lost
    if "draft-dflash" in base:
        for nv in (65536, 32768):
            probes.append(P(f"draft-vocab-{nv // 1024}k", f"the drafter scores only the {nv:,} most common of the 248,320 tokens, "
                            "which skips most of the work in its final layer", base, {"DUO_DRAFT_VOCAB": str(nv)}))
    # 3. batch size: smaller frees Radeon memory, bigger reads prompts in fewer steps
    ub = int(base[base.index("-ub") + 1]) if "-ub" in base else 1024
    for u in ():  # 512 and 2048 were slower in two runs on Dec 19
        if u != ub:
            probes.append(fit(P(f"ub{u}", f"prompts read in chunks of {u} (now {ub})", set_opt(set_opt(base, "-ub", str(u)), "-b", str(max(2048, u))))))
    # 4. CPU threads for the expert layers in RAM
    probes.append(P(f"threads{physical}", f"{physical} CPU threads, one per core, for the expert layers in RAM", set_opt(set_opt(base, "-t", str(physical)), "-tb", str(physical))))

    # 4b. fewer hand-offs between the cards (needs the duo layer-devices patch): whole linear-attention layers on the 1080 Ti
    if nv_cuda and "-ot" in base:
        for back in range(0, len(full_attention_layers(model)) + 1):
            argv2, info = layers_on_cuda_plan(base, model, nv_cuda["id"], back)
            if not argv2:
                break
            r = P("layers-on-1080ti" + (f"-{back}back" if back else ""),
                  f"linear-attention layers {info['linear'][0]}-{info['linear'][-1]} wholly on the 1080 Ti, state included; "
                  f"{len(info['experts_back'])} full-attention layers' experts back on the Radeon; about {info['hops']} "
                  "hand-offs per token instead of 38", argv2, info["env"])
            if r.get("ok") or oom_device(r.get("error", "")) != "cuda" or len(info["experts_back"]) < back:
                if r.get("ok"):
                    r = fit(r)
                else:
                    lt = (logs / f"speed-{r['name']}.log").read_text(errors="replace") if (logs / f"speed-{r['name']}.log").exists() else ""
                    # a patched build logs each layer it moves before it loads; an unpatched one ignores the setting
                    if "(DUO_LAYER_DEVICES)" not in lt and "no device named" not in lt and "load_tensors" in lt:
                        say("     this build doesn't have the layer-devices patch yet: run ./install.sh rebuild")
                probes.append(r)
                break
            say("     the 1080 Ti ran out of memory: giving one more full-attention layer's experts back to the Radeon")

    # 4c. Basalt's idea: keep the most used experts on the card. More expert layers go to RAM, and the Radeon memory they
    # free becomes llama.cpp's MoE expert cache, which holds the experts each layer uses most, across all the layers in RAM
    if "-ot" in base and "--moe-cache-mib" not in base:
        lay = radeon_expert_mib(model)
        cache_best = None
        for k, share in ((2, 0.0), (4, 0.0), (6, 0.0)):
            argv2, info = move_radeon_experts_to_ram(base, model, k)
            if not argv2:
                break
            mib = max(256, int(k * lay) - 96)
            r = P(f"expert-cache-{k}", f"{k} more expert layers in RAM ({len(info['moved'])} moved, {info['gib_ram']} GiB in RAM in all), "
                  f"and the {mib} MiB they free on the Radeon kept as a cache of the most used experts", set_opt(argv2, "--moe-cache-mib", str(mib)))
            r = fit(r)
            probes.append(r)
            if r.get("ok") and (not cache_best or r["est_turn"] < cache_best["est_turn"]):
                cache_best = r
        if cache_best:
            for share in (0.25, 0.5):
                probes.append(P(cache_best["name"] + f"-cpu{int(share * 100)}",
                                cache_best["desc"] + f"; the CPU works out {int(share * 100)}% of the misses itself instead of sending them to the card",
                                set_opt(cache_best["argv"], "--moe-cache-cpu-share", str(share))))

    # 5. combine everything that beat now by at least 2%
    good = [r for r in probes[1:] if r.get("ok") and not r.get("info_only") and r["est_turn"] <= 0.98 * b0["est_turn"]]
    combo = None
    if len(good) >= 2:
        argv, extra = list(base), {}
        names, taken = [], set()
        for r in sorted(good, key=lambda r: r["est_turn"]):  # best first; a later setup never overrides a flag already taken
            flags = [f for f in ("--spec-draft-n-max", "-ub", "-b", "-t", "-tb", "-ot", "--moe-cache-mib", "--moe-cache-cpu-share")
                     if f in r["argv"] and (f not in base or r["argv"][r["argv"].index(f) + 1] != base[base.index(f) + 1])]
            keys = set(r.get("env_extra") or {}) | set(flags)
            if "--moe-cache-mib" in flags:  # the cache size belongs to its own expert placement
                keys.add("-ot")
            if keys & taken:
                continue
            taken |= keys
            extra.update(r.get("env_extra") or {})
            for flag in flags:
                argv = set_opt(argv, flag, r["argv"][r["argv"].index(flag) + 1])
            names.append(r["name"])
        if len(names) >= 2:  # one setup alone has had its check already
            combo = fit(P("combined", "together: " + ", ".join(names), argv, extra))
            probes.append(combo)

    # 6. full Hermes turn test: now against the best
    cands = [r for r in probes[1:] if r.get("ok") and not r.get("info_only")]
    best = min(cands, key=lambda r: r["est_turn"]) if cands else None
    results = []

    def measure(r):
        e = dict(env, **(r.get("env_extra") or {}))
        t = turn_test(r["name"], r["desc"], r["argv"], e, bin_dir, model, logs, turns, args.scale)
        if not t.get("ok"):
            return t
        with Server(bin_dir, model, r["argv"], e, logs / f"speed-{r['name']}-checks.log") as s:
            t["json"] = structured_speed(s.url)
            t["think"] = think_speed(s.url)
            t["tools"] = tool_call_check(s.url, WORKER_THINKING)
        p, j = (t.get("decode") or {}).get("tps") or 0, (t.get("json") or {}).get("tps") or 0
        mix = 2 / (1 / p + 1 / j) if p and j else (p or j)
        th = t.get("think") or {}
        think_s = (th["n"] / th["tps"]) if th.get("n") and th.get("tps") else 0
        t["think_s"] = round(think_s, 2)
        t["turn_mix"] = round(t["replay"]["ttft_warm"] + think_s + (REPLY_TOKENS / mix if mix else 99), 2)
        say(f"     JSON {j} tok/s; thinking {th.get('tps')} tok/s ({th.get('n')} tokens, {t['think_s']} s); "
            f"tool calls right with thinking on: {t['tools']['score']} of {t['tools']['of']}; turn {t['turn_mix']} s")
        return t

    results.append(measure(b0))
    if best and best["est_turn"] <= 0.97 * b0["est_turn"]:
        results.append(measure(best))
    else:
        say("\n  nothing was at least 3% faster in the quick check, so the full turn test runs only for now")
    ok = [r for r in results if r.get("ok") and r.get("turn_mix")]
    base_r = next((r for r in ok if r["name"] == "now"), None)
    win = min(ok, key=lambda r: r["turn_mix"]) if ok else None

    L = ["# More speed from the current engine", "", f"Date: {time.strftime('%Y-%m-%d %H:%M')}. Starting from {cur['name']}.", "",
         f"Thinking is on, as the local worker runs it (up to {THINK_BUDGET} thinking tokens). A turn is the time to the first "
         f"token, plus the thinking, plus a {REPLY_TOKENS}-token answer.", "",
         "## Full Hermes turn test", "", "| Setup | Turn | First token | Thinking | Thinking tok/s | Prose tok/s | JSON tok/s | Tool calls right |",
         "|---|---|---|---|---|---|---|---|"]
    for r in results:
        if r.get("ok") and r.get("turn_mix"):
            L.append(f"| {r['name']} | {r['turn_mix']} s | {r['replay']['ttft_warm']} s | {r.get('think_s', '?')} s | "
                     f"{(r.get('think') or {}).get('tps', '?')} | {(r.get('decode') or {}).get('tps', '?')} | "
                     f"{(r.get('json') or {}).get('tps', '?')} | {r['tools']['score']} of {r['tools']['of']} |")
        else:
            L.append(f"| {r['name']} | failed: {' '.join(str(r.get('error', '')).split())[:140].replace('|', '/')} | | | | | | |")
    L += ["", "## Where a writing step's time goes", "",
          "Each card's own work, the hand-offs between them and the rest, per writing step, in ms. Timing waits after every part, "
          "so these steps run a little slower than without it.", ""]
    tl = [t for t in timelines if t.get("ok") and t.get("timing")]
    if tl:
        cols = [k for k in tl[0]["timing"] if not k.endswith("parts") and k not in ("hand-off count", "total")]
        L += ["| Setup | " + " | ".join(cols) + " | Total | Hand-offs per step |", "|---" * (len(cols) + 3) + "|"]
        for t in tl:
            L.append(f"| {t['name']} | " + " | ".join(str(t["timing"].get(c, "")) for c in cols) +
                     f" | {t['timing'].get('total', '')} | {t['timing'].get('hand-off count', '')} |")
    else:
        L.append("No timing lines: " + "; ".join(f"{t['name']}: " + (" ".join(str(t.get("error", "no DUO_SPLIT_TIMING lines in its log, "
                 "run ./install.sh rebuild")).split())[:160]) for t in timelines))
    L += ["", "## Quick check of every setup", "",
          "| Setup | Estimated turn | Reads tok/s | Prose tok/s | JSON tok/s | Thinking tok/s | Radeon MiB | 1080 Ti MiB | Sparse attention | Expert cache hits |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    cu_id = nv_cuda["id"] if nv_cuda else "CUDA0"
    for r in probes:
        if r.get("ok"):
            L.append(f"| {r['name']} | {r['est_turn']} s | {r['prompt']['tps']} | {r['decode']['tps']} | {r['json']['tps']} | "
                     f"{(r.get('think') or {}).get('tps', '?')} | "
                     f"{r['mib_by_buffer'].get(vk_id, '?')} | {r['mib_by_buffer'].get(cu_id, '?')} | {r.get('sparse_attention', '?')}"
                     + (f" (off: {', '.join(r['fused_off'])})" if r.get("fused_off") else "") + " | "
                     + (f"{r['moe_cache']['hit']}% of {r['moe_cache'].get('mib', '?')} MiB" if (r.get("moe_cache") or {}).get("hit") is not None
                        else (r.get("moe_cache") or {}).get("note", "")) + " |")
        else:
            L.append(f"| {r['name']} | failed: {' '.join(str(r.get('error', '')).split())[:140].replace('|', '/')} | | | | | | | | |")
    L += [""] + [f"- **{r['name']}**: {r['desc']}" for r in probes]
    if win and base_r and win is not base_r and win["turn_mix"] <= 0.96 * base_r["turn_mix"] \
            and win["tools"]["score"] >= base_r["tools"]["score"]:
        old = ROOT / "start-engine.sh"
        if old.exists():
            shutil.copy(old, ROOT / "start-engine-before-speed.sh")
        write_start_scripts(work, bin_dir, model, [dict(win, name="turns-best")], cfg, "turns-best")
        L += ["", f"start-engine.sh now runs **{win['name']}**: turn {base_r['turn_mix']} s -> {win['turn_mix']} s. "
              "The old script is saved as start-engine-before-speed.sh."]
        say(f"\n  start-engine.sh now runs {win['name']}: turn {base_r['turn_mix']} s -> {win['turn_mix']} s")
    else:
        L += ["", "start-engine.sh is unchanged: nothing was at least 4% faster per turn with the same tool-call score."]
        say("\n  start-engine.sh is unchanged")
    report = ROOT / "speed-results.md"
    report.write_text("\n".join(L) + "\n")
    (work / "speed-results.json").write_text(json.dumps({"probes": probes, "timelines": timelines, "results": results}, indent=1))
    for scope, unit in STOPPED_UNITS:
        say(f"  Stopped for the test: {unit}. It starts again when this command ends.")
    say(f"\n  Report: {report}\nDone. Send speed-results.md back.")


# patch 0008: the q4_K mat-vec block shape on the 1080 Ti, chosen by ./install.sh kernel-bench and kept in work/duo-kernel.json
KERNEL_ENV = ("DUO_MMVQ_Q4K_1", "DUO_MMVQ_Q4K_N", "DUO_MMVQ_SHAPE")
# patch 0009: the q4_K mat-vec settings on the Radeon (Vulkan), chosen by ./install.sh radeon-tune, kept in the same file
RADEON_ENV = ("DUO_VK_Q4K_ROWS1", "DUO_VK_Q4K_ROWSN", "DUO_VK_Q4K_DROWS1", "DUO_VK_Q4K_SUBGROUP", "DUO_VK_Q4K_WG", "DUO_VK_Q4K_MMVQ1",
              "DUO_VK_Q4K_DUO")
# what each setting tries. llama.cpp's own on a 7800 XT (RDNA3, RADV) for one token: integer dot path, 1 row per workgroup
# of one 64-wide subgroup. The Dec 20 run ruled out more rows (2, 4, 8), 32-wide waves and the plain dequant path: all
# slower or the same. 4 waves a workgroup was 2% faster, under the 3% bar. The engine's own shader (patch 0009,
# DUO_VK_Q4K_DUO=1) has 8 threads share each 256-weight block, each reading its 16 bytes of weights in one load
RADEON_CFGS = [
    ("own", "llama.cpp's own", {}),
    ("big-group", "llama.cpp's, 4 waves a workgroup", {"DUO_VK_Q4K_WG": "1"}),
    ("duo", "the engine's own shader", {"DUO_VK_Q4K_DUO": "1"}),
    ("duo-big-group", "the engine's own shader, 4 waves a workgroup", {"DUO_VK_Q4K_DUO": "1", "DUO_VK_Q4K_WG": "1"}),
    ("duo-rows2", "the engine's own shader, 2 rows a workgroup", {"DUO_VK_Q4K_DUO": "1", "DUO_VK_Q4K_ROWS1": "2"}),
    ("duo-wave32", "the engine's own shader, 32-wide waves", {"DUO_VK_Q4K_DUO": "1", "DUO_VK_Q4K_SUBGROUP": "32"}),
]
MMVQ_SHAPES = {0: "llama.cpp's own", 1: "1 warp x 1 row", 2: "2 warps x 1 row", 3: "4 warps x 1 row", 4: "8 warps x 1 row",
               5: "1 warp x 2 rows", 6: "2 warps x 2 rows", 7: "4 warps x 2 rows", 8: "2 warps x 4 rows",
               9: "duo vector kernel, 1 row a warp", 10: "duo vector kernel, 2 rows a warp", 11: "duo vector kernel, 4 rows a warp",
               12: "duo vector, 2 rows, tokens on chip", 13: "duo vector, 4 rows, tokens on chip",
               14: "duo multi-token kernel, 4 rows a warp", 15: "duo multi-token kernel, 8 rows a warp"}


def kernel_env(work):
    """the kernel switches kernel-bench and radeon-tune chose, or none"""
    try:
        d = json.loads((Path(work) / "duo-kernel.json").read_text())
        return {k: str(v) for k, v in d.items() if (k in KERNEL_ENV and str(v) != "0") or k in RADEON_ENV}
    except (OSError, ValueError):
        return {}


def save_kernel_choice(work, chosen, keys):
    """keep the chosen switches in work/duo-kernel.json (the other card's choice stays) and in start-glimmer.sh"""
    f = Path(work) / "duo-kernel.json"
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        d = {}
    d = {k: v for k, v in d.items() if k not in keys}
    d.update(chosen)
    f.write_text(json.dumps(d))
    sg = ROOT / "start-glimmer.sh"
    if sg.exists():
        env = kernel_env(work)
        lines = [l for l in sg.read_text().splitlines()
                 if not any(l.startswith(f"export {k}=") for k in KERNEL_ENV + RADEON_ENV)]
        at = next((i for i, l in enumerate(lines) if l.startswith("exec ")), len(lines))
        lines[at:at] = [f"export {k}={v}" for k, v in env.items()]
        sg.write_text("\n".join(lines) + "\n")


# bits per weight of the weight types a GGUF may hold (ggml's block sizes)
BPW = {"f32": 32, "f16": 16, "bf16": 16, "q8_0": 8.5, "q6_K": 6.5625, "q5_K": 5.5, "q5_0": 5.5, "q5_1": 6, "q4_K": 4.5,
       "q4_0": 4.5, "q4_1": 5, "iq4_xs": 4.25, "iq4_nl": 4.5, "q3_K": 3.4375, "iq3_s": 3.4375, "iq3_xxs": 3.0625, "q2_K": 2.625,
       "mxfp4": 4.25, "nvfp4": 4.5}
CARD_GBS = {"amd": 624.0, "nvidia": 484.0}  # the 7800 XT's and the 1080 Ti's memory speed


def test_ops(work, bld, benv, jobs, logs):
    """llama.cpp's kernel test (test-backend-ops), built once next to the engine"""
    tb = bld / "bin" / "test-backend-ops"
    if not tb.is_file():
        say("\n  building llama.cpp's kernel test (test-backend-ops); the engine itself is not rebuilt")
        run(["cmake", "-S", work / "llama.cpp", "-B", bld, "-DLLAMA_BUILD_TESTS=ON"], env=benv, log=logs / "build-tests.log")
        rc, _ = run(["cmake", "--build", bld, "-j", str(jobs), "--target", "test-backend-ops"], env=benv, log=logs / "build-tests.log")
        if rc != 0 or not tb.is_file():
            die(f"couldn't build test-backend-ops, see {logs / 'build-tests.log'}")
    return tb


def cmd_kernel_bench(args):
    """how fast each card's matrix kernels read each weight type the model uses, against the card's memory speed"""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    sysinfo = detect_system()
    bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    env = lib_env(cfg)
    nvcc = find_nvcc() if cfg.get("cuda") else None
    benv = dict(env)
    if nvcc:
        benv["PATH"] = str(Path(nvcc[0]).parent) + os.pathsep + benv.get("PATH", "")
    tb = test_ops(work, bld, benv, args.jobs, logs)
    main_nv, _ = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg.get("cuda") and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    amd, nv_cuda, nv_vk = pick_devices(list_devices(bld / "bin", env)[0])
    cards = [(amd, "amd", "7800 XT"), (nv_cuda or nv_vk, "nvidia", "1080 Ti")]
    cards = [c for c in cards if c[0]]
    if not cards:
        die("no graphics card visible to the engine")

    # the weight types in the model the last Glimmer (or Qwen) test loaded, with how many tensors of each
    types = {}
    for name in ("gtune-timeline.log", "gtune-layer-dflash2.log", "turns-layer-dflash2.log"):
        f = logs / name
        if f.exists():
            types = {t: int(n) for t, n in re.findall(r"llama_model_loader: - type\s+(\S+):\s+(\d+) tensors", f.read_text(errors="replace"))
                     if t != "f32"}
            if types:
                say(f"  weight types from {name}: " + ", ".join(f"{t} ({n})" for t, n in types.items()))
                break
    if not types:
        types = {"q4_K": 0, "q5_K": 0, "q6_K": 0, "q8_0": 0, "q4_0": 0, "iq4_xs": 0}
    want = [t for t in types if t in BPW]
    # n=1 is one written token; n=5 is the big model checking 4 drafted tokens and the next one in one pass
    pat = f"type_a=({'|'.join(want)}),type_b=f32,m=4096,n=(1|5),k=14336,"
    rows = []
    for dev, kind, label in cards:
        say(f"\n[kernel-bench] {label} ({dev['id']})")
        log = logs / f"kernel-bench-{dev['id']}.log"
        clocks = ""
        rc, out = run([tb, "perf", "-o", "MUL_MAT", "-b", dev["id"], "-p", pat], env=env, capture=True)
        log.write_text(out)
        if kind == "nvidia" and shutil.which("nvidia-smi"):
            q = subprocess.run(["nvidia-smi", "--query-gpu=uuid,pstate,clocks.mem,clocks.max.mem", "--format=csv,noheader"],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout
            clocks = next((l for l in q.splitlines() if not main_nv or main_nv["uuid"] in l), "").strip()
        best = {}  # the same shape is in more than one of llama.cpp's test groups: keep the fastest run of each
        for t, m, n, k, us in re.findall(r"MUL_MAT\(type_a=(\w+),type_b=f32,m=(\d+),n=(\d+),k=(\d+),[^)]*\):\s+\d+ runs -\s+([\d.]+) us/run", out):
            if (t, n) not in best or float(us) < float(best[(t, n)][3]):
                best[(t, n)] = (t, m, n, k, us)
        for t, m, n, k, us in sorted(best.values(), key=lambda x: (int(x[2]), x[0])):
            gbs = int(m) * int(k) * BPW[t] / 8 / (float(us) * 1e-6) / 1e9
            rows.append({"card": label, "kind": kind, "type": t, "n": int(n), "us": float(us), "gbs": round(gbs, 1),
                         "share": round(100 * gbs / CARD_GBS[kind]), "clocks": clocks})
            say(f"     {t:7s} n={n}: {float(us):8.1f} us, {gbs:6.1f} GB/s ({round(100 * gbs / CARD_GBS[kind])}% of the card's memory speed)")
        if not any(r["card"] == label for r in rows):
            say(f"     no results; see {log}")
    # patch 0008 on the 1080 Ti: try each q4_K block shape, check it against the CPU, time it from 1 to 8 tokens
    sweep, chosen = [], {}
    nvd = next((c for c in cards if c[1] == "nvidia" and c[0]["id"].startswith("CUDA")), None)
    if nvd and "q4_K" in types:
        dev = nvd[0]
        say(f"\n[kernel-bench] q4_K block shapes on the 1080 Ti ({dev['id']}), patch 0008")
        for cfg, shape in MMVQ_SHAPES.items():
            e = dict(env, DUO_MMVQ_Q4K_1=str(cfg), DUO_MMVQ_Q4K_N=str(cfg))
            row = {"cfg": cfg, "shape": shape, "us": {}}
            if cfg:
                rc, out = run([tb, "test", "-o", "MUL_MAT,MUL_MAT_ID,MUL_MAT_FUSION", "-b", dev["id"], "-p", "q4_K"], env=e, capture=True)
                (logs / f"kernel-bench-check-{cfg}.log").write_text(out)
                row["ok"] = rc == 0 and "FAIL" not in out and ("duo q4_K mat-vec block shape" in out or "duo q4_K vector kernel" in out)
                if not row["ok"]:
                    say(f"     {shape}: " + ("did not match the CPU" if "FAIL" in out else "did not run (is the build up to date?)"))
                    sweep.append(row)
                    continue
            else:
                row["ok"] = True
            rc, out = run([tb, "perf", "-o", "MUL_MAT", "-b", dev["id"], "-p", "type_a=q4_K,type_b=f32,m=4096,n=[1-8],k=14336,"], env=e, capture=True)
            (logs / f"kernel-bench-shape-{cfg}.log").write_text(out)
            for n, us in re.findall(r"MUL_MAT\(type_a=q4_K,type_b=f32,m=4096,n=(\d+),k=14336,[^)]*\):\s+\d+ runs -\s+([\d.]+) us/run", out):
                n = int(n)
                row["us"][n] = min(float(us), row["us"].get(n, 1e9))
            say(f"     {shape:16s} " + "  ".join(f"n={n}: {round(4096 * 14336 * 4.5 / 8 / (u * 1e-6) / 1e9)} GB/s" for n, u in sorted(row["us"].items())))
            sweep.append(row)
        base = next((r for r in sweep if r["cfg"] == 0 and r["us"]), None)
        good = [r for r in sweep if r.get("ok") and r["us"]]
        if base and good:
            def pick(ns):
                score = lambda r: sum(r["us"].get(n, 1e9) for n in ns)
                b = min(good, key=score)
                return b["cfg"] if score(b) < 0.97 * score(base) else 0
            # one token at a time, and the drafter's checks of 2 to 5 tokens (drafting 4 at a time)
            chosen = {"DUO_MMVQ_Q4K_1": pick([1]), "DUO_MMVQ_Q4K_N": pick([2, 3, 4, 5])}
            save_kernel_choice(work, chosen, KERNEL_ENV)

    L = ["# How fast each card's kernels read the model's weights", "", f"Date: {time.strftime('%Y-%m-%d %H:%M')}. "
         "llama.cpp's own kernel test, a 4096 x 14336 weight matrix times one token (n=1) and times five (n=5, the big model "
         "checking four drafted tokens). Memory speed: 7800 XT 624 GB/s, 1080 Ti 484 GB/s. Near 80% is about as good as a "
         "kernel gets; well below that is where a faster kernel pays off.", "",
         "| Card | Weight type | Tensors in the model | n | us | GB/s | Share of memory speed |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['card']} | {r['type']} | {types.get(r['type'], '-')} | {r['n']} | {r['us']} | {r['gbs']} | {r['share']}% |")
    clk = next((r["clocks"] for r in rows if r["clocks"]), "")
    if clk:
        L += ["", f"1080 Ti after the test (uuid, power state, memory clock, its maximum): {clk}. A memory clock below the maximum "
              "while busy means the driver held the card in a lower power state for compute."]
    if sweep:
        ns = sorted({n for r in sweep for n in r["us"]})
        L += ["", "## q4_K block shapes on the 1080 Ti (patch 0008)", "",
              "GB/s reading a 4096 x 14336 q4_K matrix, for 1 to 8 tokens at a time. Each shape was first checked against the CPU.", "",
              "| Block shape | " + " | ".join(f"n={n}" for n in ns) + " |", "|---" * (len(ns) + 1) + "|"]
        for r in sweep:
            if r["us"]:
                L.append(f"| {r['shape']} | " + " | ".join(str(round(4096 * 14336 * 4.5 / 8 / (r['us'][n] * 1e-6) / 1e9)) if n in r["us"] else "-"
                                                          for n in ns) + " |")
            else:
                L.append(f"| {r['shape']} | " + ("did not match the CPU" if r.get("ok") is False else "did not run") + " |" + " |" * (len(ns) - 1))
        if chosen:
            L += ["", f"Chosen: one token at a time {MMVQ_SHAPES[chosen['DUO_MMVQ_Q4K_1']]}, the drafter's checks "
                  f"{MMVQ_SHAPES[chosen['DUO_MMVQ_Q4K_N']]} (a shape needs 3% over llama.cpp's own to be picked). Saved in "
                  "work/duo-kernel.json; start-glimmer.sh and ./install.sh glimmer-tune use it. start-engine.sh is unchanged."]
    report = ROOT / "kernel-bench-results.md"
    report.write_text("\n".join(L) + "\n")
    say(f"\n  Report: {report}\nDone. Send kernel-bench-results.md back.")


def vk_perf_breakdown(txt):
    """llama.cpp's GGML_VK_PERF_LOGGER reports while writing (one token at a time): each kernel's calls, time and, for the
    q4_K mat-vecs, how fast it read its weights"""
    blocks = re.findall(r"Vulkan Timings:\n(.*?)\nTotal time: ([\d.e+]+) us", txt, re.S)
    keep = []
    for body, total in blocks:
        lines = re.findall(r"^(.*?): (\d+) x ([\d.e+-]+) us = ([\d.e+-]+) us", body, re.M)
        # writing steps only: the weight mat-vecs are one token wide, and no matrix op is a prompt chunk (16 tokens or more)
        widths = [int(m.group(1)) for n, *_ in lines for m in [re.search(r"MUL_MAT\S* \S+ m=\d+ n=(\d+)", n)] if m]
        if not lines or not widths or max(widths) >= 16 or not any("MUL_MAT_VEC" in n for n, *_ in lines):
            continue
        keep.append((lines, float(total)))
    keep = keep[1:] if len(keep) > 2 else keep  # the first report covers the warm-up
    if not keep:
        return {}
    agg, tot = {}, sum(t for _, t in keep)
    for lines, _ in keep:
        for name, calls, _, us in lines:
            a = agg.setdefault(name.strip(), [0, 0.0])
            a[0] += int(calls)
            a[1] += float(us)
    ops, mv = [], 0.0
    for name, (calls, us) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
        row = {"name": name, "calls": round(calls / len(keep)), "us": round(us / calls, 2) if calls else 0,
               "share": round(100 * us / tot, 1)}
        m = re.search(r"MUL_MAT_VEC (\S+) m=(\d+) n=1 k=(\d+)", name)
        if m and m.group(1) in BPW and calls:
            gbs = int(m.group(2)) * int(m.group(3)) * BPW[m.group(1)] / 8 / (us / calls * 1e-6) / 1e9
            row.update(gbs=round(gbs), mem_share=round(100 * gbs / CARD_GBS["amd"]))
            if m.group(1) == "q4_K":
                mv += us
        ops.append(row)
    return {"blocks": len(keep), "ops": ops, "matvec_share": round(100 * mv / tot, 1)}


def cmd_radeon_tune(args):
    """patch 0009: each q4_K mat-vec setting on the Radeon, checked against the CPU, then timed inside Glimmer itself.
    llama.cpp's kernel test can't time the Radeon: its 33 MB test matrix fits in the 7800 XT's 64 MB Infinity Cache"""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    sysinfo = detect_system()
    say("\n[radeon-tune] checking the engine build has the current patches")
    bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    env = lib_env(cfg)
    nvcc = find_nvcc() if cfg.get("cuda") else None
    benv = dict(env)
    if nvcc:
        benv["PATH"] = str(Path(nvcc[0]).parent) + os.pathsep + benv.get("PATH", "")
    tb = test_ops(work, bld, benv, args.jobs, logs)
    bin_dir = bld / "bin"
    main_nv, _ = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg.get("cuda") and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    gmodel, _ = get_glimmer(args, work)
    stop_ollama()
    amd, nv_cuda, nv_vk = pick_devices(list_devices(bin_dir, env)[0])
    nv = nv_cuda or nv_vk
    if not (amd and nv):
        die("this needs both cards visible to the engine")
    ctx = args.ctx if "--ctx" in sys.argv else 262144
    devices = f"{amd['id']},{nv['id']}"
    # start from what start-glimmer.sh runs, without the drafter and without any Radeon setting chosen before
    kenv = {k: v for k, v in kernel_env(work).items() if k not in RADEON_ENV}
    genv = dict(env, DUO_FAST_HANDOFF="1", DUO_SPLIT_TIMING="64", **kenv)
    layer = ["--device", devices, "-c", str(ctx), "-np", "1"] + BASE + HERMES + ["-ub", "512", "-b", "2048", "--fit", "on"]
    say(f"\n[radeon-tune] Glimmer 1.5 on {devices}, context {ctx // 1024}K, no drafter, {len(RADEON_CFGS)} settings plus a "
        "second run of llama.cpp's own to show the noise. Each one loads Glimmer again, about two minutes each")

    rows = []
    for name, desc, e in RADEON_CFGS:
        row = {"name": name, "desc": desc, "env": e}
        if e:
            rc, out = run([tb, "test", "-o", "MUL_MAT,MUL_MAT_FUSION", "-b", amd["id"], "-p", "q4_K"], env=dict(env, **e), capture=True)
            (logs / f"radeon-tune-check-{name}.log").write_text(out)
            if "duo vk q4_K: subgroup size" in out:
                row["check"] = "not supported on this card"
            elif "FAIL" in out:
                row["check"] = "did not match the CPU"
            elif rc != 0 or "tests passed" not in out:
                row["check"] = "check did not run (is the build up to date?)"
            elif not re.search(r"duo vk q4_K mat-vec", out):
                row["check"] = "setting not seen in the log (is the build up to date?)"
            else:
                row["check"] = "ok"
            if row["check"] != "ok":
                say(f"\n  -- {name}: {desc}: {row['check']}, skipped")
                rows.append(row)
                continue
        else:
            row["check"] = "ok"
        r = quick_probe(f"radeon-{name}", desc, layer, dict(genv, **e), bin_dir, gmodel, logs, args.scale, amd["id"],
                        prefix="rtune", light=True)
        r.update(row)
        rows.append(r)
    again = quick_probe("radeon-own-again", "llama.cpp's own again, to show the noise between loads", layer, genv, bin_dir, gmodel,
                        logs, args.scale, amd["id"], prefix="rtune", light=True)
    # each kernel on the Radeon on its own: llama.cpp's Vulkan timer around every operation (which slows the whole a little,
    # but each kernel's own time stays right), for llama.cpp's own and the engine's own shader
    perf = {}
    for name, desc, e in RADEON_CFGS:
        if name not in ("own", "duo") or next((r for r in rows if r["name"] == name), {}).get("check") != "ok":
            continue
        pr = quick_probe(f"radeon-perf-{name}", f"{desc}, timing each kernel on the Radeon", layer,
                         dict(genv, GGML_VK_PERF_LOGGER="1", GGML_VK_PERF_LOGGER_FREQUENCY="16", **e), bin_dir, gmodel, logs,
                         args.scale, amd["id"], prefix="rtune", light=True)
        lf = logs / f"rtune-radeon-perf-{name}.log"
        perf[name] = vk_perf_breakdown(lf.read_text(errors="replace")) if pr.get("ok") and lf.exists() else {}

    lf = logs / "rtune-radeon-own.log"
    txt = lf.read_text(errors="replace") if lf.exists() else ""
    wmib = {d: float(m) for d, m in re.findall(r"load_tensors:\s+(\S+) model buffer size =\s+([\d.]+) MiB", txt)}
    ideal = wmib[amd["id"]] * 2**20 / (CARD_GBS["amd"] * 1e9) * 1000 if amd["id"] in wmib else None
    rad = lambda r: (r.get("timing") or {}).get(amd["id"]) if r.get("ok") else None
    base = next((r for r in rows if r["name"] == "own"), {})
    b0 = [x for x in (rad(base), rad(again)) if x]
    noise = round(abs(b0[0] - b0[1]), 2) if len(b0) == 2 else None
    ref = sum(b0) / len(b0) if b0 else None
    timed = [r for r in rows if r["env"] and rad(r)]
    best = min(timed, key=rad) if timed else None
    # a setting has to beat llama.cpp's own by 3%, and by more than the two runs of llama.cpp's own differ
    win = best if best and ref and rad(best) < ref * 0.97 and (noise is None or ref - rad(best) > noise) else None
    if win:
        save_kernel_choice(work, dict(win["env"]), RADEON_ENV)
    else:
        save_kernel_choice(work, {}, RADEON_ENV)

    L = ["# Glimmer's 4-bit kernel on the Radeon", "", f"Date: {time.strftime('%Y-%m-%d %H:%M')}, {devices}, context {ctx // 1024}K, "
         "no drafter, timing every part of each written token. Each setting was first checked against the CPU with llama.cpp's "
         "kernel test." + (f" Ideal is the Radeon's {round(wmib[amd['id']])} MiB of weights read once at 624 GB/s: {round(ideal, 2)} ms."
                            if ideal else ""), "",
         "| Setting | Check | Radeon ms per token | Share of ideal | 1080 Ti ms | Total ms | Writes tok/s |", "|---|---|---|---|---|---|---|"]
    for r in rows + [dict(again, name="own-again", check="ok")]:
        t = r.get("timing") or {}
        v = rad(r)
        if r["check"] != "ok":
            L.append(f"| {r['desc'] if r['name'] != 'own-again' else 'llama.cpp own, again'} | {r['check']} | - | - | - | - | - |")
            continue
        if not r.get("ok"):
            L.append(f"| {r.get('desc')} | ok | failed: {' '.join(str(r.get('error', '')).split())[-120:]} | - | - | - | - |")
            continue
        L.append(f"| {'llama.cpp own, again' if r['name'] == 'own-again' else r['desc']} | ok | {v if v else '-'} | "
                 f"{f'{round(100 * ideal / v)}%' if ideal and v else '-'} | {t.get(nv['id'], '-')} | {t.get('total', '-')} | "
                 f"{(r.get('decode') or {}).get('tps', '-')} |")
    L.append("")
    if noise is not None:
        L.append(f"llama.cpp's own ran twice and the Radeon's time differed by {noise} ms between the two loads.")
    if win:
        L.append(f"Chosen: **{win['desc']}**, Radeon {round(ref, 2)} -> {rad(win)} ms per token. Saved in work/duo-kernel.json and "
                 "start-glimmer.sh; ./install.sh glimmer-tune uses it too. start-engine.sh is unchanged.")
    else:
        L.append("Nothing beat llama.cpp's own by 3% and by more than the noise, so start-glimmer.sh keeps llama.cpp's own on the "
                 "Radeon.")
    for name, pb in perf.items():
        if not pb:
            continue
        desc = next(d for n, d, _ in RADEON_CFGS if n == name)
        L += ["", f"## Each kernel on the Radeon, {desc}", "",
              f"Over {pb['blocks']} timing reports while writing. q4_K mat-vecs take {pb['matvec_share']}% of the Radeon's kernel "
              "time. GB/s is the weights read over the kernel's own time; the Radeon's memory speed is 624 GB/s.", "",
              "| Kernel | Calls | us each | GB/s | Share of memory speed | Share of Radeon time |", "|---|---|---|---|---|---|"]
        for k in pb["ops"][:14]:
            L.append(f"| {k['name']} | {k['calls']} | {k['us']} | {k.get('gbs', '-')} | "
                     f"{str(k['mem_share']) + '%' if k.get('mem_share') else '-'} | {k['share']}% |")
    report = ROOT / "radeon-tune-results.md"
    report.write_text("\n".join(L) + "\n")
    (work / "radeon-tune.json").write_text(json.dumps({"rows": rows, "again": again, "perf": perf}, indent=1, default=str))
    say(f"\n  Report: {report}\nDone. Send radeon-tune-results.md back.")


def read_start_glimmer():
    """what start-glimmer.sh runs: its llama-server options (without -m, --host, --port) and its exported switches"""
    p = ROOT / "start-glimmer.sh"
    if not p.exists():
        return None
    txt = p.read_text()
    line = next((l for l in txt.splitlines() if l.startswith("exec ")), None)
    if not line:
        return None
    toks = shlex.split(line)[1:]
    if "-m" not in toks:
        return None
    i = toks.index("-m")
    argv = toks[i + 2:]
    if "--host" in argv:
        argv = argv[:argv.index("--host")]
    env = {}
    for l in txt.splitlines():
        m = re.match(r"export (\w+)=(.*)$", l)
        if m and m.group(1) != "LD_LIBRARY_PATH":
            env[m.group(1)] = shlex.split(m.group(2))[0] if m.group(2) else ""
    return {"argv": argv, "env": env, "model": toks[i + 1]}


def cmd_glimmer_split(args):
    """Glimmer's layers shared between the cards by hand: more of them on the Radeon, which reads its weights faster than
    the 1080 Ti, while it has memory to spare. --fit shares them by free memory and left the Radeon about 5 GB free"""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    sysinfo = detect_system()
    say("\n[glimmer-split] checking the engine build has the current patches")
    bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    bin_dir = bld / "bin"
    env = lib_env(cfg)
    main_nv, _ = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg.get("cuda") and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    cur = read_start_glimmer()
    if not cur:
        die("no start-glimmer.sh to start from: run ./install.sh glimmer-tune first")
    gmodel = Path(cur["model"])
    if not gmodel.is_file():
        gmodel, _ = get_glimmer(args, work)
    stop_ollama()
    amd, nv_cuda, nv_vk = pick_devices(list_devices(bin_dir, env)[0])
    nv = nv_cuda or nv_vk
    if not (amd and nv):
        die("this needs both cards visible to the engine")
    genv = dict(env, **cur["env"])
    gextra = {"reasoning_effort": "medium"}
    turns = 6 if args.quick else 8
    nv_uuid = main_nv["uuid"] if main_nv else None
    idle = card_mem(nv_uuid)
    base_argv = set_opt(cur["argv"], "-lv", "4")
    say(f"\n[glimmer-split] Glimmer 1.5 from start-glimmer.sh, on {amd['id']} and {nv['id']}: more of its layers on the Radeon, "
        "the drafter over both cards as now, until the Radeon is full")

    def mem_of(r):
        up, buf = r.get("mem_up") or {}, r.get("mib_by_buffer") or {}
        r["radeon_used"] = round(up["radeon"]) if "radeon" in up else None
        r["radeon_mib"] = round(up["radeon"] - idle.get("radeon", 0)) if "radeon" in up else buf.get(amd["id"])
        r["nv_mib"] = round(up["nv"] - idle.get("nv", 0)) if "nv" in up else buf.get(nv["id"])
        gtt = up.get("radeon_gtt", 0) - idle.get("radeon_gtt", 0) - buf.get("Vulkan_Host", 0)
        r["spill_risk"] = gtt > 512 or (up.get("radeon") or 0) > RADEON_SAFE_MIB
        if r["spill_risk"]:
            say(f"     the Radeon is full ({round(up.get('radeon') or 0)} MiB in use, {round(gtt)} MiB more in system RAM): its "
                "driver may be moving memory to system RAM, so this share and anything above it don't count")

    def probe(name, desc, argv):
        r = quick_probe(name, desc, argv, genv, bin_dir, gmodel, logs, args.scale, amd["id"], extra=gextra, prefix="gsplit",
                        while_up=lambda: card_mem(nv_uuid))
        if r.get("ok"):
            mem_of(r)
            pp, th = (r.get("prompt") or {}).get("tps") or 0, (r.get("think") or {}).get("tps") or 0
            pr, js = (r.get("decode") or {}).get("tps") or 0, (r.get("json") or {}).get("tps") or 0
            mix = 2 / (1 / pr + 1 / js) if pr and js else (pr or js)
            # the same thinking length for every setup, as glimmer-tune compares them
            r["est_turn"] = round((2500 / pp if pp else 99) + (GLIMMER_THINK_TOKENS / th if th else 99) + (REPLY_TOKENS / mix if mix else 99), 2)
            say(f"     memory: Radeon {r['radeon_mib']} MiB ({r['radeon_used']} MiB in use in all), 1080 Ti {r['nv_mib']} MiB; "
                f"estimated turn {r['est_turn']} s")
        return r

    def split(share):
        a = drop_opt(drop_opt(base_argv, "--fit"), "--fit-target")
        # the drafter stays as start-glimmer.sh has it, following --device over both cards. Dec 20: with all of it on the Radeon
        # (-devd), Glimmer checked each draft about 2.6 times slower at any share, though drafting itself took the same time
        for flag, v in (("-ngl", "999"), ("-sm", "layer"), ("-ts", f"{share},{100 - share}"), ("-ngld", "999")):
            a = set_opt(a, flag, v)
        return drop_opt(a, "-devd")

    now = probe("now", "start-glimmer.sh as it is (--fit shares the layers by free memory)", base_argv)
    if not now.get("ok"):
        die("start-glimmer.sh's setup didn't start, see the log above")
    rows = [now]
    # 57% is about the share --fit picks (8050 of 14226 MiB of Glimmer's weights on the Radeon on Dec 20), so it shows
    # whether setting the split by hand costs anything by itself
    for share in (57, 61, 65, 69, 73, 77, 81):
        r = probe(f"radeon-{share}", f"{share}% of the layers on the Radeon, {100 - share}% on the 1080 Ti, drafter over both cards as now",
                  split(share))
        r["share"] = share
        rows.append(r)
        if not r.get("ok") or r.get("spill_risk"):
            break

    good = [r for r in rows if r.get("ok") and not r.get("spill_risk")]
    best = min(good, key=lambda r: r["est_turn"])
    full = []
    win = None
    if best is not now and best["est_turn"] < now["est_turn"] * 0.98:
        say(f"\n[glimmer-split] full worker turns: start-glimmer.sh now against {best['name']}")
        for r in (now, best):
            full.append(worker_measure(r["name"], r["desc"], r["argv"], gmodel, genv, gextra, bin_dir, logs, turns, args.scale,
                                       prefix="gsplit"))
        f0, f1 = full
        if f0.get("ok") and f1.get("ok") and f1["turn_mix"] < f0["turn_mix"] * 0.98:
            win = dict(f1, env=cur["env"])
            shutil.copy2(ROOT / "start-glimmer.sh", ROOT / "start-glimmer-before-split.sh")
            write_glimmer_start(win, bin_dir, gmodel, cfg)
            save_kernel_choice(work, {}, ())  # put the kernel switches back in front of exec

    L = ["# Glimmer's layers between the two cards", "", f"Date: {time.strftime('%Y-%m-%d %H:%M')}. Starting from start-glimmer.sh "
         f"(drafter and all). The Radeon counts as full above {RADEON_SAFE_MIB} MiB in use, or when its driver starts using system "
         "RAM, since it then slows down without saying so. Estimated turn = reading 2,500 new tokens, plus "
         f"{GLIMMER_THINK_TOKENS} thinking tokens, plus a {REPLY_TOKENS}-token answer.", "",
         "| Setup | Estimated turn | Writes tok/s | Thinking tok/s | JSON tok/s | Reads tok/s | Radeon MiB (in use in all) | 1080 Ti MiB |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r.get("ok"):
            L.append(f"| {r['name']} | did not start: {' '.join(str(r.get('error', '')).split())[-100:].replace('|', '/')} | | | | | | |")
            continue
        L.append(f"| {r['name']} | {r['est_turn']} s | {(r.get('decode') or {}).get('tps')} | {(r.get('think') or {}).get('tps')} | "
                 f"{(r.get('json') or {}).get('tps')} | {(r.get('prompt') or {}).get('tps')} | {r.get('radeon_mib')} ({r.get('radeon_used')})"
                 f"{' full' if r.get('spill_risk') else ''} | {r.get('nv_mib')} |")
    if full:
        L += ["", "## Full worker turns", "", "| Setup | Turn | First token | Thinking | Thinking tok/s | Tool calls right |", "|---|---|---|---|---|---|"]
        for r in full:
            if r.get("ok"):
                th, t = r.get("think") or {}, r.get("tools") or {}
                L.append(f"| {r['name']} | {r.get('turn_mix')} s | {r['replay']['ttft_warm']} s | {r.get('think_s')} s | {th.get('tps')} | "
                         f"{t.get('score', '?')} of {t.get('of', '?')} |")
            else:
                L.append(f"| {r['name']} | failed: {' '.join(str(r.get('error', '')).split())[-120:].replace('|', '/')} | | | | |")
    L.append("")
    if win:
        L.append(f"start-glimmer.sh now runs **{win['name']}**: turn {full[0]['turn_mix']} -> {win['turn_mix']} s. The old one is "
                 "start-glimmer-before-split.sh. start-engine.sh is unchanged.")
    elif full:
        L.append("start-glimmer.sh is unchanged: the best share wasn't 2% faster on full worker turns.")
    else:
        L.append("start-glimmer.sh is unchanged: no share was 2% faster than --fit's on the estimated turn.")
    L += ["", "## Details", ""]
    for r in rows + full:
        L += [f"### {r['name']}", "", "```", " ".join(r.get("argv") or []), "```"]
        if r.get("mib_by_buffer"):
            L.append(f"- mib_by_buffer: {r['mib_by_buffer']}")
        if r.get("error"):
            L.append(f"- error: {r['error'][-600:]}")
        L.append("")
    report = ROOT / "glimmer-split-results.md"
    report.write_text("\n".join(L) + "\n")
    (work / "glimmer-split.json").write_text(json.dumps({"rows": rows, "full": full}, indent=1, default=str))
    say(f"\n  Report: {report}\nDone. Send glimmer-split-results.md back.")


def cmd_prompt_tune(args):
    """how fast Glimmer reads a Hermes turn's new tokens (the first-token wait, a quarter of a worker turn), with the
    prompt cut into different batch sizes. Both cards can only work at the same time on a prompt when llama.cpp cuts it
    into several pieces inside one batch (pipeline parallelism), and -b 2048 cuts a ~3,000-token Hermes turn into two
    batches, the second a single piece"""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    sysinfo = detect_system()
    say("\n[prompt-tune] checking the engine build has the current patches")
    bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    bin_dir = bld / "bin"
    env = lib_env(cfg)
    main_nv, _ = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg.get("cuda") and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    cur = read_start_glimmer()
    if not cur:
        die("no start-glimmer.sh to start from: run ./install.sh glimmer-tune first")
    gmodel = Path(cur["model"])
    if not gmodel.is_file():
        gmodel, _ = get_glimmer(args, work)
    stop_ollama()
    genv = dict(env, **cur["env"])
    nv_uuid = main_nv["uuid"] if main_nv else None
    idle = card_mem(nv_uuid)
    base = set_opt(cur["argv"], "-lv", "4")
    turns = 5
    say("\n[prompt-tune] Glimmer from start-glimmer.sh, Hermes-style turns of ~3,000 new tokens, prompt batch sizes")
    combos = [("now", "start-glimmer.sh as it is", base)]
    for ub, b in ((512, 4096), (512, 8192), (256, 4096), (384, 4096), (1024, 4096)):
        combos.append((f"ub{ub}-b{b}", f"pieces of {ub} tokens, batches of {b}", set_opt(set_opt(base, "-ub", str(ub)), "-b", str(b))))
    rows = []
    for name, desc, argv in combos:
        r = turn_test(name, desc, argv, genv, bin_dir, gmodel, logs, turns, args.scale, while_up=lambda: card_mem(nv_uuid))
        if r.get("ok"):
            up = r.get("mem_up") or {}
            lf = logs / f"turns-{name}.log"
            txt = lf.read_text(errors="replace") if lf.exists() else ""
            r["pipeline"] = "pipeline parallelism enabled" in txt
            gtt = up.get("radeon_gtt", 0) - idle.get("radeon_gtt", 0) - (r.get("mib_by_buffer") or {}).get("Vulkan_Host", 0)
            r["radeon_used"] = round(up["radeon"]) if "radeon" in up else None
            r["spill_risk"] = gtt > 512 or (up.get("radeon") or 0) > RADEON_SAFE_MIB
            say(f"     both cards at once on a prompt: {'yes' if r['pipeline'] else 'no'}; Radeon {r['radeon_used']} MiB in use"
                + (" (full: doesn't count)" if r["spill_risk"] else ""))
        rows.append(r)
    good = [r for r in rows if r.get("ok") and not r.get("spill_risk")]
    now = rows[0]
    if not now.get("ok"):
        die("start-glimmer.sh's setup didn't start, see the log above")
    best = min(good, key=lambda r: r["replay"]["ttft_warm"])
    full, win = [], None
    if best is not now and best["replay"]["ttft_warm"] < now["replay"]["ttft_warm"] * 0.97:
        say(f"\n[prompt-tune] full worker turns: start-glimmer.sh now against {best['name']}")
        gextra = {"reasoning_effort": "medium"}
        for r in (now, best):
            full.append(worker_measure(r["name"], r["desc"], r["argv"], gmodel, genv, gextra, bin_dir, logs, 6 if args.quick else 8,
                                       args.scale, prefix="ptune"))
        f0, f1 = full
        if f0.get("ok") and f1.get("ok") and f1["turn_fixed"] < f0["turn_fixed"] * 0.98:
            win = dict(f1, env=cur["env"])
            shutil.copy2(ROOT / "start-glimmer.sh", ROOT / "start-glimmer-before-prompt.sh")
            write_glimmer_start(win, bin_dir, gmodel, cfg)
            save_kernel_choice(work, {}, ())
    L = ["# How fast Glimmer reads each Hermes turn", "", f"Date: {time.strftime('%Y-%m-%d %H:%M')}. start-glimmer.sh with "
         f"different prompt batch sizes. {turns} Hermes-style turns: an ~15,000-token system prompt, then ~3,000 new tokens each turn. "
         "First token = the wait from sending a turn to its first written token, after the first turn.", "",
         "| Setup | First token | Both cards at once on prompts | Radeon MiB in use |", "|---|---|---|---|"]
    for r in rows:
        if r.get("ok"):
            L.append(f"| {r['name']}: {r['desc']} | {r['replay']['ttft_warm']} s | {'yes' if r.get('pipeline') else 'no'} | "
                     f"{r.get('radeon_used')}{' full' if r.get('spill_risk') else ''} |")
        else:
            L.append(f"| {r['name']}: {r['desc']} | did not start: {' '.join(str(r.get('error', '')).split())[-100:].replace('|', '/')} | | |")
    if full:
        L += ["", "## Full worker turns", "", f"Turn at {GLIMMER_THINK_TOKENS} = the turn with the thinking held at "
              f"{GLIMMER_THINK_TOKENS} tokens, so a longer or shorter think doesn't count as speed. That's the one compared.", "",
              f"| Setup | Turn at {GLIMMER_THINK_TOKENS} | Turn as run | First token | Thinking tokens | Thinking tok/s | Tool calls right |",
              "|---|---|---|---|---|---|---|"]
        for r in full:
            if r.get("ok"):
                t, th = r.get("tools") or {}, r.get("think") or {}
                L.append(f"| {r['name']} | {r.get('turn_fixed')} s | {r.get('turn_mix')} s | {r['replay']['ttft_warm']} s | {th.get('n')} | "
                         f"{th.get('tps')} | {t.get('score', '?')} of {t.get('of', '?')} |")
            else:
                L.append(f"| {r['name']} | failed: {' '.join(str(r.get('error', '')).split())[-120:].replace('|', '/')} | | | | | |")
    L.append("")
    if win:
        L.append(f"start-glimmer.sh now runs **{win['name']}**: turn at {GLIMMER_THINK_TOKENS} thinking tokens {full[0]['turn_fixed']} -> "
                 f"{win['turn_fixed']} s. The old one is start-glimmer-before-prompt.sh.")
    else:
        L.append("start-glimmer.sh is unchanged: no batch size was 3% faster to the first token and 2% faster on full turns.")
    report = ROOT / "prompt-tune-results.md"
    report.write_text("\n".join(L) + "\n")
    say(f"\n  Report: {report}\nDone. Send prompt-tune-results.md back.")


def cmd_kernel_turns(args):
    """full worker turns with start-glimmer.sh, the 1080 Ti on the q4_K kernels kernel-bench chose against the ones before
    (the vector kernel for one token, llama.cpp's with 2 warps x 4 rows for the drafter's checks), keeping the faster"""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    sysinfo = detect_system()
    say("\n[kernel-turns] checking the engine build has the current patches")
    bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    bin_dir = bld / "bin"
    env = lib_env(cfg)
    main_nv, _ = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg.get("cuda") and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    cur = read_start_glimmer()
    if not cur:
        die("no start-glimmer.sh to start from: run ./install.sh glimmer-tune first")
    gmodel = Path(cur["model"])
    if not gmodel.is_file():
        gmodel, _ = get_glimmer(args, work)
    stop_ollama()
    new = {k: v for k, v in kernel_env(work).items() if k in KERNEL_ENV}
    old = {"DUO_MMVQ_Q4K_1": "10", "DUO_MMVQ_Q4K_N": "8"}
    if getattr(args, "kernels", None):
        one, checks = args.kernels
        new = {"DUO_MMVQ_Q4K_1": str(one), "DUO_MMVQ_Q4K_N": str(checks)}
    if not new or new == old:
        die("kernel-bench chose the same kernels as before (or none): run ./install.sh kernel-bench first")
    base = {k: v for k, v in cur["env"].items() if k not in KERNEL_ENV}
    argv = set_opt(cur["argv"], "-lv", "4")
    gextra = {"reasoning_effort": "medium"}
    turns = 6 if args.quick else 8
    label = lambda e: ", ".join(f"{'one token' if k.endswith('_1') else 'drafted checks'} {MMVQ_SHAPES.get(int(v), v)}" for k, v in sorted(e.items()))
    say(f"\n[kernel-turns] start-glimmer.sh, before: {label(old)}; now: {label(new)}")
    runs = []
    for name, e in (("kernels-before", old), ("kernels-now", new), ("kernels-before-again", old)):
        r = worker_measure(name, label(e), argv, gmodel, dict(env, **base, **e), gextra, bin_dir, logs, turns, args.scale, prefix="kturns")
        r["kenv"] = e
        runs.append(r)
    ok = [r for r in runs if r.get("ok")]
    b = [r["turn_fixed"] for r in ok if r["name"].startswith("kernels-before")]
    n = next((r for r in ok if r["name"] == "kernels-now"), None)
    noise = round(abs(b[0] - b[1]), 2) if len(b) == 2 else None
    ref = sum(b) / len(b) if b else None
    keep_new = bool(n and ref and n["turn_fixed"] < ref * 0.98 and (noise is None or ref - n["turn_fixed"] > noise))
    save_kernel_choice(work, new if keep_new else old, KERNEL_ENV)
    L = ["# The 1080 Ti's q4_K kernels in full Glimmer worker turns", "", f"Date: {time.strftime('%Y-%m-%d %H:%M')}. start-glimmer.sh "
         "as it is (drafter and all), only the 1080 Ti's q4_K kernels changed. The kernels from before ran twice, at the start "
         f"and the end, to show the noise. Turn at {GLIMMER_THINK_TOKENS} = the turn with the thinking held at {GLIMMER_THINK_TOKENS} "
         "tokens: a new kernel adds numbers in another order, which can make the model think longer or shorter, and that isn't speed. "
         "That's the one compared.", "",
         f"| Kernels | Turn at {GLIMMER_THINK_TOKENS} | Turn as run | First token | Thinking tokens | Thinking tok/s | JSON tok/s | Tool calls right |",
         "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        if r.get("ok"):
            th, t = r.get("think") or {}, r.get("tools") or {}
            L.append(f"| {r['name']}: {label(r['kenv'])} | {r.get('turn_fixed')} s | {r.get('turn_mix')} s | {r['replay']['ttft_warm']} s | "
                     f"{th.get('n')} | {th.get('tps')} | {(r.get('json') or {}).get('tps')} | {t.get('score', '?')} of {t.get('of', '?')} |")
        else:
            L.append(f"| {r['name']} | failed: {' '.join(str(r.get('error', '')).split())[-120:].replace('|', '/')} | | | | | | |")
    L.append("")
    if noise is not None:
        L.append(f"The two runs with the kernels from before differed by {noise} s.")
    if keep_new:
        L.append(f"Kept the new kernels: turn at {GLIMMER_THINK_TOKENS} thinking tokens {round(ref, 2)} -> {n['turn_fixed']} s. "
                 "They are in work/duo-kernel.json and start-glimmer.sh.")
    else:
        L.append("Went back to the kernels from before in start-glimmer.sh: the new ones weren't 2% faster on full turns, and "
                 "faster by more than the noise.")
    report = ROOT / "kernel-turns-results.md"
    report.write_text("\n".join(L) + "\n")
    say(f"\n  Report: {report}\nDone. Send kernel-turns-results.md back.")


def cmd_kernel_set(args):
    """put the 1080 Ti's q4_K kernel choice into start-glimmer.sh (and work/duo-kernel.json) without a test"""
    work = Path(args.work).expanduser().resolve()
    for v in (args.one, args.checks):
        if not 0 <= v <= 15:
            die("kernel options go from 0 to 15")
    save_kernel_choice(work, {"DUO_MMVQ_Q4K_1": str(args.one), "DUO_MMVQ_Q4K_N": str(args.checks)}, KERNEL_ENV)
    say(f"start-glimmer.sh now runs the 1080 Ti's q4_K kernels {args.one} (one token) and {args.checks} (drafted checks). "
        "Restart the engine to use them.")


TWO_TOKENS = 700  # what each worker writes in the two-worker test: about a Glimmer worker turn's thinking and answer


def worker_request(url, seed, prefix_words=2200, n=TWO_TOKENS, extra=None):
    """one worker's request as a Hermes subagent sends it: its own ~3,000 tokens of context, then the task, thinking on.
    It writes exactly n tokens (end of text ignored), so a longer or shorter think doesn't count as speed"""
    body = {"model": "local", "temperature": 0, "max_tokens": n, "ignore_eos": True, "thinking_budget_tokens": THINK_BUDGET,
            "messages": [{"role": "system", "content": "You are a coding worker. Notes from the orchestrator follow.\n" + filler(prefix_words, seed)},
                         {"role": "user", "content": THINK_TASK}]}
    body.update(extra or {})
    t0 = time.time()
    r = post(url + "/v1/chat/completions", body)
    t = r.get("timings", {})
    return {"wall": round(time.time() - t0, 2), "n": t.get("predicted_n"), "tps": round(t["predicted_per_second"], 1) if t.get("predicted_per_second") else None,
            "prompt_s": round(t.get("prompt_ms", 0) / 1000, 2), "draft_n": t.get("draft_n"), "draft_ok": t.get("draft_n_accepted")}


def workers_at_once(url, seeds, extra=None):
    """the same worker requests sent at the same moment; the time until the last one is done"""
    out = [None] * len(seeds)

    def go(i):
        try:
            out[i] = worker_request(url, seeds[i], extra=extra)
        except Exception as ex:
            out[i] = {"error": str(ex)[-200:]}

    th = [threading.Thread(target=go, args=(i,)) for i in range(len(seeds))]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    return {"wall": round(time.time() - t0, 2), "each": out}


def cmd_two_workers(args):
    """two Hermes subagents on Glimmer at the same time. With -np 1 the second waits for the first; with -np 2 (one shared
    KV pool, so no more memory) both are written in the same steps, and each weight read from memory serves both"""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    sysinfo = detect_system()
    say("\n[two-workers] checking the engine build has the current patches")
    bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    bin_dir = bld / "bin"
    env = lib_env(cfg)
    main_nv, _ = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg.get("cuda") and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    cur = read_start_glimmer()
    if not cur:
        die("no start-glimmer.sh to start from: run ./install.sh glimmer-tune first")
    gmodel = Path(cur["model"])
    if not gmodel.is_file():
        gmodel, _ = get_glimmer(args, work)
    stop_ollama()
    genv = dict(env, **cur["env"])
    nv_uuid = main_nv["uuid"] if main_nv else None
    idle = card_mem(nv_uuid)
    base = set_opt(cur["argv"], "-lv", "4")
    extra = {"reasoning_effort": "medium"}
    two = set_opt(base, "-np", "2") + (["-kvu"] if "-kvu" not in base else [])
    setups = [("one", "start-glimmer.sh as it is: one worker at a time", base),
              ("two", "two workers at once, one shared 256K context pool", two)]
    if "--spec-draft-n-max" in base:
        setups.append(("two-draft3", "two workers at once, drafting 3 ahead (8 tokens a step for both, the kernels' sweet spot)",
                       set_opt(two, "--spec-draft-n-max", "3")))
    say(f"\n[two-workers] Glimmer from start-glimmer.sh, each worker gets ~3,000 tokens of its own context and writes {TWO_TOKENS} tokens")
    rows = []
    for name, desc, argv in setups:
        say(f"\n  -- {name}: {desc}")
        r = {"name": name, "desc": desc, "argv": argv}
        lf = logs / f"two-{name}.log"
        try:
            with Server(bin_dir, gmodel, argv, genv, lf) as s:
                up = card_mem(nv_uuid)
                worker_request(s.url, 90, prefix_words=200, n=64, extra=extra)  # warm up
                r["alone"] = [worker_request(s.url, 100 + i, extra=extra) for i in range(2)]
                r["pair"] = workers_at_once(s.url, [200, 201], extra=extra)
                if name != "one":
                    r["pair2"] = workers_at_once(s.url, [300, 301], extra=extra)
            txt = lf.read_text(errors="replace")
            m = re.search(r"failed to initialize speculative decoding context: (.*)", txt)
            if m and "--spec-type" in argv:
                raise RuntimeError(f"drafting didn't start: {m.group(1).strip()}")
            bad = [e for p in ("pair", "pair2") for e in (r.get(p) or {}).get("each", []) if not e or e.get("error")]
            if bad:
                raise RuntimeError(f"a worker request failed: {bad[0].get('error') if bad[0] else 'no answer'}")
            host = (log_facts(lf).get("mib_by_buffer") or {}).get("Vulkan_Host", 0)  # pinned host buffers count as GTT, not as a spill
            gtt = up.get("radeon_gtt", 0) - idle.get("radeon_gtt", 0) - host
            r["radeon_used"] = round(up["radeon"]) if "radeon" in up else None
            r["spill_risk"] = gtt > 512 or (up.get("radeon") or 0) > RADEON_SAFE_MIB
            r["alone_wall"] = round(sum(x["wall"] for x in r["alone"]) / 2, 2)
            walls = [r["pair"]["wall"]] + ([r["pair2"]["wall"]] if r.get("pair2") else [])
            r["pair_wall"] = round(sum(walls) / len(walls), 2)
            r["pair_noise"] = round(abs(walls[0] - walls[1]), 2) if len(walls) == 2 else None
            r["ok"] = True
            say(f"     one worker alone {r['alone_wall']} s; two at once {r['pair_wall']} s until both are done "
                f"(each {', '.join(str(e['tps']) for e in r['pair']['each'])} tok/s); Radeon {r['radeon_used']} MiB"
                + (" (full: doesn't count)" if r["spill_risk"] else ""))
        except Exception as ex:
            r["ok"] = False
            r["error"] = str(ex)[-1500:]
            say(f"     FAILED: {str(ex)[-300:]}")
        rows.append(r)
    one = rows[0]
    if not one.get("ok"):
        die("start-glimmer.sh's setup didn't start, see the log above")
    good = [r for r in rows[1:] if r.get("ok") and not r.get("spill_risk")]
    best = min(good, key=lambda r: r["pair_wall"]) if good else None
    checked = None
    if best and best["pair_wall"] < one["pair_wall"] * 0.85:
        say(f"\n[two-workers] tool calls with {best['name']}, to be sure two slots don't change the answers")
        try:
            with Server(bin_dir, gmodel, best["argv"], genv, logs / f"two-{best['name']}-tools.log") as s:
                checked = tool_call_check(s.url, dict(WORKER_THINKING, **extra))
        except Exception as ex:
            say(f"     tool check failed: {str(ex)[-200:]}")
    wrote = None
    if best and checked and best["pair_wall"] < one["pair_wall"] * 0.85 and best["alone_wall"] < one["alone_wall"] * 1.05:
        sg = (ROOT / "start-glimmer.sh").read_text()
        new = [l for l in sg.splitlines()]
        at = next((i for i, l in enumerate(new) if l.startswith("exec ")), None)
        if at is not None:
            line = new[at]
            line = re.sub(r"(\s-np\s+)\d+", r"\g<1>2", line) if re.search(r"\s-np\s+\d+", line) else line + " -np 2"
            if " -kvu" not in line:
                line += " -kvu"
            if best["name"] == "two-draft3":
                line = re.sub(r"(--spec-draft-n-max\s+)\d+", r"\g<1>3", line)
            new[at] = line
            wrote = ROOT / "start-glimmer-two.sh"
            wrote.write_text("\n".join(new) + "\n")
            wrote.chmod(0o755)
    L = ["# Two Glimmer workers at once", "", f"Date: {time.strftime('%Y-%m-%d %H:%M')}. start-glimmer.sh as it is, then with two "
         f"slots. Each worker request has ~3,000 tokens of its own context and the worker task, thinking on, and writes exactly "
         f"{TWO_TOKENS} tokens (end of text ignored), so a longer or shorter think doesn't count. Two at once = both sent at the "
         "same moment, timed until the last is done. With one slot the second waits for the first.", "",
         "| Setup | One worker alone | Two at once, until both are done | Each worker's speed with two at once | Radeon MiB in use |",
         "|---|---|---|---|---|"]
    for r in rows:
        if r.get("ok"):
            each = ", ".join(f"{e['tps']}" for e in r["pair"]["each"])
            L.append(f"| {r['name']}: {r['desc']} | {r['alone_wall']} s | {r['pair_wall']} s"
                     + (f" (runs differed {r['pair_noise']} s)" if r.get("pair_noise") is not None else "")
                     + f" | {each} tok/s | {r.get('radeon_used')}{' full' if r.get('spill_risk') else ''} |")
        else:
            L.append(f"| {r['name']}: {r['desc']} | did not run: {' '.join(str(r.get('error', '')).split())[-120:].replace('|', '/')} | | | |")
    L.append("")
    if checked:
        L.append(f"Tool calls right with {best['name']}: {checked.get('score', '?')} of {checked.get('of', '?')}.")
    if wrote:
        L.append(f"Two at once took {one['pair_wall']} -> {best['pair_wall']} s with {best['name']}, and one worker alone "
                 f"{one['alone_wall']} -> {best['alone_wall']} s. It is in **start-glimmer-two.sh**; start-glimmer.sh is unchanged. "
                 "The two workers share one 256K context pool, so their contexts together can't pass 256K.")
    else:
        L.append("No start-glimmer-two.sh: two slots weren't 15% faster for two workers at once, made one worker alone more "
                 "than 5% slower, filled the Radeon, or the tool check didn't run.")
    report = ROOT / "two-workers-results.md"
    report.write_text("\n".join(L) + "\n")
    say(f"\n  Report: {report}\nDone. Send two-workers-results.md back.")


def restart_engine():
    """restart duo-engine.service, if it runs, and wait until it answers"""
    if shutil.which("systemctl"):
        st = subprocess.run(["systemctl", "--user", "is-active", "duo-engine.service"], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True).stdout.strip()
        if st == "active":
            say("Restarting duo-engine.service so it loads the model now (about a minute).")
            run(["systemctl", "--user", "restart", "duo-engine.service"])
            for _ in range(180):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                        if r.status == 200:
                            say(f"The engine is up on port {PORT}.")
                            break
                except (urllib.error.URLError, OSError, ConnectionError):
                    pass
                time.sleep(2)
            else:
                say("The engine didn't answer within 6 minutes: journalctl --user -u duo-engine -n 50 shows why.")
        else:
            say("duo-engine.service isn't running. Start it with: systemctl --user start duo-engine.service")


GLIMMER_WRAPPER = "# duo-engine: Hermes runs Glimmer"


def cmd_use(args, which):
    """which model start-engine.sh (and so duo-engine.service, Hermes' port) runs: glimmer or qwen. The Qwen script is kept
    as start-engine-qwen.sh, and start-engine.sh runs start-glimmer.sh, so later Glimmer tuning carries over"""
    se, sq, sg = ROOT / "start-engine.sh", ROOT / "start-engine-qwen.sh", ROOT / "start-glimmer.sh"
    now_glimmer = se.exists() and GLIMMER_WRAPPER in se.read_text(errors="replace")
    if which == "glimmer":
        if not sg.exists():
            die("no start-glimmer.sh yet: run ./install.sh glimmer-tune first")
        if now_glimmer:
            say("start-engine.sh already runs Glimmer.")
        else:
            if se.exists():
                shutil.copy2(se, sq)
            se.write_text("#!/usr/bin/env bash\n# glimmer: Glimmer 1.5 30B on both cards, as start-glimmer.sh sets it up\n"
                          f"{GLIMMER_WRAPPER}. The Qwen setup is start-engine-qwen.sh; ./install.sh use-qwen goes back.\n"
                          'exec "$(dirname "$(readlink -f "$0")")/start-glimmer.sh" "$@"\n')
            se.chmod(0o755)
            say("start-engine.sh now runs Glimmer (start-glimmer.sh). The Qwen setup is kept as start-engine-qwen.sh.")
    else:
        if not now_glimmer:
            say("start-engine.sh already runs Qwen.")
        elif not sq.exists():
            die("no start-engine-qwen.sh to go back to: run ./install.sh to make a Qwen start-engine.sh")
        else:
            shutil.copy2(sq, se)
            say("start-engine.sh runs Qwen again (from start-engine-qwen.sh).")
    restart_engine()


LIVE_RE = {
    "start": re.compile(r"task (\d+) \| processing task"),
    "prompt": re.compile(r"task (\d+) \| prompt eval time = +([\d.]+) ms / +(\d+) tokens"),
    "gen": re.compile(r"task (\d+) \| +eval time = +([\d.]+) ms / +(\d+) tokens"),
    "draft": re.compile(r"task (\d+) \| draft acceptance = [\d.]+ \( *(\d+) accepted / +(\d+) generated\), mean len = +([\d.]+)"),
    "stop": re.compile(r"task (\d+) \| stop processing: n_tokens = (\d+)"),
    "ckpt": re.compile(r"task (\d+) \| duo checkpoint: \d+ of \d+ at \d+ tokens, ([\d.]+) MiB"),
}


def live_row(t):
    """one finished request: when, how much of the prompt was new or reused, read time, written tokens and speed"""
    total = t.get("n_ctx", 0)
    new, gen = t.get("prompt_n", 0), t.get("gen_n", 0)
    reused = max(0, total - gen - new)
    rs, ws = t.get("prompt_ms", 0) / 1000, t.get("gen_ms", 0) / 1000
    flags = []
    if new > 5000 and reused < new:
        flags.append("COLD READ")
    if gen > 4000:
        flags.append("LONG OUTPUT")
    if t.get("queued"):
        flags.append("WAITED")
    if t.get("idle") is not None and t["idle"] >= 3:
        flags.append(f"engine idle {t['idle']:.0f} s before it")
    if t.get("ckpts"):
        flags.append(f"{t['ckpts']} restart point{'s' if t['ckpts'] > 1 else ''} saved, {t['ckpt_mib']:.0f} MiB each")
    return (f"{t.get('when', '?'):>8}  prompt {new + reused:>7,} ({reused:>7,} reused, {new:>6,} new)  read {rs:6.1f} s  "
            f"wrote {gen:>6,} in {ws:6.1f} s ({gen / ws if ws else 0:5.1f} tok/s"
            + (f", {t['mean_len']:.2f} kept/check" if t.get("mean_len") else "") + f")  total {rs + ws:6.1f} s  " + " ".join(flags))


def cmd_live(args):
    """every request the engine serves, from its journal: what was reused, what was read, what was written and how fast.
    Shows where a live Hermes job's time goes, and flags full re-reads, very long outputs and requests that waited"""
    unit = "duo-engine.service"
    cmd = ["journalctl", "--user", "-u", unit, "-o", "short-iso-precise", "--no-pager"]
    cmd += ["--since", args.since] if args.since else ["-f", "-n", "0"]
    say(f"Requests served by {unit}" + (f" since {args.since}" if args.since else " from now on (Ctrl+C to stop)") + ":")
    say("  WAITED = a different chat that started the moment the request before it ended, so it likely queued behind it")
    tasks, last_end, last_ctx = {}, None, 0
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        for line in p.stdout:
            ts = line.split(" ", 1)[0]
            try:
                from datetime import datetime
                when = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            except ValueError:
                when = None
            rm = re.search(r"duo reuse: the new prompt matches the held one for (\d+) tokens, (\d+) reused", line)
            if rm:
                print(f"  new request matches the held prompt for its first {int(rm.group(1)):,} tokens", flush=True)
            dm = re.search(r"\| task -?\d+ \| (old|new): \.\.\. (.*)$", line)
            if dm:
                print(f"  prompt differs here, {'held  ' if dm.group(1) == 'old' else 'new   '}: ...{dm.group(2)[:220]}", flush=True)
            if "cache_reuse is not supported" in line or "cache reuse is not supported" in line:
                print("  note: the engine says --cache-reuse can't work here: " + line.split(": ", 1)[-1].strip()[-160:], flush=True)
            for kind, rx in LIVE_RE.items():
                m = rx.search(line)
                if not m:
                    continue
                t = tasks.setdefault(m.group(1), {})
                if kind == "start":
                    t["when"] = when.strftime("%H:%M:%S") if when else "?"
                    t["right_after"] = bool(when and last_end and (when - last_end).total_seconds() < 1.0)
                    t["idle"] = (when - last_end).total_seconds() if when and last_end else None
                elif kind == "prompt":
                    t["prompt_ms"], t["prompt_n"] = float(m.group(2)), int(m.group(3))
                elif kind == "gen":
                    t["gen_ms"], t["gen_n"] = float(m.group(2)), int(m.group(3))
                elif kind == "draft":
                    t["mean_len"] = float(m.group(4))
                elif kind == "ckpt":
                    t["ckpts"] = t.get("ckpts", 0) + 1
                    t["ckpt_mib"] = float(m.group(2))
                elif kind == "stop":
                    t["n_ctx"] = int(m.group(2))
                    # an agent sends its next turn the moment a tool returns, so right after the last request isn't
                    # waiting when it carries on the same chat; it is when it starts another (little reused)
                    reused = t["n_ctx"] - t.get("gen_n", 0) - t.get("prompt_n", 0)
                    t["queued"] = t.get("right_after") and reused < 0.5 * (last_ctx or 1)
                    if "gen_n" in t:
                        last_ctx = t["n_ctx"]
                        print(live_row(t), flush=True)
                        last_end = when
                        tasks.pop(m.group(1), None)
                break
    except KeyboardInterrupt:
        pass
    finally:
        p.terminate()



def cmd_cache_reuse(args):
    """--cache-reuse N in start-glimmer.sh: when a new chat's prompt differs from the one the engine holds only in a few
    places (a date, a task id), the matching stretches after the difference are shifted into place instead of read again.
    0 takes it out"""
    sg = ROOT / "start-glimmer.sh"
    if not sg.exists():
        die("no start-glimmer.sh yet: run ./install.sh glimmer-tune first")
    n = args.n
    if n < 0:
        die("give 0 (off) or a chunk size such as 256")
    lines = sg.read_text().splitlines()
    at = next((i for i, l in enumerate(lines) if l.startswith("exec ")), None)
    if at is None:
        die("start-glimmer.sh has no exec line")
    line = re.sub(r"\s--cache-reuse\s+\d+", "", lines[at])
    if n:
        line = line.replace(" --host ", f" --cache-reuse {n} --host ", 1) if " --host " in line else line + f" --cache-reuse {n}"
    lines[at] = line
    sg.write_text("\n".join(lines) + "\n")
    say(f"start-glimmer.sh: --cache-reuse {n}" if n else "start-glimmer.sh: --cache-reuse taken out")
    restart_engine()


def cmd_ideas(args):
    """the three cheap tests from ideas/README.md, one after the other: tighter weights (reads the Glimmer file), the cost
    of wide checks (asks the running engine), and copy drafting replayed on Hermes' saved jobs. Read-only."""
    sg = read_start_glimmer()
    model = args.glimmer_model or (sg or {}).get("model")
    d = ROOT / "ideas"
    py = sys.executable or "python3"
    out = ROOT / "ideas-results.md"
    parts = []
    say("1/3 Tighter weights: measuring how compressible Glimmer's stored bits are (a minute or two)")
    if model and Path(model).exists():
        run([py, str(d / "weight_entropy.py"), "--model", model, "--out", str(ROOT / "ideas-entropy-results.md")])
        parts.append(ROOT / "ideas-entropy-results.md")
    else:
        say("  skipped: no Glimmer GGUF found in start-glimmer.sh (pass --glimmer-model PATH)")
    say("")
    say(f"2/3 Wide checks: timing the engine on port {PORT} reading 1 to 128 new tokens at once (a few minutes; waits while Hermes is busy)")
    wide = run([py, str(d / "wide_check.py"), "--url", f"http://127.0.0.1:{PORT}", "--out", str(ROOT / "ideas-wide-results.md")], cwd=str(ROOT))
    if (ROOT / "ideas-wide-results.md").exists():
        parts.append(ROOT / "ideas-wide-results.md")
    say("")
    say("3/3 Copy drafting: replaying Hermes' saved jobs (~/.hermes) through a simulated copy drafter")
    cmd = [py, str(d / "copy_probe.py"), "--url", f"http://127.0.0.1:{PORT}", "--out", str(ROOT / "ideas-copy-results.md")]
    if (ROOT / "widecheck.json").exists():
        cmd += ["--cost-file", str(ROOT / "widecheck.json")]
    for p_ in (args.hermes_dir or []):
        cmd += ["--path", p_]
    rc, _ = run(cmd, cwd=str(ROOT))
    if rc:
        say("  If Hermes runs on another computer (the micro PC), run the same test there against this engine:")
        say("    curl -fsSLO https://raw.githubusercontent.com/ethanbanker/duo-engine/main/ideas/copy_probe.py")
        say(f"    python3 copy_probe.py --url http://<this desktop's address>:{PORT}")
        say("  and send me the ideas-copy-results.md it writes.")
    if (ROOT / "ideas-copy-results.md").exists():
        parts.append(ROOT / "ideas-copy-results.md")
    out.write_text("\n\n".join(p_.read_text() for p_ in parts))
    say("")
    say(f"All three in {out.name}. Send me that file.")


# ---------------------------------------------------------------- glimmer-baseline: Ethan's five-hypothesis plan

AGENT_FILES = {
    "calc.py": ("def average(values):\n"
                "    total = 0\n"
                "    for v in values:\n"
                "        total += v\n"
                "    return total // len(values)\n\n"
                "def median(values):\n"
                "    s = sorted(values)\n"
                "    return s[len(s) // 2]\n"),
    "test_calc.py": ("from calc import average, median\n\n"
                     "assert average([1, 2]) == 1.5\n"
                     "assert average([]) == 0\n"
                     "assert median([3, 1, 2]) == 2\n"
                     "assert median([4, 1, 3, 2]) == 2.5\n"
                     "print('all tests pass')\n"),
}
AGENT_TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file in the project",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Replace a file's whole content",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                                                     "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "run_tests", "description": "Run test_calc.py and return its output",
                                      "parameters": {"type": "object", "properties": {}}}},
]
AGENT_TASK = ("The tests in test_calc.py fail. Find and fix the bugs in calc.py (do not change the tests). Use the tools: "
              "read the files, write the fixed calc.py, and run the tests. When they pass, say DONE.")


def agent_task(url, extra=None, max_steps=8):
    """a small coding loop with real tool calls: the model reads, fixes and tests a file; the tests run in a temporary
    folder (python -E -s: -I also drops the script's own folder, so `from calc import` failed in every Dec 21 run) and a 20 s limit. Counts model calls, broken tool calls and the whole time"""
    import tempfile
    files = dict(AGENT_FILES)
    msgs = [{"role": "system", "content": "You are a coding agent. Use the tools to work; keep answers short."},
            {"role": "user", "content": AGENT_TASK}]
    t0 = time.time()
    steps = bad = written = 0
    passed = False
    trace = []  # what each step did, so a failed run says why
    for _ in range(max_steps):
        body = {"model": "local", "messages": msgs, "tools": AGENT_TOOLS, "temperature": 0, "max_tokens": 3072}
        body.update(extra or {})
        try:
            r = post(url + "/v1/chat/completions", body)
        except Exception as e:
            return {"ok": False, "error": str(e)[:300], "steps": steps, "seconds": round(time.time() - t0, 1), "trace": trace}
        steps += 1
        written += (r.get("usage") or {}).get("completion_tokens") or 0
        msg = (r.get("choices") or [{}])[0].get("message") or {}
        calls = msg.get("tool_calls") or []
        msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls} if calls else
                    {"role": "assistant", "content": msg.get("content") or ""})
        trace.append({"step": steps, "finish": (r.get("choices") or [{}])[0].get("finish_reason"),
                      "calls": [(c.get("function") or {}).get("name") for c in calls], "said": (msg.get("content") or "")[:160]})
        if not calls:
            if passed and "DONE" in (msg.get("content") or "").upper():
                break
            msgs.append({"role": "user", "content": "Keep going with the tools until the tests pass, then say DONE."})
            continue
        for c in calls:
            fn = c.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                bad += 1
                out = "error: the arguments were not valid JSON"
                args = None
            if args is not None:
                name = fn.get("name")
                if name == "read_file":
                    out = files.get(str(args.get("path", "")).lstrip("./"), "error: no such file")
                elif name == "write_file" and args.get("path", "").lstrip("./") == "calc.py" and isinstance(args.get("content"), str):
                    files["calc.py"] = args["content"]
                    out = "written"
                elif name == "write_file":
                    out = "error: only calc.py may be changed"
                elif name == "run_tests":
                    with tempfile.TemporaryDirectory() as d:
                        for k, v in files.items():
                            Path(d, k).write_text(v)
                        try:
                            p = subprocess.run([sys.executable or "python3", "-E", "-s", "test_calc.py"], cwd=d, capture_output=True,
                                               text=True, timeout=20)
                            out = (p.stdout + p.stderr)[-1500:] or "(no output)"
                            passed = p.returncode == 0 and "all tests pass" in p.stdout
                        except subprocess.TimeoutExpired:
                            out = "error: the tests took over 20 s"
                else:
                    bad += 1
                    out = f"error: no tool named {name}"
            msgs.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": out})
            trace[-1].setdefault("results", []).append(str(out)[:160])
    return {"ok": passed, "steps": steps, "bad_calls": bad, "seconds": round(time.time() - t0, 1), "written": written,
            "trace": trace}


SPEC_FLAGS = ("--spec-type", "-md", "--model-draft", "--spec-draft-model", "--spec-draft-n-max", "--spec-draft-n-min",
              "--spec-draft-p-min", "-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft", "--spec-draft-ngl", "-devd",
              "--device-draft", "--spec-draft-device", "-cd", "--ctx-size-draft", "-ctkd", "-ctvd")
DRAFT_PLACE = ("-devd", "--device-draft", "--spec-draft-device", "-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft", "--spec-draft-ngl")


def no_spec(argv):
    a = list(argv)
    for f in SPEC_FLAGS:
        while f in a:
            a = drop_opt(a, f)
    return a


def one_card(argv, dev, ctx):
    """everything on one card: the layer split, other devices and overrides taken out, --fit fills the card and puts
    whatever doesn't fit in system RAM"""
    a = list(argv)
    for f in ("-ts", "--tensor-split", "-sm", "--split-mode", "--device", "-dev", "-ngl", "--n-gpu-layers", "--fit",
              "--fit-target", "-ot", "--override-tensor", "-c", "--ctx-size", "-mg", "--main-gpu"):
        while f in a:
            a = drop_opt(a, f)
    a += ["--device", dev, "--fit", "on", "-c", str(ctx)]
    if "--spec-type" in a:
        for f in DRAFT_PLACE:
            while f in a:
                a = drop_opt(a, f)
        a += ["-devd", dev, "-ngld", "999"]
    return a


def gap_timing(txt):
    rows = [(float(a), float(b), float(c)) for a, b, c in
            re.findall(r"duo gap timing: \d+ decodes, in decode ([\d.]+) ms avg, cards idle between decodes ([\d.]+) ms avg over \d+ gaps, idle share ([\d.]+)%", txt)]
    if len(rows) > 2:
        rows = rows[1:]
    if not rows:
        return {}
    n = len(rows)
    return {"decode_ms": round(sum(r[0] for r in rows) / n, 2), "gap_ms": round(sum(r[1] for r in rows) / n, 3),
            "idle_pct": round(sum(r[2] for r in rows) / n, 1)}


def kv_split(txt):
    """the target model's KV memory: global-attention layers and sliding-window layers, in MiB"""
    out = {}
    m = re.search(r"creating non-SWA KV cache, size = (\d+) cells.*?llama_kv_cache: size = +([\d.]+) MiB \( *\d+ cells, +(\d+) layers", txt, re.S)
    if m:
        out["global_cells"], out["global_mib"], out["global_layers"] = int(m.group(1)), float(m.group(2)), int(m.group(3))
    m = re.search(r"creating +SWA KV cache, size = (\d+) cells.*?llama_kv_cache: size = +([\d.]+) MiB \( *\d+ cells, +(\d+) layers", txt, re.S)
    if m:
        out["swa_cells"], out["swa_mib"], out["swa_layers"] = int(m.group(1)), float(m.group(2)), int(m.group(3))
    return out


def mean_len(txt):
    v = [float(x) for x in re.findall(r"draft acceptance = [\d.]+ \( *\d+ accepted / *\d+ generated\), mean len = +([\d.]+)", txt)]
    return round(sum(v) / len(v), 2) if v else None


def cmd_glimmer_baseline(args):
    """Ethan's five-hypothesis plan for Glimmer 1.5 on one consumer card (ideas/GLIMMER-PLAN.md): the baseline table,
    with the drafter on and off, on both cards and on the Radeon alone, the drafter on the CPU (H4), and the
    sliding-window KV memory at 8K, 16K and 32K (H3)"""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    sysinfo = detect_system()
    bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    bin_dir = bld / "bin"
    env = lib_env(cfg)
    main_nv, _ = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg.get("cuda") and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    cur = read_start_glimmer()
    if not cur:
        die("no start-glimmer.sh to start from: run ./install.sh glimmer-tune first")
    gmodel = Path(cur["model"])
    stop_ollama()
    amd, nv_cuda, nv_vk = pick_devices(list_devices(bin_dir, env)[0])
    if not amd:
        die("the Radeon isn't visible to the engine")
    genv = dict(env, **cur["env"], DUO_GAP_TIMING="32")
    gextra = dict(WORKER_THINKING, reasoning_effort="medium")
    base = set_opt(cur["argv"], "-lv", "4")
    ctx1 = args.ctx if args.ctx != 131072 else 32768
    plan = [
        ("duo-dflash", "both cards, DFlash-2 on (start-glimmer.sh now)", base),
        ("duo-plain", "both cards, no drafter", no_spec(base)),
        ("one-dflash", f"Radeon alone, {ctx1 // 1024}K context, DFlash-2 on the Radeon", one_card(base, amd["id"], ctx1)),
        ("one-plain", f"Radeon alone, {ctx1 // 1024}K context, no drafter", one_card(no_spec(base), amd["id"], ctx1)),
        ("one-dflash-n8", f"Radeon alone, {ctx1 // 1024}K context, DFlash-2 drafting 8 ahead (H1 block size)",
         set_opt(one_card(base, amd["id"], ctx1), "--spec-draft-n-max", "8")),
        ("one-cpudraft", f"Radeon alone, {ctx1 // 1024}K context, DFlash-2 on the CPU (H4)",
         set_opt(set_opt(one_card(base, amd["id"], ctx1), "-ngld", "0"), "-devd", "none")),
    ]
    rows = []
    for name, desc, argv in plan:
        r = quick_probe(name, desc, argv, genv, bin_dir, gmodel, logs, args.scale, amd["id"], extra=gextra, prefix="base",
                        while_up=lambda: card_mem(main_nv["uuid"] if main_nv else None))
        if r.get("ok"):
            try:
                with Server(bin_dir, gmodel, argv, genv, logs / f"base-{name}-agent.log") as s:
                    r["tools"] = tool_call_check(s.url, gextra)
                    r["agent"] = [agent_task(s.url, gextra) for _ in range(2)]
                txt = (logs / f"base-{name}.log").read_text(errors="replace") + (logs / f"base-{name}-agent.log").read_text(errors="replace")
                r["gap"] = gap_timing(txt)
                r["kv"] = kv_split(txt)
                r["mean_len"] = mean_len(txt)
                r["offloaded"] = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", txt)[:1]
            except Exception as e:
                r["agent_error"] = str(e)[-300:]
            say(f"     tools {r.get('tools', {}).get('score')}/{r.get('tools', {}).get('of')}; agent "
                + ", ".join(f"{a.get('seconds')} s {'passed' if a.get('ok') else 'failed'} in {a.get('steps')} steps" for a in r.get("agent", []))
                + f"; idle gap {r.get('gap', {}).get('gap_ms')} ms ({r.get('gap', {}).get('idle_pct')}% of the time); kept per check {r.get('mean_len')}")
        rows.append(r)
    # H3: what the sliding-window layers' KV costs as the context grows (load only)
    kv_rows = []
    for c in (8192, 16384, 32768, 131072):
        name = f"kv-{c // 1024}k"
        log = logs / f"base-{name}.log"
        try:
            with Server(bin_dir, gmodel, one_card(no_spec(base), amd["id"], c), genv, log):
                pass
            kv_rows.append(dict(kv_split(log.read_text(errors="replace")), ctx=c))
        except Exception as e:
            kv_rows.append({"ctx": c, "error": str(e)[-200:]})
    (work / "glimmer-baseline.json").write_text(json.dumps({"rows": rows, "kv": kv_rows}, indent=1, default=str))
    L = ["# Glimmer 1.5 baseline for the five-hypothesis plan", "", f"Model: {gmodel.name}. Thinking on, as the worker runs. "
         "tok/s is writing speed with thinking on; kept per check is the drafted tokens kept plus the model's own, per check; "
         "idle gap is how long the cards wait between one decode and the next; the 5-step task is a real read, fix and test loop, "
         "two runs.", "",
         "| Experiment | GPU | tok/s (thinking) | tok/s (JSON) | kept per check | idle gap | Radeon / 1080 Ti MiB | tool calls right | coding task |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r.get("ok"):
            L.append(f"| {r['name']} | {r['desc']} | failed: {str(r.get('error', ''))[:80]} | | | | | | |")
            continue
        mb = r.get("mib_by_buffer") or {}
        nvmib = mb.get(nv_cuda["id"]) if nv_cuda else None
        ag = r.get("agent") or []
        agt = "; ".join(f"{a.get('seconds')} s, {'passed' if a.get('ok') else 'failed'}" for a in ag)
        gp = r.get("gap") or {}
        L.append(f"| {r['name']} | {r['desc']} | {(r.get('think') or {}).get('tps')} | {(r.get('json') or {}).get('tps')} | "
                 f"{r.get('mean_len') or '-'} | {gp.get('gap_ms', '?')} ms ({gp.get('idle_pct', '?')}%) | {mb.get(amd['id'], '?')} / {nvmib or '-'} | "
                 f"{(r.get('tools') or {}).get('score')}/{(r.get('tools') or {}).get('of')} | {agt} |")
    L += ["", "## H3: KV memory by layer type, Radeon alone, no drafter", "",
          "| context | global layers | global KV | sliding-window layers | sliding-window KV |", "|---|---|---|---|---|"]
    for k in kv_rows:
        if k.get("error"):
            L.append(f"| {k['ctx'] // 1024}K | failed to load | | | |")
        else:
            L.append(f"| {k['ctx'] // 1024}K | {k.get('global_layers')} | {k.get('global_mib')} MiB | {k.get('swa_layers')} | "
                     f"{k.get('swa_mib')} MiB ({k.get('swa_cells')} cells) |")
    out = ROOT / "glimmer-baseline-results.md"
    out.write_text("\n".join(L) + "\n")
    say("\n" + "\n".join(L))
    say(f"\nWrote {out.name}. Send me that file.")


# ---- check-cost: what a drafter check of n positions costs on each card, and patch 0014's wider mat-vec on the Radeon ----

# ggml type ids (ggml.h) for the names test-backend-ops uses
GGML_TYPE_NAMES = {0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1", 8: "q8_0", 9: "q8_1", 10: "q2_K",
                   11: "q3_K", 12: "q4_K", 13: "q5_K", 14: "q6_K", 15: "q8_K", 16: "iq2_xxs", 17: "iq2_xs", 18: "iq3_xxs",
                   19: "iq1_s", 20: "iq4_nl", 21: "iq3_s", 22: "iq2_s", 23: "iq4_xs", 29: "iq1_m", 30: "bf16", 39: "mxfp4"}


def gguf_tensors(path):
    """(name, type name, dims) of every tensor in a GGUF file, read from its header only"""
    with open(path, "rb") as f:
        def rd(fmt):
            n = struct.calcsize(fmt)
            return struct.unpack("<" + fmt, f.read(n))
        def rstr():
            (n,) = rd("Q")
            return f.read(n).decode("utf-8", "replace")
        scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        def skip(t):
            if t in scalar:
                f.seek(struct.calcsize(scalar[t]), 1)
            elif t == 8:
                (n,) = rd("Q")
                f.seek(n, 1)
            elif t == 9:
                (et,) = rd("I")
                (n,) = rd("Q")
                if et in scalar:
                    f.seek(struct.calcsize(scalar[et]) * n, 1)
                else:
                    for _ in range(n):
                        skip(et)
            else:
                raise ValueError(f"unknown GGUF value type {t}")
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        (ver,) = rd("I")
        nt, nkv = rd("QQ")
        for _ in range(nkv):
            rstr()
            (t,) = rd("I")
            skip(t)
        out = []
        for _ in range(nt):
            name = rstr()
            (nd,) = rd("I")
            dims = rd("Q" * nd)
            (t,) = rd("I")
            rd("Q")
            out.append((name, GGML_TYPE_NAMES.get(t, f"type{t}"), list(dims)))
        return out


def matmul_shapes(path):
    """{(type, rows, cols): count} of the weights one token's pass multiplies by (2-D layer weights and the output head)"""
    shapes = {}
    names = set()
    ts = gguf_tensors(path)
    for name, t, dims in ts:
        names.add(name)
    for name, t, dims in ts:
        if len(dims) != 2 or t in ("f32",):
            continue
        if not (name.startswith("blk.") or name == "output.weight"):
            continue
        k, m = dims[0], dims[1]
        shapes[(t, m, k)] = shapes.get((t, m, k), 0) + 1
    if "output.weight" not in names:
        for name, t, dims in ts:
            if name == "token_embd.weight" and len(dims) == 2:
                shapes[(t, dims[1], dims[0])] = shapes.get((t, dims[1], dims[0]), 0) + 1
    return shapes



def perf_rows(out):
    """{(type, m, n, k): us} from test-backend-ops perf output, the fastest run of each shape"""
    best = {}
    for t, m, n, k, us in re.findall(r"MUL_MAT\(type_a=(\w+),type_b=f32,m=(\d+),n=(\d+),k=(\d+),[^)]*\):\s+\d+ runs -\s+([\d.]+) us/run", out):
        key = (t, int(m), int(n), int(k))
        if key not in best or float(us) < best[key]:
            best[key] = float(us)
    return best


def cmd_check_cost(args):
    """why a drafter check costs twice a written token, and whether the Radeon can check 9-16 positions in one read
    of the weights (patch 0014, DUO_VK_MMV_COLS=16). Times every weight shape Glimmer multiplies by, at 1-16
    positions, on each card; checks the wide kernel against the CPU; then runs Glimmer with drafting 4, 6, 8 and 12."""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    sysinfo = detect_system()
    bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    bin_dir = bld / "bin"
    env = lib_env(cfg)
    nvcc = find_nvcc() if cfg.get("cuda") else None
    benv = dict(env)
    if nvcc:
        benv["PATH"] = str(Path(nvcc[0]).parent) + os.pathsep + benv.get("PATH", "")
    tb = test_ops(work, bld, benv, args.jobs, logs)
    # the kernel test reads the model's shapes from DUO_MMV_SHAPES (patch 0014): make sure this build has that
    say("\n  bringing the kernel test up to date")
    rc, _ = run(["cmake", "--build", bld, "-j", str(args.jobs), "--target", "test-backend-ops"], env=benv, log=logs / "build-tests.log")
    if rc != 0:
        die(f"couldn't build test-backend-ops, see {logs / 'build-tests.log'}")
    main_nv, _ = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg.get("cuda") and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    cur = read_start_glimmer()
    if not cur:
        die("no start-glimmer.sh to start from: run ./install.sh glimmer-tune first")
    gmodel = Path(cur["model"])
    shapes = matmul_shapes(gmodel)
    if not shapes:
        die(f"couldn't read the weight shapes from {gmodel}")
    say(f"\n[check-cost] {gmodel.name}: {sum(shapes.values())} weights in {len(shapes)} shapes")
    for (t, m, k), c in sorted(shapes.items(), key=lambda x: -x[1]):
        say(f"     {c:4d} x {t:6s} {m} x {k}")
    stop_ollama()
    amd, nv_cuda, nv_vk = pick_devices(list_devices(bin_dir, env)[0])
    if not amd:
        die("the Radeon isn't visible to the engine")
    spec = ",".join(f"{t}:{m}:{k}" for (t, m, k) in shapes)
    tnames = sorted({t for (t, _, _) in shapes})
    ms = sorted({m for (_, m, _) in shapes})
    ks = sorted({k for (_, _, k) in shapes})
    pat_for = lambda ns: (f"type_a=({'|'.join(tnames)}),type_b=f32,m=({'|'.join(map(str, ms))}),n=({'|'.join(map(str, ns))}),"
                          f"k=({'|'.join(map(str, ks))}),bs=\\[1,1\\],nr=\\[1,1\\]")
    kenv = kernel_env(work)
    all_n = list(range(1, 17))

    # 1. the wide kernel against the CPU, at the sizes that change paths
    say("\n[check-cost] patch 0014 on the Radeon against the CPU (9-16 positions now go to the one-read kernel)")
    cns = [1, 5, 8, 9, 12, 16]
    cenv = dict(env, **kenv, DUO_MMV_SHAPES=spec, DUO_MMV_NS=",".join(map(str, cns)), DUO_VK_MMV_COLS="16")
    rc, out = run([tb, "test", "-o", "MUL_MAT", "-b", amd["id"], "-p", pat_for(cns)], env=cenv, capture=True)
    (logs / "check-cost-correct.log").write_text(out)
    n_ok = len(re.findall(r"MUL_MAT\(.*\):\s.*OK", out))
    n_bad = len(re.findall(r"MUL_MAT\(.*\):\s.*FAIL", out))
    wide_ok = n_ok > 0 and n_bad == 0
    # patch 0018's shared-activation kernel, at each workgroup shape the timing below tries
    shared_ok = {}
    for sg, rows in ((4, 4), (8, 4), (4, 8), (8, 2), (2, 4)):
        e = dict(cenv, DUO_VK_WIDE="2", DUO_VK_WIDE_SG=str(sg), DUO_VK_WIDE_ROWS=str(rows))
        rc, out = run([tb, "test", "-o", "MUL_MAT", "-b", amd["id"], "-p", pat_for(cns)], env=e, capture=True)
        (logs / f"check-cost-correct-shared-{sg}x{rows}.log").write_text(out)
        ok = len(re.findall(r"MUL_MAT\(.*\):\s.*OK", out))
        bad = len(re.findall(r"MUL_MAT\(.*\):\s.*FAIL", out))
        shared_ok[f"shared-{sg}x{rows}"] = ok > 0 and bad == 0
        n_ok += ok
        n_bad += bad
        say(f"     patch 0018, {sg} subgroups x {rows} rows: {ok} match the CPU, {bad} don't")
    say(f"     {n_ok} shapes match the CPU, {n_bad} don't" + ("" if wide_ok else f": the wide kernel stays off. See {logs / 'check-cost-correct.log'}"))

    # 2. time every shape at 1-16 positions: stock, wide, and wide with fewer q4_K rows per workgroup
    variants = [("stock", "llama.cpp's kernels (one-read up to 8 positions)", {}, all_n)]
    if wide_ok:
        variants += [("wide", "patch 0014: one read for up to 16 positions", {"DUO_VK_MMV_COLS": "16"}, all_n[8:]),
                     ("wide-rows1", "wide, 1 q4_K row per workgroup", {"DUO_VK_MMV_COLS": "16", "DUO_VK_Q4K_ROWSN": "1"}, all_n[1:]),
                     ("wide-rows4", "wide, 4 q4_K rows per workgroup", {"DUO_VK_MMV_COLS": "16", "DUO_VK_Q4K_ROWSN": "4"}, all_n[1:]),
                     ("wide-q6dot", "wide, q6_K on the integer dot path too", {"DUO_VK_MMV_COLS": "16", "DUO_VK_MMVQ_Q6": "1"}, all_n[1:])]
        # patch 0018: each subgroup its own rows, the positions' activations shared through shared memory
        for sg, rows in ((4, 4), (8, 4), (4, 8), (8, 2), (2, 4)):
            variants.append((f"shared-{sg}x{rows}", f"patch 0018, {sg} subgroups x {rows} rows share the activations",
                             {"DUO_VK_MMV_COLS": "16", "DUO_VK_WIDE": "2", "DUO_VK_WIDE_SG": str(sg), "DUO_VK_WIDE_ROWS": str(rows)},
                             all_n[1:]))
    cards = [(amd, "amd", "7800 XT", variants)]
    if nv_cuda:
        cards.append((nv_cuda, "nvidia", "1080 Ti", [("stock", "the engine's 1080 Ti kernels", {}, all_n)]))
    table = {}  # (card, variant) -> {n: ms for the whole model}
    raw = []
    for dev, kind, label, vs in cards:
        for vname, vdesc, venv, ns in vs:
            if vname.startswith("shared-") and not shared_ok.get(vname):
                continue
            say(f"\n[check-cost] {label}, {vdesc}: every shape at {ns[0]}-{ns[-1]} positions")
            e = dict(env, **kenv, **venv, DUO_MMV_SHAPES=spec, DUO_MMV_NS=",".join(map(str, ns)))
            rc, out = run([tb, "perf", "-o", "MUL_MAT", "-b", dev["id"], "-p", pat_for(ns)], env=e, capture=True)
            (logs / f"check-cost-{kind}-{vname}.log").write_text(out)
            best = perf_rows(out)
            per_n = {}
            for n in ns:
                tot, miss = 0.0, 0
                for (t, m, k), c in shapes.items():
                    us = best.get((t, m, n, k))
                    if us is None:
                        miss += 1
                        continue
                    tot += c * us
                    raw.append({"card": label, "variant": vname, "type": t, "m": m, "k": k, "n": n, "us": us})
                if miss == 0:
                    per_n[n] = round(tot / 1000, 2)
            table[(label, vname)] = per_n
            if per_n:
                one = per_n.get(1) or table.get((label, "stock"), {}).get(1)
                say("     " + "  ".join(f"n{n} {v} ms" + (f" ({v / one:.2f}x)" if one else "") for n, v in per_n.items()))
            else:
                say(f"     no results; see {logs / f'check-cost-{kind}-{vname}.log'}")

    # 3. the whole engine: drafting 4 (now), 6, 8 and 12 ahead, with and without the wide kernel
    genv = dict(env, **cur["env"], DUO_GAP_TIMING="32")
    gextra = dict(WORKER_THINKING, reasoning_effort="medium")
    base = set_opt(cur["argv"], "-lv", "4")
    # Dec 21's run already measured drafting 6, 8 and 12 with llama.cpp's kernels and patch 0014: here only today's
    # setup, patch 0014 at drafting 8 for reference, and patch 0018
    plan = [("d4", "drafting 4 (start-glimmer.sh now)", base, {})]
    if wide_ok:
        plan.append(("d8-wide", "drafting 8, patch 0014 on the Radeon", set_opt(base, "--spec-draft-n-max", "8"), {"DUO_VK_MMV_COLS": "16"}))
    # the fastest shared-activation shape over 5-16 positions, against today's kernel at drafting 4 and wider
    shared = {v: t for (lab, v), t in table.items() if lab == "7800 XT" and v.startswith("shared-") and all(n in t for n in range(5, 17))}
    best_shared = min(shared, key=lambda v: sum(shared[v][n] for n in range(5, 17))) if shared else None
    if best_shared:
        sg, rows = best_shared.split("-")[1].split("x")
        senv = {"DUO_VK_MMV_COLS": "16", "DUO_VK_WIDE": "2", "DUO_VK_WIDE_SG": sg, "DUO_VK_WIDE_ROWS": rows}
        plan += [("d4-shared", f"drafting 4, patch 0018 ({best_shared})", base, senv),
                 ("d8-shared", f"drafting 8, patch 0018 ({best_shared})", set_opt(base, "--spec-draft-n-max", "8"), senv),
                 ("d12-shared-p3", f"drafting up to 12, cut under 0.3 sure, patch 0018 ({best_shared})",
                  set_opt(set_opt(base, "--spec-draft-n-max", "12"), "--spec-draft-p-min", "0.3"), senv)]
    plan.append(("d4-again", "drafting 4 (start-glimmer.sh) again, for the noise", base, {}))
    rows = []
    for name, desc, argv, venv in ([] if args.kernels_only else plan):
        r = quick_probe(name, desc, argv, dict(genv, **venv), bin_dir, gmodel, logs, args.scale, amd["id"], extra=gextra,
                        prefix="cost", while_up=lambda: card_mem(main_nv["uuid"] if main_nv else None))
        if r.get("ok"):
            try:
                with Server(bin_dir, gmodel, argv, dict(genv, **venv), logs / f"cost-{name}-agent.log") as s_:
                    r["tools"] = tool_call_check(s_.url, gextra)
                    r["agent"] = agent_task(s_.url, gextra)
            except Exception as e:
                r["agent_error"] = str(e)[-300:]
            txt = (logs / f"cost-{name}.log").read_text(errors="replace")
            r["mean_len"] = mean_len(txt)
            r["gap"] = gap_timing(txt)
            th = (r.get("think") or {}).get("tps")
            if th and r["mean_len"]:
                r["check_ms"] = round(1000 * r["mean_len"] / th, 1)
            say(f"     kept per check {r['mean_len']}; one check about {r.get('check_ms')} ms")
        rows.append(r)

    tps = lambda r: (r.get("think") or {}).get("tps") or 0
    ref = [r for r in rows if r["name"] in ("d4", "d4-again") and r.get("ok")]
    win = None
    if len(ref) == 2:
        bar = max(tps(r) for r in ref) * 1.05
        cand = [r for r in rows if r["name"] not in ("d4", "d4-again") and r.get("ok") and tps(r) >= bar
                and (r.get("tools") or {}).get("score", 0) >= max((x.get("tools") or {}).get("score", 0) for x in ref)]
        if cand:
            win = max(cand, key=tps)
    if win:
        shutil.copy2(ROOT / "start-glimmer.sh", ROOT / "start-glimmer-before-cost.sh")
        venv = dict(next(v for n, _, _, v in plan if n == win["name"]))
        write_glimmer_start({"name": win["name"], "desc": win["desc"], "argv": win["argv"], "env": dict(cur["env"], **venv)},
                            bin_dir, gmodel, cfg)
        save_kernel_choice(work, {}, ())
    (work / "check-cost.json").write_text(json.dumps({"shapes": [[t, m, k, c] for (t, m, k), c in shapes.items()],
                                                      "table": {f"{a}|{b}": v for (a, b), v in table.items()},
                                                      "raw": raw, "rows": rows, "wide_ok": wide_ok}, indent=1, default=str))
    L = ["# What a drafter check costs", "", f"Model: {gmodel.name}, {sum(shapes.values())} weights. Each row is every weight "
         "multiplied once, at n positions, on one card as if it held the whole model (ms), and how that compares to one "
         "position. A check of 4 drafted tokens is 5 positions.", "",
         "| card, kernels | " + " | ".join(f"n={n}" for n in all_n) + " |", "|---|" + "---|" * len(all_n)]
    for (label, vname), per_n in table.items():
        one = per_n.get(1) or table.get((label, "stock"), {}).get(1)
        L.append(f"| {label}, {vname} | " + " | ".join((f"{per_n[n]} ({per_n[n] / one:.2f}x)" if one else str(per_n[n])) if n in per_n else ""
                                                   for n in all_n) + " |")
    L += ["", f"Patches 0014 and 0018 against the CPU: {n_ok} shape checks match, {n_bad} don't.", ""]
    if rows:
        L += ["## Glimmer, both cards, thinking on", "", "| setting | tok/s (thinking) | tok/s (JSON) | kept per check | one check | tool calls | coding task |",
              "|---|---|---|---|---|---|---|"]
        for r in rows:
            if not r.get("ok"):
                L.append(f"| {r['desc']} | failed: {str(r.get('error', ''))[:80]} | | | | | |")
                continue
            L.append(f"| {r['desc']} | {(r.get('think') or {}).get('tps')} | {(r.get('json') or {}).get('tps')} | {r.get('mean_len')} | "
                     f"{r.get('check_ms')} ms | {(r.get('tools') or {}).get('score', '-')}/{(r.get('tools') or {}).get('of', '-')} | "
                     + (f"{r['agent'].get('seconds')} s, {'passed' if r['agent'].get('ok') else 'failed'} in {r['agent'].get('steps')} steps"
                        if r.get("agent") else str(r.get("agent_error", ""))[:60]) + " |")
    if rows:
        L += ["", (f"start-glimmer.sh now runs **{win['desc']}**. The old one is start-glimmer-before-cost.sh." if win else
                   "Nothing beat drafting 4 by 5% on both of its runs, so start-glimmer.sh is unchanged.")]
    out = ROOT / "check-cost-results.md"
    out.write_text("\n".join(L) + "\n")
    say("\n" + "\n".join(L))
    say(f"\nWrote {out.name}. Send me that file.")


def check_timing(txt):
    """patch 0015's per-context decode times: {context name: {n tokens: [decodes, total ms]}}, prompt chunks left out"""
    out = {}
    for name, body in re.findall(r"duo check timing: context \d+ \(([^)]*)\):(.*)", txt):
        d = out.setdefault(name.strip(), {})
        for inj, n, c, ms in re.findall(r"(inject )?n=(\d+): (\d+) x ([\d.]+) ms", body):
            n, c, ms = int(n), int(c), float(ms)
            if n >= 64:
                continue
            if inj:
                n += 100  # the drafter taking in the big model's features (patch 0015), apart from its drafting decode
            e = d.setdefault(n, [0, 0.0])
            e[0] += c
            e[1] += c * ms
    return out


def split_check(txt):
    """one drafter check split into its pieces: the big model's decode, the drafter's decodes, and the time between decodes"""
    ct = check_timing(txt)
    if not ct:
        return {}
    layers = lambda name: int((re.search(r"(\d+) layers", name) or [0, 0])[1])
    big = max(ct, key=layers)
    drafters = [k for k in ct if k != big]
    # the big model's decodes of 2-32 tokens are checks; the first decodes of a reply (prompt tails, 100-270 ms each)
    # land there too, so the per-check time also comes from the most common check size alone
    checks = {n: v for n, v in ct[big].items() if 2 <= n <= 32}
    n_checks = sum(v[0] for v in checks.values())
    one = ct[big].get(1, [0, 0.0])
    r = {"big": big, "drafter": ", ".join(drafters), "checks": n_checks, "single": one[0],
         "single_ms": round(one[1] / one[0], 2) if one[0] else None,
         "by_n": {n: round(v[1] / v[0], 2) for n, v in sorted(ct[big].items()) if v[0] and n <= 32}}
    if n_checks:
        r["positions"] = round(sum(n * v[0] for n, v in checks.items()) / n_checks, 2)
        r["big_ms"] = round(sum(v[1] for v in checks.values()) / n_checks, 2)
        dc = sum(v[0] for k in drafters for n, v in ct[k].items())
        dm = sum(v[1] for k in drafters for n, v in ct[k].items())
        r["draft_calls"] = round(dc / n_checks, 2)
        r["draft_ms"] = round(dm / n_checks, 2)
        im = sum(v[1] for k in drafters for n, v in ct[k].items() if n >= 100)
        if im:
            r["inject_ms"] = round(im / n_checks, 2)
            r["drafting_ms"] = round((dm - im) / n_checks, 2)
        g = gap_timing(txt)
        if g.get("gap_ms") is not None:
            r["between_ms"] = round(g["gap_ms"] * (1 + dc / n_checks), 2)
        r["total_ms"] = round(r["big_ms"] + r["draft_ms"] + r.get("between_ms", 0), 2)
        top = max(checks, key=lambda n: checks[n][0])
        r["full_n"] = top
        r["full_ms"] = round(checks[top][1] / checks[top][0], 2)
    return r


def cmd_check_time(args):
    """where one drafter check's time goes, at drafting 4, 6 and 8: the big model's decode, the drafter's decodes, and
    the time between decodes (sampling, drafting bookkeeping, the server), from patch 0015's timer"""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    sysinfo = detect_system()
    bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    bin_dir = bld / "bin"
    env = lib_env(cfg)
    main_nv, _ = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg.get("cuda") and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    cur = read_start_glimmer()
    if not cur:
        die("no start-glimmer.sh to start from: run ./install.sh glimmer-tune first")
    gmodel = Path(cur["model"])
    stop_ollama()
    amd, nv_cuda, nv_vk = pick_devices(list_devices(bin_dir, env)[0])
    if not amd:
        die("the Radeon isn't visible to the engine")
    genv = dict(env, **cur["env"], DUO_GAP_TIMING="32")
    gextra = dict(WORKER_THINKING, reasoning_effort="medium")
    base = set_opt(cur["argv"], "-lv", "4")
    plan = [("plain", "no drafter", no_spec(base), {}),
            ("d4", "drafting 4 (start-glimmer.sh now)", base, {}),
            ("d6", "drafting 6", set_opt(base, "--spec-draft-n-max", "6"), {}),
            ("d8-wide", "drafting 8, patch 0014 on the Radeon", set_opt(base, "--spec-draft-n-max", "8"), {"DUO_VK_MMV_COLS": "16"})]
    rows = []
    for name, desc, argv, venv in plan:
        r = quick_probe(name, desc, argv, dict(genv, **venv), bin_dir, gmodel, logs, args.scale, amd["id"], extra=gextra,
                        prefix="ctime", while_up=lambda: card_mem(main_nv["uuid"] if main_nv else None))
        if r.get("ok"):
            txt = (logs / f"ctime-{name}.log").read_text(errors="replace")
            r["split"] = split_check(txt)
            r["mean_len"] = mean_len(txt)
            sp = r["split"]
            say(f"     big model {sp.get('big_ms')} ms for {sp.get('positions')} positions, drafter {sp.get('draft_ms')} ms in "
                f"{sp.get('draft_calls')} calls, between decodes {sp.get('between_ms')} ms; one token alone {sp.get('single_ms')} ms")
        rows.append(r)
    (work / "check-time.json").write_text(json.dumps({"rows": rows}, indent=1, default=str))
    L = ["# Where one drafter check's time goes", "", f"Model: {gmodel.name}, both cards, thinking on. Times are per check, "
         "averaged over the probe's requests. Between decodes is sampling, the drafting bookkeeping and the server.", "",
         "| setting | tok/s (thinking) | kept per check | positions checked | big model | drafter (calls) | between decodes | total | one token alone |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r.get("ok"):
            L.append(f"| {r['desc']} | failed: {str(r.get('error', ''))[:80]} | | | | | | | |")
            continue
        sp = r.get("split") or {}
        L.append(f"| {r['desc']} | {(r.get('think') or {}).get('tps')} | {r.get('mean_len') or '-'} | {sp.get('positions', '-')} | "
                 f"{sp.get('big_ms', '-')} ms | {sp.get('draft_ms', '-')} ms ({sp.get('draft_calls', '-')}) | {sp.get('between_ms', '-')} ms | "
                 f"{sp.get('total_ms', '-')} ms | {sp.get('single_ms', '-')} ms |")
    L += ["", "Big model's decode time by tokens per decode:", ""]
    for r in rows:
        sp = r.get("split") or {}
        if sp.get("by_n"):
            L.append(f"- {r['desc']}: " + ", ".join(f"{n}: {ms} ms" for n, ms in sp["by_n"].items()))
    out = ROOT / "check-time-results.md"
    out.write_text("\n".join(L) + "\n")
    say("\n" + "\n".join(L))
    say(f"\nWrote {out.name}. start-glimmer.sh is unchanged. Send me that file.")


# (subgroups of 32, rows per subgroup) for patch 0020. 4x64 is left out on purpose: it needs 56 KiB of shared
# memory (8 activations + 32 weights + 16 results), past what RDNA3 workgroups usually get, and a pipeline that
# can't be made can abort the whole test process instead of falling back. 2x32 (20 KiB) takes its place.
CM_SHAPES = ((4, 32), (4, 16), (2, 32), (2, 64), (1, 32))


def cm_shape_ok(rc, out, shapes, cns):
    """did one matrix-core workgroup shape really run, and match the CPU everywhere it should? Pipelines being
    made isn't proof: routing or an earlier gate can send the work to stock kernels, which also match the CPU,
    and then the timing rows measure stock kernels under a matrix-core label. So require patch 0021's dispatch
    line, a clean exit, no FAIL, and an OK for every (type, shape, positions) that was asked for."""
    if rc != 0 or "matrix-core check dispatched" not in out:
        return False
    if re.search(r"MUL_MAT\(.*\):\s.*FAIL", out):
        return False
    got = {(t, int(m), int(n), int(k)) for t, m, n, k in
           re.findall(r"MUL_MAT\(type_a=(\w+),type_b=f32,m=(\d+),n=(\d+),k=(\d+),[^)]*\):\s.*OK", out)}
    want = {(t, m, n, k) for (t, m, k) in shapes for n in cns}
    return want <= got


def cm_best_shape(table):
    """the matrix-core shape to run Glimmer with: fastest at the check sizes the plan actually uses (5, 9, 13 and
    16 positions for drafting 4, 8, 12 and 15), not fastest summed over every size, which a shape that's slow
    at drafting 4 but fast at 16 would win while handicapping the depths most likely to be kept"""
    cms = {v: t for (lab, v), t in table.items() if lab == "7800 XT" and v.startswith("cm-")
           and all(n in t for n in (5, 9, 13, 16))}
    return min(cms, key=lambda v: sum(cms[v][n] for n in (5, 9, 13, 16))) if cms else None


def cmd_check_cm(args):
    """patch 0020: does the Radeon's matrix-core check make 16 positions cost about what 1 does? Checks the kernel
    against the CPU at each workgroup shape, times every Glimmer weight shape at 1-16 positions against today's kernels,
    then runs Glimmer drafting 4, 8, 12 and 15 with it. Switches start-glimmer.sh only on a 5% win over both of
    today's runs with no fewer tool calls."""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    sysinfo = detect_system()
    bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    bin_dir = bld / "bin"
    env = lib_env(cfg)
    nvcc = find_nvcc() if cfg.get("cuda") else None
    benv = dict(env)
    if nvcc:
        benv["PATH"] = str(Path(nvcc[0]).parent) + os.pathsep + benv.get("PATH", "")
    tb = test_ops(work, bld, benv, args.jobs, logs)
    say("\n  bringing the kernel test up to date")
    rc, _ = run(["cmake", "--build", bld, "-j", str(args.jobs), "--target", "test-backend-ops"], env=benv, log=logs / "build-tests.log")
    if rc != 0:
        die(f"couldn't build test-backend-ops, see {logs / 'build-tests.log'}")
    main_nv, _ = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg.get("cuda") and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    cur = read_start_glimmer()
    if not cur:
        die("no start-glimmer.sh to start from: run ./install.sh glimmer-tune first")
    # a rerun after a matrix-core win (or a shell with these exported) would make the "today" baseline run the
    # matrix-core kernel too, mislabelling every comparison; each variant below sets what it needs explicitly
    scrubbed = [k for k in list(env) + list(cur["env"]) if k.startswith(("DUO_VK_CM", "DUO_VK_WIDE")) or k == "DUO_VK_MMV_COLS"]
    for k in set(scrubbed):
        env.pop(k, None)
        cur["env"].pop(k, None)
    if scrubbed:
        say(f"\n[check-cm] ignoring {', '.join(sorted(set(scrubbed)))} from the shell/start script for this run, "
            "so the baseline is really today's kernels")
    gmodel = Path(cur["model"])
    all_shapes = matmul_shapes(gmodel)
    shapes = {k: v for k, v in all_shapes.items() if k[0] in ("q4_K", "q5_K", "q6_K")}
    other = {k: v for k, v in all_shapes.items() if k not in shapes}
    other_bytes = {}
    for (t, m, k), c in other.items():
        other_bytes[t] = other_bytes.get(t, 0) + c * m * k * BPW.get(t, 4.5) / 8
    if not shapes:
        die(f"couldn't read the weight shapes from {gmodel}")
    say(f"\n[check-cm] {gmodel.name}: {sum(shapes.values())} q4_K, q5_K and q6_K weights in {len(shapes)} shapes"
        + (f" ({sum(other.values())} other weights stay on today's kernels: " +
           ", ".join(f"{t} {b / 2**30:.2f} GiB" for t, b in sorted(other_bytes.items())) + ")" if other else ""))
    stop_ollama()
    amd, nv_cuda, nv_vk = pick_devices(list_devices(bin_dir, env)[0])
    if not amd:
        die("the Radeon isn't visible to the engine")
    spec = ",".join(f"{t}:{m}:{k}" for (t, m, k) in shapes)
    tnames = sorted({t for (t, _, _) in shapes})
    ms = sorted({m for (_, m, _) in shapes})
    ks = sorted({k for (_, _, k) in shapes})
    pat_for = lambda ns: (f"type_a=({'|'.join(tnames)}),type_b=f32,m=({'|'.join(map(str, ms))}),n=({'|'.join(map(str, ns))}),"
                          f"k=({'|'.join(map(str, ks))}),bs=\\[1,1\\],nr=\\[1,1\\]")
    kenv = kernel_env(work)
    all_n = list(range(1, 17))
    cm_env = lambda sg, rows: {"DUO_VK_MMV_COLS": "16", "DUO_VK_CM": "2", "DUO_VK_CM_SG": str(sg), "DUO_VK_CM_ROWS": str(rows)}

    # 1. the matrix-core check against the CPU, at each workgroup shape
    say("\n[check-cm] patch 0020 on the Radeon against the CPU")
    cns = [2, 5, 8, 9, 12, 13, 16]  # 13 is drafting 12's check size
    cm_ok, made, n_ok, n_bad = {}, False, 0, 0
    for sg, rows in CM_SHAPES:
        e = dict(env, **kenv, **cm_env(sg, rows), DUO_MMV_SHAPES=spec, DUO_MMV_NS=",".join(map(str, cns)))
        rc, out = run([tb, "test", "-o", "MUL_MAT", "-b", amd["id"], "-p", pat_for(cns)], env=e, capture=True)
        (logs / f"check-cm-correct-{sg}x{rows}.log").write_text(out)
        made = made or "matrix-core check pipelines made" in out
        ok = len(re.findall(r"MUL_MAT\(.*\):\s.*OK", out))
        bad = len(re.findall(r"MUL_MAT\(.*\):\s.*FAIL", out))
        cm_ok[(sg, rows)] = cm_shape_ok(rc, out, shapes, cns)
        n_ok, n_bad = n_ok + ok, n_bad + bad
        say(f"     {sg} subgroups x {rows} rows: {ok} match the CPU, {bad} don't"
            + ("" if cm_ok[(sg, rows)] else f" (not counted: exit {rc}, "
               + ("no dispatch line, so the matrix-core kernel may never have run" if "matrix-core check dispatched" not in out
                  else "not every shape reported OK") + ")"))
    if not made:
        say(f"     the Radeon's driver didn't offer 16x16x16 matrix cores in waves of 32, so patch 0020 never ran. See {logs}/check-cm-correct-4x32.log")

    # 2. time every shape at 1-16 positions: today's kernels (patch 0014 above 8) and each correct matrix-core shape
    variants = [("today", "today's kernels (patch 0014 for 9-16 positions)", {"DUO_VK_MMV_COLS": "16"}, all_n)]
    for (sg, rows), ok in cm_ok.items():
        if ok:
            variants.append((f"cm-{sg}x{rows}", f"patch 0020, {sg} subgroups x {rows} rows", cm_env(sg, rows), all_n[1:]))
    cards = [(amd, "amd", "7800 XT", variants)]
    if nv_cuda:
        cards.append((nv_cuda, "nvidia", "1080 Ti", [("today", "the engine's 1080 Ti kernels", {}, all_n)]))
    table = {}
    for dev, kind, label, vs in cards:
        for vname, vdesc, venv, ns in vs:
            say(f"\n[check-cm] {label}, {vdesc}: every shape at {ns[0]}-{ns[-1]} positions")
            e = dict(env, **kenv, **venv, DUO_MMV_SHAPES=spec, DUO_MMV_NS=",".join(map(str, ns)))
            rc, out = run([tb, "perf", "-o", "MUL_MAT", "-b", dev["id"], "-p", pat_for(ns)], env=e, capture=True)
            (logs / f"check-cm-{kind}-{vname}.log").write_text(out)
            best = perf_rows(out)
            per_n = {}
            for n in ns:
                tot, miss = 0.0, 0
                for (t, m, k), c in shapes.items():
                    us = best.get((t, m, n, k))
                    if us is None:
                        miss += 1
                        continue
                    tot += c * us
                if miss == 0:
                    per_n[n] = round(tot / 1000, 2)
            table[(label, vname)] = per_n
            one = table.get((label, "today"), {}).get(1)
            say("     " + ("  ".join(f"n{n} {v} ms" + (f" ({v / one:.2f}x)" if one else "") for n, v in per_n.items())
                           if per_n else f"no results; see {logs / f'check-cm-{kind}-{vname}.log'}"))

    # 3. Glimmer with the fastest correct shape over 5-16 positions
    best_cm = cm_best_shape(table)
    genv = dict(env, **cur["env"], DUO_GAP_TIMING="32")
    gextra = dict(WORKER_THINKING, reasoning_effort="medium")
    base = set_opt(cur["argv"], "-lv", "4")
    plan = [("d4", "drafting 4 (start-glimmer.sh now)", base, {})]
    if best_cm:
        sg, rows = best_cm.split("-")[1].split("x")
        venv = cm_env(sg, rows)
        for n in (4, 8, 12, 15):
            plan.append((f"d{n}-cm", f"drafting {n}, patch 0020 ({best_cm})", set_opt(base, "--spec-draft-n-max", str(n)), venv))
    plan.append(("d4-again", "drafting 4 (start-glimmer.sh) again, for the noise", base, {}))
    rows_ = []
    for name, desc, argv, venv in ([] if args.kernels_only or not best_cm else plan):
        r = quick_probe(name, desc, argv, dict(genv, **venv), bin_dir, gmodel, logs, args.scale, amd["id"], extra=gextra,
                        prefix="cm", while_up=lambda: card_mem(main_nv["uuid"] if main_nv else None))
        if r.get("ok"):
            try:
                with Server(bin_dir, gmodel, argv, dict(genv, **venv), logs / f"cm-{name}-agent.log") as s_:
                    r["tools"] = tool_call_check(s_.url, gextra)
                    r["agent"] = agent_task(s_.url, gextra)
            except Exception as e:
                r["agent_error"] = str(e)[-300:]
            txt = (logs / f"cm-{name}.log").read_text(errors="replace")
            r["mean_len"] = mean_len(txt)
            r["cm_dispatched"] = "matrix-core check dispatched" in txt
            r["split"] = split_check(txt)
            if name.endswith("-cm") and not r["cm_dispatched"]:
                say("     warning: no matrix-core dispatch line in this run's log, so it didn't run patch 0020")
            th = (r.get("think") or {}).get("tps")
            if th and r["mean_len"]:
                r["check_ms"] = round(1000 * r["mean_len"] / th, 1)
            say(f"     kept per check {r['mean_len']}; one check about {r.get('check_ms')} ms")
        rows_.append(r)

    tps = lambda r: (r.get("think") or {}).get("tps") or 0
    ref = [r for r in rows_ if r["name"] in ("d4", "d4-again") and r.get("ok")]
    win = None
    if ref:
        bar = max(tps(r) for r in ref) * 1.05
        cand = [r for r in rows_ if r["name"] not in ("d4", "d4-again") and r.get("ok") and r.get("cm_dispatched")
                and tps(r) >= bar
                and (r.get("tools") or {}).get("score", 0) >= max((x.get("tools") or {}).get("score", 0) for x in ref)
                and (r.get("agent") or {}).get("ok")]
        if cand:
            win = max(cand, key=tps)
    if win:
        if not (ROOT / "start-glimmer-before-cm.sh").exists():
            shutil.copy2(ROOT / "start-glimmer.sh", ROOT / "start-glimmer-before-cm.sh")
        venv = dict(next(v for n, _, _, v in plan if n == win["name"]))
        write_glimmer_start({"name": win["name"], "desc": win["desc"], "argv": win["argv"], "env": dict(cur["env"], **venv)},
                            bin_dir, gmodel, cfg)
    (work / "check-cm.json").write_text(json.dumps({"table": {f"{a}|{b}": v for (a, b), v in table.items()}, "rows": rows_,
                                                   "cm_ok": {f"{a}x{b}": v for (a, b), v in cm_ok.items()}}, indent=1, default=str))
    L = ["# The Radeon's matrix-core check (patch 0020)", "", f"Model: {gmodel.name}, its {sum(shapes.values())} q4_K, q5_K and q6_K "
         "weights. Each row is every one of those weights multiplied once at n positions, on one card as if it held them all (ms), "
         "and how that compares to one position today. A check of 15 drafted tokens is 16 positions.", "",
         "| card, kernels | " + " | ".join(f"n={n}" for n in all_n) + " |", "|---|" + "---|" * len(all_n)]
    for (label, vname), per_n in table.items():
        one = table.get((label, "today"), {}).get(1)
        L.append(f"| {label}, {vname} | " + " | ".join((f"{per_n[n]} ({per_n[n] / one:.2f}x)" if one else str(per_n[n])) if n in per_n else ""
                                                   for n in all_n) + " |")
    if other:
        L += ["", "Weights patch 0020 doesn't cover, still on today's kernels at every width: " +
              ", ".join(f"{t} {b / 2**30:.2f} GiB" for t, b in sorted(other_bytes.items())) +
              ". The table above is only the covered weights, so whole-check gains will be smaller than its ratios."]
    L += ["", f"Patch 0020 against the CPU: {n_ok} shape checks match, {n_bad} don't. A shape counts only with "
          "patch 0021's dispatch line, a clean exit, and an OK for every shape and width asked for." + ("" if made else
          " The driver didn't offer the matrix cores this kernel needs, so it never ran."), ""]
    if rows_:
        L += ["## Glimmer, both cards, thinking on", "", "| setting | tok/s (thinking) | tok/s (JSON) | kept per check | one check | tool calls | coding task |",
              "|---|---|---|---|---|---|---|"]
        for r in rows_:
            if not r.get("ok"):
                L.append(f"| {r['desc']} | failed: {str(r.get('error', ''))[:80]} | | | | | |")
                continue
            L.append(f"| {r['desc']} | {(r.get('think') or {}).get('tps')} | {(r.get('json') or {}).get('tps')} | {r.get('mean_len')} | "
                     f"{r.get('check_ms')} ms | {(r.get('tools') or {}).get('score', '-')}/{(r.get('tools') or {}).get('of', '-')} | "
                     + (f"{r['agent'].get('seconds')} s, {'passed' if r['agent'].get('ok') else 'failed'}" if r.get("agent")
                        else str(r.get("agent_error", ""))[:60]) + " |")
        for r in rows_:
            if r.get("ok") and r.get("split"):
                sp = r["split"]
                L.append(f"- {r['desc']}: big model {sp.get('full_ms')} ms, drafting {sp.get('drafting_ms')} ms, "
                         f"feature ingest {sp.get('inject_ms')} ms a check"
                         + ("" if r["name"] in ("d4", "d4-again") or r.get("cm_dispatched")
                            else " (no matrix-core dispatch line: this run did not use patch 0020)"))
        L += ["", (f"start-glimmer.sh now runs **{win['desc']}**. The old one is start-glimmer-before-cm.sh." if win else
                   "Nothing beat drafting 4 by 5% on both of its runs (with the matrix-core kernel proven dispatched), "
                   "so start-glimmer.sh is unchanged.")]
    elif not args.kernels_only:
        L += ["No matrix-core shape passed the CPU check with dispatch proven (see the per-shape lines above; "
              "a shape can match the CPU on stock kernels without the matrix-core kernel ever running), "
              "so Glimmer wasn't run with it and start-glimmer.sh is unchanged."]
    out = ROOT / "check-cm-results.md"
    out.write_text("\n".join(L) + "\n")
    say("\n" + "\n".join(L))
    say(f"\nWrote {out.name}. Send me that file.")


def opt_val(argv, flag):
    """the value after a flag in a llama-server argv, or None"""
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


def draft_census(path):
    """what the DFlash-2 draft file actually is: quant mix, layers, hidden and vocab size, whether it carries its own
    lm head, a reduced-vocab d2t map, and the selector tensors. Read from the GGUF headers only, no GPU and no server:
    the drafting call is about 11 ms of a 68 ms check, and which lever can shrink it (a smaller quant, kernel shapes
    for its weight type, draft-vocab) depends on these facts, which the repo never recorded."""
    path = Path(path)
    tensors = gguf_tensors(path)
    sizes = gguf_tensor_bytes(path)
    by_type, groups, shapes = {}, {}, {}
    layers, named = set(), {}
    for name, t, dims in tensors:
        b = sizes.get(name, 0)
        e = by_type.setdefault(t, {"count": 0, "bytes": 0})
        e["count"] += 1
        e["bytes"] += b
        m = re.match(r"blk\.(\d+)\.", name)
        if m:
            layers.add(int(m.group(1)))
            group = "layers"
        elif name.startswith("selector") or "selector" in name:
            group = "selector"
        elif name in ("token_embd.weight",):
            group = "embedding"
        elif name in ("output.weight",):
            group = "lm head"
        elif name.startswith("fc") or "ctx_mix" in name or name.endswith("output_norm.weight") and "enc" in name:
            group = "feature ingest (fc)"
        else:
            group = "other"
        groups[group] = groups.get(group, 0) + b
        if len(dims) == 2 and t != "f32":
            shapes[(t, dims[1], dims[0])] = shapes.get((t, dims[1], dims[0]), 0) + 1
        if name in ("token_embd.weight", "output.weight", "d2t") or "selector" in name:
            named[name] = {"type": t, "dims": dims, "bytes": b}
    total = sum(sizes.get(n, 0) for n, _, _ in tensors)
    dominant = max(by_type.items(), key=lambda kv: kv[1]["bytes"])[0] if by_type else None
    embd = named.get("token_embd.weight", {}).get("dims") or []
    return {"file": str(path), "name": path.name, "file_bytes": path.stat().st_size, "tensor_bytes": total,
            "n_tensors": len(tensors), "layers": len(layers), "by_type": by_type, "groups": groups,
            "shapes": [[t, m, k, c] for (t, m, k), c in sorted(shapes.items())],
            "named": named, "dominant_type": dominant,
            "hidden": embd[0] if len(embd) == 2 else None, "vocab": embd[1] if len(embd) == 2 else None,
            "has_output": "output.weight" in named, "has_d2t": "d2t" in named}


def census_lines(c):
    gib = lambda b: f"{b / 2**30:.2f} GiB"
    L = [f"Drafter: {c['name']} ({gib(c['file_bytes'])} on disk, {c['n_tensors']} tensors, {c['layers']} layers"
         + (f", hidden {c['hidden']}, vocab {c['vocab']:,}" if c["hidden"] else "") + ")",
         f"  dominant weight type: {c['dominant_type']}; own lm head: {'yes' if c['has_output'] else 'no (shares the big model head)'}"
         f"; reduced-vocab d2t map: {'yes' if c['has_d2t'] else 'no'}"]
    for t, e in sorted(c["by_type"].items(), key=lambda kv: -kv[1]["bytes"]):
        L.append(f"  {t:6s} {e['count']:4d} tensors, {gib(e['bytes'])}")
    for g, b in sorted(c["groups"].items(), key=lambda kv: -kv[1]):
        if b:
            L.append(f"  {g}: {gib(b)}")
    for name, e in sorted(c["named"].items()):
        L.append(f"  {name}: {e['type']} {e['dims']} ({gib(e['bytes'])})")
    return L


def draft_requant_targets(c):
    """smaller copies worth trying, from the drafter's dominant type. The big model verifies every guess, so a worse
    drafter can only cost kept tokens, never correctness; the tuner measures that trade. Empty when already tiny."""
    t = (c.get("dominant_type") or "").lower()
    if t in ("f32", "f16", "bf16", "q8_0", "q8_1"):
        return ["Q4_0", "Q4_K"]
    if t in ("q6_k", "q5_k", "q5_0", "q5_1"):
        return ["Q4_0", "Q3_K_M"]
    if t in ("q4_0", "q4_1", "q4_k"):
        return ["Q3_K_M", "Q2_K"]
    return []


def requant_draft(draft, quant, bin_dir, env, work):
    """a smaller copy of the drafter at the given quant, made with llama-quantize (built here if missing), or None"""
    draft = Path(draft)
    out = draft.with_name(re.sub(r"(?i)(bf16|f16|q8_0|q6_k|q5_k|q4_0|q4_k|q3_k_m|q2_k)", quant, draft.name)
                          if re.search(r"(?i)bf16|f16|q8_0|q6_k|q5_k|q4_0|q4_k|q3_k_m|q2_k", draft.name)
                          else draft.stem + f"-{quant}.gguf")
    if out == draft:
        return None
    if out.is_file() and out.stat().st_size > 1e6:
        say(f"  using the {quant} drafter made earlier: {out.name}")
        return out
    q = bin_dir / "llama-quantize"
    if not q.is_file():
        bld = bin_dir.parent
        say("  building llama-quantize (a few minutes at most, the engine itself is already built)")
        benv = dict(env)
        nvcc = find_nvcc()
        if nvcc:
            benv["PATH"] = str(Path(nvcc[0]).parent) + os.pathsep + benv.get("PATH", "")
        rc, _ = run(["cmake", "--build", str(bld), "-j", str(max(1, (os.cpu_count() or 4) - 2)), "--target", "llama-quantize"],
                    env=benv, log=work / "logs" / "build-quantize.log")
        if rc != 0 or not q.is_file():
            say(f"  couldn't build llama-quantize (see {work / 'logs' / 'build-quantize.log'}), so no smaller drafter is tested")
            return None
    say(f"  making a {quant} copy of the drafter: {out.name}")
    rc, _ = run([str(q), str(draft), str(out), quant], env=env, log=work / "logs" / f"quantize-draft-{quant}.log")
    if rc != 0 or not out.is_file():
        say(f"  the {quant} copy failed (see {work / 'logs' / f'quantize-draft-{quant}.log'})")
        out.unlink(missing_ok=True)
        return None
    return out


def glimmer_draft_path(args, cur):
    """the draft file start-glimmer.sh runs (-md), or --glimmer-draft when given"""
    given = getattr(args, "glimmer_draft", None)
    if given:
        return Path(given).expanduser()
    md = opt_val(cur["argv"], "-md") or opt_val(cur["argv"], "--model-draft")
    return Path(md).expanduser() if md else None


def cmd_draft_info(args):
    """what the Glimmer drafter file is, from its GGUF headers alone: quant, layers, hidden, vocab, head, d2t, selector.
    Seconds, read-only, no GPU: run this before draft-tune, whose levers depend on the answers."""
    work = Path(args.work).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    cur = read_start_glimmer()
    if not cur and not getattr(args, "glimmer_draft", None):
        die("no start-glimmer.sh to read the drafter from: run ./install.sh glimmer-tune first, or pass --glimmer-draft PATH")
    draft = glimmer_draft_path(args, cur or {"argv": []})
    if not draft or not draft.is_file():
        die(f"drafter not found: {draft} (pass --glimmer-draft PATH)")
    c = draft_census(draft)
    lines = census_lines(c)
    targets = draft_requant_targets(c)
    lines.append("  smaller copies draft-tune would try: " + (", ".join(targets) if targets else "none (already at the floor)"))
    if c["has_d2t"]:
        lines.append("  note: with a d2t map, patch 0004's DUO_DRAFT_VOCAB is a no-op for this drafter (it guards on !d2t)")
    say("\n".join(lines))
    (work / "draft-info.json").write_text(json.dumps(c, indent=1, default=str))
    out = ROOT / "draft-info-results.md"
    out.write_text("# The Glimmer drafter, from its file\n\n" + "\n".join(lines) + "\n\n"
                   "Next: `./install.sh draft-tune` measures smaller copies, placement and draft-vocab on full turns.\n")
    say(f"\nWrote {out.name}. Send me that file.")


def cmd_draft_tune(args):
    """shrink the drafter's 11 ms: census first, then smaller requantized copies, placement on one card, draft-vocab
    (patch 0004, with the log line as proof it took), and CUDA graphs on the 1080 Ti share. Each is probed against
    start-glimmer.sh run before and after (A/B/A); the best then runs full worker turns and replaces start-glimmer.sh
    only on a 2% win at fixed thinking length with no fewer tool calls. The big model verifies every guess, so a
    cheaper drafter can only lose kept tokens, which the report shows per setup."""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    sysinfo = detect_system()
    bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    bin_dir = bld / "bin"
    env = lib_env(cfg)
    main_nv, _ = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg.get("cuda") and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    cur = read_start_glimmer()
    if not cur:
        die("no start-glimmer.sh to start from: run ./install.sh glimmer-tune first")
    gmodel = Path(cur["model"])
    draft = glimmer_draft_path(args, cur)
    if not draft or not draft.is_file():
        die(f"drafter not found: {draft} (pass --glimmer-draft PATH)")
    census = draft_census(draft)
    say("\n[draft-tune] " + "\n[draft-tune] ".join(census_lines(census)))
    stop_ollama()
    amd, nv_cuda, nv_vk = pick_devices(list_devices(bin_dir, env)[0])
    if not amd:
        die("the Radeon isn't visible to the engine")
    nv = nv_cuda or nv_vk
    genv = dict(env, **cur["env"], DUO_GAP_TIMING="32")
    gextra = dict(WORKER_THINKING, reasoning_effort="medium")
    base = set_opt(cur["argv"], "-lv", "4")
    turns = 6 if args.quick else 8

    def probe(name, desc, argv, venv=None):
        r = quick_probe(name, desc, argv, dict(genv, **(venv or {})), bin_dir, gmodel, logs, args.scale, amd["id"],
                        extra=gextra, prefix="draft", while_up=lambda: card_mem(main_nv["uuid"] if main_nv else None))
        r["env_extra"] = venv or {}
        if r.get("ok"):
            txt = (logs / f"draft-{name}.log").read_text(errors="replace")
            r["mean_len"] = mean_len(txt)
            r["split"] = split_check(txt)
            r["draft_vocab_on"] = "duo draft vocab" in txt
            sp = r["split"]
            pp, th = (r.get("prompt") or {}).get("tps") or 0, (r.get("think") or {}).get("tps") or 0
            pr, js = (r.get("decode") or {}).get("tps") or 0, (r.get("json") or {}).get("tps") or 0
            mix = 2 / (1 / pr + 1 / js) if pr and js else (pr or js)
            # thinking held at one length for every setup, as glimmer-split compares them
            r["est_turn"] = round((2500 / pp if pp else 99) + (GLIMMER_THINK_TOKENS / th if th else 99)
                                  + (REPLY_TOKENS / mix if mix else 99), 2)
            say(f"     kept per check {r['mean_len']}; drafting {sp.get('drafting_ms')} ms, feature ingest "
                f"{sp.get('inject_ms')} ms, big model {sp.get('full_ms')} ms a check")
        return r

    rows = [probe("now", "start-glimmer.sh as it is", base)]
    if not rows[0].get("ok"):
        die("start-glimmer.sh's setup didn't start, see the log above")
    # 1. smaller copies of the drafter (the output stays exact; only kept tokens can fall)
    for quant in draft_requant_targets(census):
        smaller = requant_draft(draft, quant, bin_dir, env, work)
        if smaller:
            rows.append(probe(f"draft-{quant.lower()}", f"drafter requantized to {quant} ({smaller.stat().st_size / 2**30:.2f} GiB)",
                              set_opt(base, "-md", str(smaller))))
    # 2. placement: all of the drafter on one card. On the Radeon this slowed checks 2.6x on Dec 20 at every share,
    #    though drafting itself took the same time; rerun it at a 57% main share with memory recorded, so a Radeon
    #    spill to system RAM (the likely cause) can be told apart from a topology cost. Diagnostic only, never kept.
    if nv:
        rows.append(probe("draft-on-1080ti", f"whole drafter on the 1080 Ti ({nv['id']}), main model as now",
                          set_opt(set_opt(base, "-devd", nv["id"]), "-ngld", "999")))
    diag = drop_opt(drop_opt(base, "--fit"), "--fit-target")
    for flag, v in (("-ngl", "999"), ("-sm", "layer"), ("-ts", "57,43"), ("-ngld", "999"), ("-devd", amd["id"])):
        diag = set_opt(diag, flag, v)
    r = probe("draft-on-radeon-57", "diagnostic: whole drafter on the Radeon at a 57% main share (Dec 20: checks 2.6x slower)",
              diag)
    r["diagnostic"] = True
    rows.append(r)
    # 3. draft-vocab (patch 0004): the drafter scores only the most common tokens of the shared head. It is a no-op
    #    when the drafter carries a d2t map, and the log line is the proof either way, so a silent no-op can't win.
    if not census["has_d2t"]:
        for nv_ in (65536, 32768):
            if census["vocab"] and nv_ >= census["vocab"]:
                continue
            rows.append(probe(f"draft-vocab-{nv_ // 1024}k", f"drafter scores only the first {nv_:,} tokens of the shared head",
                              base, {"DUO_DRAFT_VOCAB": str(nv_)}))
    # 4. CUDA graphs on the 1080 Ti share (patch 0013): the drafter's small fixed-shape kernels are launch-heavy
    if nv_cuda:
        rows.append(probe("draft-cuda-graphs", "CUDA graphs on the 1080 Ti (patch 0013)", base,
                          {"DUO_CUDA_GRAPHS_OLD": "1"}))
    rows.append(probe("now-again", "start-glimmer.sh again, for the noise", base))

    ref = [r for r in rows if r["name"] in ("now", "now-again") and r.get("ok")]
    bar = min(r["est_turn"] for r in ref) * 0.98
    cand = [r for r in rows if r["name"] not in ("now", "now-again") and not r.get("diagnostic") and r.get("ok")
            and r["est_turn"] <= bar
            and not (r["name"].startswith("draft-vocab") and not r.get("draft_vocab_on"))]
    best = min(cand, key=lambda r: r["est_turn"]) if cand else None
    full, win = [], None
    if best:
        say(f"\n[draft-tune] full worker turns: start-glimmer.sh now against {best['name']}")
        for r in (ref[0], best):
            full.append(worker_measure(r["name"], r["desc"], r["argv"], gmodel, dict(genv, **r.get("env_extra", {})),
                                       gextra, bin_dir, logs, turns, args.scale, prefix="draft"))
        f0, f1 = full
        if (f0.get("ok") and f1.get("ok") and f1["turn_fixed"] < f0["turn_fixed"] * 0.98
                and (f1.get("tools") or {}).get("score", 0) >= (f0.get("tools") or {}).get("score", 0)):
            win = dict(f1, env=dict(cur["env"], **best.get("env_extra", {})))
            shutil.copy2(ROOT / "start-glimmer.sh", ROOT / "start-glimmer-before-draft.sh")
            write_glimmer_start(win, bin_dir, gmodel, cfg)
    (work / "draft-tune.json").write_text(json.dumps({"census": census, "rows": rows, "full": full}, indent=1, default=str))
    L = ["# Shrinking the drafter's 11 ms", "", f"Model: {gmodel.name}. " + " ".join(census_lines(census)[:2]),
         "Estimated turn = reading 2,500 new tokens, plus thinking held at "
         f"{GLIMMER_THINK_TOKENS} tokens, plus a {REPLY_TOKENS}-token answer. Kept per check and the drafting time come "
         "from patch 0015's timer. The big model verifies every guess, so a cheaper drafter can only lose kept tokens.",
         "", "| setup | estimated turn | thinking tok/s | kept per check | drafting | feature ingest | big model a check | Radeon MiB |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r.get("ok"):
            L.append(f"| {r['desc']} | failed: {' '.join(str(r.get('error', '')).split())[-100:].replace('|', '/')} | | | | | | |")
            continue
        sp = r.get("split") or {}
        L.append(f"| {r['desc']} | {r['est_turn']} s | {(r.get('think') or {}).get('tps')} | {r.get('mean_len')} | "
                 f"{sp.get('drafting_ms')} ms | {sp.get('inject_ms')} ms | {sp.get('full_ms')} ms | "
                 f"{(r.get('mib_by_buffer') or {}).get(amd['id'], '?')} |")
    if any(r["name"].startswith("draft-vocab") for r in rows):
        on = [r["name"] for r in rows if r.get("draft_vocab_on")]
        L += ["", "Draft-vocab log line seen in: " + (", ".join(on) if on else
              "no run, so patch 0004 did not take on this drafter and those rows are the same setup as now.")]
    if full:
        L += ["", "## Full worker turns", "", "| setup | turn at fixed thinking | tool calls right |", "|---|---|---|"]
        for r in full:
            if r.get("ok"):
                L.append(f"| {r['desc']} | {r['turn_fixed']} s | {(r.get('tools') or {}).get('score')}/{(r.get('tools') or {}).get('of')} |")
    L += ["", (f"start-glimmer.sh now runs **{win['desc']}**. The old one is start-glimmer-before-draft.sh."
               if win else "Nothing beat start-glimmer.sh by 2% on the estimated turn and then on full turns, "
               "so start-glimmer.sh is unchanged.")]
    out = ROOT / "draft-tune-results.md"
    out.write_text("\n".join(L) + "\n")
    say("\n" + "\n".join(L))
    say(f"\nWrote {out.name}. Send me that file.")



def layer_share_argv(cur_argv, share):
    """start-glimmer.sh's setup with `share`% of Glimmer's layers on the Radeon, the rest on the 1080 Ti, the drafter
    following --device over both cards as glimmer-split has it, and everything else (KV types included) as it is"""
    a = drop_opt(drop_opt(cur_argv, "--fit"), "--fit-target")
    for flag, v in (("-ngl", "999"), ("-sm", "layer"), ("-ts", f"{share},{100 - share}"), ("-ngld", "999")):
        a = set_opt(a, flag, v)
    return drop_opt(a, "-devd")


def cmd_layer_share(args):
    """more of Glimmer's layers on the Radeon, now that it has memory to spare. Dec 20's glimmer-split picked 73%
    with the Radeon at 15.2 GB; on Dec 22 it showed 13.7 GiB in use at 73%. The 1080 Ti reads its share about twice
    as slowly per layer, so each tenth of the layers moved should save about 3 ms a check at drafting 4. Nothing
    about the model changes: KV types, drafter and drafting stay as start-glimmer.sh has them. Stops climbing at the
    first share that fills the Radeon; switches start-glimmer.sh only on a 2% win on full turns with no fewer tool
    calls."""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    sysinfo = detect_system()
    bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    bin_dir = bld / "bin"
    env = lib_env(cfg)
    main_nv, _ = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg.get("cuda") and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    cur = read_start_glimmer()
    if not cur:
        die("no start-glimmer.sh to start from: run ./install.sh glimmer-tune first")
    gmodel = Path(cur["model"])
    stop_ollama()
    amd, nv_cuda, nv_vk = pick_devices(list_devices(bin_dir, env)[0])
    nv = nv_cuda or nv_vk
    if not (amd and nv):
        die("this needs both cards visible to the engine")
    genv = dict(env, **cur["env"], DUO_GAP_TIMING="32")
    gextra = dict(WORKER_THINKING, reasoning_effort="medium")
    turns = 6 if args.quick else 8
    nv_uuid = main_nv["uuid"] if main_nv else None
    idle = card_mem(nv_uuid)
    base = set_opt(cur["argv"], "-lv", "4")
    ts = opt_val(cur["argv"], "-ts") or opt_val(cur["argv"], "--tensor-split")
    say(f"\n[layer-share] Glimmer from start-glimmer.sh (split {ts or 'by --fit'}): more layers on the Radeon until it is full")

    def probe(name, desc, argv):
        r = quick_probe(name, desc, argv, genv, bin_dir, gmodel, logs, args.scale, amd["id"], extra=gextra,
                        prefix="share", while_up=lambda: card_mem(nv_uuid))
        if r.get("ok"):
            up, buf = r.get("mem_up") or {}, r.get("mib_by_buffer") or {}
            r["radeon_used"] = round(up["radeon"]) if "radeon" in up else None
            r["radeon_mib"] = round(up["radeon"] - idle.get("radeon", 0)) if "radeon" in up else buf.get(amd["id"])
            r["nv_mib"] = round(up["nv"] - idle.get("nv", 0)) if "nv" in up else buf.get(nv["id"])
            gtt = up.get("radeon_gtt", 0) - idle.get("radeon_gtt", 0) - buf.get("Vulkan_Host", 0)
            r["spill_risk"] = gtt > 512 or (up.get("radeon") or 0) > RADEON_SAFE_MIB
            pp, th = (r.get("prompt") or {}).get("tps") or 0, (r.get("think") or {}).get("tps") or 0
            pr, js = (r.get("decode") or {}).get("tps") or 0, (r.get("json") or {}).get("tps") or 0
            mix = 2 / (1 / pr + 1 / js) if pr and js else (pr or js)
            r["est_turn"] = round((2500 / pp if pp else 99) + (GLIMMER_THINK_TOKENS / th if th else 99)
                                  + (REPLY_TOKENS / mix if mix else 99), 2)
            txt = (logs / f"share-{name}.log").read_text(errors="replace")
            r["mean_len"] = mean_len(txt)
            r["split"] = split_check(txt)
            say(f"     Radeon {r['radeon_mib']} MiB ({r['radeon_used']} in use{', FULL' if r['spill_risk'] else ''}), "
                f"1080 Ti {r['nv_mib']} MiB, kept per check {r['mean_len']}, big model "
                f"{(r['split'] or {}).get('full_ms')} ms a check, estimated turn {r['est_turn']} s")
        return r

    rows = [probe("now", "start-glimmer.sh as it is", base)]
    if not rows[0].get("ok"):
        die("start-glimmer.sh's setup didn't start, see the log above")
    for share in (77, 81, 85, 89):
        r = probe(f"share-{share}", f"{share}% of the layers on the Radeon, {100 - share}% on the 1080 Ti",
                  layer_share_argv(base, share))
        r["share"] = share
        rows.append(r)
        if not r.get("ok") or r.get("spill_risk"):
            break
    rows.append(probe("now-again", "start-glimmer.sh again, for the noise", base))

    ref = [r for r in rows if r["name"] in ("now", "now-again") and r.get("ok")]
    bar = min(r["est_turn"] for r in ref) * 0.98
    cand = [r for r in rows if r["name"] not in ("now", "now-again") and r.get("ok") and not r.get("spill_risk")
            and r["est_turn"] <= bar]
    best = min(cand, key=lambda r: r["est_turn"]) if cand else None
    full, win = [], None
    if best:
        say(f"\n[layer-share] full worker turns: start-glimmer.sh against {best['desc']}")
        for r in (ref[0], best):
            full.append(worker_measure(r["name"], r["desc"], r["argv"], gmodel, genv, gextra, bin_dir, logs,
                                       turns, args.scale, prefix="share"))
        f0, f1 = full
        if (f0.get("ok") and f1.get("ok") and f1["turn_fixed"] < f0["turn_fixed"] * 0.98
                and (f1.get("tools") or {}).get("score", 0) >= (f0.get("tools") or {}).get("score", 0)):
            win = dict(f1, env=cur["env"])
            if not (ROOT / "start-glimmer-before-share.sh").exists():
                shutil.copy2(ROOT / "start-glimmer.sh", ROOT / "start-glimmer-before-share.sh")
            write_glimmer_start(win, bin_dir, gmodel, cfg)
    (work / "layer-share.json").write_text(json.dumps({"rows": rows, "full": full}, indent=1, default=str))
    L = ["# More of Glimmer's layers on the Radeon", "",
         f"Model: {gmodel.name}. Only the layer split changes; KV types, the drafter and drafting stay as start-glimmer.sh "
         f"has them. Estimated turn = reading 2,500 new tokens, thinking held at {GLIMMER_THINK_TOKENS} tokens, a "
         f"{REPLY_TOKENS}-token answer. FULL means the Radeon went past {RADEON_SAFE_MIB} MiB or into system RAM, so that "
         "row can't win and the climb stops there.",
         "", "| setup | estimated turn | thinking tok/s | kept per check | big model a check | Radeon MiB (in use) | 1080 Ti MiB |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r.get("ok"):
            L.append(f"| {r['desc']} | failed: {' '.join(str(r.get('error', '')).split())[-100:].replace('|', '/')} | | | | | |")
            continue
        L.append(f"| {r['desc']} | {r['est_turn']} s | {(r.get('think') or {}).get('tps')} | {r.get('mean_len')} | "
                 f"{(r.get('split') or {}).get('full_ms')} ms | {r.get('radeon_mib')} ({r.get('radeon_used')})"
                 f"{' FULL' if r.get('spill_risk') else ''} | {r.get('nv_mib')} |")
    if full:
        L += ["", "## Full worker turns", "", "| setup | turn at fixed thinking | tool calls right |", "|---|---|---|"]
        for r in full:
            if r.get("ok"):
                L.append(f"| {r['desc']} | {r['turn_fixed']} s | {(r.get('tools') or {}).get('score')}/{(r.get('tools') or {}).get('of')} |")
            else:
                L.append(f"| {r['desc']} | failed: {' '.join(str(r.get('error', '')).split())[-80:].replace('|', '/')} | |")
    L += ["", (f"start-glimmer.sh now runs **{win['desc']}**. The old one is start-glimmer-before-share.sh."
               if win else "Nothing beat start-glimmer.sh by 2% without filling the Radeon, then again on full "
               "turns with no fewer tool calls, so start-glimmer.sh is unchanged.")]
    out = ROOT / "layer-share-results.md"
    out.write_text("\n".join(L) + "\n")
    say("\n" + "\n".join(L))
    say(f"\nWrote {out.name}. Send me that file.")


def cmd_check_fix(args):
    """the 1080 Ti's mat-vec block shapes for 2-8 positions, per weight type (patch 0017), chosen by timing every Glimmer
    weight shape and checked against the CPU; then Glimmer drafting 4 and 6 with and without them, with the drafter's
    two calls per check timed apart (patch 0015). Keeps a setting only if it beats start-glimmer.sh by 5% on both runs of it."""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    sysinfo = detect_system()
    bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    bin_dir = bld / "bin"
    env = lib_env(cfg)
    nvcc = find_nvcc() if cfg.get("cuda") else None
    benv = dict(env)
    if nvcc:
        benv["PATH"] = str(Path(nvcc[0]).parent) + os.pathsep + benv.get("PATH", "")
    tb = test_ops(work, bld, benv, args.jobs, logs)
    say("\n  bringing the kernel test up to date")
    rc, _ = run(["cmake", "--build", bld, "-j", str(args.jobs), "--target", "test-backend-ops"], env=benv, log=logs / "build-tests.log")
    if rc != 0:
        die(f"couldn't build test-backend-ops, see {logs / 'build-tests.log'}")
    main_nv, _ = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg.get("cuda") and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    cur = read_start_glimmer()
    if not cur:
        die("no start-glimmer.sh to start from: run ./install.sh glimmer-tune first")
    gmodel = Path(cur["model"])
    shapes = matmul_shapes(gmodel)
    stop_ollama()
    amd, nv_cuda, nv_vk = pick_devices(list_devices(bin_dir, env)[0])
    if not amd or not nv_cuda:
        die("this needs the Radeon and the 1080 Ti on CUDA, as start-glimmer.sh uses them")
    kenv = {k: v for k, v in kernel_env(work).items() if k != "DUO_MMVQ_SHAPE"}
    ns = list(range(2, 9))
    chosen, sweep = {}, []
    for t in ("q4_K", "q5_K", "q6_K", "q8_0"):
        tsh = {k: c for k, c in shapes.items() if k[0] == t}
        if not tsh:
            continue
        spec = ",".join(f"{t}:{m}:{k}" for (_, m, k) in tsh)
        pat = (f"type_a={t},type_b=f32,m=({'|'.join(sorted({str(m) for (_, m, _) in tsh}))}),n=({'|'.join(map(str, ns))}),"
               f"k=({'|'.join(sorted({str(k) for (_, _, k) in tsh}))}),bs=\\[1,1\\],nr=\\[1,1\\]")
        cfgs = [0] + list(range(1, 9)) + (list(range(9, 16)) if t == "q4_K" else [])
        say(f"\n[check-fix] 1080 Ti, {t} ({sum(tsh.values())} weights): {len(cfgs)} block shapes at 2-8 positions")
        times = {}
        for c in cfgs:
            e = dict(env, **kenv, DUO_MMV_SHAPES=spec, DUO_MMV_NS=",".join(map(str, ns)))
            if c:
                e["DUO_MMVQ_SHAPE"] = ",".join(f"{t}:{n}={c}" for n in ns)
            rc, out = run([tb, "perf", "-o", "MUL_MAT", "-b", nv_cuda["id"], "-p", pat], env=e, capture=True)
            (logs / f"check-fix-{t}-{c}.log").write_text(out)
            best = perf_rows(out)
            for n in ns:
                vals = [best.get((t, m, n, k)) for (_, m, k) in tsh]
                if all(v is not None for v in vals):
                    times[(c, n)] = sum(cnt * v for v, cnt in zip(vals, tsh.values())) / 1000
        for n in ns:
            stock = times.get((0, n))
            if stock is None:
                continue
            cands = sorted((v, c) for (c, nn), v in times.items() if nn == n and c)
            row = {"type": t, "n": n, "stock_ms": round(stock, 3)}
            if cands:
                row["best_cfg"], row["best_ms"] = cands[0][1], round(cands[0][0], 3)
                if cands[0][0] < stock * 0.97:
                    chosen[(t, n)] = cands[0][1]
            sweep.append(row)
            say(f"     n={n}: llama.cpp's {stock:.2f} ms, best shape {row.get('best_cfg')} {row.get('best_ms')} ms"
                + (" (kept)" if (t, n) in chosen else ""))
    # each kept shape against the CPU
    bad = []
    for (t, n), c in sorted(chosen.items()):
        tsh = [k for k in shapes if k[0] == t]
        spec = ",".join(f"{t}:{m}:{k}" for (_, m, k) in tsh)
        pat = f"type_a={t},type_b=f32,m=({'|'.join(sorted({str(m) for (_, m, _) in tsh}))}),n={n},k=({'|'.join(sorted({str(k) for (_, _, k) in tsh}))}),bs=\\[1,1\\]"
        e = dict(env, **kenv, DUO_MMV_SHAPES=spec, DUO_MMV_NS=str(n), DUO_MMVQ_SHAPE=f"{t}:{n}={c}")
        rc, out = run([tb, "test", "-o", "MUL_MAT", "-b", nv_cuda["id"], "-p", pat], env=e, capture=True)
        (logs / f"check-fix-correct-{t}-{n}.log").write_text(out)
        if rc != 0 or re.search(r"MUL_MAT\(.*\):\s.*FAIL", out) or not re.search(r"MUL_MAT\(.*\):\s.*OK", out):
            bad.append((t, n))
    for k in bad:
        say(f"     {k[0]} at {k[1]} positions didn't match the CPU: left out")
        chosen.pop(k, None)
    shape_env = ",".join(f"{t}:{n}={c}" for (t, n), c in sorted(chosen.items()))
    say(f"\n[check-fix] kept block shapes: {shape_env or 'none'}")

    # Glimmer, both cards: start-glimmer.sh, with the shapes, drafting 6 without and with, start-glimmer.sh again
    genv = dict(env, **cur["env"], DUO_GAP_TIMING="32")
    genv.pop("DUO_MMVQ_SHAPE", None)
    gextra = dict(WORKER_THINKING, reasoning_effort="medium")
    base = set_opt(cur["argv"], "-lv", "4")
    plan = [("now", "start-glimmer.sh (drafting 4)", base, {})]
    if shape_env:
        plan.append(("d4-fix", "drafting 4, the 1080 Ti's new block shapes", base, {"DUO_MMVQ_SHAPE": shape_env}))
    plan.append(("d6", "drafting 6", set_opt(base, "--spec-draft-n-max", "6"), {}))
    if shape_env:
        plan.append(("d6-fix", "drafting 6, the 1080 Ti's new block shapes", set_opt(base, "--spec-draft-n-max", "6"), {"DUO_MMVQ_SHAPE": shape_env}))
    # Betelgeuse (Dec 21) gets 5.3-5.7 tokens per check on Glimmer by letting the drafter propose 7 or 15 by its own
    # confidence. llama.cpp's --spec-draft-p-min does the same kind of cut (it stops a draft at the first token the
    # drafter is less sure of than P); it has been 0 (off) here. Drafting up to 12, with patch 0014 for the long checks:
    wide = dict({"DUO_VK_MMV_COLS": "16"}, **({"DUO_MMVQ_SHAPE": shape_env} if shape_env else {}))
    for pm in ("0.3", "0.6"):
        plan.append((f"d12-p{pm[2:]}", f"drafting up to 12, cut where the drafter is under {pm} sure, patch 0014",
                     set_opt(set_opt(base, "--spec-draft-n-max", "12"), "--spec-draft-p-min", pm), wide))
    plan.append(("now-again", "start-glimmer.sh again, for the noise", base, {}))
    rows = []
    for name, desc, argv, venv in plan:
        r = quick_probe(name, desc, argv, dict(genv, **venv), bin_dir, gmodel, logs, args.scale, amd["id"], extra=gextra,
                        prefix="cfix", while_up=lambda: card_mem(main_nv["uuid"] if main_nv else None))
        r["venv"] = venv
        if r.get("ok"):
            txt = (logs / f"cfix-{name}.log").read_text(errors="replace")
            r["split"] = split_check(txt)
            r["mean_len"] = mean_len(txt)
            try:
                with Server(bin_dir, gmodel, argv, dict(genv, **venv), logs / f"cfix-{name}-agent.log") as s_:
                    r["tools"] = tool_call_check(s_.url, gextra)
                    r["agent"] = agent_task(s_.url, gextra)
            except Exception as e:
                r["agent_error"] = str(e)[-300:]
            sp = r["split"]
            say(f"     check of {sp.get('full_n')}: big model {sp.get('full_ms')} ms, drafter taking in features {sp.get('inject_ms')} ms, "
                f"drafting {sp.get('drafting_ms')} ms")
        rows.append(r)
    tps = lambda r: (r.get("think") or {}).get("tps") or 0
    ref = [r for r in rows if r["name"] in ("now", "now-again") and r.get("ok")]
    win = None
    if ref:
        bar = max(tps(r) for r in ref) * 1.05
        cand = [r for r in rows if r["name"] not in ("now", "now-again") and r.get("ok") and tps(r) >= bar
                and (r.get("tools") or {}).get("score", 0) >= max((x.get("tools") or {}).get("score", 0) for x in ref)]
        if cand:
            win = max(cand, key=tps)
    if win:
        shutil.copy2(ROOT / "start-glimmer.sh", ROOT / "start-glimmer-before-fix.sh")
        write_glimmer_start({"name": win["name"], "desc": win["desc"], "argv": win["argv"],
                             "env": dict(cur["env"], **{k: v for k, v in win["venv"].items() if k != "DUO_MMVQ_SHAPE"})},
                            bin_dir, gmodel, cfg)
        save_kernel_choice(work, {"DUO_MMVQ_SHAPE": win["venv"]["DUO_MMVQ_SHAPE"]} if win["venv"].get("DUO_MMVQ_SHAPE") else {},
                           ("DUO_MMVQ_SHAPE",))
    (work / "check-fix.json").write_text(json.dumps({"sweep": sweep, "chosen": {f"{t}:{n}": c for (t, n), c in chosen.items()},
                                                    "rows": rows, "win": win and win["name"]}, indent=1, default=str))
    L = ["# The 1080 Ti's block shapes for drafter checks", "", f"Model: {gmodel.name}. Each weight type's Glimmer weights on the "
         "1080 Ti at 2-8 positions, llama.cpp's block shape against the fastest other one (ms for all weights of that type).", "",
         "| type | positions | llama.cpp's | fastest other | kept |", "|---|---|---|---|---|"]
    for r in sweep:
        L.append(f"| {r['type']} | {r['n']} | {r['stock_ms']} ms | {r.get('best_ms', '-')} ms (shape {r.get('best_cfg', '-')}) | "
                 f"{'yes' if (r['type'], r['n']) in chosen else 'no'} |")
    if bad:
        L += ["", "Didn't match the CPU, left out: " + ", ".join(f"{t} at {n}" for t, n in bad)]
    L += ["", "## Glimmer, both cards, thinking on", "",
          "| setting | tok/s (thinking) | tok/s (JSON) | kept per check | big model per check | drafter: features + drafting | tool calls | coding task |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r.get("ok"):
            L.append(f"| {r['desc']} | failed: {str(r.get('error', ''))[:80]} | | | | | | |")
            continue
        sp = r.get("split") or {}
        ag = r.get("agent") or {}
        L.append(f"| {r['desc']} | {tps(r)} | {(r.get('json') or {}).get('tps')} | {r.get('mean_len') or '-'} | "
                 f"{sp.get('full_ms', '-')} ms ({sp.get('full_n', '-')} positions) | {sp.get('inject_ms', '-')} + {sp.get('drafting_ms', '-')} ms | "
                 f"{(r.get('tools') or {}).get('score', '-')}/{(r.get('tools') or {}).get('of', '-')} | "
                 + (f"{ag.get('seconds')} s, {'passed' if ag.get('ok') else 'failed'}" if ag else str(r.get('agent_error', ''))[:60]) + " |")
    L += ["", (f"start-glimmer.sh now runs **{win['desc']}**. The old one is start-glimmer-before-fix.sh." if win else
               "Nothing beat start-glimmer.sh by 5% on both of its runs, so start-glimmer.sh is unchanged.")]
    out = ROOT / "check-fix-results.md"
    out.write_text("\n".join(L) + "\n")
    say("\n" + "\n".join(L))
    say(f"\nWrote {out.name}. Send me that file.")


# ---- tree-probe: what a tree of the drafter's guesses would keep (patch 0019 logs its top candidates) ----

def tree_requests(lines):
    """the drafts of each reply, in order: a new reply starts when a sequence's draft position goes back"""
    reqs, cur = [], {}
    for d in lines:
        s_ = d.get("seq", 0)
        if s_ in cur and d["pos0"] > cur[s_][-1]["pos0"]:
            cur[s_].append(d)
        else:
            if s_ in cur:
                reqs.append(cur[s_])
            cur[s_] = [d]
    return reqs + list(cur.values())


def tree_truth(req):
    """the token the big model actually wrote at each position of one reply: each draft's last token, and the drafted
    tokens the next check kept"""
    truth = {}
    for a, b in zip(req, req[1:]):
        truth[a["pos0"]] = a["last"]
        kept = b["pos0"] - a["pos0"] - 1
        for j in range(1, kept + 1):
            if j - 1 < len(a["draft"]):
                truth[a["pos0"] + j] = a["draft"][j - 1]
    if req:
        truth[req[-1]["pos0"]] = req[-1]["last"]
    return truth


def tree_edges(d, depth, pred):
    """the drafter's likeliest next candidates at block depth `depth` (0 = first drafted token) after candidate `pred`
    at the depth before: [(candidate index, token, probability)]"""
    if depth >= len(d["next"]) or pred >= len(d["next"][depth]):
        return []
    ids = d["ids"][depth]
    return [(k, ids[k], p_) for k, p_ in d["next"][depth][pred] if k < len(ids)]


def tree_line(d):
    """the drafter's own single line: the best next candidate after each one, from candidate 0 at the start"""
    toks, pred = [], 0
    for depth in range(len(d["next"])):
        e = tree_edges(d, depth, pred)
        if not e:
            break
        k, tok, _ = max(e, key=lambda x: x[2])
        toks.append(tok)
        pred = k
    return toks


def tree_kept(d, true_toks, budget, line=0):
    """tokens a check would keep with a tree of `budget` guesses built best-first from the drafter's lattice (a path's
    score is the product of its step probabilities), counting the big model's own token. With line > 0 the drafter's
    own line to that depth goes in first and the best other guesses fill the rest."""
    import heapq
    chosen = set()
    heap = []
    # a node is (tokens so far, last candidate index); seed the frontier with the root and, with line, the line
    nodes = [((), 0, 1.0)]
    pred, toks, sc = 0, (), 1.0
    for depth in range(min(line, budget, len(d["next"]))):
        e = tree_edges(d, depth, pred)
        if not e:
            break
        k, tok, p_ = max(e, key=lambda x: x[2])
        toks, pred, sc = toks + (tok,), k, sc * p_
        chosen.add(toks)
        nodes.append((toks, pred, sc))
    for toks, pred, sc in nodes:
        for k, tok, p_ in tree_edges(d, len(toks), pred):
            if toks + (tok,) not in chosen:
                heapq.heappush(heap, (-sc * p_, len(toks) + 1, toks + (tok,), k))
    while heap and len(chosen) < budget:
        neg, depth, toks, k = heapq.heappop(heap)
        if toks in chosen:
            continue
        chosen.add(toks)
        for k2, tok, p_ in tree_edges(d, depth, k):
            heapq.heappush(heap, (neg * p_, depth + 1, toks + (tok,), k2))
    kept, toks = 0, ()
    for t in true_toks:
        toks = toks + (t,)
        if toks not in chosen:
            break
        kept += 1
    return kept + 1


def tree_ceiling(d, true_toks):
    """tokens kept if every logged edge of the lattice were checked: how deep the true tokens stay reachable"""
    preds, kept = {0}, 0
    for depth, t in enumerate(true_toks):
        nxt = {k for pr in preds for k, tok, _ in tree_edges(d, depth, pr) if tok == t}
        if not nxt:
            break
        preds, kept = nxt, kept + 1
    return kept + 1


def tree_analysis(path, chains=(4, 6, 8, 12, 15), budgets=(4, 8, 16, 24, 32)):
    lines = []
    for l in Path(path).read_text(errors="replace").splitlines():
        try:
            d = json.loads(l)
        except ValueError:
            continue
        if isinstance(d, dict) and "next" in d and "draft" in d:
            lines.append(d)
    out = {"drafts": len(lines), "chain": {}, "tree": {}, "half": {}, "logged_kept": None}
    reqs = [r for r in tree_requests(lines) if len(r) > 2]
    sums = {("c", n): [0, 0] for n in chains}
    sums.update({("t", b): [0, 0] for b in budgets})
    sums.update({("h", b): [0, 0] for b in budgets})
    logged, ceil, same, first = [0, 0], [0, 0], [0, 0], [0, 0]
    for r in reqs:
        truth = tree_truth(r)
        for a, b in zip(r, r[1:]):
            logged[0] += b["pos0"] - a["pos0"]
            logged[1] += 1
        for d in r[:-1]:
            depth = len(d["next"])
            tt = [truth.get(d["pos0"] + i) for i in range(1, depth + 1)]
            if None in tt:
                tt = tt[:tt.index(None)]
                if len(tt) < depth:
                    continue  # near the end of a reply, where what came next isn't known
            line = tree_line(d)
            same[0] += line[:len(d["draft"])] == d["draft"]
            same[1] += 1
            first[0] += tt[0] in d["ids"][0] if d["ids"] else 0
            first[1] += 1
            for n in chains:
                k = 0
                for i in range(min(n, len(line))):
                    if line[i] == tt[i]:
                        k += 1
                    else:
                        break
                sums[("c", n)][0] += k + 1
                sums[("c", n)][1] += 1
            for bgt in budgets:
                sums[("t", bgt)][0] += tree_kept(d, tt, bgt)
                sums[("t", bgt)][1] += 1
                sums[("h", bgt)][0] += tree_kept(d, tt, bgt, line=max(1, bgt // 2))
                sums[("h", bgt)][1] += 1
            ceil[0] += tree_ceiling(d, tt)
            ceil[1] += 1
    for (kind, n), (tot, cnt) in sums.items():
        if cnt:
            out[{"c": "chain", "t": "tree", "h": "half"}[kind]][n] = round(tot / cnt, 2)
    out["checks"] = sums[("c", chains[0])][1]
    out["logged_kept"] = round(logged[0] / logged[1], 2) if logged[1] else None
    out["ceiling"] = round(ceil[0] / ceil[1], 2) if ceil[1] else None
    out["line_is_draft"] = round(same[0] / same[1], 3) if same[1] else None
    out["first_in_candidates"] = round(first[0] / first[1], 3) if first[1] else None
    out["candidates"] = len(lines[0]["ids"][0]) if lines and lines[0]["ids"] else None
    out["replies"] = len(reqs)
    return out


def cmd_tree_probe(args):
    """the next step's yes or no: logs the DFlash-2 drafter's candidates and its likeliest next steps between them while Glimmer writes real
    replies (patch 0019), then counts how many tokens a check would keep with a tree of 4-32 guesses against a
    single line of 4-15. Read-only for start-glimmer.sh."""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    sysinfo = detect_system()
    bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    bin_dir = bld / "bin"
    env = lib_env(cfg)
    main_nv, _ = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg.get("cuda") and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    cur = read_start_glimmer()
    if not cur:
        die("no start-glimmer.sh to start from: run ./install.sh glimmer-tune first")
    gmodel = Path(cur["model"])
    stop_ollama()
    amd, nv_cuda, nv_vk = pick_devices(list_devices(bin_dir, env)[0])
    topk = logs / "tree-probe-topk.jsonl"
    if topk.exists():
        topk.unlink()
    # drafting the drafter's whole block (15) so every position's candidates are there; the cut stays off
    argv = set_opt(set_opt(set_opt(cur["argv"], "-lv", "4"), "--spec-draft-n-max", "15"), "--spec-draft-p-min", "0")
    genv = dict(env, **cur["env"], DUO_VK_MMV_COLS="16", DUO_DFLASH_TOPK_LOG=str(topk))
    gextra = dict(WORKER_THINKING, reasoning_effort="medium")
    prompts = [l.strip() for l in (ROOT / "ideas" / "giant_prompts.txt").read_text().splitlines() if l.strip()]
    say(f"\n[tree-probe] Glimmer drafting 15 ahead, logging the drafter's candidates at every position: "
        f"{len(prompts)} prompts, the tool-call check and the coding task")
    with Server(bin_dir, gmodel, argv, genv, logs / "tree-probe.log") as s_:
        for i, pr in enumerate(prompts, 1):
            body = {"model": "local", "messages": [{"role": "user", "content": pr}], "max_tokens": 700, "temperature": 0}
            body.update(gextra)
            try:
                post(s_.url + "/v1/chat/completions", body, timeout=900)
            except Exception as e:
                say(f"     prompt {i} failed: {str(e)[:120]}")
            if i % 7 == 0:
                say(f"     {i} of {len(prompts)} prompts")
        tool_call_check(s_.url, gextra)
        agent_task(s_.url, gextra)
    if not topk.exists() or topk.stat().st_size == 0:
        die(f"the drafter logged nothing: is the build up to date with patch 0019? See {logs / 'tree-probe.log'}")
    a = tree_analysis(topk)
    if not a["drafts"]:
        die(f"the drafter's log has no lattice lines: is the build up to date with the Dec 22 patch 0019? See {logs / 'tree-probe.log'}")
    (work / "tree-probe.json").write_text(json.dumps(a, indent=1))
    # one check's cost on both cards at n positions, from Dec 21's runs (check-time, check-fix, check-cost):
    # the big model at 5, 7 and 9 positions (9 with patch 0014) and the drafter's call
    big = {1: 43.7, 5: 52.4, 7: 68.5, 9: 85.7}
    L = ["# What a tree of DFlash guesses would keep", "", f"Model: {gmodel.name}, both cards, thinking on, temperature 0. "
         f"{a['replies']} replies, {a['checks']} checks scored. Each check's kept tokens include the big model's own token. "
         f"The run drafted 15 ahead; its own checks kept {a['logged_kept']} on average, which the 15-long line below should match. "
         f"The drafter offers {a.get('candidates')} candidates per position; the true next token was among them "
         f"{round(100 * (a.get('first_in_candidates') or 0))}% of the time, and the rebuilt line matched what it drafted "
         f"{round(100 * (a.get('line_is_draft') or 0))}% of the time. Checking every likely branch it logged would keep "
         f"{a.get('ceiling')} at most.", "",
         "| guesses checked | as a single line | as a tree, best guesses first | as a tree, half a line of first choices then the best others |",
         "|---|---|---|---|"]
    for n in sorted(set(a["chain"]) | set(a["tree"])):
        L.append(f"| {n} | {a['chain'].get(n, '-')} | {a['tree'].get(n, '-')} | {a['half'].get(n, '-')} |")
    L += ["", "For scale, on Dec 21 one check on both cards cost the big model about " +
          ", ".join(f"{v} ms at {k} position{'s' if k > 1 else ''}" for k, v in big.items()) +
          ", plus 11-18 ms for the drafter. A tree only pays if it keeps clearly more than a line of the same size."]
    out = ROOT / "tree-probe-results.md"
    out.write_text("\n".join(L) + "\n")
    say("\n" + "\n".join(L))
    say(f"\nWrote {out.name}. start-glimmer.sh is unchanged. Send me that file.")


GIANT_PAIRS = {
    # name: (giant repos, giant file pattern, small repos, small file pattern, what it is)
    "qwen15": (["Qwen/Qwen1.5-MoE-A2.7B-Chat-GGUF", "second-state/Qwen1.5-MoE-A2.7B-Chat-GGUF", "mradermacher/Qwen1.5-MoE-A2.7B-Chat-GGUF"],
               r"q4_k_m", ["Qwen/Qwen1.5-0.5B-Chat-GGUF", "second-state/Qwen1.5-0.5B-Chat-GGUF"], r"q8_0",
               "Qwen1.5-MoE-A2.7B (60 routed experts + shared experts, like DeepSeek) with Qwen1.5-0.5B on the card"),
    "qwen3": (["Qwen/Qwen3-30B-A3B-GGUF", "unsloth/Qwen3-30B-A3B-GGUF"], r"q4_k_m",
              ["Qwen/Qwen3-1.7B-GGUF", "unsloth/Qwen3-1.7B-GGUF"], r"q8_0",
              "Qwen3-30B-A3B (128 routed experts, no shared expert) with Qwen3-1.7B on the card"),
}


def hf_find(repos, want, search):
    repo, f = hf_pick(repos, want)
    if repo:
        return repo, f
    try:
        hits = hf_json(f"https://huggingface.co/api/models?search={urllib.parse.quote(search)}&sort=downloads&limit=10")
        return hf_pick([h["id"] for h in hits if "gguf" in h["id"].lower()], want)
    except (urllib.error.URLError, OSError, ValueError):
        return None, None


def cmd_giant_test(args):
    """the core hypothesis (ideas/CORE.md): a mixture-of-experts giant's routed experts matter for its hard decisions,
    not for its memory of the easy tokens in between. Downloads a small giant and a card model of the same family,
    stops the engine while it runs, and writes giant-test-results.md."""
    work = Path(args.work).expanduser().resolve()
    (work / "logs").mkdir(parents=True, exist_ok=True)
    pairs = [p.strip() for p in (args.pair or "qwen15,qwen3").split(",") if p.strip()]
    plan = []
    for p in pairs:
        if p not in GIANT_PAIRS:
            die(f"unknown pair {p}: choose from {', '.join(GIANT_PAIRS)}")
        gr, gw, sr, sw, desc = GIANT_PAIRS[p]
        g = hf_find(gr, gw, gr[0].split("/")[1].replace("-GGUF", "") + " gguf")
        s_ = hf_find(sr, sw, sr[0].split("/")[1].replace("-GGUF", "") + " gguf")
        if not g[0] or not s_[0]:
            die(f"couldn't find the {p} models on huggingface.co")
        plan.append((p, desc, g, s_))
    need = 0
    for p, desc, g, s_ in plan:
        for repo, f in (g, s_):
            dest = work / "models" / repo.replace("/", "__") / f["path"]
            if not (dest.exists() and dest.stat().st_size == f.get("size")):
                need += f.get("size") or 0
    say("Core hypothesis test: " + "; ".join(d for _, d, _, _ in plan))
    if need and not ask(f"  Download {need / 2**30:.1f} GiB of models into {work / 'models'}?", default=True):
        die("stopped, nothing downloaded")
    for p, desc, g, s_ in plan:
        for repo, f in (g, s_):
            download(repo, f["path"], work / "models" / repo.replace("/", "__") / f["path"], f.get("size") or 0)
    sysinfo = detect_system()
    bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    env = lib_env(cfg)
    log = work / "logs" / "build-giant-test.log"
    rc, _ = run(["cmake", "--build", bld, "-j", str(args.jobs), "--target", "duo-giant-test"], env=env, log=log)
    tool = find_bin(bld, "duo-giant-test")
    if rc or not tool:
        die(f"the test tool didn't build, see {log}")
    stop_ollama()  # frees the cards: the engine and its watchers are started again at the end
    parts = []
    for p, desc, g, s_ in plan:
        gm = work / "models" / g[0].replace("/", "__") / g[1]["path"]
        sm = work / "models" / s_[0].replace("/", "__") / s_[1]["path"]
        res = ROOT / f"giant-test-{p}.jsonl"
        say(f"\n{desc}: the giant writes {args.gen} tokens for each of 28 prompts, then each test reads them again (about 10-30 minutes)")
        rc, _ = run([str(tool), "--giant", gm, "--small", sm, "--prompts", ROOT / "ideas" / "giant_prompts.txt", "--out", res,
                     "--gen", str(args.gen), "--qs", "0.05,0.1,0.2,0.3"], env=env, log=work / "logs" / f"giant-test-{p}.log")
        if rc or not res.exists() or not res.read_text().strip():
            say(f"  the {p} test failed, see {work / 'logs' / f'giant-test-{p}.log'}")
            continue
        md = ROOT / f"giant-test-{p}.md"
        run([sys.executable or "python3", ROOT / "ideas" / "giant_report.py", "--results", res, "--giant", gm, "--label", desc, "--out", md])
        parts.append(md.read_text())
    if parts:
        (ROOT / "giant-test-results.md").write_text("\n\n".join(parts))
        say("\nAll results in giant-test-results.md. Send me that file.")


COPY_FLAGS = r"\s--spec-ngram-mod-n-(match|max|min)\s+\d+"


def cmd_copy_draft(args):
    """copy drafting in front of DFlash-2 in start-glimmer.sh (llama.cpp's ngram-mod drafts by copying from the context;
    DFlash-2 drafts whenever it finds no match). off puts start-glimmer.sh back as it was."""
    sg = ROOT / "start-glimmer.sh"
    if not sg.exists():
        die("no start-glimmer.sh yet: run ./install.sh glimmer-tune first")
    lines = sg.read_text().splitlines()
    at = next((i for i, l in enumerate(lines) if l.startswith("exec ")), None)
    if at is None:
        die("start-glimmer.sh has no exec line")
    line = re.sub(COPY_FLAGS, "", lines[at])
    line = re.sub(r"--spec-type\s+ngram-mod,", "--spec-type ", line)
    if args.state == "on":
        if not re.search(r"--spec-type\s+draft-dflash", line):
            die("start-glimmer.sh doesn't use the DFlash-2 drafter (--spec-type draft-dflash), so there is nothing to put copy drafting in front of")
        m, mx, mn = args.match, args.max, args.min
        line = re.sub(r"--spec-type\s+draft-dflash", f"--spec-type ngram-mod,draft-dflash --spec-ngram-mod-n-match {m} "
                      f"--spec-ngram-mod-n-max {mx} --spec-ngram-mod-n-min {mn}", line, count=1)
        say(f"start-glimmer.sh: copy drafting on (a match of {m} tokens drafts {mn} to {mx} copied tokens; DFlash-2 otherwise)")
        say("  Careful: on Dec 21 this cut how much of each new Hermes job's prompt the engine could reuse (16K of 24K). Turn it off if live shows COLD reads.")
    else:
        say("start-glimmer.sh: copy drafting off, DFlash-2 alone as before")
    lines[at] = line
    sg.write_text("\n".join(lines) + "\n")
    restart_engine()


def cmd_prompt_diff(args):
    """have the engine log where a new request's prompt first differs from the one it holds (llama.cpp's
    LLAMA_SERVER_SLOTS_DEBUG), so ./install.sh live can show what changes between an agent's jobs. off takes it out:
    while it's on, the engine's /slots page also shows the prompts it holds"""
    sg = ROOT / "start-glimmer.sh"
    if not sg.exists():
        die("no start-glimmer.sh yet: run ./install.sh glimmer-tune first")
    keys = ("LLAMA_SERVER_SLOTS_DEBUG", "LLAMA_SERVER_SLOTS_N_DIFF")
    lines = [l for l in sg.read_text().splitlines() if not any(l.startswith(f"export {k}=") for k in keys)]
    if args.state == "on":
        at = next((i for i, l in enumerate(lines) if l.startswith("exec ")), len(lines))
        lines[at:at] = ["export LLAMA_SERVER_SLOTS_DEBUG=1", "export LLAMA_SERVER_SLOTS_N_DIFF=24"]
    sg.write_text("\n".join(lines) + "\n")
    say("start-glimmer.sh now logs where each new prompt first differs from the last one. ./install.sh live shows it; "
        "./install.sh prompt-diff off takes it out." if args.state == "on" else "start-glimmer.sh: prompt differences no longer logged.")
    restart_engine()


def cmd_checkpoints(args):
    """DUO_CKPT_EVERY (patch 0010) in start-glimmer.sh: a restart point every N prompt tokens, so a new job whose prompt
    changes partway through reuses everything before the last restart point ahead of the change. 0 takes it out"""
    sg = ROOT / "start-glimmer.sh"
    if not sg.exists():
        die("no start-glimmer.sh yet: run ./install.sh glimmer-tune first")
    n = args.n
    if n and n < 256:
        die("give 0 (off) or a step of 256 tokens or more, such as 2048")
    if n:
        work = Path(args.work).expanduser().resolve()
        sysinfo = detect_system()
        say("\n[checkpoints] building the engine with patch 0010 (only the server is rebuilt)")
        build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    lines = [l for l in sg.read_text().splitlines() if not l.startswith("export DUO_CKPT_EVERY=")]
    at = next((i for i, l in enumerate(lines) if l.startswith("exec ")), None)
    if at is None:
        die("start-glimmer.sh has no exec line")
    line = re.sub(r"\s--checkpoint-min-step\s+\d+", "", lines[at])
    line = re.sub(r"\s(--ctx-checkpoints|-ctxcp|--swa-checkpoints)\s+\d+", "", line)
    if n:
        # checkpoints closer than --checkpoint-min-step are thinned out, so it is half the step; 64 keep a long chat's
        line = line.replace(" --host ", f" --ctx-checkpoints 64 --checkpoint-min-step {n // 2} --host ", 1)
        lines[at] = line
        lines[at:at] = [f"export DUO_CKPT_EVERY={n}"]
        say(f"start-glimmer.sh: a restart point every {n} prompt tokens (up to 64 kept)")
    else:
        lines[at] = line.replace(" --host ", " --ctx-checkpoints 32 --host ", 1)
        say("start-glimmer.sh: restart points only at user messages again")
    sg.write_text("\n".join(lines) + "\n")
    restart_engine()


def cmd_rebuild(args):
    """build the engine again with the current patches, without the benchmark"""
    work = Path(args.work).expanduser().resolve()
    (work / "logs").mkdir(parents=True, exist_ok=True)
    sysinfo = detect_system()
    bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    say(f"\n  Engine built: {bld / 'bin' / 'llama-server'}" + (" (Vulkan + CUDA)" if cfg.get("cuda") else " (Vulkan only)"))



# ---------------------------------------------------------------- moe-time: where one written token's time goes

MOE_FREQ = 16  # the Vulkan timer prints every 16 graphs
MOE_QUANT = "UD-Q4_K_XL"  # the quant the Dec 18 52.6 tok/s came from


def is_moe_model(p):
    """a whole mixture-of-experts model, not a drafter (DFlash-2 / MTP drafts share the model's name)"""
    if re.search(r"dflash|draft|mtp|mmproj", p.name, re.I):
        return False
    try:
        tb = gguf_tensor_bytes(p)
    except (OSError, ValueError, struct.error):
        return False
    return bool(tb.get("@expert_count")) and any("_exps" in k for k in tb)


def find_moe_model(args, work):
    """Qwen4-35B-A3B: --model, else a copy already on disk, else downloaded (it asks once, Enter says yes)"""
    if args.model:
        m = Path(args.model).expanduser()
        if not m.is_file():
            die(f"{m} isn't a file")
        return m
    if "--quant" not in sys.argv:
        args.quant = MOE_QUANT
    roots = [work / "models", Path.home() / "models", Path.home() / ".cache" / "huggingface"]
    for r in roots:
        if not r.is_dir():
            continue
        for p in sorted(r.rglob(f"*Qwen4-35B-A3B*{args.quant}*.gguf")):
            if re.search(r"-0000[2-9]-of-", p.name):
                continue
            m = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", p.name)
            parts = sorted(p.parent.glob(f"{m.group(1)}-*-of-{m.group(2)}.gguf")) if m else [p]
            if m and len(parts) != int(m.group(2)):
                continue  # a download that stopped partway: get_model resumes it
            if is_moe_model(p):
                say(f"  found {p}")
                return p
    say(f"  Qwen4-35B-A3B {args.quant} isn't on disk, so it downloads now from {args.hf_repo}.")
    return get_model(args, work, look_local=False)


def moe_layout(tb):
    """per layer: (bytes every token reads, expert bytes of which each token reads used/count), the output layer's bytes,
    and the expert counts. The token table (and Qwen4's per-layer table) is one row per token, so it is left out"""
    n_layer = tb.get("@block_count") or 0
    n_mtp = tb.get("@nextn_predict_layers") or 0
    n_exp, used = tb.get("@expert_count") or 0, tb.get("@expert_used_count") or 0
    if not n_layer or not n_exp or not used:
        die("this model has no expert_count / expert_used_count: it isn't a mixture-of-experts model")
    layers = [[0, 0] for _ in range(n_layer)]
    out, mtp, exp_tensors = 0, 0, set()
    for name, b in tb.items():
        if name.startswith("@") or "token_embd" in name:
            continue
        m = re.match(r"blk\.(\d+)\.(.+)$", name)
        if m:
            il = int(m.group(1))
            if il >= n_layer - n_mtp:  # the drafting layer is loaded but not run without a drafter
                mtp += b
                continue
            if "_exps" in m.group(2):
                layers[il][1] += b
                exp_tensors.add(m.group(2))
            else:
                layers[il][0] += b
        elif name.startswith("output.") and name != "output_norm.weight":
            out += b
        elif name.startswith("output_norm"):
            out += b
    if not out and "token_embd.weight" in tb:  # the output reuses the token table, read whole
        out = tb["token_embd.weight"]
    return {"layers": layers[:n_layer - n_mtp], "output": out, "mtp": mtp, "n_exp": n_exp, "used": used,
            "exp_tensors": len({re.sub(r"\.(weight|bias|scale)$", "", t) for t in exp_tensors if t.endswith("weight")})}


def layer_devices(txt, lay, order):
    """which device each layer (and the output, as layer n_layer) was loaded on. From the load log's debug lines when it
    has them, else worked out from each card's model buffer: --fit gives the first card in --device the first layers"""
    n_layer = len(lay["layers"])
    dev = {int(il): d for il, d in re.findall(r"load_tensors: layer\s+(\d+) assigned to device ([^\s,]+)", txt)}
    if len([i for i in dev if i < n_layer]) == n_layer:
        return dev, "from the load log"
    buf = {d: float(m) * 2**20 for d, m in re.findall(r"load_tensors:\s+(\S+) model buffer size =\s+([\d.]+) MiB", txt)}
    gpus = [d for d in order if d in buf]
    full = [a + b for a, b in lay["layers"]]
    if len(gpus) == 1:
        k = n_layer
        while k > 0 and sum(full[:k]) + lay["output"] > buf[gpus[0]] * 1.02:
            k -= 1
        dev = {i: (gpus[0] if i < k else "CPU") for i in range(n_layer)}
        dev[n_layer] = gpus[0]
        return dev, "worked out from the card's model buffer"
    if len(gpus) != 2:
        return {}, "not found in the load log"
    best = None
    for k in range(n_layer + 1):
        for out_on in (0, 1):
            tail = lay["output"] + lay.get("mtp", 0)  # the drafting layer sits after the last layer
            a = sum(full[:k]) + (tail if out_on == 0 else 0)
            b = sum(full[k:]) + (tail if out_on == 1 else 0)
            err = abs(a - buf[gpus[0]]) + abs(b - buf[gpus[1]])
            if best is None or err < best[0]:
                best = (err, k, out_on)
    _, k, out_on = best
    dev = {i: (gpus[0] if i < k else gpus[1]) for i in range(n_layer)}
    dev[n_layer] = gpus[out_on]
    return dev, f"worked out from each card's model buffer (matched to within {best[0] / 2**20:.0f} MiB)"


def moe_vk_perf(txt, radeon_layers, exp_per_layer, header="Vulkan Timings", gbs_card=None, parts=1.0):
    """a kernel timer's reports while writing, per token: each kind of kernel's calls, us and GB/s. The Radeon's comes from
    GGML_VK_PERF_LOGGER, the 1080 Ti's from patch 0015 (DUO_CUDA_PERF, header "CUDA Timings", with its token count)"""
    gbs_card = gbs_card or CARD_GBS["amd"]
    blocks = re.findall(header + r":\n(.*?)\nTotal time: ([\d.e+]+) us\.?(?: \((\d+) written tokens\))?", txt, re.S)
    keep = []
    for body, total, *ntok in blocks:
        lines = re.findall(r"^(.*?): (\d+) x ([\d.e+-]+) us = ([\d.e+-]+) us", body, re.M)
        names = [n for n, *_ in lines]
        # a written token: its expert mat-vecs read one token's ids (MUL_MAT_ID_VEC), and no expert op covers a batch.
        # Small matrix ops with n of 16 or more still run while writing (Qwen4's sparse-attention indexer)
        prompt = any(re.search(r"MUL_MAT_ID\S* .*batch=\d+", n) for n in names)
        if not lines or prompt or not any("MUL_MAT_ID_VEC" in n for n in names):
            continue
        keep.append((lines, int(ntok[0]) if ntok and ntok[0] else None))
    keep = keep[1:] if len(keep) > 2 else keep
    if not keep:
        return {}
    classes, toks = {}, 0.0
    for lines, ntok in keep:
        exp_calls = sum(int(c) for n, c, _, _ in lines if "MUL_MAT_ID" in n)
        per = ntok / (parts or 1.0) if ntok else MOE_FREQ  # patch 0015 counts the card's graphs, parts of them per token
        if not ntok and radeon_layers and exp_per_layer and exp_calls:
            per = max(1, round(exp_calls / (radeon_layers * exp_per_layer)))
        toks += per
        for name, calls, _, us in lines:
            name = name.strip()
            m_id = re.search(r"MUL_MAT_ID\w* (\S+) m=(\d+) n=(\d+) k=(\d+)", name)
            m_mv = re.search(r"MUL_MAT\w* (\S+) m=(\d+) n=1 k=(\d+)", name)
            if m_id:
                cls, nbytes = "expert mat-vecs", int(m_id.group(2)) * int(m_id.group(3)) * int(m_id.group(4)) * BPW.get(m_id.group(1), 0) / 8
            elif m_mv:
                big = int(m_mv.group(2)) >= 32000
                cls = "output layer (lm_head)" if big else "attention and router mat-vecs"
                nbytes = int(m_mv.group(2)) * int(m_mv.group(3)) * BPW.get(m_mv.group(1), 0) / 8
            elif "FLASH_ATTN" in name:
                cls, nbytes = "attention over the cache", 0
            elif re.search(r"GATED_DELTA|DELTA_NET|SSM_|RWKV|CONV|L2_NORM", name):
                cls, nbytes = "linear-attention layers (DeltaNet)", 0
            elif re.search(r"TOP_K|TOPK|ARGSORT|SOFT_MAX|ARGMAX", name):
                cls, nbytes = "expert choice (softmax, top-k)", 0
            else:
                cls, nbytes = "small ops (norms, rope, adds, copies)", 0
            c = classes.setdefault(cls, {"calls": 0, "us": 0.0, "bytes": 0.0, "kinds": {}})
            c["calls"] += int(calls)
            c["us"] += float(us)
            c["bytes"] += nbytes * int(calls)
            short = re.sub(r"\s*\([^)]*\),?", "", name).strip()
            k = c["kinds"].setdefault(short, [0, 0.0])
            k[0] += int(calls)
            k[1] += float(us)
    out = {}
    for cls, c in classes.items():
        row = {"calls": round(c["calls"] / toks, 1), "ms": round(c["us"] / toks / 1000, 3)}
        if c["bytes"] and c["us"]:
            row["gbs"] = round(c["bytes"] / (c["us"] * 1e-6) / 1e9)
            row["ideal_ms"] = round(c["bytes"] / toks / (gbs_card * 1e9) * 1000, 3)
        row["top"] = sorted(((n, round(v[1] / toks / 1000, 3), round(v[0] / toks, 1)) for n, v in c["kinds"].items()),
                            key=lambda x: -x[1])[:4]
        out[cls] = row
    return {"tokens": toks, "blocks": len(keep), "classes": out, "kernel_ms": round(sum(r["ms"] for r in out.values()), 3),
            "kernels": round(sum(r["calls"] for r in out.values()))}


def cuda_graphs_in_build(work, bld, jobs, env):
    """whether the built engine has patch 0013: in the source, and in the CUDA library itself (rebuilt once if not)"""
    src = work / "llama.cpp" / "ggml" / "src" / "ggml-cuda" / "ggml-cuda.cu"
    if not src.is_file() or not all(m in src.read_text(errors="replace") for m in ("DUO_CUDA_GRAPHS_OLD", "DUO_CUDA_PERF")):
        return "missing from the source: the patch did not apply"
    def in_binary():
        for f in list(bld.rglob("libggml-cuda*.so*")) + [bld / "bin" / "llama-server"]:
            try:
                if f.is_file() and b"CUDA Timings" in f.read_bytes():
                    return True
            except OSError:
                pass
        return False
    if in_binary():
        return "in the build"
    say("  patch 0013 is in the source but not in the built engine: rebuilding the CUDA part")
    benv = dict(env)
    nvcc = find_nvcc()
    if nvcc:
        benv["PATH"] = str(Path(nvcc[0]).parent) + os.pathsep + benv.get("PATH", "")
    log = work / "logs" / "build-patches.log"
    run(["cmake", "--build", bld, "-j", str(jobs), "--target", "llama-server"], env=benv, log=log)
    return "in the build (rebuilt now)" if in_binary() else f"still not in the built engine, see {log}"


MOE_KERNEL_KEYS = {"q8_0": "DUO_MMVQ_Q8_1", "q5_K": "DUO_MMVQ_Q5K_1", "q6_K": "DUO_MMVQ_Q6K_1"}


def moe_kernel_env(work):
    """the 1080 Ti block shapes moe-kernels chose for Qwen4 (patch 0016), or none"""
    try:
        d = json.loads((Path(work) / "moe-kernel.json").read_text())
        return {k: str(v) for k, v in d.items() if k in MOE_KERNEL_KEYS.values() and str(v) != "0"}
    except (OSError, ValueError):
        return {}


def moe_shapes(model):
    """{(type, rows, cols): count per token} of every matrix one written token multiplies by, all files of a split model.
    Expert weights count as their 2-D slice, once per chosen expert"""
    p = Path(model)
    m = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", p.name)
    files = sorted(p.parent.glob(f"{m.group(1)}-*-of-{m.group(2)}.gguf")) if m else [p]
    used = moe_layout(gguf_tensor_bytes(model))["used"]
    shapes, names, ts = {}, set(), []
    for f in files:
        ts += gguf_tensors(f)
    for name, t, dims in ts:
        names.add(name)
        if t == "f32" or not (name.startswith("blk.") or name == "output.weight"):
            continue
        if len(dims) == 2:
            key, n = (t, dims[1], dims[0]), 1
        elif len(dims) == 3 and "_exps" in name:
            key, n = (t, dims[1], dims[0]), used
        else:
            continue
        shapes[key] = shapes.get(key, 0) + n
    if "output.weight" not in names:
        for name, t, dims in ts:
            if name == "token_embd.weight" and len(dims) == 2:
                shapes[(t, dims[1], dims[0])] = shapes.get((t, dims[1], dims[0]), 0) + 1
    return shapes


def cmd_moe_kernels(args):
    """patch 0016: the 1080 Ti's block shapes for Qwen4's q8_0, q5_K and q6_K mat-vecs, each checked against the CPU and
    timed on the model's own shapes; the fastest is kept in work/moe-kernel.json, then moe-time runs with and without it"""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    model = find_moe_model(args, work)
    sysinfo = detect_system()
    bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    if not cfg.get("cuda"):
        die("this needs the CUDA build for the 1080 Ti")
    env = lib_env(cfg)
    nvcc = find_nvcc()
    benv = dict(env)
    if nvcc:
        benv["PATH"] = str(Path(nvcc[0]).parent) + os.pathsep + benv.get("PATH", "")
    tb = test_ops(work, bld, benv, args.jobs, logs)
    say("\n  bringing the kernel test up to date")
    rc, _ = run(["cmake", "--build", bld, "-j", str(args.jobs), "--target", "test-backend-ops"], env=benv, log=logs / "build-tests.log")
    if rc != 0:
        die(f"couldn't build test-backend-ops, see {logs / 'build-tests.log'}")
    main_nv, _ = nvidia_roles(sysinfo.get("nvidia") or [])
    if main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    stop_ollama()
    _, nv_cuda, _ = pick_devices(list_devices(bld / "bin", env)[0])
    if not nv_cuda:
        die("the 1080 Ti isn't visible to CUDA")
    shapes = {k: c for k, c in moe_shapes(model).items() if k[0] in MOE_KERNEL_KEYS}
    rows, chosen = [], {}
    for t, key in MOE_KERNEL_KEYS.items():
        ts = {k: c for k, c in shapes.items() if k[0] == t}
        if not ts:
            continue
        spec = ",".join(f"{t}:{m}:{k}" for (_, m, k) in ts)
        pat = (f"type_a={t},type_b=f32,m=({'|'.join(str(m) for m in sorted({m for _, m, _ in ts}))}),n=1,"
               f"k=({'|'.join(str(k) for k in sorted({k for _, _, k in ts}))}),bs=\\[1,1\\],nr=\\[1,1\\]")
        nbytes = sum(c * m * k * BPW[t] / 8 for (_, m, k), c in ts.items())
        say(f"\n[moe-kernels] {t} on the 1080 Ti: {len(ts)} shapes, {nbytes / 1e9:.2f} GB per token across all layers")
        res = {}
        for c in range(0, DUO_CFGS + (4 if t == "q8_0" else 1)):  # q8_0 also has patch 0016's 16-byte kernel, 9-11
            e = dict(env, DUO_MMV_SHAPES=spec, DUO_MMV_NS="1", **({key: str(c)} if c else {}))
            row = {"type": t, "cfg": c}
            if c:
                rc, out = run([tb, "test", "-o", "MUL_MAT", "-b", nv_cuda["id"], "-p", pat], env=e, capture=True)
                (logs / f"moe-kernels-check-{t}-{c}.log").write_text(out)
                ok, bad = len(re.findall(r"MUL_MAT\(.*\):\s.*OK", out)), len(re.findall(r"MUL_MAT\(.*\):\s.*FAIL", out))
                row["check"] = "ok" if ok and not bad else f"{bad} of {ok + bad} shapes wrong" if bad else "didn't run"
                if row["check"] != "ok":
                    say(f"     shape {c}: {row['check']}, skipped")
                    rows.append(row)
                    continue
            rc, out = run([tb, "perf", "-o", "MUL_MAT", "-b", nv_cuda["id"], "-p", pat], env=e, capture=True)
            (logs / f"moe-kernels-perf-{t}-{c}.log").write_text(out)
            best = perf_rows(out)
            miss = [k for k in ts if (t, k[1], 1, k[2]) not in best]
            if miss:
                row["check"] = row.get("check", "ok") + f", {len(miss)} shapes not timed"
                rows.append(row)
                say(f"     shape {c}: {len(miss)} shapes not timed, skipped")
                continue
            us = sum(cnt * best[(t, m, 1, k)] for (_, m, k), cnt in ts.items())
            row.update(check=row.get("check", "ok"), ms=round(us / 1000, 3), gbs=round(nbytes / (us * 1e-6) / 1e9))
            res[c] = row["ms"]
            rows.append(row)
            say(f"     {'llama.cpp own' if not c else f'shape {c} ({duo_cfg_desc(c)})'}: {row['ms']} ms, {row['gbs']} GB/s")
        if 0 in res and len(res) > 1:
            c_best = min((c for c in res if c), key=lambda c: res[c])
            if res[c_best] < res[0] * 0.97:
                chosen[key] = c_best
    (work / "moe-kernel.json").write_text(json.dumps(chosen))
    L = ["# The 1080 Ti's mat-vec block shapes for Qwen4 (patch 0016)", "",
         f"Date: {time.strftime('%Y-%m-%d %H:%M')}. Every {', '.join(MOE_KERNEL_KEYS)} weight one written token multiplies by, "
         "one token at a time, with llama.cpp's kernel test, summed over the whole model. Small weights fit in the 1080 Ti's "
         "2.75 MB cache when timed alone, so their GB/s reads high; moe-time below is the real test.", "",
         "| Weights | Block shape | Check | ms per token | GB/s |", "|---|---|---|---|---|"]
    for r in rows:
        label = "llama.cpp own" if not r["cfg"] else f"{r['cfg']}: {duo_cfg_desc(r['cfg'])}"
        L.append(f"| {r['type']} | {label} | {r.get('check', 'ok')} | {r.get('ms', '-')} | {r.get('gbs', '-')} |")
    L += ["", "Chosen: " + (", ".join(f"{k}={v} ({duo_cfg_desc(v)})" for k, v in chosen.items()) if chosen else
                            "nothing beat llama.cpp's own by 3%") + ". Saved in work/moe-kernel.json, used only by moe-time."]
    (ROOT / "moe-kernels-results.md").write_text("\n".join(L) + "\n")
    say(f"\n  Kernel table: {ROOT / 'moe-kernels-results.md'}")
    if chosen:
        say("\n[moe-kernels] now Qwen4 itself, with and without the chosen shapes")
        cmd_moe_time(args)
    else:
        say("Nothing to try in Qwen4 itself. Send me moe-kernels-results.md.")


DUO_CFGS = 8
DUO_CFG_SHAPES = {1: (1, 1), 2: (2, 1), 3: (4, 1), 4: (8, 1), 5: (1, 2), 6: (2, 2), 7: (4, 2), 8: (2, 4)}  # patch 0008's table


def duo_cfg_desc(c):
    if c > DUO_CFGS:
        n = (1, 2, 4)[c - DUO_CFGS - 1]
        return f"16-byte kernel, {n} row{'s' if n > 1 else ''} a warp"
    w, r = DUO_CFG_SHAPES[c]
    return f"{w} warp{'s' if w > 1 else ''} x {r} row{'s' if r > 1 else ''}"


def cmd_moe_time(args):
    """where one written token's time goes for a 30-35B mixture-of-experts model on both cards, against what each card
    must read for it at its memory speed. Read-only: stops the engine while it runs and starts it again after"""
    work = Path(args.work).expanduser().resolve()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    model = find_moe_model(args, work)
    lay = moe_layout(gguf_tensor_bytes(model))
    say(f"\n[moe-time] {model.name}: {len(lay['layers'])} layers, {lay['n_exp']} experts, {lay['used']} per token")
    sysinfo = detect_system()
    bld, cfg = build(work, args.jobs, want_cuda=not args.no_cuda, archs=cuda_archs(sysinfo.get("nvidia") or []))
    bin_dir = bld / "bin"
    env = lib_env(cfg)
    main_nv, _ = nvidia_roles(sysinfo.get("nvidia") or [])
    if cfg.get("cuda") and main_nv:
        env["CUDA_VISIBLE_DEVICES"] = main_nv["uuid"]
    graphs_build = cuda_graphs_in_build(work, bld, args.jobs, env) if cfg.get("cuda") else "no CUDA build"
    say(f"  patches 0013 and 0015 (1080 Ti graphs and kernel timer): {graphs_build}")
    stop_ollama()  # the engine and its watchers start again when this ends, however it ends
    amd, nv_cuda, nv_vk = pick_devices(list_devices(bin_dir, env)[0])
    nv = nv_cuda or nv_vk
    if not amd:
        die("the Radeon isn't visible to the engine")
    devices = f"{amd['id']},{nv['id']}" if nv else amd["id"]
    ctx = args.ctx if "--ctx" in sys.argv else 32768
    argv = ["--device", devices, "-c", str(ctx), "-np", "1"] + BASE + ["-ub", "512", "-b", "2048", "--fit", "on"]
    base_env = dict(env, DUO_FAST_HANDOFF="1", **kernel_env(work))
    say(f"  {devices}, context {ctx // 1024}K, no drafter. Loads of about two minutes each: each card's part of a token "
        "(with and without moe-kernels' block shapes, if it chose any), then each kernel on both cards.")

    def load(name, e):
        log = logs / f"moe-time-{name}.log"
        r = {"name": name}
        try:
            with Server(bin_dir, model, argv, dict(base_env, **e), log) as s:
                post(s.url + "/completion", {"prompt": STORY, "n_predict": 32, "temperature": 0, "cache_prompt": False})
                r["decode"] = decode_speed(s.url, 256, 2)
            r["ok"] = True
        except Exception as ex:
            r["ok"], r["error"] = False, str(ex)[-600:]
            say(f"     FAILED: {str(ex)[-300:]}")
        r["txt"] = log.read_text(errors="replace") if log.exists() else ""
        return r

    t = load("timing", {"DUO_SPLIT_TIMING": "64"})
    if not t["ok"]:
        die(f"the model didn't run: {t.get('error')}. Log: {logs / 'moe-time-timing.log'}")
    kpick = moe_kernel_env(work)  # patch 0016's shapes, if moe-kernels chose any: with them, then without again for the noise
    tk = load("timing-shapes", dict(kpick, DUO_SPLIT_TIMING="64")) if kpick else None
    t2 = load("timing-again", {"DUO_SPLIT_TIMING": "64"}) if kpick else None
    # CUDA graphs on the 1080 Ti (patch 0013) ran on Dec 21 and changed nothing: 2012 of 2048 steps were graphs, 7.4 ms either way.
    # So the 1080 Ti's time is in its kernels, and patch 0015 times each of them
    p = load("kernels", {**kpick, "GGML_VK_PERF_LOGGER": "1", "GGML_VK_PERF_LOGGER_FREQUENCY": str(MOE_FREQ),
                         **({"DUO_CUDA_PERF": "1"} if nv and nv["id"].startswith("CUDA") else {})})

    n_layer = len(lay["layers"])
    order = [amd["id"]] + ([nv["id"]] if nv else [])
    ldev, ldev_how = layer_devices(t["txt"], lay, order)
    per_dev = {}
    for il, (dense, exp) in enumerate(lay["layers"]):
        d = ldev.get(il, "?")
        a = per_dev.setdefault(d, {"layers": 0, "dense": 0.0, "experts": 0.0, "output": 0.0})
        a["layers"] += 1
        a["dense"] += dense
        a["experts"] += exp * lay["used"] / lay["n_exp"]
    od = ldev.get(n_layer, "?")
    per_dev.setdefault(od, {"layers": 0, "dense": 0.0, "experts": 0.0, "output": 0.0})["output"] += lay["output"]
    gbs = lambda d: CARD_GBS["amd"] if d == amd["id"] else CARD_GBS["nvidia"] if d.startswith(("CUDA", "Vulkan")) else 50.0
    for d, a in per_dev.items():
        a["bytes"] = a["dense"] + a["experts"] + a["output"]
        a["ideal_ms"] = a["bytes"] / (gbs(d) * 1e9) * 1000
    tm = split_timing(t["txt"])
    tps = (t.get("decode") or {}).get("tps") or 0
    wall = 1000 / tps if tps else None
    vk = moe_vk_perf(p["txt"], per_dev.get(amd["id"], {}).get("layers"), lay["exp_tensors"]) if p["ok"] else {}
    total_bytes = sum(a["bytes"] for a in per_dev.values())
    floor = sum(a["ideal_ms"] for a in per_dev.values())

    G = lambda b: f"{b / 1e9:.2f} GB"
    L = [f"# Where one written token's time goes: {model.name}", "",
         f"Date: {time.strftime('%Y-%m-%d %H:%M')}. {devices}, context {ctx // 1024}K, no drafter, layers shared by --fit, "
         f"{lay['used']} of {lay['n_exp']} experts per token. Which card holds which layers: {ldev_how}.", "",
         f"**Writing speed: {tps} tok/s, {round(wall, 2) if wall else '-'} ms per token.** Each token has to read "
         f"{G(total_bytes)} of weights. At each card's full memory speed that takes {floor:.2f} ms, a ceiling of "
         f"{round(1000 / floor) if floor else '-'} tok/s without a drafter.", "",
         "## What each card reads per token", "",
         "| Device | Layers | Attention and router | Experts (only the ones chosen) | Output layer | Floor at full memory speed |",
         "|---|---|---|---|---|---|"]
    for d, a in sorted(per_dev.items()):
        L.append(f"| {d} | {a['layers']} | {G(a['dense'])} | {G(a['experts'])} | {G(a['output'])} | {a['ideal_ms']:.2f} ms |")
    L += ["", "## One token, in ms", "", "| Part | Measured | Floor | Above the floor |", "|---|---|---|---|"]
    rows = []
    for d in [k for k in tm if not k.endswith(" parts") and k not in ("hand-offs", "hand-off count", "other", "total")]:
        a = per_dev.get(d)
        rows.append((f"{d} computing (its kernels and the gaps between them)", tm[d], a["ideal_ms"] if a else 0.0))
    if "hand-offs" in tm:
        rows.append((f"hand-offs between the cards ({tm.get('hand-off count', '?')} per token)", tm["hand-offs"], 0))
    if "other" in tm:
        rows.append(("scheduler between the cards' parts", tm["other"], 0))
    if wall and tm.get("total"):
        rows.append(("outside the model (sampling, the server, building the step)", round(wall - tm["total"] * 1.0, 2), 0))
    for name, ms, ideal in rows:
        L.append(f"| {name} | {ms:.2f} | {ideal:.2f} | {ms - ideal:.2f} |")
    if wall:
        L.append(f"| **total** | **{wall:.2f}** | **{floor:.2f}** | **{wall - floor:.2f}** |")
    L += ["", "The timed run syncs after each card's part, which costs a little: its own total was "
          f"{tm.get('total', '-')} ms per token."]
    if vk:
        rad = tm.get(amd["id"])
        L += ["", f"## The Radeon's kernels, per token", "",
              f"{vk['kernels']} kernels per token, {vk['kernel_ms']:.2f} ms of kernel time"
              + (f" inside the Radeon's {rad:.2f} ms. The other {rad - vk['kernel_ms']:.2f} ms is the Radeon waiting between "
                 "kernels: launching them, the barriers between them, and handing the work to the driver." if rad else ".")
              + " (The kernel timer adds a little to each kernel.)", "",
              "| Kind | Kernels | ms | GB/s read | Floor ms |", "|---|---|---|---|---|"]
        for cls, r in sorted(vk["classes"].items(), key=lambda kv: -kv[1]["ms"]):
            L.append(f"| {cls} | {r['calls']} | {r['ms']:.3f} | {r.get('gbs', '-')} | {r.get('ideal_ms', '-')} |")
        L += ["", "Slowest kernels of each kind:", ""]
        for cls, r in sorted(vk["classes"].items(), key=lambda kv: -kv[1]["ms"]):
            L.append(f"- {cls}: " + "; ".join(f"{n} {ms} ms ({c}x)" for n, ms, c in r["top"]))
    cu = moe_vk_perf(p["txt"], per_dev.get(nv["id"], {}).get("layers") if nv else None, lay["exp_tensors"],
                     header="CUDA Timings", gbs_card=CARD_GBS["nvidia"],
                     parts=tm.get(f"{nv['id']} parts", 1.0)) if p["ok"] and nv else {}
    if cu:
        cud = tm.get(nv["id"])
        L += ["", "## The 1080 Ti's kernels, per token", "",
              f"{cu['kernels']} kernels per token, {cu['kernel_ms']:.2f} ms of kernel time"
              + (f" inside the 1080 Ti's {cud:.2f} ms." if cud else ".")
              + " (Patch 0015 times each kernel with CUDA events, which adds a little to each.)", "",
              "| Kind | Kernels | ms | GB/s read | Floor ms |", "|---|---|---|---|---|"]
        for cls, r in sorted(cu["classes"].items(), key=lambda kv: -kv[1]["ms"]):
            L.append(f"| {cls} | {r['calls']} | {r['ms']:.3f} | {r.get('gbs', '-')} | {r.get('ideal_ms', '-')} |")
        L += ["", "Slowest 1080 Ti kernels of each kind:", ""]
        for cls, r in sorted(cu["classes"].items(), key=lambda kv: -kv[1]["ms"]):
            L.append(f"- {cls}: " + "; ".join(f"{n} {ms} ms ({c}x)" for n, ms, c in r["top"]))
    elif p["ok"] and nv and nv["id"].startswith("CUDA"):
        L += ["", "The 1080 Ti's kernel timer (patch 0015) printed nothing: is the build up to date?"]
    if not p["ok"]:
        L += ["", f"The kernel timing load failed: {p.get('error')}"]
    elif not vk:
        blocks = re.findall(r"Vulkan Timings:\n(.*?)\nTotal time", p["txt"], re.S)
        L += ["", f"The Radeon's kernel timer printed {len(blocks)} reports, and none looked like a written token. "
              "The last one, for me to read:", "", "```"] + (blocks[-1].splitlines()[:40] if blocks else ["(none)"]) + ["```"]
    ab = None
    if kpick:
        sp = lambda r: (r.get("decode") or {}).get("tps") if r and r.get("ok") else None
        base = [x for x in (sp(t), sp(t2)) if x]
        kt = sp(tk)
        tkt = split_timing(tk["txt"]) if tk and tk["ok"] else {}
        t2t = split_timing(t2["txt"]) if t2 and t2["ok"] else {}
        noise = round(abs(base[0] - base[1]), 1) if len(base) == 2 else None
        ref = sum(base) / len(base) if base else None
        seen = bool(tk and re.search(r"duo (q8_0|q5_K|q6_K) mat-vec block shape|duo q8_0 16-byte kernel", tk["txt"]))
        win = bool(kt and ref and seen and kt > ref * 1.03 and (noise is None or kt - ref > noise))
        cuid = nv["id"] if nv else "-"
        ab = {"env": kpick, "base": base, "shapes": kt, "seen": seen, "noise": noise, "win": win}
        L += ["", "## The 1080 Ti's new kernels in Qwen4 (patch 0016)", "",
              "Chosen by moe-kernels: " + ", ".join(f"{k}={v} ({duo_cfg_desc(int(v))})" for k, v in kpick.items()) + ". The kernel table above was "
              "timed with them on.", "",
              "| Run | Writes tok/s | 1080 Ti ms per token |", "|---|---|---|",
              f"| llama.cpp's own | {sp(t) or '-'} | {tm.get(cuid, '-')} |",
              f"| new shapes | {kt or ('failed: ' + ' '.join(str((tk or {}).get('error', '')).split())[-120:])} | {tkt.get(cuid, '-')} |",
              f"| llama.cpp's own, again | {sp(t2) or '-'} | {t2t.get(cuid, '-')} |", ""]
        if not seen and tk and tk["ok"]:
            L.append("The engine log doesn't show the new shapes in use: is the build up to date?")
        elif win:
            L.append(f"**The new shapes win: {round(ref, 1)} -> {kt} tok/s** (the two runs without them differed by {noise}). "
                     "start-glimmer.sh and start-engine.sh are unchanged.")
        else:
            L.append(f"The new shapes don't beat llama.cpp's own by 3% and by more than the noise ({noise} tok/s).")
    report = ROOT / "moe-time-results.md"
    report.write_text("\n".join(L) + "\n")
    (work / "moe-time.json").write_text(json.dumps({"model": str(model), "layout": {k: v for k, v in lay.items() if k != "layers"},
                                                     "per_dev": per_dev, "timing": tm, "tps": tps, "vk": vk,
                                                     "layer_devices": ldev, "how": ldev_how, "cuda_kernels": cu,
                                                     "shapes_ab": ab}, indent=1, default=str))
    say(f"\n  Report: {report}\nDone. Send me moe-time-results.md.")


def main():
    import atexit
    atexit.register(restart_stopped_units)
    dropped = [k for k in VK_ONLY_VARS if k in os.environ]
    for k in dropped:
        os.environ.pop(k)
    if dropped:
        say(f"  ({' and '.join(dropped)} limit Vulkan to one driver in your session. Cleared for this run only, so all cards show up.)")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    ap.add_argument("--work", default=str(ROOT / "work"), help="where the build, models and logs go")
    ap.add_argument("--model", help="a Qwen4-35B-A3B GGUF you already have (the first file if it is split)")
    ap.add_argument("--ollama", help="use the GGUF Ollama already downloaded, e.g. qwen4:35b-a3b")
    ap.add_argument("--hf-repo", default=DEFAULT_REPO)
    ap.add_argument("--quant", default=DEFAULT_QUANT)
    ap.add_argument("--ctx", type=int, default=131072, help="context for the speed tests (default 131072)")
    ap.add_argument("--only", help="comma list of profiles: stock,vulkan-fit,duo,gaming")
    ap.add_argument("--quick", action="store_true", help="shorter benchmark, no MTP or context sweep")
    ap.add_argument("--no-cuda", action="store_true", help="build Vulkan only")
    ap.add_argument("--bin-dir", help=argparse.SUPPRESS)
    ap.add_argument("--scale", type=float, default=1.0, help=argparse.SUPPRESS)
    ap.add_argument("--extra", default="", help=argparse.SUPPRESS)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--no-side", action="store_true", help="skip the side model even if a third NVIDIA card is plugged in")
    ap.add_argument("--side-model", help="a small GGUF for the side card instead of downloading Qwen3.5-2B or -4B")
    ap.add_argument("--glimmer-model", help="Glimmer 1.5 GGUF you already have")
    ap.add_argument("--glimmer-draft", help="Glimmer 1.5 DFlash-2 draft GGUF you already have")
    ap.add_argument("--timing-only", action="store_true", help="glimmer-tune: only time each card's part of a written token")
    ap.add_argument("--kernels", nargs=2, type=int, metavar=("ONE", "CHECKS"), help="kernel-turns: test these 1080 Ti options instead of kernel-bench's choice")
    ap.add_argument("--tensor", action="store_true", help="glimmer-tune: also try tensor parallelism (slower on the 7800 XT + 1080 Ti on Dec 20)")
    ap.add_argument("--pair", help="giant-test: which model pairs, comma list of qwen15,qwen3 (default both)")
    ap.add_argument("--gen", type=int, default=256, help="giant-test: tokens the giant writes per prompt")
    ap.add_argument("--hermes-dir", action="append", help="ideas: where Hermes keeps its saved jobs (default ~/.hermes)")
    ap.add_argument("--qwen-draft", help="Qwen4-35B-A3B DFlash-2 draft GGUF you already have")
    ap.add_argument("--gaming-model", help="small model for gaming mode: an Ollama name (default qwen3.5:9b) or a .gguf path")
    ap.add_argument("--side-quant", help="quant to download for the side card (default Q4_K_M, Q8_0 on 8 GB cards)")
    sub.add_parser("side", help="only set up the small side model on a spare NVIDIA card (a P620 or T1000)")
    sub.add_parser("turns", help="after a full run: try placements and batch sizes for the fastest Hermes turns")
    sub.add_parser("glimmer", help="test Glimmer 1.5 (with and without DFlash-2) against the current Qwen engine as the local worker")
    sub.add_parser("glimmer-tune", help="tune Glimmer 1.5 on both cards: drafting depth, prompt batch, context (--tensor: tensor parallel too)")
    sub.add_parser("dflash", help="test a DFlash-2 drafter on the Qwen engine as start-engine.sh runs it now")
    sub.add_parser("profile", help="time each GPU step while a prompt is read, with and without the drafters (after dflash)")
    sub.add_parser("rebuild", help="build the engine again with the current patches, without the benchmark")
    sub.add_parser("kernel-bench", help="how fast each card's kernels read each weight type, against its memory speed")
    lv = sub.add_parser("live", help="every request the engine serves, from its journal: reused, read, written, speed (Ctrl+C to stop)")
    lv.add_argument("--since", help='show past requests instead of following, e.g. --since "2 hours ago"')
    ck = sub.add_parser("checkpoints", help="a restart point every N prompt tokens (patch 0010), so a new job reuses its prompt up to a change; 0 = off")
    ck.add_argument("n", type=int, help="step in tokens, e.g. 2048; 0 takes it out")
    pd = sub.add_parser("prompt-diff", help="log where each new prompt first differs from the one the engine holds (on/off)")
    pd.add_argument("state", choices=["on", "off"])
    cr = sub.add_parser("cache-reuse", help="reuse matching stretches of a new chat's prompt even after a difference near its start (0 = off)")
    cr.add_argument("n", type=int, help="smallest stretch to reuse, in tokens, e.g. 256; 0 takes it out")
    sub.add_parser("moe-kernels", help="the 1080 Ti's block shapes for Qwen4's q8_0, q5_K and q6_K weights (patch 0016), checked and timed, then moe-time with and without them")
    sub.add_parser("moe-time", help="where one written token's time goes for Qwen4-35B-A3B on both cards, against each card's memory speed (asks before downloading it; --model for another MoE)")
    sub.add_parser("glimmer-baseline", help="Glimmer on one card vs both, drafter on/off/on the CPU, idle gap, KV by layer type, a 5-step coding task")
    sub.add_parser("check-fix", help="the 1080 Ti's block shapes for 2-8 positions per weight type (patch 0017), then Glimmer drafting 4 and 6 with and without them, and drafting up to 12 cut by the drafter's confidence")
    sub.add_parser("layer-share", help="more of Glimmer's layers on the Radeon (77-89%%) until it is full, KV and drafter as now; switches start-glimmer.sh only on a 2%% win on full turns")
    cmp_ = sub.add_parser("check-cm", help="patch 0020: the Radeon's matrix-core check of up to 16 positions against the CPU and today's kernels, then Glimmer drafting 4-15 with it")
    cmp_.add_argument("--kernels-only", action="store_true", help="only the kernel timings and the check against the CPU, not the Glimmer runs")
    sub.add_parser("draft-info", help="what the Glimmer drafter file is (quant, layers, vocab, head, d2t), from its headers alone; seconds, no GPU")
    sub.add_parser("draft-tune", help="shrink the drafter 11 ms: smaller copies, placement, draft-vocab, CUDA graphs, kept only on a full-turn win")
    sub.add_parser("tree-probe", help="what a tree of the drafter's guesses would keep against a single line, from Glimmer's real replies (patch 0019)")
    sub.add_parser("check-time", help="where one drafter check's time goes at drafting 4, 6 and 8: the big model, the drafter, and the time between decodes (patch 0015)")
    ccp = sub.add_parser("check-cost", help="what a drafter check costs on each card at 1-16 positions, patches 0014 and 0018 on the Radeon, then Glimmer with the fastest")
    ccp.add_argument("--kernels-only", action="store_true", help="only the kernel timings and the check against the CPU, not the Glimmer runs")
    sub.add_parser("giant-test", help="the core hypothesis test (ideas/CORE.md): does a giant MoE need its routed experts only on hard tokens? (--pair qwen15,qwen3)")
    sub.add_parser("ideas", help="the three cheap tests of the new engine ideas (ideas/README.md); read-only (--hermes-dir DIR)")
    cdp = sub.add_parser("copy-draft", help="copy drafting in front of DFlash-2 in start-glimmer.sh (on/off). On Dec 21 it broke prompt reuse for new Hermes jobs: keep it off")
    cdp.add_argument("state", choices=["on", "off"])
    cdp.add_argument("--match", type=int, default=8)
    cdp.add_argument("--max", type=int, default=16)
    cdp.add_argument("--min", type=int, default=4)
    sub.add_parser("use-glimmer", help="make start-engine.sh (Hermes' engine) run Glimmer; the Qwen script is kept")
    sub.add_parser("use-qwen", help="make start-engine.sh run Qwen again")
    sub.add_parser("two-workers", help="two Glimmer workers at once (-np 2, one shared context pool) against one at a time")
    sub.add_parser("prompt-tune", help="how fast Glimmer reads each Hermes turn with different prompt batch sizes, keeps the fastest")
    sub.add_parser("kernel-turns", help="full Glimmer worker turns with the 1080 Ti kernels kernel-bench chose against the ones before")
    ks = sub.add_parser("kernel-set", help="put a 1080 Ti q4_K kernel choice into start-glimmer.sh, e.g. kernel-set 15 14")
    ks.add_argument("one", type=int)
    ks.add_argument("checks", type=int)
    sub.add_parser("glimmer-split", help="share Glimmer's layers between the cards by hand, more on the Radeon, and keep the fastest")
    sub.add_parser("radeon-tune", help="try the Radeon's q4_K mat-vec settings (patch 0009) inside Glimmer and keep the fastest")
    sub.add_parser("speed", help="after dflash: try Vulkan switches, drafted tokens, batch size and threads on the current engine")
    sub.add_parser("gaming", help="compare gaming-mode models on the 1080 Ti: the 35B against a small one (--gaming-model)")
    rp = sub.add_parser("replay", help="Hermes-style multi-turn test against any OpenAI-style server")
    rp.add_argument("--url", required=True, help="e.g. http://localhost:8080 or http://localhost:11434 for Ollama")
    rp.add_argument("--model-name", default="local", help="model name the server expects (Ollama needs it)")
    rp.add_argument("--turns", type=int, default=10)
    rp.add_argument("--api-key")
    argv = sys.argv[1:]
    for c in ("side", "turns", "gaming", "glimmer", "glimmer-tune", "dflash", "profile", "speed", "rebuild", "kernel-bench", "radeon-tune", "glimmer-split", "kernel-turns", "prompt-tune", "two-workers", "ideas", "giant-test", "glimmer-baseline", "check-cost", "check-time", "check-fix", "tree-probe", "check-cm", "layer-share", "draft-info", "draft-tune"):  # these take the main options, so `./install.sh turns --model X` works in any order
        if c in argv:
            argv = [a for a in argv if a != c] + [c]
    if "kernel-set" in argv:  # it takes two numbers of its own, so it and they go last
        i = argv.index("kernel-set")
        argv = argv[:i] + argv[i + 3:] + argv[i:i + 3]
    if "checkpoints" in argv:  # one number of its own
        i = argv.index("checkpoints")
        argv = argv[:i] + argv[i + 2:] + argv[i:i + 2]
    if "prompt-diff" in argv:  # one word of its own
        i = argv.index("prompt-diff")
        argv = argv[:i] + argv[i + 2:] + argv[i:i + 2]
    if "cache-reuse" in argv:  # one number of its own
        i = argv.index("cache-reuse")
        argv = argv[:i] + argv[i + 2:] + argv[i:i + 2]
    args = ap.parse_args(argv)
    if sys.platform != "linux":
        die("this engine is for the Linux desktop")
    if args.cmd == "replay":
        cmd_replay(args)
    elif args.cmd == "side":
        cmd_side(args)
    elif args.cmd == "turns":
        cmd_turns(args)
    elif args.cmd == "gaming":
        cmd_gaming(args)
    elif args.cmd == "glimmer":
        cmd_glimmer(args)
    elif args.cmd == "glimmer-tune":
        cmd_glimmer_tune(args)
    elif args.cmd == "dflash":
        cmd_dflash(args)
    elif args.cmd == "profile":
        cmd_profile(args)
    elif args.cmd == "speed":
        cmd_speed(args)
    elif args.cmd == "rebuild":
        cmd_rebuild(args)
    elif args.cmd == "kernel-bench":
        cmd_kernel_bench(args)
    elif args.cmd == "radeon-tune":
        cmd_radeon_tune(args)
    elif args.cmd == "glimmer-split":
        cmd_glimmer_split(args)
    elif args.cmd == "kernel-turns":
        cmd_kernel_turns(args)
    elif args.cmd == "kernel-set":
        cmd_kernel_set(args)
    elif args.cmd == "two-workers":
        cmd_two_workers(args)
    elif args.cmd == "checkpoints":
        cmd_checkpoints(args)
    elif args.cmd == "prompt-diff":
        cmd_prompt_diff(args)
    elif args.cmd == "moe-kernels":
        cmd_moe_kernels(args)
    elif args.cmd == "moe-time":
        cmd_moe_time(args)
    elif args.cmd == "glimmer-baseline":
        cmd_glimmer_baseline(args)
    elif args.cmd == "check-cost":
        cmd_check_cost(args)
    elif args.cmd == "check-time":
        cmd_check_time(args)
    elif args.cmd == "check-fix":
        cmd_check_fix(args)
    elif args.cmd == "tree-probe":
        cmd_tree_probe(args)
    elif args.cmd == "check-cm":
        cmd_check_cm(args)
    elif args.cmd == "layer-share":
        cmd_layer_share(args)
    elif args.cmd == "draft-info":
        cmd_draft_info(args)
    elif args.cmd == "draft-tune":
        cmd_draft_tune(args)
    elif args.cmd == "giant-test":
        cmd_giant_test(args)
    elif args.cmd == "ideas":
        cmd_ideas(args)
    elif args.cmd == "copy-draft":
        cmd_copy_draft(args)
    elif args.cmd == "cache-reuse":
        cmd_cache_reuse(args)
    elif args.cmd == "live":
        cmd_live(args)
    elif args.cmd in ("use-glimmer", "use-qwen"):
        cmd_use(args, args.cmd[4:])
    elif args.cmd == "prompt-tune":
        cmd_prompt_tune(args)
    else:
        cmd_all(args)


if __name__ == "__main__":
    main()
