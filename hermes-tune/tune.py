#!/usr/bin/env python3
"""Hermes tune: find the fastest llama-server (Vulkan) settings for Qwen4-35B-A3B on the desktop.

It tries, at 128K context (and 96K as a fallback):
  - both cards (RX 7800 XT + GTX 1080 Ti): llama.cpp's own --fit placement, then a hand search over
    --tensor-split and --n-cpu-moe, then batch size and MTP drafting on the winner
  - 1080 Ti alone (the gaming profile): --fit, then a --n-cpu-moe search
Each setup is scored on a Hermes-like turn: about 3,000 new prompt tokens plus 300 generated tokens,
measured at about 14K tokens of context. The winner also gets one long-prompt check near the full window.

    ./run.sh                      # everything
    ./run.sh --quick              # shorter search, no long-prompt check
    ./run.sh --model PATH.gguf    # a model file you already have
    ./run.sh --ollama qwen4:35b-a3b   # the GGUF Ollama already downloaded
    ./run.sh --server PATH/llama-server   # a llama-server you already built (must be a Vulkan build)

It writes, in this folder:
  results.md / results.json   every setup it tried and what won
  start-normal.sh             the winning both-cards server on port 8080
  start-gaming.sh             the 1080 Ti-only server on port 8080
  hermes-llm.sh               switch between them: ./hermes-llm.sh normal | gaming | stop | status
  hermes-config.yaml          the matching Hermes settings to merge into Hermes's config.yaml

Only the Python standard library is used. Linux only. Nothing outside this folder changes unless you say yes.
"""

from __future__ import annotations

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
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = 8080
ALIAS = "qwen4-35b-a3b"
NEW_TOKENS, GEN_TOKENS = 3000, 300          # one Hermes turn: tool output in, reply out
TIGHT_BONUS = 1.15                          # 96K must be this much faster than 128K to win
CTX_MAIN, CTX_FALLBACK = 131072, 98304


# ------------------------------------------------------------------ console

def say(msg=""):
    print(msg, flush=True)


def die(msg):
    say(f"\nERROR: {msg}")
    sys.exit(1)


def ask(q, default=False):
    if os.environ.get("TUNE_YES") == "1":
        return True
    if not sys.stdin.isatty():
        return default
    a = input(f"{q} [{'Y/n' if default else 'y/N'}] ").strip().lower()
    return default if not a else a.startswith("y")


def sh(cmd, timeout=120):
    try:
        p = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           errors="replace", timeout=timeout)
        return p.returncode, p.stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)


# ------------------------------------------------------------------ llama-server

def duo_lib(server):
    """The duo engine's build may link its own CUDA 12 libraries; point the loader at them like its start scripts do."""
    for w in (ROOT.parent / "work", ROOT.parent / "duo-engine" / "work"):
        if w in server.parents:
            libs = sorted(w.glob("cuda-12*/lib64"), reverse=True)
            if libs and str(libs[0]) not in os.environ.get("LD_LIBRARY_PATH", ""):
                os.environ["LD_LIBRARY_PATH"] = str(libs[0]) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")


def find_server(arg, work):
    if arg:
        p = Path(arg).expanduser()
        if p.is_dir():
            p = p / "llama-server"
        if not p.is_file():
            die(f"no llama-server at {p}")
        return p
    # the duo engine's own build comes first: this folder sits inside the duo-engine repo
    duo = [ROOT.parent / "work" / "build", ROOT.parent / "duo-engine" / "work" / "build"]
    cands = []
    for d in duo:
        if d.is_dir():
            cands += [str(p) for p in sorted(d.rglob("llama-server")) if p.is_file() and os.access(p, os.X_OK)]
    cands.append(shutil.which("llama-server"))
    for d in [work / "llama-bin", Path.home() / "llama.cpp" / "build" / "bin", Path.home() / "src" / "llama.cpp" / "build" / "bin",
              Path.home() / "llama.cpp", ROOT.parent / "radeon-moe-cache" / "work",
              Path("/opt/llama.cpp"), Path("/usr/local/bin")]:
        if d.is_dir():
            cands += [str(p) for p in d.rglob("llama-server") if p.is_file() and os.access(p, os.X_OK)]
    for c in filter(None, cands):
        duo_lib(Path(c))
        rc, out = sh([c, "--list-devices"], 60)
        if re.search(r"Vulkan\d+:", out):
            say(f"  using {c}")
            return Path(c)
        say(f"  skipping {c}: it has no Vulkan devices (not a Vulkan build?)")
    return download_server(work)


def download_server(work):
    say("\n  No Vulkan llama-server found on this PC.")
    say("  I can download llama.cpp's official prebuilt Linux Vulkan build from github.com/ggml-org/llama.cpp (about 50 MB),")
    say(f"  into {work / 'llama-bin'}. Nothing is installed system-wide.")
    if not ask("  Download it?", default=True):
        die("no llama-server. Build llama.cpp with -DGGML_VULKAN=ON and pass --server PATH")
    try:
        req = urllib.request.Request("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
                                     headers={"User-Agent": "hermes-tune", "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            rels = json.load(r)
    except (urllib.error.URLError, OSError, ValueError) as e:
        die(f"cannot reach GitHub ({e}). Download a Vulkan build of llama.cpp yourself and pass --server PATH")
    asset = None
    for rel in rels:
        for a in rel.get("assets", []):
            if re.search(r"bin-ubuntu-vulkan-x64\.(tar\.gz|zip)$", a["name"]):
                asset = a
                break
        if asset:
            say(f"  release {rel.get('tag_name')}: {asset['name']}")
            break
    if not asset:
        die("no Linux Vulkan build in the recent llama.cpp releases. Build it with -DGGML_VULKAN=ON and pass --server PATH")
    dest = work / "llama-bin"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    arc = work / asset["name"]
    with urllib.request.urlopen(urllib.request.Request(asset["browser_download_url"], headers={"User-Agent": "hermes-tune"}),
                                timeout=300) as r, open(arc, "wb") as f:
        shutil.copyfileobj(r, f)
    safe_extract(arc, dest)
    arc.unlink()
    hits = [p for p in dest.rglob("llama-server") if p.is_file()]
    if not hits:
        die("the download has no llama-server in it")
    for p in hits[0].parent.iterdir():
        if p.is_file() and not p.suffix:
            p.chmod(0o755)
    rc, out = sh([hits[0], "--list-devices"], 60)
    if not re.search(r"Vulkan\d+:", out):
        die("the downloaded llama-server sees no Vulkan GPU. Is the Vulkan loader installed "
            "(libvulkan1 / vulkan-icd-loader plus mesa-vulkan-drivers and the NVIDIA driver)?\n" + out[-1500:])
    return hits[0]


def safe_extract(arc, dest):
    dest = dest.resolve()
    if arc.name.endswith(".zip"):
        with zipfile.ZipFile(arc) as z:
            for m in z.namelist():
                if not (dest / m).resolve().is_relative_to(dest):
                    die(f"unsafe path in download: {m}")
            z.extractall(dest)
    else:
        with tarfile.open(arc) as t:
            for m in t.getmembers():
                if not (dest / m.name).resolve().is_relative_to(dest) or m.issym() or m.islnk() and \
                        not (dest / m.linkname).resolve().is_relative_to(dest):
                    if m.issym() and (dest / Path(m.name).parent / m.linkname).resolve().is_relative_to(dest):
                        continue
                    die(f"unsafe path in download: {m.name}")
            t.extractall(dest)


def server_features(server):
    rc, out = sh([server, "--help"], 60)
    f = {
        "fit": "--fit " in out or "--fit," in out or "-fit," in out,
        "fit_target": "--fit-target" in out,
        "ncmoe": "--n-cpu-moe" in out,
        "fa_onoff": bool(re.search(r"--flash-attn\s+\[on\|off", out)),
        "cache_ram": "--cache-ram" in out,
        "mtp": "draft-mtp" in out,
        "lv": "--verbosity" in out or "-lv," in out,
        "device": "--device" in out,
    }
    if not f["ncmoe"]:
        die("this llama-server has no --n-cpu-moe option, it is too old for Qwen4. Update it or let me download one (remove --server).")
    return f


def list_devices(server):
    rc, out = sh([server, "--list-devices"], 60)
    devs = []
    for line in out.splitlines():
        m = re.match(r"\s*(Vulkan\d+): (.+?) \((\d+) MiB, (\d+) MiB free\)", line)
        if m:
            name = m.group(2)
            vendor = "nvidia" if re.search(r"NVIDIA|GeForce|GTX|RTX", name, re.I) else \
                "amd" if re.search(r"AMD|Radeon|RADV", name, re.I) else "other"
            if re.search(r"llvmpipe|lavapipe|software", name, re.I):
                continue
            devs.append({"id": m.group(1), "name": name, "total": int(m.group(3)), "free": int(m.group(4)), "vendor": vendor})
    return devs, out


# ------------------------------------------------------------------ model

def ollama_blob(name):
    repo, _, tag = name.partition(":")
    tag = tag or "latest"
    if "/" not in repo:
        repo = "registry.ollama.ai/library/" + repo
    elif repo.count("/") == 1:
        repo = "registry.ollama.ai/" + repo
    roots = [os.environ.get("OLLAMA_MODELS", ""), "~/.ollama/models", "/usr/share/ollama/.ollama/models",
             "/var/lib/ollama/models", "/var/lib/ollama/.ollama/models"]
    for r in filter(None, roots):
        root = Path(r).expanduser()
        try:
            layers = json.loads((root / "manifests" / repo / tag).read_text())["layers"]
        except (OSError, ValueError, KeyError):
            continue
        for l in layers:
            if l.get("mediaType") == "application/vnd.ollama.image.model":
                blob = root / "blobs" / l["digest"].replace(":", "-")
                if blob.is_file():
                    return blob
    return None


def ollama_guess():
    if not shutil.which("ollama"):
        return None
    rc, out = sh(["ollama", "list"], 30)
    for line in out.splitlines()[1:]:
        name = line.split()[0] if line.split() else ""
        if re.search(r"qwen4", name, re.I) and re.search(r"35b|a3b", name, re.I):
            b = ollama_blob(name)
            if b:
                return name, b
    return None


def find_model(args, work):
    if args.model:
        p = Path(args.model).expanduser()
        if not p.is_file():
            die(f"model not found: {p}")
        return p, "your file"
    if args.ollama:
        b = ollama_blob(args.ollama)
        if not b:
            die(f"no Ollama model '{args.ollama}'. `ollama list` shows the names. If Ollama keeps models elsewhere, set OLLAMA_MODELS")
        return b, f"Ollama's copy of {args.ollama}"
    roots = [work / "models", Path.home() / "models", Path.home() / "Models", Path.home() / "Downloads",
             Path.home() / ".cache" / "huggingface", Path.home() / ".cache" / "llama.cpp",
             ROOT.parent / "duo-engine" / "work" / "models", ROOT.parent / "radeon-moe-cache" / "work" / "models"]
    for pat in ("*Qwen4-35B-A3B*Q4_K*.gguf", "*Qwen4-35B-A3B*.gguf", "*qwen4*35b*a3b*.gguf"):
        for r in roots:
            if r.is_dir():
                hits = sorted(p for p in r.rglob(pat) if "mmproj" not in p.name.lower()
                              and not re.search(r"-0000[2-9]-of-", p.name) and p.stat().st_size > 5 << 30)
                if hits:
                    return hits[0], "found on disk"
    g = ollama_guess()
    if g:
        say(f"  no GGUF file found, but Ollama has {g[0]}")
        if ask(f"  Use Ollama's copy of {g[0]} ({g[1]})? It is read, not changed.", default=True):
            return g[1], f"Ollama's copy of {g[0]}"
    die("no Qwen4-35B-A3B GGUF found. Pass --model PATH, or --ollama NAME (see `ollama list`).\n"
        "  To download Unsloth's copy: huggingface-cli download unsloth/Qwen4-35B-A3B-GGUF --include '*UD-Q4_K_M*' --local-dir ~/models")


# ------------------------------------------------------------------ server process

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def tail(path, n=12):
    try:
        return "\n".join(Path(path).read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


class Server:
    def __init__(self, server, model, argv, log_path, env=None):
        self.port = free_port()
        self.cmd = [str(server), "-m", str(model)] + argv + ["--host", "127.0.0.1", "--port", str(self.port)]
        self.log_path = log_path
        self.env = env
        self.proc = None

    def __enter__(self):
        self.log = open(self.log_path, "w")
        self.log.write("$ " + " ".join(shlex.quote(c) for c in self.cmd) + "\n")
        self.log.flush()
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT, env=self.env, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < 900:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited ({self.proc.returncode})")
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=5) as r:
                    if r.status == 200:
                        self.load_s = round(time.time() - t0)
                        return self
            except (urllib.error.URLError, OSError, ConnectionError):
                pass
            time.sleep(1)
        raise RuntimeError("server did not start in 15 minutes")

    def __exit__(self, *a):
        self.stop()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGINT)
            try:
                self.proc.wait(40)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        if not self.log.closed:
            self.log.close()
        time.sleep(3)  # let the drivers hand the memory back

    def alive(self):
        return self.proc.poll() is None

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"


# ------------------------------------------------------------------ memory readings

def live_vram():
    """free MiB per card right now, by vendor: {'amd': [..], 'nvidia': [..]}"""
    out = {"amd": [], "nvidia": []}
    for d in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
        try:
            if (d / "vendor").read_text().strip() != "0x1002":
                continue
            tot = int((d / "mem_info_vram_total").read_text())
            used = int((d / "mem_info_vram_used").read_text())
            if tot > 4 << 30:
                out["amd"].append((tot - used) >> 20)
        except (OSError, ValueError):
            pass
    if shutil.which("nvidia-smi"):
        rc, txt = sh(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"], 30)
        if rc == 0:
            for line in txt.splitlines():
                try:
                    t, u = (int(x) for x in line.split(","))
                    out["nvidia"].append(t - u)
                except ValueError:
                    pass
    return out


def log_facts(path):
    txt = Path(path).read_text(errors="replace")
    f = {}
    m = re.search(r"n_layer\s*=\s*(\d+)", txt)
    if m:
        f["n_layer"] = int(m.group(1))
    m = re.search(r"general\.architecture\s+str\s+=\s+(\S+)", txt) or re.search(r"arch\s*=\s*(\S+)", txt)
    if m:
        f["arch"] = m.group(1)
    rows = {}
    for name, desc, total, free, self_, model, ctx, comp in re.findall(
            r"\|\s+-\s+(\S+) \((.*?)\)\s+\|\s+(\d+) = (\d+) \+ \((\d+) = (\d+) \+ (\d+) \+ (\d+)\)", txt):
        rows[name] = {"desc": desc, "total": int(total), "free": int(free), "model": int(model), "context": int(ctx), "compute": int(comp)}
    if rows:
        f["breakdown"] = rows
    host = re.findall(r"\|\s+-\s+Host\s+\|\s+(\d+) = (\d+) \+ (\d+) \+ (\d+)", txt)
    if host:
        f["host_mib"] = int(host[-1][0])
    m = re.findall(r"draft acceptance rate = ([\d.]+)", txt)
    if m:
        f["mtp_acceptance"] = float(m[-1])
    oom = re.search(r"(ErrorOutOfDeviceMemory|out of (?:device )?memory|failed to allocate[^\n]*|unable to allocate[^\n]*|"
                    r"allocation of size \d+ failed[^\n]*|not enough (?:device )?memory[^\n]*|ErrorOutOfHostMemory)", txt, re.I)
    if oom:
        f["oom"] = oom.group(1)[:160]
    if "doesn't contain MTP" in txt or "no MTP" in txt:
        f["no_mtp"] = True
    return f


# ------------------------------------------------------------------ workload

WORDS = ("system agent tool call result file path server request response error retry queue worker cache memory token model "
         "context window prompt summary task step plan check status update config value list item record field table query "
         "user message thread branch commit build test deploy log event metric alert schedule job run output input stream "
         "network host port service client key secret policy rule filter match index search report draft note review").split()


def filler(n_words, seed):
    rnd = random.Random(seed)
    out, line = [], []
    for _ in range(n_words):
        line.append(rnd.choice(WORDS))
        if len(line) >= rnd.randint(8, 16):
            out.append(" ".join(line).capitalize() + ".")
            line = []
    return " ".join(out + [" ".join(line)])


class Workload:
    def __init__(self, base_tokens):
        self.base_tokens = base_tokens
        self.tpw = None  # tokens per filler word, measured once

    def calibrate(self, url):
        if self.tpw:
            return
        sample = filler(2000, 3)
        try:
            n = len(post(url + "/tokenize", {"content": sample}, 120)["tokens"])
            self.tpw = max(0.5, n / 2000)
        except Exception:
            self.tpw = 1.3

    def words(self, tokens):
        return int(tokens / (self.tpw or 1.3))

    def run(self, url, timeout):
        """returns pp tok/s, tg tok/s at depth, cache reuse, Hermes turn estimate"""
        self.calibrate(url)
        post(url + "/completion", {"prompt": "Hello", "n_predict": 4, "cache_prompt": False}, timeout)
        base = "You are Hermes, an autonomous agent. Tools and rules follow.\n" + filler(self.words(self.base_tokens), 1)
        r1 = post(url + "/completion", {"prompt": base, "n_predict": 32, "temperature": 0, "cache_prompt": True,
                                        "ignore_eos": True}, timeout)
        add = "\n\nTool output:\n" + filler(self.words(2000), 2) + "\n\nAssistant:"
        r2 = post(url + "/completion", {"prompt": base + r1.get("content", "") + add, "n_predict": 160, "temperature": 0,
                                        "cache_prompt": True, "ignore_eos": True}, timeout)
        t1, t2 = r1.get("timings", {}), r2.get("timings", {})
        pp = t1.get("prompt_per_second") or 0
        tg = t2.get("predicted_per_second") or 0
        if not pp or not tg:
            raise RuntimeError("the server returned no timings")
        return {"pp": round(pp, 1), "tg": round(tg, 1), "depth": (t1.get("prompt_n") or 0) + (t2.get("prompt_n") or 0),
                "prompt_tokens": t1.get("prompt_n"), "reprocessed": t2.get("prompt_n"),
                "draft_n": t2.get("draft_n"), "draft_accepted": t2.get("draft_n_accepted"),
                "turn_s": round(NEW_TOKENS / pp + GEN_TOKENS / tg, 2)}

    def long_check(self, url, ctx):
        n = int(ctx * 0.8)
        p = "You are Hermes.\n" + filler(self.words(n), 9) + "\n\nSummarize the above in one line:"
        r = post(url + "/completion", {"prompt": p, "n_predict": 64, "temperature": 0, "cache_prompt": False,
                                       "ignore_eos": True}, 7200)
        t = r.get("timings", {})
        return {"prompt_tokens": t.get("prompt_n"), "pp": round(t.get("prompt_per_second") or 0, 1),
                "tg": round(t.get("predicted_per_second") or 0, 1),
                "first_token_s": round((t.get("prompt_ms") or 0) / 1000, 1)}


# ------------------------------------------------------------------ trials

class Tuner:
    def __init__(self, args, server, model, feats, devs, work):
        self.args, self.server, self.model, self.f, self.devs = args, server, model, feats, devs
        self.logs = work / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.trials = []
        self.cache = {}
        self.n_layer = None
        self.wl = Workload(args.depth)
        # the biggest card of each kind: a small extra NVIDIA card (like a 2 GB Quadro) must not stand in for the 1080 Ti
        amds = [d for d in devs if d["vendor"] == "amd" and d["total"] >= 6000]
        nvs = [d for d in devs if d["vendor"] == "nvidia" and d["total"] >= 6000]
        self.amd = max(amds, key=lambda d: d["total"]) if amds else None
        self.nv = max(nvs, key=lambda d: d["total"]) if nvs else None
        self.headroom = args.headroom
        self.budget = args.max_trials
        self.fails_in_row = 0
        self.hit_limit = False
        self.no_mtp = False

    def base(self, ctx):
        a = ["-c", str(ctx), "-np", "1", "-ngl", "999",
             "-fa", "on" if self.f["fa_onoff"] else "", "-ctk", "q8_0", "-ctv", "q8_0", "--jinja"]
        # No -ot override: llama.cpp always keeps the input layer, which holds Qwen4's large per_layer_token_embd
        # table, in RAM. An override would also stop --fit from working, and "engram.*=CPU" would pull each
        # layer's small engram tensors off the cards.
        a = [x for x in a if x != ""]
        if self.f["lv"]:
            a += ["-lv", "4"]
        return a

    def argv(self, prof, ctx, split=None, ncmoe=None, fit_target=None, ub=None, mtp=False, threads=None):
        a = self.base(ctx)
        if prof == "both" and self.nv:
            a += ["--device", f"{self.amd['id']},{self.nv['id']}", "--split-mode", "layer"]
        elif prof == "both":
            a += ["--device", self.amd["id"]]  # the NVIDIA card is missing from Vulkan: the 7800 XT alone
        else:
            a += ["--device", self.nv["id"]]
        if fit_target is not None:
            a += ["--fit", "on"] + (["--fit-target", str(fit_target)] if self.f["fit_target"] else [])
            a = drop(a, "-ngl")  # let --fit pick the placement
        else:
            if self.f["fit"]:
                a += ["--fit", "off"]
            if prof == "both" and split:
                a += ["--tensor-split", f"{split[0]},{split[1]}"]
            a += ["--n-cpu-moe", str(ncmoe or 0)]
        if ub:
            a += ["-b", str(max(2048, ub)), "-ub", str(ub)]
        if mtp:
            a += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
        if threads:
            a += ["-t", str(threads)]
        return a

    def label(self, prof, ctx, split, ncmoe, fit_target, ub, mtp):
        name = prof if prof == "gaming" or self.nv else "7800XT-only"
        s = f"{name} {ctx // 1024}K "
        s += f"fit(margin {fit_target} MiB)" if fit_target is not None else (f"split {split[0]}:{split[1]} " if split else "") + f"ncmoe {ncmoe}"
        if ub:
            s += f" ub {ub}"
        if mtp:
            s += " MTP"
        return s

    def trial(self, prof, ctx, split=None, ncmoe=None, fit_target=None, ub=None, mtp=False):
        key = (prof, ctx, tuple(split) if split else None, ncmoe, fit_target, ub, mtp)
        if key in self.cache:
            return self.cache[key]
        if self.budget <= 0:
            self.hit_limit = True
            return None
        self.budget -= 1
        threads = self.args.gaming_threads if prof == "gaming" else None
        argv = self.argv(prof, ctx, split, ncmoe, fit_target, ub, mtp, threads)
        lab = self.label(prof, ctx, split, ncmoe, fit_target, ub, mtp)
        name = re.sub(r"[^A-Za-z0-9]+", "-", lab).strip("-")
        logp = self.logs / f"{len(self.trials) + 1:02d}-{name}.log"
        say(f"\n  [{len(self.trials) + 1}] {lab}")
        res = {"label": lab, "prof": prof, "ctx": ctx, "split": split, "ncmoe": ncmoe, "fit_target": fit_target, "ub": ub,
               "mtp": mtp, "threads": threads, "argv": argv, "log": str(logp), "ok": False}
        try:
            with Server(self.server, self.model, argv, logp) as s:
                res["load_s"] = s.load_s
                res.update(self.wl.run(s.url, self.args.timeout))
                v = live_vram()
                res["free_live"] = {"amd": v["amd"], "nvidia": v["nvidia"]}
                if not s.alive():
                    raise RuntimeError("server died during the test")
        except Exception as e:
            res["error"] = str(e)[-300:]
        facts = log_facts(logp)
        res.update({k: facts[k] for k in ("breakdown", "host_mib", "mtp_acceptance", "oom", "no_mtp") if k in facts})
        if facts.get("n_layer") and not self.n_layer:
            self.n_layer = facts["n_layer"]
        if "error" not in res:
            res["ok"] = True
            res["tight"] = self.is_tight(res, prof)
        if res["ok"]:
            msg = f"      {res['pp']} tok/s prompt, {res['tg']} tok/s reply at {res['depth']} tokens deep -> turn {res['turn_s']} s"
            if res.get("tight"):
                msg += f"  (under {self.headroom} MiB free on a card: counted as not fitting)"
            say(msg)
        elif res.get("no_mtp"):
            self.no_mtp = True
            say("      this model file has no MTP head, so MTP drafting is skipped (Ollama's copies often leave it out)")
        else:
            why = res.get("oom") or res.get("error", "")
            say(f"      does not fit / failed: {why[:200]}")
            if "error" in res and not res.get("oom"):
                say("      last log lines:\n        " + tail(logp, 6).replace("\n", "\n        "))
        self.trials.append(res)
        self.cache[key] = res
        # failures that are not memory errors mean something else is wrong: stop instead of trying 50 more setups
        self.fails_in_row = 0 if res["ok"] or res.get("oom") or res.get("no_mtp") else self.fails_in_row + 1
        if self.fails_in_row >= 3:
            die("three setups in a row failed for a reason that is not running out of memory. The last log is\n"
                f"  {logp}\nLast lines:\n" + tail(logp, 25))
        return res

    def is_tight(self, res, prof):
        if res.get("fit_target") is not None:
            return False  # --fit kept its own margin
        used = [self.nv["id"]] if prof == "gaming" else [d["id"] for d in (self.amd, self.nv) if d]
        frees = [row["free"] for name, row in (res.get("breakdown") or {}).items() if name in used]
        if not frees:
            live = res.get("free_live") or {}
            frees = ([max(live.get("nvidia") or [0])] if self.nv else []) + ([] if prof == "gaming" else (live.get("amd") or []))
            frees = [f for f in frees if f]
        return bool(frees) and min(frees) < self.headroom

    @staticmethod
    def good(r):
        return bool(r and r.get("ok") and not r.get("tight"))

    def best(self, rs):
        rs = [r for r in rs if self.good(r)]
        return min(rs, key=lambda r: r["turn_s"]) if rs else None

    # ---------------- searches

    def min_ncmoe(self, prof, ctx, split, start, hi):
        """smallest --n-cpu-moe that fits (fewer experts on the CPU is faster), by bisection; returns the fastest fit seen"""
        def fits(k):
            r = self.trial(prof, ctx, split, k)
            return None if r is None else self.good(r)

        n = max(0, min(start, hi))
        f = fits(n)
        if f is None:
            return None
        if f:
            lo, hi_fit = -1, n
            if n >= 2:  # the start is usually a good guess, so look just below it first
                f2 = fits(n - 2)
                if f2:
                    hi_fit = n - 2
                elif f2 is False:
                    lo = n - 2
        else:
            lo, hi_fit = n, None
            for k in (min(hi, n + 6), hi):
                if k <= lo:
                    continue
                f2 = fits(k)
                if f2:
                    hi_fit = k
                    break
                if f2 is None:
                    return None
                lo = k
            if hi_fit is None:
                return None
        while hi_fit - lo > 1:
            m = (lo + hi_fit) // 2
            f = fits(m)
            if f is None:
                break
            if f:
                hi_fit = m
            else:
                lo = m
        # fewest experts on the CPU is usually fastest, but VRAM pressure can flip it: take the fastest fit seen
        return self.best([t for t in self.trials if t["prof"] == prof and t["ctx"] == ctx and t["split"] == split
                          and t["fit_target"] is None and not t["ub"] and not t["mtp"]])

    def search_both(self, ctx, hint=None):
        rs = []
        if self.f["fit"]:
            for m in ([1024, 512] if not self.args.quick else [1024]):
                rs.append(self.trial("both", ctx, fit_target=m))
        L = self.n_layer or 40
        if not self.nv:
            rs.append(self.min_ncmoe("both", ctx, None, hint["ncmoe"] if hint and hint.get("ncmoe") is not None else 20, L))
            return self.best(rs)
        fa, fn = self.amd["free"], self.nv["free"]
        a0 = hint["split"][0] if hint and hint.get("split") else max(1, min(L - 1, round(L * fa / (fa + fn))))
        start = hint["ncmoe"] if hint and hint.get("ncmoe") is not None else self.args.start_ncmoe
        best_by_split = {}

        def ev(a):
            if a < 1 or a > L - 1:
                return None
            sp = [a, L - a]
            if a not in best_by_split:
                prev = self.best(list(best_by_split.values()))
                best_by_split[a] = self.min_ncmoe("both", ctx, sp, prev["ncmoe"] if prev else start, L)
            return best_by_split[a]

        b = ev(a0)
        cur = a0
        steps = [2, -2] if not self.args.quick else [2]
        for step in steps:
            a = cur + step
            while True:
                r = ev(a)
                cb = self.best(list(best_by_split.values()))
                if r and cb is r:
                    cur = a
                    a += step
                    continue
                break
        if not self.args.quick:
            for a in (cur + 1, cur - 1):
                ev(a)
        rs += list(best_by_split.values())
        return self.best(rs)

    def search_gaming(self, ctx, hint=None):
        rs = []
        if self.f["fit"]:
            for m in ([1024, 512] if not self.args.quick else [1024]):
                rs.append(self.trial("gaming", ctx, fit_target=m))
        L = self.n_layer or 40
        start = hint["ncmoe"] if hint and hint.get("ncmoe") is not None else self.args.start_ncmoe_gaming
        rs.append(self.min_ncmoe("gaming", ctx, None, start, L))
        return self.best(rs)

    def extras(self, w):
        """batch size and MTP drafting on top of a winner"""
        best = w
        kw = dict(prof=w["prof"], ctx=w["ctx"], split=w["split"], ncmoe=w["ncmoe"], fit_target=w["fit_target"])
        for ub in (1024, 2048):
            r = self.trial(ub=ub, **kw)
            if self.good(r) and r["turn_s"] < best["turn_s"] * 0.97:
                best = r
            elif not self.good(r):
                break
        if self.f["mtp"] and not self.no_mtp:
            r = self.trial(ub=best["ub"], mtp=True, **kw)
            if self.good(r) and r["turn_s"] < best["turn_s"] * 0.97:
                best = r
        return best

    def confirm_long(self, w):
        say(f"\n  Long-prompt check: {w['label']}, a prompt of about {int(w['ctx'] * 0.8) // 1000}K tokens. This one takes a while.")
        logp = self.logs / f"long-{w['prof']}-{w['ctx'] // 1024}K.log"
        try:
            with Server(self.server, self.model, w["argv"], logp) as s:
                self.wl.calibrate(s.url)
                r = self.wl.long_check(s.url, w["ctx"])
                if not s.alive():
                    raise RuntimeError("server died during the long prompt")
            r["ok"] = bool(r["prompt_tokens"])
        except Exception as e:
            r = {"ok": False, "error": str(e)[-300:], "oom": log_facts(logp).get("oom")}
        say(f"      {'ok' if r['ok'] else 'FAILED'}: {r}")
        return r


def drop(argv, flag, n=1):
    argv = list(argv)
    while flag in argv:
        i = argv.index(flag)
        del argv[i:i + 1 + n]
    return argv


def pick_ctx(main, fb):
    """keep 128K unless 96K is clearly faster"""
    if main and fb and fb["turn_s"] * TIGHT_BONUS < main["turn_s"]:
        return fb
    return main or fb


# ------------------------------------------------------------------ outputs

def serve_argv(r):
    a = drop(r["argv"], "-lv")
    return a + ["--alias", ALIAS, "--host", "0.0.0.0", "--port", str(PORT)]


def write_start(path, server, model, r, desc, cache_ram):
    a = serve_argv(r)
    if cache_ram:
        a += ["--cache-ram", str(cache_ram)]
    ld = ""
    for w in (ROOT.parent / "work", ROOT.parent / "duo-engine" / "work"):
        libs = sorted(w.glob("cuda-12*/lib64"), reverse=True) if w in Path(server).parents else []
        if libs:
            ld = f'export LD_LIBRARY_PATH="{libs[0]}:${{LD_LIBRARY_PATH:-}}"\n'
    body = f"""#!/usr/bin/env bash
# {desc}
# Made by tune.py on {time.strftime('%Y-%m-%d %H:%M')}. Hermes points at http://<this-pc>:{PORT}/v1, model "{ALIAS}".
# Setup: {r['label']}  ->  {r['pp']} tok/s prompt, {r['tg']} tok/s reply, Hermes turn about {r['turn_s']} s
# stop a server already on port {PORT} (only llama-server processes, matched by their port)
# let llama-server see every card, even if the session limits Vulkan to the AMD card
unset VK_ICD_FILENAMES VK_DRIVER_FILES
for p in $(pgrep -x llama-server); do tr '\\0' ' ' < /proc/$p/cmdline | grep -q -- '--port {PORT}' && kill $p; done; sleep 2
{ld}exec {shlex.quote(str(server))} -m {shlex.quote(str(model))} {' '.join(shlex.quote(x) for x in a)} "$@"
"""
    path.write_text(body)
    path.chmod(0o755)


SWITCH = r"""#!/usr/bin/env bash
# Switch the Hermes model server between profiles. Same port (8080) and model name, so Hermes needs no change.
#   ./hermes-llm.sh normal    both cards (default)
#   ./hermes-llm.sh gaming    1080 Ti only, the 7800 XT is free for games
#   ./hermes-llm.sh stop | status | log
cd "$(dirname "$0")"
LOG="$PWD/server.log"
ours() { for p in $(pgrep -x llama-server); do tr '\0' ' ' < /proc/$p/cmdline | grep -q -- '--port 8080' && echo $p; done; }
stop() { local p=$(ours); [ -n "$p" ] && kill $p && sleep 3 && echo "stopped"; }
case "${1:-normal}" in
  normal|gaming)
    stop
    nohup "./start-$1.sh" > "$LOG" 2>&1 &
    echo "starting the $1 profile (log: $LOG)"
    for i in $(seq 1 300); do
      if curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1; then echo "ready after ${i}s"; exit 0; fi
      if [ -z "$(ours)" ] && [ $i -gt 5 ]; then echo "it stopped, see $LOG"; tail -n 15 "$LOG"; exit 1; fi
      sleep 1
    done
    echo "still loading, check $LOG" ;;
  stop) stop || echo "not running" ;;
  status)
    p=$(ours)
    if [ -n "$p" ]; then
      tr '\0' ' ' < /proc/$p/cmdline | grep -o -- '--device [^ ]*'
      curl -s http://127.0.0.1:8080/health; echo
    else echo "not running"; fi ;;
  log) tail -n 40 "$LOG" ;;
  *) echo "use: $0 normal | gaming | stop | status | log"; exit 1 ;;
esac
"""


def host_addrs():
    addrs = []
    rc, out = sh(["hostname", "-I"], 10)
    if rc == 0:
        addrs += [a for a in out.split() if re.match(r"\d+\.\d+\.\d+\.\d+$", a) and not a.startswith(("127.", "172.17."))]
    if shutil.which("tailscale"):
        rc, out = sh(["tailscale", "ip", "-4"], 10)
        if rc == 0 and out.strip():
            addrs = [a for a in addrs if a != out.split()[0]]
            return addrs, out.split()[0]
    return addrs, None


def write_hermes(path, ctx):
    lan, ts = host_addrs()
    url_lan = f"http://{lan[0] if lan else '<desktop-lan-ip>'}:{PORT}/v1"
    lines = [
        "# Merge these keys into Hermes's config.yaml on the micro PC (keep your other settings).",
        f"# Context below is {ctx} so Hermes compresses at about {int(ctx * 0.85) // 1000}K instead of",
        "# 48K. It matches the smaller of the two profiles, so switching to gaming never overflows the window.",
        "model:",
        '  provider: "custom"',
        f'  base_url: "{url_lan}"' + (f"    # or over Tailscale: http://{ts}:{PORT}/v1" if ts else ""),
        f'  default: "{ALIAS}"',
        f"  context_length: {ctx}",
        "",
        "compression:",
        "  enabled: true",
        "  threshold: 0.85      # compress at 85% of the window",
        "  target_ratio: 0.35   # keep more recent chat after each compression",
        "",
        "# No auxiliary.compression entry: summaries run on this same model. Compression should now be rare.",
        "# Turn off toolsets you don't use with `hermes tools`: every tool definition is resent on each turn.",
        "# If your Sonnet fallback lives under `providers:` or a fallback block, leave that block as it is.",
    ]
    path.write_text("\n".join(lines) + "\n")


def fmt_row(t):
    if not t.get("ok") and t.get("no_mtp"):
        return f"| {t['label']} | skipped | | | | this model file has no MTP head |"
    if not t.get("ok"):
        return f"| {t['label']} | no | | | | {(t.get('oom') or t.get('error', ''))[:70]} |"
    free = ", ".join(f"{k} {v['free']}" for k, v in (t.get("breakdown") or {}).items() if k.startswith("Vulkan"))
    if not free and t.get("free_live"):
        free = ", ".join(f"{k} {v}" for k, vs in t["free_live"].items() for v in vs)
    note = "too tight" if t.get("tight") else ""
    if t.get("mtp_acceptance"):
        note += f" MTP acceptance {t['mtp_acceptance']}"
    return f"| {t['label']} | yes | {t['pp']} | {t['tg']} | **{t['turn_s']}** | {free or '?'} MiB free. {note} |"


def write_results(tuner, devs, model_desc, model, server, normal, gaming, long_n, long_g, hermes_ctx, notes):
    L = ["# Hermes tune results", "", f"Date: {time.strftime('%Y-%m-%d %H:%M')}", f"llama-server: `{server}`",
         f"Model: `{model}` ({model_desc})", "Cards: " + ", ".join(f"{d['id']} {d['name']} ({d['free']} of {d['total']} MiB free)" for d in devs),
         "", "Turn = seconds for one Hermes turn: about 3,000 new prompt tokens in, 300 tokens out, at ~14K tokens deep. Lower is better.", ""]
    L += ["## Winners", ""]
    for name, w, lc in (("Normal (both cards)" if tuner.nv else "Normal (7800 XT alone)", normal, long_n),
                        ("Gaming (1080 Ti only)", gaming, long_g)):
        if not w:
            skipped = name.startswith("Gaming") and not tuner.nv or tuner.args.only and not name.lower().startswith(tuner.args.only)
            L += [f"- **{name}**: " + ("not tuned this run." if skipped else "nothing fit.")]
            continue
        L += [f"- **{name}**: {w['label']}. {w['pp']} tok/s prompt, {w['tg']} tok/s reply, turn {w['turn_s']} s."]
        if lc:
            L += [f"  Long prompt ({lc.get('prompt_tokens') or '?'} tokens): " +
                  (f"ok, first token after {lc['first_token_s']} s, then {lc['tg']} tok/s." if lc.get("ok") else f"FAILED: {lc.get('oom') or lc.get('error')}")]
    L += ["", f"Hermes context_length: **{hermes_ctx}** (see hermes-config.yaml).", ""]
    if notes:
        L += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    L += ["## Everything tried", "", "| Setup | Fits | Prompt tok/s | Reply tok/s | Turn s | Notes |", "|---|---|---|---|---|---|"]
    L += [fmt_row(t) for t in tuner.trials]
    L += ["", "Logs for each try are in work/logs/.", ""]
    (ROOT / "results.md").write_text("\n".join(L))
    (ROOT / "results.json").write_text(json.dumps({"normal": normal, "gaming": gaming, "long_normal": long_n, "long_gaming": long_g,
                                                   "hermes_ctx": hermes_ctx, "trials": tuner.trials, "devices": devs}, indent=1))


# ------------------------------------------------------------------ main

def stop_ollama():
    if not shutil.which("pgrep") or subprocess.run(["pgrep", "-x", "ollama"], stdout=subprocess.DEVNULL).returncode != 0:
        return
    say("\n  Ollama is running and holds GPU memory, which would make every test look worse.")
    if not ask("  Stop Ollama while this runs? (start it again later with: sudo systemctl start ollama)", default=True):
        say("  Leaving Ollama running. Numbers will be lower than they should be.")
        return
    if shutil.which("systemctl") and subprocess.run(["systemctl", "is-active", "--quiet", "ollama"]).returncode == 0:
        subprocess.run(["sudo", "systemctl", "stop", "ollama"])
    subprocess.run(["pkill", "-x", "ollama"])
    time.sleep(3)


def main():
    vk = {k: os.environ.pop(k) for k in ("VK_ICD_FILENAMES", "VK_DRIVER_FILES") if os.environ.get(k)}
    if vk:
        say("Note: your session limits Vulkan to these driver files, which hides the NVIDIA cards:")
        for k, v in vk.items():
            say(f"  {k}={v}")
        say("  This script clears that for llama-server only. Games and the desktop keep it.\n")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", help="path to a Vulkan llama-server (or its folder)")
    ap.add_argument("--model", help="a Qwen4-35B-A3B GGUF (the first file if it is split)")
    ap.add_argument("--ollama", help="use the GGUF Ollama downloaded, e.g. qwen4:35b-a3b")
    ap.add_argument("--work", default=str(ROOT / "work"))
    ap.add_argument("--quick", action="store_true", help="smaller search, 128K only, no long-prompt check")
    ap.add_argument("--only", choices=["normal", "gaming"], help="tune one profile")
    ap.add_argument("--headroom", type=int, default=400, help="MiB each card must keep free (default 400)")
    ap.add_argument("--depth", type=int, default=12000, help="prompt tokens before the measured turn (default 12000)")
    ap.add_argument("--start-ncmoe", type=int, default=8)
    ap.add_argument("--start-ncmoe-gaming", type=int, default=28)
    ap.add_argument("--gaming-threads", type=int, default=8, help="CPU threads for the gaming profile, leaving cores for the game")
    ap.add_argument("--cache-ram", type=int, default=4096, help="MiB of RAM for Hermes's earlier prompts in the start scripts (0 = off)")
    ap.add_argument("--max-trials", type=int, default=0, help="most tries per search (default 20 at 128K and 8 at 96K for both cards)")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per request")
    args = ap.parse_args()
    if sys.platform != "linux":
        die("this script is for the Linux desktop")

    work = Path(args.work).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    say("Hermes tune: finds the fastest settings for Qwen4-35B-A3B on the 7800 XT and 1080 Ti, using the duo engine's llama-server when it finds one\n")
    say("1. llama-server")
    server = find_server(args.server, work)
    feats = server_features(server)
    say("\n2. Model")
    model, model_desc = find_model(args, work)
    say(f"  {model} ({model_desc}), {model.stat().st_size / 2**30:.1f} GiB")
    stop_ollama()
    say("\n3. Cards")
    devs, raw = list_devices(server)
    for d in devs:
        say(f"  {d['id']}: {d['name']}, {d['free']} of {d['total']} MiB free")
    t = Tuner(args, server, model, feats, devs, work)
    if not t.amd and args.only != "gaming":
        die("no AMD card in the Vulkan device list. Is mesa's RADV driver installed (mesa-vulkan-drivers / vulkan-radeon)?\n" + raw[-1500:])
    if not t.nv:
        say("\n  The 1080 Ti is not in the Vulkan device list, so llama.cpp can't use it. The NVIDIA driver works, but its Vulkan")
        say("  part is missing. Install it, then run this again:")
        say("    Ubuntu/Mint/Pop:  sudo apt install libnvidia-gl-580     (use your driver's number from nvidia-smi)")
        say("    Fedora:           sudo dnf install xorg-x11-drv-nvidia-libs")
        say("    Arch/CachyOS:     sudo pacman -S nvidia-utils")
        say("  Check with: vulkaninfo --summary   (it should list the GeForce GTX 1080 Ti)")
        if args.only == "gaming":
            die("the gaming profile needs the 1080 Ti in Vulkan")
        if not ask("  Tune the 7800 XT alone for now? (no gaming profile)", default=True):
            die("stopped. Nothing was changed.")
        args.only = "normal"

    busy = [d for d in (t.amd, t.nv) if d and d["total"] - d["free"] > 1500]
    if busy:
        say("")
        for d in busy:
            say(f"  {d['name']} already has {d['total'] - d['free']} MiB in use by something else.")
        say("  That memory can't hold the model, so every test would run slower than it should. Common causes: a llama-server")
        say("  or Ollama model still loaded, a game or Steam, or a browser. See what holds it with:  nvtop")
        say("  and stop a leftover server with:  pkill -x llama-server   (the duo engine's start scripts leave one running)")
        if not ask("  Go on anyway?", default=False):
            die("stopped so you can free the card. Nothing was changed.")

    notes = []
    if not t.nv:
        notes.append("The 1080 Ti was missing from Vulkan, so this tuned the 7800 XT alone and made no gaming profile. "
                     "Install the NVIDIA driver's Vulkan package (libnvidia-gl-<version> on Ubuntu) and run it again.")
    normal = gaming = long_n = long_g = None

    def stage(kind, ctx, hint=None):
        # tries allowed per search: --max-trials, or 20 / 8 for both cards at 128K / 96K, 10 / 5 for the 1080 Ti
        default = {("both", CTX_MAIN): 20, ("both", CTX_FALLBACK): 8, ("gaming", CTX_MAIN): 10, ("gaming", CTX_FALLBACK): 5}
        t.budget = args.max_trials or (min(10, default[(kind, ctx)]) if args.quick else default[(kind, ctx)])
        r = (t.search_both if kind == "both" else t.search_gaming)(ctx, hint)
        if t.budget <= 0 and t.hit_limit:
            who = "both-cards" if kind == "both" else "1080 Ti"
            notes.append(f"The {who} search at {ctx // 1024}K used all its tries; its winner is the best seen (--max-trials N allows more).")
        t.hit_limit = False
        return r

    def finish(kind, w128, w96, label):
        w = pick_ctx(w128, w96)
        if not w:
            return None, None
        t.budget = 4
        w = t.extras(w)
        lc = None
        if not args.quick:
            lc = t.confirm_long(w)
            if not lc["ok"] and w["ctx"] == CTX_MAIN and w96:
                notes.append(f"The 128K {label} setup failed the long-prompt check, so the {label} profile uses 96K.")
                t.budget = 4
                w = t.extras(w96)
                lc = t.confirm_long(w)
        return w, lc

    if args.only != "gaming":
        say("\n4. Both cards" if t.nv else "\n4. The 7800 XT alone")
        n128 = stage("both", CTX_MAIN)
        n96 = None if args.quick else stage("both", CTX_FALLBACK, n128 if n128 and n128["fit_target"] is None else None)
        normal, long_n = finish("both", n128, n96, "normal")
    if args.only != "normal":
        say("\n5. 1080 Ti only (gaming)")
        g128 = stage("gaming", CTX_MAIN)
        g96 = None if args.quick else stage("gaming", CTX_FALLBACK, g128 if g128 and g128["fit_target"] is None else None)
        gaming, long_g = finish("gaming", g128, g96, "gaming")

    ctxs = [w["ctx"] for w in (normal, gaming) if w]
    hermes_ctx = min(ctxs) if ctxs else CTX_MAIN
    if normal and gaming and normal["ctx"] != gaming["ctx"]:
        notes.append(f"The two profiles ended at different windows ({normal['ctx']} and {gaming['ctx']}); Hermes uses the smaller.")
    cache_ram = args.cache_ram if feats["cache_ram"] else 0
    if normal:
        write_start(ROOT / "start-normal.sh", server, model, normal,
                    "Normal: " + ("both cards" if t.nv else "the 7800 XT alone") + ", the fastest setup tune.py found", cache_ram)
    if gaming:
        write_start(ROOT / "start-gaming.sh", server, model, gaming, "Gaming: 1080 Ti only, the 7800 XT stays free for games", cache_ram)
    (ROOT / "hermes-llm.sh").write_text(SWITCH)
    (ROOT / "hermes-llm.sh").chmod(0o755)
    write_hermes(ROOT / "hermes-config.yaml", hermes_ctx)
    write_results(t, devs, model_desc, model, server, normal, gaming, long_n, long_g, hermes_ctx, notes)

    say("\nDone.")
    for name, w in (("normal", normal), ("gaming", gaming)):
        if w:
            say(f"  {name}: {w['label']}  ->  {w['pp']} tok/s prompt, {w['tg']} tok/s reply, turn {w['turn_s']} s")
    say(f"\n  Results: {ROOT / 'results.md'}")
    say(f"  Start it: {ROOT / 'hermes-llm.sh'} normal   (or gaming)")
    say(f"  Hermes settings to merge: {ROOT / 'hermes-config.yaml'}")
    say("  Ollama stays stopped. To bring it back: sudo systemctl start ollama")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        say("\nStopped.")
