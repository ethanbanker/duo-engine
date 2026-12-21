#!/usr/bin/env python3
"""Idea 3 test: how much does it cost Glimmer to check N drafted tokens at once, on your two cards, today?

Writing one token reads all ~14 GB of Glimmer's weights; the arithmetic is tiny. In theory a check of 16-32
positions could read the weights once and cost about the same as one, which is what makes long copy drafts
and draft trees pay. This times the running engine reading N new tokens after a held prompt, for N from 1
to 128, so we see where the cost starts to climb. Read-only: it only sends test prompts to the engine on
this computer. Run it while Hermes is idle; it waits if the engine is busy.

  python3 ideas/wide_check.py
"""
import argparse, json, random, statistics, time, urllib.request
from pathlib import Path


def call(url, path, body=None, timeout=600):
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def busy(url):
    try:
        s = call(url, "/slots")
        return any(x.get("is_processing") for x in s)
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default="ideas-wide-results.md")
    a = ap.parse_args()
    try:
        call(a.url, "/health")
    except Exception as e:
        raise SystemExit(f"The engine isn't answering at {a.url} ({e}). Start it (it's what Hermes uses on port 8080) and run this again.")
    rnd = random.Random(7)
    words = "alpha river stone cloud seven orange table window basket mountain silver garden yellow engine copper tunnel".split()
    pre = " ".join(rnd.choice(words) for _ in range(1500))
    prefix = call(a.url, "/tokenize", {"content": pre})["tokens"]
    pool = call(a.url, "/tokenize", {"content": " ".join(rnd.choice(words) + str(rnd.randint(0, 999)) for _ in range(4000))})["tokens"]
    Ns = [1, 2, 3, 5, 8, 9, 12, 16, 24, 32, 48, 64, 96, 128]
    res = {}

    def once(n):
        while busy(a.url):
            print("  engine busy, waiting...")
            time.sleep(5)
        i = rnd.randrange(0, len(pool) - n)
        r = call(a.url, "/completion", {"prompt": prefix + pool[i:i + n], "n_predict": 1, "cache_prompt": True,
                                         "temperature": 0, "samplers": ["top_k"], "top_k": 1})
        t = r.get("timings", {})
        return t.get("prompt_n"), t.get("prompt_ms")

    once(1)  # hold the prefix
    once(1)
    for n in Ns:
        ms = []
        for _ in range(a.reps):
            pn, pm = once(n)
            if pn is not None and pm is not None and abs(pn - n) <= 2:
                ms.append(pm)
        if ms:
            res[n] = statistics.median(ms)
            print(f"  {n:4d} new tokens: {res[n]:7.1f} ms  ({res[n]/res.get(1, res[n]):.2f}x one token)")
    if 1 not in res:
        raise SystemExit("Couldn't time single tokens: the engine re-read the whole prompt each time. Is cache_prompt off?")
    t1 = res[1]
    knee = 1
    for n in sorted(res):
        if res[n] > 1.15 * t1:
            break
        knee = n
    big = [n for n in res if n >= 32]
    slope = (res[max(big)] - res[min(big)]) / (max(big) - min(big)) if len(big) >= 2 else None
    cf = {"t_check": res.get(5, t1) / 1000, "knee": knee, "wide_rate": 1000 / slope if slope else 530.0, "ms": res}
    Path("widecheck.json").write_text(json.dumps(cf, indent=1))
    lines = ["# Idea 3: cost of checking N drafted tokens at once, measured on the running engine", "",
             "| new tokens in one check | time | vs one token |", "|---|---|---|"]
    lines += [f"| {n} | {res[n]:.1f} ms | {res[n]/t1:.2f}x |" for n in sorted(res)]
    r32 = res.get(32, 0) / t1
    lines += ["", f"Up to {knee} tokens cost within 15% of one token. 32 tokens cost {r32:.2f}x one token.",
              "Reading Glimmer's weights once should let 16-32 tokens cost about 1.0-1.3x one token on these cards "
              "(the arithmetic for 32 tokens is well under the Radeon's limit).", "",
              "Verdict: " + (f"room for a wide check kernel: 32 tokens cost {r32:.1f}x one token today, where reading the weights once would cost about 1.2x." if r32 >= 1.8 else
                             "little room: checks of 32 already cost close to one token.")]
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"\nWrote {a.out} and widecheck.json (copy_probe.py --cost-file widecheck.json uses it)")


if __name__ == "__main__":
    main()
