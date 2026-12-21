#!/usr/bin/env python3
"""Idea 2 test: could the engine read fewer bytes per token by packing Glimmer's weights tighter, losslessly?

Every written token reads all of Glimmer's weights once, so if the stored bits carry less information than
their size (some 4-bit values far more common than others), an entropy coder could store the same weights
in fewer bytes and the kernel could unpack them in its idle arithmetic. This reads samples of the real
GGUF and measures how many bytes such a coder could save at best. Read-only, standard Python only.

  python3 ideas/weight_entropy.py                  # the model start-glimmer.sh runs
  python3 ideas/weight_entropy.py --model PATH.gguf
"""
import argparse, lzma, math, re, shlex, struct, sys
from collections import Counter
from pathlib import Path

TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
         12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 30: ("BF16", 1, 2)}


def gguf_tensors(path):
    p = Path(path)
    m = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", p.name)
    files = sorted(p.parent.glob(f"{m.group(1)}-*-of-{m.group(2)}.gguf")) if m else [p]
    out = []
    for f in files:
        with open(f, "rb") as fh:
            rd = fh.read
            u32 = lambda: struct.unpack("<I", rd(4))[0]
            u64 = lambda: struct.unpack("<Q", rd(8))[0]
            if rd(4) != b"GGUF":
                raise SystemExit(f"{f} is not a GGUF file")
            u32()
            n_t, n_kv = u64(), u64()
            fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            align = 32

            def skip(t):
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
                            skip(it)
                    return None
                raise SystemExit(f"unknown GGUF value type {t}")
            for _ in range(n_kv):
                key = rd(u64()).decode(errors="replace")
                t = u32()
                v = skip(t)
                if key == "general.alignment" and t == 4:
                    align = struct.unpack("<I", v)[0]
            infos = []
            for _ in range(n_t):
                name = rd(u64()).decode(errors="replace")
                nd = u32()
                dims = [u64() for _ in range(nd)]
                typ = u32()
                off = u64()
                infos.append((name, dims, typ, off))
            start = (fh.tell() + align - 1) // align * align
        for name, dims, typ, off in infos:
            n = math.prod(dims)
            if typ in TYPES:
                _, bs, bb = TYPES[typ]
                out.append({"file": f, "name": name, "type": typ, "offset": start + off, "bytes": n // bs * bb, "n": n})
            else:
                out.append({"file": f, "name": name, "type": typ, "offset": start + off, "bytes": None, "n": n})
    return out


def entropy(counter):
    tot = sum(counter.values())
    return -sum(c / tot * math.log2(c / tot) for c in counter.values() if c)


def sample(t, want=3 << 20, pieces=3):
    _, bs, bb = TYPES[t["type"]]
    nblk = t["bytes"] // bb
    per = max(1, min(nblk // pieces, (want // pieces) // bb))
    data = bytearray()
    with open(t["file"], "rb") as fh:
        for k in range(pieces):
            b0 = (nblk - per) * k // max(1, pieces - 1) if pieces > 1 else 0
            fh.seek(t["offset"] + b0 * bb)
            data += fh.read(per * bb)
    return bytes(data), bb


def q4k_nibbles(data, bb=144):
    lo, hi = Counter(), Counter()
    pairs = Counter()
    for i in range(0, len(data) - bb + 1, bb):
        qs = data[i + 16:i + 144]
        c = Counter(qs)
        pairs.update(c)
    for b, c in pairs.items():
        lo[b & 15] += c
        hi[b >> 4] += c
    nib = lo + hi
    return entropy(nib), entropy(pairs) / 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--tensors", type=int, default=24, help="tensors sampled per weight type")
    ap.add_argument("--out", default="ideas-entropy-results.md")
    a = ap.parse_args()
    model = a.model
    if not model:
        sg = Path(__file__).resolve().parent.parent / "start-glimmer.sh"
        if sg.exists():
            line = next((l for l in sg.read_text().splitlines() if l.startswith("exec ")), "")
            toks = shlex.split(line)
            if "-m" in toks:
                model = toks[toks.index("-m") + 1]
    if not model or not Path(model).exists():
        raise SystemExit("Pass the Glimmer GGUF with --model PATH (start-glimmer.sh not found or has no -m).")
    ts = gguf_tensors(model)
    by_type = {}
    for t in ts:
        by_type.setdefault(t["type"], []).append(t)
    total = sum(t["bytes"] or 0 for t in ts)
    print(f"{Path(model).name}: {len(ts)} tensors, {total/2**30:.2f} GiB")
    rows, saved_total = [], 0.0
    for typ, lst in sorted(by_type.items(), key=lambda kv: -sum(t["bytes"] or 0 for t in kv[1])):
        if typ not in TYPES:
            continue
        name = TYPES[typ][0]
        tb = sum(t["bytes"] for t in lst)
        lst = sorted(lst, key=lambda t: t["name"])
        pick = lst[::max(1, len(lst) // a.tensors)][:a.tensors]
        H8, LZ, NIB, PAIR, nbytes = [], [], [], [], 0
        for t in pick:
            d, bb = sample(t)
            nbytes += len(d)
            H8.append(entropy(Counter(d)) * len(d))
            LZ.append(len(lzma.compress(d[:1 << 20], preset=6)) / min(len(d), 1 << 20) * len(d))
            if typ == 12:
                n1, n2 = q4k_nibbles(d, bb)
                NIB.append(n1 * len(d)); PAIR.append(n2 * len(d))
        h8 = sum(H8) / nbytes
        lz = sum(LZ) / nbytes
        best = min(h8 / 8, lz)
        nib = pair = None
        if typ == 12:
            nib, pair = sum(NIB) / nbytes, sum(PAIR) / nbytes
            # block = 16 bytes of scales + 128 bytes of 4-bit values; scales assumed kept as they are
            best = min(best, (16 + 128 * min(nib, pair) / 4) / 144)
        saved = (1 - best) * tb
        saved_total += saved
        rows.append((name, tb, h8, lz, nib, pair, 1 - best))
        print(f"  {name:5s} {tb/2**30:6.2f} GiB  byte entropy {h8:.3f}/8  xz {lz*100:.1f}%"
              + (f"  4-bit values {nib:.3f}/4 bits (pairs {pair:.3f})" if nib else "") + f"  -> at best {100*(1-best):.1f}% fewer bytes")
    pct = saved_total / total * 100 if total else 0
    lines = ["# Idea 2: lossless tighter weights, measured on the real Glimmer file", "",
             f"{Path(model).name}, {total/2**30:.2f} GiB of weights.", "",
             "| weight type | size | byte entropy (of 8 bits) | xz size | 4-bit values (of 4 bits) | at best saved |", "|---|---|---|---|---|---|"]
    for name, tb, h8, lz, nib, pair, s in rows:
        lines.append(f"| {name} | {tb/2**30:.2f} GiB | {h8:.3f} | {lz*100:.1f}% | {('%.3f' % min(nib, pair)) if nib else '-'} | {s*100:.1f}% |")
    lines += ["", f"All weights: at best **{pct:.1f}% fewer bytes** per written token, before paying for unpacking.", "",
              "Verdict: " + ("worth a kernel prototype (idea 2 survives)." if pct >= 15 else
                             "dead: the stored bits are already close to random, so a lossless coder can't cut enough to pay for unpacking it on the card." if pct < 10 else
                             "marginal: the saving would mostly go to unpacking cost.")]
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"\nAll weights: at best {pct:.1f}% fewer bytes. Wrote {a.out}")


if __name__ == "__main__":
    main()
