#!/usr/bin/env python3
"""Turns duo-giant-test's measurements into the verdict on the core hypothesis (ideas/CORE.md).

  python3 ideas/giant_report.py --results giant-qwen15.jsonl --giant MODEL.gguf --label "Qwen1.5-MoE-A2.7B + 0.5B"
"""
import argparse, json, re, struct
from pathlib import Path

T_GIANT = 0.200   # seconds per token for a giant streamed from system RAM (the ~5 tok/s Basalt gets on a 5060)
T_CARD = 0.022    # seconds per token for the model that fits on the card (~45 tok/s)


def gguf_info(path):
    """tensor name -> bytes, and the metadata numbers we need, from every file of a (split) GGUF"""
    p = Path(path)
    m = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", p.name)
    files = sorted(p.parent.glob(f"{m.group(1)}-*-of-{m.group(2)}.gguf")) if m else [p]
    sizes, kv = {}, {}
    for f in files:
        size = f.stat().st_size
        with open(f, "rb") as fh:
            rd = fh.read
            u32 = lambda: struct.unpack("<I", rd(4))[0]
            u64 = lambda: struct.unpack("<Q", rd(8))[0]
            assert rd(4) == b"GGUF"
            u32()
            n_t, n_kv = u64(), u64()
            fixed = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
            align = 32

            def val(t):
                if t in fixed:
                    return struct.unpack(fixed[t], rd(struct.calcsize(fixed[t])))[0]
                if t == 8:
                    return rd(u64()).decode(errors="replace")
                if t == 9:
                    it, n = u32(), u64()
                    if it in fixed:
                        fh.seek(struct.calcsize(fixed[it]) * n, 1)
                    else:
                        for _ in range(n):
                            val(it)
                    return None
                raise ValueError(t)
            for _ in range(n_kv):
                k = rd(u64()).decode(errors="replace")
                v = val(u32())
                if re.search(r"\.(expert_count|expert_used_count|block_count)$", k) or k == "general.alignment":
                    kv[k.rsplit(".", 1)[-1]] = v
            align = kv.get("alignment", 32)
            infos = []
            for _ in range(n_t):
                name = rd(u64()).decode(errors="replace")
                nd = u32()
                fh.seek(8 * nd, 1)
                u32()
                infos.append((u64(), name))
            start = (fh.tell() + align - 1) // align * align
        infos.sort()
        for i, (off, name) in enumerate(infos):
            end = infos[i + 1][0] if i + 1 < len(infos) else size - start
            sizes[name] = end - off
    return sizes, kv


def auroc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    allv = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2
        rank_sum += r * sum(1 for k in range(i, j) if allv[k][1])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--giant", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.results) if l.strip()]
    sizes, kv = gguf_info(a.giant)
    routed = sum(v for k, v in sizes.items() if "_exps" in k)
    always = sum(v for k, v in sizes.items() if "_exps" not in k and not k.startswith("token_embd"))
    E, K = kv.get("expert_count", 1), kv.get("expert_used_count", 1)
    head = sizes.get("output.weight", 0)          # easy tokens need the giant's memory only, not its next-token scores
    r_act = routed * K / E                       # routed bytes one token reads
    full = always + r_act                        # bytes one token reads in the giant, every token

    n = sum(r["n_gen"] for r in rows)
    agree = [s == g for r in rows for s, g in zip(r["small_top"], r["giant_top"])]
    ents = [e for r in rows for e in r["small_ent"]]
    au = auroc(ents, [not x for x in agree])
    lines = [f"# Core hypothesis test: {a.label}", "",
             f"{len(rows)} answers written by the giant, {n:,} tokens. Giant: {Path(a.giant).name}, "
             f"{E} routed experts ({K} per token). Routed experts are {routed / (routed + always) * 100:.0f}% of its weights "
             f"and {r_act / full * 100:.0f}% of the bytes one token reads.", "",
             "## 1. Can the small model flag its own mistakes?", "",
             f"The small model writes the giant's next token {sum(agree) / n * 100:.1f}% of the time. "
             f"Its own uncertainty ranks the tokens it gets wrong first with AUROC {au:.2f} (0.5 = no better than chance, 1.0 = perfect).", ""]
    qs = sorted({run["q"] for r in rows for run in r["runs"]})
    lines += ["| share flagged hard | of its mistakes, flagged |", "|---|---|"]
    order_all = []
    for r in rows:
        order_all.append(sorted(range(r["n_gen"]), key=lambda j: -r["small_ent"][j]))
    caught = {}
    for q in qs:
        c = t = 0
        for r, order in zip(rows, order_all):
            nh = max(1, round(q * r["n_gen"]))
            hard = set(order[:nh])
            for j in range(r["n_gen"]):
                if r["small_top"][j] != r["giant_top"][j]:
                    t += 1
                    c += j in hard
        caught[q] = c / t if t else 0
        lines.append(f"| {q * 100:.0f}% | {caught[q] * 100:.0f}% |")

    lines += ["", "## 2. Does the giant still decide the hard tokens the same way?", "",
              "On the hard tokens, how often the giant picks the same token as when it reads everything in full, "
              "when its memory of the easy tokens in between was built:", "",
              "| share hard | without routed experts | with only its top expert | giant without routed experts even on hard tokens | small model alone |",
              "|---|---|---|---|---|"]
    stats = {}
    for q in qs:
        def agg(mode, lite):
            nh = m = 0
            kl = 0.0
            sm = 0
            for r in rows:
                for run in r["runs"]:
                    if abs(run["q"] - q) < 1e-6 and run["easy_mode"] == mode and run["lite_everywhere"] == lite:
                        nh += run["n_hard"]; m += run["hard_match"]; kl += run["hard_kl"]; sm += run["small_hard_match"]
            return (m / nh if nh else float("nan"), kl / nh if nh else float("nan"), sm / nh if nh else float("nan"), nh)
        s1, s2, s3 = agg(1, False), agg(2, False), agg(1, True)
        stats[q] = (s1, s2, s3)
        if q >= 1.0:
            continue
        lines.append(f"| {q * 100:.0f}% | {s1[0] * 100:.1f}% | {s2[0] * 100:.1f}% | {s3[0] * 100:.1f}% | {s1[2] * 100:.1f}% |")

    lines += ["", "## 3. What it would mean for speed and output", "",
              "Whole answers, token by token: the small model writes the easy tokens and the giant the hard ones. "
              "Bytes are what the giant must move per written token, against the giant writing everything itself. "
              f"Speed assumes the giant streams from system RAM at {1 / T_GIANT:.0f} tok/s on its own and the small model writes {1 / T_CARD:.0f} tok/s on the card.", "",
              "| share hard | tokens the same as the giant alone | bytes moved | projected speed |", "|---|---|---|---|"]
    for q in qs:
        if q >= 1.0:
            continue
        hard_match = stats[q][0][0]
        tot = same = 0
        runs_easy = nh_tot = 0
        for r, order in zip(rows, order_all):
            nh = max(1, round(q * r["n_gen"]))
            hard = set(order[:nh])
            prev_easy = False
            for j in range(r["n_gen"]):
                if j not in hard:
                    same += r["small_top"][j] == r["giant_top"][j]
                    if not prev_easy:
                        runs_easy += 1
                    prev_easy = True
                else:
                    prev_easy = False
                tot += 1
            same += hard_match * nh
            nh_tot += nh
        agree_all = same / tot
        n_hard = nh_tot
        # each run of easy tokens: the always-on weights once, for the whole run; each hard token: everything it uses
        bytes_tok = (runs_easy * (always - head) + n_hard * full) / tot / full
        t_tok = (1 - q) * T_CARD + bytes_tok * T_GIANT
        lines.append(f"| {q * 100:.0f}% | {agree_all * 100:.1f}% | {bytes_tok * 100:.0f}% | {1 / t_tok:.1f} tok/s |")
    s1q = {q: stats[q][0][0] for q in qs if q < 1}
    s3q = {q: stats[q][2][0] for q in qs if q < 1}
    held = [q for q in s1q if s1q[q] >= 0.95 and s3q[q] <= s1q[q] - 0.10]
    lines += ["", "## Verdict", ""]
    if held:
        q = min(held)
        lines.append(f"**The hypothesis holds on this pair.** With {q * 100:.0f}% of tokens flagged hard, the giant decides "
                     f"{s1q[q] * 100:.1f}% of them the same way even though it never ran its routed experts on the others, "
                     f"while without routed experts on the hard tokens too it only manages {s3q[q] * 100:.1f}%: the routed experts "
                     "matter where the choice is made, and much less for remembering the easy tokens.")
    elif any(v >= 0.95 for v in s1q.values()):
        lines.append("**Half holds.** The giant's memory survives without routed experts, but it also decides about as well without "
                     "them on the hard tokens, so on this pair the routed experts add little anywhere: try the larger pair.")
    else:
        lines.append("**The hypothesis fails on this pair as tested:** building the giant's memory without its routed experts "
                     "changes its hard decisions too often (under 95% the same at every share tried). "
                     "Next variant to test: keep the top routed expert on easy tokens (second column).")
    out = Path(a.out or Path(a.results).with_suffix(".md"))
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
