#!/usr/bin/env python3
"""Idea 1 test: how much of an agent's output could be drafted by copying from its own context?

Replays saved agent conversations (Hermes session files, or any JSON/JSONL of chat messages) offline.
For every assistant message it walks the real output token by token, the way the engine would write it,
and simulates a copy drafter (llama.cpp's ngram-mod: look up the last N tokens in everything seen so far,
propose what followed them last time). Where the copy draft is wrong or missing, the DFlash-2 drafter
is assumed to keep doing what it does today. Read-only: it changes nothing and sends nothing anywhere
except, if the engine is up, the text to its own /tokenize on this computer for exact Glimmer tokens.

  python3 ideas/copy_probe.py                       # looks in ~/.hermes
  python3 ideas/copy_probe.py --path some/dir/or/file.jsonl
"""
import argparse, json, os, re, sqlite3, statistics, sys, urllib.request
from pathlib import Path

# ----------------------------------------------------------------- reading conversations

def text_of(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for p in content:
            if isinstance(p, dict):
                v = p.get("text") or p.get("content") or ""
                out.append(v if isinstance(v, str) else text_of(v))
            elif isinstance(p, str):
                out.append(p)
        return "".join(out)
    if isinstance(content, dict):
        return text_of(content.get("text") or content.get("content"))
    return str(content)


def msg_parts(m):
    """(role, context_text, [(kind, output_text)]) for one chat message"""
    role = str(m.get("role") or m.get("from") or m.get("type") or "").lower()
    body = text_of(m.get("content") if "content" in m else m.get("value") or m.get("text"))
    parts = []
    think = m.get("reasoning_content") or m.get("reasoning") or m.get("thinking")
    if isinstance(think, str) and think:
        parts.append(("thinking", think))
    # thinking inside the text, as many chat templates write it
    if body and re.search(r"<think>", body):
        mm = re.search(r"<think>(.*?)(</think>|$)", body, re.S)
        if mm:
            parts.append(("thinking", mm.group(1)))
            body = body[:mm.start()] + body[mm.end():]
    if body.strip():
        parts.append(("answer", body))
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function", tc) if isinstance(tc, dict) else {}
        name = fn.get("name", "")
        args = fn.get("arguments", "")
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        parts.append(("tool_call", json.dumps({"name": name, "arguments": "__A__"})[:-8] + args + "}"))
    full = "".join(t for _, t in parts)
    return role, full, parts


def looks_like_messages(x):
    return isinstance(x, list) and len(x) >= 2 and all(isinstance(m, dict) for m in x[:5]) and \
        sum(1 for m in x[:20] if ("role" in m or "from" in m) and ("content" in m or "value" in m or "tool_calls" in m)) >= 2


def find_conversations(obj, out, depth=0):
    if depth > 6:
        return
    if looks_like_messages(obj):
        out.append(obj)
        return
    if isinstance(obj, dict):
        for v in obj.values():
            find_conversations(v, out, depth + 1)
    elif isinstance(obj, list):
        for v in obj[:5000]:
            find_conversations(v, out, depth + 1)


def load_path(p, out):
    p = Path(p)
    if p.suffix in (".db", ".sqlite", ".sqlite3"):
        try:
            con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
            tabs = [r[0] for r in con.execute("select name from sqlite_master where type='table'")]
            for t in tabs:
                cols = [r[1] for r in con.execute(f"pragma table_info('{t}')")]
                if "role" in cols and "content" in cols:
                    sid = next((c for c in ("session_id", "conversation_id", "chat_id") if c in cols), None)
                    order = next((c for c in ("id", "created_at", "timestamp", "rowid") if c in cols or c == "rowid"), "rowid")
                    extra = [c for c in ("tool_calls", "reasoning", "reasoning_content") if c in cols]
                    sel = ", ".join(["role", "content"] + extra + ([sid] if sid else []))
                    convs = {}
                    for row in con.execute(f"select {sel} from '{t}' order by {order}"):
                        m = {"role": row[0], "content": row[1]}
                        for i, c in enumerate(extra):
                            v = row[2 + i]
                            if c == "tool_calls" and isinstance(v, str):
                                try:
                                    v = json.loads(v)
                                except Exception:
                                    v = None
                            m[c] = v
                        convs.setdefault(row[-1] if sid else 0, []).append(m)
                    out.extend(c for c in convs.values() if len(c) >= 2)
        except Exception:
            pass
        return
    try:
        raw = p.read_text(errors="replace")
    except Exception:
        return
    try:
        find_conversations(json.loads(raw), out)
        return
    except Exception:
        pass
    # JSONL: either one conversation per line, or one message per line
    msgs = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
        except Exception:
            continue
        before = len(out)
        find_conversations(o, out)
        if len(out) == before and isinstance(o, dict) and ("role" in o and ("content" in o or "tool_calls" in o)):
            msgs.append(o)
        elif len(out) == before and isinstance(o, dict) and isinstance(o.get("message"), dict):
            msgs.append(o["message"])
    if looks_like_messages(msgs):
        out.append(msgs)


def gather(paths, max_files=4000):
    convs = []
    files = []
    for p in paths:
        p = Path(p).expanduser()
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for f in sorted(p.rglob("*"), key=lambda f: -f.stat().st_mtime if f.is_file() else 0):
                if f.is_file() and f.suffix in (".json", ".jsonl", ".db", ".sqlite", ".sqlite3") and f.stat().st_size < 400e6:
                    files.append(f)
                if len(files) >= max_files:
                    break
    for f in files:
        load_path(f, convs)
    # the same conversation is often saved more than once (a log and a snapshot): keep each once
    seen, uniq = set(), []
    for c in convs:
        key = json.dumps(c[:3], sort_keys=True, default=str)[:4000] + str(len(c))
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    return uniq, files

# ----------------------------------------------------------------- tokens

class Tok:
    def __init__(self, url):
        self.url = url
        self.ok = False
        if url:
            try:
                self.ok = bool(self._remote("hello world"))
            except Exception:
                self.ok = False
        self.vocab = {}

    def _remote(self, text):
        req = urllib.request.Request(self.url.rstrip("/") + "/tokenize", data=json.dumps({"content": text}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())["tokens"]

    def __call__(self, text):
        if not text:
            return []
        if self.ok:
            try:
                return self._remote(text)
            except Exception:
                pass
        # rough stand-in for a BPE tokenizer: words with their leading space, numbers, single symbols
        out = []
        for w in re.findall(r" ?[A-Za-z]+| ?\d{1,3}|\s+|[^\sA-Za-z\d]", text):
            out.append(self.vocab.setdefault(w, len(self.vocab)))
        return out

# ----------------------------------------------------------------- the simulation

class CopyDrafter:
    """llama.cpp's ngram-mod in exact form: last n_match tokens -> the token that followed them last time"""
    def __init__(self, n_match, n_max, n_min):
        self.n, self.n_max, self.n_min = n_match, n_max, n_min
        self.table = {}

    def draft(self, hist):
        n = self.n
        if len(hist) < n:
            return []
        key = list(hist[-n:])
        out = []
        for _ in range(self.n_max):
            t = self.table.get(tuple(key[-n:]))
            if t is None:
                break
            out.append(t)
            key.append(t)
        return out if len(out) >= self.n_min else []


def cost(n, a):
    """seconds for one check of n drafted tokens (the big model reads n+1 positions)"""
    if n + 1 <= a.knee:
        return a.t_check
    return a.t_check + (n + 1 - a.knee) / a.wide_rate


def simulate(convs, tok, a, n_match, n_max, n_min):
    """per kind of output: [tokens, today's seconds, seconds with copy drafting first]"""
    tot, runs = {}, []
    for conv in convs:
        hist = []
        d = CopyDrafter(n_match, n_max, n_min)
        def push(ts):
            for t in ts:
                hist.append(t)
                if len(hist) > n_match:
                    d.table[tuple(hist[-n_match - 1:-1])] = t
        for m in conv:
            role, full, parts = msg_parts(m)
            if role not in ("assistant", "gpt", "model", "ai"):
                push(tok(full) if full else [])
                continue
            for kind, text in parts:
                out = tok(text)
                if not out:
                    continue
                p, t_new = 0, 0.0
                while p < len(out):
                    dr = d.draft(hist)
                    if dr:
                        k = 0
                        while k < len(dr) and p + k < len(out) and dr[k] == out[p + k]:
                            k += 1
                        runs.append(k)
                        step = min(k + 1, len(out) - p)   # kept drafted tokens plus the model's own next token
                        t_new += cost(len(dr), a)
                    else:
                        step = max(1, int(round(min(a.kept, len(out) - p))))  # DFlash-2 as today, on average
                        t_new += a.t_check * step / a.kept
                    push(out[p:p + step])
                    p += step
                r = tot.setdefault(kind, [0, 0.0, 0.0])
                r[0] += len(out); r[1] += len(out) / a.kept * a.t_check; r[2] += t_new
    return tot, runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", action="append", help="folder or file of saved conversations (default ~/.hermes)")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="the engine, for exact tokens (blank = rough tokens)")
    ap.add_argument("--max-convs", type=int, default=300)
    ap.add_argument("--kept", type=float, default=3.0, help="tokens DFlash-2 keeps per check today (his live logs: about 3)")
    ap.add_argument("--t-check", type=float, default=0.055, help="seconds per check today with drafting 4 (about 55 ms)")
    ap.add_argument("--knee", type=int, default=8, help="positions one check reads at the cost of one (llama.cpp's one-pass kernels: 8)")
    ap.add_argument("--wide-rate", type=float, default=530.0, help="tokens/s for positions past the knee (his prompt read: ~530)")
    ap.add_argument("--cost-file", help="widecheck.json from ideas/wide_check.py, to use the measured cost curve")
    ap.add_argument("--out", default="ideas-copy-results.md")
    a = ap.parse_args()
    if a.cost_file and Path(a.cost_file).exists():
        cf = json.loads(Path(a.cost_file).read_text())
        a.t_check, a.knee, a.wide_rate = cf.get("t_check", a.t_check), cf.get("knee", a.knee), cf.get("wide_rate", a.wide_rate)
    paths = a.path or [os.path.expanduser("~/.hermes")]
    convs, files = gather(paths)
    convs = [c for c in convs if any(msg_parts(m)[0] in ("assistant", "gpt", "model", "ai") for m in c)]
    convs.sort(key=len, reverse=True)
    convs = convs[:a.max_convs]
    if not convs:
        print(f"No saved conversations found in {', '.join(paths)} ({len(files)} files looked at).")
        print("Point it at Hermes' session files with --path, or export a few jobs as JSON chat messages.")
        sys.exit(1)
    tok = Tok(a.url)
    print(f"{len(convs)} conversations from {len(files)} files; tokens: {'Glimmer (engine /tokenize)' if tok.ok else 'rough (engine not reachable)'}")
    lines = ["# Idea 1: copy drafting on your real agent traffic", "",
             f"{len(convs)} saved conversations, {'exact Glimmer tokens' if tok.ok else 'rough tokens (engine was not reachable)'}.",
             f"Today's drafter assumed: {a.kept} tokens kept per check at {a.t_check*1000:.0f} ms. "
             f"A check costs one pass up to {a.knee} positions, then {a.wide_rate:.0f} tokens/s.", "",
             "| copy drafter | thinking | answer | tool calls | all writing | drafts kept, median |",
             "|---|---|---|---|---|---|"]
    best = None
    for n_match, n_max, n_min in [(24, 64, 48), (12, 32, 8), (8, 32, 8), (8, 16, 4), (6, 16, 4), (4, 8, 3)]:
        tot, runs = simulate(convs, tok, a, n_match, n_max, n_min)
        def sp(k):
            r = tot.get(k)
            return f"{r[1]/r[2]:.2f}x" if r and r[2] else "-"
        T0 = sum(r[1] for r in tot.values()); T1 = sum(r[2] for r in tot.values())
        overall = T0 / T1 if T1 else 1
        med = statistics.median(runs) if runs else 0
        label = f"match {n_match}, up to {n_max} (min {n_min})" + (" = llama.cpp default" if n_match == 24 else "")
        lines.append(f"| {label} | {sp('thinking')} | {sp('answer')} | {sp('tool_call')} | **{overall:.2f}x** | {med:.0f} of {len(runs)} drafts |")
        print(lines[-1])
        if best is None or overall > best[0]:
            best = (overall, n_match, n_max, n_min, tot)
    tot = best[4]
    share = {k: v[1] for k, v in tot.items()}; s = sum(share.values()) or 1
    lines += ["", "Share of today's writing time: " + ", ".join(f"{k} {v/s*100:.0f}%" for k, v in share.items()) + ".",
              f"Tokens written in these conversations: {sum(v[0] for v in tot.values()):,}.", "",
              f"Best setting: match {best[1]}, drafts up to {best[2]} (at least {best[3]}): writing **{best[0]:.2f}x** as fast as today's DFlash-2 alone.",
              "", "Verdict: " + ("worth a live test (idea 1 survives): above 1.3x on writing." if best[0] >= 1.3 else
                                 "small: copying would not change the writing speed much on this traffic." if best[0] < 1.1 else
                                 "modest: a live test can tell whether it is worth keeping."),
              "", "This assumes DFlash-2 keeps doing as well where the copy drafter has nothing; in llama.cpp the copy drafter goes first and DFlash-2 drafts whenever it has no match."]
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"\nWrote {a.out}")
    print(f"Spec setting to try live: --spec-type ngram-mod,draft-dflash --spec-ngram-mod-n-match {best[1]} --spec-ngram-mod-n-max {best[2]} --spec-ngram-mod-n-min {best[3]}")


if __name__ == "__main__":
    main()
