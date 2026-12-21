#!/usr/bin/env python3
"""Draws the README's charts (docs/img/*.svg) from the numbers measured on the test desktop. Re-run after new results."""
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "img"
STYLE = """<style>
.bg{fill:#ffffff}.t{fill:#191919;font:600 15px system-ui,-apple-system,'Segoe UI',sans-serif}
.s{fill:#666666;font:12px system-ui,-apple-system,'Segoe UI',sans-serif}.l{fill:#191919;font:13px system-ui,-apple-system,'Segoe UI',sans-serif}
.v{fill:#191919;font:600 13px system-ui,-apple-system,'Segoe UI',sans-serif;font-variant-numeric:tabular-nums}
.ax{stroke:#d0d0d0;stroke-width:1}.ref{stroke:#666666;stroke-width:1.5;stroke-dasharray:6 4}
.c1{fill:#257de0}.c2{fill:#f47230}
@media (prefers-color-scheme: dark){.bg{fill:#191919}.t,.l,.v{fill:#efefef}.s{fill:#9c9c9c}.ax{stroke:#3a3a3a}.ref{stroke:#9c9c9c}.c1{fill:#338ced}.c2{fill:#e76624}}
</style>"""


def bar(x, y, w, h, cls):
    """a bar with a 4px rounded data end, square at the baseline"""
    r = min(4, w / 2, h / 2)
    return (f'<path class="{cls}" d="M{x:.1f},{y:.1f} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r:.1f} '
            f'a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z"/>')


def hbars(name, title, sub, rows, unit, vmax, ref=None, note=None, label_w=300, width=820):
    """one series of horizontal bars: rows = [(label, value, shown)]"""
    top, rowh, bh = 66, 40, 22
    plot_w = width - label_w - 90
    h = top + rowh * len(rows) + (52 if note else 30)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{h}" viewBox="0 0 {width} {h}" role="img" aria-label="{title}">',
         STYLE, f'<rect class="bg" width="{width}" height="{h}" rx="10"/>',
         f'<text class="t" x="20" y="30">{title}</text>', f'<text class="s" x="20" y="50">{sub}</text>']
    x0 = label_w
    o.append(f'<line class="ax" x1="{x0}" y1="{top - 6}" x2="{x0}" y2="{top + rowh * len(rows) - 10}"/>')
    for i, (lab, v, shown) in enumerate(rows):
        y = top + i * rowh
        w = max(6, plot_w * v / vmax)
        o.append(f'<text class="l" x="{x0 - 12}" y="{y + bh / 2 + 4.5}" text-anchor="end">{lab}</text>')
        o.append(bar(x0, y, w, bh, "c1"))
        o.append(f'<text class="v" x="{x0 + w + 8}" y="{y + bh / 2 + 4.5}">{shown}</text>')
    if ref:
        rx = x0 + plot_w * ref[0] / vmax
        o.append(f'<line class="ref" x1="{rx:.1f}" y1="{top - 10}" x2="{rx:.1f}" y2="{top + rowh * len(rows) - 6}"/>')
        o.append(f'<text class="s" x="{rx + 6:.1f}" y="{top + rowh * len(rows) + 8}">{ref[1]}</text>')
    if note:
        o.append(f'<text class="s" x="20" y="{h - 14}">{note}</text>')
    o.append("</svg>")
    (OUT / f"{name}.svg").write_text("\n".join(o) + "\n")


def grouped(name, title, sub, groups, series, vmax, ref=None, note=None, label_w=170, width=820):
    """two series side by side per group: groups = [(label, [v1, v2])], series = [name1, name2]"""
    top, bh, gap, grp = 86, 20, 2, 60
    plot_w = width - label_w - 90
    h = top + grp * len(groups) + (52 if note else 30)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{h}" viewBox="0 0 {width} {h}" role="img" aria-label="{title}">',
         STYLE, f'<rect class="bg" width="{width}" height="{h}" rx="10"/>',
         f'<text class="t" x="20" y="30">{title}</text>', f'<text class="s" x="20" y="50">{sub}</text>']
    lx = 20
    for k, s in enumerate(series):
        o.append(bar(lx, 60, 12, 12, f"c{k + 1}"))
        o.append(f'<text class="l" x="{lx + 18}" y="70.5">{s}</text>')
        lx += 30 + 7.5 * len(s)
    x0 = label_w
    o.append(f'<line class="ax" x1="{x0}" y1="{top - 6}" x2="{x0}" y2="{top + grp * len(groups) - 14}"/>')
    for i, (lab, vals) in enumerate(groups):
        y = top + i * grp
        o.append(f'<text class="l" x="{x0 - 12}" y="{y + bh + 4}" text-anchor="end">{lab}</text>')
        for k, v in enumerate(vals):
            yy = y + k * (bh + gap)
            w = plot_w * v / vmax
            o.append(bar(x0, yy, w, bh, f"c{k + 1}"))
            o.append(f'<text class="v" x="{x0 + w + 8}" y="{yy + bh / 2 + 4.5}">{v:g}</text>')
    if ref:
        rx = x0 + plot_w * ref[0] / vmax
        o.append(f'<line class="ref" x1="{rx:.1f}" y1="{top - 10}" x2="{rx:.1f}" y2="{top + grp * len(groups) - 10}"/>')
        o.append(f'<text class="s" x="{rx - 6:.1f}" y="{top - 14}" text-anchor="end">{ref[1]}</text>')
    if note:
        o.append(f'<text class="s" x="20" y="{h - 14}">{note}</text>')
    o.append("</svg>")
    (OUT / f"{name}.svg").write_text("\n".join(o) + "\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    hbars("glimmer-turn", "Glimmer 1.5 30B: one agent worker turn",
          "Seconds from sending a turn to a finished answer, thinking on (lower is better). RX 7800 XT + GTX 1080 Ti.",
          [("First working setup (Dec 20)", 29.0, "29.0 s"),
           ("Drafting depth and prompt batch tuned", 27.8, "27.8 s"),
           ("Engine's own 1080 Ti q4_K kernel", 26.7, "26.7 s"),
           ("73% of layers on the Radeon", 24.5, "24.5 s"),
           ("Multi-token kernel + 384-token prompt pieces", 23.5, "23.5 s")],
          "s", 32, label_w=360, note="Each step measured on the desktop against the step before it, with full worker turns. 19% faster overall.")
    hbars("qwen-speed", "Qwen4-35B-A3B: writing speed",
          "Tokens per second while writing a reply, short context (higher is better).",
          [("Ollama (Radeon, part of the model in RAM)", 24, "~24 tok/s"),
           ("llama.cpp, both cards by hand", 41.3, "41.3 tok/s"),
           ("Duo engine, both cards, one process", 52.6, "52.6 tok/s")],
          "tok/s", 60, label_w=330, note="Measured Dec 18, 2026. Duo engine keeps 45 tok/s at 128K context and 40 tok/s at 256K.")
    hbars("qwen-first-token", "Qwen4-35B-A3B: wait for the first token in an agent session",
          "Seconds per turn after the first, ~15K-token system prompt and ~3K new tokens a turn (lower is better).",
          [("Ollama, 32K context", 10.5, "9 to 12 s"),
           ("Duo engine, 256K context", 2.6, "~2.6 s")],
          "s", 13, label_w=250, note="Duo engine reuses the chat it has already read, so the wait stays flat as the session grows.")
    grouped("kernel-1080ti", "GTX 1080 Ti: q4_K weight reads",
            "GB/s while multiplying a 4096 x 14336 q4_K matrix (higher is better). The card's memory speed is 484 GB/s.",
            [("1 token", [247, 307]), ("5 tokens (drafted check)", [165, 217])],
            ["llama.cpp's kernel", "Duo engine's kernel"], 520, ref=(484, "memory speed, 484 GB/s"), label_w=200,
            note="llama.cpp's figures are 51% and 34% of the card's memory speed, measured at full clock with the same test.")
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.svg"))))
