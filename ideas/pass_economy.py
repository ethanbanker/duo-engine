# Pass economy: a giant model in system RAM, checked against a strong model that fits on the card.
# Giant alone: 200 ms per token (5 tok/s, the Basalt-on-a-5060 figure). Card model: 22 ms per drafted token (~45 tok/s).
import math
T1, TS = 0.200, 0.022
def union(K, p, reuse):
    # distinct routed experts touched by K consecutive tokens, relative to one token.
    # reuse = share of a token's experts already used by the token before it.
    u, cov = 1.0, p
    for _ in range(K - 1):
        fresh = (1 - reuse) * (1 - cov)     # new experts this token adds, as a share of k
        u += fresh; cov = min(1.0, cov + fresh * p)
    return u
def rate(alpha, shared, p, reuse):
    best = (0, 0)
    for K in range(1, 65):
        E = (1 - alpha ** (K + 1)) / (1 - alpha)
        tg = T1 * (shared + (1 - shared) * union(K + 1, p, reuse))
        r = E / (K * TS + tg)
        best = max(best, (r, K))
    return best
print("tok/s (best draft length) for a giant at 5 tok/s alone, card model drafting at 45 tok/s")
cases = [("dense giant (all weights shared by every token)", 1.0, 0, 0),
         ("MoE giant, routing independent token to token", 0.25, 8/256, 0.0),
         ("MoE giant, 50% of experts reused by the next token", 0.25, 8/256, 0.5),
         ("MoE giant, 80% reused", 0.25, 8/256, 0.8)]
print(f"{'':52s}" + "".join(f"  a={a:.2f}" for a in (0.7, 0.8, 0.85, 0.9, 0.95, 0.98)))
for name, sh, p, r in cases:
    row = [rate(a, sh, p, r) for a in (0.7, 0.8, 0.85, 0.9, 0.95, 0.98)]
    print(f"{name:52s}" + "".join(f"  {x:5.1f}({k:2d})" for x, k in row))
