# Simulate ggml Q4_K quantization (quantize_row_q4_K_ref / make_qkx2_quants, no imatrix)
# on synthetic weight distributions, then measure how compressible the stored bits are.
import numpy as np, sys
rng = np.random.default_rng(0)

def make_qkx2(x, w, nmax=15, rmin=-1.0, rdelta=0.1, nstep=20):
    # x, w: (n, 32)
    mn = np.minimum(x.min(1), 0.0); mx = x.max(1)
    rng_ = np.maximum(mx - mn, 1e-20)
    sw = w.sum(1); swx = (w * x).sum(1)
    iscale = nmax / rng_
    L = np.clip(np.rint(iscale[:, None] * (x - mn[:, None])), 0, nmax)
    scale = 1 / iscale; mnb = mn.copy()
    best = (w * (scale[:, None] * L + mn[:, None] - x) ** 2).sum(1)
    bscale, bmin, bL = scale.copy(), mnb.copy(), L.copy()
    for k in range(nstep + 1):
        isc = (rmin + rdelta * k + nmax) / rng_
        La = np.clip(np.rint(isc[:, None] * (x - mn[:, None])), 0, nmax)
        sl = (w * La).sum(1); sl2 = (w * La * La).sum(1); sxl = (w * La * x).sum(1)
        D = sw * sl2 - sl * sl
        ok = D > 0
        ts = np.where(ok, (sw * sxl - swx * sl) / np.where(ok, D, 1), 0)
        tm = np.where(ok, (sl2 * swx - sl * sxl) / np.where(ok, D, 1), 0)
        pos = tm > 0
        ts = np.where(pos, sxl / np.maximum(sl2, 1e-20), ts); tm = np.where(pos, 0, tm)
        err = (w * (ts[:, None] * La + tm[:, None] - x) ** 2).sum(1)
        better = ok & (err < best)
        best = np.where(better, err, best); bscale = np.where(better, ts, bscale)
        bmin = np.where(better, tm, bmin); bL = np.where(better[:, None], La, bL)
    return bscale, -bmin, bL

def q4k(W):
    # W: (nblocks, 256)
    nb = W.shape[0]
    x = W.reshape(nb, 8, 32)
    av = np.sqrt((W ** 2).sum(1) / 256)
    w = av[:, None, None] + np.abs(x)
    sc, mi, _ = make_qkx2(x.reshape(-1, 32), w.reshape(-1, 32))
    sc = sc.reshape(nb, 8); mi = mi.reshape(nb, 8)
    msc = sc.max(1); mmi = mi.max(1)
    inv_s = np.where(msc > 0, 63 / msc, 0); inv_m = np.where(mmi > 0, 63 / mmi, 0)
    ls = np.clip(np.rint(inv_s[:, None] * sc), 0, 63); lm = np.clip(np.rint(inv_m[:, None] * mi), 0, 63)
    d = (msc / 63).astype(np.float16).astype(np.float32); dmin = (mmi / 63).astype(np.float16).astype(np.float32)
    s = d[:, None] * ls; m = dmin[:, None] * lm
    q = np.where(s[:, :, None] > 0, np.rint((x + m[:, :, None]) / np.where(s > 0, s, 1)[:, :, None]), 0)
    q = np.clip(q, 0, 15).astype(np.int64)
    return q, ls.astype(np.int64), lm.astype(np.int64)

def H(counts):
    p = counts[counts > 0] / counts.sum(); return float(-(p * np.log2(p)).sum())

def cond_H(q, ctx, nctx):
    # H(q | ctx)
    tot = 0.0; n = q.size
    for c in range(nctx):
        sel = q[ctx == c]
        if sel.size: tot += sel.size / n * H(np.bincount(sel, minlength=16))
    return tot

def main():
    dists = {
        "gaussian": lambda n: rng.standard_normal(n),
        "student-t nu=6": lambda n: rng.standard_t(6, n),
        "student-t nu=4": lambda n: rng.standard_t(4, n),
        "laplace": lambda n: rng.laplace(size=n),
    }
    print("dist             H(q)   H(q|scale)  H(q|prev q)  scales H  nibble bytes saved  block bytes saved")
    for name, f in dists.items():
        W = f(4096 * 256).reshape(4096, 256)
        q, ls, lm = q4k(W)
        h0 = H(np.bincount(q.ravel(), minlength=16))
        ctx = np.repeat(ls[:, :, None], 32, 2)
        h1 = cond_H(q.ravel(), ctx.ravel(), 64)
        qq = q.reshape(-1, 32)
        h2 = cond_H(qq[:, 1:].ravel(), qq[:, :-1].ravel(), 16)
        hs = (H(np.bincount(ls.ravel(), minlength=64)) + H(np.bincount(lm.ravel(), minlength=64))) / 2
        best = min(h0, h1)
        nib_save = 1 - best / 4
        # block: 4 bytes d/dmin + 12 bytes scales (96 bits) + 128 bytes nibbles
        blk = 4 + 16 * hs / 8 + 256 * best / 8
        print(f"{name:15s} {h0:6.3f} {h1:9.3f} {h2:11.3f} {hs:9.2f}  {nib_save*100:15.1f}%  {(1-blk/144)*100:15.1f}%")


if __name__ == "__main__":
    main()
