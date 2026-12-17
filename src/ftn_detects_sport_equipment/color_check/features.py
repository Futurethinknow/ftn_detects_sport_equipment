"""Per-swatch features for the CPU color check: the swatch's own color numbers, its relation to every bigger swatch,
where its pixels sit in the cutout (edges, creases, spread) and the item's metallic flag.

Adapted from the runway colour check. Training (scripts/train_color_check.py) and scoring use the same code, so a model
trained there scores identically here. Lab is always computed from the swatch hex so removed and kept swatches look the same.
"""
import numpy as np
from scipy import ndimage

NEUTRAL_C = 8
GATES = ["True Black", "Metal Color Hint", "Metal", "True White", "Neutral Mass", "Neon", "True Color"]


def srgb_to_lab(rgb):
    c = np.asarray(rgb, dtype=float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def swatch(hex_code, p, gate):
    """Candidate dict for one swatch from its hex, share and gate name."""
    h = hex_code.lstrip("#")
    lab = srgb_to_lab(np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]))
    chroma = float(np.hypot(lab[1], lab[2]))
    hue = float(np.degrees(np.arctan2(lab[2], lab[1])) % 360)
    return {"hex": "#" + h.lower(), "L": float(lab[0]), "a": float(lab[1]), "b": float(lab[2]), "C": chroma, "h": hue,
            "p": float(p), "gate": str(gate or "")}


def hue_diff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def pixel_maps(image, cands):
    im = image.convert("RGBA").copy()
    im.thumbnail((300, 300))
    arr = np.asarray(im).astype(float)
    alpha = arr[..., 3] > 20
    lab = srgb_to_lab(arr[..., :3])
    centers = np.array([[c["L"], c["a"], c["b"]] for c in cands])
    lbl = np.linalg.norm(lab[..., None, :] - centers[None, None], axis=-1).argmin(-1)
    lbl[~alpha] = -1
    return lbl, alpha, lab[..., 0]


def item_features(image, metallic, cands, gates=GATES):
    lbl, alpha, L = pixel_maps(image, cands)
    n = len(cands)
    edge = alpha & ~ndimage.binary_erosion(alpha, iterations=3)
    grad = np.hypot(*np.gradient(ndimage.gaussian_filter(L, 1.5)))
    ys, xs = np.nonzero(alpha)
    cy, cx = (ys.mean(), xs.mean()) if len(ys) else (0, 0)
    size = max(1.0, np.sqrt(alpha.sum()))
    touch = np.zeros((n, n))
    for k in range(n):
        mk = lbl == k
        if mk.sum():
            ring = ndimage.binary_dilation(mk) & ~mk
            for m in range(n):
                if m != k:
                    touch[k, m] = (ring & (lbl == m)).sum() / max(1, ring.sum())
    order = sorted(range(n), key=lambda i: -cands[i]["p"])
    rank = {i: r for r, i in enumerate(order)}
    feats = []
    for k, c in enumerate(cands):
        mk = lbl == k
        cnt = mk.sum()
        if cnt:
            py, px = np.nonzero(mk)
            spatial = [edge[mk].mean(), grad[mk].mean(), (py.mean() - cy) / size, (px.mean() - cx) / size,
                       py.std() / size, px.std() / size, ndimage.label(mk)[1] / max(1, cnt) * 100]
        else:
            spatial = [0, 0, 0, 0, 0, 0, 0]
        own = [c["L"], c["C"], np.sin(np.radians(c["h"])), np.cos(np.radians(c["h"])), c["p"], rank[k], n,
               float(rank[k] == 0)] + [float(g in c["gate"]) for g in gates]
        # best "parent": the bigger candidate it most looks like a lighting variant of
        best, rel = None, [0.0] * 9
        for m in order[:rank[k]]:
            cm = cands[m]
            dh = hue_diff(c["h"], cm["h"]) if min(c["C"], cm["C"]) >= NEUTRAL_C else 0.0
            score = dh / 10 + abs(c["C"] - cm["C"]) / 10 - touch[k, m] * 5
            if best is None or score < best:
                best = score
                rel = [c["L"] - cm["L"], c["C"] - cm["C"], dh, touch[k, m], cm["p"], cm["L"], cm["C"],
                       c["p"] / max(cm["p"], 1e-6), 1.0]
        big = cands[order[0]]
        top = [c["L"] - big["L"], c["C"] - big["C"],
               hue_diff(c["h"], big["h"]) if min(c["C"], big["C"]) >= NEUTRAL_C else 0.0,
               touch[k, order[0]] if order[0] != k else 0.0]
        darker = sum(1 for o in cands if o["L"] > c["L"])
        feats.append(own + spatial + rel + top + [darker / n, touch[k].sum(), float(bool(metallic))])
    return feats
