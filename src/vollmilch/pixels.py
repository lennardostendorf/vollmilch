"""Pixel clusters without segmentation, after spatiomic (spatiomic.org).

    sample   random windows inside every region (pixel_windows), pooled equally over samples
    scale    per channel: clip to [low, high] percentiles of the pooled sample, then scale to [0, 1];
             fitted once and applied to every image
    SOM      batch self-organising map on the scaled sample; each node is a typical pixel profile
    cluster  kNN graph of the SOM nodes + Leiden
    label    every pixel gets the cluster of its nearest node (0 = outside the region or empty)

Background-subtracted images (most pixels exactly 0, e.g. MELC): pixels with no signal in any channel
are set aside as background (label 0) and left out of training, and clip `auto` keeps the low end.

Outputs in <output>/pixels/: model.npz (reused for new samples), labels/<sample>.tif|png,
clusters.csv, abundance.csv, neighbors.csv, pixels.html.
"""
from __future__ import annotations

import base64
import colorsys
import json
import logging
import time
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .cofactors import REMOVED, marker_channels, pileup, pixel_windows
from .report import Blob

log = logging.getLogger("vollmilch")

CHUNK = 8192           # pixels per nearest-node computation (chunk x nodes distance matrix)
BLOCK_ROWS = 256       # image rows read at a time while labelling
VIEW_MAX = 2048        # longest side of the label images in the viewer
LOW_SIGNAL = 0.1       # clusters below this on every scaled marker are drawn grey (tissue background)
LOW_COLOR = "#4b5263"
PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#fabed4",
           "#469990", "#dcbeff", "#9a6324", "#fffac8", "#800000", "#aaffc3", "#808000", "#ffd8b1", "#000075"]


def colors(k: int, low=None) -> list[str]:
    """Distinct colours: a fixed palette, then evenly spaced hues; low-signal clusters grey."""
    low = np.zeros(k, bool) if low is None else np.asarray(low, bool)
    pal = PALETTE + ["#%02x%02x%02x" % tuple(int(255 * x) for x in colorsys.hls_to_rgb((i * 0.618034) % 1, 0.55, 0.75))
                     for i in range(k)]
    it = iter(pal)
    return [LOW_COLOR if lo else next(it) for lo in low]


# ---------------------------------------------------------------------------- nearest node / SOM
def _torch_device():
    """A torch GPU device (CUDA or Apple MPS) if available, else None (numpy is used)."""
    try:
        import torch
    except ImportError:
        return None
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return None


def nearest(X: np.ndarray, W: np.ndarray, device=None):
    """Index of the nearest row of W for every row of X and its squared distance, in chunks.
    device: a torch device to compute on, or None for numpy."""
    n = len(X)
    idx = np.empty(n, np.int64)
    d2 = np.empty(n, np.float32)
    if device is not None:
        import torch

        Wt = torch.as_tensor(W, dtype=torch.float32, device=device)
        w2 = (Wt * Wt).sum(1)
        for a in range(0, n, CHUNK):
            x = torch.as_tensor(X[a:a + CHUNK], dtype=torch.float32, device=device)
            d = (x * x).sum(1, keepdim=True) - 2 * x @ Wt.T + w2
            m, i = d.min(1)
            idx[a:a + CHUNK], d2[a:a + CHUNK] = i.cpu().numpy(), m.clamp_min(0).cpu().numpy()
        return idx, d2
    W = W.astype(np.float32)
    w2 = (W * W).sum(1)
    for a in range(0, n, CHUNK):
        x = X[a:a + CHUNK]
        d = (x * x).sum(1, keepdims=True) - 2 * x @ W.T + w2
        i = d.argmin(1)
        idx[a:a + CHUNK], d2[a:a + CHUNK] = i, np.maximum(d[np.arange(len(x)), i], 0)
    return idx, d2


def train_som(X: np.ndarray, grid, iterations: int, seed: int = 0, device=None) -> np.ndarray:
    """Batch SOM: nodes start as random training pixels; every epoch each node becomes the
    neighbourhood-weighted mean of the pixels nearest to the nodes around it. Gaussian neighbourhood on
    the grid, sigma from ceil(min(grid) / 2) / 2 decaying exponentially to 10 % (as in spatiomic)."""
    rows, cols = grid
    k = rows * cols
    rng = np.random.default_rng(seed)
    W = X[rng.choice(len(X), k, replace=len(X) < k)].astype(np.float64)
    C = X.shape[1]
    ry, rx = np.arange(rows), np.arange(cols)
    s0 = np.ceil(min(grid) / 2) / 2

    def smooth(A, hy, hx):  # Gaussian on the grid = along rows, then along columns (no nodes x nodes matrix)
        A = A.reshape(rows, cols, -1)
        return np.einsum("kl,ilc->ikc", hx, np.einsum("ij,jkc->ikc", hy, A)).reshape(k, -1)

    for t in range(iterations):
        sigma = s0 * 0.1 ** (t / max(iterations - 1, 1))
        bmu, d2 = nearest(X, W, device)
        N = np.bincount(bmu, minlength=k).astype(np.float64)[:, None]
        S = np.stack([np.bincount(bmu, X[:, c], minlength=k) for c in range(C)], 1)
        hy = np.exp(-(ry[:, None] - ry[None]) ** 2 / (2 * sigma * sigma))
        hx = np.exp(-(rx[:, None] - rx[None]) ** 2 / (2 * sigma * sigma))
        den = smooth(N, hy, hx)[:, 0]
        W = np.where(den[:, None] > 0, smooth(S, hy, hx) / np.maximum(den, 1e-12)[:, None], W)
        log.debug("  SOM epoch %d/%d: sigma %.2f, quantization error %.4f", t + 1, iterations, sigma, np.sqrt(d2).mean())
    log.info("  SOM %dx%d: %d epochs, quantization error %.4f", rows, cols, iterations, np.sqrt(nearest(X, W, device)[1]).mean())
    return W.astype(np.float32)


def cluster_nodes(W: np.ndarray, n_neighbors: int, resolution: float, seed: int = 0) -> np.ndarray:
    """Leiden on the kNN graph of the SOM nodes -> cluster 1..K per node (1 = largest)."""
    try:
        import anndata as ad_mod
        import scanpy as sc
    except ImportError as e:
        raise ImportError("pixel clusters need scanpy: pip install 'vollmilch[embed]'") from e

    ad = ad_mod.AnnData(W.astype(np.float32))
    sc.pp.neighbors(ad, use_rep="X", n_neighbors=int(min(n_neighbors, len(W) - 1)), random_state=seed)
    kw = dict(resolution=resolution, random_state=seed)
    try:
        sc.tl.leiden(ad, flavor="igraph", n_iterations=2, directed=False, **kw)
    except TypeError:  # older scanpy
        sc.tl.leiden(ad, **kw)
    lab = ad.obs["leiden"].astype(int).to_numpy()
    order = np.argsort(-np.bincount(lab), kind="stable")  # renumber by node count
    remap = np.empty_like(order)
    remap[order] = np.arange(1, len(order) + 1)
    return remap[lab]


def merge_empty(node_cluster: np.ndarray, hits: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Clusters made only of nodes no training pixel is nearest to would stay empty: give their nodes
    the cluster of the nearest node with pixels, then number clusters 1..K by pixel share."""
    nc = node_cluster.copy()
    per = np.bincount(nc, weights=hits)
    dead = np.isin(nc, np.flatnonzero(per == 0))
    if dead.any():
        live = np.flatnonzero(~dead)
        nc[dead] = nc[live[nearest(W[dead], W[live])[0]]]
    per = np.bincount(nc, weights=hits)
    used = np.flatnonzero(per > 0)
    order = used[np.argsort(-per[used], kind="stable")]
    remap = np.zeros(per.size, np.int64)
    remap[order] = np.arange(1, len(order) + 1)
    return remap[nc]


# ---------------------------------------------------------------------------- model
def pixel_channel_list(cfg, source) -> list[str]:
    pc = cfg["pixels"]
    chans = marker_channels(cfg, source) if pc["channels"] in ("all", None) else \
        [source.channel_names[source.channel_index(c)] for c in pc["channels"]]
    excl = {c.lower() for c in (pc.get("exclude") or [])}
    return [c for c in chans if c.lower() not in excl]


def _sample_pixels(source, region, chans, budget, rng):
    wins = pixel_windows(region, budget, rng)
    return np.stack([np.concatenate([source.read(region.image, c, bb)[wm] for bb, wm in wins]) for c in chans],
                    1).astype(np.float32)


def fit_model(cfg, source, regions, chans) -> dict:
    pc = cfg["pixels"]
    seed, n_train = int(pc["seed"]), int(pc["train_pixels"])
    t0 = time.time()
    from .pipeline import sample_seed

    parts = []
    for r in regions:  # oversample: in background-subtracted images most pixels are empty
        parts.append(_sample_pixels(source, r, chans, 5 * n_train, np.random.default_rng(sample_seed(r.sample, seed + 3))))
    pooled = np.concatenate(parts)
    subtracted = np.mean([pileup(pooled[:, c]) >= REMOVED["pixels"] for c in range(len(chans))]) >= 0.5
    rng = np.random.default_rng(seed)
    X = []
    for p in parts:
        if subtracted:
            p = p[(p > 0).any(1)]
        X.append(p[rng.choice(len(p), n_train, replace=False)] if len(p) > n_train else p)
    X = np.concatenate(X)
    if len(X) < 1000:
        raise ValueError(f"only {len(X)} pixels with signal to train on; check the regions and channels")
    clip = pc["clip"] if pc["clip"] != "auto" else ([0.0, 99.95] if subtracted else [50.0, 99.95])
    lo, hi = np.percentile(X, clip, axis=0)
    hi = np.where(hi > lo, hi, lo + 1)
    Xs = scale(X, lo, hi)
    device = _torch_device()
    log.info("pixel model: %d training pixels x %d channels from %d samples%s; clip %s percentiles; %s",
             len(X), len(chans), len(regions), " (background-subtracted: empty pixels set aside)" if subtracted else "",
             clip, f"torch on {device}" if device is not None else "numpy")
    W = train_som(Xs, tuple(pc["som"]), int(pc["iterations"]), seed, device)
    node_cluster = cluster_nodes(W, int(pc["n_neighbors"]), float(pc["resolution"]), seed)
    node_cluster = merge_empty(node_cluster, np.bincount(nearest(Xs, W, device)[0], minlength=len(W)), W)
    log.info("  %d pixel clusters (%.0f s)", node_cluster.max(), time.time() - t0)
    return {"channels": np.array(chans), "lo": lo.astype(np.float32), "hi": hi.astype(np.float32), "nodes": W,
            "node_cluster": node_cluster, "subtracted": bool(subtracted), "clip": np.array(clip, float),
            "params": json.dumps({k: pc[k] for k in ("channels", "exclude", "train_pixels", "clip", "som",
                                                     "iterations", "n_neighbors", "resolution", "seed")}, sort_keys=True),
            "version": __version__}


def scale(X: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.clip((X - lo) / (hi - lo), 0, 1).astype(np.float32)


def load_model(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    m = {k: z[k] for k in z.files}
    m["subtracted"] = bool(m["subtracted"])
    m["params"], m["version"] = str(m["params"]), str(m["version"])
    m["channels"] = [str(c) for c in m["channels"]]
    return m


# ---------------------------------------------------------------------------- labelling
def label_region(source, region, model, bin_=1, device=None):
    """Cluster label image of the region (bounding box, at 1/bin resolution; 0 = outside or empty) and
    per-cluster statistics: pixel counts, sums of scaled and raw intensities, adjacent pairs."""
    chans, lo, hi, W, nc = model["channels"], model["lo"], model["hi"], model["nodes"], model["node_cluster"]
    K, C = int(nc.max()), len(chans)
    lut = np.r_[nc].astype(np.uint16)
    y0, y1, x0, x1 = region.bbox
    mask = region.mask()
    H, Wd = (y1 - y0) // bin_, (x1 - x0) // bin_
    labels = np.zeros((H, Wd), np.uint16)
    count = np.zeros(K + 1)
    s_scaled, s_raw = np.zeros((K + 1, C)), np.zeros((K + 1, C))
    pairs = np.zeros((K + 1) * (K + 1))
    rows = BLOCK_ROWS - BLOCK_ROWS % bin_ or bin_
    prev = None
    for a in range(0, H * bin_, rows):
        b = min(a + rows, H * bin_)
        h = (b - a) // bin_
        X = np.stack([source.read(region.image, c, (y0 + a, y0 + b, x0, x0 + Wd * bin_)) for c in chans], -1).astype(np.float32)
        m = mask[a:b, :Wd * bin_]
        if bin_ > 1:
            X = X.reshape(h, bin_, Wd, bin_, C).mean((1, 3))
            m = m.reshape(h, bin_, Wd, bin_).mean((1, 3)) >= 0.5
        X = X.reshape(-1, C)
        keep = m.ravel() & ((X > 0).any(1) if model["subtracted"] else True)
        lab = np.zeros(len(X), np.uint16)
        if keep.any():
            Xs = scale(X[keep], lo, hi)
            idx, _ = nearest(Xs, W, device)
            lab[keep] = lut[idx]
            for c in range(C):
                s_scaled[:, c] += np.bincount(lab[keep], Xs[:, c], minlength=K + 1)
                s_raw[:, c] += np.bincount(lab[keep], X[keep, c], minlength=K + 1)
        count += np.bincount(lab, minlength=K + 1)
        blk = lab.reshape(h, Wd)
        labels[a // bin_:a // bin_ + h] = blk
        # adjacent pixel pairs (right and down neighbours; the row above from the previous block)
        for p, q in ((blk[:, :-1], blk[:, 1:]), (blk[:-1], blk[1:])) + (((prev, blk[:1]),) if prev is not None else ()):
            p, q = p.ravel().astype(np.int64), q.ravel().astype(np.int64)
            ok = (p > 0) & (q > 0) & (p != q)
            pairs += np.bincount(p[ok] * (K + 1) + q[ok], minlength=(K + 1) ** 2)
        prev = blk[-1:]
    P = pairs.reshape(K + 1, K + 1)
    return labels, {"count": count, "scaled": s_scaled, "raw": s_raw, "pairs": P + P.T}


def neighbor_enrichment(pairs: np.ndarray, count: np.ndarray) -> np.ndarray:
    """log2(observed / expected) share of each cluster's foreign neighbours (row) that are of cluster
    (column); expected = the column cluster's share of all other clustered pixels. NaN without contacts."""
    P, n = pairs[1:, 1:], count[1:]
    f = n / max(n.sum(), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        obs = P / P.sum(1, keepdims=True)
        exp = f[None, :] / (1 - f[:, None])
        out = np.log2(obs / exp)
    out[~np.isfinite(out)] = np.nan
    np.fill_diagonal(out, np.nan)
    return out


def _preview(labels: np.ndarray, cols: list[str], max_side: int):
    step = int(np.ceil(max(labels.shape) / max_side))
    small = labels[::step, ::step]
    rgb = np.array([[0, 0, 0]] + [[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in cols], np.uint8)
    return small, rgb[small], step


# ---------------------------------------------------------------------------- command
def run_pixels(cfg, samples=None, refit=False, out_path=None) -> Path:
    import tifffile
    from PIL import Image

    from .regions import get_regions
    from .sources import open_source

    t0 = time.time()
    pc = cfg["pixels"]
    out = cfg.out / "pixels"
    (out / "labels").mkdir(parents=True, exist_ok=True)
    source = open_source(cfg)
    regions = get_regions(cfg, source)
    if samples:
        want = set(samples)
        regions = [r for r in regions if r.sample in want or r.name in want]
    if not regions:
        raise ValueError("no samples")
    chans = pixel_channel_list(cfg, source)
    mpath = out / "model.npz"
    if mpath.exists() and not refit:
        model = load_model(mpath)
        if model["channels"] != chans:
            raise ValueError(f"{mpath} was fitted on other channels; run with --refit")
        params = json.dumps({k: pc[k] for k in json.loads(model["params"])}, sort_keys=True)
        if params != model["params"]:
            log.warning("pixel model %s was fitted with other pixels: settings; --refit to use the current ones", mpath)
        log.info("pixel model: reusing %s (%d clusters)", mpath, int(model["node_cluster"].max()))
    else:
        model = fit_model(cfg, source, get_regions(cfg, source), chans)  # trained on all samples
        np.savez_compressed(mpath, **{k: (np.array(v) if not isinstance(v, np.ndarray) else v) for k, v in model.items()})
        model = load_model(mpath)
    K = int(model["node_cluster"].max())
    profile = np.stack([model["nodes"][model["node_cluster"] == k].mean(0) for k in range(1, K + 1)])
    low = profile.max(1) < LOW_SIGNAL
    cols = colors(K, low)
    device = _torch_device()
    bin_ = int(pc["bin"])

    blob, smeta = Blob(), []
    tot = {"count": np.zeros(K + 1), "scaled": np.zeros((K + 1, len(chans))), "raw": np.zeros((K + 1, len(chans))),
           "pairs": np.zeros((K + 1, K + 1))}
    abundance = []
    for si, r in enumerate(regions):
        t = time.time()
        labels, st = label_region(source, r, model, bin_, device)
        tifffile.imwrite(out / "labels" / f"{r.sample}.tif", labels, compression="zlib",
                         tile=(512, 512) if min(labels.shape) >= 512 else None)
        small, rgb, step = _preview(labels, cols, 2000)
        Image.fromarray(rgb).save(out / "labels" / f"{r.sample}.png")
        small, _, step = _preview(labels, cols, VIEW_MAX)
        blob.add(f"labels:{si}", small.astype(np.uint8 if K < 255 else np.uint16))
        for k in tot:
            tot[k] += st[k]
        n = st["count"]
        abundance.append(n)
        smeta.append({"name": r.sample, "w": int(small.shape[1]), "h": int(small.shape[0]), "step": step * bin_,
                      "pixels": int(n[1:].sum()), "background": int(n[0])})
        log.info("  %s: %d x %d px labelled in %.0f s (%.0f %% background)", r.sample, labels.shape[1], labels.shape[0],
                 time.time() - t, 100 * n[0] / max(n.sum(), 1))
    source.close()

    n = tot["count"]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_scaled = tot["scaled"][1:] / n[1:, None]
        mean_raw = tot["raw"][1:] / n[1:, None]
    enr = neighbor_enrichment(tot["pairs"], n)
    ab = np.array(abundance)[:, 1:]
    frac = ab / np.maximum(ab.sum(1, keepdims=True), 1)
    names = [f"C{k}" for k in range(1, K + 1)]
    pd.DataFrame({"cluster": names, "pixels": n[1:].astype(int), "pct": np.round(100 * n[1:] / max(n[1:].sum(), 1), 3),
                  **{f"{c}:scaled": np.round(mean_scaled[:, i], 4) for i, c in enumerate(chans)},
                  **{f"{c}:raw": np.round(mean_raw[:, i], 2) for i, c in enumerate(chans)}}).to_csv(out / "clusters.csv", index=False)
    rows = [{"sample": s["name"], "cluster": names[k], "pixels": int(ab[i, k]), "pct": round(100 * frac[i, k], 3)}
            for i, s in enumerate(smeta) for k in range(K)]
    pd.DataFrame(rows).to_csv(out / "abundance.csv", index=False)
    P = tot["pairs"][1:, 1:]
    pd.DataFrame([{"cluster": names[a], "neighbor": names[b], "pairs": int(P[a, b]),
                   "log2_enrichment": None if np.isnan(enr[a, b]) else round(float(enr[a, b]), 3)}
                  for a in range(K) for b in range(K) if a != b]).to_csv(out / "neighbors.csv", index=False)

    order = list(range(K))
    if K > 2:  # heatmap rows: similar clusters next to each other
        from scipy.cluster.hierarchy import leaves_list, linkage

        order = leaves_list(linkage(np.nan_to_num(mean_scaled), "average")).tolist()
    top = [[chans[i] for i in np.argsort(-np.nan_to_num(mean_scaled[k]))[:3]] for k in range(K)]
    manifest = {
        "title": f"{cfg.get('project') or 'vollmilch'} · pixel clusters", "created": time.strftime("%Y-%m-%d %H:%M"),
        "version": __version__, "markers": chans, "samples": smeta, "bin": bin_, "subtracted": model["subtracted"],
        "clip": [float(x) for x in model["clip"]], "som": [int(x) for x in pc["som"]],
        "clusters": [{"name": names[k], "color": cols[k], "pixels": int(n[k + 1]), "top": top[k], "low": bool(low[k])}
                     for k in range(K)],
        "order": order, "mean_scaled": np.round(np.nan_to_num(mean_scaled), 4).tolist(),
        "abundance": np.round(frac, 5).tolist(),
        "enrichment": [[None if np.isnan(x) else round(float(x), 3) for x in row] for row in enr],
        "blob": blob.index,
    }
    tpl = resources.files("vollmilch").joinpath("viewer/pixels.html").read_text(encoding="utf-8")
    logo = resources.files("vollmilch").joinpath("assets/logo.svg").read_text(encoding="utf-8")
    html = (tpl.replace("__TITLE__", manifest["title"].replace("<", "&lt;"))
               .replace("/*__MANIFEST__*/null", json.dumps(manifest, allow_nan=False).replace("</", "<\\/"))
               .replace("__DATA_B64__", blob.encode())
               .replace("__LOGO_SVG__", logo)
               .replace("__FAVICON__", "data:image/svg+xml;base64," + base64.b64encode(logo.encode()).decode()))
    out_path = Path(out_path) if out_path else out / "pixels.html"
    out_path.write_text(html, encoding="utf-8")
    log.info("pixel clusters: %d clusters, %d samples; viewer %s (%.1f MB, %.0f s)", K, len(smeta), out_path,
             out_path.stat().st_size / 1e6, time.time() - t0)
    return out_path
