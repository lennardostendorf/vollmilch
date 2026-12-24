"""Nucleus / cell segmentation with Cellpose 4 (Cellpose-SAM or CellposeDINO) in overlapping windows, or a grid of squares
(segmentation.mode grid, at the end of this file).

Each window is segmented independently; an object is kept by the window whose core
(the window minus half the overlap on interior sides) contains its centroid, so every
object is taken from exactly one window and is never cut at a window border as long as
the overlap is larger than the object diameter.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

log = logging.getLogger("vollmilch")


# ---------------------------------------------------------------------------- helpers
def percentile_range(arr: np.ndarray, mask: np.ndarray | None, pcts=(1, 99.8), max_samples=2_000_000, seed=0):
    vals = arr[mask] if mask is not None else arr.ravel()
    if vals.size == 0:
        return 0.0, 1.0
    if vals.size > max_samples:
        vals = np.random.default_rng(seed).choice(vals, max_samples, replace=False)
    lo, hi = np.percentile(vals.astype(np.float64), pcts)
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def window_starts(n: int, tile: int, overlap: int):
    if n <= tile:
        return [0]
    step = tile - overlap
    starts = list(range(0, n - tile, step)) + [n - tile]
    return sorted(set(starts))


def window_cores(starts, tile, n):
    """Partition [0, n) into cores, one per window, split at the middle of each overlap."""
    ends = [min(s + tile, n) for s in starts]
    bounds = [0]
    for i in range(len(starts) - 1):
        bounds.append((starts[i + 1] + ends[i]) // 2)
    bounds.append(n)
    return [(bounds[i], bounds[i + 1]) for i in range(len(starts))]


def relabel_by_map(lab: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    return mapping[lab]


def object_centroids(lab: np.ndarray, n: int | None = None):
    n = int(lab.max()) if n is None else n
    yy, xx = np.nonzero(lab)
    ll = lab[yy, xx]
    cnt = np.bincount(ll, minlength=n + 1).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        cy = np.bincount(ll, yy, minlength=n + 1) / cnt
        cx = np.bincount(ll, xx, minlength=n + 1) / cnt
    return cnt, cy, cx


# ---------------------------------------------------------------------------- backends
DINO_HINT = ("the CellposeDINO models (cpdino, cpdino-vitb) need Meta's dinov3 package: "
             "pip install git+https://github.com/facebookresearch/dinov3")


def check_cellpose_model(name, models):
    """Refuse a model that the installed Cellpose does not know: Cellpose itself only logs a warning
    and segments with its default model instead. models: the cellpose.models module."""
    import importlib.util
    import os

    name = str(name)
    if os.path.exists(name):
        return
    known = [*models.MODEL_NAMES, *models.get_user_models()]
    if name not in known:
        raise ValueError(f"segmentation.model {name!r} is neither a file nor a model of the installed Cellpose "
                         f"({', '.join(known)}). cpsam_v2, cpdino and cpdino-vitb need Cellpose 4.2 or newer: "
                         "pip install --upgrade cellpose")
    if name.startswith("cpdino") and importlib.util.find_spec("dinov3") is None:
        raise RuntimeError(DINO_HINT)  # before the weights are downloaded


class CellposeBackend:
    def __init__(self, seg_cfg: dict, pixel_size_um: float):
        from cellpose import models

        if seg_cfg.get("model"):
            check_cellpose_model(seg_cfg["model"], models)
        gpu = seg_cfg.get("gpu", "auto")
        if gpu == "auto":
            try:
                import torch

                gpu = bool(torch.cuda.is_available() or (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()))
            except Exception:
                gpu = False
        kw = {"gpu": bool(gpu)}
        if seg_cfg.get("model"):
            kw["pretrained_model"] = str(seg_cfg["model"])
        t = time.time()
        try:
            self.model = models.CellposeModel(**kw)
        except NameError as e:  # own model trained from cpdino, without dinov3: Cellpose fails on the missing import
            if "dinov3" in str(e):
                raise RuntimeError(DINO_HINT) from e
            raise
        self.model_name = Path(str(self.model.pretrained_model)).name  # also when the config leaves it to Cellpose
        log.info("Cellpose model %s loaded (gpu=%s) in %.0f s", self.model_name, gpu, time.time() - t)
        d = seg_cfg.get("diameter_um")
        self.diameter = d / pixel_size_um if d else None
        self.flow_threshold = seg_cfg.get("flow_threshold", 0.4)
        self.cellprob_threshold = seg_cfg.get("cellprob_threshold", 0.0)
        self.batch_size = seg_cfg.get("batch_size", 8)

    def __call__(self, x: np.ndarray, min_size: int) -> np.ndarray:
        """x: H x W x 3 float32, already normalised to ~[0, 1]."""
        out = self.model.eval(
            x, channel_axis=2, normalize=False, diameter=self.diameter,
            flow_threshold=self.flow_threshold, cellprob_threshold=self.cellprob_threshold,
            min_size=int(min_size), batch_size=self.batch_size,
        )
        return np.asarray(out[0]).astype(np.int32)


class WatershedBackend:
    """Classical nuclear segmentation (Otsu + distance-transform watershed). For quick
    tests or machines without a usable Cellpose installation; nuclei only."""

    def __init__(self, seg_cfg: dict, pixel_size_um: float):
        d_um = seg_cfg.get("diameter_um") or 7.0
        self.r_px = max(2, int(round(d_um / pixel_size_um / 2)))
        self.threshold = None

    def set_threshold(self, x_norm_sample: np.ndarray):
        from skimage.filters import threshold_otsu

        self.threshold = float(threshold_otsu(x_norm_sample))

    def __call__(self, x: np.ndarray, min_size: int) -> np.ndarray:
        from skimage.feature import peak_local_max
        from skimage.segmentation import watershed

        img = ndi.gaussian_filter(x[..., 0].astype(np.float32), 1.0)
        thr = self.threshold if self.threshold is not None else img.mean() + img.std()
        fg = img > thr
        fg = ndi.binary_opening(fg, iterations=1)
        if not fg.any():
            return np.zeros(fg.shape, np.int32)
        dist = ndi.distance_transform_edt(fg)
        dist = ndi.gaussian_filter(dist, 1.0)
        pk = peak_local_max(dist, min_distance=max(2, int(self.r_px * 0.7)), labels=fg.astype(np.int32), exclude_border=False)
        markers = np.zeros(fg.shape, np.int32)
        markers[tuple(pk.T)] = np.arange(1, len(pk) + 1)
        lab = watershed(-dist, markers, mask=fg)
        cnt = np.bincount(lab.ravel())
        small = np.flatnonzero(cnt < min_size)
        if small.size:
            lab[np.isin(lab, small)] = 0
        return lab.astype(np.int32)


def make_backend(seg_cfg, pixel_size_um):
    b = seg_cfg.get("backend", "cellpose")
    if b == "cellpose":
        try:
            return CellposeBackend(seg_cfg, pixel_size_um)
        except ImportError as e:
            raise ImportError("Cellpose is not installed: pip install 'vollmilch[segment]' (or backend: watershed)") from e
    if b == "watershed":
        return WatershedBackend(seg_cfg, pixel_size_um)
    raise ValueError(f"unknown segmentation.backend {b!r}")


# ---------------------------------------------------------------------------- tiling
def segment_tiled(get_input, shape, mask, predict, tile=2048, overlap=160, min_size=15, label=""):
    """get_input(y0, y1, x0, x1) -> h x w x 3 float32. Returns uint32 labels of `shape`."""
    H, W = shape
    ys, xs = window_starts(H, tile, overlap), window_starts(W, tile, overlap)
    ycores, xcores = window_cores(ys, tile, H), window_cores(xs, tile, W)
    out = np.zeros((H, W), np.uint32)
    next_id = 1
    n_win = len(ys) * len(xs)
    t0 = time.time()
    k = 0
    for iy, y0 in enumerate(ys):
        for ix, x0 in enumerate(xs):
            k += 1
            y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
            if mask is not None and not mask[y0:y1, x0:x1].any():
                continue
            x = get_input(y0, y1, x0, x1)
            if mask is not None:
                x = x * mask[y0:y1, x0:x1, None]
            if float(x.max()) <= 0:
                continue
            lab = predict(x, min_size)
            n = int(lab.max())
            if n == 0:
                continue
            cnt, cy, cx = object_centroids(lab, n)
            cy, cx = cy + y0, cx + x0
            (cy0, cy1), (cx0, cx1) = ycores[iy], xcores[ix]
            keep = (cnt >= min_size) & (cy >= cy0) & (cy < cy1) & (cx >= cx0) & (cx < cx1)
            keep[0] = False
            ids = np.flatnonzero(keep)
            mapping = np.zeros(n + 1, np.uint32)
            mapping[ids] = np.arange(next_id, next_id + len(ids), dtype=np.uint32)
            next_id += len(ids)
            new = mapping[lab]
            g = out[y0:y1, x0:x1]
            w = (new > 0) & (g == 0)
            g[w] = new[w]
            if n_win > 1:
                log.info("  %s window %d/%d: %d objects (%.0f s)", label, k, n_win, len(ids), time.time() - t0)
    return out


def expand_labels_tiled(lab: np.ndarray, distance: float, tile: int = 4096) -> np.ndarray:
    """skimage expand_labels in windows (expansion is local), to bound memory on large regions."""
    from skimage.segmentation import expand_labels

    if distance <= 0:
        return lab.copy()
    H, W = lab.shape
    if H * W <= tile * tile:
        return expand_labels(lab, distance).astype(lab.dtype)
    m = int(np.ceil(distance)) + 2
    out = np.zeros_like(lab)
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
            a0, b0, a1, b1 = max(0, y0 - m), max(0, x0 - m), min(H, y1 + m), min(W, x1 + m)
            e = expand_labels(lab[a0:a1, b0:b1], distance)
            out[y0:y1, x0:x1] = e[y0 - a0:y1 - a0, x0 - b0:x1 - b0]
    return out


def sequential(lab: np.ndarray) -> np.ndarray:
    from skimage.segmentation import relabel_sequential

    return relabel_sequential(lab)[0].astype(np.uint32)


def match_nuclei_cells(nl, cl, mask, expand_px, keep_unmatched=True, require_nucleus=False):
    """Pair whole-cell and nuclear masks. Returns (nuclei, cells) with shared ids;
    nuclei are clipped to their cell."""
    nmax, cmax = int(nl.max()), int(cl.max())
    n_area = np.bincount(nl.ravel(), minlength=nmax + 1)
    both = (nl > 0) & (cl > 0)
    key = nl[both].astype(np.int64) * (cmax + 1) + cl[both]
    uk, cnt = np.unique(key, return_counts=True)
    pn, pc = uk // (cmax + 1), uk % (cmax + 1)
    cell_nuc = np.zeros(cmax + 1, np.int64)
    if len(uk):
        o = np.lexsort((-cnt, pn))
        f = np.r_[True, pn[o][1:] != pn[o][:-1]]
        bn, bc, bcnt = pn[o][f], pc[o][f], cnt[o][f]
        ok = bcnt >= 0.5 * n_area[bn]
        bn, bc, bcnt = bn[ok], bc[ok], bcnt[ok]
        o2 = np.lexsort((-bcnt, bc))
        f2 = np.r_[True, bc[o2][1:] != bc[o2][:-1]] if len(bc) else np.zeros(0, bool)
        cell_nuc[bc[o2][f2]] = bn[o2][f2]
    c_area = np.bincount(cl.ravel(), minlength=cmax + 1)
    keep_c = c_area > 0
    keep_c[0] = False
    if require_nucleus:
        keep_c &= cell_nuc > 0
    cmap = np.zeros(cmax + 1, np.uint32)
    cmap[keep_c] = np.arange(1, keep_c.sum() + 1, dtype=np.uint32)
    cells = cmap[cl]
    own = (nl > 0) & (cl > 0) & (cell_nuc[cl] == nl)
    nuclei = np.where(own, cells, 0).astype(np.uint32)
    n_next = int(keep_c.sum()) + 1
    n_unmatched = 0
    if keep_unmatched:
        matched = np.zeros(nmax + 1, bool)
        matched[cell_nuc[cell_nuc > 0]] = True
        bg_overlap = np.bincount(nl[(nl > 0) & (cl == 0)], minlength=nmax + 1)
        cand = (~matched) & (bg_overlap >= 0.5 * n_area) & (n_area > 0)
        cand[0] = False
        ids = np.flatnonzero(cand)
        if len(ids):
            umap_ = np.zeros(nmax + 1, np.uint32)
            umap_[ids] = np.arange(n_next, n_next + len(ids), dtype=np.uint32)
            un = np.where(cl == 0, umap_[nl], 0).astype(np.uint32)
            nuclei = np.where(un > 0, un, nuclei)
            exp = expand_labels_tiled(un, expand_px)
            free = (cells == 0) & (exp > 0)
            if mask is not None:
                free &= mask
            cells = np.where(free, exp, cells).astype(np.uint32)
            n_unmatched = len(ids)
    log.info("  matched %d cells with nuclei, %d cells without nucleus, %d unmatched nuclei kept as expanded cells",
             int((cell_nuc[keep_c] > 0).sum()), int((cell_nuc[keep_c] == 0).sum()), n_unmatched)
    return nuclei, cells


def finalize(nuclei, cells, mask, min_nuc_px, min_cell_px):
    """Drop objects with centroid outside the region or too small; make ids 1..N shared."""
    from .features import label_moments

    n = int(max(nuclei.max(), cells.max()))
    c_cnt, cy, cx, *_ = label_moments(cells, n)
    n_cnt = label_moments(nuclei, n)[0]
    keep = c_cnt >= min_cell_px
    keep &= (n_cnt == 0) | (n_cnt >= min_nuc_px)
    if mask is not None:
        iy = np.clip(np.nan_to_num(np.round(cy), nan=0).astype(int), 0, mask.shape[0] - 1)
        ix = np.clip(np.nan_to_num(np.round(cx), nan=0).astype(int), 0, mask.shape[1] - 1)
        keep &= mask[iy, ix]
    keep[0] = False
    m = np.zeros(n + 1, np.uint32)
    m[keep] = np.arange(1, keep.sum() + 1, dtype=np.uint32)
    return m[nuclei], m[cells]


# ---------------------------------------------------------------------------- grid
def grid_squares(bbox, image_shape, g):
    """Squares of side g aligned to image pixel (0, 0) that touch the bbox.
    Returns (raw labels of the bbox: row-major square number + 1, first square row and column,
    number of square rows and columns, full area of each square inside the image)."""
    y0, y1, x0, x1 = bbox
    H, W = image_shape
    r0, c0 = y0 // g, x0 // g
    nr, nc = (y1 - 1) // g - r0 + 1, (x1 - 1) // g - c0 + 1
    rows = (np.arange(y0, y1) // g - r0).astype(np.int64)
    cols = (np.arange(x0, x1) // g - c0).astype(np.int64)
    raw = (rows[:, None] * nc + cols[None, :] + 1).astype(np.uint32)
    hs = np.minimum((np.arange(nr) + r0 + 1) * g, H) - (np.arange(nr) + r0) * g
    ws = np.minimum((np.arange(nc) + c0 + 1) * g, W) - (np.arange(nc) + c0) * g
    area = (hs[:, None] * ws[None, :]).ravel().astype(np.float64)
    return raw, r0, c0, nr, nc, area


def _block_reduce(a: np.ndarray, f: int, fn=np.mean) -> np.ndarray:
    """f x f block reduction (edge blocks padded with edge values)."""
    if f == 1:
        return a.astype(np.float32)
    H, W = a.shape
    ph, pw = (-H) % f, (-W) % f
    if ph or pw:
        a = np.pad(a, ((0, ph), (0, pw)), mode="edge")
    return fn(a.reshape(a.shape[0] // f, f, a.shape[1] // f, f), axis=(1, 3)).astype(np.float32)


def tissue_channels(source, cfg) -> list[str]:
    """segmentation.grid_tissue_channels; by default the nuclear channel, and for background-
    subtracted images every feature channel too (any stained pixel is tissue)."""
    seg = cfg["segmentation"]
    tc = seg.get("grid_tissue_channels")
    if tc:
        return list(tc) if not isinstance(tc, str) else [tc]
    out = [seg["nuclear_channel"]]
    if cfg["transform"].get("background_subtracted"):
        from .features import feature_channels

        out += feature_channels(source, cfg)
    return list(dict.fromkeys(out))


def tissue_mask(source, region, cfg, mask, f):
    """Returns (tissue at 1/f resolution: bool, ceil(h/f) x ceil(w/f); share of the region that
    is tissue).

    A pixel is stained if it is > 0 (background-subtracted images) or above the Otsu threshold of
    its channel in the region. The share of stained pixels in any tissue channel, smoothed by
    grid_tissue_smooth_um, must reach grid_tissue_threshold. Unlike a threshold on the mean
    intensity this does not split tissue that fills the whole region into bright and dim parts.
    Islands under 68 µm² (CORAL's default) are removed."""
    from skimage.filters import threshold_otsu

    seg = cfg["segmentation"]
    px = source.pixel_size_um
    bs = bool(cfg["transform"].get("background_subtracted"))
    mask_s = _block_reduce(mask.astype(np.float32), f) >= 0.5
    comb = None
    for ch in tissue_channels(source, cfg):
        a = source.read(region.image, ch, region.bbox)
        if bs:
            thr = 0
        else:
            st = max(1, int(np.sqrt(a.size / 4e6)))  # a regular sample of about 4 M pixels
            sub, m = a[::st, ::st], mask[::st, ::st]
            vals = sub[m] if m.any() else sub.ravel()
            thr = threshold_otsu(vals) if vals.size and vals.min() < vals.max() else np.inf
        v = _block_reduce(a > thr, f)
        del a
        comb = v if comb is None else np.maximum(comb, v)
    sig = float(seg.get("grid_tissue_smooth_um", 5.0)) / px / f
    if sig > 0:
        comb = ndi.gaussian_filter(comb, sig)
    tis = (comb >= float(seg.get("grid_tissue_threshold", 0.1))) & mask_s
    min_area = max(1, int(round(68.0 / (px * f) ** 2)))
    if tis.any() and min_area > 1:  # (skimage's remove_small_objects changed its arguments in 0.26)
        cc, _ = ndi.label(tis)
        tis = (np.bincount(cc.ravel()) >= min_area)[cc] & tis
    share = float(tis.sum() / max(1, mask_s.sum()))
    return tis, share


def grid_region(source, region, cfg):
    """Squares of segmentation.grid_px instead of cells. Returns (labels of the region bbox,
    uint32, 1..N row-major, 0 outside the region or for dropped squares; DataFrame of the kept
    squares (grid_row, grid_col, region_fraction, tissue_fraction), row i = label i + 1; tissue
    mask at 1/f; f)."""
    import pandas as pd

    seg = cfg["segmentation"]
    g = int(seg["grid_px"])
    info = source.image(region.image)
    mask = region.mask()
    raw, r0, c0, nr, nc, area = grid_squares(region.bbox, (info.height, info.width), g)
    n_raw = nr * nc
    raw[~mask] = 0
    region_frac = np.bincount(raw.ravel(), minlength=n_raw + 1)[1:] / area
    min_t = float(seg.get("grid_min_tissue_fraction", 0.25))
    f = max(1, min(g // 4, int(round(float(seg.get("grid_tissue_smooth_um", 5.0)) / source.pixel_size_um / 2))))
    tis, share = tissue_mask(source, region, cfg, mask, f)
    # tissue share per square from the 1/f mask: every block counts f*f pixels of the square it starts in
    bh, bw = tis.shape
    by = (np.arange(bh) * f + region.bbox[0]) // g - r0
    bx = (np.arange(bw) * f + region.bbox[2]) // g - c0
    sq = by[:, None] * nc + bx[None, :]
    tissue_frac = np.bincount(sq[tis].ravel(), minlength=n_raw)[:n_raw] * float(f * f) / area
    tissue_frac = np.clip(tissue_frac, 0, 1)
    keep = (region_frac >= float(seg.get("grid_min_region_fraction", 0.5))) & (region_frac > 0)
    keep &= tissue_frac >= min_t
    ids = np.flatnonzero(keep)
    mapping = np.zeros(n_raw + 1, np.uint32)
    mapping[ids + 1] = np.arange(1, len(ids) + 1, dtype=np.uint32)
    lab = mapping[raw]
    table = pd.DataFrame({"grid_row": (ids // nc + r0).astype(np.int64), "grid_col": (ids % nc + c0).astype(np.int64),
                          "region_fraction": region_frac[ids], "tissue_fraction": tissue_frac[ids]})
    n_in = int((region_frac > 0).sum())
    log.info("  %s: %d of %d squares of %d px (%.1f µm) kept; %.0f%% of the region is tissue",
             region.sample, len(ids), n_in, g, g * source.pixel_size_um, 100 * share)
    return lab, table, tis, f


def grid_qc(source, region, cfg, lab, tis, f, out_path, max_side=1600):
    """PNG of the region: nuclear channel (grey), tissue mask (green tint), kept squares outlined
    (yellow), dropped parts of the region dimmed."""
    from PIL import Image

    seg = cfg["segmentation"]
    g = int(seg["grid_px"])
    h, w = lab.shape
    s = max(1, int(np.ceil(max(h, w) / max_side)))
    d = _block_reduce(source.read(region.image, seg["nuclear_channel"], region.bbox), s)
    lo, hi = percentile_range(d, None, (1, 99.7))
    grey = np.sqrt(np.clip((d - lo) / (hi - lo), 0, 1)) * 220
    rgb = np.stack([grey] * 3, -1)
    t = np.repeat(np.repeat(tis, f, 0), f, 1)[:h, :w][::s, ::s][: grey.shape[0], : grey.shape[1]]
    rgb[t, 1] = np.clip(rgb[t, 1] * 0.6 + 90, 0, 255)
    sub = lab[::s, ::s][: grey.shape[0], : grey.shape[1]]
    rgb[sub == 0] *= 0.35
    y0, _, x0, _ = region.bbox
    yy = (np.arange(sub.shape[0]) * s + y0) % g < s
    xx = (np.arange(sub.shape[1]) * s + x0) % g < s
    edge = (yy[:, None] | xx[None, :]) & (sub > 0)
    rgb[edge] = (255, 210, 0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb.astype(np.uint8)).save(out_path)


def segment_region(source, region, cfg, backend=None):
    """Returns (nuclei, cells) uint32 label images of the region bounding box (shared ids)."""
    seg = cfg["segmentation"]
    px = source.pixel_size_um
    mask = region.mask()
    bbox = region.bbox
    pcts = tuple(seg.get("normalize_percentiles", (1, 99.8)))
    backend = backend or make_backend(seg, px)

    def load_norm(ch):
        a = source.read(region.image, ch, bbox)
        lo, hi = percentile_range(a, mask, pcts)
        return a, lo, hi

    dapi, dlo, dhi = load_norm(seg["nuclear_channel"])
    min_nuc = max(1, int(round(seg.get("min_nucleus_area_um2", 8) / px**2)))
    min_cell = max(1, int(round(seg.get("min_cell_area_um2", 15) / px**2)))

    def nuc_input(y0, y1, x0, x1):
        x = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
        x[..., 0] = (dapi[y0:y1, x0:x1].astype(np.float32) - dlo) / (dhi - dlo)
        return np.clip(x, 0, None, out=x)

    if isinstance(backend, WatershedBackend):
        samp = dapi[mask] if mask.any() else dapi.ravel()
        samp = samp[np.random.default_rng(0).choice(samp.size, min(samp.size, 1_000_000), replace=False)]
        backend.set_threshold((samp.astype(np.float32) - dlo) / (dhi - dlo))

    t = time.time()
    nl = segment_tiled(nuc_input, mask.shape, mask, backend, seg["tile_px"], seg["overlap_px"], min_nuc, "nuclei")
    log.info("  %s: %d nuclei (%.0f s)", region.sample, int(nl.max()), time.time() - t)
    mode = seg["mode"]
    if mode == "nuclei":
        cl = nl.copy()
        min_cell = min_nuc
    elif mode == "expand":
        cl = expand_labels_tiled(nl, seg["expand_um"] / px)
        cl[~mask] = 0
    else:
        cyto = []
        for ch in seg["cyto_channels"]:
            cyto.append(load_norm(ch))
        comb = seg.get("cyto_combine", "max")

        def cell_input(y0, y1, x0, x1):
            x = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
            parts = [(a[y0:y1, x0:x1].astype(np.float32) - lo) / (hi - lo) for a, lo, hi in cyto]
            x[..., 0] = np.max(parts, axis=0) if comb == "max" else np.mean(parts, axis=0)
            x[..., 1] = (dapi[y0:y1, x0:x1].astype(np.float32) - dlo) / (dhi - dlo)
            return np.clip(x, 0, None, out=x)

        t = time.time()
        cl_raw = segment_tiled(cell_input, mask.shape, mask, backend, seg["tile_px"], seg["overlap_px"], min_cell, "cells")
        log.info("  %s: %d cells (%.0f s)", region.sample, int(cl_raw.max()), time.time() - t)
        nl, cl = match_nuclei_cells(nl, cl_raw, mask, seg["expand_um"] / px,
                                    seg.get("keep_unmatched_nuclei", True), seg.get("require_nucleus", False))
    nl, cl = finalize(nl, cl, mask, min_nuc, min_cell)
    return nl, cl
