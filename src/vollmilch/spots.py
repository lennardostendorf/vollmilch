"""Spot detection (e.g. RNA FISH such as XIST, or punctate stains) and per-cell spot features.

For every channel in `spots.channels` and every sample:

1. The channel is smoothed (Gaussian, `sigma_px`) and its local background removed with a white
   top-hat (grey opening of radius `background_um`, larger than a spot or a nuclear RNA cloud).
2. Spots are local maxima of the top-hat image above a threshold. `threshold: auto` is
   median + k x MAD of the top-hat inside the region, estimated on up to 32 random windows. In
   background-subtracted images (most pixels exactly 0, e.g. MELC) median and MAD are 0, so the
   estimate uses the positive values only.
3. Each spot is measured: peak (top-hat), raw_peak (channel value), integ (sum of the positive
   top-hat within `integ_radius_um`), area (pixels >= half the peak within `area_radius_um`) and
   depth (distance from the object's edge in µm; negative = outside, up to `depth_cap_um`).
4. A spot belongs to the object (`assign`: nucleus or cell) under its peak pixel. Masks are not
   dilated, so spots next to a nucleus stay outside it.

Per object it adds `spots:<channel>:<feature>` columns to cells.parquet: count, sum_integ, the
top spot's (highest integ) top_integ / top_peak / top_area / top_depth (0 without a spot) and
tophat_max (brightest top-hat pixel inside the object, independent of the threshold).
Every spot is written to samples/<sample>/spots.parquet; per sample and channel the summary
(threshold, spot density outside objects, the chance that a random object of that size catches
at least one such spot) goes to meta.json and <output>/spots/summary.csv.

The image is processed in windows of `tile_px` (no full-size float copies). Based on the
spot detection of the XIST nuclei scripts that vollmilch grew out of."""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

log = logging.getLogger("vollmilch")

SPOT_COLUMNS = ["x_px", "y_px", "peak", "raw_peak", "integ", "area", "depth_um", "object_id"]
CELL_FEATURES = ["count", "sum_integ", "top_integ", "top_peak", "top_area", "top_depth", "tophat_max"]


def _windows(mask: np.ndarray, core: int):
    """Core windows (y0, y1, x0, x1) of a regular grid that touch the mask."""
    rows = np.flatnonzero(mask.any(1))
    cols = np.flatnonzero(mask.any(0))
    if rows.size == 0:
        return []
    ty0, ty1, tx0, tx1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    out = []
    for y in range(ty0, ty1, core):
        for x in range(tx0, tx1, core):
            w = (y, min(y + core, ty1), x, min(x + core, tx1))
            if mask[w[0]:w[1], w[2]:w[3]].any():
                out.append(w)
    return out


def tophat(img: np.ndarray, sigma_px: float, bg_px: int) -> np.ndarray:
    """Gaussian-smoothed image minus its grey opening (removes haze and broad background)."""
    sm = ndi.gaussian_filter(img.astype(np.float32), sigma_px) if sigma_px > 0 else img.astype(np.float32)
    return sm - ndi.grey_opening(sm, size=(2 * bg_px + 1, 2 * bg_px + 1))


def _disk(r: float):
    """Offsets (dy, dx) within radius r, sorted by distance, and the distances."""
    ri = int(np.ceil(r))
    dy, dx = np.mgrid[-ri:ri + 1, -ri:ri + 1]
    keep = dy ** 2 + dx ** 2 <= r * r + 1e-9
    d = np.sqrt(dy[keep] ** 2 + dx[keep] ** 2)
    o = np.argsort(d, kind="stable")
    return dy[keep][o], dx[keep][o], d[o]


def _sample_at(img, y, x, dy, dx, fill=0):
    H, W = img.shape
    yy, xx = y[:, None] + dy[None, :], x[:, None] + dx[None, :]
    ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
    v = np.full(yy.shape, fill, dtype=img.dtype)
    v[ok] = img[yy[ok], xx[ok]]
    return v


def noise_threshold(vals: np.ndarray, k: float):
    """median + k * MAD (scaled to SD) of top-hat values; positive values only if most are exactly 0."""
    vals = np.asarray(vals, np.float64)
    zero = float(np.mean(vals == 0)) if vals.size else 1.0
    method = "median + k*MAD"
    if zero > 0.5:  # background-subtracted: the zeros say nothing about noise
        vals = vals[vals > 0]
        method = "median + k*MAD of positive values (background-subtracted)"
    if not vals.size:
        return np.inf, {"method": "no signal", "median": 0.0, "mad": 0.0, "zero_fraction": zero}
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    if mad <= 0:  # quantised data: fall back to a percentile spread
        mad = float(np.percentile(vals, 84) - med) or 1e-6
    return med + k * mad, {"method": method, "median": med, "mad": mad, "zero_fraction": round(zero, 4)}


def detect_spots(img: np.ndarray, labels: np.ndarray, tissue: np.ndarray, px: float, sc: dict, core=2048):
    """Spots of one channel in one region.

    img, labels, tissue: region crops (same shape). Returns (spots DataFrame in crop pixel
    coordinates, per-label top-hat maximum array, info dict)."""
    H, W = img.shape
    um = lambda v: max(1, int(round(float(v) / px)))  # noqa: E731
    sigma = float(sc.get("sigma_px", 1.0))
    bg = um(sc.get("background_um", 4.0))
    integ_r = float(sc.get("integ_radius_um", 1.5)) / px
    area_r = float(sc.get("area_radius_um", 2.5)) / px
    depth_r = float(sc.get("depth_cap_um", 4.0)) / px
    min_dist = int(sc.get("min_distance_px", 2))
    reach = int(np.ceil(max(integ_r, area_r, depth_r))) + 1
    margin = int(2 * bg + 4 * sigma) + 2 + reach
    wins = _windows(tissue, core)

    def window(cy0, cy1, cx0, cx1):
        wy0, wy1 = max(0, cy0 - margin), min(H, cy1 + margin)
        wx0, wx1 = max(0, cx0 - margin), min(W, cx1 + margin)
        return wy0, wy1, wx0, wx1, tophat(img[wy0:wy1, wx0:wx1], sigma, bg)

    thr = sc.get("threshold", "auto")
    if thr in (None, "auto"):
        rng = np.random.default_rng(0)
        vals = []
        for j in rng.permutation(len(wins))[:32]:
            cy0, cy1, cx0, cx1 = wins[j]
            wy0, _, wx0, _, th = window(cy0, cy1, cx0, cx1)
            t = th[cy0 - wy0:cy1 - wy0, cx0 - wx0:cx1 - wx0][tissue[cy0:cy1, cx0:cx1]]
            vals.append(t[:: max(1, t.size // 200_000)])
        thr, info = noise_threshold(np.concatenate(vals) if vals else np.zeros(0), float(sc.get("k", 5.0)))
    else:
        info = {"method": "fixed"}
        thr = float(thr)
    info["threshold"] = float(thr)

    from skimage.feature import peak_local_max

    o_int, o_area, o_dep = _disk(integ_r), _disk(area_r), _disk(depth_r)
    n_lab = int(labels.max())
    tmax = np.zeros(n_lab + 1, np.float32)
    parts = []
    t0 = time.perf_counter()
    for i, (cy0, cy1, cx0, cx1) in enumerate(wins, 1):
        wy0, wy1, wx0, wx1, th = window(cy0, cy1, cx0, cx1)
        lab = labels[wy0:wy1, wx0:wx1].astype(np.int64)  # label images are uint32; -1 marks off-image below
        lc = lab[cy0 - wy0:cy1 - wy0, cx0 - wx0:cx1 - wx0]
        ids = np.unique(lc)
        ids = ids[ids > 0]
        if ids.size:
            m = ndi.maximum(th[cy0 - wy0:cy1 - wy0, cx0 - wx0:cx1 - wx0], lc, index=ids)
            tmax[ids] = np.maximum(tmax[ids], np.asarray(m, np.float32))
        if not np.isfinite(thr):
            continue
        pk = peak_local_max(th, min_distance=min_dist, threshold_abs=thr, exclude_border=False)
        if not len(pk):
            continue
        gy, gx = pk[:, 0] + wy0, pk[:, 1] + wx0
        keep = (gy >= cy0) & (gy < cy1) & (gx >= cx0) & (gx < cx1) & tissue[gy, gx]
        y, x = pk[keep, 0], pk[keep, 1]
        peak = th[y, x]
        integ = _sample_at(th, y, x, o_int[0], o_int[1]).clip(min=0).sum(1)
        area = (_sample_at(th, y, x, o_area[0], o_area[1]) >= 0.5 * peak[:, None]).sum(1)
        obj = lab[y, x]
        neigh = _sample_at(lab, y, x, o_dep[0], o_dep[1], fill=-1)
        inside = obj > 0
        differs = np.where(inside[:, None], neigh != obj[:, None], neigh > 0)
        first = np.where(differs.any(1), differs.argmax(1), -1)
        dist = np.where(first >= 0, o_dep[2][np.maximum(first, 0)], depth_r)
        parts.append(pd.DataFrame({
            "y": y + wy0, "x": x + wx0, "peak": peak.astype(np.float32),
            "raw_peak": img[y + wy0, x + wx0].astype(np.float32), "integ": integ.astype(np.float32),
            "area": area.astype(np.int32), "depth_um": (np.where(inside, dist, -dist) * px).astype(np.float32),
            "object_id": obj.astype(np.int64)}))
        if len(wins) > 4 and (i % 20 == 0 or i == len(wins)):
            log.info("    spot window %d/%d (%.0f s)", i, len(wins), time.perf_counter() - t0)
    cols = ["y", "x", "peak", "raw_peak", "integ", "area", "depth_um", "object_id"]
    spots = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({c: [] for c in cols})
    return spots, tmax, info


def cell_features(spots: pd.DataFrame, tmax: np.ndarray, n: int, channel: str) -> pd.DataFrame:
    """Per object 1..n: spots:<channel>:<feature>."""
    out = pd.DataFrame(index=np.arange(1, n + 1))
    ins = spots[spots["object_id"] > 0]
    g = ins.groupby("object_id")
    out["count"] = g.size().reindex(out.index).fillna(0).astype(np.int32)
    out["sum_integ"] = g["integ"].sum().reindex(out.index).fillna(0.0)
    top = ins.sort_values("integ", ascending=False).drop_duplicates("object_id").set_index("object_id")
    for c, src in (("top_integ", "integ"), ("top_peak", "peak"), ("top_area", "area"), ("top_depth", "depth_um")):
        out[c] = top[src].reindex(out.index).fillna(0.0).astype(np.float32)
    out["tophat_max"] = tmax[1:n + 1] if len(tmax) > n else np.r_[tmax[1:], np.zeros(n + 1 - len(tmax))]
    out.columns = [f"spots:{channel}:{c}" for c in out.columns]
    return out.reset_index(drop=True)


def summary(spots: pd.DataFrame, labels: np.ndarray, tissue: np.ndarray, px: float, info: dict) -> dict:
    """Threshold, counts, spot density outside objects and the chance that a random object of
    that size catches at least one such spot (Poisson): a baseline for "has a spot" gates."""
    areas = np.bincount(labels.ravel())[1:] * px * px
    n_obj = int((areas > 0).sum())
    obj_px = int(np.count_nonzero((labels > 0) & tissue))
    outside_um2 = (int(tissue.sum()) - obj_px) * px * px
    n_out = int((spots["object_id"] == 0).sum())
    rho = n_out / outside_um2 if outside_um2 > 0 else np.nan
    with_spot = int(spots.loc[spots["object_id"] > 0, "object_id"].nunique())
    chance = float(np.mean(1 - np.exp(-rho * areas[areas > 0]))) if np.isfinite(rho) and (areas > 0).any() else np.nan
    return {**{k: (round(v, 6) if isinstance(v, float) else v) for k, v in info.items()},
            "n_spots": int(len(spots)), "n_in_objects": int(len(spots) - n_out), "n_objects": n_obj,
            "pct_objects_with_spot": round(100 * with_spot / n_obj, 3) if n_obj else None,
            "outside_density_per_1000um2": round(1000 * rho, 4) if np.isfinite(rho) else None,
            "pct_chance": round(100 * chance, 3) if np.isfinite(chance) else None}


def mark_thumbnails(thumbs: dict, spots_yx: np.ndarray, centers: np.ndarray, radius=2.5):
    """Set bit 4 of the thumbnail outline layer on a small ring around every spot."""
    if thumbs.get("outlines") is None or not len(spots_yx) or not len(centers):
        return
    b = int(thumbs.get("bin", 1))  # grid squares: thumbnails binned by b
    half = int(thumbs["half"])
    s = 2 * half
    H = half * b  # half side in image pixels
    ring = _disk(radius + 0.5)
    rim = ring[2] > radius - 0.5
    dy, dx = ring[0][rim], ring[1][rim]
    order = np.argsort(spots_yx[:, 0], kind="stable")
    sy = spots_yx[order]
    O = thumbs["outlines"]
    m = 3 * b
    for i, (cy, cx) in enumerate(centers):
        lo, hi = np.searchsorted(sy[:, 0], [cy - H - m, cy + H + m])
        c = sy[lo:hi]
        c = c[(c[:, 1] >= cx - H - m) & (c[:, 1] < cx + H + m)]
        if not len(c):
            continue
        yy = ((c[:, :1] - (cy - H)) // b + dy[None, :]).ravel()
        xx = ((c[:, 1:] - (cx - H)) // b + dx[None, :]).ravel()
        ok = (yy >= 0) & (yy < s) & (xx >= 0) & (xx < s)
        O[i, yy[ok], xx[ok]] |= 4


def qc_image(img, labels, spots, out_path, size=500):
    """PNG of the channel (grey) with object outlines and spot rings (orange: in an object,
    cyan: outside), around the part of the region with the most spots."""
    from PIL import Image
    from skimage.segmentation import find_boundaries

    H, W = img.shape
    if len(spots):
        f = 32
        hist = np.zeros(((H + f - 1) // f, (W + f - 1) // f))
        np.add.at(hist, (spots["y"].to_numpy(int) // f, spots["x"].to_numpy(int) // f), 1)
        k = max(1, size // f)
        iy, ix = np.unravel_index(np.argmax(ndi.uniform_filter(hist, k)), hist.shape)
        cy, cx = iy * f, ix * f
    else:
        cy, cx = H // 2, W // 2
    y0 = int(np.clip(cy - size // 2, 0, max(0, H - size)))
    x0 = int(np.clip(cx - size // 2, 0, max(0, W - size)))
    y1, x1 = min(H, y0 + size), min(W, x0 + size)
    a = img[y0:y1, x0:x1].astype(np.float32)
    pos = a[a > 0]
    lo, hi = (np.percentile(pos, [1, 99.8]) if pos.size > 100 else (0.0, float(a.max()) or 1.0))
    g = (np.sqrt(np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)) * 230).astype(np.uint8)
    rgb = np.stack([g, g, g], -1)
    b = find_boundaries(labels[y0:y1, x0:x1], mode="inner")
    rgb[b] = (rgb[b] * 0.4 + np.array([60, 60, 160]) * 0.6).astype(np.uint8)
    dy, dx, d = _disk(4)
    rim = d > 3
    sel = spots[(spots["y"] >= y0) & (spots["y"] < y1) & (spots["x"] >= x0) & (spots["x"] < x1)]
    for yv, xv, o in zip(sel["y"].to_numpy(int) - y0, sel["x"].to_numpy(int) - x0, sel["object_id"].to_numpy()):
        yy, xx = yv + dy[rim], xv + dx[rim]
        ok = (yy >= 0) & (yy < y1 - y0) & (xx >= 0) & (xx < x1 - x0)
        rgb[yy[ok], xx[ok]] = (255, 150, 0) if o > 0 else (0, 220, 255)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out_path)


def run_spots(source, region, nuc, cell, cfg, thumbs=None, thumb_centers=None):
    """All spot channels of one sample. Returns (per-object columns, spots table in image pixel
    coordinates, {channel: summary})."""
    sc = cfg["spots"]
    px = source.pixel_size_um
    y0, y1, x0, x1 = region.bbox
    labels = nuc if sc.get("assign", "nucleus") == "nucleus" else cell
    n = int(cell.max())
    tissue = region.mask()
    cols, tables, summ = [], [], {}
    for ch in sc.get("channels") or []:
        t0 = time.time()
        img = source.read(region.image, ch, (y0, y1, x0, x1))
        spots, tmax, info = detect_spots(img, labels, tissue, px, sc, core=int(cfg["segmentation"].get("tile_px", 2048)))
        cols.append(cell_features(spots, tmax, n, ch))
        summ[ch] = summary(spots, labels, tissue, px, info)
        if thumbs is not None and thumb_centers is not None and len(spots):
            mark_thumbnails(thumbs, spots[["y", "x"]].to_numpy(np.int64), thumb_centers)
        try:
            qc_image(img, labels, spots, cfg.out / "qc" / f"{region.sample}_spots_{ch}.png")
        except Exception as e:  # QC image is a convenience
            log.warning("  spot QC image failed: %s", e)
        t = spots.rename(columns={"y": "y_px", "x": "x_px"})
        t["x_px"] = t["x_px"] + x0 + 0.5
        t["y_px"] = t["y_px"] + y0 + 0.5
        t.insert(0, "channel", ch)
        tables.append(t)
        s = summ[ch]
        log.info("  spots %s: %d (%d in %ss, %s%% of %ss have one), threshold %.4g (%s), %.0f s", ch, s["n_spots"],
                 s["n_in_objects"], sc.get("assign", "nucleus"), s["pct_objects_with_spot"], sc.get("assign", "nucleus"),
                 s["threshold"], s["method"], time.time() - t0)
        del img
    feats = pd.concat(cols, axis=1) if cols else pd.DataFrame(index=np.arange(n))
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=["channel", *SPOT_COLUMNS])
    return feats, table, summ


def write_summary(cfg, samples):
    """<output>/spots/summary.csv: one row per sample and spot channel."""
    import json

    rows = []
    for s in samples:
        p = cfg.sample_dir(s) / "meta.json"
        if not p.exists():
            continue
        for ch, d in (json.loads(p.read_text()).get("spots") or {}).items():
            rows.append({"sample": s, "channel": ch, **d})
    if not rows:
        return None
    out = cfg.out / "spots" / "summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return out
