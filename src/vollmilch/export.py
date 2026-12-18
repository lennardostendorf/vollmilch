"""Apply a gates JSON to all cells: QuPath GeoJSON (to_qupath) and class tables (to_csv)."""
from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .embed import marker_names
from .gating import apply_gates, load_embeddings, load_gates, population_path
from .pipeline import load_cells, read_labels, sample_meta

log = logging.getLogger("vollmilch")


def _rgb(hexcol: str):
    h = hexcol.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def _contours(lab: np.ndarray, offset_xy, boxes=False):
    """dict object id -> list of [x, y] (closed ring, image pixel coordinates). boxes (grid squares):
    an object that fills its bounding box gets the box's outer edges, so neighbouring squares share
    their edges instead of leaving a gap between the pixel-centre outlines."""
    out = {}
    ox, oy = offset_xy
    for oid, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        sub = (lab[sl] == oid).astype(np.uint8)
        cs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)[:, 0, :].astype(np.float64)
        x0, y0 = sl[1].start + ox, sl[0].start + oy
        if len(c) < 3 or (boxes and sub.all()):  # 1–2 px wide objects, whole squares: the bounding box
            h, w = sub.shape
            ring = [[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]]
        else:
            ring = _valid_ring((c + (x0 + 0.5, y0 + 0.5)).round(2).tolist(), sub.shape, (x0, y0))
        ring.append(ring[0])
        out[oid] = ring
    return out


def _valid_ring(ring, shape_hw, xy0):
    """The outline as a ring that does not cross itself. Pixel-centre contours of objects with parts
    1 px wide (a spur, a thin bridge) run out and back along the same pixels; QuPath refuses a whole
    GeoJSON with one such outline ("Reduction failed, possible invalid input"). Those parts are dropped
    (largest piece kept); an object with no area left gets its bounding box."""
    from shapely.geometry import Polygon
    from shapely.validation import make_valid

    poly = Polygon(ring)
    if poly.is_valid:
        return ring
    fixed = make_valid(poly).buffer(0)
    parts = [p for p in getattr(fixed, "geoms", [fixed]) if p.geom_type == "Polygon" and p.area > 0]
    if not parts:
        (h, w), (x0, y0) = shape_hw, xy0
        return [[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]]
    best = max(parts, key=lambda p: p.area)
    return [[round(x, 2), round(y, 2)] for x, y in best.exterior.coords[:-1]]


def export_spots(cfg, df, keep, out_dir, radius_px=2.0):
    """<image>_spots.geojson: every detected spot (samples/<sample>/spots.parquet) as a small round
    QuPath detection, classified '<channel> spot', with its measurements. With --only, only the
    spots inside exported cells."""
    ang = np.linspace(0, 2 * np.pi, 9)
    for image, gidx in df.groupby("image").indices.items():
        feats = []
        for s in df["sample"].iloc[gidx].unique():
            p = cfg.sample_dir(s) / "spots.parquet"
            if not p.exists():
                continue
            sp = pd.read_parquet(p)
            sidx = np.flatnonzero(df["sample"].to_numpy() == s)
            if not keep[sidx].all():
                sp = sp[sp["object_id"].isin(set(df["object_id"].to_numpy()[sidx][keep[sidx]]))]
            for j, r in enumerate(sp.itertuples(index=False)):
                ring = np.column_stack([r.x_px + radius_px * np.cos(ang), r.y_px + radius_px * np.sin(ang)])
                ring[-1] = ring[0]
                m = {"peak": float(r.peak), "raw peak": float(r.raw_peak), "integ": float(r.integ),
                     "area px": int(r.area), "depth um": float(r.depth_um), "object id": int(r.object_id)}
                feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [np.round(ring, 2).tolist()]},
                              "properties": {"objectType": "detection", "name": f"{s}:{r.channel}:{j}",
                                             "classification": {"name": f"{r.channel} spot", "color": [255, 150, 0]},
                                             "measurements": {k: round(v, 4) for k, v in m.items()}}})
        if feats:
            path = out_dir / f"{image}_spots.geojson"
            path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":")))
            log.info("%s: %d spots -> %s", image, len(feats), path)


def _gated(cfg, gates_path, samples, out_dir):
    """Cells of the samples with the gates applied, and the output folder (made)."""
    gates = load_gates(gates_path)
    df = load_cells(cfg, samples)
    _, _, member, pops, best = apply_gates(cfg, df, gates, load_embeddings(cfg))
    out_dir = Path(out_dir) if out_dir else cfg.out / "export" / Path(gates_path).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    return df, member, pops, best, out_dir


def to_csv(cfg, gates_path, samples=None, out_dir=None):
    """classes.csv (one row per cell: ids, position, population, path, gate flags) and
    population_counts.csv (per sample and population). Returns the output folder."""
    df, member, pops, best, out_dir = _gated(cfg, gates_path, samples, out_dir)
    names = np.array([""] + [p["name"] for p in pops], dtype=object)
    paths = np.array([""] + [population_path(pops, i) for i in range(len(pops))], dtype=object)
    cls = pd.DataFrame({"cell_id": df["cell_id"], "sample": df["sample"], "image": df["image"], "object_id": df["object_id"],
                        "x_px": df["x_px"].round(2), "y_px": df["y_px"].round(2),
                        "population": names[best + 1], "path": paths[best + 1]})
    for p in pops:
        cls[f"gate:{p['name']}"] = member[p["id"]].astype(np.uint8)
    cls.to_csv(out_dir / "classes.csv", index=False)

    rows = []
    for s, idx in cls.groupby("sample").indices.items():
        tot = len(idx)
        for p in pops:
            n = int(member[p["id"]][idx].sum())
            par = int(member[p["parent"]][idx].sum()) if p.get("parent") else tot
            rows.append({"sample": s, "population": p["name"], "path": population_path(pops, pops.index(p)),
                         "count": n, "parent_count": par, "pct_parent": round(100 * n / par, 3) if par else np.nan,
                         "sample_total": tot, "pct_total": round(100 * n / tot, 3) if tot else np.nan})
    pd.DataFrame(rows).to_csv(out_dir / "population_counts.csv", index=False)
    log.info("classes for %d cells written to %s", len(cls), out_dir)
    return out_dir


def to_qupath(cfg, gates_path, samples=None, only=None, measurements="markers", full_path=False,
              out_dir=None, spots=False):
    """<image>_cells.geojson: every cell as a QuPath object, classified by its deepest population, with
    measurements and Gate: <name> 0/1 columns; with spots=True also <image>_spots.geojson. Returns the
    output folder."""
    df, member, pops, best, out_dir = _gated(cfg, gates_path, samples, out_dir)
    qnames = np.array([""] + [population_path(pops, i, ": ") if full_path else p["name"] for i, p in enumerate(pops)], dtype=object)
    colors = [None] + [_rgb(p.get("color", "#888888")) for p in pops]

    keep = np.ones(len(df), bool)
    if only:
        sel = [p for p in pops if p["name"] == only]
        if not sel:
            raise KeyError(f"population {only!r} not in {gates_path}")
        keep = member[sel[0]["id"]]
    # measurements
    meas_cols = []
    if measurements in ("markers", "all"):
        stats = set(cfg["features"]["stats"])  # not `pos`, extracted for the positive-marker count, unless listed
        for m in marker_names(df):
            for c in df.columns:
                if c.startswith(f"{m}:") and c.count(":") == 2 and c.split(":")[2] in stats:
                    meas_cols.append((c, f"{m}: {c.split(':')[1]} {c.split(':')[2]}"))
        meas_cols += [(c, f"{c.split(':')[1]} spots: {c.split(':')[2]}") for c in df.columns
                      if c.startswith("spots:") and c.count(":") == 2]
    if measurements == "all":
        meas_cols += [(c, c.replace(":", ": ")) for c in df.columns if c.startswith(("nucleus:", "cell:")) and c.count(":") == 1]
    gate_flags = [(f"Gate: {p['name']}", member[p["id"]].astype(np.uint8)) for p in pops]

    mode = cfg["segmentation"]["mode"]
    for image, gidx in df.groupby("image").indices.items():
        path = out_dir / f"{image}_cells.geojson"
        n_written = 0
        with open(path, "w", encoding="utf-8") as fh:
            fh.write('{"type":"FeatureCollection","features":[\n')
            first = True
            for s in df["sample"].iloc[gidx].unique():
                meta = sample_meta(cfg, s)
                y0, _, x0, _ = meta["bbox"]
                sd = cfg.sample_dir(s)
                cell_lab = read_labels(sd / "cell_labels.tif")
                cell_c = _contours(cell_lab, (x0, y0), boxes=mode == "grid")
                del cell_lab
                nuc_c = {}
                if mode not in ("nuclei", "grid"):
                    nuc_lab = read_labels(sd / "nuclei_labels.tif")
                    nuc_c = _contours(nuc_lab, (x0, y0))
                    del nuc_lab
                sidx = np.flatnonzero((df["sample"].to_numpy() == s) & keep)
                oids = df["object_id"].to_numpy()[sidx]
                meas = {q: df[c].to_numpy()[sidx] for c, q in meas_cols}
                gmeas = {q: v[sidx] for q, v in gate_flags}
                bsel = best[sidx]
                for k, oid in enumerate(oids):
                    ring = cell_c.get(int(oid))
                    if ring is None:
                        continue
                    cid = f"{s}:{oid}"
                    props = {"objectType": {"nuclei": "detection", "grid": "tile"}.get(mode, "cell"), "name": cid}
                    b = bsel[k]
                    if b >= 0:
                        props["classification"] = {"name": qnames[b + 1], "color": colors[b + 1]}
                    m = {q: (None if not np.isfinite(v[k]) else round(float(v[k]), 4)) for q, v in meas.items()}
                    m.update({q: int(v[k]) for q, v in gmeas.items()})
                    props["measurements"] = {q: v for q, v in m.items() if v is not None}
                    feat = {"type": "Feature", "id": str(uuid.uuid5(uuid.NAMESPACE_URL, "cellgate:" + cid)),  # seed from the former name keeps object IDs stable
                            "geometry": {"type": "Polygon", "coordinates": [ring]}}
                    nr = nuc_c.get(int(oid))
                    if nr is not None:
                        feat["nucleusGeometry"] = {"type": "Polygon", "coordinates": [nr]}
                    feat["properties"] = props
                    fh.write(("" if first else ",\n") + json.dumps(feat, separators=(",", ":")))
                    first = False
                    n_written += 1
            fh.write("\n]}\n")
        log.info("%s: %d objects -> %s", image, n_written, path)
    if spots:
        export_spots(cfg, df, keep, out_dir)
    return out_dir
