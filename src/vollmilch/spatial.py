"""Export to scverse SpatialData (`vollmilch to_spatialdata`), and reading it back with the images.

    <YYMMDD>_spatialdata.zarr  (today's date)
      tables/cells            AnnData: X raw intensities, layers["asinh"] (main measure), layers
                              ["<measure>"] and ["<measure>_asinh"] per further measure (measures.also,
                              e.g. nucleus_mean), obs = sample, position,
                              morphology, leiden_<res>_<embedding>, populations; obsm spatial + UMAPs;
                              annotates the <sample>_cells labels (region, object_id)
      labels/<sample>_cells   cell and nucleus masks of each sample (its region's bounding box)
      labels/<sample>_nuclei
      shapes/<image>_regions  region outlines
      images/...              only with --images crops (<sample>_image) or full (<image>)

Every element is placed in a coordinate system named after its source image, in µm, so the
masks, outlines, cells and images of one slide line up, and separate slides are not overlaid.

Images (--images):
  link   (default) no pixels are copied. The store records the source (type, path relative to the
         store and absolute) and vollmilch.read_spatialdata() attaches every image lazily from the
         original files. spatialdata.read_zarr() alone opens the store without images.
  crops  each sample's bounding box is copied into the store (small for TMA cores and biopsies).
  full   whole images, as multiscale pyramids: self-contained, but a full copy of every slide.
  none   no pixels and no paths recorded.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .gating import load_embeddings
from .pipeline import completed_samples, load_cells, read_labels
from .rexport import dated
from .sources import open_source
from .tables import cell_matrix, cell_metadata, embedding_coords, extra_measures

log = logging.getLogger("vollmilch")

IMAGE_MODES = ("link", "crops", "full", "none")
CHUNK = 2048
SOURCE_PATH_KEYS = ("path",)


def _need():
    try:
        import spatialdata  # noqa: F401
    except ImportError as e:
        raise ImportError("the SpatialData export needs spatialdata (Python >= 3.12): "
                          "pip install 'vollmilch[spatial]'") from e


def element_name(s: str) -> str:
    """SpatialData element / coordinate system names allow letters, digits, _ . -"""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s)).strip("_") or "x"


def valid_names(names) -> list[str]:
    """Table column names SpatialData accepts: CD3+ -> CD3pos, other characters -> _, made unique."""
    out, seen = [], set()
    for n in names:
        v = element_name(str(n).replace("+", "pos"))
        base, k = v, 1
        while v in seen:
            k += 1
            v = f"{base}_{k}"
        seen.add(v)
        out.append(v)
    return out


class _SourceArray:
    """(C, H, W) view of one image of a vollmilch Source, optionally a crop (y0, y1, x0, x1);
    indexing reads only the requested window, so dask can wrap it lazily."""

    def __init__(self, source, image: str, bbox=None):
        self.source, self.image = source, image
        im = source.image(image)
        self.y0, y1, self.x0, x1 = bbox if bbox is not None else (0, im.height, 0, im.width)
        self.shape = (len(source.channel_names), y1 - self.y0, x1 - self.x0)
        self.dtype = np.asarray(source.read(image, 0, (self.y0, self.y0 + 1, self.x0, self.x0 + 1))).dtype
        self.ndim = 3

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        key = key + (slice(None),) * (3 - len(key))
        sl = [k if isinstance(k, slice) else slice(int(k), int(k) + 1) for k in key]
        (c0, c1, cs), (ya, yb, ys), (xa, xb, xs) = (s.indices(n) for s, n in zip(sl, self.shape))
        chans = range(c0, c1, cs)
        out = np.zeros((len(chans), max(0, yb - ya), max(0, xb - xa)), self.dtype)
        if out.size:
            for i, c in enumerate(chans):
                out[i] = self.source.read(self.image, c, (self.y0 + ya, self.y0 + yb, self.x0 + xa, self.x0 + xb))
        out = out[:, ::ys, ::xs]
        drop = tuple(i for i, k in enumerate(key) if not isinstance(k, slice))
        return out.squeeze(drop) if drop else out


def _lazy(source, image, bbox=None, lock=None):
    import dask.array as da

    a = _SourceArray(source, image, bbox)
    return da.from_array(a, chunks=(1, CHUNK, CHUNK), lock=lock or threading.Lock(),
                         meta=np.empty((0, 0, 0), a.dtype), name=False)


def _scale_factors(h, w, stop=1024):
    out, m = [], max(h, w)
    while m > stop * 1.5 and len(out) < 8:
        out.append(2)
        m //= 2
    return out


def _transforms(px, bbox=None):
    from spatialdata.transformations import Scale, Sequence, Translation

    sc = Scale([px, px], axes=("y", "x"))
    if bbox is None or (bbox[0] == 0 and bbox[2] == 0):
        return sc
    return Sequence([Translation([bbox[0], bbox[2]], axes=("y", "x")), sc])


def _source_record(cfg, store: Path) -> dict:
    src = json.loads(json.dumps(dict(cfg["source"]), default=str))
    rec = {"source": src, "output": str(cfg.out)}
    for k in SOURCE_PATH_KEYS:
        if src.get(k):
            p = os.path.abspath(src[k])
            src[k] = p
            try:
                src[f"{k}_relative"] = os.path.relpath(p, store)
            except ValueError:  # other drive (Windows)
                pass
    return rec


def to_spatialdata(cfg, out_path=None, gates_path=None, images="link", compartment=None, stat=None,
                   samples=None, overwrite=False, main_only=False) -> Path:
    _need()
    import anndata as ad
    import geopandas as gpd
    import spatialdata as sd
    from shapely.geometry import box, shape
    from spatialdata.models import Image2DModel, Labels2DModel, ShapesModel, TableModel

    if images not in IMAGE_MODES:
        raise ValueError(f"images must be one of {IMAGE_MODES} (is {images!r})")
    store = Path(out_path).resolve() if out_path else (cfg.out / dated("spatialdata.zarr")).resolve()
    if store.exists():
        if not overwrite:
            raise FileExistsError(f"{store} exists; use --overwrite to replace it")
        shutil.rmtree(store)

    names = samples or completed_samples(cfg)
    df = load_cells(cfg, names)
    markers, comp, stat, X, cf = cell_matrix(cfg, df, compartment, stat)
    embs = load_embeddings(cfg)
    metas = {s: json.loads((cfg.sample_dir(s) / "meta.json").read_text()) for s in sorted(set(df["sample"]))}

    # --- one coordinate system per source image, in µm
    cs = {}  # image -> (coordinate system, pixel size, series)
    for s, m in metas.items():
        cs.setdefault(m["image"], (element_name(m["image"]), float(m["pixel_size_um"]), int(m.get("image_series", 0))))

    labels, shapes, imgs = {}, {}, {}
    source = open_source(cfg) if images in ("crops", "full") else None
    lock = threading.Lock()
    regions_by_image: dict[str, list] = {}
    for s, m in metas.items():
        name, px, _ = cs[m["image"]]
        bbox = tuple(m["bbox"])  # y0, y1, x0, x1
        tr = {name: _transforms(px, bbox)}
        d = cfg.sample_dir(s)
        for what, f in (("cells", "cell_labels.tif"), ("nuclei", "nuclei_labels.tif")):
            if (d / f).exists():
                lab = read_labels(d / f)
                sf = _scale_factors(*lab.shape)
                labels[f"{element_name(s)}_{what}"] = Labels2DModel.parse(
                    lab, dims=("y", "x"), transformations=tr, scale_factors=sf or None,
                    chunks=(CHUNK, CHUNK))
        if images == "crops":
            imgs[f"{element_name(s)}_image"] = Image2DModel.parse(
                _lazy(source, m["image"], bbox, lock), dims=("c", "y", "x"), c_coords=list(source.channel_names),
                transformations=tr, scale_factors=_scale_factors(bbox[1] - bbox[0], bbox[3] - bbox[2]) or None,
                chunks=(1, CHUNK, CHUNK))
        geom = shape(m["geometry"]) if m.get("geometry") else box(bbox[2], bbox[0], bbox[3], bbox[1])
        regions_by_image.setdefault(m["image"], []).append({"sample": s, "region": m.get("name", s), "geometry": geom})
    for image, rows in regions_by_image.items():
        name, px, _ = cs[image]
        g = gpd.GeoDataFrame(rows, geometry="geometry")
        g.index = [r["sample"] for r in rows]
        shapes[f"{element_name(image)}_regions"] = ShapesModel.parse(g, transformations={name: _transforms(px)})
    if images == "full":
        for image, (name, px, _) in cs.items():
            im = source.image(image)
            imgs[element_name(image)] = Image2DModel.parse(
                _lazy(source, image, None, lock), dims=("c", "y", "x"), c_coords=list(source.channel_names),
                transformations={name: _transforms(px)}, scale_factors=_scale_factors(im.height, im.width) or None,
                chunks=(1, CHUNK, CHUNK))

    # --- the cell table, annotating the <sample>_cells labels
    meta = cell_metadata(cfg, df, markers, embs, gates_path)
    meta["region"] = pd.Categorical([f"{element_name(s)}_cells" for s in df["sample"]])
    meta["object_id"] = df["object_id"].astype(np.int64).to_numpy()
    for c in meta.columns:
        if c != "region" and (meta[c].dtype == object or pd.api.types.is_string_dtype(meta[c])):
            v = meta[c].astype(str)
            cats = sorted(set(v), key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else 0, x))  # 0, 1, 2, ..., 10, NA
            meta[c] = pd.Categorical(v, categories=cats)
    meta.columns = valid_names(meta.columns)
    var = pd.DataFrame({"marker": markers, "cofactor": cf}, index=pd.Index(valid_names(markers), dtype=str))
    t = ad.AnnData(X=X.astype(np.float32), obs=meta, var=var,
                   layers={"asinh": np.arcsinh(X / cf).astype(np.float32)})
    extra = [] if main_only else extra_measures(cfg, df, comp, stat)
    for e in extra:
        t.layers[e["name"]] = e["X"].astype(np.float32)
        if e["stat"] != "pos":
            t.layers[f"{e['name']}_asinh"] = np.arcsinh(e["X"] / cf).astype(np.float32)
    t.obsm["spatial"] = df[["x_um", "y_um"]].to_numpy(np.float64)
    for k, u in embedding_coords(df, embs).items():
        t.obsm[f"X_{k}"] = u
    t.uns["vollmilch"] = {"compartment": comp, "stat": stat, "spatial_units": "um",
                          "measures": [e["name"] for e in extra]}
    regions = sorted(meta["region"].cat.categories)
    missing = [r for r in regions if r not in labels]
    if missing:
        raise FileNotFoundError(f"cell masks missing for {missing}; re-run `vollmilch segment`")
    table = TableModel.parse(t, region=regions, region_key="region", instance_key="object_id")

    attrs = {"vollmilch": {
        "version": __version__, "config": str(cfg["_config_path"]), "images": images,
        "coordinate_systems": {element_name(i): {"image": i, "pixel_size_um": px, "series": ser}
                               for i, (_, px, ser) in cs.items()},
    }}
    if images != "none":
        attrs["vollmilch"].update(_source_record(cfg, store))
    sdata = sd.SpatialData(images=imgs, labels=labels, shapes=shapes, tables={"cells": table}, attrs=attrs)
    log.info("writing %s: %d cells x %d markers (%s %s), %d samples, images: %s", store, len(df), len(markers),
             comp, stat, len(metas), images)
    sdata.write(store)
    if source is not None:
        source.close()
    return store


def read_spatialdata(path, images: bool = True):
    """spatialdata.read_zarr(path), plus the source images of a `--images link` (or crops) export,
    attached lazily from the original files. They are found relative to the store first (so a
    project folder moved as a whole keeps working), else by their absolute path."""
    _need()
    import spatialdata as sd
    from spatialdata.models import Image2DModel

    path = Path(path).resolve()
    sdata = sd.read_zarr(path)
    rec = (sdata.attrs or {}).get("vollmilch") or {}
    if not images or rec.get("images") in (None, "none", "full") or not rec.get("source"):
        return sdata
    src = dict(rec["source"])
    for k in SOURCE_PATH_KEYS:
        cands = [str((path / src[f"{k}_relative"]).resolve())] if src.get(f"{k}_relative") else []
        cands += [src[k]] if src.get(k) else []
        found = next((c for c in cands if os.path.exists(c)), None)
        if found is None:
            log.warning("source images not found (%s); returning the store without images", " or ".join(cands))
            return sdata
        src[k] = found
        src.pop(f"{k}_relative", None)
        log.info("linking images from %s", found)
    try:
        source = open_source({"source": src, "output": rec.get("output", str(path.parent))})
    except Exception as e:  # noqa: BLE001 - a store without images is still useful
        log.warning("could not open the source images (%s); returning the store without images", e)
        return sdata
    lock = threading.Lock()
    for name, info in (rec.get("coordinate_systems") or {}).items():
        if name in sdata.images:
            continue
        image = info["image"]
        try:
            source.image(image)
        except KeyError:
            log.warning("image %s is no longer in %s; skipped", image, src.get("path"))
            continue
        sdata.images[name] = Image2DModel.parse(
            _lazy(source, image, None, lock), dims=("c", "y", "x"), c_coords=list(source.channel_names),
            transformations={name: _transforms(float(info["pixel_size_um"]))}, chunks=(1, CHUNK, CHUNK))
    return sdata
