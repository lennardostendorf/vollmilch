"""Regions (samples): QuPath GeoJSON annotations (one or several files per image), a label/binary
mask image, or whole images."""
from __future__ import annotations

import glob
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("vollmilch")


def safe_name(s: str) -> str:
    s = re.sub(r"[^\w.\-+]+", "_", str(s).strip())
    return s.strip("_") or "sample"


@dataclass
class Region:
    sample: str
    image: str
    name: str
    bbox: tuple  # (y0, y1, x0, x1) in image pixels
    geometry: object = None  # shapely geometry in image pixels (GeoJSON regions)
    label_path: str | None = None
    label_value: int | None = None
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        y0, y1, x0, x1 = self.bbox
        return (y1 - y0, x1 - x0)

    def mask(self) -> np.ndarray:
        """Boolean mask of the region inside its bounding box."""
        y0, y1, x0, x1 = self.bbox
        h, w = y1 - y0, x1 - x0
        if self.geometry is not None:
            m = np.zeros((h, w), np.uint8)
            polys = list(self.geometry.geoms) if self.geometry.geom_type == "MultiPolygon" else [self.geometry]
            for p in polys:
                rings = [p.exterior, *p.interiors]
                pts = [np.round((np.asarray(r.coords)[:, :2] - 0.5 - (x0, y0)) * 16).astype(np.int32) for r in rings]
                cv2.fillPoly(m, pts, 1, lineType=cv2.LINE_8, shift=4)
            return m.astype(bool)
        if self.label_path is not None:
            lab = _read_label(self.label_path)
            return lab[y0:y1, x0:x1] == self.label_value
        return np.ones((h, w), bool)

    def to_json(self):
        d = {"sample": self.sample, "image": self.image, "name": self.name, "bbox": list(map(int, self.bbox))}
        if self.geometry is not None:
            from shapely.geometry import mapping

            d["geometry"] = mapping(self.geometry)
        return d


_label_cache: dict = {}


def _read_label(path: str) -> np.ndarray:
    if path not in _label_cache:
        _label_cache.clear()
        if path.lower().endswith((".tif", ".tiff")):
            import tifffile

            a = tifffile.imread(path)
        else:
            from PIL import Image

            with Image.open(path) as im:
                a = np.asarray(im)
        if a.ndim == 3:
            a = a.max(axis=2)
        _label_cache[path] = a
    return _label_cache[path]


# QuPath objects that are never regions: an "export all objects" file also holds the cells
# (e.g. of an earlier vollmilch import), which must not become thousands of samples.
SKIP_OBJECT_TYPES = ("detection", "cell", "tile")


def _feature_name(props: dict, key: str, use_class=True):
    props = props or {}
    v = props.get(key)
    if v:
        return str(v)
    if props.get("name"):
        return str(props["name"])
    if not use_class:
        return None
    cls = props.get("classification")
    if isinstance(cls, dict) and cls.get("name"):
        return str(cls["name"])
    if isinstance(cls, str) and cls:
        return cls
    return None


def _polygonal(geom):
    """Valid Polygon/MultiPolygon (possibly empty) from a GeoJSON polygon geometry."""
    from shapely.geometry import MultiPolygon, Polygon
    from shapely.validation import make_valid

    if geom.is_valid:
        return geom
    geom = make_valid(geom)
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    parts = []
    for p in getattr(geom, "geoms", []):
        if isinstance(p, Polygon):
            parts.append(p)
        elif isinstance(p, MultiPolygon):
            parts.extend(p.geoms)
    return MultiPolygon(parts)


def read_geojson_regions(path: str, name_property="name", unnamed: str | None = None):
    """[(name, Polygon/MultiPolygon in image pixels)] from a QuPath GeoJSON export.

    Detections, cells and tiles are skipped, as are TMA cores marked missing. Annotations that
    share a name are merged into one region (e.g. a TMA core in two pieces). A feature without
    a name falls back to its classification, then region_<n>; with `unnamed` (used when an image
    has several files), the single polygon of a file without a name is called `unnamed` instead."""
    from shapely.geometry import shape
    from shapely.ops import unary_union

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    feats = data["features"] if isinstance(data, dict) and "features" in data else data if isinstance(data, list) else [data]
    found, skipped = [], {}
    for i, f in enumerate(feats):
        if not isinstance(f, dict):
            continue
        props = f.get("properties") or {}
        kind = str(props.get("objectType") or "").lower()
        if kind in SKIP_OBJECT_TYPES:
            skipped[kind] = skipped.get(kind, 0) + 1
            continue
        if props.get("isMissing") is True:
            skipped["missing TMA core"] = skipped.get("missing TMA core", 0) + 1
            continue
        g = f.get("geometry")
        if not g or g.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        geom = _polygonal(shape(g))
        if geom.is_empty:
            continue
        found.append((i, props, geom))
    if skipped:
        log.info("%s: skipped %s", Path(path).name, ", ".join(f"{n} {k}" for k, n in skipped.items()))
    if not found:
        raise ValueError(f"{path}: no polygon annotations found")
    groups: dict[str, list] = {}
    for i, props, geom in found:
        name = _feature_name(props, name_property, use_class=not (unnamed and len(found) == 1))
        if name is None:
            name = unnamed if unnamed and len(found) == 1 else f"region_{i + 1}"
        groups.setdefault(name, []).append(geom)
    out = []
    for name, gs in groups.items():
        if len(gs) > 1:
            log.info("%s: %d annotations named %s merged into one region", Path(path).name, len(gs), name)
        out.append((name, gs[0] if len(gs) == 1 else unary_union(gs)))
    return out


def _region_files(tmpl: str, image: str) -> list[Path]:
    """Region files of one image: `tmpl` with {image} replaced is a file, a glob (all matching
    files) or a folder (all *.geojson in it)."""
    if glob.has_magic(tmpl.replace("{image}", "")):
        p = tmpl.replace("{image}", glob.escape(image))
        return sorted(Path(f) for f in glob.glob(p) if Path(f).is_file())
    p = Path(tmpl.replace("{image}", image))
    if p.is_dir():
        return sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".geojson" and not f.name.startswith("."))
    return [p] if p.exists() else []


def _geojson_items(files: list[Path], name_property: str, image: str):
    """[(region name, geometry)] of all files of one image; names unique."""
    if len(files) == 1:
        return read_geojson_regions(str(files[0]), name_property)
    per_file = []
    for f in files:
        try:
            per_file.append((f, read_geojson_regions(str(f), name_property, unnamed=f.stem)))
        except ValueError as e:
            log.warning("%s; skipped", e)
    count: dict[str, int] = {}
    for _, items in per_file:
        for name, _ in items:
            count[name] = count.get(name, 0) + 1
    out = []
    for f, items in per_file:
        for name, geom in items:
            if count[name] > 1:
                new = f"{f.stem}_{name}"
                log.warning("image %s: region name %s occurs in several files; %s is called %s", image, name, f.name, new)
                name = new
            out.append((name, geom))
    if not out:
        raise ValueError(f"no polygon annotations in {', '.join(f.name for f in files)}")
    return out


def _warn_overlaps(regions: list[Region]):
    """Regions of one image that overlap would count the cells in between twice (e.g. TMA cores
    exported together with tissue annotations drawn inside them)."""
    from shapely.strtree import STRtree

    by_image: dict[str, list[Region]] = {}
    for r in regions:
        if r.geometry is not None:
            by_image.setdefault(r.image, []).append(r)
    for regs in by_image.values():
        if len(regs) < 2:
            continue
        gs = [r.geometry for r in regs]
        pairs = STRtree(gs).query(gs, predicate="intersects")
        for i, j in zip(*pairs):
            if i >= j:
                continue
            small = min(gs[i].area, gs[j].area)
            inter = gs[i].intersection(gs[j]).area
            if small > 0 and inter > 0.05 * small:
                log.warning("regions %s and %s overlap (%.0f%% of the smaller one): cells there are counted in both",
                            regs[i].sample, regs[j].sample, 100 * inter / small)


def get_regions(cfg, source) -> list[Region]:
    rc = cfg["regions"]
    rtype = rc.get("type") or "none"
    if rtype not in ("none", "geojson", "label_image"):
        raise ValueError(f"unknown regions.type {rtype!r} (geojson, label_image, none)")
    multi = len(source.images) > 1
    regions: list[Region] = []
    for im in source.images:
        def full():
            return Region(safe_name(im.name), im.name, im.name, (0, im.height, 0, im.width))

        if rtype == "none":
            regions.append(full())
            continue
        tmpl = rc["path"]
        if "{image}" not in tmpl and multi:
            raise ValueError("regions.path must contain {image} when the source has several images")
        files = _region_files(tmpl, im.name)
        if not files:
            if multi:
                log.warning("no region file %s; analysing image %s as a whole", tmpl.replace("{image}", im.name), im.name)
                regions.append(full())
                continue
            raise FileNotFoundError(tmpl.replace("{image}", im.name))
        if rtype == "geojson":
            for name, geom in _geojson_items(files, rc.get("name_property", "name"), im.name):
                minx, miny, maxx, maxy = geom.bounds
                bbox = (max(0, int(np.floor(miny)) - 1), min(im.height, int(np.ceil(maxy)) + 1),
                        max(0, int(np.floor(minx)) - 1), min(im.width, int(np.ceil(maxx)) + 1))
                if bbox[1] <= bbox[0] or bbox[3] <= bbox[2]:
                    log.warning("region %s lies outside image %s; skipped", name, im.name)
                    continue
                sample = safe_name(f"{im.name}_{name}" if multi else name)
                regions.append(Region(sample, im.name, name, bbox, geometry=geom))
        else:
            if len(files) > 1 or Path(tmpl.replace("{image}", im.name)).is_dir():
                raise ValueError("regions.type label_image needs one mask file per image, not a folder or pattern")
            p = str(files[0])
            lab = _read_label(p)
            if lab.shape[:2] != (im.height, im.width):
                raise ValueError(f"{p}: mask shape {lab.shape[:2]} differs from image {(im.height, im.width)}")
            vals = [int(v) for v in np.unique(lab) if v != 0]
            for v in vals:
                ys, xs = np.nonzero(lab == v)
                bbox = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
                name = im.name if len(vals) == 1 else f"r{v}"
                sample = safe_name(name if len(vals) == 1 or not multi else f"{im.name}_{name}")
                regions.append(Region(sample, im.name, name, bbox, label_path=p, label_value=v))
    inc = rc.get("include")
    if inc:
        inc = set(map(str, inc))
        regions = [r for r in regions if r.name in inc or r.sample in inc]
    _warn_overlaps(regions)
    dup = {r.sample for r in regions if [x.sample for x in regions].count(r.sample) > 1}
    if dup:
        raise ValueError(f"duplicate sample names: {sorted(dup)}")
    return regions
