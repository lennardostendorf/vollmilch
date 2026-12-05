"""Image sources. Every source exposes channel names, a pixel size and one or more
images that can be read one channel and one bounding box at a time.

    qptiff      Akoya/PerkinElmer .qptiff (marker names from the page descriptions); one file,
                or a folder of them (one image each)
    ome_tiff    one .ome.tif file, or a folder of them (one image each)
    ome_zarr    OME-Zarr (OME-NGFF 0.4 or 0.5; needs zarr >= 3): one image, a bioformats2raw
                collection (its series), or a folder of .zarr images
    png_folder  one PNG per channel (file name = marker name); one folder = one image,
                or a folder of such folders

With several qptiff / ome_tiff / ome_zarr images, channels are matched by name (those in every
image are used) and the images must share one pixel size (or source.pixel_size_um is set).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile

log = logging.getLogger("vollmilch")


@dataclass
class ImageInfo:
    name: str
    height: int
    width: int
    path: str  # file to open in QuPath
    series: int = 0  # series (OME Image) in a multi-image TIFF


def _dedupe(names):
    seen, out = {}, []
    for n in names:
        n = (n or "").strip() or "channel"
        if n in seen:
            seen[n] += 1
            n2 = f"{n}_{seen[n]}"
            log.warning("duplicate channel name %s renamed to %s", n, n2)
            out.append(n2)
        else:
            seen[n] = 1
            out.append(n)
    return out


class Source:
    channel_names: list[str]
    pixel_size_um: float
    images: list[ImageInfo]

    def channel_index(self, name: str) -> int:
        try:
            return self.channel_names.index(name)
        except ValueError:
            lower = [c.lower() for c in self.channel_names]
            if name.lower() in lower:
                return lower.index(name.lower())
            raise KeyError(f"channel '{name}' not found. Available: {', '.join(self.channel_names)}") from None

    def image(self, name: str) -> ImageInfo:
        for im in self.images:
            if im.name == name:
                return im
        raise KeyError(name)

    def read(self, image: str, channel: str | int, bbox=None) -> np.ndarray:
        """bbox = (y0, y1, x0, x1) in image pixels; returns a 2-D array."""
        raise NotImplementedError

    def close(self):
        pass


# ---------------------------------------------------------------------------- TIFF
class _TiffImage:
    """Level-0 array of one TIFF series, read lazily through zarr where possible."""

    def __init__(self, path: str, series: int = 0):
        self.path = path
        self.tf = tifffile.TiffFile(path)
        self.series_index = series
        self.series = self.tf.series[series]
        axes = self.series.axes.upper()
        shape = self.series.shape
        # keep C, Y, X; other axes must be singleton
        self.axes = axes
        for ax, n in zip(axes, shape):
            if ax not in "CYXS" and n != 1:
                raise ValueError(f"{path}: axis {ax} has size {n}; only 2-D multichannel images are supported")
        self.shape = dict(zip(axes, shape))
        self.height, self.width = self.shape["Y"], self.shape["X"]
        self.n_channels = self.shape.get("C", 1) if "C" in axes else self.shape.get("S", 1)
        self._z = None
        try:
            import zarr

            store = self.series.aszarr(level=0)
            z = zarr.open(store, mode="r")
            if hasattr(z, "shape"):
                self._z = z
            else:  # group
                self._z = z["0"]
        except Exception as e:  # pragma: no cover - depends on installed zarr
            log.warning("%s: zarr access unavailable (%s); reading whole pages, which is slow and needs much "
                        "memory for large images (vollmilch needs zarr >= 3.3)", Path(path).name, e)

    def read(self, c: int, bbox=None) -> np.ndarray:
        y0, y1, x0, x1 = bbox if bbox is not None else (0, self.height, 0, self.width)
        if self._z is not None:
            idx = []
            for ax in self.axes:
                if ax == "Y":
                    idx.append(slice(y0, y1))
                elif ax == "X":
                    idx.append(slice(x0, x1))
                elif ax in "CS" and ax == ("C" if "C" in self.axes else "S"):
                    idx.append(c)
                else:
                    idx.append(0)
            return np.asarray(self._z[tuple(idx)])
        # fallback: page-wise (one page per channel in planar files)
        if "C" in self.axes and len(self.series.pages) == self.n_channels:
            arr = self.series.pages[c].asarray()
            return arr[y0:y1, x0:x1]
        arr = self.series.asarray()
        sl = []
        for ax in self.axes:
            sl.append(slice(y0, y1) if ax == "Y" else slice(x0, x1) if ax == "X" else c if ax in "CS" else 0)
        return arr[tuple(sl)]

    def close(self):
        self.tf.close()


def _tiff_pixel_size(page) -> float | None:
    try:
        tags = page.tags
        xr = tags["XResolution"].value
        unit = tags["ResolutionUnit"].value
        ppu = xr[0] / xr[1] if isinstance(xr, tuple) else float(xr)
        if ppu <= 0:
            return None
        unit = int(unit)
        if unit == 3:  # cm
            return 1e4 / ppu
        if unit == 2:  # inch
            return 25400.0 / ppu
    except Exception:
        return None
    return None


def _tiff_files(path: str, exts: tuple[str, ...], kind: str) -> list[Path]:
    p = Path(path)
    if p.is_dir():
        files = sorted(f for f in p.iterdir()
                       if f.is_file() and not f.name.startswith(".") and f.name.lower().endswith(exts))
        if not files:
            raise FileNotFoundError(f"no {kind} files in {path}")
        return files
    if not p.exists():
        raise FileNotFoundError(path)
    return [p]


class _MultiImageSource(Source):
    """One or more multichannel images (files or zarr groups). Channels are matched by name (the
    channels present in every image, in the order of the first), so images may list the same
    markers in a different order. Images are opened lazily, at most MAX_OPEN at a time.
    Subclasses give the entries (name, path) and open one: a handle with height, width,
    n_channels, read(c, bbox) and close()."""

    MAX_OPEN = 2

    def _image_name(self, f: Path) -> str:
        return f.stem

    def _open_image(self, path: str, series: int = 0):
        return _TiffImage(path, series)

    def _metadata(self, t) -> tuple[list[str] | None, float | None]:
        """(channel names or None, pixel size in µm or None) of one opened image."""
        raise NotImplementedError

    def _setup(self, entries, pixel_size_um=None, channel_names=None):
        """entries: (name, path) or (name, path, series), or file paths (named by _image_name)."""
        self._paths: dict[str, str] = {}
        self._series: dict[str, int] = {}
        self._open: dict = {}
        self._chan_index: dict[str, dict[str, int]] = {}
        self.images = []
        per_names, per_px = [], []
        for e in entries:
            name, f, series = (*e, 0)[:3] if isinstance(e, tuple) else (self._image_name(e), e, 0)
            f = str(f)
            if name in self._paths:
                raise ValueError(f"two images are called {name}: {self._paths[name]} and {f}")
            t = self._open_image(f, series)
            try:
                names, px = self._metadata(t)
                n = t.n_channels
                if channel_names:
                    if len(channel_names) != n:
                        raise ValueError(f"channel_names has {len(channel_names)} entries, {name} has {n} channels")
                    names = list(channel_names)
                elif not names or len(names) != n:
                    names = [f"ch{i}" for i in range(n)]
                names = _dedupe(names)
                self.images.append(ImageInfo(name, t.height, t.width, f, series))
            finally:
                t.close()
            self._paths[name] = f
            self._series[name] = series
            self._chan_index[name] = {c: i for i, c in enumerate(names)}
            per_names.append(names)
            per_px.append(px)
        common = [c for c in per_names[0] if all(c in s for s in per_names)]
        for im, s in zip(self.images, per_names):
            odd = sorted(set(s) ^ set(common))
            if odd:
                log.warning("image %s: channels %s not present in every image; ignored", im.name, odd)
        if not common:
            raise ValueError("no channel name is shared by all images")
        self.channel_names = common
        known = [(im.name, p) for im, p in zip(self.images, per_px) if p]
        if pixel_size_um:
            self.pixel_size_um = float(pixel_size_um)
            if known and max(p for _, p in known) > min(p for _, p in known) * 1.01:
                log.warning("pixel sizes in the files differ (%s); using source.pixel_size_um = %g for all",
                            ", ".join(f"{n}: {p:.4g}" for n, p in known), self.pixel_size_um)
            return
        if len(known) < len(self.images):
            miss = [im.name for im, p in zip(self.images, per_px) if not p]
            raise ValueError(f"pixel size not found in {', '.join(miss[:5])}{' ...' if len(miss) > 5 else ''}; "
                             "set source.pixel_size_um")
        ps = [p for _, p in known]
        if max(ps) > min(ps) * 1.01:
            raise ValueError("pixel sizes differ between the images (" + ", ".join(f"{n}: {p:.4g} µm"
                             for n, p in known) + "): one pixel size is used for all images. Split them into "
                             "separate configs, or set source.pixel_size_um to use one value for all")
        self.pixel_size_um = float(ps[0])

    def _handle(self, image: str):
        t = self._open.pop(image, None)
        if t is None:
            if image not in self._paths:
                raise KeyError(image)
            while len(self._open) >= self.MAX_OPEN:
                self._open.pop(next(iter(self._open))).close()
            t = self._open_image(self._paths[image], self._series[image])
        self._open[image] = t  # most recently used last
        return t

    def read(self, image, channel, bbox=None):
        ch = self.channel_names[channel] if isinstance(channel, int) else self.channel_names[self.channel_index(channel)]
        return self._handle(image).read(self._chan_index[image][ch], bbox)

    def close(self):
        for t in self._open.values():
            t.close()
        self._open.clear()


def _qptiff_channel_names(t: _TiffImage) -> list[str]:
    names = []
    for p in t.series.pages[: t.n_channels]:
        d = getattr(p, "description", "") or ""
        m = re.search(r"<Biomarker>(.*?)</Biomarker>", d, re.S)
        if not (m and m.group(1).strip()):
            m = re.search(r"<Name>(.*?)</Name>", d, re.S)
        names.append(m.group(1).strip() if m else f"ch{len(names)}")
    return names


class QptiffSource(_MultiImageSource):
    """One .qptiff file, or a folder of them (one image each, same marker panel)."""

    def __init__(self, path: str, pixel_size_um=None, channel_names=None):
        self.path = path
        self._setup(_tiff_files(path, (".qptiff",), ".qptiff"), pixel_size_um, channel_names)

    def _metadata(self, t):
        return _qptiff_channel_names(t), _tiff_pixel_size(t.series.pages[0])


def _ome_image_blocks(xml: str) -> list[str]:
    return re.findall(r"<(?:\w+:)?Image\b.*?</(?:\w+:)?Image>", xml, re.S)


def _ome_block_channels(block: str) -> list[str] | None:
    return re.findall(r"<(?:\w+:)?Channel\b[^>]*?\bName=\"([^\"]*)\"", block) or None


def _ome_block_pixel_size(block: str) -> float | None:
    m = re.search(r"<(?:\w+:)?Pixels\b[^>]*>", block)
    if not m:
        return None
    tag = m.group(0)
    v = re.search(r"\bPhysicalSizeX=\"([0-9.eE+-]+)\"", tag)
    if not v:
        return None
    u = re.search(r"\bPhysicalSizeXUnit=\"([^\"]+)\"", tag)
    f = _UNIT_UM.get(u.group(1).lower(), None) if u else 1.0  # OME default unit: µm
    if f is None:
        log.warning("unknown PhysicalSizeXUnit %r; set source.pixel_size_um", u.group(1))
        return None
    return float(v.group(1)) * f


def _ome_image_block(xml: str, tf, index: int) -> str | None:
    """The OME <Image> of tifffile series `index`: tifffile lists them in document order; if the
    counts differ (e.g. images stored in other files), match the series name."""
    blocks = _ome_image_blocks(xml)
    if len(blocks) == len(tf.series):
        return blocks[index]
    name = tf.series[index].name
    if name:
        hits = [b for b in blocks if re.match(rf"<(?:\w+:)?Image\b[^>]*\bName=\"{re.escape(name)}\"", b)]
        if len(hits) == 1:
            return hits[0]
    return blocks[index] if index < len(blocks) else None


def _series_channels(s) -> tuple[str, int]:
    """(channel axis, channel count): C for channels, S for RGB samples (label/macro images)."""
    shp = dict(zip(s.axes.upper(), s.shape))
    if "C" in shp and shp["C"] > 1:
        return "C", shp["C"]
    if "S" in shp and shp["S"] > 1:
        return "S", shp["S"]
    return "C", 1


def _series_is_2d(s) -> bool:
    return all(n == 1 for ax, n in zip(s.axes.upper(), s.shape) if ax not in "CYXS")


class OmeTiffSource(_MultiImageSource):
    """One OME-TIFF or a folder of them. A file with several images (OME <Image>s: ROIs, scenes)
    gives one image per series with the channel count of series 0; other series (label, macro,
    overview images) are skipped. Names: the OME image names when unique, else <file>_s<n>."""

    def __init__(self, path: str, pixel_size_um=None, channel_names=None):
        self.path = path
        entries = []
        for f in _tiff_files(path, (".ome.tif", ".ome.tiff", ".tif", ".tiff"), "TIFF"):
            entries += self._series_entries(f)
        self._setup(entries, pixel_size_um, channel_names)

    def _image_name(self, f):
        return re.sub(r"\.ome$", "", f.stem)

    def _series_entries(self, f: Path) -> list[tuple[str, str, int]]:
        from .regions import safe_name

        stem = self._image_name(f)
        with tifffile.TiffFile(f) as tf:
            ser = list(tf.series)
            if not tf.ome_metadata or len(ser) == 1:
                return [(stem, str(f), 0)]
            n0, keep = _series_channels(ser[0]), [0]
            for i, s in enumerate(ser[1:], 1):
                if _series_channels(s) == n0 and _series_is_2d(s):
                    keep.append(i)
                else:
                    log.info("%s: series %d (%s%s) skipped: other channels or dimensions than series 0 (a label, "
                             "macro or overview image?)", f.name, i, f"{s.name}, " if s.name else "",
                             " x ".join(f"{a}{n}" for a, n in zip(s.axes, s.shape)))
            if len(keep) == 1:
                return [(stem, str(f), 0)]
            names = [safe_name(ser[i].name) if ser[i].name else "" for i in keep]
            if all(names) and len(set(names)) == len(names):
                return [(f"{stem}_{n}", str(f), i) for n, i in zip(names, keep)]
            return [(f"{stem}_s{i}", str(f), i) for i in keep]

    def _metadata(self, t):
        names, px = None, None
        ome = t.tf.ome_metadata
        if ome:
            block = _ome_image_block(ome, t.tf, t.series_index)
            if block:
                names, px = _ome_block_channels(block), _ome_block_pixel_size(block)
        return names, px or _tiff_pixel_size(t.series.pages[0])


# ---------------------------------------------------------------------------- OME-Zarr
_UNIT_UM = {"micrometer": 1.0, "micron": 1.0, "µm": 1.0, "μm": 1.0, "um": 1.0, "nanometer": 1e-3, "nm": 1e-3,
            "millimeter": 1e3, "mm": 1e3, "centimeter": 1e4, "cm": 1e4, "meter": 1e6, "m": 1e6, "angstrom": 1e-4,
            "å": 1e-4}


def _ngff_attrs(group) -> dict:
    """OME-NGFF metadata of a zarr group: under "ome" in 0.5 (Zarr v3), top level in 0.4 (Zarr v2)."""
    a = dict(group.attrs)
    return a["ome"] if isinstance(a.get("ome"), dict) else a


def _ngff_scale(transforms) -> np.ndarray | None:
    s = None
    for t in transforms or []:
        if isinstance(t, dict) and t.get("type") == "scale" and t.get("scale") is not None:
            v = np.asarray(t["scale"], float)
            s = v if s is None else s * v
    return s


def _ome_xml_channel_names(xml: str, series: int) -> list[str] | None:
    blocks = _ome_image_blocks(xml)
    return _ome_block_channels(blocks[series]) if series < len(blocks) else None


def _zarr_kind(p: Path) -> str | None:
    """"image" (OME-NGFF multiscales), "bioformats2raw" (a collection of series) or None."""
    if not p.is_dir() or not ((p / "zarr.json").exists() or (p / ".zattrs").exists()):
        return None
    import zarr

    try:
        g = zarr.open_group(str(p), mode="r")
    except Exception:  # an array, or not zarr at all
        return None
    a = dict(g.attrs)
    meta = _ngff_attrs(g)
    if "bioformats2raw.layout" in a or "bioformats2raw.layout" in meta:
        return "bioformats2raw"
    if meta.get("multiscales"):
        return "image"
    return None


class _ZarrImage:
    """Full-resolution level of one OME-NGFF (0.4 or 0.5) multiscale image; reads only the chunks
    a bounding box needs."""

    def __init__(self, path: str):
        import zarr

        self.path = str(path)
        g = zarr.open_group(self.path, mode="r")
        meta = _ngff_attrs(g)
        ms = meta.get("multiscales")
        if not ms:
            raise ValueError(f"{path}: no OME-NGFF multiscales metadata")
        m = ms[0]
        self.version = str(meta.get("version") or m.get("version") or "")
        self.levels = [d["path"] for d in m["datasets"]]
        self.arr = g[self.levels[0]]
        axes = m.get("axes") or ["t", "c", "z", "y", "x"][-self.arr.ndim:]  # 0.1-0.3: no or plain axes
        self.axis_names = [str(a["name"] if isinstance(a, dict) else a).lower() for a in axes]
        if len(self.axis_names) != self.arr.ndim or "x" not in self.axis_names or "y" not in self.axis_names:
            raise ValueError(f"{path}: axes {self.axis_names} do not fit the array of shape {self.arr.shape}")
        types = [a.get("type") if isinstance(a, dict) else None for a in axes]
        self.caxis = next((i for i, (n, t) in enumerate(zip(self.axis_names, types)) if t == "channel" or n == "c"), None)
        shape = dict(zip(self.axis_names, self.arr.shape))
        for i, (n, k) in enumerate(zip(self.axis_names, self.arr.shape)):
            if n not in ("x", "y") and i != self.caxis and k != 1:
                raise ValueError(f"{path}: axis {n} has size {k}; only 2-D multichannel images are supported")
        self.height, self.width = shape["y"], shape["x"]
        self.n_channels = self.arr.shape[self.caxis] if self.caxis is not None else 1
        # pixel size: scale of the full-resolution level (times a multiscale-wide scale) on x
        xi = self.axis_names.index("x")
        s0, sg = _ngff_scale(m["datasets"][0].get("coordinateTransformations")), _ngff_scale(m.get("coordinateTransformations"))
        sx = (s0[xi] if s0 is not None else 1.0) * (sg[xi] if sg is not None else 1.0)
        unit = axes[xi].get("unit") if isinstance(axes[xi], dict) else None
        self.pixel_size_um = None
        if unit:
            f = _UNIT_UM.get(str(unit).lower())
            if f is None:
                log.warning("%s: unknown unit %r of axis x; set source.pixel_size_um", path, unit)
            else:
                self.pixel_size_um = float(sx) * f
        elif sx != 1.0:
            log.info("%s: axis x has no unit; reading its scale %g as µm", path, sx)
            self.pixel_size_um = float(sx)
        # channel names: omero labels, else the OME-XML of a bioformats2raw collection
        self.channel_names = None
        om = meta.get("omero") or {}
        labels = [c.get("label") for c in om.get("channels") or [] if isinstance(c, dict)]
        if labels and len(labels) == self.n_channels and all(labels):
            self.channel_names = [str(x) for x in labels]
        else:
            root, me = Path(self.path).parent, Path(self.path).name
            xml = root / "OME" / "METADATA.ome.xml"
            if me.isdigit() and xml.exists():
                names = _ome_xml_channel_names(xml.read_text(encoding="utf-8", errors="replace"), int(me))
                if names and len(names) == self.n_channels:
                    self.channel_names = names

    def read(self, c: int, bbox=None) -> np.ndarray:
        y0, y1, x0, x1 = bbox if bbox is not None else (0, self.height, 0, self.width)
        idx = tuple(slice(y0, y1) if n == "y" else slice(x0, x1) if n == "x" else c if i == self.caxis else 0
                    for i, n in enumerate(self.axis_names))
        return np.asarray(self.arr[idx])

    def close(self):
        pass


def _zarr_stem(p: Path) -> str:
    return re.sub(r"\.(ome\.)?zarr$", "", p.name, flags=re.I) or p.name


def _ngff_entries(p: Path, top=True) -> list[tuple[str, str]]:
    """(image name, group path) of every image under `p`: one OME-NGFF image, the series of a
    bioformats2raw collection, or (at the top level) a folder of either."""
    kind = _zarr_kind(p)
    if kind == "image":
        return [(_zarr_stem(p), str(p))]
    if kind == "bioformats2raw":
        series = sorted((d for d in p.iterdir() if d.name.isdigit() and _zarr_kind(d) == "image"), key=lambda d: int(d.name))
        if not series:
            raise ValueError(f"{p}: bioformats2raw layout without image series")
        first = _ZarrImage(str(series[0]))
        keep = [series[0]]
        for d in series[1:]:
            t = _ZarrImage(str(d))
            if t.n_channels == first.n_channels:
                keep.append(d)
            else:
                log.info("%s: series %s skipped (%d channels, %d x %d px: a label or overview image?)",
                         p.name, d.name, t.n_channels, t.width, t.height)
        stem = _zarr_stem(p)
        return [(stem if len(keep) == 1 else f"{stem}_s{d.name}", str(d)) for d in keep]
    if top and p.is_dir():
        out = []
        for d in sorted(x for x in p.iterdir() if x.is_dir() and not x.name.startswith(".")):
            if _zarr_kind(d):
                out += _ngff_entries(d, top=False)
        if out:
            return out
    if not p.exists():
        raise FileNotFoundError(str(p))
    raise ValueError(f"{p}: no OME-Zarr image found (looked for OME-NGFF 0.4/0.5 multiscales metadata, "
                     "a bioformats2raw layout, or a folder of .zarr images)")


class OmeZarrSource(_MultiImageSource):
    """OME-Zarr (OME-NGFF 0.4 or 0.5): one image, the series of a bioformats2raw collection
    (series with the channel count of series 0), or a folder of .zarr images."""

    def __init__(self, path: str, pixel_size_um=None, channel_names=None):
        self.path = path
        self._setup(_ngff_entries(Path(path)), pixel_size_um, channel_names)

    def _open_image(self, path, series=0):
        return _ZarrImage(path)

    def _metadata(self, t):
        return t.channel_names, t.pixel_size_um


# ---------------------------------------------------------------------------- PNG folders
def _load_png(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        if im.mode in ("RGB", "RGBA", "P", "LA"):
            arr = np.asarray(im.convert("RGB"))
            if not (np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 0], arr[..., 2])):
                log.warning("%s is a colour PNG; using the maximum over R, G, B", path.name)
            arr = arr.max(axis=2)
        else:
            arr = np.asarray(im)
    if arr.dtype == np.int32 or arr.dtype == np.int64:
        arr = arr.astype(np.uint16) if arr.min() >= 0 and arr.max() < 65536 else arr.astype(np.float32)
    elif arr.dtype == bool:
        arr = arr.astype(np.uint8)
    return arr


class PngFolderSource(Source):
    EXT = (".png", ".tif", ".tiff")

    def __init__(self, path: str, pixel_size_um=None, channel_name_regex=None, channel_names=None, image_dir=None):
        root = Path(path)
        if not root.is_dir():
            raise NotADirectoryError(path)

        def chan_files(d: Path):
            return sorted(f for f in d.iterdir() if f.is_file() and f.suffix.lower() in self.EXT and not f.name.startswith("."))

        direct = chan_files(root)
        folders = [root] if direct else sorted(d for d in root.iterdir() if d.is_dir() and chan_files(d))
        if not folders:
            raise FileNotFoundError(f"no channel images in {path} or its subfolders")
        rx = re.compile(channel_name_regex) if channel_name_regex else None

        def marker(f: Path):
            stem = f.stem
            if rx:
                m = rx.search(stem)
                if m:
                    return m.group(1) if m.groups() else m.group(0)
            return stem

        self._files: dict[str, dict[str, Path]] = {}
        sets = []
        for d in folders:
            fm = {}
            for f in chan_files(d):
                fm[marker(f)] = f
            self._files[d.name] = fm
            sets.append(list(fm))
        common = [c for c in sets[0] if all(c in s for s in sets)]
        for name, s in zip(self._files, sets):
            missing = set(sets[0]) ^ set(s)
            if missing:
                log.warning("image %s: channels %s not present in every image; ignored", name, sorted(missing))
        # nuclear stain first if present, rest alphabetical: stable, readable order
        common = sorted(common, key=lambda c: (c.upper() not in ("DAPI", "HOECHST", "DNA", "DNA1"), c.lower()))
        if channel_names:
            raise ValueError("channel_names cannot be used with png_folder; rename files or use channel_name_regex")
        self.channel_names = common
        if pixel_size_um is None:
            raise ValueError("source.pixel_size_um is required for png_folder")
        self.pixel_size_um = float(pixel_size_um)
        self._cache: dict[str, dict[str, np.ndarray]] = {}
        self.images = []
        self.image_dir = Path(image_dir) if image_dir else None
        for name, fm in self._files.items():
            a = _load_png(fm[common[0]])
            self.images.append(ImageInfo(name, a.shape[0], a.shape[1],
                                         str(self.image_dir / f"{name}.ome.tif") if self.image_dir else ""))

    def _get(self, image, ch):
        cache = self._cache.setdefault(image, {})
        if ch not in cache:
            if len(self._cache) > 2:  # keep memory bounded when iterating over many images
                for k in list(self._cache)[:-2]:
                    if k != image:
                        del self._cache[k]
            a = _load_png(self._files[image][ch])
            im = self.image(image)
            if a.shape != (im.height, im.width):
                raise ValueError(f"{self._files[image][ch]}: shape {a.shape} differs from {(im.height, im.width)}")
            cache[ch] = a
        return cache[ch]

    def read(self, image, channel, bbox=None):
        ch = self.channel_names[channel] if isinstance(channel, int) else self.channel_names[self.channel_index(channel)]
        a = self._get(image, ch)
        if bbox is None:
            return a
        y0, y1, x0, x1 = bbox
        return a[y0:y1, x0:x1]

    def write_ome_tiff(self, image: str, out: Path):
        """Stack the channel images into one OME-TIFF that QuPath opens with marker names."""
        out.parent.mkdir(parents=True, exist_ok=True)
        stack = np.stack([self.read(image, c) for c in self.channel_names])
        if stack.dtype not in (np.uint8, np.uint16, np.float32):
            stack = stack.astype(np.float32)
        tifffile.imwrite(
            out, stack, photometric="minisblack", compression="zlib", ome=True,
            metadata={"axes": "CYX", "Channel": {"Name": self.channel_names},
                      "PhysicalSizeX": self.pixel_size_um, "PhysicalSizeY": self.pixel_size_um,
                      "PhysicalSizeXUnit": "µm", "PhysicalSizeYUnit": "µm"},
        )


def open_source(cfg) -> Source:
    s = cfg["source"]
    t = s["type"]
    if t == "qptiff":
        return QptiffSource(s["path"], s.get("pixel_size_um"), s.get("channel_names"))
    if t == "ome_tiff":
        return OmeTiffSource(s["path"], s.get("pixel_size_um"), s.get("channel_names"))
    if t == "ome_zarr":
        return OmeZarrSource(s["path"], s.get("pixel_size_um"), s.get("channel_names"))
    if t == "png_folder":
        return PngFolderSource(s["path"], s.get("pixel_size_um"), s.get("channel_name_regex"),
                               s.get("channel_names"), image_dir=Path(cfg["output"]) / "images")
    raise ValueError(f"unknown source.type {t!r} (qptiff, ome_tiff, ome_zarr, png_folder)")
