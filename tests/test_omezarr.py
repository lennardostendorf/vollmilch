"""OME-Zarr source: OME-NGFF 0.4 (Zarr v2 format) and 0.5 (Zarr v3 format) read alike; axes,
units, channel names from omero or a bioformats2raw OME-XML; bioformats2raw collections; folders
of .zarr images; the wizard's detection; and a segmentation run that matches the qptiff one."""
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile
import zarr

sys.path.insert(0, str(Path(__file__).parent))
import make_synthetic as ms  # noqa: E402

from vollmilch.config import load_config  # noqa: E402
from vollmilch.sources import OmeZarrSource, open_source  # noqa: E402
from vollmilch.wizard import detect_type  # noqa: E402

NAMES = ["DAPI", "CD3", "CD8"]


def write_ngff(path, stack, names=NAMES, px=0.5, version="0.5", axes="cyx", unit="micrometer",
               omero=True, attrs_extra=None, levels=2):
    """Minimal OME-NGFF writer: `stack` has the axes `axes`; levels halve y and x."""
    g = zarr.open_group(str(path), mode="w", zarr_format=3 if version == "0.5" else 2)
    ax = []
    for a in axes:
        d = {"name": a, "type": "channel" if a == "c" else "time" if a == "t" else "space"}
        if a in "zyx" and unit:
            d["unit"] = unit
        ax.append(d)
    datasets = []
    for lv in range(levels):
        f = 2 ** lv
        sl = tuple(slice(None, None, f) if a in "yx" else slice(None) for a in axes)
        g.create_array(str(lv), data=np.ascontiguousarray(stack[sl]), chunks=tuple(min(64, n) if a in "yx" else 1
                                                                                for a, n in zip(axes, stack[sl].shape)))
        scale = [px * f if a in "yx" else 1.0 for a in axes]
        datasets.append({"path": str(lv), "coordinateTransformations": [{"type": "scale", "scale": scale}]})
    meta = {"multiscales": [{"axes": ax, "datasets": datasets, "name": Path(path).name}]}
    if version == "0.4":
        meta["multiscales"][0]["version"] = "0.4"
    if omero:
        meta["omero"] = {"channels": [{"label": n, "active": True} for n in names]}
    meta.update(attrs_extra or {})
    if version == "0.5":
        g.attrs["ome"] = {"version": "0.5", **meta}
    else:
        g.attrs.update(meta)
    return g


def stack3(n=3, h=96, w=128, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 4000, (n, h, w)).astype(np.uint16)


def ome_xml(images):
    """images: [(name, [channel names])] -> minimal OME-XML."""
    body = "".join(f'<Image ID="Image:{i}" Name="{n}"><Pixels ID="Pixels:{i}" DimensionOrder="XYCZT" Type="uint16">'
                   + "".join(f'<Channel ID="Channel:{i}:{k}" Name="{c}"/>' for k, c in enumerate(chs))
                   + "</Pixels></Image>" for i, (n, chs) in enumerate(images))
    return f'<?xml version="1.0" encoding="UTF-8"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">{body}</OME>'


def write_bf2raw(root: Path, series, version="0.5", omero=False):
    """bioformats2raw collection: series = [(stack, names)]; channel names in OME/METADATA.ome.xml."""
    g = zarr.open_group(str(root), mode="w", zarr_format=3 if version == "0.5" else 2)
    if version == "0.5":
        g.attrs["ome"] = {"version": "0.5", "bioformats2raw.layout": 3}
    else:
        g.attrs["bioformats2raw.layout"] = 3
    for i, (st, names) in enumerate(series):
        write_ngff(root / str(i), st, names, version=version, omero=omero)
    (root / "OME").mkdir()
    (root / "OME" / "METADATA.ome.xml").write_text(ome_xml([(f"s{i}", n) for i, (_, n) in enumerate(series)]))


# ---------------------------------------------------------------------------- reading
@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_ngff_versions_read_alike(tmp_path, version):
    st = stack3()
    write_ngff(tmp_path / "img.ome.zarr", st, version=version)
    src = OmeZarrSource(str(tmp_path / "img.ome.zarr"))
    assert [im.name for im in src.images] == ["img"] and src.channel_names == NAMES
    assert src.pixel_size_um == pytest.approx(0.5)
    im = src.images[0]
    assert (im.height, im.width) == (96, 128) and im.path == str(tmp_path / "img.ome.zarr")
    assert np.array_equal(src.read("img", "CD8"), st[2])
    assert np.array_equal(src.read("img", 1, (10, 50, 20, 90)), st[1, 10:50, 20:90])
    src.close()
    assert detect_type(tmp_path / "img.ome.zarr") == "ome_zarr"


def test_axes_and_units(tmp_path, caplog):
    st = stack3()
    write_ngff(tmp_path / "t.zarr", st[None, :, None], axes="tczyx", px=500, unit="nanometer")
    src = OmeZarrSource(str(tmp_path / "t.zarr"))
    assert src.pixel_size_um == pytest.approx(0.5) and np.array_equal(src.read("t", "CD3", (0, 5, 0, 5)), st[1, :5, :5])
    write_ngff(tmp_path / "mm.zarr", st, px=0.00065, unit="millimeter")
    assert OmeZarrSource(str(tmp_path / "mm.zarr")).pixel_size_um == pytest.approx(0.65)
    # one channel, no c axis
    write_ngff(tmp_path / "yx.zarr", st[0], names=["DAPI"], axes="yx")
    s1 = OmeZarrSource(str(tmp_path / "yx.zarr"))
    assert s1.channel_names == ["DAPI"] and np.array_equal(s1.read("yx", "DAPI"), st[0])
    # z stack: refused
    write_ngff(tmp_path / "z.zarr", np.stack([st] * 3, 1), axes="czyx")
    with pytest.raises(ValueError, match="axis z has size 3"):
        OmeZarrSource(str(tmp_path / "z.zarr"))
    # no unit, scale 1: pixel size unknown; no unit, scale 0.4: read as µm
    write_ngff(tmp_path / "nu.zarr", st, px=1.0, unit=None)
    with pytest.raises(ValueError, match="set source.pixel_size_um"):
        OmeZarrSource(str(tmp_path / "nu.zarr"))
    assert OmeZarrSource(str(tmp_path / "nu.zarr"), pixel_size_um=0.3).pixel_size_um == 0.3
    write_ngff(tmp_path / "nu2.zarr", st, px=0.4, unit=None)
    with caplog.at_level(logging.INFO, "vollmilch"):
        assert OmeZarrSource(str(tmp_path / "nu2.zarr")).pixel_size_um == pytest.approx(0.4)
    assert "no unit" in caplog.text
    # without omero labels and outside bioformats2raw: ch0, ch1, ...
    write_ngff(tmp_path / "no.zarr", st, omero=False)
    assert OmeZarrSource(str(tmp_path / "no.zarr")).channel_names == ["ch0", "ch1", "ch2"]


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_bioformats2raw(tmp_path, caplog, version):
    st = stack3(5, seed=1)
    label = stack3(3, 40, 60, seed=2)
    names = ["DAPI", "CD3", "CD8", "PanCK", "Ki67"]
    write_bf2raw(tmp_path / "slide.ome.zarr", [(st, names), (label, ["R", "G", "B"])], version=version)
    with caplog.at_level(logging.INFO, "vollmilch"):
        src = OmeZarrSource(str(tmp_path / "slide.ome.zarr"))
    assert [im.name for im in src.images] == ["slide"] and src.channel_names == names  # from the OME-XML
    assert src.images[0].path == str(tmp_path / "slide.ome.zarr" / "0")
    assert "series 1 skipped (3 channels" in caplog.text
    assert np.array_equal(src.read("slide", "PanCK"), st[3])
    assert detect_type(tmp_path / "slide.ome.zarr") == "ome_zarr"
    # two series with the same panel: both kept, named <stem>_s<n>
    write_bf2raw(tmp_path / "two.zarr", [(st, names), (stack3(5, seed=3), names)], version=version)
    assert [im.name for im in OmeZarrSource(str(tmp_path / "two.zarr")).images] == ["two_s0", "two_s1"]


def test_folder_of_zarr_images(tmp_path, caplog):
    d = tmp_path / "imgs"
    d.mkdir()
    a, b = stack3(seed=4), stack3(seed=5)
    write_ngff(d / "a.ome.zarr", a, version="0.4")
    write_ngff(d / "b.ome.zarr", b[[2, 0, 1]], names=["CD8", "DAPI", "CD3"])  # other order, NGFF 0.5
    write_bf2raw(d / "c.zarr", [(stack3(seed=6), NAMES)])
    (d / "notes").mkdir()
    src = OmeZarrSource(str(d))
    assert [im.name for im in src.images] == ["a", "b", "c"] and src.channel_names == NAMES
    assert np.array_equal(src.read("b", "CD8"), b[2]) and np.array_equal(src.read("b", "DAPI"), b[0])
    assert detect_type(d) == "ome_zarr"
    write_ngff(d / "d.ome.zarr", a, px=0.25)
    with pytest.raises(ValueError, match="pixel sizes differ"):
        OmeZarrSource(str(d))
    with pytest.raises(ValueError, match="no OME-Zarr image found"):
        OmeZarrSource(str(d / "notes"))
    with pytest.raises(FileNotFoundError):
        OmeZarrSource(str(tmp_path / "missing.zarr"))


# ---------------------------------------------------------------------------- pipeline
def test_segment_matches_qptiff(tmp_path):
    from vollmilch.pipeline import load_cells, run_segmentation

    ms.make_qptiff(tmp_path / "slide.qptiff")
    with tifffile.TiffFile(tmp_path / "slide.qptiff") as tf:
        st = tf.series[0].asarray()
        px = 1e4 / (tf.series[0].pages[0].tags["XResolution"].value[0] / tf.series[0].pages[0].tags["XResolution"].value[1])
    write_ngff(tmp_path / "slide.ome.zarr", st, names=list(ms.CHANNELS), px=px)
    runs = {}
    for kind, path in (("qptiff", "slide.qptiff"), ("ome_zarr", "slide.ome.zarr")):
        (tmp_path / f"{kind}.yaml").write_text(
            f"project: z\noutput: out_{kind}\nsource: {{type: {kind}, path: {path}}}\n"
            "regions: {type: geojson, path: outlines.geojson, include: [Biopsy_A]}\n"
            "segmentation: {backend: watershed, mode: expand}\nthumbnails: {max_per_sample: 50}\n")
        cfg = load_config(tmp_path / f"{kind}.yaml")
        src = open_source(cfg)
        assert src.channel_names == list(ms.CHANNELS) and src.pixel_size_um == pytest.approx(0.4977)
        run_segmentation(cfg)
        runs[kind] = load_cells(cfg)
        meta = json.loads((cfg.sample_dir("Biopsy_A") / "meta.json").read_text())
        assert meta["image_path"] == str(tmp_path / path)
    q, z = runs["qptiff"], runs["ome_zarr"]
    assert len(q) == len(z) > 100
    assert np.allclose(q["x_px"], z["x_px"]) and np.allclose(q["CD3:cell:mean"], z["CD3:cell:mean"])
