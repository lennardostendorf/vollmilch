"""Several images per config and tissue-microarray regions: a folder of qptiffs (channels matched
by name, one pixel size, files opened lazily), several GeoJSON files per image, and the GeoJSON
rules for TMAs (same-name merge, detections and missing cores skipped, overlap warning)."""
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).parent))
import make_synthetic as ms  # noqa: E402

from vollmilch.config import load_config  # noqa: E402
from vollmilch.regions import get_regions, read_geojson_regions  # noqa: E402
from vollmilch.sources import QptiffSource, open_source  # noqa: E402
from vollmilch.wizard import detect_type, guess_region_template  # noqa: E402


def tiny_qptiff(path: Path, channels, px=0.5, shape=(60, 80)):
    """Minimal PerkinElmer-style qptiff: channel k is filled with 100*(index of its marker in
    `ALL`) + k, so reads show both the marker and its page."""
    with tifffile.TiffWriter(path) as tw:
        for k, c in enumerate(channels):
            a = np.full(shape, 100 * ALL.index(c) + k, np.uint16)
            desc = (f"<PerkinElmer-QPI-ImageDescription><ImageType>FullResolution</ImageType><Name>{c}</Name>"
                    f"<Biomarker>{c}</Biomarker></PerkinElmer-QPI-ImageDescription>")
            tw.write(a, description=desc, software="PerkinElmer-QPI", metadata=None,
                     resolution=(1e4 / px, 1), resolutionunit="CENTIMETER")


ALL = ["DAPI", "CD3", "CD8", "PanCK", "Ki67"]


def square(x0, y0, s, name=None, **props):
    ring = [[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s], [x0, y0]]
    p = {"objectType": "annotation", **props}
    if name:
        p["name"] = name
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": p}


def write_fc(path: Path, feats):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))


def cfg_for(d: Path, regions="{type: none}", source="{type: qptiff, path: slides}", extra=""):
    p = d / "config.yaml"
    p.write_text(f"project: t\noutput: out\nsource: {source}\nregions: {regions}\n{extra}")
    return load_config(p)


# ---------------------------------------------------------------------------- sources
def test_folder_of_qptiffs_channels_by_name(tmp_path, caplog):
    d = tmp_path / "slides"
    d.mkdir()
    tiny_qptiff(d / "s1.qptiff", ["DAPI", "CD3", "CD8", "PanCK"])
    tiny_qptiff(d / "s2.qptiff", ["DAPI", "PanCK", "CD3", "CD8", "Ki67"])  # other order, extra marker
    (d / ".hidden.qptiff").write_bytes(b"")
    (d / "notes.txt").write_text("x")
    with caplog.at_level(logging.WARNING, "vollmilch"):
        src = QptiffSource(str(d))
    assert [im.name for im in src.images] == ["s1", "s2"]
    assert src.channel_names == ["DAPI", "CD3", "CD8", "PanCK"]  # order of the first file; Ki67 dropped
    assert "Ki67" in caplog.text
    assert src.pixel_size_um == pytest.approx(0.5)
    # the same marker gives the same data in both files, whatever its page
    for c in src.channel_names:
        assert src.read("s1", c)[0, 0] // 100 == src.read("s2", c)[0, 0] // 100 == ALL.index(c)
    assert src.read("s2", "CD3")[0, 0] % 100 == 2 and src.read("s2", 1)[0, 0] % 100 == 2
    assert src.read("s2", "panck", (5, 10, 0, 4)).shape == (5, 4)
    assert src.image("s2").path == str(d / "s2.qptiff")
    src.close()
    assert detect_type(d) == "qptiff"


def test_single_qptiff_unchanged(tmp_path):
    tiny_qptiff(tmp_path / "one.qptiff", ["DAPI", "CD3"], px=0.4977)
    src = QptiffSource(str(tmp_path / "one.qptiff"))
    assert [im.name for im in src.images] == ["one"] and src.channel_names == ["DAPI", "CD3"]
    assert src.pixel_size_um == pytest.approx(0.4977)


def test_pixel_sizes_must_agree(tmp_path, caplog):
    d = tmp_path / "slides"
    d.mkdir()
    tiny_qptiff(d / "a.qptiff", ["DAPI", "CD3"], px=0.5)
    tiny_qptiff(d / "b.qptiff", ["DAPI", "CD3"], px=0.5025)  # within 1%: fine
    assert QptiffSource(str(d)).pixel_size_um == pytest.approx(0.5)
    tiny_qptiff(d / "c.qptiff", ["DAPI", "CD3"], px=0.25)
    with pytest.raises(ValueError, match="pixel sizes differ"):
        QptiffSource(str(d))
    with caplog.at_level(logging.WARNING, "vollmilch"):
        src = QptiffSource(str(d), pixel_size_um=0.5)
    assert src.pixel_size_um == 0.5 and "differ" in caplog.text


def test_channel_names_override_and_errors(tmp_path):
    d = tmp_path / "slides"
    d.mkdir()
    tiny_qptiff(d / "a.qptiff", ["DAPI", "CD3"])
    tiny_qptiff(d / "b.qptiff", ["DAPI", "CD3"])
    assert QptiffSource(str(d), channel_names=["Hoechst", "T"]).channel_names == ["Hoechst", "T"]
    tiny_qptiff(d / "c.qptiff", ["DAPI", "CD3", "CD8"])
    with pytest.raises(ValueError, match="channel_names has 2 entries"):
        QptiffSource(str(d), channel_names=["Hoechst", "T"])
    tiny_qptiff(d / "c.qptiff", ["PanCK"])
    with pytest.raises(ValueError, match="no channel name is shared"):
        QptiffSource(str(d))
    with pytest.raises(FileNotFoundError):
        QptiffSource(str(tmp_path / "empty_does_not_exist"))
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="no .qptiff files"):
        QptiffSource(str(tmp_path / "empty"))


def test_files_opened_lazily(tmp_path):
    d = tmp_path / "slides"
    d.mkdir()
    for n in "abcd":
        tiny_qptiff(d / f"{n}.qptiff", ["DAPI", "CD3"])
    src = QptiffSource(str(d))
    assert not src._open  # nothing open after reading the metadata
    for n in "abcdab":
        src.read(n, "DAPI")
        assert len(src._open) <= src.MAX_OPEN
    assert list(src._open) == ["a", "b"]
    src.close()
    assert not src._open


def test_ome_tiff_folder_matches_channels_by_name(tmp_path):
    for n, chans in (("x", ["DAPI", "CD3"]), ("y", ["CD3", "DAPI"])):
        stack = np.stack([np.full((20, 30), ALL.index(c), np.uint16) for c in chans])
        tifffile.imwrite(tmp_path / f"{n}.ome.tif", stack, ome=True,
                         metadata={"axes": "CYX", "Channel": {"Name": chans}, "PhysicalSizeX": 0.65, "PhysicalSizeY": 0.65})
    src = open_source({"source": {"type": "ome_tiff", "path": str(tmp_path)}, "output": str(tmp_path)})
    assert [im.name for im in src.images] == ["x", "y"] and src.channel_names == ["DAPI", "CD3"]
    assert src.read("y", "CD3")[0, 0] == ALL.index("CD3") and src.pixel_size_um == pytest.approx(0.65)


# ---------------------------------------------------------------------------- GeoJSON rules
def test_tma_geojson_rules(tmp_path, caplog):
    g = tmp_path / "tma.geojson"
    write_fc(g, [
        square(0, 0, 10, "A-1"), square(20, 0, 10, "A-1"),        # one core in two pieces
        square(0, 20, 10, "A-2"),
        square(20, 20, 10, "A-3", isMissing=True),                 # missing core
        square(40, 0, 10, "B-1", objectType="tma_core", isMissing=False),
        square(1, 1, 3, "cell 1", objectType="cell"), square(2, 2, 3, None, objectType="detection"),
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [5, 5]}, "properties": {"name": "pt"}},
        square(0, 40, 10, None, classification={"name": "Tumor"}),
        square(20, 40, 10, None),
    ])
    with caplog.at_level(logging.INFO, "vollmilch"):
        items = dict(read_geojson_regions(str(g)))
    assert list(items) == ["A-1", "A-2", "B-1", "Tumor", "region_10"]
    assert items["A-1"].geom_type == "MultiPolygon" and items["A-1"].area == pytest.approx(200)
    assert "1 cell" in caplog.text and "1 detection" in caplog.text and "1 missing TMA core" in caplog.text
    assert "2 annotations named A-1 merged" in caplog.text


def test_tma_regions_merged_mask_and_overlap(tmp_path, caplog):
    d = tmp_path / "slides"
    d.mkdir()
    tiny_qptiff(d / "tma.qptiff", ["DAPI", "CD3"])
    write_fc(tmp_path / "tma.geojson", [square(5, 5, 10, "A-1"), square(40, 5, 10, "A-1"),
                                        square(5, 30, 20, "A-2"), square(10, 35, 8, "Tissue")])
    cfg = cfg_for(tmp_path, "{type: geojson, path: tma.geojson}")
    src = open_source(cfg)
    with caplog.at_level(logging.WARNING, "vollmilch"):
        regs = {r.sample: r for r in get_regions(cfg, src)}
    assert sorted(regs) == ["A-1", "A-2", "Tissue"]
    a1 = regs["A-1"]
    m = a1.mask()  # both pieces (11 x 11 px each: edges included), nothing between
    assert a1.bbox == (4, 16, 4, 51) and m.sum() == 2 * 121 and not m[:, 13:35].any()
    assert "A-2 and Tissue overlap" in caplog.text and "A-1" not in caplog.text


def test_several_geojsons_per_image(tmp_path, caplog):
    d = tmp_path / "slides"
    d.mkdir()
    for n in ("s1", "s2", "s3"):
        tiny_qptiff(d / f"{n}.qptiff", ["DAPI", "CD3"])
    # s1: a folder with one file per core, unnamed annotations of the same class
    write_fc(tmp_path / "roi" / "s1" / "A-1.geojson", [square(0, 0, 10, None, classification={"name": "Tumor"})])
    write_fc(tmp_path / "roi" / "s1" / "A-2.geojson", [square(20, 0, 10, None, classification={"name": "Tumor"})])
    # s2: two files in the folder that both use the name "core"; one empty file
    write_fc(tmp_path / "roi" / "s2" / "left.geojson", [square(0, 0, 10, "core")])
    write_fc(tmp_path / "roi" / "s2" / "right.geojson", [square(20, 0, 10, "core"), square(40, 0, 10, "extra")])
    write_fc(tmp_path / "roi" / "s2" / "empty.geojson", [])
    # s3: no folder -> whole image
    cfg = cfg_for(tmp_path, "{type: geojson, path: 'roi/{image}'}")
    src = open_source(cfg)
    with caplog.at_level(logging.WARNING, "vollmilch"):
        samples = [r.sample for r in get_regions(cfg, src)]
    assert samples == ["s1_A-1", "s1_A-2", "s2_left_core", "s2_right_core", "s2_extra", "s3"]
    assert "core occurs in several files" in caplog.text and "empty.geojson: no polygon" in caplog.text
    # the same as a pattern
    cfg = cfg_for(tmp_path, "{type: geojson, path: 'roi/{image}/*.geojson'}")
    assert [r.sample for r in get_regions(cfg, src)] == samples
    # pattern next to the images: s1_<core>.geojson
    for c, x in (("A-1", 0), ("B-2", 20)):
        write_fc(d / f"s1_{c}.geojson", [square(x, 0, 10, c)])
    cfg = cfg_for(tmp_path, "{type: geojson, path: 'slides/{image}_*.geojson'}")
    assert [r.sample for r in get_regions(cfg, src)] == ["s1_A-1", "s1_B-2", "s2", "s3"]
    assert guess_region_template("s1", [d], tmp_path / "data") == str(d / "{image}_*.geojson")
    assert guess_region_template("s2", [tmp_path / "roi"], tmp_path / "data") == str(tmp_path / "roi" / "{image}" / "*.geojson")
    assert guess_region_template("zz", [d], tmp_path / "data") == str(tmp_path / "data" / "{image}.geojson")
    # label masks stay one file per image
    cfg = cfg_for(tmp_path, "{type: label_image, path: 'roi/{image}'}")
    with pytest.raises(ValueError, match="one mask file per image"):
        get_regions(cfg, src)


def test_single_image_missing_geojson_raises(tmp_path):
    tiny_qptiff(tmp_path / "one.qptiff", ["DAPI", "CD3"])
    cfg = cfg_for(tmp_path, "{type: geojson, path: 'none_*.geojson'}", "{type: qptiff, path: one.qptiff}")
    with pytest.raises(FileNotFoundError):
        get_regions(cfg, open_source(cfg))


# ---------------------------------------------------------------------------- end to end
def test_two_slides_segment_and_export(tmp_path):
    from vollmilch.export import export_gates
    from vollmilch.pipeline import load_cells, run_segmentation

    d = tmp_path / "slides"
    d.mkdir()
    ms.make_qptiff(d / "slideA.qptiff", seed=0, geojson_name="slideA.geojson")
    ms.make_qptiff(d / "slideB.qptiff", seed=3, geojson_name="slideB.geojson")
    cfg = cfg_for(tmp_path, "{type: geojson, path: 'slides/{image}.geojson', include: [Biopsy_A]}",
                  extra="segmentation: {backend: watershed, mode: expand}\nthumbnails: {max_per_sample: 50}\n")
    src = open_source(cfg)
    assert [r.sample for r in get_regions(cfg, src)] == ["slideA_Biopsy_A", "slideB_Biopsy_A"]
    run_segmentation(cfg)
    df = load_cells(cfg)
    assert set(df["sample"]) == {"slideA_Biopsy_A", "slideB_Biopsy_A"}
    assert set(df["image"]) == {"slideA", "slideB"} and (df.groupby("sample").size() > 100).all()
    meta = json.loads((cfg.sample_dir("slideB_Biopsy_A") / "meta.json").read_text())
    assert meta["image_path"] == str(d / "slideB.qptiff")
    gates = {"format": "vollmilch-gates", "populations": []}
    (tmp_path / "g.json").write_text(json.dumps(gates))
    out = export_gates(cfg, tmp_path / "g.json")
    for im in ("slideA", "slideB"):
        cells = json.loads((out / f"{im}_cells.geojson").read_text())["features"]
        assert len(cells) == (df["image"] == im).sum()


def test_wizard_folder_of_qptiffs(tmp_path):
    from vollmilch.wizard import ScriptedPrompter, run_wizard

    data = tmp_path / "data"
    data.mkdir()
    for n in ("s1", "s2"):
        tiny_qptiff(data / f"{n}.qptiff", ["DAPI", "CD3", "CD8"], shape=(200, 200))
    write_fc(data / "s1" / "A-1.geojson", [square(10, 10, 50, "A-1")])
    write_fc(data / "s1" / "A-2.geojson", [square(100, 10, 50, "A-2")])
    ui = ScriptedPrompter({"Harmony batch": "none"})
    ans = run_wizard(tmp_path / "config.yaml", ui, cwd=tmp_path)
    assert ans["type"] == "qptiff" and ans["path"] == "data"
    assert ans["regions"] == "geojson" and ans["regions_path"] == "data/{image}/*.geojson"
    assert any("2 region(s) in image s1: A-1, A-2" in m for m in ui.log)
    cfg = load_config(tmp_path / "config.yaml")
    assert [r.sample for r in get_regions(cfg, open_source(cfg))] == ["s1_A-1", "s1_A-2", "s2"]


# ---------------------------------------------------------------------------- multi-image OME-TIFF
def write_multi_ometiff(path, rois, px=0.5, macro=True):
    """OME-TIFF with several <Image>s as from MCD Viewer / bfconvert: rois = [(name, stack, channels)],
    plus an RGB macro image after the first ROI."""
    with tifffile.TiffWriter(path, ome=True) as tw:
        for k, (name, st, chans) in enumerate(rois):
            md = {"axes": "CYX", "Channel": {"Name": chans}, "PhysicalSizeX": px, "PhysicalSizeY": px}
            if name:
                md["Name"] = name
            tw.write(st, photometric="minisblack", metadata=md)
            if k == 0 and macro:
                tw.write(np.zeros((30, 40, 3), np.uint8), photometric="rgb", metadata={"axes": "YXS", "Name": "macro"})


def test_multi_image_ome_tiff(tmp_path, caplog):
    from vollmilch.sources import OmeTiffSource

    a = np.stack([np.full((50, 60), ALL.index(c), np.uint16) for c in ["DAPI", "CD3", "CD8"]])
    b = np.stack([np.full((40, 70), 10 + ALL.index(c), np.uint16) for c in ["CD8", "DAPI", "CD3"]])
    write_multi_ometiff(tmp_path / "mcd.ome.tif", [("ROI 001", a, ["DAPI", "CD3", "CD8"]), ("ROI 002", b, ["CD8", "DAPI", "CD3"])])
    with caplog.at_level(logging.INFO, "vollmilch"):
        src = OmeTiffSource(str(tmp_path / "mcd.ome.tif"))
    # one image per ROI, named after the OME image names; the macro is skipped; names per <Image>
    assert [(im.name, im.series, im.height, im.width) for im in src.images] == [
        ("mcd_ROI_001", 0, 50, 60), ("mcd_ROI_002", 2, 40, 70)]
    assert src.channel_names == ["DAPI", "CD3", "CD8"] and src.pixel_size_um == pytest.approx(0.5)
    assert "series 1 (macro" in caplog.text
    assert src.read("mcd_ROI_002", "CD3")[0, 0] == 10 + ALL.index("CD3")
    assert src.read("mcd_ROI_001", "CD8")[0, 0] == ALL.index("CD8")
    # without names (or with duplicates): <file>_s<series>
    write_multi_ometiff(tmp_path / "x.ome.tif", [("", a, ["DAPI", "CD3", "CD8"]), ("", a, ["DAPI", "CD3", "CD8"])], macro=False)
    write_multi_ometiff(tmp_path / "y.ome.tif", [("R", a, ["DAPI", "CD3", "CD8"]), ("R", a, ["DAPI", "CD3", "CD8"])], macro=False)
    with tifffile.TiffFile(tmp_path / "x.ome.tif") as tf:  # tifffile names them Image0, ...: remove the names
        xml, arrs = re.sub(r' Name="Image\d+"', "", tf.ome_metadata), [s.asarray() for s in tf.series]
    with tifffile.TiffWriter(tmp_path / "x.ome.tif") as tw:
        for k, arr in enumerate(arrs):
            tw.write(arr, photometric="minisblack", description=xml if k == 0 else None, metadata=None)
    for f in ("x", "y"):
        assert [im.name for im in OmeTiffSource(str(tmp_path / f"{f}.ome.tif")).images] == [f"{f}_s0", f"{f}_s1"]
    # a single-image OME-TIFF keeps its plain name
    tifffile.imwrite(tmp_path / "one.ome.tif", a, ome=True, metadata={"axes": "CYX", "Channel": {"Name": ["DAPI", "CD3", "CD8"]},
                                                                     "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5})
    assert [im.name for im in OmeTiffSource(str(tmp_path / "one.ome.tif")).images] == ["one"]


def test_multi_image_ome_tiff_segment(tmp_path):
    from vollmilch.pipeline import load_cells, run_segmentation

    ms.make_qptiff(tmp_path / "slide.qptiff")
    with tifffile.TiffFile(tmp_path / "slide.qptiff") as tf:
        st = tf.series[0].asarray()
    chans = list(ms.CHANNELS)
    roi_a, roi_b = st[:, 450:1050, 300:1000], st[:, 450:1050, 1550:2250]
    write_multi_ometiff(tmp_path / "rois.ome.tif", [("A", roi_a, chans), ("B", roi_b[::-1], chans[::-1])], px=0.4977)
    (tmp_path / "config.yaml").write_text(
        "project: m\noutput: out\nsource: {type: ome_tiff, path: rois.ome.tif}\nregions: {type: none}\n"
        "segmentation: {backend: watershed, mode: expand}\nthumbnails: {max_per_sample: 50}\n")
    cfg = load_config(tmp_path / "config.yaml")
    run_segmentation(cfg)
    df = load_cells(cfg)
    assert set(df["sample"]) == {"rois_A", "rois_B"} and (df.groupby("sample").size() > 100).all()
    meta = json.loads((cfg.sample_dir("rois_B") / "meta.json").read_text())
    assert meta["image_series"] == 2 and meta["image_path"] == str(tmp_path / "rois.ome.tif")
    # ROI B (channels stored in reverse order) measures the same as the same pixels in a file of their own
    tifffile.imwrite(tmp_path / "b.ome.tif", roi_b, ome=True, metadata={"axes": "CYX", "Channel": {"Name": chans},
                                                                       "PhysicalSizeX": 0.4977, "PhysicalSizeY": 0.4977})
    (tmp_path / "b.yaml").write_text((tmp_path / "config.yaml").read_text().replace("rois.ome.tif", "b.ome.tif").replace("out\n", "out_b\n"))
    cfg_b = load_config(tmp_path / "b.yaml")
    run_segmentation(cfg_b)
    single = load_cells(cfg_b)
    both = df[df["sample"] == "rois_B"]
    assert len(both) == len(single) and np.allclose(both["CD3:cell:mean"].to_numpy(), single["CD3:cell:mean"].to_numpy())
