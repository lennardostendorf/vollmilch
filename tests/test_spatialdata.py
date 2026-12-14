"""SpatialData export: the cell table annotates the masks (instance ids = label values), every
element sits in its image's µm coordinate system at the right offset, Leiden resolutions and
populations reach obs, and the images are linked (re-attached by read_spatialdata, also after the
project folder moved), copied as crops or whole pyramids, or left out."""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import tifffile

pytest.importorskip("spatialdata")
pytest.importorskip("scanpy")

sys.path.insert(0, str(Path(__file__).parent))
import make_synthetic as ms  # noqa: E402
from test_multi import write_multi_ometiff  # noqa: E402
from test_omezarr import write_ngff  # noqa: E402

from vollmilch.config import load_config  # noqa: E402

PX = 0.4977
GATES = {"format": "vollmilch-gates", "populations": [
    {"id": "g1", "name": "CD3+", "parent": None, "x": "CD3:cell:mean", "y": "CD20:cell:mean", "type": "rect",
     "x0": float(np.arcsinh(300 / 5)), "x1": None, "y0": None, "y1": None, "color": "#ff0000"}]}


def _project(root: Path):
    from vollmilch.embed import run_embedding
    from vollmilch.pipeline import load_cells, run_segmentation

    root.mkdir(parents=True, exist_ok=True)
    ms.make_qptiff(root / "slide.qptiff")
    (root / "config.yaml").write_text(
        "project: s\noutput: out\nsource: {type: qptiff, path: slide.qptiff}\n"
        "regions: {type: geojson, path: outlines.geojson}\n"
        "segmentation: {backend: watershed, mode: expand}\nthumbnails: {max_per_sample: 20}\n"
        "embedding: {batch_key: sample, leiden_resolution: [0.5, 1.0]}\n")
    cfg = load_config(root / "config.yaml")
    run_segmentation(cfg)
    run_embedding(cfg, load_cells(cfg))
    (root / "gates.json").write_text(json.dumps(GATES))
    return cfg


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    return _project(tmp_path_factory.mktemp("sd") / "proj")


def _level0(el):
    import xarray as xr
    from spatialdata import get_pyramid_levels

    return get_pyramid_levels(el, n=0) if isinstance(el, xr.DataTree) else el


def _labels_array(el):
    return np.asarray(_level0(el).data)


def _image_array(el):
    return _level0(el)


def test_link_export(project):
    import spatialdata as sd
    from spatialdata.transformations import get_transformation

    import vollmilch
    from vollmilch.pipeline import load_cells
    from vollmilch.sources import open_source
    from vollmilch.spatial import to_spatialdata

    cfg = project
    df = load_cells(cfg)
    store = to_spatialdata(cfg, gates_path=cfg.out.parent / "gates.json")
    assert store == (cfg.out / f"{time.strftime('%y%m%d')}_spatialdata.zarr").resolve()
    s = sd.read_zarr(store)
    assert not s.images  # link: no pixels in the store
    assert set(s.labels) == {"Biopsy_A_cells", "Biopsy_A_nuclei", "Biopsy_B_cells", "Biopsy_B_nuclei"}
    assert set(s.shapes) == {"slide_regions"} and list(s.shapes["slide_regions"].index) == ["Biopsy_A", "Biopsy_B"]
    t = s.tables["cells"]
    assert t.n_obs == len(df) and list(t.var_names) == ms.CHANNELS
    assert {"leiden_harmony_0.5_all", "leiden_harmony_1.0_all",
            "population", "gate_CD3pos", "sample", "nucleus_area_um2"} <= set(t.obs.columns)
    assert "leiden_1.0_all" not in t.obs.columns  # with Harmony only the corrected clusters
    cats = list(t.obs["leiden_harmony_1.0_all"].cat.categories)
    assert cats == [str(i) for i in range(len(cats))]  # numeric order, not 0, 1, 10, ...
    assert {"spatial", "X_umap_all_harmony"} <= set(t.obsm) and "X_umap_all" not in t.obsm
    assert np.allclose(t.layers["asinh"], np.arcsinh(t.X / t.var["cofactor"].to_numpy()), atol=1e-5)
    # further measures as layers (default without `measures`: nucleus mean); no nucleus: 0
    assert {"nucleus_mean", "nucleus_mean_asinh"} <= set(t.layers) and t.uns["vollmilch"]["measures"] == ["nucleus_mean"]
    k = list(t.var_names).index("CD3")
    assert np.allclose(t.layers["nucleus_mean"][:, k], np.nan_to_num(df["CD3:nucleus:mean"]), rtol=1e-5)
    assert (t.obs["population"] == "CD3+").sum() == (df["CD3:cell:mean"] >= 300).sum()
    attrs = t.uns["spatialdata_attrs"]
    assert attrs["region_key"] == "region" and attrs["instance_key"] == "object_id"
    # instance ids are the label values of each sample's mask
    for smp in ("Biopsy_A", "Biopsy_B"):
        lab = _labels_array(s.labels[f"{smp}_cells"])
        ids = set(np.unique(lab)) - {0}
        assert set(t.obs.loc[t.obs["region"] == f"{smp}_cells", "object_id"]) == ids
        # pixel (0, 0) of the mask -> bbox offset x pixel size, in the image's µm coordinate system
        meta = json.loads((cfg.sample_dir(smp) / "meta.json").read_text())
        y0, _, x0, _ = meta["bbox"]
        tr = get_transformation(s.labels[f"{smp}_cells"], to_coordinate_system="slide")
        pt = tr.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")) @ np.array([0, 0, 1])
        assert np.allclose(pt[:2], [x0 * PX, y0 * PX], rtol=1e-3)
        # a cell's centroid (µm) lies on its own mask
        row = t.obs[t.obs["region"] == f"{smp}_cells"].iloc[0]
        xy = t.obsm["spatial"][t.obs_names.get_loc(row.name)]
        assert lab[int(xy[1] / PX - y0), int(xy[0] / PX - x0)] == row["object_id"]
    vm = s.attrs["vollmilch"]
    assert vm["images"] == "link" and vm["source"]["type"] == "qptiff"
    assert vm["coordinate_systems"]["slide"]["image"] == "slide"

    # read_spatialdata attaches the slide lazily, aligned with the masks
    s2 = vollmilch.read_spatialdata(store)
    img = _image_array(s2.images["slide"])
    assert list(img.coords["c"].values) == ms.CHANNELS
    src = open_source(cfg)
    assert np.array_equal(np.asarray(img.sel(c="CD3").data[400:460, 600:700]), src.read("slide", "CD3", (400, 460, 600, 700)))
    assert not vollmilch.read_spatialdata(store, images=False).images

    with pytest.raises(FileExistsError):
        to_spatialdata(cfg)


def test_link_survives_moving_the_project(project, tmp_path, caplog):
    import logging

    import vollmilch
    from vollmilch.spatial import to_spatialdata

    root = project.out.parent
    to_spatialdata(project, out_path=root / "out" / "moved.zarr", overwrite=True)
    dst = tmp_path / "elsewhere"
    shutil.copytree(root, dst, ignore=shutil.ignore_patterns("samples", "qc", "embeddings", "*spatialdata.zarr"))
    with caplog.at_level(logging.INFO, "vollmilch"):
        s = vollmilch.read_spatialdata(dst / "out" / "moved.zarr")
    assert "slide" in s.images and f"linking images from {dst / 'slide.qptiff'}" in caplog.text  # relative path
    (dst / "slide.qptiff").unlink()
    caplog.clear()
    with caplog.at_level(logging.INFO, "vollmilch"):
        s = vollmilch.read_spatialdata(dst / "out" / "moved.zarr")
    # back to the absolute path (the original project still exists)
    assert "slide" in s.images and f"linking images from {root / 'slide.qptiff'}" in caplog.text


def test_crops_full_none(project):
    import spatialdata as sd
    import xarray as xr

    import vollmilch
    from vollmilch.sources import open_source
    from vollmilch.spatial import to_spatialdata

    cfg = project
    src = open_source(cfg)
    st = to_spatialdata(cfg, out_path=cfg.out / "crops.zarr", images="crops", overwrite=True)
    s = sd.read_zarr(st)
    assert set(s.images) == {"Biopsy_A_image", "Biopsy_B_image"}
    meta = json.loads((cfg.sample_dir("Biopsy_B") / "meta.json").read_text())
    y0, y1, x0, x1 = meta["bbox"]
    crop = _image_array(s.images["Biopsy_B_image"])
    assert crop.shape == (len(ms.CHANNELS), y1 - y0, x1 - x0)
    assert np.array_equal(np.asarray(crop.sel(c="PanCK").data), src.read("slide", "PanCK", (y0, y1, x0, x1)))
    # crops plus the linked whole slide
    assert set(vollmilch.read_spatialdata(st).images) == {"Biopsy_A_image", "Biopsy_B_image", "slide"}

    st = to_spatialdata(cfg, out_path=cfg.out / "full.zarr", images="full", overwrite=True)
    s = sd.read_zarr(st)
    assert set(s.images) == {"slide"} and isinstance(s.images["slide"], xr.DataTree)
    assert len(s.images["slide"].children) >= 2  # pyramid
    full = _image_array(s.images["slide"])
    assert np.array_equal(np.asarray(full.sel(c="DAPI").data[700:800, 1800:1900]), src.read("slide", "DAPI", (700, 800, 1800, 1900)))

    st = to_spatialdata(cfg, out_path=cfg.out / "none.zarr", images="none", overwrite=True)
    s = vollmilch.read_spatialdata(st)
    assert not s.images and "source" not in s.attrs["vollmilch"]


@pytest.mark.parametrize("kind", ["ome_zarr", "multi_ome_tiff"])
def test_other_sources_relink(tmp_path, kind):
    """OME-Zarr and a multi-image OME-TIFF (series 2 = ROI B) export and re-link to the right image."""
    import vollmilch
    from vollmilch.pipeline import run_segmentation
    from vollmilch.spatial import to_spatialdata

    ms.make_qptiff(tmp_path / "slide.qptiff")
    with tifffile.TiffFile(tmp_path / "slide.qptiff") as tf:
        st = tf.series[0].asarray()
    chans = list(ms.CHANNELS)
    a, b = st[:, 500:800, 450:800], st[:, 600:900, 1700:2000]
    if kind == "ome_zarr":
        write_ngff(tmp_path / "roi.ome.zarr", b, names=chans, px=PX)
        path, img = "roi.ome.zarr", "roi"
    else:
        write_multi_ometiff(tmp_path / "rois.ome.tif", [("A", a, chans), ("B", b, chans)], px=PX)
        path, img = "rois.ome.tif", "rois_B"
    t = "ome_zarr" if kind == "ome_zarr" else "ome_tiff"
    (tmp_path / "c.yaml").write_text(
        f"project: o\noutput: out\nsource: {{type: {t}, path: {path}}}\nregions: {{type: none}}\n"
        "segmentation: {backend: watershed, mode: expand}\nthumbnails: {max_per_sample: 10}\n")
    cfg = load_config(tmp_path / "c.yaml")
    run_segmentation(cfg)
    s = vollmilch.read_spatialdata(to_spatialdata(cfg))
    el = _image_array(s.images[img])
    assert el.shape == b.shape
    assert np.array_equal(np.asarray(el.sel(c="CD20").data), b[chans.index("CD20")])
    if kind == "multi_ome_tiff":
        assert s.attrs["vollmilch"]["coordinate_systems"]["rois_B"]["series"] == 2
        assert {"rois_A_cells", "rois_B_cells"} <= set(s.labels)
