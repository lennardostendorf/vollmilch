"""Pixel clusters (vollmilch pixels): SOM + Leiden, labelling, tables, background-subtracted images."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).parent))
import make_synthetic as ms  # noqa: E402

from vollmilch.config import load_config  # noqa: E402
from vollmilch.pixels import cluster_nodes, merge_empty, nearest, run_pixels, train_som  # noqa: E402

FAST = "pixels: {som: [15, 15], iterations: 8, train_pixels: 40000}\n"


def test_som_recovers_blobs():
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(0)
    centers, truth = rng.random((5, 8)), rng.integers(0, 5, 20000)
    X = np.clip(centers[truth] + rng.normal(0, 0.05, (20000, 8)), 0, 1).astype(np.float32)
    W = train_som(X, (15, 15), 10, seed=0)
    nc = merge_empty(cluster_nodes(W, 15, 0.5, seed=0), np.bincount(nearest(X, W)[0], minlength=len(W)), W)
    assert adjusted_rand_score(truth, nc[nearest(X, W)[0]]) > 0.95
    assert np.array_equal(W, train_som(X, (15, 15), 10, seed=0))  # deterministic


def test_merge_empty():
    W = np.array([[0.0], [0.1], [1.0], [1.1]], np.float32)
    nc = np.array([0, 0, 1, 2])            # cluster 2 = node 3 only, which no pixel uses
    hits = np.array([5, 5, 3, 0])
    out = merge_empty(nc, hits, W)
    assert out.tolist() == [1, 1, 2, 2]  # node 3 joins its nearest used node's cluster; 1 = most pixels


def _manifest(html: str) -> dict:
    return json.loads(re.search(r'<script id="manifest" type="application/json">(.*?)</script>', html, re.S).group(1))


@pytest.fixture(scope="module")
def slide(tmp_path_factory):
    d = tmp_path_factory.mktemp("px")
    ms.make_qptiff(d / "slide.qptiff")
    return d


def test_pixels_synthetic(slide):
    p = slide / "config.yaml"
    p.write_text("project: px\noutput: out\nsource: {type: qptiff, path: slide.qptiff}\n"
                 "regions: {type: geojson, path: outlines.geojson}\n" + FAST)
    cfg = load_config(p)
    m = _manifest(run_pixels(cfg).read_text())
    out = cfg.out / "pixels"
    t = pd.read_csv(out / "clusters.csv").set_index("cluster")
    sc = t[[f"{c}:scaled" for c in ms.CHANNELS]].rename(columns=lambda c: c.split(":")[0])
    for pair in (("CD45", "CD3"), ("CD45", "CD20"), ("PanCK", "NaKATP")):  # cell-type membranes as clusters
        assert ((sc[pair[0]] > 0.25) & (sc[pair[1]] > 0.25)).any(), pair
    assert (sc["CD68"] > 0.3).any()
    # labels: 0 outside the region, clusters inside; abundance per sample sums to 100 %
    from vollmilch.regions import get_regions
    from vollmilch.sources import open_source

    r = get_regions(cfg, open_source(cfg))[0]
    lab = tifffile.imread(out / "labels" / f"{r.sample}.tif")
    assert lab.shape == r.shape and (lab[~r.mask()] == 0).all() and (lab[r.mask()] > 0).mean() > 0.99
    ab = pd.read_csv(out / "abundance.csv")
    assert np.allclose(ab.groupby("sample")["pct"].sum(), 100, atol=0.01)
    nb = pd.read_csv(out / "neighbors.csv")
    pairs = nb.set_index(["cluster", "neighbor"])["pairs"]
    assert all(pairs[(a, b)] == pairs[(b, a)] for a, b in pairs.index)
    assert len(m["clusters"]) == len(t) and not m["subtracted"] and m["clip"] == [50.0, 99.95]
    # reusing the saved model labels identically
    run_pixels(cfg)
    assert np.array_equal(lab, tifffile.imread(out / "labels" / f"{r.sample}.tif"))


def test_pixels_background_subtracted(slide):
    with tifffile.TiffFile(slide / "slide.qptiff") as tf:
        a = np.stack([pg.asarray() for pg in tf.series[0].pages[:len(ms.CHANNELS)]]).astype(np.int32)
    a = np.clip(a - 200, 0, None).astype(np.uint16)  # background set to 0, as in MELC
    tifffile.imwrite(slide / "sub.ome.tif", a, ome=True, photometric="minisblack",
                     metadata={"axes": "CYX", "Channel": {"Name": ms.CHANNELS}, "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5})
    p = slide / "config_sub.yaml"
    p.write_text("project: sub\noutput: out_sub\nsource: {type: ome_tiff, path: sub.ome.tif}\nregions: {type: none}\n" + FAST)
    cfg = load_config(p)
    m = _manifest(run_pixels(cfg).read_text())
    assert m["subtracted"] and m["clip"] == [0.0, 99.95]
    lab = tifffile.imread(cfg.out / "pixels" / "labels" / "sub.tif")
    empty = (a == 0).all(0)
    assert (lab[empty] == 0).all() and (lab[~empty] > 0).all()
