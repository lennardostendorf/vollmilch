"""Spot detection: planted spots are found and assigned to the right nucleus, windows do not
change the result, background-subtracted images work, and the pipeline carries the spot
features into the cell table, the viewer, the QuPath export and the gates."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
import make_synthetic as ms  # noqa: E402

from vollmilch.spots import cell_features, detect_spots, noise_threshold  # noqa: E402

SC = {"sigma_px": 1.0, "background_um": 4.0, "threshold": "auto", "k": 5.0, "min_distance_px": 2,
      "integ_radius_um": 1.5, "area_radius_um": 2.5, "depth_cap_um": 4.0}
PX = 0.5


def plant(shape, nuc, rng, frac=0.5, n_out=40, amp=1500.0, haze=True):
    """Spot image: one spot in `frac` of the nuclei (>= 2 px inside the edge), n_out spots outside."""
    H, W = shape
    img = np.zeros(shape, np.float32)
    inner = ndi.binary_erosion(nuc > 0, iterations=2) & (nuc > 0)
    ids = np.unique(nuc[nuc > 0])
    pos = rng.choice(ids, int(frac * len(ids)), replace=False)
    pts, owner = [], []
    for k in pos:
        yy, xx = np.nonzero(inner & (nuc == k))
        if not len(yy):
            continue
        j = rng.integers(len(yy))
        pts.append((yy[j], xx[j]))
        owner.append(k)
    bg = np.argwhere(ndi.binary_dilation(nuc > 0, iterations=6) == 0)
    for j in rng.choice(len(bg), n_out, replace=False):
        pts.append(tuple(bg[j]))
        owner.append(0)
    for y, x in pts:
        img[y, x] += amp
    img = ndi.gaussian_filter(img, 1.2) * (2 * np.pi * 1.2 ** 2)
    if haze:  # broad bright patches the top-hat must remove
        yy, xx = np.mgrid[:H, :W]
        img += 400 * np.exp(-(((yy - H / 3) ** 2 + (xx - W / 2) ** 2) / (2 * 60 ** 2)))
    img = rng.poisson(img + 100).astype(np.float32)
    return img, np.array(pts), np.array(owner), set(int(k) for k in ids) - set(int(k) for k in pos)


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(11)
    m = np.ones((400, 400), bool)
    cs = ms.centers_in(m, 420, 16, rng)
    _, nuc, cell, _ = ms.paint(m.shape, cs, rng)
    img, pts, owner, neg = plant(m.shape, nuc, rng)
    return img, nuc, cell, pts, owner, neg


def test_planted_spots_found_and_assigned(scene):
    img, nuc, _, pts, owner, neg = scene
    spots, tmax, info = detect_spots(img, nuc, np.ones(img.shape, bool), PX, SC)
    assert np.isfinite(info["threshold"])
    f = cell_features(spots, tmax, int(nuc.max()), "FISH").set_index(np.arange(1, nuc.max() + 1))
    pos = [k for k in owner if k > 0]
    hit = (f.loc[pos, "spots:FISH:count"] >= 1).mean()
    false = (f.loc[sorted(neg), "spots:FISH:count"] >= 1).mean()
    assert hit > 0.95, hit
    assert false < 0.03, false
    # outside spots stay outside (no dilation of the masks)
    out = pts[owner == 0]
    d = np.hypot(*(spots[["y", "x"]].to_numpy()[:, None, :] - out[None]).transpose(2, 0, 1))
    near = d.min(1) <= 2
    assert (spots["object_id"].to_numpy()[near] == 0).all() and near.sum() >= 0.9 * len(out)
    # depth: inside spots positive, outside negative
    assert (spots.loc[spots.object_id > 0, "depth_um"] > 0).all()
    assert (spots.loc[spots.object_id == 0, "depth_um"] < 0).all()
    # top spot features are those of the brightest spot; cells without a spot have 0
    assert (f.loc[sorted(neg), "spots:FISH:top_integ"] == 0).mean() > 0.97
    assert (f["spots:FISH:tophat_max"] >= 0).all()


def test_windows_do_not_change_spots(scene):
    img, nuc, _, *_ = scene
    tissue = np.ones(img.shape, bool)
    a, _, ia = detect_spots(img, nuc, tissue, PX, {**SC, "threshold": 300.0}, core=2048)
    b, _, ib = detect_spots(img, nuc, tissue, PX, {**SC, "threshold": 300.0}, core=90)
    key = lambda s: sorted(zip(s["y"], s["x"]))  # noqa: E731
    assert key(a) == key(b) and len(a) > 100
    pd.testing.assert_frame_equal(a.sort_values(["y", "x"]).reset_index(drop=True),
                                  b.sort_values(["y", "x"]).reset_index(drop=True))


def test_background_subtracted_threshold(scene):
    img, nuc, _, pts, owner, neg = scene
    sub = np.where(img > 260, img - 260, 0).astype(np.float32)  # background set to exactly 0
    assert (sub == 0).mean() > 0.8
    spots, tmax, info = detect_spots(sub, nuc, np.ones(img.shape, bool), PX, SC)
    assert "positive" in info["method"] and np.isfinite(info["threshold"]) and info["threshold"] > 0
    f = cell_features(spots, tmax, int(nuc.max()), "X").set_index(np.arange(1, nuc.max() + 1))
    assert (f.loc[[k for k in owner if k > 0], "spots:X:count"] >= 1).mean() > 0.9
    assert (f.loc[sorted(neg), "spots:X:count"] >= 1).mean() < 0.05


def test_noise_threshold_degenerate():
    thr, info = noise_threshold(np.zeros(1000), 5)
    assert thr == np.inf and info["method"] == "no signal"
    thr, _ = noise_threshold(np.r_[np.zeros(900), np.full(100, 7.0)], 5)  # quantised: MAD 0
    assert np.isfinite(thr) and thr > 7


def test_pipeline_report_export(tmp_path, scene):
    """segment -> cells.parquet spot columns, spots.parquet, summary, QC, thumbnails with spot rings;
    report shows a 'Spots: FISH' group; to_csv/to_qupath apply a gate on spot count and writes spots GeoJSON."""
    from vollmilch.config import load_config
    from vollmilch.export import to_csv, to_qupath
    from vollmilch.pipeline import load_cells, run_segmentation
    from vollmilch.report import build_report

    img, nuc, _, pts, owner, neg = scene
    rng = np.random.default_rng(2)
    dapi = np.where(nuc > 0, 3000, 0) + rng.poisson(80, nuc.shape)
    stack = np.stack([ndi.gaussian_filter(dapi.astype(np.float32), 1), img]).clip(0, 65535).astype(np.uint16)
    tifffile.imwrite(tmp_path / "img.ome.tif", stack, ome=True,
                     metadata={"axes": "CYX", "Channel": {"Name": ["DAPI", "FISH"]}, "PhysicalSizeX": PX, "PhysicalSizeY": PX})
    (tmp_path / "config.yaml").write_text(
        "project: spots\noutput: out\nsource: {type: ome_tiff, path: img.ome.tif}\nregions: {type: none}\n"
        "segmentation: {backend: watershed, mode: nuclei, diameter_um: 6}\n"
        "thumbnails: {channels: [DAPI, FISH], max_per_sample: 400}\n"
        "spots: {channels: [FISH]}\n")
    cfg = load_config(tmp_path / "config.yaml")
    run_segmentation(cfg)
    df = load_cells(cfg)
    for c in ("count", "sum_integ", "top_integ", "top_peak", "top_area", "top_depth", "tophat_max"):
        assert f"spots:FISH:{c}" in df.columns
    sd = cfg.sample_dir("img")
    sp = pd.read_parquet(sd / "spots.parquet")
    assert set(sp.columns) >= {"channel", "x_px", "y_px", "integ", "object_id"} and len(sp) > 100
    assert abs((df["spots:FISH:count"] >= 1).mean() - 0.5) < 0.15  # about half of the nuclei carry a spot
    meta = json.loads((sd / "meta.json").read_text())
    s = meta["spots"]["FISH"]
    assert s["n_spots"] == len(sp) and s["pct_chance"] is not None and 0 < s["pct_chance"] < 15
    assert (cfg.out / "spots" / "summary.csv").exists()
    assert (cfg.out / "qc" / "img_spots_FISH.png").exists()
    assert (np.load(sd / "thumbs.npz")["outlines"] & 4).any()
    # counts per cell agree with the spot table
    n_tab = sp[sp.object_id > 0].groupby("object_id").size()
    got = df.set_index("object_id")["spots:FISH:count"]
    assert (got.loc[n_tab.index] == n_tab).all()

    html = build_report(cfg).read_text()
    assert "Spots: FISH" in html and '"spots": true' in html

    gates = {"format": "vollmilch-gates", "populations": [
        {"id": "g1", "name": "FISH+", "parent": None, "x": "spots:FISH:count", "y": "spots:FISH:top_integ",
         "type": "rect", "x0": 0.5, "x1": None, "y0": None, "y1": None, "color": "#ff8800"}]}
    gp = tmp_path / "g.json"
    gp.write_text(json.dumps(gates))
    out = to_qupath(cfg, gp, spots=True)
    assert to_csv(cfg, gp) == out
    cls = pd.read_csv(out / "classes.csv")
    assert (cls["population"] == "FISH+").sum() == (df["spots:FISH:count"] >= 1).sum()
    geo = json.loads((out / "img_spots.geojson").read_text())
    assert len(geo["features"]) == len(sp)
    cells = json.loads((out / "img_cells.geojson").read_text())
    assert "FISH spots: count" in cells["features"][0]["properties"]["measurements"]
    # the same from the command line; `vollmilch export` is gone (now to_qupath + to_csv)
    from vollmilch.cli import main

    cli = tmp_path / "cli"
    main(["to_qupath", str(tmp_path / "config.yaml"), str(gp), "--spots", "-o", str(cli)])
    main(["to_csv", str(tmp_path / "config.yaml"), str(gp), "-o", str(cli)])
    assert sorted(f.name for f in cli.iterdir()) == sorted(f.name for f in out.iterdir())
    for f in cli.iterdir():
        assert f.read_bytes() == (out / f.name).read_bytes(), f.name
    with pytest.raises(SystemExit):
        main(["export", str(tmp_path / "config.yaml"), str(gp)])

    # spots switched off: a rerun removes the spot table and columns
    (tmp_path / "config.yaml").write_text((tmp_path / "config.yaml").read_text().replace("spots: {channels: [FISH]}\n", ""))
    cfg = load_config(tmp_path / "config.yaml")
    from vollmilch.pipeline import run_extraction

    run_extraction(cfg)  # the spots settings changed: extracted again without --force
    assert not (sd / "spots.parquet").exists()
    assert not any(c.startswith("spots:") for c in load_cells(cfg).columns)
