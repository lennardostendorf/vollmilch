"""segmentation.mode grid: squares of grid_px aligned to the image origin and clipped to the region,
the tissue filter (background-subtracted and Otsu), grid features and binned thumbnails, the config
rules, the wizard, and the pipeline from segment to report and QuPath export without Cellpose."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).parent))
import make_synthetic as ms  # noqa: E402

from vollmilch.config import load_config  # noqa: E402
from vollmilch.features import extract_features  # noqa: E402
from vollmilch.regions import Region  # noqa: E402
from vollmilch.segmentation import grid_region, grid_squares  # noqa: E402


class FakeSource:
    """In-memory source: one image, channels from a dict of 2-D arrays."""

    def __init__(self, chans: dict, px=0.5):
        self.chans = chans
        self.channel_names = list(chans)
        self.pixel_size_um = px
        H, W = next(iter(chans.values())).shape
        self.info = SimpleNamespace(height=H, width=W, name="img", path="img.tif", series=None)

    def image(self, name):
        return self.info

    def channel_index(self, c):
        return self.channel_names.index(c)

    def read(self, image, ch, bbox=None):
        a = self.chans[ch if isinstance(ch, str) else self.channel_names[ch]]
        if bbox is None:
            return a
        y0, y1, x0, x1 = bbox
        return a[y0:y1, x0:x1]


def make_cfg(tmp_path, seg="", extra="", src="{type: png_folder, path: ., pixel_size_um: 0.5}"):
    p = tmp_path / "config.yaml"
    p.write_text(f"project: t\noutput: out\nsource: {src}\nregions: {{type: none}}\n"
                 f"segmentation: {{mode: grid, nuclear_channel: DAPI{seg}}}\n{extra}")
    return load_config(p)


def test_squares_aligned_to_image_origin():
    # bbox starts inside square (1, 2) of a 10 px grid; image 45 x 58 px
    raw, r0, c0, nr, nc, area = grid_squares((13, 41, 25, 58), (45, 58), 10)
    assert (r0, c0, nr, nc) == (1, 2, 4, 4)
    assert raw.shape == (28, 33)
    assert raw[0, 0] == 1 and raw[0, 5] == 2 and raw[7, 0] == nc + 1  # y 20 starts square row 2
    assert raw[-1, -1] == nr * nc
    # areas: full squares 100, the last column is 8 px wide (image width 58), last row 5 px (height 45)
    a = area.reshape(nr, nc)
    assert a[0, 0] == 100 and a[0, -1] == 80 and a[-1, 0] == 50 and a[-1, -1] == 40


def test_grid_region_clips_and_filters(tmp_path):
    H, W = 120, 160
    dapi = np.zeros((H, W), np.uint16)
    dapi[:, :80] = 1000  # left half tissue (every pixel stained), right half empty (0)
    src = FakeSource({"DAPI": dapi, "CD3": dapi.copy()})
    cfg = make_cfg(tmp_path, ", grid_px: 20, grid_tissue_smooth_um: 0", "transform: {background_subtracted: true}\n")
    # region: x 10..150, y 0..120 (bbox x0 = 10 is not on the grid)
    reg = Region("s", "img", "s", (0, 120, 10, 150), geometry=box(10, 0, 150, 120))
    lab, table, tis, f = grid_region(src, reg, cfg)
    assert lab.shape == (120, 140)
    # squares x 0-20 (half outside: region fraction 0.5 -> kept), 20-40, 40-60, 60-80 have tissue;
    # 80-100 ... 140-160 are empty
    assert table["grid_col"].tolist() == [0, 1, 2, 3] * 6
    assert table["grid_row"].tolist() == sorted([0, 1, 2, 3, 4, 5] * 4)
    assert np.allclose(table["region_fraction"].to_numpy().reshape(6, 4)[:, 0], 0.5)
    assert (table["tissue_fraction"] > 0.4).all()
    assert int(lab.max()) == 24
    assert lab[0, 0] == 1 and lab[0, 10] == 2 and lab[25, 10] == 6  # image x 20 = bbox x 10
    assert (lab[:, 70:] == 0).all()  # image x >= 80: no tissue
    # nothing kept is outside the region
    assert np.array_equal(np.unique(lab[lab > 0]), np.arange(1, 25))
    # the minimum region fraction drops the half squares
    cfg["segmentation"]["grid_min_region_fraction"] = 0.6
    _, t2, _, _ = grid_region(src, reg, cfg)
    assert t2["grid_col"].min() == 1 and len(t2) == 18
    # 0 keeps every square in the region, also the empty ones (columns 1-6: 0 and 7 are half outside)
    cfg["segmentation"]["grid_min_tissue_fraction"] = 0
    _, t3, _, _ = grid_region(src, reg, cfg)
    assert len(t3) == 6 * 6 and (t3["tissue_fraction"].to_numpy().reshape(6, 6)[:, 4:] == 0).all()


def test_tissue_filling_the_region_is_kept_whole(tmp_path):
    """Raw (not background-subtracted) nuclei of varying brightness filling the whole image: the
    stained-share rule keeps every square (a threshold on the mean intensity split bright from dim)."""
    rng = np.random.default_rng(3)
    shape = (400, 400)
    cs = ms.centers_in(np.ones(shape, bool), 900, 13, rng)
    imgs, *_ = ms.paint(shape, cs, rng)
    imgs["DAPI"][:, 300:] = rng.poisson(60, (400, 100))  # glass on the right
    src = FakeSource({c: imgs[c] for c in ("DAPI", "CD3")}, px=0.5)
    cfg = make_cfg(tmp_path, ", grid_px: 40")
    reg = Region("s", "img", "s", (0, 400, 0, 400))
    lab, table, tis, f = grid_region(src, reg, cfg)
    cols = table["grid_col"].to_numpy()
    assert set(cols[table["grid_row"] == 5]) == set(range(8))  # every tissue square of a row
    assert (cols < 8).all()  # no glass square
    assert tis[:, : 280 // f].mean() > 0.95


def test_grid_features_and_binned_thumbnails(tmp_path):
    H, W = 128, 128
    a = np.zeros((H, W), np.uint16)
    a[:64, :64], a[:64, 64:], a[64:, :64], a[64:, 64:] = 10, 20, 30, 40
    src = FakeSource({"DAPI": a, "CD3": a * 2})
    cfg = make_cfg(tmp_path, ", grid_px: 64, grid_min_tissue_fraction: 0",
                   "thumbnails: {channels: [DAPI, CD3], size_um: 5}\nspots: {assign: nucleus}\n")
    assert cfg["spots"]["assign"] == "cell"
    reg = Region("s", "img", "s", (0, H, 0, W))
    lab, table, *_ = grid_region(src, reg, cfg)
    df, th = extract_features(src, reg, None, lab, cfg, np.random.default_rng(0), grid=table)
    assert df["DAPI:cell:mean"].tolist() == [10, 20, 30, 40]
    assert df["CD3:cell:mean"].tolist() == [20, 40, 60, 80]
    assert np.allclose(df["cell:area_um2"], 64 * 64 * 0.25)
    assert df[["grid_row", "grid_col"]].to_numpy().tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert np.allclose(df["x_px"], [32, 96, 32, 96]) and np.allclose(df["y_px"], [32, 32, 96, 96])
    assert not [c for c in df.columns if c.startswith("nucleus") or ":nucleus:" in c]
    assert "cell:tissue_fraction" in df and "has_nucleus" not in df
    # thumbnails: square + margin (0.6 * 64 each side = 78 px, under the 80 px cap): not binned
    assert th["bin"] == 1 and th["imgs"]["DAPI"].shape == (4, 78, 78)
    # 128 px squares: crop 154 px -> binned by 2
    cfg["segmentation"]["grid_px"] = 128
    lab, table, *_ = grid_region(src, reg, cfg)
    df, th = extract_features(src, reg, None, lab, cfg, np.random.default_rng(0), grid=table)
    b, half = th["bin"], th["half"]
    assert b == 2 and th["imgs"]["DAPI"].shape == (1, 2 * half, 2 * half) and 2 * half * b >= 154
    o = th["outlines"][0]
    assert set(np.unique(o)) == {0, 2}  # cell outline only
    # the outline is the square's border: binned square side 64 px
    ys, xs = np.nonzero(o)
    assert ys.max() - ys.min() == 63 and xs.max() - xs.min() == 63
    assert th["imgs"]["DAPI"][0, half - 20, half - 20] == 10  # top-left quarter of the image


def test_grid_config_rules(tmp_path):
    cfg = make_cfg(tmp_path, "", "features: {compartments: [nucleus, cell, cytoplasm]}\n")
    assert cfg["features"]["compartments"] == ["cell"] and cfg["report"]["compartments"] == ["cell"]
    assert cfg["features"]["nuclear_texture"] is False and cfg["segmentation"]["grid_px"] == 64
    for bad in (", grid_px: 1", ", grid_px: 6.5", ", grid_min_tissue_fraction: 2", ", grid_tissue_threshold: -1",
                ", grid_tissue_channels: []"):
        with pytest.raises(ValueError):
            make_cfg(tmp_path, bad)
    c = make_cfg(tmp_path, ", grid_tissue_channels: CD3")
    assert c["segmentation"]["grid_tissue_channels"] == ["CD3"]


def test_tissue_channels_default(tmp_path):
    from vollmilch.segmentation import tissue_channels

    src = FakeSource({"DAPI": np.zeros((4, 4)), "CD3": np.zeros((4, 4)), "Blank": np.zeros((4, 4))})
    assert tissue_channels(src, make_cfg(tmp_path)) == ["DAPI"]
    cfg = make_cfg(tmp_path, "", "transform: {background_subtracted: true}\nfeatures: {exclude: [Blank]}\n")
    assert tissue_channels(src, cfg) == ["DAPI", "CD3"]


def test_grid_pipeline_report_export(tmp_path):
    from vollmilch.export import export_gates
    from vollmilch.pipeline import load_cells, run_segmentation, sample_meta
    from vollmilch.report import build_report

    ms.make_qptiff(tmp_path / "slide.qptiff")
    p = tmp_path / "config.yaml"
    p.write_text("project: t\noutput: out\nsource: {type: qptiff, path: slide.qptiff}\n"
                 "regions: {type: geojson, path: outlines.geojson}\n"
                 "segmentation: {mode: grid, grid_px: 50, backend: no_such_backend}\n"  # never used
                 "thumbnails: {channels: [DAPI, CD3], max_per_sample: 40}\nspots: {channels: [Ki67]}\n")
    cfg = load_config(p)
    run_segmentation(cfg)
    df = load_cells(cfg)
    d = cfg.sample_dir("Biopsy_A")
    assert (d / "cell_labels.tif").exists() and not (d / "nuclei_labels.tif").exists() and (d / "grid.parquet").exists()
    assert (cfg.out / "qc" / "Biopsy_A_grid.png").exists()
    m = sample_meta(cfg, "Biopsy_A")
    assert m["segmentation_mode"] == "grid" and m["grid"]["grid_px"] == 50 and m["grid"]["grid_tissue_channels"] == ["DAPI"]
    # the tissue fills each region: nearly all squares inside are kept
    a = df[df["sample"] == "Biopsy_A"]
    assert len(a) > 0.9 * (np.pi * 560 * 480 / 2500) and (a["cell:tissue_fraction"] > 0.25).all()
    assert "spots:Ki67:count" in df
    # re-run features only: the grid is reused
    before = df[["cell_id", "CD3:cell:mean"]].copy()
    run_segmentation(cfg, samples=["Biopsy_A"], reuse_segmentation=True)
    after = load_cells(cfg, ["Biopsy_A"])
    assert np.allclose(before[before["cell_id"].str.startswith("Biopsy_A")]["CD3:cell:mean"], after["CD3:cell:mean"])
    # report: squares in the header data, thumbnails present
    pytest.importorskip("scanpy")
    from vollmilch.embed import run_embedding

    run_embedding(cfg, load_cells(cfg))
    out = build_report(cfg)
    html = Path(out).read_text()
    man = json.loads(html.split('<script id="manifest" type="application/json">')[1].split("</script>")[0].replace("<\\/", "</"))
    assert man["segmentation_mode"] == "grid" and abs(man["grid_um"] - 50 * 0.4977) < 0.01
    assert man["thumbs"]["n"] > 0
    assert any(c["key"] == "cell:tissue_fraction" and c["group"] == "Square" for c in man["columns"])
    # QuPath: squares are tiles with the square's outer edges
    g = tmp_path / "g.json"
    g.write_text(json.dumps({"format": "vollmilch-gates", "populations": []}))
    exp = export_gates(cfg, g)
    feats = json.loads((exp / "slide_cells.geojson").read_text())["features"]
    assert len(feats) == len(df) and all(f["properties"]["objectType"] == "tile" for f in feats)
    full = [f for f in feats if len(f["geometry"]["coordinates"][0]) == 5]
    assert full
    xs = sorted({x for x, _ in full[0]["geometry"]["coordinates"][0]})
    assert xs[1] - xs[0] == 50 and xs[0] % 50 == 0


def test_wizard_grid(tmp_path):
    from vollmilch.wizard import ScriptedPrompter, run_wizard

    d = tmp_path / "data"
    d.mkdir()
    ms.make_qptiff(d / "slide.qptiff")
    ui = ScriptedPrompter({"Segmentation": "grid", "Square size": "128 px", "asinh cofactor": "one value"})
    ans = run_wizard(tmp_path / "config.yaml", ui, cwd=tmp_path)
    assert ans["grid_px"] == 128
    assert not any("Measure markers in" in q for q in ui.asked)
    cfg = load_config(tmp_path / "config.yaml")
    assert cfg["segmentation"]["mode"] == "grid" and cfg["segmentation"]["grid_px"] == 128
    assert cfg["features"]["compartments"] == ["cell"]
    raw = yaml.safe_load((tmp_path / "config.yaml").read_text())
    assert raw["segmentation"]["grid_px"] == 128
