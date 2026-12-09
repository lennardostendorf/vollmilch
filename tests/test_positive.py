"""Number of positive markers per cell and nucleus: the extracted `pos` stat (share of pixels > 0)
and the count derived from it (background-subtracted) or from asinh(mean / cofactor) (otherwise)."""
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).parent))
import make_synthetic as ms  # noqa: E402

from vollmilch.config import load_config  # noqa: E402
from vollmilch.embed import positive_counts  # noqa: E402


@pytest.fixture(scope="module")
def segmented(tmp_path_factory):
    """The synthetic slide background-subtracted like MELC (most pixels exactly 0), segmented."""
    from vollmilch.pipeline import run_segmentation

    d = tmp_path_factory.mktemp("pos")
    ms.make_qptiff(d / "slide.qptiff")
    with tifffile.TiffFile(d / "slide.qptiff") as tf:
        a = np.stack([p.asarray() for p in tf.series[0].pages[:len(ms.CHANNELS)]]).astype(np.int32)
    a = np.clip(a - 200, 0, None).astype(np.uint16)
    tifffile.imwrite(d / "sub.ome.tif", a, ome=True, photometric="minisblack",
                     metadata={"axes": "CYX", "Channel": {"Name": ms.CHANNELS}, "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5})
    p = d / "config.yaml"
    p.write_text("project: pos\noutput: out\nsource: {type: ome_tiff, path: sub.ome.tif}\n"
                 "regions: {type: geojson, path: outlines.geojson}\nsegmentation: {backend: watershed, mode: expand}\n"
                 "transform: {background_subtracted: true}\nembedding: {exclude: [DAPI]}\n")
    cfg = load_config(p)
    run_segmentation(cfg)
    return cfg, a


def test_pos_stat_is_share_of_positive_pixels(segmented):
    from vollmilch.pipeline import read_labels

    cfg, a = segmented
    s = "Biopsy_A"
    meta = json.loads((cfg.sample_dir(s) / "meta.json").read_text())
    y0, y1, x0, x1 = meta["bbox"]
    cells = pd.read_parquet(cfg.sample_dir(s) / "cells.parquet").set_index("object_id")
    for comp, f in (("cell", "cell_labels.tif"), ("nucleus", "nuclei_labels.tif")):
        lab = read_labels(cfg.sample_dir(s) / f)
        for ch in ("CD3", "PanCK", "DAPI"):
            img = a[ms.CHANNELS.index(ch), y0:y1, x0:x1]
            n = np.bincount(lab.ravel(), minlength=lab.max() + 1)
            k = np.bincount(lab.ravel(), weights=(img > 0).ravel(), minlength=lab.max() + 1)
            ids = cells.index.to_numpy()
            want = k[ids] / n[ids]
            got = cells[f"{ch}:{comp}:pos"].to_numpy()
            ok = n[ids] > 0
            assert np.allclose(got[ok], want[ok]), (comp, ch)
    # stained markers make cells positive, DAPI nearly everywhere
    assert 0 < (cells["CD3:cell:pos"] >= 0.1).mean() < 0.6 and (cells["DAPI:nucleus:pos"] >= 0.1).mean() > 0.9


def _df():
    """Three cells; the third without nucleus."""
    return pd.DataFrame({
        "A:cell:mean": [0.0, 50, 500], "B:cell:mean": [0.0, 0, 500], "DAPI:cell:mean": [900.0, 900, 900],
        "A:cell:pos": [0.0, 0.05, 0.6], "B:cell:pos": [0.0, 0.0, 0.3], "DAPI:cell:pos": [1.0, 1, 1],
        "A:nucleus:mean": [0.0, 50, np.nan], "B:nucleus:mean": [0.0, 0, np.nan], "DAPI:nucleus:mean": [900.0, 900, np.nan],
        "A:nucleus:pos": [0.0, 0.2, np.nan], "B:nucleus:pos": [0.0, 0.0, np.nan], "DAPI:nucleus:pos": [1.0, 1, np.nan],
    })


def _cfg(tmp_path, extra):
    p = tmp_path / "c.yaml"
    p.write_text("project: t\noutput: out\nsource: {type: png_folder, path: .}\nregions: {type: none}\n"
                 f"embedding: {{exclude: [DAPI]}}\n{extra}")
    return load_config(p)


def test_counts_both_rules(tmp_path, caplog):
    df = _df()
    sub = positive_counts(df, _cfg(tmp_path, "transform: {background_subtracted: true, cofactor: 5}\n"))
    assert sub["cell:n_positive"].tolist() == [0, 0, 2]
    nu = sub["nucleus:n_positive"]
    assert nu[:2].tolist() == [0, 1] and np.isnan(nu[2])
    strict = positive_counts(df, _cfg(tmp_path, "transform: {background_subtracted: true}\nfeatures: {positive_fraction: 0.5}\n"))
    assert strict["cell:n_positive"].tolist() == [0, 0, 1]
    # not subtracted: asinh(mean / 5) >= 1  <=>  mean >= 5.88
    raw = positive_counts(df, _cfg(tmp_path, "transform: {cofactor: 5}\n"))
    assert raw["cell:n_positive"].tolist() == [0, 1, 2]
    raw = positive_counts(df, _cfg(tmp_path, "transform: {cofactor: 5}\nfeatures: {positive_asinh: 3}\n"))  # mean >= 50.1
    assert raw["cell:n_positive"].tolist() == [0, 0, 2]
    with pytest.raises(ValueError, match="positive_fraction"):
        _cfg(tmp_path, "features: {positive_fraction: 2}\n")
    # subtracted, but segmented before `pos` existed: a hint, no column
    old = df[[c for c in df.columns if not c.endswith(":pos")]]
    with caplog.at_level(logging.WARNING, "vollmilch"):
        assert positive_counts(old, _cfg(tmp_path, "transform: {background_subtracted: true}\n")) == {}
    assert "segment --reuse-segmentation" in caplog.text


def test_counts_in_viewer_and_exports(segmented):
    from vollmilch.gating import viewer_features
    from vollmilch.pipeline import load_cells
    from vollmilch.seurat import to_seurat

    cfg, _ = segmented
    df = load_cells(cfg)
    vals, desc, _ = viewer_features(df, cfg)
    grp = {d["key"]: d for d in desc if d["group"] == "Positive markers"}
    assert set(grp) == {"cell:n_positive", "nucleus:n_positive"} and grp["cell:n_positive"]["label"] == "n positive (cell)"
    n = vals["cell:n_positive"].to_numpy()
    markers = [m for m in ms.CHANNELS if m != "DAPI"]
    want = (df[[f"{m}:cell:pos" for m in markers]].to_numpy() >= 0.1).sum(1)
    assert (n == want).all() and n.min() <= 1 and n.max() >= 2
    out = to_seurat(cfg, rds=False)
    meta = pd.read_csv(out / "metadata.csv.gz", index_col=0)
    assert (meta["cell_n_positive"].to_numpy() == want).all()
    assert not any(c.endswith("_pos") for c in meta.columns)  # per-marker values stay out of the metadata
