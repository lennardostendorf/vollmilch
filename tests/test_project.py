"""vollmilch.open_project: the read API that companion packages (burrata) use."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import make_synthetic as ms  # noqa: E402

from vollmilch import open_project  # noqa: E402
from vollmilch.gating import round_sig  # noqa: E402
from vollmilch.pipeline import run_segmentation  # noqa: E402


def test_open_project(tmp_path):
    ms.make_qptiff(tmp_path / "slide.qptiff", seed=0)
    (tmp_path / "config.yaml").write_text(
        "project: t\noutput: out\nsource: {type: qptiff, path: slide.qptiff}\n"
        "regions: {type: geojson, path: outlines.geojson, include: [Biopsy_A]}\n"
        "samples_table: samples.csv\n"
        "segmentation: {backend: watershed, mode: expand}\nthumbnails: {max_per_sample: 50}\n")
    p = open_project(tmp_path / "config.yaml")
    run_segmentation(p.cfg)
    assert p.samples == ["Biopsy_A"]
    cells = p.cells()
    assert len(cells) > 100 and (cells["condition"] == "control").all()  # samples.csv merged

    meta = p.meta("Biopsy_A")
    y0, y1, x0, x1 = meta["bbox"]
    lab = p.labels("Biopsy_A")
    assert lab.shape == (y1 - y0, x1 - x0)
    assert set(np.unique(lab[lab > 0])) == set(cells["object_id"])
    # centroids (full-image px) fall on their own label
    r = cells.iloc[:20]
    yy = (r["y_px"] - 0.5).round().astype(int) - y0
    xx = (r["x_px"] - 0.5).round().astype(int) - x0
    assert (lab[yy, xx] == r["object_id"].to_numpy()).mean() > 0.8
    assert p.labels("Biopsy_A", "nucleus").shape == lab.shape

    z = p.thumbnails("Biopsy_A")
    assert z is not None and len(z["ids"]) == 50
    assert "DAPI" in p.source().channel_names
    assert p.embeddings() == {}

    gates = {"format": "vollmilch-gates", "version": 1, "populations": [
        {"id": "a", "name": "left", "parent": None, "type": "rect", "x": "x_um", "y": "y_um", "x1": float(cells["x_um"].median())}]}
    (tmp_path / "g.json").write_text(json.dumps(gates))
    pop = p.populations(cells, tmp_path / "g.json")
    left = round_sig(cells["x_um"].to_numpy()) <= cells["x_um"].median()  # gates see rounded values
    assert (pop[left] == "left").all() and (pop[~left] == "").all()
    p.close()
