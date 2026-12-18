"""Per-cell labels from other tools (config `cell_labels`, e.g. cell types annotated in Seurat):
merged into the cell table by cell_id, shown as report categories (so "Clusters -> gates" works on
them), carried into the exports; NA and a warning for cells without a label."""
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from vollmilch.config import load_config  # noqa: E402
from vollmilch.gating import evaluate_gates, viewer_features  # noqa: E402
from vollmilch.pipeline import load_cell_labels, load_cells  # noqa: E402
from vollmilch.tables import cell_metadata  # noqa: E402


def _project(tmp_path, labels="cell_labels: celltypes.csv\n", n=20):
    rng = np.random.default_rng(0)
    for s in ("A", "B"):
        d = tmp_path / "out" / "samples" / s
        d.mkdir(parents=True)
        k = np.arange(1, n + 1)
        df = pd.DataFrame({"cell_id": [f"{s}:{i}" for i in k], "sample": s, "image": s, "object_id": k,
                           "x_px": rng.uniform(0, 100, n), "y_px": rng.uniform(0, 100, n),
                           "CD3:cell:mean": rng.gamma(2, 2, n)})
        df["x_um"], df["y_um"] = df["x_px"] / 2, df["y_px"] / 2
        df.to_parquet(d / "cells.parquet", index=False)
        (d / "meta.json").write_text(json.dumps({"complete": True, "image": s}))
    p = tmp_path / "config.yaml"
    p.write_text("project: t\noutput: out\nsource: {type: png_folder, path: .}\nregions: {type: none}\n"
                 "transform: {cofactor: 5}\n" + labels)
    return p


def _celltypes(path, ids, types, header="cell_id,celltype\n", score=None):
    lines = [f"{i},{t}" + (f",{s}" if score else "") for i, t, s in zip(ids, types, score or ids)]
    path.write_text(header + "\n".join(lines) + "\n")


def test_labels_in_cells_report_and_exports(tmp_path, caplog):
    cfgp = _project(tmp_path)
    ids = [f"A:{i}" for i in range(1, 21)] + [f"B:{i}" for i in range(1, 16)]  # B:16-20 unlabelled
    types = ["T cell" if i % 2 else "B cell" for i in range(len(ids))]
    _celltypes(tmp_path / "celltypes.csv", ids + ["B:99"], types + ["T cell"])  # B:99 does not exist
    cfg = load_config(cfgp)
    assert cfg["cell_labels"] == [str(tmp_path / "celltypes.csv")]
    with caplog.at_level(logging.WARNING, logger="vollmilch"):
        df = load_cells(cfg)
    assert "5 of 40 cells have no label" in caplog.text and "1 cell ID(s) do not exist" in caplog.text
    assert len(df) == 40 and df["cell_id"].tolist()[:3] == ["A:1", "A:2", "A:3"]  # order kept
    lab = dict(zip(df["cell_id"], df["celltype"]))
    assert lab["A:1"] == "B cell" and lab["A:2"] == "T cell" and lab["B:16"] == "NA"

    # report: a category, and a category gate ("Clusters -> gates") picks exactly those cells
    vals, _, cats = viewer_features(df, cfg, {})
    assert set(cats["celltype"]) == {"T cell", "B cell", "NA"}
    g = {"populations": [{"id": "t", "name": "T cells", "parent": None, "type": "category", "key": "celltype",
                          "levels": ["T cell"]}]}
    member, _, _ = evaluate_gates(vals, g, cats)
    assert (member["t"] == (df["celltype"] == "T cell").to_numpy()).all()

    # exports (Seurat, SpatialExperiment, SpatialData): metadata column
    meta = cell_metadata(cfg, df, ["CD3"], {})
    assert meta.loc["A:2", "celltype"] == "T cell" and meta.loc["B:20", "celltype"] == "NA"

    # export --samples A: rows of B are not reported as stray
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="vollmilch"):
        load_cells(cfg, ["A"])
    assert "do not exist" not in caplog.text and "no label" not in caplog.text


def test_r_write_csv_and_several_files(tmp_path):
    cfgp = _project(tmp_path, "cell_labels: [celltypes.csv, more.csv]\n")
    # write.csv(obj@meta.data[, "celltype", drop = FALSE]): row names in an unnamed first column, quoted
    (tmp_path / "celltypes.csv").write_text('"","celltype"\n"A:1","T cell"\n"A:2","B cell"\n')
    (tmp_path / "more.csv").write_text("cell_id;seurat_clusters\nA:2;3\nB:1;0\n")
    cfg = load_config(cfgp)
    t = load_cell_labels(cfg)
    assert sorted(t.columns) == ["cell_id", "celltype", "seurat_clusters"]
    df = load_cells(cfg).set_index("cell_id")
    assert df.loc["A:1", "celltype"] == "T cell" and df.loc["A:1", "seurat_clusters"] == "NA"
    assert df.loc["A:2", "seurat_clusters"] == "3" and df.loc["B:1", "celltype"] == "NA"  # numbers stay text


@pytest.mark.parametrize("csv, match", [
    ("celltype\nT\n", "needs a 'cell_id' column"),
    ("cell_id,celltype\nA:1,T\nA:1,B\n", "more than once"),
    ("cell_id\nA:1\n", "no label columns"),
    ("cell_id,sample\nA:1,x\n", "cannot be a column name"),
    ("cell_id,leiden_1.0\nA:1,x\n", "cannot be a column name"),
    ("cell_id,CD3:cell:mean\nA:1,x\n", "cannot be a column name"),
    ("cell_id,celltype\nA_1,T\nA_2,B\n", "none of the 2 cell IDs"),
])
def test_bad_label_files(tmp_path, csv, match):
    cfgp = _project(tmp_path)
    (tmp_path / "celltypes.csv").write_text(csv)
    with pytest.raises(ValueError, match=match):
        load_cells(load_config(cfgp))


def test_label_column_clashes_with_samples_table(tmp_path):
    cfgp = _project(tmp_path, "cell_labels: celltypes.csv\nsamples_table: samples.csv\n")
    (tmp_path / "samples.csv").write_text("sample,condition\nA,WT\nB,KO\n")
    (tmp_path / "celltypes.csv").write_text("cell_id,condition\nA:1,x\n")
    with pytest.raises(ValueError, match="already in the cell table"):
        load_cells(load_config(cfgp))


def test_bad_config_value(tmp_path):
    with pytest.raises(ValueError, match="cell_labels must be"):
        load_config(_project(tmp_path, "cell_labels: {a: 1}\n"))


def test_inspect_shows_labels(tmp_path, capsys):
    import make_synthetic as ms

    from vollmilch.cli import main

    (tmp_path / "data").mkdir()
    ms.make_qptiff(tmp_path / "data" / "slide.qptiff")
    cfgp = tmp_path / "config.yaml"
    cfgp.write_text("project: t\noutput: out\nsource: {type: qptiff, path: data/slide.qptiff}\n"
                    "regions: {type: geojson, path: data/outlines.geojson}\ncell_labels: celltypes.csv\n")
    (tmp_path / "celltypes.csv").write_text("cell_id,celltype\nBiopsy_A:1,T cell\nOther:2,B cell\n")
    main(["inspect", str(cfgp)])
    out = capsys.readouterr().out
    assert "celltypes.csv: 2 cells, columns celltype" in out
    assert "WARNING: cell labels: 1 cell ID(s) name no sample of the config (e.g. Other:2)" in out


def test_labels_written_to_output_for_quattropak(tmp_path):
    """load_cell_labels keeps out/cell_labels.parquet in step: the merged labels plus their source files
    and modification times; removed again when the config has no cell_labels."""
    import pyarrow.parquet as pq

    cfgp = _project(tmp_path)
    _celltypes(tmp_path / "celltypes.csv", ["A:1", "A:2", "B:3"], ["T cell", "", "B cell"])
    cfg = load_config(cfgp)
    load_cells(cfg)
    f = tmp_path / "out" / "cell_labels.parquet"
    t = pd.read_parquet(f)
    assert t.columns.tolist() == ["cell_id", "celltype"]
    assert dict(zip(t["cell_id"], t["celltype"])) == {"A:1": "T cell", "A:2": "NA", "B:3": "B cell"}
    meta = json.loads(pq.read_schema(f).metadata[b"vollmilch.cell_labels"])
    src = (tmp_path / "celltypes.csv").resolve()
    assert meta["sources"] == [{"path": str(src), "mtime": src.stat().st_mtime}]
    assert not list((tmp_path / "out").glob(".*.tmp"))

    cfgp.write_text(cfgp.read_text().replace("cell_labels: celltypes.csv\n", ""))
    load_cells(load_config(cfgp))
    assert not f.exists()
