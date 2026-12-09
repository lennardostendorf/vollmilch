"""Leiden at several resolutions: one leiden_<res> column per resolution and variant, labels moved
to cells outside the subsample as before, old embedding files renamed on load, and the viewer and
the Seurat export carry every resolution."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from vollmilch.config import leiden_resolutions, load_config, res_label  # noqa: E402

pytest.importorskip("scanpy")

MARKERS = ["CD3", "CD20", "CD68", "PanCK"]


def write_cells(out: Path, n_per=300, seed=0, samples=("A", "B")):
    """Three well separated populations (CD3+, CD20+, CD68+) in each sample."""
    rng = np.random.default_rng(seed)
    for s in samples:
        rows = []
        k = 0
        for pop, m in enumerate(["CD3", "CD20", "CD68"]):
            for _ in range(n_per):
                k += 1
                r = {"cell_id": f"{s}:{k}", "sample": s, "image": s, "object_id": k,
                     "x_px": rng.uniform(0, 500), "y_px": rng.uniform(0, 500)}
                for mm in MARKERS:
                    r[f"{mm}:cell:mean"] = rng.gamma(2, 2) + (400 if mm == m else 0) * rng.uniform(0.7, 1.3)
                r["nucleus:area_um2"] = rng.uniform(20, 60)
                rows.append(r)
        df = pd.DataFrame(rows)
        df["x_um"], df["y_um"] = df["x_px"] * 0.5, df["y_px"] * 0.5
        d = out / "samples" / s
        d.mkdir(parents=True, exist_ok=True)
        df.to_parquet(d / "cells.parquet", index=False)
        (d / "meta.json").write_text(json.dumps({"complete": True, "image": s}))


def make_cfg(tmp_path, embedding=""):
    write_cells(tmp_path / "out")
    p = tmp_path / "config.yaml"
    p.write_text(f"""project: t
output: out
source: {{type: png_folder, path: .}}
regions: {{type: none}}
transform: {{cofactor: 5}}
embedding: {{batch_key: sample, n_neighbors: 10{embedding}}}
""")
    return load_config(p)


def test_resolution_config():
    assert leiden_resolutions(1) == [1.0]
    assert leiden_resolutions(None) == [1.0]
    assert leiden_resolutions([0.5, "2", 1]) == [0.5, 2.0, 1.0]
    for bad in ([0, 1], [1, 1.0], "x", [], [-1], [True]):
        with pytest.raises(ValueError):
            leiden_resolutions(bad)
    assert [res_label(r) for r in (1, 0.5, 2.25)] == ["1.0", "0.5", "2.25"]


def test_several_resolutions(tmp_path):
    from vollmilch.embed import leiden_columns, run_embedding
    from vollmilch.gating import load_embeddings, viewer_features
    from vollmilch.pipeline import load_cells

    cfg = make_cfg(tmp_path, ", leiden_resolution: [0.3, 1.0, 3.0]")
    assert cfg["embedding"]["leiden_resolution"] == [0.3, 1.0, 3.0]
    df = load_cells(cfg)
    res = run_embedding(cfg, df)
    cols = [c for c in res.columns if c.startswith("leiden")]
    assert cols == ["leiden_0.3", "leiden_1.0", "leiden_3.0",
                    "leiden_harmony_0.3", "leiden_harmony_1.0", "leiden_harmony_3.0"]
    k = {c: res[c].nunique() for c in cols}
    assert k["leiden_0.3"] <= k["leiden_1.0"] <= k["leiden_3.0"] and k["leiden_0.3"] < k["leiden_3.0"]
    # the populations stay apart at the lowest resolution
    pop = np.repeat([0, 1, 2], 300).tolist() * 2
    ct = pd.crosstab(np.array(pop), res["leiden_0.3"].to_numpy())
    assert ((ct > 0).sum(0) == 1).all()
    meta = json.loads((cfg.out / "embeddings" / "all.json").read_text())
    assert meta["params"]["leiden_resolution"] == [0.3, 1.0, 3.0] and meta["leiden_columns"] == cols

    embs = load_embeddings(cfg)
    assert [c for c, _, _ in leiden_columns(embs["all"])] == cols
    _, _, cats = viewer_features(df, cfg, embs)
    assert {"leiden 0.3 all", "leiden 1.0 all", "leiden 3.0 all", "leiden harmony 0.3 all",
            "leiden harmony 3.0 all"} <= set(cats)

    # Seurat metadata: leiden_<res>_<embedding>
    from vollmilch.seurat import to_seurat

    out = to_seurat(cfg, rds=False)
    with gzip.open(out / "metadata.csv.gz", "rt") as fh:
        head = fh.readline().strip().split(",")
    assert {"leiden_0.3_all", "leiden_1.0_all", "leiden_3.0_all", "leiden_harmony_1.0_all"} <= set(head)
    assert (out / "reduction_umap_all.csv.gz").exists() and (out / "reduction_umap_all_harmony.csv.gz").exists()


def test_single_resolution_and_cli_override(tmp_path):
    from vollmilch.cli import main

    cfg = make_cfg(tmp_path)
    main(["embed", str(cfg["_config_path"]), "--no-harmony"])
    e = pd.read_parquet(cfg.out / "embeddings" / "all.parquet")
    assert [c for c in e.columns if c.startswith("leiden")] == ["leiden_1.0"]
    main(["embed", str(cfg["_config_path"]), "--no-harmony", "--resolutions", "0.5,2", "--name", "two"])
    e = pd.read_parquet(cfg.out / "embeddings" / "two.parquet")
    assert [c for c in e.columns if c.startswith("leiden")] == ["leiden_0.5", "leiden_2.0"]
    with pytest.raises(SystemExit):
        main(["embed", str(cfg["_config_path"]), "--resolutions", "1,1"])


def test_subsample_transfer(tmp_path):
    """max_cells < n: every cell gets a label; the transfer equals KNeighborsClassifier."""
    from sklearn.neighbors import KNeighborsClassifier

    from vollmilch.embed import _transfer, run_embedding
    from vollmilch.pipeline import load_cells

    cfg = make_cfg(tmp_path, ", max_cells: 500, leiden_resolution: [0.5, 2]")
    res = run_embedding(cfg, load_cells(cfg), batch_key=None)
    assert (~res["in_embedding"]).sum() == 1800 - 500
    for c in ("leiden_0.5", "leiden_2.0"):
        assert res[c].notna().all() and set(res.loc[~res["in_embedding"], c]) <= set(res.loc[res["in_embedding"], c])

    rng = np.random.default_rng(3)
    pcs = rng.normal(size=(3000, 5))
    sub = np.sort(rng.choice(3000, 700, replace=False))
    rest = np.setdiff1d(np.arange(3000), sub)
    labels = {"a": rng.integers(0, 6, 700), "b": (pcs[sub, 0] > 0).astype(int)}
    got = _transfer(pcs, sub, rest, labels)
    for r, lab in labels.items():
        ref = KNeighborsClassifier(n_neighbors=15).fit(pcs[sub], lab).predict(pcs[rest])
        assert (got[r] == ref).all(), r


def test_old_embedding_files_renamed(tmp_path):
    from vollmilch.gating import load_embeddings, viewer_features
    from vollmilch.pipeline import load_cells

    cfg = make_cfg(tmp_path)
    df = load_cells(cfg)
    d = cfg.out / "embeddings"
    d.mkdir(parents=True)
    old = pd.DataFrame({"cell_id": df["cell_id"], "in_embedding": True, "umap_1": 0.0, "umap_2": 0.0, "leiden": 1,
                        "umap_harmony_1": 0.0, "umap_harmony_2": 0.0, "leiden_harmony": 2})
    old.to_parquet(d / "all.parquet", index=False)
    (d / "all.json").write_text(json.dumps({"params": {"leiden_resolution": 0.8}}))
    old.drop(columns=["leiden_harmony", "umap_harmony_1", "umap_harmony_2"]).to_parquet(d / "nojson.parquet", index=False)
    embs = load_embeddings(cfg)
    assert {"leiden_0.8", "leiden_harmony_0.8"} <= set(embs["all"].columns) and "leiden" not in embs["all"].columns
    assert "leiden_1.0" in embs["nojson"].columns
    _, _, cats = viewer_features(df, cfg, embs)
    assert {"leiden 0.8 all", "leiden harmony 0.8 all", "leiden 1.0 nojson"} <= set(cats)


def test_to_spe(tmp_path):
    """SpatialExperiment files; with R + SpatialExperiment installed a loadable spe.rds with assays,
    rowData cofactors, spatialCoords in µm, the UMAPs, sample_id and the gated populations as labels."""
    import subprocess

    from vollmilch.embed import run_embedding
    from vollmilch.pipeline import load_cells
    from vollmilch.spe import spe_available, to_spe

    cfg = make_cfg(tmp_path)
    df = load_cells(cfg)
    run_embedding(cfg, df)
    gates = tmp_path / "gates.json"
    gates.write_text(json.dumps({"format": "vollmilch-gates", "version": 1, "populations": [
        {"id": "g1", "name": "T cells", "parent": None, "x": "CD3:cell:mean", "y": "CD20:cell:mean",
         "logx": False, "logy": False, "type": "rect", "x0": 3, "x1": None, "y0": None, "y1": None}]}))
    rds = spe_available()
    out = to_spe(cfg, gates_path=gates, rds=rds)
    mk = pd.read_csv(out / "markers.csv.gz")
    assert mk["marker"].tolist() == MARKERS and (mk["cofactor"] == 5).all() and (mk["stat"] == "mean").all()
    im = pd.read_csv(out / "images.csv.gz")
    assert im["sample"].tolist() == ["A", "B"]
    assert (out / "make_spe.R").exists() and "__VERSION__" not in (out / "make_spe.R").read_text()
    if not rds:
        pytest.skip("R with SpatialExperiment not installed")
    r = subprocess.run(["Rscript", "-e", f'''suppressMessages(library(SpatialExperiment))
s <- readRDS("{out / "spe.rds"}")
cat(ncol(s), nrow(s), "|", assayNames(s), "|", spatialCoordsNames(s), "|", sort(reducedDimNames(s)), "|",
    sort(unique(s$sample_id)), "|", sum(colLabels(s) == "T cells"), "|", rowData(s)$cofactor[1], "|",
    spatialCoords(s)[1, 1], "\\n")'''], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    parts = [p.split() for p in r.stdout.split("|")]
    assert parts[0] == [str(len(df)), str(len(MARKERS))]
    assert parts[1] == ["counts", "asinh"] and parts[2] == ["x_um", "y_um"]
    assert parts[3] == ["umap_all", "umap_all_harmony"] and parts[4] == ["A", "B"]
    assert int(parts[5][0]) == 600 and float(parts[6][0]) == 5
    assert abs(float(parts[7][0]) - df["x_um"].iloc[0]) < 1e-3
