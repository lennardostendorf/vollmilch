"""Files for the R exports (`vollmilch to_seurat`, `vollmilch to_spe`): one folder of plain files
that an R script turns into a Seurat object or a SpatialExperiment.

    matrix.mtx.gz features.tsv.gz barcodes.tsv.gz   raw intensities, markers x cells (10x layout, Read10X reads it)
    asinh.mtx.gz                                    asinh(intensity / cofactor)
    matrix_<measure>.mtx.gz asinh_<measure>.mtx.gz  the same for every further measure (measures.also), e.g.
                                                    matrix_nucleus_mean.mtx.gz; pos has no asinh file
    measures.csv.gz                                 measure, compartment, stat, main, counts and asinh file
    markers.csv.gz                                  feature, marker, compartment, stat, cofactor
    metadata.csv.gz                                 sample, position, morphology, Leiden (leiden_<res>_<embedding>), populations
    reduction_<name>.csv.gz                         umap_<embedding>[_harmony], spatial (x, -y in um)
    images.csv.gz                                   sample, image, region, pixel size, source image path
"""
from __future__ import annotations

import gzip
import json
import logging
import os
import shutil
import subprocess
import time
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io, sparse

from .gating import load_embeddings
from .pipeline import load_cells
from .tables import cell_matrix, cell_metadata, embedding_coords, extra_measures, measure_name

log = logging.getLogger("vollmilch")


def r_has(pkg: str) -> bool:
    """R is installed and has this package."""
    if not shutil.which("Rscript"):
        return False
    r = subprocess.run(["Rscript", "-e", f'quit(status = !requireNamespace("{pkg}", quietly = TRUE))'],
                       capture_output=True)
    return r.returncode == 0


def _mtx(path: Path, M: np.ndarray) -> None:
    """cells x markers -> Matrix Market, markers x cells; zeros are not stored (background-subtracted
    data is sparse)."""
    with gzip.open(path, "wb") as fh:
        io.mmwrite(fh, sparse.coo_matrix(M.T), precision=6)


def write_r_files(cfg, out: Path, gates_path=None, compartment=None, stat=None, samples=None,
                  main_only=False) -> dict:
    """Writes the files above into `out`; returns {"n": cells, "markers", "compartment", "stat",
    "measures": names of the further measures}. main_only: only the main measure."""
    df = load_cells(cfg, samples)
    markers, comp, stat, X, cf = cell_matrix(cfg, df, compartment, stat)
    out.mkdir(parents=True, exist_ok=True)
    for old in list(out.glob("matrix_*.mtx.gz")) + list(out.glob("asinh_*.mtx.gz")):
        old.unlink()  # from an earlier export with other measures
    cells = df["cell_id"].astype(str).to_numpy()

    # --- matrices, markers x cells
    feats = [m.replace("_", "-") for m in markers]  # Seurat replaces underscores in feature names anyway
    _mtx(out / "matrix.mtx.gz", X)
    _mtx(out / "asinh.mtx.gz", np.arcsinh(X / cf))
    mrows = [{"measure": measure_name(comp, stat), "compartment": comp, "stat": stat, "main": True,
             "counts": "matrix.mtx.gz", "asinh": "asinh.mtx.gz"}]
    for e in [] if main_only else extra_measures(cfg, df, comp, stat):
        a = None if e["stat"] == "pos" else f"asinh_{e['name']}.mtx.gz"
        _mtx(out / f"matrix_{e['name']}.mtx.gz", e["X"])
        if a:
            _mtx(out / a, np.arcsinh(e["X"] / cf))
        mrows.append({"measure": e["name"], "compartment": e["compartment"], "stat": e["stat"], "main": False,
                     "counts": f"matrix_{e['name']}.mtx.gz", "asinh": a})
    pd.DataFrame(mrows).to_csv(out / "measures.csv.gz", index=False)
    with gzip.open(out / "features.tsv.gz", "wt") as fh:
        fh.writelines(f"{f}\t{m}\tAntibody Capture\n" for f, m in zip(feats, markers))
    with gzip.open(out / "barcodes.tsv.gz", "wt") as fh:
        fh.writelines(f"{c}\n" for c in cells)
    pd.DataFrame({"feature": feats, "marker": markers, "compartment": comp, "stat": stat, "cofactor": cf}).to_csv(
        out / "markers.csv.gz", index=False)

    # --- metadata: everything per cell that is not a marker intensity; UMAPs and position as reductions
    embs = load_embeddings(cfg)
    meta = cell_metadata(cfg, df, markers, embs, gates_path)
    for name, u in embedding_coords(df, embs).items():
        pd.DataFrame({"cell": cells, "1": u[:, 0], "2": u[:, 1]}).to_csv(out / f"reduction_{name}.csv.gz", index=False)
    # y negated: image rows count downwards, plots count upwards; so plots match the image and QuPath
    pd.DataFrame({"cell": cells, "1": df["x_um"].to_numpy(), "2": -df["y_um"].to_numpy()}).to_csv(
        out / "reduction_spatial.csv.gz", index=False)
    meta.insert(0, "cell", cells)
    meta.to_csv(out / "metadata.csv.gz", index=False)

    # --- where each sample comes from (no pixels are copied)
    rows = []
    for s in dict.fromkeys(df["sample"].astype(str)):
        m = json.loads((cfg.sample_dir(s) / "meta.json").read_text())
        p = m.get("image_path")
        rows.append({"sample": s, "image": m.get("image"), "region": m.get("name"),
                     "pixel_size_um": m.get("pixel_size_um"), "image_series": m.get("image_series", 0),
                     "source_type": cfg["source"].get("type"), "image_path": os.path.abspath(p) if p else None})
    pd.DataFrame(rows).to_csv(out / "images.csv.gz", index=False)
    return {"n": len(cells), "markers": markers, "compartment": comp, "stat": stat,
            "measures": [r["measure"] for r in mrows[1:]]}


def dated(name: str) -> str:
    """Default export file name with today's date in front: 261214_seurat.rds."""
    return f"{time.strftime('%y%m%d')}_{name}"


def write_script(out: Path, name: str, **subs) -> Path:
    """Copy the packaged R script `name` into `out`, replacing __KEY__ placeholders."""
    txt = resources.files("vollmilch").joinpath(name).read_text(encoding="utf-8")
    for k, v in subs.items():
        txt = txt.replace(f"__{k.upper()}__", str(v))
    script = out / name
    script.write_text(txt, encoding="utf-8")
    return script


def run_script(script: Path, out: Path, product: str, package: str) -> bool:
    """Run the R script if R has `package`; returns whether it ran. Raises if R fails."""
    if not r_has(package):
        log.warning("R with %s not found: run `Rscript %s` where it is installed", package, script)
        return False
    log.info("building %s with R ...", product)
    r = subprocess.run(["Rscript", str(script), str(out)], capture_output=True, text=True)
    if r.returncode:
        log.error("%s failed:\n%s", script.name, r.stderr[-3000:])
        raise RuntimeError(f"{script.name} failed; the matrix files are complete, see the R error above")
    log.info("%s", r.stdout.strip())
    return True
