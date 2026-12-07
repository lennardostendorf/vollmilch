"""Export to Seurat: a 10x-style matrix folder (Read10X reads it), cell metadata, UMAPs and the
x/y position, plus make_seurat.R, which builds the Seurat object. The script is run when R with
Seurat is installed, giving seurat.rds; otherwise it can be run later, or the files read by hand.

    seurat/
      matrix.mtx.gz features.tsv.gz barcodes.tsv.gz   raw intensities, markers x cells (counts)
      asinh.mtx.gz                                    asinh(intensity / cofactor) (data)
      metadata.csv.gz                                 sample, position, morphology, Leiden (leiden_<res>_<embedding>), populations
      reduction_<name>.csv.gz                         umap_<embedding>[_harmony], spatial (x, -y in um)
      make_seurat.R  seurat.rds
"""
from __future__ import annotations

import gzip
import logging
import shutil
import subprocess
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io, sparse

from .gating import load_embeddings
from .pipeline import load_cells
from .tables import cell_matrix, cell_metadata, embedding_coords

log = logging.getLogger("vollmilch")


def seurat_available() -> bool:
    if not shutil.which("Rscript"):
        return False
    r = subprocess.run(["Rscript", "-e", 'quit(status = !requireNamespace("Seurat", quietly = TRUE))'],
                       capture_output=True)
    return r.returncode == 0


def to_seurat(cfg, out_dir=None, gates_path=None, compartment=None, stat=None, assay="Protein",
              samples=None, rds=True) -> Path:
    df = load_cells(cfg, samples)
    markers, comp, stat, X, cf = cell_matrix(cfg, df, compartment, stat)
    out = Path(out_dir) if out_dir else cfg.out / "seurat"
    out.mkdir(parents=True, exist_ok=True)
    cells = df["cell_id"].astype(str).to_numpy()

    # --- matrices, markers x cells; zeros are not stored (background-subtracted data is sparse)
    feats = [m.replace("_", "-") for m in markers]  # Seurat replaces underscores in feature names anyway
    for name, M in (("matrix.mtx.gz", X), ("asinh.mtx.gz", np.arcsinh(X / cf))):
        with gzip.open(out / name, "wb") as fh:
            io.mmwrite(fh, sparse.coo_matrix(M.T), precision=6)
    with gzip.open(out / "features.tsv.gz", "wt") as fh:
        fh.writelines(f"{f}\t{m}\tAntibody Capture\n" for f, m in zip(feats, markers))
    with gzip.open(out / "barcodes.tsv.gz", "wt") as fh:
        fh.writelines(f"{c}\n" for c in cells)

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

    script = out / "make_seurat.R"
    script.write_text(resources.files("vollmilch").joinpath("make_seurat.R").read_text(encoding="utf-8")
                      .replace("__ASSAY__", assay), encoding="utf-8")
    log.info("Seurat files for %d cells x %d markers (%s %s) in %s", len(cells), len(markers), comp, stat, out)
    if rds:
        if seurat_available():
            log.info("building seurat.rds with R ...")
            r = subprocess.run(["Rscript", str(script), str(out)], capture_output=True, text=True)
            if r.returncode:
                log.error("make_seurat.R failed:\n%s", r.stderr[-3000:])
                raise RuntimeError("make_seurat.R failed; the matrix files are complete, see the R error above")
            log.info("%s", r.stdout.strip())
        else:
            log.warning("R with Seurat not found: run `Rscript %s` where it is installed (or Read10X(\"%s\") by hand)",
                        script, out)
    return out
