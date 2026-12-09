"""Export to Seurat: a 10x-style matrix folder (Read10X reads it), cell metadata, UMAPs and the
x/y position, plus make_seurat.R, which builds the Seurat object. The script is run when R with
Seurat is installed, giving seurat.rds; otherwise it can be run later, or the files read by hand.

    seurat/
      matrix.mtx.gz features.tsv.gz barcodes.tsv.gz   raw intensities, markers x cells (counts)
      asinh.mtx.gz                                    asinh(intensity / cofactor) (data)
      metadata.csv.gz                                 sample, position, morphology, Leiden (leiden_<res>_<embedding>), populations
      reduction_<name>.csv.gz                         umap_<embedding>[_harmony], spatial (x, -y in um)
      markers.csv.gz images.csv.gz                    cofactors; source images (see rexport)
      make_seurat.R  seurat.rds
"""
from __future__ import annotations

import logging
from pathlib import Path

from .rexport import r_has, run_script, write_r_files, write_script

log = logging.getLogger("vollmilch")


def seurat_available() -> bool:
    return r_has("Seurat")


def to_seurat(cfg, out_dir=None, gates_path=None, compartment=None, stat=None, assay="Protein",
              samples=None, rds=True) -> Path:
    out = Path(out_dir) if out_dir else cfg.out / "seurat"
    info = write_r_files(cfg, out, gates_path, compartment, stat, samples)
    script = write_script(out, "make_seurat.R", assay=assay)
    log.info("Seurat files for %d cells x %d markers (%s %s) in %s", info["n"], len(info["markers"]),
             info["compartment"], info["stat"], out)
    if rds and not run_script(script, out, "seurat.rds", "Seurat"):
        log.warning("(or Read10X(\"%s\") by hand)", out)
    return out
