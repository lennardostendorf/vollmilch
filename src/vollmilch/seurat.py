"""Export to Seurat: a 10x-style matrix folder (Read10X reads it), cell metadata, UMAPs and the
x/y position, plus make_seurat.R, which builds the Seurat object. The script is run when R with
Seurat is installed, giving <YYMMDD>_seurat.rds (today's date); otherwise it can be run later, or the files read by hand.

    seurat/
      matrix.mtx.gz features.tsv.gz barcodes.tsv.gz   raw intensities, markers x cells (counts)
      asinh.mtx.gz                                    asinh(intensity / cofactor) (data)
      matrix_<measure>.mtx.gz asinh_<measure>.mtx.gz  further measures (measures.also): one assay each
      metadata.csv.gz                                 sample, position, morphology, Leiden (leiden_<res>_<embedding>), populations
      reduction_<name>.csv.gz                         umap_<embedding>[_harmony], spatial (x, -y in um)
      markers.csv.gz images.csv.gz                    cofactors (also in obj@misc$cofactors); source images (see rexport)
      make_seurat.R  <YYMMDD>_seurat.rds
"""
from __future__ import annotations

import logging
from pathlib import Path

from .rexport import dated, r_has, run_script, write_r_files, write_script

log = logging.getLogger("vollmilch")


def seurat_available() -> bool:
    return r_has("Seurat")


def to_seurat(cfg, out_dir=None, gates_path=None, compartment=None, stat=None, assay="Protein",
              samples=None, rds=True, main_only=False) -> Path:
    out = Path(out_dir) if out_dir else cfg.out / "seurat"
    info = write_r_files(cfg, out, gates_path, compartment, stat, samples, main_only=main_only)
    name = dated("seurat.rds")
    script = write_script(out, "make_seurat.R", assay=assay, rds=name)
    log.info("Seurat files for %d cells x %d markers (%s %s%s) in %s", info["n"], len(info["markers"]),
             info["compartment"], info["stat"], "; also " + ", ".join(info["measures"]) if info["measures"] else "", out)
    if rds and not run_script(script, out, name, "Seurat"):
        log.warning("(or Read10X(\"%s\") by hand)", out)
    return out
