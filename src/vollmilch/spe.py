"""Export to a Bioconductor SpatialExperiment: the same files as the Seurat export (see rexport)
plus make_spe.R, which builds <YYMMDD>_spe.rds (today's date) when R with SpatialExperiment is installed.

    spe/
      matrix.mtx.gz features.tsv.gz barcodes.tsv.gz asinh.mtx.gz   assays counts and asinh (main measure)
      matrix_<measure>.mtx.gz asinh_<measure>.mtx.gz               assays <measure>, <measure>_asinh (measures.also)
      markers.csv.gz                                               rowData (marker, compartment, stat, cofactor)
      metadata.csv.gz                                              colData (sample_id = sample)
      reduction_umap_*.csv.gz                                      reducedDims
      images.csv.gz                                                metadata(spe)$vollmilch$images (no pixels)
      make_spe.R  <YYMMDD>_spe.rds

spatialCoords are x_um, y_um as in the image (y counts downwards, like QuPath).
"""
from __future__ import annotations

import logging
from pathlib import Path

from . import __version__
from .rexport import dated, r_has, run_script, write_r_files, write_script

log = logging.getLogger("vollmilch")


def spe_available() -> bool:
    return r_has("SpatialExperiment")


def to_spe(cfg, out_dir=None, gates_path=None, compartment=None, stat=None, samples=None, rds=True,
           main_only=False) -> Path:
    out = Path(out_dir) if out_dir else cfg.out / "spe"
    info = write_r_files(cfg, out, gates_path, compartment, stat, samples, main_only=main_only)
    name = dated("spe.rds")
    script = write_script(out, "make_spe.R", version=__version__, rds=name)
    log.info("SpatialExperiment files for %d cells x %d markers (%s %s%s) in %s", info["n"], len(info["markers"]),
             info["compartment"], info["stat"], "; also " + ", ".join(info["measures"]) if info["measures"] else "", out)
    if rds:
        run_script(script, out, name, "SpatialExperiment")
    return out
