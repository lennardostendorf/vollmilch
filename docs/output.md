# Output layout

Everything vollmilch writes goes to `vollmilch_out/` (the config's `output`):

```
vollmilch_out/
  samples/<sample>/  cells.parquet  nuclei_labels.tif  cell_labels.tif  thumbs.npz  meta.json  spots.parquet
                     grid.parquet  (mode grid; no nuclei_labels.tif)
  embeddings/<name>.parquet|json
  cell_labels.parquet           (config cell_labels, merged; read by quattropak)
  qc/<sample>_segmentation.png  <sample>_spots_<channel>.png  <sample>_grid.png
  spots/summary.csv
  cofactors/  cofactors.html  suggested.csv  per_sample.csv
  images/<image>.ome.tif        (PNG sources)
  report.html
  export/<gates>/  <image>_cells.geojson  <image>_spots.geojson  (to_qupath)  classes.csv  population_counts.csv  (to_csv)
  seurat/  <YYMMDD>_seurat.rds  make_seurat.R  matrix.mtx.gz  features.tsv.gz  barcodes.tsv.gz  asinh.mtx.gz  ...
  spe/     <YYMMDD>_spe.rds  make_spe.R  (same files as seurat/)
  <YYMMDD>_spatialdata.zarr/    (to_spatialdata)
  pixels/  pixels.html  model.npz  clusters.csv  abundance.csv  neighbors.csv  labels/<sample>.tif|png
  vollmilch.log
```

In Python, `vollmilch.open_project` reads a finished project, for notebooks and companion packages such as burrata:

```python
from vollmilch import open_project
p = open_project("config.yaml")
cells = p.cells()                  # all finished samples, samples.csv columns merged
lab = p.labels(p.samples[0])       # cell mask, covering meta["bbox"] = [y0, y1, x0, x1] of the image
embs = p.embeddings()              # {name: cell_id, umap_*, leiden_*}
pop = p.populations(cells, "gates.json")   # deepest gated population per cell
```

---

Previous: [Exports](exports.md) · Next: [Command reference](commands.md) · [All pages](index.md)
