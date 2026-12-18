# Inputs: images, regions, samples and labels

The `source` part of the config names the images, `regions` cuts them into samples, and two optional tables add the experimental design and per-cell labels from other tools.

## Image types

| `source.type` | what | channel names | pixel size |
|---|---|---|---|
| `qptiff` | Akoya / PerkinElmer `.qptiff`, or a folder of them (one image each) | `<Biomarker>` / `<Name>` of each page | TIFF resolution tags |
| `png_folder` | one image per channel (`.png`, also `.tif`); one folder = one image, or a folder of such folders | file name (`channel_name_regex` strips prefixes like `01_`) | **`pixel_size_um` required** |
| `ome_tiff` | one `.ome.tif` or a folder of them; a file with several images (ROIs or scenes, e.g. from MCD Viewer or bfconvert) gives one image per series, named `<file>_<OME image name>` (or `<file>_s<n>`); label/macro images are skipped | OME `Channel Name` of that image | OME `PhysicalSizeX` of that image |
| `ome_zarr` | OME-Zarr (OME-NGFF 0.4 or 0.5): one `.ome.zarr`, a bioformats2raw folder (its series; label/overview series are skipped) or a folder of `.zarr` images | `omero` channel labels, else the bioformats2raw OME-XML | `scale` of the full-resolution level with the axis `unit` |

Large files are read lazily, one channel and one region at a time. OME-Zarr is read with zarr-python ≥ 3 (local folders; NGFF 0.4 uses the Zarr v2 format, 0.5 the v3 format), so no `ome-zarr` package is needed.

With several `qptiff`/`ome_tiff`/`ome_zarr` images, channels are matched by name (they may come in a different order; channels missing from some files are left out with a warning). All images share one pixel size: files that differ by more than 1% are refused, unless `pixel_size_um` is set, which then applies to all of them.

For PNG sources, vollmilch writes `vollmilch_out/images/<image>.ome.tif` (all channels, named, with pixel size). Open that in QuPath so the exported cells line up.

## Regions

Each region becomes a sample:
- `geojson`: QuPath annotations (select them, *File ▸ Export objects as GeoJSON*). The sample name is the annotation name, falling back to its class. With several images, put `{image}` in the path. Tissue microarrays: dearrayed TMA cores or one annotation per core give one sample per core; annotations with the same name are merged into one sample (a core in two pieces), cores marked missing are skipped, and so are detections and cells in the file. Overlapping regions of one image are reported by `vollmilch inspect`, because their cells would be counted twice.
  `path` can also name several files per image: a folder (`data/{image}/`: every `.geojson` in it) or a pattern (`data/{image}_*.geojson`). An unnamed annotation that is alone in its file is then named after the file; a name used in several files of one image gets the file name as a prefix.
- `label_image`: a mask image of the same size; every non-zero label is a region.
- `none`: whole images.

Cells are kept if their centroid lies inside the region. Pixels outside the region are blanked before segmentation, so neighbouring biopsies don't leak in.

Only the samples these settings define are used. Sample folders that an earlier run with other regions left in `vollmilch_out/samples/` are ignored by `embed`, `report`, the exports and `open_project` (the log names them); move or delete them to tidy up.

## Experimental design (`samples.csv`)

`samples_table` (CSV with a `sample` column plus e.g. `patient`, `condition`, `run`) describes the samples. Its columns are colour-by options in the viewer, can be Harmony batch keys (`embedding.batch_key`), and are carried into every export (Seurat metadata, SpatialExperiment colData, SpatialData obs). `vollmilch samples config.yaml --columns condition,patient` writes it next to the config, with one row per sample found and the columns empty, and points the config at it. Run it again after adding images or to add a column: new samples and columns are added, filled-in values stay. `vollmilch inspect` reports samples without a row and empty batch-key cells; `embed` stops on empty batch-key cells.

## Cell labels from other tools

`cell_labels` (a CSV, or a list of them) brings per-cell annotations back into vollmilch, e.g. cell types annotated in Seurat after [`vollmilch to_seurat`](exports.md#to-seurat). The file has a `cell_id` column with vollmilch's cell IDs (`<sample>:<object id>`, the cell names of the Seurat export) and one column per annotation; text values are fine. Each column becomes a category in the report (colour by it; *Clusters → gates* makes one gate per cell type to gate inside, as with Leiden clusters) and is carried into every export like a `samples_table` column. Cells the file does not list get `NA`, with a warning; so do IDs of cells that no longer exist (segmentation changed). Column names must not clash with the cell table (`sample`, `samples_table` columns, ...) or start with `leiden` or `gate_`. `vollmilch inspect` shows the file and IDs that name no sample of the config. From a Seurat object (cell names unchanged, so not after `merge()` or `RenameCells()` added prefixes):

```r
write.csv(data.frame(cell_id = colnames(obj), celltype = obj$celltype), "celltypes.csv", row.names = FALSE)
# several columns: data.frame(cell_id = colnames(obj), obj@meta.data[, c("celltype", "state")])
```

```yaml
cell_labels: celltypes.csv          # next to the config
```

Then `vollmilch report config.yaml` (no new segmentation or embedding needed). Every command that loads the cells (`report`, `embed`, the exports) and `vollmilch inspect` also writes the merged labels to `vollmilch_out/cell_labels.parquet` (with the source files and their dates), where `quattropak --vollmilch` finds them; after changing the CSV, run one of them again.

---

Previous: [Setup](setup.md) · Next: [Segmentation](segmentation.md) · [All pages](index.md)
