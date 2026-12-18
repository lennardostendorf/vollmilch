# Exports: Seurat, SpatialExperiment and SpatialData

The cells, with every measure, the samples table, cell labels, embeddings and (with `--gates`) the gated populations, go to R or to scverse tools.

Gated cells for QuPath (`to_qupath`) and as CSV tables (`to_csv`) are on [Back to QuPath](qupath.md).

## To Seurat

```bash
vollmilch to_seurat config.yaml --gates gates.json   # -> vollmilch_out/seurat/<YYMMDD>_seurat.rds
```

writes a [Seurat](https://satijalab.org/seurat/) object if R with Seurat (v5) is installed, otherwise the files to build one (`Rscript make_seurat.R` in that folder, or `Read10X()` by hand):
- assay `Protein` (`--assay`): `counts` = raw per-cell intensities, `data` = `asinh(intensity / cofactor)` with vollmilch's cofactors. Values: the main measure (`measures.main`), or `--compartment` / `--stat`.
- one more assay per further measure (`measures.also`), named like `nucleus_mean` or `cell_median`, with the same `counts` and `data` layers (for `pos`, `data` is the share itself). Cells without a nucleus have 0 in the nucleus assays (`has_nucleus` in the metadata tells them apart); the cofactors are the same as for the main measure. `--main-only` leaves them out.
- metadata: sample, samples_table and cell_labels columns, x/y in px and µm, morphology (`nucleus_area_um2`, …), Leiden clusters (`leiden_harmony_<res>_<embedding>`, or `leiden_<res>_<embedding>` without Harmony), and with `--gates` the deepest `population`, its `population_path` and one `gate_<name>` column per gate. Identities: populations, else the last Leiden clustering, else the sample.
- `obj@misc$cofactors`: the asinh cofactor per marker, a data frame with `feature` (row names, the Seurat feature name), `marker`, `compartment`, `stat` and `cofactor`, e.g. `obj@misc$cofactors["CD3", "cofactor"]`.
- reductions: every UMAP (`umap_all_harmony`, or `umap_all` without Harmony, …; cells outside a subsampled embedding are `NA`) and `spatial` (x and −y in µm, so `DimPlot(obj, reduction = "spatial")` shows the tissue as in the image).

The matrix files are a 10x folder (`matrix.mtx.gz`, `features.tsv.gz`, `barcodes.tsv.gz`), plus `asinh.mtx.gz`, `matrix_<measure>.mtx.gz` and `asinh_<measure>.mtx.gz` per further measure (listed in `measures.csv.gz`), `metadata.csv.gz`, `reduction_*.csv.gz`, `markers.csv.gz` (cofactor per marker) and `images.csv.gz` (source image per sample). Zeros are not stored, so background-subtracted data stays small.

## To SpatialExperiment

```bash
vollmilch to_spe config.yaml --gates gates.json   # -> vollmilch_out/spe/<YYMMDD>_spe.rds
```

writes a Bioconductor [SpatialExperiment](https://bioconductor.org/packages/SpatialExperiment/) if R with SpatialExperiment is installed, otherwise the same files as for Seurat (`Rscript make_spe.R` in that folder builds it later):
- assays `counts` = raw per-cell intensities and `asinh` = `asinh(intensity / cofactor)` of the main measure, plus `<measure>` and `<measure>_asinh` for every further measure (e.g. `nucleus_mean`, `nucleus_mean_asinh`; `--main-only` leaves them out); `rowData` = compartment, stat and cofactor per marker.
- `colData`: the same columns as the Seurat metadata (`sample_id` = sample, position in px, morphology, `leiden_<res>_<embedding>`, populations and gates). `colLabels`: populations, else the last Leiden clustering.
- `spatialCoords`: `x_um`, `y_um` as in the image (y downwards, like QuPath).
- `reducedDims`: every UMAP (`umap_all_harmony`, or `umap_all` without Harmony, …; `NA` outside a subsampled embedding).
- no images (`imgData` is for RGB pictures, not 30+ channel stacks): `metadata(spe)$vollmilch$images` lists the source image, region and pixel size of each sample.

`--samples`, `--compartment`, `--stat` and `--no-rds` work as for `to_seurat`.

## To SpatialData

```bash
vollmilch to_spatialdata config.yaml --gates gates.json   # -> vollmilch_out/<YYMMDD>_spatialdata.zarr
```

writes a [SpatialData](https://spatialdata.scverse.org) store for scverse tools (squidpy, spatialdata-plot, napari-spatialdata). Install with the `spatial` extra (see [Install](../README.md#install)).
- table `cells` (AnnData): `X` = raw intensities of the main measure, `layers["asinh"]` with vollmilch's cofactors (`var["cofactor"]`), and `layers["<measure>"]`, `layers["<measure>_asinh"]` for every further measure (e.g. `nucleus_mean`; listed in `uns["vollmilch"]["measures"]`; `--main-only` leaves them out); `obs` = the same columns as the Seurat metadata (sample, position, morphology, `leiden_<res>_<embedding>`, populations and gates), `obsm["spatial"]` (x/y in µm) and `obsm["X_umap_<embedding>[_harmony]"]`. The table annotates the cell masks (`region` = `<sample>_cells`, `object_id` = label value), so masks can be coloured by any column. Names must be plain in SpatialData: a gate `CD3+` becomes `gate_CD3pos`.
- labels `<sample>_cells` and `<sample>_nuclei`: the masks, placed at the sample's position in its image (grid mode: only `<sample>_cells`, the squares).
- shapes `<image>_regions`: the region outlines.
- coordinate systems: one per source image, named after it, in µm. Separate slides (several qptiffs, ROIs) are not overlaid.

Images (`--images`):

| | |
|---|---|
| `link` (default) | No pixels are copied. The store records the source; `vollmilch.read_spatialdata()` opens the store and attaches every image lazily from the original files, aligned with the masks. They are found relative to the store first, so a project folder moved as a whole keeps working, else by their absolute path. `spatialdata.read_zarr()` alone opens the store without images. |
| `crops` | Each sample's bounding box is copied into the store (`<sample>_image`): small for TMA cores and biopsies. `read_spatialdata()` still adds the whole linked images. |
| `full` | Whole images, as multiscale pyramids: the store is self-contained, but holds a full copy of every slide. |
| `none` | No pixels and no image paths recorded. |

```python
import vollmilch, spatialdata_plot  # noqa: F401  (spatialdata-plot adds .pl)
sdata = vollmilch.read_spatialdata("vollmilch_out/261214_spatialdata.zarr")
(sdata.pl.render_images("slide", channel="DAPI")
      .pl.render_labels("Biopsy_A_cells", color="leiden_harmony_1.0_all", table_name="cells")
      .pl.show(coordinate_systems="slide"))
```

`--samples`, `--compartment` and `--stat` work as for `to_seurat`; `--overwrite` replaces an existing store, `-o` writes elsewhere.

---

Previous: [Pixel clusters](pixels.md) · Next: [Output layout](output.md) · [All pages](index.md)
