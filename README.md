<p align="center"><img src="docs/vollmilch_banner.png" alt="Vollmilch" width="520"></p>

# Vollmilch

Segmentation, per-cell features and interactive gating for multiplex histology, with a round trip to QuPath.

![Vollmilch workflow](docs/vollmilch_workflow.png)

The report is a single HTML file with no server and no internet connection needed, so it can be emailed or put on a shared drive. Gates are kept in the browser and saved as a small JSON file that anyone can load into the same report or apply with `vollmilch export`.

**Status: beta.** Please report problems and suggestions as [GitHub issues](https://github.com/lennardostendorf/vollmilch/issues).

## Install

Use **Python 3.11 or 3.12**. Newer Python versions often lack prebuilt packages for parts of the stack (h5py, torch, scikit-image), so pip tries to compile them and fails. Install into a fresh environment, e.g. with conda/mamba:

```bash
mamba create -n vollmilch python=3.12 -y && mamba activate vollmilch
pip install "vollmilch[all] @ git+https://github.com/lennardostendorf/vollmilch"
vollmilch --version
```

or as a standalone command with [uv](https://docs.astral.sh/uv/): `uv tool install --python 3.12 "vollmilch[all] @ git+https://github.com/lennardostendorf/vollmilch"`.

The SpatialData export (`vollmilch to_spatialdata`) needs the extra `spatial` (Python 3.12, a large dask/geopandas stack, so not part of `all`): `pip install "vollmilch[all,spatial] @ git+https://github.com/lennardostendorf/vollmilch"`.

## Quick start

Make a project folder with your images in a `data` subfolder, and run every command from the project folder:

```
my_project/
  data/            images, plus QuPath region outlines
  config.yaml      settings, written by vollmilch init and then edited
  samples.csv      optional: one row per sample with condition, patient, ... (experimental design)
  vollmilch_out/   all results, created by vollmilch
```

`vollmilch init` asks a few questions and writes `config.yaml`, a commented settings file:

1. the image file or folder (Tab completes paths; the type is detected, the pixel size read from the file or asked for),
2. the nuclear channel, picked from the channels it just read,
3. the regions: whole images, a QuPath GeoJSON (files found next to the images are offered) or a label mask,
4. the segmentation mode (`nuclei`, `expand`, `cells`, or `grid` for squares instead of cells; for `cells` the membrane channels, for `grid` the square size),
5. the main measure (cell mean by default; or e.g. cell median, nucleus mean) and the measures also taken (e.g. nucleus mean),
6. channels to leave out (Blank, Empty, autofluorescence are pre-ticked) and thumbnail channels,
7. the asinh cofactor: one value for all markers (a value suggested from the image's pixels is offered, with typical values for other data), or per-marker values from `vollmilch cofactors` (see Cofactors),
8. the experimental design, if there is no `samples.csv` yet: the columns to describe the samples (e.g. `condition, patient, run`); it then writes `samples.csv` next to the config, one row per sample found, for you to fill in,
9. with a samples table: the Harmony batch columns (`sample`, any of its columns, several, or none).

Channel lists are toggled in the terminal: arrow keys move, space ticks, `a` ticks all or none, Enter confirms (on Windows: type the numbers). Everything else keeps the defaults in the file, with comments to change them later; a `samples.csv` next to the config or the images is used automatically and the nuclear stain is left out of the UMAP. At the end it lists the samples it found. `vollmilch init --mute` writes the plain template instead, to edit by hand (also what happens when input is not a terminal). Relative paths in the config count from the config file. `vollmilch inspect` then checks that the images, channels and regions are found, before anything long runs.

**MELC data:** answer the pixel-size question with 0.325 µm/px if the files carry none, and measure markers in the whole cell. PNG exports: one PNG per marker, file name = marker name, each field of view in its own folder `data/<fov>/<marker>.png`.

```bash
cd my_project
vollmilch init                                  # questions; or --mute [--type qptiff|ome_tiff|ome_zarr|png_folder]
vollmilch inspect config.yaml                   # channels, pixel size, samples; checks channel names
vollmilch samples config.yaml --columns condition,patient   # optional: samples.csv for the experimental design
vollmilch segment config.yaml                   # masks + QC images; resumable; --samples A,B  --force  --extract
vollmilch extract config.yaml                   # features, thumbnails, spots from the masks; resumable; --samples  --force
vollmilch cofactors config.yaml                 # optional: tune asinh cofactors -> vollmilch_out/cofactors/cofactors.html
vollmilch embed config.yaml
vollmilch report config.yaml                    # -> vollmilch_out/report.html
# gate in the browser, click "Save gates"
vollmilch export config.yaml 261214_report_gates.json  # -> vollmilch_out/export/261214_report_gates/
```

`vollmilch run config.yaml` does segment + extract + embed + report in one go. `segment` only makes the masks (check `vollmilch_out/qc/` before going on); `extract` measures the cells from them. Changing `features`, `thumbnails` or `spots` needs only `vollmilch extract` (or `vollmilch run`) again: samples whose settings changed are redone, and so are samples whose stored thumbnails have other channels than `thumbnails.channels`; `--force` redoes all. `vollmilch to_seurat config.yaml` exports the cells to Seurat, `vollmilch to_spe config.yaml` to a SpatialExperiment, `vollmilch to_spatialdata config.yaml` to SpatialData, and `vollmilch pixels config.yaml` clusters pixels instead of cells, without segmentation (see below). `segmentation.mode: grid` analyses squares of tissue instead of cells (see Segmentation).

To try it without your own data, on a synthetic slide with two biopsies (the report ends up in `demo_out/report.html`):

```bash
git clone https://github.com/lennardostendorf/vollmilch && cd vollmilch
python tests/make_synthetic.py data && vollmilch run examples/demo_synthetic.yaml
```

## Inputs

| `source.type` | what | channel names | pixel size |
|---|---|---|---|
| `qptiff` | Akoya / PerkinElmer `.qptiff`, or a folder of them (one image each) | `<Biomarker>` / `<Name>` of each page | TIFF resolution tags |
| `png_folder` | one image per channel (`.png`, also `.tif`); one folder = one image, or a folder of such folders | file name (`channel_name_regex` strips prefixes like `01_`) | **`pixel_size_um` required** |
| `ome_tiff` | one `.ome.tif` or a folder of them; a file with several images (ROIs or scenes, e.g. from MCD Viewer or bfconvert) gives one image per series, named `<file>_<OME image name>` (or `<file>_s<n>`); label/macro images are skipped | OME `Channel Name` of that image | OME `PhysicalSizeX` of that image |
| `ome_zarr` | OME-Zarr (OME-NGFF 0.4 or 0.5): one `.ome.zarr`, a bioformats2raw folder (its series; label/overview series are skipped) or a folder of `.zarr` images | `omero` channel labels, else the bioformats2raw OME-XML | `scale` of the full-resolution level with the axis `unit` |

Large files are read lazily, one channel and one region at a time. OME-Zarr is read with zarr-python ≥ 3 (local folders; NGFF 0.4 uses the Zarr v2 format, 0.5 the v3 format), so no `ome-zarr` package is needed.

With several `qptiff`/`ome_tiff`/`ome_zarr` images, channels are matched by name (they may come in a different order; channels missing from some files are left out with a warning). All images share one pixel size: files that differ by more than 1% are refused, unless `pixel_size_um` is set, which then applies to all of them.

For PNG sources, vollmilch writes `vollmilch_out/images/<image>.ome.tif` (all channels, named, with pixel size). Open that in QuPath so the exported cells line up.

**Regions** (each region becomes a sample):
- `geojson`: QuPath annotations (select them, *File ▸ Export objects as GeoJSON*). The sample name is the annotation name, falling back to its class. With several images, put `{image}` in the path. Tissue microarrays: dearrayed TMA cores or one annotation per core give one sample per core; annotations with the same name are merged into one sample (a core in two pieces), cores marked missing are skipped, and so are detections and cells in the file. Overlapping regions of one image are reported by `vollmilch inspect`, because their cells would be counted twice.
  `path` can also name several files per image: a folder (`data/{image}/`: every `.geojson` in it) or a pattern (`data/{image}_*.geojson`). An unnamed annotation that is alone in its file is then named after the file; a name used in several files of one image gets the file name as a prefix.
- `label_image`: a mask image of the same size; every non-zero label is a region.
- `none`: whole images.

Cells are kept if their centroid lies inside the region. Pixels outside the region are blanked before segmentation, so neighbouring biopsies don't leak in.

Only the samples these settings define are used. Sample folders that an earlier run with other regions left in `vollmilch_out/samples/` are ignored by `embed`, `report`, the exports and `open_project` (the log names them); move or delete them to tidy up.

**Experimental design.** `samples_table` (CSV with a `sample` column plus e.g. `patient`, `condition`, `run`) describes the samples. Its columns are colour-by options in the viewer, can be Harmony batch keys (`embedding.batch_key`), and are carried into every export (Seurat metadata, SpatialExperiment colData, SpatialData obs). `vollmilch samples config.yaml --columns condition,patient` writes it next to the config, with one row per sample found and the columns empty, and points the config at it. Run it again after adding images or to add a column: new samples and columns are added, filled-in values stay. `vollmilch inspect` reports samples without a row and empty batch-key cells; `embed` stops on empty batch-key cells.

**Cell labels from other tools.** `cell_labels` (a CSV, or a list of them) brings per-cell annotations back into vollmilch, e.g. cell types annotated in Seurat after `vollmilch to_seurat`. The file has a `cell_id` column with vollmilch's cell IDs (`<sample>:<object id>`, the cell names of the Seurat export) and one column per annotation; text values are fine. Each column becomes a category in the report (colour by it; *Clusters → gates* makes one gate per cell type to gate inside, as with Leiden clusters) and is carried into every export like a `samples_table` column. Cells the file does not list get `NA`, with a warning; so do IDs of cells that no longer exist (segmentation changed). Column names must not clash with the cell table (`sample`, `samples_table` columns, ...) or start with `leiden` or `gate_`. `vollmilch inspect` shows the file and IDs that name no sample of the config. From a Seurat object (cell names unchanged, so not after `merge()` or `RenameCells()` added prefixes):

```r
write.csv(data.frame(cell_id = colnames(obj), celltype = obj$celltype), "celltypes.csv", row.names = FALSE)
# several columns: data.frame(cell_id = colnames(obj), obj@meta.data[, c("celltype", "state")])
```

```yaml
cell_labels: celltypes.csv          # next to the config
```

Then `vollmilch report config.yaml` (no new segmentation or embedding needed). Every command that loads the cells (`report`, `embed`, the exports) and `vollmilch inspect` also writes the merged labels to `vollmilch_out/cell_labels.parquet` (with the source files and their dates), where `quattropak --vollmilch` finds them; after changing the CSV, run one of them again.

## Segmentation

| `segmentation.mode` | objects | compartments |
|---|---|---|
| `nuclei` | Cellpose-SAM on the nuclear channel | nucleus |
| `expand` | nuclei + a ring of `expand_um` (like QuPath cell expansion) | nucleus, cell, cytoplasm |
| `cells` | nuclei **and** whole cells (Cellpose-SAM on `cyto_channels` + nuclear channel), matched by overlap. Unmatched nuclei become expanded cells (`keep_unmatched_nuclei`). | nucleus, cell, cytoplasm |
| `grid` | squares of `grid_px` pixels instead of cells; no Cellpose (see below) | cell (= the square) |

Regions are normalised once (percentiles over the whole region) and segmented in `tile_px` windows with `overlap_px` overlap. Each object comes from the window whose core contains its centroid, so no object is cut at a seam. `overlap_px` must be larger than the biggest cell diameter in pixels. Check `vollmilch_out/qc/<sample>_segmentation.png` (nuclei cyan, cells magenta).

### Squares instead of cells (`mode: grid`)

When cells are hard to segment (dense or poorly stained tissue), or the question is about tissue regions and niches rather than cell types, `mode: grid` cuts the tissue into squares of `grid_px` pixels, like the grid patches of [CORAL](https://github.com/mahmoodlab/CORAL). Each square is one object, so everything after segmentation works as for cells: features, embedding, Leiden, gating, export, Seurat and SpatialData. Leiden clusters are then tissue niches, mixtures of the cells in a square, rather than cell types.

```yaml
segmentation:
  mode: grid
  grid_px: 64                     # 64 px = 20.8 µm at 0.325 µm/px; about 20 µm squares hold a few cells
```

- The squares are aligned to the image's pixel (0, 0), not to each region, so squares of neighbouring regions and TMA cores line up with each other and with a QuPath tile grid. Squares are clipped to the region outline; a square is kept if at least `grid_min_region_fraction` (default 0.5) of it lies inside the region.
- **Tissue filter.** A square must also be at least `grid_min_tissue_fraction` (default 0.25; 0 keeps every square) tissue. A pixel is stained if it is above its channel's Otsu threshold, or above 0 when `transform.background_subtracted` is true; tissue is where at least `grid_tissue_threshold` (0.1) of the pixels within about `grid_tissue_smooth_um` (5 µm) are stained in any of `grid_tissue_channels`. By default these are the nuclear channel, plus every feature channel for background-subtracted images (in MELC lung, DAPI alone misses thin alveolar walls). Because the rule counts stained pixels rather than averaging intensity, tissue that fills the whole region is not split into bright and dim parts. Check `vollmilch_out/qc/<sample>_grid.png`: tissue green, kept squares outlined, dropped parts dimmed.
- Markers are measured over each square's pixels inside the region (`<marker>:cell:<stat>`); nucleus and cytoplasm compartments, shape features and the nuclear texture are dropped. Each square gets `grid_row` and `grid_col` (in the image's grid), `cell:area_um2` (inside the region), `cell:region_fraction` and `cell:tissue_fraction`. In the viewer, these columns form the *Square* group, so you can gate on `tissue_fraction`.
- Spots are counted per square (`spots.assign` is set to `cell`).
- Thumbnails show the square with a margin. When that is wider than 80 px, they are binned down (e.g. 2 × 2 for 128 px squares), so the report stays small.
- `vollmilch export` writes the squares as QuPath *tile* objects with exact square outlines.
- Cellpose is not needed, nor is the `segment` extra. On a 2,000 × 2,000 px, 33-channel MELC field, `vollmilch run` took 7 s for 858 squares of 64 px.

`vollmilch pixels` (below) is the per-pixel counterpart: it clusters single pixels rather than squares.

## Features (`samples/<sample>/cells.parquet`)

- `<marker>:<compartment>:<stat>`: raw intensity (stats `mean`, the default, `median`, `max`, `sd`, or any percentile `p1` … `p99`, e.g. `p90`, `p99`) in `nucleus`, `cell` (the whole cell, nucleus included), `cytoplasm` (cell minus nucleus). Which ones are set in one place, `measures` (see below). The median ignores bright specks and signal spilling in from neighbours. In background-subtracted images (most pixels exactly 0, e.g. MELC), though, a cell's median is 0 unless more than half of its pixels are stained, which loses membrane markers and small stained areas: keep `mean` there.
- `<marker>:<compartment>:pos`: the share of the object's pixels above 0, always extracted (output from older versions gets it with `vollmilch extract --force`). Add e.g. `cell pos` to `measures.also` to plot it per marker.
- `nucleus:*`: area, perimeter, circularity, eccentricity, solidity, axes, aspect ratio; DAPI integrated intensity, CV, gradient, local SD, bright-chromatin fraction
- `cell:*`: the same shape features, plus nucleus/cell area ratio
- `x_px, y_px` (image pixels) and `x_um, y_um`
- `spots:<channel>:*` with spot detection (below)
- `mode: grid`: `grid_row`, `grid_col`, `cell:area_um2`, `cell:region_fraction`, `cell:tissue_fraction` instead of the shape features

**Measures.** `measures` in the config sets which marker values are taken, as `<compartment> <stat>`:

```yaml
measures:
  main: cell mean               # embedding, cofactors, first in the viewer, main assay of the exports
  also: [nucleus mean]          # also extracted, shown in the viewer and exported
```

`vollmilch init` asks for both. To switch e.g. from mean to median, change `main` and run `vollmilch extract`, `vollmilch cofactors` (the suggestions depend on the measure), `embed` and `report`. Configs without `measures` keep using `features.compartments`/`stats`, `embedding.compartment`/`stat` and `report.compartments`/`stats`; with `measures`, those keys are ignored (with a warning).

Tables are Parquet (`arrow::read_parquet()` in R). The viewer and the embedding use `asinh(value / cofactor)`, with per-marker cofactors in `transform.cofactors`.

**Positive markers.** The viewer (group *Positive markers*) and the exports (`cell_n_positive`, `nucleus_n_positive`) also count how many markers each cell and nucleus is positive for, e.g. to find cells without any positive marker. Counted are the embedding markers (`embedding.markers` minus `embedding.exclude`, so DAPI only if it is in the embedding). With `transform.background_subtracted: true`, a marker counts when at least `features.positive_fraction` (default 0.1) of the compartment's pixels are above 0; otherwise when `asinh(value / cofactor)` (of the main measure's stat) is at least `features.positive_asinh` (default 1). The count is computed whenever cells are loaded, so changing the thresholds needs no new segmentation.

## Spots

For RNA FISH or other punctate stains, list the channels in `spots.channels` (`vollmilch init` does not ask for them); `vollmilch extract` then detects spots in them:

1. The channel is smoothed (`sigma_px`) and broad background is removed with a white top-hat of radius `background_um` (choose it larger than a spot, or than a nuclear RNA cloud).
2. Spots are local maxima above a threshold: `threshold: auto` = median + `k` × MAD of the top-hat inside the region (in background-subtracted images, where most pixels are exactly 0, of the positive values), or a fixed number.
3. Each spot is measured: `peak` (top-hat), `raw_peak`, `integ` (positive top-hat summed within `integ_radius_um`), `area` (pixels ≥ half the peak within `area_radius_um`) and `depth_um` (distance from the edge of its object; negative = outside).
4. A spot belongs to the nucleus (`assign: nucleus`, default) or cell (`assign: cell`) under its peak pixel. Masks are not dilated, so spots next to a nucleus stay outside it.

Per cell: `spots:<channel>:count`, `sum_integ`, the brightest spot's `top_integ`, `top_peak`, `top_area`, `top_depth` (0 without a spot), and `tophat_max` (brightest top-hat pixel in the object, independent of the threshold). They appear in the viewer as the group *Spots: <channel>*, so a spot-positive gate is a gate on e.g. `count` × `top_integ`. Thumbnails mark the detected spots with cyan rings (*spots* next to *outline*).

Check `vollmilch_out/qc/<sample>_spots_<channel>.png` (orange rings: spots in an object, cyan: outside) and `vollmilch_out/spots/summary.csv`: threshold, spot counts, % of objects with a spot, spot density outside objects, and `pct_chance`, the % of objects that would catch at least one spot by chance at that density (a baseline for "has a spot" gates). To try another `k` or threshold without segmenting again: `vollmilch extract`.

## Cofactors

`vollmilch cofactors config.yaml` suggests an asinh cofactor for every marker and writes `vollmilch_out/cofactors/cofactors.html`: one ridge plot per marker (one ridge per sample) with a slider to try other cofactors. *Download cofactors.csv* saves the chosen values; put the file next to the config and point to it:

```yaml
transform:
  cofactor: 5                 # markers not in the file
  cofactors: cofactors.csv    # columns marker,cofactor (others ignored); or a mapping {CD3: 20}
```

The file may be named in the config before it exists, e.g. right after `vollmilch init`. Until it does, `init`, `inspect`, `segment`, `extract`, `pixels` and `cofactors` run normally (they don't use cofactors), and `embed`, `report`, `export`, `to_seurat`, `to_spe` and `run` stop and say so. Once every sample is extracted, `vollmilch cofactors` saves its suggestions to that file, so the pipeline can go on right away; to change them, save the viewer's table over it. An existing file is never overwritten.

Values well below the cofactor stay near-linear and compressed around 0, values above it are log-scaled. The suggestion is computed per sample (▲ on each ridge); the marker suggestion is the median over samples. The rule depends on `transform.background_subtracted` (asked by `vollmilch init`; default `false`):

- **`false`, measurable background** (raw or offset intensities): background mode + 3 × background SD, measured on the low side of the histogram peak, where positive cells don't reach. On simulated data this gives the usual values: about 5 for CyTOF-like counts, 1–5 for IMC-like counts, and just above the offset for raw fluorescence. Saturated pixels are ignored. If the tallest peak is not background (a marker on most cells), the viewer warns.
- **`true`, background subtracted** (background set to exactly 0, as in the standard MELC preprocessing): every marker's cofactor is the **1st percentile of its positive (> 0) cell values**. This is not guessed from the data: a few cells at exactly 0 also occur in images that are not subtracted. If many values are exactly 0 while the setting is `false`, the log and the viewer point to it. This puts every cell with any signal into the log-scaled range, well apart from the cells at 0. `--subtracted p1-pixels` uses the 1st percentile of the positive pixel values instead: larger cofactors (about the faintest stain that survived the subtraction), so cells with only a few stray positive pixels stay near 0; it also works before segmentation. With the default rule, run `vollmilch cofactors` after `vollmilch extract`.

- `--from auto` (default) uses the cells once every sample is extracted, otherwise pixels.
- `--subtracted p1-cells|p1-pixels`: the rule when `transform.background_subtracted` is `true` (default `p1-cells`).
- `--from pixels` samples up to `--max-pixels` pixels per sample in random windows inside the regions, so it works before segmentation. Pixels are noisier than cell means, so these suggestions err on the high side.
- `--from cells` uses the segmented cells' intensities (the main measure), the values that are actually transformed.
- `suggested.csv` (a valid cofactor file, plus the method per marker) and `per_sample.csv` (suggestion, method, background and SD, both 1st percentiles, share of zeros per sample and marker) are written alongside.

New cofactors need `vollmilch embed` and `vollmilch report`, not a new segmentation. Choose them before gating: gates are drawn in asinh units and do not follow a changed cofactor. `vollmilch inspect` warns about cofactor markers that are not channel names.

## Embedding

`vollmilch embed` z-scores the chosen markers (optionally plus morphology), runs PCA, then neighbours → UMAP → Leiden on the Harmony-corrected PCA (`embedding.batch_key`: `sample`, any `samples_table` column, or a list of them, e.g. `[patient, run]`, which Harmony corrects for together; a key with only one value is left out). With Harmony, only the corrected UMAP and clusters are computed and shown (`umap_harmony`, `leiden_harmony_<res>`); without (`batch_key: null`, `vollmilch embed --no-harmony`, or only one batch) the uncorrected ones (`umap`, `leiden_<res>`). Embeddings from vollmilch 0.1.0b7 and earlier hold both; their uncorrected columns are left out when Harmony results exist, so gates drawn on them show ⚠ in the viewer. Above `max_cells`, UMAP runs on a random subset and Leiden labels are transferred to all cells by kNN.

Leiden runs once per resolution in `embedding.leiden_resolution`: one number or a list, e.g. `[0.5, 1.0, 2.0]` (or `vollmilch embed config.yaml --resolutions 0.5,1,2` for one run). Each gives its own column, `leiden_<res>` and `leiden_harmony_<res>` (`leiden_0.5`, `leiden_harmony_2.0`, …), also with a single resolution. Neighbours and UMAP are computed once, so extra resolutions cost little. Embeddings made by earlier versions (`leiden`, `leiden_harmony`) are read as `leiden_<their resolution>`.

The markers' values are the main measure (`measures.main`). After changing it, run `vollmilch embed` and then `vollmilch report` (or `embed --report`): the report only shows a new embedding once it is rebuilt, and warns when the `all` embedding was made from another measure. `--measure` embeds any extracted measure, e.g. one of `measures.also`, without changing the main one; give it its own name to keep both:

```bash
vollmilch embed config.yaml --measure "nucleus mean" --name nucleus --report
```

Re-embed a gated population (e.g. only immune cells, with immune markers):

```bash
vollmilch embed config.yaml --gates gates.json --population Immune --markers CD3,CD4,CD8,CD20,CD68 --report
```

Every embedding appears in the viewer's UMAP menu with its measure ("Immune · Harmony · cell mean", …), and each resolution as a colour option: `leiden harmony 1.0 all`, `leiden 0.5 Immune` (an embedding without Harmony), …

## Viewer

- **Plot** any two features (markers, morphology, UMAPs, position), with optional log axes. Each axis and the colour have two menus: the category (*Cell mean*, *Nucleus mean*, …, *Cell shape*, *Embedding*, …; the main measure first) and the feature in it. Switching the category keeps the marker, e.g. from CD3 cell mean to CD3 nucleus mean. Colour by sample, metadata, Leiden, population or any feature. Dot size follows the number of plotted cells (*auto*) or is set by hand, 0.5–16 px. *Spatial* shows x/y in µm in QuPath orientation.
- **Split by** a sample, a samples-table column, a Leiden clustering, the image or the population: one plot per group, two side by side and the rest below (the plot area scrolls; up to 24 groups). Marker and UMAP axes share one range across the plots; in *Spatial* each plot is zoomed to its own cells. Gates drawn in any of the plots apply to all cells, and each plot labels the gate with its own count.
- **Gates**: rectangle (edges dragged onto the plot border are open-ended) or polygon. A new gate is a child of the population being shown. Click a population to show it and gate further inside it (hierarchy, breadcrumb navigation). Gates on UMAP axes only include cells that are part of that embedding.
- **Cell panel**: hovering over a dot shows that cell's thumbnail, population, the plotted values and the thumbnail-channel intensities in the right panel. Clicking a cell shows its position and *Copy QuPath snippet*: a script that, run in QuPath's script editor with that image open, centres the viewer on the cell (and selects it once the export is imported). *Snap to cells with thumbnails* (on by default) picks the nearest cell that has a stored thumbnail. Hovering a gallery tile does the same.
- **Cells**: click a point, drag a box, or take random cells of the shown population. The thumbnails show any number of channels, each with its own colour and black/white points, plus nucleus and cell outlines of the centred object.
- **Cluster gates**: *Clusters → gates* (Populations panel) adds one gate per Leiden cluster (or per value of another column, e.g. the sample) inside the population being shown, coloured as in the Leiden colouring. They work like drawn gates: gate inside a cluster, rename it, export it. Running `vollmilch embed` again renumbers the clusters, so `vollmilch export` (and the other exports) warn when gates were made on older clusters.
- **Merging**: renaming a population to the name of another one with the same parent merges the two. Clusters of one column become one gate with both clusters; drawn gates, also on different axes, and mixtures become one population holding the cells of either (each shape is drawn on its own axes). Gates inside the merged population move into the result.
- **Tables**: counts and % of parent / % of all per sample (CSV).
- **Save plot** (above the plot) downloads the plot as shown, with a colour legend on its right and the gates: *PNG 2× / 4× / 8×* (drawn again at that multiple of the screen size) or *SVG* (axes, text, gates and legend as editable vectors, the dots as one embedded high-resolution image so the file stays small). Split views are saved whole, also the panels scrolled out of view; hover and selection rings are left out. File name: `<YYMMDD>_<title>_<view>.png|svg`, e.g. `261217_tonsil_CD3_vs_CD20_by-sample.svg`.
- **Save gates** downloads the JSON (`<YYMMDD>_<title>_gates.json`). Gates also persist in the browser's storage for that report. *Load gates* applies a JSON from a colleague. `vollmilch report --gates g.json` builds a report that opens with those gates.

Each sample is capped at `report.max_cells_per_sample` cells (random subset, cells with thumbnails first). The viewer's percentages are then estimates; `vollmilch export` always uses every cell.

## Back to QuPath

`vollmilch export config.yaml gates.json` writes, per gates file:
- `<image>_cells.geojson`: one QuPath *cell* per object (cell outline + `nucleusGeometry`; *detections* in nuclei mode, *tiles* in grid mode). Each has its name (= `cell_id`), a classification (deepest population, in the gate colour), raw marker measurements and `Gate: <name>` 0/1 columns. Drag it onto the image in QuPath (or *File ▸ Import objects*). Options: `--only <population>`, `--measurements none|markers|all`, `--full-path` (class `Parent: Child`, i.e. QuPath derived classes).
- `classes.csv` (cell_id, population, path, x/y px, gate flags) and `population_counts.csv` (per sample: count, parent count, % parent, % total).
- with `--spots`: `<image>_spots.geojson`, every detected spot as a small detection (class `<channel> spot`) with its measurements. Spot features of the cells are part of the marker measurements.

Population assignment in the export uses the same arithmetic as the viewer. On the test data both agree cell by cell. To re-classify cells already in QuPath after changing gates, run `qupath/import_classes.groovy` with the new `classes.csv`.

## Pixel clusters

```bash
vollmilch pixels config.yaml          # -> vollmilch_out/pixels/pixels.html
```

clusters pixels instead of cells, so no segmentation is needed and nothing depends on where cell borders are drawn. The method follows [spatiomic](https://spatiomic.org):

1. Pixels are sampled from every region (`pixels.train_pixels` per sample).
2. Each channel is clipped to percentiles and scaled to 0–1, with the settings fitted once and applied to every image.
3. A self-organising map is trained on the sample (`pixels.som`, default 40 × 40 nodes); each node is a typical pixel profile.
4. The nodes are clustered with Leiden (`pixels.resolution`).
5. Every pixel gets the cluster of its nearest node.

In background-subtracted images (e.g. MELC), pixels with no signal in any channel are set aside as background, and clipping keeps the low end (`clip: auto`). Clusters with almost no signal in any marker are drawn grey.

The viewer shows the cluster map of each sample (tick to show, click to highlight, hover for the cluster), the mean intensity of every marker per cluster, cluster abundance per sample, and which clusters lie next to each other more or less often than their share predicts. `vollmilch_out/pixels/` also holds label images (`labels/<sample>.tif`, 0 = background, and a coloured `.png`), `clusters.csv`, `abundance.csv` and `neighbors.csv`.

The model is saved (`model.npz`) and reused, so samples added later get the same clusters; `--refit` trains a new one. Rare cell types may need a higher `pixels.resolution` to get a cluster of their own. On a 2,000 × 2,000 px, 33-channel MELC field, training took 14 s and labelling 6 s on a laptop CPU. For whole slides, `pixels.bin: 2` or `4` labels blocks of 2 × 2 or 4 × 4 pixels. torch is used on a GPU (CUDA or Apple MPS) when installed.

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

writes a [SpatialData](https://spatialdata.scverse.org) store for scverse tools (squidpy, spatialdata-plot, napari-spatialdata). Install with the `spatial` extra (see Install).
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

## Output layout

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
  export/<gates>/  <image>_cells.geojson  classes.csv  population_counts.csv  <image>_spots.geojson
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

## Milchprodukte

<p align="center"><img src="docs/milchprodukte/milchprodukte_banner.png" alt="Milchprodukte" width="440"></p>

Vollmilch is the main tool of the Milchprodukte family of multiplex histology software, together with [quattropak](https://github.com/lennardostendorf/quattropak) (figures) and burrata (neighbourhood analysis). The family logo, in SVG and PNG, and the script that draws it are in [docs/milchprodukte](docs/milchprodukte).

## License

MIT
