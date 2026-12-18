# Command reference

Every command and option, generated from `vollmilch --help` by `docs/make_commands.py`. `vollmilch <command> --help` shows the same in the terminal, and `-v` / `--verbose` adds debug messages to the log of every command.

[`init`](#init) · [`inspect`](#inspect) · [`samples`](#samples) · [`segment`](#segment) · [`extract`](#extract) · [`cofactors`](#cofactors) · [`pixels`](#pixels) · [`embed`](#embed) · [`report`](#report) · [`to_qupath`](#to_qupath) · [`to_csv`](#to_csv) · [`to_seurat`](#to_seurat) · [`to_spe`](#to_spe) · [`to_spatialdata`](#to_spatialdata) · [`run`](#run)

## init

Write config.yaml: asks for the image and lets you pick channels (--mute: plain template).

More: [Setup](setup.md)

```
vollmilch init [--output OUTPUT] [--mute] [--type qptiff|png_folder|ome_tiff|ome_zarr] [--force]
```

| argument | what |
|---|---|
| `-o, --output` | config file to write; default config.yaml |
| `--mute` | no questions: write the commented template to edit by hand |
| `--type` | image source (default: detected from the image; with --mute qptiff); one of qptiff, png_folder, ome_tiff, ome_zarr |
| `--force` | overwrite an existing config |

## inspect

Show channels, pixel size and samples; check the config.

More: [Setup](setup.md)

```
vollmilch inspect config [--area]
```

| argument | what |
|---|---|
| `config` | config YAML |
| `--area` | also compute region areas |

## samples

Write or extend the samples table (samples.csv next to the config): one row per sample, columns for the experimental design (condition, patient, ...).

More: [Inputs](inputs.md#experimental-design-samplescsv)

```
vollmilch samples config [--columns COLUMNS]
```

| argument | what |
|---|---|
| `config` | config YAML |
| `--columns` | comma-separated columns to add, e.g. condition,patient,run |

## segment

Segment every sample: nucleus and cell masks, QC images (resumable); then vollmilch extract.

More: [Segmentation](segmentation.md)

```
vollmilch segment config [--samples SAMPLES] [--force] [--extract]
```

| argument | what |
|---|---|
| `config` | config YAML |
| `--samples` | comma-separated sample names |
| `--force` | redo segmented samples |
| `--extract` | also extract the features (vollmilch extract) |

## extract

Features, thumbnails and spots of every segmented sample, from the saved masks (resumable; samples are redone when the features, thumbnails or spots settings changed).

More: [Features](features.md)

```
vollmilch extract config [--samples SAMPLES] [--force]
```

| argument | what |
|---|---|
| `config` | config YAML |
| `--samples` | comma-separated sample names |
| `--force` | redo samples that are extracted already |

## cofactors

Suggest asinh cofactors per marker; HTML viewer with ridge plots to tune them.

More: [Cofactors](cofactors.md)

```
vollmilch cofactors config [--from auto|pixels|cells] [--samples SAMPLES] [--max-pixels MAX_PIXELS] [--subtracted p1-cells|p1-pixels] [--output OUTPUT]
```

| argument | what |
|---|---|
| `config` | config YAML |
| `--from` | cells: the segmented cells' intensities (the values that are transformed); pixels: image pixels inside the regions, before segmentation; auto (default): cells once every sample is extracted |
| `--samples` | comma-separated sample names |
| `--max-pixels` | pixels sampled per sample (random windows); default 2000000 |
| `--subtracted` | rule for background-subtracted images (transform.background_subtracted: true, e.g. MELC): cofactor = 1st percentile of the positive cell values (default) or of the positive pixel values; one of p1-cells, p1-pixels |
| `-o, --output` | HTML path (default: &lt;output&gt;/cofactors/cofactors.html) |

## pixels

Cluster pixels instead of cells (no segmentation; after spatiomic) and build a viewer.

More: [Pixel clusters](pixels.md)

```
vollmilch pixels config [--samples SAMPLES] [--refit] [--output OUTPUT]
```

| argument | what |
|---|---|
| `config` | config YAML |
| `--samples` | comma-separated sample names to label (the model is trained on all samples) |
| `--refit` | train a new model instead of reusing &lt;output&gt;/pixels/model.npz |
| `-o, --output` | HTML path (default: &lt;output&gt;/pixels/pixels.html) |

## embed

UMAP + Leiden (Harmony-corrected, or uncorrected without Harmony; one or more resolutions) on all cells or a gated population.

More: [Embedding](embedding.md)

```
vollmilch embed config [--name NAME] [--gates GATES] [--population POPULATION] [--markers MARKERS] [--resolutions RESOLUTIONS] [--measure MEASURE] [--no-harmony] [--report]
```

| argument | what |
|---|---|
| `config` | config YAML |
| `--name` | embedding name (default: all, or the population name) |
| `--gates` | gates JSON saved from the viewer |
| `--population` | embed only this population (needs --gates) |
| `--markers` | comma-separated markers (default: embedding.markers) |
| `--resolutions` | Leiden resolutions, e.g. 0.5,1,2 (default: embedding.leiden_resolution); one leiden_&lt;res&gt; column each |
| `--measure` | measure to embed, e.g. 'nucleus mean' (must be extracted, e.g. one of measures.also; default: measures.main) |
| `--no-harmony` | no Harmony batch correction: uncorrected UMAP and Leiden |
| `--report` | rebuild the report afterwards |

## report

Build the HTML gating viewer.

More: [Viewer](viewer.md)

```
vollmilch report config [--output OUTPUT] [--gates GATES] [--title TITLE]
```

| argument | what |
|---|---|
| `config` | config YAML |
| `-o, --output` | HTML path (default: &lt;output&gt;/report.html) |
| `--gates` | embed these gates as the report's starting gates |
| `--title` | report title (default: report.title or project in the config) |

## to_qupath

QuPath GeoJSON of the gated cells (&lt;image&gt;_cells.geojson): classified by population, with measurements and gate flags.

More: [Back to QuPath](qupath.md)

```
vollmilch to_qupath config gates [--samples SAMPLES] [--only ONLY] [--measurements none|markers|all] [--full-path] [--spots] [--output OUTPUT]
```

| argument | what |
|---|---|
| `config` | config YAML |
| `gates` | gates JSON saved from the viewer |
| `--samples` | comma-separated sample names (default: all) |
| `--only` | write only cells of this population |
| `--measurements` | QuPath measurements per cell: none, markers (raw marker values and spot features) or all (also shape features); default markers |
| `--full-path` | QuPath class = 'Parent: Child' (derived classes) |
| `--spots` | also write the detected spots: &lt;image&gt;_spots.geojson |
| `-o, --output` | output folder (default: &lt;output&gt;/export/&lt;gates name&gt;) |

## to_csv

Class tables of the gated cells: classes.csv (population and gate flags per cell) and population_counts.csv (per sample).

More: [Back to QuPath](qupath.md)

```
vollmilch to_csv config gates [--samples SAMPLES] [--output OUTPUT]
```

| argument | what |
|---|---|
| `config` | config YAML |
| `gates` | gates JSON saved from the viewer |
| `--samples` | comma-separated sample names (default: all) |
| `-o, --output` | output folder (default: &lt;output&gt;/export/&lt;gates name&gt;) |

## to_seurat

Seurat object (&lt;YYMMDD&gt;_seurat.rds, if R with Seurat is installed) or the matrix files to build one.

More: [Exports](exports.md#to-seurat)

```
vollmilch to_seurat config [--gates GATES] [--compartment COMPARTMENT] [--stat STAT] [--assay ASSAY] [--samples SAMPLES] [--no-rds] [--main-only] [--output OUTPUT]
```

| argument | what |
|---|---|
| `config` | config YAML |
| `--gates` | gates JSON: adds population, population_path and gate_&lt;name&gt; to the metadata |
| `--compartment` | main measure's compartment (default: measures.main) |
| `--stat` | main measure's stat (default: measures.main; must be extracted) |
| `--assay` | Seurat assay name; default Protein |
| `--samples` | comma-separated sample names (default: all) |
| `--no-rds` | only write the files, do not run R |
| `--main-only` | only the main measure, not measures.also |
| `-o, --output` | output folder (default: &lt;output&gt;/seurat) |

## to_spe

Bioconductor SpatialExperiment (&lt;YYMMDD&gt;_spe.rds, if R with SpatialExperiment is installed) or the matrix files to build one.

More: [Exports](exports.md#to-spatialexperiment)

```
vollmilch to_spe config [--gates GATES] [--compartment COMPARTMENT] [--stat STAT] [--samples SAMPLES] [--no-rds] [--main-only] [--output OUTPUT]
```

| argument | what |
|---|---|
| `config` | config YAML |
| `--gates` | gates JSON: adds population, population_path and gate_&lt;name&gt; to colData |
| `--compartment` | main measure's compartment (default: measures.main) |
| `--stat` | main measure's stat (default: measures.main; must be extracted) |
| `--samples` | comma-separated sample names (default: all) |
| `--no-rds` | only write the files, do not run R |
| `--main-only` | only the main measure, not measures.also |
| `-o, --output` | output folder (default: &lt;output&gt;/spe) |

## to_spatialdata

Scverse SpatialData store (.zarr): cell table, masks, region outlines, and the images linked or copied (needs vollmilch[spatial]).

More: [Exports](exports.md#to-spatialdata)

```
vollmilch to_spatialdata config [--gates GATES] [--images link|crops|full|none] [--compartment COMPARTMENT] [--stat STAT] [--samples SAMPLES] [--overwrite] [--main-only] [--output OUTPUT]
```

| argument | what |
|---|---|
| `config` | config YAML |
| `--gates` | gates JSON: adds population, population_path and gate_&lt;name&gt; to the cell table |
| `--images` | link (default): no pixels copied, vollmilch.read_spatialdata() attaches the source images; crops: copy each sample's bounding box; full: copy whole images as pyramids; none |
| `--compartment` | main measure's compartment (default: measures.main) |
| `--stat` | main measure's stat (default: measures.main; must be extracted) |
| `--samples` | comma-separated sample names (default: all) |
| `--overwrite` | replace an existing store |
| `--main-only` | only the main measure, not measures.also |
| `-o, --output` | store path (default: &lt;output&gt;/&lt;YYMMDD&gt;_spatialdata.zarr) |

## run

Segment + extract + embed + report.

More: [Quick start](../README.md#quick-start)

```
vollmilch run config [--force] [--no-embed]
```

| argument | what |
|---|---|
| `config` | config YAML |
| `--force` | redo segmented and extracted samples |
| `--no-embed` | skip the embedding |

---

Previous: [Output layout](output.md) · [All pages](index.md)
