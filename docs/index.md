# Vollmilch documentation

Installation and a quick start are in the [README](../README.md). These pages follow the pipeline, from the config to the exports, and each one explains one step in detail.

| Page | What it covers |
|---|---|
| [Setup](setup.md) | `vollmilch init`: the questions it asks, the config file, MELC and PNG data |
| [Inputs](inputs.md) | image types, regions and TMA cores, the samples table, cell labels from Seurat or other tools |
| [Segmentation](segmentation.md) | Cellpose-SAM modes, tiling, squares instead of cells (`mode: grid`) |
| [Features and measures](features.md) | the cell table's columns, `measures` (mean, median, ...), positive-marker counts |
| [Spots](spots.md) | spot detection for RNA FISH and other punctate stains |
| [Cofactors](cofactors.md) | asinh cofactors per marker and the ridge-plot viewer to choose them |
| [Embedding](embedding.md) | UMAP, Harmony, Leiden resolutions, re-embedding a gated population |
| [Viewer](viewer.md) | the HTML report: plots, split views, gates, cell thumbnails, Save plot |
| [Back to QuPath](qupath.md) | `vollmilch export`: gated cells as QuPath objects and class tables |
| [Pixel clusters](pixels.md) | clustering pixels instead of cells, without segmentation |
| [Exports](exports.md) | Seurat, SpatialExperiment and SpatialData |
| [Output layout](output.md) | what is in `vollmilch_out/`, and `open_project` for Python |
| [Command reference](commands.md) | every command and option |
