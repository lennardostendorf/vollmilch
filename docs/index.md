# Vollmilch documentation

Installation and a quick start are in the [README](../README.md). These pages follow the pipeline, from the config to the exports, and each one explains one step in detail.

| Page | What it covers |
|---|---|
| [Setup](setup.md) | `vollmilch init`: the questions it asks, the config file, MELC and PNG data |
| [Inputs](inputs.md) | image types, regions and TMA cores, the samples table, cell labels from Seurat or other tools |
| [Segmentation](segmentation.md) | modes, Cellpose models (Cellpose-SAM, CellposeDINO), tiling, squares instead of cells (`mode: grid`) |
| [Features and measures](features.md) | the cell table's columns, `measures` (mean, median, ...), positive-marker counts |
| [Spots](spots.md) | spot detection for RNA FISH and other punctate stains |
| [Cofactors](cofactors.md) | asinh cofactors per marker and the ridge-plot viewer to choose them |
| [Embedding](embedding.md) | UMAP, Harmony, Leiden resolutions, re-embedding a gated population |
| [Viewer](viewer.md) | the HTML report: plots, split views, gates, cell thumbnails, Save plot |
| [Back to QuPath](qupath.md) | `vollmilch to_qupath` and `to_csv`: gated cells as QuPath objects and class tables |
| [Pixel clusters](pixels.md) | clustering pixels instead of cells, without segmentation |
| [Exports](exports.md) | Seurat, SpatialExperiment and SpatialData |
| [Output layout](output.md) | what is in `vollmilch_out/`, and `open_project` for Python |
| [Command reference](commands.md) | every command and option |

## Writing these pages

All Milchprodukte packages (vollmilch, quattropak, burrata) keep their documentation in the same shape:

- **README**: banner, one sentence on what the package does, the workflow figure, Install, Quick start, a Documentation table with one row per page, Milchprodukte, License. Details belong on a page, not in the README.
- **One page per step**, in the order of use. Each starts with `# <Step>`, then one or two sentences on what the step does and the command that runs it, then its settings or options and the files it writes. The last line links to the previous and next page and to this index.
- A new page goes into the table above and the README's Documentation table, in its place in the order.
- Links are relative (`[Batch](batch.md)`, `[Install](../README.md#install)`); images and the scripts that draw them live in `docs/images/`.
- `commands.md` is written by `docs/make_commands.py` from the command-line parser; run it after changing a command or option.
- `tests/test_docs.py` fails on a link or `#anchor` that points nowhere, a page missing from either table, or an out-of-date `commands.md`.
