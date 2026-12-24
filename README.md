<p align="center"><img src="docs/images/vollmilch_banner.png" alt="Vollmilch" width="520"></p>

# Vollmilch

Segmentation, per-cell features and interactive gating for multiplex histology, with a round trip to QuPath.

![Vollmilch workflow](docs/images/vollmilch_workflow.png)

The report is a single HTML file with no server and no internet connection needed, so it can be emailed or put on a shared drive. Gates are kept in the browser and saved as a small JSON file that anyone can load into the same report or apply to all cells with `vollmilch to_qupath` and `vollmilch to_csv`.

**Status: beta.** Please report problems and suggestions as [GitHub issues](https://github.com/lennardostendorf/vollmilch/issues).

## Install

Use **Python 3.11 or 3.12**. Newer Python versions often lack prebuilt packages for parts of the stack (h5py, torch, scikit-image), so pip tries to compile them and fails. Install into a fresh environment, e.g. with conda/mamba:

```bash
mamba create -n vollmilch python=3.12 -y && mamba activate vollmilch
pip install "vollmilch[all] @ git+https://github.com/lennardostendorf/vollmilch"
vollmilch --version
```

or as a standalone command with [uv](https://docs.astral.sh/uv/): `uv tool install --python 3.12 "vollmilch[all] @ git+https://github.com/lennardostendorf/vollmilch"`.

The [SpatialData export](docs/exports.md#to-spatialdata) (`vollmilch to_spatialdata`) needs the extra `spatial` (Python 3.12, a large dask/geopandas stack, so not part of `all`): `pip install "vollmilch[all,spatial] @ git+https://github.com/lennardostendorf/vollmilch"`.

The CellposeDINO models (`segmentation.model: cpdino`, see [Cellpose models](docs/segmentation.md#cellpose-models)) need the extra `dino`, which installs Meta's `dinov3` package from GitHub: `pip install "vollmilch[all,dino] @ git+https://github.com/lennardostendorf/vollmilch"`.

## Quick start

Make a project folder with your images in a `data` subfolder, and run every command from the project folder:

```
my_project/
  data/            images, plus QuPath region outlines
  config.yaml      settings, written by vollmilch init and then edited
  samples.csv      optional: one row per sample with condition, patient, ... (experimental design)
  vollmilch_out/   all results, created by vollmilch
```

`vollmilch init` asks a few questions (the images, nuclear channel, regions, segmentation mode, measures, channels, asinh cofactor and experimental design) and writes `config.yaml`, a commented settings file; [Setup](docs/setup.md) lists the questions and has notes for MELC and PNG data. Relative paths in the config count from the config file. `vollmilch inspect` then checks that the images, channels and regions are found, before anything long runs.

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
vollmilch to_qupath config.yaml 261214_report_gates.json  # QuPath GeoJSON -> vollmilch_out/export/261214_report_gates/
vollmilch to_csv config.yaml 261214_report_gates.json     # classes.csv, population_counts.csv -> same folder
```

`vollmilch run config.yaml` does segment + extract + embed + report in one go. `segment` only makes the masks (check `vollmilch_out/qc/` before going on); `extract` measures the cells from them. Changing `features`, `thumbnails` or `spots` needs only `vollmilch extract` (or `vollmilch run`) again: samples whose settings changed are redone, and so are samples whose stored thumbnails have other channels than `thumbnails.channels`; `--force` redoes all. `vollmilch to_qupath` and `vollmilch to_csv` send the gated cells to QuPath and to CSV tables ([Back to QuPath](docs/qupath.md)), `vollmilch to_seurat config.yaml` exports the cells to Seurat, `vollmilch to_spe config.yaml` to a SpatialExperiment, `vollmilch to_spatialdata config.yaml` to SpatialData ([Exports](docs/exports.md)), and `vollmilch pixels config.yaml` clusters pixels instead of cells, without segmentation (see [Pixel clusters](docs/pixels.md)). `segmentation.mode: grid` analyses squares of tissue instead of cells (see [Segmentation](docs/segmentation.md#squares-instead-of-cells-mode-grid)).

To try it without your own data, on a synthetic slide with two biopsies (the report ends up in `demo_out/report.html`):

```bash
git clone https://github.com/lennardostendorf/vollmilch && cd vollmilch
python tests/make_synthetic.py data && vollmilch run examples/demo_synthetic.yaml
```

## Documentation

Each step has its own page in [docs/](docs/index.md), in the order of the pipeline:

| Page | What it covers |
|---|---|
| [Setup](docs/setup.md) | `vollmilch init`: the questions it asks, the config file, MELC and PNG data |
| [Inputs](docs/inputs.md) | image types, regions and TMA cores, the samples table, cell labels from Seurat or other tools |
| [Segmentation](docs/segmentation.md) | modes, Cellpose models (Cellpose-SAM, CellposeDINO), tiling, squares instead of cells (`mode: grid`) |
| [Features and measures](docs/features.md) | the cell table's columns, `measures` (mean, median, ...), positive-marker counts |
| [Spots](docs/spots.md) | spot detection for RNA FISH and other punctate stains |
| [Cofactors](docs/cofactors.md) | asinh cofactors per marker and the ridge-plot viewer to choose them |
| [Embedding](docs/embedding.md) | UMAP, Harmony, Leiden resolutions, re-embedding a gated population |
| [Viewer](docs/viewer.md) | the HTML report: plots, split views, gates, cell thumbnails, Save plot |
| [Back to QuPath](docs/qupath.md) | `vollmilch to_qupath` and `to_csv`: gated cells as QuPath objects and class tables |
| [Pixel clusters](docs/pixels.md) | clustering pixels instead of cells, without segmentation |
| [Exports](docs/exports.md) | Seurat, SpatialExperiment and SpatialData |
| [Output layout](docs/output.md) | what is in `vollmilch_out/`, and `open_project` for Python |
| [Command reference](docs/commands.md) | every command and option |

## Milchprodukte

<p align="center"><img src="docs/images/milchprodukte/milchprodukte_banner.png" alt="Milchprodukte" width="440"></p>

Vollmilch is the main tool of the Milchprodukte family of multiplex histology software, together with [quattropak](https://github.com/lennardostendorf/quattropak) (figures) and burrata (neighbourhood analysis). The family logo, in SVG and PNG, and the script that draws it are in [docs/images/milchprodukte](docs/images/milchprodukte).

## License

MIT
