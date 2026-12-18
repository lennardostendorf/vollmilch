# Setup: `vollmilch init` and the config

`vollmilch init` asks a few questions and writes `config.yaml`, the commented settings file that every other command reads. Run it in the project folder (see the [Quick start](../README.md#quick-start)); `vollmilch inspect` then checks the result.

## What `vollmilch init` asks

1. the image file or folder (Tab completes paths; the type is detected, the pixel size read from the file or asked for),
2. the nuclear channel, picked from the channels it just read,
3. the regions: whole images, a QuPath GeoJSON (files found next to the images are offered) or a label mask,
4. the segmentation mode (`nuclei`, `expand`, `cells`, or `grid` for squares instead of cells; for `cells` the membrane channels, for `grid` the square size),
5. the main measure (cell mean by default; or e.g. cell median, nucleus mean) and the measures also taken (e.g. nucleus mean),
6. channels to leave out (Blank, Empty, autofluorescence are pre-ticked) and thumbnail channels,
7. the asinh cofactor: one value for all markers (a value suggested from the image's pixels is offered, with typical values for other data), or per-marker values from `vollmilch cofactors` (see [Cofactors](cofactors.md)),
8. the experimental design, if there is no `samples.csv` yet: the columns to describe the samples (e.g. `condition, patient, run`); it then writes `samples.csv` next to the config, one row per sample found, for you to fill in,
9. with a samples table: the Harmony batch columns (`sample`, any of its columns, several, or none).

Channel lists are toggled in the terminal: arrow keys move, space ticks, `a` ticks all or none, Enter confirms (on Windows: type the numbers). Everything else keeps the defaults in the file, with comments to change them later; a `samples.csv` next to the config or the images is used automatically and the nuclear stain is left out of the UMAP. At the end it lists the samples it found. `vollmilch init --mute` writes the plain template instead, to edit by hand (also what happens when input is not a terminal). Relative paths in the config count from the config file. `vollmilch inspect` then checks that the images, channels and regions are found, before anything long runs.

## MELC and PNG data

For MELC data, answer the pixel-size question with 0.325 µm/px if the files carry none, and measure markers in the whole cell. PNG exports: one PNG per marker, file name = marker name, each field of view in its own folder `data/<fov>/<marker>.png`.

---

Next: [Inputs](inputs.md) · [All pages](index.md)
