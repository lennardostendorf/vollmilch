# Features and measures

`vollmilch extract config.yaml` measures every segmented cell from the saved masks and writes `vollmilch_out/samples/<sample>/cells.parquet`, with these columns:

- `<marker>:<compartment>:<stat>`: raw intensity (stats `mean`, the default, `median`, `max`, `sd`, or any percentile `p1` … `p99`, e.g. `p90`, `p99`) in `nucleus`, `cell` (the whole cell, nucleus included), `cytoplasm` (cell minus nucleus). Which ones are set in one place, `measures` (see [Measures](#measures)). The median ignores bright specks and signal spilling in from neighbours. In background-subtracted images (most pixels exactly 0, e.g. MELC), though, a cell's median is 0 unless more than half of its pixels are stained, which loses membrane markers and small stained areas: keep `mean` there.
- `<marker>:<compartment>:pos`: the share of the object's pixels above 0, always extracted (output from older versions gets it with `vollmilch extract --force`). Add e.g. `cell pos` to `measures.also` to plot it per marker.
- `nucleus:*`: area, perimeter, circularity, eccentricity, solidity, axes, aspect ratio; DAPI integrated intensity, CV, gradient, local SD, bright-chromatin fraction
- `cell:*`: the same shape features, plus nucleus/cell area ratio
- `x_px, y_px` (image pixels) and `x_um, y_um`
- `spots:<channel>:*` with spot detection ([Spots](spots.md))
- `mode: grid`: `grid_row`, `grid_col`, `cell:area_um2`, `cell:region_fraction`, `cell:tissue_fraction` instead of the shape features

## Measures

`measures` in the config sets which marker values are taken, as `<compartment> <stat>`:

```yaml
measures:
  main: cell mean               # embedding, cofactors, first in the viewer, main assay of the exports
  also: [nucleus mean]          # also extracted, shown in the viewer and exported
```

`vollmilch init` asks for both. To switch e.g. from mean to median, change `main` and run `vollmilch extract`, [`vollmilch cofactors`](cofactors.md) (the suggestions depend on the measure), `embed` and `report`. Configs without `measures` keep using `features.compartments`/`stats`, `embedding.compartment`/`stat` and `report.compartments`/`stats`; with `measures`, those keys are ignored (with a warning).

Tables are Parquet (`arrow::read_parquet()` in R). The viewer and the embedding use `asinh(value / cofactor)`, with per-marker cofactors in `transform.cofactors`.

## Positive markers

The viewer (group *Positive markers*) and the exports (`cell_n_positive`, `nucleus_n_positive`) also count how many markers each cell and nucleus is positive for, e.g. to find cells without any positive marker. Counted are the embedding markers (`embedding.markers` minus `embedding.exclude`, so DAPI only if it is in the embedding). With `transform.background_subtracted: true`, a marker counts when at least `features.positive_fraction` (default 0.1) of the compartment's pixels are above 0; otherwise when `asinh(value / cofactor)` (of the main measure's stat) is at least `features.positive_asinh` (default 1). The count is computed whenever cells are loaded, so changing the thresholds needs no new segmentation.

---

Previous: [Segmentation](segmentation.md) · Next: [Spots](spots.md) · [All pages](index.md)
