# Segmentation

`vollmilch segment config.yaml` makes the nucleus and cell masks of every sample and the QC images (resumable; `--samples A,B`, `--force`, `--extract`). `vollmilch extract` then measures the cells from the masks ([Features](features.md)).

| `segmentation.mode` | objects | compartments |
|---|---|---|
| `nuclei` | Cellpose-SAM on the nuclear channel | nucleus |
| `expand` | nuclei + a ring of `expand_um` (like QuPath cell expansion) | nucleus, cell, cytoplasm |
| `cells` | nuclei **and** whole cells (Cellpose-SAM on `cyto_channels` + nuclear channel), matched by overlap. Unmatched nuclei become expanded cells (`keep_unmatched_nuclei`). | nucleus, cell, cytoplasm |
| `grid` | squares of `grid_px` pixels instead of cells; no Cellpose (see [below](#squares-instead-of-cells-mode-grid)) | cell (= the square) |

Regions are normalised once (percentiles over the whole region) and segmented in `tile_px` windows with `overlap_px` overlap. Each object comes from the window whose core contains its centroid, so no object is cut at a seam. `overlap_px` must be larger than the biggest cell diameter in pixels. Check `vollmilch_out/qc/<sample>_segmentation.png` (nuclei cyan, cells magenta).

## Squares instead of cells (`mode: grid`)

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
- `vollmilch to_qupath` writes the squares as QuPath *tile* objects with exact square outlines.
- Cellpose is not needed, nor is the `segment` extra. On a 2,000 × 2,000 px, 33-channel MELC field, `vollmilch run` took 7 s for 858 squares of 64 px.

[`vollmilch pixels`](pixels.md) is the per-pixel counterpart: it clusters single pixels rather than squares.

---

Previous: [Inputs](inputs.md) · Next: [Features and measures](features.md) · [All pages](index.md)
