# Pixel clusters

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

---

Previous: [Back to QuPath](qupath.md) · Next: [Exports](exports.md) · [All pages](index.md)
