# Cofactors

`vollmilch cofactors config.yaml` suggests an asinh cofactor for every marker and writes `vollmilch_out/cofactors/cofactors.html`: one ridge plot per marker (one ridge per sample) with a slider to try other cofactors. *Download cofactors.csv* saves the chosen values; put the file next to the config and point to it:

```yaml
transform:
  cofactor: 5                 # markers not in the file
  cofactors: cofactors.csv    # columns marker,cofactor (others ignored); or a mapping {CD3: 20}
```

The file may be named in the config before it exists, e.g. right after `vollmilch init`. Until it does, `init`, `inspect`, `segment`, `extract`, `pixels` and `cofactors` run normally (they don't use cofactors), and `embed`, `report`, `to_qupath`, `to_csv`, `to_seurat`, `to_spe` and `run` stop and say so. Once every sample is extracted, `vollmilch cofactors` saves its suggestions to that file, so the pipeline can go on right away; to change them, save the viewer's table over it. An existing file is never overwritten.

Values well below the cofactor stay near-linear and compressed around 0, values above it are log-scaled. The suggestion is computed per sample (▲ on each ridge); the marker suggestion is the median over samples. The rule depends on `transform.background_subtracted` (asked by `vollmilch init`; default `false`):

- **`false`, measurable background** (raw or offset intensities): background mode + 3 × background SD, measured on the low side of the histogram peak, where positive cells don't reach. On simulated data this gives the usual values: about 5 for CyTOF-like counts, 1–5 for IMC-like counts, and just above the offset for raw fluorescence. Saturated pixels are ignored. If the tallest peak is not background (a marker on most cells), the viewer warns.
- **`true`, background subtracted** (background set to exactly 0, as in the standard MELC preprocessing): every marker's cofactor is the **1st percentile of its positive (> 0) cell values**. This is not guessed from the data: a few cells at exactly 0 also occur in images that are not subtracted. If many values are exactly 0 while the setting is `false`, the log and the viewer point to it. This puts every cell with any signal into the log-scaled range, well apart from the cells at 0. `--subtracted p1-pixels` uses the 1st percentile of the positive pixel values instead: larger cofactors (about the faintest stain that survived the subtraction), so cells with only a few stray positive pixels stay near 0; it also works before segmentation. With the default rule, run `vollmilch cofactors` after `vollmilch extract`.

- `--from auto` (default) uses the cells once every sample is extracted, otherwise pixels.
- `--subtracted p1-cells|p1-pixels`: the rule when `transform.background_subtracted` is `true` (default `p1-cells`).
- `--from pixels` samples up to `--max-pixels` pixels per sample in random windows inside the regions, so it works before segmentation. Pixels are noisier than cell means, so these suggestions err on the high side.
- `--from cells` uses the segmented cells' intensities (the main measure), the values that are actually transformed.
- `suggested.csv` (a valid cofactor file, plus the method per marker) and `per_sample.csv` (suggestion, method, background and SD, both 1st percentiles, share of zeros per sample and marker) are written alongside.

New cofactors need `vollmilch embed` and `vollmilch report`, not a new segmentation. Choose them before gating: gates are drawn in asinh units and do not follow a changed cofactor. `vollmilch inspect` warns about cofactor markers that are not channel names.

---

Previous: [Spots](spots.md) · Next: [Embedding](embedding.md) · [All pages](index.md)
