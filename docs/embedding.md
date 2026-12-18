# Embedding: UMAP, Harmony and Leiden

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

---

Previous: [Cofactors](cofactors.md) · Next: [Viewer](viewer.md) · [All pages](index.md)
