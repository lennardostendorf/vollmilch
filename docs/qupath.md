# Back to QuPath

Two commands apply a gates file saved from the viewer to every cell. Both write to `vollmilch_out/export/<gates name>/` (`-o` for another folder) and take `--samples A,B`.

```bash
vollmilch to_qupath config.yaml gates.json   # QuPath objects
vollmilch to_csv config.yaml gates.json      # class tables
```

## to_qupath

- `<image>_cells.geojson`: one QuPath *cell* per object (cell outline + `nucleusGeometry`; *detections* in nuclei mode, *tiles* in grid mode). Each has its name (= `cell_id`), a classification (deepest population, in the gate colour), raw marker measurements and `Gate: <name>` 0/1 columns. Drag it onto the image in QuPath (or *File ▸ Import objects*). Options: `--only <population>`, `--measurements none|markers|all`, `--full-path` (class `Parent: Child`, i.e. QuPath derived classes).
- with `--spots`: `<image>_spots.geojson`, every detected spot as a small detection (class `<channel> spot`) with its measurements. Spot features of the cells are part of the marker measurements.

## to_csv

- `classes.csv`: one row per cell with cell_id, sample, image, object id, x/y px, population, path and one 0/1 column per gate.
- `population_counts.csv`: per sample and population the count, parent count, % parent and % total.

Population assignment in both commands uses the same arithmetic as the viewer. On the test data both agree cell by cell. To re-classify cells already in QuPath after changing gates, run `vollmilch to_csv` and then `qupath/import_classes.groovy` with the new `classes.csv`.

---

Previous: [Viewer](viewer.md) · Next: [Pixel clusters](pixels.md) · [All pages](index.md)
