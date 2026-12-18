# Back to QuPath

`vollmilch export config.yaml gates.json` writes, per gates file:
- `<image>_cells.geojson`: one QuPath *cell* per object (cell outline + `nucleusGeometry`; *detections* in nuclei mode, *tiles* in grid mode). Each has its name (= `cell_id`), a classification (deepest population, in the gate colour), raw marker measurements and `Gate: <name>` 0/1 columns. Drag it onto the image in QuPath (or *File ▸ Import objects*). Options: `--only <population>`, `--measurements none|markers|all`, `--full-path` (class `Parent: Child`, i.e. QuPath derived classes).
- `classes.csv` (cell_id, population, path, x/y px, gate flags) and `population_counts.csv` (per sample: count, parent count, % parent, % total).
- with `--spots`: `<image>_spots.geojson`, every detected spot as a small detection (class `<channel> spot`) with its measurements. Spot features of the cells are part of the marker measurements.

Population assignment in the export uses the same arithmetic as the viewer. On the test data both agree cell by cell. To re-classify cells already in QuPath after changing gates, run `qupath/import_classes.groovy` with the new `classes.csv`.

---

Previous: [Viewer](viewer.md) · Next: [Pixel clusters](pixels.md) · [All pages](index.md)
