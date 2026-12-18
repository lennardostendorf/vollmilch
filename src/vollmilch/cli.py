"""Command line interface:  vollmilch <command> config.yaml ..."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__

log = logging.getLogger("vollmilch")


def _cfg(path, cofactors=False):
    """Load the config; with cofactors=True also require the transform.cofactors file (commands that
    apply the asinh transform). Config problems end with a message, not a traceback."""
    from .config import load_config, require_cofactors

    try:
        cfg = load_config(path)
        if cofactors:
            require_cofactors(cfg)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"vollmilch: {e}")
    return cfg


SRC_PATH_LINE = "path: data/slide.qptiff       # <- your image; qptiff/ome_tiff: also a folder of them (one image each)"
PX_LINE = "  # pixel_size_um: 0.5          # required for png_folder; overrides file metadata otherwise\n"


def _sub(txt: str, old: str, new: str) -> str:
    """Replace one template line; fail loudly if the template changed, rather than write a
    half-edited config."""
    if old not in txt:
        raise RuntimeError(f"config template has no {old.strip()!r}; update cmd_init")
    return txt.replace(old, new, 1)


def cmd_init(a):
    out = Path(a.output)
    interactive = not a.mute and sys.stdin.isatty()
    if not a.mute and not interactive:
        print("input is not a terminal: writing the template (same as vollmilch init --mute)")
    if interactive:
        from .wizard import make_prompter, run_wizard

        ui = make_prompter()
        if out.exists() and not a.force and not ui.confirm(f"{out} exists. Overwrite it?", False):
            sys.exit("nothing written")
        try:
            run_wizard(out, ui, kind=a.type)
        except KeyboardInterrupt:
            sys.exit("\naborted; nothing written" if not out.exists() else "\naborted")
        return
    write_template(a, out)


def write_template(a, out: Path):
    from .config import template_text

    if out.exists() and not a.force:
        sys.exit(f"{out} exists (use --force to overwrite)")
    kind = a.type or "qptiff"
    txt = template_text()
    px_line = PX_LINE
    if kind == "png_folder":
        px_line = "  pixel_size_um: 0.5            # required for png_folder; overrides file metadata otherwise\n"
        txt = _sub(txt, "type: qptiff ", "type: png_folder")
        txt = _sub(txt, SRC_PATH_LINE,
                   "path: data                    # folder of <marker>.png, or a folder of such folders")
        txt = _sub(txt, PX_LINE, px_line)
        txt = _sub(txt, "type: geojson                 # geojson", "type: none                    # geojson")
    elif kind == "ome_tiff":
        txt = _sub(txt, "type: qptiff ", "type: ome_tiff")
        txt = _sub(txt, SRC_PATH_LINE,
                   "path: data/image.ome.tif      # <- your image, or a folder of .ome.tif files")
    elif kind == "ome_zarr":
        txt = _sub(txt, "type: qptiff ", "type: ome_zarr")
        txt = _sub(txt, SRC_PATH_LINE,
                   "path: data/image.ome.zarr     # <- your image (OME-NGFF 0.4/0.5, bioformats2raw), or a folder of .zarr images")
    out.write_text(txt, encoding="utf-8")
    print(f"wrote {out}: set the image (source.path), the nuclear channel and the regions in it, then run: "
          f"vollmilch inspect {out}")


def cmd_inspect(a):
    from .regions import get_regions
    from .sources import open_source

    cfg = _cfg(a.config)
    src = open_source(cfg)
    print(f"source      {cfg['source']['type']}: {cfg['source']['path']}")
    print(f"pixel size  {src.pixel_size_um:.4f} µm/px")
    print(f"channels    ({len(src.channel_names)}) {', '.join(src.channel_names)}")
    print(f"images      {len(src.images)}")
    for im in src.images[:20]:
        print(f"  {im.name}: {im.width} x {im.height} px")
    regs = get_regions(cfg, src)
    print(f"samples     {len(regs)}")
    for r in regs:
        h, w = r.shape
        area = r.mask().sum() * src.pixel_size_um**2 / 1e6 if a.area else None
        print(f"  {r.sample:30s} image {r.image}  bbox {w} x {h} px" + (f"  {area:.2f} mm²" if area is not None else ""))
    seg = cfg["segmentation"]
    need = [seg["nuclear_channel"], *seg.get("cyto_channels", []), *(cfg["thumbnails"].get("channels") or []),
            *(seg.get("grid_tissue_channels") or [] if seg["mode"] == "grid" else []),
            *(cfg["spots"].get("channels") or [])]
    if cfg["features"]["channels"] not in ("all", None):
        need += list(cfg["features"]["channels"])
    bad = []
    for c in need:
        try:
            src.channel_index(c)
        except KeyError:
            bad.append(c)
    if bad:
        print(f"\nWARNING: channels not found in the source: {', '.join(sorted(set(bad)))}")
    else:
        print("\nall configured channels found")
    cof = cfg["transform"].get("cofactors") or {}
    if cfg["transform"].get("_cofactors_missing"):
        print(f"cofactors   {cfg['transform']['_cofactors_file']} does not exist yet: run `vollmilch cofactors "
              f"{a.config}` once every sample is extracted (embed, report, to_qupath, to_csv, to_seurat and to_spe need it)")
    elif cof:
        unknown = [m for m in cof if m not in src.channel_names]
        f = cfg["transform"].get("_cofactors_file")
        print(f"cofactors   {len(cof)} markers" + (f" from {f}" if f else "") + f"; others use {cfg['transform'].get('cofactor', 5)}")
        if unknown:
            print(f"WARNING: cofactors for markers that are not channels (check spelling and case): {', '.join(unknown)}")
    src.close()
    from .pipeline import load_samples_table, samples_table_issues

    st = load_samples_table(cfg)
    if st is None:
        print("table       no samples table (`vollmilch samples config.yaml --columns condition,...` writes one)")
    else:
        print(f"table       {cfg['samples_table']}: {len(st)} rows, columns {', '.join(st.columns)}")
        for msg in samples_table_issues(cfg, [r.sample for r in regs]):
            print(f"WARNING: samples table: {msg}")
    if cfg.get("cell_labels"):
        from .pipeline import load_cell_labels

        try:
            lab = load_cell_labels(cfg)
        except (OSError, ValueError) as e:
            print(f"WARNING: cell labels: {e}")
        else:
            names = {r.sample for r in regs}
            other = int((~lab["cell_id"].str.rsplit(":", n=1).str[0].isin(names)).sum())
            print(f"labels      {', '.join(cfg['cell_labels'])}: {len(lab)} cells, columns "
                  f"{', '.join(c for c in lab.columns if c != 'cell_id')}")
            if other:
                print(f"WARNING: cell labels: {other} cell ID(s) name no sample of the config "
                      f"(e.g. {', '.join(lab.loc[~lab['cell_id'].str.rsplit(':', n=1).str[0].isin(names), 'cell_id'].head(3))})")


def set_samples_table(config_path: Path, rel: str) -> None:
    """Point the config at the samples table, keeping its comments."""
    from .wizard import set_value

    txt = config_path.read_text(encoding="utf-8")
    try:
        txt = set_value(txt, "samples_table", rel)
    except RuntimeError:  # a hand-written config without the (commented) key
        txt = f"samples_table: {rel}\n" + txt
    config_path.write_text(txt, encoding="utf-8")


def cmd_samples(a):
    from .pipeline import samples_table_issues, update_samples_table
    from .regions import get_regions
    from .sources import open_source

    cfg = _cfg(a.config)
    src = open_source(cfg)
    try:
        samples = [r.sample for r in get_regions(cfg, src)]
    finally:
        src.close()
    path = Path(cfg["samples_table"]) if cfg.get("samples_table") else Path(a.config).resolve().parent / "samples.csv"
    try:
        rows, cols = update_samples_table(path, samples, [c for c in (a.columns or "").split(",") if c.strip()])
    except ValueError as e:
        sys.exit(f"vollmilch: {e}")
    if not cfg.get("samples_table"):
        set_samples_table(Path(a.config), "samples.csv")
        print(f"{a.config}: samples_table: samples.csv")
    print(f"{path}: {len(samples)} sample(s)" + (f"; added rows {', '.join(rows)}" if rows else "")
          + (f"; added columns {', '.join(cols)}" if cols else ""))
    for msg in samples_table_issues(_cfg(a.config), samples):
        print(f"  {msg}")
    print("  Fill in the columns (one value per sample); they become colour options in the report, can be "
          "Harmony batch keys (embedding.batch_key) and are carried into every export.")


def cmd_segment(a):
    from .pipeline import run_extraction, run_segmentation, setup_logging

    cfg = _cfg(a.config)
    setup_logging(cfg.out, a.verbose)
    samples = a.samples.split(",") if a.samples else None
    if a.reuse_segmentation:
        log.warning("`vollmilch segment --reuse-segmentation` is now `vollmilch extract --force`")
        run_extraction(cfg, samples, force=True)
        return
    run_segmentation(cfg, samples, force=a.force, extract=a.extract)
    if not a.extract:
        print(f"next: vollmilch extract {a.config}  (features, thumbnails, spots; check vollmilch_out/qc first)")


def cmd_extract(a):
    from .pipeline import run_extraction, setup_logging

    cfg = _cfg(a.config)
    setup_logging(cfg.out, a.verbose)
    run_extraction(cfg, a.samples.split(",") if a.samples else None, force=a.force)


def cmd_cofactors(a):
    from .cofactors import run_cofactors
    from .pipeline import setup_logging

    cfg = _cfg(a.config)
    setup_logging(cfg.out, a.verbose)
    print(run_cofactors(cfg, level=a.level, samples=a.samples.split(",") if a.samples else None,
                        max_pixels=a.max_pixels, out_path=a.output, subtracted=a.subtracted))


def cmd_pixels(a):
    from .pipeline import setup_logging
    from .pixels import run_pixels

    cfg = _cfg(a.config)
    setup_logging(cfg.out, a.verbose)
    print(run_pixels(cfg, samples=a.samples.split(",") if a.samples else None, refit=a.refit, out_path=a.output))


def cmd_embed(a):
    from .embed import run_embedding
    from .gating import apply_gates, load_gates
    from .pipeline import load_cells, setup_logging
    from .regions import safe_name

    cfg = _cfg(a.config, cofactors=True)
    setup_logging(cfg.out, a.verbose)
    if a.measure:  # any extracted measure, e.g. one of measures.also; default: measures.main
        from .config import parse_measure

        try:
            cfg["embedding"]["compartment"], cfg["embedding"]["stat"] = parse_measure(a.measure)
        except ValueError as e:
            sys.exit(f"--measure: {e}")
        if cfg["embedding"]["stat"] == "pos":
            sys.exit("--measure: pos is a share of pixels, not an intensity")
    df = load_cells(cfg)
    name = a.name or "all"
    if a.population:
        if not a.gates:
            sys.exit("--population needs --gates")
        _, _, member, pops, _ = apply_gates(cfg, df, load_gates(a.gates))
        sel = [p for p in pops if p["name"] == a.population]
        if not sel:
            sys.exit(f"population {a.population!r} not found; available: {[p['name'] for p in pops]}")
        df = df[member[sel[0]["id"]]].reset_index(drop=True)
        name = a.name or safe_name(a.population)
        log.info("population %s: %d cells", a.population, len(df))
    markers = a.markers.split(",") if a.markers else None
    res = None
    if a.resolutions:
        from .config import leiden_resolutions

        try:
            res = leiden_resolutions([r.strip() for r in a.resolutions.split(",") if r.strip()])
        except ValueError as e:
            sys.exit(f"--resolutions: {e}")
    run_embedding(cfg, df, name=name, markers=markers, batch_key=None if a.no_harmony else "config", resolutions=res)
    if a.report:
        from .report import build_report

        build_report(cfg)
    else:
        print(f"next: vollmilch report {a.config}  (the report shows the new embedding only once rebuilt)")


def cmd_report(a):
    from .pipeline import setup_logging
    from .report import build_report

    cfg = _cfg(a.config, cofactors=True)
    setup_logging(None, a.verbose)
    p = build_report(cfg, a.output, gates_path=a.gates, title=a.title)
    print(p)


def cmd_to_qupath(a):
    from .export import to_qupath
    from .pipeline import setup_logging

    cfg = _cfg(a.config, cofactors=True)
    setup_logging(cfg.out, a.verbose)
    print(to_qupath(cfg, a.gates, samples=a.samples.split(",") if a.samples else None, only=a.only,
                    measurements=a.measurements, full_path=a.full_path, out_dir=a.output, spots=a.spots))


def cmd_to_csv(a):
    from .export import to_csv
    from .pipeline import setup_logging

    cfg = _cfg(a.config, cofactors=True)
    setup_logging(cfg.out, a.verbose)
    print(to_csv(cfg, a.gates, samples=a.samples.split(",") if a.samples else None, out_dir=a.output))


def cmd_to_seurat(a):
    from .pipeline import setup_logging
    from .seurat import to_seurat

    cfg = _cfg(a.config, cofactors=True)
    setup_logging(cfg.out, a.verbose)
    print(to_seurat(cfg, out_dir=a.output, gates_path=a.gates, compartment=a.compartment, stat=a.stat,
                    assay=a.assay, samples=a.samples.split(",") if a.samples else None, rds=not a.no_rds,
                    main_only=a.main_only))


def cmd_to_spe(a):
    from .pipeline import setup_logging
    from .spe import to_spe

    cfg = _cfg(a.config, cofactors=True)
    setup_logging(cfg.out, a.verbose)
    print(to_spe(cfg, out_dir=a.output, gates_path=a.gates, compartment=a.compartment, stat=a.stat,
                 samples=a.samples.split(",") if a.samples else None, rds=not a.no_rds, main_only=a.main_only))


def cmd_to_spatialdata(a):
    from .pipeline import setup_logging
    from .spatial import to_spatialdata

    cfg = _cfg(a.config, cofactors=True)
    setup_logging(cfg.out, a.verbose)
    try:
        out = to_spatialdata(cfg, out_path=a.output, gates_path=a.gates, images=a.images, compartment=a.compartment,
                             stat=a.stat, samples=a.samples.split(",") if a.samples else None, overwrite=a.overwrite,
                             main_only=a.main_only)
    except (ImportError, FileExistsError) as e:
        sys.exit(str(e))
    print(out)


def cmd_run(a):
    from .embed import run_embedding
    from .pipeline import load_cells, run_segmentation, setup_logging
    from .report import build_report

    cfg = _cfg(a.config, cofactors=True)
    setup_logging(cfg.out, a.verbose)
    run_segmentation(cfg, force=a.force)
    if not a.no_embed:
        run_embedding(cfg, load_cells(cfg))
    print(build_report(cfg))


def build_parser():
    """The command-line parser (docs/make_commands.py writes docs/commands.md from it)."""
    p = argparse.ArgumentParser("vollmilch", description="Multiplex histology: segmentation, features, HTML gating, QuPath export")
    p.add_argument("--version", action="version", version=f"vollmilch {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help, config=True):
        s = sub.add_parser(name, help=help, description=help)
        if config:
            s.add_argument("config", help="config YAML")
        s.add_argument("-v", "--verbose", action="store_true")
        s.set_defaults(fn=fn)
        return s

    s = add("init", cmd_init, "write config.yaml: asks for the image and lets you pick channels (--mute: plain template)",
            config=False)
    s.add_argument("-o", "--output", default="config.yaml", help="config file to write")
    s.add_argument("--mute", action="store_true",
                   help="no questions: write the commented template to edit by hand")
    s.add_argument("--type", choices=["qptiff", "png_folder", "ome_tiff", "ome_zarr"],
                   help="image source (default: detected from the image; with --mute qptiff)")
    s.add_argument("--force", action="store_true", help="overwrite an existing config")

    s = add("inspect", cmd_inspect, "show channels, pixel size and samples; check the config")
    s.add_argument("--area", action="store_true", help="also compute region areas")

    s = add("samples", cmd_samples, "write or extend the samples table (samples.csv next to the config): one row per "
            "sample, columns for the experimental design (condition, patient, ...)")
    s.add_argument("--columns", help="comma-separated columns to add, e.g. condition,patient,run")

    s = add("segment", cmd_segment, "segment every sample: nucleus and cell masks, QC images (resumable); "
            "then vollmilch extract")
    s.add_argument("--samples", help="comma-separated sample names")
    s.add_argument("--force", action="store_true", help="redo segmented samples")
    s.add_argument("--extract", action="store_true", help="also extract the features (vollmilch extract)")
    s.add_argument("--reuse-segmentation", action="store_true", help=argparse.SUPPRESS)  # now: vollmilch extract --force

    s = add("extract", cmd_extract, "features, thumbnails and spots of every segmented sample, from the saved masks "
            "(resumable; samples are redone when the features, thumbnails or spots settings changed)")
    s.add_argument("--samples", help="comma-separated sample names")
    s.add_argument("--force", action="store_true", help="redo samples that are extracted already")

    s = add("cofactors", cmd_cofactors, "suggest asinh cofactors per marker; HTML viewer with ridge plots to tune them")
    s.add_argument("--from", dest="level", choices=["auto", "pixels", "cells"], default="auto",
                   help="cells: the segmented cells' intensities (the values that are transformed); pixels: image "
                        "pixels inside the regions, before segmentation; auto (default): cells once every sample is extracted")
    s.add_argument("--samples", help="comma-separated sample names")
    s.add_argument("--max-pixels", type=int, default=2_000_000, help="pixels sampled per sample (random windows)")
    s.add_argument("--subtracted", choices=["p1-cells", "p1-pixels"], default="p1-cells",
                   help="rule for background-subtracted images (transform.background_subtracted: true, e.g. MELC): "
                        "cofactor = 1st percentile of the positive cell values (default) or of the positive pixel values")
    s.add_argument("-o", "--output", help="HTML path (default: <output>/cofactors/cofactors.html)")

    s = add("pixels", cmd_pixels, "cluster pixels instead of cells (no segmentation; after spatiomic) and build a viewer")
    s.add_argument("--samples", help="comma-separated sample names to label (the model is trained on all samples)")
    s.add_argument("--refit", action="store_true", help="train a new model instead of reusing <output>/pixels/model.npz")
    s.add_argument("-o", "--output", help="HTML path (default: <output>/pixels/pixels.html)")

    s = add("embed", cmd_embed, "UMAP + Leiden (Harmony-corrected, or uncorrected without Harmony; one or more resolutions) on all cells or a gated population")
    s.add_argument("--name", help="embedding name (default: all, or the population name)")
    s.add_argument("--gates", help="gates JSON saved from the viewer")
    s.add_argument("--population", help="embed only this population (needs --gates)")
    s.add_argument("--markers", help="comma-separated markers (default: embedding.markers)")
    s.add_argument("--resolutions", help="Leiden resolutions, e.g. 0.5,1,2 (default: embedding.leiden_resolution); "
                                         "one leiden_<res> column each")
    s.add_argument("--measure", help="measure to embed, e.g. 'nucleus mean' (must be extracted, e.g. one of "
                                     "measures.also; default: measures.main)")
    s.add_argument("--no-harmony", action="store_true", help="no Harmony batch correction: uncorrected UMAP and Leiden")
    s.add_argument("--report", action="store_true", help="rebuild the report afterwards")

    s = add("report", cmd_report, "build the HTML gating viewer")
    s.add_argument("-o", "--output", help="HTML path (default: <output>/report.html)")
    s.add_argument("--gates", help="embed these gates as the report's starting gates")
    s.add_argument("--title", help="report title (default: report.title or project in the config)")

    s = add("to_qupath", cmd_to_qupath, "QuPath GeoJSON of the gated cells (<image>_cells.geojson): classified by population, "
            "with measurements and gate flags")
    s.add_argument("gates", help="gates JSON saved from the viewer")
    s.add_argument("--samples", help="comma-separated sample names (default: all)")
    s.add_argument("--only", help="write only cells of this population")
    s.add_argument("--measurements", choices=["none", "markers", "all"], default="markers",
                   help="QuPath measurements per cell: none, markers (raw marker values and spot features) or all "
                        "(also shape features)")
    s.add_argument("--full-path", action="store_true", help="QuPath class = 'Parent: Child' (derived classes)")
    s.add_argument("--spots", action="store_true", help="also write the detected spots: <image>_spots.geojson")
    s.add_argument("-o", "--output", help="output folder (default: <output>/export/<gates name>)")

    s = add("to_csv", cmd_to_csv, "class tables of the gated cells: classes.csv (population and gate flags per cell) "
            "and population_counts.csv (per sample)")
    s.add_argument("gates", help="gates JSON saved from the viewer")
    s.add_argument("--samples", help="comma-separated sample names (default: all)")
    s.add_argument("-o", "--output", help="output folder (default: <output>/export/<gates name>)")

    s = add("to_seurat", cmd_to_seurat, "Seurat object (<YYMMDD>_seurat.rds, if R with Seurat is installed) or the matrix files to build one")
    s.add_argument("--gates", help="gates JSON: adds population, population_path and gate_<name> to the metadata")
    s.add_argument("--compartment", help="main measure's compartment (default: measures.main)")
    s.add_argument("--stat", help="main measure's stat (default: measures.main; must be extracted)")
    s.add_argument("--assay", default="Protein", help="Seurat assay name")
    s.add_argument("--samples", help="comma-separated sample names (default: all)")
    s.add_argument("--no-rds", action="store_true", help="only write the files, do not run R")
    s.add_argument("--main-only", action="store_true", help="only the main measure, not measures.also")
    s.add_argument("-o", "--output", help="output folder (default: <output>/seurat)")

    s = add("to_spe", cmd_to_spe, "Bioconductor SpatialExperiment (<YYMMDD>_spe.rds, if R with SpatialExperiment is installed) "
            "or the matrix files to build one")
    s.add_argument("--gates", help="gates JSON: adds population, population_path and gate_<name> to colData")
    s.add_argument("--compartment", help="main measure's compartment (default: measures.main)")
    s.add_argument("--stat", help="main measure's stat (default: measures.main; must be extracted)")
    s.add_argument("--samples", help="comma-separated sample names (default: all)")
    s.add_argument("--no-rds", action="store_true", help="only write the files, do not run R")
    s.add_argument("--main-only", action="store_true", help="only the main measure, not measures.also")
    s.add_argument("-o", "--output", help="output folder (default: <output>/spe)")

    s = add("to_spatialdata", cmd_to_spatialdata, "scverse SpatialData store (.zarr): cell table, masks, region outlines, "
            "and the images linked or copied (needs vollmilch[spatial])")
    s.add_argument("--gates", help="gates JSON: adds population, population_path and gate_<name> to the cell table")
    s.add_argument("--images", choices=["link", "crops", "full", "none"], default="link",
                   help="link (default): no pixels copied, vollmilch.read_spatialdata() attaches the source images; "
                        "crops: copy each sample's bounding box; full: copy whole images as pyramids; none")
    s.add_argument("--compartment", help="main measure's compartment (default: measures.main)")
    s.add_argument("--stat", help="main measure's stat (default: measures.main; must be extracted)")
    s.add_argument("--samples", help="comma-separated sample names (default: all)")
    s.add_argument("--overwrite", action="store_true", help="replace an existing store")
    s.add_argument("--main-only", action="store_true", help="only the main measure, not measures.also")
    s.add_argument("-o", "--output", help="store path (default: <output>/<YYMMDD>_spatialdata.zarr)")

    s = add("run", cmd_run, "segment + extract + embed + report")
    s.add_argument("--force", action="store_true", help="redo segmented and extracted samples")
    s.add_argument("--no-embed", action="store_true", help="skip the embedding")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    lg = logging.getLogger("vollmilch")
    lg.propagate = False
    if not lg.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
        lg.addHandler(h)
    lg.setLevel(logging.DEBUG if getattr(a, "verbose", False) else logging.INFO)
    a.fn(a)


if __name__ == "__main__":
    main()
