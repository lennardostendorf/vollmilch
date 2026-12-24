"""Per-sample processing (segmentation, features, thumbnails) and loading of the results."""
from __future__ import annotations

import json
import logging
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from .features import extract_features, qc_overlay
from .regions import get_regions
from .segmentation import grid_qc, grid_region, make_backend, segment_region, tissue_channels
from .sources import PngFolderSource, open_source

log = logging.getLogger("vollmilch")


def setup_logging(out: Path | None = None, verbose=False):
    lg = logging.getLogger("vollmilch")
    lg.setLevel(logging.DEBUG if verbose else logging.INFO)
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in lg.handlers):
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
        lg.addHandler(h)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(out / "vollmilch.log")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        lg.addHandler(fh)


def sample_seed(name: str, seed: int = 0) -> int:
    return (zlib.crc32(name.encode()) + seed) & 0xFFFFFFFF


def _write_labels(path: Path, lab: np.ndarray):
    tifffile.imwrite(path, lab.astype(np.uint32), compression="zlib", tile=(512, 512) if min(lab.shape) >= 512 else None)


def read_labels(path: Path) -> np.ndarray:
    return tifffile.imread(path)


SEG_FILES = ("nuclei_labels.tif", "cell_labels.tif", "grid.parquet")
FEATURE_FILES = ("cells.parquet", "thumbs.npz", "spots.parquet")


def _read_meta(d: Path) -> dict:
    p = d / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def is_segmented(cfg, sample: str) -> bool:
    """The sample's masks exist (`vollmilch segment` finished it). Output of vollmilch versions before
    the segment/extract split only says `complete`."""
    d = cfg.sample_dir(sample)
    m = _read_meta(d)
    return bool(m.get("segmented") or m.get("complete")) and (d / "cell_labels.tif").exists()


def feature_settings(cfg) -> dict:
    """The settings `vollmilch extract` depends on; stored in meta.json, so a changed setting
    (e.g. features.stats) makes `extract` redo the sample."""
    s = {k: dict(cfg[k]) for k in ("features", "thumbnails", "spots")}
    for k in ("positive_fraction", "positive_asinh"):  # applied when cells are loaded
        s["features"].pop(k, None)
    s["thumbnails"].pop("colors", None)  # applied in the report
    return json.loads(json.dumps(s, default=str))


def segment_sample(source, region, cfg, backend=None, force=False):
    """Masks of one sample: nuclei_labels.tif + cell_labels.tif (grid mode: cell_labels.tif +
    grid.parquet) and the QC images. Features are left to extract_sample. Returns the backend
    (Cellpose is loaded once for all samples)."""
    d = cfg.sample_dir(region.sample)
    d.mkdir(parents=True, exist_ok=True)
    mode = cfg["segmentation"]["mode"]
    if not force and is_segmented(cfg, region.sample):
        old = _read_meta(d)
        if old.get("segmentation_mode", mode) != mode:
            log.warning("%s: segmented with mode %s, the config says %s; use --force to redo", region.sample,
                        old.get("segmentation_mode"), mode)
        want = cfg["segmentation"].get("model") if cfg["segmentation"]["backend"] == "cellpose" and mode != "grid" else None
        if want and old.get("cellpose_model", Path(str(want)).name) != Path(str(want)).name:
            log.warning("%s: segmented with Cellpose model %s, the config says %s; use --force to redo", region.sample,
                        old["cellpose_model"], want)
        log.info("%s: segmented already (use --force to redo)", region.sample)
        return backend
    t0 = time.time()
    log.info("%s: region %s of image %s, %d x %d px", region.sample, region.name, region.image, region.shape[1], region.shape[0])
    for f in FEATURE_FILES:  # features of the old masks would no longer match
        (d / f).unlink(missing_ok=True)
    nuc_p, cell_p, grid_p = (d / f for f in SEG_FILES)
    if mode == "grid":  # squares instead of cells: no nuclei, no Cellpose
        nuc = None
        cell, grid, tis, f = grid_region(source, region, cfg)
        _write_labels(cell_p, cell)
        grid.to_parquet(grid_p, index=False)
        try:
            grid_qc(source, region, cfg, cell, tis, f, cfg.out / "qc" / f"{region.sample}_grid.png")
        except Exception as e:  # QC image is a convenience
            log.warning("  grid QC image failed: %s", e)
        del tis
        nuc_p.unlink(missing_ok=True)  # from an earlier run with cells
    else:
        grid_p.unlink(missing_ok=True)
        if backend is None:
            backend = make_backend(cfg["segmentation"], source.pixel_size_um)
        nuc, cell = segment_region(source, region, cfg, backend)
        _write_labels(nuc_p, nuc)
        _write_labels(cell_p, cell)
    try:
        qc_overlay(source, region, nuc, cell, cfg, cfg.out / "qc" / f"{region.sample}_segmentation.png")
    except Exception as e:  # QC image is a convenience
        log.warning("  QC overlay failed: %s", e)
    n = int(cell.max())
    meta = region.to_json()
    meta.update({
        "segmented": True, "complete": False, "n_objects": n, "pixel_size_um": source.pixel_size_um,
        "segmentation_mode": mode, "backend": cfg["segmentation"]["backend"],
        "image_path": source.image(region.image).path, "image_series": source.image(region.image).series,
        "seconds_segment": round(time.time() - t0, 1),
    })
    if mode != "grid" and getattr(backend, "model_name", None):
        meta["cellpose_model"] = backend.model_name
    if mode == "grid":
        meta["grid"] = {k: cfg["segmentation"][k] for k in ("grid_px", "grid_min_region_fraction", "grid_min_tissue_fraction",
                                                          "grid_tissue_threshold", "grid_tissue_smooth_um")}
        meta["grid"]["grid_tissue_channels"] = tissue_channels(source, cfg)
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("%s: %d %s segmented in %.0f s", region.sample, n, "squares" if mode == "grid" else "cells", time.time() - t0)
    return backend


def stored_thumbnail_channels(d: Path, meta: dict) -> list[str] | None:
    """Channels of the sample's thumbs.npz; [] when it has none although it has objects (deleted, or
    extracted without thumbnail channels); None when there is nothing to compare (no objects)."""
    p = d / "thumbs.npz"
    if p.exists():
        with np.load(p, allow_pickle=False) as z:
            return [str(c) for c in z["channels"]]
    return [] if meta.get("n_objects") else None


def extract_sample(source, region, cfg, force=False) -> bool:
    """Features, thumbnails and spots of one segmented sample, from its saved masks: cells.parquet,
    thumbs.npz, spots.parquet; meta.json then says complete. Skipped when done with the same
    settings (features, thumbnails, spots), unless force. Returns whether it ran."""
    d = cfg.sample_dir(region.sample)
    if not is_segmented(cfg, region.sample):
        raise FileNotFoundError(f"{region.sample}: not segmented yet; run `vollmilch segment` first")
    meta = _read_meta(d)
    settings = feature_settings(cfg)
    if not force and meta.get("complete") and (d / "cells.parquet").exists():
        stored = stored_thumbnail_channels(d, meta) if int(cfg["thumbnails"].get("max_per_sample", 3000)) > 0 else None
        want = list(cfg["thumbnails"].get("channels") or [])
        if stored is not None and stored != want:  # also caught when the settings record is missing (older output)
            log.info("%s: thumbnail channels %s differ from the config's %s; extracting again", region.sample,
                     stored, want)
        elif meta.get("feature_settings", settings) == settings:  # older output has no record: kept
            log.info("%s: features extracted already (use --force to redo)", region.sample)
            return False
        else:
            log.info("%s: feature settings changed since the last extraction; extracting again", region.sample)
    t0 = time.time()
    grid_mode = cfg["segmentation"]["mode"] == "grid"
    if grid_mode != (meta.get("segmentation_mode") == "grid"):
        raise ValueError(f"{region.sample}: segmented with mode {meta.get('segmentation_mode')}, the config says "
                         f"{cfg['segmentation']['mode']}; run `vollmilch segment --force`")
    cell = read_labels(d / "cell_labels.tif")
    nuc = None if grid_mode else read_labels(d / "nuclei_labels.tif")
    grid = pd.read_parquet(d / "grid.parquet") if grid_mode else None
    n = int(cell.max())
    log.info("%s: %d objects; extracting features", region.sample, n)
    rng = np.random.default_rng(sample_seed(region.sample, cfg["embedding"].get("seed", 0)))
    df, thumbs = extract_features(source, region, nuc, cell, cfg, rng, grid=grid)
    spot_summary = None
    spots_p = d / "spots.parquet"
    if cfg["spots"].get("channels"):
        from .spots import run_spots

        by, _, bx, _ = region.bbox
        oid = df["object_id"].to_numpy()
        row = {int(o): i for i, o in enumerate(oid)}
        ti = np.array([row[int(o)] for o in thumbs["ids"]], int)
        centers = (np.stack([np.round(df["y_px"].to_numpy()[ti] - by - 0.5),
                             np.round(df["x_px"].to_numpy()[ti] - bx - 0.5)], 1).astype(np.int64)
                   if len(ti) else np.zeros((0, 2), np.int64))
        feats, table, spot_summary = run_spots(source, region, nuc, cell, cfg, thumbs, centers)
        df = pd.concat([df, feats.reset_index(drop=True)], axis=1)
        table.to_parquet(spots_p, index=False)
    elif spots_p.exists():
        spots_p.unlink()  # spots switched off since the last run
    df.insert(0, "cell_id", [f"{region.sample}:{i}" for i in df["object_id"]])
    df.insert(1, "sample", region.sample)
    df.insert(2, "image", region.image)
    df.to_parquet(d / "cells.parquet", index=False)
    (d / "thumbs.npz").unlink(missing_ok=True)
    if len(thumbs["ids"]):
        np.savez_compressed(
            d / "thumbs.npz", ids=thumbs["ids"], channels=np.array(thumbs["channels"]),
            outlines=thumbs.get("outlines"), half=thumbs["half"], bin=thumbs.get("bin", 1),
            **{f"img_{i}": thumbs["imgs"][c] for i, c in enumerate(thumbs["channels"])},
        )
    meta.update({"segmented": True, "complete": True, "n_objects": n, "feature_settings": settings,
                 "seconds_extract": round(time.time() - t0, 1)})
    meta.pop("spots", None)
    meta.pop("spot_settings", None)
    if spot_summary:
        meta["spots"] = spot_summary
        meta["spot_settings"] = {k: v for k, v in cfg["spots"].items()}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("%s: features of %d %s in %.0f s", region.sample, n, "squares" if grid_mode else "cells", time.time() - t0)
    return True


def _open_regions(cfg, samples=None):
    """(source, regions), optionally only the named samples (sample or region name). PNG sources:
    writes the OME-TIFF that QuPath opens, once."""
    source = open_source(cfg)
    regions = get_regions(cfg, source)
    if samples:
        want = set(samples)
        regions = [r for r in regions if r.sample in want or r.name in want]
        if not regions:
            source.close()
            raise ValueError(f"none of {sorted(want)} found")
    if isinstance(source, PngFolderSource):
        for im in source.images:
            p = Path(im.path)
            if not p.exists():
                source.write_ome_tiff(im.name, p)
                log.info("wrote %s (open this in QuPath)", p)
    return source, regions


def run_segmentation(cfg, samples=None, force=False, reuse_segmentation=False, extract=True):
    """`vollmilch segment`: the masks of every sample (resumable), then, with extract (the default
    here; the command line's `--extract`), the features (run_extraction). reuse_segmentation: keep
    the masks and only extract again (former `segment --reuse-segmentation`; now `vollmilch extract`)."""
    if reuse_segmentation:
        return run_extraction(cfg, samples, force=True)
    source, regions = _open_regions(cfg, samples)
    cfg.out.mkdir(parents=True, exist_ok=True)
    (cfg.out / "regions.json").write_text(json.dumps([r.to_json() for r in get_regions(cfg, source)], indent=1))
    log.info("%d samples, %d channels, %.4f µm/px", len(regions), len(source.channel_names), source.pixel_size_um)
    backend = None
    try:
        for r in regions:
            backend = segment_sample(source, r, cfg, backend, force=force)
    finally:
        source.close()
    if extract:
        run_extraction(cfg, samples, force=force)


def run_extraction(cfg, samples=None, force=False):
    """`vollmilch extract`: features, thumbnails and spots of every segmented sample, from the saved
    masks. Samples done with the same settings are skipped (force: redo all)."""
    source, regions = _open_regions(cfg, samples)
    todo = [r for r in regions if is_segmented(cfg, r.sample)]
    missing = [r.sample for r in regions if not is_segmented(cfg, r.sample)]
    if missing:
        log.warning("not segmented yet (run `vollmilch segment`): %s", ", ".join(missing))
    try:
        for r in todo:
            extract_sample(source, r, cfg, force=force)
    finally:
        source.close()
    if cfg["spots"].get("channels"):
        from .spots import write_summary

        p = write_summary(cfg, completed_samples(cfg))
        if p:
            log.info("spot summary: %s", p)


# ---------------------------------------------------------------------------- loading
_WARNED_OTHER: set[tuple[str, ...]] = set()


def config_samples(cfg) -> set[str] | None:
    """Names of the samples the config defines (its source and regions). When the images cannot
    be opened (e.g. a notebook on another machine), the samples of the last `vollmilch segment`
    (regions.json); None if that is missing too. Cached on cfg while source and regions stay the same."""
    key = json.dumps([str(cfg.out), cfg["source"], cfg["regions"]], sort_keys=True, default=str)
    cache = cfg.__dict__.setdefault("_config_samples", {})
    if key not in cache:
        try:
            source = open_source(cfg)
            try:
                names = {r.sample for r in get_regions(cfg, source)}
            finally:
                source.close()
        except Exception as e:  # images or region files not available here
            p = cfg.out / "regions.json"
            names = {r["sample"] for r in json.loads(p.read_text())} if p.exists() else None
            log.debug("config samples from %s (%s)", p if names is not None else "nowhere", e)
        cache[key] = names
    return cache[key]


def completed_samples(cfg) -> list[str]:
    """Samples of the config whose features are extracted, in folder order. Sample folders the
    config no longer defines (an earlier run with other regions) are left out, with a warning."""
    root = cfg.out / "samples"
    out = []
    if root.exists():
        for d in sorted(root.iterdir()):
            m = d / "meta.json"
            if m.exists() and json.loads(m.read_text()).get("complete") and (d / "cells.parquet").exists():
                out.append(d.name)
    want = config_samples(cfg) if out else None
    if want is not None:
        other = [s for s in out if s not in want]
        if other and (str(root), *other) not in _WARNED_OTHER:  # once, not for every load
            _WARNED_OTHER.add((str(root), *other))
            log.warning("ignoring %d sample folder(s) in %s that the config does not define: %s "
                        "(from an earlier run? move or delete them)", len(other), root, ", ".join(other))
        out = [s for s in out if s in want]
    return out


def load_samples_table(cfg) -> pd.DataFrame | None:
    p = cfg.get("samples_table")
    if not p:
        return None
    t = pd.read_csv(p, sep=None, engine="python", dtype=str)
    if "sample" not in t.columns:
        raise ValueError(f"{p} needs a 'sample' column")
    return t


# columns of the cell table (and exports) a samples table must not redefine
RESERVED_COLUMNS = {"sample", "image", "cell", "cell_id", "object_id", "x_px", "y_px", "x_um", "y_um", "has_nucleus",
                    "grid_row", "grid_col", "population", "population_path", "in_embedding"}


def _delimiter(path: Path) -> str:
    import csv

    try:
        return csv.Sniffer().sniff(path.read_text(encoding="utf-8")[:4096], delimiters=",;\t").delimiter
    except (csv.Error, OSError):
        return ","


def check_sample_columns(columns) -> list[str]:
    """Column names for a samples table, stripped; ValueError for empty, repeated or reserved ones."""
    cols = []
    for c in columns:
        c = str(c).strip()
        if not c or ":" in c or c in RESERVED_COLUMNS or c.startswith(("leiden_", "gate_")):
            raise ValueError(f"samples table: {c!r} cannot be a column name (empty, with ':' or used by vollmilch: "
                             f"{', '.join(sorted(RESERVED_COLUMNS))}, leiden_*, gate_*)")
        if c in cols:
            raise ValueError(f"samples table: column {c!r} given twice")
        cols.append(c)
    return cols


def update_samples_table(path, samples, columns=()) -> tuple[list[str], list[str]]:
    """Create or extend a samples table: one row per sample (in the given order) and the given
    columns. Existing rows, values, column order and delimiter are kept; new columns start empty;
    rows of samples not given are kept. Returns (added samples, added columns)."""
    path = Path(path)
    cols = check_sample_columns(columns)
    if path.is_file():
        sep = _delimiter(path)
        t = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
        if "sample" not in t.columns:
            raise ValueError(f"{path} needs a 'sample' column")
    else:
        sep, t = ",", pd.DataFrame({"sample": pd.Series(dtype=str)})
    new_cols = [c for c in cols if c not in t.columns]
    for c in new_cols:
        t[c] = ""
    have = set(t["sample"])
    new_rows = [s for s in dict.fromkeys(map(str, samples)) if s not in have]
    if new_rows:
        t = pd.concat([t, pd.DataFrame({"sample": new_rows})], ignore_index=True).fillna("")
    if new_rows or new_cols or not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(path, sep=sep, index=False)
    return new_rows, new_cols


def samples_table_issues(cfg, samples) -> list[str]:
    """Problems of the samples table for these samples: missing rows, rows of unknown samples,
    empty cells in the Harmony batch columns."""
    from .config import batch_keys

    t = load_samples_table(cfg)
    if t is None:
        return []
    out = []
    samples = list(dict.fromkeys(map(str, samples)))
    missing = [s for s in samples if s not in set(t["sample"])]
    if missing:
        out.append(f"no row for {len(missing)} sample(s): {', '.join(missing[:8])}{' ...' if len(missing) > 8 else ''} "
                   f"(`vollmilch samples <config>` adds them)")
    extra = [s for s in t["sample"] if s not in set(samples)]
    if extra:
        out.append(f"rows for samples not found: {', '.join(extra[:8])}{' ...' if len(extra) > 8 else ''}")
    rows = t[t["sample"].isin(samples)]
    for k in batch_keys(cfg):
        if k in RESERVED_COLUMNS:  # sample, image: from the cell table
            continue
        if k not in t.columns:
            out.append(f"embedding.batch_key {k!r} is not a column of the samples table")
            continue
        empty = rows.loc[rows[k].isna() | (rows[k].astype(str).str.strip() == ""), "sample"].tolist()
        if empty:
            out.append(f"batch key {k!r} is empty for {', '.join(empty[:8])}{' ...' if len(empty) > 8 else ''}: "
                       "fill it in before `vollmilch embed`")
    return out


LABEL_NA = "NA"
LABELS_FILE = "cell_labels.parquet"


def write_cell_labels(cfg, labels: pd.DataFrame | None) -> None:
    """Keep `<output>/cell_labels.parquet` in step with the config's cell_labels, for other tools
    (quattropak --vollmilch): the merged labels, with the source files and their modification times
    in the Parquet metadata (key "vollmilch.cell_labels") so a reader can tell when a CSV changed since.
    Without cell_labels the file is removed."""
    if getattr(cfg, "out", None) is None:
        return
    out = Path(cfg.out)
    path = out / LABELS_FILE
    if labels is None:
        if path.exists():
            path.unlink()
        return
    if not out.is_dir():
        return
    import pyarrow as pa
    import pyarrow.parquet as pq

    sources = [{"path": str(Path(p).resolve()), "mtime": Path(p).stat().st_mtime} for p in cfg.get("cell_labels") or []]
    t = pa.Table.from_pandas(labels, preserve_index=False)
    t = t.replace_schema_metadata({**(t.schema.metadata or {}),
                                   b"vollmilch.cell_labels": json.dumps({"sources": sources}).encode()})
    tmp = path.with_name(f".{LABELS_FILE}.tmp")
    pq.write_table(t, tmp)
    tmp.replace(path)   # readers never see a half-written file


def load_cell_labels(cfg) -> pd.DataFrame | None:
    """The `cell_labels` files (per-cell annotations from other tools, e.g. Seurat cell types) as one
    table: cell_id plus one text column per annotation. Several files are joined on cell_id.
    A first column without a name (R's write.csv row names) is taken as cell_id.
    Also writes them to `<output>/cell_labels.parquet` for quattropak (see write_cell_labels)."""
    paths = cfg.get("cell_labels") or []
    if not paths:
        write_cell_labels(cfg, None)
        return None
    out = None
    for p in paths:
        t = pd.read_csv(p, sep=_delimiter(Path(p)), dtype=str, keep_default_na=False)  # not the IDs' colon
        first = t.columns[0]
        if "cell_id" not in t.columns and (str(first).strip() in ("", "cell", "cell_name", "barcode")
                                           or str(first).startswith("Unnamed:")):
            t = t.rename(columns={first: "cell_id"})
        if "cell_id" not in t.columns:
            raise ValueError(f"cell_labels {p}: needs a 'cell_id' column (vollmilch cell IDs, '<sample>:<object id>')")
        t["cell_id"] = t["cell_id"].str.strip()
        dup = t["cell_id"][t["cell_id"].duplicated()].unique().tolist()
        if dup:
            raise ValueError(f"cell_labels {p}: {len(dup)} cell ID(s) listed more than once, e.g. {', '.join(dup[:3])}")
        cols = [c for c in t.columns if c != "cell_id"]
        if not cols:
            raise ValueError(f"cell_labels {p}: no label columns besides cell_id")
        for c in cols:
            if c != c.strip() or not c or ":" in c or c in RESERVED_COLUMNS or c.startswith(("leiden", "gate_")):
                raise ValueError(f"cell_labels {p}: {c!r} cannot be a column name (empty, with ':' or used by vollmilch: "
                                 f"{', '.join(sorted(RESERVED_COLUMNS))}, leiden*, gate_*); rename it")
            if out is not None and c in out.columns:
                raise ValueError(f"cell_labels: column {c!r} is in more than one file")
        t[cols] = t[cols].apply(lambda s: s.str.strip()).replace("", LABEL_NA)
        out = t if out is None else out.merge(t, on="cell_id", how="outer")
    out = out.fillna(LABEL_NA)
    write_cell_labels(cfg, out)
    return out


def merge_cell_labels(cfg, df: pd.DataFrame, labels: pd.DataFrame | None = None) -> pd.DataFrame:
    """df plus the cell_labels columns (text; 'NA' for cells the files do not list), with warnings
    for cells without a label and labels for cells that do not exist."""
    labels = load_cell_labels(cfg) if labels is None else labels
    if labels is None:
        return df
    clash = [c for c in labels.columns if c != "cell_id" and c in df.columns]
    if clash:
        raise ValueError(f"cell_labels: column(s) {', '.join(clash)} already in the cell table (samples_table or "
                         "features); rename them in the labels file")
    ids = set(df["cell_id"])
    shown = set(df["sample"].astype(str))
    lab_ids = labels["cell_id"]
    hit = lab_ids.isin(ids)
    n_hit = int(hit.sum())
    if n_hit == 0:
        raise ValueError(f"cell_labels: none of the {len(labels)} cell IDs (e.g. {', '.join(lab_ids.head(3))}) is a "
                         f"vollmilch cell (e.g. {', '.join(df['cell_id'].head(3))}). Use the cell names of vollmilch's "
                         "Seurat export, without prefixes added by merge() or RenameCells()")
    # rows of samples that are loaded (--samples loads fewer) but name no cell of them
    smp = lab_ids.str.rsplit(":", n=1).str[0]
    stray = lab_ids[~hit & smp.isin(shown)]
    if len(stray):
        log.warning("cell_labels: %d cell ID(s) do not exist (segmentation changed since the labels were made?), "
                    "e.g. %s", len(stray), ", ".join(stray.head(3)))
    n_miss = len(df) - int(df["cell_id"].isin(set(lab_ids)).sum())
    if n_miss:
        log.warning("cell_labels: %d of %d cells have no label (%s)", n_miss, len(df), LABEL_NA)
    out = df.merge(labels[hit], on="cell_id", how="left")
    cols = [c for c in labels.columns if c != "cell_id"]
    out[cols] = out[cols].fillna(LABEL_NA)
    return out


def load_cells(cfg, samples=None) -> pd.DataFrame:
    names = samples or completed_samples(cfg)
    if not names:
        raise FileNotFoundError(f"no samples with features in {cfg.out / 'samples'}; run `vollmilch segment` and `vollmilch extract` first")
    df = pd.concat([pd.read_parquet(cfg.sample_dir(s) / "cells.parquet") for s in names], ignore_index=True)
    st = load_samples_table(cfg)
    if st is not None:
        extra = [c for c in st.columns if c != "sample" and c not in df.columns]
        missing = set(df["sample"]) - set(st["sample"])
        if missing:
            log.warning("samples missing from samples_table: %s", sorted(missing))
        df = df.merge(st[["sample", *extra]], on="sample", how="left")
    return merge_cell_labels(cfg, df)


def sample_meta(cfg, sample) -> dict:
    return json.loads((cfg.sample_dir(sample) / "meta.json").read_text())
