"""Configuration: YAML file merged over the defaults in config_template.yaml."""
from __future__ import annotations

import copy
import logging
import os
import re
from importlib import resources
from pathlib import Path

import yaml

log = logging.getLogger("vollmilch")

TEMPLATE = resources.files("vollmilch").joinpath("config_template.yaml")


def template_text() -> str:
    return TEMPLATE.read_text(encoding="utf-8")


def _defaults() -> dict:
    d = yaml.safe_load(template_text())
    d["regions"] = {"type": "none", "path": None, "name_property": "name", "include": None}
    d["source"] = {"type": None, "path": None, "pixel_size_um": None,
                   "channel_name_regex": None, "channel_names": None}
    d["samples_table"] = None
    d["cell_labels"] = None
    # set from `measures` (a config written by vollmilch init or from the template); hand-written
    # configs without `measures` may still set them one by one, as before
    d["features"].update({"compartments": ["nucleus", "cell"], "stats": ["mean"]})
    d["embedding"].update({"compartment": "cell", "stat": "mean"})
    d["report"].update({"compartments": ["cell", "nucleus"], "stats": ["mean"]})
    return d


COMPARTMENTS = ("nucleus", "cell", "cytoplasm")
LEGACY_MEASURE_KEYS = (("features", "compartments"), ("features", "stats"), ("embedding", "compartment"),
                       ("embedding", "stat"), ("report", "compartments"), ("report", "stats"))


def is_stat(s) -> bool:
    return s in ("median", "mean", "max", "sd", "pos") or bool(re.fullmatch(r"p[1-9][0-9]?", str(s)))


def parse_measure(m) -> tuple[str, str]:
    """'cell mean' (also 'cell:mean', 'cell_mean') -> ('cell', 'mean')."""
    parts = re.split(r"[\s:_]+", str(m).strip().lower()) if m is not None else []
    if len(parts) != 2 or parts[0] not in COMPARTMENTS or not is_stat(parts[1]):
        raise ValueError(f"measures: {m!r} is not '<compartment> <stat>', e.g. 'cell mean' or 'nucleus median' "
                         f"(compartments {', '.join(COMPARTMENTS)}; stats mean, median, max, sd, pos, p1 ... p99)")
    return parts[0], parts[1]


def measure_label(m) -> str:
    return f"{m[0]} {m[1]}"


def _apply_measures(cfg, user: dict) -> None:
    """`measures: {main, also}` sets features.compartments/stats, embedding.compartment/stat and
    report.compartments/stats in one place."""
    ms = user.get("measures")
    if not ms:
        return
    if not isinstance(ms, dict):
        raise ValueError("measures must be a mapping: {main: cell mean, also: [nucleus mean]}")
    main = parse_measure(ms.get("main") or "cell mean")
    if main[1] == "pos":
        raise ValueError("measures.main cannot be pos (a share of pixels, not an intensity)")
    also = ms.get("also") or []
    also = [also] if isinstance(also, str) else list(also)
    allm = list(dict.fromkeys([main, *map(parse_measure, also)]))
    given = [f"{s}.{k}" for s, k in LEGACY_MEASURE_KEYS if k in (user.get(s) or {})]
    if given:
        log.warning("measures sets the markers' compartments and stats; ignoring %s", ", ".join(given))
    comps = list(dict.fromkeys(c for c, _ in allm))
    stats = list(dict.fromkeys(s for _, s in allm))
    cfg["features"]["compartments"] = [c for c in COMPARTMENTS if c in comps]
    cfg["features"]["stats"] = stats
    cfg["embedding"]["compartment"], cfg["embedding"]["stat"] = main
    cfg["report"]["compartments"] = comps
    cfg["report"]["stats"] = stats
    cfg["_measures"] = allm


def _resolve_measures(cfg) -> None:
    """cfg['_measures']: the (compartment, stat) pairs shown in the viewer and exported, main first.
    Without `measures`: embedding.compartment/stat, then report.compartments x report.stats. Nuclei
    mode has no separate cell (cell = nucleus), grid mode no nucleus (cell = the square)."""
    ec = cfg["embedding"]
    ms = cfg.get("_measures") or [(ec["compartment"], ec["stat"]),
                                  *[(c, s) for c in cfg["report"]["compartments"] for s in cfg["report"]["stats"]]]
    mode = cfg["segmentation"]["mode"]
    if mode == "nuclei":
        ms = [("nucleus", s) for _, s in ms]
    elif mode == "grid":
        ms = [("cell", s) for _, s in ms]
    fs = set(cfg["features"]["stats"]) | {"pos"}  # pos is always extracted
    fc = set(cfg["features"]["compartments"]) | ({"nucleus"} if mode == "nuclei" else set())
    cfg["_measures"] = [m for m in dict.fromkeys(ms) if m[1] in fs and m[0] in fc]


def _merge(base: dict, over: dict, path: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if k not in base:
            log.warning("unknown config key %s%s (ignored? check spelling)", path, k)
            out[k] = v
        elif isinstance(base[k], dict) and isinstance(v, dict) and k not in ("cofactors",):
            out[k] = _merge(base[k], v, f"{path}{k}.")
        else:
            out[k] = v
    return out


class Config(dict):
    """dict with attribute access for the top-level sections."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    @property
    def out(self) -> Path:
        return Path(self["output"])

    def sample_dir(self, sample: str) -> Path:
        return self.out / "samples" / sample


def read_cofactor_table(path) -> dict[str, float]:
    """marker -> cofactor from a CSV/TSV with columns marker, cofactor (others ignored, e.g. the
    file written by the cofactor viewer). Rows with an empty cofactor fall back to the default."""
    import pandas as pd

    t = pd.read_csv(path, sep=None, engine="python", dtype=str, keep_default_na=False)
    cols = {c.strip().lower(): c for c in t.columns}
    if "marker" not in cols or "cofactor" not in cols:
        raise ValueError(f"{path}: needs the columns marker and cofactor (found {', '.join(t.columns)})")
    out = {}
    for m, v in zip(t[cols["marker"]], t[cols["cofactor"]]):
        m, v = (m or "").strip(), (v or "").strip()
        if not m or not v:
            continue
        try:
            c = float(v)
        except ValueError:
            raise ValueError(f"{path}: cofactor of {m} is not a number: {v!r}") from None
        if not c > 0:
            raise ValueError(f"{path}: cofactor of {m} must be > 0 (is {v})")
        if m in out:
            raise ValueError(f"{path}: marker {m} listed twice")
        out[m] = c
    return out


def leiden_resolutions(value) -> list[float]:
    """embedding.leiden_resolution: one number or a list -> list of distinct positive floats."""
    vals = value if isinstance(value, (list, tuple)) else [1.0 if value is None else value]
    out = []
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float, str)):
            raise ValueError(f"embedding.leiden_resolution: {v!r} is not a number")
        try:
            f = float(v)
        except ValueError:
            raise ValueError(f"embedding.leiden_resolution: {v!r} is not a number") from None
        if not f > 0 or f != f or f == float("inf"):
            raise ValueError(f"embedding.leiden_resolution must be > 0 (is {v!r})")
        if f in out:
            raise ValueError(f"embedding.leiden_resolution: {res_label(f)} listed twice")
        out.append(f)
    if not out:
        raise ValueError("embedding.leiden_resolution is empty")
    return out


def res_label(r) -> str:
    """Resolution as used in column names: 1 -> '1.0', 0.5 -> '0.5'."""
    return str(float(r))


def require_cofactors(cfg: Config) -> None:
    """Raise if transform.cofactors names a file that does not exist: the asinh transform (embedding,
    gating viewer, gate export, Seurat) would silently use transform.cofactor for every marker."""
    tr = cfg["transform"]
    if tr.get("_cofactors_missing"):
        cfg_name = Path(cfg["_config_path"]).name
        raise ValueError(
            f"transform.cofactors: {tr['_cofactors_file']} does not exist yet. Run `vollmilch cofactors {cfg_name}` "
            f"once every sample is extracted: it saves the suggested cofactors there, and its viewer lets you tune "
            f"them. Or remove transform.cofactors to use transform.cofactor ({tr.get('cofactor', 5)}) for every marker.")


def _check_grid(cfg: Config) -> None:
    """segmentation.mode grid: validate the grid settings and reduce what needs nuclei (a config
    from `vollmilch init` lists nucleus compartments and spots.assign: nucleus)."""
    seg = cfg["segmentation"]
    g = seg.get("grid_px")
    if isinstance(g, bool) or not isinstance(g, int) or g < 2:
        raise ValueError(f"segmentation.grid_px must be an integer >= 2 (is {g!r})")
    for k in ("grid_min_region_fraction", "grid_min_tissue_fraction", "grid_tissue_threshold"):
        v = seg.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
            raise ValueError(f"segmentation.{k} must be a number from 0 to 1 (is {v!r})")
    sm = seg.get("grid_tissue_smooth_um")
    if isinstance(sm, bool) or not isinstance(sm, (int, float)) or sm < 0:
        raise ValueError(f"segmentation.grid_tissue_smooth_um must be a number >= 0 (is {sm!r})")
    tc = seg.get("grid_tissue_channels")  # null: resolved by segmentation.tissue_channels
    if isinstance(tc, str):
        seg["grid_tissue_channels"] = [tc]
    elif tc is not None and not tc:
        raise ValueError("segmentation.grid_tissue_channels is empty (null = the default)")
    for sec in ("features", "report"):
        comps = list(cfg[sec]["compartments"])
        if comps != ["cell"]:
            if any(c != "cell" for c in comps):
                log.info("segmentation.mode grid: squares have no nucleus; %s.compartments %s -> [cell]", sec, comps)
            cfg[sec]["compartments"] = ["cell"]
    cfg["embedding"]["compartment"] = "cell"
    cfg["features"]["nuclear_texture"] = False
    if cfg["spots"].get("channels") and cfg["spots"].get("assign") != "cell":
        log.warning("segmentation.mode grid: spots are counted per square (spots.assign: cell)")
    cfg["spots"]["assign"] = "cell"


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    user = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = Config(_merge(_defaults(), user))
    base = path.parent

    def res(p):
        if p is None:
            return None
        p = Path(str(p)).expanduser()
        return os.path.normpath(p if p.is_absolute() else base / p)

    if not cfg["source"].get("path") or not cfg["source"].get("type"):
        raise ValueError("config: source.type and source.path are required")
    cfg["source"]["path"] = res(cfg["source"]["path"])
    if cfg["regions"].get("path"):
        cfg["regions"]["path"] = res(cfg["regions"]["path"])
    if cfg.get("samples_table"):
        cfg["samples_table"] = res(cfg["samples_table"])
    if cfg.get("cell_labels"):
        cl = cfg["cell_labels"]
        if not isinstance(cl, (str, list)) or (isinstance(cl, list) and not all(isinstance(x, str) for x in cl)):
            raise ValueError("cell_labels must be a CSV file or a list of them")
        cfg["cell_labels"] = [res(x) for x in ([cl] if isinstance(cl, str) else cl)]
    cfg["output"] = res(cfg["output"])
    cfg["_config_path"] = str(path)
    tr = cfg["transform"]
    if isinstance(tr.get("cofactors"), str):
        tr["_cofactors_file"] = res(tr["cofactors"])
        if Path(tr["_cofactors_file"]).is_file():
            tr["cofactors"] = read_cofactor_table(tr["_cofactors_file"])
        else:
            # Normal right after `vollmilch init`: the file comes from `vollmilch cofactors`. Commands that
            # apply the transform refuse to run (require_cofactors); the others need no cofactors.
            tr["cofactors"] = {}
            tr["_cofactors_missing"] = True
            log.debug("transform.cofactors: %s does not exist yet", tr["_cofactors_file"])
    elif tr.get("cofactors") is not None and not isinstance(tr["cofactors"], dict):
        raise ValueError("transform.cofactors must be a mapping {marker: cofactor} or a CSV file")

    _apply_measures(cfg, user)
    seg = cfg["segmentation"]
    if seg["mode"] not in ("nuclei", "expand", "cells", "grid"):
        raise ValueError("segmentation.mode must be nuclei, expand, cells or grid")
    if seg["mode"] == "grid":
        _check_grid(cfg)
    if seg["mode"] == "cells" and not seg["cyto_channels"]:
        raise ValueError("segmentation.mode=cells needs segmentation.cyto_channels")
    if seg["mode"] == "cells" and seg["backend"] != "cellpose":
        raise ValueError("segmentation.mode=cells needs backend=cellpose")
    for c in cfg["features"]["compartments"]:
        if c not in COMPARTMENTS:
            raise ValueError(f"unknown compartment {c}")
    for s in cfg["features"]["stats"]:
        if not is_stat(s):
            raise ValueError(f"unknown stat {s} (mean, median, max, sd, pos or a percentile p1 ... p99, e.g. p90)")
    for k, lo, hi in (("positive_fraction", 0, 1), ("positive_asinh", 0, float("inf"))):
        v = cfg["features"].get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise ValueError(f"features.{k} must be a number from {lo} to {hi} (is {v!r})")
    # embedding and report can only use extracted statistics. A config from `vollmilch init` lists
    # every key, so a changed features.stats (e.g. [median]) usually leaves embedding.stat: mean
    # behind: use the first of features.stats instead and say so, rather than refuse the config.
    fs = list(cfg["features"]["stats"])
    if not fs:
        raise ValueError("features.stats is empty")
    if cfg["embedding"]["stat"] not in fs:
        log.warning("embedding.stat %s is not in features.stats %s; using %s", cfg["embedding"]["stat"], fs, fs[0])
        cfg["embedding"]["stat"] = fs[0]
    if not isinstance(cfg["transform"].get("background_subtracted", False), bool):
        raise ValueError(f"transform.background_subtracted must be true or false (is {cfg['transform']['background_subtracted']!r})")
    cfg["embedding"]["leiden_resolution"] = leiden_resolutions(cfg["embedding"].get("leiden_resolution"))
    batch_keys(cfg)  # validates embedding.batch_key
    rep = [s for s in cfg["report"]["stats"] if s in fs] or fs[:1]
    if rep != cfg["report"]["stats"]:
        log.warning("report.stats %s: only statistics in features.stats %s can be shown; using %s",
                    cfg["report"]["stats"], fs, rep)
    cfg["report"]["stats"] = rep
    _resolve_measures(cfg)
    sp = cfg["spots"]
    if sp.get("channels") is None:
        sp["channels"] = []
    if isinstance(sp["channels"], str):
        sp["channels"] = [sp["channels"]]
    if sp.get("assign") not in ("nucleus", "cell"):
        raise ValueError(f"spots.assign must be nucleus or cell (is {sp.get('assign')})")
    thr = sp.get("threshold")
    if thr not in (None, "auto") and not isinstance(thr, (int, float)):
        raise ValueError(f"spots.threshold must be auto or a number (is {thr!r})")
    px = cfg["pixels"]
    som = px["som"]
    if not (isinstance(som, (list, tuple)) and len(som) == 2 and all(isinstance(x, int) and x >= 2 for x in som)):
        raise ValueError(f"pixels.som must be two integers >= 2, e.g. [40, 40] (is {som})")
    clip = px["clip"]
    if clip != "auto" and not (isinstance(clip, (list, tuple)) and len(clip) == 2 and 0 <= clip[0] < clip[1] <= 100):
        raise ValueError(f"pixels.clip must be auto or [low, high] percentiles with low < high (is {clip})")
    if px["bin"] not in (1, 2, 4, 8):
        raise ValueError(f"pixels.bin must be 1, 2, 4 or 8 (is {px['bin']})")
    return cfg


def batch_keys(cfg) -> list[str]:
    """embedding.batch_key as a list of columns (empty: no Harmony). A column name or a list of them,
    e.g. [patient, run]: Harmony then corrects for all of them."""
    bk = cfg["embedding"].get("batch_key")
    if bk is None:
        return []
    keys = [bk] if isinstance(bk, str) else bk
    if not isinstance(keys, list) or not all(isinstance(k, str) and k.strip() for k in keys):
        raise ValueError(f"embedding.batch_key must be a column name, a list of them or null (is {bk!r})")
    if len(set(keys)) != len(keys):
        raise ValueError(f"embedding.batch_key lists a column twice: {bk!r}")
    return [k.strip() for k in keys]
