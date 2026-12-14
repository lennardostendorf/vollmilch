"""Per-cell tables shared by the Seurat and SpatialData exports: the marker matrix, the metadata
(sample, position, morphology, Leiden clusters, gated populations) and the UMAP coordinates, so
both exports carry the same values under the same names."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .embed import cofactor, leiden_columns, marker_names, positive_counts
from .gating import _cluster_strings, apply_gates, load_gates, population_path

log = logging.getLogger("vollmilch")

META_SKIP = {"cell_id"}


def r_name(c: str) -> str:
    """Column names R and Python users can type: nucleus:area_um2 -> nucleus_area_um2."""
    return c.replace(":", "_").replace(" ", "_")


def cell_matrix(cfg, df, compartment=None, stat=None):
    """-> (markers, comp, stat, X raw intensities cells x markers with NaN -> 0, cofactors)."""
    ec = cfg["embedding"]
    comp, stat = compartment or ec.get("compartment", "cell"), stat or ec.get("stat", "mean")
    markers = marker_names(df)
    if markers and f"{markers[0]}:{comp}:{stat}" not in df.columns and comp == "cell":
        comp = "nucleus"  # nuclei mode has no separate cell compartment
    cols = [f"{m}:{comp}:{stat}" for m in markers]
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise KeyError(f"not in the cell table: {miss}; available statistics come from features.stats")
    X = df[cols].to_numpy(np.float64)
    n_nan = int(np.isnan(X).sum())
    if n_nan:
        log.warning("%d missing values (e.g. %s of cells without nucleus) written as 0", n_nan, comp)
    return markers, comp, stat, np.nan_to_num(X), np.array([cofactor(cfg, m) for m in markers])


def measure_name(comp: str, stat: str) -> str:
    """Name of a further measure's assay or layer: cell_median, nucleus_mean."""
    return f"{comp}_{stat}"


def extra_measures(cfg, df, main_comp: str, main_stat: str) -> list[dict]:
    """The other measures (cfg['_measures'], see `measures` in the config) that are in the cell
    table, as {"name", "compartment", "stat", "X"} with X raw values (cells x markers, NaN -> 0:
    e.g. nucleus values of cells without a nucleus; `has_nucleus` in the metadata tells them apart).
    `pos` (share of pixels > 0) has no asinh version."""
    markers = marker_names(df)
    out = []
    for comp, stat in cfg.get("_measures") or []:
        if (comp, stat) == (main_comp, main_stat):
            continue
        cols = [f"{m}:{comp}:{stat}" for m in markers]
        if not markers or any(c not in df.columns for c in cols):
            log.warning("measure %s %s is not in the cell table; run `vollmilch extract`", comp, stat)
            continue
        out.append({"name": measure_name(comp, stat), "compartment": comp, "stat": stat,
                    "X": np.nan_to_num(df[cols].to_numpy(np.float64))})
    return out


def leiden_meta_name(emb: str, res: str, harmony: bool) -> str:
    """Leiden column in the exports: leiden_1.0_all, leiden_harmony_1.0_all."""
    return f"leiden_{'harmony_' if harmony else ''}{res}_{emb}"


def cell_metadata(cfg, df, markers, embs, gates_path=None) -> pd.DataFrame:
    """Everything per cell that is not a marker intensity, plus Leiden clusters and gated populations;
    index = cell_id as str."""
    meta = df[[c for c in df.columns if c not in META_SKIP and not (c.count(":") == 2 and c.split(":")[0] in markers)]].copy()
    meta.columns = [r_name(c) for c in meta.columns]
    for c, v in positive_counts(cfg=cfg, df=df).items():
        meta[r_name(c)] = v
    for name, e in embs.items():
        e = e.set_index("cell_id").reindex(df["cell_id"])
        for col, r, harmony in leiden_columns(e):
            meta[leiden_meta_name(name, r, harmony)] = _cluster_strings(e[col])
    if gates_path:
        _, _, member, pops, best = apply_gates(cfg, df, load_gates(gates_path), embs)
        names = np.array(["none"] + [p["name"] for p in pops], dtype=object)
        paths = np.array(["none"] + [population_path(pops, i) for i in range(len(pops))], dtype=object)
        meta["population"], meta["population_path"] = names[best + 1], paths[best + 1]
        for p in pops:
            meta[r_name(f"gate_{p['name']}")] = member[p["id"]]
    meta.index = df["cell_id"].astype(str).to_numpy()
    return meta


def embedding_coords(df, embs) -> dict[str, np.ndarray]:
    """UMAPs per embedding: {'umap_all_harmony': (n, 2)} (or 'umap_all' without Harmony); NaN for cells
    outside an embedding."""
    out = {}
    for name, e in embs.items():
        e = e.set_index("cell_id").reindex(df["cell_id"])
        for v in ("", "_harmony"):
            if f"umap{v}_1" in e.columns:
                out[f"umap_{name}{v}"] = np.column_stack([e[f"umap{v}_1"].to_numpy(np.float64),
                                                          e[f"umap{v}_2"].to_numpy(np.float64)])
    return out
