"""Viewer feature table and gate evaluation.

`viewer_features` builds the exact values the HTML viewer plots (float32, 4 significant
digits); `evaluate_gates` applies a gates JSON saved from the viewer with the same
arithmetic as the viewer's JavaScript, so populations agree cell by cell."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import res_label
from .embed import cofactor, leiden_columns, marker_names

log = logging.getLogger("vollmilch")

CAT_BASE = ["sample", "image"]
NON_FEATURE = {"cell_id", "object_id", "sample", "image", "has_nucleus", "x_px", "y_px", "grid_row", "grid_col"}


def round_sig(x, sig=4) -> np.ndarray:
    x = np.asarray(x, np.float64)
    out = x.copy()
    nz = np.isfinite(x) & (x != 0)
    if nz.any():
        mag = np.floor(np.log10(np.abs(x[nz])))
        f = 10.0 ** (sig - 1 - mag)
        out[nz] = np.round(x[nz] * f) / f
    return out.astype(np.float32)


def load_embeddings(cfg) -> dict[str, pd.DataFrame]:
    d = cfg.out / "embeddings"
    out = {}
    if d.exists():
        for p in sorted(d.glob("*.parquet")):
            out[p.stem] = _upgrade_leiden(pd.read_parquet(p), p.with_suffix(".json"))
    return out


def _upgrade_leiden(e: pd.DataFrame, meta_path) -> pd.DataFrame:
    """Embeddings from vollmilch <= 0.1.0b6 have one resolution in `leiden` / `leiden_harmony`:
    rename them to leiden_<res> / leiden_harmony_<res> (resolution from <name>.json, else 1.0)."""
    if "leiden" not in e.columns and "leiden_harmony" not in e.columns:
        return e
    r = 1.0
    try:
        v = json.loads(Path(meta_path).read_text()).get("params", {}).get("leiden_resolution")
        r = float(v[0] if isinstance(v, list) else v)
    except (OSError, ValueError, TypeError, IndexError, AttributeError):
        pass
    return e.rename(columns={"leiden": f"leiden_{res_label(r)}", "leiden_harmony": f"leiden_harmony_{res_label(r)}"})


def leiden_key(name: str, res: str, harmony: bool) -> str:
    """Viewer category of a Leiden column: 'leiden 1.0 all', 'leiden harmony 1.0 all'."""
    return f"leiden {'harmony ' if harmony else ''}{res} {name}"


def _cluster_strings(lc: pd.Series) -> np.ndarray:
    """Cluster numbers as strings; 'NA' for cells outside the embedding (a population embedding)."""
    return np.where(lc.isna(), "NA", lc.fillna(-1).astype(int).astype(str))


def viewer_features(df: pd.DataFrame, cfg, embeddings: dict | None = None):
    """Returns (numeric DataFrame of float32, list of column descriptors, categorical dict)."""
    rc = cfg["report"]
    cols, desc = {}, []
    markers = marker_names(df)
    for comp in rc.get("compartments") or ["cell", "nucleus"]:
        for st in rc.get("stats") or ["mean"]:
            for m in markers:
                c = f"{m}:{comp}:{st}"
                if c not in df.columns:
                    continue
                cf = cofactor(cfg, m)
                cols[c] = round_sig(np.arcsinh(df[c].to_numpy(np.float64) / cf))
                desc.append({"key": c, "label": f"{m}", "group": f"Markers: {comp} {st} (asinh)", "marker": m, "cofactor": cf})
    for c in df.columns:
        if c.startswith(("nucleus:", "cell:")) and c.count(":") == 1:
            cols[c] = round_sig(df[c].to_numpy(np.float64))
            grp = "Nucleus" if c.startswith("nucleus:") else ("Square" if cfg["segmentation"]["mode"] == "grid" else "Cell shape")
            desc.append({"key": c, "label": c.split(":", 1)[1], "group": grp})
    for c in df.columns:
        if c.startswith("spots:") and c.count(":") == 2:
            _, ch, f = c.split(":")
            cols[c] = round_sig(df[c].to_numpy(np.float64))
            desc.append({"key": c, "label": f, "group": f"Spots: {ch}"})
    for c in ("x_um", "y_um"):
        cols[c] = round_sig(df[c].to_numpy(np.float64))
        desc.append({"key": c, "label": c, "group": "Position"})
    cats = {}
    for c in CAT_BASE:
        cats[c] = df[c].astype(str).to_numpy()
    st_cols = [c for c in df.columns if c not in cols and c not in NON_FEATURE and not c.startswith(("nucleus:", "cell:", "spots:"))
               and c.count(":") == 0 and c not in ("x_um", "y_um") and c not in CAT_BASE
               and (df[c].dtype == object or pd.api.types.is_string_dtype(df[c]))]
    for c in st_cols:
        cats[c] = df[c].fillna("NA").astype(str).to_numpy()
    for name, e in (embeddings or {}).items():
        e = e.set_index("cell_id").reindex(df["cell_id"])
        for v, lab in (("", "uncorrected"), ("_harmony", "Harmony")):
            if f"umap{v}_1" not in e.columns:
                continue
            for k in (1, 2):
                key = f"emb:{name}:umap{v}_{k}"
                cols[key] = round_sig(e[f"umap{v}_{k}"].to_numpy(np.float64))
                desc.append({"key": key, "label": f"UMAP {k} ({name}, {lab})", "group": "Embedding", "embedding": name, "variant": lab, "dim": k})
        for col, r, harmony in leiden_columns(e):
            cats[leiden_key(name, r, harmony)] = _cluster_strings(e[col])
    if markers and not any(d.get("marker") for d in desc):
        log.warning("no marker columns for report.stats %s in the cell table; if the samples were segmented with other "
                    "features.stats, run `vollmilch segment --reuse-segmentation`", rc.get("stats"))
    return pd.DataFrame(cols), desc, cats


# ---------------------------------------------------------------------------- gates
def load_gates(path) -> dict:
    g = json.loads(Path(path).read_text(encoding="utf-8"))
    if g.get("format") not in ("vollmilch-gates", "cellgate-gates"):  # cellgate = former name
        raise ValueError(f"{path} is not a vollmilch gates file")
    return g


def _axis(values: pd.DataFrame, key, log10):
    if key not in values.columns:
        raise KeyError(f"gate feature {key!r} not available (embedding missing or different config?)")
    v = values[key].to_numpy(np.float32).astype(np.float64)
    if log10:
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(v > 0, np.log10(np.where(v > 0, v, 1.0)), np.nan)
    return v


def in_polygon(px, py, verts) -> np.ndarray:
    """Even-odd ray casting; same expression order as the viewer."""
    inside = np.zeros(px.shape, bool)
    n = len(verts)
    j = n - 1
    for i in range(n):
        xi, yi = verts[i]
        xj, yj = verts[j]
        with np.errstate(divide="ignore", invalid="ignore"):
            cond = ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / (yj - yi) + xi)
        inside ^= cond
        j = i
    return inside & np.isfinite(px) & np.isfinite(py)


def gate_mask(values: pd.DataFrame, gate: dict) -> np.ndarray:
    x = _axis(values, gate["x"], gate.get("logx", False))
    y = _axis(values, gate["y"], gate.get("logy", False))
    if gate["type"] == "rect":
        m = np.isfinite(x) & np.isfinite(y)
        if gate.get("x0") is not None:
            m &= x >= gate["x0"]
        if gate.get("x1") is not None:
            m &= x <= gate["x1"]
        if gate.get("y0") is not None:
            m &= y >= gate["y0"]
        if gate.get("y1") is not None:
            m &= y <= gate["y1"]
        return m
    return in_polygon(x, y, gate["vertices"])


def tree_order(pops: list[dict]) -> list[dict]:
    kids: dict = {}
    for p in pops:
        kids.setdefault(p.get("parent"), []).append(p)
    out = []

    def walk(pid, depth):
        for p in kids.get(pid, []):
            out.append({**p, "_depth": depth})
            walk(p["id"], depth + 1)

    walk(None, 0)
    return out


def evaluate_gates(values: pd.DataFrame, gates: dict):
    """Returns (membership dict id->bool array, ordered populations, deepest population index per cell (-1 = none))."""
    pops = tree_order(gates.get("populations", []))
    member = {}
    n = len(values)
    for p in pops:
        parent = member[p["parent"]] if p.get("parent") else np.ones(n, bool)
        member[p["id"]] = parent & gate_mask(values, p)
    best = np.full(n, -1)
    best_depth = np.full(n, -1)
    for i, p in enumerate(pops):
        m = member[p["id"]] & (p["_depth"] > best_depth)
        best[m] = i
        best_depth[m] = p["_depth"]
    return member, pops, best


def population_path(pops, i, sep="/"):
    byid = {p["id"]: p for p in pops}
    p = pops[i]
    parts = [p["name"]]
    while p.get("parent"):
        p = byid[p["parent"]]
        parts.append(p["name"])
    return sep.join(reversed(parts))
