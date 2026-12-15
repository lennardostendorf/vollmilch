"""PCA / UMAP / Leiden on all cells or a gated population: on the Harmony-corrected PCA when Harmony
runs (embedding.batch_key), else on the PCA."""
from __future__ import annotations

import json
import logging
import re
import time

import numpy as np
import pandas as pd

from .config import batch_keys, leiden_resolutions, res_label

log = logging.getLogger("vollmilch")

MORPH_FEATURES = ["nucleus:area_um2", "nucleus:circularity", "nucleus:solidity", "nucleus:eccentricity",
                  "nucleus:dapi_cv", "cell:area_um2", "cell:circularity", "cell:solidity", "cell:nc_ratio"]
LOG_FEATURES = {"nucleus:area_um2", "cell:area_um2"}


def cofactor(cfg, marker: str) -> float:
    return float((cfg["transform"].get("cofactors") or {}).get(marker, cfg["transform"].get("cofactor", 5)))


def marker_names(df: pd.DataFrame) -> list[str]:
    seen = []
    for c in df.columns:
        p = c.split(":")
        if len(p) == 3 and p[1] in ("nucleus", "cell", "cytoplasm") and p[0] not in seen:
            seen.append(p[0])
    return seen


def embedding_markers(df, cfg, markers=None):
    ec = cfg["embedding"]
    comp, stat = ec.get("compartment", "cell"), ec.get("stat", "mean")
    if f"{marker_names(df)[0]}:{comp}:{stat}" not in df.columns and comp == "cell":
        comp = "nucleus"  # nuclei mode has no separate cell compartment
    ms = markers or (marker_names(df) if ec["markers"] in ("all", None) else list(ec["markers"]))
    ms = [m for m in ms if m not in set(ec.get("exclude") or [])]
    cols = [f"{m}:{comp}:{stat}" for m in ms]
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise KeyError(f"embedding features not in the cell table: {miss}. If the samples were segmented with other "
                       "features.stats, run `vollmilch extract` (keeps the masks)")
    return ms, cols


def positive_counts(df, cfg) -> dict[str, np.ndarray]:
    """Number of positive markers per object and compartment: {'cell:n_positive': ..., 'nucleus:n_positive': ...}
    (NaN where the compartment is missing, e.g. cells without nucleus). Markers: embedding.markers minus
    embedding.exclude. Positive: with transform.background_subtracted, at least features.positive_fraction
    of the compartment's pixels > 0 (stat `pos`); otherwise asinh(embedding.stat / cofactor) >=
    features.positive_asinh. Computed when used, so changing the thresholds needs no new segmentation."""
    ec, fc = cfg["embedding"], cfg["features"]
    names = marker_names(df)
    ms = names if ec["markers"] in ("all", None) else [m for m in ec["markers"] if m in names]
    ms = [m for m in ms if m not in set(ec.get("exclude") or [])]
    sub = bool(cfg["transform"].get("background_subtracted"))
    stat = "pos" if sub else ec.get("stat", "mean")
    present = {c.split(":")[1] for c in df.columns if c.count(":") == 2 and c.split(":")[0] in ms}
    out, missing = {}, []
    for comp in ("nucleus", "cell", "cytoplasm"):
        if comp not in present:
            continue
        cols = [f"{m}:{comp}:{stat}" for m in ms]
        if any(c not in df.columns for c in cols):
            missing.append(comp)
            continue
        X = df[cols].to_numpy(np.float64)
        if sub:
            pos = X >= float(fc.get("positive_fraction", 0.1))
        else:
            cf = np.array([cofactor(cfg, m) for m in ms])
            pos = np.arcsinh(X / cf) >= float(fc.get("positive_asinh", 1.0))
        n = pos.sum(1).astype(np.float64)
        n[np.isnan(X).all(1)] = np.nan
        out[f"{comp}:n_positive"] = n
    if missing:
        log.warning("no :%s columns in %s for the number of positive markers (segmented with an older vollmilch?): "
                    "run `vollmilch extract`", stat, "/".join(missing))
    return out


def feature_matrix(df, cfg, markers=None):
    ms, cols = embedding_markers(df, cfg, markers)
    X = np.column_stack([np.arcsinh(df[c].to_numpy(np.float64) / cofactor(cfg, m)) for m, c in zip(ms, cols)])
    names = list(ms)
    if cfg["embedding"].get("include_morphology"):
        for f in MORPH_FEATURES:
            if f in df.columns:
                v = df[f].to_numpy(np.float64)
                if f in LOG_FEATURES:
                    v = np.log(np.clip(v, 1e-3, None))
                X = np.column_stack([X, v])
                names.append(f)
    # NaN (e.g. cells without nucleus) -> column median
    med = np.nanmedian(X, axis=0)
    bad = ~np.isfinite(X)
    if bad.any():
        X[bad] = np.take(np.nan_to_num(med), np.nonzero(bad)[1])
    return X.astype(np.float32), names


LEIDEN_RE = re.compile(r"^leiden(_harmony)?_(.+)$")


def leiden_columns(e) -> list[tuple[str, str, bool]]:
    """Leiden columns of an embedding table: [(column, resolution label, harmony)] in table order."""
    out = []
    for c in e.columns:
        m = LEIDEN_RE.match(c)
        if m:
            out.append((c, m.group(2), bool(m.group(1))))
    return out


def _umap_leiden(ad, rep, key, cfg, resolutions):
    """Neighbours and UMAP once, then Leiden for each resolution -> (umap, {res label: labels})."""
    import scanpy as sc

    ec = cfg["embedding"]
    seed = ec.get("seed", 0)
    t = time.time()
    sc.pp.neighbors(ad, use_rep=rep, n_neighbors=ec.get("n_neighbors", 15), random_state=seed, key_added=key)
    sc.tl.umap(ad, neighbors_key=key, random_state=seed)
    umap = ad.obsm["X_umap"].copy()
    labels = {}
    for r in resolutions:
        k = f"leiden_{key}_{res_label(r)}"
        kw = dict(resolution=float(r), neighbors_key=key, key_added=k, random_state=seed)
        try:
            sc.tl.leiden(ad, flavor="igraph", n_iterations=2, directed=False, **kw)
        except TypeError:  # older scanpy
            sc.tl.leiden(ad, **kw)
        labels[res_label(r)] = ad.obs[k].astype(int).to_numpy()
    log.info("  %s: neighbours, UMAP and Leiden in %.0f s (%s)", key, time.time() - t,
             ", ".join(f"resolution {r}: {v.max() + 1} clusters" for r, v in labels.items()))
    return umap, labels


def _transfer(pcs, sub, rest, labels: dict, k=15) -> dict:
    """Labels of the embedded subset -> the other cells: majority of the k nearest embedded cells in
    PCA space (as KNeighborsClassifier; ties go to the smallest label). One neighbour search for all
    resolutions."""
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=min(k, len(sub))).fit(pcs[sub])
    out = {r: np.empty(len(rest), int) for r in labels}
    for i in range(0, len(rest), 200000):
        idx = nn.kneighbors(pcs[rest[i:i + 200000]], return_distance=False)
        for r, lab in labels.items():
            nb = lab[idx]
            votes = np.zeros((len(nb), int(lab.max()) + 1), np.int32)
            np.add.at(votes, (np.repeat(np.arange(len(nb)), nb.shape[1]), nb.ravel()), 1)
            out[r][i:i + len(nb)] = votes.argmax(1)
    return out


def run_embedding(cfg, df: pd.DataFrame, name: str = "all", markers=None, batch_key="config", resolutions=None):
    try:
        import anndata as ad_mod
        import scanpy as sc
    except ImportError as e:
        raise ImportError("embedding needs scanpy: pip install 'vollmilch[embed]'") from e

    ec = cfg["embedding"]
    seed = ec.get("seed", 0)
    resolutions = leiden_resolutions(ec.get("leiden_resolution") if resolutions is None else resolutions)
    # batch_key: "config" = embedding.batch_key; None = no Harmony; or a column / list of columns
    keys = batch_keys(cfg) if batch_key == "config" else batch_keys({"embedding": {"batch_key": batch_key}})
    for k in keys:
        if k not in df.columns:
            raise KeyError(f"batch key {k!r} not in the cell table (columns from samples_table are allowed)")
        empty = df[k].isna() | (df[k].astype(str).str.strip() == "")
        if empty.any():
            where = sorted(df.loc[empty, "sample"].astype(str).unique())
            raise ValueError(f"samples table: empty {k!r} for {', '.join(where[:8])}{' ...' if len(where) > 8 else ''}; "
                             f"fill them in or remove {k!r} from embedding.batch_key")
    X, feat_names = feature_matrix(df, cfg, markers)
    feature_cols = embedding_markers(df, cfg, markers)[1]
    n = len(df)
    log.info("embedding '%s': %d cells x %d features (%s)", name, n, X.shape[1],
             " ".join(feature_cols[0].split(":")[1:]) if feature_cols else "")
    rng = np.random.default_rng(seed)
    m = int(ec.get("max_cells", 200000))
    sub = np.sort(rng.choice(n, m, replace=False)) if n > m else np.arange(n)
    ad = ad_mod.AnnData(X[sub].copy())
    ad.var_names = [f.replace(":", "_") for f in feat_names]
    sc.pp.scale(ad, max_value=10)
    k = int(min(ec.get("n_pcs", 20), X.shape[1] - 1, len(sub) - 1))
    sc.pp.pca(ad, n_comps=k, random_state=seed)
    mean, std = ad.var["mean"].to_numpy().copy(), ad.var["std"].to_numpy().copy()
    std[std == 0] = 1

    res = pd.DataFrame({"cell_id": df["cell_id"].to_numpy()})
    in_emb = np.zeros(n, bool)
    in_emb[sub] = True
    res["in_embedding"] = in_emb

    def full_pcs():
        Z = np.clip((X - mean) / std, -10, 10)
        Z = Z - Z[sub].mean(0)
        return Z @ ad.varm["PCs"]

    pcs_all = full_pcs() if len(sub) < n else ad.obsm["X_pca"]

    variants = [("pca", "X_pca")]
    if keys:
        batches = pd.DataFrame({k: df[k].astype(str).to_numpy()[sub] for k in keys})
        for k in [k for k in keys if batches[k].nunique() < 2]:
            log.warning("  only one value in batch key %r; left out of Harmony", k)
        keys = [k for k in keys if batches[k].nunique() >= 2]
        if not keys:
            log.warning("  Harmony skipped (no batch key with two or more values)")
        else:
            import harmonypy

            t = time.time()
            # harmonypy reads the covariates by column name; prefixed so no name clashes with its internals
            meta = pd.DataFrame({f"b_{i}": batches[k].to_numpy() for i, k in enumerate(keys)})
            ho = harmonypy.run_harmony(ad.obsm["X_pca"], meta, list(meta.columns), random_state=seed, verbose=False)
            Z = np.asarray(ho.Z_corr)
            if Z.shape[0] != len(sub):
                Z = Z.T
            ad.obsm["X_harmony"] = Z
            variants = [("harmony", "X_harmony")]  # with Harmony only the corrected UMAP and Leiden
            log.info("  Harmony on %s (%s batches) in %.0f s", ", ".join(map(repr, keys)),
                     " x ".join(str(batches[k].nunique()) for k in keys), time.time() - t)

    rest = np.flatnonzero(~in_emb)
    leiden_cols = []
    for key, rep in variants:
        umap, labels = _umap_leiden(ad, rep, key, cfg, resolutions)
        u = np.full((n, 2), np.nan, np.float32)
        u[sub] = umap
        moved = _transfer(pcs_all, sub, rest, labels) if len(rest) else {}
        sfx = "" if key == "pca" else "_harmony"
        res[f"umap{sfx}_1"] = u[:, 0]
        res[f"umap{sfx}_2"] = u[:, 1]
        for r, lab_sub in labels.items():
            lab = np.zeros(n, int)
            lab[sub] = lab_sub
            if len(rest):
                lab[rest] = moved[r]
            res[f"leiden{sfx}_{r}"] = lab
            leiden_cols.append(f"leiden{sfx}_{r}")

    outd = cfg.out / "embeddings"
    outd.mkdir(parents=True, exist_ok=True)
    res.to_parquet(outd / f"{name}.parquet", index=False)
    comp, stat = feature_cols[0].split(":")[1:] if feature_cols else (ec.get("compartment"), ec.get("stat"))
    meta = {"name": name, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_cells": n, "n_embedded": int(len(sub)), "features": feat_names,
            "measure": f"{comp} {stat}",
            "batch_key": keys if variants[0][0] == "harmony" else None, "n_pcs": k,
            "variants": [v for v, _ in variants],
            "leiden_columns": leiden_cols,
            "params": {**{kk: ec.get(kk) for kk in ("n_neighbors", "seed", "compartment", "stat")},
                       "leiden_resolution": resolutions}}
    (outd / f"{name}.json").write_text(json.dumps(meta, indent=1))
    log.info("embedding '%s' written", name)
    return res
