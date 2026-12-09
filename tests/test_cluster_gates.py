"""Cluster gates from the viewer ("Clusters -> gates": type category) and populations merged by
renaming (type union), evaluated in Python as in the viewer; a warning when the clusters were
computed again after the gates were made."""
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))

pytest.importorskip("scanpy")

from test_embed import make_cfg  # noqa: E402

from vollmilch.embed import run_embedding  # noqa: E402
from vollmilch.gating import apply_gates, evaluate_gates, load_embeddings, viewer_features  # noqa: E402
from vollmilch.pipeline import load_cells  # noqa: E402

KEY = "leiden 1.0 all"


@pytest.fixture(scope="module")
def embedded(tmp_path_factory):
    cfg = make_cfg(tmp_path_factory.mktemp("clu"), ", leiden_resolution: [1.0]")
    df = load_cells(cfg)
    run_embedding(cfg, df)
    embs = load_embeddings(cfg)
    vals, _, cats = viewer_features(df, cfg, embs)
    return cfg, df, embs, vals, cats


def _gates(*pops):
    return {"format": "vollmilch-gates", "version": 1, "populations": list(pops)}


def _cat(id, levels, parent=None, **kw):
    return {"id": id, "name": id, "parent": parent, "type": "category", "key": KEY, "levels": levels, **kw}


RECT = {"type": "rect", "x": "CD3:cell:mean", "y": "CD20:cell:mean", "logx": False, "logy": False,
        "x0": 3, "x1": None, "y0": None, "y1": 2}
POLY = {"type": "polygon", "x": "CD68:cell:mean", "y": "CD20:cell:mean", "logx": False, "logy": False,
        "vertices": [[3, -1], [9, -1], [9, 2], [3, 2]]}


def test_category_gate_is_the_cluster(embedded):
    _, _, _, vals, cats = embedded
    cl = cats[KEY]
    levels = sorted(set(cl))
    assert len(levels) >= 3
    member, pops, best = evaluate_gates(vals, _gates(*[_cat(f"c{l}", [l]) for l in levels]), cats)
    for l in levels:
        assert (member[f"c{l}"] == (cl == l)).all()
    assert (best >= 0).all()
    # merged clusters: both levels
    m, _, _ = evaluate_gates(vals, _gates(_cat("m", levels[:2])), cats)
    assert (m["m"] == np.isin(cl, levels[:2])).all()
    # a gate inside a cluster
    child = {"id": "t", "name": "t", "parent": "c0", **RECT}
    m, _, best = evaluate_gates(vals, _gates(_cat("c0", ["0"]), child), cats)
    rect, _, _ = evaluate_gates(vals, _gates({"id": "r", "name": "r", "parent": None, **RECT}), cats)
    assert (m["t"] == ((cl == "0") & rect["r"])).all()
    with pytest.raises(KeyError, match="leiden 9.0 all"):
        evaluate_gates(vals, _gates({**_cat("x", ["0"]), "key": "leiden 9.0 all"}), cats)


def test_union_of_drawn_gates_and_clusters(embedded):
    _, _, _, vals, cats = embedded
    one = lambda g: evaluate_gates(vals, _gates({"id": "a", "name": "a", "parent": None, **g}), cats)[0]["a"]  # noqa: E731
    r, p, c = one(RECT), one(POLY), one({"type": "category", "key": KEY, "levels": ["1"]})
    assert r.any() and p.any() and not (r == p).all()
    u = one({"type": "union", "parts": [RECT, POLY, {"type": "category", "key": KEY, "levels": ["1"]}]})
    assert (u == (r | p | c)).all()


def test_exports_and_stale_cluster_warning(embedded, tmp_path, caplog):
    from vollmilch.export import export_gates
    from vollmilch.gating import clusters_created
    from vollmilch.tables import cell_metadata

    cfg, df, embs, _, cats = embedded
    created = clusters_created(cfg, embs)
    assert set(created) == {KEY, "leiden harmony 1.0 all"}
    gates = _gates(_cat("T", ["0", "1"], created=created[KEY]))
    path = tmp_path / "g.json"
    path.write_text(json.dumps(gates))
    want = np.isin(cats[KEY], ["0", "1"])
    with caplog.at_level(logging.WARNING, "vollmilch"):
        out = export_gates(cfg, path, geometry=False)
    assert "computed at another time" not in caplog.text
    cls = pd.read_csv(out / "classes.csv")
    assert ((cls["population"] == "T").to_numpy() == want).all()
    meta = cell_metadata(cfg, df, ["CD3", "CD20", "CD68", "PanCK"], embs, path)
    assert (meta["gate_T"].to_numpy() == want).all()

    path.write_text(json.dumps(_gates(_cat("T", ["0", "1"], created="2000-01-01T00:00:00"))))
    with caplog.at_level(logging.WARNING, "vollmilch"):
        apply_gates(cfg, df, json.loads(path.read_text()), embs)
    assert "computed at another time" in caplog.text
