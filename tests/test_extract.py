"""`vollmilch segment` (masks) and `vollmilch extract` (features from the masks) as separate steps."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import make_synthetic as ms  # noqa: E402

from vollmilch.cli import main  # noqa: E402
from vollmilch.config import load_config  # noqa: E402
from vollmilch.pipeline import completed_samples, is_segmented, load_cells, run_extraction, run_segmentation  # noqa: E402


@pytest.fixture()
def project(tmp_path):
    ms.make_qptiff(tmp_path / "slide.qptiff")
    p = tmp_path / "config.yaml"
    p.write_text("project: ex\noutput: out\nsource: {type: qptiff, path: slide.qptiff}\n"
                 "regions: {type: geojson, path: outlines.geojson}\nsegmentation: {backend: watershed, mode: expand}\n"
                 "thumbnails: {channels: [DAPI], max_per_sample: 50}\n")
    return p


def test_segment_then_extract(project):
    cfg = load_config(project)
    run_segmentation(cfg, extract=False)
    d = cfg.sample_dir("Biopsy_A")
    assert is_segmented(cfg, "Biopsy_A") and (d / "cell_labels.tif").exists() and (d / "nuclei_labels.tif").exists()
    assert (cfg.out / "qc" / "Biopsy_A_segmentation.png").exists()
    assert not (d / "cells.parquet").exists() and completed_samples(cfg) == []
    with pytest.raises(FileNotFoundError, match="vollmilch extract"):
        load_cells(cfg)
    labels_mtime = (d / "cell_labels.tif").stat().st_mtime_ns

    run_extraction(cfg)
    assert completed_samples(cfg) == ["Biopsy_A", "Biopsy_B"]
    m = json.loads((d / "meta.json").read_text())
    assert m["complete"] and m["segmented"] and m["feature_settings"]["features"]["stats"] == ["mean"]
    assert "CD3:cell:mean" in load_cells(cfg).columns and (d / "thumbs.npz").exists()
    assert (d / "cell_labels.tif").stat().st_mtime_ns == labels_mtime  # masks untouched

    # nothing changed: skipped; changed feature settings: extracted again, masks kept
    cells_mtime = (d / "cells.parquet").stat().st_mtime_ns
    run_extraction(cfg)
    assert (d / "cells.parquet").stat().st_mtime_ns == cells_mtime
    project.write_text(project.read_text() + "features: {stats: [mean, median]}\n")
    cfg = load_config(project)
    run_extraction(cfg)
    assert "CD3:cell:median" in load_cells(cfg).columns
    assert (d / "cell_labels.tif").stat().st_mtime_ns == labels_mtime

    # segmenting again (force) drops the features of the old masks until extract runs
    run_segmentation(cfg, samples=["Biopsy_A"], force=True, extract=False)
    assert not (d / "cells.parquet").exists() and completed_samples(cfg) == ["Biopsy_B"]


def test_cli_segment_extract(project, capsys):
    main(["segment", str(project)])
    assert "vollmilch extract" in capsys.readouterr().out
    cfg = load_config(project)
    assert completed_samples(cfg) == [] and is_segmented(cfg, "Biopsy_B")
    main(["extract", str(project)])
    assert completed_samples(cfg) == ["Biopsy_A", "Biopsy_B"]
    main(["segment", str(project), "--reuse-segmentation"])  # former spelling of extract --force
    assert completed_samples(cfg) == ["Biopsy_A", "Biopsy_B"]


def test_extract_redoes_stale_thumbnails(project):
    """Thumbnails whose channels differ from thumbnails.channels are extracted again, also for older
    output that has no record of its feature settings; masks are kept."""
    import numpy as np

    cfg = load_config(project)
    run_segmentation(cfg)
    d = cfg.sample_dir("Biopsy_A")
    labels_mtime = (d / "cell_labels.tif").stat().st_mtime_ns
    # older output: no feature_settings in meta.json, thumbnails of other channels
    m = json.loads((d / "meta.json").read_text())
    m.pop("feature_settings")
    (d / "meta.json").write_text(json.dumps(m))
    with np.load(d / "thumbs.npz") as z:
        assert list(z["channels"]) == ["DAPI"]
        old = {k: z[k] for k in z.files}
    old["channels"] = np.array(["DAPI", "CD3"])
    np.savez_compressed(d / "thumbs.npz", **old)
    b_mtime = (cfg.sample_dir("Biopsy_B") / "cells.parquet").stat().st_mtime_ns

    run_extraction(cfg)
    with np.load(d / "thumbs.npz") as z:
        assert list(z["channels"]) == ["DAPI"]
    assert "feature_settings" in json.loads((d / "meta.json").read_text())
    assert (d / "cell_labels.tif").stat().st_mtime_ns == labels_mtime  # not segmented again
    assert (cfg.sample_dir("Biopsy_B") / "cells.parquet").stat().st_mtime_ns == b_mtime  # unaffected: skipped

    # a missing thumbs.npz is made again too
    (d / "thumbs.npz").unlink()
    run_extraction(cfg)
    assert (d / "thumbs.npz").exists()
