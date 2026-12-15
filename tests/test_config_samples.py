"""Only the samples the current config defines are loaded: sample folders left in the output by an
earlier run with other regions are ignored (embed, report, exports, open_project)."""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import make_synthetic as ms  # noqa: E402

from vollmilch.config import load_config  # noqa: E402
from vollmilch.pipeline import completed_samples, load_cells, run_segmentation  # noqa: E402

BASE = ("project: t\noutput: out\nsource: {type: qptiff, path: slide.qptiff}\n"
        "segmentation: {backend: watershed, mode: expand}\nthumbnails: {max_per_sample: 20}\n")


def test_old_samples_ignored(tmp_path, caplog):
    ms.make_qptiff(tmp_path / "slide.qptiff", seed=0)
    cfgp = tmp_path / "config.yaml"
    cfgp.write_text(BASE + "regions: {type: geojson, path: outlines.geojson}\n")
    cfg = load_config(cfgp)
    run_segmentation(cfg)
    assert completed_samples(cfg) == ["Biopsy_A", "Biopsy_B"]

    # the config now names one region only; Biopsy_B's folder is still in the output
    cfgp.write_text(BASE + "regions: {type: geojson, path: outlines.geojson, include: [Biopsy_A]}\n")
    cfg = load_config(cfgp)
    with caplog.at_level(logging.WARNING, logger="vollmilch"):
        assert completed_samples(cfg) == ["Biopsy_A"]
        assert set(load_cells(cfg)["sample"]) == {"Biopsy_A"}
    assert "Biopsy_B" in caplog.text and "does not define" in caplog.text
    assert (cfg.sample_dir("Biopsy_B") / "cells.parquet").exists()  # nothing deleted
    assert set(load_cells(cfg, ["Biopsy_B"])["sample"]) == {"Biopsy_B"}  # still loadable by name

    # images not reachable (e.g. a notebook elsewhere): the samples of the last `vollmilch segment`
    run_segmentation(cfg)  # Biopsy_A segmented already; writes regions.json for the current config
    (tmp_path / "slide.qptiff").rename(tmp_path / "moved.qptiff")
    assert completed_samples(load_config(cfgp)) == ["Biopsy_A"]
