"""segmentation.model with a stand-in for the cellpose package (no weights, no torch)."""
import importlib.util
import json
import logging
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import make_synthetic as ms  # noqa: E402

from vollmilch.config import load_config  # noqa: E402
from vollmilch.pipeline import run_segmentation  # noqa: E402
from vollmilch.segmentation import make_backend  # noqa: E402

NEW = ["cpsam_v2", "cpdino", "cpdino-vitb", "cpsam"]


@pytest.fixture()
def cellpose(monkeypatch):
    """Cellpose 4.2+ as far as vollmilch uses it, with dinov3 installed."""
    from scipy import ndimage as ndi

    class CellposeModel:
        def __init__(self, gpu=False, pretrained_model="cpsam_v2"):
            self.pretrained_model = f"/cache/{Path(pretrained_model).name}"

        def eval(self, x, **kw):
            return ndi.label(x[..., 0] > 0.5)[0], None, None

    m = types.ModuleType("cellpose.models")
    m.MODEL_NAMES, m.get_user_models, m.CellposeModel = list(NEW), lambda: ["my_nuclei"], CellposeModel
    pkg = types.ModuleType("cellpose")
    pkg.models = m
    monkeypatch.setitem(sys.modules, "cellpose", pkg)
    monkeypatch.setitem(sys.modules, "cellpose.models", m)
    dino = {"installed": True}
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda n, *a: (object() if dino["installed"] else None) if n == "dinov3" else real(n, *a))
    m.dino = dino
    return m


def backend(model):
    return make_backend({"backend": "cellpose", "gpu": False, "model": model}, 0.5)


def test_every_model_is_passed_on(cellpose, tmp_path):
    for name in [*NEW, "my_nuclei"]:
        assert backend(name).model_name == name
    assert backend(None).model_name == "cpsam_v2"  # Cellpose's own default
    (tmp_path / "tuned").touch()
    assert backend(str(tmp_path / "tuned")).model_name == "tuned"


def test_unknown_model_is_refused(cellpose):
    with pytest.raises(ValueError, match="cyto3.*cpdino-vitb"):
        backend("cyto3")
    cellpose.MODEL_NAMES = ["cpsam"]  # Cellpose 4.0 and 4.1
    with pytest.raises(ValueError, match="4.2 or newer"):
        backend("cpdino")


def test_dino_needs_dinov3(cellpose, monkeypatch):
    cellpose.dino["installed"] = False
    assert backend("cpsam_v2").model_name == "cpsam_v2"
    with pytest.raises(RuntimeError, match="facebookresearch/dinov3"):
        backend("cpdino")

    def fail(**kw):
        raise NameError("name 'dinov3_vitl16' is not defined")

    monkeypatch.setattr(cellpose, "CellposeModel", fail)  # an own model trained from cpdino
    with pytest.raises(RuntimeError, match="facebookresearch/dinov3"):
        backend("my_nuclei")


def test_model_in_meta_and_warning_on_change(cellpose, tmp_path, caplog):
    ms.make_qptiff(tmp_path / "slide.qptiff")
    p = tmp_path / "config.yaml"
    txt = ("project: ex\noutput: out\nsource: {type: qptiff, path: slide.qptiff}\n"
           "regions: {type: geojson, path: outlines.geojson}\nsegmentation: {mode: nuclei%s}\n")
    p.write_text(txt % "")
    cfg = load_config(p)
    assert cfg["segmentation"]["model"] == "cpsam_v2"
    run_segmentation(cfg, extract=False)
    meta = cfg.sample_dir("Biopsy_A") / "meta.json"
    assert json.loads(meta.read_text())["cellpose_model"] == "cpsam_v2"

    p.write_text(txt % ", model: cpdino")
    with caplog.at_level(logging.WARNING, "vollmilch"):
        run_segmentation(load_config(p), extract=False)
    assert "segmented with Cellpose model cpsam_v2, the config says cpdino" in caplog.text
    assert json.loads(meta.read_text())["cellpose_model"] == "cpsam_v2"
    run_segmentation(load_config(p), extract=False, force=True)
    assert json.loads(meta.read_text())["cellpose_model"] == "cpdino"
