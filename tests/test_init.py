"""vollmilch init: the plain template (--mute, every --type) and the
interactive wizard (driven by a scripted prompter) write configs that load with the intended values."""
import re
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import make_synthetic as ms  # noqa: E402

from vollmilch.cli import main  # noqa: E402
from vollmilch.config import load_config, template_text  # noqa: E402
from vollmilch.wizard import (PlainPrompter, ScriptedPrompter, TerminalPrompter, comment_out, detect_type,  # noqa: E402
                              run_wizard, set_value)


@pytest.mark.parametrize("args, expect", [
    ([], {"type": "qptiff", "px": None, "regions": "geojson", "comps": ["nucleus", "cell"]}),
    (["--type", "ome_tiff"], {"type": "ome_tiff", "px": None, "regions": "geojson", "comps": ["nucleus", "cell"]}),
    (["--type", "ome_zarr"], {"type": "ome_zarr", "px": None, "regions": "geojson", "comps": ["nucleus", "cell"]}),
    (["--type", "png_folder"], {"type": "png_folder", "px": 0.5, "regions": "none", "comps": ["nucleus", "cell"]}),
])
def test_init_mute(tmp_path, args, expect):
    p = tmp_path / "config.yaml"
    main(["init", "--mute", "-o", str(p), *args])
    cfg = load_config(p)
    assert cfg["source"]["type"] == expect["type"]
    assert cfg["source"]["pixel_size_um"] == expect["px"]
    assert cfg["regions"]["type"] == expect["regions"]
    assert cfg["features"]["compartments"] == expect["comps"]
    assert str(tmp_path / "data") in cfg["source"]["path"]
    assert cfg["spots"]["channels"] == []


def test_init_melc_flag_is_gone(tmp_path):
    with pytest.raises(SystemExit):
        main(["init", "--mute", "--melc", "-o", str(tmp_path / "c.yaml")])


def test_init_without_terminal_writes_template(tmp_path, capsys):
    p = tmp_path / "config.yaml"
    main(["init", "-o", str(p)])  # pytest's stdin is not a terminal
    assert "not a terminal" in capsys.readouterr().out
    assert p.read_text() == template_text()


# ---------------------------------------------------------------------------- template editing
def test_set_value_keeps_comments():
    t = template_text()
    t2 = set_value(t, "segmentation.nuclear_channel", "Hoechst 33342")
    t2 = set_value(t2, "spots.channels", ["FISH", "CD3: T"])
    t2 = set_value(t2, "source.pixel_size_um", 0.325, "# from the wizard")  # commented out in the template
    t2 = set_value(t2, "samples_table", "data/s.csv")  # top-level, commented out
    t2 = comment_out(t2, "regions.path")
    d = yaml.safe_load(t2)
    assert d["segmentation"]["nuclear_channel"] == "Hoechst 33342"
    assert d["spots"]["channels"] == ["FISH", "CD3: T"]
    assert d["source"]["pixel_size_um"] == 0.325 and d["samples_table"] == "data/s.csv"
    assert "path" not in d["regions"]
    line = next(l for l in t2.splitlines() if "nuclear_channel" in l)
    old = next(l for l in t.splitlines() if "nuclear_channel" in l)
    assert line.startswith("  nuclear_channel: Hoechst 33342")
    # only the edited lines changed
    changed = [(a, b) for a, b in zip(t.splitlines(), t2.splitlines()) if a != b]
    assert len(changed) == 5 and old != line
    keep = next(l for l in t2.splitlines() if l.lstrip().startswith("channels: [") and "FISH" in l)
    assert "# e.g. [FISH]" in keep  # comment kept in its column
    with pytest.raises(RuntimeError):
        set_value(t, "segmentation.no_such_key", 1)


def test_detect_type(tmp_path):
    ms.make_png(tmp_path / "png")
    assert detect_type(tmp_path / "png") == "png_folder"
    assert detect_type(tmp_path / "png" / "fov1") == "png_folder"
    (tmp_path / "a.qptiff").write_bytes(b"")
    assert detect_type(tmp_path / "a.qptiff") == "qptiff"
    assert detect_type(tmp_path) == "qptiff"  # a folder of qptiffs: one image per file
    with pytest.raises(ValueError, match="single PNG"):
        detect_type(next((tmp_path / "png" / "fov1").glob("*.png")))


def test_key_parsing_and_plain_toggle(monkeypatch, capsys):
    assert list(TerminalPrompter._parse("\x1b[A\x1b[Bj \n")) == ["up", "down", "down", "space", "enter"]
    answers = iter(["2 4-5", "4", ""])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    assert PlainPrompter().toggle("pick", ["A", "B", "C", "D", "E"], [0]) == [0, 1, 4]
    answers = iter(["x", "3"])
    assert PlainPrompter().choice("one", ["A", "B", "C"], 0) == 2


def test_terminal_grid_navigation(monkeypatch, capsys):
    """Arrow keys move through the grid (row-major), space ticks, a = all/none, Enter confirms.
    The raw key reading itself (termios) needs a real terminal."""
    monkeypatch.setattr("shutil.get_terminal_size", lambda *_: __import__("os").terminal_size((46, 20)))

    def run(keys, multi, **kw):
        t = TerminalPrompter()
        t._keys = lambda: iter(keys)
        opts = ["DAPI", "CD3", "CD4", "CD8", "CD20", "CD68", "Ki67"]  # 46 cols: 4 per row
        return t.toggle("pick", opts, **kw) if multi else t.choice("one", opts, **kw)

    assert run(["right", "space", "down", "space", "enter"], True, selected=[0]) == [0, 1, 5]
    assert run(["down", "down", "right", "enter"], False, default=0) == 5  # 2nd row has 3 items; down stays
    assert run(["a", "enter"], True, selected=[0]) == list(range(7))
    assert run(["a", "a", "enter"], True, selected=[]) == []
    assert run(["left", "up", "enter"], False, default=0) == 0  # stays inside the grid
    out = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", capsys.readouterr().out)
    assert "? pick: DAPI, CD3, CD68" in out and "? one: CD68" in out and "(none)" in out


# ---------------------------------------------------------------------------- the wizard
@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    (root / "data").mkdir()
    ms.make_qptiff(root / "data" / "slide.qptiff")
    return root


def test_wizard_qptiff(project):
    out = project / "config.yaml"
    ui = ScriptedPrompter({"Segmentation": "cells", "Membrane": ["PanCK", "NaKATP"], "leave out": ["Ki67"],
                           "Main measure": "cell mean", "Also measure": ["nucleus mean", "cytoplasm mean"],
                           "asinh cofactor": "per marker", "Harmony batch": ["batch"]})
    ans = run_wizard(out, ui, cwd=project)
    # defaults offered: the only image in data/, DAPI, the GeoJSON found next to it
    assert ans["path"] == "data/slide.qptiff" and ans["nuclear_channel"] == "DAPI"
    assert ans["regions"] == "geojson" and ans["regions_path"] == "data/outlines.geojson"
    cfg = load_config(out)
    assert cfg["source"]["type"] == "qptiff" and cfg["source"]["pixel_size_um"] is None  # read from the file
    assert cfg["segmentation"]["mode"] == "cells" and cfg["segmentation"]["cyto_channels"] == ["PanCK", "NaKATP"]
    assert cfg["features"]["exclude"] == ["Ki67"] and cfg["spots"]["channels"] == []  # spots are not asked
    assert not any("Spot" in q for q in ui.asked)
    assert cfg["thumbnails"]["channels"] == ["DAPI", "PanCK", "NaKATP"]  # nuclear + cyto
    assert cfg["embedding"]["exclude"] == ["DAPI"]
    assert cfg["samples_table"] == str(project / "data" / "samples.csv")  # found and used silently
    assert cfg["project"] == re.sub(r"\W+", "_", project.name).strip("_")  # the project folder's name
    assert any("2 sample(s): Biopsy_A, Biopsy_B" in m for m in ui.log)
    assert "Cellpose model name or path" in out.read_text()  # template comments kept
    # no pixel-size question: the qptiff has it
    assert not any("Pixel size" in q for q in ui.asked)
    # compartments, per-marker cofactors (file comes later), batch column from samples.csv
    assert cfg["features"]["compartments"] == ["nucleus", "cell", "cytoplasm"]
    assert cfg["report"]["compartments"] == ["cell", "nucleus", "cytoplasm"]
    assert cfg["transform"]["_cofactors_missing"] and cfg["transform"]["_cofactors_file"] == str(project / "cofactors.csv")
    assert cfg["embedding"]["batch_key"] == "batch"
    assert cfg["transform"]["background_subtracted"] is False  # default answer
    assert any("then vollmilch cofactors" in m for m in ui.log)
    assert not any("Experimental design" in q for q in ui.asked)  # a table exists
    # nothing ticked switches Harmony off; several columns give a list
    run_wizard(project / "c2.yaml", ScriptedPrompter({"Regions": "whole images", "Harmony batch": []}), cwd=project)
    assert load_config(project / "c2.yaml")["embedding"]["batch_key"] is None
    run_wizard(project / "c3.yaml", ScriptedPrompter({"Regions": "whole images", "Harmony batch": ["sample", "batch"]}),
               cwd=project)
    assert load_config(project / "c3.yaml")["embedding"]["batch_key"] == ["sample", "batch"]


def test_wizard_experimental_design(tmp_path):
    """No samples.csv: 'Experimental design: yes' writes one next to the config with a row per sample and
    the named columns (empty), and the Harmony question offers them."""
    import pandas as pd

    (tmp_path / "img").mkdir()
    ms.make_qptiff(tmp_path / "img" / "slide.qptiff")
    (tmp_path / "img" / "samples.csv").unlink()
    out = tmp_path / "proj" / "config.yaml"
    out.parent.mkdir()
    ui = ScriptedPrompter({"Image file": str(tmp_path / "img" / "slide.qptiff"), "Experimental design": "yes",
                           "Columns": "condition, run", "Harmony batch": ["sample", "run"]})
    ans = run_wizard(out, ui, cwd=tmp_path)
    assert ans["design_columns"] == ["condition", "run"]
    t = pd.read_csv(out.parent / "samples.csv", dtype=str, keep_default_na=False)
    assert t.columns.tolist() == ["sample", "condition", "run"] and t["sample"].tolist() == ["Biopsy_A", "Biopsy_B"]
    assert (t[["condition", "run"]] == "").all().all()
    cfg = load_config(out)
    assert cfg["samples_table"] == str(out.parent / "samples.csv") and cfg["embedding"]["batch_key"] == ["sample", "run"]
    assert any("Fill in condition, run" in m for m in ui.log)
    # a bad column name is asked again
    answers = iter(["sample, x", "condition"])

    class UI(ScriptedPrompter):
        def text(self, question, default=None, path=False):
            return next(answers) if question.startswith("Columns") else super().text(question, default, path)

    (out.parent / "samples.csv").unlink()
    ui = UI({"Image file": str(tmp_path / "img" / "slide.qptiff"), "Experimental design": "yes"})
    assert run_wizard(out, ui, cwd=tmp_path)["design_columns"] == ["condition"]
    assert any("cannot be a column name" in m for m in ui.log)
    assert load_config(out)["embedding"]["batch_key"] == "sample"  # pre-ticked


def test_suggest_cofactor(tmp_path):
    import numpy as np
    import tifffile

    from vollmilch.wizard import suggest_cofactor

    rng = np.random.default_rng(0)
    bg = rng.normal(200, 20, (3, 300, 300))  # camera offset 200, noise SD 20 -> about 200 + 3 * 20
    bg[:, :50, :50] += 3000
    tifffile.imwrite(tmp_path / "raw.ome.tif", bg.clip(0).astype(np.uint16), ome=True,
                     metadata={"axes": "CYX", "Channel": {"Name": ["DAPI", "A", "B"]}, "PhysicalSizeX": 0.5})
    assert 230 <= suggest_cofactor("ome_tiff", tmp_path / "raw.ome.tif", None, ["A", "B"]) <= 300
    sub = np.zeros((2, 300, 300))  # background-subtracted: 1st percentile of the positive values
    sub[:, :100, :] = rng.uniform(1000, 5000, (2, 100, 300))
    tifffile.imwrite(tmp_path / "sub.ome.tif", sub.astype(np.uint16), ome=True,
                     metadata={"axes": "CYX", "Channel": {"Name": ["DAPI", "A"]}, "PhysicalSizeX": 0.5})
    assert 1000 <= suggest_cofactor("ome_tiff", tmp_path / "sub.ome.tif", None, ["A"], subtracted=True) <= 1100
    # not declared subtracted: the background rule, never the 1st percentile
    assert not 1000 <= suggest_cofactor("ome_tiff", tmp_path / "sub.ome.tif", None, ["A"]) <= 1100
    assert suggest_cofactor("ome_tiff", tmp_path / "missing.ome.tif", None, ["A"]) == 5.0


def test_wizard_png_asks_pixel_size(tmp_path):
    ms.make_png(tmp_path / "data")
    out = tmp_path / "sub" / "config.yaml"
    out.parent.mkdir()
    ui = ScriptedPrompter({"Image file": "data", "Pixel size": "0.5", "Regions": "whole images"})
    ans = run_wizard(out, ui, cwd=tmp_path)
    assert ans["type"] == "png_folder" and ans["path"] == "../data"  # relative to the config file
    cfg = load_config(out)
    assert cfg["source"]["pixel_size_um"] == 0.5 and cfg["regions"]["type"] == "none"
    assert cfg["source"]["path"] == str(tmp_path / "data")
    assert cfg["spots"]["channels"] == [] and cfg["features"]["compartments"] == ["nucleus", "cell"]
    # one cofactor, suggested from the pixels (synthetic background ~ Poisson(80..120)); no samples.csv: no batch question
    assert 80 < cfg["transform"]["cofactor"] < 400 and not cfg["transform"].get("_cofactors_file")
    assert not any("Harmony" in q for q in ui.asked) and cfg["embedding"]["batch_key"] == "sample"
    # what --melc used to preset, answered in the wizard: MELC pixel size, markers over the whole cell
    out2 = tmp_path / "melc.yaml"
    ui = ScriptedPrompter({"Image file": "data", "Pixel size": "0.325", "Regions": "whole images",
                           "Also measure": [], "Background-subtracted": "yes"})
    run_wizard(out2, ui, cwd=tmp_path)
    cfg = load_config(out2)
    assert cfg["transform"]["background_subtracted"] is True
    assert "background_subtracted: true" in out2.read_text()
    assert cfg["source"]["pixel_size_um"] == 0.325 and cfg["features"]["compartments"] == ["cell"]
    assert cfg["report"]["compartments"] == ["cell"]


def test_wizard_retries_bad_path(tmp_path, project):
    answers = iter(["nope/missing.qptiff", str(project / "data" / "slide.qptiff")])

    class UI(ScriptedPrompter):
        def text(self, question, default=None, path=False):
            return next(answers) if question.startswith("Image") else super().text(question, default, path)

    ui = UI({"Regions": "whole images"})
    run_wizard(tmp_path / "c.yaml", ui, cwd=tmp_path)
    assert any("does not exist" in m for m in ui.log)
    assert load_config(tmp_path / "c.yaml")["source"]["type"] == "qptiff"


def test_wizard_main_measure(tmp_path, project):
    """One main measure (embedding, cofactors, viewer default) and others also measured; the config
    gets `measures`, which sets features/embedding/report in one place."""
    out = tmp_path / "config.yaml"
    ui = ScriptedPrompter({"Image file": str(project / "data" / "slide.qptiff"), "Main measure": "cell median",
                           "asinh cofactor": "one value"})
    ans = run_wizard(out, ui, cwd=project)
    assert ans["measure_main"] == "cell median" and ans["measure_also"] == ["nucleus median"]  # pre-ticked
    raw = yaml.safe_load(out.read_text())
    assert raw["measures"] == {"main": "cell median", "also": ["nucleus median"]}
    assert "stats" not in raw["features"] and "stat" not in raw["embedding"]  # one place only
    cfg = load_config(out)
    assert cfg["features"]["stats"] == ["median"] and cfg["features"]["compartments"] == ["nucleus", "cell"]
    assert (cfg["embedding"]["compartment"], cfg["embedding"]["stat"]) == ("cell", "median")
    assert cfg["report"]["stats"] == ["median"] and cfg["_measures"] == [("cell", "median"), ("nucleus", "median")]
    # median in background-subtracted images: a note
    ui = ScriptedPrompter({"Image file": str(project / "data" / "slide.qptiff"), "Main measure": "nucleus median",
                           "Also measure": ["cell mean", "nucleus p90"], "Background-subtracted": "yes",
                           "asinh cofactor": "one value"})
    run_wizard(out, ui, cwd=project)
    assert any("nucleus median is 0 in background-subtracted" in m for m in ui.log)
    cfg = load_config(out)
    assert cfg["_measures"] == [("nucleus", "median"), ("cell", "mean"), ("nucleus", "p90")]
    assert cfg["features"]["stats"] == ["median", "mean", "p90"]


def test_measures_config(tmp_path, caplog):
    from vollmilch.config import parse_measure

    assert parse_measure("Cell:Median") == ("cell", "median") and parse_measure("cytoplasm p90") == ("cytoplasm", "p90")
    for bad in ("cell", "membrane mean", "cell average"):
        with pytest.raises(ValueError):
            parse_measure(bad)
    p = tmp_path / "c.yaml"
    base = "source: {type: qptiff, path: x.qptiff}\n"
    p.write_text(base + "measures: {main: nucleus mean, also: cytoplasm median}\nfeatures: {stats: [max]}\n")
    cfg = load_config(p)
    assert "ignoring features.stats" in caplog.text
    assert cfg["features"]["compartments"] == ["nucleus", "cytoplasm"] and cfg["features"]["stats"] == ["mean", "median"]
    assert cfg["_measures"] == [("nucleus", "mean"), ("cytoplasm", "median")]
    p.write_text(base + "measures: {main: cell pos}\n")
    with pytest.raises(ValueError, match="pos"):
        load_config(p)
    # without measures: the old keys, one by one
    p.write_text(base + "features: {stats: [mean, median]}\nembedding: {stat: median}\nreport: {stats: [median, mean]}\n")
    cfg = load_config(p)
    assert cfg["_measures"][0] == ("cell", "median") and ("nucleus", "mean") in cfg["_measures"]
    # nuclei mode: the nucleus is the cell
    p.write_text(base + "segmentation: {mode: nuclei}\nmeasures: {main: cell mean, also: [cell median]}\n")
    assert load_config(p)["_measures"] == [("nucleus", "mean"), ("nucleus", "median")]
