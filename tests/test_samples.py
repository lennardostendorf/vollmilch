"""The samples table (experimental design): written and extended by `vollmilch samples`, checked by
`vollmilch inspect`."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import make_synthetic as ms  # noqa: E402

from vollmilch.config import load_config  # noqa: E402
from vollmilch.pipeline import samples_table_issues, update_samples_table  # noqa: E402


def _read(p):
    return pd.read_csv(p, sep=None, engine="python", dtype=str, keep_default_na=False)


def test_update_samples_table(tmp_path):
    p = tmp_path / "samples.csv"
    assert update_samples_table(p, ["A", "B"], ["condition"]) == (["A", "B"], ["condition"])
    t = _read(p)
    assert t.columns.tolist() == ["sample", "condition"] and t["sample"].tolist() == ["A", "B"]
    # filled in by hand, with ';' and a row for a sample that is gone
    p.write_text("sample;condition\nA;WT\nB;KO\nOld;WT\n")
    assert update_samples_table(p, ["A", "B", "C"], ["condition", "run"]) == (["C"], ["run"])
    assert p.read_text().splitlines() == ["sample;condition;run", "A;WT;", "B;KO;", "Old;WT;", "C;;"]
    mtime = p.stat().st_mtime_ns
    assert update_samples_table(p, ["A"], ["run"]) == ([], []) and p.stat().st_mtime_ns == mtime  # nothing to do
    for bad in (["sample"], ["image"], ["a:b"], ["x", "x"], [" "], ["leiden_1"]):
        with pytest.raises(ValueError):
            update_samples_table(p, ["A"], bad)


def test_samples_command_and_issues(tmp_path, capsys):
    from vollmilch.cli import main

    (tmp_path / "data").mkdir()
    ms.make_qptiff(tmp_path / "data" / "slide.qptiff")
    (tmp_path / "data" / "samples.csv").unlink()
    cfgp = tmp_path / "config.yaml"
    cfgp.write_text("project: t\noutput: out\nsource: {type: qptiff, path: data/slide.qptiff}\n"
                    "regions: {type: geojson, path: data/outlines.geojson}\nembedding: {batch_key: [sample, run]}\n")
    main(["inspect", str(cfgp)])
    assert "no samples table" in capsys.readouterr().out
    main(["samples", str(cfgp), "--columns", "condition,run"])
    out = capsys.readouterr().out
    assert "samples_table: samples.csv" in out and "added columns condition, run" in out
    assert "'run' is empty for Biopsy_A, Biopsy_B" in out
    cfg = load_config(cfgp)
    assert cfg["samples_table"] == str(tmp_path / "samples.csv")
    assert _read(tmp_path / "samples.csv")["sample"].tolist() == ["Biopsy_A", "Biopsy_B"]
    (tmp_path / "samples.csv").write_text("sample,condition,run\nBiopsy_A,WT,r1\nGone,KO,r2\n")
    issues = samples_table_issues(cfg, ["Biopsy_A", "Biopsy_B"])
    assert any("no row for 1 sample(s): Biopsy_B" in m for m in issues) and any("not found: Gone" in m for m in issues)
    assert not any("empty" in m for m in issues)  # Biopsy_B has no row at all: reported once, above
    main(["inspect", str(cfgp)])
    assert "WARNING: samples table: no row for 1 sample(s): Biopsy_B" in capsys.readouterr().out
    # run again: Biopsy_B added, values kept; the config already points at the table
    main(["samples", str(cfgp)])
    assert "added rows Biopsy_B" in capsys.readouterr().out
    t = _read(tmp_path / "samples.csv")
    assert t["sample"].tolist() == ["Biopsy_A", "Gone", "Biopsy_B"] and t["condition"].tolist() == ["WT", "KO", ""]
    assert cfgp.read_text().count("samples_table") == 1
    with pytest.raises(SystemExit, match="cannot be a column name"):
        main(["samples", str(cfgp), "--columns", "image"])
