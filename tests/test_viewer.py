"""The report viewer template: the "Save plot" export is present and wired up."""
from importlib import resources


def test_viewer_has_save_plot():
    html = resources.files("vollmilch").joinpath("viewer/viewer.html").read_text(encoding="utf-8")
    assert 'id="bPlot"' in html and 'id="plotFmt"' in html
    for kind in ("png2", "png4", "png8", "svg"):
        assert f'value="{kind}"' in html
    # one drawing path for screen and export
    for fn in ("function stampDots(", "function drawAxes(", "function drawGates(", "function drawLegend(", "class SvgCtx", "async function savePlot("):
        assert fn in html
