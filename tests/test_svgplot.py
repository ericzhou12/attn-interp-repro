"""Smoke checks of analysis/svgplot.py on made-up points (toy data, no model needed). Every panel kind is
drawn once with every option, so an edit that breaks one of them fails here and not in a figure build."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
from svgplot import SERIES, Svg, legend, line_panel, scatter_panel  # noqa: E402


def drawn(svg: Svg, tmp_path) -> str:
    path = tmp_path / "fig.svg"
    svg.save(path)
    text = path.read_text()
    ET.fromstring(text)            # well-formed XML, or this raises
    return text


def test_line_panel_with_every_option(tmp_path):
    svg = Svg(600, 300, "toy")
    series = [{"label": "a", "color": SERIES[0], "points": [(0, 0.2), (1, 0.3)]},
              {"label": "b", "color": SERIES[1], "dash": "6 4", "points": [(0, 0.1), (1, 0.15)]}]
    line_panel(svg, 60, 60, 400, 180, series, "x", "y", ylog=True, refs=[{"value": 0.12, "label": "ref", "below": True}],
               vrefs=[{"value": 0.5, "label": "half"}], yrange=(0.05, 0.5), xpad=0.3,
               point_labels=lambda v: f"{v:.3f}", xticks=[0, 1], xfmt=lambda v: ["first", "second"][int(v)])
    legend(svg, 60, 30, [(SERIES[0], "a", "0.3"), (SERIES[1], "b", "")], 400)
    text = drawn(svg, tmp_path)
    assert "0.300" in text and "0.150" in text          # point labels use the given format
    assert "first" in text and "second" in text         # only the two named ticks are drawn
    assert 'stroke-dasharray="6 4"' in text


def test_line_panel_defaults_still_work(tmp_path):
    svg = Svg(600, 300, "toy")
    line_panel(svg, 60, 60, 400, 180, [{"label": "a", "color": SERIES[0], "points": [(0, 1.0), (10, 2.0), (20, 1.5)]}], "x", "y")
    assert "<path" in drawn(svg, tmp_path)


def test_scatter_panel_draws_points_labels_and_rings(tmp_path):
    svg = Svg(600, 320, "toy")
    pts = [{"x": 40, "y": 0.5, "label": "small", "color": SERIES[0]}, {"x": 210, "y": 0.25, "label": "large", "color": SERIES[0]},
           {"x": 41, "y": 0.5, "label": "", "color": "#666666", "hollow": True}]
    scatter_panel(svg, 60, 60, 400, 200, pts, "size", "KL", ylog=True, xlog=True,
                  vrefs=[{"value": 100, "label": "native size"}], xfmt=lambda v: f"{v:.0f}%",
                  paths=[{"color": SERIES[0], "points": [(40, 0.5), (210, 0.25)]}])
    text = drawn(svg, tmp_path)
    assert "small" in text and "large" in text and "native size" in text
    assert text.count("<path") == 1                     # the line that joins the two points
