"""QuPath export outlines: every cell ring must be a valid polygon, or QuPath refuses the whole
GeoJSON ("Reduction failed, possible invalid input")."""
import numpy as np
from shapely.geometry import Polygon

from vollmilch.export import _contours


def _rings_valid(lab, offset=(0, 0)):
    rings = _contours(lab, offset)
    return rings, {k: Polygon(r).is_valid for k, r in rings.items()}


def test_spur_and_thin_shapes_give_valid_outlines():
    lab = np.zeros((40, 40), np.int32)
    lab[5:10, 5:10] = 1
    lab[7, 10:14] = 1             # 1-px spur
    lab[1, 15:19] = 2
    lab[1:5, 15] = 2              # 1-px wide L, no area
    lab[20:25, 20:25] = 3
    lab[27:32, 20:25] = 3
    lab[25:27, 22] = 3            # two blobs joined by a 1-px bridge
    lab[15, 1] = lab[16, 2] = lab[17, 3] = 4  # diagonal line
    rings, valid = _rings_valid(lab, offset=(100, 200))
    assert set(rings) == {1, 2, 3, 4}
    assert all(valid.values()), valid
    for r in rings.values():
        assert r[0] == r[-1] and len(r) >= 4
    # the spur's line is dropped, the 5x5 body kept (pixel-centre outline: 4x4 plus the spur's root)
    p1 = Polygon(rings[1])
    assert 16 <= p1.area <= 17
    assert p1.bounds[:2] == (105.5, 205.5) and p1.bounds[2] < 113
    # the 1-px wide L keeps a small polygon inside its bounding box
    b = Polygon(rings[2]).bounds
    assert b[0] >= 115 and b[1] >= 201 and b[2] <= 119 and b[3] <= 205


def test_plain_cells_unchanged():
    lab = np.zeros((20, 20), np.int32)
    lab[2:8, 2:9] = 1
    lab[10:15, 10:12] = 2
    rings, valid = _rings_valid(lab)
    assert all(valid.values())
    assert Polygon(rings[1]).area == 5 * 6
    assert Polygon(rings[2]).area == 4 * 1
