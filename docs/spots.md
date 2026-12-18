# Spots

For RNA FISH or other punctate stains, list the channels in `spots.channels` (`vollmilch init` does not ask for them); `vollmilch extract` then detects spots in them:

1. The channel is smoothed (`sigma_px`) and broad background is removed with a white top-hat of radius `background_um` (choose it larger than a spot, or than a nuclear RNA cloud).
2. Spots are local maxima above a threshold: `threshold: auto` = median + `k` × MAD of the top-hat inside the region (in background-subtracted images, where most pixels are exactly 0, of the positive values), or a fixed number.
3. Each spot is measured: `peak` (top-hat), `raw_peak`, `integ` (positive top-hat summed within `integ_radius_um`), `area` (pixels ≥ half the peak within `area_radius_um`) and `depth_um` (distance from the edge of its object; negative = outside).
4. A spot belongs to the nucleus (`assign: nucleus`, default) or cell (`assign: cell`) under its peak pixel. Masks are not dilated, so spots next to a nucleus stay outside it.

Per cell: `spots:<channel>:count`, `sum_integ`, the brightest spot's `top_integ`, `top_peak`, `top_area`, `top_depth` (0 without a spot), and `tophat_max` (brightest top-hat pixel in the object, independent of the threshold). They appear in the viewer as the group *Spots: <channel>*, so a spot-positive gate is a gate on e.g. `count` × `top_integ`. Thumbnails mark the detected spots with cyan rings (*spots* next to *outline*).

Check `vollmilch_out/qc/<sample>_spots_<channel>.png` (orange rings: spots in an object, cyan: outside) and `vollmilch_out/spots/summary.csv`: threshold, spot counts, % of objects with a spot, spot density outside objects, and `pct_chance`, the % of objects that would catch at least one spot by chance at that density (a baseline for "has a spot" gates). To try another `k` or threshold without segmenting again: `vollmilch extract`.

---

Previous: [Features and measures](features.md) · Next: [Cofactors](cofactors.md) · [All pages](index.md)
