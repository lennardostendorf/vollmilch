"""Read access to a finished vollmilch project, for companion packages (burrata, quattropak) and
notebooks. Thin wrappers around the pipeline's own loaders, so a companion never depends on module
internals that may move.

    from vollmilch import open_project
    p = open_project("config.yaml")
    cells = p.cells()                 # all finished samples, samples.csv columns merged
    lab = p.labels("S1")              # cell mask of S1 (cropped to the region's bbox, see p.meta)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


class Project:
    def __init__(self, cfg):
        self.cfg = cfg
        self._source = None
        self._embeddings = None

    @property
    def out(self) -> Path:
        return self.cfg.out

    @property
    def samples(self) -> list[str]:
        """Samples of the config whose features are extracted, in folder order."""
        from .pipeline import completed_samples

        return completed_samples(self.cfg)

    def cells(self, samples=None) -> pd.DataFrame:
        """Per-cell tables of the samples (default: all finished), with the samples_table columns."""
        from .pipeline import load_cells

        return load_cells(self.cfg, samples)

    def meta(self, sample: str) -> dict:
        """meta.json of a sample: bbox [y0, y1, x0, x1] of the label images, pixel_size_um, image, ..."""
        from .pipeline import sample_meta

        return sample_meta(self.cfg, sample)

    def labels(self, sample: str, kind: str = "cell") -> np.ndarray:
        """Label image (uint32, values = object_id) of 'cell' or 'nucleus' objects, covering the
        sample's bbox in the full image (offset = bbox[2], bbox[0] in x, y)."""
        from .pipeline import read_labels

        name = {"cell": "cell_labels.tif", "nucleus": "nuclei_labels.tif"}[kind]
        return read_labels(self.cfg.sample_dir(sample) / name)

    def thumbnails(self, sample: str):
        """The sample's thumbs.npz (crops taken by `vollmilch extract`) or None."""
        p = self.cfg.sample_dir(sample) / "thumbs.npz"
        return np.load(p, allow_pickle=False) if p.exists() else None

    def embeddings(self) -> dict[str, pd.DataFrame]:
        """{name: table with cell_id, umap_*, leiden_*} for every `vollmilch embed` run."""
        if self._embeddings is None:
            from .gating import load_embeddings

            self._embeddings = load_embeddings(self.cfg)
        return self._embeddings

    def source(self):
        """The image source (`.read(image, channel, (y0, y1, x0, x1))`, `.channel_names`). Opened once."""
        if self._source is None:
            from .sources import open_source

            self._source = open_source(self.cfg)
        return self._source

    def viewer_features(self, df: pd.DataFrame):
        """The values the viewer shows and gates are evaluated on: (numeric DataFrame, column
        descriptors, {category key: per-cell strings}) for the rows of df."""
        from .gating import viewer_features

        return viewer_features(df, self.cfg, self.embeddings())

    def populations(self, df: pd.DataFrame, gates_path) -> pd.Series:
        """Deepest gated population per cell (name, or '' when a cell is in no population), from a
        gates file saved by the viewer; cluster renames there are population names."""
        from .gating import apply_gates, load_gates

        _, _, _, pops, best = apply_gates(self.cfg, df, load_gates(gates_path), self.embeddings())
        names = np.array([""] + [p["name"] for p in pops], dtype=object)
        return pd.Series(names[np.asarray(best) + 1], index=df.index, name="population")

    def close(self):
        if self._source is not None:
            self._source.close()
            self._source = None


def open_project(config) -> Project:
    """Open the project described by a vollmilch config.yaml (paths resolved as vollmilch does)."""
    from .config import load_config

    return Project(load_config(config))
