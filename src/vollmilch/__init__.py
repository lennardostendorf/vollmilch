"""vollmilch: segmentation, per-cell features and interactive gating for multiplex histology."""
__version__ = "0.1.0b6"  # the only place the version is set; pyproject.toml reads it from here


def read_spatialdata(path, images: bool = True):
    """Open a `vollmilch to_spatialdata` store; with images=True the source images are attached
    lazily from the original files (see vollmilch.spatial). Needs `pip install 'vollmilch[spatial]'`."""
    from .spatial import read_spatialdata as _read

    return _read(path, images=images)
