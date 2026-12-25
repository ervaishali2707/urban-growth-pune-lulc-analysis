"""Shared helpers: logging, progress tracking, analysis grid, raster I/O, area maths."""
from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.transform import Affine

from .config import NODATA_CLASS, Paths


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
def get_logger(paths: Paths, name: str = "lulc") -> logging.Logger:
    paths.logs.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(paths.logs / "pipeline.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


# --------------------------------------------------------------------------
# Progress tracking (read by the Streamlit dashboard)
# --------------------------------------------------------------------------
class Progress:
    """Writes outputs/pipeline_status.json so the dashboard can show live progress."""

    def __init__(self, status_file: Path, stages: list[tuple[str, str]]):
        self.file = Path(status_file)
        self.stages = [{"key": k, "title": t, "status": "pending", "seconds": None} for k, t in stages]
        self.state = "running"
        self.message = ""
        self.sub = 0.0
        self.started = datetime.now().isoformat(timespec="seconds")
        self._t0 = {}
        self._flush()

    def _overall(self) -> float:
        done = sum(1 for s in self.stages if s["status"] in ("done", "skipped"))
        cur = 1.0 if any(s["status"] == "running" for s in self.stages) else 0.0
        return min(1.0, (done + cur * self.sub) / len(self.stages))

    def _flush(self) -> None:
        data = {
            "state": self.state, "message": self.message, "pct": round(self._overall() * 100, 1),
            "started": self.started, "updated": datetime.now().isoformat(timespec="seconds"),
            "stages": self.stages,
        }
        self.file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        for attempt in range(8):                 # Windows: replace fails while a reader (dashboard, AV) holds the file
            try:
                tmp.replace(self.file)
                return
            except PermissionError:
                time.sleep(0.15 * (attempt + 1))
        try:                                     # last resort: non-atomic overwrite; progress display is best-effort
            self.file.write_text(tmp.read_text(encoding="utf-8"), encoding="utf-8")
        except OSError:
            pass

    def _stage(self, key):
        return next(s for s in self.stages if s["key"] == key)

    def start(self, key: str, message: str = "") -> None:
        self._stage(key)["status"] = "running"
        self._t0[key] = time.time()
        self.sub = 0.0
        self.message = message or self._stage(key)["title"]
        self._flush()

    def update(self, frac: float, message: str = "") -> None:
        self.sub = float(max(0.0, min(1.0, frac)))
        if message:
            self.message = message
        self._flush()

    def finish(self, key: str, skipped: bool = False) -> None:
        s = self._stage(key)
        s["status"] = "skipped" if skipped else "done"
        s["seconds"] = round(time.time() - self._t0.get(key, time.time()), 1)
        self.sub = 0.0
        self._flush()

    def fail(self, key: str, err: str) -> None:
        s = self._stage(key)
        s["status"] = "failed"
        s["seconds"] = round(time.time() - self._t0.get(key, time.time()), 1)
        self.state = "failed"
        self.message = err
        self._flush()

    def complete(self) -> None:
        self.state = "completed"
        self.message = "Pipeline completed"
        self.sub = 0.0
        self._flush()


# --------------------------------------------------------------------------
# Analysis grid shared by every raster in the project
# --------------------------------------------------------------------------
@dataclass
class Grid:
    epsg: int
    x0: float          # upper-left x
    y0: float          # upper-left y
    res: float
    width: int
    height: int

    @property
    def crs(self) -> CRS:
        return CRS.from_epsg(self.epsg)

    @property
    def transform(self) -> Affine:
        return Affine(self.res, 0.0, self.x0, 0.0, -self.res, self.y0)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0 - self.height * self.res, self.x0 + self.width * self.res, self.y0)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> "Grid":
        return Grid(**json.loads(Path(path).read_text(encoding="utf-8")))


def district_mask(grid: Grid, geom_utm) -> np.ndarray:
    """Boolean mask (True = inside the study area) on the analysis grid."""
    m = rasterize([(geom_utm, 1)], out_shape=grid.shape, transform=grid.transform,
                  fill=0, dtype="uint8", all_touched=False)
    return m.astype(bool)


# --------------------------------------------------------------------------
# Raster I/O
# --------------------------------------------------------------------------
def _profile(grid: Grid, count: int, dtype: str, nodata, compress="deflate"):
    prof = dict(
        driver="GTiff", height=grid.height, width=grid.width, count=count, dtype=dtype,
        crs=grid.crs, transform=grid.transform, nodata=nodata, compress=compress,
        tiled=True, blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER",
    )
    if compress == "deflate":
        prof["predictor"] = 3 if np.dtype(dtype).kind == "f" else 2
        prof["zlevel"] = 6
    return prof


def write_raster(path: Path, arr: np.ndarray, grid: Grid, dtype: str, nodata,
                 descriptions: list[str] | None = None, tags: dict | None = None) -> Path:
    """Write a 2-D or 3-D array (bands, rows, cols) as a compressed, tiled GeoTIFF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 2:
        arr = arr[None]
    prof = _profile(grid, arr.shape[0], dtype, nodata)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype(dtype, copy=False))
        if descriptions:
            for i, d in enumerate(descriptions, start=1):
                dst.set_band_description(i, d)
        if tags:
            dst.update_tags(**{k: str(v) for k, v in tags.items()})
    return path


def create_raster(path: Path, grid: Grid, count: int, dtype: str, nodata,
                  descriptions: list[str] | None = None, tags: dict | None = None):
    """Open a GeoTIFF for incremental (windowed) writing. Caller must close it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dst = rasterio.open(path, "w", **_profile(grid, count, dtype, nodata))
    if descriptions:
        for i, d in enumerate(descriptions, start=1):
            dst.set_band_description(i, d)
    if tags:
        dst.update_tags(**{k: str(v) for k, v in tags.items()})
    return dst


def read_raster(path: Path, bands: int | list[int] | None = None) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(bands) if bands is not None else src.read()


def assert_same_grid(*paths: Path) -> None:
    """Raise if rasters do not share an identical CRS, transform and shape."""
    ref = None
    for p in paths:
        with rasterio.open(p) as src:
            sig = (src.crs.to_string(), tuple(round(v, 6) for v in src.transform[:6]), src.width, src.height)
        if ref is None:
            ref = sig
        elif sig != ref:
            raise ValueError(f"Grid mismatch: {p} -> {sig} != {ref}")


# --------------------------------------------------------------------------
# Area maths
# --------------------------------------------------------------------------
def pixel_area_ha_per_column(grid: Grid) -> np.ndarray:
    """True ground area (ha) of one pixel for every column of a UTM grid.

    A UTM grid cell of `res` x `res` metres does not cover exactly res^2 m2 on the
    ellipsoid: the local scale factor k grows with distance from the central meridian
    (k = k0 * (1 + E'^2 / (2 (k0 R)^2)), E' = easting - 500 000 m). True area = grid area / k^2.
    """
    if not (32601 <= grid.epsg <= 32660 or 32701 <= grid.epsg <= 32760):
        return np.full(grid.width, grid.res ** 2 / 1e4)
    xs = grid.x0 + (np.arange(grid.width) + 0.5) * grid.res
    k0, R = 0.9996, 6_360_000.0
    k = k0 * (1.0 + (xs - 500_000.0) ** 2 / (2.0 * (k0 * R) ** 2))
    return (grid.res ** 2) / (k ** 2) / 1e4


def class_areas(arr: np.ndarray, grid: Grid, classes=(0, 1, 2, 3, 4)) -> dict[int, tuple[int, float]]:
    """{class: (pixel_count, area_ha)} using the geodetically corrected pixel area."""
    col_ha = pixel_area_ha_per_column(grid)
    out = {}
    for c in classes:
        col_counts = (arr == c).sum(axis=0)
        out[int(c)] = (int(col_counts.sum()), float(col_counts @ col_ha))
    return out


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def class_valid(arr: np.ndarray) -> np.ndarray:
    return arr != NODATA_CLASS
