"""Step 2 (backend "gee") - Sentinel-2 SR Harmonized composites from Google Earth Engine.

Collection : COPERNICUS/S2_SR_HARMONIZED
Masking    : Scene Classification Layer (SCL) cloud / shadow / cirrus / snow mask (+ dilation)
Composite  : per-pixel median of the season, clipped to the study-area boundary
Export     : downloaded tile-by-tile with ``getDownloadURL`` onto *exactly* the same UTM grid used by
             the rest of the pipeline, then mosaicked into ``outputs/satellite_images/<slug>_<year>.tif``.

Requirements: ``earthengine-api`` and a one-time ``earthengine authenticate`` plus a Google Cloud project
registered for Earth Engine (set ``satellite.gee_project`` in config.yaml or env var EE_PROJECT).
"""
from __future__ import annotations

import io
import os
import time
import zipfile

import numpy as np
import rasterio
import requests
from rasterio.windows import Window

from .config import BAND_ORDER, Paths
from .utils import Grid, create_raster


class EarthEngineUnavailable(RuntimeError):
    """Raised when Earth Engine cannot be initialised (not installed / not authenticated)."""


AUTH_HELP = (
    "Google Earth Engine is not authenticated on this machine. One-time setup:\n"
    "  1) .venv\\Scripts\\earthengine authenticate      (opens a browser - sign in with your Google account)\n"
    "  2) set your Cloud project in config.yaml (satellite.gee_project) or `set EE_PROJECT=<project-id>`\n"
    "     (a project registered for Earth Engine: https://code.earthengine.google.com/register)\n"
    "  3) re-run:  python run_pipeline.py --backend gee --force-stage acquire"
)


def init_ee(cfg: dict):
    try:
        import ee
    except ImportError as exc:  # pragma: no cover
        raise EarthEngineUnavailable("earthengine-api is not installed") from exc
    project = cfg["satellite"].get("gee_project") or os.environ.get("EE_PROJECT")
    try:
        ee.Initialize(project=project) if project else ee.Initialize()
    except Exception as exc:
        raise EarthEngineUnavailable(f"{exc}\n{AUTH_HELP}") from exc
    return ee


def _boundary_to_ee(ee, boundary_wgs84):
    geom = boundary_wgs84.union_all().simplify(0.0005)   # keep the request payload small
    return ee.Geometry(geom.__geo_interface__)


def build_ee_composite(ee, cfg: dict, boundary_wgs84, year: int):
    sat, per = cfg["satellite"], cfg["periods"][year]
    aoi = _boundary_to_ee(ee, boundary_wgs84)
    bad_classes = sat["scl_invalid_classes"]
    dil_m = float(sat.get("cloud_mask_dilation_px", 0)) * float(sat["resolution"])

    def mask(img):
        scl = img.select("SCL")
        bad = ee.Image(0)
        for c in bad_classes:
            bad = bad.Or(scl.eq(c))
        if dil_m > 0:
            bad = bad.focalMax(radius=dil_m, kernelType="circle", units="meters")
        return img.select(BAND_ORDER).updateMask(bad.Not())

    col = (ee.ImageCollection(sat["gee_collection"])
           .filterBounds(aoi)
           .filterDate(per["start"], per["end"])
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", float(sat["max_scene_cloud_cover"])))
           .map(mask))
    n = col.size().getInfo()
    comp = col.median().clip(aoi).unmask(0).toUint16()
    return comp, n


def download_composite(ee, image, grid: Grid, out_tif, log, tile_px: int = 900) -> None:
    """Download `image` on the analysis grid in tiles (getDownloadURL is limited to ~32 MB / request)."""
    H, W = grid.shape
    crs = f"EPSG:{grid.epsg}"
    dst = create_raster(out_tif, grid, len(BAND_ORDER), "uint16", 0, descriptions=BAND_ORDER)
    try:
        n_tiles = ((H + tile_px - 1) // tile_px) * ((W + tile_px - 1) // tile_px)
        k = 0
        for r0 in range(0, H, tile_px):
            for c0 in range(0, W, tile_px):
                h, w = min(tile_px, H - r0), min(tile_px, W - c0)
                x_min, y_max = grid.x0 + c0 * grid.res, grid.y0 - r0 * grid.res
                region = ee.Geometry.Rectangle([x_min, y_max - h * grid.res, x_min + w * grid.res, y_max],
                                               crs, False)
                params = {"region": region, "crs": crs, "format": "GEO_TIFF",
                          "crs_transform": [grid.res, 0, x_min, 0, -grid.res, y_max]}
                for attempt in range(4):
                    try:
                        url = image.getDownloadURL(params)
                        resp = requests.get(url, timeout=300)
                        resp.raise_for_status()
                        break
                    except Exception:
                        if attempt == 3:
                            raise
                        time.sleep(5 * (attempt + 1))
                blob = resp.content
                if blob[:2] == b"PK":
                    with zipfile.ZipFile(io.BytesIO(blob)) as z:
                        tif = [n for n in z.namelist() if n.lower().endswith(".tif")]
                        if len(tif) == 1:
                            blob = z.read(tif[0])
                        else:  # one file per band
                            arrs = []
                            for b in BAND_ORDER:
                                nm = next(n for n in tif if f".{b}." in n or n.endswith(f"{b}.tif"))
                                with rasterio.MemoryFile(z.read(nm)) as mf, mf.open() as s:
                                    arrs.append(s.read(1))
                            dst.write(np.stack(arrs), window=Window(c0, r0, w, h))
                            k += 1
                            continue
                with rasterio.MemoryFile(blob) as mf, mf.open() as s:
                    data = s.read()
                dst.write(data[:, :h, :w].astype("uint16"), window=Window(c0, r0, w, h))
                k += 1
                if k % 10 == 0:
                    log.info("  GEE tiles %d/%d", k, n_tiles)
    finally:
        dst.close()


def acquire_year_gee(cfg: dict, paths: Paths, grid: Grid, boundary_wgs84, year: int, log) -> dict:
    ee = init_ee(cfg)
    comp, n_scenes = build_ee_composite(ee, cfg, boundary_wgs84, year)
    log.info("[%d] Earth Engine: %d scenes in %s", year, n_scenes, cfg["satellite"]["gee_collection"])
    download_composite(ee, comp, grid, paths.composite(year), log)
    return {"year": year, "backend": "gee", "n_scenes": n_scenes}
