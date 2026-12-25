"""Step 8 - pixel-by-pixel post-classification change detection."""
from __future__ import annotations

import numpy as np
import rasterio

from .config import NODATA_CLASS, Paths
from .utils import Grid, assert_same_grid, pixel_area_ha_per_column, write_raster


def transition_code(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """from*10 + to  (e.g. 21 = Agriculture(2) -> Built-up(0) is 20; 10 = Vegetation -> Built-up)."""
    return a.astype(np.uint8) * 10 + b.astype(np.uint8)


def run_change_detection(cfg: dict, paths: Paths, grid: Grid, log) -> dict:
    y0, y1 = cfg["years"][0], cfg["years"][-1]
    # hard check: identical CRS / transform / shape before comparing pixel by pixel
    assert_same_grid(paths.lulc_tif(y0), paths.lulc_tif(y1))
    with rasterio.open(paths.lulc_tif(y0)) as s:
        a = s.read(1)
    with rasterio.open(paths.lulc_tif(y1)) as s:
        b = s.read(1)
    valid = (a != NODATA_CLASS) & (b != NODATA_CLASS)
    changed = valid & (a != b)

    binary = np.full(a.shape, 255, dtype=np.uint8)
    binary[valid] = 0
    binary[changed] = 1
    trans = np.full(a.shape, 255, dtype=np.uint8)
    trans[valid] = transition_code(a[valid], b[valid])

    write_raster(paths.change / "binary_change_map.tif", binary, grid, "uint8", 255,
                 descriptions=["0 unchanged, 1 changed"],
                 tags={"from_year": y0, "to_year": y1, "method": "post-classification comparison"})
    write_raster(paths.change / "transition_map.tif", trans, grid, "uint8", 255,
                 descriptions=["from_class*10 + to_class"],
                 tags={"from_year": y0, "to_year": y1, "encoding": "code = from*10 + to; diagonal = unchanged"})

    col_ha = pixel_area_ha_per_column(grid)
    ch_cols = changed.sum(axis=0)
    un_cols = (valid & ~changed).sum(axis=0)
    res = {
        "from_year": y0, "to_year": y1,
        "valid_pixels": int(valid.sum()), "changed_pixels": int(changed.sum()),
        "unchanged_pixels": int((valid & ~changed).sum()),
        "changed_ha": float(ch_cols @ col_ha), "unchanged_ha": float(un_cols @ col_ha),
        "excluded_pixels_no_data_either_year": int(((a == NODATA_CLASS) | (b == NODATA_CLASS)).sum()),
        # the same study area must be classified in both years: the NoData masks have to coincide exactly
        "valid_mask_identical": bool(((a == NODATA_CLASS) == (b == NODATA_CLASS)).all()),
        "valid_pixels_year_a": int((a != NODATA_CLASS).sum()), "valid_pixels_year_b": int((b != NODATA_CLASS).sum()),
    }
    if not res["valid_mask_identical"]:
        log.warning("the classified areas of %d and %d are NOT identical (%d vs %d valid pixels)", y0, y1,
                    res["valid_pixels_year_a"], res["valid_pixels_year_b"])
    tot = res["changed_ha"] + res["unchanged_ha"]
    res["changed_pct"] = 100 * res["changed_ha"] / tot
    res["unchanged_pct"] = 100 * res["unchanged_ha"] / tot
    log.info("Change detection %d->%d: changed %.0f ha (%.2f %%), unchanged %.0f ha", y0, y1,
             res["changed_ha"], res["changed_pct"], res["unchanged_ha"])
    return res
