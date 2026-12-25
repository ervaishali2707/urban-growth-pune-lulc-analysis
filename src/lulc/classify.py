"""Step 7 - apply the trained Random Forest to the 2018 and 2025 feature stacks."""
from __future__ import annotations

import numpy as np
import rasterio
from rasterio.windows import Window

from .config import CLASS_IDS, FEATURE_ORDER, NODATA_CLASS, NODATA_FLOAT, Paths
from .model_utils import load_bundle, predict_proba
from .utils import Grid, class_areas, create_raster


def classify_year(cfg: dict, paths: Paths, grid: Grid, year: int, log, progress_cb=None) -> dict:
    bundle = load_bundle(paths)
    classes = np.array(bundle["classes"], dtype=np.uint8)
    assert bundle["features"] == FEATURE_ORDER
    H, W = grid.shape
    rows_per = int(cfg["classification"]["predict_chunk_rows"])

    src = rasterio.open(paths.preproc(year))
    out = create_raster(paths.lulc_tif(year), grid, 1, "uint8", NODATA_CLASS, descriptions=["lulc_class"],
                        tags={"year": year, "classes": "0 Built-up, 1 Vegetation/Forest, 2 Agriculture, 3 Water, 4 Barren",
                              "model": "RandomForest(sklearn)"})
    conf = create_raster(paths.intermediate / f"lulc_confidence_{year}.tif", grid, 1, "uint8", 255,
                         descriptions=["max class probability x100"])
    try:
        for r0 in range(0, H, rows_per):
            r1 = min(H, r0 + rows_per)
            win = Window(0, r0, W, r1 - r0)
            feats = src.read(window=win)
            valid = (feats[0] != NODATA_FLOAT)
            lab = np.full((r1 - r0, W), NODATA_CLASS, dtype=np.uint8)
            cf = np.full((r1 - r0, W), 255, dtype=np.uint8)
            if valid.any():
                X = feats[:, valid].T
                proba = predict_proba(bundle, X)
                k = proba.argmax(axis=1)
                lab[valid] = classes[k]
                cf[valid] = np.rint(proba[np.arange(len(k)), k] * 100).astype(np.uint8)
            out.write(lab, 1, window=win)
            conf.write(cf, 1, window=win)
            if progress_cb:
                progress_cb(r1 / H)
    finally:
        src.close()
        out.close()
        conf.close()

    mmu = int(cfg["classification"].get("min_mapping_unit_px", 0) or 0)
    if mmu > 1:
        # optional: merge connected patches smaller than `mmu` pixels into their largest neighbour (same for all years)
        from rasterio.features import sieve
        with rasterio.open(paths.lulc_tif(year), "r+") as ds:
            a = ds.read(1)
            ds.write(sieve(a, size=mmu, connectivity=8, mask=(a != NODATA_CLASS)), 1)
        log.info("[%d] sieve filter applied (min mapping unit %d px)", year, mmu)
    with rasterio.open(paths.lulc_tif(year)) as s:
        arr = s.read(1)
    areas = class_areas(arr, grid)
    log.info("[%d] classified. Area (ha): %s", year, {c: round(areas[c][1]) for c in CLASS_IDS})
    return {"year": year, "classified_pixels": int((arr != NODATA_CLASS).sum()),
            "area_ha": {str(c): areas[c][1] for c in CLASS_IDS}}
