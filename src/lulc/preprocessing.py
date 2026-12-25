"""Step 4 - NoData handling, reflectance scaling and spectral indices (NDVI, NDWI, NDBI)."""
from __future__ import annotations

import numpy as np
import rasterio
from rasterio.windows import Window

from .config import BAND_ORDER, FEATURE_ORDER, NODATA_FLOAT, Paths
from .utils import Grid, create_raster, write_raster


def norm_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a - b) / (a + b) with a zero-denominator guard."""
    num = a - b
    den = a + b
    out = np.full(a.shape, np.nan, dtype=np.float32)
    ok = den > 1e-6
    np.divide(num, den, out=out, where=ok)
    return out


def compute_indices(refl: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """NDVI = (NIR-RED)/(NIR+RED);  NDWI = (GREEN-NIR)/(GREEN+NIR);  NDBI = (SWIR1-NIR)/(SWIR1+NIR)."""
    return {
        "NDVI": norm_diff(refl["NIR"], refl["RED"]),
        "NDWI": norm_diff(refl["GREEN"], refl["NIR"]),
        "NDBI": norm_diff(refl["SWIR1"], refl["NIR"]),
    }


def run_preprocessing(paths: Paths, grid: Grid, aoi_mask: np.ndarray, year: int, log,
                      strip_rows: int = 512) -> dict:
    """Composite (uint16 x10000) -> float32 reflectance + indices; writes the 9-band feature stack
    and the three single-band index rasters. Invalid / outside-study-area pixels = NoData (-9999)."""
    H, W = grid.shape
    src = rasterio.open(paths.composite(year))
    feat_dst = create_raster(paths.preproc(year), grid, len(FEATURE_ORDER), "float32", NODATA_FLOAT,
                             descriptions=FEATURE_ORDER,
                             tags={"year": year, "scale": "reflectance 0-1 (bands), index units (NDVI/NDWI/NDBI)"})
    idx_dst = {n: create_raster(paths.index(n, year), grid, 1, "float32", NODATA_FLOAT,
                                descriptions=[n], tags={"year": year}) for n in ("NDVI", "NDWI", "NDBI")}
    n_valid = 0
    sums = {n: 0.0 for n in idx_dst}
    sumsq = {n: 0.0 for n in idx_dst}
    mins = {n: np.inf for n in idx_dst}
    maxs = {n: -np.inf for n in idx_dst}
    try:
        for r0 in range(0, H, strip_rows):
            r1 = min(H, r0 + strip_rows)
            win = Window(0, r0, W, r1 - r0)
            dn = src.read(window=win)
            valid = (dn > 0).all(axis=0) & aoi_mask[r0:r1]
            refl = {b: dn[i].astype(np.float32) / 10000.0 for i, b in enumerate(BAND_ORDER)}
            idx = compute_indices(refl)
            # indices are mathematically bounded in [-1, 1]; anything else is a numerical artefact
            valid &= np.all([np.isfinite(v) for v in idx.values()], axis=0)
            stack = np.full((len(FEATURE_ORDER), r1 - r0, W), NODATA_FLOAT, dtype=np.float32)
            for i, b in enumerate(BAND_ORDER):
                stack[i][valid] = refl[b][valid]
            for j, n in enumerate(("NDVI", "NDWI", "NDBI")):
                stack[len(BAND_ORDER) + j][valid] = idx[n][valid]
                out = np.full(valid.shape, NODATA_FLOAT, dtype=np.float32)
                out[valid] = idx[n][valid]
                idx_dst[n].write(out, 1, window=win)
                v = idx[n][valid].astype(np.float64)
                if v.size:
                    sums[n] += v.sum()
                    sumsq[n] += (v ** 2).sum()
                    mins[n] = min(mins[n], float(v.min()))
                    maxs[n] = max(maxs[n], float(v.max()))
            feat_dst.write(stack, window=win)
            n_valid += int(valid.sum())
    finally:
        src.close()
        feat_dst.close()
        for d in idx_dst.values():
            d.close()

    stats = {"year": year, "valid_pixels": n_valid}
    for n in sums:
        mean = sums[n] / max(n_valid, 1)
        stats[n] = {"mean": mean, "std": float(np.sqrt(max(sumsq[n] / max(n_valid, 1) - mean ** 2, 0))),
                    "min": mins[n], "max": maxs[n]}
    log.info("[%d] preprocessing done: %d valid pixels; NDVI mean %.3f, NDWI mean %.3f, NDBI mean %.3f",
             year, n_valid, stats["NDVI"]["mean"], stats["NDWI"]["mean"], stats["NDBI"]["mean"])
    return stats
