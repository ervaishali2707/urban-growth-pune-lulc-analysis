"""Step 3 - median compositing of cloud-masked scenes, clipped to the study-area boundary."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from .config import BAND_ORDER, Paths
from .utils import Grid, create_raster, write_raster


def nanmedian_axis0(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast NaN-aware median along axis 0 (np.nanmedian is far too slow at this size).

    Returns (median float32 with NaN where no valid observation, count of valid observations).
    """
    n = np.sum(~np.isnan(stack), axis=0)
    s = np.sort(stack, axis=0)            # NaN sorts to the end
    lo = np.maximum((n - 1) // 2, 0)[None]
    hi = np.maximum(n // 2, 0)[None]
    a = np.take_along_axis(s, lo, 0)[0]
    b = np.take_along_axis(s, hi, 0)[0]
    med = (a + b) / 2.0
    med[n == 0] = np.nan
    return med.astype(np.float32), n.astype(np.uint8)


def build_composite(files: list[Path], grid: Grid, aoi_mask: np.ndarray, out_tif: Path, obs_tif: Path,
                    year: int, meta_tags: dict, log, progress_cb=None, strip_rows: int = 128) -> dict:
    """Per-pixel median of every cloud-free observation, band by band."""
    H, W = grid.shape
    nb = len(BAND_ORDER)

    # where does each cached scene sit on the analysis grid?
    scenes = []
    for f in files:
        with rasterio.open(f) as s:
            col0 = int(round((s.transform.c - grid.x0) / grid.res))
            row0 = int(round((grid.y0 - s.transform.f) / grid.res))
            scenes.append((f, col0, row0, s.width, s.height))
    log.info("[%d] compositing %d scenes onto %d x %d grid", year, len(scenes), W, H)

    dst = create_raster(out_tif, grid, nb, "uint16", 0, descriptions=BAND_ORDER, tags=meta_tags)
    obs = np.zeros((H, W), dtype=np.uint8)
    try:
        for r0 in range(0, H, strip_rows):
            r1 = min(H, r0 + strip_rows)
            sel = [sc for sc in scenes if sc[2] < r1 and sc[2] + sc[4] > r0]
            strip = np.zeros((nb, r1 - r0, W), dtype=np.uint16)
            if sel:
                stack = np.zeros((len(sel), nb, r1 - r0, W), dtype=np.uint16)
                for i, (f, c0, rw0, sw, sh) in enumerate(sel):
                    a, b = max(r0, rw0), min(r1, rw0 + sh)
                    with rasterio.open(f) as s:
                        data = s.read(window=Window(0, a - rw0, sw, b - a))
                    stack[i, :, a - r0:b - r0, c0:c0 + sw] = data
                for bi in range(nb):
                    arr = stack[:, bi].astype(np.float32)
                    arr[arr == 0] = np.nan
                    med, cnt = nanmedian_axis0(arr)
                    strip[bi] = np.where(np.isnan(med), 0, np.rint(med)).astype(np.uint16)
                    if bi == 0:
                        obs[r0:r1] = cnt
                del stack
            # clip to study area: everything outside the polygon is NoData
            inside = aoi_mask[r0:r1]
            strip[:, ~inside] = 0
            obs[r0:r1][~inside] = 0
            dst.write(strip, window=Window(0, r0, W, r1 - r0))
            if progress_cb:
                progress_cb(r1 / H)
    finally:
        dst.close()

    write_raster(obs_tif, obs, grid, "uint8", 0, descriptions=["valid_observations"],
                 tags={"year": year, "note": "number of cloud-free observations per pixel"})

    inside_n = int(aoi_mask.sum())
    holes = int(((obs == 0) & aoi_mask).sum())
    stats = {
        "year": year, "n_scenes": len(scenes), "pixels_in_district": inside_n,
        "pixels_without_valid_obs": holes, "pct_without_valid_obs": round(100 * holes / inside_n, 3),
        "obs_median": float(np.median(obs[aoi_mask])), "obs_min": int(obs[aoi_mask].min()),
        "obs_max": int(obs[aoi_mask].max()), "obs_mean": float(obs[aoi_mask].mean()),
    }
    log.info("[%d] composite done: median %.0f clear obs/pixel, %.3f %% pixels without a clear observation",
             year, stats["obs_median"], stats["pct_without_valid_obs"])
    return stats
