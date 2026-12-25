"""Step 2 (backend "landsat") - Landsat 8 / 9 OLI Collection 2 Level-2 surface reflectance.

Why Landsat?  Sentinel-2 Level-2A is not available over Pune for 2016 (the open L2A archive starts in 2017),
whereas Landsat 8 OLI surface reflectance exists for both 2016 and 2025 and - being the same sensor family
processed with the same USGS algorithm (LaSRC, Collection 2) - gives the most comparable pair of epochs
(Landsat 9 OLI-2 is radiometrically equivalent to Landsat 8 OLI).

Data are read from the Microsoft Planetary Computer mirror of the USGS Collection 2 Level-2 archive. Reading
needs no account: a short-lived read-only SAS token is requested anonymously from the public token endpoint.
(The Earth Search copy of Landsat is a *requester-pays* bucket and cannot be used without AWS credentials.)

Every scene is cloud / shadow / snow masked with the QA_PIXEL band, converted to surface reflectance
(reflectance = DN x 2.75e-5 - 0.2, the documented Collection 2 scaling) and cached as a small 6-band uint16
GeoTIFF (reflectance x 10000, 0 = masked / no data) cut to the study-area window on the analysis grid. The
Landsat 30 m pixel lattice and the analysis grid coincide, so no resampling is involved.
"""
from __future__ import annotations

import concurrent.futures as cf
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.windows import Window, transform as win_transform
from scipy.ndimage import binary_dilation
from shapely.geometry import shape

from .acquisition_stac import GDAL_ENV, _scene_window
from .config import BAND_ORDER, LANDSAT_ASSETS
from .utils import Grid

SR_SCALE, SR_OFFSET = 2.75e-05, -0.2        # Collection 2 Level-2 surface-reflectance scaling (USGS)

_tok_lock = threading.Lock()
_tok: dict = {"token": None, "expiry": 0.0}


def _sas_token(cfg: dict) -> str:
    """Anonymous, read-only SAS token (valid ~1 h); refreshed shortly before it expires."""
    with _tok_lock:
        if _tok["token"] is None or time.time() > _tok["expiry"] - 300:
            r = requests.get(cfg["satellite"]["landsat_sas_url"], timeout=60)
            r.raise_for_status()
            j = r.json()
            _tok["token"] = j["token"]
            exp = j.get("msft:expiry")
            _tok["expiry"] = (datetime.fromisoformat(exp.replace("Z", "+00:00")).timestamp()
                              if exp else time.time() + 1800)
        return _tok["token"]


def _signed(href: str, cfg: dict) -> str:
    return href + ("&" if "?" in href else "?") + _sas_token(cfg)


# --------------------------------------------------------------------------
# Scene search
# --------------------------------------------------------------------------
def search_scenes(cfg: dict, year: int, boundary_wgs84, log) -> list[dict]:
    """All Landsat 8/9 Tier-1 scenes of the season that cover the study area."""
    sat = cfg["satellite"]
    per = cfg["periods"][year]
    aoi = boundary_wgs84.union_all()
    body = {
        "collections": [sat["landsat_collection"]],
        "intersects": aoi.__geo_interface__,
        "datetime": f"{per['start']}T00:00:00Z/{per['end']}T23:59:59Z",
        "limit": 100,
        "query": {"platform": {"in": sat["landsat_platforms"]},
                  "eo:cloud_cover": {"lt": float(sat["max_scene_cloud_cover"])},
                  "landsat:collection_category": {"eq": sat["landsat_category"]}},
    }
    url, items = sat["landsat_stac_url"].rstrip("/") + "/search", []
    while url:
        r = requests.post(url, json=body, timeout=120)
        r.raise_for_status()
        j = r.json()
        items += j.get("features", [])
        nxt = next((l for l in j.get("links", []) if l.get("rel") == "next"), None)
        if nxt and nxt.get("method", "GET").upper() == "POST":
            url, body = nxt["href"], nxt.get("body", body)
        else:
            url = nxt["href"] if nxt else None
    log.info("[%d] Planetary Computer returned %d Landsat 8/9 scenes (cloud < %s %%) for %s..%s",
             year, len(items), sat["max_scene_cloud_cover"], per["start"], per["end"])

    keep = []
    for it in items:
        overlap = shape(it["geometry"]).intersection(aoi).area / aoi.area * 100
        if overlap >= float(sat["min_aoi_overlap_pct"]):
            it["_overlap_pct"] = overlap
            keep.append(it)
    keep.sort(key=lambda i: i["properties"]["datetime"])
    log.info("[%d] %d scenes cover the study area by >= %s %%", year, len(keep), sat["min_aoi_overlap_pct"])
    return keep


def catalog_frame(items: list[dict], year: int) -> pd.DataFrame:
    rows = []
    for it in items:
        p = it["properties"]
        rows.append({
            "year": year, "scene_id": it["id"], "datetime_utc": p["datetime"], "platform": p.get("platform"),
            "wrs_path_row": f"{p.get('landsat:wrs_path')}/{p.get('landsat:wrs_row')}",
            "cloud_cover_pct": round(float(p["eo:cloud_cover"]), 2),
            "cloud_cover_land_pct": round(float(p.get("landsat:cloud_cover_land", float("nan"))), 2),
            "collection_category": p.get("landsat:collection_category"),
            "correction_level": p.get("landsat:correction"),
            "aoi_overlap_pct": round(float(it.get("_overlap_pct", float("nan"))), 2),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Per-scene fetch: window -> mask -> reflectance -> cache
# --------------------------------------------------------------------------
def _read_window(href: str, x_ul: float, y_ul: float, w: int, h: int, res: float, cfg: dict) -> np.ndarray:
    """Read a w x h window of a COG whose pixel lattice coincides with the analysis grid."""
    with rasterio.open(_signed(href, cfg)) as src:
        if abs(src.res[0] - res) > 1e-6:
            raise ValueError(f"resolution mismatch {src.res[0]} != {res}")
        cf_, rf_ = (x_ul - src.transform.c) / res, (src.transform.f - y_ul) / res
        col, row = int(round(cf_)), int(round(rf_))
        if abs(cf_ - col) > 1e-6 or abs(rf_ - row) > 1e-6:
            raise ValueError("analysis grid is not aligned with the Landsat pixel lattice (check satellite.grid_anchor_m)")
        out = np.zeros((h, w), dtype=src.dtypes[0])
        inter = Window(col, row, w, h).intersection(Window(0, 0, src.width, src.height))
        data = src.read(1, window=inter)
        r0, c0 = int(inter.row_off - row), int(inter.col_off - col)
        out[r0:r0 + data.shape[0], c0:c0 + data.shape[1]] = data
        return out


def scene_radiometry(path: Path) -> dict:
    with rasterio.open(path) as src:
        t = src.tags()
    return {"swir2_p1_refl": float(t.get("swir2_p1_refl", "nan")), "valid_px": int(float(t.get("valid_px", "0"))),
            "radiometry_ok": t.get("radiometry_ok", "unknown")}


def fetch_scene(item: dict, grid: Grid, aoi_utm, cfg: dict, out_path: Path) -> dict:
    t0 = time.time()
    if out_path.exists():
        return {"id": item["id"], "status": "cached", "path": str(out_path)}
    win = _scene_window(item, grid, aoi_utm)
    if win is None:
        return {"id": item["id"], "status": "no-overlap"}
    h, w = int(win.height), int(win.width)
    tr = win_transform(win, grid.transform)
    sat = cfg["satellite"]
    x_ul, y_ul = grid.x0 + win.col_off * grid.res, grid.y0 - win.row_off * grid.res
    assets = item["assets"]

    qa = _read_window(assets["qa_pixel"]["href"], x_ul, y_ul, w, h, grid.res, cfg)
    qa_mask = sum(1 << int(b) for b in sat["landsat_qa_invalid_bits"])
    bad = (qa & qa_mask) != 0
    n = int(sat.get("cloud_mask_dilation_px", 0))
    if n > 0 and bad.any():
        bad = binary_dilation(bad, iterations=n)
    valid = ~bad

    dns = [_read_window(assets[LANDSAT_ASSETS[b]]["href"], x_ul, y_ul, w, h, grid.res, cfg) for b in BAND_ORDER]
    valid &= np.logical_and.reduce([d > 0 for d in dns])            # DN 0 = fill
    if valid.sum() == 0:
        return {"id": item["id"], "status": "all-masked"}

    refl = [d.astype(np.float32) * SR_SCALE + SR_OFFSET for d in dns]
    del dns
    swir2_p1 = float(np.percentile(refl[BAND_ORDER.index("SWIR2")][valid], 1))
    med = [float(np.median(r[valid])) for r in refl]
    ok = (-0.10 <= swir2_p1 <= 0.10) and all(0.0 < m < 0.7 for m in med)   # dark-object & plausibility check

    out = np.zeros((len(BAND_ORDER), h, w), dtype=np.uint16)
    for i, r in enumerate(refl):
        out[i] = np.where(valid, np.clip(np.rint(r * 10000.0), 1, 20000), 0).astype(np.uint16)  # >=1: 0 = no data

    prof = dict(driver="GTiff", height=h, width=w, count=len(BAND_ORDER), dtype="uint16", crs=grid.crs,
                transform=tr, nodata=0, compress="deflate", predictor=2, tiled=True, blockxsize=256, blockysize=256)
    tmp = out_path.with_suffix(".part")
    p = item["properties"]
    with rasterio.open(tmp, "w", **prof) as dst:
        dst.write(out)
        for i, b in enumerate(BAND_ORDER, start=1):
            dst.set_band_description(i, b)
        dst.update_tags(scene_id=item["id"], datetime=p["datetime"], platform=p.get("platform"),
                        cloud_cover=p["eo:cloud_cover"], col_off=int(win.col_off), row_off=int(win.row_off),
                        scale=SR_SCALE, offset=SR_OFFSET, swir2_p1_refl=round(swir2_p1, 4),
                        median_refl=",".join(f"{m:.4f}" for m in med), valid_px=int(valid.sum()),
                        radiometry_ok=str(bool(ok)))
    tmp.replace(out_path)
    return {"id": item["id"], "status": "ok", "valid_px": int(valid.sum()), "seconds": round(time.time() - t0, 1),
            "path": str(out_path), "radiometry_ok": bool(ok)}


def fetch_all(items: list[dict], grid: Grid, aoi_utm, cfg: dict, paths, year: int, log, progress_cb=None) -> list[Path]:
    out_dir = paths.cache / "landsat" / str(year)
    out_dir.mkdir(parents=True, exist_ok=True)
    files, done = [], 0
    workers = int(cfg["satellite"].get("download_workers", 4))

    def work(it):
        path = out_dir / f"{it['id']}.tif"
        last = None
        for attempt in range(3):
            try:
                with rasterio.Env(**GDAL_ENV):
                    return fetch_scene(it, grid, aoi_utm, cfg, path)
            except Exception as exc:  # network hiccup -> retry
                last = exc
                time.sleep(3 * (attempt + 1))
        return {"id": it["id"], "status": "failed", "error": repr(last)}

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(work, it): it for it in items}
        for fut in cf.as_completed(futs):
            res = fut.result()
            done += 1
            if res["status"] in ("ok", "cached"):
                files.append(Path(res["path"]))
                if res.get("radiometry_ok") is False:
                    log.warning("[%d] scene %s failed the surface-reflectance plausibility check", year, res["id"])
            else:
                log.warning("[%d] scene %s -> %s %s", year, res["id"], res["status"], res.get("error", ""))
            if progress_cb:
                progress_cb(done / len(items))
    log.info("[%d] scenes processed %d/%d (usable %d)", year, done, len(items), len(files))
    return sorted(files)
