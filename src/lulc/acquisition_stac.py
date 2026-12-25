"""Step 2 (backend "stac") - Sentinel-2 L2A scenes from the Earth Search STAC API.

Earth Search serves the *original ESA Sentinel-2 L2A* products as Cloud-Optimised GeoTIFFs on
AWS, the same source data that Google Earth Engine republishes as ``COPERNICUS/S2_SR_HARMONIZED``.
The "HARMONIZED" part has to be reproduced here: scenes processed with baseline >= 04.00 may carry a
+1000 DN radiometric offset, which must be removed so that 2018 (baseline 02.xx) and 2025
(baseline 05.xx) are on the same radiometric scale.

The STAC ``raster:bands`` metadata *declares* that offset (-0.1 for baseline 05.xx), but it was found
NOT to be present in the Earth Search 2025 COGs (dark-object SWIR2 DNs of ~100, water B2 ~450 DN -
impossible if 1000 DN were still added). Blindly applying the declared offset made 2025 reflectance
~0.1 too low. The offset is therefore only removed when the pixel data show it is really there
(1st percentile of valid SWIR2 DN >= 0.9 x offset); the decision is stored in every scene's tags and
in the scene catalogue (columns ``offset_declared_dn`` / ``offset_applied_dn`` / ``swir22_p1_dn``).

Every scene is cloud/shadow masked with the Scene Classification Layer (SCL), resampled to the
common analysis grid and cached as a small 6-band uint16 GeoTIFF (0 = masked / no data).
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, transform as win_transform
from scipy.ndimage import binary_dilation
from shapely.geometry import shape
from shapely.ops import transform as shp_transform

from .config import BAND_ORDER, STAC_ASSETS, Paths
from .utils import Grid

GDAL_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
    GDAL_HTTP_MAX_RETRY="6",
    GDAL_HTTP_RETRY_DELAY="3",
    GDAL_HTTP_TIMEOUT="90",
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
    GDAL_HTTP_MULTIPLEX="YES",
    VSI_CACHE="TRUE",
    VSI_CACHE_SIZE="200000000",
    GDAL_CACHEMAX=512,
)


# --------------------------------------------------------------------------
# Scene search
# --------------------------------------------------------------------------
def _stac_search(url: str, body: dict) -> list[dict]:
    items: list[dict] = []
    req_url, req_body, method = url + "/search", dict(body), "POST"
    for _ in range(50):
        if method == "POST":
            r = requests.post(req_url, json=req_body, timeout=120)
        else:
            r = requests.get(req_url, timeout=120)
        r.raise_for_status()
        js = r.json()
        items += js.get("features", [])
        nxt = next((l for l in js.get("links", []) if l.get("rel") == "next"), None)
        if not nxt:
            break
        method = nxt.get("method", "GET").upper()
        req_url = nxt["href"]
        req_body = nxt.get("body", req_body) if method == "POST" else None
    return items


def search_scenes(cfg: dict, year: int, boundary_wgs84, log) -> list[dict]:
    """Find all Sentinel-2 L2A scenes of the season that intersect the study area."""
    sat, per = cfg["satellite"], cfg["periods"][year]
    district = boundary_wgs84.union_all()
    body = {
        "collections": [sat["stac_collection"]],
        "bbox": [float(v) for v in district.bounds],
        "datetime": f"{per['start']}T00:00:00Z/{per['end']}T23:59:59Z",
        "limit": 100,
        "query": {"eo:cloud_cover": {"lt": float(sat["max_scene_cloud_cover"])}},
    }
    raw = _stac_search(sat["stac_url"], body)
    log.info("[%d] STAC returned %d scenes (cloud < %s %%) for %s..%s",
             year, len(raw), sat["max_scene_cloud_cover"], per["start"], per["end"])

    keep, seen = [], set()
    for it in raw:
        if it["id"] in seen:
            continue
        seen.add(it["id"])
        geom = shape(it["geometry"])
        overlap = geom.intersection(district).area / district.area * 100
        if overlap < float(sat["min_aoi_overlap_pct"]):
            continue
        it["_overlap_pct"] = overlap
        keep.append(it)
    log.info("[%d] %d scenes overlap the district by >= %s %%", year, len(keep), sat["min_aoi_overlap_pct"])

    cap = sat.get("max_scenes_per_tile")
    if cap:
        # Download budget: per MGRS tile keep the clearest "main-orbit" scenes (those whose footprint
        # covers at least half of the best footprint in that tile) - partial-swath slivers are dropped.
        by_tile: dict[str, list[dict]] = {}
        for it in keep:
            by_tile.setdefault(str(it["properties"].get("grid:code")), []).append(it)
        keep = []
        for tile, lst in by_tile.items():
            best = max(i["_overlap_pct"] for i in lst)
            main = [i for i in lst if i["_overlap_pct"] >= 0.5 * best]
            main.sort(key=lambda i: i["properties"]["eo:cloud_cover"])
            keep += main[: int(cap)]
        log.info("[%d] selected %d scenes (clearest %s per MGRS tile)", year, len(keep), cap)
    keep.sort(key=lambda i: i["properties"]["datetime"])
    return keep


def catalog_frame(items: list[dict], year: int) -> pd.DataFrame:
    rows = []
    for it in items:
        p = it["properties"]
        rows.append({
            "year": year, "scene_id": it["id"], "datetime_utc": p["datetime"],
            "mgrs_tile": str(p.get("grid:code", "")).replace("MGRS-", ""),
            "platform": p.get("platform"), "relative_orbit": p.get("sat:relative_orbit"),
            "cloud_cover_pct": round(float(p["eo:cloud_cover"]), 2),
            "processing_baseline": p.get("s2:processing_baseline"),
            "aoi_overlap_pct": round(float(it.get("_overlap_pct", float("nan"))), 2),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Per-scene fetch: window -> resample -> harmonise -> mask -> cache
# --------------------------------------------------------------------------
def _read_resampled(href: str, tr, h: int, w: int, crs, resampling) -> np.ndarray:
    with rasterio.open(href) as src:
        with WarpedVRT(src, crs=crs, transform=tr, width=w, height=h, resampling=resampling,
                       src_nodata=0, nodata=0) as vrt:
            return vrt.read(1)


def _read_aligned(href: str, x_ul: float, y_ul: float, w: int, h: int, res: float,
                  overview_level: int | None = None) -> np.ndarray:
    """Read a w x h window straight from a COG whose pixel grid coincides with the analysis grid.

    For the 10 m bands the COG's first internal overview (20 m) is used. It is an exact 2x2 block
    average of the 10 m data (verified: mean |diff| = 0.25 DN), i.e. proper area aggregation, and it
    needs only a quarter of the bytes - essential on a slow connection."""
    from rasterio.errors import WindowError
    kw = {} if overview_level is None else {"overview_level": overview_level}
    with rasterio.open(href, **kw) as src:
        if abs(src.res[0] - res) > 1e-6:
            raise ValueError(f"resolution mismatch {src.res[0]} != {res}")
        cf_ = (x_ul - src.transform.c) / res
        rf_ = (src.transform.f - y_ul) / res
        col, row = int(round(cf_)), int(round(rf_))
        if abs(cf_ - col) > 1e-6 or abs(rf_ - row) > 1e-6:
            raise ValueError("grid not aligned with source pixels")
        want = Window(col, row, w, h)
        out = np.zeros((h, w), dtype=src.dtypes[0])
        try:
            inter = want.intersection(Window(0, 0, src.width, src.height))
        except WindowError:
            return out
        data = src.read(1, window=inter)
        r0, c0 = int(inter.row_off - row), int(inter.col_off - col)
        out[r0:r0 + data.shape[0], c0:c0 + data.shape[1]] = data
        return out


def _scene_window(item: dict, grid: Grid, aoi_utm) -> Window | None:
    to_utm = pyproj.Transformer.from_crs(4326, grid.epsg, always_xy=True).transform
    foot = shp_transform(to_utm, shape(item["geometry"])).intersection(aoi_utm)
    if foot.is_empty:
        return None
    minx, miny, maxx, maxy = foot.bounds
    c0 = max(0, int(math.floor((minx - grid.x0) / grid.res)))
    c1 = min(grid.width, int(math.ceil((maxx - grid.x0) / grid.res)))
    r0 = max(0, int(math.floor((grid.y0 - maxy) / grid.res)))
    r1 = min(grid.height, int(math.ceil((grid.y0 - miny) / grid.res)))
    if c1 <= c0 or r1 <= r0:
        return None
    return Window(c0, r0, c1 - c0, r1 - r0)


def _declared_offset_dn(item: dict) -> float:
    """Largest |offset| (in DN, i.e. offset/scale) declared by the STAC metadata of the six bands used."""
    vals = []
    for band in BAND_ORDER:
        meta = (item["assets"][STAC_ASSETS[band]].get("raster:bands") or [{}])[0]
        vals.append(float(meta.get("offset", 0.0)) / float(meta.get("scale", 0.0001)))
    return min(vals)  # offsets are <= 0; 0.0 when none declared


def scene_radiometry(path: Path) -> dict:
    """Radiometric-harmonisation record stored in a cached scene's tags."""
    with rasterio.open(path) as src:
        t = src.tags()
    if "radiometry_check" not in t:
        return {"checked": False, "offset_declared_dn": 0.0, "offset_applied_dn": 0.0, "swir22_p1_dn": float("nan")}
    return {"checked": True, "offset_declared_dn": float(t["offset_declared_dn"]),
            "offset_applied_dn": float(t["offset_applied_dn"]), "swir22_p1_dn": float(t["swir22_p1_dn"])}


def fetch_scene(item: dict, grid: Grid, aoi_utm, cfg: dict, out_path: Path) -> dict:
    """Download one scene's window of the district, harmonise + mask it, save a 6-band uint16 tif."""
    t0 = time.time()
    declared_dn = _declared_offset_dn(item)
    if out_path.exists():
        info = scene_radiometry(out_path)
        # legacy cache files (written before the offset check existed) are only trustworthy when no offset
        # was declared, i.e. nothing could have been applied wrongly
        if info["checked"] or declared_dn == 0:
            return {"id": item["id"], "status": "cached", "path": str(out_path)}
        out_path.unlink()
    win = _scene_window(item, grid, aoi_utm)
    if win is None:
        return {"id": item["id"], "status": "no-overlap"}
    h, w = int(win.height), int(win.width)
    tr = win_transform(win, grid.transform)
    sat = cfg["satellite"]
    assets = item["assets"]

    x_ul, y_ul = grid.x0 + win.col_off * grid.res, grid.y0 - win.row_off * grid.res
    fast = abs(grid.res - 20.0) < 1e-6 and item["properties"].get("proj:epsg") == grid.epsg

    def read(asset_key: str, native_10m: bool, resampling) -> np.ndarray:
        href = assets[asset_key]["href"]
        if fast:
            try:
                return _read_aligned(href, x_ul, y_ul, w, h, grid.res, 0 if native_10m else None)
            except ValueError:
                pass  # fall through to the generic (slower) warp-based reader
        return _read_resampled(href, tr, h, w, grid.crs, resampling)

    with rasterio.Env(**GDAL_ENV):
        scl = read("scl", False, Resampling.nearest)
        bad = np.isin(scl, sat["scl_invalid_classes"])
        n = int(sat.get("cloud_mask_dilation_px", 0))
        if n > 0 and bad.any():
            bad = binary_dilation(bad, iterations=n)
        valid = ~bad
        if valid.sum() == 0:
            return {"id": item["id"], "status": "all-masked"}

        dns = [read(STAC_ASSETS[b], b in ("BLUE", "GREEN", "RED", "NIR"), Resampling.average) for b in BAND_ORDER]

    good = np.logical_and.reduce([d > 0 for d in dns])
    valid &= good
    if valid.sum() == 0:
        return {"id": item["id"], "status": "all-masked"}

    # --- radiometric harmonisation: remove the declared offset only if it is really present in the data
    swir_dn = dns[BAND_ORDER.index("SWIR2")][valid]
    swir_p1 = float(np.percentile(swir_dn, 1))
    apply_offset = declared_dn < 0 and swir_p1 >= 0.9 * abs(declared_dn)
    offset_dn = declared_dn if apply_offset else 0.0

    out = np.zeros((len(BAND_ORDER), h, w), dtype=np.uint16)
    for i, dn in enumerate(dns):
        sr = np.clip(np.rint(dn.astype(np.float32) + offset_dn), 1, 65535).astype(np.uint16)  # >=1: 0 = no data
        out[i] = np.where(valid, sr, 0)
    del dns

    out[:, ~valid] = 0
    prof = dict(driver="GTiff", height=h, width=w, count=len(BAND_ORDER), dtype="uint16",
                crs=grid.crs, transform=tr, nodata=0, compress="deflate", predictor=2,
                tiled=True, blockxsize=256, blockysize=256)
    tmp = out_path.with_suffix(".part")
    with rasterio.open(tmp, "w", **prof) as dst:
        dst.write(out)
        for i, b in enumerate(BAND_ORDER, start=1):
            dst.set_band_description(i, b)
        dst.update_tags(scene_id=item["id"], datetime=item["properties"]["datetime"],
                        cloud_cover=item["properties"]["eo:cloud_cover"],
                        baseline=item["properties"].get("s2:processing_baseline"),
                        col_off=int(win.col_off), row_off=int(win.row_off),
                        offset_declared_dn=declared_dn, offset_applied_dn=offset_dn,
                        swir22_p1_dn=round(swir_p1, 1), radiometry_check=1)
    tmp.replace(out_path)
    return {"id": item["id"], "status": "ok", "valid_px": int(valid.sum()), "seconds": round(time.time() - t0, 1),
            "path": str(out_path), "offset_applied_dn": offset_dn}


def fetch_all(items: list[dict], grid: Grid, aoi_utm, cfg: dict, paths: Paths, year: int, log,
              progress_cb=None) -> list[Path]:
    """Fetch all scenes of a season in parallel; returns paths of usable cached scene files."""
    out_dir = paths.cache / "s2" / str(year)
    out_dir.mkdir(parents=True, exist_ok=True)
    files, done = [], 0
    workers = int(cfg["satellite"].get("download_workers", 4))

    def work(it):
        path = out_dir / f"{it['id']}.tif"
        last = None
        for attempt in range(3):
            try:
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
            else:
                log.warning("[%d] scene %s -> %s %s", year, res["id"], res["status"], res.get("error", ""))
            if done % 5 == 0 or done == len(items):
                log.info("[%d] scenes processed %d/%d (usable %d)", year, done, len(items), len(files))
            if progress_cb:
                progress_cb(done / len(items))
    return sorted(files)
