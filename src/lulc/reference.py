"""Step 5 - reference labels for training / validation (10 m land-cover products -> project classes).

Why consensus labels?  No land-cover reference exists for the image years themselves (2016 and 2025), and
the study area (a fast-growing city) changed a lot in between.  A label is therefore accepted only if
*independent, differently dated* products agree on the class:

* ESA WorldCover 2020 (v100) and ESA WorldCover 2021 (v200)  - two algorithm versions, two years;
* Esri / Impact Observatory 10 m Annual LULC 2017 and 2023   - the annual products closest to 2016 and 2025.

If all four agree, the land has (almost certainly) had the same class from 2016 to 2025, so the label is valid for
*both* image years.  Land that was converted in between - above all new built-up - is excluded from the reference
instead of being labelled with the wrong class in one of the two years.  Further safeguards:

* *Purity*   - every 10 m reference pixel inside a (30 m) analysis pixel carries the same class;
* *Interior* - (optional, ``reference.interior_filter``) all 8 neighbouring analysis pixels carry the same label.
  Switched off for the 30 m Landsat grid, where the 3 x 3 purity of every 10 m product inside the pixel is
  already required and the neighbourhood test would discard most urban pixels (mixed roads / trees / roofs).

If the four-way consensus leaves too few pixels for a minority class (config ``reference.relax_classes``), that class
falls back to the WorldCover 2020/2021 agreement, excluding pixels that Esri maps as built-up in 2017 or 2023.

Residual limitation (documented in the report): changed land cannot be represented in the reference, so the labels
are 'stable-land' labels and the reported accuracies describe stable land, not the newly converted areas.
"""
from __future__ import annotations

import math

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds
from scipy.ndimage import maximum_filter, minimum_filter

from .acquisition_stac import GDAL_ENV
from .config import CLASS_IDS, ESRI_TO_CLASS, NODATA_CLASS, WORLDCOVER_TO_CLASS, Paths
from .utils import Grid, class_areas, write_raster


def tile_name(lat: float, lon: float) -> str:
    la, lo = int(math.floor(lat / 3) * 3), int(math.floor(lon / 3) * 3)
    return f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"


def fetch_window(url: str, bounds: tuple, cache_tif, log, bounds_crs_is_src: bool = False) -> None:
    """Read only the study-area window of a (COG) tile and cache it locally."""
    if cache_tif.exists():
        return
    cache_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(url) as src:
            win = from_bounds(*bounds, transform=src.transform)
            c0, r0 = int(math.floor(win.col_off)), int(math.floor(win.row_off))
            c1, r1 = int(math.ceil(win.col_off + win.width)), int(math.ceil(win.row_off + win.height))
            win = Window(c0, r0, c1 - c0, r1 - r0)
            log.info("  reading reference window %d x %d px from %s", win.width, win.height,
                     url.split("?")[0].split("/")[-1])
            data = src.read(1, window=win)
            tr = src.window_transform(win)
            crs = src.crs
    tmp = cache_tif.with_suffix(".part")
    with rasterio.open(tmp, "w", driver="GTiff", height=data.shape[0], width=data.shape[1], count=1,
                       dtype="uint8", crs=crs, transform=tr, compress="deflate", tiled=True,
                       blockxsize=512, blockysize=512) as dst:
        dst.write(data, 1)
    tmp.replace(cache_tif)


def _esri_href(cfg: dict, year: int, bounds_wgs84: tuple) -> str:
    """Signed URL of the Esri 10 m annual LULC product of `year` that covers the study area (Planetary Computer)."""
    ref = cfg["reference"]
    r = requests.post(ref["esri_stac_url"].rstrip("/") + "/search", timeout=90, json={
        "collections": [ref["esri_collection"]], "bbox": list(bounds_wgs84),
        "datetime": f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z", "limit": 5})
    r.raise_for_status()
    feats = r.json().get("features", [])
    if not feats:
        raise RuntimeError(f"No Esri 10 m LULC product found for {year}")
    tok = requests.get(ref["esri_sas_url"], timeout=60).json()["token"]
    href = feats[0]["assets"]["data"]["href"]
    return href + ("&" if "?" in href else "?") + tok


def _project_classes(cache_tif, grid: Grid, lut_map: dict, factor: int) -> np.ndarray:
    """Reference window -> project class codes on the analysis grid (255 = unusable / impure).

    The window is resampled (nearest) onto a `factor` x finer grid; an analysis pixel gets a class only if
    all factor x factor sub-pixels carry the same project class."""
    H, W = grid.shape
    lut = np.full(256, NODATA_CLASS, dtype=np.uint8)
    for k, v in lut_map.items():
        lut[k] = v
    with rasterio.open(cache_tif) as src:
        data = src.read(1)
        s_tr, s_crs = src.transform, src.crs
    sub = grid.res / factor
    t_sub = Affine(sub, 0, grid.x0, 0, -sub, grid.y0)
    dst = np.zeros((factor * H, factor * W), dtype=np.uint8)
    reproject(source=data, destination=dst, src_transform=s_tr, src_crs=s_crs, dst_transform=t_sub,
              dst_crs=grid.crs, resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
    cls = lut[dst]
    del dst, data
    blk = cls.reshape(H, factor, W, factor).transpose(0, 2, 1, 3).reshape(H, W, factor * factor)
    same = (blk == blk[..., :1]).all(axis=-1)
    return np.where(same, blk[..., 0], NODATA_CLASS).astype(np.uint8)


def _interior(lab: np.ndarray) -> np.ndarray:
    """Keep a label only if its whole 3 x 3 neighbourhood carries the same (valid) class."""
    mn = minimum_filter(lab, size=3, mode="nearest")
    mx = maximum_filter(lab, size=3, mode="nearest")
    return np.where((mn == mx) & (lab != NODATA_CLASS), lab, NODATA_CLASS).astype(np.uint8)


def build_reference_labels(cfg: dict, paths: Paths, grid: Grid, aoi_mask: np.ndarray, log,
                           progress_cb=None) -> dict:
    import pyproj

    ref = cfg["reference"]
    factor = int(round(grid.res / 10.0))
    if factor < 1 or abs(grid.res - 10.0 * factor) > 1e-6:
        raise ValueError(f"analysis resolution {grid.res} m must be a multiple of the 10 m reference resolution")
    tf = pyproj.Transformer.from_crs(grid.epsg, 4326, always_xy=True)
    x0, y0, x1, y1 = grid.bounds
    lons, lats = zip(*[tf.transform(x, y) for x, y in [(x0, y0), (x0, y1), (x1, y0), (x1, y1)]])
    bounds = (min(lons) - 0.001, min(lats) - 0.001, max(lons) + 0.001, max(lats) + 0.001)
    tiles = {tile_name(la, lo) for la in (bounds[1], bounds[3]) for lo in (bounds[0], bounds[2])}
    if len(tiles) != 1:
        raise NotImplementedError(f"Study area spans several WorldCover tiles: {tiles}")
    tile = tiles.pop()

    # ---- read every reference layer on the analysis grid -----------------------------------------------------
    layers: dict[str, np.ndarray] = {}
    wc_src = {
        "WorldCover 2020 (v100)": (ref["worldcover_2020_url"].format(tile=tile), paths.reference_dir / "worldcover_2020_v100" / "window.tif"),
        "WorldCover 2021 (v200)": (ref["worldcover_2021_url"].format(tile=tile), paths.reference_dir / "worldcover_2021_v200" / "window.tif"),
    }
    n_layers = len(wc_src) + (len(ref.get("esri_years", [])) if ref.get("esri_consensus") else 0)
    k = 0
    for name, (url, cache) in wc_src.items():
        if progress_cb:
            progress_cb(k / (n_layers + 1), f"{name}: reading study-area window")
        log.info("%s (%s)", name, tile)
        fetch_window(url, bounds, cache, log)
        layers[name] = _project_classes(cache, grid, WORLDCOVER_TO_CLASS, factor)
        k += 1
    if ref.get("esri_consensus"):
        # window in the product's own CRS (UTM 43N = analysis CRS) with a margin of a few pixels
        eb = (x0 - 200, y0 - 200, x1 + 200, y1 + 200)
        for yr in ref["esri_years"]:
            name = f"Esri LULC {yr}"
            if progress_cb:
                progress_cb(k / (n_layers + 1), f"{name}: reading study-area window")
            log.info("%s", name)
            cache = paths.reference_dir / f"esri_lulc_{yr}" / "window.tif"
            if not cache.exists():
                fetch_window(_esri_href(cfg, yr, bounds), eb, cache, log)
            layers[name] = _project_classes(cache, grid, ESRI_TO_CLASS, factor)
            k += 1

    pure = {n: np.where(aoi_mask, l, NODATA_CLASS).astype(np.uint8) for n, l in layers.items()}
    wc20, wc21 = pure["WorldCover 2020 (v100)"], pure["WorldCover 2021 (v200)"]
    stable_wc = np.where((wc20 == wc21) & (wc20 != NODATA_CLASS), wc20, NODATA_CLASS).astype(np.uint8)

    # ---- four-way consensus (+ per-class fallback to WorldCover only) -----------------------------------------
    esri = [pure[n] for n in pure if n.startswith("Esri")]
    if esri:
        agree = np.ones(stable_wc.shape, dtype=bool)
        for e in esri:
            agree &= (e == stable_wc)
        strict = np.where(agree, stable_wc, NODATA_CLASS).astype(np.uint8)
        esri_built = np.zeros(stable_wc.shape, dtype=bool)
        for e in esri:
            esri_built |= (e == 0)
    else:
        strict, esri_built = stable_wc.copy(), np.zeros(stable_wc.shape, dtype=bool)

    # Interior test: the whole 3 x 3 neighbourhood must carry the same *WorldCover-stable* class (no mixed boundary
    # pixels); the four-way consensus is required at the pixel itself.  (Applying the neighbourhood test to the
    # patchy consensus layer would discard almost all built-up pixels, whose neighbours are mixed roads / trees.)
    use_interior = bool(ref.get("interior_filter", True))
    interior_wc = _interior(stable_wc) if use_interior else stable_wc
    usable = np.where(interior_wc == strict, strict, NODATA_CLASS).astype(np.uint8)
    final_stable = strict.copy()
    min_px = int(ref.get("min_consensus_px", 3000))
    relaxed = {}
    for c in ref.get("relax_classes", []) if esri else []:
        n_have = int((usable == c).sum())
        if n_have >= min_px:
            continue
        cand = (stable_wc == c) & ~esri_built & (usable == NODATA_CLASS)
        final_stable[cand & (final_stable == NODATA_CLASS)] = c
        cand_int = cand & (interior_wc == c)
        if n_have + int(cand_int.sum()) >= min_px:
            usable[cand_int] = c
            mode = "interior" if use_interior else "pure pixels"
        else:                      # tiny classes (quarries, small tanks) have no 3 x 3 interior at this resolution
            usable[cand] = c
            mode = "pure pixels"
        relaxed[int(c)] = mode
        log.warning("class %d: only %d four-way-consensus px -> WorldCover 2020/2021 agreement used (%s, +%d px; Esri "
                    "built-up excluded)", c, n_have, mode, int((usable == c).sum()) - n_have)
    interior = usable
    if progress_cb:
        progress_cb(0.92, "saving reference labels")

    src_text = " + ".join(layers.keys())
    out = paths.reference_dir / "reference_labels.tif"
    write_raster(out, interior, grid, "uint8", NODATA_CLASS, descriptions=["reference_class"],
                 tags={"source": f"consensus of {src_text} (stable, pure, interior)", "tile": tile})
    write_raster(paths.intermediate / "worldcover_2021_classes.tif", wc21.astype(np.uint8), grid, "uint8",
                 NODATA_CLASS, descriptions=["worldcover_2021_project_class"])

    n_aoi = int(aoi_mask.sum())
    rows = {}
    for c in CLASS_IDS:
        rows[str(c)] = {
            "wc2021_pure_px": int((wc21 == c).sum()), "wc2020_pure_px": int((wc20 == c).sum()),
            "wc_stable_px": int((stable_wc == c).sum()),
            "consensus_px": int((strict == c).sum()),
            "stable_px": int((final_stable == c).sum()),           # used for the real-prevalence prior
            "interior_px": int((interior == c).sum()),
        }
        for n in pure:
            if n.startswith("Esri"):
                rows[str(c)][n.lower().replace(" ", "_") + "_pure_px"] = int((pure[n] == c).sum())
    areas = class_areas(np.where(aoi_mask, wc21, NODATA_CLASS), grid)
    both = (wc21 != NODATA_CLASS) & (wc20 != NODATA_CLASS)
    meta = {
        "tile": tile, "district_pixels": n_aoi, "study_area_pixels": n_aoi, "layers": list(layers.keys()),
        "agreement_2020_vs_2021_pct": float(100 * ((wc21 == wc20) & both).sum() / max(both.sum(), 1)),
        "consensus_relaxed_classes": {str(k): v for k, v in relaxed.items()},
        "classes": rows,
        "worldcover_2021_area_ha": {str(c): areas[c][1] for c in CLASS_IDS},
        "usable_reference_pct_of_district": float(100 * (interior != NODATA_CLASS).sum() / n_aoi),
        "usable_reference_pct_of_study_area": float(100 * (interior != NODATA_CLASS).sum() / n_aoi),
    }
    log.info("Reference labels from %s: %.1f %% of the study area usable; WorldCover 2020/2021 agreement %.1f %%",
             src_text, meta["usable_reference_pct_of_district"], meta["agreement_2020_vs_2021_pct"])
    for c in CLASS_IDS:
        r = rows[str(c)]
        log.info("  class %d: WC-stable %7d | 4-way consensus %7d | final stable %7d | interior (usable) %7d",
                 c, r["wc_stable_px"], r["consensus_px"], r["stable_px"], r["interior_px"])
    return meta
