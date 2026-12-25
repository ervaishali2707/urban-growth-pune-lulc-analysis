"""Verify that every required deliverable exists and contains valid data.

    python verify_outputs.py          -> prints a PASS/FAIL table, exit code 1 if anything fails
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
import rasterio

from lulc.config import CLASS_IDS, NODATA_CLASS, NODATA_FLOAT, Paths, load_config
from lulc.utils import Grid, class_areas

P = Paths()
cfg = load_config()
Y = cfg["years"]
CITY = cfg["project"]["city"]
grid = Grid.load(P.grid_json)
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = ""):
    results.append((name, bool(ok), detail))


def raster_info(path: Path):
    with rasterio.open(path) as s:
        return s.count, s.width, s.height, s.crs.to_string(), tuple(round(v, 6) for v in s.transform[:6]), s.dtypes[0]


def valid_fraction(path: Path, band: int, nodata) -> float:
    with rasterio.open(path) as s:
        a = s.read(band, out_shape=(s.height // 4, s.width // 4))
    return float((a != nodata).mean())


ref_sig = (grid.width, grid.height, f"EPSG:{grid.epsg}", tuple(round(v, 6) for v in grid.transform[:6]))

# ---- rasters on the common grid ------------------------------------------------------
tifs = {}
for y in Y:
    tifs[f"satellite_images/{P.slug}_{y}.tif"] = (P.composite(y), 6, "uint16", 0)
    tifs[f"preprocessed/preprocessed_{y}.tif"] = (P.preproc(y), 9, "float32", NODATA_FLOAT)
    for n in ("ndvi", "ndwi", "ndbi"):
        tifs[f"indices/{n}_{y}.tif"] = (P.index(n, y), 1, "float32", NODATA_FLOAT)
    tifs[f"classified_maps/lulc_{y}.tif"] = (P.lulc_tif(y), 1, "uint8", NODATA_CLASS)
tifs["change_detection/binary_change_map.tif"] = (P.change / "binary_change_map.tif", 1, "uint8", 255)
tifs["change_detection/transition_map.tif"] = (P.change / "transition_map.tif", 1, "uint8", 255)

for name, (path, bands, dtype, nodata) in tifs.items():
    if not path.exists():
        check(name, False, "missing")
        continue
    try:
        cnt, w, h, crs, tr, dt = raster_info(path)
        vf = valid_fraction(path, 1, nodata)
        same = (w, h, crs, tr) == ref_sig
        check(name, cnt == bands and dt == dtype and same and vf > 0.2,
              f"{bands} bands {dt} {w}x{h} same-grid={same} valid={100 * vf:.0f}% of bbox")
    except Exception as exc:  # unreadable file
        check(name, False, repr(exc))

# ---- ONE fixed study area / grid for both years ------------------------------------------------------
y0_, y1_ = Y[0], Y[-1]
if P.lulc_tif(y0_).exists() and P.lulc_tif(y1_).exists():
    with rasterio.open(P.lulc_tif(y0_)) as s0, rasterio.open(P.lulc_tif(y1_)) as s1:
        same_geo = (s0.crs == s1.crs and s0.transform == s1.transform and s0.width == s1.width and s0.height == s1.height
                    and tuple(s0.bounds) == tuple(s1.bounds))
        m0, m1 = s0.read(1) != NODATA_CLASS, s1.read(1) != NODATA_CLASS
        bnds = tuple(round(v, 1) for v in s0.bounds)
    check(f"lulc_{y0_} and lulc_{y1_}: identical CRS, transform, shape and extent", same_geo, f"bounds={bnds}")
    check(f"lulc_{y0_} and lulc_{y1_}: identical valid (study-area) mask", bool((m0 == m1).all()),
          f"{int(m0.sum()):,} vs {int(m1.sum()):,} classified pixels")
    meta_ = json.loads(P.meta_file.read_text(encoding="utf-8")) if P.meta_file.exists() else {}
    npx = meta_.get("boundary", {}).get("pixels_in_district")
    check("classified pixels = pixels inside the study-area boundary (both years)", npx == int(m0.sum()) == int(m1.sum()),
          f"boundary={npx}")
if P.boundary_geojson.exists():
    import geopandas as gpd
    bg = gpd.read_file(P.boundary_geojson)
    ua = float(bg.to_crs(f"EPSG:{grid.epsg}").geometry.union_all().area / 1e6)
    km2 = json.loads(P.meta_file.read_text(encoding="utf-8")).get("boundary", {}).get("area_km2_utm", 0) if P.meta_file.exists() else 0
    check("study-area boundary: one polygon file, area matches metadata", len(bg) == 1 and abs(ua - km2) < 0.5,
          f"{len(bg)} feature(s), {ua:.1f} km2 ({P.boundary_geojson.name})")
else:
    check("study-area boundary file", False, "missing")

# ---- value sanity ---------------------------------------------------------------------
for y in Y:
    p = P.lulc_tif(y)
    if p.exists():
        with rasterio.open(p) as s:
            a = s.read(1)
        present = sorted(int(v) for v in np.unique(a) if v != NODATA_CLASS)
        check(f"lulc_{y} classes", set(present) <= set(CLASS_IDS) and len(present) == 5, f"present={present}")
    for n in ("ndvi", "ndwi", "ndbi"):
        p = P.index(n, y)
        if p.exists():
            with rasterio.open(p) as s:
                a = s.read(1, out_shape=(s.height // 4, s.width // 4))
            v = a[a != NODATA_FLOAT]
            check(f"{n}_{y} range", v.size > 0 and v.min() >= -1.0001 and v.max() <= 1.0001,
                  f"min={v.min():.3f} max={v.max():.3f}" if v.size else "empty")

# ---- PNGs -----------------------------------------------------------------------------------
pngs = [P.lulc_png(y) for y in Y] + [P.change / "binary_change_map.png", P.change / "transition_map.png",
                                      P.accuracy / "confusion_matrix.png"]
pngs += [P.figures / n for n in ("area_comparison_bar.png", "area_share_pies.png", "net_change_bar.png",
                                  "gain_loss_bar.png", "transition_matrix_heatmap.png", "top_transitions_bar.png",
                                  "composites_side_by_side.png", "spectral_indices.png", "builtup_change.png",
                                  "landuse_classification_table.png")]
pngs += [P.change / "urban_expansion_map.png", P.satellite / f"{P.slug}_{Y[-1]}_rgb.png"]
for p in pngs:
    check(f"{p.relative_to(P.out).as_posix()}", p.exists() and p.stat().st_size > 20_000,
          f"{p.stat().st_size / 1e3:.0f} KB" if p.exists() else "missing")

# ---- CSV / JSON -----------------------------------------------------------------------------------
csvs = [P.stats / "area_statistics.csv", P.stats / "transition_matrix.csv", P.stats / "change_summary.csv",
        P.accuracy / "accuracy_metrics.csv", P.training / "training_samples.csv", P.training / "validation_samples.csv",
        P.stats / "urban_growth_summary.csv", P.stats / "builtup_by_distance_ring.csv"]
for p in csvs:
    ok = p.exists() and len(pd.read_csv(p)) > 0
    check(p.relative_to(P.out).as_posix(), ok, f"{len(pd.read_csv(p))} rows" if p.exists() else "missing")
check("models/random_forest_lulc.joblib", (P.models / "random_forest_lulc.joblib").exists())

# ---- numeric consistency ---------------------------------------------------------------------------------
if all(p.exists() for p in (P.stats / "area_statistics.csv", P.stats / "transition_details.csv")):
    a = pd.read_csv(P.stats / "area_statistics.csv")
    t = a[a["class"] == "TOTAL"].iloc[0]
    body = a[a["class"] != "TOTAL"]
    y0, y1 = Y[0], Y[-1]
    check("area totals equal in both years", abs(t[f"area_{y0}_ha"] - t[f"area_{y1}_ha"]) < 0.5,
          f"{t[f'area_{y0}_ha']:.1f} vs {t[f'area_{y1}_ha']:.1f} ha")
    check("net change sums to zero", abs(body["net_change_ha"].sum()) < 0.5, f"{body['net_change_ha'].sum():.3f} ha")
    check("gained - lost = net change per class",
          np.allclose(body["area_gained_ha"] - body["area_lost_ha"], body["net_change_ha"], atol=0.5))
    det = pd.read_csv(P.stats / "transition_details.csv")
    check("transition matrix covers all area", abs(det["area_ha"].sum() - t[f"area_{y0}_ha"]) < 1.0,
          f"{det['area_ha'].sum():.1f} ha")
    # independent recomputation of 2025 areas straight from the classified raster (pixels valid in both years)
    if P.lulc_tif(y0).exists() and P.lulc_tif(y1).exists():
        with rasterio.open(P.lulc_tif(y0)) as s0, rasterio.open(P.lulc_tif(y1)) as s1:
            a0, a1 = s0.read(1), s1.read(1)
        both = (a0 != NODATA_CLASS) & (a1 != NODATA_CLASS)
        ar = class_areas(np.where(both, a1, NODATA_CLASS), grid)
        ok = all(abs(ar[c][1] - body.loc[body["class_id"] == c, f"area_{y1}_ha"].iloc[0]) < 1.0 for c in CLASS_IDS)
        check(f"area_{y1} re-computed from raster matches CSV", ok)
        ch = int(((a0 != a1) & both).sum())
        with rasterio.open(P.change / "binary_change_map.tif") as s:
            b = s.read(1)
        check("binary change map pixels match class maps", ch == int((b == 1).sum()), f"{ch:,} changed pixels")

# ---- PDF ------------------------------------------------------------------------------------------------------------
pdf = P.report_pdf
if pdf.exists():
    try:
        import pymupdf
        doc = pymupdf.open(pdf)
        text = "\n".join(p.get_text() for p in doc)
        need = ["Abstract", "Introduction", "Problem statement", "Objectives", "Study area", "Satellite data source",
                "Methodology", "Pre-processing", "Spectral indices", "Random Forest classification", "Classified map",
                "Change-detection maps", "Transition matrix", "Area statistics", "Urban growth and built-up change",
                "Graphs and visualisations",
                "Accuracy assessment", "Results and discussion", "Limitations", "Conclusion", "References"]
        missing = [n for n in need if n not in text]
        n_img = sum(len(p.get_images()) for p in doc)
        check("report.pdf sections", not missing and len(doc) >= 10, f"{len(doc)} pages, {n_img} images, missing={missing}")
        check(f"report.pdf names {CITY} and the study-area boundary",
              CITY in text and cfg["project"]["study_area"] in text and "Metropolitan Region" in text)
        stale = [w for w in ("Raichur", "Karnataka") if w in text and w.lower() not in (CITY.lower(), cfg["project"]["state"].lower())]
        check("report.pdf has no stale study-area names", not stale, f"found={stale}")
    except ImportError:
        check("report.pdf", pdf.stat().st_size > 100_000, f"{pdf.stat().st_size / 1e6:.1f} MB (pymupdf not installed - content not inspected)")
else:
    check(f"reports/{pdf.name}", False, "missing")

# ---- no leftovers of a previous study area in generated text outputs -----------------------------------------------
stale_hits = []
for f_ in list(P.out.rglob("*.csv")) + list(P.out.rglob("*.json")) + [P.root / "config.yaml"]:
    try:
        txt = f_.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        continue
    if "raichur" in txt.lower() and CITY.lower() != "raichur":
        stale_hits.append(f_.name)
check("no 'Raichur' text left in generated CSV/JSON or config", not stale_hits, f"files={stale_hits[:5]}")

# ---- print --------------------------------------------------------------------------------------------------------------
w = max(len(r[0]) for r in results)
fails = 0
for name, ok, detail in results:
    print(f"{'PASS' if ok else 'FAIL'}  {name:<{w}}  {detail}")
    fails += (not ok)
print(f"\n{len(results) - fails}/{len(results)} checks passed")
sys.exit(1 if fails else 0)
