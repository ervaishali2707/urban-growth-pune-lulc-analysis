"""End-to-end orchestration of the LULC change-detection workflow."""
from __future__ import annotations

import json
import time
import traceback
from functools import cached_property
from pathlib import Path

import geopandas as gpd
import numpy as np

from .config import BAND_ORDER, Paths, load_config, sensor_info
from .utils import Grid, Progress, district_mask, get_logger, now_iso


class Ctx:
    """Shared state for all stages (lazy-loaded so each stage can run on its own)."""

    def __init__(self, cfg: dict, paths: Paths, log, progress: Progress):
        self.cfg, self.paths, self.log, self.progress = cfg, paths, log, progress
        self.years = cfg["years"]
        self._meta = None

    # ---- run metadata ---------------------------------------------------
    @property
    def meta(self) -> dict:
        if self._meta is None:
            f = self.paths.meta_file
            self._meta = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        return self._meta

    def save_meta(self) -> None:
        self.meta["updated"] = now_iso()
        self.paths.meta_file.write_text(json.dumps(self.meta, indent=2, default=str), encoding="utf-8")

    # ---- spatial context --------------------------------------------------
    @cached_property
    def boundary(self) -> gpd.GeoDataFrame:
        from .boundary import get_boundary
        return get_boundary(self.cfg, self.paths, self.log)

    @cached_property
    def grid(self) -> Grid:
        if self.paths.grid_json.exists():
            return Grid.load(self.paths.grid_json)
        from .boundary import make_grid
        return make_grid(self.cfg, self.paths, self.boundary, self.log)[0]

    @cached_property
    def aoi_utm(self):
        return self.boundary.to_crs(f"EPSG:{self.grid.epsg}").union_all()

    @cached_property
    def aoi_mask(self) -> np.ndarray:
        return district_mask(self.grid, self.aoi_utm)


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def stage_boundary(ctx: Ctx) -> None:
    from .boundary import boundary_summary, make_grid
    gdf = ctx.boundary
    grid, _ = make_grid(ctx.cfg, ctx.paths, gdf, ctx.log)
    ctx.__dict__["grid"] = grid
    ctx.__dict__.pop("aoi_utm", None)
    ctx.__dict__.pop("aoi_mask", None)
    summ = boundary_summary(ctx.cfg, gdf)
    summ["pixels_in_district"] = int(ctx.aoi_mask.sum())
    summ["grid"] = {"epsg": grid.epsg, "res_m": grid.res, "width": grid.width, "height": grid.height,
                    "bounds_utm": list(grid.bounds)}
    ctx.meta["boundary"] = summ
    ctx.log.info("Study-area size %.1f km2 (%d pixels at %.0f m)", summ["area_km2_utm"],
                 summ["pixels_in_district"], grid.res)


def stage_acquire(ctx: Ctx) -> None:
    from . import acquisition_gee as gee
    from . import acquisition_landsat as lsat
    from . import acquisition_stac as stac
    import pandas as pd

    cfg, paths, log = ctx.cfg, ctx.paths, ctx.log
    backend = cfg["satellite"]["backend"].lower()
    acq = ctx.meta.setdefault("acquisition", {})
    n_years = len(ctx.years)

    use_gee = backend in ("gee", "auto")
    if use_gee:
        try:
            gee.init_ee(cfg)
            log.info("Google Earth Engine initialised - using COPERNICUS/S2_SR_HARMONIZED")
        except gee.EarthEngineUnavailable as exc:
            if backend == "gee":
                raise
            log.warning("Earth Engine not available -> falling back to STAC backend.\n%s", exc)
            use_gee = False

    for yi, year in enumerate(ctx.years):
        base = yi / n_years
        cb = lambda f, base=base: ctx.progress.update(base + f / n_years, f"{sensor_info(cfg)['short']} {year}: downloading scenes")
        if use_gee:
            info = gee.acquire_year_gee(cfg, paths, ctx.grid, ctx.boundary, year, log)
            pd.DataFrame([{"year": year, "source": cfg["satellite"]["gee_collection"],
                           "n_scenes": info["n_scenes"], **cfg["periods"][year]}]).to_csv(
                paths.intermediate / f"scene_catalog_{year}.csv", index=False)
            acq[str(year)] = {**info, "collection": cfg["satellite"]["gee_collection"],
                              "window": cfg["periods"][year], "n_scenes_found": info["n_scenes"],
                              "n_scenes_used": info["n_scenes"], "tiles": [], "baselines": []}
            continue

        if backend == "landsat":
            items = lsat.search_scenes(cfg, year, ctx.boundary, log)
            if not items:
                raise RuntimeError(f"No Landsat 8/9 scenes found for {year}")
            df = lsat.catalog_frame(items, year)
            files = lsat.fetch_all(items, ctx.grid, ctx.aoi_utm, cfg, paths, year, log, progress_cb=cb)
            if not files:
                raise RuntimeError(f"No usable Landsat scenes downloaded for {year}")
            used = {p.stem for p in files}
            df["used"] = df["scene_id"].isin(used)
            rad = {p.stem: lsat.scene_radiometry(p) for p in files}
            for col in ("swir2_p1_refl", "radiometry_ok"):
                df[col] = df["scene_id"].map(lambda sid, col=col: rad[sid][col] if sid in rad else None)
            df.to_csv(paths.intermediate / f"scene_catalog_{year}.csv", index=False)
            (paths.intermediate / f"usable_scenes_{year}.json").write_text(
                json.dumps([str(p) for p in files], indent=1), encoding="utf-8")
            u = df[df["used"]]
            dts = sorted(u["datetime_utc"])
            acq[str(year)] = {
                "backend": "landsat", "collection": cfg["satellite"]["landsat_collection"],
                "source": sensor_info(cfg)["source"], "product": sensor_info(cfg)["product"],
                "window": cfg["periods"][year], "n_scenes_found": len(items), "n_scenes_used": len(files),
                "first_scene": dts[0], "last_scene": dts[-1],
                "tiles": sorted(u["wrs_path_row"].unique().tolist()),
                "baselines": sorted(u["correction_level"].dropna().unique().tolist()),
                "platforms": u["platform"].value_counts().to_dict(),
                "mean_scene_cloud_pct": float(u["cloud_cover_pct"].mean()),
                "radiometry_checks_passed": int((u["radiometry_ok"].astype(str) == "True").sum()),
            }
            continue

        items = stac.search_scenes(cfg, year, ctx.boundary, log)
        if not items:
            raise RuntimeError(f"No Sentinel-2 scenes found for {year}")
        df = stac.catalog_frame(items, year)
        # (the catalogue CSV doubles as the "stage finished" marker, so it is written only after downloading)
        files = stac.fetch_all(items, ctx.grid, ctx.aoi_utm, cfg, paths, year, log, progress_cb=cb)
        if not files:
            raise RuntimeError(f"No usable scenes downloaded for {year}")
        used = {p.stem for p in files}
        df["used"] = df["scene_id"].isin(used)
        rad = {p.stem: stac.scene_radiometry(p) for p in files}
        for col in ("offset_declared_dn", "offset_applied_dn", "swir22_p1_dn"):
            df[col] = df["scene_id"].map(lambda sid, col=col: rad[sid][col] if sid in rad else float("nan"))
        df.to_csv(paths.intermediate / f"scene_catalog_{year}.csv", index=False)
        (paths.intermediate / f"usable_scenes_{year}.json").write_text(
            json.dumps([str(p) for p in files], indent=1), encoding="utf-8")
        dts = sorted(df.loc[df["used"], "datetime_utc"])
        acq[str(year)] = {
            "backend": "stac", "collection": cfg["satellite"]["stac_collection"],
            "source": "Earth Search (Element 84) - ESA Sentinel-2 L2A COGs",
            "window": cfg["periods"][year], "n_scenes_found": len(items), "n_scenes_used": len(files),
            "first_scene": dts[0], "last_scene": dts[-1],
            "tiles": sorted(df.loc[df["used"], "mgrs_tile"].unique().tolist()),
            "baselines": sorted(df.loc[df["used"], "processing_baseline"].dropna().unique().tolist()),
            "mean_scene_cloud_pct": float(df.loc[df["used"], "cloud_cover_pct"].mean()),
        }
    acq["backend_used"] = "gee" if use_gee else ("landsat" if backend == "landsat" else "stac")


def stage_composite(ctx: Ctx) -> None:
    from .composite import build_composite
    acq = ctx.meta.get("acquisition", {})
    comp_stats = ctx.meta.setdefault("composite", {})
    for yi, year in enumerate(ctx.years):
        if acq.get("backend_used") == "gee":
            ctx.log.info("[%d] composite produced by Earth Engine - skipped local compositing", year)
            continue
        files = [Path(p) for p in json.loads(
            (ctx.paths.intermediate / f"usable_scenes_{year}.json").read_text(encoding="utf-8"))]
        tags = {"year": year, "bands": ",".join(BAND_ORDER), "sensor": sensor_info(ctx.cfg)["long"],
                "scale": "surface reflectance x 10000",
                "nodata": 0, "window": f"{ctx.cfg['periods'][year]['start']}..{ctx.cfg['periods'][year]['end']}",
                "composite": "per-pixel median of cloud-masked scenes", "n_scenes": len(files)}
        cb = lambda f, yi=yi: ctx.progress.update((yi + f) / len(ctx.years), f"Compositing {year}")
        comp_stats[str(year)] = build_composite(files, ctx.grid, ctx.aoi_mask, ctx.paths.composite(year),
                                                ctx.paths.obs_count(year), year, tags, ctx.log, cb)


def stage_preprocess(ctx: Ctx) -> None:
    from .preprocessing import run_preprocessing
    pre = ctx.meta.setdefault("preprocessing", {})
    for yi, year in enumerate(ctx.years):
        ctx.progress.update(yi / len(ctx.years), f"Indices & feature stack {year}")
        pre[str(year)] = run_preprocessing(ctx.paths, ctx.grid, ctx.aoi_mask, year, ctx.log)


def stage_reference(ctx: Ctx) -> None:
    from .reference import build_reference_labels
    ctx.meta["reference"] = build_reference_labels(ctx.cfg, ctx.paths, ctx.grid, ctx.aoi_mask, ctx.log,
                                                   ctx.progress.update)


def stage_train(ctx: Ctx) -> None:
    from .training import train_model
    ctx.meta["training"] = train_model(ctx.cfg, ctx.paths, ctx.grid, ctx.aoi_mask, ctx.log, ctx.progress.update)


def stage_classify(ctx: Ctx) -> None:
    from .classify import classify_year
    res = ctx.meta.setdefault("classification", {})
    for yi, year in enumerate(ctx.years):
        cb = lambda f, yi=yi, year=year: ctx.progress.update((yi + f) / len(ctx.years), f"Classifying {year}")
        res[str(year)] = classify_year(ctx.cfg, ctx.paths, ctx.grid, year, ctx.log, cb)


def stage_change(ctx: Ctx) -> None:
    from .change_detection import run_change_detection
    ctx.meta["change"] = run_change_detection(ctx.cfg, ctx.paths, ctx.grid, ctx.log)


def stage_statistics(ctx: Ctx) -> None:
    from .statistics import run_statistics
    ctx.meta["statistics"] = run_statistics(ctx.cfg, ctx.paths, ctx.grid, ctx.log)


def stage_accuracy(ctx: Ctx) -> None:
    from .accuracy import run_accuracy
    ctx.meta["accuracy"] = run_accuracy(ctx.cfg, ctx.paths, ctx.grid, ctx.log, ctx.progress.update)


def stage_figures(ctx: Ctx) -> None:
    from .visualization import make_all_figures
    make_all_figures(ctx.cfg, ctx.paths, ctx.grid, ctx.boundary, ctx.aoi_mask, ctx.meta, ctx.log,
                     ctx.progress.update)


def stage_report(ctx: Ctx) -> None:
    from .report import build_report
    ctx.save_meta()
    build_report(ctx.cfg, ctx.paths, ctx.meta, ctx.log)


def _outs(paths: Paths, years):
    P = paths
    return {
        "boundary": [P.boundary_geojson, P.grid_json],
        "acquire": [P.intermediate / f"scene_catalog_{y}.csv" for y in years],
        "composite": [P.composite(y) for y in years],
        "preprocess": [P.preproc(y) for y in years] + [P.index(n, y) for y in years for n in ("ndvi", "ndwi", "ndbi")],
        "reference": [P.reference_dir / "reference_labels.tif"],
        "train": [P.models / "random_forest_lulc.joblib", P.training / "training_samples.csv",
                  P.training / "validation_samples.csv"],
        "classify": [P.lulc_tif(y) for y in years] + [P.lulc_png(y) for y in years][:0],
        "change": [P.change / "binary_change_map.tif", P.change / "transition_map.tif"],
        "statistics": [P.stats / "area_statistics.csv", P.stats / "transition_matrix.csv",
                       P.stats / "change_summary.csv"],
        "accuracy": [P.accuracy / "confusion_matrix.png", P.accuracy / "accuracy_metrics.csv"],
        "figures": [P.lulc_png(y) for y in years] + [P.change / "binary_change_map.png",
                                                      P.change / "transition_map.png"],
        "report": [P.report_pdf],
    }


STAGES = [
    ("boundary", "Study-area boundary & analysis grid", stage_boundary),
    ("acquire", "Satellite scene search, download & cloud masking", stage_acquire),
    ("composite", "Median composites (clip & align)", stage_composite),
    ("preprocess", "Spectral indices & feature stacks", stage_preprocess),
    ("reference", "Reference labels (WorldCover + Esri LULC consensus)", stage_reference),
    ("train", "Training / validation samples & Random Forest", stage_train),
    ("classify", "LULC classification (both years)", stage_classify),
    ("change", "Change detection", stage_change),
    ("statistics", "Area statistics & transition matrix", stage_statistics),
    ("accuracy", "Accuracy assessment", stage_accuracy),
    ("figures", "Maps, charts & web overlays", stage_figures),
    ("report", "PDF report", stage_report),
]
STAGE_KEYS = [s[0] for s in STAGES]


def run_pipeline(config_path=None, force: bool = False, only: list[str] | None = None,
                 start_from: str | None = None, backend: str | None = None,
                 resolution: float | None = None, force_stages: list[str] | None = None) -> bool:
    cfg = load_config(config_path)
    if backend:
        cfg["satellite"]["backend"] = backend
    if resolution:
        cfg["satellite"]["resolution"] = float(resolution)
    paths = Paths()
    paths.make_all()
    log = get_logger(paths)

    selected = STAGE_KEYS
    if only:
        selected = [k for k in STAGE_KEYS if k in only]
    elif start_from:
        selected = STAGE_KEYS[STAGE_KEYS.index(start_from):]
    forced = set(force_stages or [])
    progress = Progress(paths.status_file, [(k, t) for k, t, _ in STAGES if k in selected])
    ctx = Ctx(cfg, paths, log, progress)
    if "run_started" not in ctx.meta or force:
        ctx.meta["run_started"] = now_iso()
    outs = _outs(paths, ctx.years)
    invalidated = force or bool(start_from)   # --from X recomputes X and everything after it
    t_all = time.time()
    log.info("=== LULC pipeline start | stages: %s | backend=%s | res=%s m ===", selected,
             cfg["satellite"]["backend"], cfg["satellite"]["resolution"])
    try:
        for key, title, fn in STAGES:
            if key not in selected:
                continue
            done = all(Path(p).exists() for p in outs[key])
            if done and not invalidated and key not in forced:
                log.info("--- [%s] already complete -> skipped", key)
                progress.start(key, title)
                progress.finish(key, skipped=True)
                continue
            log.info("--- [%s] %s", key, title)
            progress.start(key, title)
            t0 = time.time()
            try:
                fn(ctx)
            except Exception as exc:
                log.error("Stage %s FAILED: %s\n%s", key, exc, traceback.format_exc())
                progress.fail(key, f"{key}: {exc}")
                ctx.save_meta()
                return False
            progress.finish(key)
            invalidated = True          # a stage really ran -> everything downstream must be refreshed
            ctx.save_meta()
            log.info("--- [%s] done in %.1f s", key, time.time() - t0)
        ctx.meta["run_finished"] = now_iso()
        ctx.meta["total_seconds"] = round(time.time() - t_all, 1)
        ctx.save_meta()
        progress.complete()
        log.info("=== pipeline finished in %.1f min ===", (time.time() - t_all) / 60)
        return True
    except KeyboardInterrupt:
        progress.fail(key, "interrupted")
        raise
