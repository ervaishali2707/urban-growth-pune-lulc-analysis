"""Step 1 - obtain the study-area boundary (one fixed polygon for all years) and define the analysis grid."""
from __future__ import annotations

import io
import json
import math

import geopandas as gpd
import requests
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.validation import make_valid

from .config import Paths
from .utils import Grid

UA = {"User-Agent": "lulc-change-detection-student-project/1.0 (educational use)"}


def _from_osm(rel_id: int) -> gpd.GeoDataFrame:
    r = requests.get(
        "https://nominatim.openstreetmap.org/lookup",
        params={"osm_ids": f"R{rel_id}", "format": "geojson", "polygon_geojson": 1},
        headers=UA, timeout=60,
    )
    r.raise_for_status()
    gj = r.json()
    if not gj.get("features"):
        raise RuntimeError("Nominatim returned no boundary")
    gdf = gpd.GeoDataFrame.from_features(gj["features"], crs="EPSG:4326")
    return gdf


def _from_geoboundaries(name: str) -> gpd.GeoDataFrame:
    meta = requests.get("https://www.geoboundaries.org/api/current/gbOpen/IND/ADM2/", headers=UA, timeout=60).json()
    gdf = gpd.read_file(meta["gjDownloadURL"])
    sel = gdf[gdf["shapeName"].str.contains(name, case=False, na=False)]
    if sel.empty:
        raise RuntimeError(f"{name} not found in geoBoundaries IND ADM2")
    return sel.to_crs("EPSG:4326")


def _from_geojson_url(url: str) -> gpd.GeoDataFrame:
    r = requests.get(url, headers=UA, timeout=120)
    r.raise_for_status()
    gdf = gpd.read_file(io.StringIO(r.text))
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    return gdf.to_crs("EPSG:4326")


def fill_interior_holes(geom):
    """Drop all interior rings (enclaves such as cantonments); returns (geometry, number_of_holes, hole_area_fraction)."""
    parts = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
    holes = [Polygon(r) for p_ in parts for r in p_.interiors]
    filled = [Polygon(p_.exterior) for p_ in parts]
    out = filled[0] if len(filled) == 1 else MultiPolygon(filled)
    return out, len(holes), holes


def get_boundary(cfg: dict, paths: Paths, log) -> gpd.GeoDataFrame:
    """Return the study-area boundary (EPSG:4326). Downloads once, then reads the local copy."""
    if paths.boundary_geojson.exists():
        return gpd.read_file(paths.boundary_geojson)

    bcfg = cfg.get("boundary") or {}
    n_holes, hole_km2 = 0, 0.0
    if bcfg.get("type") == "geojson_url":
        gdf = _from_geojson_url(bcfg["url"])
        source = bcfg.get("source", bcfg["url"])
        geom = make_valid(gdf.union_all())
        if bcfg.get("fill_holes", False):
            import pyproj
            geom, n_holes, holes = fill_interior_holes(geom)
            to_utm = pyproj.Transformer.from_crs(4326, cfg["satellite"]["target_crs"], always_xy=True).transform
            from shapely.ops import transform as shp_transform
            hole_km2 = float(sum(shp_transform(to_utm, h).area for h in holes) / 1e6)
            log.info("Boundary: %d interior enclave(s) filled (%.2f km2)", n_holes, hole_km2)
    else:
        source = "OpenStreetMap (Nominatim, relation %s)" % cfg["project"]["osm_relation_id"]
        try:
            gdf = _from_osm(cfg["project"]["osm_relation_id"])
        except Exception as exc:  # fall back to geoBoundaries
            log.warning("OSM boundary failed (%s); trying geoBoundaries", exc)
            gdf = _from_geoboundaries(cfg["project"].get("district", cfg["project"]["city"]))
            source = "geoBoundaries gbOpen IND ADM2"
        geom = make_valid(gdf.union_all())

    out = gpd.GeoDataFrame(
        {"name": [cfg["project"].get("study_area", cfg["project"].get("city", "study area"))],
         "state": [cfg["project"]["state"]], "source": [source],
         "holes_filled": [n_holes], "holes_filled_km2": [round(hole_km2, 3)],
         "license": [(cfg.get("boundary") or {}).get("license", "")]},
        geometry=[geom], crs="EPSG:4326",
    )
    paths.boundary_dir.mkdir(parents=True, exist_ok=True)
    out.to_file(paths.boundary_geojson, driver="GeoJSON")
    area_km2 = out.to_crs(cfg["satellite"]["target_crs"]).area.iloc[0] / 1e6
    log.info("Boundary saved: %s (%.0f km2) source=%s", paths.boundary_geojson.name, area_km2, source)
    return out


def make_grid(cfg: dict, paths: Paths, boundary_wgs84: gpd.GeoDataFrame, log) -> tuple[Grid, object]:
    """Analysis grid = study-area bounding box in the target UTM CRS, snapped to the imagery pixel lattice."""
    crs = cfg["satellite"]["target_crs"]
    res = float(cfg["satellite"]["resolution"])
    utm = boundary_wgs84.to_crs(crs)
    geom_utm = utm.union_all()
    minx, miny, maxx, maxy = geom_utm.bounds
    # snap outward to the pixel lattice of the imagery (multiples of the resolution plus the sensor's offset;
    # Landsat scenes in UTM have their pixel corners 15 m off the 30 m multiples) -> no resampling is needed
    ax, ay = cfg["satellite"].get("grid_anchor_m", [0, 0])
    x0 = math.floor((minx - ax) / res) * res + ax - res
    y1 = math.ceil((maxy - ay) / res) * res + ay + res
    x1 = math.ceil((maxx - ax) / res) * res + ax + res
    y0 = math.floor((miny - ay) / res) * res + ay - res
    grid = Grid(epsg=int(crs.split(":")[1]), x0=x0, y0=y1, res=res,
                width=int(round((x1 - x0) / res)), height=int(round((y1 - y0) / res)))
    paths.cache.mkdir(parents=True, exist_ok=True)
    grid.save(paths.grid_json)
    log.info("Analysis grid: %s, %d x %d px @ %.0f m (bounds %s)", crs, grid.width, grid.height, res,
             tuple(round(b) for b in grid.bounds))
    return grid, geom_utm


def boundary_summary(cfg: dict, boundary_wgs84: gpd.GeoDataFrame) -> dict:
    utm = boundary_wgs84.to_crs(cfg["satellite"]["target_crs"])
    b = boundary_wgs84.total_bounds
    c = boundary_wgs84.union_all().centroid
    return {
        "area_km2_utm": float(utm.area.sum() / 1e6),
        "bounds_wgs84": [float(v) for v in b],
        "centroid_lon": float(c.x), "centroid_lat": float(c.y),
        "source": str(boundary_wgs84["source"].iloc[0]) if "source" in boundary_wgs84 else "n/a",
        "holes_filled": int(boundary_wgs84["holes_filled"].iloc[0]) if "holes_filled" in boundary_wgs84 else 0,
        "holes_filled_km2": float(boundary_wgs84["holes_filled_km2"].iloc[0]) if "holes_filled_km2" in boundary_wgs84 else 0.0,
        "license": str(boundary_wgs84["license"].iloc[0]) if "license" in boundary_wgs84 else "",
    }
