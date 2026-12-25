"""Step 11 - map PNGs (with legends), charts and web overlays for the dashboard."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from shapely.geometry import MultiPolygon, Polygon

from .config import (BAND_ORDER, CLASS_COLORS, CLASS_IDS, CLASS_NAMES, CLASS_SHORT, NODATA_CLASS,
                     NODATA_FLOAT, Paths, sensor_info)
from .utils import Grid

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
LULC_CMAP = ListedColormap([CLASS_COLORS[c] for c in CLASS_IDS])
STUDY = {"name": "study area", "sensor": "satellite", "res": 30, "slug": "study"}   # filled by make_all_figures


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _read(path, band=1, decimate: int = 1):
    with rasterio.open(path) as s:
        if decimate > 1:
            return s.read(band, out_shape=(s.height // decimate, s.width // decimate),
                          resampling=Resampling.nearest)
        return s.read(band)


def mode_downsample(arr: np.ndarray, f: int, classes: list[int]) -> np.ndarray:
    """Majority-vote downsampling for categorical rasters (keeps thin features better than nearest)."""
    if f <= 1:
        return arr
    H2, W2 = arr.shape[0] // f, arr.shape[1] // f
    a = arr[: H2 * f, : W2 * f].reshape(H2, f, W2, f)
    counts = np.stack([(a == c).sum(axis=(1, 3), dtype=np.int16) for c in classes], axis=0)
    out = np.array(classes, dtype=np.uint8)[counts.argmax(axis=0)]
    out[counts.sum(axis=0) < (f * f) / 2.0] = 255
    return out


def _outline_km(boundary_utm):
    polys = list(boundary_utm.geoms) if isinstance(boundary_utm, MultiPolygon) else [boundary_utm]
    for p in polys:
        if isinstance(p, Polygon):
            x, y = p.exterior.xy
            yield np.asarray(x) / 1000.0, np.asarray(y) / 1000.0


def _decorate(ax, grid: Grid, boundary_utm, extent_km):
    ax.set_xlim(extent_km[0], extent_km[1])
    ax.set_ylim(extent_km[2], extent_km[3])
    for x, y in _outline_km(boundary_utm):
        ax.plot(x, y, color="#222", lw=0.6)
    ax.set_aspect("equal")
    ax.set_xlabel("Easting (km, UTM 43N)", fontsize=8)
    ax.set_ylabel("Northing (km)", fontsize=8)
    ax.tick_params(labelsize=7)
    # scale bar + north arrow
    x0, x1, y0, y1 = extent_km
    bx, by = x0 + 0.04 * (x1 - x0), y0 + 0.05 * (y1 - y0)
    bar = max(b for b in (1, 2, 5, 10, 20, 50) if b <= 0.3 * (x1 - x0)) if (x1 - x0) >= 3.4 else 1
    ax.plot([bx, bx + bar], [by, by], color="k", lw=3, solid_capstyle="butt")
    ax.text(bx + bar / 2, by + 0.012 * (y1 - y0), f"{bar} km", ha="center", va="bottom", fontsize=7)
    nx, ny = x1 - 0.05 * (x1 - x0), y1 - 0.14 * (y1 - y0)
    ax.annotate("N", xy=(nx, ny + 0.09 * (y1 - y0)), xytext=(nx, ny), ha="center", fontsize=10, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2))


def _extent_km(grid: Grid):
    x0, y0, x1, y1 = grid.bounds
    return (x0 / 1000, x1 / 1000, y0 / 1000, y1 / 1000)


def _legend_items(areas: dict | None = None):
    items = []
    for c in CLASS_IDS:
        lab = CLASS_NAMES[c]
        if areas is not None:
            ha = areas[c]
            lab += f"  ({ha:,.0f} ha)"
        items.append(Patch(facecolor=CLASS_COLORS[c], edgecolor="#333", linewidth=0.4, label=lab))
    return items


# --------------------------------------------------------------------------
# LULC maps
# --------------------------------------------------------------------------
def render_lulc(paths: Paths, grid: Grid, boundary_utm, year: int, area_ha: dict, f: int = 2):
    arr = mode_downsample(_read(paths.lulc_tif(year)), f, CLASS_IDS)
    data = np.ma.masked_equal(arr, 255)
    cmap = LULC_CMAP.copy()
    cmap.set_bad(alpha=0)
    fig, ax = plt.subplots(figsize=(11, 9.2), dpi=200)
    ax.imshow(data, cmap=cmap, vmin=-0.5, vmax=4.5, interpolation="nearest",
              extent=_extent_km(grid), origin="upper")
    _decorate(ax, grid, boundary_utm, _extent_km(grid))
    ax.set_title(f"Land Use / Land Cover - {STUDY['name']}, {year}", fontsize=14, fontweight="bold")
    ax.legend(handles=_legend_items(area_ha), loc="lower right", fontsize=8, title="Class (area)",
              title_fontsize=9, frameon=True, framealpha=0.95)
    fig.text(0.01, 0.005, f"Random Forest on {STUDY['sensor']} (blue, green, red, NIR, SWIR-1, SWIR-2 + NDVI, NDWI, NDBI) | {STUDY['res']} m", fontsize=7,
             color="#555")
    fig.tight_layout()
    fig.savefig(paths.lulc_png(year), dpi=200)
    plt.close(fig)


def render_side_by_side(paths: Paths, grid: Grid, boundary_utm, years, areas, f: int = 3):
    fig, axes = plt.subplots(1, len(years), figsize=(7.2 * len(years), 7.6), dpi=170)
    for ax, y in zip(np.atleast_1d(axes), years):
        arr = mode_downsample(_read(paths.lulc_tif(y)), f, CLASS_IDS)
        cmap = LULC_CMAP.copy(); cmap.set_bad(alpha=0)
        ax.imshow(np.ma.masked_equal(arr, 255), cmap=cmap, vmin=-0.5, vmax=4.5, interpolation="nearest",
                  extent=_extent_km(grid))
        _decorate(ax, grid, boundary_utm, _extent_km(grid))
        ax.set_title(str(y), fontsize=14, fontweight="bold")
    fig.legend(handles=_legend_items(), loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.suptitle(f"LULC of {STUDY['name']} - side-by-side comparison", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(paths.classified / f"lulc_{years[0]}_vs_{years[-1]}_side_by_side.png", dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------
# change maps
# --------------------------------------------------------------------------
TRANSITION_PALETTE = ["#d95f02", "#7570b3", "#e7298a", "#66a61e", "#1b9e77", "#a6761d", "#e6ab02", "#386cb0",
                      "#fb9a99", "#00bcd4"]


def render_change_maps(paths: Paths, grid: Grid, boundary_utm, cfg, f: int = 2):
    y0, y1 = cfg["years"][0], cfg["years"][-1]
    det = pd.read_csv(paths.stats / "transition_details.csv")
    changed = det[det["type"] == "changed"].sort_values("area_ha", ascending=False)
    total_ha = det["area_ha"].sum()

    # ---- binary ---------------------------------------------------------------
    b = _read(paths.change / "binary_change_map.tif")
    b = mode_downsample(np.where(b == 255, 255, b).astype(np.uint8), f, [0, 1])
    cm = ListedColormap(["#e6e6e6", "#d7191c"]); cm.set_bad(alpha=0)
    ch_ha, un_ha = changed["area_ha"].sum(), det[det["type"] == "unchanged"]["area_ha"].sum()
    fig, ax = plt.subplots(figsize=(11, 9.2), dpi=200)
    ax.imshow(np.ma.masked_equal(b, 255), cmap=cm, vmin=-0.5, vmax=1.5, interpolation="nearest", extent=_extent_km(grid))
    _decorate(ax, grid, boundary_utm, _extent_km(grid))
    ax.set_title(f"Binary change map {y0} -> {y1} - {STUDY['name']}", fontsize=14, fontweight="bold")
    ax.legend(handles=[
        Patch(facecolor="#d7191c", label=f"Changed  {ch_ha:,.0f} ha ({100 * ch_ha / total_ha:.1f} %)"),
        Patch(facecolor="#e6e6e6", edgecolor="#999", label=f"Unchanged  {un_ha:,.0f} ha ({100 * un_ha / total_ha:.1f} %)")],
        loc="lower right", fontsize=9, frameon=True, framealpha=0.95)
    fig.tight_layout(); fig.savefig(paths.change / "binary_change_map.png", dpi=200); plt.close(fig)

    # ---- detailed transitions ----------------------------------------------------------
    top = changed.head(len(TRANSITION_PALETTE))
    t = _read(paths.change / "transition_map.tif")
    rgb = np.zeros(t.shape + (4,), dtype=np.uint8)
    valid = t != 255
    unchanged = valid & (t // 10 == t % 10)
    rgb[unchanged] = [230, 230, 230, 255]
    other = valid & ~unchanged
    rgb[other] = [60, 60, 60, 255]
    handles = []
    for k, r in enumerate(top.itertuples()):
        m = t == r.code
        rgb[m] = [int(v * 255) for v in to_rgb(TRANSITION_PALETTE[k])] + [255]
        handles.append(Patch(facecolor=TRANSITION_PALETTE[k], label=f"{r.transition}  {r.area_ha:,.0f} ha"))
    other_ha = changed["area_ha"].iloc[len(top):].sum()
    if other_ha > 0:
        handles.append(Patch(facecolor="#3c3c3c", label=f"Other transitions  {other_ha:,.0f} ha"))
    handles.append(Patch(facecolor="#e6e6e6", edgecolor="#999", label=f"Unchanged  {un_ha:,.0f} ha"))
    # decimate (nearest) for plotting; changed pixels are drawn on top by painting them in a 2nd pass
    small = rgb[::f, ::f]
    fig, ax = plt.subplots(figsize=(11, 9.2), dpi=200)
    ax.imshow(small, interpolation="nearest", extent=_extent_km(grid))
    _decorate(ax, grid, boundary_utm, _extent_km(grid))
    ax.set_title(f"Detailed LULC transition map {y0} -> {y1} - {STUDY['name']}", fontsize=14, fontweight="bold")
    ax.legend(handles=handles, loc="lower right", fontsize=7.5, title="Transition (area)", title_fontsize=8.5,
              frameon=True, framealpha=0.95)
    fig.tight_layout(); fig.savefig(paths.change / "transition_map.png", dpi=200); plt.close(fig)
    del rgb, t


# --------------------------------------------------------------------------
# satellite / index previews
# --------------------------------------------------------------------------
def _stretch(a, lo, hi):
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)


def render_composites(paths: Paths, grid: Grid, boundary_utm, cfg, aoi_mask, f: int = 3):
    years = cfg["years"]
    rgbs = {}
    for y in years:
        with rasterio.open(paths.composite(y)) as s:
            dn = s.read([3, 2, 1], out_shape=(3, s.height // f, s.width // f), resampling=Resampling.average)
        valid = (dn > 0).all(axis=0)
        img = np.zeros(dn.shape[1:] + (4,), dtype=np.float32)
        for i in range(3):
            v = dn[i][valid].astype(np.float32)
            lo, hi = np.percentile(v, [2, 98]) if v.size else (0, 1)
            img[..., i] = _stretch(dn[i].astype(np.float32), lo, hi) ** (1 / 1.15)
        img[..., 3] = valid
        rgbs[y] = img
        fig, ax = plt.subplots(figsize=(11, 9.2), dpi=170)
        ax.imshow(img, extent=_extent_km(grid), interpolation="bilinear")
        _decorate(ax, grid, boundary_utm, _extent_km(grid))
        ax.set_title(f"{STUDY['sensor']} median composite {y} (true colour: red-green-blue)", fontsize=13, fontweight="bold")
        fig.tight_layout(); fig.savefig(paths.satellite / f"{paths.slug}_{y}_rgb.png", dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1, len(years), figsize=(7.2 * len(years), 7), dpi=150)
    for ax, y in zip(np.atleast_1d(axes), years):
        ax.imshow(rgbs[y], extent=_extent_km(grid), interpolation="bilinear")
        _decorate(ax, grid, boundary_utm, _extent_km(grid))
        ax.set_title(f"{y}", fontsize=13, fontweight="bold")
    fig.suptitle(f"{STUDY['sensor']} median composites (true colour)", fontsize=14, fontweight="bold")
    fig.tight_layout(); fig.savefig(paths.figures / "composites_side_by_side.png", dpi=150); plt.close(fig)


INDEX_STYLE = {"NDVI": ("RdYlGn", -0.2, 0.8), "NDWI": ("BrBG", -0.6, 0.4), "NDBI": ("RdBu_r", -0.5, 0.3)}


def render_indices(paths: Paths, grid: Grid, boundary_utm, cfg, f: int = 3):
    years = cfg["years"]
    fig, axes = plt.subplots(len(years), 3, figsize=(17, 5.6 * len(years)), dpi=130)
    axes = np.atleast_2d(axes)
    for ri, y in enumerate(years):
        for ci, name in enumerate(["NDVI", "NDWI", "NDBI"]):
            a = _read(paths.index(name, y), decimate=f)
            m = np.ma.masked_equal(a, NODATA_FLOAT)
            cmap, vmin, vmax = INDEX_STYLE[name]
            cm = plt.get_cmap(cmap).copy(); cm.set_bad(alpha=0)
            ax = axes[ri, ci]
            im = ax.imshow(m, cmap=cm, vmin=vmin, vmax=vmax, extent=_extent_km(grid), interpolation="nearest")
            _decorate(ax, grid, boundary_utm, _extent_km(grid))
            ax.set_title(f"{name} {y}", fontsize=12, fontweight="bold")
            fig.colorbar(im, ax=ax, shrink=0.7, pad=0.01)
            # single-index PNG
            f2, a2 = plt.subplots(figsize=(8.5, 7), dpi=150)
            im2 = a2.imshow(m, cmap=cm, vmin=vmin, vmax=vmax, extent=_extent_km(grid), interpolation="nearest")
            _decorate(a2, grid, boundary_utm, _extent_km(grid))
            a2.set_title(f"{name} {y} - {STUDY['name']}", fontsize=12, fontweight="bold")
            f2.colorbar(im2, ax=a2, shrink=0.75)
            f2.tight_layout(); f2.savefig(paths.indices / f"{name.lower()}_{y}.png", dpi=150); plt.close(f2)
    fig.tight_layout()
    fig.savefig(paths.figures / "spectral_indices.png", dpi=130)
    plt.close(fig)


def render_obs_counts(paths: Paths, grid: Grid, boundary_utm, cfg, f: int = 3):
    years = cfg["years"]
    if not all(paths.obs_count(y).exists() for y in years):
        return  # e.g. composites built inside Google Earth Engine have no per-pixel observation counts
    fig, axes = plt.subplots(1, len(years), figsize=(7.2 * len(years), 6.8), dpi=130)
    for ax, y in zip(np.atleast_1d(axes), years):
        a = np.ma.masked_equal(_read(paths.obs_count(y), decimate=f), 0)
        im = ax.imshow(a, cmap="viridis", extent=_extent_km(grid), interpolation="nearest")
        _decorate(ax, grid, boundary_utm, _extent_km(grid))
        ax.set_title(f"Clear observations per pixel, {y}", fontsize=12, fontweight="bold")
        fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout(); fig.savefig(paths.figures / "valid_observation_counts.png", dpi=130); plt.close(fig)


# --------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------
def render_charts(paths: Paths, cfg):
    y0, y1 = cfg["years"][0], cfg["years"][-1]
    area = pd.read_csv(paths.stats / "area_statistics.csv")
    area = area[area["class"] != "TOTAL"].copy()
    area["class_id"] = area["class_id"].astype(int)
    col = [CLASS_COLORS[c] for c in area["class_id"]]
    short = [CLASS_SHORT[c] for c in area["class_id"]]
    A0, A1 = area[f"area_{y0}_ha"].values, area[f"area_{y1}_ha"].values

    # grouped bars
    fig, ax = plt.subplots(figsize=(9.5, 5.6), dpi=170)
    x = np.arange(len(short)); w = 0.38
    b0 = ax.bar(x - w / 2, A0, w, label=str(y0), color=col, edgecolor="#333", alpha=0.55)
    b1 = ax.bar(x + w / 2, A1, w, label=str(y1), color=col, edgecolor="#333")
    for rect, v in list(zip(b0, A0)) + list(zip(b1, A1)):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height(), f"{v:,.0f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, short); ax.set_ylabel("Area (hectares)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title(f"Land-cover area by class: {y0} (light) vs {y1} (solid)", fontweight="bold")
    ax.legend(handles=[Patch(facecolor="#bbb", edgecolor="#333", alpha=0.55, label=str(y0)),
                       Patch(facecolor="#888", edgecolor="#333", label=str(y1))])
    fig.tight_layout(); fig.savefig(paths.figures / "area_comparison_bar.png"); plt.close(fig)

    # pies
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), dpi=170)
    for ax, A, y in zip(axes, (A0, A1), (y0, y1)):
        wedges, _, autot = ax.pie(A, colors=col, autopct=lambda p: f"{p:.1f}%" if p > 1.2 else "", startangle=90,
                                  counterclock=False, wedgeprops=dict(edgecolor="white", linewidth=1), pctdistance=0.78)
        for t in autot: t.set_fontsize(8)
        ax.set_title(str(y), fontweight="bold")
    fig.legend(handles=_legend_items(), loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle(f"Share of study-area by land-cover class ({STUDY['name']})", fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95)); fig.savefig(paths.figures / "area_share_pies.png"); plt.close(fig)

    # net change
    net = area["net_change_ha"].values
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=170)
    bars = ax.barh(short, net, color=["#2e7d32" if v >= 0 else "#c62828" for v in net], edgecolor="#333")
    ax.axvline(0, color="k", lw=0.8)
    for r, v in zip(bars, net):
        ax.text(v, r.get_y() + r.get_height() / 2, f" {v:+,.0f} ha", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Net change (hectares)"); ax.set_title(f"Net land-cover change {y0} -> {y1}", fontweight="bold")
    lim = np.abs(net).max() * 1.35
    ax.set_xlim(-lim, lim)
    fig.tight_layout(); fig.savefig(paths.figures / "net_change_bar.png"); plt.close(fig)

    # gains vs losses
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=170)
    ax.bar(x - 0.2, area["area_gained_ha"], 0.4, color="#2e7d32", label="Gained")
    ax.bar(x + 0.2, -area["area_lost_ha"], 0.4, color="#c62828", label="Lost")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, short); ax.set_ylabel("Hectares")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{abs(v):,.0f}"))
    ax.set_title(f"Area gained vs lost by class ({y0} -> {y1})", fontweight="bold"); ax.legend()
    fig.tight_layout(); fig.savefig(paths.figures / "gain_loss_bar.png"); plt.close(fig)

    # transition heat-map (hectares)
    tm = pd.read_csv(paths.stats / "transition_details.csv")
    M = np.zeros((5, 5))
    for r in tm.itertuples():
        M[r.from_id, r.to_id] = r.area_ha
    fig, ax = plt.subplots(figsize=(8, 6.8), dpi=170)
    from matplotlib.colors import LogNorm
    Mp = np.where(M > 0, M, np.nan)
    im = ax.imshow(Mp, cmap="YlOrRd", norm=LogNorm(vmin=max(np.nanmin(Mp), 1), vmax=np.nanmax(Mp)))
    ax.set_xticks(range(5), [CLASS_SHORT[c] for c in CLASS_IDS], rotation=30, ha="right")
    ax.set_yticks(range(5), [CLASS_SHORT[c] for c in CLASS_IDS])
    ax.set_xlabel(f"To ({y1})"); ax.set_ylabel(f"From ({y0})")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{M[i, j]:,.0f}", ha="center", va="center", fontsize=8,
                    color="white" if (M[i, j] > 0 and M[i, j] > np.nanmax(Mp) / 20) else "#222",
                    fontweight="bold" if i == j else "normal")
    ax.set_title("Transition matrix (hectares, log colour scale)", fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8, label="ha (log)")
    fig.tight_layout(); fig.savefig(paths.figures / "transition_matrix_heatmap.png"); plt.close(fig)

    # top transitions
    top = tm[tm["type"] == "changed"].sort_values("area_ha", ascending=False).head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=170)
    ax.barh(top["transition"], top["area_ha"], color=[CLASS_COLORS[i] for i in top["to_id"]], edgecolor="#333")
    for yv, v in enumerate(top["area_ha"]):
        ax.text(v, yv, f" {v:,.0f} ha", va="center", fontsize=8)
    ax.set_xlabel("Area (hectares)"); ax.set_title(f"Ten largest class transitions {y0} -> {y1} (bar colour = new class)",
                                                    fontweight="bold", fontsize=11)
    ax.set_xlim(0, top["area_ha"].max() * 1.18)
    fig.tight_layout(); fig.savefig(paths.figures / "top_transitions_bar.png"); plt.close(fig)

    # feature importance
    imp = pd.read_csv(paths.models / "feature_importance.csv").iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=170)
    ax.barh(imp["feature"], imp["importance"], color="#3b6ea5")
    ax.set_xlabel("Mean decrease in impurity"); ax.set_title("Random Forest feature importance", fontweight="bold")
    fig.tight_layout(); fig.savefig(paths.figures / "feature_importance.png"); plt.close(fig)


# --------------------------------------------------------------------------
# web overlays for the Streamlit / Leaflet maps
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# urban growth: built-up change chart, urban-expansion map, area table
# --------------------------------------------------------------------------
BUILT = 0


def render_builtup(paths: Paths, grid: Grid, boundary_utm, cfg, f: int = 1):
    """Built-up area change chart (2 panels) + urban-expansion map (new / lost / persistent built-up)."""
    from .utils import pixel_area_ha_per_column
    y0, y1 = cfg["years"][0], cfg["years"][-1]
    a0, a1 = _read(paths.lulc_tif(y0)), _read(paths.lulc_tif(y1))
    both = (a0 != 255) & (a1 != 255)
    ha_col = pixel_area_ha_per_column(grid)[None, :]
    ha = lambda m: float((m * ha_col).sum())
    stable_b = both & (a0 == BUILT) & (a1 == BUILT)
    new_b = both & (a0 != BUILT) & (a1 == BUILT)
    lost_b = both & (a0 == BUILT) & (a1 != BUILT)
    total = ha(both)
    b0, b1 = ha(both & (a0 == BUILT)), ha(both & (a1 == BUILT))
    src = {c: ha(new_b & (a0 == c)) for c in CLASS_IDS if c != BUILT}
    dst = {c: ha(lost_b & (a1 == c)) for c in CLASS_IDS if c != BUILT}

    # ---- chart ---------------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), dpi=170, gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    bars = ax.bar([str(y0), str(y1)], [b0, b1], color=[CLASS_COLORS[BUILT]] * 2, edgecolor="#333", width=0.55,
                  alpha=1.0)
    bars[0].set_alpha(0.55)
    for r, v in zip(bars, (b0, b1)):
        ax.text(r.get_x() + r.get_width() / 2, v, f"{v:,.0f} ha\n({100 * v / total:.1f} % of area)", ha="center",
                va="bottom", fontsize=9)
    ax.set_ylim(0, max(b0, b1) * 1.22)
    ax.set_ylabel("Built-up area (hectares)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    growth = 100 * (b1 - b0) / b0 if b0 else float("nan")
    ax.set_title(f"Built-up area: {y0} -> {y1}\nnet {b1 - b0:+,.0f} ha ({growth:+.1f} %)", fontweight="bold")

    ax = axes[1]
    labels = [CLASS_SHORT[c] for c in src] + ["", ] + [CLASS_SHORT[c] for c in dst]
    vals = list(src.values()) + [0] + [-v for v in dst.values()]
    cols = [CLASS_COLORS[c] for c in src] + ["white"] + [CLASS_COLORS[c] for c in dst]
    yy = np.arange(len(vals))[::-1]
    ax.barh(yy, vals, color=cols, edgecolor="#333")
    ax.set_yticks(yy, labels)
    for y_, v in zip(yy, vals):
        if v:
            ax.text(v, y_, f" {abs(v):,.0f} ha " if v > 0 else f" {abs(v):,.0f} ha ", ha="left" if v > 0 else "right",
                    va="center", fontsize=8)
    ax.axvline(0, color="#333", lw=0.8)
    lim = max([abs(v) for v in vals] + [1]) * 1.28
    ax.set_xlim(-lim, lim)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{abs(v):,.0f}"))
    ax.set_xlabel("hectares   <- converted FROM built-up  |  converted TO built-up ->")
    ax.set_title(f"Where did the new built-up land come from?\ngained {ha(new_b):,.0f} ha, lost {ha(lost_b):,.0f} ha",
                 fontweight="bold")
    fig.suptitle(f"Built-up area change - {STUDY['name']}", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(paths.figures / "builtup_change.png"); plt.close(fig)

    # ---- urban-expansion map -----------------------------------------------------------------------
    rgb = np.zeros(a0.shape + (4,), np.uint8)
    rgb[both] = [236, 236, 236, 255]
    rgb[stable_b] = [110, 110, 110, 255]
    rgb[lost_b] = [31, 120, 180, 255]
    rgb[new_b] = [227, 26, 28, 255]
    fig, ax = plt.subplots(figsize=(11, 9.2), dpi=200)
    ax.imshow(rgb[::f, ::f], interpolation="nearest", extent=_extent_km(grid))
    _decorate(ax, grid, boundary_utm, _extent_km(grid))
    ax.set_title(f"Urban expansion {y0} -> {y1} - {STUDY['name']}", fontsize=14, fontweight="bold")
    ax.legend(handles=[
        Patch(facecolor="#e31a1c", label=f"New built-up ({y1})  {ha(new_b):,.0f} ha"),
        Patch(facecolor="#6e6e6e", label=f"Built-up in both years  {ha(stable_b):,.0f} ha"),
        Patch(facecolor="#1f78b4", label=f"Built-up {y0}, not built-up {y1}  {ha(lost_b):,.0f} ha"),
        Patch(facecolor="#ececec", edgecolor="#999", label="Other land")],
        loc="lower right", fontsize=8.5, frameon=True, framealpha=0.95)
    fig.tight_layout(); fig.savefig(paths.change / "urban_expansion_map.png", dpi=200); plt.close(fig)

    # ---- built-up change by distance from the centroid of the study area (concentric rings) ----------------
    ys_, xs_ = np.indices(a0.shape)
    tr = grid.transform
    dist_km = np.hypot(tr.c + (xs_ + 0.5) * tr.a - boundary_utm.centroid.x,
                       tr.f + (ys_ + 0.5) * tr.e - boundary_utm.centroid.y) / 1000.0
    edges = [0, 4, 8, 12, np.inf]
    rings = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = both & (dist_km >= lo) & (dist_km < hi)
        a_ha = ha(m)
        if a_ha <= 0:
            continue
        rings.append({"from_km": lo, "to_km": None if np.isinf(hi) else hi, "area_ha": a_ha,
                      "builtup_start_ha": ha(m & (a0 == BUILT)), "builtup_end_ha": ha(m & (a1 == BUILT)),
                      "new_builtup_ha": ha(m & new_b), "lost_builtup_ha": ha(m & lost_b)})
    del ys_, xs_, dist_km

    info = {"builtup_start_ha": b0, "builtup_end_ha": b1, "builtup_net_ha": b1 - b0, "builtup_growth_pct": growth,
            "builtup_share_start_pct": 100 * b0 / total, "builtup_share_end_pct": 100 * b1 / total,
            "new_builtup_ha": ha(new_b), "lost_builtup_ha": ha(lost_b), "stable_builtup_ha": ha(stable_b),
            "new_builtup_from_ha": {CLASS_NAMES[c]: v for c, v in src.items()},
            "lost_builtup_to_ha": {CLASS_NAMES[c]: v for c, v in dst.items()},
            "rings_from_centroid": rings}
    (paths.stats / "urban_growth_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if rings:
        pd.DataFrame(rings).to_csv(paths.stats / "builtup_by_distance_ring.csv", index=False)
    pd.DataFrame([{"metric": k, "value": v} for k, v in info.items() if not isinstance(v, (dict, list))]
                 + [{"metric": f"new built-up from {k}", "value": v} for k, v in info["new_builtup_from_ha"].items()]
                 + [{"metric": f"built-up lost to {k}", "value": v} for k, v in info["lost_builtup_to_ha"].items()]
                 ).to_csv(paths.stats / "urban_growth_summary.csv", index=False)
    del rgb, a0, a1
    return info


def render_area_table(paths: Paths, cfg):
    """Land-use classification table (pixels, area, share per year, change) as an image."""
    y0, y1 = cfg["years"][0], cfg["years"][-1]
    A = pd.read_csv(paths.stats / "area_statistics.csv")
    rows = []
    for _, d in A.iterrows():
        pct = d.get("pct_change_vs_start")
        net = float(d["net_change_ha"])
        rows.append([d["class"], f"{int(d[f'pixels_{y0}']):,}", f"{d[f'area_{y0}_ha']:,.0f}", f"{d[f'share_{y0}_pct']:.1f}",
                     f"{int(d[f'pixels_{y1}']):,}", f"{d[f'area_{y1}_ha']:,.0f}", f"{d[f'share_{y1}_pct']:.1f}",
                     f"{(0.0 if abs(net) < 0.5 else net):+,.0f}" if d["class"] != "TOTAL" else "0",
                     "" if pct is None or pd.isna(pct) else f"{pct:+.1f}"])
    fig, ax = plt.subplots(figsize=(13.5, 0.9 + 0.45 * (len(rows) + 1)), dpi=170)
    ax.axis("off")
    tb = ax.table(cellText=rows, loc="center", cellLoc="center",
                  colLabels=["Class", f"{y0} pixels", f"{y0} area (ha)", f"{y0} (%)", f"{y1} pixels", f"{y1} area (ha)",
                             f"{y1} (%)", "Net change (ha)", "Change (%)"])
    tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.5)
    for (i, j), cell in tb.get_celld().items():
        if i == 0:
            cell.set_facecolor("#2b4c7e"); cell.set_text_props(color="white", fontweight="bold")
        elif j == 0 and i <= len(CLASS_IDS):
            cell.set_facecolor(CLASS_COLORS[CLASS_IDS[i - 1]]); cell.set_text_props(
                color="white" if CLASS_IDS[i - 1] in (0, 1, 3, 4) else "black", fontweight="bold")
        elif i == len(rows):
            cell.set_text_props(fontweight="bold")
    ax.set_title(f"Land-use / land-cover classification table - {STUDY['name']}  (same study area and grid in both years)",
                 fontweight="bold", pad=8)
    fig.tight_layout(); fig.savefig(paths.figures / "landuse_classification_table.png"); plt.close(fig)


def _to_web(arr, grid: Grid, resampling, width_px: int = 2200, dtype=None, nodata=0):
    """Reproject an array on the analysis grid to EPSG:3857 (what Leaflet draws). Returns (arr, bounds_latlon)."""
    dst_crs = "EPSG:3857"
    left, bottom, right, top = transform_bounds(grid.crs, dst_crs, *grid.bounds, densify_pts=21)
    res = (right - left) / width_px
    W = width_px
    H = int(round((top - bottom) / res))
    tr = Affine(res, 0, left, 0, -res, top)
    arr = np.asarray(arr)
    multi = arr.ndim == 3
    out = np.full((arr.shape[0], H, W) if multi else (H, W), nodata, dtype=dtype or arr.dtype)
    reproject(arr, out, src_transform=grid.transform, src_crs=grid.crs, dst_transform=tr, dst_crs=dst_crs,
              resampling=resampling, src_nodata=nodata, dst_nodata=nodata)
    ll = transform_bounds(dst_crs, "EPSG:4326", left, bottom, right, top)
    bounds = [[ll[1], ll[0]], [ll[3], ll[2]]]
    return out, bounds


def _save_rgba(rgba: np.ndarray, path: Path):
    from PIL import Image
    Image.fromarray(rgba, "RGBA").save(path, optimize=True)


def make_web_overlays(paths: Paths, grid: Grid, cfg, log) -> dict:
    out_meta: dict[str, dict] = {}
    paths.web.mkdir(parents=True, exist_ok=True)
    years = cfg["years"]
    y0, y1 = years[0], years[-1]

    def put(name, rgba, bounds, label, kind):
        _save_rgba(rgba, paths.web / f"{name}.png")
        out_meta[name] = {"file": f"{name}.png", "bounds": bounds, "label": label, "kind": kind}

    # classified maps
    pal = np.array([[*[int(v * 255) for v in to_rgb(CLASS_COLORS[c])], 255] for c in CLASS_IDS], dtype=np.uint8)
    for y in years:
        a = _read(paths.lulc_tif(y))
        w, b = _to_web(a, grid, Resampling.nearest, nodata=255)
        rgba = np.zeros(w.shape + (4,), np.uint8)
        ok = w != 255
        rgba[ok] = pal[w[ok]]
        put(f"lulc_{y}", rgba, b, f"LULC {y}", "lulc")

    # change maps
    a = _read(paths.change / "binary_change_map.tif")
    w, b = _to_web(a, grid, Resampling.nearest, nodata=255)
    rgba = np.zeros(w.shape + (4,), np.uint8)
    rgba[w == 0] = [230, 230, 230, 150]
    rgba[w == 1] = [215, 25, 28, 255]
    put("binary_change", rgba, b, f"Changed / unchanged {y0}-{y1}", "change")

    det = pd.read_csv(paths.stats / "transition_details.csv")
    top = det[det["type"] == "changed"].sort_values("area_ha", ascending=False).head(len(TRANSITION_PALETTE))
    t = _read(paths.change / "transition_map.tif")
    w, b = _to_web(t, grid, Resampling.nearest, nodata=255)
    rgba = np.zeros(w.shape + (4,), np.uint8)
    ok = w != 255
    rgba[ok & (w // 10 == w % 10)] = [230, 230, 230, 120]
    rgba[ok & (w // 10 != w % 10)] = [60, 60, 60, 255]
    for k, r in enumerate(top.itertuples()):
        rgba[w == r.code] = [int(v * 255) for v in to_rgb(TRANSITION_PALETTE[k])] + [255]
    put("transition", rgba, b, f"Transitions {y0}-{y1}", "transition")
    out_meta["_transition_legend"] = [{"label": r.transition, "color": TRANSITION_PALETTE[k], "area_ha": r.area_ha}
                                      for k, r in enumerate(top.itertuples())]

    # urban expansion (built-up): new / persistent / lost
    a0, a1 = _read(paths.lulc_tif(y0)), _read(paths.lulc_tif(y1))
    code = np.full(a0.shape, 255, np.uint8)
    both = (a0 != 255) & (a1 != 255)
    code[both] = 0
    code[both & (a0 == BUILT) & (a1 == BUILT)] = 1
    code[both & (a0 != BUILT) & (a1 == BUILT)] = 2
    code[both & (a0 == BUILT) & (a1 != BUILT)] = 3
    w, b = _to_web(code, grid, Resampling.nearest, nodata=255)
    rgba = np.zeros(w.shape + (4,), np.uint8)
    rgba[w == 0] = [236, 236, 236, 70]
    rgba[w == 1] = [110, 110, 110, 235]
    rgba[w == 2] = [227, 26, 28, 255]
    rgba[w == 3] = [31, 120, 180, 255]
    put("urban_expansion", rgba, b, f"Urban expansion {y0}-{y1}", "urban")
    del a0, a1, code

    # true-colour composites
    for y in years:
        with rasterio.open(paths.composite(y)) as s:
            dn = s.read([3, 2, 1])
        valid = (dn > 0).all(axis=0)
        lo, hi = [], []
        for i in range(3):
            v = dn[i][valid][::7].astype(np.float32)
            l, h = np.percentile(v, [2, 98]); lo.append(l); hi.append(h)
        w, b = _to_web(dn, grid, Resampling.average, dtype=np.uint16, nodata=0)
        rgba = np.zeros(w.shape[1:] + (4,), np.uint8)
        for i in range(3):
            rgba[..., i] = (_stretch(w[i].astype(np.float32), lo[i], hi[i]) ** (1 / 1.15) * 255).astype(np.uint8)
        rgba[..., 3] = np.where((w > 0).all(axis=0), 255, 0)
        put(f"rgb_{y}", rgba, b, f"{STUDY['sensor']} true colour {y}", "rgb")
        del dn

    # indices
    for y in years:
        for name, (cmap_name, vmin, vmax) in INDEX_STYLE.items():
            a = _read(paths.index(name, y))
            a = np.where(a == NODATA_FLOAT, np.nan, a).astype(np.float32)
            w, b = _to_web(a, grid, Resampling.average, dtype=np.float32, nodata=np.nan)
            rgba = (plt.get_cmap(cmap_name)(np.clip((w - vmin) / (vmax - vmin), 0, 1)) * 255).astype(np.uint8)
            rgba[..., 3] = np.where(np.isfinite(w), 255, 0)
            put(f"{name.lower()}_{y}", rgba, b, f"{name} {y}", "index")
    (paths.web / "overlays.json").write_text(json.dumps(out_meta, indent=1), encoding="utf-8")
    log.info("Web overlays written: %d layers", len(out_meta))
    return out_meta


# --------------------------------------------------------------------------
def make_all_figures(cfg, paths: Paths, grid: Grid, boundary_gdf, aoi_mask, meta, log, progress_cb=None):
    boundary_utm = boundary_gdf.to_crs(f"EPSG:{grid.epsg}").union_all()
    years = cfg["years"]
    st = meta["statistics"]
    si = sensor_info(cfg)
    STUDY.update({"name": cfg["project"].get("study_area_short", cfg["project"].get("city", "study area")),
                  "sensor": si["short"], "res": si["res"], "slug": paths.slug})
    # plotting decimation: full resolution for small study areas, coarser for very large ones
    big = max(grid.shape)
    d1, d2, d3 = (1, 1, 1) if big <= 2500 else ((2, 2, 3) if big <= 9000 else (3, 3, 4))
    steps = ["LULC maps", "change maps", "urban growth", "composites", "indices", "observation counts", "charts",
             "web overlays"]

    def tick(i):
        if progress_cb:
            progress_cb(i / len(steps), f"figures: {steps[min(i, len(steps) - 1)]}")

    tick(0)
    for y, key in zip(years, ("area_start_ha", "area_end_ha")):
        render_lulc(paths, grid, boundary_utm, y, {int(k): v for k, v in st[key].items()}, f=d1)
    render_side_by_side(paths, grid, boundary_utm, years, st, f=d1)
    tick(1)
    render_change_maps(paths, grid, boundary_utm, cfg, f=d1)
    tick(2)
    meta["urban_growth"] = render_builtup(paths, grid, boundary_utm, cfg, f=d1)
    tick(3)
    render_composites(paths, grid, boundary_utm, cfg, aoi_mask, f=d3)
    tick(4)
    render_indices(paths, grid, boundary_utm, cfg, f=d3)
    tick(5)
    render_obs_counts(paths, grid, boundary_utm, cfg, f=d3)
    tick(6)
    render_charts(paths, cfg)
    render_area_table(paths, cfg)
    tick(7)
    make_web_overlays(paths, grid, cfg, log)
    log.info("All figures generated")
