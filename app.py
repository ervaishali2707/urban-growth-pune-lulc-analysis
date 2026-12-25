"""Streamlit dashboard - LULC change detection and urban growth analysis (study area and years from config.yaml).

Run:  .venv\\Scripts\\python -m streamlit run app.py
Shows the *generated* results in outputs/ (nothing is simulated). The sidebar button re-runs the pipeline.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from folium.plugins import DualMap, Fullscreen, MeasureControl, MiniMap

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from lulc.config import CLASS_COLORS, CLASS_IDS, CLASS_NAMES, CLASS_SHORT, Paths, load_config, sensor_info  # noqa: E402

import os  # noqa: E402

# LULC_OUTPUT_ROOT (optional) lets the dashboard display another project folder, e.g. for testing.
P = Paths(Path(os.environ["LULC_OUTPUT_ROOT"]) if os.environ.get("LULC_OUTPUT_ROOT") else ROOT)
CFG = load_config()
Y0, Y1 = CFG["years"][0], CFG["years"][-1]
PRJ = CFG["project"]
CITY, STATE, SLUG = PRJ["city"], PRJ["state"], PRJ.get("slug", "study")
AREA_NAME = PRJ.get("study_area", CITY)
SEN = sensor_info(CFG)
RES = SEN["res"]
SEASON = {"01": "Jan", "02": "Feb", "03": "Mar", "04": "Apr", "05": "May", "06": "Jun", "07": "Jul", "08": "Aug",
          "09": "Sep", "10": "Oct", "11": "Nov", "12": "Dec"}
SEASON_TXT = f"{SEASON[CFG['periods'][Y0]['start'][5:7]]}–{SEASON[CFG['periods'][Y0]['end'][5:7]]}"
PAGES = ["Home", "Study Area", "Satellite Images", "Preprocessing", "LULC Classification", "Change Detection",
         "Statistical Analysis", "Accuracy Assessment", "Downloads"]

st.set_page_config(page_title=f"{CITY} LULC Change Detection", page_icon="🛰️", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.4rem; max-width: 1400px;}
.hero {background: linear-gradient(120deg,#14365d 0%,#1f6f8b 60%,#3aa17e 100%); padding: 1.4rem 1.8rem;
       border-radius: 14px; color: #fff; margin-bottom: 1rem;}
.hero h1 {color:#fff; margin:0; font-size:1.9rem;} .hero p {margin:.3rem 0 0 0; opacity:.92;}
.chip {display:inline-block; margin:2px 10px 2px 0; font-size:.85rem;}
.chip i {display:inline-block; width:14px; height:14px; border-radius:3px; margin-right:6px; vertical-align:-2px;
         border:1px solid #0003;}
div[data-testid="stMetric"] {background: #f3f6fa; border-radius: 10px; padding: 10px 14px; border:1px solid #e1e7ef;}
@media (prefers-color-scheme: dark) {div[data-testid="stMetric"] {background:#1b2430; border-color:#2b3646;}}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# data loading
# --------------------------------------------------------------------------
def exists(*p: Path) -> bool:
    return all(Path(x).exists() for x in p)


@st.cache_data(show_spinner=False)
def load_csv(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def csv(path: Path) -> pd.DataFrame:
    return load_csv(str(path), path.stat().st_mtime)


@st.cache_data(show_spinner=False)
def load_json(path: str, mtime: float):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def jload(path: Path):
    return load_json(str(path), path.stat().st_mtime) if path.exists() else {}


def results_ready() -> bool:
    return exists(P.stats / "area_statistics.csv", P.stats / "transition_details.csv", P.lulc_png(Y0),
                  P.lulc_png(Y1), P.web / "overlays.json", P.accuracy / "accuracy_metrics.csv")


def chips(items):
    return "".join(f"<span class='chip'><i style='background:{c}'></i>{n}</span>" for n, c in items)


def class_chips():
    return chips([(CLASS_NAMES[c], CLASS_COLORS[c]) for c in CLASS_IDS])


def fmt(v, d=0):
    return f"{v:,.{d}f}"


# --------------------------------------------------------------------------
# maps
# --------------------------------------------------------------------------
def _boundary():
    return json.loads(P.boundary_geojson.read_text(encoding="utf-8"))


def _center():
    b = jload(P.meta_file).get("boundary", {})
    return [b.get("centroid_lat", 18.52), b.get("centroid_lon", 73.86)]


def _zoom() -> int:
    """Initial web-map zoom: city-sized study areas need a closer view than district-sized ones."""
    a = jload(P.meta_file).get("boundary", {}).get("area_km2_utm", 5000)
    return 11 if a < 1500 else 9


ESRI = ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}")


def _tiles(m):
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    folium.TileLayer(ESRI, attr="Esri World Imagery", name="Esri satellite").add_to(m)


def _overlay(name: str, opacity=0.85, show=True):
    ov = jload(P.web / "overlays.json")[name]
    return folium.raster_layers.ImageOverlay(image=str(P.web / ov["file"]), bounds=ov["bounds"], opacity=opacity,
                                             name=ov["label"], show=show, zindex=5)


def _outline():
    return folium.GeoJson(_boundary(), name=f"{CITY} study-area boundary", style_function=lambda f: {
        "fill": False, "color": "#111111", "weight": 2.2})


def embed_html(html: str, height: int = 640):
    """Embed locally generated (trusted) map HTML; st.iframe on new Streamlit, components.html on older."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:  # pragma: no cover - older Streamlit
        components.html(html, height=height, scrolling=False)


def html_map(m, height=640):
    embed_html(m.get_root().render(), height)


@st.cache_data(show_spinner=False)
def single_map_html(layers: tuple, opacity: float, mtime: float) -> str:
    m = folium.Map(location=_center(), zoom_start=_zoom(), tiles=None, control_scale=True)
    _tiles(m)
    for i, n in enumerate(layers):
        _overlay(n, opacity, show=(i == 0)).add_to(m)
    _outline().add_to(m)
    Fullscreen().add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    return m.get_root().render()


@st.cache_data(show_spinner=False)
def dual_map_html(left: str, right: str, opacity: float, mtime: float) -> str:
    dm = DualMap(location=_center(), zoom_start=_zoom(), tiles=None, layout="horizontal")
    for sub, name in ((dm.m1, left), (dm.m2, right)):
        _tiles(sub)
        _overlay(name, opacity).add_to(sub)
        _outline().add_to(sub)
        folium.LayerControl(collapsed=True).add_to(sub)
    return dm.get_root().render()


def show_single(layers: list[str], opacity: float = 0.85, height: int = 640):
    mt = (P.web / "overlays.json").stat().st_mtime
    embed_html(single_map_html(tuple(layers), opacity, mt), height)


def show_dual(left: str, right: str, opacity: float = 0.85, height: int = 640):
    mt = (P.web / "overlays.json").stat().st_mtime
    embed_html(dual_map_html(left, right, opacity, mt), height)


# --------------------------------------------------------------------------
# pipeline control (sidebar)
# --------------------------------------------------------------------------
def pipeline_running() -> bool:
    proc = st.session_state.get("proc")
    return proc is not None and proc.poll() is None


def start_pipeline(force: bool, backend: str):
    cmd = [sys.executable, "-u", str(ROOT / "run_pipeline.py"), "--backend", backend]
    if force:
        cmd.append("--force")
    P.logs.mkdir(exist_ok=True)
    log = open(P.logs / "dashboard_run.log", "w", encoding="utf-8")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    st.session_state["proc"] = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                                                creationflags=flags)


@st.fragment(run_every=3)
def progress_panel():
    s = jload(P.status_file) if P.status_file.exists() else {}
    if not s:
        st.caption("No pipeline run recorded yet.")
        return
    state = s.get("state", "?")
    icon = {"running": "⏳", "completed": "✅", "failed": "❌"}.get(state, "•")
    st.markdown(f"**{icon} Pipeline: {state}**  ·  {s.get('pct', 0):.0f} %")
    st.progress(min(1.0, s.get("pct", 0) / 100))
    st.caption(s.get("message", ""))
    sym = {"done": "✅", "skipped": "⏭️", "running": "⏳", "pending": "▫️", "failed": "❌"}
    with st.expander("Stage details", expanded=(state == "running")):
        for stg in s.get("stages", []):
            sec = f" - {stg['seconds']:.0f}s" if stg.get("seconds") else ""
            st.write(f"{sym.get(stg['status'], '•')} {stg['title']}{sec}")
    if state in ("completed", "failed") and st.session_state.get("proc") is not None and not pipeline_running():
        st.session_state["proc"] = None
        load_csv.clear(); load_json.clear()
        st.rerun()


def sidebar():
    with st.sidebar:
        st.markdown(f"## 🛰️ {CITY} LULC")
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.divider()
        st.markdown("### Analysis")
        force = st.checkbox("Recompute every stage", value=False,
                            help="Unchecked: finished stages are reused (fast). Checked: full re-run incl. downloads.")
        _opts = ["landsat", "stac", "auto", "gee"]
        backend = st.selectbox("Imagery source", _opts, index=_opts.index(CFG["satellite"]["backend"].lower())
                               if CFG["satellite"]["backend"].lower() in _opts else 0,
                               help="landsat = Landsat 8/9 Collection 2 Level-2 via Microsoft Planetary Computer (no login; "
                                    "the only option with data for 2016); stac = open ESA Sentinel-2 L2A (2017 onwards "
                                    "only); gee = Google Earth Engine (needs authentication); auto = try GEE, fall back")
        if st.button("▶ Run Complete LULC Analysis", type="primary", width="stretch",
                     disabled=pipeline_running()):
            start_pipeline(force, backend)
            st.rerun()
        progress_panel()
        st.divider()
        st.caption(f"Data: {SEN['short']} L2 · Labels: WorldCover + Esri LULC consensus · Model: scikit-learn Random Forest")
    return page


def need_results():
    if not results_ready():
        st.warning("No complete results found in `outputs/` yet. Use **Run Complete LULC Analysis** in the sidebar "
                   "or run `python run_pipeline.py`.")
        st.stop()


# --------------------------------------------------------------------------
# pages
# --------------------------------------------------------------------------
def page_home():
    meta = jload(P.meta_file)
    st.markdown(f"""<div class="hero"><h1>Land Use / Land Cover Change Detection &amp; Urban Growth - {CITY}</h1>
    <p>{CITY}, {STATE}, India &nbsp;·&nbsp; {AREA_NAME} &nbsp;·&nbsp; {Y0} vs {Y1} &nbsp;·&nbsp; {SEN['short']} ({RES} m) + Random Forest</p></div>""",
                unsafe_allow_html=True)
    if results_ready():
        area = csv(P.stats / "area_statistics.csv")
        A = area[area["class"] != "TOTAL"].copy()
        A["class_id"] = A["class_id"].astype(int)
        summ = csv(P.stats / "change_summary.csv").set_index("metric")["value"]
        acc = meta.get("accuracy", {})
        bu = A[A["class_id"] == 0].iloc[0]
        c = st.columns(5)
        c[0].metric("Study area", f"{meta['boundary']['area_km2_utm']:,.0f} km²")
        c[1].metric("Area changed class", f"{float(summ['Changed area']):.1f} %")
        c[2].metric(f"Built-up change {Y0}→{Y1}", f"{bu['net_change_ha']:+,.0f} ha", f"{bu['pct_change_vs_start']:+.1f} %")
        if acc:
            c[3].metric(f"Overall accuracy {Y0}", f"{100 * acc['by_year'][str(Y0)]['overall_accuracy']:.1f} %")
            c[4].metric(f"Overall accuracy {Y1}", f"{100 * acc['by_year'][str(Y1)]['overall_accuracy']:.1f} %")
        st.image(str(P.classified / f"lulc_{Y0}_vs_{Y1}_side_by_side.png"), width="stretch")
        st.markdown(class_chips(), unsafe_allow_html=True)
    else:
        st.info("Results are not generated yet - press **Run Complete LULC Analysis** in the sidebar.")

    st.markdown("### About the project")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(f"""
This dashboard presents the **actual results** of a complete, automated remote-sensing workflow that maps land use /
land cover (LULC) of **{CITY} ({AREA_NAME})** and detects how it changed between **{Y0}** and **{Y1}**, with a focus on
**urban expansion** (built-up growth).

**What is identified:** urbanisation (built-up growth) · agricultural land · vegetation / forest loss or gain ·
water bodies · barren land.

**Method in short**
1. One fixed study-area boundary - the {AREA_NAME} - used unchanged for both years.
2. {SEN['short']} Level-2 surface-reflectance scenes of the same season ({SEASON_TXT}) for both years; cloud/shadow masking
   with {SEN['mask']}; median composite clipped to the study area on one common {RES} m UTM grid.
3. NDVI, NDWI and NDBI spectral indices.
4. Random Forest (scikit-learn) trained on reference samples where four global land-cover products agree
   (valid for both years); spatially independent validation.
5. Pixel-by-pixel change detection, transition matrix, built-up change analysis, area statistics (hectares).
6. Accuracy assessment, dashboard and PDF report.
""")
    with c2:
        st.graphviz_chart("""digraph G { rankdir=TB; node [shape=box, style="rounded,filled", fillcolor="#e8f1f8",
        fontsize=11, color="#1f6f8b"];
        A[label="One fixed study-area\\nboundary (both years)"]; B[label="{SEN_SHORT}\\n{Y0} & {Y1}"]; C[label="Cloud mask + median\\ncomposite + clip"];
        D[label="Indices NDVI/NDWI/NDBI"]; E[label="WorldCover + Esri LULC\\nconsensus samples"]; F[label="Random Forest"];
        G[label="LULC maps"]; H[label="Change detection\\n+ urban growth"]; I[label="Accuracy, dashboard,\\nPDF report"];
        A->C; B->C; C->D; D->F; E->F; F->G; G->H; H->I; }""".replace("{SEN_SHORT}", SEN["short"]).replace("{Y0}", str(Y0)).replace("{Y1}", str(Y1)))
    st.caption(f"Limitation note: reference labels are derived from existing land-cover products (WorldCover 2020/2021, "
               f"Esri 2017/2023) - there is no field survey - and they represent stable land only; see the Accuracy page "
               f"and the PDF report for the complete list of limitations.")


def page_study_area():
    st.header(f"Study Area - {CITY} ({AREA_NAME})")
    if not P.boundary_geojson.exists():
        st.warning("Boundary not downloaded yet - run the analysis.")
        return
    meta = jload(P.meta_file).get("boundary", {})
    c = st.columns(4)
    if meta:
        c[0].metric("Area", f"{meta['area_km2_utm']:,.0f} km²")
        c[1].metric("Centroid", f"{meta['centroid_lat']:.3f}°N, {meta['centroid_lon']:.3f}°E")
        b = meta["bounds_wgs84"]
        c[2].metric("Extent (lon)", f"{b[0]:.2f}° – {b[2]:.2f}° E")
        c[3].metric("Extent (lat)", f"{b[1]:.2f}° – {b[3]:.2f}° N")
    m = folium.Map(location=_center(), zoom_start=_zoom(), tiles=None, control_scale=True)
    _tiles(m)
    _outline().add_to(m)
    folium.GeoJson(_boundary(), name="Study area (fill)", style_function=lambda f: {
        "fillColor": "#1f6f8b", "color": "#1f6f8b", "weight": 1, "fillOpacity": 0.12},
        tooltip=f"{AREA_NAME}").add_to(m)
    folium.Marker(_center(), tooltip=f"{CITY} study area (centroid)", icon=folium.Icon(color="blue")).add_to(m)
    MiniMap(toggle_display=True).add_to(m); Fullscreen().add_to(m); MeasureControl().add_to(m)
    folium.LayerControl().add_to(m)
    html_map(m, 620)
    st.subheader("Which boundary is used?")
    st.markdown(f"""
**{AREA_NAME}** - the municipal city of {CITY}. One fixed polygon is used for **both {Y0} and {Y1}**; it is never changed
between years, and it is **not** the Pune Metropolitan Region (PMRDA, ≈ 7,000 km²), which would also contain
Pimpri-Chinchwad, Hinjewadi and many other towns and villages.

| | |
|---|---|
| Source | {meta.get('source', '-')} |
| Licence | {meta.get('license', '-')} |
| Vintage | PMC limits of the 2022 municipal-election delimitation (58 wards; includes the villages merged into PMC in 2017 and 2021) |
| Construction | wards dissolved into one polygon; {meta.get('holes_filled', 0)} interior cantonment enclave(s) filled ({meta.get('holes_filled_km2', 0):,.1f} km²) so the city is one continuous extent |
| Area used | {meta.get('area_km2_utm', 0):,.1f} km² |
""")
    st.caption(f"{CITY} lies on the Deccan plateau (≈ 560 m) at the Mula–Mutha confluence; most of its ≈ 700 mm annual "
               f"rainfall falls from June to September, so {SEASON_TXT} is a dry, mostly clear-sky season suited to optical imagery.")
    if "grid" in meta:
        g = meta["grid"]
        st.write(f"**Analysis grid (identical for {Y0} and {Y1}):** EPSG:{g['epsg']} (UTM 43N), {g['res_m']:.0f} m pixels, "
                 f"{g['width']:,} × {g['height']:,} px; {meta['pixels_in_district']:,} pixels inside the study area; "
                 f"UTM bounds {', '.join(f'{v:,.0f}' for v in g['bounds_utm'])}.")


def page_satellite():
    need_results()
    st.header(f"Satellite Images - {SEN['short']} median composites")
    acq = jload(P.meta_file).get("acquisition", {})
    c = st.columns(2)
    for col, y in zip(c, (Y0, Y1)):
        a = acq.get(str(y), {})
        col.markdown(f"**{y}** · {a.get('window', {}).get('start', '')} → {a.get('window', {}).get('end', '')} · "
                     f"{a.get('n_scenes_used', '?')} scenes · {', '.join(f'{k.replace(chr(45), chr(32))}: {v}' for k, v in a.get('platforms', {}).items())}"
                     f"{' · ' if a.get('platforms') else ''}path/row/tile {', '.join(a.get('tiles', []))}")
    tab1, tab2, tab3 = st.tabs(["Side-by-side (interactive)", "Static previews", "Scene catalogue"])
    with tab1:
        op = st.slider("Overlay opacity", 0.2, 1.0, 0.95, 0.05, key="op_sat")
        st.caption(f"Left: {Y0} · Right: {Y1} (maps are synchronised - pan/zoom either map).")
        show_dual(f"rgb_{Y0}", f"rgb_{Y1}", op, 640)
    with tab2:
        st.image(str(P.figures / "composites_side_by_side.png"), width="stretch")
        st.caption(f"Files: outputs/satellite_images/{SLUG}_{Y0}.tif, {SLUG}_{Y1}.tif (6 bands: {SEN['bands']}; "
                   f"uint16 reflectance ×10000; NoData = 0). Both files have the identical grid and extent.")
    with tab3:
        for y in (Y0, Y1):
            f = P.intermediate / f"scene_catalog_{y}.csv"
            if f.exists():
                df = csv(f)
                st.markdown(f"**{y}** - {len(df)} scenes found, {int(df['used'].sum()) if 'used' in df else len(df)} used")
                st.dataframe(df, width="stretch", hide_index=True)


def page_preprocessing():
    need_results()
    st.header("Preprocessing & Spectral Indices")
    if CFG["satellite"]["backend"].lower() == "landsat":
        rows = f"""
| Step | What was done |
|---|---|
| Scene selection | {SEN['short']} Collection 2 Level-2 (Tier 1) scenes of {SEASON_TXT} in each year, scene cloud cover < {CFG['satellite']['max_scene_cloud_cover']} %, overlapping the study area |
| Cloud & shadow mask | `QA_PIXEL` bits 0–5 (fill, dilated cloud, cirrus, cloud, shadow, snow) masked, mask dilated by {CFG['satellite']['cloud_mask_dilation_px']} px |
| Surface reflectance | reflectance = DN × 2.75e-05 − 0.2 (official scale factors); each scene must pass a plausibility check (SWIR2 dark-pixel reflectance, band medians) |
| Band selection | {SEN['bands']} |
| Compositing | per-pixel median of all clear observations |
| Clip / align | study-area polygon, one common {RES} m UTM-43N grid (snapped to the Landsat pixel lattice, no resampling), NoData handling |
| Indices | NDVI, NDWI, NDBI |
"""
    else:
        rows = f"""
| Step | What was done |
|---|---|
| Scene selection | {SEN['short']} L2A scenes of {SEASON_TXT}, scene cloud cover < {CFG['satellite']['max_scene_cloud_cover']} %, overlapping the study area |
| Cloud & shadow mask | SCL classes 0,1,3,8,9,10,11 masked, mask dilated by {CFG['satellite']['cloud_mask_dilation_px']} px |
| Harmonisation | reflectance = DN × 0.0001; the +1000 DN baseline-04 offset is removed only where the pixel data show it is present (checked per scene, see scene catalogue columns `offset_*`) |
| Band selection | {SEN['bands']} |
| Compositing | per-pixel median of all clear observations |
| Clip / align | study-area polygon, common {RES} m UTM-43N grid, NoData handling |
| Indices | NDVI, NDWI, NDBI |
"""
    st.markdown(rows)
    pre = jload(P.meta_file).get("preprocessing", {})
    if pre:
        rows = [{"Year": y, "Index": n, "Mean": v[n]["mean"], "Std": v[n]["std"], "Min": v[n]["min"], "Max": v[n]["max"]}
                for y, v in pre.items() for n in ("NDVI", "NDWI", "NDBI")]
        st.dataframe(pd.DataFrame(rows).round(3), width="stretch", hide_index=True)
    st.subheader("Spectral index maps")
    c1, c2, c3 = st.columns([1, 1, 2])
    idx = c1.selectbox("Index", ["NDVI", "NDWI", "NDBI"])
    mode = c2.radio("View", ["Side-by-side", "Single year"], horizontal=True)
    if mode == "Side-by-side":
        show_dual(f"{idx.lower()}_{Y0}", f"{idx.lower()}_{Y1}", 0.9, 620)
    else:
        yr = c3.selectbox("Year", [Y0, Y1], index=1)
        show_single([f"{idx.lower()}_{yr}"], 0.9, 620)
    st.caption({"NDVI": "Green = dense / healthy vegetation, yellow-red = sparse or bare.",
                "NDWI": "Brown = dry land, blue-green = open water or very moist surfaces.",
                "NDBI": "Red = built-up / bare surfaces (high SWIR vs NIR), blue = vegetation / water."}[idx])
    st.image(str(P.figures / "spectral_indices.png"), caption="All indices, both years", width="stretch")
    if (P.figures / "valid_observation_counts.png").exists():
        st.subheader("Composite quality - clear observations per pixel")
        st.image(str(P.figures / "valid_observation_counts.png"), width="stretch")


def page_classification():
    need_results()
    st.header("LULC Classification - Random Forest")
    st.markdown(class_chips(), unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs(["Interactive comparison", "Classified maps", "Class composition"])
    with tab1:
        op = st.slider("Opacity", 0.2, 1.0, 0.85, 0.05, key="op_lulc")
        st.caption(f"Left: {Y0} · Right: {Y1}")
        show_dual(f"lulc_{Y0}", f"lulc_{Y1}", op, 660)
    with tab2:
        st.image(str(P.classified / f"lulc_{Y0}_vs_{Y1}_side_by_side.png"), width="stretch")
        c = st.columns(2)
        c[0].image(str(P.lulc_png(Y0)), caption=f"LULC {Y0}", width="stretch")
        c[1].image(str(P.lulc_png(Y1)), caption=f"LULC {Y1}", width="stretch")
    with tab3:
        area = csv(P.stats / "area_statistics.csv")
        A = area[area["class"] != "TOTAL"]
        c = st.columns(2)
        for col, y in zip(c, (Y0, Y1)):
            fig = px.pie(A, names="class", values=f"area_{y}_ha", hole=0.45, title=f"Share of study area {y}",
                         color="class", color_discrete_map={CLASS_NAMES[i]: CLASS_COLORS[i] for i in CLASS_IDS})
            fig.update_traces(textinfo="percent", sort=False)
            col.plotly_chart(fig, width="stretch")
    mt = jload(P.models / "model_metadata.json")
    if mt:
        st.caption(f"Model: Random Forest, {mt['rf_params']['n_estimators']} trees · features: {', '.join(mt['features'])} · "
                   f"OOB accuracy {100 * mt['oob_accuracy']:.1f} %")


def urban_expansion_tab():
    ug = jload(P.stats / "urban_growth_summary.json")
    if not ug:
        st.info("Urban-growth statistics are not generated yet - run the analysis.")
        return
    m = st.columns(4)
    m[0].metric(f"Built-up {Y0}", f"{ug['builtup_start_ha']:,.0f} ha", f"{ug['builtup_share_start_pct']:.1f} % of area",
                delta_color="off")
    m[1].metric(f"Built-up {Y1}", f"{ug['builtup_end_ha']:,.0f} ha", f"{ug['builtup_share_end_pct']:.1f} % of area",
                delta_color="off")
    m[2].metric("Net built-up change", f"{ug['builtup_net_ha']:+,.0f} ha", f"{ug['builtup_growth_pct']:+.1f} %")
    m[3].metric("≈ per year", f"{ug['builtup_net_ha'] / (Y1 - Y0):+,.0f} ha / yr")
    st.markdown(chips([(f"New built-up ({ug['new_builtup_ha']:,.0f} ha)", "#e31a1c"),
                       (f"Built-up in both years ({ug['stable_builtup_ha']:,.0f} ha)", "#6e6e6e"),
                       (f"Built-up {Y0}, not {Y1} ({ug['lost_builtup_ha']:,.0f} ha)", "#1f78b4"),
                       ("Other land", "#ececec")]), unsafe_allow_html=True)
    if "urban_expansion" in jload(P.web / "overlays.json"):
        show_single(["urban_expansion", f"lulc_{Y1}", f"lulc_{Y0}"], 0.9, 600)
    c1, c2 = st.columns(2)
    if (P.change / "urban_expansion_map.png").exists():
        c1.image(str(P.change / "urban_expansion_map.png"), caption="Urban expansion map", width="stretch")
    if (P.figures / "builtup_change.png").exists():
        c2.image(str(P.figures / "builtup_change.png"), caption="Built-up area change", width="stretch")
    src = pd.DataFrame({"Converted from": list(ug["new_builtup_from_ha"]), "ha": list(ug["new_builtup_from_ha"].values())})
    fig = px.bar(src, x="Converted from", y="ha", title=f"Land converted to built-up, {Y0}→{Y1} (ha)",
                 color="Converted from", color_discrete_map={CLASS_NAMES[i]: CLASS_COLORS[i] for i in CLASS_IDS})
    fig.update_layout(showlegend=False, height=330)
    st.plotly_chart(fig, width="stretch")
    rings = ug.get("rings_from_centroid") or []
    if rings:
        rd = pd.DataFrame([{"Distance from study-area centroid": (f"{r['from_km']:.0f}–{r['to_km']:.0f} km" if r["to_km"] else
                                                                   f"> {r['from_km']:.0f} km"),
                            "Area (ha)": r["area_ha"], f"Built-up {Y0} (%)": 100 * r["builtup_start_ha"] / r["area_ha"],
                            f"Built-up {Y1} (%)": 100 * r["builtup_end_ha"] / r["area_ha"],
                            "New built-up (ha)": r["new_builtup_ha"]} for r in rings])
        st.markdown("**Built-up share by distance from the centroid of the study area**")
        st.dataframe(rd.round(1), width="stretch", hide_index=True)
    st.caption("The *net* built-up change is the robust figure. Gross 'new' and 'lost' built-up both contain classification "
               "disagreement between the two maps (e.g. tree-covered residential land in mixed 30 m pixels), so the 'lost' "
               "area is mostly not real demolition. Built-up here means built-up-dominated 30 m pixels.")


def page_change():
    need_results()
    st.header(f"Change Detection {Y0} → {Y1}")
    det = csv(P.stats / "transition_details.csv")
    summ = csv(P.stats / "change_summary.csv").set_index("metric")["value"]
    c = st.columns(4)
    c[0].metric("Changed area", f"{float(summ['Total changed area']):,.0f} ha", f"{float(summ['Changed area']):.2f} % of study area")
    c[1].metric("Unchanged area", f"{float(summ['Total unchanged area']):,.0f} ha", f"{float(summ['Unchanged area']):.2f} %")
    c[2].metric("Changed pixels", f"{int(float(summ['Changed pixels'])):,}")
    c[3].metric("Distinct transitions", f"{int(float(summ['Number of distinct class transitions observed (>0 px)']))}")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Interactive map", "Static maps", "Transitions (Sankey)", "Transition table",
                                            "Urban expansion (built-up)"])
    with tab1:
        layer = st.radio("Layer", ["Binary change (changed / unchanged)", "Detailed transitions"], horizontal=True)
        name = "binary_change" if layer.startswith("Binary") else "transition"
        legend = jload(P.web / "overlays.json").get("_transition_legend", [])
        if name == "transition" and legend:
            st.markdown(chips([(f"{l['label']} ({l['area_ha']:,.0f} ha)", l["color"]) for l in legend] +
                              [("Other transitions", "#3c3c3c"), ("Unchanged", "#e6e6e6")]), unsafe_allow_html=True)
        else:
            st.markdown(chips([("Changed", "#d7191c"), ("Unchanged", "#e6e6e6")]), unsafe_allow_html=True)
        show_dual(f"lulc_{Y0}", name, 0.9, 640) if st.checkbox(f"Compare with LULC {Y0} (side-by-side)") \
            else show_single([name, f"lulc_{Y0}", f"lulc_{Y1}"], 0.9, 640)
    with tab2:
        c1, c2 = st.columns(2)
        c1.image(str(P.change / "binary_change_map.png"), caption="Binary change map", width="stretch")
        c2.image(str(P.change / "transition_map.png"), caption="Detailed transition map", width="stretch")
    with tab3:
        only_changed = st.checkbox("Show only changed flows", value=True)
        d = det[det["type"] == "changed"] if only_changed else det
        d = d[d["area_ha"] > 0]
        labels = [f"{CLASS_SHORT[c]} {Y0}" for c in CLASS_IDS] + [f"{CLASS_SHORT[c]} {Y1}" for c in CLASS_IDS]
        colors = [CLASS_COLORS[c] for c in CLASS_IDS] * 2
        fig = go.Figure(go.Sankey(
            node=dict(label=labels, color=colors, pad=18, thickness=18),
            link=dict(source=d["from_id"].astype(int), target=d["to_id"].astype(int) + 5, value=d["area_ha"],
                      color=[CLASS_COLORS[i] + "99" for i in d["from_id"].astype(int)],
                      customdata=d["transition"], hovertemplate="%{customdata}<br>%{value:,.0f} ha<extra></extra>")))
        fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with tab4:
        st.dataframe(det[["transition", "type", "pixels", "area_ha", "pct_of_study_area", "pct_of_from_class"]],
                     width="stretch", hide_index=True)
    with tab5:
        urban_expansion_tab()


def page_stats():
    need_results()
    st.header("Statistical Analysis")
    area = csv(P.stats / "area_statistics.csv")
    A = area[area["class"] != "TOTAL"].copy()
    A["class_id"] = A["class_id"].astype(int)
    unit = st.radio("Area unit", ["hectares", "km²"], horizontal=True)
    k = 1.0 if unit == "hectares" else 0.01
    cmap = {CLASS_NAMES[i]: CLASS_COLORS[i] for i in CLASS_IDS}
    if (P.figures / "landuse_classification_table.png").exists():
        st.subheader("Land-use classification table")
        st.image(str(P.figures / "landuse_classification_table.png"), width="stretch")
    st.subheader("Area comparison table")
    show = area.copy()
    for col in [f"area_{Y0}_ha", f"area_{Y1}_ha", "area_gained_ha", "area_lost_ha", "net_change_ha", "stable_ha"]:
        show[col.replace("_ha", f"_{'ha' if k == 1 else 'km2'}")] = show[col] * k
        show = show.drop(columns=col)
    st.dataframe(show.round(2), width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    long = A.melt(id_vars=["class"], value_vars=[f"area_{Y0}_ha", f"area_{Y1}_ha"], var_name="Year", value_name="area")
    long["Year"] = long["Year"].str.extract(r"(\d{4})")
    long["area"] *= k
    fig = px.bar(long, x="class", y="area", color="Year", barmode="group", title=f"Area by class ({unit})",
                 labels={"area": unit, "class": ""}, color_discrete_sequence=["#9ecae1", "#08519c"])
    c1.plotly_chart(fig, width="stretch")
    A["net"] = A["net_change_ha"] * k
    fig = px.bar(A, x="net", y="class", orientation="h", title=f"Net change ({unit})", color="net",
                 color_continuous_scale=["#c62828", "#eeeeee", "#2e7d32"], color_continuous_midpoint=0,
                 labels={"net": unit, "class": ""})
    fig.update_layout(coloraxis_showscale=False, yaxis=dict(autorange="reversed"))
    c2.plotly_chart(fig, width="stretch")
    c3, c4 = st.columns(2)
    for col, y in zip((c3, c4), (Y0, Y1)):
        fig = px.pie(A, names="class", values=f"area_{y}_ha", color="class", color_discrete_map=cmap,
                     title=f"Share of study area {y}", hole=0.4)
        fig.update_traces(textinfo="percent+label", sort=False, showlegend=False)
        col.plotly_chart(fig, width="stretch")
    c5, c6 = st.columns(2)
    gl = pd.DataFrame({"class": A["class"], "Gained": A["area_gained_ha"] * k, "Lost": -A["area_lost_ha"] * k})
    fig = px.bar(gl.melt(id_vars="class"), x="class", y="value", color="variable", barmode="relative",
                 color_discrete_map={"Gained": "#2e7d32", "Lost": "#c62828"}, title=f"Gained vs lost ({unit})",
                 labels={"value": unit, "class": "", "variable": ""})
    c5.plotly_chart(fig, width="stretch")
    det = csv(P.stats / "transition_details.csv")
    top = det[det["type"] == "changed"].sort_values("area_ha", ascending=False).head(10).iloc[::-1]
    fig = px.bar(top, x=top["area_ha"] * k, y="transition", orientation="h", title=f"Top 10 transitions ({unit})",
                 labels={"x": unit, "transition": ""}, color_discrete_sequence=["#1f6f8b"])
    c6.plotly_chart(fig, width="stretch")
    ug = jload(P.stats / "urban_growth_summary.json")
    if ug and (P.figures / "builtup_change.png").exists():
        st.subheader("Built-up area change (urban growth)")
        st.image(str(P.figures / "builtup_change.png"), width="stretch")
    st.subheader("Transition matrix")
    M = np.zeros((5, 5))
    for r in det.itertuples():
        M[r.from_id, r.to_id] = r.area_ha * k
    names = [CLASS_SHORT[c] for c in CLASS_IDS]
    fig = go.Figure(go.Heatmap(z=np.where(M > 0, np.log10(np.maximum(M, 1e-9)), np.nan), x=[f"{n} {Y1}" for n in names],
                               y=[f"{n} {Y0}" for n in names], text=[[f"{v:,.0f}" for v in row] for row in M],
                               texttemplate="%{text}", colorscale="YlOrRd", showscale=False,
                               hovertemplate="From %{y} → %{x}<br>%{text} " + unit + "<extra></extra>"))
    fig.update_layout(height=470, yaxis=dict(autorange="reversed"), title=f"Area ({unit}) - rows: {Y0}, columns: {Y1}")
    st.plotly_chart(fig, width="stretch")
    tm = csv(P.stats / "transition_matrix.csv")
    with st.expander("Transition matrix (CSV, hectares)"):
        st.dataframe(tm, width="stretch", hide_index=True)
    with st.expander("Change summary"):
        st.dataframe(csv(P.stats / "change_summary.csv"), width="stretch", hide_index=True)


def page_accuracy():
    need_results()
    st.header("Accuracy Assessment")
    acc = csv(P.accuracy / "accuracy_metrics.csv")
    rep = jload(P.accuracy / "accuracy_report.json")
    st.info("**Read this first:** reference samples are pixels on which WorldCover 2020, WorldCover 2021, Esri LULC 2017 and "
            "Esri LULC 2023 all agree (stable, pure pixels, valid for both years) taken from spatial blocks never used for "
            "training. The scores measure agreement with that consensus on stable land - they are *not* a field-survey "
            "accuracy, newly built land is not in the reference, and the scores are likely optimistic for mixed or "
            "changing pixels. Barren land has very few reference samples; its scores are not meaningful.")
    c1, c2, c3 = st.columns(3)
    design = c1.radio("Validation sample", ["proportional", "balanced"], horizontal=True)
    year = c2.radio("Year", [str(Y0), str(Y1), "all"], horizontal=True, index=2)
    key = f"{design}/{year}"
    r = rep[key]
    m = st.columns(4)
    m[0].metric("Overall accuracy", f"{100 * r['overall_accuracy']:.2f} %")
    m[1].metric("Cohen's kappa", f"{r['kappa']:.3f}")
    m[2].metric("Macro F1", f"{r['macro_f1']:.3f}")
    m[3].metric("Validation samples", f"{r['n']:,}")
    cm = np.array(r["confusion_matrix"])
    names = [CLASS_SHORT[c] for c in CLASS_IDS]
    norm = st.checkbox("Show % of reference class (recall)", value=True)
    z = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100 if norm else cm
    fig = go.Figure(go.Heatmap(z=z, x=names, y=names, colorscale="Blues",
                               text=[[f"{v:.1f}%" if norm else f"{int(v):,}" for v in row] for row in z],
                               texttemplate="%{text}", hovertemplate="Reference %{y} → mapped %{x}: %{text}<extra></extra>"))
    fig.update_layout(height=470, xaxis_title="Predicted (map)", yaxis_title="Reference (product consensus)",
                      yaxis=dict(autorange="reversed"), title=f"Confusion matrix - {design}, {year}")
    c_a, c_b = st.columns([3, 2])
    c_a.plotly_chart(fig, width="stretch")
    pc = pd.DataFrame(r["per_class"]).T.reset_index().rename(columns={"index": "Class"})
    pc[["precision", "recall", "f1"]] = pc[["precision", "recall", "f1"]].round(3)
    c_b.markdown("**Per-class metrics**")
    c_b.dataframe(pc, width="stretch", hide_index=True)
    fig2 = px.bar(pc.melt(id_vars=["Class"], value_vars=["precision", "recall", "f1"]), x="Class", y="value",
                  color="variable", barmode="group", title="Precision / recall / F1 by class",
                  color_discrete_sequence=["#1f6f8b", "#3aa17e", "#e6ab02"], labels={"value": "", "variable": ""})
    fig2.update_layout(yaxis_range=[0, 1.02], height=360)
    c_b.plotly_chart(fig2, width="stretch")
    with st.expander("Saved confusion-matrix image (PNG) and full metric table"):
        st.image(str(P.accuracy / "confusion_matrix.png"), width="stretch")
        st.dataframe(acc, width="stretch", hide_index=True)
    mt = jload(P.models / "model_metadata.json")
    if mt:
        st.markdown(f"**Other estimates:** OOB accuracy {100 * mt['oob_accuracy']:.2f} % · spatial 5-fold CV "
                    f"{100 * mt['cv_spatial_oa_mean']:.2f} % ± {100 * mt['cv_spatial_oa_std']:.2f}")
        imp = csv(P.models / "feature_importance.csv")
        fig3 = px.bar(imp.iloc[::-1], x="importance", y="feature", orientation="h", title="Random Forest feature importance",
                      color_discrete_sequence=["#3b6ea5"])
        fig3.update_layout(height=380)
        st.plotly_chart(fig3, width="stretch")
    txt = P.accuracy / f"classification_report_{design}_{year}.txt"
    if txt.exists():
        with st.expander("scikit-learn classification report"):
            st.code(txt.read_text(encoding="utf-8"))


def _human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:,.1f} {u}"
        n /= 1024
    return f"{n:,.1f} TB"


def page_downloads():
    st.header("Downloads - generated files")
    if not P.out.exists():
        st.warning("Nothing generated yet.")
        return
    pdf = P.report_pdf
    if pdf.exists():
        st.success("📄 Project report")
        st.download_button(f"Download {pdf.name} ({_human(pdf.stat().st_size)})",
                           pdf.read_bytes(), file_name=pdf.name, mime="application/pdf", type="primary")
    groups = ["satellite_images", "preprocessed", "indices", "classified_maps", "change_detection", "statistics",
              "accuracy", "reports", "figures", "models", "training_data"]
    limit = 250 * 1024 ** 2
    for g in groups:
        d = P.out / g
        if not d.exists():
            continue
        files = sorted(f for f in d.rglob("*") if f.is_file())
        with st.expander(f"outputs/{g}  ({len(files)} files)"):
            for f in files:
                c = st.columns([5, 1.2, 1.6])
                c[0].write(f"`{f.relative_to(P.out).as_posix()}`")
                c[1].write(_human(f.stat().st_size))
                if f.stat().st_size <= limit:
                    c[2].download_button("Download", f.read_bytes(), file_name=f.name, key=f"dl_{f}")
                else:
                    c[2].caption("large - open locally")
    st.divider()
    if st.button("Build ZIP of all CSV / PNG / PDF results (excludes GeoTIFFs)"):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in P.out.rglob("*"):
                if f.is_file() and f.suffix.lower() in (".csv", ".png", ".pdf", ".json", ".txt") and \
                        "web_overlays" not in f.parts and "report_tmp" not in f.parts:
                    z.write(f, f.relative_to(P.out).as_posix())
        st.download_button("Download results.zip", buf.getvalue(), file_name=f"{SLUG}_lulc_results.zip",
                           mime="application/zip")
    log = P.logs / "pipeline.log"
    if log.exists():
        with st.expander("Pipeline log (last 60 lines)"):
            st.code("\n".join(log.read_text(encoding="utf-8", errors="ignore").splitlines()[-60:]))


# --------------------------------------------------------------------------
def main():
    page = sidebar()
    {"Home": page_home, "Study Area": page_study_area, "Satellite Images": page_satellite,
     "Preprocessing": page_preprocessing, "LULC Classification": page_classification,
     "Change Detection": page_change, "Statistical Analysis": page_stats,
     "Accuracy Assessment": page_accuracy, "Downloads": page_downloads}[page]()


main()
