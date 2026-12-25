"""Step 12 - professional PDF report assembled from the real, generated results."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

from .config import CLASS_COLORS, CLASS_IDS, CLASS_NAMES, CLASS_SHORT, Paths, sensor_info

NAVY = colors.HexColor("#14365d")
GREY = colors.HexColor("#f2f4f7")


# --------------------------------------------------------------------------
def _fmt(v, d=0):
    return f"{v:,.{d}f}"


def _signed(v, d=0):
    return f"{v:+,.{d}f}"


def _styles():
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle("Body", parent=ss["BodyText"], fontName="Helvetica", fontSize=10, leading=14.5,
                          alignment=TA_JUSTIFY, spaceAfter=6))
    ss.add(ParagraphStyle("H1x", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=16, textColor=NAVY,
                          spaceBefore=6, spaceAfter=8, keepWithNext=1))
    ss.add(ParagraphStyle("H2x", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, textColor=NAVY,
                          spaceBefore=8, spaceAfter=5))
    ss.add(ParagraphStyle("Cap", parent=ss["BodyText"], fontName="Helvetica-Oblique", fontSize=8.5, leading=11,
                          alignment=TA_CENTER, textColor=colors.HexColor("#444"), spaceAfter=10))
    ss.add(ParagraphStyle("Cell", parent=ss["BodyText"], fontName="Helvetica", fontSize=8, leading=10))
    ss.add(ParagraphStyle("CellB", parent=ss["BodyText"], fontName="Helvetica-Bold", fontSize=8, leading=10))
    ss.add(ParagraphStyle("TitleBig", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=26, leading=32,
                          textColor=NAVY, alignment=TA_CENTER))
    ss.add(ParagraphStyle("Sub", parent=ss["BodyText"], fontSize=14, leading=19, alignment=TA_CENTER,
                          textColor=colors.HexColor("#333")))
    ss.add(ParagraphStyle("Ref", parent=ss["BodyText"], fontSize=9, leading=12.5, leftIndent=14, firstLineIndent=-14,
                          spaceAfter=4))
    return ss


class _Doc(SimpleDocTemplate):
    def afterFlowable(self, fl):
        if isinstance(fl, Paragraph) and fl.style.name == "H1x" and fl.getPlainText() != "Contents":
            self.notify("TOCEntry", (0, fl.getPlainText(), self.page))


_FOOTER = "LULC Change Detection - Random Forest"


def _page_deco(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666"))
    if doc.page > 1:
        canvas.drawString(2 * cm, 1.2 * cm, _FOOTER)
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.setStrokeColor(colors.HexColor("#c7ced8"))
        canvas.line(2 * cm, 1.6 * cm, A4[0] - 2 * cm, 1.6 * cm)
    canvas.restoreState()


def _img(path: Path, width_cm: float, tmp_dir: Path, max_px: int = 1400):
    """Embed an image scaled to width; downsample very large PNGs to keep the PDF small."""
    p = Path(path)
    with PILImage.open(p) as im:
        w, h = im.size
        if w > max_px:
            im2 = im.resize((max_px, int(h * max_px / w)), PILImage.LANCZOS)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            q = tmp_dir / (p.stem + "_r.png")
            im2.save(q, optimize=True)
            p, w, h = q, im2.size[0], im2.size[1]
    return Image(str(p), width=width_cm * cm, height=width_cm * cm * h / w)


def _table(data, col_widths=None, header_rows=1, font=8, zebra=True, align_right_from=1, bold_last=False):
    ss = _styles()
    rows = []
    for r_i, row in enumerate(data):
        rows.append([Paragraph(str(c), ss["CellB"] if r_i < header_rows else ss["Cell"]) for c in row])
    t = Table(rows, colWidths=col_widths, repeatRows=header_rows)
    st = [
        ("BACKGROUND", (0, 0), (-1, header_rows - 1), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, header_rows - 1), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b8c0cc")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if zebra:
        for i in range(header_rows, len(data)):
            if (i - header_rows) % 2 == 1:
                st.append(("BACKGROUND", (0, i), (-1, i), GREY))
    t.setStyle(TableStyle(st))
    # white header text (Paragraph ignores TEXTCOLOR) -> restyle header paragraphs
    for r_i in range(header_rows):
        for c_i, cell in enumerate(rows[r_i]):
            cell.style = ParagraphStyle("hdr", parent=ss["CellB"], textColor=colors.white)
    if bold_last:
        for c in rows[-1]:
            c.style = ss["CellB"]
    return t


# --------------------------------------------------------------------------
def build_report(cfg: dict, paths: Paths, meta: dict, log) -> Path:
    global _FOOTER
    ss = _styles()
    y0, y1 = cfg["years"][0], cfg["years"][-1]
    tmp = paths.intermediate / "report_tmp"
    out_pdf = paths.report_pdf
    prj = cfg["project"]
    city, state = prj["city"], prj["state"]
    area_name = prj.get("study_area", city)               # e.g. "Pune Municipal Corporation (PMC) limits"
    sen = sensor_info(cfg)
    res_m = sen["res"]
    slug = paths.slug
    backend = cfg["satellite"]["backend"].lower()
    is_landsat = backend == "landsat"
    _FOOTER = f"{city} LULC Change Detection - {sen['short']}, Random Forest"

    area = pd.read_csv(paths.stats / "area_statistics.csv")
    summ = pd.read_csv(paths.stats / "change_summary.csv")
    det = pd.read_csv(paths.stats / "transition_details.csv")
    tmat = pd.read_csv(paths.stats / "transition_matrix.csv", index_col=0)
    acc = pd.read_csv(paths.accuracy / "accuracy_metrics.csv")
    acc_json = json.loads((paths.accuracy / "accuracy_report.json").read_text(encoding="utf-8"))
    imp = pd.read_csv(paths.models / "feature_importance.csv")
    cat = {y: pd.read_csv(paths.intermediate / f"scene_catalog_{y}.csv") for y in cfg["years"]}

    def _harmonisation_sentence() -> str:
        """Describe what the radiometric-offset check actually found (from the scene catalogues)."""
        parts = []
        for y in cfg["years"]:
            c = cat[y]
            if "radiometry_ok" in c.columns:                      # Landsat catalogue
                u = c[c["used"].astype(bool)]
                if not u.empty:
                    parts.append(f"{y}: {int(u['radiometry_ok'].astype(bool).sum())} of {len(u)} scenes passed "
                                 f"(median 1st-percentile SWIR2 reflectance {u['swir2_p1_refl'].median():.3f})")
                continue
            if "offset_declared_dn" not in c.columns:
                continue
            u = c[c["used"].astype(bool)]
            if u.empty:
                continue
            decl = int((u["offset_declared_dn"].fillna(0) != 0).sum())
            appl = int((u["offset_applied_dn"].fillna(0) != 0).sum())
            p1 = u.loc[u["offset_declared_dn"].fillna(0) != 0, "swir22_p1_dn"].median()
            if decl == 0:
                parts.append(f"{y}: none of the {len(u)} scenes declares an offset (baselines "
                             f"{', '.join(sorted(u['processing_baseline'].astype(str).unique()))})")
            else:
                parts.append(f"{y}: {decl} of {len(u)} scenes declare a -1000 DN offset, which the pixel data "
                             f"confirmed for {appl} of them (median 1st-percentile SWIR2 DN of those scenes = {p1:.0f}; "
                             f"values far below 1000 mean the offset is not present in the file)")
        return "; ".join(parts)

    A = area[area["class"] != "TOTAL"].copy()
    A["class_id"] = A["class_id"].astype(int)
    T = area[area["class"] == "TOTAL"].iloc[0]
    st = meta["statistics"]
    boundary = meta["boundary"]
    acq, comp, trn, ref = meta["acquisition"], meta["composite"], meta["training"], meta["reference"]
    accm = meta["accuracy"]
    chg = meta["change"]
    pre = meta["preprocessing"]
    ch_df = det[det["type"] == "changed"].sort_values("area_ha", ascending=False)

    def _cs(y, key, fmt_):
        v = comp.get(str(y), {}).get(key)
        return fmt_.format(v) if v is not None else "n/a"

    def row(c):
        return A[A["class_id"] == c].iloc[0]
    bu, ve, ag, wa, ba = (row(c) for c in CLASS_IDS)
    total_ha = float(T[f"area_{y0}_ha"])

    def delta_phrase(r):
        d, p = r["net_change_ha"], r["pct_change_vs_start"]
        verb = "increased" if d > 0 else "decreased"
        return (f"{verb} from {_fmt(r[f'area_{y0}_ha'])} ha to {_fmt(r[f'area_{y1}_ha'])} ha "
                f"({_signed(d)} ha, {_signed(p, 1)} %)")

    oa_p = accm["by_year"]
    oa_text = ", ".join(f"{y}: {100 * v['overall_accuracy']:.1f} %" for y, v in oa_p.items())
    top3 = ch_df.head(3)

    # classes whose measured precision is too low for their net change to be told apart from classification error
    _pa = acc[(acc["design"] == "proportional") & (acc["scope"] == "class")]
    _u = {y: _pa[_pa["year"].astype(str) == str(y)].set_index("class_id")["precision_users_accuracy"] for y in (y0, y1)}
    weak_cls, strong_cls = [], []
    for r_ in A.itertuples():
        c_ = int(r_.class_id)
        if c_ in _u[y0].index and c_ in _u[y1].index:
            (weak_cls if min(_u[y0][c_], _u[y1][c_]) < 0.8 else strong_cls).append(
                (r_._2, min(_u[y0][c_], _u[y1][c_]), max(_u[y0][c_], _u[y1][c_])))
    weak_txt = ", ".join(f"{n.lower()} ({a * 100:.0f}-{b * 100:.0f} %)" for n, a, b in weak_cls
                         ) if weak_cls else ""
    reliab_note = (f"The per-class precision of {weak_txt} is low in the proportional validation sample, so the net "
                   f"changes reported for these classes are of the same size as the expected classification error and "
                   f"are indicative only (see Section 20); the more robust results are those of the high-precision "
                   f"classes ({', '.join(n.lower() for n, _, _ in strong_cls)}). " if weak_cls else "")

    doc = _Doc(str(out_pdf), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
               bottomMargin=2.1 * cm, title=f"Land Use / Land Cover Change Detection and Urban Growth - {city}",
               author=cfg.get("report", {}).get("author") or "LULC pipeline", subject="LULC change detection")
    W = A4[0] - 4 * cm
    S = []
    P = lambda t, s="Body": S.append(Paragraph(t, ss[s]))
    ug = meta["urban_growth"]
    bnd_src = boundary.get("source", "")
    km2 = boundary["area_km2_utm"]
    km2_digitised = km2 - boundary.get("holes_filled_km2", 0.0)
    _mon = {"01": "January", "02": "February", "03": "March", "04": "April", "05": "May", "06": "June", "07": "July",
            "08": "August", "09": "September", "10": "October", "11": "November", "12": "December"}
    season_txt = (f"{_mon[cfg['periods'][y0]['start'][5:7]]}-{_mon[cfg['periods'][y0]['end'][5:7]]}")

    # ---- 1. title page ----------------------------------------------------------
    S.append(Spacer(1, 3.2 * cm))
    P("Land Use / Land Cover (LULC) Change Detection and Urban Growth Analysis Using Satellite Imagery", "TitleBig")
    S.append(Spacer(1, 0.6 * cm))
    P(f"{city}, {state}, India<br/>Study area: {area_name}<br/>{y0} vs {y1}", "Sub")
    S.append(Spacer(1, 1.2 * cm))
    S.append(_img(paths.classified / f"lulc_{y0}_vs_{y1}_side_by_side.png", 15.5, tmp))
    S.append(Spacer(1, 1.0 * cm))
    rep = cfg.get("report") or {}
    lines = [f"Data: {sen['long']}, {res_m} m, season {season_txt}",
             "Method: Random Forest classification and post-classification change detection"]
    for k, lab in (("author", "Prepared by"), ("institution", "Institution"), ("guide", "Guide")):
        if rep.get(k):
            lines.insert(0, f"{lab}: {rep[k]}")
    lines.append(f"Report generated: {date.today():%d %B %Y}")
    P("<br/>".join(lines), "Sub")
    S.append(PageBreak())

    # ---- table of contents -----------------------------------------------------------
    P("Contents", "H1x")
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("toc0", fontSize=10.5, leading=17, leftIndent=8, firstLineIndent=-8)]
    S.append(toc)
    S.append(PageBreak())

    # ---- 2. abstract ------------------------------------------------------------------
    P("2. Abstract", "H1x")
    P(f"This project quantifies land use / land cover (LULC) change and urban expansion in {city}, {state}, between "
      f"{y0} and {y1}. The study area is the <b>{area_name}</b> ({_fmt(km2)} km&sup2;) - the municipal city, <i>not</i> "
      f"the wider Pune Metropolitan Region - and the <i>same fixed boundary</i> and the same {res_m} m analysis grid "
      f"({boundary['grid']['width']} &times; {boundary['grid']['height']} pixels, {_fmt(boundary['pixels_in_district'])} "
      f"inside the boundary) are used for both years. Imagery is {sen['long']} for both years. For each epoch a cloud- and "
      f"shadow-masked median composite of the same {season_txt} season was built from "
      f"{acq[str(y0)]['n_scenes_used']} ({y0}) and {acq[str(y1)]['n_scenes_used']} ({y1}) scenes and complemented by NDVI, "
      f"NDWI and NDBI. A single Random Forest classifier ({trn['rf_params']['n_estimators']} trees), trained on "
      f"spatially separated reference samples on which four independent global land-cover products agree, mapped five "
      f"classes - built-up, vegetation/forest, agriculture, water and barren land - for both years. Pixel-by-pixel "
      f"post-classification comparison shows that {_fmt(st['changed_ha'])} ha ({st['changed_pct']:.1f} %) of the study "
      f"area changed class. <b>Built-up area {delta_phrase(bu)}</b>, from {ug['builtup_share_start_pct']:.1f} % to "
      f"{ug['builtup_share_end_pct']:.1f} % of the study area; agricultural land {delta_phrase(ag)}; vegetation/forest "
      f"{delta_phrase(ve)}; water bodies {delta_phrase(wa)}; barren land {delta_phrase(ba)}. Agreement with the "
      f"spatially independent validation samples was {oa_text} (overall accuracy). {reliab_note}"
      f"Because the reference labels are derived from existing land-cover products (2017-2023) and not from field "
      f"survey, the accuracy figures describe agreement with those products on stable land and must be read together "
      f"with the limitations in Section 21.")

    # ---- 3. introduction ------------------------------------------------------------
    P("3. Introduction", "H1x")
    if is_landsat:
        sensor_intro = ("The Landsat programme provides the longest continuous record of 30 m multispectral imagery "
                        "(Roy et al., 2014); the Operational Land Imager (OLI) on Landsat 8 (since 2013) and Landsat 9 "
                        "(since 2021) is radiometrically consistent between the two satellites, and the USGS Collection 2 "
                        "Level-2 product provides atmospherically corrected surface reflectance (Vermote et al., 2016) "
                        "suitable for comparing epochs almost a decade apart.")
    else:
        sensor_intro = ("The Copernicus Sentinel-2 mission (Drusch et al., 2012) delivers 10-20 m multispectral imagery "
                        "every five days with two satellites, and its Level-2A product provides atmospherically "
                        "corrected surface reflectance suitable for time-series comparison.")
    P("Land use / land cover (LULC) describes how the land surface is covered (vegetation, water, bare soil, "
      "buildings) and how people use it (cropland, settlements). Monitoring LULC change is essential for urban "
      "planning, water and agricultural management and environmental assessment. Satellite remote sensing "
      "provides repeatable, consistent, wall-to-wall observations that make city-scale change analysis possible "
      "at low cost. " + sensor_intro)
    P("Machine-learning classifiers such as Random Forest (Breiman, 2001) have become standard for LULC mapping "
      "because they cope well with correlated spectral features, are robust to noisy training data and provide "
      "feature-importance diagnostics. Post-classification comparison (Lu et al., 2004) then identifies not only "
      "<i>where</i> change occurred but also <i>from-to</i> class transitions.")

    P("4. Problem statement", "H1x")
    P(f"{city} is one of India's fastest-growing cities. Residential, commercial and industrial development, new "
      "infrastructure and the municipal annexation of surrounding villages have pushed the urban fabric outwards into "
      "farmland, grassland and hill-slope vegetation. Quantitative, spatially explicit and reproducible information on "
      "how much built-up land was added, and which land-cover classes it replaced, is needed to discuss this expansion "
      "with evidence. This project builds a fully automated, open-data workflow that produces such information for "
      f"{y0} and {y1} using <i>one fixed study-area boundary for both years</i>, and documents its uncertainty.")

    P("5. Objectives", "H1x")
    for t in [f"Define one fixed, documented study-area boundary for {city} and use it unchanged for {y0} and {y1}.",
              f"Obtain real {sen['short']} surface-reflectance imagery for {y0} and {y1} using the same seasonal window, "
              "sensor family, processing level and spatial resolution.",
              "Pre-process the imagery: cloud/shadow masking, median compositing, clipping and alignment "
              "to a common grid.",
              "Derive NDVI, NDWI and NDBI spectral indices.",
              "Train a Random Forest classifier on reference samples and classify both years into five LULC classes.",
              "Detect change pixel-by-pixel, build the from-to transition matrix and quantify areas in hectares, with "
              "emphasis on built-up expansion.",
              "Assess classification accuracy on spatially independent validation samples and document limitations.",
              "Publish results as GeoTIFF/PNG maps, CSV tables, an interactive Streamlit dashboard and this report."]:
        P("&bull; " + t)

    # ---- study area -----------------------------------------------------------------------
    P("6. Study area", "H1x")
    bb = boundary["bounds_wgs84"]
    P(f"{city} lies on the Deccan plateau of western Maharashtra, at the confluence of the Mula and Mutha rivers, at "
      f"roughly 560 m above sea level in the rain shadow of the Western Ghats. The study area extends between "
      f"approximately {bb[1]:.2f}&deg;-{bb[3]:.2f}&deg;N and {bb[0]:.2f}&deg;-{bb[2]:.2f}&deg;E. The climate is "
      f"tropical wet-and-dry with most of the roughly 700 mm annual rainfall falling between June and September, so "
      f"January-March is a dry, mostly clear-sky season well suited to optical remote sensing. Hills and ridge-line "
      f"vegetation, the Mula-Mutha river corridor, the Khadakwasla reservoir and the airport and cantonment lands "
      f"are conspicuous features; farmland and open land remain mainly towards the eastern and southern edges.")
    P("<b>Which boundary is used - and which is not.</b> Two very different areas are commonly called 'Pune': the "
      "<b>Pune Municipal Corporation (PMC)</b> - the municipal city - and the <b>Pune Metropolitan Region (PMR, "
      "administered by PMRDA)</b>, a region of roughly 7,000 km&sup2; that also contains Pimpri-Chinchwad, Hinjewadi and "
      "many other towns and villages. These are never mixed in this project:")
    rows = [["Item", "Definition used in this study"],
            ["Study area", f"<b>{area_name}</b> - the city of {city}, <b>not</b> the Pune Metropolitan Region"],
            ["Boundary source", bnd_src],
            ["Licence", boundary.get("license", "-")],
            ["Boundary vintage", "PMC limits at the 2022 municipal-election delimitation: 58 wards, including the 11 "
             "villages merged into PMC in 2017 and the 23 villages merged in 2021"],
            ["Construction", f"58 ward polygons dissolved into one polygon ({_fmt(km2_digitised, 1)} km&sup2; as "
             f"digitised); {boundary.get('holes_filled', 0)} interior enclaves (the cantonment areas, which have their "
             f"own administration but are surrounded by the city and lie inside the urban fabric) were filled so that the "
             f"study area is one continuous city extent: <b>{_fmt(km2, 1)} km&sup2;</b> "
             f"(+{_fmt(boundary.get('holes_filled_km2', 0), 1)} km&sup2;)"],
            ["Not included", "Pimpri-Chinchwad Municipal Corporation, Hinjewadi, Wagholi, Talegaon and all other areas "
             "outside the PMC limits; the rest of the PMRDA region and Pune district"],
            ["Used for", f"<b>both {y0} and {y1}</b>: the same polygon, the same {res_m} m UTM 43N grid "
             f"({boundary['grid']['width']} &times; {boundary['grid']['height']} px) and the same "
             f"{_fmt(boundary['pixels_in_district'])} valid pixels in both years"]]
    S.append(_table(rows, [3.4 * cm, 13.6 * cm], zebra=True))
    P("Table A. Study-area definition.", "Cap")
    P(f"Because one fixed boundary is applied to both years, the {y0} analysis also covers the villages that were "
      f"administratively outside PMC in {y0} (they joined in 2017 and 2021). The analysis therefore measures land "
      f"change within <i>today's</i> city limits and not within the limits that applied in {y0}; the change statistics "
      f"are comparable between the two dates precisely because the area is identical.")
    S.append(_img(paths.satellite / f"{slug}_{y1}_rgb.png", 11.5, tmp))
    P(f"Figure 1. {city} ({area_name}): {sen['short']} true-colour composite, {y1} (outline = study-area boundary).", "Cap")

    # ---- data source -----------------------------------------------------------------------------
    P("7. Satellite data source", "H1x")
    a0, a1 = acq[str(y0)], acq[str(y1)]
    if is_landsat:
        P(f"Data are <b>{sen['long']}</b> scenes (USGS Landsat Collection 2 Level-2, Tier 1; surface reflectance produced "
          f"with the LaSRC atmospheric correction, Vermote et al., 2016), retrieved through the open SpatioTemporal Asset "
          f"Catalog (STAC) of the Microsoft Planetary Computer, which serves the USGS cloud-optimised GeoTIFFs with a free "
          f"anonymous access token (no account is required). The sensor is the same OLI instrument design on Landsat 8 "
          f"({y0}) and on Landsat 8 and 9 ({y1}), so both epochs use the same bands, the same 30 m resolution and the same "
          f"processing level (L2SP) - which makes the comparison radiometrically consistent.")
        P(f"<b>Why Landsat and not Sentinel-2?</b> Sentinel-2 Level-2A data over {city} are not available for {y0}: in the "
          f"open Earth Search archive the first Sentinel-2 L2A scene over the study area dates from January 2017. Using "
          f"Sentinel-2 for {y1} and a different sensor for {y0} would mix sensors, resolutions and processors and make the "
          f"change statistics incomparable, so Landsat 8/9 OLI - the only freely available surface-reflectance product "
          f"covering both years with identical characteristics - is used for <i>both</i> years. Landsat 7 ETM+ was "
          f"deliberately excluded because its scan-line corrector failure produces striping. The same seasonal window "
          f"({season_txt}, the dry, mostly cloud-free winter-spring season) was used in both years.")
    else:
        P(f"Data are Sentinel-2 MSI Level-2A (Sen2Cor-corrected bottom-of-atmosphere reflectance) products. "
          f"The primary source specified for the project is Google Earth Engine "
          f"(<i>COPERNICUS/S2_SR_HARMONIZED</i>). "
          + ("In this run the imagery was retrieved from the equivalent open ESA L2A archive on AWS through the "
             "Earth Search STAC API (Element 84), because Earth Engine requires a one-time account authentication. The "
             "'harmonisation' step of the Earth Engine collection - removal of the +1000 DN offset introduced with "
             "processing baseline 04.00 - was reproduced, but only where the offset is physically present in the pixel "
             "values (see Section 9). "
             if a0.get("backend") == "stac" else
             "Composites were generated in Google Earth Engine and exported on the project grid. ")
          + f"The same seasonal window ({season_txt}) was used for both epochs.")
    cc_lim = cfg["satellite"]["max_scene_cloud_cover"]
    rows = [["", str(y0), str(y1)],
            ["Season window", f"{a0['window']['start']} to {a0['window']['end']}", f"{a1['window']['start']} to {a1['window']['end']}"],
            [f"Scenes found (cloud < {cc_lim} %)", str(a0.get("n_scenes_found", "-")), str(a1.get("n_scenes_found", "-"))],
            ["Scenes used in composite", str(a0.get("n_scenes_used", "-")), str(a1.get("n_scenes_used", "-"))],
            ["First / last scene (UTC)", f"{a0.get('first_scene', '-')[:10]} / {a0.get('last_scene', '-')[:10]}",
             f"{a1.get('first_scene', '-')[:10]} / {a1.get('last_scene', '-')[:10]}"]]
    if is_landsat:
        _pl = lambda a: ", ".join(f"{k.replace('landsat-', 'Landsat ')} ({v})" for k, v in sorted(a.get("platforms", {}).items()))
        rows += [["Satellites (scenes)", _pl(a0), _pl(a1)],
                 ["WRS-2 path/row", ", ".join(a0.get("tiles", [])), ", ".join(a1.get("tiles", []))],
                 ["Correction level / collection tier", ", ".join(a0.get("baselines", [])) + " / Tier 1",
                  ", ".join(a1.get("baselines", [])) + " / Tier 1"],
                 ["Scenes passing radiometry check", f"{a0.get('radiometry_checks_passed', '-')} of {a0.get('n_scenes_used', '-')}",
                  f"{a1.get('radiometry_checks_passed', '-')} of {a1.get('n_scenes_used', '-')}"]]
    else:
        rows += [["MGRS tiles", ", ".join(a0.get("tiles", [])), ", ".join(a1.get("tiles", []))],
                 ["Processing baselines", ", ".join(a0.get("baselines", [])), ", ".join(a1.get("baselines", []))]]
    rows += [["Mean scene cloud cover", f"{a0.get('mean_scene_cloud_pct', float('nan')):.2f} %",
              f"{a1.get('mean_scene_cloud_pct', float('nan')):.2f} %"],
             ["Median clear observations / pixel", _cs(y0, "obs_median", "{:.0f}"), _cs(y1, "obs_median", "{:.0f}")],
             ["Pixels without any clear observation", _cs(y0, "pct_without_valid_obs", "{:.3f} %"),
              _cs(y1, "pct_without_valid_obs", "{:.3f} %")]]
    S.append(_table(rows, [5.6 * cm, 5.7 * cm, 5.7 * cm], align_right_from=1))
    P(f"Table 1. {sen['short']} data actually used for each epoch (from the generated scene catalogues, "
      f"<i>outputs/intermediate/scene_catalog_*.csv</i>).", "Cap")

    # ---- methodology ----------------------------------------------------------------------------------
    P("8. Methodology", "H1x")
    P(f"The workflow (implemented in Python; every step is executed by <i>run_pipeline.py</i>) consists of: "
      f"(1) study-area boundary acquisition (one polygon and one grid for both years); (2) {sen['short']} scene search "
      f"and cloud/shadow masking; (3) median compositing, clipping and grid alignment; (4) spectral indices; "
      f"(5) reference-label preparation from four global land-cover products; (6) spatially separated "
      f"training/validation sampling and Random Forest training; (7) classification of both composites with the same "
      f"model; (8) pixel-by-pixel change detection, transition matrix and built-up change analysis; (9) area statistics; "
      f"(10) accuracy assessment; (11) maps, charts, dashboard and this report.")
    P("9. Pre-processing", "H1x")
    if is_landsat:
        P(f"<b>Cloud and shadow masking.</b> The Landsat <i>QA_PIXEL</i> band was used to remove fill pixels, dilated "
          f"cloud, cirrus, cloud, cloud shadow and snow/ice (bits 0-5); the mask was dilated by "
          f"{cfg['satellite']['cloud_mask_dilation_px']} pixel(s) ({res_m} m each) to remove cloud edges. "
          f"<b>Surface reflectance.</b> Level-2 digital numbers were converted to reflectance with the official scale "
          f"factors (reflectance = DN &times; 2.75&times;10<super>-5</super> - 0.2). As a safeguard against processing "
          f"or scaling differences between the two epochs, every scene had to pass a plausibility test (1st percentile of "
          f"valid SWIR2 reflectance within &plusmn;0.10 of zero and band medians between 0 and 0.7). Result - "
          f"{_harmonisation_sentence()}. "
          f"<b>Resolution and grid.</b> Landsat bands are natively 30 m. All scenes were read directly on the study-area "
          f"grid, a single {boundary['grid']['width']} &times; {boundary['grid']['height']} pixel UTM zone 43N (EPSG:32643) "
          f"grid whose origin is snapped to the Landsat pixel lattice, so no resampling is involved and both years are on "
          f"exactly the same grid. <b>Compositing.</b> The per-pixel median of all clear observations was taken "
          f"independently for every band, which suppresses residual cloud, shadow and haze. <b>Clipping and NoData.</b> "
          f"Pixels outside the study-area polygon and pixels with no clear observation are NoData (0 in the composite, "
          f"-9999 in float products) and are excluded from classification and statistics; the number of valid pixels "
          f"is identical in both years ({_fmt(boundary['pixels_in_district'])}).")
    else:
        P(f"<b>Cloud and shadow masking.</b> The Sentinel-2 Scene Classification Layer (SCL) was used to remove no-data, "
          f"saturated/defective pixels, cloud shadow, medium- and high-probability cloud, thin cirrus and snow/ice; the "
          f"mask was dilated by {cfg['satellite']['cloud_mask_dilation_px']} pixels to remove cloud edges. "
          f"<b>Harmonisation.</b> Reflectance = DN &times; 0.0001, after removing the +1000 DN processing-baseline-04 "
          f"offset <i>where it is present</i> (subtracted only if the first percentile of valid SWIR2 DN is at least "
          f"900). Result - {_harmonisation_sentence()}. "
          f"<b>Resolution and grid.</b> All bands lie on one {boundary['grid']['width']} &times; "
          f"{boundary['grid']['height']} pixel UTM zone 43N (EPSG:32643) {res_m} m grid. "
          f"<b>Compositing.</b> The per-pixel median of all clear observations was taken independently for every band. "
          f"<b>Clipping and NoData.</b> Pixels outside the study-area polygon and pixels with no clear observation are "
          f"NoData and are excluded from classification and statistics.")
    S.append(_img(paths.figures / "composites_side_by_side.png", 16.5, tmp))
    P(f"Figure 2. Median composites of {y0} and {y1} (true colour).", "Cap")

    P("10. Spectral indices", "H1x")
    bn = ({"B": "OLI 2", "G": "OLI 3", "R": "OLI 4", "N": "OLI 5", "S1": "OLI 6", "S2": "OLI 7"} if is_landsat else
          {"B": "B2", "G": "B3", "R": "B4", "N": "B8", "S1": "B11", "S2": "B12"})
    P(f"Three normalised-difference indices were computed from the composites (surface reflectance 0-1): "
      f"<b>NDVI</b> = (NIR - Red) / (NIR + Red) (Rouse et al., 1974) for vegetation vigour; <b>NDWI</b> = "
      f"(Green - NIR) / (Green + NIR) (McFeeters, 1996) for open water; and <b>NDBI</b> = (SWIR1 - NIR) / (SWIR1 + NIR) "
      f"(Zha et al., 2003) for built-up and bare surfaces. With {sen['short']} bands: Green = {bn['G']}, Red = {bn['R']}, "
      f"NIR = {bn['N']}, SWIR1 = {bn['S1']}.")
    rows = [["Index", f"{y0} mean (std)", f"{y1} mean (std)"]]
    for n in ("NDVI", "NDWI", "NDBI"):
        rows.append([n, f"{pre[str(y0)][n]['mean']:.3f} ({pre[str(y0)][n]['std']:.3f})",
                     f"{pre[str(y1)][n]['mean']:.3f} ({pre[str(y1)][n]['std']:.3f})"])
    S.append(_table(rows, [4 * cm, 6.5 * cm, 6.5 * cm]))
    P(f"Table 2. Study-area-wide statistics of the spectral indices ({area_name}).", "Cap")
    S.append(_img(paths.figures / "spectral_indices.png", 16.8, tmp))
    P("Figure 3. NDVI, NDWI and NDBI maps for both years.", "Cap")

    # ---- Random Forest ------------------------------------------------------------------------------------
    P("11. Random Forest classification", "H1x")
    feat_txt = ", ".join(trn["features"]) if trn.get("features") else "6 bands + NDVI, NDWI, NDBI"
    relaxed = ref.get("consensus_relaxed_classes") or {}
    rel_txt = ", ".join(CLASS_NAMES[int(k)].lower() for k in relaxed)
    n_lay = len(ref.get("layers", []))
    P(f"<b>Classes:</b> 0 Built-up area, 1 Vegetation/Forest, 2 Agricultural land, 3 Water bodies, 4 Barren land. "
      f"<b>Features</b> ({len(trn.get('features', [])) or 9}): {feat_txt}  (the six surface-reflectance bands "
      f"{sen['bands']}, plus the three indices). <b>Reference labels.</b> No field-survey or {y0}-dated reference data "
      f"exist for {city}, so labels were derived from existing global land-cover products. A pixel is used as a "
      f"training/validation label only if <i>all {n_lay} products</i> - {', '.join(ref.get('layers', []))} - assign it to the "
      f"same project class (their 10 m sub-pixels inside the {res_m} m cell must also be pure). Requiring agreement "
      f"between products dated 2017 to 2023 keeps only land whose class did not change in the interval, so the labels "
      f"are valid for both {y0} and {y1}; land that was converted in between (for example new built-up) is deliberately "
      f"left out instead of being labelled with the wrong class in one of the years. Class mapping: WorldCover Tree "
      f"cover, Shrubland, Grassland and Esri Trees, Rangeland &rarr; Vegetation/Forest; Cropland and Esri Crops &rarr; "
      f"Agricultural land; Built-up and Esri Built area &rarr; Built-up area; Bare/sparse vegetation and Esri Bare "
      f"ground &rarr; Barren land; Permanent water, Herbaceous wetland and Esri Water, Flooded vegetation &rarr; Water bodies (Zanaga et al., 2021; 2022; Karra et al., "
      f"2021). The consensus covers {ref['usable_reference_pct_of_district']:.1f} % of the study area. The two WorldCover "
      f"versions alone agree on {ref['agreement_2020_vs_2021_pct']:.1f} % of the pixels where both are mapped."
      + (f" For {rel_txt}, the four-way consensus left too few pixels (fewer than {cfg['reference'].get('min_consensus_px', 3000):,}), "
         f"so the WorldCover 2020/2021 agreement (excluding any pixel Esri maps as built-up) was used instead." if relaxed else ""))
    P(f"The study area was divided into {trn['n_blocks']} spatial blocks of {trn['block_size_m'] / 1000:.0f} &times; "
      f"{trn['block_size_m'] / 1000:.0f} km; {trn['n_validation_blocks']} blocks were reserved for validation and never "
      f"used for training. Training used a class-stratified random sample "
      f"({', '.join(f'{CLASS_SHORT[int(k)]}: {v:,}' for k, v in trn['train_per_class'].items())} locations, each read from "
      f"<i>both</i> composites, i.e. {trn['n_train_rows']:,} training rows). One model was trained and applied to both years, "
      f"guaranteeing a consistent classification approach. Settings: {trn['rf_params']['n_estimators']} trees, "
      f"max_features = {trn['rf_params']['max_features']}, min_samples_leaf = {trn['rf_params']['min_samples_leaf']}, "
      f"class_weight = {trn['rf_params']['class_weight']}. The out-of-bag accuracy is {100 * trn['oob_accuracy']:.1f} %, and "
      f"five-fold spatial-block cross-validation gave {100 * trn['cv_spatial_oa_mean']:.1f} % "
      f"(&plusmn; {100 * trn['cv_spatial_oa_std']:.1f}) overall accuracy.")
    if trn.get("prior_correction"):
        pr = trn["pi_real"]
        P(f"<b>Prior correction.</b> The training sample is class-balanced, whereas real land cover in the study area is "
          f"very unevenly distributed between classes; a classifier trained on balanced data over-predicts rare classes. The class "
          f"probabilities were therefore re-weighted by (real prevalence / training prevalence)<super>&alpha;</super> "
          f"(Saerens et al., 2002) with &alpha; = {trn['prior_alpha']:.1f}. &alpha; was selected automatically "
          f"(0 = no correction, 1 = full Bayesian correction) by maximising the prevalence-weighted macro-F1 of "
          f"out-of-fold predictions in the spatial cross-validation on the <i>training</i> blocks only - the independent "
          f"validation blocks played no part in this choice. Real prevalence was taken from the stable reference "
          f"labels ({', '.join(f'{CLASS_SHORT[int(k)]} {100 * v:.1f} %' for k, v in pr.items())}). The same weights "
          f"are applied to both years and to the validation scoring.")
    S.append(_img(paths.figures / "feature_importance.png", 10.5, tmp))
    top_f = imp.iloc[0]
    P(f"Figure 4. Feature importance; the most informative feature is {top_f['feature']} "
      f"({100 * top_f['importance']:.1f} %).", "Cap")

    # ---- classified maps ---------------------------------------------------------------------------------------
    P(f"12. Classified map - {y0}", "H1x")
    S.append(_img(paths.lulc_png(y0), 15.8, tmp))
    P(f"Figure 5. LULC map of {city} ({area_name}), {y0}.", "Cap")
    P(f"13. Classified map - {y1}", "H1x")
    S.append(_img(paths.lulc_png(y1), 15.8, tmp))
    P(f"Figure 6. LULC map of {city} ({area_name}), {y1}.", "Cap")

    # ---- change ------------------------------------------------------------------------------------------------------
    P("14. Change-detection maps", "H1x")
    P(f"The two classified rasters were verified to share an identical CRS, affine transform, shape and valid-pixel mask before "
      f"being compared pixel by pixel. A pixel is <i>changed</i> if its class differs between {y0} and {y1}. In total "
      f"<b>{_fmt(st['changed_ha'])} ha ({st['changed_pct']:.2f} %)</b> changed and <b>{_fmt(st['unchanged_ha'])} ha "
      f"({st['unchanged_pct']:.2f} %)</b> stayed in the same class (area computed on {_fmt(st['total_ha'])} ha classified in both years).")
    S.append(_img(paths.change / "binary_change_map.png", 14.8, tmp))
    P("Figure 7. Binary change map (changed vs unchanged).", "Cap")
    S.append(_img(paths.change / "transition_map.png", 14.8, tmp))
    P("Figure 8. Detailed transition map; colours show the ten largest from-to transitions.", "Cap")

    P("15. Transition matrix", "H1x")
    names = [CLASS_SHORT[c] for c in CLASS_IDS]
    tm = tmat.copy()
    rows = [[f"From {y0} \\ To {y1}"] + names + ["Total"]]
    for i, c in enumerate(CLASS_IDS):
        rows.append([names[i]] + [_fmt(tm.iloc[i, j], 0) for j in range(5)] + [_fmt(tm.iloc[i, 5], 0)])
    rows.append([f"Total {y1}"] + [_fmt(tm.iloc[5, j], 0) for j in range(5)] + [_fmt(tm.iloc[5, 5], 0)])
    S.append(_table(rows, [3.4 * cm] + [2.2 * cm] * 5 + [2.6 * cm], bold_last=True))
    P(f"Table 3. Transition matrix in hectares (rows = class in {y0}, columns = class in {y1}; diagonal = unchanged).", "Cap")
    rows = [["Transition", "Pixels", "Area (ha)", "% of study area"]]
    for r in ch_df.head(12).itertuples():
        rows.append([r.transition, _fmt(r.pixels), _fmt(r.area_ha, 1), f"{r.pct_of_study_area:.3f}"])
    S.append(_table(rows, [7 * cm, 3 * cm, 3.5 * cm, 3.5 * cm]))
    P("Table 4. The twelve largest class transitions (pixels, area, share of the study area).", "Cap")
    S.append(_img(paths.figures / "transition_matrix_heatmap.png", 11.5, tmp))
    P("Figure 9. Transition matrix heat-map.", "Cap")

    # ---- statistics --------------------------------------------------------------------------------------------------------
    P("16. Area statistics", "H1x")
    rows = [["Class", f"Pixels {y0}", f"Pixels {y1}", f"Area {y0} (ha)", f"Area {y1} (ha)", f"Share {y0}", f"Share {y1}"]]
    for r in A.itertuples():
        rows.append([CLASS_NAMES[r.class_id], _fmt(getattr(r, f"pixels_{y0}")), _fmt(getattr(r, f"pixels_{y1}")),
                     _fmt(getattr(r, f"area_{y0}_ha")), _fmt(getattr(r, f"area_{y1}_ha")),
                     f"{getattr(r, f'share_{y0}_pct'):.2f} %", f"{getattr(r, f'share_{y1}_pct'):.2f} %"])
    rows.append(["Total", _fmt(T[f"pixels_{y0}"]), _fmt(T[f"pixels_{y1}"]), _fmt(T[f"area_{y0}_ha"]),
                 _fmt(T[f"area_{y1}_ha"]), "100 %", "100 %"])
    S.append(_table(rows, [3.7 * cm, 2.1 * cm, 2.1 * cm, 2.4 * cm, 2.4 * cm, 2.1 * cm, 2.1 * cm], bold_last=True))
    P(f"Table 5a. Land-use classification table: pixel counts, area and share of the study area per class and year. "
      f"The total ({_fmt(T[f'pixels_{y0}'])} pixels) is identical in both years because both maps are computed on the same "
      f"grid and the same valid-pixel mask. Areas use the geodetically corrected pixel area (UTM scale factor, "
      f"{res_m} m &times; {res_m} m = {res_m * res_m / 1e4:.2f} ha nominal), so the total ({_fmt(T[f'area_{y0}_ha'] / 100, 1)} "
      f"km&sup2;) differs marginally from the polygon area ({_fmt(km2, 1)} km&sup2;), which counts partial edge pixels.", "Cap")
    rows = [["Class", f"{y0} (ha)", f"{y1} (ha)", "Gained (ha)", "Lost (ha)", "Net change (ha)", "Change (%)"]]
    for r in A.itertuples():
        rows.append([CLASS_NAMES[r.class_id], _fmt(getattr(r, f"area_{y0}_ha")), _fmt(getattr(r, f"area_{y1}_ha")),
                     _fmt(r.area_gained_ha), _fmt(r.area_lost_ha), _signed(r.net_change_ha), _signed(r.pct_change_vs_start, 1)])
    rows.append(["Total", _fmt(T[f"area_{y0}_ha"]), _fmt(T[f"area_{y1}_ha"]), _fmt(T["area_gained_ha"]),
                 _fmt(T["area_lost_ha"]), "0", "-"])
    S.append(_table(rows, [4 * cm, 2.1 * cm, 2.1 * cm, 2.2 * cm, 2.1 * cm, 2.5 * cm, 2 * cm], bold_last=True))
    P("Table 5b. Land-cover change by class. 'Gained' and 'Lost' are gross pixel-by-pixel gains and losses; 'Change (%)' "
      "is the net change relative to the area in the first year.", "Cap")

    # ---- urban growth ---------------------------------------------------------------------------------------------------------
    P("17. Urban growth and built-up change", "H1x")
    nyr = y1 - y0
    P(f"<b>Built-up area</b> grew from {_fmt(ug['builtup_start_ha'])} ha in {y0} ({ug['builtup_share_start_pct']:.1f} % of the "
      f"study area) to {_fmt(ug['builtup_end_ha'])} ha in {y1} ({ug['builtup_share_end_pct']:.1f} %): a net gain of "
      f"<b>{_fmt(ug['builtup_net_ha'])} ha ({_signed(ug['builtup_growth_pct'], 1)} %)</b>, i.e. about "
      f"{_fmt(ug['builtup_net_ha'] / nyr)} ha per year or {_fmt(ug['builtup_net_ha'] / 100, 1)} km&sup2; in {nyr} years. "
      f"The classification-based overlay shows {_fmt(ug['new_builtup_ha'])} ha that were <i>not</i> built-up in {y0} "
      f"but are built-up in {y1} ('new built-up'), {_fmt(ug['stable_builtup_ha'])} ha built-up in both years, and "
      f"{_fmt(ug['lost_builtup_ha'])} ha that are built-up in {y0} but not in {y1}.")
    src_ = sorted(ug["new_builtup_from_ha"].items(), key=lambda kv: -kv[1])
    P("The new built-up land replaced mainly " + ", ".join(
        f"{k.lower()} ({_fmt(v)} ha, {100 * v / ug['new_builtup_ha']:.0f} %)" for k, v in src_ if v > 0) + ". "
      "<b>How robust is this?</b> The <i>net</i> change in built-up area is the more reliable number: gross gain and "
      "gross loss each contain classification disagreement between the two maps, and the built-up 'loss' of "
      f"{_fmt(ug['lost_builtup_ha'])} ha is probably largely not real demolition but pixels that one of the two maps labels as "
      "vegetation or agriculture (for example tree-covered residential areas, vacant plots and fallow land in a "
      "mixed 30 m pixel). The gross 'new built-up' figure therefore over-states new construction as much as the "
      "'loss' figure over-states demolition; the net balance is the figure to quote.")
    S.append(_img(paths.figures / "builtup_change.png", 16.2, tmp))
    P(f"Figure 10. Built-up area in {y0} and {y1} (left) and the land-cover classes that were converted to or from "
      f"built-up (right).", "Cap")
    S.append(_img(paths.change / "urban_expansion_map.png", 14.2, tmp))
    P(f"Figure 11. Urban expansion map: new built-up land ({y0} &rarr; {y1}, red), land built-up in both years (grey) and "
      f"land built-up in {y0} but not in {y1} (blue).", "Cap")
    rings = ug.get("rings_from_centroid") or []
    if rings:
        rows = [["Distance from study-area centroid", "Area (ha)", f"Built-up {y0}", f"Built-up {y1}", "Net change (ha)",
                 "New built-up (ha)"]]
        for rg in rings:
            lab = (f"{rg['from_km']:.0f}-{rg['to_km']:.0f} km" if rg["to_km"] is not None else f"&gt; {rg['from_km']:.0f} km")
            rows.append([lab, _fmt(rg["area_ha"]), f"{100 * rg['builtup_start_ha'] / rg['area_ha']:.1f} %",
                         f"{100 * rg['builtup_end_ha'] / rg['area_ha']:.1f} %",
                         _signed(rg["builtup_end_ha"] - rg["builtup_start_ha"]), _fmt(rg["new_builtup_ha"])])
        S.append(_table(rows, [4.8 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.6 * cm, 2.6 * cm]))
        outer = [rg for rg in rings if rg["from_km"] >= 8]
        outer_share = 100 * sum(rg["new_builtup_ha"] for rg in outer) / max(ug["new_builtup_ha"], 1e-9)
        P(f"Table 5c. Built-up share and new built-up land in concentric zones around the centroid of the study area "
          f"(zones &ge; 8 km from the centroid hold {outer_share:.0f} % of the new built-up land). The centroid is a geometric "
          f"reference point, not the historic city centre.", "Cap")
        c0_ = rings[0]
        o_a = sum(rg["area_ha"] for rg in outer)
        o_s = 100 * sum(rg["builtup_start_ha"] for rg in outer) / o_a if o_a else float("nan")
        o_e = 100 * sum(rg["builtup_end_ha"] for rg in outer) / o_a if o_a else float("nan")
        c_s, c_e = 100 * c0_["builtup_start_ha"] / c0_["area_ha"], 100 * c0_["builtup_end_ha"] / c0_["area_ha"]
        P(f"<b>Spatial pattern.</b> The innermost zone (within {c0_['to_km']:.0f} km of the centroid) was already "
          f"{c_s:.0f} % built-up in {y0}; its built-up share changed by {c_e - c_s:+.1f} percentage points "
          f"({_signed(c0_['builtup_end_ha'] - c0_['builtup_start_ha'])} ha) - a change of this size in an already "
          f"saturated core is within classification noise (tree canopy, parks and bare plots inside dense "
          f"neighbourhoods) and should not be read as de-urbanisation. The expansion is a peripheral phenomenon: in the "
          f"zones &ge; 8 km from the centroid the built-up share rose from {o_s:.1f} % to {o_e:.1f} % of their area "
          f"({_signed(sum(rg['builtup_end_ha'] - rg['builtup_start_ha'] for rg in outer))} ha net).")

    P("18. Graphs and visualisations", "H1x")
    S.append(_img(paths.figures / "area_comparison_bar.png", 13.5, tmp))
    P("Figure 12. Area by class in both years.", "Cap")
    S.append(_img(paths.figures / "area_share_pies.png", 15, tmp))
    P("Figure 13. Share of the study area by class.", "Cap")
    S.append(_img(paths.figures / "net_change_bar.png", 12.5, tmp))
    P("Figure 14. Net change by class.", "Cap")
    S.append(_img(paths.figures / "gain_loss_bar.png", 13.5, tmp))
    P("Figure 15. Area gained and lost by class.", "Cap")
    S.append(_img(paths.figures / "top_transitions_bar.png", 13.5, tmp))
    P("Figure 16. Ten largest transitions.", "Cap")

    # ---- accuracy -----------------------------------------------------------------------------------------------------------------------
    P("19. Accuracy assessment", "H1x")
    P(f"The trained model was evaluated on {accm['n_validation_proportional']:,} (proportional random sample, per year) "
      f"validation locations from spatial blocks that were not used in training, and additionally on a class-balanced "
      f"sample (up to 2,000 locations per class) to obtain stable statistics for the rare classes. "
      f"<i>Reference = multi-product consensus labels (see Section 11): stable, pure pixels, valid for both years.</i> "
      f"The accuracy therefore measures how well the classifier reproduces the consensus of existing land-cover "
      f"products on land that did not change; it is <b>not</b> an independent field-survey accuracy and it does not "
      f"include newly built land, which by construction is absent from the labels.")
    rows = [["Design", "Year", "n", "Overall accuracy", "Kappa", "Macro F1"]]
    o = acc[acc["scope"] == "overall"]
    for r in o.itertuples():
        rows.append([r.design, str(r.year), _fmt(r.n_reference), f"{100 * r.overall_accuracy:.2f} %", f"{r.kappa:.3f}",
                     f"{r.macro_f1:.3f}"])
    S.append(_table(rows, [3.5 * cm, 2.2 * cm, 2.5 * cm, 3.4 * cm, 2.5 * cm, 2.5 * cm]))
    P("Table 6. Overall accuracy, Cohen's kappa and macro-averaged F1.", "Cap")
    for design in ("proportional", "balanced"):
        rows = [[f"Class ({design})", "n ref. " + str(y0), f"Precision {y0}", f"Recall {y0}", f"F1 {y0}",
                 f"Precision {y1}", f"Recall {y1}", f"F1 {y1}"]]
        c0 = acc[(acc["design"] == design) & (acc["scope"] == "class") & (acc["year"].astype(str) == str(y0))].set_index("class_id")
        c1 = acc[(acc["design"] == design) & (acc["scope"] == "class") & (acc["year"].astype(str) == str(y1))].set_index("class_id")
        for c in CLASS_IDS:
            c0.index = c0.index.astype(int); c1.index = c1.index.astype(int)
            rows.append([CLASS_NAMES[c], _fmt(c0.loc[c, "n_reference"]), f"{c0.loc[c, 'precision_users_accuracy']:.3f}",
                         f"{c0.loc[c, 'recall_producers_accuracy']:.3f}", f"{c0.loc[c, 'f1_score']:.3f}",
                         f"{c1.loc[c, 'precision_users_accuracy']:.3f}", f"{c1.loc[c, 'recall_producers_accuracy']:.3f}",
                         f"{c1.loc[c, 'f1_score']:.3f}"])
        S.append(_table(rows, [3.7 * cm, 1.7 * cm] + [1.9 * cm] * 6))
        P(f"Table 7{'a' if design == 'proportional' else 'b'}. Per-class precision (user's accuracy), recall (producer's "
          f"accuracy) and F1-score - {design} validation sample.", "Cap")
    S.append(_img(paths.accuracy / "confusion_matrix.png", 14.2, tmp))
    P("Figure 17. Confusion matrices (proportional validation sample).", "Cap")

    # ---- results & discussion ----------------------------------------------------------------------------------------------------------------
    P("20. Results and discussion", "H1x")
    shares = {CLASS_NAMES[int(r_["class_id"])]: r_[f"share_{y1}_pct"] for _, r_ in A.iterrows()}
    dom = max(shares, key=shares.get)
    P(f"<b>Built-up area</b> {delta_phrase(bu)}; it is the {'largest' if dom == CLASS_NAMES[0] else 'a major'} class in {y1} "
      f"({bu[f'share_{y1}_pct']:.1f} % of the study area). <b>Vegetation/forest</b> {delta_phrase(ve)}"
      f"{' and is the largest class' if dom == CLASS_NAMES[1] else ''}. <b>Agricultural land</b> {delta_phrase(ag)}. "
      f"<b>Water bodies</b> {delta_phrase(wa)}. <b>Barren land</b> {delta_phrase(ba)}. The largest class in {y1} is "
      f"{dom.lower()} ({shares[dom]:.1f} %).")
    P(f"The three largest class transitions were "
      + "; ".join(f"{r.transition} ({_fmt(r.area_ha)} ha)" for r in top3.itertuples())
      + f". Together the ten largest transitions account for {_fmt(ch_df.head(10)['area_ha'].sum())} ha of the "
        f"{_fmt(st['changed_ha'])} ha that changed.")
    P(f"<b>How to read these numbers.</b> Post-classification comparison inherits the errors of both maps. With the "
      f"measured overall accuracies ({oa_text}) a noticeable part of the pixels flagged as 'changed' can be "
      f"classification disagreement between two composites (for example differences in crop phase, soil moisture or "
      f"residual haze between the {y0} and {y1} dry seasons that move land between Agriculture, Vegetation and "
      f"Built-up in mixed 30 m pixels) rather than a permanent land-use conversion. Net changes in classes that exchange "
      f"land in both directions are therefore more reliable than the gross 'changed' area. The analysis identifies "
      f"<i>where and how much</i> land changed class; attributing causes (housing, infrastructure, annexation of "
      f"villages, seasonal differences) requires ancillary data and field verification that were not part of this "
      f"study.")

    # ---- reliability of class-level net changes (derived from the measured per-class precision) ----------------------------
    pa = acc[(acc["design"] == "proportional") & (acc["scope"] == "class")]
    pa0 = pa[pa["year"].astype(str) == str(y0)].set_index("class_id")["precision_users_accuracy"]
    pa1 = pa[pa["year"].astype(str) == str(y1)].set_index("class_id")["precision_users_accuracy"]
    pa0.index, pa1.index = pa0.index.astype(int), pa1.index.astype(int)
    weak = []
    for r in A.itertuples():
        cid = int(r.class_id)
        if cid not in pa0.index or cid not in pa1.index:
            continue
        u0, u1 = float(pa0[cid]), float(pa1[cid])
        if min(u0, u1) < 0.8:
            a_0, a_1 = getattr(r, f"area_{y0}_ha"), getattr(r, f"area_{y1}_ha")
            c0, c1 = (1 - u0) * a_0, (1 - u1) * a_1
            verdict = ("is of the same order as the expected false-positive area, i.e. it is NOT distinguishable from "
                       "classification error" if abs(r.net_change_ha) <= max(c0, c1) else
                       "exceeds the expected false-positive area")
            weak.append(f"<b>{r._2}</b>: user's accuracy {u0 * 100:.1f} % ({y0}) and {u1 * 100:.1f} % ({y1}), so roughly "
                        f"{_fmt(c0)} ha of the {_fmt(a_0)} ha mapped in {y0} and {_fmt(c1)} ha of the "
                        f"{_fmt(a_1)} ha mapped in {y1} are expected to be commission errors; the net change of "
                        f"{_fmt(r.net_change_ha)} ha {verdict}.")
    strong_txt = ", ".join(f"{n.lower()} ({a * 100:.0f}-{b * 100:.0f} %)" for n, a, b in strong_cls)
    if weak:
        P("<b>Reliability of the class-level changes.</b> The precision (user's accuracy) of the weaker classes is much "
          "lower than the overall accuracy, partly because their reference samples are small and partly because their "
          "spectral definition is ambiguous (fallow cropland, bare plots and sparse grass look alike in the dry season). "
          "Using the measured proportional-sample precision: " + " ".join(weak)
          + f" The classes with high precision - {strong_txt} - carry the main result of this study: the {y0}-{y1} "
            f"change in built-up area and vegetation is large compared with their expected classification error. Note "
            f"that these precisions are measured on stable reference land; newly built land is not part of the "
            f"reference sample, so the precision on newly converted pixels is unknown.")

    # ---- limitations --------------------------------------------------------------------------------------------------------------------------
    P("21. Limitations", "H1x")
    bu_ref = ref["classes"]["0"]
    lim = [
        f"<b>Reference labels are indirect.</b> No field survey or {y0}-dated reference map was available. Training and "
        f"validation labels come from global land-cover products dated 2017-2023 (WorldCover 2020/2021, Esri 2017/2023); "
        f"only pixels on which all of them agree were used. This favours land that did not change, so land that actually "
        f"converted (for example new built-up) is under-represented in the reference data, and the reported accuracies "
        f"describe agreement with a consensus of existing products on stable land - not an independent field accuracy. "
        f"They are probably optimistic for mixed and changing pixels.",
        f"<b>The reference products disagree about built-up land.</b> The number of pure {res_m} m cells labelled "
        f"built-up is {_fmt(bu_ref.get('wc2020_pure_px', 0))} in WorldCover 2020, {_fmt(bu_ref.get('wc2021_pure_px', 0))} in "
        f"WorldCover 2021, {_fmt(bu_ref.get('esri_lulc_2017_pure_px', 0))} in Esri 2017 and "
        f"{_fmt(bu_ref.get('esri_lulc_2023_pure_px', 0))} in Esri 2023 (the Esri product counts tree-covered urban land as "
        f"built area; WorldCover does not). The consensus built-up label ({_fmt(bu_ref.get('consensus_px', 0))} cells) is "
        f"therefore the dense urban fabric. The absolute built-up area in the maps depends on how mixed 30 m pixels of "
        f"roofs, roads and trees are classified; the <i>change</i> between the two years, which uses an identical method, "
        f"is more reliable than the absolute level.",
        f"<b>Barren land and agriculture are weakly constrained.</b> The reference products define barren land and cropland "
        f"very differently, leaving only {_fmt(ref['classes']['4'].get('stable_px', 0))} barren and "
        f"{_fmt(ref['classes']['2'].get('stable_px', 0))} agricultural reference cells (against "
        f"{_fmt(bu_ref.get('stable_px', 0))} built-up). Barren land is a very small class in the city, and its accuracy "
        f"figures (based on only a few dozen validation locations) and its net change should not be interpreted.",
        f"<b>Spatial resolution.</b> The common analysis grid is {res_m} m ({res_m * res_m / 1e4:.2f} ha per pixel). "
        f"Individual buildings, narrow roads and small parks are not resolved; the built-up class represents "
        f"built-up-dominated pixels, and green space inside the urban fabric is partly merged with built-up land.",
        f"<b>Few scenes, one season.</b> One dry-season window per epoch is compared ({a0.get('n_scenes_used')} scenes in {y0}, "
        f"{a1.get('n_scenes_used')} in {y1}; median {_cs(y0, 'obs_median', '{:.0f}')} and {_cs(y1, 'obs_median', '{:.0f}')} "
        f"clear observations per pixel). Differences in the preceding monsoon, irrigation and crop calendars affect "
        f"Agriculture/Barren/Vegetation separability and can appear as 'change'. The {y1} composite uses more scenes than the "
        f"{y0} one and is therefore slightly smoother.",
        "<b>Sensor and processing differences.</b> " + (
            f"{y0} uses Landsat 8 only and {y1} uses Landsat 8 and 9. Both carry the same OLI design and are processed "
            f"with the same LaSRC Collection 2 Level-2 algorithm, and the per-scene reflectance statistics of the two "
            f"epochs and of Landsat 8 vs 9 were checked, but small residual radiometric differences cannot be excluded. "
            if is_landsat else
            "Scenes from different processing baselines were harmonised as described in Section 9; residual "
            "radiometric differences between processor versions remain. ")
        + f"Sentinel-2 was not used because no Sentinel-2 L2A data exist for {y0}.",
        f"<b>Study-area boundary.</b> The boundary is the current PMC limits (2022 wards) applied to <i>both</i> years. "
        f"It therefore includes villages that joined PMC in 2017 and 2021, and the analysis does not describe growth "
        f"outside the PMC limits (for example Pimpri-Chinchwad, Hinjewadi or Wagholi beyond the boundary), which is a "
        f"large part of the Pune metropolitan expansion. The boundary was digitised from official ward maps by the DataMeet "
        f"community; its positional accuracy is of the order of tens of metres, and cantonment enclaves were filled.",
        "<b>Post-classification comparison.</b> Gross gains and losses (including the built-up 'loss') contain "
        "classification noise; no minimum-mapping-unit or temporal filtering was applied. Net changes are more robust.",
        "<b>No field validation</b> and no area-adjusted (Olofsson et al., 2014) uncertainty estimates for the change "
        "areas were produced.",
    ]
    for t in lim:
        P("&bull; " + t)

    # ---- conclusion ---------------------------------------------------------------------------------------------------------------
    P("22. Conclusion", "H1x")
    P(f"A complete, reproducible workflow was executed on real {sen['short']} data to map LULC of {city} ({area_name}) "
      f"in {y0} and {y1} using one fixed study-area boundary and one grid for both years. Between the two epochs "
      f"{st['changed_pct']:.1f} % of the study area changed class. Built-up area grew by {_fmt(ug['builtup_net_ha'])} ha "
      f"({_signed(ug['builtup_growth_pct'], 1)} %, from {ug['builtup_share_start_pct']:.1f} % to "
      f"{ug['builtup_share_end_pct']:.1f} % of the study area), mostly at the expense of vegetation and agricultural land: "
      f"vegetation/forest {_signed(ve['net_change_ha'])} ha, agricultural land {_signed(ag['net_change_ha'])} ha, water "
      f"bodies {_signed(wa['net_change_ha'])} ha and barren land {_signed(ba['net_change_ha'])} ha. The classifier agreed "
      f"with the spatially independent validation samples with an overall accuracy of {oa_text}. {reliab_note}Given the "
      f"limitations above, the results are best used as a spatially explicit first assessment of urban expansion in the "
      f"PMC area; it can be refined with field- or high-resolution-imagery-based reference data for both years, a longer "
      f"time series, and an extension to the wider Pune Metropolitan Region as a separate, explicitly defined study area.")

    P("23. References", "H1x")
    refs = [
        "Breiman, L. (2001). Random Forests. <i>Machine Learning</i>, 45(1), 5-32.",
        "Congalton, R. G. (1991). A review of assessing the accuracy of classifications of remotely sensed data. "
        "<i>Remote Sensing of Environment</i>, 37(1), 35-46.",
        "DataMeet community. Municipal Spatial Data - Pune electoral wards 2022 (GeoJSON), CC BY-SA 2.5 India. "
        "https://github.com/datameet/Municipal_Spatial_Data",
        "Karra, K., et al. (2021). Global land use / land cover with Sentinel-2 and deep learning. <i>IGARSS 2021</i>, "
        "4704-4707 (Esri / Impact Observatory 10 m Annual Land Use Land Cover).",
        "Lu, D., Mausel, P., Brondizio, E., &amp; Moran, E. (2004). Change detection techniques. <i>International Journal "
        "of Remote Sensing</i>, 25(12), 2365-2401.",
        "McFeeters, S. K. (1996). The use of the Normalized Difference Water Index (NDWI) in the delineation of open "
        "water features. <i>International Journal of Remote Sensing</i>, 17(7), 1425-1432.",
        "Microsoft Planetary Computer. STAC API and data catalog (Landsat Collection 2 Level-2, Esri 10 m Annual Land "
        "Cover). https://planetarycomputer.microsoft.com",
        "Olofsson, P., et al. (2014). Good practices for estimating area and assessing accuracy of land change. "
        "<i>Remote Sensing of Environment</i>, 148, 42-57.",
        "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. <i>Journal of Machine Learning "
        "Research</i>, 12, 2825-2830.",
        "Rouse, J. W., et al. (1974). Monitoring vegetation systems in the Great Plains with ERTS. <i>NASA SP-351</i>, "
        "309-317.",
        "Roy, D. P., et al. (2014). Landsat-8: Science and product vision for terrestrial global change research. "
        "<i>Remote Sensing of Environment</i>, 145, 154-172.",
        "Saerens, M., Latinne, P., &amp; Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori "
        "probabilities: a simple procedure. <i>Neural Computation</i>, 14(1), 21-41.",
        "USGS. Landsat Collection 2 Level-2 Science Products (surface reflectance and surface temperature).",
        "Vermote, E., Justice, C., Claverie, M., &amp; Franch, B. (2016). Preliminary analysis of the performance of the "
        "Landsat 8/OLI land surface reflectance product. <i>Remote Sensing of Environment</i>, 185, 46-56.",
        "Zanaga, D., et al. (2021). ESA WorldCover 10 m 2020 v100. Zenodo. https://doi.org/10.5281/zenodo.5571936",
        "Zanaga, D., et al. (2022). ESA WorldCover 10 m 2021 v200. Zenodo. https://doi.org/10.5281/zenodo.7254221",
        "Zha, Y., Gao, J., &amp; Ni, S. (2003). Use of normalized difference built-up index in automatically mapping urban "
        "areas from TM imagery. <i>International Journal of Remote Sensing</i>, 24(3), 583-594.",
    ]
    if not is_landsat:
        refs += ["Drusch, M., et al. (2012). Sentinel-2: ESA's optical high-resolution mission for GMES operational "
                 "services. <i>Remote Sensing of Environment</i>, 120, 25-36.",
                 "Louis, J., et al. (2016). Sentinel-2 Sen2Cor: L2A processor for users. <i>Proc. Living Planet "
                 "Symposium 2016</i>, ESA SP-740."]
        refs.sort()
    for r in refs:
        P(r, "Ref")

    doc.multiBuild(S, onFirstPage=_page_deco, onLaterPages=_page_deco)
    size_mb = out_pdf.stat().st_size / 1e6
    log.info("Report written: %s (%.1f MB)", out_pdf, size_mb)
    return out_pdf
