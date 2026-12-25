"""Step 9 - land-cover area statistics, transition matrices and change summary (CSV)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio

from .config import CLASS_IDS, CLASS_NAMES, CLASS_SHORT, NODATA_CLASS, Paths
from .utils import Grid, pixel_area_ha_per_column


def transition_tables(trans: np.ndarray, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-count and hectare matrices T[from, to] from the transition-code raster."""
    col_ha = pixel_area_ha_per_column(grid)
    n = len(CLASS_IDS)
    px = np.zeros((n, n), dtype=np.int64)
    ha = np.zeros((n, n), dtype=np.float64)
    for i in CLASS_IDS:
        for j in CLASS_IDS:
            cols = (trans == i * 10 + j).sum(axis=0)
            px[i, j] = int(cols.sum())
            ha[i, j] = float(cols @ col_ha)
    return px, ha


def run_statistics(cfg: dict, paths: Paths, grid: Grid, log) -> dict:
    y0, y1 = cfg["years"][0], cfg["years"][-1]
    with rasterio.open(paths.change / "transition_map.tif") as s:
        trans = s.read(1)
    px, ha = transition_tables(trans, grid)
    names = [CLASS_NAMES[c] for c in CLASS_IDS]
    paths.stats.mkdir(parents=True, exist_ok=True)

    # ---- transition matrices ------------------------------------------------
    def matrix_frame(m, fmt):
        df = pd.DataFrame(m, index=[f"{n} ({y0})" for n in names], columns=[f"{n} ({y1})" for n in names])
        df["Total " + str(y0)] = m.sum(axis=1)
        df.loc[f"Total {y1}"] = list(m.sum(axis=0)) + [m.sum()]
        df.index.name = f"From {y0} \\ To {y1}"
        return df.round(fmt)
    matrix_frame(ha, 2).to_csv(paths.stats / "transition_matrix.csv")           # hectares
    matrix_frame(px, 0).astype("int64").to_csv(paths.stats / "transition_matrix_pixels.csv")

    total_ha = ha.sum()
    rows = []
    for i in CLASS_IDS:
        for j in CLASS_IDS:
            rows.append({
                "from_id": i, "from_class": CLASS_NAMES[i], "to_id": j, "to_class": CLASS_NAMES[j],
                "transition": f"{CLASS_SHORT[i]} -> {CLASS_SHORT[j]}" if i != j else f"{CLASS_SHORT[i]} (unchanged)",
                "type": "unchanged" if i == j else "changed", "code": i * 10 + j,
                "pixels": int(px[i, j]), "area_ha": round(float(ha[i, j]), 2),
                "pct_of_study_area": round(100 * ha[i, j] / total_ha, 4),
                "pct_of_from_class": round(100 * ha[i, j] / ha[i].sum(), 3) if ha[i].sum() else 0.0,
            })
    det = pd.DataFrame(rows).sort_values(["type", "area_ha"], ascending=[True, False])
    det.to_csv(paths.stats / "transition_details.csv", index=False)

    # ---- area statistics -------------------------------------------------------
    a_y0, a_y1 = ha.sum(axis=1), ha.sum(axis=0)           # rows = from (y0), cols = to (y1)
    p_y0, p_y1 = px.sum(axis=1), px.sum(axis=0)
    lost = ha.sum(axis=1) - np.diag(ha)
    gained = ha.sum(axis=0) - np.diag(ha)
    area = pd.DataFrame({
        "class_id": CLASS_IDS, "class": names,
        f"area_{y0}_ha": a_y0, f"area_{y1}_ha": a_y1,
        f"pixels_{y0}": p_y0, f"pixels_{y1}": p_y1,
        f"share_{y0}_pct": 100 * a_y0 / a_y0.sum(), f"share_{y1}_pct": 100 * a_y1 / a_y1.sum(),
        "area_gained_ha": gained, "area_lost_ha": lost, "net_change_ha": a_y1 - a_y0,
        "pct_change_vs_start": np.where(a_y0 > 0, 100 * (a_y1 - a_y0) / np.where(a_y0 > 0, a_y0, 1), np.nan),
        "stable_ha": np.diag(ha),
    }).round(3)
    tot = pd.DataFrame([{
        "class_id": "", "class": "TOTAL", f"area_{y0}_ha": a_y0.sum(), f"area_{y1}_ha": a_y1.sum(),
        f"pixels_{y0}": p_y0.sum(), f"pixels_{y1}": p_y1.sum(),
        f"share_{y0}_pct": 100.0, f"share_{y1}_pct": 100.0, "area_gained_ha": gained.sum(),
        "area_lost_ha": lost.sum(), "net_change_ha": (a_y1 - a_y0).sum(), "pct_change_vs_start": np.nan,
        "stable_ha": np.diag(ha).sum()}]).round(3)
    pd.concat([area, tot], ignore_index=True).to_csv(paths.stats / "area_statistics.csv", index=False)

    # ---- change summary --------------------------------------------------------
    changed_ha = float(lost.sum())
    unch_ha = float(np.diag(ha).sum())
    summ = [
        ("Comparison", f"{y0} vs {y1}", ""),
        ("Total area compared (classified in both years)", round(total_ha, 2), "ha"),
        ("Total area compared", round(total_ha / 100, 2), "km2"),
        ("Pixels compared", int(px.sum()), "pixels"),
        ("Total changed area", round(changed_ha, 2), "ha"),
        ("Total unchanged area", round(unch_ha, 2), "ha"),
        ("Changed area", round(100 * changed_ha / total_ha, 3), "% of study area"),
        ("Unchanged area", round(100 * unch_ha / total_ha, 3), "% of study area"),
        ("Changed pixels", int(px.sum() - np.trace(px)), "pixels"),
        ("Unchanged pixels", int(np.trace(px)), "pixels"),
        ("Number of distinct class transitions observed (>0 px)", int(((px > 0) & ~np.eye(5, dtype=bool)).sum()), ""),
    ]
    top = det[det["type"] == "changed"].head(10)
    for k, r in enumerate(top.itertuples(), start=1):
        summ.append((f"Top transition #{k}: {r.transition}", r.area_ha, "ha"))
    pd.DataFrame(summ, columns=["metric", "value", "unit"]).to_csv(paths.stats / "change_summary.csv", index=False)

    log.info("Statistics written. Net change (ha): %s", {CLASS_SHORT[c]: round(float((a_y1 - a_y0)[c])) for c in CLASS_IDS})
    return {
        "total_ha": total_ha, "changed_ha": changed_ha, "unchanged_ha": unch_ha,
        "changed_pct": 100 * changed_ha / total_ha, "unchanged_pct": 100 * unch_ha / total_ha,
        "area_start_ha": {str(c): float(a_y0[c]) for c in CLASS_IDS},
        "area_end_ha": {str(c): float(a_y1[c]) for c in CLASS_IDS},
        "net_change_ha": {str(c): float((a_y1 - a_y0)[c]) for c in CLASS_IDS},
    }
