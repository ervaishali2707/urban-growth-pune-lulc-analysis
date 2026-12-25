"""Step 6 - training / validation sample design and Random Forest training.

Sample design
-------------
* Candidate pixels: reference label available (multi-product consensus, pure pixels - see reference.py) AND valid in both
  composites.
* Spatial independence: the study area is cut into square blocks (``classification.block_size_m``, 2 km in config.yaml). ~30 % of the blocks are
  randomly reserved for validation; training pixels come only from the other blocks, so validation
  pixels are never spatial neighbours of training pixels.
* Training set: class-stratified random sample (equal number per class, capped by availability).
  Each sampled location is read from BOTH composites (first and last year) so the single model learns the
  spectral signature of every class under both years' radiometry (-> consistent classification).
* Validation sets (disjoint blocks): (a) *proportional* random sample (reflects real class prevalence,
  so overall accuracy is meaningful) and (b) *balanced* sample (equal n per class, for stable per-class
  statistics of the rare classes).
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pyproj
import rasterio
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold

from .config import CLASS_IDS, CLASS_NAMES, FEATURE_ORDER, NODATA_FLOAT, Paths
from .utils import Grid


def _sample_frame(feats: np.ndarray, rows, cols, y, years, grid: Grid, name: str, extra: dict) -> pd.DataFrame:
    xs = grid.x0 + (cols + 0.5) * grid.res
    ys = grid.y0 - (rows + 0.5) * grid.res
    lon, lat = pyproj.Transformer.from_crs(grid.epsg, 4326, always_xy=True).transform(xs, ys)
    df = pd.DataFrame({
        "sample_id": np.arange(len(rows)), "set": name, "year": years, "row": rows, "col": cols,
        "x_utm": xs, "y_utm": ys, "lon": lon, "lat": lat,
        "class_id": y, "class_name": [CLASS_NAMES[int(c)] for c in y],
    })
    for k, v in extra.items():
        df[k] = v
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(feats, columns=FEATURE_ORDER)], axis=1)


def _extract(paths: Paths, year: int, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    with rasterio.open(paths.preproc(year)) as src:
        arr = src.read()                                 # (9, H, W) float32
    return arr[:, rows, cols].T.astype(np.float32)


def design_samples(cfg: dict, paths: Paths, grid: Grid, aoi_mask: np.ndarray, log) -> dict:
    cc = cfg["classification"]
    rng = np.random.default_rng(int(cc["random_seed"]))
    H, W = grid.shape
    with rasterio.open(paths.reference_dir / "reference_labels.tif") as s:
        labels = s.read(1)
    valid = labels != 255
    for y in cfg["years"]:
        with rasterio.open(paths.preproc(y)) as s:
            valid &= s.read(1) != NODATA_FLOAT
    valid &= aoi_mask

    bpx = max(1, int(round(cc["block_size_m"] / grid.res)))
    nbx, nby = int(np.ceil(W / bpx)), int(np.ceil(H / bpx))
    is_val_block = rng.random(nbx * nby) < float(cc["validation_block_fraction"])

    train_idx, val_pool = {}, {}
    for c in CLASS_IDS:
        idx = np.flatnonzero((labels == c) & valid)
        r, col = idx // W, idx % W
        bid = (r // bpx) * nbx + (col // bpx)
        vmask = is_val_block[bid]
        train_idx[c], val_pool[c] = idx[~vmask], idx[vmask]
        log.info("  class %d %-20s eligible: train-blocks %8d | validation-blocks %8d", c, CLASS_NAMES[c],
                 len(train_idx[c]), len(val_pool[c]))
        if min(len(train_idx[c]), len(val_pool[c])) < cc["min_class_samples"]:
            log.warning("  class %d has fewer than %d candidates in train or validation blocks", c,
                        cc["min_class_samples"])

    n_tr = int(cc["train_samples_per_class"])
    tr = np.concatenate([rng.choice(train_idx[c], size=min(n_tr, len(train_idx[c])), replace=False) for c in CLASS_IDS])
    all_val = np.concatenate([val_pool[c] for c in CLASS_IDS])
    n_prop = min(int(cc["validation_samples"]), len(all_val))
    val_prop = rng.choice(all_val, size=n_prop, replace=False)
    n_bal = 2000
    val_bal = np.concatenate([rng.choice(val_pool[c], size=min(n_bal, len(val_pool[c])), replace=False)
                              for c in CLASS_IDS])
    block_id = lambda idx: (idx // W // bpx) * nbx + (idx % W) // bpx
    return {"labels": labels, "train": tr, "val_prop": val_prop, "val_bal": val_bal, "W": W,
            "block_id": block_id, "block_px": bpx, "n_val_blocks": int(is_val_block.sum()),
            "n_blocks": int(nbx * nby), "eligible_px": int(valid.sum())}


def train_model(cfg: dict, paths: Paths, grid: Grid, aoi_mask: np.ndarray, log, progress_cb=None) -> dict:
    cc = cfg["classification"]
    log.info("Designing training / validation samples (block size %d m)", cc["block_size_m"])
    d = design_samples(cfg, paths, grid, aoi_mask, log)
    W, labels = d["W"], d["labels"]
    years = cfg["years"]

    def build(idx, name, extra=None):
        rows, cols = idx // W, idx % W
        frames = []
        for y in years:
            f = _extract(paths, y, rows, cols)
            frames.append(_sample_frame(f, rows, cols, labels[rows, cols].astype(int), y, grid, name,
                                        {**(extra or {}), "block_id": d["block_id"](idx)}))
        return pd.concat(frames, ignore_index=True)

    if progress_cb:
        progress_cb(0.1, "extracting training features")
    train_df = build(d["train"], "train")
    train_df["sample_id"] = np.arange(len(train_df))
    if progress_cb:
        progress_cb(0.25, "extracting validation features")
    vp = build(d["val_prop"], "validation", {"design": "proportional"})
    vb = build(d["val_bal"], "validation", {"design": "balanced"})
    val_df = pd.concat([vp, vb], ignore_index=True)
    val_df["sample_id"] = np.arange(len(val_df))

    paths.training.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(paths.training / "training_samples.csv", index=False)
    val_df.to_csv(paths.training / "validation_samples.csv", index=False)
    log.info("Training rows: %d | validation rows: %d (proportional %d, balanced %d, x %d years)",
             len(train_df), len(val_df), len(d["val_prop"]), len(d["val_bal"]), len(years))

    X, y = train_df[FEATURE_ORDER].values, train_df["class_id"].values
    rf_params = {k: v for k, v in cc["rf"].items()}
    rf = RandomForestClassifier(**rf_params, random_state=int(cc["random_seed"]), oob_score=True)
    if progress_cb:
        progress_cb(0.4, f"training Random Forest ({rf_params['n_estimators']} trees)")
    rf.fit(X, y)
    log.info("Random Forest trained: OOB accuracy = %.4f", rf.oob_score_)

    # spatial-block cross-validation (grouped by spatial blocks) as a second, model-selection-free estimate
    if progress_cb:
        progress_cb(0.7, "spatial block cross-validation")
    groups = train_df["block_id"].values
    cv_oa, cv_f1 = [], []
    cv_params = {**rf_params, "n_estimators": min(100, int(rf_params["n_estimators"]))}
    n_groups = len(np.unique(groups))
    cls_list = [int(c) for c in rf.classes_]
    oof = np.zeros((len(y), len(cls_list)))          # out-of-fold class probabilities (training blocks only)
    for k, (tr_i, te_i) in enumerate(GroupKFold(n_splits=min(5, n_groups)).split(X, y, groups)):
        m = RandomForestClassifier(**cv_params, random_state=int(cc["random_seed"]) + k).fit(X[tr_i], y[tr_i])
        pr = m.predict_proba(X[te_i])
        oof[np.ix_(te_i, [cls_list.index(int(c)) for c in m.classes_])] = pr
        p = m.classes_[pr.argmax(axis=1)]
        cv_oa.append(accuracy_score(y[te_i], p))
        cv_f1.append(f1_score(y[te_i], p, average="macro"))
    log.info("Spatial 5-fold CV: OA %.4f +/- %.4f, macro-F1 %.4f", np.mean(cv_oa), np.std(cv_oa), np.mean(cv_f1))

    # ---- prior correction weights: real class prevalence / training-sample prevalence --------------------
    use_prior = bool(cc.get("prior_correction", False))
    n_train_c = np.array([(y == c).sum() for c in rf.classes_], dtype=float)
    pi_train = n_train_c / n_train_c.sum()
    ref_meta = json.loads(paths.meta_file.read_text(encoding="utf-8")).get("reference", {}).get("classes", {}) \
        if paths.meta_file.exists() else {}
    stable = np.array([ref_meta.get(str(int(c)), {}).get("stable_px", 0) for c in rf.classes_], dtype=float)
    if stable.sum() > 0:
        pi_real = stable / stable.sum()
    else:
        pi_real = pi_train.copy()
        use_prior = False
    prior_weights = {int(c): float(pi_real[i] / pi_train[i]) for i, c in enumerate(rf.classes_)}
    w_vec = np.array([prior_weights[c] for c in cls_list])

    # Strength alpha of the correction (posterior * w**alpha). alpha = 0 -> none, 1 -> full Bayes correction.
    # Chosen to maximise the prevalence-weighted macro-F1 of the *out-of-fold* predictions on the training
    # blocks - the independent validation blocks are never used for this choice.
    alpha_grid = []
    y_idx = np.searchsorted(np.array(cls_list), y)
    sw = w_vec[y_idx]
    for a in np.round(np.linspace(0.0, 1.0, 11), 2):
        pred = (oof * w_vec ** a).argmax(axis=1)
        f1w = precision_recall_fscore_support(y_idx, pred, labels=list(range(len(cls_list))), sample_weight=sw,
                                              zero_division=0)[2].mean()
        oaw = float(np.average(pred == y_idx, weights=sw))
        alpha_grid.append({"alpha": float(a), "cv_weighted_overall_accuracy": oaw, "cv_weighted_macro_f1": float(f1w)})
    alpha_cfg = cc.get("prior_alpha", "auto")
    if not use_prior:
        alpha = 0.0
    elif str(alpha_cfg).lower() == "auto":
        alpha = max(alpha_grid, key=lambda r: r["cv_weighted_macro_f1"])["alpha"]
    else:
        alpha = float(alpha_cfg)
    log.info("Prior correction %s (alpha=%.2f). real prevalence (stable reference): %s", "ON" if use_prior else "OFF",
             alpha, {int(c): round(float(pi_real[i]), 4) for i, c in enumerate(rf.classes_)})
    for r in alpha_grid:
        log.info("   alpha %.1f: CV prevalence-weighted OA %.4f | macro-F1 %.4f", r["alpha"],
                 r["cv_weighted_overall_accuracy"], r["cv_weighted_macro_f1"])

    paths.models.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": rf, "features": FEATURE_ORDER, "classes": [int(c) for c in rf.classes_],
                 "class_names": CLASS_NAMES, "prior_correction": use_prior, "prior_weights": prior_weights,
                 "prior_alpha": float(alpha),
                 "pi_real": {int(c): float(pi_real[i]) for i, c in enumerate(rf.classes_)},
                 "pi_train": {int(c): float(pi_train[i]) for i, c in enumerate(rf.classes_)}},
                paths.models / "random_forest_lulc.joblib", compress=3)
    imp = pd.DataFrame({"feature": FEATURE_ORDER, "importance": rf.feature_importances_}) \
        .sort_values("importance", ascending=False)
    imp.to_csv(paths.models / "feature_importance.csv", index=False)

    meta = {
        "n_train_rows": int(len(train_df)), "n_val_rows": int(len(val_df)),
        "train_per_class": {str(c): int((train_df["class_id"] == c).sum() // len(years)) for c in CLASS_IDS},
        "val_proportional_per_class": {str(c): int(((vp["class_id"] == c)).sum() // len(years)) for c in CLASS_IDS},
        "val_balanced_per_class": {str(c): int(((vb["class_id"] == c)).sum() // len(years)) for c in CLASS_IDS},
        "block_size_m": cc["block_size_m"], "n_blocks": d["n_blocks"], "n_validation_blocks": d["n_val_blocks"],
        "oob_accuracy": float(rf.oob_score_),
        "cv_spatial_oa_mean": float(np.mean(cv_oa)), "cv_spatial_oa_std": float(np.std(cv_oa)),
        "cv_spatial_macro_f1_mean": float(np.mean(cv_f1)),
        "rf_params": rf_params, "features": FEATURE_ORDER,
        "prior_correction": use_prior, "prior_weights": prior_weights, "prior_alpha": float(alpha),
        "prior_alpha_grid": alpha_grid,
        "pi_real": {str(int(c)): float(pi_real[i]) for i, c in enumerate(rf.classes_)},
        "feature_importance": {r.feature: float(r.importance) for r in imp.itertuples()},
        "eligible_reference_pixels": d["eligible_px"],
    }
    (paths.models / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
