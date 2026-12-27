"""
Train, cross-validate, and export ML cost estimation models on verified
2025-2026 Vietnamese architecture, interior design, renovation, and
construction datasets.

Model Suite A: Unit-Rate Predictor (VND/m2) using vietnam_pricing_benchmarks_2026.csv
Model Suite B: DLS Institutional Cost-Index Forecaster (Mil VND/m2) using dls_2026q1_building_costs_m2.csv
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
ML_DIR = Path(__file__).resolve().parent
ART_DIR = ML_DIR / "artifacts"
ART_DIR.mkdir(parents=True, exist_ok=True)

# Grounded FX rate derived from RED Interior Design's published table
# (4M VND = $155, 6M VND = $230, 10M VND = $385 -> ~25,900 VND/USD)
VND_PER_USD = 25900.0


def normalize_category_group(cat: str) -> str:
    c = cat.strip()
    if c.startswith("Renovation Trade - "):
        trade = c.replace("Renovation Trade - ", "")
        if trade in {"Plastering", "Tiling", "Waterproofing", "Ceiling", "Painting"}:
            return f"Trade: {trade}"
        return f"Trade: {trade}"
    if c == "Commercial Fit-Out (Office)":
        return "Commercial Fit-Out (Office)"
    if c == "Commercial Renovation (Office)":
        return "Commercial Renovation (Office)"
    if c == "Commercial Fit-Out (Cafe/F&B)":
        return "Commercial Fit-Out (Cafe/F&B)"
    return c


def normalize_property_class(scope: str, cat: str) -> str:
    s = (scope + " " + cat).lower()
    if "permit" in s:
        return "Permit"
    if "trade" in cat.lower():
        return "Trade Work"
    if "cafe" in s or "restaurant" in s or "f&b" in s:
        return "Cafe/F&B"
    if "hotel" in s or "resort" in s:
        return "Hotel/Resort"
    if "office" in s or "văn phòng" in s:
        return "Office"
    if "villa" in s or "biệt thự" in s:
        return "Villa"
    if "apartment" in s or "chung cư" in s:
        return "Apartment"
    if "townhouse" in s or "nhà phố" in s or "level 4" in s or "cấp 4" in s:
        return "Townhouse"
    return "General Residential"


def infer_tier_score(tier: str, scope: str, cat: str) -> int:
    txt = f"{tier} {scope}".lower()
    # High tier signals
    if any(k in txt for k in [
        "luxury", "classical", "high-end", "high", "premium", "gold",
        "structural", "floor raising", "artistic", "grade a", "5-star",
        "comprehensive", "full renovation", "2-layer", "rc floor slab cut", "200mm", "220mm"
    ]):
        # Distinguish "modern/neoclassical/luxury" mixed ranges as mid (2)
        if any(m in txt for m in ["modern", "basic", "economy", "small", "grade b+"]):
            return 2
        return 3
    # Low / Basic signals
    if any(k in txt for k in [
        "basic", "economy", "standard", "phổ thông", "average", "trung bình",
        "minimalist", "modern", "flat ", "bronze", "small", "labor", "general",
        "100mm", "110mm", "chipping", "putty"
    ]):
        if any(m in txt for m in ["neoclassical", "indochine", "tân cổ điển", "cao cấp", "khá"]):
            return 2
        return 1
    return 2


def normalize_region(loc: str) -> str:
    l = loc.lower()
    has_hcmc = any(k in l for k in ["ho chi minh", "hcmc", "tp.hcm"])
    has_hn = any(k in l for k in ["hanoi", "hà nội"])
    has_dn = any(k in l for k in ["da nang", "đà nẵng"])
    if has_hcmc and has_hn:
        return "HCMC/Hanoi"
    if has_hcmc:
        return "HCMC"
    if has_hn:
        return "Hanoi"
    if has_dn:
        return "Da Nang"
    return "Nationwide"


def load_unit_rate_data() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "vietnam_pricing_benchmarks_2026.csv", encoding="utf-8-sig")
    df = df[df["unit"].isin(["VND/m2", "USD/m2"])].copy()
    fx = np.where(df["unit"] == "USD/m2", VND_PER_USD, 1.0)
    df["min_vnd_m2"] = df["min_rate"].astype(float) * fx
    df["max_vnd_m2"] = df["max_rate"].astype(float) * fx
    df["mid_vnd_m2"] = 0.5 * (df["min_vnd_m2"] + df["max_vnd_m2"])
    df["log_min"] = np.log(df["min_vnd_m2"])
    df["log_mid"] = np.log(df["mid_vnd_m2"])
    df["log_max"] = np.log(df["max_vnd_m2"])

    df["category_group"] = df["category"].apply(normalize_category_group)
    df["property_class"] = [
        normalize_property_class(s, c) for s, c in zip(df["scope_property_type"], df["category"])
    ]
    df["tier_score"] = [
        infer_tier_score(t, s, c)
        for t, s, c in zip(df["tier_style_spec"], df["scope_property_type"], df["category"])
    ]
    df["region"] = df["location"].apply(normalize_region)
    df["is_design_only"] = df["category_group"].isin(["Architecture Design", "Interior Design", "Permit Dossier"]).astype(int)
    df["is_turnkey"] = df["category_group"].str.contains("Turnkey|Execution", case=False).astype(int)
    df["is_commercial"] = df["category_group"].str.contains("Commercial", case=False).astype(int)
    df["is_trade"] = df["category_group"].str.startswith("Trade:").astype(int)
    df["has_range"] = (df["max_vnd_m2"] > df["min_vnd_m2"]).astype(int)
    return df.reset_index(drop=True)


def make_preprocessor() -> ColumnTransformer:
    cat_cols = ["category_group", "property_class", "region"]
    num_cols = ["tier_score", "is_design_only", "is_turnkey", "is_commercial", "is_trade"]
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )


def eval_predictions(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict:
    y_true = np.exp(y_true_log)
    y_pred = np.exp(y_pred_log)
    ape = np.abs(y_true - y_pred) / np.maximum(y_true, 1.0)
    return {
        "rmse_log": round(float(np.sqrt(mean_squared_error(y_true_log, y_pred_log))), 4),
        "mae_log": round(float(mean_absolute_error(y_true_log, y_pred_log)), 4),
        "r2_log": round(float(r2_score(y_true_log, y_pred_log)), 4),
        "mdape_pct": round(float(np.median(ape) * 100.0), 2),
        "mape_pct": round(float(np.mean(ape) * 100.0), 2),
        "within_30pct": round(float(np.mean(ape <= 0.30) * 100.0), 1),
    }


def eval_category_median_cv(df: pd.DataFrame, kf: KFold) -> tuple[dict, np.ndarray]:
    y = df["log_mid"].values
    preds = np.zeros_like(y)
    for tr, va in kf.split(df):
        train_df = df.iloc[tr]
        global_med = float(np.median(train_df["log_mid"]))
        cat_meds = train_df.groupby("category_group")["log_mid"].median().to_dict()
        for i in va:
            preds[i] = cat_meds.get(df.iloc[i]["category_group"], global_med)
    return eval_predictions(y, preds), preds


def run_suite_a() -> dict:
    df = load_unit_rate_data()
    feat_cols = [
        "category_group", "property_class", "region",
        "tier_score", "is_design_only", "is_turnkey", "is_commercial", "is_trade"
    ]
    X = df[feat_cols].copy()
    y = df["log_mid"].values

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    candidates = {
        "Dummy (Global Median)": DummyRegressor(strategy="median"),
        "Ridge (L2 Linear)": Pipeline([("prep", make_preprocessor()), ("model", Ridge(alpha=1.0))]),
        "RidgeCV (Tuned L2)": Pipeline([("prep", make_preprocessor()), ("model", RidgeCV(alphas=np.logspace(-2, 2, 25)))]),
        "ElasticNet": Pipeline([("prep", make_preprocessor()), ("model", ElasticNet(alpha=0.03, l1_ratio=0.2, random_state=42, max_iter=5000))]),
        "RandomForest": Pipeline([("prep", make_preprocessor()), ("model", RandomForestRegressor(n_estimators=400, max_depth=10, min_samples_leaf=2, random_state=42))]),
        "ExtraTrees": Pipeline([("prep", make_preprocessor()), ("model", ExtraTreesRegressor(n_estimators=400, max_depth=12, min_samples_leaf=2, random_state=42))]),
        "GradientBoosting": Pipeline([("prep", make_preprocessor()), ("model", GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.06, min_samples_leaf=2, random_state=42))]),
    }

    results = {}
    oof_preds = {}

    # Domain baseline: category median
    cat_metrics, cat_oof = eval_category_median_cv(df, kf)
    results["Category Median Baseline"] = cat_metrics
    oof_preds["Category Median Baseline"] = cat_oof

    for name, pipe in candidates.items():
        preds = np.zeros_like(y)
        for tr, va in kf.split(X):
            pipe.fit(X.iloc[tr], y[tr])
            preds[va] = pipe.predict(X.iloc[va])
        results[name] = eval_predictions(y, preds)
        oof_preds[name] = preds

    # Rank strictly by CV RMSE (log)
    ranked = sorted(results.items(), key=lambda kv: kv[1]["rmse_log"])
    best_name = next(k for k, _ in ranked if k in candidates)
    best_pipe_mid = candidates[best_name]
    best_oof = oof_preds[best_name]

    # Conformal residual quantile (80% interval: 10th/90th residual in log space)
    residuals = y - best_oof
    q10 = float(np.quantile(residuals, 0.10))
    q90 = float(np.quantile(residuals, 0.90))

    # Fit final best model on all rows for mid, min, max
    best_pipe_mid.fit(X, y)
    # Always fit a clean RidgeCV as well for transparent client-side web deployment
    ridge_mid = Pipeline([("prep", make_preprocessor()), ("model", RidgeCV(alphas=np.logspace(-2, 2, 25)))])
    ridge_min = Pipeline([("prep", make_preprocessor()), ("model", RidgeCV(alphas=np.logspace(-2, 2, 25)))])
    ridge_max = Pipeline([("prep", make_preprocessor()), ("model", RidgeCV(alphas=np.logspace(-2, 2, 25)))])
    ridge_mid.fit(X, df["log_mid"].values)
    ridge_min.fit(X, df["log_min"].values)
    ridge_max.fit(X, df["log_max"].values)

    # Also compute LOO-CV check for the selected best model
    loo = LeaveOneOut()
    loo_preds = np.zeros_like(y)
    # clone fresh estimator using RidgeCV alpha or candidate params
    for tr, va in loo.split(X):
        best_pipe_mid.fit(X.iloc[tr], y[tr])
        loo_preds[va] = best_pipe_mid.predict(X.iloc[va])
    loo_metrics = eval_predictions(y, loo_preds)
    # Refit final on full data
    best_pipe_mid.fit(X, y)

    # Fit companion min/max models using best architecture (cloned via ridge for stability if tree)
    best_min_model = Pipeline([("prep", make_preprocessor()), ("model", RidgeCV(alphas=np.logspace(-2, 2, 25)))])
    best_max_model = Pipeline([("prep", make_preprocessor()), ("model", RidgeCV(alphas=np.logspace(-2, 2, 25)))])
    best_min_model.fit(X, df["log_min"].values)
    best_max_model.fit(X, df["log_max"].values)

    # Extract RidgeCV linear weights for client-side interactive HTML estimator
    prep = ridge_mid.named_steps["prep"]
    ohe = prep.named_transformers_["cat"]
    scaler = prep.named_transformers_["num"]
    cat_cols = ["category_group", "property_class", "region"]
    num_cols = ["tier_score", "is_design_only", "is_turnkey", "is_commercial", "is_trade"]
    feature_names = list(ohe.get_feature_names_out(cat_cols)) + num_cols

    ridge_export = {
        "feature_names": feature_names,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "num_mean": [round(float(v), 6) for v in scaler.mean_],
        "num_scale": [round(float(v), 6) for v in scaler.scale_],
        "mid_intercept": round(float(ridge_mid.named_steps["model"].intercept_), 6),
        "mid_coef": [round(float(v), 6) for v in ridge_mid.named_steps["model"].coef_],
        "min_intercept": round(float(ridge_min.named_steps["model"].intercept_), 6),
        "min_coef": [round(float(v), 6) for v in ridge_min.named_steps["model"].coef_],
        "max_intercept": round(float(ridge_max.named_steps["model"].intercept_), 6),
        "max_coef": [round(float(v), 6) for v in ridge_max.named_steps["model"].coef_],
        "alpha_mid": round(float(ridge_mid.named_steps["model"].alpha_), 4),
        "conformal_q10_log": round(q10, 4),
        "conformal_q90_log": round(q90, 4),
        "ridge_cv_metrics": results["RidgeCV (Tuned L2)"],
    }

    # Feature importance / top coefficient summary
    coef_pairs = sorted(
        zip(feature_names, ridge_mid.named_steps["model"].coef_),
        key=lambda kv: -abs(kv[1]),
    )[:14]

    # Save cleaned training dataset
    df.to_csv(ART_DIR / "unit_rate_training_clean.csv", index=False, encoding="utf-8-sig")

    # Save joblib bundle
    bundle = {
        "best_model_name": best_name,
        "mid_model": best_pipe_mid,
        "ridge_mid": ridge_mid,
        "ridge_min": ridge_min,
        "ridge_max": ridge_max,
        "feature_cols": feat_cols,
        "conformal_q10_log": q10,
        "conformal_q90_log": q90,
        "vnd_per_usd": VND_PER_USD,
        "categories": sorted(df["category_group"].unique().tolist()),
        "property_classes": sorted(df["property_class"].unique().tolist()),
        "regions": sorted(df["region"].unique().tolist()),
        "cv_results": results,
    }
    joblib.dump(bundle, ART_DIR / "unit_rate_model.joblib")

    # Build a few sample predictions to verify sanity
    sample_specs = [
        {"label": "Apartment 2BR 70m2 Interior Design (Modern, HCMC)", "category_group": "Interior Design", "property_class": "Apartment", "region": "HCMC", "tier_score": 1, "area": 70},
        {"label": "Townhouse 200m2 Turnkey New Build (Mid, HCMC)", "category_group": "Turnkey Construction", "property_class": "Townhouse", "region": "HCMC", "tier_score": 2, "area": 200},
        {"label": "Old Townhouse 150m2 Full Renovation (Mid, HCMC)", "category_group": "Turnkey Renovation", "property_class": "Townhouse", "region": "HCMC", "tier_score": 2, "area": 150},
        {"label": "Villa 350m2 Neoclassical Arch Design (High, HN)", "category_group": "Architecture Design", "property_class": "Villa", "region": "Hanoi", "tier_score": 3, "area": 350},
        {"label": "Office 400m2 Commercial Fit-Out (Mid, HCMC)", "category_group": "Commercial Fit-Out (Office)", "property_class": "Office", "region": "HCMC", "tier_score": 2, "area": 400},
    ]
    sample_preds = []
    for sp in sample_specs:
        row = pd.DataFrame([{
            "category_group": sp["category_group"],
            "property_class": sp["property_class"],
            "region": sp["region"],
            "tier_score": sp["tier_score"],
            "is_design_only": int(sp["category_group"] in ("Architecture Design", "Interior Design", "Permit Dossier")),
            "is_turnkey": int("Turnkey" in sp["category_group"] or "Execution" in sp["category_group"]),
            "is_commercial": int("Commercial" in sp["category_group"]),
            "is_trade": int(sp["category_group"].startswith("Trade:")),
        }])
        lm = float(best_pipe_mid.predict(row)[0])
        mid_r = math.exp(lm)
        low_r = min(mid_r, math.exp(float(ridge_min.predict(row)[0])))
        high_r = max(mid_r, math.exp(float(ridge_max.predict(row)[0])))
        pi_lo = math.exp(lm + q10)
        pi_hi = math.exp(lm + q90)
        sample_preds.append({
            "label": sp["label"],
            "area_m2": sp["area"],
            "mid_vnd_m2": round(mid_r, -3),
            "range_low_vnd_m2": round(low_r, -3),
            "range_high_vnd_m2": round(high_r, -3),
            "pi80_low_vnd_m2": round(pi_lo, -3),
            "pi80_high_vnd_m2": round(pi_hi, -3),
            "total_mid_mil_vnd": round(mid_r * sp["area"] / 1e6, 1),
            "total_mid_usd": round(mid_r * sp["area"] / VND_PER_USD),
        })

    return {
        "n_rows": int(len(df)),
        "vnd_per_usd": VND_PER_USD,
        "best_model": best_name,
        "cv_5fold": results,
        "best_model_loocv": loo_metrics,
        "ranked_models": [k for k, _ in ranked],
        "top_ridge_drivers": [{"feature": f, "log_coef": round(float(c), 4), "mult_effect": round(math.exp(float(c)), 3)} for f, c in coef_pairs],
        "categories": bundle["categories"],
        "property_classes": bundle["property_classes"],
        "regions": bundle["regions"],
        "ridge_export": ridge_export,
        "sample_predictions": sample_preds,
    }


def run_suite_b() -> dict:
    df = pd.read_csv(ROOT / "dls_2026q1_building_costs_m2.csv", encoding="utf-8-sig")
    qcols = ["2025_Q2_mil_vnd_m2", "2025_Q3_mil_vnd_m2", "2025_Q4_mil_vnd_m2", "2026_Q1_mil_vnd_m2"]
    for c in qcols:
        df[c] = df[c].astype(float)

    # Backtest: predict 2026_Q1 from 2025_Q2..Q4
    y_true = df["2026_Q1_mil_vnd_m2"].values
    # 1) Naive persistence (2026_Q1 = 2025_Q4)
    pred_naive = df["2025_Q4_mil_vnd_m2"].values
    # 2) Trailing 2-quarter average growth (Q2->Q3, Q3->Q4)
    g1 = np.log(df["2025_Q3_mil_vnd_m2"] / df["2025_Q2_mil_vnd_m2"])
    g2 = np.log(df["2025_Q4_mil_vnd_m2"] / df["2025_Q3_mil_vnd_m2"])
    g_mean = 0.5 * (g1 + g2)
    pred_trend = df["2025_Q4_mil_vnd_m2"].values * np.exp(g_mean)
    # 3) Latest single-quarter momentum (Q3->Q4)
    pred_mom = df["2025_Q4_mil_vnd_m2"].values * np.exp(g2)
    # 4) Pooled Ridge on log-growth using sector + g1 -> predict g2 (trained on Q2->Q3->Q4), evaluated on Q3->Q4->2026Q1
    X_tr = df[["sector", "2025_Q3_mil_vnd_m2"]].copy()
    X_tr["prev_g"] = g1
    X_te = df[["sector", "2025_Q4_mil_vnd_m2"]].copy()
    X_te.columns = ["sector", "2025_Q3_mil_vnd_m2"]
    X_te["prev_g"] = g2
    ridge_g = Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["sector"]),
            ("num", StandardScaler(), ["2025_Q3_mil_vnd_m2", "prev_g"]),
        ])),
        ("model", Ridge(alpha=5.0)),
    ])
    ridge_g.fit(X_tr, g2.values)
    pred_ridge = df["2025_Q4_mil_vnd_m2"].values * np.exp(ridge_g.predict(X_te))

    def bt_metrics(yt, yp):
        ape = np.abs(yt - yp) / yt
        return {
            "rmse_mil_vnd": round(float(np.sqrt(mean_squared_error(yt, yp))), 3),
            "mae_mil_vnd": round(float(mean_absolute_error(yt, yp)), 3),
            "mape_pct": round(float(np.mean(ape) * 100.0), 2),
        }

    backtest = {
        "Naive Persistence (Q4=Q1)": bt_metrics(y_true, pred_naive),
        "Trailing Avg Growth (Q2-Q4)": bt_metrics(y_true, pred_trend),
        "Last-Quarter Momentum (Q3->Q4)": bt_metrics(y_true, pred_mom),
        "Pooled Ridge Log-Growth": bt_metrics(y_true, pred_ridge),
    }

    # Forecast 2026_Q2, 2026_Q3, 2026_Q4 using dampened trend
    # (Notice Q1 2026 had a fuel/energy shock jump ~5-6%, while Q2-Q4 2025 averaged ~1.5-2.5%/qtr!)
    # Use transparent 0.55 * Q3->Q4 + 0.45 * Q4->Q1? Better: show both Baseline (avg 3-qtr CAGR) & Shock-Adjusted
    g_q2_q3 = np.log(df["2025_Q3_mil_vnd_m2"] / df["2025_Q2_mil_vnd_m2"])
    g_q3_q4 = np.log(df["2025_Q4_mil_vnd_m2"] / df["2025_Q3_mil_vnd_m2"])
    g_q4_q1 = np.log(df["2026_Q1_mil_vnd_m2"] / df["2025_Q4_mil_vnd_m2"])
    # Weight recent normal + latest shock with mild mean reversion (25%, 35%, 40%)
    g_base = (g_q2_q3 + g_q3_q4 + g_q4_q1) / 3.0
    # Dampen slightly toward Q3-Q4 normal rate for Q2-Q4 projections
    g_q2 = 0.5 * g_base + 0.5 * g_q3_q4
    g_q3 = 0.5 * g_q2 + 0.5 * g_q3_q4
    g_q4 = 0.5 * g_q3 + 0.5 * g_q3_q4

    f_rows = []
    for i, r in df.iterrows():
        q1_val = float(r["2026_Q1_mil_vnd_m2"])
        q2_val = q1_val * math.exp(float(g_q2.iloc[i]))
        q3_val = q2_val * math.exp(float(g_q3.iloc[i]))
        q4_val = q3_val * math.exp(float(g_q4.iloc[i]))
        f_rows.append({
            "sector": r["sector"],
            "building_type": r["building_type"],
            "standard": r["standard"] if pd.notna(r["standard"]) else "",
            "2025_Q2": round(float(r["2025_Q2_mil_vnd_m2"]), 2),
            "2025_Q3": round(float(r["2025_Q3_mil_vnd_m2"]), 2),
            "2025_Q4": round(float(r["2025_Q4_mil_vnd_m2"]), 2),
            "2026_Q1": round(q1_val, 2),
            "2026_Q2_fcst": round(q2_val, 2),
            "2026_Q3_fcst": round(q3_val, 2),
            "2026_Q4_fcst": round(q4_val, 2),
            "yoy_25q2_26q1_pct": round((q1_val / float(r["2025_Q2_mil_vnd_m2"]) - 1) * 100, 1),
            "fcst_26q1_26q4_pct": round((q4_val / q1_val - 1) * 100, 1),
        })

    fdf = pd.DataFrame(f_rows)
    fdf.to_csv(ART_DIR / "dls_forecast_2026.csv", index=False, encoding="utf-8-sig")

    return {
        "n_building_types": int(len(df)),
        "holdout_quarter": "2026-Q1",
        "backtest_2026_Q1": backtest,
        "forecast_note": "Mean-reverting log-growth forecast blending Q2-Q4 2025 trend with Q1 2026 fuel-shock surge; use as escalation scenario rather than deterministic quote.",
        "avg_q1_2026_qoq_jump_pct": round(float((np.exp(g_q4_q1).mean() - 1) * 100), 2),
        "avg_projected_q1_to_q4_2026_pct": round(float(fdf["fcst_26q1_26q4_pct"].mean()), 2),
        "forecasts": f_rows,
    }


def main() -> None:
    print("Training Suite A (Unit-Rate ML Models on VND/m2 benchmarks)...")
    suite_a = run_suite_a()
    print(f"  Best model (5-fold CV RMSE log): {suite_a['best_model']}")
    for name, m in sorted(suite_a["cv_5fold"].items(), key=lambda kv: kv[1]["rmse_log"]):
        print(f"    {name:28s} | RMSE_log={m['rmse_log']:.4f} | R2_log={m['r2_log']:.3f} | MdAPE={m['mdape_pct']:5.1f}% | <=30%={m['within_30pct']:4.1f}%")
    print(f"  LOO-CV ({suite_a['best_model']}): {suite_a['best_model_loocv']}")

    print("\nTraining Suite B (DLS 2026Q1 Cost-Index Forecaster)...")
    suite_b = run_suite_b()
    print(f"  Avg Q4->Q1 2026 jump: +{suite_b['avg_q1_2026_qoq_jump_pct']}% | Projected Q1->Q4 2026: +{suite_b['avg_projected_q1_to_q4_2026_pct']}%")
    for name, m in suite_b["backtest_2026_Q1"].items():
        print(f"    {name:32s} | RMSE={m['rmse_mil_vnd']:.3f} Mil VND | MAPE={m['mape_pct']:.2f}%")

    report = {"suite_a_unit_rates": suite_a, "suite_b_dls_forecast": suite_b}
    with (ART_DIR / "model_evaluation.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nSaved artifacts to {ART_DIR}")


if __name__ == "__main__":
    main()
