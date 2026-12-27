"""
CLI cost estimator using trained Vietnam AEC ML models (artifacts/unit_rate_model.joblib).

Example:
  .venv/bin/python predict_cost.py \
    --service "Turnkey Renovation" \
    --property "Townhouse" \
    --region "HCMC" \
    --tier 2 \
    --area 180
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import joblib
import pandas as pd

ML_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = ML_DIR / "artifacts" / "unit_rate_model.joblib"
FORECAST_PATH = ML_DIR / "artifacts" / "dls_forecast_2026.csv"


def predict(service: str, property_class: str, region: str, tier: int, area: float, quarter: str = "2026_Q1") -> dict:
    b = joblib.load(BUNDLE_PATH)
    row = pd.DataFrame([{
        "category_group": service,
        "property_class": property_class,
        "region": region,
        "tier_score": int(tier),
        "is_design_only": int(service in ("Architecture Design", "Interior Design", "Permit Dossier")),
        "is_turnkey": int("Turnkey" in service or "Execution" in service),
        "is_commercial": int("Commercial" in service),
        "is_trade": int(service.startswith("Trade:")),
    }])

    log_mid = float(b["mid_model"].predict(row)[0])
    log_min = float(b["ridge_min"].predict(row)[0])
    log_max = float(b["ridge_max"].predict(row)[0])

    # Optional DLS quarterly escalation multiplier
    esc = 1.0
    if quarter != "2026_Q1" and FORECAST_PATH.exists():
        fdf = pd.read_csv(FORECAST_PATH, encoding="utf-8-sig")
        col = f"{quarter}_fcst"
        if col in fdf.columns:
            esc = float((fdf[col] / fdf["2026_Q1"]).median())

    mid_rate = math.exp(log_mid) * esc
    low_rate = min(mid_rate, math.exp(log_min) * esc)
    high_rate = max(mid_rate, math.exp(log_max) * esc)
    pi80_low = math.exp(log_mid + b["conformal_q10_log"]) * esc
    pi80_high = math.exp(log_mid + b["conformal_q90_log"]) * esc
    fx = b["vnd_per_usd"]

    return {
        "model": b["best_model_name"],
        "inputs": {
            "service": service,
            "property_class": property_class,
            "region": region,
            "tier": tier,
            "area_m2": area,
            "quarter": quarter,
            "escalation_multiplier": round(esc, 4),
        },
        "unit_rate_vnd_m2": {
            "low": round(low_rate, -3),
            "expected": round(mid_rate, -3),
            "high": round(high_rate, -3),
            "pi80_low": round(pi80_low, -3),
            "pi80_high": round(pi80_high, -3),
        },
        "total_cost_vnd": {
            "low": round(low_rate * area, -4),
            "expected": round(mid_rate * area, -4),
            "high": round(high_rate * area, -4),
            "pi80_low": round(pi80_low * area, -4),
            "pi80_high": round(pi80_high * area, -4),
        },
        "total_cost_usd": {
            "low": round(low_rate * area / fx),
            "expected": round(mid_rate * area / fx),
            "high": round(high_rate * area / fx),
        },
    }


def main() -> None:
    b = joblib.load(BUNDLE_PATH)
    ap = argparse.ArgumentParser(description="Predict Vietnam construction / renovation / design cost")
    ap.add_argument("--service", required=True, choices=b["categories"])
    ap.add_argument("--property", required=True, choices=b["property_classes"])
    ap.add_argument("--region", default="HCMC", choices=b["regions"])
    ap.add_argument("--tier", type=int, default=2, choices=[1, 2, 3], help="1=Basic/Modern, 2=Mid/Neoclassical, 3=High/Luxury/Classical")
    ap.add_argument("--area", type=float, required=True, help="Floor area in m2")
    ap.add_argument("--quarter", default="2026_Q1", choices=["2026_Q1", "2026_Q2", "2026_Q3", "2026_Q4"])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    res = predict(args.service, args.property, args.region, args.tier, args.area, args.quarter)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    u = res["unit_rate_vnd_m2"]
    t = res["total_cost_vnd"]
    usd = res["total_cost_usd"]
    print(f"Model: {res['model']} | Escalation ({args.quarter}): x{res['inputs']['escalation_multiplier']}")
    print(f"Unit rate (VND/m2):   {u['expected']:,.0f} (tier band: {u['low']:,.0f} – {u['high']:,.0f})")
    print(f"80% Conformal band:   {u['pi80_low']:,.0f} – {u['pi80_high']:,.0f} VND/m2")
    print(f"Total ({args.area:g} m2):     {t['expected']/1e6:,.1f}M VND (USD {usd['expected']:,})")
    print(f"Total tier band:      {t['low']/1e6:,.1f}M – {t['high']/1e6:,.1f}M VND (USD {usd['low']:,} – {usd['high']:,})")


if __name__ == "__main__":
    main()
