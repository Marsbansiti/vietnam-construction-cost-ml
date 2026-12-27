"""
Generate 4 publication-grade matplotlib ML diagnostic & explainability charts
directly from the real trained RidgeCV model and 5-fold CV predictions:

  - assets/ml_actual_vs_predicted.png
  - assets/ml_residuals_diagnostics.png
  - assets/ml_feature_coefficients.png
  - assets/ml_learning_curve.png
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

BG = "#0f172a"
CARD = "#1e293b"
GRID = "#334155"
FG = "#f8fafc"
MUTED = "#94a3b8"
ACCENT = "#38bdf8"
GREEN = "#34d399"
AMBER = "#fbbf24"
CORAL = "#fb7185"
VIOLET = "#a78bfa"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.facecolor": CARD,
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
    "axes.edgecolor": GRID,
    "axes.labelcolor": FG,
    "xtick.color": MUTED,
    "ytick.color": FG,
    "text.color": FG,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "grid.alpha": 0.65,
})


def load_data_and_oof():
    df = pd.read_csv(ROOT / "ml/artifacts/unit_rate_training_clean.csv", encoding="utf-8-sig")
    feat_cols = [
        "category_group", "property_class", "region",
        "tier_score", "is_design_only", "is_turnkey", "is_commercial", "is_trade",
    ]
    X = df[feat_cols].copy()
    y = df["log_mid"].values

    def make_pipe():
        return Pipeline([
            ("prep", ColumnTransformer([
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["category_group", "property_class", "region"]),
                ("num", StandardScaler(), ["tier_score", "is_design_only", "is_turnkey", "is_commercial", "is_trade"]),
            ])),
            ("model", RidgeCV(alphas=np.logspace(-2, 2, 25))),
        ])

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros_like(y)
    for tr, va in kf.split(X):
        p = make_pipe()
        p.fit(X.iloc[tr], y[tr])
        oof[va] = p.predict(X.iloc[va])

    # Segment label for color-coding
    segs = []
    for _, r in df.iterrows():
        if r["is_design_only"] == 1:
            segs.append("Design & Permit / Thiết kế")
        elif r["is_trade"] == 1:
            segs.append("Itemized Trades / Hạng mục lẻ")
        else:
            segs.append("Build, Reno & Fit-Out / Xây & Cải tạo")
    df["segment"] = segs
    return df, X, y, oof, make_pipe, kf


def plot_actual_vs_predicted(df, y, oof) -> Path:
    fig, ax = plt.subplots(figsize=(9.2, 6.8), dpi=160)
    lo, hi = min(y.min(), oof.min()) - 0.35, max(y.max(), oof.max()) + 0.35
    line = np.linspace(lo, hi, 200)

    # ±30% band in log space: log(1.3) = +0.262, log(0.7) = -0.357
    ax.fill_between(line, line + math.log(0.70), line + math.log(1.30), color=GREEN, alpha=0.12, label="±30% Error Band / Biên ±30%")
    ax.plot(line, line, color=FG, linestyle="--", linewidth=1.4, alpha=0.85, label="Perfect Prediction (y = x)")

    palette = {
        "Design & Permit / Thiết kế": ACCENT,
        "Itemized Trades / Hạng mục lẻ": VIOLET,
        "Build, Reno & Fit-Out / Xây & Cải tạo": GREEN,
    }
    for seg, col in palette.items():
        m = (df["segment"] == seg).values
        ax.scatter(y[m], oof[m], c=col, s=56, alpha=0.88, edgecolor=BG, linewidth=0.7, label=f"{seg} (n={m.sum()})", zorder=3)

    ticks_vnd = [30e3, 100e3, 300e3, 1e6, 3e6, 10e6, 20e6]
    tick_pos = [math.log(v) for v in ticks_vnd]
    tick_lbl = ["30k", "100k", "300k", "1M", "3M", "10M", "20M"]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl, fontsize=9)
    ax.set_yticks(tick_pos)
    ax.set_yticklabels(tick_lbl, fontsize=9)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.grid(True, linestyle="--", zorder=0)

    r2 = r2_score(y, oof)
    rmse = math.sqrt(mean_squared_error(y, oof))
    ape = np.abs(np.exp(y) - np.exp(oof)) / np.exp(y) * 100
    mdape = float(np.median(ape))
    w30 = float(np.mean(ape <= 30) * 100)

    stats = f"5-Fold Out-of-Fold\nR² (log)   = {r2:.3f}\nRMSE (log) = {rmse:.4f}\nMdAPE      = {mdape:.1f}%\nWithin ±30% = {w30:.1f}%"
    ax.text(0.03, 0.96, stats, transform=ax.transAxes, va="top", ha="left", fontsize=9, family="monospace",
            bbox=dict(boxstyle="round,pad=0.5", facecolor=BG, edgecolor=ACCENT, linewidth=1.2))

    ax.set_xlabel("Actual Unit Rate (VND/m², log scale) / Giá thực tế", fontsize=10, labelpad=8)
    ax.set_ylabel("Predicted Unit Rate (VND/m², log scale) / Giá dự đoán", fontsize=10, labelpad=8)
    ax.set_title(
        "RidgeCV: Actual vs. Predicted Unit Rates (5-Fold CV)\nSo sánh giá thực tế & giá dự đoán (Kiểm định chéo 5-Fold)",
        fontsize=12.2, fontweight="bold", pad=14, loc="left"
    )
    ax.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.text(0.015, 0.012, "Source: vietnam_pricing_benchmarks_2026.csv (n = 107 comparable m² rows, FX ≈ 25,900 VND/USD).", fontsize=7.8, color=MUTED)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    out = ASSETS / "ml_actual_vs_predicted.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def plot_residuals(y, oof) -> Path:
    resid = y - oof
    q10 = float(np.quantile(resid, 0.10))
    q90 = float(np.quantile(resid, 0.90))
    cov = float(np.mean((resid >= q10) & (resid <= q90)) * 100)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.1), dpi=160, gridspec_kw={"width_ratios": [1.25, 1]})

    # Left: Residuals vs Predicted
    ax1.axhspan(q10, q90, color=ACCENT, alpha=0.11, label=f"80% Conformal Band ({q10:.2f} to +{q90:.2f})")
    ax1.axhline(0, color=FG, linestyle="--", linewidth=1.2)
    ax1.axhline(q10, color=AMBER, linestyle=":", linewidth=1.3)
    ax1.axhline(q90, color=AMBER, linestyle=":", linewidth=1.3)
    ax1.scatter(oof, resid, color=ACCENT, s=44, alpha=0.82, edgecolor=BG, linewidth=0.6, zorder=3)
    ticks_vnd = [30e3, 100e3, 300e3, 1e6, 3e6, 10e6]
    ax1.set_xticks([math.log(v) for v in ticks_vnd])
    ax1.set_xticklabels(["30k", "100k", "300k", "1M", "3M", "10M"], fontsize=8.8)
    ax1.grid(True, linestyle="--", zorder=0)
    ax1.set_xlabel("Predicted Rate (VND/m², log scale) / Giá dự đoán", fontsize=9.3)
    ax1.set_ylabel("Residual: log(actual) − log(pred)", fontsize=9.3)
    ax1.set_title("Residuals vs. Predicted / Phần dư theo giá dự đoán", fontsize=10.8, fontweight="bold", pad=10, loc="left")
    ax1.legend(loc="lower left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Histogram + Normal fit
    bins = np.linspace(resid.min() - 0.1, resid.max() + 0.1, 18)
    ax2.hist(resid, bins=bins, density=True, color=GREEN, alpha=0.72, edgecolor=BG, linewidth=0.8, zorder=2, label="OOF Residuals")
    mu, sd = float(resid.mean()), float(resid.std())
    gx = np.linspace(bins.min(), bins.max(), 200)
    pdf = (1.0 / (sd * math.sqrt(2 * math.pi))) * np.exp(-0.5 * ((gx - mu) / sd) ** 2)
    ax2.plot(gx, pdf, color=FG, linewidth=2.0, label=f"Normal fit (μ={mu:.2f}, σ={sd:.2f})", zorder=3)
    ax2.axvline(q10, color=AMBER, linestyle=":", linewidth=1.6, label=f"q10 = {q10:.3f}")
    ax2.axvline(q90, color=CORAL, linestyle=":", linewidth=1.6, label=f"q90 = +{q90:.3f}")
    ax2.grid(axis="y", linestyle="--", zorder=0)
    ax2.set_xlabel("Log Residual / Sai số log", fontsize=9.3)
    ax2.set_ylabel("Density / Mật độ", fontsize=9.3)
    ax2.set_title("Residual Distribution / Phân phối sai số", fontsize=10.8, fontweight="bold", pad=10, loc="left")
    ax2.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=7.9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        f"RidgeCV Residual Diagnostics & Conformal Coverage  |  Chẩn đoán phần dư (Empirical band coverage = {cov:.1f}%)",
        fontsize=12.0, fontweight="bold", y=0.98
    )
    fig.text(0.015, 0.012, "Out-of-fold residuals from 5-fold CV (n = 107). Used to calibrate the 80% conformal prediction interval in predict_cost.py & dashboard.", fontsize=7.8, color=MUTED)
    plt.tight_layout(rect=[0, 0.035, 1, 0.93])
    out = ASSETS / "ml_residuals_diagnostics.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def plot_feature_coefficients() -> Path:
    ev = json.loads((ROOT / "ml/artifacts/model_evaluation.json").read_text(encoding="utf-8"))
    drivers = ev["suite_a_unit_rates"]["top_ridge_drivers"][::-1]
    labels = [
        d["feature"]
        .replace("category_group_", "Service: ")
        .replace("property_class_", "Property: ")
        .replace("region_", "Region: ")
        for d in drivers
    ]
    coefs = [d["log_coef"] for d in drivers]
    mults = [d["mult_effect"] for d in drivers]

    fig, ax = plt.subplots(figsize=(10.8, 6.0), dpi=160)
    y = np.arange(len(labels))
    cols = [GREEN if c > 0 else CORAL for c in coefs]
    ax.barh(y, coefs, color=cols, height=0.64, zorder=3)
    ax.axvline(0, color=FG, linewidth=1.0, zorder=4)

    for yi, c, m in zip(y, coefs, mults):
        pad = 0.035 if c >= 0 else -0.035
        ha = "left" if c >= 0 else "right"
        ax.text(c + pad, yi, f"{c:+.3f} (×{m:.2f})", va="center", ha=ha, fontsize=8.4, color=FG)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(-1.72, 1.98)
    ax.grid(axis="x", linestyle="--", zorder=0)
    ax.set_xlabel("Standardized / One-Hot Ridge Log Coefficient  (Effect on log VND/m²)", fontsize=9.8)
    ax.set_title(
        "Top 14 RidgeCV Price Drivers (Log Coefficient & Multiplier)\n14 yếu tố tác động mạnh nhất đến đơn giá VNĐ/m²",
        fontsize=12.2, fontweight="bold", pad=14, loc="left"
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(color=GREEN, label="Increases unit rate / Làm tăng đơn giá"),
            Patch(color=CORAL, label="Decreases unit rate / Làm giảm đơn giá"),
        ],
        loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.5
    )
    fig.text(0.015, 0.012, "Source: ml/artifacts/model_evaluation.json (RidgeCV α = 0.3162). Multiplicative effect = exp(coefficient).", fontsize=7.8, color=MUTED)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    out = ASSETS / "ml_feature_coefficients.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def plot_learning_curve(X, y, make_pipe, kf) -> Path:
    train_sizes, train_scores, val_scores = learning_curve(
        make_pipe(),
        X,
        y,
        cv=kf,
        train_sizes=np.linspace(0.30, 1.0, 8),
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    tr_mean = -train_scores.mean(axis=1)
    tr_std = train_scores.std(axis=1)
    va_mean = -val_scores.mean(axis=1)
    va_std = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=160)
    ax.fill_between(train_sizes, tr_mean - tr_std, tr_mean + tr_std, color=ACCENT, alpha=0.16)
    ax.fill_between(train_sizes, va_mean - va_std, va_mean + va_std, color=AMBER, alpha=0.16)
    ax.plot(train_sizes, tr_mean, color=ACCENT, marker="o", linewidth=2.4, markersize=6, label="Training RMSE (log) ±1σ")
    ax.plot(train_sizes, va_mean, color=AMBER, marker="o", linewidth=2.4, markersize=6, label="5-Fold CV RMSE (log) ±1σ")

    ax.annotate(
        f"Gap at n={int(train_sizes[-1])}: {(va_mean[-1]-tr_mean[-1]):.3f}\nMore BOQ data shrinks variance",
        xy=(train_sizes[-1], va_mean[-1]),
        xytext=(train_sizes[-3] - 4, va_mean[-1] + 0.85),
        fontsize=8.3,
        color=FG,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG, edgecolor=AMBER, linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2),
    )

    ax.grid(True, linestyle="--", zorder=0)
    ax.set_xlabel("Training Sample Size (rows) / Số mẫu huấn luyện", fontsize=9.8)
    ax.set_ylabel("RMSE (log VND/m²) — lower is better", fontsize=9.8)
    ax.set_title(
        "RidgeCV Learning Curve (Training vs. 5-Fold CV Error)\nĐường học mô hình RidgeCV (Sai số huấn luyện vs. kiểm định)",
        fontsize=12.0, fontweight="bold", pad=14, loc="left"
    )
    ax.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.text(0.015, 0.012, "Computed via sklearn.model_selection.learning_curve across 5-fold CV (n = 107 total rows; max 86 training rows per fold).", fontsize=7.8, color=MUTED)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    out = ASSETS / "ml_learning_curve.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    df, X, y, oof, make_pipe, kf = load_data_and_oof()
    outs = [
        plot_actual_vs_predicted(df, y, oof),
        plot_residuals(y, oof),
        plot_feature_coefficients(),
        plot_learning_curve(X, y, make_pipe, kf),
    ]
    for p in outs:
        print(f"Generated {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
